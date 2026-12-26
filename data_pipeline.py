"""
Anime-MiniVLM 数据准备全管线

执行步骤（支持断点续跑、全流程可复现）：
1. download   : 从 HuggingFace 拉取全年龄动漫多模态数据集 kurumikz/AnimeOmni（按 chunk 并发下载）
2. filter     : 严格 SFW 过滤（rating=="safe" + 剔除敏感/漫画分格/参考图标签）并按 pid 划分 Train / Val / Test
3. translate  : 利用本机 Qwen3-1.7B (BF16 批处理) 将英文精标描述离线翻译润色为自然细腻的中文动漫鉴赏文案
4. multitask  : 组装 Stage-1 图文对齐语料 + Stage-2 双语多任务指令微调语料（中文鉴赏/英文描述/细粒度属性问答/Danbooru Prompt反推）
5. features   : 预提取并缓存 SigLIP2 多层视觉特征 (L4/L8/L12) 与全局向量，让后续全套对比与消融实验提速 2~3 倍！

用法：
    uv run python anime_minivlm/data_pipeline.py --all
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config import (
    BLOCKED_TAGS,
    CLEANUP_TAG_PATTERNS,
    DATASET_REPO_ID,
    DEMO_IMAGES_DIR,
    FEATURE_CACHE_DIR,
    LLM_MAIN_ID,
    PROCESSED_DIR,
    RAW_DATA_DIR,
    SEED,
    TARGET_TOTAL_SAMPLES,
    TEST_SAMPLES,
    VAL_SAMPLES,
    VISION_MODEL_ID,
    VISION_SELECTED_LAYERS,
    resolve_model_path,
    setup_hf_env,
)
from anime_ontology import (
    build_chinese_attribute_summary,
    clean_danbooru_tags,
    extract_structured_attributes,
)


def step1_download_raw(num_chunks: int = 28, use_mirror: bool = False) -> None:
    """下载 kurumikz/AnimeOmni 的前 num_chunks 个分片（每片约 500 张安全动漫插画）。"""
    setup_hf_env()
    if use_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    info = api.repo_info(DATASET_REPO_ID, repo_type="dataset")
    chunk_dirs = sorted({
        s.rfilename.split("/")[0]
        for s in info.siblings
        if "/" in s.rfilename and s.rfilename.endswith("metadata.jsonl")
    })
    selected = chunk_dirs[:num_chunks]
    print(f"[Step 1] 发现 {len(chunk_dirs)} 个分片，准备下载前 {len(selected)} 个分片到 {RAW_DATA_DIR} ...")
    patterns = [f"{c}/**" for c in selected]
    snapshot_download(
        repo_id=DATASET_REPO_ID,
        repo_type="dataset",
        local_dir=str(RAW_DATA_DIR),
        allow_patterns=patterns,
        max_workers=12,
    )
    print(f"[Step 1] 下载完成！本地分片目录数：{len(list(RAW_DATA_DIR.glob('*/metadata.jsonl')))}")


def _is_clean_sfw_record(rec: dict[str, Any], img_path: Path) -> bool:
    """严格的全年龄学术安全过滤 + 图像可用性验证。"""
    if not img_path.exists() or img_path.stat().st_size < 4096:
        return False
    if str(rec.get("rating", "")).strip().lower() != "safe":
        return False
    caption = (rec.get("caption") or "").strip()
    if len(caption) < 35:
        return False
    low_cap = caption.lower()
    if any(w in low_cap for w in ("nude", "naked", "bikini", "swimsuit", "lingerie", "underwear", "cleavage", "blood", "gore", "comic", "panel", "multiple illustrations")):
        return False

    tags = rec.get("tags") or []
    tag_set = {str(t).strip().lower() for t in tags}
    if tag_set & BLOCKED_TAGS:
        return False

    w = int(rec.get("width") or 0)
    h = int(rec.get("height") or 0)
    if w < 192 or h < 192:
        return False
    # 过滤极端长条图（如漫画长图）
    ratio = max(w, h) / max(1, min(w, h))
    if ratio > 2.4:
        return False

    # 要求具备有效细粒度外观标签（至少包含发色或瞳色或服饰之一）
    attrs = extract_structured_attributes(
        tags=tags,
        family=str(rec.get("family") or ""),
        category=str(rec.get("category") or ""),
        expression=str(rec.get("expression") or ""),
    )
    ek = attrs["eval_keys"]
    if not (ek["hair_color"] or ek["eye_color"]) or not ek["outfit"]:
        return False

    return True


def step2_filter_and_split(target_total: int = TARGET_TOTAL_SAMPLES) -> None:
    """扫描本地原始分片，严格过滤后按 pid 划分 Train / Val / Test 并拷贝示例演示图。"""
    manifest_path = PROCESSED_DIR / "clean_manifest.jsonl"
    meta_files = sorted(RAW_DATA_DIR.glob("*/metadata.jsonl"))
    assert meta_files, f"未在 {RAW_DATA_DIR} 发现 metadata.jsonl，请先执行 --download"

    candidates: list[dict[str, Any]] = []
    seen_pids: set[int] = set()
    total_scanned = 0

    for mf in tqdm(meta_files, desc="[Step 2] 扫描与安全过滤"):
        chunk_dir = mf.parent
        with open(mf, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total_scanned += 1
                rec = json.loads(line)
                pid = int(rec.get("pid", -1))
                if pid in seen_pids:
                    continue
                rel_img = rec.get("file_name") or ""
                img_path = (chunk_dir / rel_img).resolve()
                if not _is_clean_sfw_record(rec, img_path):
                    continue

                # 快速校验图片文件头可解码
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                except Exception:
                    continue

                seen_pids.add(pid)
                tags = [str(t) for t in (rec.get("tags") or [])]
                attrs = extract_structured_attributes(
                    tags=tags,
                    family=str(rec.get("family") or ""),
                    category=str(rec.get("category") or ""),
                    expression=str(rec.get("expression") or ""),
                )
                clean_tags = clean_danbooru_tags(tags, CLEANUP_TAG_PATTERNS, max_tags=22)

                candidates.append({
                    "pid": pid,
                    "image_path": str(img_path),
                    "caption_en": str(rec["caption"]).strip(),
                    "clean_tags": clean_tags,
                    "family": str(rec.get("family") or ""),
                    "category": str(rec.get("category") or ""),
                    "expression": str(rec.get("expression") or ""),
                    "attrs": attrs,
                })

    print(f"[Step 2] 总扫描 {total_scanned} 条，严格 SFW 过滤后保留高质量插画 {len(candidates)} 条")
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    selected = candidates[: min(target_total, len(candidates))]

    n_total = len(selected)
    n_test = min(TEST_SAMPLES, max(100, n_total // 12))
    n_val = min(VAL_SAMPLES, max(100, n_total // 12))
    n_train = n_total - n_val - n_test

    for idx, item in enumerate(selected):
        if idx < n_train:
            item["split"] = "train"
        elif idx < n_train + n_val:
            item["split"] = "val"
        else:
            item["split"] = "test"

    with open(manifest_path, "w", encoding="utf-8") as f:
        for item in selected:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 从 test 集中挑选 12 张不同题材家族的高颜值全年龄插画放入 demo_images/
    test_items = [x for x in selected if x["split"] == "test"]
    picked_demo: list[dict[str, Any]] = []
    used_families: set[str] = set()
    for it in test_items:
        fam = it["family"]
        if fam not in used_families and len(it["attrs"]["hair_colors_zh"]) > 0 and len(it["attrs"]["eye_colors_zh"]) > 0:
            picked_demo.append(it)
            used_families.add(fam)
        if len(picked_demo) >= 12:
            break
    for it in test_items:
        if len(picked_demo) >= 12:
            break
        if it not in picked_demo:
            picked_demo.append(it)

    for i, it in enumerate(picked_demo, start=1):
        src = Path(it["image_path"])
        dst = DEMO_IMAGES_DIR / f"demo_{i:02d}_{it['pid']}{src.suffix.lower()}"
        if not dst.exists():
            shutil.copy2(src, dst)

    summary = {
        "total_scanned": total_scanned,
        "total_clean_after_filter": len(candidates),
        "selected_total": n_total,
        "train": n_train,
        "val": n_val,
        "test": n_test,
        "demo_images_copied": len(picked_demo),
    }
    with open(PROCESSED_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Step 2] 划分完成：{summary}")


def step3_translate_captions_zh(batch_size: int = 16) -> None:
    """
    利用本地 Qwen3-1.7B (BF16 批量推理，关闭思考链) 将英文插画描述离线翻译润色为流畅自然的中文二次元描述。
    支持断点续翻（保存于 processed/zh_translations.jsonl）。
    """
    setup_hf_env()
    manifest_path = PROCESSED_DIR / "clean_manifest.jsonl"
    trans_path = PROCESSED_DIR / "zh_translations.jsonl"
    assert manifest_path.exists(), "请先执行 --filter"

    with open(manifest_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    existing: dict[int, str] = {}
    if trans_path.exists():
        with open(trans_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    existing[int(obj["pid"])] = obj["caption_zh"]

    todo = [r for r in records if int(r["pid"]) not in existing]
    if not todo:
        print(f"[Step 3] 全部 {len(existing)} 条中文描述已缓存，跳过翻译。")
        return

    print(f"[Step 3] 已缓存 {len(existing)} 条，待翻译 {len(todo)} 条，正在加载 {LLM_MAIN_ID} (BF16)...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    llm_path = resolve_model_path(LLM_MAIN_ID)
    tokenizer = AutoTokenizer.from_pretrained(llm_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        llm_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    model.eval()

    sys_msg = (
        "你是专业动漫插画文案翻译专家。请将英文插画描述准确、流畅地翻译为自然优美的简体中文，"
        "忠实保留发色、瞳色、服饰、动作、表情、背景与画风等全部细节，不要添加原句中没有的信息，直接输出译文。"
    )

    t0 = time.perf_counter()
    with open(trans_path, "a", encoding="utf-8") as fout:
        for i in tqdm(range(0, len(todo), batch_size), desc="[Step 3] Qwen3-1.7B 批量翻译中文描述"):
            batch = todo[i : i + batch_size]
            prompts = []
            for r in batch:
                msgs = [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"请翻译为简体中文：{r['caption_en']}"},
                ]
                try:
                    p = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prompts.append(p)

            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
            in_len = enc.input_ids.shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=160,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
            for r, zh in zip(batch, decoded):
                zh_clean = zh.split("</think>", 1)[-1].strip() if "</think>" in zh else zh.strip()
                zh_clean = zh_clean.replace("\n", " ").strip()
                if len(zh_clean) < 10:
                    zh_clean = build_chinese_attribute_summary(r["attrs"])
                fout.write(json.dumps({"pid": int(r["pid"]), "caption_zh": zh_clean}, ensure_ascii=False) + "\n")
            fout.flush()

    del model
    torch.cuda.empty_cache()
    elapsed = time.perf_counter() - t0
    print(f"[Step 3] 批量中文翻译完成！耗时 {elapsed / 60:.1f} 分钟。")


def _build_attr_vqa_pairs(rec: dict[str, Any], rng: random.Random) -> list[dict[str, str]]:
    """根据结构化标注生成多样化的中英双语细粒度属性问答对（100% 事实无幻觉）。"""
    attrs = rec["attrs"]
    pairs: list[dict[str, str]] = []

    # 1. 综合细粒度属性结构化抽取（每次必选其一，兼作客观 F1 评估对齐格式）
    summary_zh = build_chinese_attribute_summary(attrs)
    q_struct = rng.choice([
        "请以结构化方式提取这张动漫插画的人物主体、发色发型、瞳色、表情、核心服饰与场景特征。",
        "请简要总结图中动漫角色的外观属性（包括发色、瞳色、神态、穿搭与背景氛围）。",
        "分析这张二次元插画的关键视觉属性：发色、瞳色、表情和服装风格是什么？",
    ])
    pairs.append({"user": q_struct, "assistant": summary_zh, "lang": "zh", "task": "attr_struct"})

    # 2. 针对性细节追问（发色+瞳色 / 服饰+配饰 / 表情+氛围）
    sub_candidates: list[tuple[str, str]] = []
    if attrs["hair_colors_zh"] or attrs["eye_colors_zh"]:
        hair_s = "、".join(attrs["hair_colors_zh"] + attrs["hair_styles_zh"]) or "未明确标注"
        eye_s = "、".join(attrs["eye_colors_zh"]) or "未明确标注"
        sub_candidates.append((
            rng.choice([
                "图中角色的发色、发型和瞳色分别是什么？",
                "请问画面里动漫人物是什么发色和眼睛颜色？",
            ]),
            f"图中角色的发色与发型为{hair_s}，瞳色表现为{eye_s}。",
        ))
    if attrs["outfits_zh"]:
        out_s = "、".join(attrs["outfits_zh"])
        acc_s = f"，并搭配了{'、'.join(attrs['accessories_zh'])}" if attrs["accessories_zh"] else ""
        sub_candidates.append((
            rng.choice([
                "角色身上穿的是什么服饰？有哪些值得注意的配饰或道具？",
                "请描述画面中角色的服装穿搭和随身配饰。",
            ]),
            f"角色身穿{out_s}{acc_s}，整体偏向{attrs['family_zh']}风格。",
        ))
    if attrs["expression_zh"]:
        scene_s = f"，所处背景为{'、'.join(attrs['scenes_zh'])}" if attrs["scenes_zh"] else ""
        sub_candidates.append((
            "请判断图中角色的面部表情和整体场景氛围。",
            f"画面中角色呈现{attrs['expression_zh']}的神态{scene_s}，属于{attrs['family_zh']}题材插画。",
        ))

    if sub_candidates:
        q, a = rng.choice(sub_candidates)
        pairs.append({"user": q, "assistant": a, "lang": "zh", "task": "attr_qa"})

    return pairs


def step4_build_multitask_jsonl() -> None:
    """整合中英文描述、细粒度属性问答与 Danbooru 标签反推，输出标准训练/验证/测试 JSONL。"""
    manifest_path = PROCESSED_DIR / "clean_manifest.jsonl"
    trans_path = PROCESSED_DIR / "zh_translations.jsonl"
    assert manifest_path.exists() and trans_path.exists(), "请先执行 --filter 和 --translate"

    zh_map: dict[int, str] = {}
    with open(trans_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                zh_map[int(obj["pid"])] = obj["caption_zh"]

    with open(manifest_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    rng = random.Random(SEED)
    zh_desc_prompts = [
        "请用流畅细腻的中文详细描述这张动漫插画的人物外观、服饰、神态与画面氛围。",
        "请详细鉴赏并描述这幅二次元插画中的角色外貌细节、穿着搭配与背景光影。",
        "用中文详细说说这张动漫图片里画了什么，重点描述发色、瞳色、服饰和神情。",
    ]
    en_desc_prompts = [
        "Describe this anime illustration in detail, covering character appearance, outfit, expression, and background.",
        "Provide a detailed visual description of the anime character's hair, eyes, clothing, pose, and scenery.",
    ]
    tag_prompts = [
        "请反推这张动漫插画的结构化英文绘画提示词标签（Danbooru Tags），用逗号分隔。",
        "Extract structured Danbooru-style anime prompt tags for this illustration, separated by commas.",
    ]

    stage1_splits = {"train": [], "val": []}
    stage2_splits = {"train": [], "val": []}
    eval_test_rows = []

    for r in records:
        pid = int(r["pid"])
        split = r["split"]
        cap_zh = zh_map.get(pid) or build_chinese_attribute_summary(r["attrs"])
        cap_en = r["caption_en"]
        tags_str = ", ".join(r["clean_tags"])

        if split in ("train", "val"):
            # Stage-1: 纯图文对齐（1 条中文描述 + 1 条英文描述）
            stage1_splits[split].append({
                "pid": pid,
                "image_path": r["image_path"],
                "user": rng.choice(zh_desc_prompts),
                "assistant": cap_zh,
                "lang": "zh",
                "task": "caption_zh",
            })
            stage1_splits[split].append({
                "pid": pid,
                "image_path": r["image_path"],
                "user": rng.choice(en_desc_prompts),
                "assistant": cap_en,
                "lang": "en",
                "task": "caption_en",
            })

            # Stage-2: 四任务双语指令微调（中文描述 + 英文描述 + 细粒度属性问答 + Danbooru Prompt 反推）
            stage2_splits[split].append({
                "pid": pid,
                "image_path": r["image_path"],
                "user": rng.choice(zh_desc_prompts),
                "assistant": cap_zh,
                "lang": "zh",
                "task": "caption_zh",
            })
            stage2_splits[split].append({
                "pid": pid,
                "image_path": r["image_path"],
                "user": rng.choice(en_desc_prompts),
                "assistant": cap_en,
                "lang": "en",
                "task": "caption_en",
            })
            for qa in _build_attr_vqa_pairs(r, rng):
                stage2_splits[split].append({
                    "pid": pid,
                    "image_path": r["image_path"],
                    **qa,
                })
            if tags_str:
                tp = rng.choice(tag_prompts)
                stage2_splits[split].append({
                    "pid": pid,
                    "image_path": r["image_path"],
                    "user": tp,
                    "assistant": tags_str,
                    "lang": "zh" if tp.startswith("请") else "en",
                    "task": "tagging",
                })
        else:
            eval_test_rows.append({
                "pid": pid,
                "image_path": r["image_path"],
                "caption_zh": cap_zh,
                "caption_en": cap_en,
                "clean_tags": r["clean_tags"],
                "tags_str": tags_str,
                "family": r["family"],
                "expression": r["expression"],
                "attrs": r["attrs"],
            })

    for sp in ("train", "val"):
        rng.shuffle(stage1_splits[sp])
        rng.shuffle(stage2_splits[sp])
        with open(PROCESSED_DIR / f"stage1_{sp}.jsonl", "w", encoding="utf-8") as f:
            for x in stage1_splits[sp]:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        with open(PROCESSED_DIR / f"stage2_{sp}.jsonl", "w", encoding="utf-8") as f:
            for x in stage2_splits[sp]:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

    with open(PROCESSED_DIR / "eval_test.jsonl", "w", encoding="utf-8") as f:
        for x in eval_test_rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    print(
        f"[Step 4] 多任务语料构建完成：\n"
        f"  Stage-1 train={len(stage1_splits['train'])}, val={len(stage1_splits['val'])}\n"
        f"  Stage-2 train={len(stage2_splits['train'])}, val={len(stage2_splits['val'])}\n"
        f"  Eval Test images={len(eval_test_rows)}"
    )


def step5_extract_siglip2_features(batch_size: int = 128) -> None:
    """
    预提取并缓存所有干净插画的 SigLIP2 多层隐状态 (3, 196, 768) float16 及全局向量 (768,) float16。
    按 split 分别写入 memmap .npy 与 pid->idx 索引表，后续全部对比与消融实验可直接复用，速度提升 2~3 倍！
    """
    setup_hf_env()
    manifest_path = PROCESSED_DIR / "clean_manifest.jsonl"
    assert manifest_path.exists(), "请先执行 --filter"

    with open(manifest_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    by_split = {"train": [], "val": [], "test": []}
    for r in records:
        by_split[r["split"]].append(r)

    # 检查是否已全部缓存
    if all((FEATURE_CACHE_DIR / f"multilayer_{sp}.npy").exists() and (FEATURE_CACHE_DIR / f"index_{sp}.json").exists() for sp in by_split):
        print("[Step 5] SigLIP2 多层视觉特征已全部缓存，跳过提取。")
        return

    from transformers import AutoImageProcessor, SiglipVisionModel

    print(f"[Step 5] 加载视觉编码器 {VISION_MODEL_ID} (BF16) 提取多层特征 {VISION_SELECTED_LAYERS} ...")
    vis_path = resolve_model_path(VISION_MODEL_ID)
    processor = AutoImageProcessor.from_pretrained(vis_path)
    vision = SiglipVisionModel.from_pretrained(vis_path, dtype=torch.bfloat16).to("cuda")
    vision.eval()

    n_layers = len(VISION_SELECTED_LAYERS)
    for sp, items in by_split.items():
        n = len(items)
        ml_path = FEATURE_CACHE_DIR / f"multilayer_{sp}.npy"
        pool_path = FEATURE_CACHE_DIR / f"pooled_{sp}.npy"
        idx_path = FEATURE_CACHE_DIR / f"index_{sp}.json"

        ml_arr = np.lib.format.open_memmap(str(ml_path), mode="w+", dtype=np.float16, shape=(n, n_layers, 196, 768))
        pool_arr = np.lib.format.open_memmap(str(pool_path), mode="w+", dtype=np.float16, shape=(n, 768))
        pid_to_idx: dict[str, int] = {}

        for start in tqdm(range(0, n, batch_size), desc=f"[Step 5] 提取 {sp} ({n} 张)"):
            batch_items = items[start : start + batch_size]
            imgs = []
            for it in batch_items:
                with Image.open(it["image_path"]) as im:
                    imgs.append(im.convert("RGB"))
            pv = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device="cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                out = vision(pixel_values=pv, output_hidden_states=True, return_dict=True)
                hs = out.hidden_states
                sel = torch.stack([hs[li] for li in VISION_SELECTED_LAYERS], dim=1).to(torch.float16).cpu().numpy()
                pooled = (out.pooler_output if out.pooler_output is not None else hs[-1].mean(dim=1)).to(torch.float16).cpu().numpy()

            end = start + len(batch_items)
            ml_arr[start:end] = sel
            pool_arr[start:end] = pooled
            for offset, it in enumerate(batch_items):
                pid_to_idx[str(it["pid"])] = start + offset

        ml_arr.flush()
        pool_arr.flush()
        with open(idx_path, "w", encoding="utf-8") as f:
            json.dump(pid_to_idx, f)
        print(f"  -> 已保存 {ml_path.name} {ml_arr.shape} ({ml_path.stat().st_size / 1024**3:.2f} GB)")

    del vision
    torch.cuda.empty_cache()
    print("[Step 5] SigLIP2 多层视觉特征缓存全部完成！")


def main() -> None:
    parser = argparse.ArgumentParser(description="Anime-MiniVLM 数据准备全管线")
    parser.add_argument("--all", action="store_true", help="按顺序执行全部 5 步")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--filter", action="store_true")
    parser.add_argument("--translate", action="store_true")
    parser.add_argument("--multitask", action="store_true")
    parser.add_argument("--features", action="store_true")
    parser.add_argument("--num-chunks", type=int, default=28, help="下载 AnimeOmni 的分片数（每片 ~500 张）")
    parser.add_argument("--target-total", type=int, default=TARGET_TOTAL_SAMPLES)
    parser.add_argument("--mirror", action="store_true", help="使用 hf-mirror.com 加速下载")
    args = parser.parse_args()

    if args.all or args.download:
        step1_download_raw(num_chunks=args.num_chunks, use_mirror=args.mirror)
    if args.all or args.filter:
        step2_filter_and_split(target_total=args.target_total)
    if args.all or args.translate:
        step3_translate_captions_zh()
    if args.all or args.multitask:
        step4_build_multitask_jsonl()
    if args.all or args.features:
        step5_extract_siglip2_features()


if __name__ == "__main__":
    main()
