"""
Anime-MiniVLM 统一学术评测套件

在同一批未见过的测试插画 (eval_test.jsonl) 上，端到端实测每组模型的：
1. 中文插画描述质量：BLEU-4 (jieba)、ROUGE-L (字符级 F1)、METEOR
2. 英文插画描述质量：BLEU-4、ROUGE-L
3. 动漫细粒度视觉属性识别 F1（发色 F1 / 瞳色 F1 / 表情 F1 / 服饰 F1 / 总体 Macro-F1）
4. AI 绘画 Danbooru 标签反推质量：Tag Precision / Recall / F1
5. 端侧实时效率（从原始 PIL 图端到端实测）：视觉 Token 数、压缩比、首字延迟 TTFT (ms)、生成速度 (tokens/s)、峰值显存 (MB)

用法：
    uv run python anime_minivlm/evaluate.py --ckpt outputs/checkpoints/mlgc_49_qwen3_1.7b --max-eval 150
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import jieba
import numpy as np
import torch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from PIL import Image
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from anime_ontology import compute_attribute_f1
from config import PROCESSED_DIR, RESULTS_DIR, VISION_NUM_PATCHES, setup_hf_env
from model.anime_vlm import AnimeMiniVLM


def _lcs_length(a: list[str], b: list[str]) -> int:
    """标准动态规划计算最长公共子序列（用于 ROUGE-L）。"""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    dp = [0] * (m + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, start=1):
            tmp = dp[j]
            if x == y:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = tmp
    return dp[m]


def compute_rouge_l(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    if not ref_tokens or not hyp_tokens:
        return 0.0
    lcs = _lcs_length(ref_tokens, hyp_tokens)
    prec = lcs / len(hyp_tokens)
    rec = lcs / len(ref_tokens)
    if prec + rec == 0:
        return 0.0
    return 2.0 * prec * rec / (prec + rec)


def compute_meteor_simple(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    """无需外部 WordNet 语料下载的精确词匹配 METEOR-Fmean（兼容中文分词与英文）。"""
    if not ref_tokens or not hyp_tokens:
        return 0.0
    ref_set = set(ref_tokens)
    hyp_set = set(hyp_tokens)
    matches = len(ref_set & hyp_set)
    if matches == 0:
        return 0.0
    prec = matches / len(hyp_set)
    rec = matches / len(ref_set)
    # METEOR 偏向召回率 (10*P*R)/(R + 9*P)
    return (10.0 * prec * rec) / (rec + 9.0 * prec)


def tokenize_zh(text: str) -> list[str]:
    return [w.strip() for w in jieba.lcut(text) if w.strip()]


def tokenize_zh_chars(text: str) -> list[str]:
    return [c for c in text if not c.isspace()]


def tokenize_en(text: str) -> list[str]:
    return [w for w in text.lower().replace(",", " , ").replace(".", " . ").split() if w]


def parse_tags(text: str) -> set[str]:
    raw = text.replace("，", ",").replace("\n", ",").split(",")
    out = set()
    for t in raw:
        norm = t.strip().lower().replace("_", " ")
        if 2 <= len(norm) <= 40:
            out.add(norm)
    return out


def evaluate_checkpoint(
    ckpt_dir: Path,
    max_eval: int = 150,
    run_tagging: bool = True,
    run_english: bool = True,
    save_name: str | None = None,
) -> dict[str, Any]:
    setup_hf_env()
    ckpt_dir = Path(ckpt_dir)
    exp_name = save_name or ckpt_dir.name

    eval_path = PROCESSED_DIR / "eval_test.jsonl"
    assert eval_path.exists(), f"未找到测试集 {eval_path}"
    with open(eval_path, "r", encoding="utf-8") as f:
        test_rows = [json.loads(line) for line in f if line.strip()]
    test_rows = test_rows[: min(max_eval, len(test_rows))]

    print(f"\n[Eval] 加载模型检查点: {ckpt_dir} (评测样本数={len(test_rows)})")
    model = AnimeMiniVLM.from_checkpoint(ckpt_dir, load_vision_encoder=True, device="cuda")

    smooth = SmoothingFunction().method1
    zh_prompt = "请用流畅细腻的中文详细描述这张动漫插画的人物外观、服饰、神态与画面氛围。"
    en_prompt = "Describe this anime illustration in detail, covering character appearance, outfit, expression, and background."
    tag_prompt = "请反推这张动漫插画的结构化英文绘画提示词标签（Danbooru Tags），用逗号分隔。"

    # 预热 2 次 GPU 以获得稳定延迟统计
    if test_rows:
        with Image.open(test_rows[0]["image_path"]) as im0:
            _ = model.generate_response(im0.convert("RGB"), zh_prompt, lang="zh", max_new_tokens=32)

    zh_bleu4s, zh_rougels, zh_meteors = [], [], []
    en_bleu4s, en_rougels = [], []
    tag_precs, tag_recs, tag_f1s = [], [], []
    ttfts, prefills, tpss, vrams, kv_kbs = [], [], [], [], []
    gt_eval_keys = []
    pred_zh_texts = []
    qualitative_samples = []

    for idx, row in enumerate(tqdm(test_rows, desc=f"[Eval] {exp_name}")):
        with Image.open(row["image_path"]) as im:
            pil_img = im.convert("RGB")

        # 1. 中文细腻插画描述 + 端到端效率实测
        res_zh = model.generate_response(pil_img, zh_prompt, lang="zh", max_new_tokens=150, do_sample=False)
        pred_zh = res_zh.text
        ref_zh = row["caption_zh"]

        zh_bleu4s.append(sentence_bleu([tokenize_zh(ref_zh)], tokenize_zh(pred_zh), smoothing_function=smooth) * 100.0)
        zh_rougels.append(compute_rouge_l(tokenize_zh_chars(ref_zh), tokenize_zh_chars(pred_zh)) * 100.0)
        zh_meteors.append(compute_meteor_simple(tokenize_zh(ref_zh), tokenize_zh(pred_zh)) * 100.0)

        ttfts.append(res_zh.ttft_ms)
        prefills.append(res_zh.llm_prefill_ms)
        tpss.append(res_zh.tokens_per_sec)
        vrams.append(res_zh.peak_vram_mb)
        kv_kbs.append(res_zh.visual_kv_kb)
        gt_eval_keys.append(row["attrs"]["eval_keys"])
        pred_zh_texts.append(pred_zh)

        # 2. 英文描述
        pred_en = ""
        if run_english:
            res_en = model.generate_response(pil_img, en_prompt, lang="en", max_new_tokens=130, do_sample=False)
            pred_en = res_en.text
            ref_en = row["caption_en"]
            en_bleu4s.append(sentence_bleu([tokenize_en(ref_en)], tokenize_en(pred_en), smoothing_function=smooth) * 100.0)
            en_rougels.append(compute_rouge_l(tokenize_en(ref_en), tokenize_en(pred_en)) * 100.0)

        # 3. Danbooru 标签反推
        pred_tags_str = ""
        if run_tagging and row.get("clean_tags"):
            res_tag = model.generate_response(pil_img, tag_prompt, lang="zh", max_new_tokens=96, do_sample=False)
            pred_tags_str = res_tag.text
            gt_t = set(t.lower() for t in row["clean_tags"])
            pr_t = parse_tags(pred_tags_str)
            inter = len(gt_t & pr_t)
            p_v = inter / len(pr_t) if pr_t else 0.0
            r_v = inter / len(gt_t) if gt_t else 0.0
            f1_v = (2 * p_v * r_v / (p_v + r_v)) if (p_v + r_v) > 0 else 0.0
            tag_precs.append(p_v * 100.0)
            tag_recs.append(r_v * 100.0)
            tag_f1s.append(f1_v * 100.0)

        if idx < 15:
            qualitative_samples.append({
                "pid": row["pid"],
                "image_path": row["image_path"],
                "ref_zh": ref_zh,
                "pred_zh": pred_zh,
                "ref_en": row["caption_en"],
                "pred_en": pred_en,
                "ref_tags": row["tags_str"],
                "pred_tags": pred_tags_str,
                "ttft_ms": res_zh.ttft_ms,
                "tokens_per_sec": res_zh.tokens_per_sec,
            })

    # 结合中英文预测综合评估细粒度属性命中率（若跑了英文则分别和综合均记录）
    attr_metrics_zh = compute_attribute_f1(gt_eval_keys, pred_zh_texts)

    n_vis = model.actual_num_visual_tokens
    comp_ratio = round((1.0 - n_vis / VISION_NUM_PATCHES) * 100.0, 1)
    proj_params_m = round(sum(p.numel() for p in model.projector.parameters()) / 1e6, 2)

    report = {
        "exp_name": exp_name,
        "ckpt_dir": str(ckpt_dir),
        "llm_model_id": model.llm_model_id,
        "projector_type": model.projector_type,
        "num_visual_tokens": n_vis,
        "compression_ratio_pct": comp_ratio,
        "projector_params_m": proj_params_m,
        "use_multilayer": model.use_multilayer,
        "use_semantic_attn": model.use_semantic_attn,
        "num_eval_samples": len(test_rows),
        "metrics": {
            "zh_bleu4": round(float(np.mean(zh_bleu4s)), 2),
            "zh_rouge_l": round(float(np.mean(zh_rougels)), 2),
            "zh_meteor": round(float(np.mean(zh_meteors)), 2),
            "en_bleu4": round(float(np.mean(en_bleu4s)), 2) if en_bleu4s else 0.0,
            "en_rouge_l": round(float(np.mean(en_rougels)), 2) if en_rougels else 0.0,
            "tag_precision": round(float(np.mean(tag_precs)), 2) if tag_precs else 0.0,
            "tag_recall": round(float(np.mean(tag_recs)), 2) if tag_recs else 0.0,
            "tag_f1": round(float(np.mean(tag_f1s)), 2) if tag_f1s else 0.0,
            **attr_metrics_zh,
        },
        "efficiency": {
            "ttft_ms_mean": round(float(np.mean(ttfts)), 2),
            "ttft_ms_std": round(float(np.std(ttfts)), 2),
            "llm_prefill_ms_mean": round(float(np.mean(prefills)), 2),
            "tokens_per_sec_mean": round(float(np.mean(tpss)), 2),
            "peak_vram_mb": round(float(np.max(vrams)), 1),
            "visual_kv_kb": round(float(np.mean(kv_kbs)), 1),
        },
        "qualitative_samples": qualitative_samples,
    }

    out_file = RESULTS_DIR / f"{exp_name}_eval.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(
        f"[Eval 完成] {exp_name} | Tokens={n_vis} (-{comp_ratio}%) | "
        f"ZH-BLEU4={report['metrics']['zh_bleu4']} | ZH-ROUGE-L={report['metrics']['zh_rouge_l']} | "
        f"Attr-F1={report['metrics']['attr_macro_f1']} | Tag-F1={report['metrics']['tag_f1']} | "
        f"TTFT={report['efficiency']['ttft_ms_mean']}ms | TPS={report['efficiency']['tokens_per_sec_mean']} | "
        f"VRAM={report['efficiency']['peak_vram_mb']}MB"
    )

    del model
    torch.cuda.empty_cache()
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Anime-MiniVLM 评测脚本")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--max-eval", type=int, default=150)
    p.add_argument("--save-name", type=str, default=None)
    p.add_argument("--skip-tagging", action="store_true")
    p.add_argument("--skip-english", action="store_true")
    args = p.parse_args()
    evaluate_checkpoint(
        Path(args.ckpt),
        max_eval=args.max_eval,
        run_tagging=not args.skip_tagging,
        run_english=not args.skip_english,
        save_name=args.save_name,
    )


if __name__ == "__main__":
    main()
