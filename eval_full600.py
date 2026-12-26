"""
Anime-MiniVLM 全量 600 张未见测试集高速评测与等价性门禁工具

特性：
1. 等价性门禁与测速模式 (--mode gate)：
   在 40 张测试图上对比「原 evaluate.py 单图 PIL 端到端贪心解码」与「预缓存特征零填充批量贪心解码」
   在不同 batch_size 下的文本一致率、指标偏差、实际耗时与峰值显存。
2. 全量 600 图统一评测模式 (--mode eval)：
   对全部 600 张未见测试图执行三任务（中文描述 / 英文描述 / Danbooru 标签反推）批量贪心解码，
   落盘全部 600 条逐样本预测、逐图指标与四维属性逐图 (tp, fp, fn) 计数，供整图配对 Bootstrap
   与 2×2 因子交互效应分析直接复用；同时在相同条件下补充 20 图单样本 PIL 端到端稳态中位数测速。
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from PIL import Image
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from anime_ontology import compute_attribute_f1, extract_predicted_eval_keys
from config import (
    CKPT_DIR,
    FEATURE_CACHE_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    VISION_NUM_PATCHES,
    setup_hf_env,
)
from evaluate import (
    compute_meteor_simple,
    compute_rouge_l,
    parse_tags,
    tokenize_en,
    tokenize_zh,
    tokenize_zh_chars,
)
from model.anime_vlm import AnimeMiniVLM, build_chat_prompt

FULL600_DIR = RESULTS_DIR / "full600"
FULL600_DIR.mkdir(parents=True, exist_ok=True)

ZH_PROMPT = "请用流畅细腻的中文详细描述这张动漫插画的人物外观、服饰、神态与画面氛围。"
EN_PROMPT = "Describe this anime illustration in detail, covering character appearance, outfit, expression, and background."
TAG_PROMPT = "请反推这张动漫插画的结构化英文绘画提示词标签（Danbooru Tags），用逗号分隔。"

ATTR_DIMS = ("hair_color", "eye_color", "expression", "outfit")


def load_test_rows_and_features() -> tuple[list[dict[str, Any]], np.ndarray, dict[str, int]]:
    eval_path = PROCESSED_DIR / "eval_test.jsonl"
    assert eval_path.exists(), f"未找到测试集 {eval_path}"
    with open(eval_path, "r", encoding="utf-8") as f:
        test_rows = [json.loads(line) for line in f if line.strip()]

    ml_path = FEATURE_CACHE_DIR / "multilayer_test.npy"
    idx_path = FEATURE_CACHE_DIR / "index_test.json"
    assert ml_path.exists() and idx_path.exists(), f"未找到预缓存测试特征 {ml_path}"
    feats = np.load(str(ml_path), mmap_mode="r")
    with open(idx_path, "r", encoding="utf-8") as f:
        pid_to_idx: dict[str, int] = json.load(f)
    return test_rows, feats, pid_to_idx


def _decode_clean(tokenizer, ids: list[int]) -> str:
    text = tokenizer.decode(ids, skip_special_tokens=True).strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    return text


@torch.no_grad()
def generate_batch_greedy(
    model: AnimeMiniVLM,
    vis_feats_batch: torch.Tensor,
    user_text: str,
    lang: str,
    max_new_tokens: int,
    repetition_penalty: float = 1.12,
) -> tuple[list[str], list[int]]:
    """
    零 Padding 等长批量贪心解码：
    由于同一任务所有样本共享完全相同的系统+用户 Prompt 且视觉 Token 数 K 恒定，
    拼接后的 [pre_emb, vis_emb, suf_emb] 在批内完全等长，无需任何左/右填充或位置偏移修正，
    并严格复现 generate_response 的 64-token 滑动窗 repetition_penalty=1.12 与 EOS 停止规则。
    """
    model.eval()
    device = next(model.projector.parameters()).device
    bsz = vis_feats_batch.size(0)

    vis = vis_feats_batch.to(device=device, dtype=model.torch_dtype, non_blocking=True)
    proj_out = model.project_visual_features(vis, return_aux=False)
    v_emb = proj_out.visual_embeds  # (B, K, D)

    prompt_str = build_chat_prompt(
        model.tokenizer,
        user_text=user_text,
        lang=lang,
        history=None,
        include_image_in_first_turn=True,
    )
    pre_ids, suf_ids = model._split_prompt_around_image(prompt_str)
    pre_emb = model._embed_text_ids(pre_ids.to(device)).unsqueeze(0).expand(bsz, -1, -1)
    suf_emb = model._embed_text_ids(suf_ids.to(device)).unsqueeze(0).expand(bsz, -1, -1)
    inputs_embeds = torch.cat([pre_emb, v_emb, suf_emb], dim=1)

    eos_ids = {model.tokenizer.eos_token_id}
    im_end = model.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
    pad_tok_id = model.tokenizer.eos_token_id

    base_llm = model.llm
    prev_use_cache = getattr(base_llm.config, "use_cache", True)
    base_llm.config.use_cache = True

    out = model.llm(inputs_embeds=inputs_embeds, use_cache=True, return_dict=True)
    past_key_values = out.past_key_values
    logits = out.logits[:, -1, :]  # (B, V)

    gen_ids: list[list[int]] = [[] for _ in range(bsz)]
    active = [True] * bsz

    def _pick_next(step_logits: torch.Tensor) -> list[int]:
        if repetition_penalty > 1.0:
            step_logits = step_logits.clone()
            for bi in range(bsz):
                if active[bi] and gen_ids[bi]:
                    uniq = list(set(gen_ids[bi][-64:]))
                    sc = step_logits[bi, uniq]
                    step_logits[bi, uniq] = torch.where(
                        sc < 0, sc * repetition_penalty, sc / repetition_penalty
                    )
        toks = torch.argmax(step_logits, dim=-1).tolist()
        return toks

    next_toks = _pick_next(logits)

    for _ in range(max_new_tokens):
        feed_toks = []
        any_active = False
        for bi in range(bsz):
            if active[bi]:
                nt = next_toks[bi]
                if nt in eos_ids:
                    active[bi] = False
                    feed_toks.append(pad_tok_id)
                else:
                    gen_ids[bi].append(nt)
                    feed_toks.append(nt)
                    any_active = True
            else:
                feed_toks.append(pad_tok_id)
        if not any_active:
            break

        tok_tensor = torch.tensor(feed_toks, dtype=torch.long, device=device).unsqueeze(1)
        tok_emb = model._embed_text_ids(tok_tensor)
        step_out = model.llm(
            inputs_embeds=tok_emb,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        past_key_values = step_out.past_key_values
        next_toks = _pick_next(step_out.logits[:, -1, :])

    base_llm.config.use_cache = prev_use_cache
    texts = [_decode_clean(model.tokenizer, ids) for ids in gen_ids]
    lengths = [len(ids) for ids in gen_ids]
    return texts, lengths


def score_predictions(
    test_rows: list[dict[str, Any]],
    pred_zh_list: list[str],
    pred_en_list: list[str],
    pred_tag_list: list[str],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """统一计算汇总指标与逐图指标（含每图四维属性 tp/fp/fn 以便整图 Bootstrap）。"""
    smooth = SmoothingFunction().method1
    zh_bleu4s, zh_rougels, zh_meteors = [], [], []
    en_bleu4s, en_rougels = [], []
    tag_precs, tag_recs, tag_f1s = [], [], []
    gt_eval_keys = []
    per_sample: list[dict[str, Any]] = []

    for row, p_zh, p_en, p_tag in zip(test_rows, pred_zh_list, pred_en_list, pred_tag_list):
        ref_zh = row["caption_zh"]
        ref_en = row["caption_en"]
        gt_keys = row["attrs"]["eval_keys"]
        gt_eval_keys.append(gt_keys)

        zb = sentence_bleu([tokenize_zh(ref_zh)], tokenize_zh(p_zh), smoothing_function=smooth) * 100.0
        zr = compute_rouge_l(tokenize_zh_chars(ref_zh), tokenize_zh_chars(p_zh)) * 100.0
        zm = compute_meteor_simple(tokenize_zh(ref_zh), tokenize_zh(p_zh)) * 100.0
        eb = sentence_bleu([tokenize_en(ref_en)], tokenize_en(p_en), smoothing_function=smooth) * 100.0
        er = compute_rouge_l(tokenize_en(ref_en), tokenize_en(p_en)) * 100.0

        zh_bleu4s.append(zb)
        zh_rougels.append(zr)
        zh_meteors.append(zm)
        en_bleu4s.append(eb)
        en_rougels.append(er)

        # Tag-F1（严格复现 evaluate.py 规则）
        tp_v = tr_v = tf1_v = None
        if row.get("clean_tags"):
            gt_t = {t.lower() for t in row["clean_tags"]}
            pr_t = parse_tags(p_tag)
            inter = len(gt_t & pr_t)
            p_v = inter / len(pr_t) if pr_t else 0.0
            r_v = inter / len(gt_t) if gt_t else 0.0
            f1_v = (2.0 * p_v * r_v / (p_v + r_v)) if (p_v + r_v) > 0 else 0.0
            tp_v, tr_v, tf1_v = p_v * 100.0, r_v * 100.0, f1_v * 100.0
            tag_precs.append(tp_v)
            tag_recs.append(tr_v)
            tag_f1s.append(tf1_v)

        # 逐图四维属性 TP/FP/FN（与 anime_ontology.compute_attribute_f1 逐样本完全一致）
        pred_keys = extract_predicted_eval_keys(p_zh)
        attr_counts: dict[str, list[int]] = {}
        for dim in ATTR_DIMS:
            g_set = set(gt_keys.get(dim, []))
            p_set = pred_keys[dim]
            if not g_set:
                attr_counts[dim] = [0, 0, 0]
            else:
                attr_counts[dim] = [
                    len(g_set & p_set),
                    len(p_set - g_set),
                    len(g_set - p_set),
                ]

        per_sample.append({
            "pid": str(row["pid"]),
            "zh_bleu4": round(zb, 4),
            "zh_rouge_l": round(zr, 4),
            "zh_meteor": round(zm, 4),
            "en_bleu4": round(eb, 4),
            "en_rouge_l": round(er, 4),
            "tag_precision": round(tp_v, 4) if tp_v is not None else None,
            "tag_recall": round(tr_v, 4) if tr_v is not None else None,
            "tag_f1": round(tf1_v, 4) if tf1_v is not None else None,
            "attr_counts": attr_counts,
            "pred_zh": p_zh,
            "pred_en": p_en,
            "pred_tags": p_tag,
        })

    attr_metrics = compute_attribute_f1(gt_eval_keys, pred_zh_list)
    metrics = {
        "zh_bleu4": round(float(np.mean(zh_bleu4s)), 2),
        "zh_rouge_l": round(float(np.mean(zh_rougels)), 2),
        "zh_meteor": round(float(np.mean(zh_meteors)), 2),
        "en_bleu4": round(float(np.mean(en_bleu4s)), 2),
        "en_rouge_l": round(float(np.mean(en_rougels)), 2),
        "tag_precision": round(float(np.mean(tag_precs)), 2) if tag_precs else 0.0,
        "tag_recall": round(float(np.mean(tag_recs)), 2) if tag_recs else 0.0,
        "tag_f1": round(float(np.mean(tag_f1s)), 2) if tag_f1s else 0.0,
        **attr_metrics,
    }
    return metrics, per_sample


def run_batched_tasks(
    model: AnimeMiniVLM,
    test_rows: list[dict[str, Any]],
    feats_mmap: np.ndarray,
    pid_to_idx: dict[str, int],
    batch_size: int,
    desc: str = "",
) -> tuple[list[str], list[str], list[str], dict[str, Any]]:
    n = len(test_rows)
    pred_zh: list[str] = []
    pred_en: list[str] = []
    pred_tag: list[str] = []
    total_gen_tokens = 0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    for start in tqdm(range(0, n, batch_size), desc=desc or f"bs={batch_size}"):
        chunk = test_rows[start : start + batch_size]
        idxs = [pid_to_idx[str(r["pid"])] for r in chunk]
        vis_np = np.stack([feats_mmap[i] for i in idxs], axis=0)  # (B, 3, 196, 768) fp16
        vis_t = torch.from_numpy(vis_np)

        zh_t, zh_l = generate_batch_greedy(model, vis_t, ZH_PROMPT, "zh", max_new_tokens=150)
        en_t, en_l = generate_batch_greedy(model, vis_t, EN_PROMPT, "en", max_new_tokens=130)
        tg_t, tg_l = generate_batch_greedy(model, vis_t, TAG_PROMPT, "zh", max_new_tokens=96)

        pred_zh.extend(zh_t)
        pred_en.extend(en_t)
        pred_tag.extend(tg_t)
        total_gen_tokens += sum(zh_l) + sum(en_l) + sum(tg_l)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_vram = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    else:
        peak_vram = 0.0
    elapsed = time.perf_counter() - t0
    stats = {
        "batch_size": batch_size,
        "num_images": n,
        "elapsed_sec": round(elapsed, 2),
        "sec_per_image": round(elapsed / max(1, n), 3),
        "est_600_min": round((elapsed / max(1, n)) * 600.0 / 60.0, 2),
        "total_gen_tokens": total_gen_tokens,
        "agg_tokens_per_sec": round(total_gen_tokens / max(1e-4, elapsed), 1),
        "peak_vram_mb": round(peak_vram, 1),
    }
    return pred_zh, pred_en, pred_tag, stats


def probe_single_image_efficiency(
    ckpt_dir: Path,
    test_rows: list[dict[str, Any]],
    n_probe: int = 20,
    n_warmup: int = 2,
) -> dict[str, Any]:
    """在统一条件下加载视觉编码器，对前 n_probe 张原始 PIL 图测单样本端到端中位数效率。"""
    model = AnimeMiniVLM.from_checkpoint(ckpt_dir, load_vision_encoder=True, device="cuda")
    probe_rows = test_rows[: min(n_probe, len(test_rows))]

    for w_row in probe_rows[:n_warmup]:
        with Image.open(w_row["image_path"]) as im:
            _ = model.generate_response(im.convert("RGB"), ZH_PROMPT, lang="zh", max_new_tokens=32, do_sample=False)

    ttfts, prefills, tpss, vrams, kv_kbs = [], [], [], [], []
    for row in probe_rows:
        with Image.open(row["image_path"]) as im:
            res = model.generate_response(im.convert("RGB"), ZH_PROMPT, lang="zh", max_new_tokens=150, do_sample=False)
        ttfts.append(res.ttft_ms)
        prefills.append(res.llm_prefill_ms)
        tpss.append(res.tokens_per_sec)
        vrams.append(res.peak_vram_mb)
        kv_kbs.append(res.visual_kv_kb)

    out = {
        "n_probe": len(probe_rows),
        "ttft_ms_median": round(float(np.median(ttfts)), 2),
        "ttft_ms_mean": round(float(np.mean(ttfts)), 2),
        "ttft_ms_std": round(float(np.std(ttfts)), 2),
        "llm_prefill_ms_median": round(float(np.median(prefills)), 2),
        "tokens_per_sec_median": round(float(np.median(tpss)), 2),
        "tokens_per_sec_mean": round(float(np.mean(tpss)), 2),
        "peak_vram_mb": round(float(np.max(vrams)), 1),
        "visual_kv_kb": round(float(np.mean(kv_kbs)), 1),
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_gate(n_gate: int = 40) -> None:
    """
    Step 1 门禁测试：
    在 n_gate=40 张测试图上验证 exp1_mlgc_49 (49T) 与 exp1_mlp_196 (196T)：
      1. 对比 bs=1 PIL 端到端 vs 预缓存批量解码的文本精确一致率、编辑相似度与核心指标偏差；
      2. 实测多个 batch_size 的真实耗时、吞吐与峰值显存，据此推算 8 模型 600 图精确总时长。
    """
    setup_hf_env()
    test_rows, feats_mmap, pid_to_idx = load_test_rows_and_features()
    # 均匀覆盖整个 600 图测试集，避免只测前 40 张造成分布偏差
    step = max(1, len(test_rows) // n_gate)
    gate_rows = [test_rows[i * step] for i in range(n_gate)]

    gate_plan = [
        ("exp1_mlgc_49", CKPT_DIR / "exp1_mlgc_49", [8, 16, 24]),
        ("exp1_mlp_196", CKPT_DIR / "exp1_mlp_196", [4, 8, 12]),
    ]

    summary: dict[str, Any] = {"n_gate": n_gate, "models": {}}

    for name, ckpt_dir, batch_sizes in gate_plan:
        print("\n" + "=" * 76)
        print(f"[Gate] 模型: {name} | 样本数: {n_gate} | 待测 BS: {batch_sizes}")
        print("=" * 76)

        # A. 参考基线：原 evaluate.py 单图 PIL 端到端
        model_pil = AnimeMiniVLM.from_checkpoint(ckpt_dir, load_vision_encoder=True, device="cuda")
        with Image.open(gate_rows[0]["image_path"]) as im0:
            _ = model_pil.generate_response(im0.convert("RGB"), ZH_PROMPT, lang="zh", max_new_tokens=32, do_sample=False)

        ref_zh, ref_en, ref_tag = [], [], []
        t_ref = time.perf_counter()
        for r in tqdm(gate_rows, desc=f"[Gate-PIL bs=1] {name}"):
            with Image.open(r["image_path"]) as im:
                pil_img = im.convert("RGB")
            ref_zh.append(model_pil.generate_response(pil_img, ZH_PROMPT, lang="zh", max_new_tokens=150, do_sample=False).text)
            ref_en.append(model_pil.generate_response(pil_img, EN_PROMPT, lang="en", max_new_tokens=130, do_sample=False).text)
            ref_tag.append(model_pil.generate_response(pil_img, TAG_PROMPT, lang="zh", max_new_tokens=96, do_sample=False).text)
        ref_sec = time.perf_counter() - t_ref
        ref_metrics, _ = score_predictions(gate_rows, ref_zh, ref_en, ref_tag)
        print(f"  [PIL bs=1] 耗时={ref_sec:.1f}s (预计600图={ref_sec/n_gate*600/60:.1f}min) | "
              f"ZH-RL={ref_metrics['zh_rouge_l']} EN-RL={ref_metrics['en_rouge_l']} "
              f"Attr-F1={ref_metrics['attr_macro_f1']} Tag-F1={ref_metrics['tag_f1']}")

        del model_pil
        gc.collect()
        torch.cuda.empty_cache()

        # B. 预缓存批量解码各 BS 对比
        model_batch = AnimeMiniVLM.from_checkpoint(ckpt_dir, load_vision_encoder=False, device="cuda")
        bs_results = []
        for bs in batch_sizes:
            try:
                p_zh, p_en, p_tag, st = run_batched_tasks(
                    model_batch, gate_rows, feats_mmap, pid_to_idx, batch_size=bs, desc=f"[Gate-Batch bs={bs}] {name}"
                )
                m, _ = score_predictions(gate_rows, p_zh, p_en, p_tag)
                exact_zh = sum(a == b for a, b in zip(ref_zh, p_zh)) / n_gate * 100.0
                exact_en = sum(a == b for a, b in zip(ref_en, p_en)) / n_gate * 100.0
                exact_tg = sum(a == b for a, b in zip(ref_tag, p_tag)) / n_gate * 100.0
                deltas = {
                    "zh_rouge_l": round(m["zh_rouge_l"] - ref_metrics["zh_rouge_l"], 2),
                    "en_rouge_l": round(m["en_rouge_l"] - ref_metrics["en_rouge_l"], 2),
                    "attr_macro_f1": round(m["attr_macro_f1"] - ref_metrics["attr_macro_f1"], 2),
                    "tag_f1": round(m["tag_f1"] - ref_metrics["tag_f1"], 2),
                }
                rec = {
                    "batch_size": bs,
                    "stats": st,
                    "speedup_vs_pil_bs1": round(ref_sec / max(1e-4, st["elapsed_sec"]), 2),
                    "exact_match_pct": {
                        "zh": round(exact_zh, 1),
                        "en": round(exact_en, 1),
                        "tag": round(exact_tg, 1),
                    },
                    "metrics": m,
                    "delta_vs_pil_bs1": deltas,
                }
                bs_results.append(rec)
                print(
                    f"  [Batch bs={bs:2d}] 耗时={st['elapsed_sec']:5.1f}s (预计600图={st['est_600_min']:4.1f}min, "
                    f"{rec['speedup_vs_pil_bs1']}×) | VRAM={st['peak_vram_mb']:.0f}MB | "
                    f"精确一致(zh/en/tag)={exact_zh:.1f}%/{exact_en:.1f}%/{exact_tg:.1f}% | "
                    f"指标差(ZH/EN/Attr/Tag)={deltas['zh_rouge_l']:+.2f}/{deltas['en_rouge_l']:+.2f}/"
                    f"{deltas['attr_macro_f1']:+.2f}/{deltas['tag_f1']:+.2f}"
                )
            except torch.cuda.OutOfMemoryError:
                print(f"  [Batch bs={bs:2d}] OOM!")
                bs_results.append({"batch_size": bs, "oom": True})
                torch.cuda.empty_cache()

        del model_batch
        gc.collect()
        torch.cuda.empty_cache()

        summary["models"][name] = {
            "pil_bs1_sec": round(ref_sec, 2),
            "pil_bs1_est_600_min": round(ref_sec / n_gate * 600.0 / 60.0, 2),
            "pil_bs1_metrics": ref_metrics,
            "batched": bs_results,
        }

    out_path = FULL600_DIR / "gate_benchmark_40.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Gate 完成] 详细门禁报告已保存: {out_path}")


def run_eval_full600(
    ckpt_dir: Path,
    save_name: str,
    batch_size: int,
    max_eval: int = 600,
    probe_n: int = 20,
    force: bool = False,
) -> Path:
    setup_hf_env()
    out_path = FULL600_DIR / f"{save_name}_eval600.json"
    if out_path.exists() and not force:
        print(f"[跳过已完成] {save_name} -> {out_path}")
        return out_path

    test_rows, feats_mmap, pid_to_idx = load_test_rows_and_features()
    test_rows = test_rows[: min(max_eval, len(test_rows))]

    print(f"\n[Full600] 开始评测: {save_name} ({ckpt_dir}) | N={len(test_rows)} | bs={batch_size}")
    model = AnimeMiniVLM.from_checkpoint(ckpt_dir, load_vision_encoder=False, device="cuda")

    n_vis = model.actual_num_visual_tokens
    comp_ratio = round((1.0 - n_vis / VISION_NUM_PATCHES) * 100.0, 1)
    proj_params = sum(p.numel() for p in model.projector.parameters())
    meta_info = {
        "llm_model_id": model.llm_model_id,
        "projector_type": model.projector_type,
        "num_visual_tokens": n_vis,
        "compression_ratio_pct": comp_ratio,
        "projector_params": proj_params,
        "projector_params_m": round(proj_params / 1e6, 2),
        "use_multilayer": model.use_multilayer,
        "use_semantic_attn": model.use_semantic_attn,
    }

    pred_zh, pred_en, pred_tag, batch_stats = run_batched_tasks(
        model, test_rows, feats_mmap, pid_to_idx, batch_size=batch_size, desc=f"[Full600] {save_name}"
    )
    metrics, per_sample = score_predictions(test_rows, pred_zh, pred_en, pred_tag)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    eff = probe_single_image_efficiency(ckpt_dir, test_rows, n_probe=probe_n) if probe_n > 0 else {}

    report = {
        "exp_name": save_name,
        "ckpt_dir": str(ckpt_dir),
        "num_eval_samples": len(test_rows),
        **meta_info,
        "metrics": metrics,
        "batch_eval_stats": batch_stats,
        "efficiency_single_pil": eff,
        "per_sample": per_sample,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[Full600 完成] {save_name} | N={len(test_rows)} | "
        f"ZH-RL={metrics['zh_rouge_l']:.2f} EN-RL={metrics['en_rouge_l']:.2f} "
        f"Attr-F1={metrics['attr_macro_f1']:.2f} (Hair={metrics['hair_color_f1']:.2f}, Eye={metrics['eye_color_f1']:.2f}, "
        f"Expr={metrics['expression_f1']:.2f}, Out={metrics['outfit_f1']:.2f}) "
        f"Tag-F1={metrics['tag_f1']:.2f} | 批量耗时={batch_stats['elapsed_sec']/60:.2f}min | "
        f"单图TTFT中位={eff.get('ttft_ms_median', '-')}ms TPS中位={eff.get('tokens_per_sec_median', '-')}"
    )
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Anime-MiniVLM 600 张全量评测与等价性门禁脚本")
    p.add_argument("--mode", choices=["gate", "eval"], required=True)
    p.add_argument("--n-gate", type=int, default=40)
    p.add_argument("--ckpt", type=str, default="")
    p.add_argument("--save-name", type=str, default="")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-eval", type=int, default=600)
    p.add_argument("--probe-n", type=int, default=20)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if args.mode == "gate":
        run_gate(n_gate=args.n_gate)
    else:
        assert args.ckpt, "--mode eval 必须提供 --ckpt"
        ckpt_p = Path(args.ckpt)
        save_name = args.save_name or ckpt_p.name
        run_eval_full600(
            ckpt_dir=ckpt_p,
            save_name=save_name,
            batch_size=args.batch_size,
            max_eval=args.max_eval,
            probe_n=args.probe_n,
            force=args.force,
        )


if __name__ == "__main__":
    main()
