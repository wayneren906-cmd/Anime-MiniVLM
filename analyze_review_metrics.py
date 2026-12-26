"""
Anime-MiniVLM 全量 600 张测试集统计分析、2×2 因子交互效应与双路特征响应强度探针

输出：outputs/results/full600/statistical_analysis_600.json 与易读汇总表
包含：
1. 8 组模型全量 N=600 指标与训练/推理开销总表；
2. 整图配对 Bootstrap（B=10,000, seed=42）：按图片索引同步重采样所有任务，
   属性 Macro-F1 在每次重采样内部重新累计四维 TP/FP/FN 计算（零偏估计），
   给出核心模型差值、95% 置信区间、双侧 p 值与 Holm-Bonferroni 多重比较校正；
3. 2×2 因子消融主效应（MLVG 主效应、SemAttn 主效应）与交互效应
   I = Y_11 - Y_10 - Y_01 + Y_00 及其配对 Bootstrap 95% 置信区间；
4. 全量 600 张测试图双路特征响应强度分析（||tanh(γ) Z_sem||_2 / ||S||_2 与余弦夹角，
   明确作为辅助响应强度证据，不替代消融因果贡献）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config import CKPT_DIR, FEATURE_CACHE_DIR, PROCESSED_DIR, RESULTS_DIR
from model.projectors import build_projector

FULL600_DIR = RESULTS_DIR / "full600"
ATTR_DIMS = ("hair_color", "eye_color", "expression", "outfit")
MEAN_METRICS = ("zh_rouge_l", "en_rouge_l", "bilingual_rouge_l", "zh_bleu4", "zh_meteor", "tag_f1")
ALL_METRICS = (
    "zh_rouge_l",
    "en_rouge_l",
    "bilingual_rouge_l",
    "attr_macro_f1",
    "hair_color_f1",
    "eye_color_f1",
    "expression_f1",
    "outfit_f1",
    "tag_f1",
)

MODEL_ORDER = [
    "exp1_linear_196",
    "exp1_mlp_196",
    "exp1_perceiver_49",
    "exp1_pixelshuffle_49",
    "exp3_mlgc_49_stage1_only",
    "exp3_mlgc_49_single_layer",
    "exp3_mlgc_49_no_sem_attn",
    "exp1_mlgc_49",
]


def load_full600_reports() -> dict[str, dict[str, Any]]:
    reps = {}
    for name in MODEL_ORDER:
        p = FULL600_DIR / f"{name}_eval600.json"
        assert p.exists(), f"缺少全量评测文件: {p}"
        reps[name] = json.loads(p.read_text(encoding="utf-8"))
    # 验证全部模型样本顺序与 PID 完全一致
    ref_pids = [s["pid"] for s in reps[MODEL_ORDER[0]]["per_sample"]]
    for name, d in reps.items():
        pids = [s["pid"] for s in d["per_sample"]]
        assert pids == ref_pids, f"模型 {name} 测试集 PID 顺序不一致！"
    return reps


def extract_arrays(rep: dict[str, Any]) -> dict[str, np.ndarray]:
    ps = rep["per_sample"]
    n = len(ps)
    zh_rl = np.array([x["zh_rouge_l"] for x in ps], dtype=np.float64)
    en_rl = np.array([x["en_rouge_l"] for x in ps], dtype=np.float64)
    zh_b4 = np.array([x["zh_bleu4"] for x in ps], dtype=np.float64)
    zh_mt = np.array([x["zh_meteor"] for x in ps], dtype=np.float64)
    tag_f1 = np.array([x["tag_f1"] if x["tag_f1"] is not None else np.nan for x in ps], dtype=np.float64)
    attr_cnt = np.zeros((n, 4, 3), dtype=np.float64)
    for i, x in enumerate(ps):
        for di, dim in enumerate(ATTR_DIMS):
            attr_cnt[i, di, :] = x["attr_counts"][dim]
    return {
        "zh_rouge_l": zh_rl,
        "en_rouge_l": en_rl,
        "bilingual_rouge_l": 0.5 * (zh_rl + en_rl),
        "zh_bleu4": zh_b4,
        "zh_meteor": zh_mt,
        "tag_f1": tag_f1,
        "attr_cnt": attr_cnt,
    }


def compute_boot_distributions(
    arrs: dict[str, np.ndarray],
    boot_idx: np.ndarray,
    chunk_size: int = 1000,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """
    给定整图重采样索引 boot_idx (B, N)，计算点估计与全部 B 次 Bootstrap 分布。
    """
    B, N = boot_idx.shape
    point: dict[str, float] = {}
    dist: dict[str, np.ndarray] = {m: np.empty(B, dtype=np.float64) for m in ALL_METRICS}

    # 点估计
    for m in ("zh_rouge_l", "en_rouge_l", "bilingual_rouge_l"):
        point[m] = float(np.mean(arrs[m]))
    valid_tag = ~np.isnan(arrs["tag_f1"])
    point["tag_f1"] = float(np.nanmean(arrs["tag_f1"]))

    cnt_sum = arrs["attr_cnt"].sum(axis=0)  # (4, 3)
    dim_f1s = []
    for di, dim in enumerate(ATTR_DIMS):
        tp, fp, fn = cnt_sum[di]
        f1 = (2.0 * tp / (2.0 * tp + fp + fn) * 100.0) if (2.0 * tp + fp + fn) > 0 else 0.0
        point[f"{dim}_f1"] = float(f1)
        dim_f1s.append(f1)
    point["attr_macro_f1"] = float(np.mean(dim_f1s))

    # 分块向量化计算 B 次整图 Bootstrap，控制内存占用 < 200 MB
    tag_vals = np.where(valid_tag, arrs["tag_f1"], 0.0)
    tag_mask = valid_tag.astype(np.float64)

    for s in range(0, B, chunk_size):
        e = min(B, s + chunk_size)
        idx = boot_idx[s:e]  # (C, N)
        for m in ("zh_rouge_l", "en_rouge_l", "bilingual_rouge_l"):
            dist[m][s:e] = arrs[m][idx].mean(axis=1)
        t_sum = tag_vals[idx].sum(axis=1)
        t_cnt = np.maximum(1.0, tag_mask[idx].sum(axis=1))
        dist["tag_f1"][s:e] = t_sum / t_cnt

        c_sum = arrs["attr_cnt"][idx].sum(axis=1)  # (C, 4, 3)
        tp = c_sum[:, :, 0]
        fp = c_sum[:, :, 1]
        fn = c_sum[:, :, 2]
        denom = 2.0 * tp + fp + fn
        f1_all = np.where(denom > 0, (2.0 * tp / np.maximum(1.0, denom)) * 100.0, 0.0)  # (C, 4)
        for di, dim in enumerate(ATTR_DIMS):
            dist[f"{dim}_f1"][s:e] = f1_all[:, di]
        dist["attr_macro_f1"][s:e] = f1_all.mean(axis=1)

    return point, dist


def summarize_contrast(point_val: float, boot_vals: np.ndarray) -> dict[str, Any]:
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    # 双侧 Bootstrap p 值（以 0 为零假设边界）
    p_le = float(np.mean(boot_vals <= 0.0))
    p_ge = float(np.mean(boot_vals >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "diff": round(float(point_val), 3),
        "ci95": [round(float(lo), 3), round(float(hi), 3)],
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "p_raw": round(float(p_two), 5),
    }


def apply_holm_correction(items: list[dict[str, Any]]) -> None:
    """对一组对比的 p_raw 原地施加 Holm-Bonferroni 步降校正，写入 p_holm。"""
    m = len(items)
    order = sorted(range(m), key=lambda i: items[i]["p_raw"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, items[idx]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        items[idx]["p_holm"] = round(float(running_max), 5)
        items[idx]["sig_holm_005"] = bool(running_max < 0.05)


@torch.no_grad()
def run_dual_branch_norm_probe() -> dict[str, Any]:
    """在全量 600 张测试图上（CPU float32，零干扰 GPU）测量双路特征响应强度比 ||tanh(γ) Z_sem||_2 / ||S||_2。"""
    ml_path = FEATURE_CACHE_DIR / "multilayer_test.npy"
    idx_path = FEATURE_CACHE_DIR / "index_test.json"
    eval_path = PROCESSED_DIR / "eval_test.jsonl"
    feats_mmap = np.load(str(ml_path), mmap_mode="r")
    pid_to_idx: dict[str, int] = json.loads(idx_path.read_text(encoding="utf-8"))
    test_rows = [json.loads(l) for l in eval_path.open(encoding="utf-8") if l.strip()]
    idxs = [pid_to_idx[str(r["pid"])] for r in test_rows]
    feats = torch.from_numpy(np.stack([feats_mmap[i] for i in idxs], axis=0)).float()  # (600, 3, 196, 768)

    proj = build_projector(
        projector_type="mlgc",
        vision_dim=768,
        llm_dim=2048,
        num_tokens=49,
        num_layers=3,
        use_multilayer=True,
        use_semantic_attn=True,
    )
    sd = torch.load(CKPT_DIR / "exp1_mlgc_49" / "projector.pt", map_location="cpu", weights_only=True)
    proj.load_state_dict(sd)
    proj.eval()

    img_ratios = []
    raw_ratios = []
    cos_sims = []
    tok_ratios = []
    gate_means = []

    bsz = 60
    for start in range(0, feats.size(0), bsz):
        x = feats[start : start + bsz]
        h, gates = proj.mlvg(x)  # (B, 196, 768), (B, 196, 3)
        gate_means.append(gates.mean(dim=1).numpy())  # (B, 3)

        b, _, d = h.shape
        h_2d = h.transpose(1, 2).contiguous().view(b, d, 14, 14)
        s_out = proj._spatial_trunk_forward(h_2d)  # (B, 49, 2048)

        q_anchor = F.adaptive_avg_pool2d(h_2d, (7, 7)).flatten(2).transpose(1, 2).contiguous()
        sem_ctx, _ = proj.cross_attn(queries=q_anchor + proj.query_pos, kv=h + proj.kv_pos, return_attn=False)
        z_sem_raw = proj.sem_to_llm(sem_ctx)  # (B, 49, 2048)
        alpha = torch.tanh(proj.semantic_alpha)
        z_sem_scaled = alpha * z_sem_raw

        # 逐图 Frobenius/L2 范数比
        s_norm_img = torch.linalg.vector_norm(s_out.flatten(1), dim=1)
        sem_norm_img = torch.linalg.vector_norm(z_sem_scaled.flatten(1), dim=1)
        raw_norm_img = torch.linalg.vector_norm(z_sem_raw.flatten(1), dim=1)
        img_ratios.append((sem_norm_img / (s_norm_img + 1e-8)).numpy())
        raw_ratios.append((raw_norm_img / (s_norm_img + 1e-8)).numpy())

        # 逐 Token L2 范数比与余弦相似度
        s_tok = torch.linalg.vector_norm(s_out, dim=-1)
        sem_tok = torch.linalg.vector_norm(z_sem_scaled, dim=-1)
        tok_ratios.append((sem_tok / (s_tok + 1e-8)).numpy())
        cos = F.cosine_similarity(s_out, z_sem_scaled, dim=-1)
        cos_sims.append(cos.numpy())

    img_r = np.concatenate(img_ratios)
    raw_r = np.concatenate(raw_ratios)
    tok_r = np.concatenate(tok_ratios).reshape(-1)
    cos_a = np.concatenate(cos_sims).reshape(-1)
    gm = np.concatenate(gate_means, axis=0)  # (600, 3)

    beta = float(proj.mlvg.mlvg_scale.item())
    gamma = float(proj.semantic_alpha.item())
    gate_w_norm = float(torch.linalg.vector_norm(proj.mlvg.gate_net[-1].weight).item())

    return {
        "n_images": int(feats.size(0)),
        "beta": round(beta, 4),
        "tanh_beta": round(float(np.tanh(beta)), 4),
        "gate_last_weight_l2": round(gate_w_norm, 4),
        "layer_gate_mean_L4_L8_L12": [round(float(x), 4) for x in gm.mean(axis=0)],
        "gamma": round(gamma, 4),
        "tanh_gamma": round(float(np.tanh(gamma)), 4),
        "scaled_norm_ratio_img_mean_pct": round(float(img_r.mean() * 100.0), 2),
        "scaled_norm_ratio_img_std_pct": round(float(img_r.std() * 100.0), 2),
        "scaled_norm_ratio_img_median_pct": round(float(np.median(img_r) * 100.0), 2),
        "scaled_norm_ratio_img_p10_p90_pct": [
            round(float(np.percentile(img_r, 10) * 100.0), 2),
            round(float(np.percentile(img_r, 90) * 100.0), 2),
        ],
        "unscaled_norm_ratio_img_mean_pct": round(float(raw_r.mean() * 100.0), 2),
        "scaled_norm_ratio_tok_mean_pct": round(float(tok_r.mean() * 100.0), 2),
        "cosine_sim_S_and_scaled_Zsem_mean": round(float(cos_a.mean()), 4),
        "cosine_sim_S_and_scaled_Zsem_std": round(float(cos_a.std()), 4),
    }


def load_training_metadata() -> dict[str, dict[str, Any]]:
    meta = {}
    for name in MODEL_ORDER:
        ckpt_dir = CKPT_DIR / ("exp1_mlgc_49" if name == "exp3_mlgc_49_stage1_only" else name)
        th_p = ckpt_dir / "train_history.json"
        if th_p.exists():
            h = json.loads(th_p.read_text(encoding="utf-8"))
            s1 = h.get("stage1", {})
            s2 = h.get("stage2", {})
            if name == "exp3_mlgc_49_stage1_only":
                meta[name] = {
                    "s1_val_loss": s1.get("best_val_loss"),
                    "s2_val_loss": None,
                    "s1_min": s1.get("total_minutes"),
                    "s2_min": None,
                    "total_min": s1.get("total_minutes"),
                }
            else:
                s1m = s1.get("total_minutes")
                s2m = s2.get("total_minutes")
                meta[name] = {
                    "s1_val_loss": s1.get("best_val_loss"),
                    "s2_val_loss": s2.get("best_val_loss"),
                    "s1_min": s1m,
                    "s2_min": s2m,
                    "total_min": round(s1m + s2m, 2) if (s1m is not None and s2m is not None) else None,
                    "s2_peak_vram_mb": s2.get("peak_vram_mb"),
                }
    return meta


def main() -> None:
    reps = load_full600_reports()
    n_samples = len(reps[MODEL_ORDER[0]]["per_sample"])
    B = 10000
    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, n_samples, size=(B, n_samples), dtype=np.int32)

    points: dict[str, dict[str, float]] = {}
    dists: dict[str, dict[str, np.ndarray]] = {}
    for name in MODEL_ORDER:
        arrs = extract_arrays(reps[name])
        pt, dt = compute_boot_distributions(arrs, boot_idx)
        points[name] = pt
        dists[name] = dt

    # 1. 核心配对比较（按 4 项核心指标分族施加 Holm 校正）
    core_pairs = [
        ("MLGC_Full_vs_PixelShuffle", "exp1_mlgc_49", "exp1_pixelshuffle_49"),
        ("MLGC_Full_vs_wo_MLVG", "exp1_mlgc_49", "exp3_mlgc_49_single_layer"),
        ("MLGC_Full_vs_wo_SemAttn", "exp1_mlgc_49", "exp3_mlgc_49_no_sem_attn"),
        ("wo_SemAttn_vs_PixelShuffle", "exp3_mlgc_49_no_sem_attn", "exp1_pixelshuffle_49"),
        ("MLGC_Full_vs_Linear196", "exp1_mlgc_49", "exp1_linear_196"),
        ("MLGC_Full_vs_LLaVA_MLP196", "exp1_mlgc_49", "exp1_mlp_196"),
    ]
    pairwise: dict[str, dict[str, Any]] = {label: {} for label, _, _ in core_pairs}
    for m in ALL_METRICS:
        family_items = []
        for label, a, b in core_pairs:
            res = summarize_contrast(points[a][m] - points[b][m], dists[a][m] - dists[b][m])
            pairwise[label][m] = res
            # 仅对最核心的 4 组 49T 内部/基线比较做 Holm 校正，避免无意义的 196T 上限比较稀释功效
            if label in (
                "MLGC_Full_vs_PixelShuffle",
                "MLGC_Full_vs_wo_MLVG",
                "MLGC_Full_vs_wo_SemAttn",
                "wo_SemAttn_vs_PixelShuffle",
            ):
                family_items.append(res)
        apply_holm_correction(family_items)

    # 2. 2×2 因子消融主效应与交互效应（Y00=PixelShuffle, Y01=w/o MLVG, Y10=w/o SemAttn, Y11=MLGC-V2 Full）
    factorial_2x2: dict[str, dict[str, Any]] = {}
    for m in ALL_METRICS:
        y00_p, y00_d = points["exp1_pixelshuffle_49"][m], dists["exp1_pixelshuffle_49"][m]
        y01_p, y01_d = points["exp3_mlgc_49_single_layer"][m], dists["exp3_mlgc_49_single_layer"][m]
        y10_p, y10_d = points["exp3_mlgc_49_no_sem_attn"][m], dists["exp3_mlgc_49_no_sem_attn"][m]
        y11_p, y11_d = points["exp1_mlgc_49"][m], dists["exp1_mlgc_49"][m]

        mlvg_main_p = 0.5 * ((y10_p - y00_p) + (y11_p - y01_p))
        mlvg_main_d = 0.5 * ((y10_d - y00_d) + (y11_d - y01_d))
        sem_main_p = 0.5 * ((y01_p - y00_p) + (y11_p - y10_p))
        sem_main_d = 0.5 * ((y01_d - y00_d) + (y11_d - y10_d))
        inter_p = y11_p - y10_p - y01_p + y00_p
        inter_d = y11_d - y10_d - y01_d + y00_d

        factorial_2x2[m] = {
            "Y00_PixelShuffle": round(y00_p, 2),
            "Y01_wo_MLVG": round(y01_p, 2),
            "Y10_wo_SemAttn": round(y10_p, 2),
            "Y11_Full": round(y11_p, 2),
            "MLVG_main_effect": summarize_contrast(mlvg_main_p, mlvg_main_d),
            "SemAttn_main_effect": summarize_contrast(sem_main_p, sem_main_d),
            "Interaction_I": summarize_contrast(inter_p, inter_d),
        }

    # 3. 双路特征响应强度探针（全量 600 图）
    norm_probe = run_dual_branch_norm_probe()
    train_meta = load_training_metadata()

    # 4. 汇总 8 模型总表
    model_table = []
    for name in MODEL_ORDER:
        r = reps[name]
        tm = train_meta.get(name, {})
        model_table.append({
            "exp_name": name,
            "params_m": r["projector_params_m"],
            "tokens": r["num_visual_tokens"],
            "s1_val_loss": tm.get("s1_val_loss"),
            "s2_val_loss": tm.get("s2_val_loss"),
            "train_min": tm.get("total_min"),
            "metrics": r["metrics"],
            "bilingual_rouge_l": round(points[name]["bilingual_rouge_l"], 2),
            "efficiency_single_pil": r["efficiency_single_pil"],
        })

    out = {
        "n_images": n_samples,
        "bootstrap_B": B,
        "seed": 42,
        "model_table": model_table,
        "pairwise_bootstrap": pairwise,
        "factorial_2x2": factorial_2x2,
        "dual_branch_response_probe": norm_probe,
    }
    out_json = FULL600_DIR / "statistical_analysis_600.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # 打印易读摘要
    print("=" * 98)
    print(f"全量 N={n_samples} 评测汇总表（统一 bs=12 预缓存零填充贪心解码）")
    print("=" * 98)
    hdr = f"{'Model':27s} | {'Par':5s} | {'Tok':3s} | {'S1/S2 Loss':11s} | {'ZH-RL':5s} | {'EN-RL':5s} | {'Bi-RL':5s} | {'Attr':5s} | {'Hair/Eye/Expr/Out':21s} | {'TagF1':5s} | {'TTFT/TPS':11s}"
    print(hdr)
    print("-" * len(hdr))
    for row in model_table:
        m = row["metrics"]
        e = row["efficiency_single_pil"]
        s1s = f"{row['s1_val_loss']:.3f}" if row["s1_val_loss"] is not None else "  —  "
        s2s = f"{row['s2_val_loss']:.3f}" if row["s2_val_loss"] is not None else "  —  "
        print(
            f"{row['exp_name']:27s} | {row['params_m']:5.2f} | {row['tokens']:3d} | {s1s}/{s2s} | "
            f"{m['zh_rouge_l']:5.2f} | {m['en_rouge_l']:5.2f} | {row['bilingual_rouge_l']:5.2f} | "
            f"{m['attr_macro_f1']:5.2f} | "
            f"{m['hair_color_f1']:4.1f}/{m['eye_color_f1']:4.1f}/{m['expression_f1']:4.1f}/{m['outfit_f1']:4.1f} | "
            f"{m['tag_f1']:5.2f} | {e.get('ttft_ms_median', 0):4.1f}/{e.get('tokens_per_sec_median', 0):4.1f}"
        )

    print("\n" + "=" * 98)
    print("2×2 因子消融主效应与交互效应 I = Y11 - Y10 - Y01 + Y00 (95% Paired Bootstrap CI)")
    print("=" * 98)
    for m in ("zh_rouge_l", "en_rouge_l", "bilingual_rouge_l", "attr_macro_f1", "hair_color_f1", "eye_color_f1", "tag_f1"):
        f = factorial_2x2[m]
        mm = f["MLVG_main_effect"]
        sm = f["SemAttn_main_effect"]
        it = f["Interaction_I"]
        print(
            f"{m:17s} | Y00={f['Y00_PixelShuffle']:5.2f} Y01={f['Y01_wo_MLVG']:5.2f} "
            f"Y10={f['Y10_wo_SemAttn']:5.2f} Y11={f['Y11_Full']:5.2f} | "
            f"MLVG={mm['diff']:+6.2f} {mm['ci95']} | "
            f"Sem={sm['diff']:+6.2f} {sm['ci95']} | "
            f"I={it['diff']:+6.2f} {it['ci95']}"
        )

    print("\n" + "=" * 98)
    print("核心配对比较 (Diff, 95% CI, p_raw / p_holm)")
    print("=" * 98)
    for label in ("MLGC_Full_vs_PixelShuffle", "MLGC_Full_vs_wo_MLVG", "MLGC_Full_vs_wo_SemAttn", "wo_SemAttn_vs_PixelShuffle"):
        print(f"  [{label}]")
        for m in ("zh_rouge_l", "en_rouge_l", "bilingual_rouge_l", "attr_macro_f1", "hair_color_f1", "eye_color_f1", "tag_f1"):
            r = pairwise[label][m]
            print(f"    {m:17s}: diff={r['diff']:+6.2f}, CI95={r['ci95']}, p_raw={r['p_raw']:.4f}, p_holm={r.get('p_holm', -1):.4f}")

    print("\n" + "=" * 98)
    print("双路特征响应强度探针 (全量 600 张测试图):")
    print(json.dumps(norm_probe, ensure_ascii=False, indent=2))
    print(f"\n[完成] 统计分析报告已保存: {out_json}")


if __name__ == "__main__":
    main()
