"""
Anime-MiniVLM 论文级 300dpi 高清图表与“跨模态大脑透视（X-Ray）”可视化引擎

生成图表（统一保存至 anime_minivlm/outputs/figures/）：
1. fig1_architecture.png        —— Anime-MiniVLM 整体架构与 MLGC 多层门控压缩桥接器原理图
2. fig2_bridge_comparison.png   —— 5 种跨模态桥接架构主对比柱状图（质量 vs 端侧延迟）+ 训练收敛曲线
3. fig3_compression_pareto.png  —— 视觉 Token 压缩率（196→64→49→36→16）精度-延迟帕累托前沿曲线 + 消融柱状图
4. fig4_tsne_alignment.png      —— t-SNE 跨模态嵌入空间对齐演化图（对齐前 vs Stage-1 对齐后 vs Stage-2 LoRA）
5. fig5_xray_attention.png      —— 二次元插画逐词跨模态注意力热力图 + 浅/中/深视觉层门控空间分布图
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import zoom
from sklearn.manifold import TSNE

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config import CKPT_DIR, FEATURE_CACHE_DIR, FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR, setup_hf_env
from model.anime_vlm import AnimeMiniVLM

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def render_heatmap_overlay(image: Image.Image, grid_14x14: np.ndarray, alpha: float = 0.52) -> np.ndarray:
    """将 14x14 归一化注意力热力图双三次平滑插值并叠加到原图上，返回 RGB uint8 数组。"""
    img_rgb = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w = img_rgb.shape[:2]
    hm = zoom(grid_14x14.astype(np.float32), (h / grid_14x14.shape[0], w / grid_14x14.shape[1]), order=3)
    hm = np.clip((hm - hm.min()) / (hm.max() - hm.min() + 1e-8), 0.0, 1.0)
    cmap_rgb = plt.cm.jet(hm)[..., :3]
    blended = (1.0 - alpha) * img_rgb + alpha * cmap_rgb
    return np.clip(blended * 255.0, 0, 255).astype(np.uint8)


def plot_fig1_architecture(save_path: Path = FIGURES_DIR / "fig1_architecture.png") -> None:
    """绘制清晰规范的 Anime-MiniVLM 与 MLGC 桥接器整体架构图（适配学报双栏/通栏排版）。"""
    fig, ax = plt.subplots(figsize=(13.5, 5.4), dpi=300)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#2c3e50", lw=1.4, fs=9.5, bold=False, sub=""):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        if sub:
            ax.text(x + w / 2, y + h * 0.64, text, ha="center", va="center",
                    fontsize=fs, fontweight="bold" if bold else "normal", color="#1a252f")
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=fs - 1.5, color="#4a5568")
        else:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=fs, fontweight="bold" if bold else "normal", color="#1a252f")

    def arrow(x1, y1, x2, y2, color="#34495e", rad=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32",
                            color=color, lw=1.5, connectionstyle=f"arc3,rad={rad}"),
        )

    # 顶标题
    ax.text(6.75, 5.12, "Anime-MiniVLM 整体架构：多层视觉门控融合与空间-语义混合压缩桥接器 (MLGC)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1a202c")

    # 1. 输入图像 + SigLIP2
    box(0.25, 2.15, 1.45, 1.35, "动漫插画输入", "#ebf8ff", "#3182ce", bold=True, sub="224×224 RGB")
    box(2.05, 1.55, 1.85, 2.55, "SigLIP2-B/16\n视觉编码器 (冻结)", "#e6fffa", "#2c7a7b", bold=True, sub="86M | 196 Patches")
    arrow(1.72, 2.82, 2.03, 2.82)

    # 浅/中/深三层引出
    layer_ys = [3.65, 2.82, 1.98]
    layer_labels = ["L4 浅层\n(线条/发色)", "L8 中层\n(瞳色/饰品)", "L12 深层\n(构图/语义)"]
    for ly, ll in zip(layer_ys, layer_labels):
        box(4.22, ly - 0.30, 1.28, 0.60, ll, "#fefcbf", "#b7791f", fs=8.0)
        arrow(3.92, ly, 4.20, ly, color="#b7791f")

    # 2. MLGC 创新大框
    mlgc_bg = mpatches.FancyBboxPatch(
        (5.72, 0.72), 4.18, 4.02, boxstyle="round,pad=0.08,rounding_size=0.18",
        facecolor="#fff5f5", edgecolor="#c53030", linewidth=1.8, linestyle="--",
    )
    ax.add_patch(mlgc_bg)
    ax.text(7.81, 4.52, "本文核心创新：MLGC 跨模态压缩桥接器 (可训练)",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#9b2c2c")

    # MLVG
    box(5.90, 2.18, 1.30, 1.28, "残差 MLVG\n多层门控融合", "#fed7d7", "#c53030", bold=True, fs=8.8, sub="L12主干+浅中门控")
    for ly in layer_ys:
        arrow(5.52, ly, 5.88, 2.82, color="#c53030")

    # 双路混合压缩
    box(7.52, 3.12, 2.15, 0.98, "无损空间重排主路", "#feebc8", "#dd6b20", bold=True, fs=8.8, sub="2×2重排 3072→2048 (K=49)")
    box(7.52, 1.72, 2.15, 0.98, "并行全局语义交叉注意力", "#e9d8fd", "#6b46c1", bold=True, fs=8.8, sub="Q=空间锚点, K/V=全图196")
    box(7.52, 0.88, 2.15, 0.62, "门控残差融合 Z = S + tanh(α)Z_sem", "#fbd38d", "#c05621", bold=True, fs=7.8)

    arrow(7.22, 3.05, 7.50, 3.55)
    arrow(7.22, 2.55, 7.50, 2.25)
    arrow(8.60, 3.10, 8.60, 2.72)
    arrow(8.60, 1.70, 8.60, 1.52)
    # 显式残差捷径箭头：空间锚点 S 直连门控残差融合
    arrow(9.69, 3.60, 9.69, 1.25, color="#dd6b20", rad=-0.22)
    ax.text(9.84, 2.42, "残差 S", ha="center", va="center", fontsize=7.5, color="#c05621", rotation=90)

    # 3. 序列拼接 + Qwen3-1.7B + LoRA
    box(10.22, 2.22, 1.32, 1.48, "多模态拼接", "#edf2f7", "#4a5568", bold=True, fs=8.8, sub="49 Vis + Text")
    box(10.22, 0.78, 1.32, 0.82, "双语指令提示", "#ebf8ff", "#2b6cb0", fs=8.5, sub="描述/问答/Tag")
    arrow(9.70, 1.18, 10.20, 2.72, color="#c53030", rad=0.14)
    arrow(10.88, 1.62, 10.88, 2.20, color="#2b6cb0")

    box(11.82, 1.45, 1.48, 2.85, "Qwen3-1.7B\n+ LoRA\n(Stage-2)", "#c6f6d5", "#276749", bold=True, fs=9.5, sub="1.7B BF16\n中英双语生成")
    arrow(11.56, 2.95, 11.80, 2.95)

    # 底部两阶段注释条
    ax.text(
        6.75, 0.25,
        "训练范式：Stage-1 冻结 SigLIP2 与 Qwen3 仅训 MLGC 桥接器（快速空间对齐）  →  Stage-2 联合微调 MLGC + Qwen3 LoRA (r=16)（双语四任务指令精调）",
        ha="center", va="center", fontsize=8.8, color="#2d3748",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7fafc", edgecolor="#cbd5e0"),
    )

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] 已保存架构图: {save_path}")


def _load_all_eval_reports() -> dict[str, dict[str, Any]]:
    reports = {}
    for jf in RESULTS_DIR.glob("*_eval.json"):
        with open(jf, "r", encoding="utf-8") as f:
            obj = json.load(f)
            reports[obj["exp_name"]] = obj
    return reports


def plot_fig2_bridge_comparison(save_path: Path = FIGURES_DIR / "fig2_bridge_comparison.png") -> None:
    """绘制 5 种跨模态桥接架构质量+延迟对比图与训练 Loss 收敛曲线。"""
    reps = _load_all_eval_reports()
    order = [
        ("exp1_linear_196", "Linear\n(196, 21.4MB)"),
        ("exp1_mlp_196", "LLaVA-MLP\n(196, 21.4MB)"),
        ("exp1_pixelshuffle_49", "PixelShuffle\n(49, 5.4MB)"),
        ("exp1_perceiver_49", "Perceiver\n(49, 5.4MB)"),
        ("exp1_mlgc_49", "MLGC-V2\n(49, 5.4MB)"),
    ]
    avail = [(k, lbl) for k, lbl in order if k in reps]
    if len(avail) < 2:
        print("[Figure] 桥接对比结果不足，跳过 fig2。")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=300)

    labels = [lbl for _, lbl in avail]
    x = np.arange(len(labels))
    w = 0.25

    zh_rouge = [reps[k]["metrics"]["zh_rouge_l"] for k, _ in avail]
    attr_f1 = [reps[k]["metrics"]["attr_macro_f1"] for k, _ in avail]
    tag_f1 = [reps[k]["metrics"]["tag_f1"] for k, _ in avail]

    b1 = ax1.bar(x - w, zh_rouge, width=w, label="中文 ROUGE-L (%)", color="#4299e1")
    b2 = ax1.bar(x, attr_f1, width=w, label="细粒度属性 Macro-F1 (%)", color="#ed8936")
    b3 = ax1.bar(x + w, tag_f1, width=w, label="Danbooru Tag F1 (%)", color="#48bb78")

    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, hv + 0.6, f"{hv:.1f}",
                     ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("得分 (%)", fontsize=10)
    ax1.set_title("(a) 不同跨模态桥接架构生成与细粒度识别质量对比", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(max(zh_rouge), max(attr_f1), max(tag_f1)) + 11)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(frameon=True, fontsize=8.5, loc="upper left")

    # 右图：端到端首字延迟 TTFT (ms) 与生成速度 (tokens/s) 双轴柱线图
    ttfts = [reps[k]["efficiency"]["ttft_ms_mean"] for k, _ in avail]
    tpss = [reps[k]["efficiency"]["tokens_per_sec_mean"] for k, _ in avail]

    colors = ["#a0aec0", "#718096", "#63b3ed", "#9f7aea", "#e53e3e"][: len(avail)]
    bars_t = ax2.bar(x, ttfts, width=0.45, color=colors, alpha=0.82, label="首字延迟 TTFT (ms, 越低越快)")
    for bar in bars_t:
        hv = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, hv + 1.8, f"{hv:.1f}ms",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1a202c")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("首字响应延迟 TTFT (ms)", fontsize=10, color="#2d3748")
    ax2.set_ylim(0, max(ttfts) * 1.38)
    ax2.set_title("(b) 端到端首字延迟、吞吐速度与视觉 KV-Cache (RTX 4060)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, tpss, color="#1a365d", marker="o", linewidth=2.2, markersize=6, label="解码吞吐 (tokens/s)")
    for xi, tp in zip(x, tpss):
        ax2_r.text(xi, tp - 2.3, f"{tp:.1f}", ha="center", va="top", fontsize=8.2, fontweight="bold",
                   color="#1a365d", bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.78))
    ax2_r.set_ylabel("解码吞吐速度 (tokens/s)", fontsize=10, color="#1a365d")
    ax2_r.set_ylim(10, max(tpss) * 1.72)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=True, fontsize=8.2)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] 已保存主对比图: {save_path}")


def plot_fig3_compression_and_ablation(save_path: Path = FIGURES_DIR / "fig3_ablation_evolution.png") -> None:
    """
    绘制 (a) 各桥接架构 Stage-1/Stage-2 验证集最优 Loss 对比 + 视觉 KV-Cache 显存对比；
         (b) 两阶段训练消融（仅 Stage-1 vs +Stage-2 LoRA）与架构迭代演进（MLGC-V1 瓶颈版 vs MLGC-V2 无瓶颈残差版）。
    """
    reps = _load_all_eval_reports()
    arch_v1_eval = PROJECT_DIR / "outputs" / "archive_v1" / "exp1_mlgc_49_eval.json"
    v1_rep = json.loads(arch_v1_eval.read_text(encoding="utf-8")) if arch_v1_eval.exists() else None

    # 收集各模型真实 Stage-1 / Stage-2 val_loss
    loss_items = [
        ("exp1_linear_196", "Linear\n(196)", CKPT_DIR / "exp1_linear_196" / "train_history.json"),
        ("exp1_perceiver_49", "Perceiver\n(49)", CKPT_DIR / "exp1_perceiver_49" / "train_history.json"),
        ("exp1_pixelshuffle_49", "PixelShuffle\n(49)", CKPT_DIR / "exp1_pixelshuffle_49" / "train_history.json"),
        ("mlgc_v1", "MLGC-V1\n(49,旧)", PROJECT_DIR / "outputs" / "archive_v1" / "exp1_mlgc_49" / "train_history.json"),
        ("exp1_mlgc_49", "MLGC-V2\n(49,本文)", CKPT_DIR / "exp1_mlgc_49" / "train_history.json"),
        ("exp1_mlp_196", "MLP\n(196,上限)", CKPT_DIR / "exp1_mlp_196" / "train_history.json"),
    ]
    loss_avail = []
    for k, lbl, hp in loss_items:
        if hp.exists():
            h = json.loads(hp.read_text(encoding="utf-8"))
            s1_v = h.get("stage1", {}).get("best_val_loss")
            s2_v = h.get("stage2", {}).get("best_val_loss")
            # 若 linear 断点续跑无 stage1 字段，则从 stage1/vlm_config.json 读取
            if s1_v is None:
                s1_cfg = hp.parent / "stage1" / "vlm_config.json"
                if s1_cfg.exists():
                    s1_v = json.loads(s1_cfg.read_text(encoding="utf-8")).get("best_val_loss")
            if s1_v is not None and s2_v is not None:
                loss_avail.append((lbl, float(s1_v), float(s2_v)))

    ab_list = []
    if "exp3_mlgc_49_stage1_only" in reps:
        ab_list.append(("MLGC-V2\n仅Stage-1", reps["exp3_mlgc_49_stage1_only"]))
    if v1_rep is not None:
        ab_list.append(("MLGC-V1\n(含通道瓶颈)", v1_rep))
    if "exp1_pixelshuffle_49" in reps:
        ab_list.append(("PixelShuffle\n(无多层/注意力)", reps["exp1_pixelshuffle_49"]))
    if "exp1_mlgc_49" in reps:
        ab_list.append(("MLGC-V2\n(本文完整版)", reps["exp1_mlgc_49"]))

    if len(loss_avail) < 2 and len(ab_list) < 2:
        print("[Figure] 消融实验结果不足，跳过 fig3。")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), dpi=300)

    if len(loss_avail) >= 2:
        xs = np.arange(len(loss_avail))
        w = 0.34
        s1s = [x[1] for x in loss_avail]
        s2s = [x[2] for x in loss_avail]
        b1 = ax1.bar(xs - w / 2, s1s, width=w, color="#63b3ed", label="Stage-1 对齐 Val Loss (越低越好)")
        b2 = ax1.bar(xs + w / 2, s2s, width=w, color="#e53e3e", label="Stage-2 LoRA Val Loss (越低越好)")
        for bars in (b1, b2):
            for bar in bars:
                hv = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2, hv + 0.025, f"{hv:.3f}",
                         ha="center", va="bottom", fontsize=7.5)
        ax1.set_xticks(xs)
        ax1.set_xticklabels([x[0] for x in loss_avail], fontsize=8.5)
        ax1.set_ylabel("交叉熵验证损失 (Val Loss)", fontsize=10)
        ax1.set_title("(a) 各跨模态桥接架构两阶段验证损失收敛对比", fontsize=11, fontweight="bold")
        ax1.set_ylim(0, max(s1s) * 1.22)
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        ax1.legend(fontsize=8.5, loc="upper right")

    if len(ab_list) >= 2:
        xs2 = np.arange(len(ab_list))
        w = 0.21
        m_enr = [r["metrics"]["en_rouge_l"] for _, r in ab_list]
        m_zhr = [r["metrics"]["zh_rouge_l"] for _, r in ab_list]
        m_hair = [r["metrics"]["hair_color_f1"] for _, r in ab_list]
        m_tag = [r["metrics"]["tag_f1"] for _, r in ab_list]

        b1 = ax2.bar(xs2 - 1.5 * w, m_enr, width=w, label="英文 ROUGE-L", color="#3182ce")
        b2 = ax2.bar(xs2 - 0.5 * w, m_zhr, width=w, label="中文 ROUGE-L", color="#38b2ac")
        b3 = ax2.bar(xs2 + 0.5 * w, m_hair, width=w, label="发色识别 F1", color="#dd6b20")
        b4 = ax2.bar(xs2 + 1.5 * w, m_tag, width=w, label="Danbooru Tag F1", color="#805ad5")
        for bars in (b1, b2, b3, b4):
            for bar in bars:
                hv = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.6, f"{hv:.1f}",
                         ha="center", va="bottom", fontsize=7.0)

        ax2.set_xticks(xs2)
        ax2.set_xticklabels([lbl for lbl, _ in ab_list], fontsize=8.5)
        ax2.set_ylabel("得分 (%)", fontsize=10)
        ax2.set_title("(b) 两阶段训练消融与 V1→V2 架构演进对比 (49 Tokens)", fontsize=11, fontweight="bold")
        ax2.set_ylim(0, max(max(m_enr), max(m_zhr), max(m_hair), max(m_tag)) + 12)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.legend(fontsize=8.0, loc="upper left", ncol=2)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] 已保存消融与架构演进对比图: {save_path}")


@torch.no_grad()
def plot_fig4_tsne_alignment(
    ckpt_dir: Path,
    num_samples: int = 120,
    save_path: Path = FIGURES_DIR / "fig4_tsne_alignment.png",
) -> None:
    """
    t-SNE 跨模态深层语义空间对齐演化图（Qwen3 Layer-21 中心化隐状态）：
    去除 Decoder-only LLM 固有的各向异性模态偏置均值后，对比：
      (a) 未对齐随机初始化桥接器 vs (b) 本文 MLGC-V2 桥接器
    同时定量报告中心化图文余弦相似度与零样本图文配对召回率 R@5！
    """
    setup_hf_env()
    eval_path = PROCESSED_DIR / "eval_test.jsonl"
    ml_path = FEATURE_CACHE_DIR / "multilayer_test.npy"
    idx_path = FEATURE_CACHE_DIR / "index_test.json"
    if not (eval_path.exists() and ml_path.exists() and ckpt_dir.exists()):
        print("[Figure] 缺少测试数据或检查点，跳过 t-SNE。")
        return

    with open(eval_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()][:num_samples]
    feats = np.load(str(ml_path), mmap_mode="r")
    with open(idx_path, "r", encoding="utf-8") as f:
        pid_to_idx = json.load(f)

    model = AnimeMiniVLM.from_checkpoint(ckpt_dir, load_vision_encoder=False, device="cuda")
    model.eval()

    from model.projectors import build_projector
    untrained_proj = build_projector(
        projector_type=model.projector_type,
        vision_dim=768,
        llm_dim=model.llm_dim,
        num_tokens=model.actual_num_visual_tokens,
        use_multilayer=model.use_multilayer,
        use_semantic_attn=model.use_semantic_attn,
    ).to("cuda", dtype=model.torch_dtype)
    untrained_proj.eval()

    vis_before, vis_after, txt_embs = [], [], []
    emb_layer = model.get_input_embeddings_layer()
    probe_layer = int(model.llm.config.num_hidden_layers * 0.75)  # Qwen3 Layer-21 深层语义融合层

    for r in rows:
        pid = str(r["pid"])
        if pid not in pid_to_idx:
            continue
        vf = torch.from_numpy(np.array(feats[pid_to_idx[pid]], copy=True)).unsqueeze(0).to("cuda", dtype=model.torch_dtype)
        eb = untrained_proj(vf).visual_embeds
        ea = model.project_visual_features(vf).visual_embeds

        tids = model.tokenizer(r["caption_zh"], add_special_tokens=False, truncation=True, max_length=64, return_tensors="pt").input_ids.to("cuda")
        et = emb_layer(tids)

        hb = model.llm.model(inputs_embeds=eb, output_hidden_states=True).hidden_states[probe_layer]
        ha = model.llm.model(inputs_embeds=ea, output_hidden_states=True).hidden_states[probe_layer]
        ht = model.llm.model(inputs_embeds=et, output_hidden_states=True).hidden_states[probe_layer]

        vis_before.append(hb.mean(dim=1).float().cpu().numpy()[0])
        vis_after.append(ha.mean(dim=1).float().cpu().numpy()[0])
        txt_embs.append(ht.mean(dim=1).float().cpu().numpy()[0])

    def _center_norm(a: np.ndarray) -> np.ndarray:
        ac = a - a.mean(axis=0, keepdims=True)
        return ac / (np.linalg.norm(ac, axis=-1, keepdims=True) + 1e-8)

    vb_n = _center_norm(np.stack(vis_before))
    va_n = _center_norm(np.stack(vis_after))
    tx_n = _center_norm(np.stack(txt_embs))
    n = len(tx_n)

    sim_before = float(np.mean(np.sum(vb_n * tx_n, axis=-1)))
    sim_after = float(np.mean(np.sum(va_n * tx_n, axis=-1)))
    r5_before = float(np.mean([i in np.argsort(-(vb_n @ tx_n.T)[i])[:5] for i in range(n)])) * 100.0
    r5_after = float(np.mean([i in np.argsort(-(va_n @ tx_n.T)[i])[:5] for i in range(n)])) * 100.0

    tsne = TSNE(n_components=2, perplexity=25, random_state=42, init="pca", learning_rate="auto")
    z_before = tsne.fit_transform(np.concatenate([vb_n, tx_n], axis=0))
    z_after = tsne.fit_transform(np.concatenate([va_n, tx_n], axis=0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1), dpi=300)
    pair_ids = np.linspace(0, n - 1, 14, dtype=int)
    for ax, z, title in (
        (ax1, z_before, f"(a) 对齐前（随机桥接器 · Qwen3 L{probe_layer}）\n中心化余弦 = {sim_before:+.3f} ｜ 零样本配对 R@5 = {r5_before:.1f}%"),
        (ax2, z_after, f"(b) 对齐后（MLGC-V2 桥接器 · Qwen3 L{probe_layer}）\n中心化余弦 = {sim_after:+.3f} ｜ 零样本配对 R@5 = {r5_after:.1f}%"),
    ):
        for pi in pair_ids:
            ax.plot([z[pi, 0], z[n + pi, 0]], [z[pi, 1], z[n + pi, 1]],
                    color="#718096", linestyle="--", linewidth=0.75, alpha=0.50, zorder=1)
        ax.scatter(z[:n, 0], z[:n, 1], c="#e53e3e", alpha=0.72, s=26, zorder=3, label="动漫插画视觉隐状态")
        ax.scatter(z[n:, 0], z[n:, 1], c="#3182ce", alpha=0.72, s=26, marker="^", zorder=3, label="中文描述文本隐状态")
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.set_xlabel("t-SNE Dim 1", fontsize=9)
        ax.set_ylabel("t-SNE Dim 2", fontsize=9)
        ax.grid(linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5, loc="best")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    del model, untrained_proj
    torch.cuda.empty_cache()
    print(f"[Figure] 已保存 t-SNE 深层语义对齐图: {save_path} (cos: {sim_before:+.3f} -> {sim_after:+.3f}, R@5: {r5_before:.1f}% -> {r5_after:.1f}%)")


def plot_fig5_xray_showcase(
    ckpt_dir: Path,
    image_paths: list[Path],
    save_path: Path = FIGURES_DIR / "fig5_xray_attention.png",
) -> None:
    """
    对真实二次元测试插画生成 X-Ray 跨模态大脑透视多联图：
    每行展示：[原始二次元插画 | 全局跨模态注意力 | 关键词聚焦热力图 | MLVG 浅层(L4)门控 | MLVG 深层(L12)门控]
    """
    setup_hf_env()
    model = AnimeMiniVLM.from_checkpoint(ckpt_dir, load_vision_encoder=True, device="cuda")
    prompt = "请用流畅细腻的中文详细描述这张动漫插画的人物外观、服饰、神态与画面氛围。"

    n_rows = min(3, len(image_paths))
    fig, axes = plt.subplots(n_rows, 5, figsize=(15.0, 3.3 * n_rows), dpi=300)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "原始动漫插画",
        "全局跨模态注意力",
        "关键外观词聚焦热力图",
        "MLVG 浅层 L4 细节门控",
        "MLVG 深层 L12 语义门控",
    ]

    used_words: set[str] = set()
    for r_idx, img_p in enumerate(image_paths[:n_rows]):
        with Image.open(img_p) as im:
            pil_img = im.convert("RGB")
        res = model.generate_response(pil_img, prompt, lang="zh", max_new_tokens=110, return_xray=True)

        # 挑选最有代表性且各行不重复的外观词（优先不同属性维度：发/瞳眼/帽裙服/耳饰等）
        picked_word, picked_map = "整体", res.global_heatmap if res.global_heatmap is not None else np.zeros((14, 14))
        if res.word_heatmaps:
            kw_groups = [
                ("眼", "瞳", "红", "金", "白", "银", "发"),
                ("耳", "裙", "粉", "蓝", "天", "笑", "瞳", "眼"),
                ("帽", "制服", "服", "绿", "黑", "裙", "发"),
            ]
            prefs = kw_groups[r_idx % len(kw_groups)]
            found = False
            for k in prefs:
                for w_s, w_m in res.word_heatmaps:
                    ws = w_s.strip()
                    if k in ws and ws not in used_words:
                        picked_word, picked_map = ws, w_m
                        used_words.add(ws)
                        found = True
                        break
                if found:
                    break
            if not found:
                for w_s, w_m in res.word_heatmaps:
                    ws = w_s.strip()
                    if any(k in ws for k in ("发", "瞳", "眼", "裙", "服", "帽", "耳", "笑")):
                        picked_word, picked_map = ws, w_m
                        used_words.add(ws)
                        break

        panels = [
            np.array(pil_img),
            render_heatmap_overlay(pil_img, res.global_heatmap) if res.global_heatmap is not None else np.array(pil_img),
            render_heatmap_overlay(pil_img, picked_map),
            render_heatmap_overlay(pil_img, res.layer_gate_maps[0]) if res.layer_gate_maps is not None else np.array(pil_img),
            render_heatmap_overlay(pil_img, res.layer_gate_maps[-1]) if res.layer_gate_maps is not None else np.array(pil_img),
        ]

        for c_idx, panel in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(panel)
            ax.axis("off")
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10, fontweight="bold", pad=6)
            if c_idx == 2:
                ax.text(
                    0.5, -0.07, f"聚焦词:「{picked_word}」",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="#c53030", fontweight="bold",
                )

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    del model
    torch.cuda.empty_cache()
    print(f"[Figure] 已保存跨模态大脑透视热力图: {save_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="生成论文高清图表与跨模态大脑透视图")
    p.add_argument("--ckpt", type=str, default=str(CKPT_DIR / "champion_mlgc_49_qwen3_1.7b"))
    p.add_argument("--only-arch", action="store_true")
    args = p.parse_args()

    plot_fig1_architecture()
    if args.only_arch:
        return

    plot_fig2_bridge_comparison()
    plot_fig3_compression_and_ablation()

    ckpt = Path(args.ckpt)
    if not (ckpt / "projector.pt").exists():
        ckpt = CKPT_DIR / "exp1_mlgc_49"
    if (ckpt / "projector.pt").exists():
        plot_fig4_tsne_alignment(ckpt)
        from config import DEMO_IMAGES_DIR
        preferred = [
            DEMO_IMAGES_DIR / "demo_01_6645.jpg",
            DEMO_IMAGES_DIR / "demo_09_12736.jpg",
            DEMO_IMAGES_DIR / "demo_03_344.jpg",
        ]
        demo_imgs = [p for p in preferred if p.exists()]
        if len(demo_imgs) < 3:
            demo_imgs = sorted(list(DEMO_IMAGES_DIR.glob("*.jpg")) + list(DEMO_IMAGES_DIR.glob("*.png")))[:3]
        if demo_imgs:
            plot_fig5_xray_showcase(ckpt, demo_imgs[:3])


if __name__ == "__main__":
    main()
