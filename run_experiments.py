"""
Anime-MiniVLM 一键全套对比与消融实验调度器

实验矩阵（全部在相同 Train/Val/Test 划分与单卡 RTX 4060 上公平实测）：
  Exp-1 主对比实验（5 种跨模态桥接架构，Qwen3-1.7B）：
        Linear(196) / MLP(196) / PixelShuffle(49) / Perceiver(49) / 本文 MLGC(49, Champion)
  Exp-2 视觉 Token 压缩率消融（MLGC，Qwen3-1.7B）：
        K = 64 (-67.3%) / 49 (-75.0%) / 36 (-81.6%) / 16 (-91.8%)
  Exp-3 核心模块消融（MLGC-49，Qwen3-1.7B）：
        仅 Stage-1 无 LoRA / 关闭多层门控(single_layer) / 关闭语义交叉注意力(no_sem_attn) / 完整 MLGC
  Exp-4 语言底座规模缩放实验（MLGC-49）：
        Qwen3-0.6B (~0.7B) vs Qwen3-1.7B (~1.8B)

特性：支持断点续跑（已完成评测的实验自动跳过），最终汇总生成 results/all_experiments_summary.json 与 Markdown 三线表。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config import CKPT_DIR, LLM_MAIN_ID, LLM_SMALL_ID, RESULTS_DIR, SEED


def _run_isolated(cmd: list[str]) -> None:
    """在独立子进程中执行单个训练或评测任务，任务结束由操作系统 100% 回收物理内存与虚拟内存提交量。"""
    print("[Subprocess]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _train_in_subprocess(ns: argparse.Namespace) -> Path:
    cmd = [
        sys.executable,
        str(PROJECT_DIR / "train.py"),
        "--exp-name", ns.exp_name,
        "--llm", ns.llm,
        "--projector", ns.projector,
        "--num-tokens", str(ns.num_tokens),
        "--stage1-epochs", str(ns.stage1_epochs),
        "--stage2-epochs", str(ns.stage2_epochs),
        "--s1-batch-size", str(ns.s1_batch_size),
        "--s1-grad-accum", str(ns.s1_grad_accum),
        "--s1-lr", str(ns.s1_lr),
        "--s2-batch-size", str(ns.s2_batch_size),
        "--s2-grad-accum", str(ns.s2_grad_accum),
        "--s2-proj-lr", str(ns.s2_proj_lr),
        "--s2-lora-lr", str(ns.s2_lora_lr),
        "--lora-r", str(ns.lora_r),
        "--seed", str(ns.seed),
    ]
    if ns.single_layer:
        cmd.append("--single-layer")
    if ns.no_semantic_attn:
        cmd.append("--no-semantic-attn")
    if ns.init_projector:
        cmd.extend(["--init-projector", str(ns.init_projector)])
    if ns.max_s1_samples is not None:
        cmd.extend(["--max-s1-samples", str(ns.max_s1_samples)])
    if ns.max_s2_samples is not None:
        cmd.extend(["--max-s2-samples", str(ns.max_s2_samples)])
    _run_isolated(cmd)
    return CKPT_DIR / ns.exp_name


def _eval_in_subprocess(ckpt_dir: Path, max_eval: int, save_name: str) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(PROJECT_DIR / "evaluate.py"),
        "--ckpt", str(ckpt_dir),
        "--max-eval", str(max_eval),
        "--save-name", save_name,
    ]
    _run_isolated(cmd)
    with open(RESULTS_DIR / f"{save_name}_eval.json", "r", encoding="utf-8") as f:
        return json.load(f)


def _make_train_ns(
    exp_name: str,
    llm: str = LLM_MAIN_ID,
    projector: str = "mlgc",
    num_tokens: int = 49,
    single_layer: bool = False,
    no_semantic_attn: bool = False,
    stage1_epochs: int = 2,
    stage2_epochs: int = 1,
    s1_batch_size: int = 4,
    s1_grad_accum: int = 8,
    s2_batch_size: int = 2,
    s2_grad_accum: int = 16,
    max_s1_samples: int | None = None,
    max_s2_samples: int | None = None,
    lora_r: int = 16,
) -> argparse.Namespace:
    return argparse.Namespace(
        exp_name=exp_name,
        llm=llm,
        projector=projector,
        num_tokens=num_tokens,
        single_layer=single_layer,
        no_semantic_attn=no_semantic_attn,
        init_projector="",
        stage1_epochs=stage1_epochs,
        stage2_epochs=stage2_epochs,
        s1_batch_size=s1_batch_size,
        s1_grad_accum=s1_grad_accum,
        s1_lr=1e-3,
        s2_batch_size=s2_batch_size,
        s2_grad_accum=s2_grad_accum,
        s2_proj_lr=1.5e-4,
        s2_lora_lr=2e-4,
        lora_r=lora_r,
        max_s1_samples=max_s1_samples,
        max_s2_samples=max_s2_samples,
        seed=SEED,
    )


def get_experiment_suite(
    s1_samples: int | None = None,
    s2_samples: int | None = None,
    champion_s2_epochs: int = 2,
) -> list[dict[str, Any]]:
    """
    构建公平严谨的完整实验列表。
    所有横向与消融对比均使用统一的训练步数/样本预算，主模型额外保存 1-epoch 公平对比版与 2-epoch 旗舰体验版！
    """
    return [
        # --- Exp-1: 5 种桥接结构公平主对比 (均使用相同样本与 Stage1=2ep + Stage2=1ep) ---
        {
            "group": "Exp1_BridgeComparison",
            "label": "MLGC-49 (本文完整方法)",
            "args": _make_train_ns(
                "exp1_mlgc_49",
                projector="mlgc",
                num_tokens=49,
                stage1_epochs=2,
                stage2_epochs=1,
                max_s1_samples=s1_samples,
                max_s2_samples=s2_samples,
            ),
        },
        {
            "group": "Exp1_BridgeComparison",
            "label": "MLP-196 (LLaVA-1.5 基线)",
            "args": _make_train_ns(
                "exp1_mlp_196",
                projector="mlp",
                num_tokens=196,
                stage1_epochs=2,
                stage2_epochs=1,
                s1_batch_size=2,
                s1_grad_accum=16,
                s2_batch_size=1,
                s2_grad_accum=32,
                max_s1_samples=s1_samples,
                max_s2_samples=s2_samples,
            ),
        },
        {
            "group": "Exp1_BridgeComparison",
            "label": "Linear-196 (线性映射基线)",
            "args": _make_train_ns(
                "exp1_linear_196",
                projector="linear",
                num_tokens=196,
                stage1_epochs=2,
                stage2_epochs=1,
                s1_batch_size=2,
                s1_grad_accum=16,
                s2_batch_size=1,
                s2_grad_accum=32,
                max_s1_samples=s1_samples,
                max_s2_samples=s2_samples,
            ),
        },
        {
            "group": "Exp1_BridgeComparison",
            "label": "PixelShuffle-49 (空间静态压缩)",
            "args": _make_train_ns(
                "exp1_pixelshuffle_49",
                projector="pixel_shuffle",
                num_tokens=49,
                stage1_epochs=2,
                stage2_epochs=1,
                max_s1_samples=s1_samples,
                max_s2_samples=s2_samples,
            ),
        },
        {
            "group": "Exp1_BridgeComparison",
            "label": "Perceiver-49 (纯交叉注意力重采样)",
            "args": _make_train_ns(
                "exp1_perceiver_49",
                projector="perceiver",
                num_tokens=49,
                stage1_epochs=2,
                stage2_epochs=1,
                max_s1_samples=s1_samples,
                max_s2_samples=s2_samples,
            ),
        },
        # --- Exp-2: 视觉 Token 压缩率消融 (K = 64 / 36 / 16，结合 exp1_mlgc_49 的 K=49 与 MLP K=196) ---
        {
            "group": "Exp2_CompressionRatio",
            "label": "MLGC-64 (压缩 67.3%)",
            "args": _make_train_ns(
                "exp2_mlgc_64",
                projector="mlgc",
                num_tokens=64,
                stage1_epochs=2,
                stage2_epochs=1,
                max_s1_samples=s1_samples,
                max_s2_samples=s2_samples,
            ),
        },
        {
            "group": "Exp2_CompressionRatio",
            "label": "MLGC-36 (压缩 81.6%)",
            "args": _make_train_ns(
                "exp2_mlgc_36",
                projector="mlgc",
                num_tokens=36,
                stage1_epochs=2,
                stage2_epochs=1,
                max_s1_samples=s1_samples,
                max_s2_samples=s2_samples,
            ),
        },
        {
            "group": "Exp2_CompressionRatio",
            "label": "MLGC-16 (压缩 91.8%)",
            "args": _make_train_ns(
                "exp2_mlgc_16",
                projector="mlgc",
                num_tokens=16,
                stage1_epochs=2,
                stage2_epochs=1,
                max_s1_samples=s1_samples,
                max_s2_samples=s2_samples,
            ),
        },
        # --- Exp-3: 核心组件消融 (无 Stage2 LoRA / 单层视觉特征 / 无语义交叉注意力) ---
        {
            "group": "Exp3_Ablation",
            "label": "MLGC-49 (仅 Stage-1 对齐，无 LoRA)",
            "eval_only_ckpt": CKPT_DIR / "exp1_mlgc_49" / "stage1",
            "exp_name": "exp3_mlgc_49_stage1_only",
        },
        {
            "group": "Exp3_Ablation",
            "label": "MLGC-49 (w/o 多层视觉门控 MLVG)",
            "args": _make_train_ns(
                "exp3_mlgc_49_single_layer",
                projector="mlgc",
                num_tokens=49,
                single_layer=True,
                stage1_epochs=2,
                stage2_epochs=1,
                max_s1_samples=s1_samples,
                max_s2_samples=s2_samples,
            ),
        },
        {
            "group": "Exp3_Ablation",
            "label": "MLGC-49 (w/o 语义交叉注意力细化)",
            "args": _make_train_ns(
                "exp3_mlgc_49_no_sem_attn",
                projector="mlgc",
                num_tokens=49,
                no_semantic_attn=True,
                stage1_epochs=2,
                stage2_epochs=1,
                max_s1_samples=s1_samples,
                max_s2_samples=s2_samples,
            ),
        },
        # --- Exp-4: 语言模型底座规模缩放 (Qwen3-0.6B vs Qwen3-1.7B) ---
        {
            "group": "Exp4_BackboneScaling",
            "label": "MLGC-49 + Qwen3-0.6B (~0.7B)",
            "args": _make_train_ns(
                "exp4_mlgc_49_qwen3_0.6b",
                llm=LLM_SMALL_ID,
                projector="mlgc",
                num_tokens=49,
                stage1_epochs=2,
                stage2_epochs=1,
                s1_batch_size=12,
                s1_grad_accum=3,
                s2_batch_size=8,
                s2_grad_accum=4,
                max_s1_samples=s1_samples,
                max_s2_samples=s2_samples,
            ),
        },
        # --- 旗舰生产版（全量语料 2+2 epochs，用于 Web 工作台极致体验）---
        {
            "group": "Champion_Full",
            "label": "Anime-MiniVLM 旗舰版 (MLGC-49, Qwen3-1.7B, 全量2+2ep)",
            "args": _make_train_ns(
                "champion_mlgc_49_qwen3_1.7b",
                llm=LLM_MAIN_ID,
                projector="mlgc",
                num_tokens=49,
                stage1_epochs=2,
                stage2_epochs=champion_s2_epochs,
                max_s1_samples=None,
                max_s2_samples=None,
            ),
        },
    ]


def build_summary_markdown(reports: list[dict[str, Any]]) -> str:
    lines = [
        "# Anime-MiniVLM 全部实验评测汇总",
        "",
        "| 实验标识 | 桥接器 | 底座 | 视觉Tokens (压缩比) | ZH-BLEU4 | ZH-ROUGE-L | ZH-METEOR | EN-ROUGE-L | 细粒度属性F1 | 发色F1 | 瞳色F1 | 表情F1 | 服饰F1 | Tag-F1 | TTFT(ms) | 吞吐(tok/s) | 显存(MB) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        m = r["metrics"]
        e = r["efficiency"]
        llm_short = r["llm_model_id"].split("/")[-1]
        lines.append(
            f"| {r['exp_name']} | {r['projector_type']} | {llm_short} | "
            f"{r['num_visual_tokens']} (-{r['compression_ratio_pct']}%) | "
            f"{m['zh_bleu4']:.2f} | {m['zh_rouge_l']:.2f} | {m['zh_meteor']:.2f} | "
            f"{m['en_rouge_l']:.2f} | **{m['attr_macro_f1']:.2f}** | "
            f"{m['hair_color_f1']:.2f} | {m['eye_color_f1']:.2f} | {m['expression_f1']:.2f} | {m['outfit_f1']:.2f} | "
            f"{m['tag_f1']:.2f} | {e['ttft_ms_mean']:.1f} | {e['tokens_per_sec_mean']:.1f} | {e['peak_vram_mb']:.0f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="运行 Anime-MiniVLM 全套对比与消融实验")
    p.add_argument("--s1-samples", type=int, default=12000, help="对比实验 Stage-1 统一样本预算")
    p.add_argument("--s2-samples", type=int, default=16000, help="对比实验 Stage-2 统一样本预算")
    p.add_argument("--max-eval", type=int, default=120, help="每组实验在未见测试集上的评测样本数")
    p.add_argument("--only", nargs="*", default=None, help="仅运行指定 exp_name")
    p.add_argument("--skip-champion", action="store_true", help="暂不跑全量旗舰版")
    p.add_argument("--force-eval", action="store_true", help="即使评测 JSON 存在也重新评测")
    args = p.parse_args()

    suite = get_experiment_suite(s1_samples=args.s1_samples, s2_samples=args.s2_samples)
    all_reports: list[dict[str, Any]] = []

    for item in suite:
        if args.skip_champion and item["group"] == "Champion_Full":
            continue
        exp_name = item.get("exp_name") or item["args"].exp_name
        if args.only and exp_name not in args.only:
            continue

        eval_json = RESULTS_DIR / f"{exp_name}_eval.json"
        if eval_json.exists() and not args.force_eval:
            print(f"[跳过已完成] {exp_name} -> {eval_json}")
            with open(eval_json, "r", encoding="utf-8") as f:
                all_reports.append(json.load(f))
            continue

        if "eval_only_ckpt" in item:
            ckpt_dir = Path(item["eval_only_ckpt"])
            if not (ckpt_dir / "projector.pt").exists():
                print(f"[警告] 找不到 Stage-1 检查点 {ckpt_dir}，跳过 {exp_name}")
                continue
        else:
            ckpt_dir = CKPT_DIR / exp_name
            if not (ckpt_dir / "projector.pt").exists() or not (ckpt_dir / "vlm_config.json").exists():
                # 若已有落盘的 Stage-1 权重且 Stage-2 未完成，可自动续接 Stage-2
                s1_pt = ckpt_dir / "stage1" / "projector.pt"
                if s1_pt.exists() and item["args"].stage2_epochs > 0 and not item["args"].init_projector:
                    print(f"[断点续训] 检测到已保存的 Stage-1 权重 {s1_pt}，直接续接 Stage-2！")
                    item["args"].init_projector = str(s1_pt)
                ckpt_dir = _train_in_subprocess(item["args"])
            else:
                print(f"[复用已训练权重] {exp_name} -> {ckpt_dir}")

        rep = _eval_in_subprocess(ckpt_dir, max_eval=args.max_eval, save_name=exp_name)
        rep["group"] = item["group"]
        rep["label"] = item["label"]
        with open(eval_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        all_reports.append(rep)

    # 汇总当前 RESULTS_DIR 中全部评测报告
    summary_reports = []
    for jf in sorted(RESULTS_DIR.glob("*_eval.json")):
        with open(jf, "r", encoding="utf-8") as f:
            summary_reports.append(json.load(f))

    if summary_reports:
        with open(RESULTS_DIR / "all_experiments_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_reports, f, ensure_ascii=False, indent=2)
        md = build_summary_markdown(summary_reports)
        (RESULTS_DIR / "all_experiments_summary.md").write_text(md, encoding="utf-8")
        print("\n" + md)


if __name__ == "__main__":
    main()
