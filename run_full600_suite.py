"""
Anime-MiniVLM 全部 8 组统一架构检查点 600 张完整测试集顺序隔离调度器

安全特性：
1. 每组检查点在独立子进程中运行，结束即由操作系统 100% 回收物理内存、虚拟提交与 GPU 显存；
2. 强制注入 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True，防止 CUDA 分配器碎片膨胀；
3. 全部 8 组模型统一固定 batch_size=12（经 40 图门禁实测 196T 峰值显存仅 4.9 GB，
   消除 49T 与 196T 之间的跨批量 BF16 内核差异）；
4. 支持断点续跑：已完成落盘的 *_eval600.json 自动跳过。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CKPT_DIR = PROJECT_DIR / "outputs" / "checkpoints"
FULL600_DIR = PROJECT_DIR / "outputs" / "results" / "full600"
FULL600_DIR.mkdir(parents=True, exist_ok=True)

EVAL_PLAN: list[tuple[str, Path]] = [
    ("exp1_mlgc_49", CKPT_DIR / "exp1_mlgc_49"),
    ("exp3_mlgc_49_no_sem_attn", CKPT_DIR / "exp3_mlgc_49_no_sem_attn"),
    ("exp3_mlgc_49_single_layer", CKPT_DIR / "exp3_mlgc_49_single_layer"),
    ("exp1_pixelshuffle_49", CKPT_DIR / "exp1_pixelshuffle_49"),
    ("exp1_perceiver_49", CKPT_DIR / "exp1_perceiver_49"),
    ("exp3_mlgc_49_stage1_only", CKPT_DIR / "exp1_mlgc_49" / "stage1"),
    ("exp1_linear_196", CKPT_DIR / "exp1_linear_196"),
    ("exp1_mlp_196", CKPT_DIR / "exp1_mlp_196"),
]


def main() -> None:
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    t_all = time.perf_counter()

    for idx, (save_name, ckpt_dir) in enumerate(EVAL_PLAN, start=1):
        out_json = FULL600_DIR / f"{save_name}_eval600.json"
        if out_json.exists():
            print(f"[{idx}/{len(EVAL_PLAN)}] 已完成跳过: {save_name}", flush=True)
            continue
        assert (ckpt_dir / "projector.pt").exists(), f"缺少检查点: {ckpt_dir}"
        print(f"\n{'='*76}\n[{idx}/{len(EVAL_PLAN)}] 启动独立子进程评测: {save_name} (bs=12, N=600)\n{'='*76}", flush=True)
        cmd = [
            sys.executable,
            str(PROJECT_DIR / "eval_full600.py"),
            "--mode", "eval",
            "--ckpt", str(ckpt_dir),
            "--save-name", save_name,
            "--batch-size", "12",
            "--max-eval", "600",
            "--probe-n", "20",
        ]
        subprocess.run(cmd, env=env, check=True)

    # 汇总 8 组全量 600 图核心结果表
    rows = []
    for save_name, _ in EVAL_PLAN:
        p = FULL600_DIR / f"{save_name}_eval600.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            rows.append({
                "exp_name": save_name,
                "params_m": d["projector_params_m"],
                "tokens": d["num_visual_tokens"],
                "metrics": d["metrics"],
                "efficiency_single_pil": d["efficiency_single_pil"],
                "batch_eval_stats": d["batch_eval_stats"],
            })

    summary_path = FULL600_DIR / "summary_all8_600.json"
    summary_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    total_min = (time.perf_counter() - t_all) / 60.0
    print(f"\n[Suite 完成] 全部 {len(rows)} 组 600 图评测完成，总耗时 {total_min:.2f} min -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
