"""
RTX 4060 8GB 多图并发 / 长上下文扩展实测基准（196 Tokens/图 vs 49 Tokens/图）

真实加载本地 Qwen3-1.7B (BF16) + MLGC-V2 / LLaVA-MLP 桥接器权重，在相同提示文本 (64 tokens) 下，
实测 N = 1, 4, 8, 16, 24, 32 张插画序列拼接时的：
  1. 真实 KV-Cache 显存占用（MB，直接累加 past_key_values 中全部 28 层 K/V 张量字节数）；
  2. 真实端到端 Prefill 延迟（ms，含桥接器前向 + Qwen3 28 层 SDPA Prefill，预热后取 5 次中位数）；
  3. 真实峰值激活显存增量（MB，torch.cuda.max_memory_allocated 减去静态模型显存，含 OOM 边界检测）。
"""

from __future__ import annotations

import gc
import json
import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config import CKPT_DIR, LLM_MAIN_ID, RESULTS_DIR, resolve_model_path, setup_hf_env
from model.anime_vlm import AnimeMiniVLM


def _kv_cache_mb(past_key_values) -> float:
    total_bytes = 0
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            if hasattr(layer, "keys") and layer.keys is not None:
                total_bytes += layer.keys.numel() * layer.keys.element_size()
            if hasattr(layer, "values") and layer.values is not None:
                total_bytes += layer.values.numel() * layer.values.element_size()
    elif hasattr(past_key_values, "key_cache"):
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            total_bytes += k.numel() * k.element_size() + v.numel() * v.element_size()
    else:
        for k, v in past_key_values:
            total_bytes += k.numel() * k.element_size() + v.numel() * v.element_size()
    return total_bytes / (1024.0 * 1024.0)


@torch.no_grad()
def bench_one_bridge(ckpt_name: str, num_imgs_list: list[int], text_len: int = 64, runs: int = 5) -> list[dict]:
    setup_hf_env()
    ckpt_dir = CKPT_DIR / ckpt_name
    vlm = AnimeMiniVLM.from_checkpoint(ckpt_dir, device="cuda", merge_lora=True, load_vision_encoder=False)
    vlm.eval()
    device = torch.device("cuda")
    dtype = vlm.torch_dtype

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base_mem_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)
    d_l = vlm.llm_dim
    dummy_text = torch.randn((1, text_len, d_l), device=device, dtype=dtype) * 0.02

    results = []
    for n_img in num_imgs_list:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        # 模拟 N 张插画的 3 层 SigLIP2 特征输入 (N, 3, 196, 768)
        vis_feats = torch.randn((n_img, 3, 196, 768), device=device, dtype=dtype) * 0.05

        try:
            # 预热 2 次
            for _ in range(2):
                p_out = vlm.project_visual_features(vis_feats, return_aux=False)
                v_seq = p_out.visual_embeds.reshape(1, -1, d_l)
                inp = torch.cat([v_seq, dummy_text], dim=1)
                out = vlm.llm(inputs_embeds=inp, use_cache=True, return_dict=True)
                del out, inp, v_seq, p_out
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            proj_times = []
            prefill_times = []
            kv_mb = 0.0
            vis_tokens_total = 0

            for _ in range(runs):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                p_out = vlm.project_visual_features(vis_feats, return_aux=False)
                v_seq = p_out.visual_embeds.reshape(1, -1, d_l)
                vis_tokens_total = int(v_seq.size(1))
                inp = torch.cat([v_seq, dummy_text], dim=1)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                out = vlm.llm(inputs_embeds=inp, use_cache=True, return_dict=True)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                kv_mb = _kv_cache_mb(out.past_key_values)
                proj_times.append((t1 - t0) * 1000.0)
                prefill_times.append((t2 - t0) * 1000.0)
                del out, inp, v_seq, p_out

            peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            row = {
                "num_images": n_img,
                "visual_tokens": vis_tokens_total,
                "total_tokens": vis_tokens_total + text_len,
                "proj_ms": round(statistics.median(proj_times), 2),
                "total_prefill_ms": round(statistics.median(prefill_times), 2),
                "kv_cache_mb": round(kv_mb, 2),
                "peak_vram_mb": round(peak_mb, 1),
                "delta_vram_mb": round(peak_mb - base_mem_mb, 1),
                "oom": False,
            }
        except torch.cuda.OutOfMemoryError:
            row = {
                "num_images": n_img,
                "visual_tokens": n_img * (49 if "mlgc" in ckpt_name else 196),
                "total_tokens": n_img * (49 if "mlgc" in ckpt_name else 196) + text_len,
                "oom": True,
            }
            torch.cuda.empty_cache()

        print(f"[{ckpt_name}] N={n_img:2d} -> {row}", flush=True)
        results.append(row)
        del vis_feats

    del vlm, dummy_text
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main() -> None:
    nums = [1, 4, 8, 16, 24, 32]
    data = {
        "gpu": torch.cuda.get_device_name(0),
        "text_prompt_tokens": 64,
        "num_images": nums,
        "exp1_mlp_196": bench_one_bridge("exp1_mlp_196", nums),
        "exp1_mlgc_49": bench_one_bridge("exp1_mlgc_49", nums),
    }
    out_path = RESULTS_DIR / "multi_image_scaling_bench.json"
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
