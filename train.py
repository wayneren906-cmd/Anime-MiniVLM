"""
Anime-MiniVLM 两阶段课程式训练引擎（RTX 4060 8GB BF16 + 预缓存视觉特征加速）

Stage 1（跨模态视觉-语言对齐）：
    冻结 SigLIP2 与 Qwen3 骨干，仅训练自研/对比跨模态桥接器，将动漫插画多层视觉表征快速对齐至语言嵌入空间。
Stage 2（双语多任务指令 LoRA 微调）：
    联合微调桥接器 + Qwen3 轻量 LoRA，统一习得中文细腻鉴赏描述、英文描述、细粒度二次元属性问答与 Danbooru Prompt 反推。

用法示例：
    uv run python anime_minivlm/train.py --exp-name mlgc_49_qwen3_1.7b --projector mlgc --num-tokens 49
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config import (
    CKPT_DIR,
    FEATURE_CACHE_DIR,
    LLM_MAIN_ID,
    MAX_SEQ_LEN_STAGE1,
    MAX_SEQ_LEN_STAGE2,
    PROCESSED_DIR,
    SEED,
    setup_hf_env,
)
from model.anime_vlm import AnimeMiniVLM, IMAGE_SENTINEL, build_chat_prompt


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CachedAnimeVLMDataset(Dataset):
    """直接从只读 memmap 加载预缓存 SigLIP2 多层视觉特征 (3, 196, 768) 并动态分词组装多模态样本。"""

    def __init__(
        self,
        jsonl_path: Path,
        split: str,
        tokenizer,
        max_answer_tokens: int = 160,
        max_samples: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.max_answer_tokens = max_answer_tokens
        self.split = split

        ml_path = FEATURE_CACHE_DIR / f"multilayer_{split}.npy"
        idx_path = FEATURE_CACHE_DIR / f"index_{split}.json"
        assert ml_path.exists() and idx_path.exists(), f"未找到预缓存特征 {ml_path}，请先运行 data_pipeline.py --features"

        self.features = np.load(str(ml_path), mmap_mode="r")
        with open(idx_path, "r", encoding="utf-8") as f:
            self.pid_to_idx: dict[str, int] = json.load(f)

        rows: list[dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    if str(obj["pid"]) in self.pid_to_idx:
                        rows.append(obj)
        if max_samples is not None and max_samples < len(rows):
            rows = rows[:max_samples]
        self.rows = rows

        self.im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if not isinstance(self.im_end_id, int) or self.im_end_id < 0:
            self.im_end_id = tokenizer.eos_token_id

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        f_idx = self.pid_to_idx[str(row["pid"])]
        vis_feat = torch.from_numpy(np.array(self.features[f_idx], copy=True))  # (3, 196, 768) fp16

        prompt_str = build_chat_prompt(
            self.tokenizer,
            user_text=row["user"],
            lang=row.get("lang", "zh"),
            include_image_in_first_turn=True,
        )
        pre_str, suf_str = prompt_str.split(IMAGE_SENTINEL, 1)
        pre_ids = self.tokenizer(pre_str, add_special_tokens=False, return_tensors="pt").input_ids[0]
        suf_ids = self.tokenizer(suf_str, add_special_tokens=False, return_tensors="pt").input_ids[0]

        ans_ids = self.tokenizer(
            row["assistant"],
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_answer_tokens - 1,
            return_tensors="pt",
        ).input_ids[0]
        ans_ids = torch.cat([ans_ids, torch.tensor([self.im_end_id], dtype=torch.long)], dim=0)

        return {
            "vision_feat": vis_feat,
            "prefix_ids": pre_ids,
            "suffix_ids": suf_ids,
            "answer_ids": ans_ids,
        }


def collate_vlm_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "vision_feats": torch.stack([b["vision_feat"] for b in batch], dim=0),
        "prefix_ids": [b["prefix_ids"] for b in batch],
        "suffix_ids": [b["suffix_ids"] for b in batch],
        "answer_ids": [b["answer_ids"] for b in batch],
    }


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_val_loss(model: AnimeMiniVLM, val_loader: DataLoader, device: str = "cuda") -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in val_loader:
        vis = batch["vision_feats"].to(device=device, dtype=model.torch_dtype, non_blocking=True)
        loss = model(
            vision_feats=vis,
            prefix_ids=batch["prefix_ids"],
            suffix_ids=batch["suffix_ids"],
            answer_ids=batch["answer_ids"],
        )
        total_loss += float(loss.item())
        n_batches += 1
    model.train()
    return total_loss / max(1, n_batches)


def run_stage(
    model: AnimeMiniVLM,
    stage_name: str,
    train_jsonl: Path,
    val_jsonl: Path,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr_projector: float,
    lr_lora: float = 0.0,
    max_answer_tokens: int = 160,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = 400,
    save_dir: Optional[Path] = None,
    device: str = "cuda",
) -> dict[str, Any]:
    train_ds = CachedAnimeVLMDataset(train_jsonl, "train", model.tokenizer, max_answer_tokens, max_train_samples)
    val_ds = CachedAnimeVLMDataset(val_jsonl, "val", model.tokenizer, max_answer_tokens, max_val_samples)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_vlm_batch,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_vlm_batch,
        pin_memory=True,
    )

    param_groups = []
    proj_params = [p for p in model.projector.parameters() if p.requires_grad]
    if proj_params:
        param_groups.append({"params": proj_params, "lr": lr_projector, "weight_decay": 0.01})
    lora_params = [p for p in model.llm.parameters() if p.requires_grad]
    if lora_params and lr_lora > 0:
        param_groups.append({"params": lora_params, "lr": lr_lora, "weight_decay": 0.01})

    trainable_count = sum(p.numel() for g in param_groups for p in g["params"])
    total_count = sum(p.numel() for p in model.parameters())
    print(
        f"\n[{stage_name}] 样本数 train={len(train_ds)}, val={len(val_ds)} | "
        f"可训练参数={trainable_count / 1e6:.2f}M / {total_count / 1e6:.1f}M ({100 * trainable_count / total_count:.2f}%)"
    )

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = max(5, int(total_opt_steps * 0.06))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    history: dict[str, Any] = {
        "stage": stage_name,
        "trainable_params": trainable_count,
        "total_params": total_count,
        "train_samples": len(train_ds),
        "step_losses": [],
        "epoch_metrics": [],
    }

    best_val_loss = float("inf")
    global_step = 0
    t0 = time.perf_counter()

    model.train()
    for ep in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        micro_count = 0
        epoch_loss_sum = 0.0
        epoch_steps = 0

        pbar = tqdm(train_loader, desc=f"[{stage_name}] Epoch {ep}/{epochs}", leave=True)
        for step_idx, batch in enumerate(pbar, start=1):
            vis = batch["vision_feats"].to(device=device, dtype=model.torch_dtype, non_blocking=True)
            loss = model(
                vision_feats=vis,
                prefix_ids=batch["prefix_ids"],
                suffix_ids=batch["suffix_ids"],
                answer_ids=batch["answer_ids"],
            )
            scaled_loss = loss / grad_accum
            scaled_loss.backward()

            running_loss += float(loss.item())
            micro_count += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                lr_mult = _cosine_lr(global_step, total_opt_steps, warmup_steps)
                for gi, g in enumerate(optimizer.param_groups):
                    base_lr = lr_projector if gi == 0 else lr_lora
                    g["lr"] = base_lr * lr_mult

                all_trainable = [p for g in param_groups for p in g["params"]]
                torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                avg_step_loss = running_loss / max(1, micro_count)
                epoch_loss_sum += avg_step_loss
                epoch_steps += 1
                global_step += 1

                if global_step % 10 == 0 or global_step == 1:
                    history["step_losses"].append({
                        "step": global_step,
                        "epoch": round(ep - 1 + step_idx / len(train_loader), 3),
                        "loss": round(avg_step_loss, 4),
                        "lr": round(optimizer.param_groups[0]["lr"], 6),
                    })
                pbar.set_postfix(loss=f"{avg_step_loss:.3f}", lr=f"{optimizer.param_groups[0]['lr']:.1e}")
                running_loss = 0.0
                micro_count = 0

        val_loss = evaluate_val_loss(model, val_loader, device=device)
        train_epoch_loss = epoch_loss_sum / max(1, epoch_steps)
        elapsed_min = (time.perf_counter() - t0) / 60.0
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if torch.cuda.is_available()
            else 0.0
        )
        ep_rec = {
            "epoch": ep,
            "train_loss": round(train_epoch_loss, 4),
            "val_loss": round(val_loss, 4),
            "elapsed_min": round(elapsed_min, 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
        }
        history["epoch_metrics"].append(ep_rec)
        print(
            f"  -> Epoch {ep} 完成 | train_loss={train_epoch_loss:.4f} | val_loss={val_loss:.4f} | "
            f"耗时={elapsed_min:.2f} min | 峰值显存={peak_vram_mb:.0f} MB"
        )

        if save_dir is not None and val_loss <= best_val_loss:
            best_val_loss = val_loss
            model.save_checkpoint(save_dir, extra_meta={"stage": stage_name, "best_val_loss": round(best_val_loss, 4)})

    history["best_val_loss"] = round(best_val_loss, 4)
    history["total_minutes"] = round((time.perf_counter() - t0) / 60.0, 2)
    history["peak_vram_mb"] = round(
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0,
        1,
    )
    return history


def train_experiment(args: argparse.Namespace) -> Path:
    setup_hf_env()
    set_seed(args.seed)

    exp_dir = CKPT_DIR / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"启动实验: {args.exp_name}")
    print(
        f"  LLM={args.llm} | Projector={args.projector} | K={args.num_tokens} | "
        f"MultiLayer={not args.single_layer} | SemanticAttn={not args.no_semantic_attn} | "
        f"Stage1={args.stage1_epochs}ep | Stage2={args.stage2_epochs}ep (LoRA r={args.lora_r})"
    )
    print("=" * 72)

    model = AnimeMiniVLM(
        llm_model_id=args.llm,
        projector_type=args.projector,
        num_visual_tokens=args.num_tokens,
        use_multilayer=not args.single_layer,
        use_semantic_attn=not args.no_semantic_attn,
        load_vision_encoder=False,  # 训练期直接读取预缓存多层特征，省显存且提速 2~3 倍
        torch_dtype=torch.bfloat16,
        device="cuda",
    )
    model.enable_gradient_checkpointing()

    full_history: dict[str, Any] = {
        "exp_name": args.exp_name,
        "config": vars(args),
        "actual_num_visual_tokens": model.actual_num_visual_tokens,
        "projector_params": sum(p.numel() for p in model.projector.parameters()),
    }

    # --- Stage 1: 图文对齐 ---
    if args.init_projector:
        state = torch.load(args.init_projector, map_location="cuda", weights_only=True)
        model.projector.load_state_dict(state)
        print(f"已加载初始桥接器权重: {args.init_projector}")
    elif args.stage1_epochs > 0:
        s1_dir = exp_dir / "stage1" if args.stage2_epochs > 0 else exp_dir
        h1 = run_stage(
            model=model,
            stage_name="Stage1-Alignment",
            train_jsonl=PROCESSED_DIR / "stage1_train.jsonl",
            val_jsonl=PROCESSED_DIR / "stage1_val.jsonl",
            epochs=args.stage1_epochs,
            batch_size=args.s1_batch_size,
            grad_accum=args.s1_grad_accum,
            lr_projector=args.s1_lr,
            max_answer_tokens=MAX_SEQ_LEN_STAGE1,
            max_train_samples=args.max_s1_samples,
            save_dir=s1_dir,
        )
        full_history["stage1"] = h1
        # 重新加载 Stage-1 最佳权重进入 Stage-2
        if (s1_dir / "projector.pt").exists():
            model.projector.load_state_dict(torch.load(s1_dir / "projector.pt", map_location="cuda", weights_only=True))

    # --- Stage 2: 双语多任务指令 LoRA 微调 ---
    if args.stage2_epochs > 0:
        model.enable_lora(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05)
        model.enable_gradient_checkpointing()
        h2 = run_stage(
            model=model,
            stage_name="Stage2-SFT-LoRA",
            train_jsonl=PROCESSED_DIR / "stage2_train.jsonl",
            val_jsonl=PROCESSED_DIR / "stage2_val.jsonl",
            epochs=args.stage2_epochs,
            batch_size=args.s2_batch_size,
            grad_accum=args.s2_grad_accum,
            lr_projector=args.s2_proj_lr,
            lr_lora=args.s2_lora_lr,
            max_answer_tokens=MAX_SEQ_LEN_STAGE2,
            max_train_samples=args.max_s2_samples,
            save_dir=exp_dir,
        )
        full_history["stage2"] = h2

    with open(exp_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(full_history, f, ensure_ascii=False, indent=2)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"实验 {args.exp_name} 训练完成！检查点保存在: {exp_dir}")
    return exp_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anime-MiniVLM 两阶段训练脚本")
    p.add_argument("--exp-name", type=str, required=True)
    p.add_argument("--llm", type=str, default=LLM_MAIN_ID)
    p.add_argument("--projector", type=str, default="mlgc", choices=["linear", "mlp", "pixel_shuffle", "perceiver", "mlgc"])
    p.add_argument("--num-tokens", type=int, default=49)
    p.add_argument("--single-layer", action="store_true", help="消融：关闭多层门控，仅用 SigLIP2 最后一层")
    p.add_argument("--no-semantic-attn", action="store_true", help="消融：关闭语义交叉注意力细化分支")
    p.add_argument("--init-projector", type=str, default="")
    p.add_argument("--stage1-epochs", type=int, default=2)
    p.add_argument("--stage2-epochs", type=int, default=1)
    p.add_argument("--s1-batch-size", type=int, default=4)
    p.add_argument("--s1-grad-accum", type=int, default=8)
    p.add_argument("--s1-lr", type=float, default=1e-3)
    p.add_argument("--s2-batch-size", type=int, default=2)
    p.add_argument("--s2-grad-accum", type=int, default=16)
    p.add_argument("--s2-proj-lr", type=float, default=1.5e-4)
    p.add_argument("--s2-lora-lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--max-s1-samples", type=int, default=None)
    p.add_argument("--max-s2-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


if __name__ == "__main__":
    train_experiment(parse_args())
