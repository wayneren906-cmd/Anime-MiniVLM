"""
纯 PyTorch 手写轻量多模态视觉语言大模型：AnimeMiniVLM

核心职责：
1. 组装 SigLIP2 视觉编码器（支持多层隐状态抽取 L4/L8/L12）+ 可插拔跨模态桥接器 + Qwen3 语言模型底座；
2. 实现透明可控的多模态序列拼接（将视觉 Token 嵌入精准替换到对话模板中的 <image> 占位处）与标签掩码；
3. 支持训练期“预缓存视觉特征加速模式”（免重复跑冻结视觉编码器）与推理期“端到端原图实时推理模式”；
4. 内置 X-Ray 跨模态大脑透视钩子：捕获生成每个词时 LLM 顶层对视觉 Token 的注意力分布，
   经桥接器 routing_weights 反投影回原图 14x14 空间网格，实时生成逐词注意力热力图；
5. 内置严谨的推理效率探针（首字延迟 TTFT ms、生成吞吐 tokens/s、显存峰值 MB）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from config import (
    SYSTEM_PROMPT_EN,
    SYSTEM_PROMPT_ZH,
    VISION_HIDDEN_SIZE,
    VISION_MODEL_ID,
    VISION_SELECTED_LAYERS,
    resolve_model_path,
    setup_hf_env,
)
setup_hf_env()

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoImageProcessor,
    AutoModelForCausalLM,
    AutoTokenizer,
    SiglipVisionModel,
)

from .projectors import BaseProjector, ProjectorOutput, build_projector

IMAGE_SENTINEL = "<|anime_image|>"


@dataclass
class GenerationResult:
    text: str
    tokens: list[str]
    ttft_ms: float
    llm_prefill_ms: float
    total_ms: float
    tokens_per_sec: float
    peak_vram_mb: float
    num_visual_tokens: int
    visual_kv_kb: float
    # X-Ray 可选返回：每个生成词对应的 (14, 14) 归一化空间注意力图，以及多层视觉门控均值
    word_heatmaps: Optional[list[tuple[str, np.ndarray]]] = None
    global_heatmap: Optional[np.ndarray] = None
    layer_gate_maps: Optional[np.ndarray] = None  # (3, 14, 14)


def build_chat_prompt(
    tokenizer: AutoTokenizer,
    user_text: str,
    lang: str = "zh",
    history: Optional[list[tuple[str, str]]] = None,
    include_image_in_first_turn: bool = True,
) -> str:
    """
    构造与 Qwen3 原生对话模板完全对齐的多模态 Prompt（显式关闭 <think> 思考冗余，确保低延迟直出）。
    """
    sys_prompt = SYSTEM_PROMPT_ZH if lang == "zh" else SYSTEM_PROMPT_EN
    messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]

    if history:
        for idx, (u_msg, a_msg) in enumerate(history):
            if idx == 0 and include_image_in_first_turn and IMAGE_SENTINEL not in u_msg:
                u_msg = f"{IMAGE_SENTINEL}\n{u_msg}"
            messages.append({"role": "user", "content": u_msg})
            messages.append({"role": "assistant", "content": a_msg})
        cur_u = user_text
    else:
        cur_u = f"{IMAGE_SENTINEL}\n{user_text}" if (include_image_in_first_turn and IMAGE_SENTINEL not in user_text) else user_text

    messages.append({"role": "user", "content": cur_u})

    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


class AnimeMiniVLM(nn.Module):
    """面向动漫插画的轻量多模态视觉语言模型（纯 PyTorch 组装与训练/推理引擎）。"""

    def __init__(
        self,
        llm_model_id: str,
        projector_type: str = "mlgc",
        num_visual_tokens: int = 49,
        use_multilayer: bool = True,
        use_semantic_attn: bool = True,
        load_vision_encoder: bool = True,
        vision_model_id: str = VISION_MODEL_ID,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        attn_implementation: str = "sdpa",
    ):
        super().__init__()
        setup_hf_env()

        self.llm_model_id = llm_model_id
        self.vision_model_id = vision_model_id
        self.projector_type = projector_type
        self.num_visual_tokens = num_visual_tokens
        self.use_multilayer = use_multilayer
        self.use_semantic_attn = use_semantic_attn
        self.torch_dtype = torch_dtype
        self.selected_layers = VISION_SELECTED_LAYERS

        # 1. 加载 Tokenizer（注册图像占位符用于精准切分前缀与后缀文本，不改变词表权重大小）
        llm_path = resolve_model_path(llm_model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(llm_path, trust_remote_code=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 2. 加载语言模型底座（BF16，默认冻结，Stage-2 可挂载轻量 LoRA；Windows 下显式关闭依赖 triton 的 Hub kernels）
        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_path,
            dtype=torch_dtype,
            attn_implementation=attn_implementation,
            use_kernels=False,
        )
        if hasattr(self.llm, "use_kernels"):
            self.llm.use_kernels = False
        self.llm_dim = int(self.llm.config.hidden_size)
        for p in self.llm.parameters():
            p.requires_grad = False

        # 3. 加载视觉编码器（推理与在线模式必载；离线预缓存特征训练模式可跳过以省显存）
        self.vision_encoder: Optional[SiglipVisionModel] = None
        self.image_processor: Optional[AutoImageProcessor] = None
        if load_vision_encoder:
            self.load_vision_backbone(device=device)

        # 4. 实例化自研/对比跨模态桥接器（以 float32 保存主权重，前向按 autocast/dtype 对齐，保证训练数值稳定）
        self.projector: BaseProjector = build_projector(
            projector_type=projector_type,
            vision_dim=VISION_HIDDEN_SIZE,
            llm_dim=self.llm_dim,
            num_tokens=num_visual_tokens,
            num_layers=len(self.selected_layers),
            use_multilayer=use_multilayer,
            use_semantic_attn=use_semantic_attn,
        )
        self.actual_num_visual_tokens = self.projector.num_tokens

        self.to(device)

    def load_vision_backbone(self, device: str | torch.device = "cuda") -> None:
        if self.vision_encoder is None:
            vis_path = resolve_model_path(self.vision_model_id)
            self.image_processor = AutoImageProcessor.from_pretrained(vis_path)
            self.vision_encoder = SiglipVisionModel.from_pretrained(
                vis_path,
                dtype=self.torch_dtype,
            )
            self.vision_encoder.eval()
            for p in self.vision_encoder.parameters():
                p.requires_grad = False
            self.vision_encoder.to(device)

    def enable_lora(
        self,
        r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: Optional[list[str]] = None,
    ) -> None:
        """Stage-2 指令微调：给语言模型挂载轻量 LoRA 适配器。"""
        if isinstance(self.llm, PeftModel):
            return
        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        lora_cfg = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        self.llm = get_peft_model(self.llm, lora_cfg)

    def enable_gradient_checkpointing(self) -> None:
        """开启梯度检查点，在 8GB 显卡上训练 Qwen3-1.7B 时大幅降低激活显存。"""
        self.llm.config.use_cache = False
        self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(self.llm, "enable_input_require_grads"):
            self.llm.enable_input_require_grads()

    def get_input_embeddings_layer(self) -> nn.Module:
        return self.llm.get_input_embeddings()

    @torch.no_grad()
    def encode_images_multilayer(self, images: list[Image.Image] | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        将原始 PIL 图像列表送入冻结的 SigLIP2，抽取浅/中/深三层视觉特征 (B, 3, 196, 768) 及全局池化特征 (B, 768)。
        """
        assert self.vision_encoder is not None and self.image_processor is not None, "视觉编码器未加载"
        device = next(self.vision_encoder.parameters()).device
        if isinstance(images, torch.Tensor):
            pixel_values = images.to(device=device, dtype=self.torch_dtype)
        else:
            rgb_images = [img.convert("RGB") for img in images]
            inputs = self.image_processor(images=rgb_images, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=device, dtype=self.torch_dtype)

        outputs = self.vision_encoder(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        hs = outputs.hidden_states  # tuple of 13 tensors: (0=embed, 1..12=layers)
        selected = torch.stack([hs[idx] for idx in self.selected_layers], dim=1)  # (B, 3, 196, 768)
        pooled = outputs.pooler_output if outputs.pooler_output is not None else hs[-1].mean(dim=1)
        return selected, pooled

    def project_visual_features(
        self,
        vision_feats: torch.Tensor,
        return_aux: bool = False,
    ) -> ProjectorOutput:
        """经跨模态桥接器将视觉特征映射并压缩至 LLM 嵌入空间。"""
        proj_dtype = next(self.projector.parameters()).dtype
        out = self.projector(vision_feats.to(dtype=proj_dtype), return_aux=return_aux)
        out.visual_embeds = out.visual_embeds.to(dtype=self.torch_dtype)
        return out

    def _embed_text_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb_layer = self.get_input_embeddings_layer()
        return emb_layer(input_ids).to(dtype=self.torch_dtype)

    def forward(
        self,
        vision_feats: torch.Tensor,
        prefix_ids: list[torch.Tensor],
        suffix_ids: list[torch.Tensor],
        answer_ids: list[torch.Tensor],
    ) -> torch.Tensor:
        """
        多模态自回归前向传播：
        对每条样本按 [prefix_embeds, visual_embeds, suffix_embeds, answer_embeds] 拼接，
        仅在 answer_embeds 区域计算交叉熵损失（prefix/visual/suffix 处 labels = -100）。
        """
        device = vision_feats.device
        proj_out = self.project_visual_features(vision_feats, return_aux=False)
        vis_embeds = proj_out.visual_embeds  # (B, K, D_l)
        bsz, n_vis, d_l = vis_embeds.shape

        seq_embeds_list: list[torch.Tensor] = []
        seq_labels_list: list[torch.Tensor] = []
        max_len = 0

        for i in range(bsz):
            p_ids = prefix_ids[i].to(device)
            s_ids = suffix_ids[i].to(device)
            a_ids = answer_ids[i].to(device)

            p_emb = self._embed_text_ids(p_ids)
            s_emb = self._embed_text_ids(s_ids)
            a_emb = self._embed_text_ids(a_ids)
            v_emb = vis_embeds[i]

            full_emb = torch.cat([p_emb, v_emb, s_emb, a_emb], dim=0)  # (L_i, D_l)
            ignore_len = p_ids.size(0) + n_vis + s_ids.size(0)
            full_lab = torch.cat([
                torch.full((ignore_len,), -100, dtype=torch.long, device=device),
                a_ids,
            ], dim=0)

            seq_embeds_list.append(full_emb)
            seq_labels_list.append(full_lab)
            if full_emb.size(0) > max_len:
                max_len = full_emb.size(0)

        # 右侧 Padding 成整齐 Batch 张量
        padded_embeds = torch.zeros((bsz, max_len, d_l), dtype=self.torch_dtype, device=device)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        padded_labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)

        for i in range(bsz):
            L = seq_embeds_list[i].size(0)
            padded_embeds[i, :L, :] = seq_embeds_list[i]
            attention_mask[i, :L] = 1
            padded_labels[i, :L] = seq_labels_list[i]

        outputs = self.llm(
            inputs_embeds=padded_embeds,
            attention_mask=attention_mask,
            labels=padded_labels,
            use_cache=False,
            return_dict=True,
        )
        return outputs.loss

    def _split_prompt_around_image(self, prompt_str: str) -> tuple[torch.Tensor, torch.Tensor]:
        """将包含 IMAGE_SENTINEL 的对话模板精准切分为前缀 token 与后缀 token。"""
        if IMAGE_SENTINEL in prompt_str:
            pre_str, suf_str = prompt_str.split(IMAGE_SENTINEL, 1)
        else:
            pre_str, suf_str = "", prompt_str
        pre_ids = self.tokenizer(pre_str, add_special_tokens=False, return_tensors="pt").input_ids[0]
        suf_ids = self.tokenizer(suf_str, add_special_tokens=False, return_tensors="pt").input_ids[0]
        return pre_ids, suf_ids

    @torch.no_grad()
    def generate_response(
        self,
        image: Image.Image | torch.Tensor,
        user_text: str,
        lang: str = "zh",
        history: Optional[list[tuple[str, str]]] = None,
        max_new_tokens: int = 180,
        temperature: float = 0.2,
        top_p: float = 0.9,
        do_sample: bool = False,
        repetition_penalty: float = 1.12,
        return_xray: bool = False,
    ) -> GenerationResult:
        """
        端到端多模态推理（手写带 KV-Cache 的贪心/核采样解码循环）：
        - 精确测量首字延迟（TTFT ms）、吞吐率（tokens/s）与峰值显存（MB）；
        - 开启 return_xray=True 时，实时提取每个生成词对原图 14x14 空间的跨模态注意力热力图！
        """
        self.eval()
        device = next(self.projector.parameters()).device
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        t_start = time.perf_counter()

        # 1. 视觉编码（支持直接传入原始 PIL 图或预缓存的视觉特征张量）
        if isinstance(image, Image.Image):
            self.load_vision_backbone(device=device)
            vis_feats, _ = self.encode_images_multilayer([image])
        else:
            vis_feats = image.to(device=device, dtype=self.torch_dtype)
            if vis_feats.ndim == 3:
                vis_feats = vis_feats.unsqueeze(0)

        proj_out = self.project_visual_features(vis_feats, return_aux=return_xray)
        v_emb = proj_out.visual_embeds  # (1, K, D_l)
        n_vis = v_emb.size(1)

        # 2. 构造完整多模态初始输入嵌入
        prompt_str = build_chat_prompt(
            self.tokenizer,
            user_text=user_text,
            lang=lang,
            history=history,
            include_image_in_first_turn=True,
        )
        pre_ids, suf_ids = self._split_prompt_around_image(prompt_str)
        pre_ids = pre_ids.to(device)
        suf_ids = suf_ids.to(device)

        vis_start = pre_ids.size(0)
        vis_end = vis_start + n_vis

        inputs_embeds = torch.cat([
            self._embed_text_ids(pre_ids).unsqueeze(0),
            v_emb,
            self._embed_text_ids(suf_ids).unsqueeze(0),
        ], dim=1)  # (1, L_prompt, D_l)

        # 如果开启 X-Ray 透视，临时将注意力后端切至 eager 以便取出真实注意力权重矩阵
        base_llm = self.llm.get_base_model() if isinstance(self.llm, PeftModel) else self.llm
        prev_use_cache = getattr(base_llm.config, "use_cache", True)
        base_llm.config.use_cache = True
        prev_attn_impl = getattr(base_llm.config, "_attn_implementation", None)
        if return_xray:
            try:
                base_llm.set_attn_implementation("eager")
            except Exception:
                pass

        eos_ids = {self.tokenizer.eos_token_id}
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)

        # 3. Prefill 阶段（计算首字 logits 与 KV-Cache）
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_prefill = time.perf_counter()
        out = self.llm(
            inputs_embeds=inputs_embeds,
            use_cache=True,
            output_attentions=return_xray,
            return_dict=True,
        )
        past_key_values = out.past_key_values
        next_logits = out.logits[:, -1, :]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_now = time.perf_counter()
        ttft_ms = (t_now - t_start) * 1000.0
        llm_prefill_ms = (t_now - t_prefill) * 1000.0

        generated_ids: list[int] = []
        raw_token_vis_attns: list[np.ndarray] = []

        def _extract_vis_attn(attentions_tuple: Optional[tuple[torch.Tensor, ...]]) -> Optional[np.ndarray]:
            if not attentions_tuple:
                return None
            # 聚合后半深层（最具语义对齐性）的平均注意力头权重: (K,)
            n_layers = len(attentions_tuple)
            top_layers = attentions_tuple[max(0, n_layers // 2):]
            weights = []
            for layer_a in top_layers:
                # layer_a: (1, H, q_len, k_len) -> 取最后一个 query 对 [vis_start:vis_end] 的注意力
                w = layer_a[0, :, -1, vis_start:vis_end].float().mean(dim=0)
                weights.append(w)
            vec = torch.stack(weights, dim=0).mean(dim=0)  # (K,)
            return vec.cpu().numpy()

        def _sample_next(logits: torch.Tensor) -> int:
            if repetition_penalty > 1.0 and generated_ids:
                logits = logits.clone()
                uniq_ids = list(set(generated_ids[-64:]))
                scores = logits[:, uniq_ids]
                logits[:, uniq_ids] = torch.where(
                    scores < 0, scores * repetition_penalty, scores / repetition_penalty
                )
            if not do_sample or temperature <= 1e-5:
                return int(torch.argmax(logits, dim=-1).item())
            scaled = logits / temperature
            probs = F.softmax(scaled, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                mask = cum_probs - sorted_probs > top_p
                sorted_probs[mask] = 0.0
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                pick = torch.multinomial(sorted_probs, num_samples=1)
                return int(sorted_idx.gather(-1, pick).item())
            return int(torch.multinomial(probs, num_samples=1).item())

        first_attn = _extract_vis_attn(out.attentions) if return_xray else None
        next_tok = _sample_next(next_logits)

        # 4. Decode 阶段（自回归逐 Token 生成）
        for step in range(max_new_tokens):
            if next_tok in eos_ids:
                break
            generated_ids.append(next_tok)
            if return_xray and first_attn is not None:
                raw_token_vis_attns.append(first_attn)

            tok_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            tok_emb = self._embed_text_ids(tok_tensor)
            step_out = self.llm(
                inputs_embeds=tok_emb,
                past_key_values=past_key_values,
                use_cache=True,
                output_attentions=return_xray,
                return_dict=True,
            )
            past_key_values = step_out.past_key_values
            first_attn = _extract_vis_attn(step_out.attentions) if return_xray else None
            next_tok = _sample_next(step_out.logits[:, -1, :])

        if return_xray and prev_attn_impl:
            try:
                base_llm.set_attn_implementation(prev_attn_impl)
            except Exception:
                pass
        base_llm.config.use_cache = prev_use_cache

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        else:
            peak_vram_mb = 0.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        n_gen = max(1, len(generated_ids))
        decode_sec = max(1e-4, (total_ms - ttft_ms) / 1000.0)
        tps = (max(0, len(generated_ids) - 1) / decode_sec) if len(generated_ids) > 1 else (n_gen / max(1e-4, total_ms / 1000.0))

        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        # 清洗偶发残留的空 <think> 标记
        if "</think>" in text:
            text = text.split("</think>", 1)[-1].strip()
        tok_strs = [self.tokenizer.decode([tid], skip_special_tokens=True) for tid in generated_ids]

        # 5. 将压缩视觉 Token 的注意力经 routing_weights (K, 196) 反投影回原图 14x14 热力图
        word_heatmaps = None
        global_heatmap = None
        layer_gate_maps = None

        if return_xray and raw_token_vis_attns and proj_out.routing_weights is not None:
            routing_np = proj_out.routing_weights[0].float().cpu().numpy()  # (K, 196)
            word_heatmaps = []
            all_maps = []
            for tok_s, attn_k in zip(tok_strs, raw_token_vis_attns):
                patch_w = attn_k @ routing_np  # (196,)
                grid = patch_w.reshape(14, 14)
                g_min, g_max = grid.min(), grid.max()
                grid_norm = (grid - g_min) / (g_max - g_min + 1e-8)
                all_maps.append(grid_norm)
                if tok_s.strip():
                    word_heatmaps.append((tok_s, grid_norm))
            if all_maps:
                g_avg = np.mean(all_maps, axis=0)
                global_heatmap = (g_avg - g_avg.min()) / (g_avg.max() - g_avg.min() + 1e-8)

        if return_xray and proj_out.layer_gates is not None:
            # (196, 3) -> (3, 14, 14) 分别对应浅层 L4 / 中层 L8 / 深层 L12 空间门控图
            lg = proj_out.layer_gates[0].float().cpu().numpy()  # (196, 3)
            layer_gate_maps = lg.T.reshape(lg.shape[1], 14, 14)

        # 理论视觉 KV-Cache 占用 (KB): 2 (K&V) * n_layers * n_kv_heads * head_dim * n_vis * 2 bytes (bf16)
        cfg = base_llm.config
        n_kv_layers = getattr(cfg, "num_hidden_layers", 28)
        n_kv_heads = getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 8))
        head_dim = getattr(cfg, "head_dim", cfg.hidden_size // getattr(cfg, "num_attention_heads", 16))
        visual_kv_kb = (2 * n_kv_layers * n_kv_heads * head_dim * n_vis * 2) / 1024.0

        return GenerationResult(
            text=text,
            tokens=tok_strs,
            ttft_ms=round(ttft_ms, 2),
            llm_prefill_ms=round(llm_prefill_ms, 2),
            total_ms=round(total_ms, 2),
            tokens_per_sec=round(tps, 2),
            peak_vram_mb=round(peak_vram_mb, 1),
            num_visual_tokens=n_vis,
            visual_kv_kb=round(visual_kv_kb, 1),
            word_heatmaps=word_heatmaps,
            global_heatmap=global_heatmap,
            layer_gate_maps=layer_gate_maps,
        )

    def save_checkpoint(self, save_dir: Path, extra_meta: Optional[dict[str, Any]] = None) -> None:
        """轻量化保存：仅保存自研桥接器权重 + （可选）LoRA 适配器权重 + 元配置，不重复复制数 GB 基座！"""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "llm_model_id": self.llm_model_id,
            "vision_model_id": self.vision_model_id,
            "projector_type": self.projector_type,
            "num_visual_tokens": self.actual_num_visual_tokens,
            "use_multilayer": self.use_multilayer,
            "use_semantic_attn": self.use_semantic_attn,
            "has_lora": isinstance(self.llm, PeftModel),
        }
        if extra_meta:
            meta.update(extra_meta)
        import json
        with open(save_dir / "vlm_config.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        torch.save(self.projector.state_dict(), save_dir / "projector.pt")
        if isinstance(self.llm, PeftModel):
            self.llm.save_pretrained(save_dir / "lora_adapter")

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_dir: Path,
        load_vision_encoder: bool = True,
        device: str | torch.device = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        merge_lora: bool = True,
    ) -> "AnimeMiniVLM":
        """从轻量化检查点一键恢复完整的 AnimeMiniVLM 模型；推理期默认执行 LoRA 重参数化合并以消除额外延迟。"""
        import json
        ckpt_dir = Path(ckpt_dir)
        with open(ckpt_dir / "vlm_config.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        model = cls(
            llm_model_id=meta["llm_model_id"],
            projector_type=meta["projector_type"],
            num_visual_tokens=meta["num_visual_tokens"],
            use_multilayer=meta.get("use_multilayer", True),
            use_semantic_attn=meta.get("use_semantic_attn", True),
            load_vision_encoder=load_vision_encoder,
            vision_model_id=meta.get("vision_model_id", VISION_MODEL_ID),
            torch_dtype=torch_dtype,
            device=device,
        )
        state = torch.load(ckpt_dir / "projector.pt", map_location=device, weights_only=True)
        model.projector.load_state_dict(state)

        lora_path = ckpt_dir / "lora_adapter"
        if meta.get("has_lora", False) and lora_path.exists():
            peft_m = PeftModel.from_pretrained(model.llm, str(lora_path))
            if merge_lora:
                model.llm = peft_m.merge_and_unload()
                if hasattr(model.llm, "use_kernels"):
                    model.llm.use_kernels = False
            else:
                model.llm = peft_m
            model.llm.to(device)
        model.eval()
        return model
