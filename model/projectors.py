"""
纯 PyTorch 手写跨模态视觉-语言桥接器族（论文核心算法创新区）

包含 5 种同台公平对比的跨模态桥接架构：
1. LinearProjector (196 tokens)             —— 单层线性映射基线
2. MLPProjector (196 tokens)                —— LLaVA-1.5 经典两层 GELU MLP 基线
3. PixelShuffleProjector (49 tokens)        —— SmolVLM / InternVL 风格 2x2 空间静态压缩
4. PerceiverResamplerProjector (K tokens)   —— 可学习查询交叉注意力语义重采样
5. MultiLayerGatedCompressor (MLGC, K tokens) —— 本文核心创新：
   (a) 多层视觉特征自适应空间门控融合（Multi-Layer Visual Gating, MLVG）：
       动态融合 SigLIP2 浅层(L4 线条色彩)、中层(L8 服饰发饰)、深层(L12 语义构图) 特征；
   (b) 空间-语义双路混合视觉 Token 压缩（Hybrid Spatial-Semantic Compression, HSSC）：
       2D 空间网格锚点分支（保留画面拓扑布局）+ 跨全图 196 Patch 语义交叉注意力细化分支
       （带零初始化门控残差 tanh(alpha)），支持任意压缩预算 K ∈ {64, 49, 36, 16}。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ProjectorOutput:
    """桥接器统一输出结构，便于训练与 X-Ray 大脑透视可视化。"""
    visual_embeds: torch.Tensor                  # (B, K, llm_dim)
    routing_weights: Optional[torch.Tensor] = None  # (B, K, 196) 压缩 Token -> 原始 14x14 Patch 的映射权重
    layer_gates: Optional[torch.Tensor] = None      # (B, 196, M) 每个 Patch 对浅/中/深视觉层的门控权重


class BaseProjector(nn.Module):
    """所有跨模态桥接器的统一基类。"""

    def __init__(self, vision_dim: int, llm_dim: int, num_tokens: int, num_layers: int = 3):
        super().__init__()
        self.vision_dim = vision_dim
        self.llm_dim = llm_dim
        self.num_tokens = num_tokens
        self.num_layers = num_layers

    def _select_last_layer(self, vision_feats: torch.Tensor) -> torch.Tensor:
        """兼容 (B, 196, D) 或 (B, M, 196, D) 输入，取最后一层深层语义特征。"""
        if vision_feats.ndim == 4:
            return vision_feats[:, -1, :, :]
        return vision_feats

    def forward(self, vision_feats: torch.Tensor, return_aux: bool = False) -> ProjectorOutput:
        raise NotImplementedError


# ==============================================================================
# 1. 基线 1: 单层线性映射 LinearProjector (196 tokens)
# ==============================================================================
class LinearProjector(BaseProjector):
    def __init__(self, vision_dim: int, llm_dim: int, **kwargs):
        super().__init__(vision_dim=vision_dim, llm_dim=llm_dim, num_tokens=196)
        self.norm = nn.LayerNorm(vision_dim)
        self.proj = nn.Linear(vision_dim, llm_dim)

    def forward(self, vision_feats: torch.Tensor, return_aux: bool = False) -> ProjectorOutput:
        x = self._select_last_layer(vision_feats)  # (B, 196, Dv)
        out = self.proj(self.norm(x))              # (B, 196, Dl)
        routing = None
        if return_aux:
            eye = torch.eye(x.size(1), device=x.device, dtype=out.dtype).unsqueeze(0).expand(x.size(0), -1, -1)
            routing = eye
        return ProjectorOutput(visual_embeds=out, routing_weights=routing)


# ==============================================================================
# 2. 基线 2: LLaVA-1.5 两层 GELU MLP (196 tokens)
# ==============================================================================
class MLPProjector(BaseProjector):
    def __init__(self, vision_dim: int, llm_dim: int, **kwargs):
        super().__init__(vision_dim=vision_dim, llm_dim=llm_dim, num_tokens=196)
        self.net = nn.Sequential(
            nn.LayerNorm(vision_dim),
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, vision_feats: torch.Tensor, return_aux: bool = False) -> ProjectorOutput:
        x = self._select_last_layer(vision_feats)
        out = self.net(x)
        routing = None
        if return_aux:
            eye = torch.eye(x.size(1), device=x.device, dtype=out.dtype).unsqueeze(0).expand(x.size(0), -1, -1)
            routing = eye
        return ProjectorOutput(visual_embeds=out, routing_weights=routing)


# ==============================================================================
# 3. 基线 3: 空间像素重排压缩 PixelShuffleProjector (2x2 -> 49 tokens)
# ==============================================================================
class PixelShuffleProjector(BaseProjector):
    def __init__(self, vision_dim: int, llm_dim: int, scale_factor: int = 2, **kwargs):
        grid_out = 14 // scale_factor
        super().__init__(vision_dim=vision_dim, llm_dim=llm_dim, num_tokens=grid_out * grid_out)
        self.scale_factor = scale_factor
        self.grid_in = 14
        self.grid_out = grid_out
        in_dim = vision_dim * (scale_factor * scale_factor)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, vision_feats: torch.Tensor, return_aux: bool = False) -> ProjectorOutput:
        x = self._select_last_layer(vision_feats)  # (B, 196, Dv)
        bsz, _, dim = x.shape
        s = self.scale_factor
        g = self.grid_in
        # (B, 14, 14, D) -> (B, 7, 2, 7, 2, D) -> (B, 7, 7, 4*D) -> (B, 49, 4*D)
        x = x.view(bsz, g // s, s, g // s, s, dim)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(bsz, self.num_tokens, s * s * dim)
        out = self.net(x)

        routing = None
        if return_aux:
            # 每个 2x2 块均匀对应原始 4 个 Patch
            routing = torch.zeros(bsz, self.num_tokens, g * g, device=x.device, dtype=out.dtype)
            for r in range(self.grid_out):
                for c in range(self.grid_out):
                    k_idx = r * self.grid_out + c
                    for dr in range(s):
                        for dc in range(s):
                            p_idx = (r * s + dr) * g + (c * s + dc)
                            routing[:, k_idx, p_idx] = 1.0 / (s * s)
        return ProjectorOutput(visual_embeds=out, routing_weights=routing)


# ==============================================================================
# 4. 基线 4: Perceiver / Q-Former 风格可学习查询交叉注意力重采样 (K tokens)
# ==============================================================================
class CrossAttentionBlock(nn.Module):
    """手写标准多头交叉注意力 + FFN 模块（支持显式返回注意力权重用于可视化）。"""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)

        self.norm_ffn = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(
        self,
        queries: torch.Tensor,
        kv: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, n_q, dim = queries.shape
        n_kv = kv.size(1)

        q = self.q_proj(self.norm_q(queries)).view(bsz, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        kv_n = self.norm_kv(kv)
        k = self.k_proj(kv_n).view(bsz, n_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_n).view(bsz, n_kv, self.num_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, n_q, n_kv)
        attn_probs = F.softmax(attn_logits, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_probs_drop = self.attn_drop(attn_probs)

        context = torch.matmul(attn_probs_drop, v).transpose(1, 2).contiguous().view(bsz, n_q, dim)
        x = queries + self.out_proj(context)
        x = x + self.ffn(self.norm_ffn(x))

        avg_attn = attn_probs.mean(dim=1) if return_attn else None  # (B, n_q, n_kv)
        return x, avg_attn


class PerceiverResamplerProjector(BaseProjector):
    def __init__(
        self,
        vision_dim: int,
        llm_dim: int,
        num_tokens: int = 49,
        num_heads: int = 8,
        depth: int = 2,
        **kwargs,
    ):
        super().__init__(vision_dim=vision_dim, llm_dim=llm_dim, num_tokens=num_tokens)
        self.latents = nn.Parameter(torch.randn(1, num_tokens, vision_dim) * 0.02)
        self.kv_pos = nn.Parameter(torch.randn(1, 196, vision_dim) * 0.02)
        self.blocks = nn.ModuleList([
            CrossAttentionBlock(vision_dim, num_heads=num_heads, mlp_ratio=2.0)
            for _ in range(depth)
        ])
        self.out_norm = nn.LayerNorm(vision_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, vision_feats: torch.Tensor, return_aux: bool = False) -> ProjectorOutput:
        x = self._select_last_layer(vision_feats) + self.kv_pos
        bsz = x.size(0)
        q = self.latents.expand(bsz, -1, -1)
        last_attn = None
        for blk in self.blocks:
            q, attn = blk(q, x, return_attn=return_aux)
            last_attn = attn
        out = self.out_proj(self.out_norm(q))
        return ProjectorOutput(visual_embeds=out, routing_weights=last_attn)


# ==============================================================================
# 5. 本文核心创新: 多层视觉特征门控融合 + 空间-语义混合视觉压缩器 (MLGC)
# ==============================================================================
class MultiLayerVisualGate(nn.Module):
    """
    面向动漫插画的零稀释多层视觉特征自适应空间门控融合（Residual MLVG）：
    保留深层 L12 作为完整语义主干，为 14x14 每个空间 Patch 动态预测浅/中/深三层权重 g ∈ Δ^2，
    并通过可学习残差门控 tanh(beta) 注入浅层(L4 线条发色)与中层(L8 瞳色饰品)细粒度线索，
    既不稀释深层语义，又能精准强化风格化动漫插画的局部外观细节。
    """

    def __init__(self, vision_dim: int, num_layers: int = 3):
        super().__init__()
        self.num_layers = num_layers
        self.layer_norms = nn.ModuleList([nn.LayerNorm(vision_dim) for _ in range(num_layers)])
        self.gate_net = nn.Sequential(
            nn.Linear(vision_dim * num_layers, vision_dim // 4),
            nn.GELU(),
            nn.Linear(vision_dim // 4, num_layers),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        with torch.no_grad():
            bias = torch.zeros(num_layers)
            bias[-1] = 1.0
            self.gate_net[-1].bias.copy_(bias)
        # 残差融合幅度：初始柔和引入浅中层细节，训练中自适应放大
        self.mlvg_scale = nn.Parameter(torch.tensor(0.35))

    def forward(self, multi_layer_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            multi_layer_feats: (B, M, 196, D)
        Returns:
            fused: (B, 196, D)
            gates: (B, 196, M)
        """
        normed = [
            self.layer_norms[i](multi_layer_feats[:, i, :, :])
            for i in range(self.num_layers)
        ]
        concat = torch.cat(normed, dim=-1)  # (B, 196, M*D)
        gates = F.softmax(self.gate_net(concat), dim=-1, dtype=torch.float32).to(concat.dtype)  # (B, 196, M)

        stacked = torch.stack(normed, dim=2)  # (B, 196, M, D)
        mixed = torch.sum(stacked * gates.unsqueeze(-1), dim=2)  # (B, 196, D)
        h_deep = normed[-1]
        fused = h_deep + torch.tanh(self.mlvg_scale) * (mixed - h_deep)
        return fused, gates


class MultiLayerGatedCompressor(BaseProjector):
    """
    Multi-Layer Gated Hybrid Spatial-Semantic Compressor (MLGC-V2)
    支持任意完全平方数压缩预算 K ∈ {64 (8x8), 49 (7x7), 36 (6x6), 16 (4x4)}：
      1) Residual MLVG: 保留 L12 主干的零稀释多层视觉特征逐 Patch 门控融合（use_multilayer=False 可消融）
      2) Full-Capacity Spatial Trunk: 无信息瓶颈的高容量空间主路——
         K=49 时直接执行 2×2 PixelShuffle (3072→llm_dim 两层 GELU MLP)；
         其余 K 采用 Avg+Max 双池化拼接 (1536→llm_dim) 兼顾整体色调与高光细节
      3) Parallel Semantic Cross-Attention Branch: 空间锚点查询全图 196 高清融合 Patch，
         经可学习残差门控 tanh(alpha) 注入到空间主路输出中（use_semantic_attn=False 可消融），
         在不引入任何通道瓶颈的前提下补足全局语义关联与前景细节聚焦。
    """

    def __init__(
        self,
        vision_dim: int,
        llm_dim: int,
        num_tokens: int = 49,
        num_layers: int = 3,
        num_heads: int = 8,
        use_multilayer: bool = True,
        use_semantic_attn: bool = True,
        **kwargs,
    ):
        grid_out = int(round(math.sqrt(num_tokens)))
        assert grid_out * grid_out == num_tokens, f"num_tokens 需为完全平方数（如 64/49/36/16），收到 {num_tokens}"
        super().__init__(vision_dim=vision_dim, llm_dim=llm_dim, num_tokens=num_tokens, num_layers=num_layers)

        self.grid_in = 14
        self.grid_out = grid_out
        self.use_multilayer = use_multilayer
        self.use_semantic_attn = use_semantic_attn

        # 模块 1：零稀释多层视觉特征门控融合
        if use_multilayer:
            self.mlvg = MultiLayerVisualGate(vision_dim, num_layers=num_layers)
        else:
            self.single_norm = nn.LayerNorm(vision_dim)

        # 模块 2：无瓶颈全容量空间主路（直接映射到 llm_dim，完整保留 2x2 局部信息）
        spatial_in_dim = vision_dim * 4 if num_tokens == 49 else vision_dim * 2
        self.spatial_trunk = nn.Sequential(
            nn.LayerNorm(spatial_in_dim),
            nn.Linear(spatial_in_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

        # 模块 3：并行全局语义交叉注意力细化支路（以空间锚点查询全图 196 Patch，残差注入 llm_dim）
        if use_semantic_attn:
            self.query_pos = nn.Parameter(torch.randn(1, num_tokens, vision_dim) * 0.02)
            self.kv_pos = nn.Parameter(torch.randn(1, 196, vision_dim) * 0.02)
            self.cross_attn = CrossAttentionBlock(vision_dim, num_heads=num_heads, mlp_ratio=2.0)
            self.sem_to_llm = nn.Sequential(
                nn.LayerNorm(vision_dim),
                nn.Linear(vision_dim, llm_dim),
            )
            self.semantic_alpha = nn.Parameter(torch.tensor(0.20))

    def _spatial_trunk_forward(self, h_2d: torch.Tensor) -> torch.Tensor:
        """
        h_2d: (B, D, 14, 14) -> spatial_llm: (B, K, llm_dim)
        """
        bsz, dim, _, _ = h_2d.shape
        if self.num_tokens == 49:
            # 无损 2x2 PixelShuffle: (B, 14, 14, D) -> (B, 49, 4*D) -> (B, 49, llm_dim)
            x = h_2d.permute(0, 2, 3, 1).contiguous()
            x = x.view(bsz, 7, 2, 7, 2, dim).permute(0, 1, 3, 2, 4, 5).contiguous()
            x = x.view(bsz, 49, 4 * dim)
        else:
            # Avg + Max 双池化拼接，保留背景色调与局部发饰/眼眸高光
            p_avg = F.adaptive_avg_pool2d(h_2d, (self.grid_out, self.grid_out))
            p_max = F.adaptive_max_pool2d(h_2d, (self.grid_out, self.grid_out))
            x = torch.cat([p_avg, p_max], dim=1).flatten(2).transpose(1, 2).contiguous()  # (B, K, 2*D)
        return self.spatial_trunk(x)

    def _build_spatial_prior_routing(self, bsz: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """构造空间锚点分支对应的 K -> 196 空间先验权重矩阵，用于与交叉注意力融合可视化。"""
        k = self.num_tokens
        g_out = self.grid_out
        g_in = self.grid_in
        cy = torch.linspace(0.5, g_in - 0.5, g_out, device=device, dtype=torch.float32)
        cx = torch.linspace(0.5, g_in - 0.5, g_out, device=device, dtype=torch.float32)
        py = torch.arange(g_in, device=device, dtype=torch.float32) + 0.5
        px = torch.arange(g_in, device=device, dtype=torch.float32) + 0.5
        gy, gx = torch.meshgrid(cy, cx, indexing="ij")
        iy, ix = torch.meshgrid(py, px, indexing="ij")
        dist2 = (gy.reshape(-1, 1) - iy.reshape(1, -1)) ** 2 + (gx.reshape(-1, 1) - ix.reshape(1, -1)) ** 2
        sigma = max(1.0, (g_in / g_out) * 0.65)
        w = F.softmax(-dist2 / (2.0 * sigma * sigma), dim=-1)  # (K, 196)
        return w.unsqueeze(0).expand(bsz, k, 196).to(dtype)

    def forward(self, vision_feats: torch.Tensor, return_aux: bool = False) -> ProjectorOutput:
        layer_gates = None
        if self.use_multilayer and vision_feats.ndim == 4:
            h, layer_gates = self.mlvg(vision_feats)  # (B, 196, D), (B, 196, M)
        else:
            h = self.single_norm(self._select_last_layer(vision_feats))

        bsz, _, dim = h.shape
        h_2d = h.transpose(1, 2).contiguous().view(bsz, dim, self.grid_in, self.grid_in)

        # 主路：无损全容量空间重排/双池化 -> (B, K, llm_dim)
        spatial_llm = self._spatial_trunk_forward(h_2d)

        # 支路：并行全局语义交叉注意力细化 -> 门控残差注入 llm_dim
        routing = None
        if self.use_semantic_attn:
            q_anchor = F.adaptive_avg_pool2d(h_2d, (self.grid_out, self.grid_out)).flatten(2).transpose(1, 2).contiguous()
            sem_ctx, cross_attn = self.cross_attn(
                queries=q_anchor + self.query_pos,
                kv=h + self.kv_pos,
                return_attn=return_aux,
            )
            alpha = torch.tanh(self.semantic_alpha)
            out = spatial_llm + alpha * self.sem_to_llm(sem_ctx)
            if return_aux:
                spatial_prior = self._build_spatial_prior_routing(bsz, h.device, out.dtype)
                w_sem = float(alpha.abs().clamp(0.15, 0.85).item())
                routing = (1.0 - w_sem) * spatial_prior + w_sem * cross_attn
        else:
            out = spatial_llm
            if return_aux:
                routing = self._build_spatial_prior_routing(bsz, h.device, out.dtype)

        return ProjectorOutput(
            visual_embeds=out,
            routing_weights=routing,
            layer_gates=layer_gates,
        )


PROJECTOR_REGISTRY = {
    "linear": LinearProjector,
    "mlp": MLPProjector,
    "pixel_shuffle": PixelShuffleProjector,
    "perceiver": PerceiverResamplerProjector,
    "mlgc": MultiLayerGatedCompressor,
}


def build_projector(
    projector_type: str,
    vision_dim: int,
    llm_dim: int,
    num_tokens: int = 49,
    num_layers: int = 3,
    use_multilayer: bool = True,
    use_semantic_attn: bool = True,
) -> BaseProjector:
    """工厂函数：按配置实例化指定跨模态桥接器。"""
    key = projector_type.lower().strip()
    if key not in PROJECTOR_REGISTRY:
        raise ValueError(f"未知桥接器类型: {projector_type}，可选: {list(PROJECTOR_REGISTRY.keys())}")
    cls = PROJECTOR_REGISTRY[key]
    return cls(
        vision_dim=vision_dim,
        llm_dim=llm_dim,
        num_tokens=num_tokens,
        num_layers=num_layers,
        use_multilayer=use_multilayer,
        use_semantic_attn=use_semantic_attn,
    )
