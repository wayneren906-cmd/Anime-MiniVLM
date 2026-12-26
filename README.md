# Anime-MiniVLM

**面向风格化动漫插画的端侧轻量化多模态视觉语言模型（8 GB 单卡可训练、可部署）**

基于冻结视觉编码器 **SigLIP2-B/16** 与轻量语言底座 **Qwen3-1.7B**，纯 PyTorch 从底层实现跨模态序列拼接、因果掩码、两阶段训练、推理期 LoRA 无损合并（$W + \frac{\alpha}{r}BA$），以及 **75% 视觉 Token 压缩桥接器 MLGC-V2**（$196 \to 49$ Tokens，单图视觉 KV-Cache 由 `21.44 MB` 降至 `5.36 MB`），并配套完全离线的本地交互工作台（FastAPI + 原生前端）。

<p align="center">
  <img src="outputs/figures/fig1_architecture.svg" alt="Anime-MiniVLM Architecture" width="96%" />
</p>

---

## 核心特性

- **近零稀释残差多层视觉门控（Residual MLVG, +0.45 M）**：融合 SigLIP2 浅层 $L_4$（线条/色块）、中层 $L_8$（瞳色/饰品）与深层 $L_{12}$（构图/语义），通过门控末层零初始化与残差缩放保持初始 $L_{12}$ 主干不被破坏。
- **空间-语义双路混合压缩（$196 \to 49$ Tokens）**：主路以无中间低维瓶颈的 $2\times2$ PixelShuffle 保留 $7\times7$ 空间锚点；支路以 8-Head Cross-Attention 聚合全局语义并导出混合注意力路由矩阵供逐词视觉溯源（X-Ray）。
- **严谨实验验证体系**：
  - 全量 **600 张未见测试集**（`eval_test.jsonl`）统一评测 5 类跨模态桥接架构 + 2×2 内部组件消融 + 阶段消融（共 8 组检查点）；
  - 40 图批量解码等价性门禁、10,000 次整图配对 Bootstrap 95% 置信区间与 Holm-Bonferroni 多重比较校正；
  - 1→32 帧多图序列扩展实测与 Qwen3-1.7B 逐层图文对齐演化分析。
- **完全离线单屏工作台**：集成多轮双语问答与 X-Ray 逐词热力可视化、Danbooru 提示词与结构化属性卡反推、本地离线混合图库检索，以及单卡 8 GB 安全热切换双模型同屏对比。

---

## 实验结果（完整 600 图未见测试集）

所有实验在单张 **RTX 4060 Laptop 8 GB (BF16)**、相同数据划分（`AnimeOmni` commit `34794e1` 前 28 分片经 SFW 清洗后 8,598 张，按作品 ID 零泄漏划分 `7,398 / 600 / 600`）与一致优化配置下完成。

### 1. 五类桥接架构与 2×2 内部组件消融对比

| 桥接器方案 | 参数量 | 视觉 Tokens (KV) | S1 / S2 Val Loss ↓ | 中文 ROUGE-L | 英文 ROUGE-L | 属性 Macro-F1 | 发色 / 瞳色 F1 | Tag-F1 |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: |
| Linear（基线 1） | 1.58 M | 196 (21.44 MB) | 1.912 / 1.102 | 33.53 | 40.44 | 34.03 | 38.6 / 31.2 | 21.30 |
| LLaVA-MLP（无压缩上限） | 5.77 M | 196 (21.44 MB) | 1.665 / 1.059 | 35.59 | 42.75 | 36.03 | 41.2 / 33.0 | 24.57 |
| Perceiver（基线 3） | 15.42 M | 49 (5.36 MB) | 1.975 / 1.266 | 31.24 | 38.56 | 24.96 | 20.7 / 14.3 | 18.95 |
| PixelShuffle（基线 4, `00`） | 10.50 M | 49 (5.36 MB) | 1.808 / 1.209 | 33.46 | 40.99 | 29.54 | 27.8 / 21.0 | 21.31 |
| MLGC-V2（仅 Stage-1） | 17.44 M | 49 (5.36 MB) | 1.753 / — | 33.39 | 40.95 | 31.04 | 33.7 / 22.4 | 0.00 |
| MLGC-V2 (w/o MLVG, `01`) | 16.99 M | 49 (5.36 MB) | 1.832 / 1.222 | 33.73 | 40.63 | 30.96 | 33.8 / 23.3 | 21.42 |
| MLGC-V2 (w/o SemAttn, `10`) | 10.94 M | 49 (5.36 MB) | 1.766 / 1.197 | 34.63 | 42.02 | **35.51** | **39.5 / 32.3** | **23.90** |
| **MLGC-V2（完整版, `11`）** | **17.44 M** | **49 (5.36 MB)** | **1.753 / 1.196** | **34.84** | **42.11** | **34.50** | **35.3 / 30.0** | **22.59** |

> **关键发现**：
> - **相对同压缩率最强基线 PixelShuffle**：MLGC-V2 完整版全指标统计显著领先（Holm 校正均满足 $p_{\text{holm}} \le 0.003$），双语 ROUGE-L 均值 `+1.25`（95% CI `[+0.88, +1.63]`）、属性 F1 `+4.96`（`[+2.98, +6.93]`）、Tag-F1 `+1.28`（`[+0.66, +1.91]`）。
> - **相对无压缩上限 LLaVA-MLP**：避开了 8 GB 单卡 Stage-2 `batch=2` OOM（压测峰值 9,085 MB），总训练耗时减少 36%（186.3 → 118.6 min），并保留 97.9% 中文、98.5% 英文 ROUGE-L 及 95.8% 属性 F1（差值 `-1.53%`，95% CI `[-3.52, +0.39]` 含 0）。
> - **2×2 内部消融与实用选型**：仅 `+0.45 M` 的 **Residual MLVG** 贡献了绝大部分核心精度收益（主效应：属性 F1 `+4.76`、双语 R-L `+1.20`、`w/o SemAttn` 仅 10.94 M 即达属性 F1 `35.51%`）；而 `+6.49 M` 的并行 **SemAttn** 在小样本离散标签上呈负向交互（$I = -1.42, p_{\text{holm}} = 0.0004$），主要价值在于提供融合注意力路由可视化参考。**追求参数效率与属性识别精度推荐直接选用 `w/o SemAttn` 变体。**

<p align="center">
  <img src="outputs/figures/fig2_bridge_comparison.svg" alt="Bridge Comparison and Pareto Frontier" width="96%" />
</p>

### 2. 多帧视觉序列扩展实测（LLaVA-MLP 196T vs MLGC-V2 49T）

单图短序列处于计算延迟受限区，视觉压缩的核心推理红利在多图对比与多帧视频流场景集中释放（RTX 4060 8 GB BF16，附 64 文本 Token）：

| 输入帧数 | 总 Token (196T vs 49T) | Prefill 延迟 (ms) | 预填充提速 | 总 KV-Cache (MB) | 显存增量 (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 帧 | 260 vs 113 | 52.8 vs 44.2 | 1.19× | 28.4 vs 12.4 (-56.5%) | 110.2 vs 47.3 (-57.1%) |
| 4 帧 | 848 vs 260 | 128.6 vs 53.9 | 2.39× | 92.8 vs 28.4 (-69.3%) | 353.4 vs 111.7 (-68.4%) |
| 16 帧 | 3,200 vs 848 | 545.1 vs 133.5 | 4.08× | 350.0 vs 92.8 (-73.5%) | 1,335.5 vs 363.7 (-72.8%) |
| **32 帧** | **6,336 vs 1,632** | **1,260.2 vs 259.8** | **4.85×** | **693.0 vs 178.5 (-74.2%)** | **2,633.6 vs 701.3 (-73.4%)** |

### 3. 深层跨模态对齐演化（Qwen3-1.7B Layer 0 → 28）

<p align="center">
  <img src="outputs/figures/fig4_tsne_alignment.svg" alt="Deep Layer Alignment" width="96%" />
</p>

---

## 本地离线工作台展示

| 多轮细粒度追问 & X-Ray 注意力路由可视化 | Prompt 反推 & 属性抽取（含双语先验幻觉复盘） |
| :---: | :---: |
| <img src="outputs/screenshots/shot1_chat_xray.jpg" alt="Chat and X-Ray" width="100%" /> | <img src="outputs/screenshots/shot2_prompt_attr.jpg" alt="Prompt and Attributes" width="100%" /> |

<p align="center">
  <img src="outputs/screenshots/shot3_bridge_pk.jpg" alt="Bridge Hot-Swap Comparison" width="82%" />
</p>

---

## 快速开始

### 1. 环境安装（推荐使用 `uv`）

```bash
git clone https://github.com/wayneren906-cmd/Anime-MiniVLM.git
cd Anime-MiniVLM
uv sync
```

> 默认模型缓存与数据路径由 [`config.py`](config.py) 管理，可通过环境变量 `ANIME_MINIVLM_ROOT` 指定数据与缓存根目录（若在大陆网络环境默认启用 `HF_ENDPOINT=https://hf-mirror.com`，可自行覆盖）。

### 2. 下载预训练核心权重（推荐，免 15 小时重训）

已将 3 组核心推理权重（`exp1_mlgc_49`、`exp3_mlgc_49_no_sem_attn`、`exp1_mlp_196`，共 305 MB）托管在 [Releases v1.0.0](https://github.com/wayneren906-cmd/Anime-MiniVLM/releases/tag/v1.0.0)：

```bash
gh release download v1.0.0 -R wayneren906-cmd/Anime-MiniVLM -p anime-minivlm-core-checkpoints-v1.0.0.zip
unzip anime-minivlm-core-checkpoints-v1.0.0.zip -d .
uv run python app.py
```

### 3. 从零复现：数据构建与特征预提取

```bash
uv run python data_pipeline.py --all
```

### 4. 两阶段训练与组件消融

```bash
# 训练完整版 MLGC-V2（Stage-1 仅训桥接器 + Stage-2 联合 LoRA 微调）
uv run python train.py --projector mlgc --exp-name exp1_mlgc_49

# 训练 10.94M 最强属性变体（关闭并行语义支路）
uv run python train.py --projector mlgc --no-semantic-attn --exp-name exp3_mlgc_49_no_sem_attn

# 其余基线：--projector linear / mlp / perceiver / pixel_shuffle
```

### 5. 全量 600 图评测、统计检验与多帧基准

```bash
# 运行 600 张测试集批量统一评测
uv run python run_full600_suite.py

# 计算 2×2 因子主效应/交互效应、配对 Bootstrap 95% CI、Holm 校正与双路范数探针
uv run python analyze_review_metrics.py

# 实测 1/4/16/32 帧视觉序列延迟与显存扩展曲线
uv run python bench_multi_image.py

# 重新生成 SVG + 4× Retina 论文图表
uv run python generate_pro_figures.py
```

### 6. 启动本地离线工作台

```bash
uv run python app.py
# 默认监听 http://127.0.0.1:7860
```

---

## 项目结构

```text
Anime-MiniVLM/
├── model/
│   ├── anime_vlm.py              # SigLIP2 + Projector + Qwen3-1.7B 完整 VLM 与 LoRA 合并
│   └── projectors.py             # Linear / LLaVA-MLP / Perceiver / PixelShuffle / MLGC-V2
├── web_ui/
│   └── index.html                # 单屏极简科研风原生前端（零前端构建依赖）
├── app.py                        # FastAPI 离线多模态工作台后端
├── config.py                     # 模型标识、SFW 清洗标签集、路径与超参数
├── data_pipeline.py              # AnimeOmni 清洗、零泄漏划分与三层 SigLIP2 特征预提取
├── train.py                      # 两阶段训练脚本（含 8 GB 显存梯度累积配置）
├── eval_full600.py               # 批量贪心解码 600 图统一评测器（含等价性门禁）
├── run_full600_suite.py          # 8 组检查点批量评测入口
├── analyze_review_metrics.py     # 2×2 交互效应、整图配对 Bootstrap、Holm 校正与范数探针
├── anime_ontology.py             # 动漫角色四维细粒度属性本体词表（发色/瞳色/表情/服饰）
├── bench_multi_image.py          # 多帧视觉序列 Prefill 延迟与显存扩展基准
├── visualize_xray.py             # 逐词跨模态注意力反投影热力图渲染
├── gallery_index.py              # 本地离线图文混合检索引擎
├── generate_pro_figures.py       # 纯矢量 SVG + 4× Retina 图表生成引擎
├── demo_images/                  # 12 张全年龄测试示例插画
└── outputs/
    ├── figures/                  # 矢量 SVG 与高清 PNG 图表
    ├── screenshots/              # 工作台实测截图
    └── results/                  # 600 图汇总指标、统计分析与多帧基准 JSON
```

---

## 致谢与许可

- 视觉底座：[google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224)
- 语言底座：[Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
- 数据来源：[kurumikz/AnimeOmni](https://huggingface.co/datasets/kurumikz/AnimeOmni)（commit `34794e1`，CC-BY-4.0 许可）
- 本项目代码采用 [MIT License](LICENSE) 开源。
