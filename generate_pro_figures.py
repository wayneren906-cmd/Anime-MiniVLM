r"""
Anime-MiniVLM 顶会级（CVPR / NeurIPS / Nature 风格）矢量论文图表生成引擎

技术路线：
  - 使用 Python 从真实实验 JSON 与 Qwen3 逐层隐状态缓存生成精确数据驱动的纯矢量 SVG（支持无限缩放）；
  - 调用本机无头 Chrome（3× Retina 矢量光栅化 + 本机思源黑体 Noto Sans SC / Segoe UI Variable / Cascadia Mono）
    输出 300+ DPI 印刷级高清 PNG，并同步保留 .svg 矢量源文件！

输出文件（outputs/figures/）：
  1. fig1_architecture.{png, svg}      —— Anime-MiniVLM 整体架构与 MLGC-V2 张量流原理图
  2. fig2_bridge_comparison.{png, svg} —— 5 种桥接架构综合质量对比 + 精度-显存帕累托权衡前沿图
  3. fig3_ablation_evolution.{png, svg}—— 两阶段收敛哑铃图 + 两阶段消融与 V1→V2 演进分析图
  4. fig4_tsne_alignment.{png, svg}    —— 三联跨模态深层语义对齐图（对齐前/后 KDE+t-SNE + Qwen3 逐层演化曲线）
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config import CKPT_DIR, DEMO_IMAGES_DIR, FIGURES_DIR, RESULTS_DIR

# 统一出版级克制三元色板（普鲁士靛蓝 + 冷静钢灰蓝 + 暖沙古铜，零红蓝绿 AI 彩虹配色）
NAVY = "#1E3A5F"
TEAL = "#5B7B9A"         # 冷静钢灰蓝（替代绿色）
CYAN = "#476A8A"
OCHRE = "#9A6B3F"        # 暖沙古铜（替代亮橙）
CRIMSON = "#1E3A5F"      # 主焦点统一使用深普鲁士靛蓝
CRIMSON_SOFT = "#EEF3F9" # 浅雾靛蓝底色
COBALT = "#2C4C7C"
ACCENT_BRZ = "#8A5A2B"   # 暖古铜对比强调色
BRZ_SOFT = "#FAF6F0"
SLATE = "#64748B"
SLATE_LIGHT = "#94A3B8"
INK = "#18181B"
INK_2 = "#3F3F46"
GRID = "#E4E4E7"
BG_SOFT = "#F7F7F8"

FONT_SANS = "'Noto Sans SC', 'Segoe UI Variable Text', 'Microsoft YaHei', sans-serif"
FONT_DISP = "'Segoe UI Variable Display', 'Noto Sans SC', sans-serif"
FONT_MONO = "'Cascadia Mono', 'Segoe UI Variable', Consolas, monospace"
FONT_MATH = "'Cambria Math', 'Times New Roman', Georgia, serif"


def _find_chrome() -> Path:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("未找到本机 Chrome 或 Edge 浏览器用于矢量光栅化。")


def render_svg_to_png(svg_code: str, width: int, height: int, out_base: Path, scale: int = 4) -> None:
    """保存 .svg 矢量原图，并通过无头 Chrome 4× Retina 渲染为 600+ DPI 印刷级高清 PNG。"""
    svg_path = out_base.with_suffix(".svg")
    png_path = out_base.with_suffix(".png")
    svg_path.write_text(svg_code, encoding="utf-8")

    html_doc = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  html, body {{
    width: {width}px;
    height: {height}px;
    background: #ffffff;
    overflow: hidden;
  }}
  svg {{ display: block; width: {width}px; height: {height}px; }}
</style>
</head>
<body>{svg_code}</body>
</html>"""

    chrome = _find_chrome()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        html_p = td_p / "fig.html"
        raw_png = td_p / "raw.png"
        html_p.write_text(html_doc, encoding="utf-8")

        cmd = [
            str(chrome),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--no-sandbox",
            f"--force-device-scale-factor={scale}",
            f"--window-size={width},{height + 140}",
            f"--screenshot={raw_png}",
            html_p.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        with Image.open(raw_png) as im:
            im = im.convert("RGB")
            crop_h = min(im.height, height * scale)
            crop_w = min(im.width, width * scale)
            cropped = im.crop((0, 0, crop_w, crop_h))
            cropped.save(png_path, dpi=(400, 400), optimize=True)

    print(f"[ProFigure] Saved {png_path.name} ({crop_w}x{crop_h}px @ {scale}x Retina) + {svg_path.name}")


def _svg_open(w: int, h: int) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
<defs>
  <style>
    .t-title {{ font-family: {FONT_SANS}; font-size: 15px; font-weight: 700; fill: {INK}; }}
    .t-panel {{ font-family: {FONT_SANS}; font-size: 13.5px; font-weight: 700; fill: {INK}; }}
    .t-axis {{ font-family: {FONT_SANS}; font-size: 11.5px; font-weight: 600; fill: {INK_2}; }}
    .t-tick {{ font-family: {FONT_SANS}; font-size: 10.8px; font-weight: 500; fill: {SLATE}; }}
    .t-num {{ font-family: {FONT_DISP}; font-size: 10.5px; font-weight: 700; fill: {INK}; }}
    .t-mono {{ font-family: {FONT_MONO}; font-size: 10px; font-weight: 600; fill: {SLATE}; }}
    .t-math {{ font-family: {FONT_MATH}; font-size: 11.5px; font-style: italic; fill: {INK}; }}
    .t-label {{ font-family: {FONT_SANS}; font-size: 11px; font-weight: 600; fill: {INK}; }}
    .t-sub {{ font-family: {FONT_SANS}; font-size: 9.8px; font-weight: 500; fill: {SLATE}; }}
  </style>
  <marker id="arr-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#475569"/>
  </marker>
  <marker id="arr-crimson" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{CRIMSON}"/>
  </marker>
  <marker id="arr-ochre" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{OCHRE}"/>
  </marker>
  <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{TEAL}"/>
  </marker>
  <filter id="card-shadow" x="-5%" y="-5%" width="110%" height="114%">
    <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.06"/>
  </filter>
</defs>
<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>
"""


def _demo_thumb_data_url(size: int = 220) -> str:
    """将一张干净全年龄二次元测试图中心裁剪为正方形并转为 base64 内嵌进架构图 SVG。"""
    for name in ("demo_09_12736.jpg", "demo_03_344.jpg", "demo_01_6645.jpg"):
        p = DEMO_IMAGES_DIR / name
        if p.exists():
            with Image.open(p) as im:
                im = im.convert("RGB")
                w, h = im.size
                # 偏上中心裁剪，聚焦角色头部与上半身
                side = min(w, h)
                left = (w - side) // 2
                top = max(0, int((h - side) * 0.22))
                crop = im.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                crop.save(buf, format="JPEG", quality=92)
                return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return ""


# ==============================================================================
# Figure 1: 顶会出版级（Nature / Apple ML / NeurIPS 编辑部美学）高清晰度纯矢量架构图
#   色系规范：彻底摒弃“AI红蓝绿”彩虹配色，采用克制高级的三元出版色系——
#             建筑炭灰中性色（冻结底座）+ 深普鲁士靛蓝（核心创新与空间主路）+ 浅暖铜沙色（全局语义支路/LoRA）
# ==============================================================================
def build_fig1_architecture() -> None:
    W, H = 980, 566
    s = [_svg_open(W, H)]

    # 出版级克制低饱和三元色板（零红、零绿、零霓虹蓝，黑白印刷亦层次分明）
    INK_DK   = "#18181B"   # 主墨黑
    INK_MD   = "#3F3F46"   # 次级深灰
    INK_LT   = "#71717A"   # 辅助说明灰
    WIRE     = "#27272A"   # 标准信号线

    # 中性灰族（冻结视觉底座 / 通用模块 / 语言主干）
    NEU_BG   = "#F7F7F8"
    NEU_HD   = "#ECEEF0"
    NEU_BD   = "#52525B"

    # 深普鲁士靛蓝族（核心创新 MLGC-V2 与空间主路）
    IND_BG   = "#F2F5F9"
    IND_HD   = "#1E3A5F"
    IND_BD   = "#2C4C7C"
    IND_DK   = "#162C49"

    # 暖沙古铜族（并行语义支路与 Stage-2 LoRA 微调，与冷靛蓝形成柔和冷暖区分）
    BRZ_BG   = "#FAF6F0"
    BRZ_HD   = "#EFE6D8"
    BRZ_BD   = "#8A653A"
    BRZ_DK   = "#614424"

    s.append(f"""<defs>
      <style>
        .c-sec  {{ font-family: {FONT_SANS}; font-size: 13.5px; font-weight: 700; fill: {INK_DK}; }}
        .c-hd   {{ font-family: {FONT_SANS}; font-size: 12px;   font-weight: 700; fill: {INK_DK}; }}
        .c-mod  {{ font-family: {FONT_SANS}; font-size: 11.2px; font-weight: 600; fill: {INK_DK}; }}
        .c-txt  {{ font-family: {FONT_SANS}; font-size: 10.2px; font-weight: 400; fill: {INK_MD}; }}
        .c-eng  {{ font-family: 'Segoe UI Variable Text', 'Times New Roman', sans-serif; font-size: 10.8px; font-weight: 600; fill: {INK_DK}; }}
        .c-dim  {{ font-family: 'Times New Roman', Georgia, serif; font-size: 10.5px; font-weight: 400; fill: {INK_MD}; }}
        .c-math {{ font-family: 'Times New Roman', 'Cambria Math', serif; font-size: 11.2px; font-style: italic; fill: {INK_DK}; }}
      </style>
      <marker id="ar-dk" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{WIRE}"/>
      </marker>
      <marker id="ar-ind" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{IND_HD}"/>
      </marker>
      <marker id="ar-brz" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{BRZ_BD}"/>
      </marker>
    </defs>""")

    def rbox(x, y, w, h, fill="#FFFFFF", stroke=WIRE, sw=1.4, rx=4.5, dash=""):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>')

    def hdr_box(x, y, w, h, hdr_h, fill, hdr_fill, stroke, sw=1.5, rx=4.5):
        """带顶部纯平标题栏的出版级模块框（零阴影零渐变）。"""
        cid = f"clip-{x}-{y}"
        s.append(f'<clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}"/></clipPath>')
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"/>')
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{hdr_h}" fill="{hdr_fill}" clip-path="url(#{cid})"/>')
        s.append(f'<line x1="{x}" y1="{y+hdr_h}" x2="{x+w}" y2="{y+hdr_h}" stroke="{stroke}" stroke-width="1.0" opacity="0.55"/>')
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="none" stroke="{stroke}" stroke-width="{sw}"/>')

    def plus_node(cx, cy, r=13, stroke=IND_HD):
        s.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#FFFFFF" stroke="{stroke}" stroke-width="1.8"/>')
        d = r * 0.46
        s.append(f'<line x1="{cx-d:.1f}" y1="{cy}" x2="{cx+d:.1f}" y2="{cy}" stroke="{stroke}" stroke-width="1.8" stroke-linecap="round"/>')
        s.append(f'<line x1="{cx}" y1="{cy-d:.1f}" x2="{cx}" y2="{cy+d:.1f}" stroke="{stroke}" stroke-width="1.8" stroke-linecap="round"/>')

    # ==========================================================================
    # Panel (a): 整体端到端架构（一眼看懂 5 大阶段）(y = 14 .. 224)
    # ==========================================================================
    s.append('<text x="20" y="28" class="c-sec">(a) Anime-MiniVLM 整体架构</text>')

    # 1. 输入图像三维几何张量（纯灰阶/靛蓝线性三通道层叠 + 4×4 Patch 网格，零红绿蓝）
    tensor_layers = [
        (48, 66, "#E2E8F0", "#64748B"),
        (40, 74, "#F1F5F9", "#475569"),
        (32, 82, "#FFFFFF", IND_HD),
    ]
    for lx, ly, lbg, lbd in tensor_layers:
        s.append(f'<rect x="{lx}" y="{ly}" width="58" height="58" rx="1.5" fill="{lbg}" stroke="{lbd}" stroke-width="1.25"/>')
    for gi in range(1, 4):
        off = gi * (58.0 / 4.0)
        s.append(f'<line x1="{32+off:.1f}" y1="82" x2="{32+off:.1f}" y2="140" stroke="{IND_BD}" stroke-width="0.7" opacity="0.4"/>')
        s.append(f'<line x1="32" y1="{82+off:.1f}" x2="90" y2="{82+off:.1f}" stroke="{IND_BD}" stroke-width="0.7" opacity="0.4"/>')
    s.append('<text x="64" y="160" text-anchor="middle" class="c-hd">输入图像</text>')
    s.append('<text x="64" y="177" text-anchor="middle" class="c-dim">224×224×3</text>')

    # Arrow 1 -> 2
    s.append(f'<line x1="108" y1="112" x2="148" y2="112" stroke="{WIRE}" stroke-width="1.7" marker-end="url(#ar-dk)"/>')
    s.append('<text x="128" y="103" text-anchor="middle" class="c-dim">16×16</text>')
    s.append('<text x="128" y="128" text-anchor="middle" class="c-dim">Patch</text>')

    # 2. 视觉编码器 SigLIP2-B/16（中性灰冻结底座 + 三阶渐深特征层）
    hdr_box(152, 46, 138, 134, 38, NEU_BG, NEU_HD, NEU_BD, sw=1.4)
    s.append('<text x="221" y="63" text-anchor="middle" class="c-hd">SigLIP2-B/16</text>')
    s.append('<text x="221" y="78" text-anchor="middle" class="c-txt" style="font-size:9.5px;">视觉编码器（冻结 86M）</text>')
    vit_rows = [
        (93,  "Layer 1–4",  "#FFFFFF", "#71717A", "L4"),
        (121, "Layer 5–8",  "#F1F5F9", "#475569", "L8"),
        (149, "Layer 9–12", "#E2E8F0", IND_HD,    "L12"),
    ]
    for ry, rlbl, rbg, rbd, tag in vit_rows:
        rbox(164, ry, 114, 22, fill=rbg, stroke=rbd, sw=1.1, rx=3)
        s.append(f'<text x="221" y="{ry+15}" text-anchor="middle" class="c-eng" style="font-size:10.3px;">{rlbl}</text>')
        ym = ry + 11
        s.append(f'<line x1="278" y1="{ym}" x2="372" y2="{ym}" stroke="{WIRE}" stroke-width="1.4" marker-end="url(#ar-dk)"/>')
        s.append(f'<text x="330" y="{ym-4.5}" text-anchor="middle" class="c-dim" style="fill:{INK_DK};font-size:10px;"><tspan font-weight="700">{tag}</tspan> (196×768)</text>')

    # 3. 核心创新桥接器 MLGC-V2（深普鲁士靛蓝视觉焦点，冷静权威）
    hdr_box(376, 52, 158, 124, 34, IND_BG, IND_HD, IND_HD, sw=1.8)
    s.append('<text x="455" y="73" text-anchor="middle" class="c-hd" style="fill:#FFFFFF;font-size:12.5px;">MLGC-V2 桥接器</text>')
    s.append(f'<text x="455" y="106" text-anchor="middle" class="c-mod" style="fill:{INK_DK};">多层门控 · 混合压缩</text>')
    s.append(f'<text x="455" y="128" text-anchor="middle" class="c-eng" style="fill:{IND_HD};font-size:11.3px;font-weight:700;">196 → 49 Tokens (-75%)</text>')
    s.append(f'<text x="455" y="148" text-anchor="middle" class="c-txt" style="fill:{IND_DK};font-size:9.8px;">KV-Cache：21.44 → 5.36 MB</text>')
    s.append(f'<text x="455" y="166" text-anchor="middle" class="c-txt" style="font-size:9.5px;fill:{INK_LT};">可训练 17.44M · 内部见图 (b)</text>')

    # 清晰垂直虚线连向 (b)
    s.append(f'<line x1="455" y1="176" x2="455" y2="236" stroke="{IND_HD}" stroke-width="1.5" stroke-dasharray="5,3" marker-end="url(#ar-ind)"/>')
    s.append(f'<text x="463" y="210" class="c-txt" style="fill:{IND_HD};font-weight:600;font-size:9.8px;">放大展开</text>')

    # Arrow 3 -> 4 (49 视觉 Token 直入 Qwen3)
    s.append(f'<line x1="534" y1="112" x2="602" y2="112" stroke="{IND_HD}" stroke-width="2.0" marker-end="url(#ar-ind)"/>')
    s.append(f'<text x="568" y="102" text-anchor="middle" class="c-eng" style="fill:{IND_HD};font-size:10.8px;">49×2048</text>')
    s.append(f'<text x="568" y="128" text-anchor="middle" class="c-txt" style="fill:{IND_DK};">压缩视觉 Z</text>')

    # 4. Qwen3-1.7B 语言底座（建筑中性灰主干 + 暖沙虚线 LoRA 旁路，零AI绿）
    hdr_box(606, 46, 194, 134, 38, "#FAFAFA", NEU_HD, WIRE, sw=1.5)
    s.append(f'<text x="703" y="63" text-anchor="middle" class="c-hd" style="fill:{INK_DK};">Qwen3-1.7B 语言底座</text>')
    s.append(f'<text x="703" y="78" text-anchor="middle" class="c-txt" style="font-size:9.6px;">28 层 Transformer Decoder · BF16</text>')

    # 序列拼接直观条：[ 49 视觉 Z | 文本指令 Et ]
    rbox(618, 93, 76, 26, fill=IND_BG, stroke=IND_HD, sw=1.25, rx=3)
    s.append(f'<text x="656" y="110" text-anchor="middle" class="c-mod" style="fill:{IND_DK};font-size:10.3px;">49 视觉 Z</text>')
    rbox(698, 93, 90, 26, fill="#FFFFFF", stroke=NEU_BD, sw=1.1, rx=3)
    s.append('<text x="743" y="110" text-anchor="middle" class="c-mod" style="font-size:10.3px;">文本指令 E<tspan dy="2" font-size="7.8">t</tspan></text>')

    # Stage-2 LoRA 框（柔和暖沙古铜虚线框，高级克制）
    rbox(618, 128, 170, 42, fill=BRZ_BG, stroke=BRZ_BD, sw=1.2, rx=3, dash="4,2.5")
    s.append(f'<text x="703" y="146" text-anchor="middle" class="c-mod" style="fill:{BRZ_DK};font-size:10.4px;">主干冻结 + Stage-2 LoRA (r=16)</text>')
    s.append(f'<text x="703" y="162" text-anchor="middle" class="c-txt" style="fill:{BRZ_DK};font-size:9.6px;">推理期无损合并权重 W + BA</text>')

    # 下方文本指令入口箭头
    s.append(f'<line x1="743" y1="204" x2="743" y2="183" stroke="{WIRE}" stroke-width="1.5" marker-end="url(#ar-dk)"/>')
    s.append('<text x="743" y="218" text-anchor="middle" class="c-txt" style="font-weight:600;">双语文本指令输入 (L×2048)</text>')

    # Arrow 4 -> 5
    s.append(f'<line x1="800" y1="112" x2="834" y2="112" stroke="{WIRE}" stroke-width="1.7" marker-end="url(#ar-dk)"/>')

    # 5. 多任务端侧输出（纯白克制排版）
    hdr_box(838, 56, 122, 114, 30, "#FFFFFF", NEU_BG, NEU_BD, sw=1.4)
    s.append('<text x="899" y="75" text-anchor="middle" class="c-hd" style="font-size:11.5px;">多任务输出</text>')
    outs = [
        (104, "双语图文问答"),
        (131, "属性与 Tag 反推"),
        (158, "X-Ray 逐词热力图"),
    ]
    for oi, (oy, otxt) in enumerate(outs):
        s.append(f'<text x="899" y="{oy}" text-anchor="middle" class="c-mod" style="font-size:10.5px;">{otxt}</text>')
        if oi < 2:
            s.append(f'<line x1="850" y1="{oy+10}" x2="948" y2="{oy+10}" stroke="#E4E4E7" stroke-width="0.9"/>')

    # ==========================================================================
    # Panel (b): MLGC-V2 桥接器内部结构（冷靛蓝主路 vs 暖沙铜支路，高级耐看）(y = 240 .. 522)
    # ==========================================================================
    rbox(20, 240, 940, 282, fill="#FFFFFF", stroke=IND_BD, sw=1.45, rx=5.5, dash="6,4")
    s.append('<rect x="34" y="229" width="320" height="22" fill="#FFFFFF"/>')
    s.append(f'<text x="40" y="245" class="c-sec" style="fill:{IND_DK};">(b) MLGC-V2 内部结构（多层门控 + 双路压缩）</text>')

    # --- Column 1: ① 残差多层门控融合 (Residual MLVG) (x = 34 .. 292) ---
    l_cards = [
        (294, "L4",  "浅层色彩", "#FFFFFF", "#71717A"),
        (344, "L8",  "中层细节", "#F4F5F7", "#52525B"),
        (434, "L12", "深层语义", "#E8EEF5", IND_HD),
    ]
    for ly, lcode, lsub, lbg, lbd in l_cards:
        rbox(34, ly, 62, 34, fill=lbg, stroke=lbd, sw=1.2, rx=4)
        s.append(f'<text x="65" y="{ly+15}" text-anchor="middle" class="c-eng" style="fill:{INK_DK};font-size:11px;">{lcode}</text>')
        s.append(f'<text x="65" y="{ly+28}" text-anchor="middle" class="c-txt" style="font-size:8.8px;">{lsub}</text>')

    # MLVG 虚线功能区框（中性暖白底 + 柔和灰虚线，不抢主路视觉）
    rbox(112, 270, 180, 236, fill="#FAFAFA", stroke="#A1A1AA", sw=1.2, rx=5, dash="4,3")
    s.append(f'<text x="202" y="290" text-anchor="middle" class="c-hd" style="fill:{INK_DK};font-size:11.5px;">① 残差多层门控 (MLVG)</text>')

    # L4 & L8 汇入动态门控模块；L12 一路汇入、一路深靛蓝水平直连 ⊕
    s.append(f'<path d="M 96 311 L 120 311" stroke="{WIRE}" stroke-width="1.4" fill="none" marker-end="url(#ar-dk)"/>')
    s.append(f'<path d="M 96 361 L 120 361" stroke="{WIRE}" stroke-width="1.4" fill="none" marker-end="url(#ar-dk)"/>')
    s.append(f'<line x1="96" y1="451" x2="187" y2="451" stroke="{IND_HD}" stroke-width="1.8" marker-end="url(#ar-ind)"/>')
    s.append(f'<circle cx="104" cy="451" r="2.6" fill="{IND_HD}"/>')
    s.append(f'<path d="M 104 451 L 104 376 L 120 376" stroke="{WIRE}" stroke-width="1.3" fill="none" marker-end="url(#ar-dk)"/>')
    s.append(f'<text x="145" y="443" text-anchor="middle" class="c-txt" style="fill:{IND_DK};font-size:9.4px;font-weight:600;">L12 主干直连</text>')

    # 核心门控融合块
    rbox(124, 304, 156, 82, fill="#FFFFFF", stroke=WIRE, sw=1.25, rx=4)
    s.append('<text x="202" y="324" text-anchor="middle" class="c-mod" style="font-size:10.8px;">LN + 逐 Patch 门控加权</text>')
    s.append(f'<text x="202" y="346" text-anchor="middle" class="c-math" style="fill:{INK_MD};font-size:9.6px;">g<tspan font-style="normal"> = Softmax(MLP([</tspan>L<tspan dy="2" font-style="normal" font-size="7.2">4</tspan><tspan dy="-2" font-style="normal">‖</tspan>L<tspan dy="2" font-style="normal" font-size="7.2">8</tspan><tspan dy="-2" font-style="normal">‖</tspan>L<tspan dy="2" font-style="normal" font-size="7.2">12</tspan><tspan dy="-2" font-style="normal">]))</tspan></text>')
    s.append(f'<text x="202" y="370" text-anchor="middle" class="c-math" style="fill:{IND_HD};font-weight:700;font-size:10.8px;">M<tspan font-style="normal"> = ∑ </tspan>g<tspan dy="2" font-size="7.6">l</tspan><tspan dy="-2" font-style="normal"> </tspan><tspan font-style="italic">H</tspan><tspan dx="-6.2" dy="-7.2" font-style="normal" font-size="9.5">~</tspan><tspan dx="1.5" dy="3.6" font-style="normal" font-size="7.6">(l)</tspan></text>')

    # 下行经 × tanh(β) 入 ⊕
    s.append(f'<line x1="202" y1="386" x2="202" y2="436" stroke="{IND_HD}" stroke-width="1.6" marker-end="url(#ar-ind)"/>')
    rbox(168, 398, 68, 24, fill=IND_BG, stroke=IND_BD, sw=1.1, rx=3)
    s.append(f'<text x="202" y="414" text-anchor="middle" class="c-math" style="fill:{IND_DK};font-size:10.5px;"><tspan font-style="normal">× tanh(</tspan>β<tspan font-style="normal">)</tspan></text>')
    plus_node(202, 451, r=12, stroke=IND_HD)

    # 公式总结（与正文式 (1) 统一为上标 (3) 与清晰波浪线）
    s.append(
        f'<text x="202" y="492" text-anchor="middle" class="c-math" style="fill:{INK_MD};font-size:10.4px;">'
        f'H<tspan font-style="normal"> = </tspan>'
        f'H<tspan dx="-5.8" dy="-7.0" font-style="normal" font-size="9.2">~</tspan><tspan dx="1.2" dy="3.5" font-style="normal" font-size="7.2">(3)</tspan>'
        f'<tspan dy="3.5" font-style="normal"> + tanh(</tspan>β<tspan font-style="normal">)(</tspan>M<tspan font-style="normal"> − </tspan>'
        f'H<tspan dx="-5.8" dy="-7.0" font-style="normal" font-size="9.2">~</tspan><tspan dx="1.2" dy="3.5" font-style="normal" font-size="7.2">(3)</tspan>'
        f'<tspan dy="3.5" font-style="normal">)</tspan></text>'
    )

    # --- Column 1 -> Column 2 干净分流总线 (H: 196×768) ---
    s.append(f'<line x1="214" y1="451" x2="352" y2="451" stroke="{WIRE}" stroke-width="1.8" marker-end="url(#ar-dk)"/>')
    s.append('<text x="314" y="441" text-anchor="middle" class="c-math" style="font-weight:700;font-size:11.5px;">H</text>')
    s.append('<text x="314" y="467" text-anchor="middle" class="c-dim" style="font-weight:700;font-size:9.8px;">196×768</text>')
    s.append(f'<circle cx="339" cy="451" r="2.8" fill="{WIRE}"/>')
    s.append(f'<path d="M 339 451 L 339 330 L 352 330" stroke="{WIRE}" stroke-width="1.8" fill="none" marker-end="url(#ar-dk)"/>')

    # --- Column 2A: ② 空间保真主路 (Spatial Trunk) —— 浅雾靛蓝 ---
    rbox(356, 270, 378, 114, fill=IND_BG, stroke=IND_BD, sw=1.45, rx=5)
    s.append(f'<text x="370" y="292" class="c-hd" style="fill:{IND_DK};font-size:11.8px;">② 主路：无损 2×2 空间重排 (Spatial Trunk)</text>')

    # 同色系四阶单色靛蓝 PixelShuffle 几何图示（典雅克制）
    px0, py0 = 370, 308
    pcols = ["#CBD5E1", "#93A9C6", "#4A6E9B", IND_HD]
    for ci in range(4):
        s.append(f'<rect x="{px0+(ci%2)*20}" y="{py0+(ci//2)*20}" width="18" height="18" rx="1.8" fill="{pcols[ci]}" stroke="#FFFFFF" stroke-width="1"/>')
    s.append(f'<line x1="412" y1="327" x2="430" y2="327" stroke="{IND_BD}" stroke-width="1.5" marker-end="url(#ar-ind)"/>')
    for ci in range(4):
        s.append(f'<rect x="{434+ci*7.5:.1f}" y="309" width="6" height="36" rx="1.2" fill="{pcols[ci]}"/>')

    rbox(474, 305, 124, 48, fill="#FFFFFF", stroke=IND_BD, sw=1.2, rx=4)
    s.append('<text x="536" y="325" text-anchor="middle" class="c-eng" style="font-size:10.8px;">PixelShuffle (2×2)</text>')
    s.append(f'<text x="536" y="343" text-anchor="middle" class="c-dim" style="fill:{IND_BD};font-weight:700;">14×14 → 49×3072</text>')

    s.append(f'<line x1="598" y1="329" x2="616" y2="329" stroke="{IND_BD}" stroke-width="1.5" marker-end="url(#ar-ind)"/>')

    rbox(620, 305, 102, 48, fill="#FFFFFF", stroke=IND_BD, sw=1.2, rx=4)
    s.append('<text x="671" y="325" text-anchor="middle" class="c-eng" style="font-size:10.8px;">2-Layer MLP</text>')
    s.append(f'<text x="671" y="343" text-anchor="middle" class="c-dim" style="fill:{IND_BD};font-weight:700;">GELU · 49×2048</text>')

    s.append(f'<text x="545" y="374" text-anchor="middle" class="c-txt" style="fill:{IND_DK};font-size:9.8px;">直接 3072 → 2048 无中间低维瓶颈映射，保留 7×7 局部空间锚点</text>')

    # --- Column 2B: ③ 全局语义支路 (Semantic Branch) —— 浅暖沙古铜色 ---
    rbox(356, 398, 378, 108, fill=BRZ_BG, stroke=BRZ_BD, sw=1.45, rx=5)
    s.append(f'<text x="370" y="420" class="c-hd" style="fill:{BRZ_DK};font-size:11.8px;">③ 支路：并行全局语义交叉注意力 (Semantic Branch)</text>')

    rbox(368, 432, 120, 46, fill="#FFFFFF", stroke=BRZ_BD, sw=1.15, rx=4)
    s.append(f'<text x="428" y="451" text-anchor="middle" class="c-eng" style="fill:{BRZ_DK};font-size:10.2px;">Q: 2×2 AvgPool (49)</text>')
    s.append('<text x="428" y="468" text-anchor="middle" class="c-txt" style="font-size:9.8px;">K, V: 全图特征 (196)</text>')

    s.append(f'<line x1="488" y1="455" x2="506" y2="455" stroke="{BRZ_BD}" stroke-width="1.5" marker-end="url(#ar-brz)"/>')

    rbox(510, 432, 120, 46, fill="#FFFFFF", stroke=BRZ_BD, sw=1.3, rx=4)
    s.append(f'<text x="570" y="451" text-anchor="middle" class="c-eng" style="fill:{BRZ_DK};font-size:10.6px;">8-Head Cross-Attn</text>')
    s.append('<text x="570" y="468" text-anchor="middle" class="c-dim">全局聚合 · 49×768</text>')

    s.append(f'<line x1="630" y1="455" x2="646" y2="455" stroke="{BRZ_BD}" stroke-width="1.5" marker-end="url(#ar-brz)"/>')

    rbox(650, 432, 72, 46, fill="#FFFFFF", stroke=BRZ_BD, sw=1.15, rx=4)
    s.append('<text x="686" y="451" text-anchor="middle" class="c-eng" style="font-size:10.8px;">Linear</text>')
    s.append(f'<text x="686" y="468" text-anchor="middle" class="c-dim" style="fill:{BRZ_DK};font-weight:700;">49×2048</text>')

    s.append(f'<text x="545" y="497" text-anchor="middle" class="c-txt" style="fill:{BRZ_DK};font-size:9.6px;">跨区域聚合前景语义，同步导出注意力路由矩阵 R (49×196) 供 X-Ray 反投影</text>')

    # --- Column 3: ④ 门控残差融合 ⊕ 与 7×7 压缩视觉输出 (x = 734 .. 946) ---
    sum_x, sum_y = 786, 329
    # 主路 S 水平直入 ⊕
    s.append(f'<line x1="734" y1="{sum_y}" x2="{sum_x-16}" y2="{sum_y}" stroke="{IND_HD}" stroke-width="1.8" marker-end="url(#ar-ind)"/>')
    s.append(f'<text x="756" y="{sum_y-9}" text-anchor="middle" class="c-math" style="fill:{IND_DK};font-weight:700;font-size:12px;">S</text>')

    # 支路 Z_sem 经 × tanh(γ) 上行入 ⊕
    s.append(f'<path d="M 734 455 L {sum_x} 455 L {sum_x} 418" stroke="{BRZ_BD}" stroke-width="1.8" fill="none"/>')
    s.append(f'<text x="760" y="472" text-anchor="middle" class="c-math" style="fill:{BRZ_DK};font-weight:700;font-size:11.2px;">Z<tspan dy="2" font-style="normal" font-size="8">sem</tspan></text>')
    rbox(sum_x - 34, 390, 68, 28, fill=BRZ_BG, stroke=BRZ_BD, sw=1.25, rx=4)
    s.append(f'<text x="{sum_x}" y="408" text-anchor="middle" class="c-math" style="fill:{BRZ_DK};font-weight:700;font-size:10.8px;"><tspan font-style="normal">× tanh(</tspan>γ<tspan font-style="normal">)</tspan></text>')
    s.append(f'<line x1="{sum_x}" y1="390" x2="{sum_x}" y2="{sum_y+16}" stroke="{BRZ_BD}" stroke-width="1.8" marker-end="url(#ar-brz)"/>')

    # 醒目深靛蓝 ⊕ 融合圆点
    plus_node(sum_x, sum_y, r=14, stroke=IND_HD)

    # 输出卡片 ④（深靛蓝标题栏 + 7×7 单色靛蓝紧凑网格）
    s.append(f'<line x1="{sum_x+14}" y1="{sum_y}" x2="824" y2="{sum_y}" stroke="{IND_HD}" stroke-width="2.0" marker-end="url(#ar-ind)"/>')
    hdr_box(828, 270, 118, 236, 30, IND_BG, IND_HD, IND_HD, sw=1.6)
    s.append('<text x="887" y="289" text-anchor="middle" class="c-hd" style="fill:#FFFFFF;font-size:11.2px;">④ 融合视觉输出</text>')

    # 7×7 紧凑几何矩阵示意（49 Tokens）
    gx0, gy0 = 856, 314
    for rr in range(7):
        for cc in range(7):
            op = 0.88 if (1 <= rr <= 5 and 1 <= cc <= 5 and (rr + cc) % 2 == 0) else 0.36
            s.append(f'<rect x="{gx0+cc*9}" y="{gy0+rr*9}" width="7" height="7" rx="1.2" fill="{IND_HD}" opacity="{op:.2f}"/>')
    s.append(f'<text x="887" y="392" text-anchor="middle" class="c-txt" style="fill:{IND_DK};font-size:9.5px;">7×7 紧凑视觉网格</text>')
    s.append(f'<line x1="840" y1="402" x2="934" y2="402" stroke="{IND_BD}" stroke-width="0.8" opacity="0.35"/>')
    s.append(f'<text x="887" y="422" text-anchor="middle" class="c-math" style="fill:{IND_DK};font-weight:700;font-size:9.8px;">Z<tspan font-style="normal"> = </tspan>S<tspan font-style="normal"> + tanh(</tspan>γ<tspan font-style="normal">)</tspan>Z<tspan dy="2" font-style="normal" font-size="6.8">sem</tspan></text>')
    s.append(f'<text x="887" y="446" text-anchor="middle" class="c-eng" style="fill:{INK_DK};font-size:12px;font-weight:700;">49 × 2048</text>')
    s.append(f'<text x="887" y="468" text-anchor="middle" class="c-txt" style="fill:{IND_DK};font-size:9.8px;">KV-Cache 5.36 MB</text>')
    s.append(f'<text x="887" y="488" text-anchor="middle" class="c-eng" style="fill:{IND_HD};font-size:10.8px;font-weight:700;">显存开销 -75%</text>')

    # ==========================================================================
    # 底部极简图例与两阶段训练说明行 (y = 536 .. 558)
    # ==========================================================================
    s.append('<line x1="20" y1="534" x2="960" y2="534" stroke="#E4E4E7" stroke-width="1"/>')
    leg_items = [
        (20,  NEU_BG, NEU_BD, "",      "冻结底座"),
        (100, IND_BG, IND_HD, "",      "核心创新与空间主路"),
        (232, BRZ_BG, BRZ_BD, "",      "全局语义支路"),
        (332, BRZ_BG, BRZ_BD, "3,1.5", "Stage-2 LoRA"),
    ]
    for lx, lbg, lbd, ldash, ltxt in leg_items:
        rbox(lx, 543, 13, 12, fill=lbg, stroke=lbd, sw=1.2, rx=2, dash=ldash)
        s.append(f'<text x="{lx+18}" y="553" class="c-txt" style="font-size:9.8px;">{ltxt}</text>')

    s.append('<text x="960" y="553" text-anchor="end" class="c-txt" style="font-size:9.8px;"><tspan font-weight="700" fill="#18181B">两阶段训练：</tspan>Stage-1 仅训 MLGC-V2 (12k×2ep) → Stage-2 联合微调 MLGC-V2 + LoRA (16k×1ep)</text>')

    s.append("</svg>")
    render_svg_to_png("\n".join(s), W, H, FIGURES_DIR / "fig1_architecture")


def _load_eval_reports() -> dict[str, dict[str, Any]]:
    reps = {}
    for jf in RESULTS_DIR.glob("*_eval.json"):
        obj = json.loads(jf.read_text(encoding="utf-8"))
        reps[obj["exp_name"]] = obj
    return reps


def _load_full600_summary() -> dict[str, dict[str, Any]]:
    stat_p = RESULTS_DIR / "full600" / "statistical_analysis_600.json"
    if stat_p.exists():
        obj = json.loads(stat_p.read_text(encoding="utf-8"))
        return {r["exp_name"]: r for r in obj["model_table"]}
    return _load_eval_reports()


# ==============================================================================
# Figure 2: 5 种跨模态桥接架构全量 N=600 无偏质量对比 + 精度-显存帕累托权衡前沿图
# ==============================================================================
def build_fig2_bridge_comparison() -> None:
    reps = _load_full600_summary()
    models = [
        ("exp1_linear_196", "Linear", "196", 21.44),
        ("exp1_mlp_196", "LLaVA-MLP", "196", 21.44),
        ("exp1_perceiver_49", "Perceiver", "49", 5.36),
        ("exp1_pixelshuffle_49", "PixelShuffle", "49", 5.36),
        ("exp1_mlgc_49", "MLGC-V2 (本文)", "49", 5.36),
    ]

    W, H = 1220, 434
    s = [_svg_open(W, H)]

    # ---------------- Panel (a): 分组柱状图（英文原标注 R-L / 属性 F1 / Tag-F1） ----------------
    ax, ay, aw, ah = 62, 52, 524, 304
    s.append(f'<text x="{ax}" y="26" class="t-panel">(a) 五种跨模态桥接架构无偏质量对比（N=600 全量测试集）</text>')

    y_max = 48.0
    def y_pos(val: float) -> float:
        return ay + ah - (val / y_max) * ah

    for tick in (0, 10, 20, 30, 40):
        yp = y_pos(tick)
        s.append(f'<line x1="{ax}" y1="{yp:.1f}" x2="{ax+aw}" y2="{yp:.1f}" stroke="{GRID}" stroke-width="1" stroke-dasharray="{"none" if tick==0 else "3,3"}"/>')
        s.append(f'<text x="{ax-10}" y="{yp+4:.1f}" text-anchor="end" class="t-tick">{tick}</text>')
    s.append(f'<line x1="{ax}" y1="{ay}" x2="{ax}" y2="{ay+ah}" stroke="{INK_2}" stroke-width="1.3"/>')
    s.append(f'<line x1="{ax}" y1="{ay+ah}" x2="{ax+aw}" y2="{ay+ah}" stroke="{INK_2}" stroke-width="1.3"/>')
    s.append(f'<text x="20" y="{ay+ah/2}" text-anchor="middle" class="t-axis" transform="rotate(-90 20 {ay+ah/2})">评测得分 (%)</text>')

    # 图例（顶右清爽单行：英文 ROUGE-L 无翻译偏置，与正文 4.1 论证一致）
    leg_items = [("英文 ROUGE-L", NAVY), ("属性 Macro-F1", TEAL), ("Danbooru Tag F1", OCHRE)]
    lx = ax + 148
    for lbl, col in leg_items:
        s.append(f'<rect x="{lx}" y="{ay-16}" width="11" height="11" rx="2" fill="{col}"/>')
        s.append(f'<text x="{lx+16}" y="{ay-7}" class="t-sub" style="fill:{INK_2};font-weight:600;">{lbl}</text>')
        lx += 116 if "Tag" not in lbl else 130

    group_w = aw / len(models)
    bw = 23
    gap = 4

    for i, (key, name, tok, kv) in enumerate(models):
        cx = ax + (i + 0.5) * group_w
        is_ours = (key == "exp1_mlgc_49")
        if is_ours:
            s.append(f'<rect x="{cx - group_w*0.46:.1f}" y="{ay+4}" width="{group_w*0.92:.1f}" height="{ah-4}" rx="6" fill="{CRIMSON_SOFT}" opacity="0.72"/>')

        m = reps[key]["metrics"]
        vals = [m["en_rouge_l"], m["attr_macro_f1"], m["tag_f1"]]
        cols = [NAVY, TEAL, OCHRE]
        for j, (v, col) in enumerate(zip(vals, cols)):
            bx = cx + (j - 1) * (bw + gap) - bw / 2
            by = y_pos(v)
            bh = ay + ah - by
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}" opacity="{"0.96" if is_ours else "0.86"}"/>')
            s.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="t-num" style="font-size:9.4px;fill:{col};">{v:.1f}</text>')

        s.append(f'<text x="{cx:.1f}" y="{ay+ah+18}" text-anchor="middle" class="t-label" style="font-size:10.5px;fill:{CRIMSON if is_ours else INK};">{name}</text>')
        s.append(f'<text x="{cx:.1f}" y="{ay+ah+33}" text-anchor="middle" class="t-mono" style="font-size:9.5px;">{tok}T · {kv:.2f}MB</text>')

    # ---------------- Panel (b): 双语 ROUGE-L 均值 - 视觉 KV 帕累托权衡前沿 ----------------
    px, py, pw, ph = 682, 52, 504, 304
    s.append(f'<text x="{px}" y="26" class="t-panel">(b) 双语 ROUGE-L 均值 vs 视觉 KV 显存帕累托权衡前沿</text>')

    x_min, x_max = 0.0, 26.5
    ym_min, ym_max = 33.8, 41.0

    def sx(xv: float) -> float:
        return px + (xv - x_min) / (x_max - x_min) * pw

    def sy(yv: float) -> float:
        return py + ph - (yv - ym_min) / (ym_max - ym_min) * ph

    s.append(f'<rect x="{sx(2.2):.1f}" y="{py}" width="{sx(8.8)-sx(2.2):.1f}" height="{ph}" fill="{CRIMSON_SOFT}" opacity="0.82"/>')
    s.append(f'<text x="{sx(5.5):.1f}" y="{py+16}" text-anchor="middle" class="t-sub" style="fill:{NAVY};font-weight:700;">端侧 4× 压缩区 (-75% KV)</text>')
    s.append(f'<line x1="{sx(21.44):.1f}" y1="{py+18}" x2="{sx(21.44):.1f}" y2="{py+ph}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4,4"/>')
    s.append(f'<text x="{sx(21.44):.1f}" y="{py+14}" text-anchor="middle" class="t-sub" style="fill:{SLATE};">无压缩基线区 (196T)</text>')

    for yt in (34, 36, 38, 40):
        yp = sy(yt)
        s.append(f'<line x1="{px}" y1="{yp:.1f}" x2="{px+pw}" y2="{yp:.1f}" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,3"/>')
        s.append(f'<text x="{px-10}" y="{yp+4:.1f}" text-anchor="end" class="t-tick">{yt}%</text>')
    for xt in (0, 5, 10, 15, 20, 25):
        xp = sx(xt)
        s.append(f'<line x1="{xp:.1f}" y1="{py+ph}" x2="{xp:.1f}" y2="{py+ph+5}" stroke="{INK_2}" stroke-width="1.2"/>')
        s.append(f'<text x="{xp:.1f}" y="{py+ph+18}" text-anchor="middle" class="t-tick">{xt} MB</text>')

    s.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="{INK_2}" stroke-width="1.3"/>')
    s.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="{INK_2}" stroke-width="1.3"/>')
    s.append(f'<text x="{px-46}" y="{py+ph/2}" text-anchor="middle" class="t-axis" transform="rotate(-90 {px-46} {py+ph/2})">双语 ROUGE-L 均值 (%)</text>')
    s.append(f'<text x="{px+pw/2}" y="{py+ph+38}" text-anchor="middle" class="t-axis">单图视觉 KV-Cache 显存占用 (MB，越低越省显存)</text>')

    pts = {}
    for key, name, tok, kv in models:
        m = reps[key]["metrics"]
        mean_r = reps[key].get("bilingual_rouge_l", (m["zh_rouge_l"] + m["en_rouge_l"]) / 2.0)
        pts[key] = (kv, mean_r, name)

    # 帕累托前沿虚线：MLGC-V2 (49) -> LLaVA-MLP (196)
    x1, y1 = sx(pts["exp1_mlgc_49"][0]), sy(pts["exp1_mlgc_49"][1])
    x2, y2 = sx(pts["exp1_mlp_196"][0]), sy(pts["exp1_mlp_196"][1])
    s.append(f'<path d="M {x1:.1f} {y1:.1f} Q {(x1+x2)/2 - 12:.1f} {y2 + 6:.1f} {x2:.1f} {y2:.1f}" stroke="{ACCENT_BRZ}" stroke-width="2" stroke-dasharray="6,4" fill="none"/>')
    s.append(f'<rect x="{(x1+x2)/2 - 44:.1f}" y="{y2 + 26:.1f}" width="126" height="19" rx="4" fill="#FFFFFF" stroke="#D6C3AC" stroke-width="1"/>')
    s.append(f'<text x="{(x1+x2)/2 + 19:.1f}" y="{y2 + 39:.1f}" text-anchor="middle" class="t-sub" style="fill:{ACCENT_BRZ};font-weight:700;">精度–显存帕累托前沿</text>')

    # 水平虚线标示 MLGC-V2 超过 Linear-196
    xl, yl = sx(pts["exp1_linear_196"][0]), sy(pts["exp1_linear_196"][1])
    s.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{xl:.1f}" y2="{y1:.1f}" stroke="{NAVY}" stroke-width="1" stroke-dasharray="2,3" opacity="0.45"/>')

    # 拉开标注间距，确保缩略预览与打印零拥挤
    annotations = {
        "exp1_mlp_196":         (INK_2,       9.5, (-20, -28), "LLaVA-MLP (196T)",    "39.17% · 上限 · S2需B=1"),
        "exp1_linear_196":      (SLATE,        8,  (-24,  24), "Linear (196T)",       "36.99% · 4× KV 占用"),
        "exp1_mlgc_49":         (NAVY,        10.5,( 18, -50), "MLGC-V2 (49T, 本文)", "38.48% · 保留上限98.2%"),
        "exp1_pixelshuffle_49": (ACCENT_BRZ,   8,  ( 30,  22), "PixelShuffle (49T)",  "37.22% · 较本文低1.25%"),
        "exp1_perceiver_49":    (SLATE_LIGHT,  8,  ( 28,   4), "Perceiver (49T)",     "34.90% · 缺空间锚点"),
    }
    for key, (col, rad, (dx, dy), t_main, t_sub) in annotations.items():
        kv, mr, _ = pts[key]
        cx, cy = sx(kv), sy(mr)
        if key == "exp1_mlgc_49":
            s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad+5}" fill="{CRIMSON}" opacity="0.16"/>')
            s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{CRIMSON}" stroke="#FFFFFF" stroke-width="2"/>')
        else:
            s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{col}" stroke="#FFFFFF" stroke-width="1.8"/>')

        tx, ty = cx + dx, cy + dy
        anchor = "end" if dx < 0 else "start"
        lx_end = tx + (5 if dx < 0 else -5)
        ly_end = ty + (6 if dy < -10 else 2)
        s.append(f'<line x1="{cx + (rad if dx>0 else -rad)*0.8:.1f}" y1="{cy + (-rad*0.5 if dy<-10 else rad*0.3):.1f}" x2="{lx_end:.1f}" y2="{ly_end:.1f}" stroke="{col}" stroke-width="1.1" opacity="0.68"/>')
        s.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" class="t-label" style="fill:{col};font-size:10.8px;">{t_main}</text>')
        s.append(f'<text x="{tx:.1f}" y="{ty+14:.1f}" text-anchor="{anchor}" class="t-sub" style="font-size:9.5px;fill:{INK_2};">{t_sub}</text>')

    s.append(f'<text x="{W/2}" y="{H-9}" text-anchor="middle" class="t-sub" style="fill:{SLATE};">注：全部 600 张未见测试插画在统一训练配置与固定 bs=12 零填充贪心解码下实测；视觉 KV-Cache 按 Qwen3-1.7B 28 层 GQA BF16 精确核算。</text>')

    s.append("</svg>")
    render_svg_to_png("\n".join(s), W, H, FIGURES_DIR / "fig2_bridge_comparison")


# ==============================================================================
# Figure 3: 两阶段验证损失哑铃收敛图 + 消融与 V1→V2 演进柱图
# ==============================================================================
def build_fig3_ablation_evolution() -> None:
    reps = _load_eval_reports()
    arch_v1_eval = PROJECT_DIR / "outputs" / "archive_v1" / "exp1_mlgc_49_eval.json"
    v1_rep = json.loads(arch_v1_eval.read_text(encoding="utf-8"))

    # 精确核验过的两阶段验证损失
    rows_loss = [
        ("LLaVA-MLP (196T · 上限)", 1.665, 1.059, False),
        ("Linear (196T)",           1.912, 1.102, False),
        ("MLGC-V2 (49T · 本文)",    1.753, 1.196, True),
        ("PixelShuffle (49T)",      1.808, 1.209, False),
        ("MLGC-V1 (49T · 旧版)",    1.784, 1.224, False),
        ("Perceiver (49T)",         1.975, 1.266, False),
    ]

    W, H = 1220, 465
    s = [_svg_open(W, H)]

    # ---------------- Panel (a): 水平两阶段收敛哑铃图 (Dumbbell) ----------------
    ax, ay, aw, ah = 188, 66, 396, 314
    s.append(f'<text x="26" y="30" class="t-panel">(a) 各跨模态桥接架构两阶段验证损失收敛哑铃图（越左越优）</text>')

    l_min, l_max = 0.95, 2.08
    def lx_pos(v: float) -> float:
        return ax + (v - l_min) / (l_max - l_min) * aw

    for tick in (1.0, 1.2, 1.4, 1.6, 1.8, 2.0):
        xp = lx_pos(tick)
        s.append(f'<line x1="{xp:.1f}" y1="{ay}" x2="{xp:.1f}" y2="{ay+ah}" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,3"/>')
        s.append(f'<text x="{xp:.1f}" y="{ay+ah+19}" text-anchor="middle" class="t-tick">{tick:.1f}</text>')
    s.append(f'<line x1="{ax}" y1="{ay+ah}" x2="{ax+aw}" y2="{ay+ah}" stroke="{INK_2}" stroke-width="1.3"/>')
    s.append(f'<text x="{ax+aw/2}" y="{ay+ah+40}" text-anchor="middle" class="t-axis">验证集交叉熵损失 Val Loss (↓ 越低越好)</text>')

    # 图例
    s.append(f'<circle cx="{ax+12}" cy="{ay-14}" r="5.5" fill="{NAVY}"/>')
    s.append(f'<text x="{ax+23}" y="{ay-10}" class="t-sub" style="fill:{INK_2};font-weight:600;">Stage-2 LoRA 最优 Loss</text>')
    s.append(f'<circle cx="{ax+185}" cy="{ay-14}" r="5.5" fill="#FFFFFF" stroke="{SLATE}" stroke-width="2.2"/>')
    s.append(f'<text x="{ax+196}" y="{ay-10}" class="t-sub" style="fill:{INK_2};font-weight:600;">Stage-1 对齐最优 Loss</text>')

    row_h = ah / len(rows_loss)
    for i, (lbl, s1, s2, is_ours) in enumerate(rows_loss):
        cy = ay + (i + 0.5) * row_h
        if is_ours:
            s.append(f'<rect x="20" y="{cy - row_h*0.44:.1f}" width="{ax+aw-14:.1f}" height="{row_h*0.88:.1f}" rx="6" fill="{CRIMSON_SOFT}"/>')
        s.append(f'<text x="{ax-12}" y="{cy+4:.1f}" text-anchor="end" class="t-label" style="font-size:11px;fill:{CRIMSON if is_ours else INK};">{lbl}</text>')

        x_s1, x_s2 = lx_pos(s1), lx_pos(s2)
        col = ACCENT_BRZ if is_ours else TEAL
        # 连接哑铃杆 + 方向箭头
        s.append(f'<line x1="{x_s1:.1f}" y1="{cy:.1f}" x2="{x_s2+7:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="{"3.2" if is_ours else "2.2"}" opacity="0.85"/>')
        # Stage-1 空心圆点
        s.append(f'<circle cx="{x_s1:.1f}" cy="{cy:.1f}" r="5.8" fill="#FFFFFF" stroke="{col if is_ours else SLATE}" stroke-width="2.2"/>')
        s.append(f'<text x="{x_s1+10:.1f}" y="{cy+3.5:.1f}" class="t-num" style="font-size:9.8px;fill:{col if is_ours else SLATE};">{s1:.3f}</text>')
        # Stage-2 实心圆点
        s.append(f'<circle cx="{x_s2:.1f}" cy="{cy:.1f}" r="6.5" fill="{col}" stroke="#FFFFFF" stroke-width="1.6"/>')
        s.append(f'<text x="{x_s2-10:.1f}" y="{cy+3.5:.1f}" text-anchor="end" class="t-num" style="font-size:10px;fill:{col};">{s2:.3f}</text>')

    # 49-Token 分界虚线
    div_y = ay + 2.0 * row_h
    s.append(f'<line x1="22" y1="{div_y:.1f}" x2="{ax+aw}" y2="{div_y:.1f}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4,3"/>')
    s.append(f'<text x="{ax+aw}" y="{div_y-5:.1f}" text-anchor="end" class="t-mono" style="font-size:9px;">▲ 196 Tokens (无压缩)  ｜  ▼ 49 Tokens (-75% KV)</text>')

    # ---------------- Panel (b): 49-Token 消融与 V1→V2 架构演进柱图 ----------------
    bx0, by0, bw0, bh0 = 656, 66, 536, 314
    s.append(f'<text x="{bx0-10}" y="30" class="t-panel">(b) 两阶段训练消融与 V1→V2 架构演进细粒度对比 (49 Tokens)</text>')

    ab_groups = [
        ("MLGC-V2\n仅 Stage-1",     reps["exp3_mlgc_49_stage1_only"], False),
        ("MLGC-V1\n(含通道瓶颈)",    v1_rep,                           False),
        ("PixelShuffle\n(无多层/注意力)", reps["exp1_pixelshuffle_49"], False),
        ("MLGC-V2\n(本文完整版)",    reps["exp1_mlgc_49"],             True),
    ]
    ym2 = 54.0
    def sy2(v: float) -> float:
        return by0 + bh0 - (v / ym2) * bh0

    for tick in (0, 10, 20, 30, 40, 50):
        yp = sy2(tick)
        s.append(f'<line x1="{bx0}" y1="{yp:.1f}" x2="{bx0+bw0}" y2="{yp:.1f}" stroke="{GRID}" stroke-width="1" stroke-dasharray="{"none" if tick==0 else "3,3"}"/>')
        s.append(f'<text x="{bx0-10}" y="{yp+4:.1f}" text-anchor="end" class="t-tick">{tick}</text>')
    s.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0+bh0}" stroke="{INK_2}" stroke-width="1.3"/>')
    s.append(f'<line x1="{bx0}" y1="{by0+bh0}" x2="{bx0+bw0}" y2="{by0+bh0}" stroke="{INK_2}" stroke-width="1.3"/>')
    s.append(f'<text x="{bx0-40}" y="{by0+bh0/2}" text-anchor="middle" class="t-axis" transform="rotate(-90 {bx0-40} {by0+bh0/2})">评测得分 (%)</text>')

    # 图例
    bar4_col = "#C2A382"
    leg2 = [("英文 ROUGE-L", NAVY), ("中文 ROUGE-L", TEAL), ("发色 F1", OCHRE), ("Danbooru Tag F1", bar4_col)]
    lx2 = bx0 + 10
    for lbl, col in leg2:
        s.append(f'<rect x="{lx2}" y="{by0-18}" width="10" height="10" rx="2" fill="{col}"/>')
        s.append(f'<text x="{lx2+14}" y="{by0-9}" class="t-sub" style="fill:{INK_2};font-weight:600;">{lbl}</text>')
        lx2 += 120 if "Tag" not in lbl else 140

    gw2 = bw0 / len(ab_groups)
    bar_w = 21
    gap2 = 4
    for i, (lbl, rep, is_ours) in enumerate(ab_groups):
        cx = bx0 + (i + 0.5) * gw2
        if is_ours:
            s.append(f'<rect x="{cx - gw2*0.46:.1f}" y="{by0+4}" width="{gw2*0.92:.1f}" height="{bh0-4}" rx="6" fill="{CRIMSON_SOFT}" opacity="0.72"/>')
        m = rep["metrics"]
        vals = [m["en_rouge_l"], m["zh_rouge_l"], m["hair_color_f1"], m["tag_f1"]]
        cols = [NAVY, TEAL, OCHRE, bar4_col]
        for j, (v, col) in enumerate(zip(vals, cols)):
            bx = cx + (j - 1.5) * (bar_w + gap2) - bar_w / 2
            by = sy2(v)
            bh = by0 + bh0 - by
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{max(1.0, bh):.1f}" rx="2.5" fill="{col}" opacity="{"0.96" if is_ours else "0.86"}"/>')
            s.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="t-num" style="font-size:9px;fill:{INK_2 if j==3 else col};">{v:.1f}</text>')

        lines = lbl.split("\n")
        s.append(f'<text x="{cx:.1f}" y="{by0+bh0+19}" text-anchor="middle" class="t-label" style="font-size:10.5px;fill:{NAVY if is_ours else INK};">{lines[0]}</text>')
        s.append(f'<text x="{cx:.1f}" y="{by0+bh0+34}" text-anchor="middle" class="t-sub" style="font-size:9.5px;">{lines[1]}</text>')

    # 关键增益角标（克制方框，零红绿胶囊）
    s.append(f'<rect x="{bx0+16}" y="{by0+8}" width="218" height="22" rx="4" fill="{BRZ_SOFT}" stroke="#D6C3AC"/>')
    s.append(f'<text x="{bx0+125}" y="{by0+22.5}" text-anchor="middle" class="t-sub" style="fill:{ACCENT_BRZ};font-weight:700;">+Stage-2 LoRA: 瞳色 F1 翻倍 · Tag 0→21.4%</text>')
    s.append(f'<rect x="{bx0+248}" y="{by0+8}" width="276" height="22" rx="4" fill="{CRIMSON_SOFT}" stroke="#CBD5E1"/>')
    s.append(f'<text x="{bx0+386}" y="{by0+22.5}" text-anchor="middle" class="t-sub" style="fill:{NAVY};font-weight:700;">MLGC-V2 vs PixelShuffle: 发色 +3.8% · EN +1.0</text>')

    s.append("</svg>")
    render_svg_to_png("\n".join(s), W, H, FIGURES_DIR / "fig3_ablation_evolution")


# ==============================================================================
# Figure 4: CLIP / NeurIPS 风格三联跨模态语义对齐图
#   (a) 对齐前 24×24 图文相似度矩阵（无对角线噪声）
#   (b) 对齐后 24×24 图文相似度矩阵（鲜明猩红对角线 +2.01σ）
#   (c) Qwen3 逐层跨模态配对召回平滑演化曲线 (L0 → L28)
# ==============================================================================
def _zscore_to_hex(z: float) -> str:
    """Nature / 出版级克制科学色阶（浅暖沙灰 → 象牙白 → 雾靛蓝 → 深普鲁士靛蓝），与图 1 高度统一。"""
    v = max(-1.5, min(3.2, float(z)))
    if v <= 0.0:
        # [-1.5, 0] -> #ECE6DD (暖浅沙) -> #FAFAFA (象牙白)
        t = (v + 1.5) / 1.5
        r = int(236 + (250 - 236) * t)
        g = int(230 + (250 - 230) * t)
        b = int(221 + (250 - 221) * t)
    elif v <= 1.2:
        # [0, 1.2] -> #FAFAFA -> #9BB5CE (雾靛蓝)
        t = v / 1.2
        r = int(250 + (155 - 250) * t)
        g = int(250 + (181 - 250) * t)
        b = int(250 + (206 - 250) * t)
    else:
        # [1.2, 3.2] -> #9BB5CE -> #1E3A5F (深普鲁士靛蓝)
        t = (v - 1.2) / 2.0
        r = int(155 + (30 - 155) * t)
        g = int(181 + (58 - 181) * t)
        b = int(206 + (95 - 206) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def _smooth_svg_path(pts: list[tuple[float, float]]) -> str:
    """用 Catmull-Rom 转三次贝塞尔曲线，生成丝滑的顶会级演化曲线。"""
    if len(pts) < 2:
        return ""
    d = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
    for i in range(len(pts) - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(len(pts) - 1, i + 2)]
        c1x = p1[0] + (p2[0] - p0[0]) / 8.5
        c1y = p1[1] + (p2[1] - p0[1]) / 8.5
        c2x = p2[0] - (p3[0] - p1[0]) / 8.5
        c2y = p2[1] - (p3[1] - p1[1]) / 8.5
        d.append(f"C {c1x:.1f} {c1y:.1f}, {c2x:.1f} {c2y:.1f}, {p2[0]:.1f} {p2[1]:.1f}")
    return " ".join(d)


def build_fig4_tsne_alignment() -> None:
    curve_data = json.loads((RESULTS_DIR / "fig4_alignment_cache.json").read_text(encoding="utf-8"))
    mat_data = json.loads((RESULTS_DIR / "fig4_matrix_cache.json").read_text(encoding="utf-8"))

    curve = curve_data["curve"]
    l12_stat = [c for c in curve if c["layer"] == 12][0]
    l21_stat = [c for c in curve if c["layer"] == 21][0]
    mat_b = np.array(mat_data["mat_before_z"])
    mat_a = np.array(mat_data["mat_after_z"])
    n_sub = mat_b.shape[0]  # 24

    W, H = 1280, 445
    s = [_svg_open(W, H)]

    # 共享色阶梯度定义
    s.append(f"""<defs>
      <linearGradient id="sim-cb" x1="0" y1="1" x2="0" y2="0">
        <stop offset="0%" stop-color="#ECE6DD"/>
        <stop offset="32%" stop-color="#FAFAFA"/>
        <stop offset="57%" stop-color="#9BB5CE"/>
        <stop offset="100%" stop-color="#1E3A5F"/>
      </linearGradient>
    </defs>""")

    def draw_sim_matrix(px: float, py: float, sz: float, title: str, mat: np.ndarray, z_diag: float, r5: float, highlight: bool) -> None:
        s.append(f'<text x="{px}" y="28" class="t-panel" style="font-size:12.6px;">{title}</text>')
        # 顶栏定量徽章（独立在矩阵上方，绝不挡住热力图）
        bf = CRIMSON_SOFT if highlight else BG_SOFT
        bs = CRIMSON if highlight else "#CBD5E1"
        bc = CRIMSON if highlight else INK_2
        s.append(f'<rect x="{px}" y="38" width="{sz:.1f}" height="24" rx="5" fill="{bf}" stroke="{bs}" stroke-width="1"/>')
        s.append(f'<text x="{px+sz/2:.1f}" y="53.5" text-anchor="middle" class="t-mono" style="fill:{bc};font-size:9.5px;font-weight:700;">120对统计: 对角均值 {z_diag:+.2f}σ ｜ R@5 = {r5:.1f}%</text>')

        cell = sz / n_sub
        for r_i in range(n_sub):
            for c_i in range(n_sub):
                col = _zscore_to_hex(mat[r_i, c_i])
                s.append(f'<rect x="{px + c_i*cell:.2f}" y="{py + r_i*cell:.2f}" width="{cell+0.35:.2f}" height="{cell+0.35:.2f}" fill="{col}"/>')
        s.append(f'<rect x="{px}" y="{py}" width="{sz:.1f}" height="{sz:.1f}" fill="none" stroke="{INK_2}" stroke-width="1.2"/>')

        # 干净刻度 (1, 8, 16, 24)
        for idx_lbl in (1, 8, 16, 24):
            off = (idx_lbl - 0.5) * cell
            s.append(f'<text x="{px + off:.1f}" y="{py + sz + 15:.1f}" text-anchor="middle" class="t-tick" style="font-size:9.8px;">{idx_lbl}</text>')
            s.append(f'<text x="{px - 7:.1f}" y="{py + off + 3.5:.1f}" text-anchor="end" class="t-tick" style="font-size:9.8px;">{idx_lbl}</text>')

        s.append(f'<text x="{px + sz/2:.1f}" y="{py + sz + 35:.1f}" text-anchor="middle" class="t-axis" style="font-size:11px;">中文插画描述索引 (Text 1–24)</text>')
        if not highlight:
            s.append(f'<text x="{px - 30:.1f}" y="{py + sz/2:.1f}" text-anchor="middle" class="t-axis" style="font-size:11px;" transform="rotate(-90 {px-30:.1f} {py+sz/2:.1f})">动漫插画视觉索引 (Image 1–24)</text>')

    mat_sz = 294.0
    mat_y = 74.0
    draw_sim_matrix(52,  mat_y, mat_sz, "(a) 对齐前：随机桥接器图文相似度矩阵 (L12)", mat_b, mat_data["diag_before_z"], l12_stat["r5_before"], False)
    draw_sim_matrix(382, mat_y, mat_sz, "(b) 对齐后：本文 MLGC-V2 相似度矩阵 (L12)", mat_a, mat_data["diag_after_z"],  l12_stat["r5_after"],  True)

    # 共享纵向 Colorbar（位于 Panel b 右侧）
    cbx, cby, cbw, cbh = 692, mat_y, 13, mat_sz
    s.append(f'<rect x="{cbx}" y="{cby}" width="{cbw}" height="{cbh}" rx="2" fill="url(#sim-cb)" stroke="#94A3B8" stroke-width="0.9"/>')
    for lbl, frac in (("+3.0σ", 0.0), ("+1.2σ", 0.43), ("0.0σ", 0.68), ("-1.5σ", 1.0)):
        ty = cby + frac * cbh
        s.append(f'<text x="{cbx + cbw + 6}" y="{ty + 3.5:.1f}" class="t-mono" style="font-size:9.2px;">{lbl}</text>')
    s.append(f'<text x="{cbx + 6}" y="{cby - 10}" text-anchor="middle" class="t-mono" style="font-size:9px;fill:{INK_2};">Z-Sim</text>')

    # ---------------- Panel (c): 平滑逐层跨模态配对召回演化曲线 (L0 → L28) ----------------
    cx0, cy0, cw0, ch0 = 816, 74, 434, 294
    s.append(f'<text x="{cx0-10}" y="28" class="t-panel" style="font-size:12.6px;">(c) Qwen3-1.7B 逐层跨模态语义对齐演化曲线 (L0 → L28)</text>')
    s.append(f'<text x="{cx0-10}" y="53.5" class="t-sub" style="fill:{SLATE};">120 组未见测试集零样本图文配对召回率 R@5（随机水平 = 4.2%）</text>')

    def scx(layer_i: float) -> float:
        return cx0 + (layer_i / 28.0) * cw0

    def scy(r5: float) -> float:
        return cy0 + ch0 - (r5 / 84.0) * ch0

    # 中深层跨模态融合高亮带 (L8–L24)
    s.append(f'<rect x="{scx(8):.1f}" y="{cy0}" width="{scx(24)-scx(8):.1f}" height="{ch0}" fill="{CRIMSON_SOFT}" opacity="0.82"/>')
    s.append(f'<text x="{scx(16):.1f}" y="{cy0+16}" text-anchor="middle" class="t-sub" style="fill:{NAVY};font-size:9.5px;font-weight:700;">中深层跨模态语义融合高峰区 (L8–L24)</text>')

    for yt in (0, 20, 40, 60, 80):
        yp = scy(yt)
        s.append(f'<line x1="{cx0}" y1="{yp:.1f}" x2="{cx0+cw0}" y2="{yp:.1f}" stroke="{GRID}" stroke-width="1" stroke-dasharray="{"none" if yt==0 else "3,3"}"/>')
        s.append(f'<text x="{cx0-10}" y="{yp+4:.1f}" text-anchor="end" class="t-tick">{yt}%</text>')
    for l_val in (0, 4, 8, 12, 16, 21, 24, 28):
        xp = scx(l_val)
        s.append(f'<line x1="{xp:.1f}" y1="{cy0+ch0}" x2="{xp:.1f}" y2="{cy0+ch0+5}" stroke="{INK_2}" stroke-width="1.2"/>')
        s.append(f'<text x="{xp:.1f}" y="{cy0+ch0+18}" text-anchor="middle" class="t-tick">L{l_val}</text>')

    s.append(f'<line x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy0+ch0}" stroke="{INK_2}" stroke-width="1.3"/>')
    s.append(f'<line x1="{cx0}" y1="{cy0+ch0}" x2="{cx0+cw0}" y2="{cy0+ch0}" stroke="{INK_2}" stroke-width="1.3"/>')
    s.append(f'<text x="{cx0-42}" y="{cy0+ch0/2}" text-anchor="middle" class="t-axis" style="font-size:11px;" transform="rotate(-90 {cx0-42} {cy0+ch0/2})">零样本配对召回 R@5 (%)</text>')
    s.append(f'<text x="{cx0+cw0/2}" y="{cy0+ch0+35}" text-anchor="middle" class="t-axis" style="font-size:11px;">Qwen3-1.7B Transformer 隐层深度</text>')

    pts_after = [(scx(c["layer"]), scy(c["r5_after"])) for c in curve]
    pts_before = [(scx(c["layer"]), scy(c["r5_before"])) for c in curve]

    path_after = _smooth_svg_path(pts_after)
    path_before = _smooth_svg_path(pts_before)
    # 平滑阴影填充区域
    area_d = f"{path_after} L {pts_before[-1][0]:.1f} {pts_before[-1][1]:.1f} " + " ".join(f"L {x:.1f} {y:.1f}" for x, y in reversed(pts_before)) + " Z"
    s.append(f'<path d="{area_d}" fill="{CRIMSON}" fill-opacity="0.11"/>')
    s.append(f'<path d="{path_before}" stroke="{SLATE}" stroke-width="2" stroke-dasharray="5,4" fill="none"/>')
    s.append(f'<path d="{path_after}" stroke="{CRIMSON}" stroke-width="2.8" fill="none"/>')

    # L12 峰值垂线与节点
    bx_pk, by_pk = scx(12), scy(l12_stat["r5_after"])
    s.append(f'<line x1="{bx_pk:.1f}" y1="{by_pk:.1f}" x2="{bx_pk:.1f}" y2="{cy0+ch0}" stroke="{CRIMSON}" stroke-width="1" stroke-dasharray="3,3" opacity="0.5"/>')

    for c in curve:
        x, ya, yb = scx(c["layer"]), scy(c["r5_after"]), scy(c["r5_before"])
        s.append(f'<circle cx="{x:.1f}" cy="{yb:.1f}" r="3.4" fill="#FFFFFF" stroke="{SLATE}" stroke-width="1.7"/>')
        is_pk = c["layer"] == 12
        s.append(f'<circle cx="{x:.1f}" cy="{ya:.1f}" r="{"5.4" if is_pk else "4.0"}" fill="{CRIMSON}" stroke="#FFFFFF" stroke-width="1.6"/>')

    # 清晰标注：L12 峰值 & L21 高位
    s.append(f'<rect x="{bx_pk-62:.1f}" y="{by_pk-31:.1f}" width="124" height="21" rx="10.5" fill="{CRIMSON}"/>')
    s.append(f'<text x="{bx_pk:.1f}" y="{by_pk-17:.1f}" text-anchor="middle" class="t-mono" style="fill:#FFFFFF;font-size:9.8px;font-weight:700;">峰值 L12: 66.7%</text>')
    l21_x, l21_y = scx(21), scy(l21_stat["r5_after"])
    s.append(f'<text x="{l21_x+6:.1f}" y="{l21_y-16:.1f}" text-anchor="middle" class="t-mono" style="fill:{CRIMSON};font-size:9.8px;font-weight:700;">L21: 63.3%</text>')

    # 图例置于中下宽敞留白
    s.append(f'<rect x="{cx0+104}" y="{cy0+176}" width="226" height="48" rx="7" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" opacity="0.96"/>')
    s.append(f'<line x1="{cx0+118}" y1="{cy0+192}" x2="{cx0+142}" y2="{cy0+192}" stroke="{CRIMSON}" stroke-width="2.6"/>')
    s.append(f'<text x="{cx0+149}" y="{cy0+196}" class="t-sub" style="fill:{CRIMSON};font-weight:700;">MLGC-V2 对齐后（实测 120 对）</text>')
    s.append(f'<line x1="{cx0+118}" y1="{cy0+211}" x2="{cx0+142}" y2="{cy0+211}" stroke="{SLATE}" stroke-width="2" stroke-dasharray="5,4"/>')
    s.append(f'<text x="{cx0+149}" y="{cy0+215}" class="t-sub" style="fill:{SLATE};">未对齐随机桥接器（~4–7%）</text>')

    # 底部居中专业注释
    s.append(f'<text x="{W/2}" y="{H-10}" text-anchor="middle" class="t-sub" style="fill:{SLATE};">注：所有隐状态均去除 Decoder-only LLM 固有模态均值偏置；顶栏对角线均值与 R@5 基于全部 120 对未见测试图文统计，热力图可视化其中前 24 对（行标准化 Z-Score）。</text>')

    s.append("</svg>")
    render_svg_to_png("\n".join(s), W, H, FIGURES_DIR / "fig4_tsne_alignment")


def main() -> None:
    build_fig1_architecture()
    build_fig2_bridge_comparison()
    build_fig3_ablation_evolution()
    build_fig4_tsne_alignment()
    print("[ProFigure] 全部 4 张顶会级 300dpi 矢量论文图表生成完毕！")


if __name__ == "__main__":
    main()
