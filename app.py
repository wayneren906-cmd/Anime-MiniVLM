r"""
Anime-MiniVLM Studio — 极简科研风单屏多模态工作台（FastAPI + 零依赖纯原生前端）

功能模块：
  1. 鉴赏与透视：单屏同框展示原图、实时推理指标、双语多轮问答与 4 联 X-Ray 跨模态热力图（点击词级胶囊瞬切局部注意力）
  2. Prompt 与属性：结构化动漫角色属性抽取 + Danbooru 英文绘画提示词 & 中文细腻描述反推
  3. 图库检索：100% 本地离线语义搜图（词项匹配 + SigLIP2 视觉语义）+ 本地目录批量扫描
  4. 桥接器对比：LLaVA-MLP (196 Tokens) vs 本文 MLGC-V2 (49 Tokens) 同屏实时 PK（8GB 显存安全热切换）

启动方式：
    uv run python app.py
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from anime_ontology import extract_predicted_eval_keys
from config import CKPT_DIR, DEMO_IMAGES_DIR, setup_hf_env
from gallery_index import LocalAnimeGalleryIndex
from model.anime_vlm import AnimeMiniVLM
from visualize_xray import render_heatmap_overlay

WEB_UI_DIR = PROJECT_DIR / "web_ui"

ZH_ATTR_MAP = {
    "black_hair": "黑发", "blonde_hair": "金发", "brown_hair": "棕发", "white_hair": "白发",
    "silver_hair": "银发", "grey_hair": "灰发", "blue_hair": "蓝发", "red_hair": "红发",
    "pink_hair": "粉发", "purple_hair": "紫发", "green_hair": "绿发", "orange_hair": "橙发",
    "blue_eyes": "蓝瞳", "red_eyes": "红瞳", "green_eyes": "绿瞳", "yellow_eyes": "金黄瞳",
    "purple_eyes": "紫瞳", "brown_eyes": "棕瞳", "pink_eyes": "粉瞳", "black_eyes": "黑瞳",
    "orange_eyes": "橙瞳", "grey_eyes": "灰瞳", "closed_eyes": "闭眼",
    "cheerful": "欢快微笑", "neutral": "平静自然", "serious": "认真严肃",
    "embarrassed_blushing": "害羞脸红", "melancholy": "忧郁伤感", "angry": "生气愤怒",
    "surprised": "惊讶", "smug": "得意俏皮",
    "school_uniform": "校园制服", "dress": "连衣裙/礼服", "kimono": "和服/浴衣",
    "chinese_clothes": "中式/汉服", "maid": "女仆装", "armor": "盔甲战装",
    "casual": "现代休闲装", "suit": "西装/军装",
}

STOP_WORDS = {
    "的", "了", "和", "与", "在", "是", "有", "一", "个", "张", "位", "这", "那", "她", "他", "它",
    "着", "被", "将", "并", "而", "及", "以", "上", "下", "中", "也", "都", "非常", "显得", "整体",
    "a", "an", "the", "is", "are", "with", "and", "of", "in", "on", "to", "her", "his", "she", "he",
}

PRIORITY_VISUAL_HINTS = (
    "眼", "瞳", "发", "帽", "耳", "裙", "服", "衣", "衫", "领", "结", "带", "手", "靴", "鞋", "剑", "花", "天", "云", "笑",
    "红", "蓝", "绿", "粉", "白", "黑", "金", "银", "紫", "黄",
    "hair", "eye", "eyes", "ear", "ears", "hat", "dress", "uniform", "shirt", "ribbon", "sky", "smile",
)


def _pick_default_main_ckpt() -> Path:
    for name in ("champion_mlgc_49_qwen3_1.7b", "exp1_mlgc_49"):
        p = CKPT_DIR / name
        if (p / "projector.pt").exists():
            return p
    for p in sorted(CKPT_DIR.glob("*")):
        if (p / "projector.pt").exists():
            return p
    return CKPT_DIR / "exp1_mlgc_49"


def _pick_baseline_ckpt() -> Optional[Path]:
    for name in ("exp1_mlp_196", "exp1_linear_196", "exp1_pixelshuffle_49"):
        p = CKPT_DIR / name
        if (p / "projector.pt").exists():
            return p
    return None


class ModelHub:
    """8GB 显存安全调度中心：主模型与 PK 基线按需加载并自动在显存/内存间热切换。"""

    def __init__(self, main_ckpt: Path, baseline_ckpt: Optional[Path] = None):
        self.main_ckpt = Path(main_ckpt)
        self.baseline_ckpt = Path(baseline_ckpt) if baseline_ckpt else None
        self._main_model: Optional[AnimeMiniVLM] = None
        self._base_model: Optional[AnimeMiniVLM] = None
        self._active_slot: Optional[str] = None
        self.gallery = LocalAnimeGalleryIndex()
        self.gpu_lock = threading.Lock()

    @staticmethod
    def _move_lm_and_proj(model: Optional[AnimeMiniVLM], device: str) -> None:
        if model is None:
            return
        model.llm.to(device)
        model.projector.to(device)

    def get_main(self) -> AnimeMiniVLM:
        if self._active_slot == "baseline" and self._base_model is not None:
            self._move_lm_and_proj(self._base_model, "cpu")
            torch.cuda.empty_cache()
        if self._main_model is None:
            assert (self.main_ckpt / "projector.pt").exists(), f"未找到主模型检查点：{self.main_ckpt}"
            self._main_model = AnimeMiniVLM.from_checkpoint(self.main_ckpt, load_vision_encoder=True, device="cuda")
        elif self._active_slot != "main":
            self._move_lm_and_proj(self._main_model, "cuda")
        self._active_slot = "main"
        return self._main_model

    def get_baseline(self) -> Optional[AnimeMiniVLM]:
        if self.baseline_ckpt is None or not (self.baseline_ckpt / "projector.pt").exists():
            return None
        if self._main_model is None:
            self.get_main()
        if self._active_slot == "main" and self._main_model is not None:
            self._move_lm_and_proj(self._main_model, "cpu")
            torch.cuda.empty_cache()

        if self._base_model is None:
            self._base_model = AnimeMiniVLM.from_checkpoint(self.baseline_ckpt, load_vision_encoder=False, device="cuda")
            self._base_model.vision_encoder = self._main_model.vision_encoder
            self._base_model.image_processor = self._main_model.image_processor
        elif self._active_slot != "baseline":
            self._move_lm_and_proj(self._base_model, "cuda")
        self._active_slot = "baseline"
        return self._base_model


def _arr_to_data_url(arr: np.ndarray, max_side: int = 440, quality: int = 86) -> str:
    pil = Image.fromarray(arr)
    w, h = pil.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _curate_xray_words(
    pil_img: Image.Image,
    word_heatmaps: Optional[list[tuple[str, np.ndarray]]],
    max_words: int = 9,
) -> list[dict[str, str]]:
    """筛选最具视觉代表性的回复关键词并预渲染叠加热力图，实现前端 0ms 瞬切。"""
    if not word_heatmaps:
        return []

    seen: set[str] = set()
    preferred: list[tuple[str, np.ndarray]] = []
    fallback: list[tuple[str, np.ndarray]] = []

    for raw_w, hm in word_heatmaps:
        clean = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", raw_w).strip()
        if not clean or clean.lower() in STOP_WORDS or clean in seen:
            continue
        if len(clean) == 1 and clean.isascii():
            continue
        seen.add(clean)
        if any(h in clean.lower() for h in PRIORITY_VISUAL_HINTS):
            preferred.append((clean, hm))
        else:
            fallback.append((clean, hm))

    picked = (preferred + fallback)[:max_words]
    out = []
    for w, hm in picked:
        overlay = render_heatmap_overlay(pil_img, hm)
        out.append({"word": w, "image": _arr_to_data_url(overlay)})
    return out


def _metrics_dict(res) -> dict[str, Any]:
    comp = round((1.0 - res.num_visual_tokens / 196.0) * 100.0, 1)
    return {
        "num_visual_tokens": res.num_visual_tokens,
        "compression_pct": comp,
        "visual_kv_mb": round(res.visual_kv_kb / 1024.0, 2),
        "ttft_ms": round(res.ttft_ms, 1),
        "llm_prefill_ms": round(res.llm_prefill_ms, 1),
        "total_ms": round(res.total_ms, 0),
        "tokens_per_sec": round(res.tokens_per_sec, 1),
        "peak_vram_mb": round(res.peak_vram_mb, 0),
    }


def _extract_attr_dict(text: str, tags_text: str) -> dict[str, list[str]]:
    keys = extract_predicted_eval_keys(f"{text}\n{tags_text}")
    return {
        dim: [ZH_ATTR_MAP.get(k, k) for k in sorted(keys.get(dim, set()))]
        for dim in ("hair_color", "eye_color", "expression", "outfit")
    }


def _list_demo_images() -> list[dict[str, str]]:
    preferred = [
        ("demo_09_12736.jpg", "双马尾兽耳少女"),
        ("demo_03_344.jpg", "绿发军装少女"),
        ("demo_01_6645.jpg", "银发红衣角色"),
        ("demo_08_23357.jpg", "黑发眼镜咖啡师"),
        ("demo_05_13162.jpg", "蓝发双人校服"),
        ("demo_06_15581.jpg", "双人剑士盔甲"),
    ]
    demos = []
    used = set()
    for fname, label in preferred:
        p = DEMO_IMAGES_DIR / fname
        if p.exists():
            demos.append({"filename": fname, "label": label, "url": f"/api/demo_img/{fname}"})
            used.add(fname)
    for p in sorted(DEMO_IMAGES_DIR.glob("*.jpg")):
        if p.name not in used and len(demos) < 8:
            demos.append({"filename": p.name, "label": p.stem, "url": f"/api/demo_img/{p.name}"})
    return demos


async def _load_request_image(image: Optional[UploadFile], demo_name: Optional[str]) -> Image.Image:
    if image is not None:
        raw = await image.read()
        if raw:
            try:
                return Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"无法解析上传图片：{exc}")
    if demo_name:
        safe_name = Path(demo_name).name
        target = DEMO_IMAGES_DIR / safe_name
        if target.exists():
            return Image.open(target).convert("RGB")
    raise HTTPException(status_code=400, detail="请先上传或选择一张动漫插画。")


def create_app(hub: ModelHub) -> FastAPI:
    app = FastAPI(title="Anime-MiniVLM Studio")

    @app.get("/", response_class=HTMLResponse)
    def index():
        html_path = WEB_UI_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="未找到前端页面 web_ui/index.html")
        return HTMLResponse(
            content=html_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    @app.get("/api/demos")
    def get_demos():
        return {"demos": _list_demo_images(), "gallery_count": len(hub.gallery.records)}

    @app.get("/api/demo_img/{filename}")
    def get_demo_img(filename: str):
        safe_name = Path(filename).name
        p = DEMO_IMAGES_DIR / safe_name
        if not p.exists():
            raise HTTPException(status_code=404, detail="示例图不存在")
        return FileResponse(p)

    @app.get("/api/gallery_img/{idx}")
    def get_gallery_img(idx: int):
        if idx < 0 or idx >= len(hub.gallery.records):
            raise HTTPException(status_code=404, detail="索引图片不存在")
        p = Path(hub.gallery.records[idx]["path"])
        if not p.exists():
            raise HTTPException(status_code=404, detail="本地图片文件已移动或删除")
        return FileResponse(p)

    @app.post("/api/chat")
    async def api_chat(
        prompt: str = Form(...),
        lang: str = Form("zh"),
        enable_xray: bool = Form(True),
        history_json: str = Form("[]"),
        demo_name: Optional[str] = Form(None),
        image: Optional[UploadFile] = File(None),
    ):
        pil_img = await _load_request_image(image, demo_name)
        try:
            raw_hist = json.loads(history_json or "[]")
            history = [(str(u), str(a)) for u, a in raw_hist if u and a]
        except Exception:
            history = []

        with hub.gpu_lock:
            vlm = hub.get_main()
            res = vlm.generate_response(
                image=pil_img,
                user_text=prompt.strip(),
                lang=lang,
                history=history,
                max_new_tokens=180,
                do_sample=False,
                repetition_penalty=1.12,
                return_xray=bool(enable_xray),
            )

        xray_payload = None
        if enable_xray and res.global_heatmap is not None:
            g_url = _arr_to_data_url(render_heatmap_overlay(pil_img, res.global_heatmap))
            l4_url = (
                _arr_to_data_url(render_heatmap_overlay(pil_img, res.layer_gate_maps[0]))
                if res.layer_gate_maps is not None
                else g_url
            )
            l12_url = (
                _arr_to_data_url(render_heatmap_overlay(pil_img, res.layer_gate_maps[-1]))
                if res.layer_gate_maps is not None
                else g_url
            )
            words = _curate_xray_words(pil_img, res.word_heatmaps, max_words=9)
            xray_payload = {
                "global": g_url,
                "l4": l4_url,
                "l12": l12_url,
                "words": words,
            }

        return JSONResponse({
            "text": res.text,
            "metrics": _metrics_dict(res),
            "attributes": _extract_attr_dict(res.text, ""),
            "xray": xray_payload,
        })

    @app.post("/api/reverse_prompt")
    async def api_reverse_prompt(
        demo_name: Optional[str] = Form(None),
        image: Optional[UploadFile] = File(None),
    ):
        pil_img = await _load_request_image(image, demo_name)
        with hub.gpu_lock:
            vlm = hub.get_main()
            res_tag = vlm.generate_response(
                pil_img,
                "请反推这张动漫插画的结构化英文绘画提示词标签（Danbooru Tags），用逗号分隔。",
                lang="zh",
                max_new_tokens=96,
                repetition_penalty=1.18,
            )
            res_zh = vlm.generate_response(
                pil_img,
                "请用流畅细腻的中文详细描述这张动漫插画的人物外观、服饰、神态与画面氛围。",
                lang="zh",
                max_new_tokens=160,
                repetition_penalty=1.12,
            )

        return JSONResponse({
            "tags_en": res_tag.text,
            "caption_zh": res_zh.text,
            "attributes": _extract_attr_dict(res_zh.text, res_tag.text),
            "timing": {
                "tag_sec": round(res_tag.total_ms / 1000.0, 2),
                "zh_sec": round(res_zh.total_ms / 1000.0, 2),
                "tps": round(res_zh.tokens_per_sec, 1),
                "peak_vram_mb": round(max(res_tag.peak_vram_mb, res_zh.peak_vram_mb), 0),
            },
        })

    @app.get("/api/gallery")
    def api_gallery(q: str = Query(""), top_k: int = Query(12, ge=1, le=24)):
        path_to_idx = {r["path"]: i for i, r in enumerate(hub.gallery.records)}
        with hub.gpu_lock:
            hits = hub.gallery.search(q, top_k=top_k) if q.strip() else [
                {**r, "score": 1.0, "lex_score": 1.0, "sem_score": 1.0}
                for r in hub.gallery.records[:top_k]
            ]
        items = []
        for h in hits:
            idx = path_to_idx.get(h["path"], -1)
            if idx < 0:
                continue
            items.append({
                "idx": idx,
                "url": f"/api/gallery_img/{idx}",
                "filename": h["filename"],
                "caption_zh": h.get("caption_zh", ""),
                "tags_en": h.get("tags_en", ""),
                "score": round(float(h.get("score", 1.0)), 3),
                "lex_score": round(float(h.get("lex_score", 1.0)), 3),
                "sem_score": round(float(h.get("sem_score", 1.0)), 3),
            })
        return {
            "total": len(hub.gallery.records),
            "default_folder": str(DEMO_IMAGES_DIR),
            "query": q.strip(),
            "items": items,
        }

    @app.post("/api/gallery/scan")
    def api_gallery_scan(folder: str = Form(...), max_images: int = Form(60)):
        target = Path(folder.strip())
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=400, detail=f"目录不存在：{folder}")
        with hub.gpu_lock:
            vlm = hub.get_main()
            stats = hub.gallery.scan_folder(target, vlm=vlm, max_images=max(1, min(300, int(max_images))))
        return JSONResponse({"stats": stats})

    @app.post("/api/pk")
    async def api_pk(
        prompt: str = Form("请用流畅细腻的中文详细描述这张动漫插画的人物外观、服饰、神态与画面氛围。"),
        demo_name: Optional[str] = Form(None),
        image: Optional[UploadFile] = File(None),
    ):
        pil_img = await _load_request_image(image, demo_name)
        with hub.gpu_lock:
            main_m = hub.get_main()
            res_main = main_m.generate_response(
                pil_img, prompt.strip(), lang="zh", max_new_tokens=160, repetition_penalty=1.12
            )
            base_m = hub.get_baseline()
            if base_m is None:
                raise HTTPException(status_code=404, detail="未检测到对比基线检查点（exp1_mlp_196）")
            res_base = base_m.generate_response(
                pil_img, prompt.strip(), lang="zh", max_new_tokens=160, repetition_penalty=1.12
            )

        return JSONResponse({
            "baseline": {"name": "LLaVA-MLP (196 Tokens)", "text": res_base.text, "metrics": _metrics_dict(res_base)},
            "ours": {"name": "MLGC-V2 (49 Tokens)", "text": res_main.text, "metrics": _metrics_dict(res_main)},
        })

    return app


def main() -> None:
    setup_hf_env()
    p = argparse.ArgumentParser(description="启动 Anime-MiniVLM 极简科研风单屏工作台")
    p.add_argument("--ckpt", type=str, default=str(_pick_default_main_ckpt()))
    p.add_argument("--baseline-ckpt", type=str, default=str(_pick_baseline_ckpt() or ""))
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--host", type=str, default="127.0.0.1")
    args = p.parse_args()

    hub = ModelHub(
        main_ckpt=Path(args.ckpt),
        baseline_ckpt=Path(args.baseline_ckpt) if args.baseline_ckpt else None,
    )
    print(f"主模型检查点: {hub.main_ckpt}")
    print(f"PK 基线检查点: {hub.baseline_ckpt}")
    print(f"* Running on local URL:  http://{args.host}:{args.port}")

    app = create_app(hub)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
