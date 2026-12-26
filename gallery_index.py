"""
本地二次元图库“离线批量打标 & 视觉+语义混合搜图”引擎

核心能力：
1. 离线扫描任意本地文件夹内的二次元插画/壁纸/立绘（100% 本地隐私、零 API 费用）；
2. 用我们亲手训练的 Anime-MiniVLM 批量生成：
   - 中文细腻描述
   - 结构化英文 Danbooru 绘画标签
   - SigLIP2 视觉特征向量 (768-d)
3. 检索时融合“中文/英文关键词匹配（精确命中发色/瞳色/服饰/标签）”与“SigLIP2 跨模态图文语义余弦相似度”，
   实现毫秒级模糊语义搜图（例如：“银发红瞳 夜晚 樱花 拿刀”）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Optional

from config import GALLERY_DB_DIR, VISION_MODEL_ID, resolve_model_path, setup_hf_env
setup_hf_env()

import jieba
import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, SiglipTextModel

from model.anime_vlm import AnimeMiniVLM

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class LocalAnimeGalleryIndex:
    """本地二次元图库索引与混合语义搜索引擎。"""

    def __init__(self, db_dir: Path = GALLERY_DB_DIR):
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.db_dir / "gallery_records.json"
        self.emb_path = self.db_dir / "gallery_vision_embs.npy"

        self.records: list[dict[str, Any]] = []
        self.vision_embs: Optional[np.ndarray] = None
        self._siglip_text_model: Optional[SiglipTextModel] = None
        self._siglip_tokenizer = None
        self.load()

    def load(self) -> None:
        if self.meta_path.exists() and self.emb_path.exists():
            with open(self.meta_path, "r", encoding="utf-8") as f:
                self.records = json.load(f)
            self.vision_embs = np.load(str(self.emb_path))
        else:
            self.records = []
            self.vision_embs = None

    def save(self) -> None:
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)
        if self.vision_embs is not None:
            np.save(str(self.emb_path), self.vision_embs)

    def _ensure_siglip_text_encoder(self, device: str = "cuda") -> None:
        if self._siglip_text_model is None:
            setup_hf_env()
            vis_path = resolve_model_path(VISION_MODEL_ID)
            self._siglip_tokenizer = AutoTokenizer.from_pretrained(vis_path)
            self._siglip_text_model = SiglipTextModel.from_pretrained(
                vis_path, dtype=torch.bfloat16
            ).to(device)
            self._siglip_text_model.eval()

    @torch.no_grad()
    def scan_folder(
        self,
        folder: Path,
        vlm: AnimeMiniVLM,
        max_images: int = 200,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> dict[str, Any]:
        """离线扫描指定文件夹并批量调用 Anime-MiniVLM 生成中文描述、标签与视觉向量。"""
        folder = Path(folder)
        if not folder.exists() or not folder.is_dir():
            raise FileNotFoundError(f"文件夹不存在: {folder}")

        img_files = sorted([
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ])[:max_images]

        existing_map = {r["path"]: (i, r) for i, r in enumerate(self.records)}
        new_records = list(self.records)
        new_embs = list(self.vision_embs) if self.vision_embs is not None else []

        zh_prompt = "请用简洁准确的中文描述这张动漫插画的角色发色、瞳色、服饰、表情与背景场景。"
        tag_prompt = "请反推这张动漫插画的结构化英文绘画提示词标签（Danbooru Tags），用逗号分隔。"

        added = 0
        t0 = time.perf_counter()
        vlm.load_vision_backbone(device="cuda")

        for idx, p in enumerate(img_files, start=1):
            p_str = str(p.resolve())
            if p_str in existing_map:
                if progress_cb:
                    progress_cb(idx, len(img_files), f"已跳过缓存: {p.name}")
                continue
            try:
                with Image.open(p) as im:
                    pil_img = im.convert("RGB")
                vis_feats, pooled = vlm.encode_images_multilayer([pil_img])
                emb = pooled[0].float().cpu().numpy()
                emb = emb / (np.linalg.norm(emb) + 1e-8)

                res_zh = vlm.generate_response(vis_feats, zh_prompt, lang="zh", max_new_tokens=96, do_sample=False)
                res_tag = vlm.generate_response(vis_feats, tag_prompt, lang="zh", max_new_tokens=64, do_sample=False)

                new_records.append({
                    "path": p_str,
                    "filename": p.name,
                    "caption_zh": res_zh.text,
                    "tags_en": res_tag.text,
                })
                new_embs.append(emb.astype(np.float32))
                added += 1
                if progress_cb:
                    progress_cb(idx, len(img_files), f"已打标 ({added}): {p.name}")
            except Exception as err:
                if progress_cb:
                    progress_cb(idx, len(img_files), f"跳过损坏图 {p.name}: {err}")

        self.records = new_records
        if new_embs:
            self.vision_embs = np.stack(new_embs, axis=0)
        self.save()

        elapsed = time.perf_counter() - t0
        return {
            "folder": str(folder),
            "scanned": len(img_files),
            "newly_indexed": added,
            "total_in_db": len(self.records),
            "elapsed_sec": round(elapsed, 2),
        }

    @torch.no_grad()
    def search(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        """混合语义搜图：融合生成文本/标签词项匹配 + SigLIP2 跨模态视觉余弦相似度。"""
        if not self.records or self.vision_embs is None:
            return []

        q_clean = query.strip()
        if not q_clean:
            return [
                {**r, "score": 1.0, "lex_score": 1.0, "sem_score": 1.0}
                for r in self.records[:top_k]
            ]

        # 1. 词项匹配分（对中英文发色/瞳色/服饰/场景关键词极为精准）
        q_tokens = [t.lower() for t in jieba.lcut(q_clean) if len(t.strip()) >= 1 and t.strip() not in ("的", "了", "和", "与", "在", "有", "一", "张", "个")]
        lex_scores = np.zeros(len(self.records), dtype=np.float32)
        for i, r in enumerate(self.records):
            doc = f"{r.get('caption_zh', '')} {r.get('tags_en', '')} {r.get('filename', '')}".lower()
            if q_tokens:
                hits = sum(1.0 for tok in q_tokens if tok in doc)
                lex_scores[i] = hits / len(q_tokens)

        # 2. SigLIP2 跨模态图文语义余弦相似度
        sem_scores = np.zeros(len(self.records), dtype=np.float32)
        try:
            self._ensure_siglip_text_encoder(device="cuda")
            enc = self._siglip_tokenizer([q_clean], padding="max_length", truncation=True, return_tensors="pt").to("cuda")
            t_out = self._siglip_text_model(**enc)
            t_emb = t_out.pooler_output[0].float().cpu().numpy()
            t_emb = t_emb / (np.linalg.norm(t_emb) + 1e-8)
            raw_cos = self.vision_embs @ t_emb
            # 归一化到 [0, 1] 便于与词项匹配融合
            c_min, c_max = float(raw_cos.min()), float(raw_cos.max())
            if c_max - c_min > 1e-6:
                sem_scores = (raw_cos - c_min) / (c_max - c_min)
            else:
                sem_scores = np.clip((raw_cos + 1.0) / 2.0, 0.0, 1.0)
        except Exception:
            pass

        # 融合分：词项精准命中占 0.65，视觉跨模态语义占 0.35
        final_scores = 0.65 * lex_scores + 0.35 * sem_scores
        top_idx = np.argsort(-final_scores)[:top_k]

        results = []
        for idx in top_idx:
            rec = self.records[int(idx)]
            if Path(rec["path"]).exists():
                results.append({
                    **rec,
                    "score": round(float(final_scores[int(idx)]), 3),
                    "lex_score": round(float(lex_scores[int(idx)]), 3),
                    "sem_score": round(float(sem_scores[int(idx)]), 3),
                })
        return results
