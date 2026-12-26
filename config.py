"""
Anime-MiniVLM 全局配置模块
面向动漫插画的轻量多模态视觉语言模型（SigLIP2 + 自研多层门控压缩桥接器 + Qwen3）
"""

from __future__ import annotations

import os
from pathlib import Path

# ==============================================================================
# 1. 路径配置（自动兼容独立克隆目录与上级共享工作区，可通过 ANIME_MINIVLM_ROOT 覆盖）
# ==============================================================================
PROJECT_DIR = Path(__file__).resolve().parent
_parent_has_workspace = (PROJECT_DIR.parent / ".hf_cache").exists() or (
    PROJECT_DIR.parent / "data" / "anime_omni"
).exists()
WORKSPACE_ROOT = Path(
    os.environ.get(
        "ANIME_MINIVLM_ROOT",
        str(PROJECT_DIR.parent if _parent_has_workspace else PROJECT_DIR),
    )
)
HF_CACHE_DIR = WORKSPACE_ROOT / ".hf_cache"
DATA_ROOT = WORKSPACE_ROOT / "data" / "anime_omni"
RAW_DATA_DIR = DATA_ROOT / "raw"
PROCESSED_DIR = DATA_ROOT / "processed"
FEATURE_CACHE_DIR = DATA_ROOT / "siglip2_features"

OUTPUT_DIR = PROJECT_DIR / "outputs"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"
DEMO_IMAGES_DIR = PROJECT_DIR / "demo_images"
GALLERY_DB_DIR = OUTPUT_DIR / "gallery_index"

for _d in [
    HF_CACHE_DIR,
    RAW_DATA_DIR,
    PROCESSED_DIR,
    FEATURE_CACHE_DIR,
    OUTPUT_DIR,
    CKPT_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    DEMO_IMAGES_DIR,
    GALLERY_DB_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)


def setup_hf_env() -> None:
    """默认将 HuggingFace 缓存指向项目工作区 .hf_cache，并尊重用户外部已设置的环境变量。"""
    hf_home = Path(os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR)))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_home / "datasets"))
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# 模块加载即初始化缓存环境变量，确保在任何 transformers/huggingface_hub 导入前生效
setup_hf_env()


def resolve_model_path(model_id: str) -> str:
    """若模型已缓存到本地 HF hub 目录，直接返回本地快照路径以实现秒级零联网加载。"""
    p = Path(model_id)
    if p.exists():
        return str(p)
    hub_root = Path(os.environ.get("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub")))
    hub_dir = hub_root / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if hub_dir.exists():
        snaps = sorted([d for d in hub_dir.iterdir() if d.is_dir()], key=lambda x: x.stat().st_mtime, reverse=True)
        for s in snaps:
            if (s / "config.json").exists():
                return str(s)
    return model_id


# ==============================================================================
# 2. 预训练底座与数据集标识
# ==============================================================================
VISION_MODEL_ID = "google/siglip2-base-patch16-224"
LLM_MAIN_ID = "Qwen/Qwen3-1.7B"
LLM_SMALL_ID = "Qwen/Qwen3-0.6B"
DATASET_REPO_ID = "kurumikz/AnimeOmni"

# SigLIP2-base-patch16-224 共 12 层 Transformer（hidden_states 索引 0~12，其中 0 为 patch embedding，1~12 为各层输出）
# 抽取浅层(4)、中层(8)、深层(12) 进行多尺度视觉特征门控融合
VISION_SELECTED_LAYERS = (4, 8, 12)
VISION_HIDDEN_SIZE = 768
VISION_GRID_SIZE = 14        # 224 / 16 = 14
VISION_NUM_PATCHES = 196     # 14 * 14 = 196

# ==============================================================================
# 3. 严格全年龄学术安全（SFW）过滤配置
# ==============================================================================
# 除了要求 rating == "safe"，还过滤掉敏感/暴露/漫画分格/拼图类标签，确保训练集、演示与论文配图100%清新规范
BLOCKED_TAGS = {
    "nsfw", "explicit", "questionable", "sensitive", "nude", "completely_nude",
    "topless", "bottomless", "nipples", "pussy", "penis", "sex", "erotic",
    "lingerie", "underwear", "panties", "bra", "bikini", "swimsuit",
    "one-piece_swimsuit", "micro_bikini", "cleavage", "sideboob", "underboob",
    "large_breasts", "huge_breasts", "gigantic_breasts", "breasts_apart",
    "bdsm", "bondage", "gore", "blood", "guro", "ecchi", "cameltoe",
    "ass", "butt_crack", "spread_legs", "pantyshot", "upskirt", "see-through",
    "leotard", "bunny_suit", "playboy_bunny", "gravure", "suggestive",
    "comic", "4koma", "manga", "text_focus", "monochrome", "greyscale",
    "lineart", "sketch", "character_sheet", "reference_sheet", "multiple_views",
    "variant_set", "large_variant_set", "meme",
}

# 从 t2i_tags 输出中清洗掉元信息/画师名/非视觉提示词，保留高质量视觉绘画标签
CLEANUP_TAG_PATTERNS = (
    "highres", "absurdres", "lowres", "bad_id", "bad_pixiv_id", "commentary",
    "english_commentary", "japanese_commentary", "chinese_commentary",
    "translated", "translation_request", "check_commentary", "non-web_source",
    "self-datamine", "game_asset", "official_art", "official_alternate_costume",
    "tachi-e", "transparent_background", "artist_name", "signature", "watermark",
    "username", "web_address", "twitter_username", "dated", "breasts",
    "small_breasts", "medium_breasts", "flat_chest", "huge_breasts", "large_breasts",
    "cleavage", "thighs", "navel", "midriff", "bare_shoulders",
)

# ==============================================================================
# 4. 数据集划分与训练默认超参数（RTX 4060 8GB 精细调优）
# ==============================================================================
SEED = 42
TARGET_TOTAL_SAMPLES = 10000
VAL_SAMPLES = 600
TEST_SAMPLES = 600

# 图像与文本最大长度
MAX_SEQ_LEN_STAGE1 = 224
MAX_SEQ_LEN_STAGE2 = 288

# 系统提示词（关闭 Qwen3 冗余思考标签，实现低延迟直接回答）
SYSTEM_PROMPT_ZH = (
    "你是 Anime-MiniVLM，一个专注于动漫插画理解的轻量多模态视觉语言助手。"
    "请基于图像内容客观、准确、简洁地作答，不编造图中不存在的细节。"
)
SYSTEM_PROMPT_EN = (
    "You are Anime-MiniVLM, a lightweight vision-language assistant specialized in anime illustrations. "
    "Answer accurately and concisely based strictly on the visual content."
)
