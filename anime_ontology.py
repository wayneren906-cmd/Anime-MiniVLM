"""
二次元动漫插画细粒度本体词典与结构化属性抽取/评测器

核心用途：
1. 将 Danbooru 结构化标签精准映射为标准中英文细粒度属性（人数、发色、发型、瞳色、表情、服饰、配饰/道具、场景氛围、题材家族）；
2. 构建 100% 事实对齐的中英双语细粒度 VQA 指令样本；
3. 为论文提供客观定量的“动漫细粒度属性识别 Macro-F1”评测指标（发色/瞳色/表情/服饰/人数/题材）。
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

# ==============================================================================
# 1. 结构化属性映射表（英文 tag -> 中文标准词）
# ==============================================================================
COUNT_TAGS: dict[str, str] = {
    "1girl": "一名女性角色",
    "2girls": "两名女性角色",
    "3girls": "三名女性角色",
    "multiple_girls": "多名女性角色",
    "1boy": "一名男性角色",
    "2boys": "两名男性角色",
    "multiple_boys": "多名男性角色",
}

HAIR_COLOR_TAGS: dict[str, str] = {
    "black_hair": "黑发",
    "blonde_hair": "金发",
    "brown_hair": "棕发",
    "white_hair": "白发",
    "silver_hair": "银发",
    "grey_hair": "灰发",
    "blue_hair": "蓝发",
    "aqua_hair": "水蓝发",
    "red_hair": "红发",
    "pink_hair": "粉发",
    "purple_hair": "紫发",
    "green_hair": "绿发",
    "orange_hair": "橙发",
    "multicolored_hair": "渐变/多色发",
    "gradient_hair": "渐变发",
}

HAIR_STYLE_TAGS: dict[str, str] = {
    "long_hair": "长发",
    "very_long_hair": "超长发",
    "short_hair": "短发",
    "medium_hair": "中长发",
    "twintails": "双马尾",
    "ponytail": "单马尾",
    "high_ponytail": "高马尾",
    "side_ponytail": "侧马尾",
    "braid": "麻花辫",
    "twin_braids": "双麻花辫",
    "side_braid": "侧辫",
    "hair_bun": "丸子头",
    "double_bun": "双丸子头",
    "bob_cut": "波波头",
    "bangs": "齐刘海",
    "blunt_bangs": "平刘海",
    "ahoge": "呆毛",
    "wavy_hair": "波浪卷发",
    "curly_hair": "卷发",
    "straight_hair": "直发",
    "messy_hair": "微乱发丝",
    "sidelocks": "鬓发",
}

EYE_COLOR_TAGS: dict[str, str] = {
    "blue_eyes": "蓝瞳",
    "red_eyes": "红瞳",
    "green_eyes": "绿瞳",
    "yellow_eyes": "金黄瞳",
    "golden_eyes": "金瞳",
    "purple_eyes": "紫瞳",
    "brown_eyes": "棕瞳",
    "pink_eyes": "粉瞳",
    "black_eyes": "黑瞳",
    "orange_eyes": "橙瞳",
    "grey_eyes": "灰瞳",
    "aqua_eyes": "水蓝瞳",
    "heterochromia": "异色瞳",
    "closed_eyes": "闭眼",
}

EXPRESSION_MAP: dict[str, str] = {
    "cheerful": "欢快微笑",
    "happy": "开心愉悦",
    "neutral": "平静自然",
    "serious": "认真严肃",
    "embarrassed_blushing": "害羞脸红",
    "blushing": "微红害羞",
    "melancholy": "忧郁伤感",
    "sad": "悲伤难过",
    "angry": "生气愤怒",
    "surprised": "惊讶吃惊",
    "smug": "得意俏皮",
    "shy": "腼腆害羞",
    "calm": "沉静从容",
    "determined": "坚定果敢",
    "playful": "顽皮活泼",
    "crying": "落泪哭泣",
    "confused": "困惑疑惑",
    "sleepy": "困倦慵懒",
    "excited": "兴奋激动",
}

OUTFIT_TAGS: dict[str, str] = {
    "school_uniform": "校园制服",
    "serafuku": "日式水手服",
    "sailor_collar": "水手领上衣",
    "blazer": "西装外套",
    "dress": "连衣裙",
    "white_dress": "白色连衣裙",
    "black_dress": "黑色连衣裙",
    "blue_dress": "蓝色连衣裙",
    "red_dress": "红色连衣裙",
    "pink_dress": "粉色连衣裙",
    "gala_dress": "华丽晚礼服",
    "wedding_dress": "婚纱礼服",
    "sundress": "夏日长裙",
    "lolita_fashion": "洛丽塔洋装",
    "gothic_lolita": "哥特洛丽塔",
    "kimono": "传统和服",
    "yukata": "日式浴衣",
    "japanese_clothes": "和风服饰",
    "china_dress": "旗袍/中式服饰",
    "chinese_clothes": "汉服/中式古装",
    "hanfu": "汉服",
    "maid": "女仆装",
    "maid_headdress": "女仆头饰",
    "armor": "盔甲战装",
    "military_uniform": "军装制服",
    "suit": "正式西装",
    "hoodie": "连帽卫衣",
    "sweater": "针织毛衣",
    "cardigan": "开衫外套",
    "jacket": "夹克外套",
    "coat": "长风衣/大衣",
    "cape": "披风斗篷",
    "cloak": "长斗篷",
    "shirt": "衬衫",
    "blouse": "女式衬衫",
    "skirt": "短裙/半身裙",
    "pleated_skirt": "百褶裙",
    "shorts": "短裤",
    "jeans": "牛仔裤",
    "witch_hat": "魔女帽",
    "wizard_hat": "巫师帽",
    "idol": "偶像演出服",
    "track_jacket": "运动外套",
    "sportswear": "运动服",
    "apron": "围裙",
    "scarf": "围巾",
}

ACCESSORY_PROP_TAGS: dict[str, str] = {
    "glasses": "眼镜",
    "hair_ribbon": "发带蝴蝶结",
    "hair_bow": "蝴蝶结发饰",
    "hair_ornament": "发饰",
    "hairpin": "发卡",
    "hairband": "发箍",
    "hat": "帽子",
    "beret": "贝雷帽",
    "crown": "王冠",
    "choker": "项圈",
    "necklace": "项链",
    "earrings": "耳环",
    "gloves": "手套",
    "necktie": "领带",
    "bowtie": "领结",
    "ribbon": "丝带",
    "cat_ears": "猫耳",
    "animal_ears": "兽耳",
    "fox_ears": "狐耳",
    "rabbit_ears": "兔耳",
    "wolf_ears": "狼耳",
    "wings": "羽翼翅膀",
    "halo": "头顶光环",
    "horns": "犄角",
    "tail": "尾巴",
    "sword": "长剑",
    "katana": "武士刀",
    "staff": "法杖",
    "gun": "枪械",
    "bow_(weapon)": "弓箭",
    "book": "书本",
    "umbrella": "雨伞",
    "flower": "花朵",
    "headphones": "耳机",
    "microphone": "麦克风",
    "guitar": "吉他",
    "bag": "手提包/背包",
    "lantern": "灯笼",
    "cup": "杯子",
}

SCENE_TAGS: dict[str, str] = {
    "outdoors": "户外场景",
    "indoors": "室内场景",
    "sky": "天空背景",
    "blue_sky": "晴朗蓝天",
    "night": "夜晚夜景",
    "night_sky": "夜空",
    "starry_sky": "璀璨星空",
    "sunset": "夕阳黄昏",
    "moon": "明月",
    "clouds": "云朵",
    "classroom": "校园教室",
    "school": "校园",
    "city": "城市街景",
    "street": "街道",
    "forest": "森林树林",
    "cherry_blossoms": "樱花飘落",
    "flowers": "花海/花卉",
    "beach": "海滩海边",
    "ocean": "大海",
    "water": "水面",
    "rain": "雨景",
    "snow": "雪景",
    "window": "窗边",
    "simple_background": "简洁纯色背景",
    "white_background": "纯白背景",
    "black_background": "暗色背景",
    "gradient_background": "渐变背景",
    "sunlight": "自然日光",
    "backlighting": "逆光光影",
    "petals": "飘落花瓣",
}

FAMILY_MAP: dict[str, str] = {
    "Everyday & School": "日常校园",
    "Fantasy & Sci-Fi": "奇幻科幻",
    "Kemonomimi": "兽耳萌系",
    "Traditional & Cultural": "传统国风/和风",
    "Action & Combat": "战斗动作",
    "Idol & Performance": "偶像舞台",
    "Gothic & Dark": "哥特暗黑",
    "Casual & Modern": "现代休闲",
    "Sports & Active": "运动活力",
    "Sci-Fi & Mecha": "科幻机甲",
    "Historical & Royal": "宫廷礼服",
}


# 反向别名正则表，用于从模型自由生成的中文或英文文本中稳健抽取预测属性（用于客观 F1 评估）
HAIR_COLOR_EVAL_PATTERNS: dict[str, list[str]] = {
    "black_hair": ["黑发", "黑色长发", "黑色短发", "黑色头发", "黑长直", "black hair", "dark hair"],
    "blonde_hair": ["金发", "金色长发", "金色短发", "金色头发", "黄发", "blonde", "golden hair", "yellow hair"],
    "brown_hair": ["棕发", "棕色", "褐发", "茶色头发", "brown hair", "brunette"],
    "white_hair": ["白发", "白色头发", "白色长发", "白色短发", "white hair"],
    "silver_hair": ["银发", "银白色", "银色头发", "silver hair", "platinum hair"],
    "grey_hair": ["灰发", "灰色头发", "grey hair", "gray hair"],
    "blue_hair": ["蓝发", "蓝色头发", "蓝色长发", "蓝色短发", "水蓝发", "blue hair", "cyan hair", "aqua hair"],
    "red_hair": ["红发", "红色头发", "红色长发", "酒红发", "red hair", "crimson hair"],
    "pink_hair": ["粉发", "粉色头发", "粉红发", "pink hair"],
    "purple_hair": ["紫发", "紫色头发", "淡紫发", "purple hair", "violet hair", "lavender hair"],
    "green_hair": ["绿发", "绿色头发", "翠绿发", "green hair", "mint hair"],
    "orange_hair": ["橙发", "橘发", "橙色头发", "橘色头发", "orange hair", "ginger hair"],
}

EYE_COLOR_EVAL_PATTERNS: dict[str, list[str]] = {
    "blue_eyes": ["蓝瞳", "蓝色眼", "蓝眼睛", "碧蓝", "blue eyes", "cyan eyes", "aqua eyes"],
    "red_eyes": ["红瞳", "红色眼", "红眼睛", "绯红", "red eyes", "crimson eyes"],
    "green_eyes": ["绿瞳", "绿色眼", "绿眼睛", "翠绿眼", "green eyes", "emerald eyes"],
    "yellow_eyes": ["黄瞳", "金瞳", "金色眼", "琥珀", "yellow eyes", "gold eyes", "golden eyes", "amber eyes"],
    "purple_eyes": ["紫瞳", "紫色眼", "紫眼睛", "紫罗兰眼", "purple eyes", "violet eyes"],
    "brown_eyes": ["棕瞳", "棕色眼", "褐瞳", "brown eyes"],
    "pink_eyes": ["粉瞳", "粉色眼", "pink eyes"],
    "black_eyes": ["黑瞳", "黑色眼", "黑眼睛", "black eyes", "dark eyes"],
    "orange_eyes": ["橙瞳", "橙色眼", "橘色眼", "orange eyes"],
    "grey_eyes": ["灰瞳", "灰色眼", "银瞳", "grey eyes", "gray eyes", "silver eyes"],
    "closed_eyes": ["闭眼", "闭着眼", "双眼微闭", "closed eyes"],
}

EXPRESSION_EVAL_PATTERNS: dict[str, list[str]] = {
    "cheerful": ["微笑", "欢快", "开心", "笑容", "笑颜", "开朗", "smile", "smiling", "cheerful", "happy", "grin"],
    "neutral": ["平静", "自然", "淡然", "面无表情", "沉静", "neutral", "calm", "expressionless", "serene"],
    "serious": ["严肃", "认真", "坚定", "冷峻", "凛然", "serious", "determined", "focused", "stern"],
    "embarrassed_blushing": ["害羞", "脸红", "羞涩", "红晕", "blush", "blushing", "embarrassed", "shy"],
    "melancholy": ["忧郁", "悲伤", "伤感", "哀伤", "落泪", "哭", "melancholy", "sad", "sorrow", "tears", "crying"],
    "angry": ["生气", "愤怒", "怒视", "皱眉", "angry", "furious", "annoyed", "glaring"],
    "surprised": ["惊讶", "吃惊", "震惊", "张嘴", "surprised", "shocked", "astonished"],
    "smug": ["得意", "俏皮", "傲娇", "坏笑", "smug", "playful", "mischievous"],
}

OUTFIT_EVAL_PATTERNS: dict[str, list[str]] = {
    "school_uniform": ["校服", "校园制服", "水手服", "制服", "school uniform", "serafuku", "sailor"],
    "dress": ["连衣裙", "礼服", "洋装", "长裙", "婚纱", "洛丽塔", "dress", "gown", "lolita"],
    "kimono": ["和服", "浴衣", "和风", "kimono", "yukata", "japanese clothes"],
    "chinese_clothes": ["旗袍", "汉服", "古装", "中式", "china dress", "cheongsam", "hanfu"],
    "maid": ["女仆", "围裙", "maid", "apron"],
    "armor": ["盔甲", "铠甲", "战甲", "护甲", "armor", "armour"],
    "casual": ["卫衣", "毛衣", "夹克", "衬衫", "牛仔", "T恤", "休闲", "hoodie", "sweater", "jacket", "shirt", "casual"],
    "suit": ["西装", "正装", "军装", "suit", "blazer", "military"],
}


def extract_structured_attributes(
    tags: list[str],
    family: str = "",
    category: str = "",
    expression: str = "",
) -> dict[str, Any]:
    """从 AnimeOmni 的原始标注字段提取结构化中英文细粒度属性字典。"""
    tag_set = {t.strip().lower() for t in tags if t and isinstance(t, str)}

    counts = [v for k, v in COUNT_TAGS.items() if k in tag_set]
    hair_colors = [v for k, v in HAIR_COLOR_TAGS.items() if k in tag_set]
    hair_color_keys = [k for k in HAIR_COLOR_EVAL_PATTERNS if k in tag_set]
    # 合并 aqua_hair -> blue_hair 便于评估
    if "aqua_hair" in tag_set and "blue_hair" not in hair_color_keys:
        hair_color_keys.append("blue_hair")

    hair_styles = [v for k, v in HAIR_STYLE_TAGS.items() if k in tag_set]

    eye_colors = [v for k, v in EYE_COLOR_TAGS.items() if k in tag_set]
    eye_color_keys = [k for k in EYE_COLOR_EVAL_PATTERNS if k in tag_set]
    if "aqua_eyes" in tag_set and "blue_eyes" not in eye_color_keys:
        eye_color_keys.append("blue_eyes")
    if "golden_eyes" in tag_set and "yellow_eyes" not in eye_color_keys:
        eye_color_keys.append("yellow_eyes")

    outfits = [v for k, v in OUTFIT_TAGS.items() if k in tag_set]
    accessories = [v for k, v in ACCESSORY_PROP_TAGS.items() if k in tag_set]
    scenes = [v for k, v in SCENE_TAGS.items() if k in tag_set]

    expr_key = (expression or "").strip().lower()
    expr_zh = EXPRESSION_MAP.get(expr_key, "")
    if not expr_zh:
        if "smile" in tag_set:
            expr_key, expr_zh = "cheerful", "欢快微笑"
        elif "blush" in tag_set:
            expr_key, expr_zh = "embarrassed_blushing", "害羞脸红"
        else:
            expr_key, expr_zh = "neutral", "平静自然"

    # 归纳服饰大类 key 用于客观评估
    outfit_eval_keys: list[str] = []
    if tag_set & {"school_uniform", "serafuku", "sailor_collar"}:
        outfit_eval_keys.append("school_uniform")
    if tag_set & {"dress", "white_dress", "black_dress", "blue_dress", "red_dress", "pink_dress", "gala_dress", "wedding_dress", "sundress", "lolita_fashion", "gothic_lolita"}:
        outfit_eval_keys.append("dress")
    if tag_set & {"kimono", "yukata", "japanese_clothes"}:
        outfit_eval_keys.append("kimono")
    if tag_set & {"china_dress", "chinese_clothes", "hanfu"}:
        outfit_eval_keys.append("chinese_clothes")
    if tag_set & {"maid", "maid_headdress"}:
        outfit_eval_keys.append("maid")
    if "armor" in tag_set:
        outfit_eval_keys.append("armor")
    if tag_set & {"hoodie", "sweater", "cardigan", "jacket", "shirt", "blouse", "jeans", "shorts"}:
        outfit_eval_keys.append("casual")
    if tag_set & {"suit", "blazer", "military_uniform"}:
        outfit_eval_keys.append("suit")

    family_zh = FAMILY_MAP.get(family, family or "动漫插画")

    return {
        "counts_zh": counts[:2],
        "hair_colors_zh": hair_colors[:2],
        "hair_styles_zh": hair_styles[:3],
        "eye_colors_zh": eye_colors[:2],
        "expression_zh": expr_zh,
        "outfits_zh": outfits[:4],
        "accessories_zh": accessories[:5],
        "scenes_zh": scenes[:4],
        "family_zh": family_zh,
        "category_en": category,
        # 标准化评估键
        "eval_keys": {
            "hair_color": hair_color_keys,
            "eye_color": eye_color_keys,
            "expression": [expr_key] if expr_key in EXPRESSION_EVAL_PATTERNS else [],
            "outfit": outfit_eval_keys,
        },
    }


def clean_danbooru_tags(raw_tags: list[str], blocked_patterns: tuple[str, ...], max_tags: int = 24) -> list[str]:
    """清洗 Danbooru 标签，去除元信息/敏感词/低价值标签，返回高价值视觉提示词列表。"""
    cleaned: list[str] = []
    seen: set[str] = set()
    blocked_set = set(blocked_patterns)
    for t in raw_tags:
        t_norm = t.strip().lower()
        if not t_norm or t_norm in seen:
            continue
        if t_norm in blocked_set:
            continue
        if any(p in t_norm for p in ("commentary", "watermark", "signature", "breast", "cleavage", "nipple", "nsfw", "variant_set", "datamine", "pixiv", "twitter", "bad_", "absurdres", "highres", "lowres", "official_")):
            continue
        # 过滤纯颜文字或超长角色括号串，保留通用视觉绘画词
        if len(t_norm) <= 2 or t_norm.startswith(":"):
            continue
        seen.add(t_norm)
        cleaned.append(t_norm.replace("_", " "))
        if len(cleaned) >= max_tags:
            break
    return cleaned


def extract_predicted_eval_keys(text: str) -> dict[str, set[str]]:
    """从模型输出的中文或英文描述文本中抽取预测的动漫属性键集合。"""
    low = (text or "").lower()
    out: dict[str, set[str]] = {
        "hair_color": set(),
        "eye_color": set(),
        "expression": set(),
        "outfit": set(),
    }
    for attr_name, table in (
        ("hair_color", HAIR_COLOR_EVAL_PATTERNS),
        ("eye_color", EYE_COLOR_EVAL_PATTERNS),
        ("expression", EXPRESSION_EVAL_PATTERNS),
        ("outfit", OUTFIT_EVAL_PATTERNS),
    ):
        for key, patterns in table.items():
            for pat in patterns:
                if pat in low:
                    out[attr_name].add(key)
                    break
    return out


def compute_attribute_f1(
    gt_list: list[dict[str, list[str]]],
    pred_texts: list[str],
) -> dict[str, float]:
    """
    计算动漫细粒度属性识别指标（Micro/Macro F1）：
    分别统计发色、瞳色、表情、服饰四大维度及总体 Macro-F1。
    """
    stats = {k: {"tp": 0, "fp": 0, "fn": 0} for k in ("hair_color", "eye_color", "expression", "outfit")}

    for gt, text in zip(gt_list, pred_texts):
        pred = extract_predicted_eval_keys(text)
        for dim in stats:
            g_set = set(gt.get(dim, []))
            p_set = pred[dim]
            if not g_set:
                continue
            stats[dim]["tp"] += len(g_set & p_set)
            stats[dim]["fp"] += len(p_set - g_set)
            stats[dim]["fn"] += len(g_set - p_set)

    results: dict[str, float] = {}
    f1s: list[float] = []
    for dim, s in stats.items():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        results[f"{dim}_f1"] = round(f1 * 100.0, 2)
        f1s.append(f1 * 100.0)

    results["attr_macro_f1"] = round(sum(f1s) / len(f1s), 2) if f1s else 0.0
    return results


def build_chinese_attribute_summary(attrs: dict[str, Any]) -> str:
    """基于结构化标签构建 100% 事实精准的中文属性卡片文本（用于多任务 VQA 训练与兜底）。"""
    parts: list[str] = []
    if attrs["counts_zh"]:
        parts.append(f"人物主体：{'、'.join(attrs['counts_zh'])}")
    hair = attrs["hair_colors_zh"] + attrs["hair_styles_zh"]
    if hair:
        parts.append(f"发色与发型：{'、'.join(hair)}")
    if attrs["eye_colors_zh"]:
        parts.append(f"瞳色特征：{'、'.join(attrs['eye_colors_zh'])}")
    if attrs["expression_zh"]:
        parts.append(f"面部神态：{attrs['expression_zh']}")
    if attrs["outfits_zh"]:
        parts.append(f"核心服饰：{'、'.join(attrs['outfits_zh'])}")
    if attrs["accessories_zh"]:
        parts.append(f"配饰与道具：{'、'.join(attrs['accessories_zh'])}")
    if attrs["scenes_zh"]:
        parts.append(f"场景背景：{'、'.join(attrs['scenes_zh'])}")
    if attrs["family_zh"]:
        parts.append(f"题材风格：{attrs['family_zh']}")
    return "；".join(parts) + "。"
