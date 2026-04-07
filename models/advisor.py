"""
瑜伽動作建議生成器
根據評分結果產出中文修正建議。
"""

# 每個關節的修正建議模板
# key: (pose_class, joint_name), value: {condition: suggestion}
ADVICE_RULES = {
    # === Downdog ===
    ("downdog", "左肘"): {"high": "左手臂再伸直一些", "low": None},
    ("downdog", "右肘"): {"high": "右手臂再伸直一些", "low": None},
    ("downdog", "左肩"): {"high": "雙手再向前延伸，拉長背部", "low": None},
    ("downdog", "右肩"): {"high": "雙手再向前延伸，拉長背部", "low": None},
    ("downdog", "左髖"): {"low": "臀部再向上推高，形成倒 V 型", "high": "身體再折疊一些"},
    ("downdog", "右髖"): {"low": "臀部再向上推高，形成倒 V 型", "high": "身體再折疊一些"},
    ("downdog", "左膝"): {"high": "左腿嘗試伸直，腳跟輕觸地面", "low": None},
    ("downdog", "右膝"): {"high": "右腿嘗試伸直，腳跟輕觸地面", "low": None},

    # === Goddess ===
    ("goddess", "左肘"): {"high": "左手肘彎曲至 90 度", "low": "左手肘稍微打開一些"},
    ("goddess", "右肘"): {"high": "右手肘彎曲至 90 度", "low": "右手肘稍微打開一些"},
    ("goddess", "左膝"): {"high": "左膝再彎曲深一些", "low": "左膝不要過度彎曲"},
    ("goddess", "右膝"): {"high": "右膝再彎曲深一些", "low": "右膝不要過度彎曲"},

    # === Plank ===
    ("plank", "左肘"): {"high": "手臂伸直撐穩", "low": None},
    ("plank", "右肘"): {"high": "手臂伸直撐穩", "low": None},
    ("plank", "左髖"): {"high": "臀部放低，身體保持一直線", "low": "臀部抬高一些，不要塌腰"},
    ("plank", "右髖"): {"high": "臀部放低，身體保持一直線", "low": "臀部抬高一些，不要塌腰"},
    ("plank", "左膝"): {"high": "雙腿伸直用力", "low": None},
    ("plank", "右膝"): {"high": "雙腿伸直用力", "low": None},

    # === Tree ===
    ("tree", "左肩"): {"high": "雙手向上延伸，掌心相對", "low": None},
    ("tree", "右肩"): {"high": "雙手向上延伸，掌心相對", "low": None},
    ("tree", "左髖"): {"high": "站立腿保持筆直", "low": None},
    ("tree", "右髖"): {"high": "站立腿保持筆直", "low": None},
    ("tree", "左膝"): {"high": "站立腿膝蓋伸直", "low": None},
    ("tree", "右膝"): {"high": "站立腿膝蓋伸直", "low": None},

    # === Warrior 2 ===
    ("warrior2", "左肘"): {"high": "左手臂完全伸直", "low": None},
    ("warrior2", "右肘"): {"high": "右手臂完全伸直", "low": None},
    ("warrior2", "左肩"): {"low": "雙臂抬至肩膀水平", "high": "雙臂放低至肩膀高度"},
    ("warrior2", "右肩"): {"low": "雙臂抬至肩膀水平", "high": "雙臂放低至肩膀高度"},
    ("warrior2", "左膝"): {"high": "前腿膝蓋再彎曲，目標接近 90 度", "low": None},
    ("warrior2", "右膝"): {"high": "後腿保持伸直", "low": None},
}

# 角度偏差閾值（超過才給建議）
ADVICE_THRESHOLD = 15.0  # 度


def generate_advice(pose_class: str, joint_scores: dict) -> list[dict]:
    """
    根據評分結果生成修正建議。

    返回:
        [{"joint": str, "advice": str, "priority": float}, ...]
    """
    suggestions = []

    for joint_name, info in joint_scores.items():
        diff = info["diff"]
        if diff < ADVICE_THRESHOLD:
            continue

        actual = info["angle"]
        ideal = info["ideal"]
        direction = "high" if actual > ideal else "low"

        key = (pose_class, joint_name)
        if key in ADVICE_RULES:
            advice_text = ADVICE_RULES[key].get(direction)
            if advice_text:
                suggestions.append({
                    "joint": joint_name,
                    "advice": advice_text,
                    "priority": diff * info["weight"],
                    "detail": f"目前 {actual:.0f}°，建議 {ideal:.0f}°",
                })

    suggestions.sort(key=lambda x: x["priority"], reverse=True)
    return suggestions
