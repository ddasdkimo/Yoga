"""
瑜伽動作標準度評分器
基於關節角度與標準姿勢的比對，輸出 0-100 分。
"""

import numpy as np
from .features import compute_angles, parse_keypoints, ANGLE_JOINTS

# 每個動作的理想角度和權重
# 角度索引對應 ANGLE_JOINTS 的順序
# (ideal_angle_degrees, weight)
POSE_STANDARDS = {
    "downdog": {
        # 左肘、右肘（手臂伸直）
        0: (170, 2.0), 1: (170, 2.0),
        # 左肩、右肩（手臂高舉）
        2: (170, 2.5), 3: (170, 2.5),
        # 左髖、右髖（折疊角度）
        4: (70, 3.0), 5: (70, 3.0),
        # 左膝、右膝（腿伸直）
        6: (170, 2.0), 7: (170, 2.0),
    },
    "goddess": {
        # 左肘、右肘（彎曲90度）
        0: (90, 2.0), 1: (90, 2.0),
        # 左肩、右肩（手臂展開）
        2: (90, 2.0), 3: (90, 2.0),
        # 左髖、右髖
        4: (100, 2.0), 5: (100, 2.0),
        # 左膝、右膝（彎曲）
        6: (100, 3.0), 7: (100, 3.0),
    },
    "plank": {
        # 左肘、右肘（伸直）
        0: (170, 2.0), 1: (170, 2.0),
        # 左肩、右肩
        2: (80, 2.0), 3: (80, 2.0),
        # 左髖、右髖（身體一直線）
        4: (170, 3.0), 5: (170, 3.0),
        # 左膝、右膝（伸直）
        6: (170, 2.5), 7: (170, 2.5),
    },
    "tree": {
        # 左肩、右肩（手臂上舉）
        2: (170, 2.0), 3: (170, 2.0),
        # 左髖、右髖（站直）
        4: (170, 2.5), 5: (170, 2.5),
        # 站立腿膝蓋伸直
        6: (170, 3.0), 7: (170, 3.0),
    },
    "warrior2": {
        # 左肘、右肘（手臂伸直）
        0: (170, 2.5), 1: (170, 2.5),
        # 左肩、右肩（手臂水平展開）
        2: (90, 2.5), 3: (90, 2.5),
        # 前腿膝蓋（90度彎曲） — 用左膝或右膝
        6: (100, 3.0),
        # 後腿伸直
        7: (170, 2.5),
    },
}

ANGLE_NAMES = [
    "左肘", "右肘", "左肩", "右肩", "左髖", "右髖",
    "左膝", "右膝", "左踝", "右踝",
    "左肩展開", "右肩展開", "左髖展開", "右髖展開",
]


def score_pose(kp_flat: list[float], pose_class: str) -> dict:
    """
    評估動作標準度。

    返回:
        {
            "total_score": float (0-100),
            "joint_scores": {關節名: {"angle": float, "ideal": float, "score": float, "weight": float}},
        }
    """
    if pose_class not in POSE_STANDARDS:
        return {"total_score": 0.0, "joint_scores": {}}

    kps = parse_keypoints(kp_flat)
    angles = compute_angles(kps)
    standards = POSE_STANDARDS[pose_class]

    weighted_sum = 0.0
    weight_total = 0.0
    joint_scores = {}

    for joint_idx, (ideal, weight) in standards.items():
        actual = float(angles[joint_idx])
        diff = abs(actual - ideal)
        # 角度相似度：差 0° = 1.0, 差 45° = 0.75, 差 90° = 0.5
        similarity = max(0.0, 1.0 - diff / 180.0)
        score = similarity * 100.0

        joint_name = ANGLE_NAMES[joint_idx]
        joint_scores[joint_name] = {
            "angle": round(actual, 1),
            "ideal": ideal,
            "score": round(score, 1),
            "weight": weight,
            "diff": round(diff, 1),
        }

        weighted_sum += score * weight
        weight_total += weight

    total = weighted_sum / weight_total if weight_total > 0 else 0.0

    return {
        "total_score": round(total, 1),
        "joint_scores": joint_scores,
    }
