"""
特徵工程模組
從 33 個 BlazePose 關鍵點提取可用於分類和評分的特徵向量。
"""

import numpy as np

# BlazePose 33 關鍵點索引
KP = {
    "nose": 0, "left_eye_inner": 1, "left_eye": 2, "left_eye_outer": 3,
    "right_eye_inner": 4, "right_eye": 5, "right_eye_outer": 6,
    "left_ear": 7, "right_ear": 8, "mouth_left": 9, "mouth_right": 10,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_pinky": 17, "right_pinky": 18,
    "left_index": 19, "right_index": 20,
    "left_thumb": 21, "right_thumb": 22,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}

# 要計算角度的關節三元組 (A, vertex, B) — 角度在 vertex 處
ANGLE_JOINTS = [
    ("left_shoulder", "left_elbow", "left_wrist"),      # 左肘
    ("right_shoulder", "right_elbow", "right_wrist"),    # 右肘
    ("left_hip", "left_shoulder", "left_elbow"),         # 左肩
    ("right_hip", "right_shoulder", "right_elbow"),      # 右肩
    ("left_shoulder", "left_hip", "left_knee"),          # 左髖
    ("right_shoulder", "right_hip", "right_knee"),       # 右髖
    ("left_hip", "left_knee", "left_ankle"),             # 左膝
    ("right_hip", "right_knee", "right_ankle"),          # 右膝
    ("left_knee", "left_ankle", "left_foot_index"),      # 左踝
    ("right_knee", "right_ankle", "right_foot_index"),   # 右踝
    ("left_shoulder", "right_shoulder", "right_elbow"),   # 肩寬展開
    ("right_shoulder", "left_shoulder", "left_elbow"),    # 肩寬展開(反)
    ("left_hip", "right_hip", "right_knee"),             # 髖展開
    ("right_hip", "left_hip", "left_knee"),              # 髖展開(反)
]

# 肢體向量對 (起點, 終點)
LIMB_VECTORS = [
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    ("nose", "left_shoulder"), ("nose", "right_shoulder"),
]


def _angle_between(a: np.ndarray, vertex: np.ndarray, b: np.ndarray) -> float:
    """計算三點在 vertex 處的角度（度數）。"""
    v1 = a - vertex
    v2 = b - vertex
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    cos = np.clip(cos, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def parse_keypoints(kp_flat: list[float]) -> np.ndarray:
    """將 COCO 格式 [x0,y0,v0, x1,y1,v1, ...] 轉為 (33, 3) array。"""
    return np.array(kp_flat, dtype=np.float32).reshape(33, 3)


def normalize_keypoints(kps: np.ndarray) -> np.ndarray:
    """正規化關鍵點：以髖部中心為原點，肩寬為尺度。"""
    xy = kps[:, :2].copy()
    hip_center = (xy[KP["left_hip"]] + xy[KP["right_hip"]]) / 2.0
    xy -= hip_center

    shoulder_dist = np.linalg.norm(xy[KP["left_shoulder"]] - xy[KP["right_shoulder"]])
    if shoulder_dist > 1e-4:
        xy /= shoulder_dist

    return xy


def compute_angles(kps: np.ndarray) -> np.ndarray:
    """計算 14 個關節角度（度數）。"""
    xy = kps[:, :2]
    angles = []
    for a_name, v_name, b_name in ANGLE_JOINTS:
        a = xy[KP[a_name]]
        v = xy[KP[v_name]]
        b = xy[KP[b_name]]
        angles.append(_angle_between(a, v, b))
    return np.array(angles, dtype=np.float32)


def compute_limb_vectors(kps: np.ndarray) -> np.ndarray:
    """計算 14 個肢體方向向量（正規化為單位向量）。"""
    xy = kps[:, :2]
    vectors = []
    for start_name, end_name in LIMB_VECTORS:
        v = xy[KP[end_name]] - xy[KP[start_name]]
        norm = np.linalg.norm(v) + 1e-8
        vectors.extend([v[0] / norm, v[1] / norm])
    return np.array(vectors, dtype=np.float32)


def compute_geometry(kps: np.ndarray) -> np.ndarray:
    """計算幾何特徵：軀幹傾斜、重心、對稱度等。"""
    xy = kps[:, :2]
    vis = kps[:, 2]

    # 軀幹傾斜角（肩中心 → 髖中心的角度）
    shoulder_mid = (xy[KP["left_shoulder"]] + xy[KP["right_shoulder"]]) / 2.0
    hip_mid = (xy[KP["left_hip"]] + xy[KP["right_hip"]]) / 2.0
    torso_vec = hip_mid - shoulder_mid
    torso_angle = float(np.degrees(np.arctan2(torso_vec[0], torso_vec[1] + 1e-8)))

    # 重心（可見關鍵點的平均位置，正規化）
    visible = vis > 0.5
    if visible.sum() > 0:
        cog = xy[visible].mean(axis=0)
    else:
        cog = np.zeros(2)
    # 正規化到 hip_center
    hip_center = (xy[KP["left_hip"]] + xy[KP["right_hip"]]) / 2.0
    shoulder_dist = np.linalg.norm(xy[KP["left_shoulder"]] - xy[KP["right_shoulder"]]) + 1e-8
    cog_norm = (cog - hip_center) / shoulder_dist

    # 左右對稱度（左右對應關節距離的差異）
    pairs = [
        ("left_shoulder", "right_shoulder"), ("left_elbow", "right_elbow"),
        ("left_wrist", "right_wrist"), ("left_hip", "right_hip"),
        ("left_knee", "right_knee"), ("left_ankle", "right_ankle"),
    ]
    symmetry_diffs = []
    for lname, rname in pairs:
        l_dist = np.linalg.norm(xy[KP[lname]] - hip_center)
        r_dist = np.linalg.norm(xy[KP[rname]] - hip_center)
        symmetry_diffs.append(abs(l_dist - r_dist) / shoulder_dist)
    symmetry = float(np.mean(symmetry_diffs))

    return np.array([torso_angle, cog_norm[0], cog_norm[1], symmetry], dtype=np.float32)


def extract_features(kp_flat: list[float]) -> np.ndarray:
    """
    從 COCO 格式關鍵點提取完整特徵向量。

    輸入: [x0,y0,v0, x1,y1,v1, ...] 共 99 個值
    輸出: 特徵向量 (N,) — 正規化座標(66) + 角度(14) + 肢體向量(28) + 幾何(4) = 112 維
    """
    kps = parse_keypoints(kp_flat)
    norm_xy = normalize_keypoints(kps)
    angles = compute_angles(kps)
    limb_vecs = compute_limb_vectors(kps)
    geom = compute_geometry(kps)

    features = np.concatenate([
        norm_xy.flatten(),   # 33×2 = 66
        angles,              # 14
        limb_vecs,           # 14×2 = 28
        geom,                # 4
    ])
    return features  # 112 維


FEATURE_DIM = 112
