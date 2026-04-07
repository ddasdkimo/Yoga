"""
MediaPipe BlazePose 預標註腳本
對所有圖片偵測 33 個關鍵點，輸出 COCO Keypoints JSON 格式。
用途：上傳至 CVAT 作為預標註，讓人工只需校正而非從零標註。

用法：
    python scripts/pre_annotate.py --input data/raw/DATASET --output data/processed/coco_annotations.json
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)
from tqdm import tqdm

MODEL_PATH = str(Path(__file__).parent.parent / "configs" / "pose_landmarker_heavy.task")

BLAZEPOSE_KEYPOINTS = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

SKELETON_EDGES = [
    [0, 1], [1, 2], [2, 3], [3, 7],
    [0, 4], [4, 5], [5, 6], [6, 8],
    [9, 10],
    [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
    [15, 17], [15, 19], [15, 21],
    [16, 18], [16, 20], [16, 22],
    [11, 23], [12, 24], [23, 24],
    [23, 25], [25, 27], [24, 26], [26, 28],
    [27, 29], [29, 31], [27, 31],
    [28, 30], [30, 32], [28, 32],
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(input_dir: Path) -> list[dict]:
    """收集所有圖片，從目錄結構推斷 pose_class。"""
    images = []
    for img_path in sorted(input_dir.rglob("*")):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        pose_class = img_path.parent.name
        split = img_path.parent.parent.name  # TRAIN or TEST
        images.append({
            "path": img_path,
            "pose_class": pose_class,
            "split": split,
        })
    return images


def create_landmarker() -> PoseLandmarker:
    """建立 PoseLandmarker 實例（重複使用以提升效能）。"""
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
    )
    return PoseLandmarker.create_from_options(options)


def run_mediapipe(
    landmarker: PoseLandmarker, image_path: Path
) -> tuple[list[float], int, int, int] | None:
    """對單張圖片執行 BlazePose，回傳 COCO 格式 keypoints 陣列。"""
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    h, w = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    results = landmarker.detect(mp_image)

    if not results.pose_landmarks or len(results.pose_landmarks) == 0:
        return None

    landmarks = results.pose_landmarks[0]
    keypoints = []
    num_visible = 0
    for lm in landmarks:
        x = round(lm.x * w, 2)
        y = round(lm.y * h, 2)
        # COCO visibility: 0=not labeled, 1=labeled but occluded, 2=labeled and visible
        if lm.visibility > 0.5:
            v = 2
            num_visible += 1
        elif lm.visibility > 0.1:
            v = 1
            num_visible += 1
        else:
            v = 0
        keypoints.extend([x, y, v])

    return keypoints, num_visible, w, h


def build_coco_json(
    images_info: list[dict],
    input_dir: Path,
) -> dict:
    """對所有圖片執行 MediaPipe 並建構 COCO Keypoints JSON。"""
    coco = {
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": "yoga_pose",
                "supercategory": "person",
                "keypoints": BLAZEPOSE_KEYPOINTS,
                "skeleton": [[a + 1, b + 1] for a, b in SKELETON_EDGES],  # COCO 1-indexed
            }
        ],
    }

    ann_id = 1
    skipped = 0
    landmarker = create_landmarker()

    for img_id, info in enumerate(tqdm(images_info, desc="Pre-annotating"), start=1):
        img_path = info["path"]
        rel_path = str(img_path.relative_to(input_dir))

        image = cv2.imread(str(img_path))
        if image is None:
            skipped += 1
            continue
        h, w = image.shape[:2]

        coco["images"].append({
            "id": img_id,
            "file_name": rel_path,
            "width": w,
            "height": h,
            "pose_class": info["pose_class"],
            "split": info["split"],
        })

        result = run_mediapipe(landmarker, img_path)
        if result is None:
            skipped += 1
            continue

        keypoints, num_visible, _, _ = result

        # 計算 bounding box（從關鍵點）
        xs = [keypoints[i] for i in range(0, len(keypoints), 3) if keypoints[i + 2] > 0]
        ys = [keypoints[i + 1] for i in range(0, len(keypoints), 3) if keypoints[i + 2] > 0]
        if xs and ys:
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            bbox = [round(x_min, 2), round(y_min, 2),
                    round(x_max - x_min, 2), round(y_max - y_min, 2)]
            area = round(bbox[2] * bbox[3], 2)
        else:
            bbox = [0, 0, 0, 0]
            area = 0

        coco["annotations"].append({
            "id": ann_id,
            "image_id": img_id,
            "category_id": 1,
            "keypoints": keypoints,
            "num_keypoints": num_visible,
            "bbox": bbox,
            "area": area,
            "iscrowd": 0,
        })
        ann_id += 1

    print(f"\n完成: {len(coco['annotations'])} 張成功標註, {skipped} 張跳過")
    return coco


def main():
    parser = argparse.ArgumentParser(description="MediaPipe BlazePose 預標註")
    parser.add_argument("--input", type=str, default="data/raw/DATASET",
                        help="圖片根目錄")
    parser.add_argument("--output", type=str, default="data/processed/coco_annotations.json",
                        help="輸出 COCO JSON 路徑")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"掃描圖片: {input_dir}")
    images_info = collect_images(input_dir)
    print(f"找到 {len(images_info)} 張圖片")

    coco = build_coco_json(images_info, input_dir)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)

    print(f"已儲存: {output_path}")


if __name__ == "__main__":
    main()
