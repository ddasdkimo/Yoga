"""
瑜伽辨識推論 Pipeline
整合：MediaPipe 偵測 → 特徵提取 → 分類 → 評分 → 建議
"""

from pathlib import Path

import cv2
import numpy as np
import torch
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

from .features import extract_features, FEATURE_DIM
from .classifier import YogaPoseClassifier, POSE_CLASSES
from .scorer import score_pose
from .advisor import generate_advice

MODEL_DIR = Path(__file__).parent
DEFAULT_CLASSIFIER = MODEL_DIR / "yoga_classifier.pth"
DEFAULT_POSE_MODEL = MODEL_DIR.parent / "configs" / "pose_landmarker_heavy.task"


class YogaPipeline:
    def __init__(
        self,
        classifier_path: str | Path = DEFAULT_CLASSIFIER,
        pose_model_path: str | Path = DEFAULT_POSE_MODEL,
    ):
        # 載入分類器
        checkpoint = torch.load(str(classifier_path), map_location="cpu", weights_only=False)
        self.model = YogaPoseClassifier(
            input_dim=checkpoint["feature_dim"],
            num_classes=len(checkpoint["pose_classes"]),
        )
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        self.feature_mean = checkpoint["feature_mean"]
        self.feature_std = checkpoint["feature_std"]
        self.pose_classes = checkpoint["pose_classes"]

        # 載入 MediaPipe
        pose_model_path = str(pose_model_path)
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=pose_model_path),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
        )
        self.landmarker = PoseLandmarker.create_from_options(options)

    def detect_keypoints(self, image: np.ndarray) -> list[float] | None:
        """從圖片偵測 33 個關鍵點，回傳 COCO 格式 [x,y,v,...] 或 None。"""
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.landmarker.detect(mp_image)

        if not results.pose_landmarks or len(results.pose_landmarks) == 0:
            return None

        keypoints = []
        for lm in results.pose_landmarks[0]:
            x = lm.x * w
            y = lm.y * h
            v = 2 if lm.visibility > 0.5 else (1 if lm.visibility > 0.1 else 0)
            keypoints.extend([x, y, v])
        return keypoints

    def classify(self, keypoints: list[float]) -> tuple[str, float, list[tuple[str, float]]]:
        """
        分類動作。
        回傳: (predicted_class, confidence, all_probs)
        """
        feat = extract_features(keypoints)
        feat_norm = (feat - self.feature_mean) / self.feature_std
        x = torch.tensor(feat_norm, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0]

        idx = probs.argmax().item()
        all_probs = [(self.pose_classes[i], float(probs[i])) for i in range(len(self.pose_classes))]
        all_probs.sort(key=lambda x: x[1], reverse=True)

        return self.pose_classes[idx], float(probs[idx]), all_probs

    def analyze(self, image: np.ndarray) -> dict | None:
        """
        完整分析：偵測 → 分類 → 評分 → 建議。

        回傳:
            {
                "keypoints": [...],
                "pose_class": str,
                "confidence": float,
                "all_probs": [...],
                "score": {"total_score": float, "joint_scores": {...}},
                "advice": [{...}, ...],
            }
            或 None（偵測不到人）
        """
        keypoints = self.detect_keypoints(image)
        if keypoints is None:
            return None

        pose_class, confidence, all_probs = self.classify(keypoints)
        score = score_pose(keypoints, pose_class)
        advice = generate_advice(pose_class, score["joint_scores"])

        return {
            "keypoints": keypoints,
            "pose_class": pose_class,
            "confidence": confidence,
            "all_probs": all_probs,
            "score": score,
            "advice": advice,
        }
