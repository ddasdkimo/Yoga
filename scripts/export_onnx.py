"""
導出 PyTorch 模型為 ONNX 格式 + 特徵標準化參數 JSON。
瀏覽器端使用 ONNX Runtime Web 載入。

用法:
    python scripts/export_onnx.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.classifier import YogaPoseClassifier

OUTPUT_DIR = Path("web/models")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 載入 checkpoint
    ckpt = torch.load("models/yoga_classifier.pth", map_location="cpu", weights_only=False)
    model = YogaPoseClassifier(
        input_dim=ckpt["feature_dim"],
        num_classes=len(ckpt["pose_classes"]),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # 導出 ONNX
    dummy = torch.randn(1, ckpt["feature_dim"])
    onnx_path = OUTPUT_DIR / "yoga_classifier.onnx"

    torch.onnx.export(
        model, dummy,
        str(onnx_path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

    # 驗證 ONNX
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # 用 ONNX Runtime 驗證推論結果一致
    sess = ort.InferenceSession(str(onnx_path))
    test_input = dummy.numpy()
    with torch.no_grad():
        torch_out = model(dummy).numpy()
    onnx_out = sess.run(None, {"features": test_input})[0]
    diff = np.abs(torch_out - onnx_out).max()
    print(f"ONNX 導出完成: {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")
    print(f"PyTorch vs ONNX 最大差異: {diff:.8f}")

    # 導出標準化參數和類別名稱為 JSON（供 JS 使用）
    params = {
        "feature_mean": ckpt["feature_mean"].tolist(),
        "feature_std": ckpt["feature_std"].tolist(),
        "pose_classes": ckpt["pose_classes"],
        "feature_dim": ckpt["feature_dim"],
    }
    params_path = OUTPUT_DIR / "model_params.json"
    with open(params_path, "w") as f:
        json.dump(params, f)
    print(f"參數導出: {params_path}")


if __name__ == "__main__":
    main()
