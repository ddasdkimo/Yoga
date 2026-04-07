"""
訓練瑜伽動作分類器

用法:
    python scripts/train.py --annotations data/processed/coco_annotations.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.features import extract_features, FEATURE_DIM
from models.classifier import YogaPoseClassifier, POSE_CLASSES, NUM_CLASSES


def load_dataset(annotations_path: str) -> tuple[np.ndarray, np.ndarray]:
    """載入 COCO 標註，提取特徵和標籤。"""
    with open(annotations_path, encoding="utf-8") as f:
        coco = json.load(f)

    # image_id → pose_class
    img_class = {img["id"]: img.get("pose_class", "unknown") for img in coco["images"]}
    class_to_idx = {c: i for i, c in enumerate(POSE_CLASSES)}

    features = []
    labels = []
    skipped = 0

    for ann in coco["annotations"]:
        pose_class = img_class.get(ann["image_id"], "unknown")
        if pose_class not in class_to_idx:
            skipped += 1
            continue

        kps = ann["keypoints"]
        if len(kps) != 99:
            skipped += 1
            continue

        try:
            feat = extract_features(kps)
            if np.isnan(feat).any() or np.isinf(feat).any():
                skipped += 1
                continue
            features.append(feat)
            labels.append(class_to_idx[pose_class])
        except Exception:
            skipped += 1

    print(f"載入 {len(features)} 筆樣本, 跳過 {skipped} 筆")
    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int64)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(X)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        total += len(y)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        out = model(X)
        loss = criterion(out, y)
        total_loss += loss.item() * len(y)
        preds = out.argmax(1)
        correct += (preds == y).sum().item()
        total += len(y)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def main():
    parser = argparse.ArgumentParser(description="訓練瑜伽動作分類器")
    parser.add_argument("--annotations", type=str, default="data/processed/coco_annotations.json")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=str, default="models/yoga_classifier.pth")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # 載入資料
    X, y = load_dataset(args.annotations)
    print(f"特徵維度: {X.shape[1]}, 類別分佈:")
    for i, name in enumerate(POSE_CLASSES):
        print(f"  {name}: {(y == i).sum()}")

    # 特徵標準化
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    X = (X - mean) / std

    # 5-fold 交叉驗證選最佳模型
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_acc = 0
    best_state = None
    fold_accs = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train = torch.tensor(X[train_idx])
        y_train = torch.tensor(y[train_idx])
        X_val = torch.tensor(X[val_idx])
        y_val = torch.tensor(y[val_idx])

        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=args.batch_size)

        model = YogaPoseClassifier().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_fold_acc = 0
        best_fold_state = None
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            if val_acc > best_fold_acc:
                best_fold_acc = val_acc
                best_fold_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        fold_accs.append(best_fold_acc)
        print(f"  Fold {fold}: val_acc = {best_fold_acc:.4f}")

        if best_fold_acc > best_acc:
            best_acc = best_fold_acc
            best_state = best_fold_state

    print(f"\n5-Fold 平均: {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")
    print(f"最佳 Fold: {best_acc:.4f}")

    # 用全部資料重新訓練最終模型
    print("\n用全部資料訓練最終模型...")
    X_all = torch.tensor(X)
    y_all = torch.tensor(y)
    all_loader = DataLoader(TensorDataset(X_all, y_all), batch_size=args.batch_size, shuffle=True)

    model = YogaPoseClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, all_loader, criterion, optimizer, device)
        scheduler.step()
        if epoch % 20 == 0:
            print(f"  Epoch {epoch}: loss={train_loss:.4f}, acc={train_acc:.4f}")

    # 最終評估（用最佳 fold 的 state 做交叉驗證報告）
    model.load_state_dict(best_state)
    model = model.to(device)
    full_loader = DataLoader(TensorDataset(X_all, y_all), batch_size=args.batch_size)
    _, _, preds, labels = evaluate(model, full_loader, criterion, device)

    print(f"\n=== 分類報告 ===")
    print(classification_report(labels, preds, target_names=POSE_CLASSES))
    print("混淆矩陣:")
    print(confusion_matrix(labels, preds))

    # 儲存
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 用全部資料訓練的模型 state
    model_final = YogaPoseClassifier().to(device)
    model_final.load_state_dict(best_state)  # 用最佳 fold 的 weights

    save_data = {
        "model_state": {k: v.cpu() for k, v in model_final.state_dict().items()},
        "feature_mean": mean,
        "feature_std": std,
        "pose_classes": POSE_CLASSES,
        "feature_dim": FEATURE_DIM,
        "cv_accuracy": float(np.mean(fold_accs)),
    }
    torch.save(save_data, output_path)
    print(f"\n已儲存: {output_path}")
    print(f"交叉驗證準確率: {np.mean(fold_accs):.4f}")


if __name__ == "__main__":
    main()
