"""
CVAT 匯出與資料集整理腳本
從 CVAT 匯出校正後的標註，整理成可訓練的 COCO Keypoints 格式。

用法：
    python scripts/export_from_cvat.py \
        --host http://localhost:8080 \
        --user admin --password admin \
        --project-id 1 \
        --output data/exports/yoga_dataset

輸出結構：
    data/exports/yoga_dataset/
    ├── images/
    │   ├── train/
    │   └── val/
    ├── annotations/
    │   ├── train.json
    │   └── val.json
    └── stats.json
"""

import argparse
import json
import os
import random
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from cvat_sdk import make_client


def export_project_annotations(client, project_id: int) -> dict:
    """從 CVAT 匯出整個 Project 的 COCO Keypoints 標註。"""
    # 取得 project 下所有 tasks
    tasks, _ = client.tasks.list(project_id=project_id)
    print(f"Project {project_id} 共有 {len(tasks.results)} 個 Tasks")

    all_images = []
    all_annotations = []
    categories = None
    img_id_offset = 0
    ann_id_offset = 0

    for task in tasks.results:
        print(f"  匯出 Task {task.id}: {task.name} ...")

        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            client.tasks.retrieve_annotations(
                task.id,
                format_name="COCO Keypoints 1.0",
                filename=tmp_path,
            )

            with zipfile.ZipFile(tmp_path) as zf:
                json_files = [n for n in zf.namelist() if n.endswith(".json")]
                if not json_files:
                    print(f"    警告: 沒有找到 JSON 檔案，跳過")
                    continue
                with zf.open(json_files[0]) as f:
                    task_coco = json.load(f)
        finally:
            os.unlink(tmp_path)

        if categories is None and task_coco.get("categories"):
            categories = task_coco["categories"]

        # 重新編號並合併
        old_to_new_img = {}
        for img in task_coco.get("images", []):
            new_id = img["id"] + img_id_offset
            old_to_new_img[img["id"]] = new_id
            img["id"] = new_id
            img["source_task"] = task.name
            all_images.append(img)

        for ann in task_coco.get("annotations", []):
            ann["id"] = ann["id"] + ann_id_offset
            ann["image_id"] = old_to_new_img[ann["image_id"]]
            all_annotations.append(ann)

        img_id_offset += len(task_coco.get("images", [])) + 1
        ann_id_offset += len(task_coco.get("annotations", [])) + 1

    return {
        "images": all_images,
        "annotations": all_annotations,
        "categories": categories or [],
    }


def split_dataset(
    coco: dict,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[dict, dict]:
    """將資料集分割為 train/val，確保各類別比例一致。"""
    random.seed(seed)

    # 按 pose_class 分組
    class_images = defaultdict(list)
    img_id_to_img = {img["id"]: img for img in coco["images"]}
    ann_by_img = defaultdict(list)
    for ann in coco["annotations"]:
        ann_by_img[ann["image_id"]].append(ann)

    for img in coco["images"]:
        pose_class = img.get("pose_class", "unknown")
        class_images[pose_class].append(img["id"])

    val_ids = set()
    for cls, ids in class_images.items():
        random.shuffle(ids)
        n_val = max(1, int(len(ids) * val_ratio))
        val_ids.update(ids[:n_val])

    train_coco = {"images": [], "annotations": [], "categories": coco["categories"]}
    val_coco = {"images": [], "annotations": [], "categories": coco["categories"]}

    new_train_img_id, new_val_img_id = 1, 1
    new_train_ann_id, new_val_ann_id = 1, 1

    for img in coco["images"]:
        if img["id"] in val_ids:
            old_id = img["id"]
            img_copy = {**img, "id": new_val_img_id}
            val_coco["images"].append(img_copy)
            for ann in ann_by_img.get(old_id, []):
                val_coco["annotations"].append({
                    **ann, "id": new_val_ann_id, "image_id": new_val_img_id,
                })
                new_val_ann_id += 1
            new_val_img_id += 1
        else:
            old_id = img["id"]
            img_copy = {**img, "id": new_train_img_id}
            train_coco["images"].append(img_copy)
            for ann in ann_by_img.get(old_id, []):
                train_coco["annotations"].append({
                    **ann, "id": new_train_ann_id, "image_id": new_train_img_id,
                })
                new_train_ann_id += 1
            new_train_img_id += 1

    return train_coco, val_coco


def compute_stats(train_coco: dict, val_coco: dict) -> dict:
    """計算資料集統計資訊。"""
    def count_classes(coco_data):
        img_class = {img["id"]: img.get("pose_class", "unknown") for img in coco_data["images"]}
        return dict(Counter(
            img_class[ann["image_id"]] for ann in coco_data["annotations"]
        ))

    return {
        "train": {
            "images": len(train_coco["images"]),
            "annotations": len(train_coco["annotations"]),
            "classes": count_classes(train_coco),
        },
        "val": {
            "images": len(val_coco["images"]),
            "annotations": len(val_coco["annotations"]),
            "classes": count_classes(val_coco),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="從 CVAT 匯出並整理瑜伽資料集")
    parser.add_argument("--host", type=str,
                        default=os.environ.get("CVAT_HOST", "http://localhost:8080"))
    parser.add_argument("--user", type=str,
                        default=os.environ.get("CVAT_USER", "admin"))
    parser.add_argument("--password", type=str,
                        default=os.environ.get("CVAT_PASSWORD", "admin"))
    parser.add_argument("--project-id", type=int, required=True)
    parser.add_argument("--output", type=str, default="data/exports/yoga_dataset")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--local-annotations", type=str, default=None,
                        help="跳過 CVAT 匯出，直接使用本地 COCO JSON（離線模式）")
    args = parser.parse_args()

    output_dir = Path(args.output)

    if args.local_annotations:
        print(f"離線模式：讀取 {args.local_annotations}")
        with open(args.local_annotations, encoding="utf-8") as f:
            coco = json.load(f)
    else:
        client = make_client(host=args.host, credentials=(args.user, args.password))
        coco = export_project_annotations(client, args.project_id)

    print(f"\n匯出完成: {len(coco['images'])} 張圖片, {len(coco['annotations'])} 筆標註")

    # 分割 train/val
    train_coco, val_coco = split_dataset(coco, val_ratio=args.val_ratio)

    # 建立輸出目錄
    for split in ["train", "val"]:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
    (output_dir / "annotations").mkdir(parents=True, exist_ok=True)

    # 儲存標註
    for split, data in [("train", train_coco), ("val", val_coco)]:
        ann_path = output_dir / "annotations" / f"{split}.json"
        with open(ann_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"已儲存: {ann_path} ({len(data['images'])} 張)")

    # 統計
    stats = compute_stats(train_coco, val_coco)
    stats_path = output_dir / "stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n=== 資料集統計 ===")
    for split in ["train", "val"]:
        s = stats[split]
        print(f"{split}: {s['images']} 張圖片, {s['annotations']} 筆標註")
        for cls, cnt in sorted(s["classes"].items()):
            print(f"  {cls}: {cnt}")

    print(f"\n輸出目錄: {output_dir}")


if __name__ == "__main__":
    main()
