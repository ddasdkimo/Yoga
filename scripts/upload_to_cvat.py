"""
CVAT 上傳腳本
建立 Project（含 33 點骨架標籤）、建立 Tasks、上傳圖片與預標註。

用法：
    python scripts/upload_to_cvat.py \
        --host http://localhost:8080 \
        --user yoga_admin --password yoga1234 \
        --images data/raw/DATASET \
        --annotations data/processed/coco_annotations.json \
        --batch-size 200

環境變數也可使用：
    CVAT_HOST, CVAT_USER, CVAT_PASSWORD
"""

import argparse
import json
import os
import time
from pathlib import Path

import requests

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

POSE_CLASSES = ["downdog", "goddess", "plank", "tree", "warrior2"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def create_session(host: str, user: str, password: str) -> requests.Session:
    session = requests.Session()
    r = session.post(f"{host}/api/auth/login", json={"username": user, "password": password})
    r.raise_for_status()
    token = r.json()["key"]
    session.headers.update({"Authorization": f"Token {token}"})
    return session


def create_project(session: requests.Session, host: str, name: str) -> tuple[int, dict]:
    """建立帶骨架標籤的 Project，回傳 (project_id, sublabel_ids)。"""
    project_data = {
        "name": name,
        "labels": [{
            "name": "yoga_pose",
            "type": "skeleton",
            "sublabels": [{"name": kp, "type": "points"} for kp in BLAZEPOSE_KEYPOINTS],
            "attributes": [{
                "name": "pose_class",
                "mutable": False,
                "input_type": "select",
                "values": POSE_CLASSES,
                "default_value": POSE_CLASSES[0],
            }],
        }],
    }

    print("建立 Project（含骨架標籤）...")
    r = session.post(f"{host}/api/projects", json=project_data, timeout=300)
    r.raise_for_status()
    project_id = r.json()["id"]
    print(f"[Project] id={project_id}")

    # 取得 label/sublabel IDs
    r = session.get(f"{host}/api/labels", params={"project_id": project_id})
    r.raise_for_status()
    skeleton_label_id = None
    sublabel_ids = {}
    for label in r.json()["results"]:
        if label["name"] == "yoga_pose":
            skeleton_label_id = label["id"]
            for sl in label.get("sublabels", []):
                sublabel_ids[sl["name"]] = sl["id"]
            break

    return project_id, skeleton_label_id, sublabel_ids


def upload_task_images(
    session: requests.Session,
    host: str,
    project_id: int,
    task_name: str,
    image_paths: list[str],
) -> int:
    """建立 Task 並上傳圖片，回傳 task_id。"""
    r = session.post(f"{host}/api/tasks", json={"name": task_name, "project_id": project_id})
    r.raise_for_status()
    task_id = r.json()["id"]

    # 以唯一名稱上傳圖片
    files = []
    for idx, img_path in enumerate(image_paths):
        parts = Path(img_path).parts
        unique_name = f"{parts[-3]}_{parts[-2]}_{parts[-1]}"
        files.append(
            (f"client_files[{idx}]", (unique_name, open(img_path, "rb"), "image/jpeg"))
        )

    r = session.post(
        f"{host}/api/tasks/{task_id}/data",
        files=files,
        data={"image_quality": "70"},
    )
    for _, (_, fobj, _) in files:
        fobj.close()
    r.raise_for_status()

    # 等待處理完成
    for _ in range(120):
        time.sleep(2)
        r = session.get(f"{host}/api/tasks/{task_id}/data/meta")
        if r.status_code == 200 and len(r.json().get("frames", [])) > 0:
            break

    return task_id


def upload_annotations(
    session: requests.Session,
    host: str,
    task_id: int,
    frames: list[dict],
    fname_map: dict,
    imgid_to_anns: dict,
    skeleton_label_id: int,
    sublabel_ids: dict,
) -> int:
    """用原生 JSON API 上傳骨架標註到 task，回傳標註數量。"""
    shapes = []
    for frame_idx, frame in enumerate(frames):
        fname = frame["name"]
        orig = fname_map.get(fname)
        if not orig:
            continue
        for ann in imgid_to_anns.get(orig["id"], []):
            kps = ann["keypoints"]
            elements = []
            for kp_idx, kp_name in enumerate(BLAZEPOSE_KEYPOINTS):
                x = kps[kp_idx * 3]
                y = kps[kp_idx * 3 + 1]
                v = kps[kp_idx * 3 + 2]
                sl_id = sublabel_ids.get(kp_name)
                if not sl_id:
                    continue
                elements.append({
                    "type": "points",
                    "frame": frame_idx,
                    "label_id": sl_id,
                    "points": [x, y],
                    "occluded": v == 1,
                    "outside": v == 0,
                })
            shapes.append({
                "type": "skeleton",
                "frame": frame_idx,
                "label_id": skeleton_label_id,
                "points": [],
                "occluded": False,
                "elements": elements,
            })

    r = session.put(
        f"{host}/api/tasks/{task_id}/annotations",
        json={"shapes": shapes, "tags": [], "tracks": []},
    )
    r.raise_for_status()
    return len(shapes)


def main():
    parser = argparse.ArgumentParser(description="上傳瑜伽資料集到 CVAT")
    parser.add_argument("--host", type=str,
                        default=os.environ.get("CVAT_HOST", "http://localhost:8080"))
    parser.add_argument("--user", type=str,
                        default=os.environ.get("CVAT_USER", "yoga_admin"))
    parser.add_argument("--password", type=str,
                        default=os.environ.get("CVAT_PASSWORD", "yoga1234"))
    parser.add_argument("--images", type=str, default="data/raw/DATASET")
    parser.add_argument("--annotations", type=str,
                        default="data/processed/coco_annotations.json")
    parser.add_argument("--project-name", type=str, default="Yoga Pose Dataset")
    parser.add_argument("--batch-size", type=int, default=200)
    args = parser.parse_args()

    images_dir = Path(args.images)

    # 載入 COCO 標註
    with open(args.annotations, encoding="utf-8") as f:
        coco = json.load(f)

    fname_map = {}
    for img in coco["images"]:
        parts = Path(img["file_name"]).parts
        unique_name = f"{parts[0]}_{parts[1]}_{parts[2]}"
        fname_map[unique_name] = img

    imgid_to_anns = {}
    for ann in coco["annotations"]:
        imgid_to_anns.setdefault(ann["image_id"], []).append(ann)

    # 收集圖片
    all_imgs = sorted(
        str(p) for p in images_dir.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    print(f"共 {len(all_imgs)} 張圖片, 分批大小: {args.batch_size}")

    # 連接 CVAT
    session = create_session(args.host, args.user, args.password)
    print(f"已連接: {args.host}")

    # 建立 Project
    project_id, skeleton_label_id, sublabel_ids = create_project(
        session, args.host, args.project_name
    )

    # 分批上傳
    batches = [all_imgs[i:i + args.batch_size]
               for i in range(0, len(all_imgs), args.batch_size)]

    total_ann = 0
    for i, batch in enumerate(batches, 1):
        task_name = f"yoga_batch_{i:03d}"
        print(f"\n[{i}/{len(batches)}] {task_name}: {len(batch)} 張圖片")

        # 上傳圖片
        task_id = upload_task_images(session, args.host, project_id, task_name, batch)
        print(f"  圖片上傳完成 (task {task_id})")

        # 取得 frames
        r = session.get(f"{args.host}/api/tasks/{task_id}/data/meta")
        frames = r.json().get("frames", [])

        # 上傳標註
        n = upload_annotations(
            session, args.host, task_id, frames,
            fname_map, imgid_to_anns, skeleton_label_id, sublabel_ids,
        )
        total_ann += n
        print(f"  標註完成: {n} 個骨架")

        time.sleep(2)

    print(f"\n全部完成! Project ID: {project_id}")
    print(f"共 {len(batches)} 個 Tasks, {total_ann} 個標註")
    print(f"CVAT UI: {args.host}/projects/{project_id}")


if __name__ == "__main__":
    main()
