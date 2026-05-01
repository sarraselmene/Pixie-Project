"""
graph_nodes/yolo_pose_node.py
=============================
LangGraph Node: yolo_pose_botsort

PURPOSE:
    Runs YOLO-Pose with BoTSORT tracking on each video frame.
    Produces raw body keypoints CSV and body crop JPGs.

SOURCE:
    recog_extract_raw_docker.py L439–L486 (YOLO-Pose + BoTSORT loop)

STATE CONSUMED:
    video_paths      : List[str]   — validated video file paths
    context_labels   : List[str]   — context label per video
    work_dir         : str         — output directory
    body_crops_dir   : str         — directory to save body crop JPGs

STATE PRODUCED:
    raw_body_csv     : str         — path to raw_body_multi.csv
                                     Columns: frame_id, track_id, context,
                                     landmark_idx, x, y, visibility,
                                     bbox_x1, bbox_y1, bbox_x2, bbox_y2
    errors           : List[str]
"""

import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


# ── CSV column schema ─────────────────────────────────────────────
BODY_COLS = [
    "frame_id", "track_id", "context",
    "landmark_idx", "x", "y", "visibility",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
]


def run_yolo_pose_botsort(state: dict) -> dict:
    """YOLO-Pose + BoTSORT tracking → raw_body_csv + body crop JPGs."""

    video_paths = state.get("video_paths", [])
    context_labels = state.get("context_labels", [])
    work_dir = state.get("work_dir", ".")
    body_crops_dir = state.get("body_crops_dir", os.path.join(work_dir, "body_crops"))

    print(f"\n{'='*60}")
    print(f"  [Node: yolo_pose_botsort]")
    print(f"  Videos: {len(video_paths)}")
    print(f"  Body crops → {body_crops_dir}")
    print(f"{'='*60}\n")

    # Lazy imports — heavy ML packages
    import torch
    from ultralytics import YOLO
    from config import GlobalConfig

    device = "cuda" if torch.cuda.is_available() else "cpu"
    TARGET_FPS = GlobalConfig.FPS
    INFERENCE_SIZE = 480
    EXPAND_RATIO = 0.20

    # ── Load YOLO-Pose model ──────────────────────────────────────
    pose_weights = "yolo11n-pose.pt"
    for candidate in ["yolo11n-pose.pt", "yolov8n-pose.pt"]:
        if os.path.isfile(candidate):
            pose_weights = candidate
            break
        if os.path.isfile(os.path.join(work_dir, candidate)):
            pose_weights = os.path.join(work_dir, candidate)
            break

    print(f"  Loading YOLO-Pose: {pose_weights} on {device}")
    pose_model = YOLO(pose_weights).to(device)

    # ── Prepare output CSV ────────────────────────────────────────
    raw_body_csv = os.path.join(work_dir, "raw_body_multi.csv")
    os.makedirs(body_crops_dir, exist_ok=True)

    fh = open(raw_body_csv, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=BODY_COLS, extrasaction="ignore")
    writer.writeheader()

    global_frame_id = 0
    total_detections = 0
    t0 = time.time()

    try:
        for vid_idx, video_path in enumerate(video_paths):
            context = context_labels[vid_idx] if vid_idx < len(context_labels) else Path(video_path).stem

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"  [WARN] Cannot open: {video_path}")
                continue

            video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_stride = max(1, int(round(video_fps / TARGET_FPS)))

            print(f"  [{context}] {frame_w}x{frame_h} @ {video_fps:.1f}fps, stride={frame_stride}")

            local_frame = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if local_frame % frame_stride != 0:
                    local_frame += 1
                    continue

                # ── YOLO-Pose + BoTSORT ───────────────────────────
                results = pose_model.track(
                    source=frame, tracker="botsort.yaml", persist=True,
                    conf=0.25, iou=0.5, classes=[0],
                    imgsz=INFERENCE_SIZE, verbose=False,
                )

                boxes = results[0].boxes
                kps_data = results[0].keypoints

                if boxes is None or len(boxes) == 0 or boxes.id is None:
                    local_frame += 1
                    global_frame_id += 1
                    continue

                xyxy = boxes.xyxy.cpu().numpy().astype(int)
                track_ids = boxes.id.cpu().numpy().astype(int)
                all_kpts = kps_data.data.cpu().numpy() if (kps_data and kps_data.data is not None) else None

                for person_idx, (bbox, tid) in enumerate(zip(xyxy, track_ids)):
                    x1, y1, x2, y2 = bbox
                    tid = int(tid)

                    # ── Save body crop JPG ────────────────────────
                    pad_w = int((x2 - x1) * EXPAND_RATIO / 2)
                    pad_h = int((y2 - y1) * EXPAND_RATIO / 2)
                    cx1 = max(0, x1 - pad_w)
                    cy1 = max(0, y1 - pad_h)
                    cx2 = min(frame_w, x2 + pad_w)
                    cy2 = min(frame_h, y2 + pad_h)
                    body_crop = frame[cy1:cy2, cx1:cx2]

                    if body_crop.size > 0:
                        crop_name = f"frame_{global_frame_id:06d}_track_{tid}.jpg"
                        cv2.imwrite(os.path.join(body_crops_dir, crop_name), body_crop)

                    # ── Write keypoints to CSV ────────────────────
                    if all_kpts is not None and person_idx < len(all_kpts):
                        kpts = all_kpts[person_idx]
                        for lm_idx in range(kpts.shape[0]):
                            writer.writerow({
                                "frame_id": global_frame_id,
                                "track_id": tid,
                                "context": context,
                                "landmark_idx": lm_idx,
                                "x": f"{kpts[lm_idx, 0]:.4f}",
                                "y": f"{kpts[lm_idx, 1]:.4f}",
                                "visibility": f"{kpts[lm_idx, 2]:.4f}",
                                "bbox_x1": x1, "bbox_y1": y1,
                                "bbox_x2": x2, "bbox_y2": y2,
                            })
                            total_detections += 1

                local_frame += 1
                global_frame_id += 1

                if global_frame_id % 100 == 0:
                    print(f"    Frame {global_frame_id}...", end="\r")

            cap.release()
            print(f"  [{context}] Done — global frame at {global_frame_id}")

    finally:
        fh.close()

    elapsed = time.time() - t0
    print(f"\n[Node: yolo_pose_botsort] ✅ Done")
    print(f"  {total_detections} keypoint rows → {raw_body_csv}")
    print(f"  Body crops → {body_crops_dir}")
    print(f"  Time: {elapsed:.1f}s\n")

    return {
        "raw_body_csv": raw_body_csv,
        "body_crops_dir": body_crops_dir,
        "errors": [],
    }
