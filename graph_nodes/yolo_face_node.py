"""
graph_nodes/yolo_face_node.py
=============================
LangGraph Node: yolo_face

PURPOSE:
    Runs YOLO-Face on body crops to detect and extract face regions.
    Saves face crop JPGs to face_crops_dir.

SOURCE:
    recog_extract_raw_docker.py L488–L517 (YOLO-Face on body crop)

STATE CONSUMED:
    body_crops_dir   : str   — directory of body crop JPGs (from yolo_pose_botsort)
    face_crops_dir   : str   — directory to save face crop JPGs
    work_dir         : str   — output directory

STATE PRODUCED:
    face_crops_dir   : str   — directory containing face crop JPGs
                               Naming: frame_000123_track_1.jpg
    errors           : List[str]
"""

import os
import re
import time

import cv2
import numpy as np

FILENAME_PATTERN = re.compile(r"frame_(\d+)_track_(\d+)")


def run_yolo_face(state: dict) -> dict:
    """Detect faces in body crops and save face crop JPGs."""

    body_crops_dir = state.get("body_crops_dir", "")
    face_crops_dir = state.get("face_crops_dir", "")
    work_dir = state.get("work_dir", ".")

    if not face_crops_dir:
        face_crops_dir = os.path.join(work_dir, "face_crops")

    print(f"\n{'='*60}")
    print(f"  [Node: yolo_face]")
    print(f"  Input:  {body_crops_dir}")
    print(f"  Output: {face_crops_dir}")
    print(f"{'='*60}\n")

    if not os.path.isdir(body_crops_dir):
        msg = f"[yolo_face] body_crops_dir not found: {body_crops_dir}"
        print(msg)
        return {"face_crops_dir": face_crops_dir, "errors": [msg]}

    # Lazy imports
    from ultralytics import YOLO
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Load YOLO-Face ────────────────────────────────────────────
    face_weights = "yolov11m-face.pt"
    for candidate in ["yolov11m-face.pt", "yolov8n-face.pt"]:
        if os.path.isfile(candidate):
            face_weights = candidate
            break
        wdir_path = os.path.join(work_dir, candidate)
        if os.path.isfile(wdir_path):
            face_weights = wdir_path
            break

    print(f"  Loading YOLO-Face: {face_weights} on {device}")
    face_model = YOLO(face_weights).to(device)

    os.makedirs(face_crops_dir, exist_ok=True)

    # ── Process each body crop ────────────────────────────────────
    body_crops = sorted([
        f for f in os.listdir(body_crops_dir)
        if f.endswith((".jpg", ".png")) and FILENAME_PATTERN.search(f)
    ])

    print(f"  Found {len(body_crops)} body crops to process")
    t0 = time.time()
    saved = 0
    skipped = 0

    for i, crop_name in enumerate(body_crops):
        crop_path = os.path.join(body_crops_dir, crop_name)
        crop_bgr = cv2.imread(crop_path)
        if crop_bgr is None or crop_bgr.size == 0:
            skipped += 1
            continue

        # Run YOLO-Face on the body crop
        face_results = face_model(crop_bgr, verbose=False)
        face_boxes = face_results[0].boxes if len(face_results) > 0 else None

        if face_boxes is None or len(face_boxes) == 0:
            skipped += 1
            continue

        # Pick the highest-confidence face
        confidences = face_boxes.conf.cpu().numpy()
        max_idx = np.argmax(confidences)
        if confidences[max_idx] < 0.5:
            skipped += 1
            continue

        fx1, fy1, fx2, fy2 = face_boxes.xyxy.cpu().numpy()[max_idx].astype(int)
        fw, fh = fx2 - fx1, fy2 - fy1

        # Expand face bbox by 25%
        h, w = crop_bgr.shape[:2]
        ex1 = max(0, int(fx1 - fw * 0.25))
        ey1 = max(0, int(fy1 - fh * 0.25))
        ex2 = min(w, int(fx2 + fw * 0.25))
        ey2 = min(h, int(fy2 + fh * 0.25))

        face_crop = crop_bgr[ey1:ey2, ex1:ex2]
        if face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
            skipped += 1
            continue

        # Save with same naming convention
        face_path = os.path.join(face_crops_dir, crop_name)
        cv2.imwrite(face_path, face_crop)
        saved += 1

        if (i + 1) % 500 == 0:
            print(f"    Processed {i+1}/{len(body_crops)}...", end="\r")

    elapsed = time.time() - t0
    print(f"\n[Node: yolo_face] ✅ Done")
    print(f"  {saved} face crops saved, {skipped} skipped")
    print(f"  Time: {elapsed:.1f}s\n")

    return {
        "face_crops_dir": face_crops_dir,
        "errors": [],
    }
