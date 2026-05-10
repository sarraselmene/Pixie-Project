"""
graph_nodes/sixdrepnet_node.py
==============================
LangGraph Node: sixdrepnet

PURPOSE:
    Runs 6DRepNet head pose estimation on face crops.
    Produces raw_head_pose_multi.csv.

SOURCE:
    recog_extract_raw_docker.py L514–L515 (sixd_model.predict)

STATE CONSUMED:
    face_crops_dir     : str   — directory of face crop JPGs
    work_dir           : str   — output directory

STATE PRODUCED:
    raw_head_pose_csv  : str   — path to raw_head_pose_multi.csv
                                  Columns: frame_id, track_id, pitch, yaw, roll
    errors             : List[str]
"""

import csv
import os
import re
import time

import cv2
import numpy as np

FILENAME_PATTERN = re.compile(r"frame_(\d+)_track_(\d+)")


def run_sixdrepnet(state: dict) -> dict:
    """Run 6DRepNet head pose estimation on face crops."""

    face_crops_dir = state.get("face_crops_dir", "")
    work_dir = state.get("work_dir", ".")

    print(f"\n{'='*60}")
    print(f"  [Node: sixdrepnet]")
    print(f"  Input:  {face_crops_dir}")
    print(f"{'='*60}\n")

    if not os.path.isdir(face_crops_dir):
        msg = f"[sixdrepnet] face_crops_dir not found: {face_crops_dir}"
        return {"errors": [msg]}

    # Lazy import
    from sixdrepnet import SixDRepNet
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_id = 0 if device == "cuda" else -1

    print(f"  Loading 6DRepNet on {device}")
    model = SixDRepNet(gpu_id=gpu_id)

    # ── Discover face crops ───────────────────────────────────────
    crops = sorted([
        f for f in os.listdir(face_crops_dir)
        if f.endswith((".jpg", ".png")) and FILENAME_PATTERN.search(f)
    ])
    print(f"  Found {len(crops)} face crops")

    # ── Process and write CSV ─────────────────────────────────────
    raw_head_pose_csv = os.path.join(work_dir, "raw_head_pose_multi.csv")
    fh = open(raw_head_pose_csv, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=[
        "frame_id", "track_id", "pitch", "yaw", "roll"
    ])
    writer.writeheader()

    t0 = time.time()
    written = 0

    for i, fname in enumerate(crops):
        match = FILENAME_PATTERN.search(fname)
        if not match:
            continue
        frame_id = int(match.group(1))
        track_id = int(match.group(2))

        face_bgr = cv2.imread(os.path.join(face_crops_dir, fname))
        if face_bgr is None or face_bgr.size == 0:
            continue

        try:
            pitch, yaw, roll = model.predict(face_bgr)
            p_val = float(np.ravel(pitch)[0])
            y_val = float(np.ravel(yaw)[0])
            r_val = float(np.ravel(roll)[0])

            writer.writerow({
                "frame_id": frame_id,
                "track_id": track_id,
                "pitch": f"{p_val:.4f}",
                "yaw": f"{y_val:.4f}",
                "roll": f"{r_val:.4f}",
            })
            written += 1
        except Exception:
            pass

        if (i + 1) % 500 == 0:
            print(f"    Processed {i+1}/{len(crops)}...", end="\r")

    fh.close()
    elapsed = time.time() - t0

    print(f"\n[Node: sixdrepnet] ✅ Done")
    print(f"  {written} rows → {raw_head_pose_csv}")
    print(f"  Time: {elapsed:.1f}s\n")

    return {
        "raw_head_pose_csv": raw_head_pose_csv,
        "errors": [],
    }
