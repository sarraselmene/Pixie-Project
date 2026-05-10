"""
graph_nodes/identity_resolver_node.py
=====================================
LangGraph Node: identity_resolver

PURPOSE:
    Processes face crops in chronological (frame) order to resolve
    persistent identities using the full 5-layer IdentityResolver:
      1. InsightFace cosine match against enrolled embeddings
      2. Spatial continuity fallback (bbox velocity)
      3. Temporal voting (IdentityVoter)
      4. Speed cache for resolved tracks
      5. Track resurrection (HoldingBuffer)

    Produces an id_assignments table mapping (frame_id, track_id) → persistent_id.

SOURCE:
    identity_resolver.py (the full IdentityResolver class)
    recog_extract_raw_docker.py L527–L538 (resolve_person call)

STATE CONSUMED:
    face_crops_dir   : str   — directory of face crop JPGs
    raw_body_csv     : str   — raw body CSV (for bbox/velocity data)
    db_path          : str   — students.db path
    work_dir         : str   — output directory

STATE PRODUCED:
    id_map_csv       : str   — CSV with columns: frame_id, track_id,
                               persistent_id, id_confidence, id_method
    errors           : List[str]
"""

import csv
import os
import re
import time

import cv2
import numpy as np
import pandas as pd

FILENAME_PATTERN = re.compile(r"frame_(\d+)_track_(\d+)")


def run_identity_resolver(state: dict) -> dict:
    """Resolve persistent identities from face crops in chronological order."""

    face_crops_dir = state.get("face_crops_dir", "")
    raw_body_csv = state.get("raw_body_csv", "")
    db_path = state.get("db_path", "students.db")
    work_dir = state.get("work_dir", ".")

    print(f"\n{'='*60}")
    print(f"  [Node: identity_resolver]")
    print(f"  Face crops: {face_crops_dir}")
    print(f"  Body CSV:   {raw_body_csv}")
    print(f"  DB:         {db_path}")
    print(f"{'='*60}\n")

    errors = []

    if not os.path.isdir(face_crops_dir):
        msg = f"[identity_resolver] face_crops_dir not found: {face_crops_dir}"
        print(msg)
        return {"errors": [msg]}

    # ── Load IdentityResolver ─────────────────────────────────────
    from identity_resolver import IdentityResolver

    id_resolver = IdentityResolver()

    # ── Build frame timeline from body CSV ────────────────────────
    # We need bbox data per (frame_id, track_id) for spatial continuity
    body_df = pd.read_csv(raw_body_csv) if os.path.isfile(raw_body_csv) else pd.DataFrame()

    # Build bbox lookup: (frame_id, track_id) → bbox
    bbox_lookup = {}
    if not body_df.empty and "bbox_x1" in body_df.columns:
        # Get unique (frame_id, track_id) rows (take first landmark only)
        bbox_df = body_df[body_df["landmark_idx"] == 0].copy() if "landmark_idx" in body_df.columns else body_df.drop_duplicates(["frame_id", "track_id"])
        for _, row in bbox_df.iterrows():
            key = (int(row["frame_id"]), int(row["track_id"]))
            bbox_lookup[key] = np.array([
                float(row["bbox_x1"]), float(row["bbox_y1"]),
                float(row["bbox_x2"]), float(row["bbox_y2"])
            ], dtype=int)

    # ── Discover face crops sorted by frame_id ────────────────────
    face_crops = []
    for fname in os.listdir(face_crops_dir):
        match = FILENAME_PATTERN.search(fname)
        if match and fname.endswith((".jpg", ".png")):
            frame_id = int(match.group(1))
            track_id = int(match.group(2))
            face_crops.append((frame_id, track_id, fname))

    face_crops.sort(key=lambda x: (x[0], x[1]))  # chronological order
    print(f"  Found {len(face_crops)} face crops to process")

    # ── Process frame by frame ────────────────────────────────────
    id_map_csv = os.path.join(work_dir, "id_assignments.csv")
    fh = open(id_map_csv, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=[
        "frame_id", "track_id", "persistent_id", "id_confidence", "id_method"
    ])
    writer.writeheader()

    t0 = time.time()
    prev_centers = {}
    resolved_count = 0

    # Group crops by frame_id for update_frame()
    from collections import defaultdict
    frames_data = defaultdict(dict)
    for frame_id, track_id, fname in face_crops:
        bbox = bbox_lookup.get((frame_id, track_id), np.array([0, 0, 100, 100]))
        frames_data[frame_id][track_id] = {
            "bbox": bbox,
            "velocity_xy": (0.0, 0.0),
            "fname": fname,
        }

    # Compute velocities
    for frame_id in sorted(frames_data.keys()):
        for tid, data in frames_data[frame_id].items():
            bbox = data["bbox"]
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            if tid in prev_centers:
                pcx, pcy = prev_centers[tid]
                data["velocity_xy"] = (cx - pcx, cy - pcy)
            prev_centers[tid] = (cx, cy)

    # Process each frame
    for frame_id in sorted(frames_data.keys()):
        track_data = {
            tid: {"bbox": d["bbox"], "velocity_xy": d["velocity_xy"]}
            for tid, d in frames_data[frame_id].items()
        }

        # Update frame-level state (resurrection hook)
        resurrected_map = id_resolver.update_frame(frame_id, track_data)

        for tid, data in frames_data[frame_id].items():
            # Apply resurrection mapping
            mapped_tid = resurrected_map.get(tid, tid)

            # Load face crop
            face_path = os.path.join(face_crops_dir, data["fname"])
            face_bgr = cv2.imread(face_path)

            # Get frame diagonal for spatial continuity threshold
            bbox = data["bbox"]
            frame_diagonal = 1920.0  # reasonable default

            # Resolve identity
            pers_id, conf, method = id_resolver.resolve_person(
                mapped_tid, frame_id, face_bgr, bbox, frame_diagonal
            )

            writer.writerow({
                "frame_id": frame_id,
                "track_id": tid,
                "persistent_id": pers_id,
                "id_confidence": f"{conf:.4f}",
                "id_method": method,
            })
            resolved_count += 1

        if frame_id % 200 == 0:
            print(f"    Frame {frame_id}...", end="\r")

    fh.close()

    elapsed = time.time() - t0
    print(f"\n[Node: identity_resolver] ✅ Done")
    print(f"  {resolved_count} identities resolved → {id_map_csv}")
    print(f"  Time: {elapsed:.1f}s\n")

    return {
        "id_map_csv": id_map_csv,
        "errors": errors,
    }
