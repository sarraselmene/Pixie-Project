"""
graph_nodes/video_input_node.py
===============================
LangGraph Node: video_input

PURPOSE:
    Validates inputs, resolves paths, and prepares the work directory.

STATE CONSUMED:
    video_paths      : List[str]   — ordered list of video files
    context_labels   : List[str]   — context label per video (e.g. "lecture", "exam")
    work_dir         : str         — output directory (optional, defaults to video parent)
    enrollment_dir   : str         — path to enrollment photos (optional)

STATE PRODUCED:
    video_paths      : List[str]   — validated absolute paths
    context_labels   : List[str]   — validated context labels (padded if needed)
    work_dir         : str         — resolved absolute path (created if missing)
    db_path          : str         — students.db path (from enrollment_dir or config)
    face_crops_dir   : str         — path for face crop JPGs
    body_crops_dir   : str         — path for body crop JPGs (same as face_crops_dir parent)
    errors           : List[str]   — any validation errors
"""

import os
from pathlib import Path

from config import IdentityConfig


def run_video_input(state: dict) -> dict:
    """Validate inputs and prepare the working directory."""

    video_paths = state.get("video_paths", [])
    context_labels = state.get("context_labels", [])
    work_dir = state.get("work_dir", "")
    enrollment_dir = state.get("enrollment_dir", IdentityConfig.ENROLLMENT_DIR)

    print(f"\n{'='*60}")
    print(f"  [Node: video_input] Validating inputs")
    print(f"{'='*60}")

    errors = []

    # ── Validate video paths ──────────────────────────────────────
    if not video_paths:
        errors.append("[video_input] No video paths provided.")
        return {"errors": errors}

    validated_paths = []
    for vp in video_paths:
        abs_path = os.path.abspath(vp)
        if os.path.isfile(abs_path):
            validated_paths.append(abs_path)
            print(f"  ✓ Video: {abs_path}")
        else:
            errors.append(f"[video_input] Video not found: {abs_path}")
            print(f"  ✗ Video not found: {abs_path}")

    if not validated_paths:
        errors.append("[video_input] No valid video files found.")
        return {"errors": errors}

    # ── Resolve context labels ────────────────────────────────────
    # If fewer labels than videos, use filename as context
    if len(context_labels) < len(validated_paths):
        for i in range(len(context_labels), len(validated_paths)):
            ctx = Path(validated_paths[i]).stem
            context_labels.append(ctx)
            print(f"  [auto-context] Video {i}: '{ctx}'")

    # ── Resolve work directory ────────────────────────────────────
    if not work_dir:
        work_dir = str(Path(validated_paths[0]).parent)
    work_dir = os.path.abspath(work_dir)
    os.makedirs(work_dir, exist_ok=True)
    print(f"  Work dir: {work_dir}")

    # ── Resolve enrollment / DB path ──────────────────────────────
    db_path = os.path.join(work_dir, IdentityConfig.DB_PATH)
    if not os.path.isfile(db_path):
        # Try the enrollment dir default
        db_path = IdentityConfig.DB_PATH
        if not os.path.isfile(db_path):
            print(f"  ⚠ students.db not found — identity resolution will use fallbacks")

    # ── Prepare crop directories ──────────────────────────────────
    face_crops_dir = os.path.join(work_dir, "face_crops")
    body_crops_dir = os.path.join(work_dir, "body_crops")
    os.makedirs(face_crops_dir, exist_ok=True)
    os.makedirs(body_crops_dir, exist_ok=True)

    print(f"  Face crops: {face_crops_dir}")
    print(f"  Body crops: {body_crops_dir}")
    print(f"  DB path: {db_path}")
    print(f"  Videos: {len(validated_paths)}, Contexts: {context_labels}")
    print(f"[Node: video_input] ✅ Done\n")

    return {
        "video_paths": validated_paths,
        "context_labels": context_labels,
        "work_dir": work_dir,
        "db_path": db_path,
        "face_crops_dir": face_crops_dir,
        "body_crops_dir": body_crops_dir,
        "errors": errors if errors else [],
    }
