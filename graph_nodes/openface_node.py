"""
graph_nodes/openface_node.py
============================
LangGraph Node: openface

PURPOSE:
    Runs OpenFace (FaceLandmarkImg) on face crops to extract
    Action Units (AU) and Gaze vectors.

SOURCE:
    run_openface_batch.py (batch runner)
    recog_extract_raw_docker.py L160–L240 (Docker OpenFace worker)

STATE CONSUMED:
    face_crops_dir   : str   — directory of face crop JPGs
    work_dir         : str   — output directory

STATE PRODUCED:
    raw_au_csv       : str   — path to raw_action_units_multi.csv
                                Columns: frame_id, track_id, confidence, success,
                                AU01_r..AU45_r, AU01_c..AU45_c
    raw_gaze_csv     : str   — path to raw_gaze_multi.csv
                                Columns: frame_id, track_id, confidence, success,
                                gaze_0_x..gaze_1_z, gaze_angle_x, gaze_angle_y
    errors           : List[str]
"""

import csv
import os
import re
import shutil
import subprocess
import time

FILENAME_PATTERN = re.compile(r"frame_(\d+)_track_(\d+)")

AU_INTENSITY_COLS = [
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r",
    "AU09_r", "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r",
    "AU20_r", "AU23_r", "AU25_r", "AU26_r", "AU45_r",
]
AU_BINARY_COLS = [
    "AU01_c", "AU02_c", "AU04_c", "AU05_c", "AU06_c", "AU07_c",
    "AU09_c", "AU10_c", "AU12_c", "AU14_c", "AU15_c", "AU17_c",
    "AU20_c", "AU23_c", "AU25_c", "AU26_c", "AU28_c", "AU45_c",
]
GAZE_COLS = [
    "gaze_0_x", "gaze_0_y", "gaze_0_z",
    "gaze_1_x", "gaze_1_y", "gaze_1_z",
    "gaze_angle_x", "gaze_angle_y",
]

# Try local OpenFace first, fall back to Docker
OPENFACE_LOCAL = r"C:\Users\mouss\Documents\OpenFace_2.2.0_win_x86\FaceLandmarkImg.exe"
OPENFACE_DOCKER_IMAGE = "algebr/openface:latest"


def _run_openface_local(face_crops_dir: str, output_dir: str) -> bool:
    """Try to run OpenFace locally (Windows .exe)."""
    if not os.path.isfile(OPENFACE_LOCAL):
        return False

    cmd = [
        OPENFACE_LOCAL,
        "-fdir", os.path.abspath(face_crops_dir),
        "-out_dir", os.path.abspath(output_dir),
        "-aus", "-gaze", "-multi_view", "1",
    ]
    openface_dir = os.path.dirname(OPENFACE_LOCAL)
    print(f"  Running OpenFace (local): {os.path.basename(OPENFACE_LOCAL)}")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=openface_dir)
    return result.returncode == 0 or os.listdir(output_dir)


def _run_openface_docker(face_crops_dir: str, output_dir: str) -> bool:
    """Try to run OpenFace via Docker."""
    try:
        subprocess.run(["docker", "info"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False

    abs_in = os.path.abspath(face_crops_dir)
    abs_out = os.path.abspath(output_dir)

    cmd = [
        "docker", "run", "--rm",
        "--entrypoint", "/home/openface-build/build/bin/FaceLandmarkImg",
        "-w", "/home/openface-build",
        "-v", f"{abs_in}:/in",
        "-v", f"{abs_out}:/out",
        OPENFACE_DOCKER_IMAGE,
        "-fdir", "/in", "-out_dir", "/out", "-aus", "-gaze", "-multi_view", "1",
    ]
    print(f"  Running OpenFace (Docker): {OPENFACE_DOCKER_IMAGE}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    return result.returncode == 0 or os.listdir(output_dir)


def _parse_openface_outputs(output_dir: str, au_csv: str, gaze_csv: str) -> int:
    """Parse OpenFace output CSVs and produce merged AU + Gaze CSVs."""
    au_rows = []
    gaze_rows = []

    for root, dirs, files in os.walk(output_dir):
        for csv_file in files:
            if not csv_file.endswith(".csv"):
                continue
            csv_path = os.path.join(root, csv_file)
            basename = os.path.splitext(csv_file)[0]
            match = FILENAME_PATTERN.search(basename)
            if not match:
                continue

            frame_id = int(match.group(1))
            track_id = int(match.group(2))

            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cleaned = {k.strip(): v.strip() for k, v in row.items()}
                    confidence = float(cleaned.get("confidence", 0))
                    success = int(cleaned.get("success", 1))

                    common = {
                        "frame_id": frame_id,
                        "track_id": track_id,
                        "confidence": f"{confidence:.4f}",
                        "success": success,
                    }

                    out_au = dict(common)
                    out_gaze = dict(common)

                    if success:
                        for col in AU_INTENSITY_COLS + AU_BINARY_COLS:
                            out_au[col] = cleaned.get(col, "")
                        for col in GAZE_COLS:
                            out_gaze[col] = cleaned.get(col, "")
                    else:
                        for col in AU_INTENSITY_COLS + AU_BINARY_COLS:
                            out_au[col] = ""
                        for col in GAZE_COLS:
                            out_gaze[col] = ""

                    au_rows.append(out_au)
                    gaze_rows.append(out_gaze)

    au_rows.sort(key=lambda r: (r["frame_id"], r["track_id"]))
    gaze_rows.sort(key=lambda r: (r["frame_id"], r["track_id"]))

    au_fields = ["frame_id", "track_id", "confidence", "success"] + AU_INTENSITY_COLS + AU_BINARY_COLS
    gaze_fields = ["frame_id", "track_id", "confidence", "success"] + GAZE_COLS

    with open(au_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=au_fields)
        writer.writeheader()
        writer.writerows(au_rows)

    with open(gaze_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=gaze_fields)
        writer.writeheader()
        writer.writerows(gaze_rows)

    return len(au_rows)


def run_openface(state: dict) -> dict:
    """Run OpenFace on face crops → raw AU + Gaze CSVs."""

    face_crops_dir = state.get("face_crops_dir", "")
    work_dir = state.get("work_dir", ".")

    print(f"\n{'='*60}")
    print(f"  [Node: openface]")
    print(f"  Input: {face_crops_dir}")
    print(f"{'='*60}\n")

    if not os.path.isdir(face_crops_dir):
        msg = f"[openface] face_crops_dir not found: {face_crops_dir}"
        return {"errors": [msg]}

    of_output_dir = os.path.join(work_dir, "openface_output")
    if os.path.isdir(of_output_dir):
        shutil.rmtree(of_output_dir, ignore_errors=True)
    os.makedirs(of_output_dir, exist_ok=True)

    raw_au_csv = os.path.join(work_dir, "raw_action_units_multi.csv")
    raw_gaze_csv = os.path.join(work_dir, "raw_gaze_multi.csv")

    t0 = time.time()

    # Try local first, then Docker
    success = _run_openface_local(face_crops_dir, of_output_dir)
    if not success:
        success = _run_openface_docker(face_crops_dir, of_output_dir)

    if not success:
        msg = "[openface] Neither local nor Docker OpenFace is available."
        print(f"  ⚠ {msg}")
        return {"raw_au_csv": raw_au_csv, "raw_gaze_csv": raw_gaze_csv, "errors": [msg]}

    # Parse outputs
    n_rows = _parse_openface_outputs(of_output_dir, raw_au_csv, raw_gaze_csv)

    elapsed = time.time() - t0
    print(f"\n[Node: openface] ✅ Done")
    print(f"  {n_rows} rows → {raw_au_csv}, {raw_gaze_csv}")
    print(f"  Time: {elapsed:.1f}s\n")

    return {
        "raw_au_csv": raw_au_csv,
        "raw_gaze_csv": raw_gaze_csv,
        "errors": [],
    }
