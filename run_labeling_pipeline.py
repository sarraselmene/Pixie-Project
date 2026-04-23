"""
run_labeling_pipeline.py
========================
Runs the full downstream pipeline on the unified continuous CSV outputs
produced by recog_extract_raw_docker.py.

Pipeline order:
  0. preprocess_raw.py       — Signal smoothing, gating, interpolation
  1. label_head_pose.py      — Head pose classification
  2. label_gaze.py           — Gaze direction classification
  3. label_action_units.py   — Facial expression labeling
  4. body_gestures_labeling_ubonly.py — Body gesture labeling

Usage:
  python run_labeling_pipeline.py
  python run_labeling_pipeline.py --skip-preprocess
"""

import os
import subprocess
import sys
import argparse

def run_cmd(cmd, label):
    print(f"\n{'─'*50}")
    print(f"  {label}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'─'*50}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"  [WARN] {label} exited with code {result.returncode}")
    return result.returncode

def main():
    parser = argparse.ArgumentParser(description="Run full labeling pipeline")
    parser.add_argument("--skip-preprocess", action="store_true",
                        help="Skip the preprocessing step (use raw CSVs directly)")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  LABELING PIPELINE: GLOBAL CONTINUOUS TIMELINE")
    print(f"{'='*60}")

    # ── Step 0: Preprocess raw data ──
    if not args.skip_preprocess:
        run_cmd([sys.executable, "preprocess_raw.py"], "Preprocessing Raw Data")
        # Use cleaned files as input
        raw_head  = "cleaned_raw_head_pose_multi.csv"
        raw_au    = "cleaned_raw_action_units_multi.csv"
        raw_gaze  = "cleaned_raw_gaze_multi.csv"
        raw_body  = "cleaned_raw_body_multi.csv"
    else:
        print("[INFO] Skipping preprocessing, using raw CSVs directly.")
        raw_head  = "raw_head_pose_multi.csv"
        raw_au    = "raw_action_units_multi.csv"
        raw_gaze  = "raw_gaze_multi.csv"
        raw_body  = "raw_body_multi.csv"

    lab_head  = "labeled_head_pose_multi.csv"
    lab_gaze  = "labeled_gaze_multi.csv"
    lab_au    = "labeled_action_units_multi.csv"
    events    = "collective_events.csv"
    body_raw  = "behaviour_raw_frames_hybrid.csv"
    body_sum  = "behaviour_summary_hybrid.csv"

    # 1. Head Pose
    if os.path.exists(raw_head):
        run_cmd([sys.executable, "label_head_pose.py",
                 "--input", raw_head, "--output", lab_head],
                "Head Pose (Global)")
    else:
        print(f"[SKIP] {raw_head} not found")

    # 2. Gaze (depends on labeled head pose)
    if os.path.exists(raw_gaze):
        run_cmd([sys.executable, "label_gaze.py",
                 "--input", raw_gaze,
                 "--head-pose", lab_head,
                 "--output", lab_gaze],
                "Gaze (Global)")
    else:
        print(f"[SKIP] {raw_gaze} not found")

    # 3. Action Units (depends on labeled head pose)
    if os.path.exists(raw_au):
        run_cmd([sys.executable, "label_action_units.py",
                 "--input", raw_au,
                 "--head-pose", lab_head,
                 "--output", lab_au,
                 "--events-output", events],
                "Action Units (Global)")
    else:
        print(f"[SKIP] {raw_au} not found")

    # 4. Body Gestures (depends on labeled head pose)
    if os.path.exists(raw_body):
        run_cmd([sys.executable, "body_gestures_labeling_hybrid.py",
                 "--body", raw_body,
                 "--head-pose", lab_head,
                 "--raw-out", body_raw,
                 "--sum-out", body_sum],
                "Body Gestures (Hybrid)")
    else:
        print(f"[SKIP] {raw_body} not found")

    print(f"\n{'='*60}")
    print(f"  ALL LABELING COMPLETE")
    print(f"  Output files:")
    print(f"    {lab_head}")
    print(f"    {lab_gaze}")
    print(f"    {lab_au}")
    print(f"    {body_raw} / {body_sum}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
