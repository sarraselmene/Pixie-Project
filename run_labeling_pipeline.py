"""
run_labeling_pipeline.py
========================
Runs the full downstream labeling pipeline for each per-video CSV output
produced by recog_extract_raw.py.

For each video context (e.g. "looking_to_board"), it runs:
  1. label_head_pose.py
  2. label_gaze.py
  3. label_action_units.py  
  4. body_gestures_labeling_ubonly.py

Usage:
  python run_labeling_pipeline.py
  python run_labeling_pipeline.py --contexts looking_to_board lecture
"""

import os
import subprocess
import sys
import glob
import argparse


def discover_contexts():
    """Find all per-video raw CSVs and extract context names."""
    contexts = set()
    for f in glob.glob("raw_head_pose_multi_*.csv"):
        # raw_head_pose_multi_looking_to_board.csv -> looking_to_board
        ctx = f.replace("raw_head_pose_multi_", "").replace(".csv", "")
        contexts.add(ctx)
    return sorted(contexts)


def run_cmd(cmd, label):
    print(f"\n{'─'*50}")
    print(f"  {label}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'─'*50}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"  [WARN] {label} exited with code {result.returncode}")
    return result.returncode


def process_context(ctx):
    """Run full labeling pipeline for a single video context."""
    print(f"\n{'='*60}")
    print(f"  LABELING PIPELINE: {ctx}")
    print(f"{'='*60}")

    raw_head  = f"raw_head_pose_multi_{ctx}.csv"
    raw_au    = f"raw_action_units_multi_{ctx}.csv"
    raw_gaze  = f"raw_gaze_multi_{ctx}.csv"
    raw_body  = f"raw_body_multi_{ctx}.csv"

    lab_head  = f"labeled_head_pose_multi_{ctx}.csv"
    lab_gaze  = f"labeled_gaze_multi_{ctx}.csv"
    lab_au    = f"labeled_action_units_multi_{ctx}.csv"
    events    = f"collective_events_{ctx}.csv"
    body_raw  = f"behaviour_raw_frames_ubonly_{ctx}.csv"
    body_sum  = f"behaviour_summary_ubonly_{ctx}.csv"

    # 1. Head Pose
    if os.path.exists(raw_head):
        run_cmd([sys.executable, "label_head_pose.py",
                 "--input", raw_head, "--output", lab_head],
                f"Head Pose ({ctx})")
    else:
        print(f"[SKIP] {raw_head} not found")

    # 2. Gaze (depends on labeled head pose)
    if os.path.exists(raw_gaze):
        run_cmd([sys.executable, "label_gaze.py",
                 "--input", raw_gaze,
                 "--head-pose", lab_head,
                 "--output", lab_gaze],
                f"Gaze ({ctx})")
    else:
        print(f"[SKIP] {raw_gaze} not found")

    # 3. Action Units (depends on labeled head pose)
    if os.path.exists(raw_au):
        run_cmd([sys.executable, "label_action_units.py",
                 "--input", raw_au,
                 "--head-pose", lab_head,
                 "--output", lab_au,
                 "--events-output", events],
                f"Action Units ({ctx})")
    else:
        print(f"[SKIP] {raw_au} not found")

    # 4. Body Gestures (depends on labeled head pose)
    if os.path.exists(raw_body):
        run_cmd([sys.executable, "body_gestures_labeling_ubonly.py",
                 "--body", raw_body,
                 "--head-pose", lab_head,
                 "--raw-out", body_raw,
                 "--sum-out", body_sum],
                f"Body Gestures ({ctx})")
    else:
        print(f"[SKIP] {raw_body} not found")


def main():
    parser = argparse.ArgumentParser(description="Run full labeling pipeline per video context")
    parser.add_argument("--contexts", nargs="*", default=None,
                        help="Specific contexts to process. If omitted, auto-discovers all.")
    args = parser.parse_args()

    if args.contexts:
        contexts = args.contexts
    else:
        contexts = discover_contexts()

    if not contexts:
        print("[ERROR] No per-video raw CSVs found. Run recog_extract_raw.py first.")
        return

    print(f"[INFO] Found {len(contexts)} video context(s): {contexts}")

    for ctx in contexts:
        process_context(ctx)

    print(f"\n{'='*60}")
    print(f"  ALL LABELING COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
