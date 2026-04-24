"""
generate_ground_truth.py
========================
Generates scenario-derived ground truth labels for ALL 8 behavioral scores
for all 7 students x 4 contexts.

Output: ground_truth_annotations.csv
  Columns: frame_id, persistent_id, context,
           attention_gt, ontask_gt, offtask_gt, social_gt,
           physical_gt, impulsivity_gt, transition_gt, fatigue_gt

Usage:
  python generate_ground_truth.py
"""

import numpy as np
import pandas as pd
from gt_profiles import PROFILES, SCORES

FPS = 15
CONTEXT_DURATION_SEC = 600
FRAMES_PER_CONTEXT = FPS * CONTEXT_DURATION_SEC  # 9000

OUTPUT = "ground_truth_annotations.csv"


def smooth_curve(arr, kernel=31):
    """Smooth transitions between segments with moving average."""
    if len(arr) < kernel:
        return arr
    out = np.convolve(arr, np.ones(kernel) / kernel, mode='same')
    out[:kernel // 2] = arr[:kernel // 2]
    out[-kernel // 2:] = arr[-kernel // 2:]
    return np.clip(out, 0.0, 1.0)


def segments_to_frames(segments, n=FRAMES_PER_CONTEXT):
    """Convert (start_sec, end_sec, value) segments to frame-level array."""
    arr = np.zeros(n)
    for start_s, end_s, val in segments:
        s = int(start_s * FPS)
        e = min(int(end_s * FPS), n)
        arr[s:e] = val
    return smooth_curve(arr)


def main():
    print("=" * 65)
    print("  GENERATE GROUND TRUTH — 8 Scores x 15 Students x 4 Contexts")
    print("=" * 65)

    students = [
        "student_A", "student_B", "student_C",
        "student_V1", "student_V2", "student_V3", "student_V4",
        "student_V5", "student_V6", "student_V7", "student_V8",
        "student_V9", "student_V10", "student_V11", "student_V12",
    ]
    contexts = ["lecture", "writing from board", "group work", "teacher left"]

    all_rows = []
    missing = []

    for student in students:
        for context in contexts:
            key = (student, context)
            if key not in PROFILES:
                missing.append(key)
                continue

            profile = PROFILES[key]
            curves = {}
            for score_name in SCORES:
                segments = profile[score_name]
                curves[score_name] = segments_to_frames(segments)

            for frame_id in range(FRAMES_PER_CONTEXT):
                row = {
                    "frame_id": frame_id,
                    "persistent_id": student,
                    "context": context,
                }
                for score_name in SCORES:
                    row[score_name] = round(float(curves[score_name][frame_id]), 4)
                all_rows.append(row)

            # Print summary
            means = {s: np.mean(curves[s]) for s in SCORES}
            short = {s.replace("_gt", ""): f"{means[s]:.2f}" for s in SCORES}
            print(f"  {student:>12s} | {context:>20s} | {short}")

    if missing:
        print(f"\n  [WARNING] Missing profiles: {missing}")

    df = pd.DataFrame(all_rows)

    # Validate
    assert len(df) == len(students) * len(contexts) * FRAMES_PER_CONTEXT, \
        f"Expected {len(students)*len(contexts)*FRAMES_PER_CONTEXT} rows, got {len(df)}"
    for s in SCORES:
        assert df[s].between(0, 1).all(), f"{s} has values outside [0,1]!"
        assert not df[s].isna().any(), f"{s} has NaN values!"

    df.to_csv(OUTPUT, index=False)
    print(f"\n  Total: {len(df):,} rows x {len(SCORES)} scores")
    print(f"  -> Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
