"""
merge_datasets.py — Merges all student data into one CSV.
Sources:
  first_scenarios/all_raw_clean_labels.csv     (A, B, C)
  synthetic_test_data/all_raw_clean_labels_v_students.csv  (V1-V4)
  all_raw_clean_labels_v5_v12.csv              (V5-V12)

Output: all_students.csv
"""
import pandas as pd
import os

FILES = [
    ("first_scenarios/all_raw_clean_labels.csv", ["student_A","student_B","student_C"]),
    ("all_raw_clean_labels.csv", ["student_V1","student_V2","student_V3","student_V4"]),
    ("all_raw_clean_labels_v5_v12.csv", ["student_V5","student_V6","student_V7","student_V8",
                                          "student_V9","student_V10","student_V11","student_V12"]),
]

def main():
    print("=" * 60)
    print("  MERGE ALL STUDENT DATA (15 Students)")
    print("=" * 60)

    parts = []
    for path, expected_ids in FILES:
        if not os.path.exists(path):
            print(f"  [ERROR] Missing: {path}")
            print(f"          Run the appropriate generator first.")
            return
        df = pd.read_csv(path)
        # Renumber frame_id per student+context
        for sid in df["persistent_id"].unique():
            for ctx in df["context"].unique():
                mask = (df["persistent_id"]==sid) & (df["context"]==ctx)
                df.loc[mask, "frame_id"] = range(mask.sum())
        print(f"  Loaded {path}: {len(df):,} rows ({df['persistent_id'].nunique()} students)")
        parts.append(df)

    merged = pd.concat(parts, ignore_index=True)

    # Verify
    students = sorted(merged["persistent_id"].unique())
    print(f"\n  Total: {len(merged):,} rows")
    print(f"  Students ({len(students)}): {students}")
    per = merged.groupby("persistent_id").size()
    for s in students:
        print(f"    {s}: {per[s]:,} frames")

    merged.to_csv("all_students.csv", index=False)
    print(f"\n  -> Saved: all_students.csv")

if __name__ == "__main__":
    main()
