"""
merge_datasets.py
=================
Merges the two synthetic data sources into a single CSV:
  - first_scenarios/all_raw_clean_labels.csv  (students A, B, C — 108,000 rows)
  - all_raw_clean_labels.csv                  (students V1–V4  — 144,000 rows)

Output: all_7_students.csv  (252,000 rows, 7 students × 4 contexts)

Usage:
  python merge_datasets.py
"""

import pandas as pd
import sys

CSV_A = "first_scenarios/all_raw_clean_labels.csv"
CSV_B = "all_raw_clean_labels.csv"
OUTPUT = "all_7_students.csv"


def main():
    print("=" * 60)
    print("  MERGE DATASETS — 7 Students")
    print("=" * 60)

    # Load both
    print(f"\nLoading {CSV_A} ...")
    df_a = pd.read_csv(CSV_A)
    print(f"  {len(df_a):,} rows — students: {sorted(df_a['persistent_id'].unique())}")

    print(f"Loading {CSV_B} ...")
    df_b = pd.read_csv(CSV_B)
    print(f"  {len(df_b):,} rows — students: {sorted(df_b['persistent_id'].unique())}")

    # Verify identical schemas
    if sorted(df_a.columns) != sorted(df_b.columns):
        print("[ERROR] Column schemas do not match!")
        print(f"  A: {sorted(df_a.columns)}")
        print(f"  B: {sorted(df_b.columns)}")
        sys.exit(1)
    print("\n✓ Column schemas match")

    # Verify no student overlap
    overlap = set(df_a["persistent_id"].unique()) & set(df_b["persistent_id"].unique())
    if overlap:
        print(f"[ERROR] Student ID overlap: {overlap}")
        sys.exit(1)
    print("✓ No student ID overlap")

    # Merge
    df = pd.concat([df_a, df_b], ignore_index=True)

    # Validate
    assert len(df) == len(df_a) + len(df_b), "Row count mismatch after merge"
    assert df.isnull().sum().sum() == 0, "NaN values found after merge"

    students = sorted(df["persistent_id"].unique())
    contexts = sorted(df["context"].unique())
    print(f"\n✓ Merged: {len(df):,} rows")
    print(f"  Students ({len(students)}): {students}")
    print(f"  Contexts ({len(contexts)}): {contexts}")

    # Per-student counts
    print("\n  Rows per student:")
    for s in students:
        n = len(df[df["persistent_id"] == s])
        print(f"    {s}: {n:,}")

    df.to_csv(OUTPUT, index=False)
    print(f"\n→ Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
