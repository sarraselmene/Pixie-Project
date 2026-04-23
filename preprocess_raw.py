"""
preprocess_raw.py
=================
Signal-level preprocessor that sits between extraction and labeling.

Takes the noisy raw CSVs from recog_extract_raw_docker.py and produces
cleaned versions with:
  1. Confidence gating   — drop low-quality detections
  2. Savitzky-Golay      — smooth continuous signals without destroying peaks
  3. Median filter       — kill single-frame AU spikes
  4. Gap interpolation   — fill short missing gaps (≤ N frames) with spline
  5. Outlier clamping    — catch impossible jumps in head pose / keypoints

Usage:
  python preprocess_raw.py
  python preprocess_raw.py --body raw_body_multi.csv --head raw_head_pose_multi.csv \
                           --au raw_action_units_multi.csv --gaze raw_gaze_multi.csv
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from config import GlobalConfig


# ─────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────

# Savitzky-Golay parameters
SAVGOL_WINDOW = 7        # Must be odd. Frames in the smoothing window.
SAVGOL_POLY   = 2        # Polynomial order (2 = quadratic fit)

# Confidence gating
HEAD_POSE_CONF_MIN   = 0.30    # id_confidence below this → NaN the angles
BODY_KPT_VIS_MIN     = 0.25    # keypoint visibility below this → NaN
AU_OPENFACE_CONF_MIN = 0.70    # OpenFace confidence below this → NaN the AUs

# Outlier clamping — max frame-to-frame jump before clamping
HEAD_POSE_MAX_JUMP_DEG   = 40.0    # degrees per frame
KEYPOINT_MAX_JUMP_PX     = 120.0   # pixels per frame (at 1080p)

# Gap interpolation
INTERP_LIMIT   = GlobalConfig.INTERPOLATE_LIMIT   # max consecutive NaN frames to fill
INTERP_METHOD  = "linear"                          # "linear" or "slinear" or "quadratic"

# Median filter kernel (for AUs)
MEDIAN_KERNEL  = GlobalConfig.MEDIAN_WINDOW


# ─────────────────────────────────────────────────
# GENERIC HELPERS
# ─────────────────────────────────────────────────

def _savgol_safe(series: pd.Series, window: int = SAVGOL_WINDOW, poly: int = SAVGOL_POLY) -> pd.Series:
    """Apply Savitzky-Golay filter, skipping NaN and short series."""
    valid = series.dropna()
    if len(valid) < window:
        return series.copy()
    smoothed = series.copy()
    mask = series.notna()
    vals = series[mask].values
    if len(vals) >= window:
        smoothed_vals = savgol_filter(vals, window, poly)
        smoothed.loc[mask] = smoothed_vals
    return smoothed


def _clamp_jumps(series: pd.Series, max_jump: float) -> pd.Series:
    """Replace values that jump more than max_jump from previous valid value."""
    result = series.copy()
    prev = np.nan
    for i in range(len(result)):
        val = result.iloc[i]
        if pd.isna(val):
            continue
        if not np.isnan(prev) and abs(val - prev) > max_jump:
            result.iloc[i] = np.nan   # mark as outlier → will be interpolated
        else:
            prev = val
    return result


def _interpolate(series: pd.Series, limit: int = INTERP_LIMIT, method: str = INTERP_METHOD) -> pd.Series:
    """Interpolate small gaps."""
    return series.interpolate(method=method, limit=limit, limit_direction="both")

def sync_persistent_ids(csv_files: list) -> None:
    """
    Synchronize persistent_id across multiple CSVs so that if one file knows 
    the persistent_id for a (frame_id, track_id), the other files inherit it.
    """
    print("\n[SYNC] Synchronizing persistent_ids across files...")
    dfs = {}
    mapping_data = []

    for f in csv_files:
        if os.path.exists(f):
            try:
                df = pd.read_csv(f)
                if not df.empty and "frame_id" in df.columns and "track_id" in df.columns and "persistent_id" in df.columns:
                    dfs[f] = df
                    valid_df = df[(df["persistent_id"].notna()) & (df["persistent_id"] != "unknown") & (df["persistent_id"] != "Unknown")]
                    if not valid_df.empty:
                        mapping_data.append(valid_df[["frame_id", "track_id", "persistent_id"]])
            except Exception as e:
                print(f"[WARN] Could not read {f} for syncing: {e}")

    if not mapping_data:
        print("[SYNC] No valid persistent_ids found to synchronize.")
        return

    master_df = pd.concat(mapping_data).drop_duplicates(["frame_id", "track_id"])
    master_mapping = master_df.set_index(["frame_id", "track_id"])["persistent_id"].to_dict()

    print(f"[SYNC] Found {len(master_mapping)} valid (frame_id, track_id) relationships.")

    updates_made = False
    for f, df in dfs.items():
        is_unknown = (df["persistent_id"] == "unknown") | (df["persistent_id"] == "Unknown") | df["persistent_id"].isna()
        original_unknowns = is_unknown.sum()

        if original_unknowns > 0:
            unknown_indices = df[is_unknown].index
            
            def lookup(row):
                return master_mapping.get((row["frame_id"], row["track_id"]), row["persistent_id"])

            new_values = df.loc[unknown_indices].apply(lookup, axis=1)
            df.loc[unknown_indices, "persistent_id"] = new_values

            new_unknown_count = ((df["persistent_id"] == "unknown") | (df["persistent_id"] == "Unknown") | df["persistent_id"].isna()).sum()
            fixed_count = original_unknowns - new_unknown_count

            if fixed_count > 0:
                df.to_csv(f, index=False)
                print(f"  [SYNC] Updated {f}: Fixed {fixed_count} 'unknown' rows.")
                updates_made = True

    if not updates_made:
        print("[SYNC] All files are already perfectly synchronized.")


# ─────────────────────────────────────────────────
# HEAD POSE PREPROCESSOR
# ─────────────────────────────────────────────────

def preprocess_head_pose(input_csv: str, output_csv: str) -> None:
    """Clean raw_head_pose_multi.csv → cleaned_head_pose_multi.csv"""
    if not os.path.exists(input_csv):
        print(f"[SKIP] {input_csv} not found")
        return

    print(f"\n[HEAD POSE] Loading {input_csv}...")
    df = pd.read_csv(input_csv)
    if df.empty:
        print("[WARN] Empty CSV, skipping.")
        return

    angle_cols = ["pitch", "yaw", "roll"]

    # Ensure numeric
    for col in angle_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Confidence gating
    if "id_confidence" in df.columns:
        df["id_confidence"] = pd.to_numeric(df["id_confidence"], errors="coerce")
        low_conf = df["id_confidence"] < HEAD_POSE_CONF_MIN
        for col in angle_cols:
            if col in df.columns:
                df.loc[low_conf, col] = np.nan
        gated_count = low_conf.sum()
        print(f"  Confidence-gated {gated_count} rows (< {HEAD_POSE_CONF_MIN})")

    # Per-person processing
    processed = []
    for pid, grp in df.groupby("persistent_id"):
        if pid == "unknown":
            processed.append(grp)
            continue

        grp = grp.sort_values("frame_id").copy()

        for col in angle_cols:
            if col not in grp.columns:
                continue
            # 1. Clamp outlier jumps
            grp[col] = _clamp_jumps(grp[col], HEAD_POSE_MAX_JUMP_DEG)
            # 2. Interpolate small gaps
            grp[col] = _interpolate(grp[col])
            # 3. Savitzky-Golay smooth
            grp[col] = _savgol_safe(grp[col])

        processed.append(grp)

    result = pd.concat(processed, ignore_index=True)
    result = result.sort_values(["frame_id", "persistent_id"]).reset_index(drop=True)

    # Round
    for col in angle_cols:
        if col in result.columns:
            result[col] = result[col].round(4)

    result.to_csv(output_csv, index=False)
    total = len(result)
    valid = result["pitch"].notna().sum() if "pitch" in result.columns else 0
    print(f"  Saved {output_csv}: {total} rows, {valid} with valid angles ({100*valid/max(1,total):.1f}%)")


# ─────────────────────────────────────────────────
# BODY KEYPOINT PREPROCESSOR
# ─────────────────────────────────────────────────

def preprocess_body(input_csv: str, output_csv: str) -> None:
    """Clean raw_body_multi.csv → cleaned_body_multi.csv"""
    if not os.path.exists(input_csv):
        print(f"[SKIP] {input_csv} not found")
        return

    print(f"\n[BODY] Loading {input_csv}...")
    df = pd.read_csv(input_csv)
    if df.empty:
        print("[WARN] Empty CSV, skipping.")
        return

    # Ensure numeric
    for col in ["x", "y", "visibility"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Visibility gating
    if "visibility" in df.columns:
        low_vis = df["visibility"] < BODY_KPT_VIS_MIN
        df.loc[low_vis, "x"] = np.nan
        df.loc[low_vis, "y"] = np.nan
        print(f"  Visibility-gated {low_vis.sum()} keypoint rows (< {BODY_KPT_VIS_MIN})")

    # Per-person, per-landmark processing
    processed = []
    groups = df.groupby(["persistent_id", "landmark_idx"])
    total_groups = len(groups)
    done = 0

    for (pid, lm_idx), grp in groups:
        if pid == "unknown":
            processed.append(grp)
            done += 1
            continue

        grp = grp.sort_values("frame_id").copy()

        for col in ["x", "y"]:
            if col not in grp.columns:
                continue
            # 1. Clamp impossible jumps
            grp[col] = _clamp_jumps(grp[col], KEYPOINT_MAX_JUMP_PX)
            # 2. Interpolate small gaps
            grp[col] = _interpolate(grp[col])
            # 3. Savitzky-Golay smooth
            grp[col] = _savgol_safe(grp[col])

        processed.append(grp)
        done += 1
        if done % 200 == 0:
            print(f"  Processed {done}/{total_groups} keypoint series...", end="\r")

    result = pd.concat(processed, ignore_index=True)
    result = result.sort_values(["frame_id", "persistent_id", "landmark_idx"]).reset_index(drop=True)

    for col in ["x", "y"]:
        if col in result.columns:
            result[col] = result[col].round(4)

    result.to_csv(output_csv, index=False)
    total = len(result)
    valid_x = result["x"].notna().sum() if "x" in result.columns else 0
    print(f"  Saved {output_csv}: {total} rows, {valid_x} with valid x ({100*valid_x/max(1,total):.1f}%)")


# ─────────────────────────────────────────────────
# ACTION UNIT PREPROCESSOR
# ─────────────────────────────────────────────────

AU_INTENSITY_COLS = [
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r",
    "AU09_r", "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r",
    "AU20_r", "AU23_r", "AU25_r", "AU26_r", "AU45_r",
]

def preprocess_action_units(input_csv: str, output_csv: str) -> None:
    """Clean raw_action_units_multi.csv → cleaned_action_units_multi.csv"""
    if not os.path.exists(input_csv):
        print(f"[SKIP] {input_csv} not found")
        return

    print(f"\n[ACTION UNITS] Loading {input_csv}...")
    df = pd.read_csv(input_csv)
    if df.empty:
        print("[WARN] Empty CSV, skipping.")
        return

    # Ensure numeric for AU columns
    for col in AU_INTENSITY_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # OpenFace confidence gating
    if "confidence" in df.columns:
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
        low_conf = df["confidence"] < AU_OPENFACE_CONF_MIN
        for col in AU_INTENSITY_COLS:
            if col in df.columns:
                df.loc[low_conf, col] = np.nan
        print(f"  Confidence-gated {low_conf.sum()} rows (< {AU_OPENFACE_CONF_MIN})")

    # Per-person processing
    processed = []
    for pid, grp in df.groupby("persistent_id"):
        if pid == "unknown":
            processed.append(grp)
            continue

        grp = grp.sort_values("frame_id").copy()

        for col in AU_INTENSITY_COLS:
            if col not in grp.columns:
                continue
            # 1. Median filter (kill spikes)
            grp[col] = grp[col].rolling(MEDIAN_KERNEL, center=True, min_periods=1).median()
            # 2. Interpolate gaps
            grp[col] = _interpolate(grp[col])
            # 3. Savitzky-Golay smooth
            grp[col] = _savgol_safe(grp[col])
            # 4. Clamp to [0, 5] (AU intensity range)
            grp[col] = grp[col].clip(0, 5)

        processed.append(grp)

    result = pd.concat(processed, ignore_index=True)
    result = result.sort_values(["frame_id", "persistent_id"]).reset_index(drop=True)

    for col in AU_INTENSITY_COLS:
        if col in result.columns:
            result[col] = result[col].round(4)

    result.to_csv(output_csv, index=False)
    total = len(result)
    valid = result["AU06_r"].notna().sum() if "AU06_r" in result.columns else 0
    print(f"  Saved {output_csv}: {total} rows, {valid} with valid AUs ({100*valid/max(1,total):.1f}%)")


# ─────────────────────────────────────────────────
# GAZE PREPROCESSOR
# ─────────────────────────────────────────────────

GAZE_COLS = ["gaze_angle_x", "gaze_angle_y"]
GAZE_VEC_COLS = [
    "gaze_0_x", "gaze_0_y", "gaze_0_z",
    "gaze_1_x", "gaze_1_y", "gaze_1_z",
]

def preprocess_gaze(input_csv: str, output_csv: str) -> None:
    """Clean raw_gaze_multi.csv → cleaned_gaze_multi.csv"""
    if not os.path.exists(input_csv):
        print(f"[SKIP] {input_csv} not found")
        return

    print(f"\n[GAZE] Loading {input_csv}...")
    df = pd.read_csv(input_csv)
    if df.empty:
        print("[WARN] Empty CSV, skipping.")
        return

    all_gaze_cols = GAZE_COLS + GAZE_VEC_COLS

    for col in all_gaze_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # OpenFace confidence gating
    if "confidence" in df.columns:
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
        low_conf = df["confidence"] < AU_OPENFACE_CONF_MIN
        for col in all_gaze_cols:
            if col in df.columns:
                df.loc[low_conf, col] = np.nan
        print(f"  Confidence-gated {low_conf.sum()} rows (< {AU_OPENFACE_CONF_MIN})")

    # Per-person processing
    processed = []
    for pid, grp in df.groupby("persistent_id"):
        if pid == "unknown":
            processed.append(grp)
            continue

        grp = grp.sort_values("frame_id").copy()

        for col in all_gaze_cols:
            if col not in grp.columns:
                continue
            # 1. Median filter
            grp[col] = grp[col].rolling(MEDIAN_KERNEL, center=True, min_periods=1).median()
            # 2. Interpolate gaps
            grp[col] = _interpolate(grp[col])
            # 3. Savitzky-Golay smooth
            grp[col] = _savgol_safe(grp[col])

        processed.append(grp)

    result = pd.concat(processed, ignore_index=True)
    result = result.sort_values(["frame_id", "persistent_id"]).reset_index(drop=True)

    for col in all_gaze_cols:
        if col in result.columns:
            result[col] = result[col].round(6)

    result.to_csv(output_csv, index=False)
    total = len(result)
    valid = result["gaze_angle_x"].notna().sum() if "gaze_angle_x" in result.columns else 0
    print(f"  Saved {output_csv}: {total} rows, {valid} with valid gaze ({100*valid/max(1,total):.1f}%)")


# ─────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Preprocess raw extraction CSVs")
    parser.add_argument("--body",  default="raw_body_multi.csv",           help="Raw body CSV")
    parser.add_argument("--head",  default="raw_head_pose_multi.csv",      help="Raw head pose CSV")
    parser.add_argument("--au",    default="raw_action_units_multi.csv",   help="Raw action units CSV")
    parser.add_argument("--gaze",  default="raw_gaze_multi.csv",           help="Raw gaze CSV")
    parser.add_argument("--prefix", default="cleaned_",                    help="Output filename prefix")
    args = parser.parse_args()

    start = time.time()
    print("=" * 60)
    print("  RAW DATA PREPROCESSOR")
    print("=" * 60)

    # 1. Sync persistent_ids across all raw CSVs first
    csv_files = [args.head, args.body, args.au, args.gaze]
    sync_persistent_ids(csv_files)


    preprocess_head_pose(args.head,  args.prefix + os.path.basename(args.head))
    preprocess_body(args.body,       args.prefix + os.path.basename(args.body))
    preprocess_action_units(args.au, args.prefix + os.path.basename(args.au))
    preprocess_gaze(args.gaze,       args.prefix + os.path.basename(args.gaze))

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"  PREPROCESSING COMPLETE — {elapsed:.2f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
