"""
graph_nodes/sync_ids_node.py
============================
LangGraph Node: sync_persistent_ids

PURPOSE:
    Injects persistent_id from the id_assignments table into all 4 raw CSVs.
    After this node, every row in every CSV has a valid persistent_id column.

SOURCE:
    preprocess_raw.py → sync_persistent_ids()

STATE CONSUMED:
    id_map_csv         : str   — id_assignments.csv from identity_resolver
    raw_body_csv       : str   — raw body CSV
    raw_head_pose_csv  : str   — raw head pose CSV
    raw_au_csv         : str   — raw AU CSV
    raw_gaze_csv       : str   — raw gaze CSV
    work_dir           : str

STATE PRODUCED:
    raw_body_csv       : str   — updated in-place with persistent_id column
    raw_head_pose_csv  : str   — updated in-place with persistent_id column
    raw_au_csv         : str   — updated in-place with persistent_id column
    raw_gaze_csv       : str   — updated in-place with persistent_id column
    errors             : List[str]
"""

import os
import pandas as pd


def run_sync_ids(state: dict) -> dict:
    """Inject persistent_id from id_assignments into all raw CSVs."""

    id_map_csv = state.get("id_map_csv", "")
    raw_body_csv = state.get("raw_body_csv", "")
    raw_head_pose_csv = state.get("raw_head_pose_csv", "")
    raw_au_csv = state.get("raw_au_csv", "")
    raw_gaze_csv = state.get("raw_gaze_csv", "")
    work_dir = state.get("work_dir", ".")

    print(f"\n{'='*60}")
    print(f"  [Node: sync_persistent_ids]")
    print(f"  ID map: {id_map_csv}")
    print(f"{'='*60}\n")

    errors = []

    # ── Load identity map ─────────────────────────────────────────
    if not os.path.isfile(id_map_csv):
        msg = f"[sync_ids] id_map_csv not found: {id_map_csv}"
        print(f"  ⚠ {msg}")
        errors.append(msg)
        # Continue anyway — CSVs will just have "unknown" persistent_id
        id_map = {}
    else:
        id_df = pd.read_csv(id_map_csv)
        id_df["frame_id"] = id_df["frame_id"].astype(int)
        id_df["track_id"] = id_df["track_id"].astype(int)
        id_map = id_df.set_index(["frame_id", "track_id"]).to_dict("index")
        print(f"  Loaded {len(id_map)} identity assignments")

    # ── Patch each CSV ────────────────────────────────────────────
    csv_files = {
        "body":      raw_body_csv,
        "head_pose": raw_head_pose_csv,
        "au":        raw_au_csv,
        "gaze":      raw_gaze_csv,
    }

    for label, csv_path in csv_files.items():
        if not csv_path or not os.path.isfile(csv_path):
            print(f"  [SKIP] {label}: file not found")
            continue

        df = pd.read_csv(csv_path)
        if df.empty or "frame_id" not in df.columns or "track_id" not in df.columns:
            print(f"  [SKIP] {label}: empty or missing key columns")
            continue

        df["frame_id"] = df["frame_id"].astype(int)
        df["track_id"] = df["track_id"].astype(int)

        # Add persistent_id, id_confidence, id_method columns
        def lookup_id(row):
            key = (int(row["frame_id"]), int(row["track_id"]))
            entry = id_map.get(key, {})
            return pd.Series({
                "persistent_id": entry.get("persistent_id", "unknown"),
                "id_confidence": entry.get("id_confidence", 0.0),
                "id_method": entry.get("id_method", "none"),
            })

        if id_map:
            id_cols = df.apply(lookup_id, axis=1)
            df["persistent_id"] = id_cols["persistent_id"]
            df["id_confidence"] = id_cols["id_confidence"]
            df["id_method"] = id_cols["id_method"]
        else:
            df["persistent_id"] = "unknown"
            df["id_confidence"] = 0.0
            df["id_method"] = "none"

        df.to_csv(csv_path, index=False)

        known = (df["persistent_id"] != "unknown").sum()
        print(f"  ✓ {label}: {len(df)} rows, {known} with known identity")

    print(f"\n[Node: sync_persistent_ids] ✅ Done\n")

    return {
        "raw_body_csv": raw_body_csv,
        "raw_head_pose_csv": raw_head_pose_csv,
        "raw_au_csv": raw_au_csv,
        "raw_gaze_csv": raw_gaze_csv,
        "errors": errors,
    }
