"""
graph_nodes/merge_node.py — Merge all labeled CSVs into full_analysis.csv
"""
import os
import pandas as pd
from pathlib import Path

def _load(path, label, required=True):
    if not path or not os.path.isfile(path):
        if required: raise FileNotFoundError(f"Required: {label} → {path}")
        return None
    df = pd.read_csv(path, low_memory=False)
    print(f"  [merge] {len(df):>7,} rows ← {Path(path).name}")
    return df

def run_merge(state: dict) -> dict:
    work_dir = state.get("work_dir", ".")
    output = os.path.join(work_dir, "full_analysis.csv")
    join_key = ["frame_id", "track_id", "persistent_id"]
    print(f"\n{'='*60}\n  [Node: merge_datasets]\n{'='*60}\n")
    try:
        head = _load(state.get("labeled_head_csv",""), "head_pose")
        gaze = _load(state.get("labeled_gaze_csv",""), "gaze")
        au = _load(state.get("labeled_au_csv",""), "action_units")
        body = _load(state.get("labeled_body_raw_csv",""), "body_raw")
        merged = head.copy() if head is not None else pd.DataFrame()
        for right_df, name in [(gaze,"gaze"),(au,"au"),(body,"body")]:
            if right_df is None or merged.empty: continue
            for c in join_key:
                if c in right_df.columns: right_df[c] = pd.to_numeric(right_df[c], errors="coerce").fillna(0).astype(int)
            shared = (set(merged.columns) & set(right_df.columns)) - set(join_key)
            if shared: right_df = right_df.rename(columns={c: f"{c}_{name}" for c in shared})
            merged = pd.merge(merged, right_df, on=join_key, how="outer")
        merged = merged.sort_values(join_key).reset_index(drop=True)
        merged.select_dtypes("number").pipe(lambda d: merged.__setitem__(d.columns, d.fillna(0)))
        merged.to_csv(output, index=False)
        print(f"  Written: {output} ({len(merged):,} rows × {merged.shape[1]} cols)")
    except Exception as exc:
        return {"errors": [f"[merge] {exc}"]}
    print(f"[Node: merge_datasets] ✅ Done\n")
    return {"merged_csv": output, "errors": []}