"""
graph_nodes/preprocess_head_node.py
===================================
LangGraph Node: preprocess_head

PURPOSE: Preprocess raw head pose CSV → cleaned head pose CSV.
"""
import os
import sys
from pathlib import Path

_project_root = str(Path(__file__).parent.parent)
if _project_root not in sys.path: sys.path.insert(0, _project_root)

def run_preprocess_head(state: dict) -> dict:
    from preprocess_raw import preprocess_head_pose
    raw = state.get("raw_head_pose_csv", "")
    work_dir = state.get("work_dir", ".")
    print(f"\n  [Node: preprocess_head] Input: {raw}")
    if not raw or not os.path.isfile(raw): return {"errors": [f"[preprocess_head] CSV not found: {raw}"]}
    cleaned = os.path.join(work_dir, "cleaned_" + os.path.basename(raw))
    try: preprocess_head_pose(raw, cleaned)
    except Exception as exc: return {"cleaned_head_csv": raw, "errors": [f"[preprocess_head] Error: {exc}"]}
    print(f"  [Node: preprocess_head] ✅ → {cleaned}")
    return {"cleaned_head_csv": cleaned, "errors": []}
