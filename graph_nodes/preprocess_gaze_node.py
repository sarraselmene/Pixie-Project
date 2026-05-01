"""
graph_nodes/preprocess_gaze_node.py
===================================
LangGraph Node: preprocess_gaze

PURPOSE: Preprocess raw gaze CSV → cleaned gaze CSV.
"""
import os
import sys
from pathlib import Path

_project_root = str(Path(__file__).parent.parent)
if _project_root not in sys.path: sys.path.insert(0, _project_root)

def run_preprocess_gaze(state: dict) -> dict:
    from preprocess_raw import preprocess_gaze
    raw = state.get("raw_gaze_csv", "")
    work_dir = state.get("work_dir", ".")
    print(f"\n  [Node: preprocess_gaze] Input: {raw}")
    if not raw or not os.path.isfile(raw): return {"errors": [f"[preprocess_gaze] CSV not found: {raw}"]}
    cleaned = os.path.join(work_dir, "cleaned_" + os.path.basename(raw))
    try: preprocess_gaze(raw, cleaned)
    except Exception as exc: return {"cleaned_gaze_csv": raw, "errors": [f"[preprocess_gaze] Error: {exc}"]}
    print(f"  [Node: preprocess_gaze] ✅ → {cleaned}")
    return {"cleaned_gaze_csv": cleaned, "errors": []}
