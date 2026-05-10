"""
graph_nodes/preprocess_au_node.py
=================================
LangGraph Node: preprocess_au

PURPOSE: Preprocess raw AU CSV → cleaned AU CSV.
"""
import os
import sys
from pathlib import Path

_project_root = str(Path(__file__).parent.parent)
if _project_root not in sys.path: sys.path.insert(0, _project_root)

def run_preprocess_au(state: dict) -> dict:
    from preprocess_raw import preprocess_action_units
    raw = state.get("raw_au_csv", "")
    work_dir = state.get("work_dir", ".")
    print(f"\n  [Node: preprocess_au] Input: {raw}")
    if not raw or not os.path.isfile(raw): return {"errors": [f"[preprocess_au] CSV not found: {raw}"]}
    cleaned = os.path.join(work_dir, "cleaned_" + os.path.basename(raw))
    try: preprocess_action_units(raw, cleaned)
    except Exception as exc: return {"cleaned_au_csv": raw, "errors": [f"[preprocess_au] Error: {exc}"]}
    print(f"  [Node: preprocess_au] ✅ → {cleaned}")
    return {"cleaned_au_csv": cleaned, "errors": []}
