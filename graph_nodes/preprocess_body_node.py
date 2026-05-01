"""
graph_nodes/preprocess_body_node.py
===================================
LangGraph Node: preprocess_body

PURPOSE: Preprocess raw body CSV → cleaned body CSV.
"""
import os
import sys
from pathlib import Path

_project_root = str(Path(__file__).parent.parent)
if _project_root not in sys.path: sys.path.insert(0, _project_root)

def run_preprocess_body(state: dict) -> dict:
    from preprocess_raw import preprocess_body
    raw = state.get("raw_body_csv", "")
    work_dir = state.get("work_dir", ".")
    print(f"\n  [Node: preprocess_body] Input: {raw}")
    if not raw or not os.path.isfile(raw): return {"errors": [f"[preprocess_body] CSV not found: {raw}"]}
    cleaned = os.path.join(work_dir, "cleaned_" + os.path.basename(raw))
    try: preprocess_body(raw, cleaned)
    except Exception as exc: return {"cleaned_body_csv": raw, "errors": [f"[preprocess_body] Error: {exc}"]}
    print(f"  [Node: preprocess_body] ✅ → {cleaned}")
    return {"cleaned_body_csv": cleaned, "errors": []}
