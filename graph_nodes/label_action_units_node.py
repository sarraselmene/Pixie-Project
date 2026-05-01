"""
graph_nodes/label_action_units_node.py
======================================
LangGraph Node: label_action_units
"""
import os, subprocess, sys
from pathlib import Path

_project_root = str(Path(__file__).parent.parent)

def run_label_au(state: dict) -> dict:
    cleaned = state.get("cleaned_au_csv", "")
    head_csv = state.get("labeled_head_csv", "")
    work_dir = state.get("work_dir", ".")
    print(f"\n  [Node: label_action_units] Input: {cleaned}")
    if not cleaned or not os.path.isfile(cleaned): return {"errors": [f"[label_au] Input not found: {cleaned}"]}
    output = os.path.join(work_dir, "labeled_action_units_multi.csv")
    events = os.path.join(work_dir, "collective_events.csv")
    cmd = [sys.executable, os.path.join(_project_root, "label_action_units.py"), "--input", cleaned, "--output", output, "--events-output", events]
    if head_csv and os.path.isfile(head_csv): cmd += ["--head-pose", head_csv]
    rc = subprocess.run(cmd, capture_output=False, cwd=_project_root).returncode
    if rc != 0 or not os.path.isfile(output): return {"labeled_au_csv": output, "errors": [f"[label_au] Failed (exit={rc})"]}
    print(f"  [Node: label_action_units] ✅ → {output}")
    return {"labeled_au_csv": output, "labeled_events_csv": events if os.path.isfile(events) else None, "errors": []}
