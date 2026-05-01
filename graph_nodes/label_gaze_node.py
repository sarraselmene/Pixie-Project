"""
graph_nodes/label_gaze_node.py
==============================
LangGraph Node: label_gaze
"""
import os, subprocess, sys
from pathlib import Path

_project_root = str(Path(__file__).parent.parent)

def run_label_gaze(state: dict) -> dict:
    cleaned = state.get("cleaned_gaze_csv", "")
    head_csv = state.get("labeled_head_csv", "")
    work_dir = state.get("work_dir", ".")
    print(f"\n  [Node: label_gaze] Input: {cleaned}")
    if not cleaned or not os.path.isfile(cleaned): return {"errors": [f"[label_gaze] Input not found: {cleaned}"]}
    output = os.path.join(work_dir, "labeled_gaze_multi.csv")
    cmd = [sys.executable, os.path.join(_project_root, "label_gaze.py"), "--input", cleaned, "--output", output]
    if head_csv and os.path.isfile(head_csv): cmd += ["--head-pose", head_csv]
    rc = subprocess.run(cmd, capture_output=False, cwd=_project_root).returncode
    if rc != 0 or not os.path.isfile(output): return {"labeled_gaze_csv": output, "errors": [f"[label_gaze] Failed (exit={rc})"]}
    print(f"  [Node: label_gaze] ✅ → {output}")
    return {"labeled_gaze_csv": output, "errors": []}
