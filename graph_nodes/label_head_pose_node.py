"""
graph_nodes/label_head_pose_node.py
===================================
LangGraph Node: label_head_pose
"""
import os, subprocess, sys
from pathlib import Path

_project_root = str(Path(__file__).parent.parent)

def run_label_head_pose(state: dict) -> dict:
    cleaned = state.get("cleaned_head_csv", "")
    work_dir = state.get("work_dir", ".")
    print(f"\n{'='*60}\n  [Node: label_head_pose]\n  Input: {cleaned}\n{'='*60}\n")
    if not cleaned or not os.path.isfile(cleaned): return {"errors": [f"[label_head_pose] Input not found: {cleaned}"]}
    output = os.path.join(work_dir, "labeled_head_pose_multi.csv")
    cmd = [sys.executable, os.path.join(_project_root, "label_head_pose.py"), "--input", cleaned, "--output", output]
    rc = subprocess.run(cmd, capture_output=False, cwd=_project_root).returncode
    if rc != 0 or not os.path.isfile(output): return {"labeled_head_csv": output, "errors": [f"[label_head_pose] Failed (exit={rc})"]}
    print(f"  [Node: label_head_pose] ✅ → {output}")
    return {"labeled_head_csv": output, "errors": []}
