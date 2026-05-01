"""
graph_nodes/label_body_node.py
==============================
LangGraph Node: label_body_gestures
"""
import os, subprocess, sys
from pathlib import Path

_project_root = str(Path(__file__).parent.parent)

def run_label_body(state: dict) -> dict:
    cleaned = state.get("cleaned_body_csv", "")
    head_csv = state.get("labeled_head_csv", "")
    work_dir = state.get("work_dir", ".")
    print(f"\n  [Node: label_body_gestures] Input: {cleaned}")
    if not cleaned or not os.path.isfile(cleaned): return {"errors": [f"[label_body] Input not found: {cleaned}"]}
    raw_out = os.path.join(work_dir, "behaviour_raw_frames.csv")
    sum_out = os.path.join(work_dir, "behaviour_summary.csv")
    cmd = [sys.executable, os.path.join(_project_root, "body_gestures_labeling_hybrid.py"), "--body", cleaned, "--raw-out", raw_out, "--sum-out", sum_out]
    if head_csv and os.path.isfile(head_csv): cmd += ["--head-pose", head_csv]
    rc = subprocess.run(cmd, capture_output=False, cwd=_project_root).returncode
    if rc != 0 or not os.path.isfile(raw_out): return {"errors": [f"[label_body] Failed (exit={rc})"]}
    print(f"  [Node: label_body_gestures] ✅ → {raw_out}")
    return {"labeled_body_raw_csv": raw_out, "labeled_body_summary_csv": sum_out if os.path.isfile(sum_out) else None, "errors": []}
