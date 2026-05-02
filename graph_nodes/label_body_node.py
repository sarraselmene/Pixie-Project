"""
graph_nodes/label_body_node.py
==============================
LangGraph Node: label_body_gestures
"""
import os
import sys
from pathlib import Path

# Add root directory to path to allow importing body_gestures_labeling_hybrid
_project_root = str(Path(__file__).parent.parent)
sys.path.insert(0, _project_root)
from body_gestures_labeling_hybrid import run as run_hybrid_labeling

def run_label_body(state: dict) -> dict:
    cleaned = state.get("cleaned_body_csv", "")
    head_csv = state.get("labeled_head_csv", "")
    work_dir = state.get("work_dir", ".")
    
    print(f"\n  [Node: label_body_gestures] Input: {cleaned}")
    if not cleaned or not os.path.isfile(cleaned):
        return {"errors": [f"[label_body] Input not found: {cleaned}"]}
        
    raw_out = os.path.join(work_dir, "behaviour_raw_frames.csv")
    sum_out = os.path.join(work_dir, "behaviour_summary.csv")
    
    try:
        run_hybrid_labeling(
            body_csv=cleaned,
            hp_csv=head_csv if (head_csv and os.path.isfile(head_csv)) else None,
            raw_out=raw_out,
            sum_out=sum_out
        )
    except Exception as e:
        return {"errors": [f"[label_body] Failed: {str(e)}"]}
        
    if not os.path.isfile(raw_out):
        return {"errors": [f"[label_body] Failed: Output file not created"]}
        
    print(f"  [Node: label_body_gestures] ✅ → {raw_out}")
    
    return {
        "labeled_body_raw_csv": raw_out,
        "labeled_body_summary_csv": sum_out if os.path.isfile(sum_out) else None,
        "errors": []
    }
