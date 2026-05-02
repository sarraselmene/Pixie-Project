"""
graph_nodes/label_action_units_node.py
======================================
LangGraph Node: label_action_units
"""
import os
import sys
from pathlib import Path

_project_root = str(Path(__file__).parent.parent)
sys.path.insert(0, _project_root)

# Import the module
import label_action_units

def run_label_au(state: dict) -> dict:
    cleaned = state.get("cleaned_au_csv", "")
    head_csv = state.get("labeled_head_csv", "")
    work_dir = state.get("work_dir", ".")
    
    print(f"\n  [Node: label_action_units] Input: {cleaned}")
    if not cleaned or not os.path.isfile(cleaned):
        return {"errors": [f"[label_au] Input not found: {cleaned}"]}
        
    output = os.path.join(work_dir, "labeled_action_units_multi.csv")
    events = os.path.join(work_dir, "collective_events.csv")
    
    # Override global variables in the module
    label_action_units.INPUT_CSV = cleaned
    label_action_units.HEAD_POSE_CSV = head_csv if (head_csv and os.path.isfile(head_csv)) else "non_existent_file.csv"
    label_action_units.OUTPUT_CSV = output
    label_action_units.EVENTS_CSV = events
    
    try:
        # Call the main function
        label_action_units.main()
    except Exception as e:
        return {"labeled_au_csv": output, "errors": [f"[label_au] Failed natively: {str(e)}"]}
        
    if not os.path.isfile(output):
        return {"labeled_au_csv": output, "errors": [f"[label_au] Output file not created"]}
        
    print(f"  [Node: label_action_units] ✅ → {output}")
    return {
        "labeled_au_csv": output,
        "labeled_events_csv": events if os.path.isfile(events) else None,
        "errors": []
    }
