"""
graph_nodes/preprocess_train_node.py
====================================
LangGraph Node: preprocess_train

PURPOSE:
    Preprocesses the merged CSV data for training.
    Uses the logic from preprocessortrain.py.
"""
import os
import sys

# Add root directory to path to allow importing preprocessortrain
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessortrain import run_pipeline, encode_and_scale

def run_preprocess_train(state: dict) -> dict:
    work_dir = state.get("work_dir", ".")
    csv_path = state.get("merged_csv", "")
    
    print(f"\n{'='*60}")
    print(f"  [Node: preprocess_train]")
    print(f"  Input: {csv_path}")
    print(f"{'='*60}\n")
    
    if not csv_path or not os.path.isfile(csv_path):
        return {"errors": [f"[preprocess_train] CSV not found: {csv_path}"]}
        
    out_csv = os.path.join(work_dir, "dataset_pixie_final.csv")
    
    try:
        # Run the full preprocessing pipeline
        df = run_pipeline(
            single=csv_path,
            gaze_path=None, pose_path=None, behav_path=None, post_path=None,
            output=out_csv,
            gaze_window=50
        )
        
        # Encode and scale (generates artifacts needed for inference)
        X_encoded, feature_names, transformer = encode_and_scale(df)
        
        npy_path = os.path.join(work_dir, "processed_features_train.npy")
        import numpy as np
        np.save(npy_path, X_encoded)
        
        print(f"\n  [Node: preprocess_train] ✅ Done")
        print(f"  Saved CSV: {out_csv}")
        print(f"  Saved Features: {npy_path}")
        
        return {
            "processed_features_npy": npy_path,
            "processed_csv": out_csv,
            "errors": []
        }
    except Exception as e:
        return {"errors": [f"[preprocess_train] Error: {e}"]}
