"""
graph_nodes/preprocess_inference_node.py
========================================
LangGraph Node: preprocess_inference

PURPOSE:
    Preprocesses the merged CSV data for inference.
    Uses the logic from preprocessorinference.py.
"""
import os
import sys

# Add root directory to path to allow importing preprocessorinference
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessorinference import prepare, DEFAULT_SCALER, DEFAULT_FEATURES

def run_preprocess_inference(state: dict) -> dict:
    work_dir = state.get("work_dir", ".")
    csv_path = state.get("merged_csv", "")
    
    print(f"\n{'='*60}")
    print(f"  [Node: preprocess_inference]")
    print(f"  Input: {csv_path}")
    print(f"{'='*60}\n")
    
    if not csv_path or not os.path.isfile(csv_path):
        return {"errors": [f"[preprocess_inference] CSV not found: {csv_path}"]}
        
    npy_path = os.path.join(work_dir, "processed_features.npy")
    
    # Allow overriding artifact paths via state, fallback to defaults
    scaler_path = state.get("scaler_path", DEFAULT_SCALER)
    features_path = state.get("features_path", DEFAULT_FEATURES)
    
    # Update paths to be absolute based on root dir if they are relative
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isabs(scaler_path):
        scaler_path = os.path.join(root_dir, scaler_path)
    if not os.path.isabs(features_path):
        features_path = os.path.join(root_dir, features_path)
    
    try:
        X_scaled = prepare(
            input_csv=csv_path,
            scaler_path=scaler_path,
            features_path=features_path,
            output_path=npy_path
        )
        
        print(f"\n  [Node: preprocess_inference] ✅ Done")
        print(f"  Saved Features: {npy_path} with shape {X_scaled.shape}")
        
        # Also need to extract metadata for the LSTM node
        import pandas as pd
        df = pd.read_csv(csv_path)
        meta_cols = ["frame_id", "track_id", "persistent_id"]
        meta = df[[c for c in meta_cols if c in df.columns]].copy()
        meta_csv = os.path.join(work_dir, "processed_metadata.csv")
        meta.to_csv(meta_csv, index=False)
        
        return {
            "processed_features_npy": npy_path,
            "processed_metadata_csv": meta_csv,
            "errors": []
        }
    except Exception as e:
        return {"errors": [f"[preprocess_inference] Error: {e}"]}
