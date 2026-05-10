"""
graph_nodes/lstm_inference_node.py
==================================
LangGraph Node: lstm_inference

PURPOSE:
    Runs inference using the trained BiLSTM-Autoencoder + KMeans models on 
    the preprocessed features to generate engagement scores and session stats.
    Identity-aware: uses processed_metadata.csv to run per-student inference.
"""
import os
import sys

# Add root directory to path to allow importing run_inference
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_inference import run as run_inference_bilstm
from run_inference import DEFAULT_ENCODER, DEFAULT_KMEANS

def run_lstm_inference(state: dict) -> dict:
    work_dir = state.get("work_dir", ".")
    feat_npy = state.get("processed_features_npy", "")
    meta_csv = state.get("processed_metadata_csv", "")
    
    print(f"\n{'='*60}")
    print(f"  [Node: lstm_inference]")
    print(f"  Input features : {feat_npy}")
    print(f"  Input metadata : {meta_csv}")
    print(f"{'='*60}\n")
    
    if not feat_npy or not os.path.isfile(feat_npy):
        return {"errors": [f"[lstm_inference] features not found: {feat_npy}"]}
        
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Allow overriding paths via state, fallback to defaults
    encoder_path = state.get("encoder_path", DEFAULT_ENCODER)
    kmeans_path = state.get("kmeans_path", DEFAULT_KMEANS)
    
    if not os.path.isabs(encoder_path): encoder_path = os.path.join(root_dir, encoder_path)
    if not os.path.isabs(kmeans_path): kmeans_path = os.path.join(root_dir, kmeans_path)
        
    try:
        results = run_inference_bilstm(
            data_path=feat_npy,
            encoder_path=encoder_path,
            kmeans_path=kmeans_path,
            output_dir=os.path.join(work_dir, "results"),
            fps=27.12,
            batch_size=256,
            metadata_path=meta_csv,
        )
        
        print(f"  [Node: lstm_inference] Done")
        
        return {
            "lstm_predictions_csv": results.get("csv_path", ""),
            "session_report_json": results.get("json_path", ""),
            "errors": []
        }
    except Exception as e:
        return {"errors": [f"[lstm_inference] Error: {e}"]}

