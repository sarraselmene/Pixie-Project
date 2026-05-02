"""
graph_nodes/lstm_train_node.py
==============================
LangGraph Node: lstm_train

PURPOSE:
    Trains the BiLSTM-Autoencoder + KMeans models on the preprocessed training dataset.
    Uses logic from train_bilstm.py.
"""
import os
import sys

# Add root directory to path to allow importing train_bilstm
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_bilstm import run as run_train_bilstm

def run_lstm_train(state: dict) -> dict:
    work_dir = state.get("work_dir", ".")
    csv_path = state.get("processed_csv", "")
    
    print(f"\n{'='*60}")
    print(f"  [Node: lstm_train]")
    print(f"  Input: {csv_path}")
    print(f"{'='*60}\n")
    
    if not csv_path or not os.path.isfile(csv_path):
        return {"errors": [f"[lstm_train] CSV not found: {csv_path}"]}
        
    try:
        # These default values mirror what's in train_bilstm.py
        run_train_bilstm(
            csv_path=csv_path,
            n_clusters=4,  # Default
            use_vis_weight=True,
            seq_len=50,
            epochs=200,
            batch_size=256
        )
        print(f"  [Node: lstm_train] ✅ Training completed successfully")
        return {"errors": []}
    except Exception as e:
        return {"errors": [f"[lstm_train] Error: {e}"]}
