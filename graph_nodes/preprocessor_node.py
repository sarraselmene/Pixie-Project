"""
graph_nodes/preprocessor_node.py
================================
LangGraph Node: preprocessor
"""
import os, pickle
import numpy as np, pandas as pd

WINDOW_SIZE = 54; STRIDE = 5; HIDDEN_SIZE = 64
NUM_LAYERS = 2; DROPOUT = 0.3; BATCH_SIZE = 256
NUM_COLS = ["gaze_stability","eye_head_divergence","expressiveness_score","disp_score"]
BOOL_COLS = ["genuine_smile","fatigue_indicator","yawning","talking_flag","hand_raised"]
CAT_COLS = ["pose_label","gaze_h_label","gaze_v_label","posture","context"]

def run_preprocessor(state: dict) -> dict:
    work_dir = state.get("work_dir",".")
    csv_path = state.get("merged_csv","")
    print(f"\n  [Node: preprocessor] Input: {csv_path}")
    if not csv_path or not os.path.isfile(csv_path): return {"errors": [f"[preprocessor] CSV not found: {csv_path}"]}
    scaler_p = os.path.join(work_dir, "scaler.pkl")
    enc_p = os.path.join(work_dir, "encoders.pkl")
    if not os.path.isfile(scaler_p) or not os.path.isfile(enc_p): return {"errors": ["[preprocessor] scaler.pkl or encoders.pkl not found"]}
    df = pd.read_csv(csv_path, low_memory=False)
    for c in NUM_COLS:
        if c not in df.columns: df[c] = 0.0
    for c in BOOL_COLS:
        if c not in df.columns: df[c] = 0.0
    defaults = {"pose_label":"Up","gaze_h_label":"Center","gaze_v_label":"Level","posture":"sitting","context":"lecture"}
    for c in CAT_COLS:
        if c not in df.columns: df[c] = defaults.get(c,"unknown")
    if "posture" not in df.columns and "posture_label" in df.columns: df["posture"] = df["posture_label"]
    if "hand_raised" not in df.columns: df["hand_raised"] = 0.0
    meta = df[["frame_id","track_id"]].copy()
    meta_csv = os.path.join(work_dir, "processed_metadata.csv")
    meta.to_csv(meta_csv, index=False)
    with open(scaler_p,"rb") as f: scaler = pickle.load(f)
    with open(enc_p,"rb") as f: enc_data = pickle.load(f)
    encoders = enc_data["encoders"]; input_dim = enc_data["input_dim"]
    num_arr = scaler.transform(df[NUM_COLS].apply(pd.to_numeric, errors="coerce").fillna(0).astype(np.float32)).astype(np.float32)
    bool_arr = df[BOOL_COLS].apply(pd.to_numeric, errors="coerce").fillna(0).astype(np.float32).values
    ohe_parts = []
    for col in CAT_COLS:
        le = encoders[col]
        safe = df[col].astype(str).apply(lambda v: v if v in le.classes_ else le.classes_[0])
        ohe_parts.append(np.eye(len(le.classes_), dtype=np.float32)[le.transform(safe)])
    X = np.concatenate([num_arr, bool_arr] + ohe_parts, axis=1).astype(np.float32)
    if X.shape[1] < input_dim: X = np.pad(X, ((0,0),(0,input_dim-X.shape[1])))
    elif X.shape[1] > input_dim: X = X[:,:input_dim]
    npy_path = os.path.join(work_dir, "processed_features.npy")
    np.save(npy_path, X)
    print(f"  [Node: preprocessor] ✅ {X.shape} → {npy_path}")
    return {"processed_features_npy": npy_path, "processed_metadata_csv": meta_csv, "errors": []}
