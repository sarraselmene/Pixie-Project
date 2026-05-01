"""
graph_nodes/lstm_node.py
========================
LangGraph Node: lstm_inference
"""
import os, pickle
import numpy as np, pandas as pd

WINDOW_SIZE = 54; STRIDE = 5; HIDDEN_SIZE = 64
NUM_LAYERS = 2; DROPOUT = 0.3; BATCH_SIZE = 256

def _risk(eng):
    if eng >= 0.65: return "low"
    if eng >= 0.35: return "medium"
    return "high"

def run_lstm_inference(state: dict) -> dict:
    work_dir = state.get("work_dir",".")
    feat_npy = state.get("processed_features_npy","")
    meta_csv = state.get("processed_metadata_csv","")
    print(f"\n  [Node: lstm_inference] Features: {feat_npy}")
    if not feat_npy or not os.path.isfile(feat_npy): return {"errors": [f"[lstm] features not found: {feat_npy}"]}
    model_path = os.path.join(work_dir, "pixie_lstm_v1.pth")
    enc_path = os.path.join(work_dir, "encoders.pkl")
    if not os.path.isfile(model_path): return {"errors": [f"[lstm] model not found: {model_path}"]}
    import torch, torch.nn as nn
    with open(enc_path,"rb") as f: input_dim = pickle.load(f)["input_dim"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.ip = nn.Sequential(nn.Linear(input_dim,HIDDEN_SIZE),nn.LayerNorm(HIDDEN_SIZE),nn.GELU())
            self.lstm = nn.LSTM(HIDDEN_SIZE,HIDDEN_SIZE,NUM_LAYERS,batch_first=True,bidirectional=True,dropout=DROPOUT if NUM_LAYERS>1 else 0)
            d = HIDDEN_SIZE*2
            self.attn = nn.Sequential(nn.Linear(d,32),nn.Tanh(),nn.Linear(32,1))
            self.head = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,32),nn.GELU(),nn.Dropout(DROPOUT),nn.Linear(32,1),nn.Sigmoid())
        def forward(self,x):
            x=self.ip(x); o,_=self.lstm(x); a=torch.softmax(self.attn(o),1); c=(a*o).sum(1); return self.head(c).squeeze(-1),a.squeeze(-1)
    model = _M(); model.load_state_dict(torch.load(model_path,map_location=device,weights_only=True)); model.to(device); model.eval()
    X = np.load(feat_npy).astype(np.float32); meta = pd.read_csv(meta_csv)
    results = []
    for tid in sorted(meta["track_id"].unique()):
        mask = meta["track_id"]==tid; Xt=X[mask]; frames=meta.loc[mask,"frame_id"].values; n=len(Xt)
        if n < WINDOW_SIZE: continue
        nw = (n-WINDOW_SIZE)//STRIDE+1
        wins = np.array([Xt[i*STRIDE:i*STRIDE+WINDOW_SIZE] for i in range(nw)])
        centers = np.array([frames[i*STRIDE+WINDOW_SIZE//2] for i in range(nw)])
        scores = []
        for b in range(0,nw,BATCH_SIZE):
            with torch.no_grad(): s,_ = model(torch.from_numpy(wins[b:b+BATCH_SIZE]).to(device))
            scores.append(s.cpu().numpy())
        scores = np.concatenate(scores)
        for i in range(nw): results.append({"frame_id":int(centers[i]),"track_id":int(tid),"engagement_score":round(float(scores[i]),4),"risk_level":_risk(float(scores[i]))})
    out_csv = os.path.join(work_dir, "lstm_predictions.csv")
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"  [Node: lstm_inference] ✅ {len(results)} predictions → {out_csv}")
    return {"lstm_predictions_csv": out_csv, "errors": []}
