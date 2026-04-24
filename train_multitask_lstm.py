"""
train_multitask_lstm.py
=======================
8-head Multi-Task BiLSTM trained on scenario-annotated ground truth.
No rule-based system involved.

Architecture:
  Input (26 features) -> Projection (128) -> BiLSTM (128, 2-layer, bidirectional)
  -> Temporal Attention -> 8 x Task-Specific Heads -> Sigmoid

Loss: Uncertainty-weighted multi-task loss (Kendall et al., 2018)

Prerequisites:
  python merge_datasets.py          -> all_7_students.csv
  python generate_ground_truth.py   -> ground_truth_annotations.csv

Usage:
  python train_multitask_lstm.py
  python train_multitask_lstm.py --epochs 60 --device cuda
"""

from __future__ import annotations
import argparse, json, os, sys, time, pickle
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import functools
print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

from gt_profiles import SCORES

# ═════════════════════════════════════════════════════════════════════════════
WINDOW    = 54
STRIDE    = 5
HIDDEN    = 128
LAYERS    = 2
DROPOUT   = 0.3
BATCH     = 256
EPOCHS    = 50
LR        = 1e-3
WD        = 1e-4
PATIENCE  = 8
N_TASKS   = 8

NUM_COLS  = ["gaze_stability","eye_head_divergence","expressiveness_score","disp_score"]
BOOL_COLS = ["genuine_smile","fatigue_indicator","yawning","talking_flag","hand_raised"]
CAT_COLS  = ["pose_label","gaze_h_label","gaze_v_label","posture","context"]

TRAIN_IDS = ["student_A","student_B","student_V1","student_V2","student_V3"]
VAL_IDS   = ["student_C","student_V4"]

DATA_CSV  = "all_7_students.csv"
GT_CSV    = "ground_truth_annotations.csv"
OUT_MODEL = "multitask_lstm.pth"
OUT_PREP  = "preprocessor.pkl"
OUT_JSON  = "training_results.json"


# ═════════════════════════════════════════════════════════════════════════════
def get_device(req=None):
    if req == "cuda" and torch.cuda.is_available(): return torch.device("cuda")
    if req == "mps" and hasattr(torch.backends,"mps") and torch.backends.mps.is_available(): return torch.device("mps")
    if req == "cpu": return torch.device("cpu")
    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("cpu")


# ═════════════════════════════════════════════════════════════════════════════
class Preprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.encoders: Dict[str, LabelEncoder] = {}
        self.input_dim = 0

    def fit_transform(self, df):
        num = self.scaler.fit_transform(df[NUM_COLS].astype(np.float32))
        boo = df[BOOL_COLS].astype(np.float32).values
        cat = self._fit_cat(df)
        X = np.concatenate([num, boo, cat], axis=1).astype(np.float32)
        self.input_dim = X.shape[1]
        return X

    def transform(self, df):
        num = self.scaler.transform(df[NUM_COLS].astype(np.float32))
        boo = df[BOOL_COLS].astype(np.float32).values
        cat = self._transform_cat(df)
        return np.concatenate([num, boo, cat], axis=1).astype(np.float32)

    def _fit_cat(self, df):
        parts = []
        for c in CAT_COLS:
            le = LabelEncoder(); le.fit(df[c]); self.encoders[c] = le
            parts.append(np.eye(len(le.classes_), dtype=np.float32)[le.transform(df[c])])
        return np.concatenate(parts, axis=1)

    def _transform_cat(self, df):
        parts = []
        for c in CAT_COLS:
            le = self.encoders[c]
            safe = df[c].apply(lambda v: v if v in le.classes_ else le.classes_[0])
            parts.append(np.eye(len(le.classes_), dtype=np.float32)[le.transform(safe)])
        return np.concatenate(parts, axis=1)


# ═════════════════════════════════════════════════════════════════════════════
class MultiTaskDataset(Dataset):
    """Sliding window dataset producing (window_features, 8_targets)."""
    def __init__(self, X, Y, ids, window=WINDOW, stride=STRIDE):
        self.seqs, self.targets = [], []
        for sid in np.unique(ids):
            m = ids == sid
            Xs, Ys = X[m], Y[m]
            for s in range(0, len(Xs) - window + 1, stride):
                self.seqs.append(Xs[s:s+window])
                self.targets.append(Ys[s:s+window].mean(axis=0))  # mean per score

    def __len__(self): return len(self.seqs)
    def __getitem__(self, i):
        return (torch.from_numpy(self.seqs[i]),
                torch.from_numpy(self.targets[i].astype(np.float32)))


# ═════════════════════════════════════════════════════════════════════════════
class MultiTaskBiLSTM(nn.Module):
    """8-head BiLSTM with shared backbone and temporal attention."""
    def __init__(self, input_dim, hidden=HIDDEN, layers=LAYERS, drop=DROPOUT, n_tasks=N_TASKS):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.lstm = nn.LSTM(
            hidden, hidden, layers, batch_first=True,
            bidirectional=True, dropout=drop if layers > 1 else 0.0)
        out = hidden * 2  # bidirectional
        self.attn = nn.Sequential(nn.Linear(out, 64), nn.Tanh(), nn.Linear(64, 1))
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(out), nn.Linear(out, 64), nn.GELU(),
                nn.Dropout(drop), nn.Linear(64, 1), nn.Sigmoid())
            for _ in range(n_tasks)])

    def forward(self, x):
        x = self.proj(x)
        out, _ = self.lstm(x)
        w = torch.softmax(self.attn(out), dim=1)
        ctx = (w * out).sum(dim=1)
        preds = torch.cat([h(ctx) for h in self.heads], dim=-1)  # (B, n_tasks)
        return preds, w.squeeze(-1)


# ═════════════════════════════════════════════════════════════════════════════
class UncertaintyLoss(nn.Module):
    """Kendall et al. 2018 — learns per-task weights via log-variance."""
    def __init__(self, n_tasks=N_TASKS):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, preds, targets):
        total = 0.0
        for i in range(preds.shape[1]):
            precision = torch.exp(-self.log_vars[i])
            total += precision * F.mse_loss(preds[:, i], targets[:, i]) + self.log_vars[i]
        return total


# ═════════════════════════════════════════════════════════════════════════════
def train_one_epoch(model, loader, opt, criterion, device):
    model.train()
    total_loss, n = 0.0, 0
    for Xb, Yb in loader:
        Xb, Yb = Xb.to(device), Yb.to(device)
        p, _ = model(Xb)
        loss = criterion(p, Yb)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item() * len(Yb); n += len(Yb)
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    all_p, all_t = [], []
    for Xb, Yb in loader:
        Xb, Yb = Xb.to(device), Yb.to(device)
        p, _ = model(Xb)
        total_loss += criterion(p, Yb).item() * len(Yb); n += len(Yb)
        all_p.append(p.cpu()); all_t.append(Yb.cpu())
    preds = torch.cat(all_p).numpy()
    targs = torch.cat(all_t).numpy()
    loss = total_loss / max(n, 1)
    # Per-task metrics
    metrics = {}
    for i, s in enumerate(SCORES):
        name = s.replace("_gt", "")
        metrics[name] = {
            "mae": float(mean_absolute_error(targs[:, i], preds[:, i])),
            "r2": float(r2_score(targs[:, i], preds[:, i])) if targs[:, i].std() > 0 else 0.0,
        }
    return loss, metrics, preds, targs


@torch.no_grad()
def evaluate_per_student(model, X, Y, ids, device):
    model.eval()
    results = {}
    for sid in np.unique(ids):
        m = ids == sid
        ds = MultiTaskDataset(X[m], Y[m], np.array([sid]*m.sum()))
        if len(ds) == 0: continue
        ld = DataLoader(ds, batch_size=256, shuffle=False)
        all_p, all_t = [], []
        for Xb, Yb in ld:
            p, _ = model(Xb.to(device))
            all_p.append(p.cpu()); all_t.append(Yb)
        preds = torch.cat(all_p).numpy()
        targs = torch.cat(all_t).numpy()
        per_score = {}
        for i, s in enumerate(SCORES):
            name = s.replace("_gt", "")
            per_score[name] = {
                "mae": float(mean_absolute_error(targs[:, i], preds[:, i])),
                "r2": float(r2_score(targs[:, i], preds[:, i])) if targs[:, i].std() > 0 else 0.0,
                "mean_pred": float(preds[:, i].mean()),
                "mean_true": float(targs[:, i].mean()),
            }
        results[sid] = per_score
    return results


# ═════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Multi-Task BiLSTM Training")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--device", default=None, choices=["cuda","mps","cpu"])
    parser.add_argument("--lr", type=float, default=LR)
    args = parser.parse_args()

    print("=" * 65)
    print("  MULTI-TASK BiLSTM — 8 Behavioral Scores")
    print("  Scenario-Annotated Ground Truth Only")
    print("=" * 65)

    device = get_device(args.device)
    print(f"\nDevice: {device}")

    # ── Load data ─────────────────────────────────────────────────────────
    print("\n[1/4] Loading data ...")
    df = pd.read_csv(DATA_CSV)
    gt = pd.read_csv(GT_CSV)
    print(f"  Features: {len(df):,} rows")
    print(f"  GT: {len(gt):,} rows x {len(SCORES)} scores")

    # Align by sorting
    sort_cols = ["persistent_id", "context", "frame_id"]
    df = df.sort_values(sort_cols).reset_index(drop=True)
    gt = gt.sort_values(sort_cols).reset_index(drop=True)
    assert (df["persistent_id"].values == gt["persistent_id"].values).all()
    assert (df["context"].values == gt["context"].values).all()

    Y_all = gt[SCORES].values.astype(np.float32)  # (252000, 8)
    assert not np.isnan(Y_all).any(), "NaN in labels!"

    # ── Preprocess ────────────────────────────────────────────────────────
    print("\n[2/4] Preprocessing ...")
    prep = Preprocessor()

    tr_mask = df["persistent_id"].isin(TRAIN_IDS).values
    va_mask = df["persistent_id"].isin(VAL_IDS).values

    df_tr = df[tr_mask].reset_index(drop=True)
    df_va = df[va_mask].reset_index(drop=True)
    X_tr = prep.fit_transform(df_tr)
    X_va = prep.transform(df_va)
    Y_tr = Y_all[tr_mask]
    Y_va = Y_all[va_mask]
    ids_tr = df_tr["persistent_id"].values
    ids_va = df_va["persistent_id"].values

    print(f"  Input dim: {prep.input_dim}")
    print(f"  Train: {len(X_tr):,} frames ({TRAIN_IDS})")
    print(f"  Val:   {len(X_va):,} frames ({VAL_IDS})")

    # Save preprocessor
    with open(OUT_PREP, "wb") as f:
        pickle.dump(prep, f)
    print(f"  Saved preprocessor: {OUT_PREP}")

    # ── Build dataloaders ─────────────────────────────────────────────────
    train_ds = MultiTaskDataset(X_tr, Y_tr, ids_tr)
    val_ds   = MultiTaskDataset(X_va, Y_va, ids_va)
    print(f"  Train windows: {len(train_ds):,}  Val windows: {len(val_ds):,}")

    train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_ld   = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    # ── Train ─────────────────────────────────────────────────────────────
    print("\n[3/4] Training ...")
    model = MultiTaskBiLSTM(input_dim=prep.input_dim).to(device)
    criterion = UncertaintyLoss(N_TASKS).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_loss_params = sum(p.numel() for p in criterion.parameters())
    print(f"  Model params: {n_params:,}  Loss params: {n_loss_params}")

    all_params = list(model.parameters()) + list(criterion.parameters())
    opt = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.5, patience=3)

    best_loss, no_imp, best_state = float("inf"), 0, None
    history = {"train_loss": [], "val_loss": []}

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        t_loss = train_one_epoch(model, train_ld, opt, criterion, device)
        v_loss, v_metrics, _, _ = evaluate(model, val_ld, criterion, device)
        sched.step(v_loss)
        dt = time.time() - t0

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)

        mark = ""
        if v_loss < best_loss:
            best_loss = v_loss
            no_imp = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_criterion_state = {k: v.cpu().clone() for k, v in criterion.state_dict().items()}
            mark = " *"
        else:
            no_imp += 1

        if ep % 3 == 0 or ep == 1 or mark:
            maes = "  ".join(f"{k}={v['mae']:.3f}" for k, v in v_metrics.items())
            print(f"  Ep {ep:>3} ({dt:.0f}s)  train={t_loss:.4f}  val={v_loss:.4f}{mark}")
            print(f"         MAE: {maes}")

        if no_imp >= PATIENCE:
            print(f"  Early stop at epoch {ep}")
            break

    model.load_state_dict(best_state)
    criterion.load_state_dict(best_criterion_state)

    # Print learned task weights
    print("\n  Learned task weights (higher = easier):")
    for i, s in enumerate(SCORES):
        name = s.replace("_gt", "")
        sigma = torch.exp(criterion.log_vars[i] * 0.5).item()
        weight = torch.exp(-criterion.log_vars[i]).item()
        print(f"    {name:>14s}: sigma={sigma:.3f}  weight={weight:.3f}")

    # ── Evaluate ──────────────────────────────────────────────────────────
    print("\n[4/4] Final evaluation ...")
    _, final_metrics, _, _ = evaluate(model, val_ld, criterion, device)
    per_student = evaluate_per_student(model, X_va, Y_va, ids_va, device)

    # Overall metrics table
    print(f"\n  {'Score':<14s}  {'MAE':>8s}  {'R2':>8s}")
    print(f"  {'-'*14}  {'-'*8}  {'-'*8}")
    for name, m in final_metrics.items():
        print(f"  {name:<14s}  {m['mae']:>8.4f}  {m['r2']:>8.3f}")

    # Per-student table
    for sid, scores in per_student.items():
        print(f"\n  {sid}:")
        print(f"    {'Score':<14s}  {'MAE':>8s}  {'R2':>8s}  {'Pred':>8s}  {'True':>8s}")
        print(f"    {'-'*14}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}")
        for name, m in scores.items():
            print(f"    {name:<14s}  {m['mae']:>8.4f}  {m['r2']:>8.3f}  "
                  f"{m['mean_pred']:>8.3f}  {m['mean_true']:>8.3f}")

    # Save model
    torch.save(model.state_dict(), OUT_MODEL)
    print(f"\n  Saved model: {OUT_MODEL}")

    # Save results
    report = {
        "architecture": {
            "input_dim": prep.input_dim, "hidden": HIDDEN, "layers": LAYERS,
            "n_tasks": N_TASKS, "window": WINDOW, "stride": STRIDE,
        },
        "train_students": TRAIN_IDS,
        "val_students": VAL_IDS,
        "final_metrics": final_metrics,
        "per_student": per_student,
        "history": history,
        "task_weights": {
            SCORES[i].replace("_gt", ""): float(torch.exp(-criterion.log_vars[i]).item())
            for i in range(N_TASKS)
        },
    }
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved results: {OUT_JSON}")
    print(f"\n{'='*65}")
    print(f"  TRAINING COMPLETE")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
