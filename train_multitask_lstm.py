"""
train_multitask_lstm.py
=======================
8-head Multi-Task BiLSTM trained on scenario-annotated ground truth.

Architecture:
  Input (26 features) -> Projection (128) -> BiLSTM (128, 2-layer, bidirectional)
  -> Temporal Attention -> 8 x Task-Specific Heads -> [0,1] clamped

Key fixes in this version (v4):
  1. Center-frame target (not window mean) — preserves temporal signal
  2. Per-score z-normalization — equalizes gradient across high/low variance scores
  3. Strong regularization — dropout 0.5, WD 1e-3, input noise, grad clip
  4. MixUp augmentation — blends training samples to reduce overfitting
  5. Label smoothing — prevents overconfidence on extreme values
  6. Smooth CosineAnnealingLR — no destructive warm restarts

Usage:
  python train_multitask_lstm.py --epochs 80 --device cuda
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
DROPOUT   = 0.5        # was 0.3
BATCH     = 256
EPOCHS    = 80
LR        = 5e-4       # slightly lower for stability
WD        = 1e-3       # was 1e-4 — stronger L2 regularization
PATIENCE  = 25         # was 15 — more runway before early stop
N_TASKS   = 8
INPUT_NOISE_STD = 0.1  # Gaussian noise on input features
LABEL_SMOOTH   = 0.1   # blend 10% toward global mean
MIXUP_ALPHA    = 0.2   # Beta distribution parameter for MixUp

NUM_COLS  = ["gaze_stability","eye_head_divergence","expressiveness_score","disp_score"]
BOOL_COLS = ["genuine_smile","fatigue_indicator","yawning","talking_flag","hand_raised"]
CAT_COLS  = ["pose_label","gaze_h_label","gaze_v_label","posture","context"]

# 11 train / 4 val — val students chosen for HIGH variance in weak scores
TRAIN_IDS = [
    "student_A","student_B","student_C",
    "student_V2","student_V3",
    "student_V5","student_V6","student_V7",
    "student_V8","student_V10","student_V11",
]
VAL_IDS = ["student_V1","student_V4","student_V9","student_V12"]

DATA_CSV  = "all_students.csv"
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
class TargetNormalizer:
    """Per-score z-normalization so all 8 heads get equal gradient signal."""
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, Y):
        self.mean = Y.mean(axis=0)  # (8,)
        self.std = Y.std(axis=0) + 1e-8
        print(f"  Target stats (before normalization):")
        for i, s in enumerate(SCORES):
            name = s.replace("_gt", "")
            print(f"    {name:>14s}: mean={self.mean[i]:.4f}  std={self.std[i]:.4f}")

    def transform(self, Y):
        return (Y - self.mean) / self.std

    def inverse(self, Y):
        """Denormalize predictions back to [0,1] scale."""
        return Y * self.std + self.mean


# ═════════════════════════════════════════════════════════════════════════════
class MultiTaskDataset(Dataset):
    """Sliding window dataset. Target = CENTER FRAME (not window mean)."""
    def __init__(self, X, Y, ids, window=WINDOW, stride=STRIDE, noise_std=0.0):
        self.seqs, self.targets = [], []
        self.noise_std = noise_std
        center = window // 2
        for sid in np.unique(ids):
            m = ids == sid
            Xs, Ys = X[m], Y[m]
            for s in range(0, len(Xs) - window + 1, stride):
                self.seqs.append(Xs[s:s+window])
                self.targets.append(Ys[s + center])  # CENTER frame, not mean

    def __len__(self): return len(self.seqs)
    def __getitem__(self, i):
        x = torch.from_numpy(self.seqs[i])
        if self.noise_std > 0 and self.training_mode:
            x = x + torch.randn_like(x) * self.noise_std
        return x, torch.from_numpy(self.targets[i].astype(np.float32))

    training_mode = True  # toggled during eval


# ═════════════════════════════════════════════════════════════════════════════
class MultiTaskBiLSTM(nn.Module):
    """8-head BiLSTM with shared backbone and temporal attention.
    No sigmoid — outputs raw values for normalized targets."""
    def __init__(self, input_dim, hidden=HIDDEN, layers=LAYERS, drop=DROPOUT, n_tasks=N_TASKS):
        super().__init__()
        self.input_drop = nn.Dropout(0.15)  # light input dropout
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.lstm = nn.LSTM(
            hidden, hidden, layers, batch_first=True,
            bidirectional=True, dropout=drop if layers > 1 else 0.0)
        out = hidden * 2
        self.attn = nn.Sequential(nn.Linear(out, 64), nn.Tanh(), nn.Linear(64, 1))
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(out), nn.Linear(out, 64), nn.GELU(),
                nn.Dropout(drop), nn.Linear(64, 1))  # NO sigmoid
            for _ in range(n_tasks)])

    def forward(self, x):
        x = self.input_drop(x)
        x = self.proj(x)
        out, _ = self.lstm(x)
        w = torch.softmax(self.attn(out), dim=1)
        ctx = (w * out).sum(dim=1)
        preds = torch.cat([h(ctx) for h in self.heads], dim=-1)
        return preds, w.squeeze(-1)


# ═════════════════════════════════════════════════════════════════════════════
def multitask_mse_loss(preds, targets):
    """Simple averaged MSE across all tasks."""
    total = 0.0
    for i in range(preds.shape[1]):
        total += F.mse_loss(preds[:, i], targets[:, i])
    return total / preds.shape[1]


def mixup_data(x, y, alpha=MIXUP_ALPHA):
    """MixUp: blend random pairs of samples to regularize."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    mixed_y = lam * y + (1 - lam) * y[index]
    return mixed_x, mixed_y


# ═════════════════════════════════════════════════════════════════════════════
def train_one_epoch(model, loader, opt, device):
    model.train()
    loader.dataset.training_mode = True
    total_loss, n = 0.0, 0
    for Xb, Yb in loader:
        Xb, Yb = Xb.to(device), Yb.to(device)
        # MixUp augmentation
        Xb, Yb = mixup_data(Xb, Yb)
        p, _ = model(Xb)
        loss = multitask_mse_loss(p, Yb)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item() * len(Yb); n += len(Yb)
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, tnorm):
    """Evaluate with denormalized predictions for real-scale metrics."""
    model.eval()
    loader.dataset.training_mode = False
    total_loss, n = 0.0, 0
    all_p, all_t = [], []
    for Xb, Yb in loader:
        Xb, Yb = Xb.to(device), Yb.to(device)
        p, _ = model(Xb)
        total_loss += multitask_mse_loss(p, Yb).item() * len(Yb); n += len(Yb)
        all_p.append(p.cpu()); all_t.append(Yb.cpu())
    preds_norm = torch.cat(all_p).numpy()
    targs_norm = torch.cat(all_t).numpy()
    loss = total_loss / max(n, 1)

    # Denormalize for real-scale metrics
    preds_raw = np.clip(tnorm.inverse(preds_norm), 0, 1)
    targs_raw = np.clip(tnorm.inverse(targs_norm), 0, 1)

    metrics = {}
    for i, s in enumerate(SCORES):
        name = s.replace("_gt", "")
        metrics[name] = {
            "mae": float(mean_absolute_error(targs_raw[:, i], preds_raw[:, i])),
            "r2": float(r2_score(targs_raw[:, i], preds_raw[:, i])) if targs_raw[:, i].std() > 1e-6 else 0.0,
        }
    return loss, metrics, preds_raw, targs_raw


@torch.no_grad()
def evaluate_per_student(model, X, Y, ids, device, tnorm):
    model.eval()
    results = {}
    for sid in np.unique(ids):
        m = ids == sid
        ds = MultiTaskDataset(X[m], Y[m], np.array([sid]*m.sum()))
        ds.training_mode = False
        if len(ds) == 0: continue
        ld = DataLoader(ds, batch_size=256, shuffle=False)
        all_p, all_t = [], []
        for Xb, Yb in ld:
            p, _ = model(Xb.to(device))
            all_p.append(p.cpu()); all_t.append(Yb)
        preds_raw = np.clip(tnorm.inverse(torch.cat(all_p).numpy()), 0, 1)
        targs_raw = np.clip(tnorm.inverse(torch.cat(all_t).numpy()), 0, 1)
        per_score = {}
        for i, s in enumerate(SCORES):
            name = s.replace("_gt", "")
            per_score[name] = {
                "mae": float(mean_absolute_error(targs_raw[:, i], preds_raw[:, i])),
                "r2": float(r2_score(targs_raw[:, i], preds_raw[:, i])) if targs_raw[:, i].std() > 1e-6 else 0.0,
                "mean_pred": float(preds_raw[:, i].mean()),
                "mean_true": float(targs_raw[:, i].mean()),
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
    print("  MULTI-TASK BiLSTM v3 — 8 Behavioral Scores (15 Students)")
    print("  Fixes: center-frame target, z-norm, dropout=0.5, WD=1e-3")
    print("=" * 65)

    device = get_device(args.device)
    print(f"\nDevice: {device}")

    # ── Load data ─────────────────────────────────────────────────────────
    print("\n[1/4] Loading data ...")
    df = pd.read_csv(DATA_CSV)
    gt = pd.read_csv(GT_CSV)
    print(f"  Features: {len(df):,} rows")
    print(f"  GT: {len(gt):,} rows x {len(SCORES)} scores")

    sort_cols = ["persistent_id", "context", "frame_id"]
    df = df.sort_values(sort_cols).reset_index(drop=True)
    gt = gt.sort_values(sort_cols).reset_index(drop=True)
    assert (df["persistent_id"].values == gt["persistent_id"].values).all()
    assert (df["context"].values == gt["context"].values).all()

    Y_all = gt[SCORES].values.astype(np.float32)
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

    # Z-normalize targets
    tnorm = TargetNormalizer()
    tnorm.fit(Y_tr)
    Y_tr_z = tnorm.transform(Y_tr)
    Y_va_z = tnorm.transform(Y_va)

    # Label smoothing: blend toward global mean to reduce overconfidence
    global_mean_z = Y_tr_z.mean(axis=0)
    Y_tr_z = (1 - LABEL_SMOOTH) * Y_tr_z + LABEL_SMOOTH * global_mean_z

    print(f"  Input dim: {prep.input_dim}")
    print(f"  Train: {len(X_tr):,} frames ({len(TRAIN_IDS)} students)")
    print(f"  Val:   {len(X_va):,} frames ({len(VAL_IDS)} students)")

    with open(OUT_PREP, "wb") as f:
        pickle.dump({"preprocessor": prep, "target_normalizer": tnorm}, f)
    print(f"  Saved preprocessor + normalizer: {OUT_PREP}")

    # ── Build dataloaders ─────────────────────────────────────────────────
    train_ds = MultiTaskDataset(X_tr, Y_tr_z, ids_tr, noise_std=INPUT_NOISE_STD)
    val_ds   = MultiTaskDataset(X_va, Y_va_z, ids_va, noise_std=0.0)
    print(f"  Train windows: {len(train_ds):,}  Val windows: {len(val_ds):,}")

    train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_ld   = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    # ── Train ─────────────────────────────────────────────────────────────
    print("\n[3/4] Training ...")
    model = MultiTaskBiLSTM(input_dim=prep.input_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model params: {n_params:,}")
    print(f"  Regularization: dropout={DROPOUT}, WD={WD}, input_noise={INPUT_NOISE_STD}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    best_loss, no_imp, best_state = float("inf"), 0, None
    history = {"train_loss": [], "val_loss": []}

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        t_loss = train_one_epoch(model, train_ld, opt, device)
        v_loss, v_metrics, _, _ = evaluate(model, val_ld, device, tnorm)
        sched.step(ep)
        dt = time.time() - t0

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)

        mark = ""
        if v_loss < best_loss:
            best_loss = v_loss
            no_imp = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            mark = " *"
        else:
            no_imp += 1

        if ep % 5 == 0 or ep == 1 or mark:
            maes = "  ".join(f"{k}={v['mae']:.3f}" for k, v in v_metrics.items())
            print(f"  Ep {ep:>3} ({dt:.0f}s)  train={t_loss:.6f}  val={v_loss:.6f}{mark}")
            print(f"         MAE: {maes}")

        if no_imp >= PATIENCE:
            print(f"  Early stop at epoch {ep}")
            break

    model.load_state_dict(best_state)

    # ── Evaluate ──────────────────────────────────────────────────────────
    print("\n[4/4] Final evaluation ...")
    _, final_metrics, _, _ = evaluate(model, val_ld, device, tnorm)
    per_student = evaluate_per_student(model, X_va, Y_va_z, ids_va, device, tnorm)

    print(f"\n  {'Score':<14s}  {'MAE':>8s}  {'R2':>8s}")
    print(f"  {'-'*14}  {'-'*8}  {'-'*8}")
    for name, m in final_metrics.items():
        print(f"  {name:<14s}  {m['mae']:>8.4f}  {m['r2']:>8.3f}")

    for sid, scores in per_student.items():
        print(f"\n  {sid}:")
        print(f"    {'Score':<14s}  {'MAE':>8s}  {'R2':>8s}  {'Pred':>8s}  {'True':>8s}")
        print(f"    {'-'*14}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}")
        for name, m in scores.items():
            print(f"    {name:<14s}  {m['mae']:>8.4f}  {m['r2']:>8.3f}  "
                  f"{m['mean_pred']:>8.3f}  {m['mean_true']:>8.3f}")

    torch.save(model.state_dict(), OUT_MODEL)
    print(f"\n  Saved model: {OUT_MODEL}")

    report = {
        "architecture": {
            "input_dim": prep.input_dim, "hidden": HIDDEN, "layers": LAYERS,
            "n_tasks": N_TASKS, "window": WINDOW, "stride": STRIDE,
            "dropout": DROPOUT, "weight_decay": WD, "input_noise": INPUT_NOISE_STD,
        },
        "train_students": TRAIN_IDS,
        "val_students": VAL_IDS,
        "final_metrics": final_metrics,
        "per_student": per_student,
        "history": history,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved results: {OUT_JSON}")
    print(f"\n{'='*65}")
    print(f"  TRAINING COMPLETE")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
