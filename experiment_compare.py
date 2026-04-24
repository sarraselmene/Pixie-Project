"""
experiment_compare.py
=====================
Dual-approach LSTM training experiment.

Trains the SAME BiLSTM architecture on two different ground truths:
  Approach 1: Rule-based attention scores (from score_behaviors.py)
  Approach 2: Scenario-derived annotations (from ground_truth_annotations.csv)

Compares both on held-out students to determine which produces
a better engagement predictor.

Prerequisites:
  python merge_datasets.py             -> all_7_students.csv
  python generate_ground_truth.py      -> ground_truth_annotations.csv

Usage:
  python experiment_compare.py
  python experiment_compare.py --epochs 60 --device cuda
"""

from __future__ import annotations
import argparse, json, os, sys, time, pickle
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

# Force unbuffered output for real-time progress monitoring
import functools
print = functools.partial(print, flush=True)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except ImportError:
    print("[ERROR] PyTorch not found.  pip install torch"); sys.exit(1)
try:
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.metrics import mean_absolute_error, r2_score
except ImportError:
    print("[ERROR] scikit-learn not found.  pip install scikit-learn"); sys.exit(1)



# ═════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════════════
WINDOW_SIZE  = 54
STRIDE       = 5
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2
DROPOUT      = 0.3
BATCH_SIZE   = 256
EPOCHS       = 50
LR           = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE     = 8

NUM_COLS  = ["gaze_stability", "eye_head_divergence", "expressiveness_score", "disp_score"]
BOOL_COLS = ["genuine_smile", "fatigue_indicator", "yawning", "talking_flag", "hand_raised"]
CAT_COLS  = ["pose_label", "gaze_h_label", "gaze_v_label", "posture", "context"]

# 5 train, 2 held-out (neurotypical + social drift)
TRAIN_STUDENTS = ["student_A", "student_B", "student_V1", "student_V2", "student_V3"]
VAL_STUDENTS   = ["student_C", "student_V4"]

MERGED_CSV   = "all_7_students.csv"
GT_CSV       = "ground_truth_annotations.csv"


# ═════════════════════════════════════════════════════════════════════════════
# DEVICE
# ═════════════════════════════════════════════════════════════════════════════
def get_device(requested: Optional[str] = None) -> torch.device:
    if requested:
        if requested == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if requested == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if requested == "cpu":
            return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ═════════════════════════════════════════════════════════════════════════════
# PREPROCESSOR (same as train_lstm.py — proven solid)
# ═════════════════════════════════════════════════════════════════════════════
class Preprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.encoders: Dict[str, LabelEncoder] = {}
        self.input_dim: int = 0

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        num = self.scaler.fit_transform(df[NUM_COLS].astype(np.float32))
        boo = df[BOOL_COLS].astype(np.float32).values
        cat = self._fit_cat(df)
        X = np.concatenate([num, boo, cat], axis=1).astype(np.float32)
        self.input_dim = X.shape[1]
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        num = self.scaler.transform(df[NUM_COLS].astype(np.float32))
        boo = df[BOOL_COLS].astype(np.float32).values
        cat = self._transform_cat(df)
        return np.concatenate([num, boo, cat], axis=1).astype(np.float32)

    def _fit_cat(self, df):
        parts = []
        for col in CAT_COLS:
            le = LabelEncoder()
            le.fit(df[col])
            self.encoders[col] = le
            idx = le.transform(df[col])
            parts.append(np.eye(len(le.classes_), dtype=np.float32)[idx])
        return np.concatenate(parts, axis=1)

    def _transform_cat(self, df):
        parts = []
        for col in CAT_COLS:
            le = self.encoders[col]
            safe = df[col].apply(lambda v: v if v in le.classes_ else le.classes_[0])
            idx = le.transform(safe)
            parts.append(np.eye(len(le.classes_), dtype=np.float32)[idx])
        return np.concatenate(parts, axis=1)


# ═════════════════════════════════════════════════════════════════════════════
# DATASET
# ═════════════════════════════════════════════════════════════════════════════
class WindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, ids: np.ndarray,
                 window: int = WINDOW_SIZE, stride: int = STRIDE):
        self.seqs: List[np.ndarray] = []
        self.targets: List[float] = []
        for sid in np.unique(ids):
            mask = ids == sid
            Xs, ys = X[mask], y[mask]
            for s in range(0, len(Xs) - window + 1, stride):
                self.seqs.append(Xs[s:s + window])
                self.targets.append(float(np.mean(ys[s:s + window])))

    def __len__(self): return len(self.seqs)
    def __getitem__(self, i):
        return torch.from_numpy(self.seqs[i]), torch.tensor(self.targets[i], dtype=torch.float32)


# ═════════════════════════════════════════════════════════════════════════════
# MODEL (same PixieBiLSTM architecture — proven solid)
# ═════════════════════════════════════════════════════════════════════════════
class BiLSTM(nn.Module):
    def __init__(self, input_dim=26, hidden=HIDDEN_SIZE, layers=NUM_LAYERS, drop=DROPOUT):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.lstm = nn.LSTM(hidden, hidden, layers, batch_first=True,
                            bidirectional=True, dropout=drop if layers > 1 else 0.0)
        out_dim = hidden * 2
        self.attn = nn.Sequential(nn.Linear(out_dim, 32), nn.Tanh(), nn.Linear(32, 1))
        self.head = nn.Sequential(
            nn.LayerNorm(out_dim), nn.Linear(out_dim, 32), nn.GELU(),
            nn.Dropout(drop), nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, x):
        x = self.proj(x)
        out, _ = self.lstm(x)
        w = torch.softmax(self.attn(out), dim=1)
        ctx = (w * out).sum(dim=1)
        return self.head(ctx).squeeze(-1), w.squeeze(-1)


# ═════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ═════════════════════════════════════════════════════════════════════════════
def train_model(model, train_loader, val_loader, device, epochs, patience, lr, tag=""):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.5, patience=3)
    crit = nn.MSELoss()
    best_loss, no_imp = float("inf"), 0
    best_state = None
    history = {"train_loss": [], "val_loss": [], "val_mae": [], "val_r2": []}

    for ep in range(1, epochs + 1):
        # Train
        model.train()
        t_loss = 0.0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            p, _ = model(Xb)
            loss = crit(p, yb)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            t_loss += loss.item() * len(yb)

        # Val
        model.eval()
        v_loss, preds, targs = 0.0, [], []
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                p, _ = model(Xb)
                v_loss += crit(p, yb).item() * len(yb)
                preds.extend(p.cpu().tolist())
                targs.extend(yb.cpu().tolist())

        t_loss /= max(len(train_loader.dataset), 1)
        v_loss /= max(len(val_loader.dataset), 1)
        v_mae = mean_absolute_error(targs, preds)
        v_r2 = r2_score(targs, preds) if len(set(targs)) > 1 else 0.0
        sched.step(v_loss)

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["val_mae"].append(v_mae)
        history["val_r2"].append(v_r2)

        mark = ""
        if v_loss < best_loss:
            best_loss = v_loss
            no_imp = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            mark = " *"
        else:
            no_imp += 1

        if ep % 5 == 0 or ep == 1 or mark:
            print(f"  [{tag}] Ep {ep:>3}  train={t_loss:.5f}  "
                  f"val={v_loss:.5f}  mae={v_mae:.4f}  r2={v_r2:.3f}{mark}")

        if no_imp >= patience:
            print(f"  [{tag}] Early stop at epoch {ep}")
            break

    model.load_state_dict(best_state)
    return model, history


# ═════════════════════════════════════════════════════════════════════════════
# PER-STUDENT EVALUATION
# ═════════════════════════════════════════════════════════════════════════════
def evaluate_per_student(model, X_all, y_all, ids_all, contexts_all, device, tag=""):
    model.eval()
    results = {}
    for sid in np.unique(ids_all):
        mask = ids_all == sid
        Xs, ys = X_all[mask], y_all[mask]
        ds = WindowDataset(Xs, ys, np.array([sid] * len(Xs)))
        if len(ds) == 0:
            continue
        loader = DataLoader(ds, batch_size=256, shuffle=False)
        preds, targs = [], []
        with torch.no_grad():
            for Xb, yb in loader:
                p, _ = model(Xb.to(device))
                preds.extend(p.cpu().tolist())
                targs.extend(yb.tolist())
        mae = mean_absolute_error(targs, preds)
        r2 = r2_score(targs, preds) if len(set(targs)) > 1 else 0.0
        results[sid] = {"mae": mae, "r2": r2, "mean_pred": np.mean(preds), "mean_true": np.mean(targs)}
    return results


# ═════════════════════════════════════════════════════════════════════════════
# MAIN EXPERIMENT
# ═════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Dual LSTM experiment")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"])
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers (use 4-8 on Linux/fast machines)")
    args = parser.parse_args()

    print("=" * 65)
    print("  DUAL-APPROACH LSTM EXPERIMENT")
    print("  Comparing: Rule-Based GT vs Scenario-Annotated GT")
    print("=" * 65)

    device = get_device(args.device)
    print(f"\nDevice: {device}")

    # ── 1. Load data ──────────────────────────────────────────────────────
    print(f"\n[1/5] Loading data ...")
    df = pd.read_csv(MERGED_CSV)
    gt = pd.read_csv(GT_CSV)
    print(f"  Features: {len(df):,} rows")
    print(f"  GT annotations: {len(gt):,} rows")

    # ── 2. Compute rule-based attention (vectorized for speed) ──────────
    print("\n[2/5] Computing rule-based attention scores (vectorized) ...")

    d = df.copy()
    # Primitives
    d["HU"]   = d["pose_label"].str.contains("Up", na=False).astype(float)
    d["HD"]   = d["pose_label"].str.contains("Down", na=False).astype(float)
    d["GC"]   = (d["gaze_h_label"] == "Center").astype(float)
    d["GL"]   = (d["gaze_v_label"] == "Level").astype(float)
    d["GD"]   = (d["gaze_v_label"] == "Down").astype(float)
    d["LR_f"] = d["gaze_h_label"].isin(["Left", "Right"]).astype(float)
    d["SL"]   = (d["tilt_label"] != "No-Tilt").astype(float)
    d["Talk"] = d["talking_flag"].astype(float)
    disp = d["disp_score"].clip(0, 1)

    # Sub-components
    gs  = d["gaze_stability"].fillna(0).clip(0, 1)
    ehd = d["eye_head_divergence"].fillna(0).clip(0, 1)
    G   = (gs * (1 - ehd)).clip(0, 1)

    # Compute attention per context (vectorized, no apply)
    lec = d["context"] == "lecture"
    wfb = d["context"] == "writing from board"
    grp = d["context"] == "group work"
    tl  = d["context"] == "teacher left"

    attn = pd.Series(0.5, index=d.index, dtype=float)
    attn[lec] = (0.50*G[lec] + 0.15*d["HU"][lec] + 0.10*d["HD"][lec]
                 + 0.15*d["GC"][lec] + 0.10*d["GL"][lec]
                 - 0.10*d["SL"][lec] - 0.15*disp[lec])
    attn[wfb] = (0.50*G[wfb] + 0.35*d["HU"][wfb] + 0.20*d["GC"][wfb]
                 + 0.15*d["GL"][wfb] - 0.20*d["GD"][wfb]
                 - 0.10*d["SL"][wfb] - 0.15*disp[wfb])
    attn[grp] = (0.50*G[grp] + 0.20*d["HU"][grp] + 0.10*d["GC"][grp]
                 + 0.10*d["GL"][grp] + 0.15*d["Talk"][grp]
                 + 0.15*d["LR_f"][grp] - 0.10*d["SL"][grp] - 0.15*disp[grp])
    attn[tl]  = 0.5  # teacher left = no rule-based attention defined

    rule_labels_unsorted = attn.clip(0, 1).values.astype(np.float32)
    print(f"  Rule-based attention computed. mean={rule_labels_unsorted.mean():.4f}")

    # ── 3. Merge scenario annotations ─────────────────────────────────────
    print("[3/5] Loading scenario annotations ...")
    # Both CSVs are ordered by (student, context, frame_within_context).
    # The frame_ids don't match (merged CSV has global IDs, GT has per-context 0-8999).
    # Align positionally: sort both by (persistent_id, context, frame_id) and assign.
    sort_cols = ["persistent_id", "context", "frame_id"]
    df_sorted = df.sort_values(sort_cols).reset_index(drop=True)
    gt_sorted = gt.sort_values(sort_cols).reset_index(drop=True)
    # Verify alignment
    assert (df_sorted["persistent_id"].values == gt_sorted["persistent_id"].values).all(), \
        "Student ID mismatch after sorting!"
    assert (df_sorted["context"].values == gt_sorted["context"].values).all(), \
        "Context mismatch after sorting!"
    # Reorder df to sorted order and keep labels aligned
    # rule_labels_unsorted is still in original df order — reorder via sort_idx
    sort_idx = df.sort_values(sort_cols).index.values
    df = df_sorted
    rule_labels = rule_labels_unsorted[sort_idx]
    scenario_labels = gt_sorted["attention_gt"].values.astype(np.float32)
    assert not np.isnan(scenario_labels).any(), "NaN in scenario labels!"

    # Quick comparison: how different are the two GTs?
    print("\n  Ground Truth Comparison (mean attention per student):")
    print(f"  {'Student':>12s}  {'Rules':>8s}  {'Scenario':>8s}  {'Gap':>8s}")
    print(f"  {'-'*12}  {'-'*8}  {'-'*8}  {'-'*8}")
    for sid in sorted(df["persistent_id"].unique()):
        mask = df["persistent_id"].values == sid
        r_mean = rule_labels[mask].mean()
        s_mean = scenario_labels[mask].mean()
        gap = abs(r_mean - s_mean)
        flag = " <<<" if gap > 0.15 else ""
        print(f"  {sid:>12s}  {r_mean:>8.3f}  {s_mean:>8.3f}  {gap:>8.3f}{flag}")

    # ── 4. Preprocess features ────────────────────────────────────────────
    print("\n[4/5] Preprocessing features ...")
    prep = Preprocessor()

    train_mask = df["persistent_id"].isin(TRAIN_STUDENTS).values
    val_mask = df["persistent_id"].isin(VAL_STUDENTS).values

    df_train = df[train_mask].reset_index(drop=True)
    df_val = df[val_mask].reset_index(drop=True)

    X_train = prep.fit_transform(df_train)
    X_val = prep.transform(df_val)
    print(f"  Input dim: {prep.input_dim}")
    print(f"  Train: {len(X_train):,} frames ({TRAIN_STUDENTS})")
    print(f"  Val:   {len(X_val):,} frames ({VAL_STUDENTS})")

    train_ids = df_train["persistent_id"].values
    val_ids = df_val["persistent_id"].values

    # ── 5. Train both approaches ──────────────────────────────────────────
    print("\n[5/5] Training both approaches ...\n")

    results = {}

    for approach, label_name, all_labels in [
        ("RULES", "Rule-Based GT", rule_labels),
        ("SCENARIO", "Scenario GT", scenario_labels),
    ]:
        print(f"\n{'='*60}")
        print(f"  APPROACH: {label_name}")
        print(f"{'='*60}\n")

        y_train = all_labels[train_mask]
        y_val = all_labels[val_mask]

        train_ds = WindowDataset(X_train, y_train, train_ids)
        val_ds = WindowDataset(X_val, y_val, val_ids)
        print(f"  Train windows: {len(train_ds):,}  Val windows: {len(val_ds):,}")

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=args.workers)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=args.workers)

        model = BiLSTM(input_dim=prep.input_dim)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Model params: {n_params:,}\n")

        model, history = train_model(
            model, train_loader, val_loader, device,
            epochs=args.epochs, patience=PATIENCE, lr=args.lr, tag=approach
        )

        # Per-student eval
        per_student = evaluate_per_student(
            model, X_val, y_val, val_ids,
            df_val["context"].values, device, tag=approach
        )

        results[approach] = {
            "history": history,
            "per_student": per_student,
            "best_val_loss": min(history["val_loss"]),
            "best_val_mae": min(history["val_mae"]),
            "best_val_r2": max(history["val_r2"]),
        }

        # Save model
        out_path = f"lstm_{approach.lower()}.pth"
        torch.save(model.state_dict(), out_path)
        print(f"\n  Saved: {out_path}")

    # ── COMPARISON REPORT ─────────────────────────────────────────────────
    print("\n")
    print("=" * 65)
    print("  COMPARISON REPORT")
    print("=" * 65)

    print(f"\n  {'Metric':<25s}  {'Rules':>10s}  {'Scenario':>10s}  {'Winner':>10s}")
    print(f"  {'-'*25}  {'-'*10}  {'-'*10}  {'-'*10}")

    r = results["RULES"]
    s = results["SCENARIO"]

    metrics = [
        ("Best Val Loss", r["best_val_loss"], s["best_val_loss"], "lower"),
        ("Best Val MAE", r["best_val_mae"], s["best_val_mae"], "lower"),
        ("Best Val R2", r["best_val_r2"], s["best_val_r2"], "higher"),
    ]

    for name, rv, sv, direction in metrics:
        if direction == "lower":
            winner = "RULES" if rv < sv else "SCENARIO"
        else:
            winner = "RULES" if rv > sv else "SCENARIO"
        print(f"  {name:<25s}  {rv:>10.4f}  {sv:>10.4f}  {winner:>10s}")

    print(f"\n  Per-Student Results (Val Set):")
    print(f"  {'Student':<15s}  {'Rules MAE':>10s}  {'Scenario MAE':>10s}  {'Winner':>10s}")
    print(f"  {'-'*15}  {'-'*10}  {'-'*10}  {'-'*10}")

    for sid in VAL_STUDENTS:
        r_mae = r["per_student"].get(sid, {}).get("mae", float("nan"))
        s_mae = s["per_student"].get(sid, {}).get("mae", float("nan"))
        winner = "RULES" if r_mae < s_mae else "SCENARIO"
        print(f"  {sid:<15s}  {r_mae:>10.4f}  {s_mae:>10.4f}  {winner:>10s}")

    # Save full results
    report = {
        "train_students": TRAIN_STUDENTS,
        "val_students": VAL_STUDENTS,
        "rules": {
            "best_val_loss": r["best_val_loss"],
            "best_val_mae": r["best_val_mae"],
            "best_val_r2": r["best_val_r2"],
            "per_student": {k: v for k, v in r["per_student"].items()},
            "history": r["history"],
        },
        "scenario": {
            "best_val_loss": s["best_val_loss"],
            "best_val_mae": s["best_val_mae"],
            "best_val_r2": s["best_val_r2"],
            "per_student": {k: v for k, v in s["per_student"].items()},
            "history": s["history"],
        },
    }
    with open("experiment_results.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Full results saved: experiment_results.json")
    print(f"\n{'='*65}")
    print(f"  EXPERIMENT COMPLETE")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
