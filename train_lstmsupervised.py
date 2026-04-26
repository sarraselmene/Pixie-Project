"""
train_lstm.py 
=============
Pixie — Bidirectional LSTM Engagement Score Predictor
======================================================

Data: all_raw_clean_labels.csv
  - 108 000 frames  ·  3 students × 36 000 frames each
  - Perfectly sequential, zero NaN

Feature pipeline  (26 input dims):
  Numerical (4)   : gaze_stability, eye_head_divergence,
                    expressiveness_score, disp_score
  Boolean   (5)   : genuine_smile, fatigue_indicator, yawning,
                    talking_flag, hand_raised
  Categorical (17): pose_label(4) · gaze_h_label(3) · gaze_v_label(3)
                    posture(3) · context(4)  →  one-hot encoded
  NOTE: tilt_label is constant ("No-Tilt") across all rows — DROPPED.

Soft label (regression target ∈ [0, 1]):
  y = gaze_stability * 0.4 + expressiveness_score * 0.3
      + (1 - fatigue_indicator) * 0.3

Split:
  Train : student_A + student_B  (14 380 windows)
  Val   : student_C              ( 7 190 windows)
  (student_C held out entirely — tests generalisation to new faces)

Outputs:
  pixie_lstm_v1.pth   — model weights
  scaler.pkl          — fitted StandardScaler (numerical cols only)
  encoders.pkl        — fitted LabelEncoders + one-hot column order
  training_history.json

Usage:
  python train_lstm.py --csv all_raw_clean_labels.csv
  python train_lstm.py --csv all_raw_clean_labels.csv --epochs 60 --device mps
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── Torch ────────────────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except ImportError:
    print("[ERROR] PyTorch not found.  pip install torch")
    sys.exit(1)

# ── Sklearn ───────────────────────────────────────────────────────────────────
try:
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.metrics import mean_absolute_error, r2_score
except ImportError:
    print("[ERROR] scikit-learn not found.  pip install scikit-learn")
    sys.exit(1)


# ═════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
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
PATIENCE     = 8     # early stopping patience

# Feature columns — exact names as they appear in the CSV
NUM_COLS  = [
    "gaze_stability",
    "eye_head_divergence",
    "expressiveness_score",
    "disp_score",
]
BOOL_COLS = [
    "genuine_smile",
    "fatigue_indicator",
    "yawning",
    "talking_flag",
    "hand_raised",
]
CAT_COLS  = [
    "pose_label",       # 4 values: Down, Up, Up-Left, Up-Right
    "gaze_h_label",     # 3 values: Center, Left, Right
    "gaze_v_label",     # 3 values: Down, Level, Up
    "posture",          # 3 values: sitting, slouching, standing
    "context",          # 4 values: group work, lecture, teacher left, writing from board
]
# tilt_label is DROPPED (constant "No-Tilt" across all 108 000 rows)

TRAIN_STUDENTS = ["student_A", "student_B"]
VAL_STUDENT    = "student_C"

MODEL_OUT    = "pixie_lstm_v1.pth"
SCALER_OUT   = "scaler.pkl"
ENCODERS_OUT = "encoders.pkl"
HISTORY_OUT  = "training_history.json"


# ═════════════════════════════════════════════════════════════════════════════
# DEVICE SELECTION
# ═════════════════════════════════════════════════════════════════════════════

def get_device(requested: Optional[str] = None) -> torch.device:
    """
    Auto-select device with priority: requested > MPS > CUDA > CPU.
    MPS = Apple Silicon Metal Performance Shaders.
    """
    if requested:
        if requested == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if requested == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if requested == "cpu":
            return torch.device("cpu")
        print(f"[WARN] Requested device '{requested}' not available, auto-selecting.")

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ═════════════════════════════════════════════════════════════════════════════
# PREPROCESSING
# ═════════════════════════════════════════════════════════════════════════════

class PixiePreprocessor:
    """
    Fits and transforms all feature columns into a single float32 matrix.

    Fitted state (saved to encoders.pkl + scaler.pkl):
      - scaler      : StandardScaler for NUM_COLS
      - encoders    : dict {col: LabelEncoder}
      - ohe_columns : ordered list of one-hot column names (for alignment)
      - input_dim   : total feature dimension (verified = 26)
    """

    def __init__(self) -> None:
        self.scaler: StandardScaler = StandardScaler()
        self.encoders: Dict[str, LabelEncoder] = {}
        self.ohe_columns: List[str] = []
        self.input_dim: int = 0

    # ── Fit + transform (training data) ──────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit on df, return float32 feature matrix (n_rows × input_dim)."""
        # 1. Numerical — fit StandardScaler
        num_arr = self.scaler.fit_transform(df[NUM_COLS].astype(np.float32))

        # 2. Boolean — cast to float32 (already 0/1 — no scaling needed)
        bool_arr = df[BOOL_COLS].astype(np.float32).values

        # 3. Categorical — LabelEncode → one-hot
        cat_arr, self.ohe_columns = self._fit_encode(df)

        X = np.concatenate([num_arr, bool_arr, cat_arr], axis=1).astype(np.float32)
        self.input_dim = X.shape[1]
        print(f"[Preprocessor] fit_transform → shape {X.shape}  "
              f"(num={num_arr.shape[1]} bool={bool_arr.shape[1]} "
              f"cat={cat_arr.shape[1]})")
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform df using already-fitted parameters."""
        num_arr = self.scaler.transform(df[NUM_COLS].astype(np.float32))
        bool_arr = df[BOOL_COLS].astype(np.float32).values
        cat_arr = self._transform_encode(df)
        return np.concatenate([num_arr, bool_arr, cat_arr], axis=1).astype(np.float32)

    # ── Categorical encoding helpers ──────────────────────────────────────────

    def _fit_encode(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        ohe_parts: List[np.ndarray] = []
        all_ohe_cols: List[str] = []

        for col in CAT_COLS:
            le = LabelEncoder()
            le.fit(df[col])
            self.encoders[col] = le
            indices = le.transform(df[col])
            n_classes = len(le.classes_)
            ohe = np.eye(n_classes, dtype=np.float32)[indices]
            col_names = [f"{col}__{cls}" for cls in le.classes_]
            ohe_parts.append(ohe)
            all_ohe_cols.extend(col_names)

        return np.concatenate(ohe_parts, axis=1), all_ohe_cols

    def _transform_encode(self, df: pd.DataFrame) -> np.ndarray:
        ohe_parts: List[np.ndarray] = []
        for col in CAT_COLS:
            le = self.encoders[col]
            # Handle unseen categories gracefully (map to index 0)
            safe_vals = df[col].apply(
                lambda v: v if v in le.classes_ else le.classes_[0]
            )
            indices = le.transform(safe_vals)
            n_classes = len(le.classes_)
            ohe = np.eye(n_classes, dtype=np.float32)[indices]
            ohe_parts.append(ohe)
        return np.concatenate(ohe_parts, axis=1)

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self, scaler_path: str, encoders_path: str) -> None:
        with open(scaler_path, "wb") as f:
            pickle.dump(self.scaler, f)
        with open(encoders_path, "wb") as f:
            pickle.dump({
                "encoders":   self.encoders,
                "ohe_columns": self.ohe_columns,
                "input_dim":  self.input_dim,
            }, f)
        print(f"[Preprocessor] Saved scaler → {scaler_path}")
        print(f"[Preprocessor] Saved encoders → {encoders_path}")

    @classmethod
    def load(cls, scaler_path: str, encoders_path: str) -> "PixiePreprocessor":
        obj = cls()
        with open(scaler_path, "rb") as f:
            obj.scaler = pickle.load(f)
        with open(encoders_path, "rb") as f:
            data = pickle.load(f)
        obj.encoders    = data["encoders"]
        obj.ohe_columns = data["ohe_columns"]
        obj.input_dim   = data["input_dim"]
        return obj


# ═════════════════════════════════════════════════════════════════════════════
# SOFT LABEL
# ═════════════════════════════════════════════════════════════════════════════

def compute_soft_label(df: pd.DataFrame) -> np.ndarray:
    """
    Engagement soft label ∈ [0, 1]:
      y = gaze_stability * 0.4
        + expressiveness_score * 0.3
        + (1 - fatigue_indicator) * 0.3
    """
    y = (
        df["gaze_stability"].values.astype(np.float32) * 0.4
        + df["expressiveness_score"].values.astype(np.float32) * 0.3
        + (1.0 - df["fatigue_indicator"].values.astype(np.float32)) * 0.3
    )
    return np.clip(y, 0.0, 1.0).astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# SLIDING WINDOW DATASET
# ═════════════════════════════════════════════════════════════════════════════

class EngagementWindowDataset(Dataset):
    """
    Sliding-window dataset.

    CRITICAL: windows are built PER student to prevent sequence bleeding
    (i.e. a window that spans the boundary between two students).

    Each sample:
      X : (WINDOW_SIZE, input_dim)  float32
      y : scalar float32  ← mean soft label over the window
    """

    def __init__(
        self,
        X_full: np.ndarray,          # (total_frames, input_dim)
        y_full: np.ndarray,          # (total_frames,)
        student_ids: np.ndarray,     # (total_frames,) — student name per row
        window: int = WINDOW_SIZE,
        stride: int = STRIDE,
    ) -> None:
        self.window = window
        self.stride = stride
        self.sequences: List[np.ndarray] = []
        self.targets:   List[float]       = []

        # Build windows per student (no bleeding)
        for student in np.unique(student_ids):
            mask = student_ids == student
            X_s  = X_full[mask]
            y_s  = y_full[mask]
            n    = len(X_s)

            for start in range(0, n - window + 1, stride):
                end = start + window
                self.sequences.append(X_s[start:end])          # (W, F)
                self.targets.append(float(np.mean(y_s[start:end])))

        print(f"[Dataset] {len(self.sequences)} windows  "
              f"(window={window}, stride={stride})")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        X = torch.from_numpy(self.sequences[idx])            # (W, F) float32
        y = torch.tensor(self.targets[idx], dtype=torch.float32)
        return X, y


# ═════════════════════════════════════════════════════════════════════════════
# MODEL
# ═════════════════════════════════════════════════════════════════════════════

class PixieBiLSTM(nn.Module):
    """
    Bidirectional LSTM engagement score regressor.

    Architecture:
        Input projection  : Linear(input_dim → hidden_size) + LayerNorm + GELU
        BiLSTM            : 2 layers, hidden=64, bidirectional, dropout=0.3
        Temporal attention: learned soft-attention over LSTM outputs
        FC head           : Linear(128 → 32) + GELU + Dropout + Linear(32 → 1) + Sigmoid

    Output: scalar ∈ [0, 1]  (engagement score)
    """

    def __init__(
        self,
        input_dim:   int   = 26,
        hidden_size: int   = HIDDEN_SIZE,
        num_layers:  int   = NUM_LAYERS,
        dropout:     float = DROPOUT,
    ) -> None:
        super(PixieBiLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # ── Input projection ─────────────────────────────────────────────────
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
        )

        # ── Bidirectional LSTM ────────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size  = hidden_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            bidirectional = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        lstm_out_dim = hidden_size * 2    # ×2 for bidirectional

        # ── Temporal attention ────────────────────────────────────────────────
        # Learns which frames in the window to focus on
        self.attn = nn.Sequential(
            nn.Linear(lstm_out_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        # ── Regression head ───────────────────────────────────────────────────
        self.head = nn.Sequential(
            nn.LayerNorm(lstm_out_dim),
            nn.Linear(lstm_out_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),               # output ∈ [0, 1]
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x : (batch, window, input_dim)
        Returns:
            score    : (batch,)    — engagement score ∈ [0, 1]
            attn_w   : (batch, window) — attention weights
        """
        # Input projection: (B, W, H)
        x = self.input_proj(x)

        # LSTM: (B, W, 2H)
        lstm_out, _ = self.lstm(x)

        # Attention: (B, W, 1) → softmax → (B, W, 1)
        attn_scores = self.attn(lstm_out)
        attn_w      = torch.softmax(attn_scores, dim=1)

        # Weighted context: (B, 2H)
        context = (attn_w * lstm_out).sum(dim=1)

        # Regression head: (B, 1) → squeeze → (B,)
        score = self.head(context).squeeze(-1)

        return score, attn_w.squeeze(-1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Inference-only forward. Returns scores, no grad."""
        with torch.no_grad():
            scores, _ = self.forward(x)
        return scores


# ═════════════════════════════════════════════════════════════════════════════
# TRAINER
# ═════════════════════════════════════════════════════════════════════════════

class PixieTrainer:
    """
    Training loop with:
      - MSELoss (regression on soft label)
      - AdamW optimizer + ReduceLROnPlateau scheduler
      - Early stopping on val_loss
      - Best model checkpoint
      - Full history saved to JSON
    """

    def __init__(
        self,
        model:        PixieBiLSTM,
        device:       torch.device,
        lr:           float = LR,
        weight_decay: float = WEIGHT_DECAY,
        patience:     int   = PATIENCE,
    ) -> None:
        self.model    = model.to(device)
        self.device   = device
        self.patience = patience

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=3
        )
        self.criterion = nn.MSELoss()
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [],
            "train_mae":  [], "val_mae":  [],
            "train_r2":   [], "val_r2":   [],
            "lr":         [],
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        epochs:       int = EPOCHS,
        model_out:    str = MODEL_OUT,
    ) -> None:
        best_val_loss = float("inf")
        no_improve    = 0

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"\n[Trainer] PixieBiLSTM  params={n_params:,}  device={self.device}")
        print(f"[Trainer] Train batches={len(train_loader)}  "
              f"Val batches={len(val_loader)}")
        print(f"[Trainer] Epochs={epochs}  LR={LR}  Patience={self.patience}\n")

        for epoch in range(1, epochs + 1):
            t0 = time.time()

            # ── Train ─────────────────────────────────────────────────────────
            tr_loss, tr_mae, tr_r2 = self._epoch(train_loader, train=True)

            # ── Validate ──────────────────────────────────────────────────────
            vl_loss, vl_mae, vl_r2 = self._epoch(val_loader,   train=False)

            self.scheduler.step(vl_loss)
            current_lr = self.optimizer.param_groups[0]["lr"]

            # ── Record ────────────────────────────────────────────────────────
            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(vl_loss)
            self.history["train_mae"].append(tr_mae)
            self.history["val_mae"].append(vl_mae)
            self.history["train_r2"].append(tr_r2)
            self.history["val_r2"].append(vl_r2)
            self.history["lr"].append(current_lr)

            elapsed = time.time() - t0
            tag = ""
            if vl_loss < best_val_loss:
                best_val_loss = vl_loss
                no_improve    = 0
                torch.save(self.model.state_dict(), model_out)
                tag = "  ✓ saved"
            else:
                no_improve += 1
                tag = f"  ({no_improve}/{self.patience})"

            print(
                f"  Ep {epoch:>3}/{epochs}  "
                f"train[loss={tr_loss:.5f} mae={tr_mae:.4f} r²={tr_r2:.3f}]  "
                f"val[loss={vl_loss:.5f} mae={vl_mae:.4f} r²={vl_r2:.3f}]  "
                f"lr={current_lr:.2e}  {elapsed:.1f}s{tag}"
            )

            if no_improve >= self.patience:
                print(f"\n[Trainer] Early stopping at epoch {epoch}.")
                break

        print(f"\n[Trainer] Best val_loss={best_val_loss:.5f}  → {model_out}")

    def _epoch(
        self,
        loader: DataLoader,
        train:  bool,
    ) -> Tuple[float, float, float]:
        self.model.train(train)
        total_loss  = 0.0
        all_preds:  List[float] = []
        all_targets: List[float] = []

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                preds, _ = self.model(X_batch)
                loss = self.criterion(preds, y_batch)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

                total_loss   += loss.item() * len(y_batch)
                all_preds    += preds.detach().cpu().tolist()
                all_targets  += y_batch.cpu().tolist()

        n    = len(all_targets)
        mse  = total_loss / max(n, 1)
        mae  = float(mean_absolute_error(all_targets, all_preds))
        r2   = float(r2_score(all_targets, all_preds))
        return mse, mae, r2


# ═════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING FUNCTION
# ═════════════════════════════════════════════════════════════════════════════

def train(args: argparse.Namespace) -> None:

    print("=" * 65)
    print("  Pixie — BiLSTM Engagement Training")
    print("=" * 65)

    # ── 1. Load CSV ───────────────────────────────────────────────────────────
    print(f"\n[1/6] Loading {args.csv} …")
    df = pd.read_csv(args.csv)
    print(f"      {len(df):,} rows  ·  {df['persistent_id'].nunique()} students")

    # ── 2. Compute soft label ─────────────────────────────────────────────────
    print("[2/6] Computing soft label …")
    df["soft_label"] = compute_soft_label(df)
    print(f"      mean={df['soft_label'].mean():.4f}  "
          f"std={df['soft_label'].std():.4f}  "
          f"min={df['soft_label'].min():.4f}  "
          f"max={df['soft_label'].max():.4f}")
    per_student = df.groupby("persistent_id")["soft_label"].mean()
    for sid, v in per_student.items():
        print(f"        {sid}: {v:.4f}")

    # ── 3. Split by student ───────────────────────────────────────────────────
    print(f"\n[3/6] Splitting — train: {TRAIN_STUDENTS}  val: [{VAL_STUDENT}]")
    df_train = df[df["persistent_id"].isin(TRAIN_STUDENTS)].reset_index(drop=True)
    df_val   = df[df["persistent_id"] == VAL_STUDENT].reset_index(drop=True)
    print(f"      train rows: {len(df_train):,}  val rows: {len(df_val):,}")

    # ── 4. Preprocess ─────────────────────────────────────────────────────────
    print("\n[4/6] Preprocessing features …")
    prep = PixiePreprocessor()
    X_train = prep.fit_transform(df_train)
    X_val   = prep.transform(df_val)
    y_train = compute_soft_label(df_train)
    y_val   = compute_soft_label(df_val)
    prep.save(args.scaler_out, args.encoders_out)

    assert X_train.shape[1] == 26, (
        f"Expected 26 features, got {X_train.shape[1]}"
    )

    # ── 5. Build datasets ─────────────────────────────────────────────────────
    print("\n[5/6] Building sliding-window datasets …")
    train_ds = EngagementWindowDataset(
        X_train,
        y_train,
        df_train["persistent_id"].values,
        window=args.window,
        stride=args.stride,
    )
    val_ds = EngagementWindowDataset(
        X_val,
        y_val,
        df_val["persistent_id"].values,
        window=args.window,
        stride=args.stride,
    )

    num_workers = 0    # 0 is safest for MPS + Windows; increase on Linux
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=False,
    )

    # ── 6. Train ──────────────────────────────────────────────────────────────
    print("\n[6/6] Training …")
    device = get_device(args.device)
    print(f"      Device: {device}")

    model   = PixieBiLSTM(input_dim=prep.input_dim)
    trainer = PixieTrainer(
        model, device,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
    )
    trainer.fit(train_loader, val_loader, epochs=args.epochs,
                model_out=args.model_out)

    # ── Save history ──────────────────────────────────────────────────────────
    with open(HISTORY_OUT, "w") as f:
        json.dump(trainer.history, f, indent=2)
    print(f"[Done] History → {HISTORY_OUT}")

    # ── Final evaluation ──────────────────────────────────────────────────────
    print("\n── Final evaluation on student_C ─────────────────────────────")
    model.load_state_dict(torch.load(args.model_out, map_location=device))
    model.eval()
    all_p, all_t = [], []
    with torch.no_grad():
        for X_b, y_b in val_loader:
            p = model.predict(X_b.to(device)).cpu().tolist()
            all_p.extend(p)
            all_t.extend(y_b.tolist())

    final_mae = mean_absolute_error(all_t, all_p)
    final_r2  = r2_score(all_t, all_p)
    print(f"  MAE = {final_mae:.4f}")
    print(f"  R²  = {final_r2:.4f}")
    print(f"\n  Saved:  {args.model_out}  ·  {args.scaler_out}  ·  {args.encoders_out}")


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pixie BiLSTM — engagement score training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # MacBook Pro (MPS)
  python train_lstm.py --csv all_raw_clean_labels.csv --device mps

  # NVIDIA GPU
  python train_lstm.py --csv all_raw_clean_labels.csv --device cuda

  # CPU
  python train_lstm.py --csv all_raw_clean_labels.csv --device cpu

  # Custom hyperparameters
  python train_lstm.py --csv all_raw_clean_labels.csv --epochs 80 --lr 5e-4
        """
    )
    p.add_argument("--csv",          default="all_raw_clean_labels.csv")
    p.add_argument("--device",       default=None,
                   choices=["mps", "cuda", "cpu"],
                   help="Force device (default: auto-detect MPS > CUDA > CPU)")
    p.add_argument("--model_out",    default=MODEL_OUT)
    p.add_argument("--scaler_out",   default=SCALER_OUT)
    p.add_argument("--encoders_out", default=ENCODERS_OUT)
    p.add_argument("--window",       type=int,   default=WINDOW_SIZE)
    p.add_argument("--stride",       type=int,   default=STRIDE)
    p.add_argument("--batch_size",   type=int,   default=BATCH_SIZE)
    p.add_argument("--epochs",       type=int,   default=EPOCHS)
    p.add_argument("--lr",           type=float, default=LR)
    p.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    p.add_argument("--patience",     type=int,   default=PATIENCE)
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
