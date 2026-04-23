"""
score_behaviors.py
==================
Reads all_raw_clean_labels.csv and computes all 8 behavioral metrics:

  1. Attention Score        (frame-level, context-adjusted)
  2. On-Task / Off-Task     (15s window, context-adjusted)
  3. Off-Task frame-level   (frame-level penalty formula)
  4. Social Interaction     (15s window, context-weighted)
  5. Physical Activity      (15s window, context-normalized)
  6. Impulsivity Proxy      (15s window, label-change rates)
  7. Transition Score       (15s window, state-flip counting)
  8. Enhanced Fatigue       (frame-level, AU + posture + gaze)

Output:
  behavioral_scores_15s.csv   — one row per (student, context, 15s window)
  behavioral_scores_frame.csv — one row per frame with frame-level signals

Usage:
  python score_behaviors.py
"""

import pandas as pd
import numpy as np
import os
import time

# ─────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────
INPUT_CSV    = "all_raw_clean_labels.csv"
OUTPUT_15S   = "behavioral_scores_15s.csv"
OUTPUT_FRAME = "behavioral_scores_frame.csv"

FPS           = 15
WINDOW_FRAMES = FPS * 15       # 225 frames = 15 seconds
MIN_FRAMES    = 50             # minimum frames for a partial window

ONTASK_THRESH = 0.55           # OnTask_label = 1 if score >= this

# Attention-state threshold per context (for transition scoring)
ATTN_THETA = {
    "lecture":            0.55,
    "writing from board": 0.60,
    "group work":         0.50,
    "teacher left":       0.50,
}

# Social weights per context
SOCIAL_WEIGHTS = {
    "lecture":            {"Talk": 0.55, "Smile": 0.15, "LR": 0.10, "Hand": 0.20},
    "writing from board": {"Talk": 0.70, "Smile": 0.10, "LR": 0.10, "Hand": 0.10},
    "group work":         {"Talk": 0.50, "Smile": 0.15, "LR": 0.25, "Hand": 0.10},
    "teacher left":       {"Talk": 0.50, "Smile": 0.15, "LR": 0.25, "Hand": 0.10},
}


# ─────────────────────────────────────────────────
# STEP 0 — BINARY PRIMITIVES
# ─────────────────────────────────────────────────

def compute_primitives(df):
    """Add all binary 0/1 primitives from raw label columns."""
    df["HU"]    = df["pose_label"].str.contains("Up",   na=False).astype(float)
    df["HD"]    = df["pose_label"].str.contains("Down", na=False).astype(float)
    df["GC"]    = (df["gaze_h_label"] == "Center").astype(float)
    df["GL"]    = (df["gaze_v_label"] == "Level").astype(float)
    df["GD"]    = (df["gaze_v_label"] == "Down").astype(float)
    df["GU"]    = (df["gaze_v_label"] == "Up").astype(float)
    df["LR"]    = df["gaze_h_label"].isin(["Left", "Right"]).astype(float)
    df["SL"]    = (df["tilt_label"] != "No-Tilt").astype(float)
    df["Stand"]  = (df["posture"] == "standing").astype(float)
    df["Slouch"] = (df["posture"] == "slouching").astype(float)
    df["Talk"]   = df["talking_flag"].astype(float)
    df["Smile"]  = df["genuine_smile"].astype(float)
    df["Hand"]   = (df["hand_raised"] > 0).astype(float)
    df["Yawn"]   = df["yawning"].astype(float)
    df["FatigueAU"]  = df["fatigue_indicator"].astype(float)
    df["LeaveSeat"]  = ((df["Stand"] == 1) & (df["Hand"] == 0)).astype(float)
    df["not_disc"]   = (df["context"] != "group work").astype(float)
    df["gaze_low"]   = (df["gaze_stability"] < 0.50).astype(float)
    return df


# ─────────────────────────────────────────────────
# STEP 1 — SUB-COMPONENTS
# ─────────────────────────────────────────────────

def compute_sub_components(df):
    """GazeQuality G, Stability S, Context Gaze G_ctx, Head Appropriateness H."""
    gs  = df["gaze_stability"].fillna(0).clip(0, 1)
    ehd = df["eye_head_divergence"].fillna(0).clip(0, 1)

    # G: GazeQuality = gaze_stability * (1 - eye_head_divergence)
    df["G"] = (gs * (1 - ehd)).clip(0, 1)

    # S: Stability = 0.70*gaze_stability + 0.30*(1 - eye_head_divergence)
    df["S"] = (0.70 * gs + 0.30 * (1 - ehd)).clip(0, 1)

    # E: Micro-engagement
    df["E"] = df["expressiveness_score"].fillna(0).clip(0, 1)

    # G_ctx: Context-adjusted gaze alignment (binary)
    def _g_ctx(row):
        ctx, gh, gv = row["context"], row["gaze_h_label"], row["gaze_v_label"]
        if ctx == "lecture":
            return 1.0 if (gh == "Center" and gv in ("Level", "Down")) else 0.0
        elif ctx == "writing from board":
            return 1.0 if (gh == "Center" and gv in ("Up", "Level")) else 0.0
        elif ctx == "group work":
            return 1.0 if gv == "Level" else 0.0
        elif ctx == "teacher left":
            return 1.0 if gv != "Down" else 0.0
        return 0.0
    df["G_ctx"] = df.apply(_g_ctx, axis=1)

    # H: Head pose appropriateness (binary)
    def _h(row):
        ctx, label = row["context"], str(row["pose_label"])
        if ctx == "lecture":
            return 1.0 if any(x in label for x in ("Up", "Down", "Center")) else 0.0
        elif ctx == "writing from board":
            return 1.0 if ("Up" in label or label == "Center") else 0.0
        elif ctx == "group work":
            return 0.0 if label == "Missing" else 1.0
        elif ctx == "teacher left":
            return 0.0 if "Down" in label else 1.0
        return 0.0
    df["H"] = df.apply(_h, axis=1)

    return df


# ─────────────────────────────────────────────────
# METRIC 1 — ATTENTION SCORE A (frame-level)
# ─────────────────────────────────────────────────

def compute_attention(df):
    """Context-adjusted attention per frame."""
    def _attn(row):
        ctx  = row["context"]
        G, S, E = row["G"], row["S"], row["E"]
        HU, HD  = row["HU"], row["HD"]
        GC, GL, GD = row["GC"], row["GL"], row["GD"]
        LR, SL  = row["LR"], row["SL"]
        Talk    = row["Talk"]
        G_ctx   = row["G_ctx"]
        disp    = min(row["disp_score"], 1.0)

        if ctx == "lecture":
            A = (0.50*G + 0.15*HU + 0.10*HD + 0.15*GC + 0.10*GL
                 - 0.10*SL - 0.15*disp)
        elif ctx == "writing from board":
            A = (0.50*G + 0.35*HU + 0.20*GC + 0.15*GL
                 - 0.20*GD - 0.10*SL - 0.15*disp)
        elif ctx == "group work":
            A = (0.50*G + 0.20*HU + 0.10*GC + 0.10*GL
                 + 0.15*Talk + 0.15*LR - 0.10*SL - 0.15*disp)
        elif ctx == "teacher left":
            A = np.nan
        else:
            A = 0.5
        return float(np.clip(A, 0.0, 1.0))

    df["attention_frame"] = df.apply(_attn, axis=1)
    return df


# ─────────────────────────────────────────────────
# METRIC 3 — OFF-TASK FRAME-LEVEL
# ─────────────────────────────────────────────────

def compute_offtask_frame(df):
    """Frame-level off-task = f(1-A, disp, LeaveSeat, Talk outside group)."""
    A    = df["attention_frame"]
    disp = df["disp_score"].clip(0, 1)
    LS   = df["LeaveSeat"]
    Talk = df["Talk"]
    nd   = df["not_disc"]

    df["offtask_frame"] = (0.55*(1 - A) + 0.20*disp + 0.15*LS + 0.10*Talk*nd).clip(0, 1)
    df["ontask_frame"]  = 1.0 - df["offtask_frame"]
    return df


# ─────────────────────────────────────────────────
# METRIC 4 — SOCIAL (frame-level, context-weighted)
# ─────────────────────────────────────────────────

def compute_social_frame(df):
    """Per-frame social score with context-specific weights."""
    def _social(row):
        w = SOCIAL_WEIGHTS.get(row["context"],
            {"Talk": 0.45, "Smile": 0.20, "LR": 0.25, "Hand": 0.10})
        s = (w["Talk"]*row["Talk"] + w["Smile"]*row["Smile"]
             + w["LR"]*row["LR"] + w["Hand"]*row["Hand"])
        return float(np.clip(s, 0.0, 1.0))
    df["social_frame"] = df.apply(_social, axis=1)
    return df


# ─────────────────────────────────────────────────
# METRIC 5 — PHYSICAL ACTIVITY (context-normalized)
# ─────────────────────────────────────────────────

def compute_physical_frame(df):
    """Frame-level physical activity, disp normalized by context p95."""
    p95 = df.groupby("context")["disp_score"].transform(
        lambda x: np.percentile(x.dropna(), 95) if len(x.dropna()) > 0 else 1.0
    ).clip(lower=1e-6)
    move = (df["disp_score"] / p95).clip(0, 1)
    df["phys_frame"] = (0.65 * move + 0.35 * df["Stand"]).clip(0, 1)
    return df


# ─────────────────────────────────────────────────
# METRIC 8 — ENHANCED FATIGUE (frame-level)
# ─────────────────────────────────────────────────

def compute_fatigue_frame(df):
    """FatiguePlus = base(AU+yawn+HD+SL) enhanced with gaze_low + slouch."""
    base = (0.70*df["FatigueAU"] + 0.20*df["Yawn"]
            + 0.05*df["HD"] + 0.05*df["SL"]).clip(0, 1)
    df["fatigue_plus"] = (0.75*base + 0.10*df["gaze_low"] + 0.15*df["Slouch"]).clip(0, 1)
    return df


# ─────────────────────────────────────────────────
# FLIP & ROLLING (for transition)
# ─────────────────────────────────────────────────

def compute_flip_and_rolling(df):
    """Head-state flip and 15s rolling attention mean."""
    df["head_state"] = (df["HU"] > 0.5).astype(int)
    df["Flip"] = df.groupby("persistent_id")["head_state"].transform(
        lambda x: (x != x.shift(1)).astype(float)
    ).fillna(0)

    df["A_rolling15"] = df.groupby("persistent_id")["attention_frame"].transform(
        lambda x: x.rolling(WINDOW_FRAMES, min_periods=1).mean()
    )
    df["A_rolling_diff"] = df.groupby("persistent_id")["A_rolling15"].transform(
        lambda x: x.diff().abs().fillna(0)
    )

    # Frame-level transition
    df["transition_frame"] = (
        0.65 * df["A_rolling_diff"]
        + 0.20 * df["Flip"]
        + 0.15 * df["LeaveSeat"]
    ).clip(0, 1)

    return df


# ─────────────────────────────────────────────────
# 15-SECOND WINDOW AGGREGATION
# ─────────────────────────────────────────────────

def aggregate_window(group, ctx):
    """Aggregate all frame-level scores into one 15s window row."""
    n = len(group)
    if n < MIN_FRAMES:
        return None

    theta = ATTN_THETA.get(ctx, 0.55)

    # --- Core aggregations ---
    A15 = group["attention_frame"].mean()
    F15 = group["fatigue_plus"].mean()
    P15 = (group["posture"] != "sitting").mean()
    D15 = (group["gaze_v_label"] == "Down").mean()

    # Context-adjusted down penalty
    if ctx == "lecture":
        DownPenalty = max(0, D15 - 0.60)
    elif ctx == "writing from board":
        DownPenalty = D15
    elif ctx == "group work":
        DownPenalty = max(0, D15 - 0.40)
    else:
        DownPenalty = D15

    # Transition15: attention-state flip rate
    att_states = (group["attention_frame"] >= theta).astype(int).values
    n_changes  = int(np.sum(np.diff(att_states) != 0))
    T15        = n_changes / max(n - 1, 1)

    # LeaveSeat15 flag
    mean_stand = group["Stand"].mean()
    mean_hand  = group["Hand"].mean()
    LeaveSeat15 = 1 if (mean_stand > 0.60 and mean_hand < 0.05) else 0

    # --- Metric 2: On-Task ---
    if ctx == "teacher left" or np.isnan(A15):
        OnTask15 = np.nan
        OffTask15 = np.nan
        OnTaskLabel = np.nan
    else:
        OnTask15 = float(np.clip(
            A15 - 0.60*F15 - 0.30*P15 - 0.40*DownPenalty - 0.20*T15 - 0.15*LeaveSeat15,
            0.0, 1.0))
        OffTask15 = 1.0 - OnTask15
        OnTaskLabel = int(OnTask15 >= ONTASK_THRESH)

    # --- Metric 5: Physical ---
    Phys15 = group["phys_frame"].mean()

    # --- Metric 6: Impulsivity ---
    def change_rate(col):
        vals = group[col].values
        if len(vals) < 2:
            return 0.0
        return np.sum(vals[1:] != vals[:-1]) / (len(vals) - 1)

    chg_gh  = change_rate("gaze_h_label")
    chg_gv  = change_rate("gaze_v_label")
    chg_pos = change_rate("pose_label")
    chg_pst = change_rate("posture")
    Switch15 = float(np.clip(
        0.35*chg_gh + 0.25*chg_gv + 0.25*chg_pos + 0.15*chg_pst, 0, 1))

    imp_weights = {
        "lecture":            (0.75, 0.25),
        "writing from board": (0.65, 0.35),
        "group work":         (0.45, 0.55),
        "teacher left":       (0.60, 0.40),
    }
    ws, wp = imp_weights.get(ctx, (0.65, 0.35))
    Impulsivity15 = float(np.clip(ws*Switch15 + wp*Phys15, 0, 1))

    # --- Metric 4: Social ---
    Social15 = group["social_frame"].mean()

    # --- Metric 8: Fatigue ---
    Fatigue15 = F15

    return {
        "window_start_frame": int(group["frame_id"].iloc[0]),
        "window_end_frame":   int(group["frame_id"].iloc[-1]),
        "window_start_sec":   round(int(group["frame_id"].iloc[0]) / FPS, 1),
        "n_frames":           n,
        "attention_score":    round(A15, 4) if not np.isnan(A15) else np.nan,
        "ontask_score":       round(OnTask15, 4) if not np.isnan(OnTask15) else np.nan,
        "offtask_score":      round(OffTask15, 4) if not np.isnan(OffTask15) else np.nan,
        "ontask_label":       OnTaskLabel,
        "social_score":       round(float(Social15), 4),
        "physical_score":     round(float(Phys15), 4),
        "impulsivity_score":  round(Impulsivity15, 4),
        "transition_score":   round(T15, 4),
        "fatigue_score":      round(float(Fatigue15), 4),
        "leave_seat_flag":    LeaveSeat15,
        "switch_rate":        round(Switch15, 4),
        "down_penalty":       round(DownPenalty, 4),
    }


# ─────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────

def main():
    t0 = time.time()
    print("=" * 60)
    print("  BEHAVIORAL SCORING PIPELINE")
    print("=" * 60)

    if not os.path.exists(INPUT_CSV):
        print(f"[ERROR] Input not found: {INPUT_CSV}")
        return

    print(f"\nLoading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    print(f"  {len(df):,} rows × {len(df.columns)} columns")
    print(f"  Students: {sorted(df['persistent_id'].unique())}")
    print(f"  Contexts: {sorted(df['context'].unique())}")

    # ── Frame-level pipeline ──
    print("\n[1/7] Binary primitives...")
    df = compute_primitives(df)

    print("[2/7] Sub-components (G, S, E, G_ctx, H)...")
    df = compute_sub_components(df)

    print("[3/7] Frame-level attention...")
    df = compute_attention(df)

    print("[4/7] Frame-level off-task, social, physical, fatigue...")
    df = compute_offtask_frame(df)
    df = compute_social_frame(df)
    df = compute_physical_frame(df)
    df = compute_fatigue_frame(df)

    print("[5/7] Flip & rolling attention...")
    df = compute_flip_and_rolling(df)

    # ── Save frame-level ──
    frame_cols = [
        "frame_id", "persistent_id", "context",
        "attention_frame", "ontask_frame", "offtask_frame",
        "social_frame", "phys_frame", "fatigue_plus", "transition_frame",
        "G", "S", "G_ctx", "H", "E",
        "HU", "HD", "GC", "GL", "GD", "GU", "LR", "SL",
        "Stand", "Slouch", "Talk", "Smile", "Hand", "Yawn",
        "LeaveSeat", "Flip",
        "gaze_stability", "eye_head_divergence", "disp_score",
        "expressiveness_score",
    ]
    frame_cols = [c for c in frame_cols if c in df.columns]
    df[frame_cols].round(4).to_csv(OUTPUT_FRAME, index=False)
    print(f"  -> Saved frame-level: {OUTPUT_FRAME} ({len(df):,} rows)")

    # ── 15s window aggregation ──
    print("[6/7] Aggregating 15s windows...")
    window_rows = []
    for student in sorted(df["persistent_id"].unique()):
        s_df = df[df["persistent_id"] == student]
        for ctx in sorted(s_df["context"].unique()):
            ctx_df = s_df[s_df["context"] == ctx].reset_index(drop=True)
            ctx_df["window_id"] = ctx_df.index // WINDOW_FRAMES
            for _, win_df in ctx_df.groupby("window_id"):
                result = aggregate_window(win_df, ctx)
                if result is None:
                    continue
                result["persistent_id"] = student
                result["context"] = ctx
                window_rows.append(result)

    df_win = pd.DataFrame(window_rows)

    # Order columns
    lead = ["persistent_id", "context",
            "window_start_frame", "window_end_frame", "window_start_sec", "n_frames"]
    scores = ["attention_score", "ontask_score", "offtask_score", "ontask_label",
              "social_score", "physical_score", "impulsivity_score",
              "transition_score", "fatigue_score", "leave_seat_flag",
              "switch_rate", "down_penalty"]
    ordered = lead + [c for c in scores if c in df_win.columns]
    extra = [c for c in df_win.columns if c not in ordered]
    df_win = df_win[ordered + extra]
    df_win.to_csv(OUTPUT_15S, index=False)
    print(f"  -> Saved window-level: {OUTPUT_15S} ({len(df_win):,} rows)")

    # ── Summary ──
    print(f"\n[7/7] Summary statistics...")
    print(f"\n{'='*60}")
    print(f"  SCORING COMPLETE  ({time.time()-t0:.1f}s)")
    print(f"  Frame-level: {len(df):,} rows -> {OUTPUT_FRAME}")
    print(f"  Window-level: {len(df_win):,} rows -> {OUTPUT_15S}")
    print(f"{'='*60}")

    print("\n─── Mean Scores per Student × Context ───\n")
    score_cols = ["attention_score", "ontask_score", "social_score",
                  "physical_score", "impulsivity_score", "fatigue_score"]
    summary = df_win.groupby(["persistent_id", "context"])[score_cols].mean().round(3)
    print(summary.to_string())

    print("\n─── On-Task Label Rate (% windows on-task) ───\n")
    ot = df_win.groupby(["persistent_id", "context"])["ontask_label"].mean().round(3) * 100
    print(ot.to_string())

    print()


if __name__ == "__main__":
    main()
