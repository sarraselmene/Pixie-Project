"""
sensitivity_analysis.py
========================
Comprehensive sensitivity & correlation analysis for the behavioral scoring pipeline.

Generates:
  1. Full correlation heatmap (all output scores)
  2. Input-feature → Output-score correlation heatmap
  3. Per-context correlation heatmaps
  4. Per-student radar profiles
  5. Sensitivity tornado charts (which inputs move each output most?)
  6. Variance decomposition (what % of each score's variance is explained by each input?)
  7. Cross-student discrimination matrix
  8. Temporal profile plots for V1 (fatigue arc) and V4 (social drift)

Usage:  python sensitivity_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from scipy import stats
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
WINDOW_CSV = "behavioral_scores_15s.csv"
FRAME_CSV  = "behavioral_scores_frame.csv"
RAW_CSV    = "all_raw_clean_labels.csv"
OUT_DIR    = "sensitivity_output"

# Premium color palette
BG_COLOR      = "#0D1117"
CARD_COLOR    = "#161B22"
GRID_COLOR    = "#21262D"
TEXT_COLOR    = "#E6EDF3"
TEXT_DIM      = "#8B949E"
ACCENT_BLUE   = "#58A6FF"
ACCENT_GREEN  = "#3FB950"
ACCENT_ORANGE = "#D29922"
ACCENT_RED    = "#F85149"
ACCENT_PURPLE = "#BC8CFF"

STUDENT_COLORS = {
    "student_V1": "#F85149",   # Red — fatigue
    "student_V2": "#D29922",   # Orange — deceptive
    "student_V3": "#3FB950",   # Green — active on-task
    "student_V4": "#58A6FF",   # Blue — social drift
}

STUDENT_LABELS = {
    "student_V1": "V1 · Pure Fatigue",
    "student_V2": "V2 · Deceptive Compliance",
    "student_V3": "V3 · Active On-Task",
    "student_V4": "V4 · Social Drift",
}

CONTEXT_ORDER = ["lecture", "writing from board", "group work", "teacher left"]

OUTPUT_SCORES = [
    "attention_score", "ontask_score", "social_score",
    "physical_score", "impulsivity_score", "fatigue_score",
    "transition_score", "switch_rate", "down_penalty",
]

OUTPUT_LABELS = {
    "attention_score":   "Attention",
    "ontask_score":      "On-Task",
    "offtask_score":     "Off-Task",
    "social_score":      "Social",
    "physical_score":    "Physical",
    "impulsivity_score": "Impulsivity",
    "fatigue_score":     "Fatigue",
    "transition_score":  "Transition",
    "switch_rate":       "Switch Rate",
    "down_penalty":      "Down Penalty",
}

# Frame-level features from the scoring pipeline
FRAME_FEATURES = [
    "G", "S", "G_ctx", "H", "E",
    "HU", "HD", "GC", "GL", "GD", "GU", "LR", "SL",
    "Stand", "Slouch", "Talk", "Smile", "Hand", "Yawn",
    "LeaveSeat", "Flip",
    "gaze_stability", "eye_head_divergence", "disp_score",
    "expressiveness_score",
]

FRAME_OUTPUTS = [
    "attention_frame", "ontask_frame", "offtask_frame",
    "social_frame", "phys_frame", "fatigue_plus", "transition_frame",
]

FEATURE_LABELS = {
    "G": "Gaze Quality",
    "S": "Stability",
    "G_ctx": "Context Gaze",
    "H": "Head Approp.",
    "E": "Expressiveness",
    "HU": "Head Up",
    "HD": "Head Down",
    "GC": "Gaze Center",
    "GL": "Gaze Level",
    "GD": "Gaze Down",
    "GU": "Gaze Up",
    "LR": "Lateral Gaze",
    "SL": "Slouch Label",
    "Stand": "Standing",
    "Slouch": "Slouching",
    "Talk": "Talking",
    "Smile": "Smiling",
    "Hand": "Hand Raised",
    "Yawn": "Yawning",
    "LeaveSeat": "Leave Seat",
    "Flip": "Head Flip",
    "gaze_stability": "Gaze Stability",
    "eye_head_divergence": "Eye-Head Div.",
    "disp_score": "Displacement",
    "expressiveness_score": "Express. Score",
}


def setup_style():
    """Apply premium dark theme."""
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": CARD_COLOR,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "xtick.color": TEXT_DIM,
        "ytick.color": TEXT_DIM,
        "grid.color": GRID_COLOR,
        "grid.alpha": 0.4,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "figure.titlesize": 16,
        "figure.titleweight": "bold",
    })


# ═══════════════════════════════════════════
# PLOT 1 — OUTPUT SCORE CORRELATION HEATMAP
# ═══════════════════════════════════════════

def plot_output_correlation(df_win):
    """Full correlation heatmap between all output score columns."""
    cols = [c for c in OUTPUT_SCORES if c in df_win.columns]
    # Drop rows with NaN (teacher left has NaN for ontask etc.)
    sub = df_win[cols].dropna()
    corr = sub.corr()

    labels = [OUTPUT_LABELS.get(c, c) for c in cols]

    fig, ax = plt.subplots(figsize=(11, 9))
    fig.suptitle("Output Score Correlation Matrix", y=0.96, fontsize=16, fontweight="bold")
    fig.text(0.5, 0.92, "Pearson r between all 15s-window output scores | All students x All contexts",
             ha="center", fontsize=10, color=TEXT_DIM)

    # Custom diverging colormap
    cmap = plt.cm.RdBu_r

    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    # Annotations
    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.values[i, j]
            color = "white" if abs(val) > 0.5 else TEXT_DIM
            weight = "bold" if abs(val) > 0.6 else "normal"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=9, color=color, fontweight=weight)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Pearson r", color=TEXT_DIM)
    cbar.ax.tick_params(colors=TEXT_DIM)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    path = os.path.join(OUT_DIR, "01_output_correlation_heatmap.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [1] Saved: {path}")
    return corr


# ═══════════════════════════════════════════
# PLOT 2 — INPUT → OUTPUT CORRELATION HEATMAP
# ═══════════════════════════════════════════

def plot_input_output_correlation(df_frame):
    """Which raw input features correlate with which output scores?"""
    feats = [f for f in FRAME_FEATURES if f in df_frame.columns]
    outs  = [o for o in FRAME_OUTPUTS if o in df_frame.columns]

    sub = df_frame[feats + outs].dropna()
    corr_matrix = np.zeros((len(feats), len(outs)))
    for i, f in enumerate(feats):
        for j, o in enumerate(outs):
            corr_matrix[i, j] = sub[f].corr(sub[o])

    feat_labels = [FEATURE_LABELS.get(f, f) for f in feats]
    out_labels  = [OUTPUT_LABELS.get(o, o.replace("_frame", "").replace("_plus", "").title()) for o in outs]

    fig, ax = plt.subplots(figsize=(14, 12))
    fig.suptitle("Input Feature -> Output Score Correlation", y=0.97, fontsize=16, fontweight="bold")
    fig.text(0.5, 0.94, "Pearson r | Frame-level features vs. frame-level output scores | All students x All contexts",
             ha="center", fontsize=10, color=TEXT_DIM)

    cmap = plt.cm.RdBu_r
    im = ax.imshow(corr_matrix, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    for i in range(len(feats)):
        for j in range(len(outs)):
            val = corr_matrix[i, j]
            color = "white" if abs(val) > 0.4 else TEXT_DIM
            weight = "bold" if abs(val) > 0.5 else "normal"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color=color, fontweight=weight)

    ax.set_xticks(range(len(out_labels)))
    ax.set_yticks(range(len(feat_labels)))
    ax.set_xticklabels(out_labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(feat_labels, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("Pearson r", color=TEXT_DIM)
    cbar.ax.tick_params(colors=TEXT_DIM)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    path = os.path.join(OUT_DIR, "02_input_output_correlation.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [2] Saved: {path}")
    return corr_matrix, feats, outs


# ═══════════════════════════════════════════
# PLOT 3 — PER-CONTEXT CORRELATION HEATMAPS
# ═══════════════════════════════════════════

def plot_per_context_correlations(df_frame):
    """Separate input→output heatmap for each classroom context."""
    feats = [f for f in FRAME_FEATURES if f in df_frame.columns]
    outs  = [o for o in FRAME_OUTPUTS if o in df_frame.columns]
    feat_labels = [FEATURE_LABELS.get(f, f) for f in feats]
    out_labels  = [OUTPUT_LABELS.get(o, o.replace("_frame", "").replace("_plus", "").title()) for o in outs]

    contexts = [c for c in CONTEXT_ORDER if c in df_frame["context"].unique()]
    n_ctx = len(contexts)
    fig, axes = plt.subplots(1, n_ctx, figsize=(6 * n_ctx, 12))
    fig.suptitle("Input -> Output Correlations by Context", y=0.99, fontsize=16, fontweight="bold")

    if n_ctx == 1:
        axes = [axes]

    for idx, ctx in enumerate(contexts):
        ax = axes[idx]
        ctx_df = df_frame[df_frame["context"] == ctx]
        sub = ctx_df[feats + outs].dropna()

        corr = np.zeros((len(feats), len(outs)))
        for i, f in enumerate(feats):
            for j, o in enumerate(outs):
                if sub[f].std() > 0 and sub[o].std() > 0:
                    corr[i, j] = sub[f].corr(sub[o])

        im = ax.imshow(corr, cmap=plt.cm.RdBu_r, vmin=-1, vmax=1, aspect="auto")

        for i in range(len(feats)):
            for j in range(len(outs)):
                val = corr[i, j]
                if abs(val) > 0.3:
                    color = "white" if abs(val) > 0.5 else TEXT_DIM
                    ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                            fontsize=6, color=color)

        ax.set_title(ctx.title(), fontsize=12, pad=8, color=ACCENT_BLUE)
        ax.set_xticks(range(len(out_labels)))
        ax.set_xticklabels(out_labels, rotation=60, ha="right", fontsize=7)
        if idx == 0:
            ax.set_yticks(range(len(feat_labels)))
            ax.set_yticklabels(feat_labels, fontsize=7)
        else:
            ax.set_yticks([])

    cbar = fig.colorbar(im, ax=axes, shrink=0.5, pad=0.02)
    cbar.set_label("Pearson r", color=TEXT_DIM)
    cbar.ax.tick_params(colors=TEXT_DIM)

    plt.tight_layout(rect=[0, 0, 0.97, 0.96])
    path = os.path.join(OUT_DIR, "03_per_context_correlations.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [3] Saved: {path}")


# ═══════════════════════════════════════════
# PLOT 4 — PER-STUDENT RADAR PROFILES
# ═══════════════════════════════════════════

def plot_student_radar(df_win):
    """Spider/radar chart showing each student's mean score profile per context."""
    metrics = ["attention_score", "ontask_score", "social_score",
               "physical_score", "impulsivity_score", "fatigue_score"]
    metric_labels = [OUTPUT_LABELS[m] for m in metrics]

    students = sorted(df_win["persistent_id"].unique())
    contexts = [c for c in CONTEXT_ORDER if c in df_win["context"].unique()]

    fig, axes = plt.subplots(len(students), len(contexts),
                             figsize=(5 * len(contexts), 5 * len(students)),
                             subplot_kw=dict(polar=True))
    fig.suptitle("Student Behavioral Profiles -- Radar Charts", y=1.01,
                 fontsize=18, fontweight="bold")

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    for i, student in enumerate(students):
        for j, ctx in enumerate(contexts):
            ax = axes[i, j] if len(students) > 1 else axes[j]
            ax.set_facecolor(CARD_COLOR)

            sub = df_win[(df_win["persistent_id"] == student) & (df_win["context"] == ctx)]
            if len(sub) == 0:
                ax.set_title(f"{ctx.title()}\n(no data)", fontsize=9, color=TEXT_DIM, pad=12)
                ax.set_xticks([])
                continue

            values = [sub[m].mean() for m in metrics]
            values += values[:1]

            color = STUDENT_COLORS.get(student, ACCENT_BLUE)
            ax.fill(angles, values, alpha=0.25, color=color)
            ax.plot(angles, values, "o-", color=color, linewidth=2, markersize=4)

            ax.set_ylim(0, 1)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(metric_labels, fontsize=7, color=TEXT_DIM)
            ax.set_yticks([0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=6, color=GRID_COLOR)
            ax.spines["polar"].set_color(GRID_COLOR)
            ax.grid(color=GRID_COLOR, alpha=0.3)

            if i == 0:
                ax.set_title(ctx.title(), fontsize=11, color=ACCENT_BLUE, pad=15, fontweight="bold")
            if j == 0:
                label = STUDENT_LABELS.get(student, student)
                ax.text(-0.3, 0.5, label, transform=ax.transAxes,
                        fontsize=10, color=color, fontweight="bold",
                        rotation=90, va="center", ha="center")

    plt.tight_layout(rect=[0.03, 0, 1, 0.97])
    path = os.path.join(OUT_DIR, "04_student_radar_profiles.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [4] Saved: {path}")


# ═══════════════════════════════════════════
# PLOT 5 — SENSITIVITY TORNADO CHARTS
# ═══════════════════════════════════════════

def plot_sensitivity_tornado(df_frame):
    """For each output score, show which input features have the strongest effect."""
    feats = [f for f in FRAME_FEATURES if f in df_frame.columns]
    outs  = [o for o in FRAME_OUTPUTS if o in df_frame.columns]

    n_outs = len(outs)
    fig, axes = plt.subplots(1, n_outs, figsize=(5 * n_outs, 10))
    fig.suptitle("Sensitivity Tornado -- Top Drivers of Each Output Score",
                 y=0.99, fontsize=16, fontweight="bold")
    fig.text(0.5, 0.96, "Pearson |r| with frame-level output | sorted by absolute correlation strength",
             ha="center", fontsize=10, color=TEXT_DIM)

    for idx, out_col in enumerate(outs):
        ax = axes[idx] if n_outs > 1 else axes
        sub = df_frame[[out_col] + feats].dropna()

        correlations = {}
        for f in feats:
            if sub[f].std() > 0:
                r = sub[f].corr(sub[out_col])
                correlations[f] = r

        sorted_feats = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)[:15]
        feat_names = [FEATURE_LABELS.get(f, f) for f, _ in sorted_feats]
        r_values   = [r for _, r in sorted_feats]

        y_pos = range(len(feat_names))
        colors = [ACCENT_GREEN if r > 0 else ACCENT_RED for r in r_values]

        ax.barh(y_pos, r_values, color=colors, alpha=0.85, height=0.7,
                edgecolor=[c + "80" for c in colors])
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feat_names, fontsize=8)
        ax.set_xlim(-1, 1)
        ax.axvline(0, color=GRID_COLOR, linewidth=1)
        ax.axvline(-0.3, color=GRID_COLOR, linewidth=0.5, linestyle="--", alpha=0.5)
        ax.axvline(0.3, color=GRID_COLOR, linewidth=0.5, linestyle="--", alpha=0.5)

        out_label = OUTPUT_LABELS.get(out_col,
                    out_col.replace("_frame", "").replace("_plus", "").title())
        ax.set_title(out_label, fontsize=11, color=ACCENT_BLUE, pad=8)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)

        # Add value annotations
        for y, r in zip(y_pos, r_values):
            ha = "left" if r >= 0 else "right"
            offset = 0.02 if r >= 0 else -0.02
            ax.text(r + offset, y, f"{r:.2f}", va="center", ha=ha,
                    fontsize=7, color=TEXT_DIM)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(OUT_DIR, "05_sensitivity_tornado.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [5] Saved: {path}")


# ═══════════════════════════════════════════
# PLOT 6 — VARIANCE DECOMPOSITION
# ═══════════════════════════════════════════

def plot_variance_decomposition(df_frame):
    """Estimate R² contribution of each input feature to each output via incremental R²."""
    feats = [f for f in FRAME_FEATURES if f in df_frame.columns]
    outs  = [o for o in FRAME_OUTPUTS if o in df_frame.columns]
    sub = df_frame[feats + outs].dropna()

    # Use squared correlation as a proxy for variance explained
    var_explained = np.zeros((len(feats), len(outs)))
    for i, f in enumerate(feats):
        for j, o in enumerate(outs):
            if sub[f].std() > 0 and sub[o].std() > 0:
                r = sub[f].corr(sub[o])
                var_explained[i, j] = r ** 2

    feat_labels = [FEATURE_LABELS.get(f, f) for f in feats]
    out_labels  = [OUTPUT_LABELS.get(o, o.replace("_frame", "").replace("_plus", "").title()) for o in outs]

    fig, ax = plt.subplots(figsize=(14, 12))
    fig.suptitle("Variance Explained (R^2) -- Input Features -> Output Scores",
                 y=0.97, fontsize=16, fontweight="bold")
    fig.text(0.5, 0.94, "Squared Pearson r | Higher = more of the output's variance explained by the input",
             ha="center", fontsize=10, color=TEXT_DIM)

    # Sequential colormap for R²
    cmap = plt.cm.YlOrRd
    im = ax.imshow(var_explained, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    for i in range(len(feats)):
        for j in range(len(outs)):
            val = var_explained[i, j]
            if val > 0.02:
                color = "white" if val > 0.3 else TEXT_COLOR
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=8, color=color, fontweight="bold" if val > 0.25 else "normal")

    ax.set_xticks(range(len(out_labels)))
    ax.set_yticks(range(len(feat_labels)))
    ax.set_xticklabels(out_labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(feat_labels, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("R^2 (variance explained)", color=TEXT_DIM)
    cbar.ax.tick_params(colors=TEXT_DIM)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    path = os.path.join(OUT_DIR, "06_variance_decomposition.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [6] Saved: {path}")


# ═══════════════════════════════════════════
# PLOT 7 — CROSS-STUDENT DISCRIMINATION
# ═══════════════════════════════════════════

def plot_discrimination_matrix(df_win):
    """For each metric, show how well it separates different students. Uses Cohen's d."""
    metrics = ["attention_score", "ontask_score", "social_score",
               "physical_score", "impulsivity_score", "fatigue_score"]
    students = sorted(df_win["persistent_id"].unique())
    n_students = len(students)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Cross-Student Discrimination -- Cohen's d Effect Size",
                 y=0.98, fontsize=16, fontweight="bold")
    fig.text(0.5, 0.95,
             "How well does each score distinguish between students?  |d| > 0.8 = large effect",
             ha="center", fontsize=10, color=TEXT_DIM)

    for m_idx, metric in enumerate(metrics):
        ax = axes[m_idx // 3, m_idx % 3]

        d_matrix = np.zeros((n_students, n_students))
        for i, s1 in enumerate(students):
            for j, s2 in enumerate(students):
                if i == j:
                    continue
                g1 = df_win[df_win["persistent_id"] == s1][metric].dropna()
                g2 = df_win[df_win["persistent_id"] == s2][metric].dropna()
                if len(g1) > 1 and len(g2) > 1:
                    pooled_std = np.sqrt((g1.var() + g2.var()) / 2)
                    if pooled_std > 0:
                        d_matrix[i, j] = (g1.mean() - g2.mean()) / pooled_std

        im = ax.imshow(d_matrix, cmap=plt.cm.RdBu_r, vmin=-3, vmax=3, aspect="auto")

        for i in range(n_students):
            for j in range(n_students):
                if i != j:
                    val = d_matrix[i, j]
                    color = "white" if abs(val) > 1.2 else TEXT_DIM
                    ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                            fontsize=9, color=color, fontweight="bold" if abs(val) > 0.8 else "normal")

        short_labels = [s.replace("student_", "") for s in students]
        ax.set_xticks(range(n_students))
        ax.set_yticks(range(n_students))
        ax.set_xticklabels(short_labels, fontsize=9)
        ax.set_yticklabels(short_labels, fontsize=9)
        ax.set_title(OUTPUT_LABELS.get(metric, metric), fontsize=11, color=ACCENT_BLUE, pad=8)

    # Add single colorbar
    cbar = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.04)
    cbar.set_label("Cohen's d  (row mean - col mean)", color=TEXT_DIM)
    cbar.ax.tick_params(colors=TEXT_DIM)

    plt.tight_layout(rect=[0, 0, 0.92, 0.93])
    path = os.path.join(OUT_DIR, "07_discrimination_matrix.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [7] Saved: {path}")


# ═══════════════════════════════════════════
# PLOT 8 — TEMPORAL PROFILES (V1 & V4)
# ═══════════════════════════════════════════

def plot_temporal_profiles(df_win):
    """Time-series of key scores for V1 (fatigue arc) and V4 (social drift)."""
    fig, axes = plt.subplots(4, 2, figsize=(20, 16))
    fig.suptitle("Temporal Score Profiles -- V1 (Fatigue) & V4 (Social Drift)",
                 y=0.99, fontsize=16, fontweight="bold")

    contexts = [c for c in CONTEXT_ORDER if c in df_win["context"].unique()]

    for ctx_idx, ctx in enumerate(contexts):
        # V1 — Left column
        ax_v1 = axes[ctx_idx, 0]
        v1 = df_win[(df_win["persistent_id"] == "student_V1") & (df_win["context"] == ctx)]
        if len(v1) > 0:
            x = (v1["window_start_sec"] - v1["window_start_sec"].min()) / 60
            for metric, color, ls in [
                ("attention_score", ACCENT_BLUE, "-"),
                ("ontask_score", ACCENT_GREEN, "-"),
                ("fatigue_score", ACCENT_RED, "-"),
                ("physical_score", ACCENT_ORANGE, "--"),
            ]:
                if metric in v1.columns:
                    vals = v1[metric].values
                    if not np.all(np.isnan(vals)):
                        ax_v1.plot(x, vals, color=color, linewidth=1.8, linestyle=ls,
                                   label=OUTPUT_LABELS.get(metric, metric), alpha=0.9)

            ax_v1.set_ylim(-0.05, 1.05)
            ax_v1.set_xlabel("Minutes", fontsize=8)
            ax_v1.set_title(f"V1 Fatigue · {ctx.title()}", fontsize=10, color=STUDENT_COLORS["student_V1"], pad=6)
            ax_v1.legend(fontsize=7, loc="best", framealpha=0.3)
            ax_v1.grid(axis="both", alpha=0.2)

        # V4 — Right column
        ax_v4 = axes[ctx_idx, 1]
        v4 = df_win[(df_win["persistent_id"] == "student_V4") & (df_win["context"] == ctx)]
        if len(v4) > 0:
            x = (v4["window_start_sec"] - v4["window_start_sec"].min()) / 60
            for metric, color, ls in [
                ("attention_score", ACCENT_BLUE, "-"),
                ("ontask_score", ACCENT_GREEN, "-"),
                ("social_score", ACCENT_PURPLE, "-"),
                ("impulsivity_score", ACCENT_ORANGE, "--"),
            ]:
                if metric in v4.columns:
                    vals = v4[metric].values
                    if not np.all(np.isnan(vals)):
                        ax_v4.plot(x, vals, color=color, linewidth=1.8, linestyle=ls,
                                   label=OUTPUT_LABELS.get(metric, metric), alpha=0.9)

            ax_v4.set_ylim(-0.05, 1.05)
            ax_v4.set_xlabel("Minutes", fontsize=8)
            ax_v4.set_title(f"V4 Social Drift · {ctx.title()}", fontsize=10, color=STUDENT_COLORS["student_V4"], pad=6)
            ax_v4.legend(fontsize=7, loc="best", framealpha=0.3)
            ax_v4.grid(axis="both", alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(OUT_DIR, "08_temporal_profiles.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [8] Saved: {path}")


# ═══════════════════════════════════════════
# PLOT 9 — DOWN PENALTY DISTRIBUTION
# ═══════════════════════════════════════════

def plot_down_penalty_analysis(df_win, df_frame):
    """Deep-dive into the DownPenalty issue across contexts and students."""
    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)
    fig.suptitle("Down Penalty & Gaze-Down Distribution Analysis",
                 y=0.98, fontsize=16, fontweight="bold")

    # Panel 1: Down penalty by context (box plot)
    ax1 = fig.add_subplot(gs[0, 0])
    contexts = [c for c in CONTEXT_ORDER if c in df_win["context"].unique()]
    data_by_ctx = [df_win[df_win["context"] == c]["down_penalty"].dropna().values for c in contexts]
    bp = ax1.boxplot(data_by_ctx, labels=[c.replace(" ", "\n") for c in contexts],
                     patch_artist=True, widths=0.6)
    for patch, color in zip(bp["boxes"], [ACCENT_RED, ACCENT_ORANGE, ACCENT_GREEN, ACCENT_BLUE]):
        patch.set_facecolor(color + "40")
        patch.set_edgecolor(color)
    ax1.set_title("Down Penalty by Context", fontsize=11, color=ACCENT_BLUE, pad=8)
    ax1.set_ylabel("Down Penalty Value")
    ax1.grid(axis="y", alpha=0.2)

    # Panel 2: GD (Gaze Down) proportion by student × context
    ax2 = fig.add_subplot(gs[0, 1])
    gd_props = df_frame.groupby(["persistent_id", "context"])["GD"].mean().unstack(fill_value=0)
    gd_props = gd_props.reindex(columns=[c for c in CONTEXT_ORDER if c in gd_props.columns])
    x = np.arange(len(gd_props.columns))
    width = 0.18
    for i, student in enumerate(gd_props.index):
        color = STUDENT_COLORS.get(student, ACCENT_BLUE)
        label = student.replace("student_", "")
        ax2.bar(x + i * width, gd_props.loc[student].values, width,
                color=color, alpha=0.8, label=label, edgecolor=color)
    ax2.set_xticks(x + width * 1.5)
    ax2.set_xticklabels([c.replace(" ", "\n") for c in gd_props.columns], fontsize=8)
    ax2.set_title("Gaze-Down (GD) Proportion", fontsize=11, color=ACCENT_BLUE, pad=8)
    ax2.set_ylabel("Proportion of frames")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(axis="y", alpha=0.2)

    # Panel 3: Down penalty vs. On-Task scatter
    ax3 = fig.add_subplot(gs[0, 2])
    for student in sorted(df_win["persistent_id"].unique()):
        sub = df_win[df_win["persistent_id"] == student].dropna(subset=["ontask_score", "down_penalty"])
        color = STUDENT_COLORS.get(student, ACCENT_BLUE)
        label = student.replace("student_", "")
        ax3.scatter(sub["down_penalty"], sub["ontask_score"],
                    c=color, alpha=0.5, s=20, label=label, edgecolors="none")
    ax3.set_xlabel("Down Penalty")
    ax3.set_ylabel("On-Task Score")
    ax3.set_title("Down Penalty vs On-Task", fontsize=11, color=ACCENT_BLUE, pad=8)
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.2)

    # Panel 4: gaze_v_label distribution in lecture
    ax4 = fig.add_subplot(gs[1, 0])
    lec = df_frame[df_frame["context"] == "lecture"]
    for student in sorted(lec["persistent_id"].unique()):
        sub = lec[lec["persistent_id"] == student]
        gv_counts = sub["GD"].value_counts(normalize=True).sort_index()
        # Show GD, GL, GU proportions
        gd_pct = sub["GD"].mean()
        gl_pct = sub["GL"].mean()
        gu_pct = sub["GU"].mean()
        label = student.replace("student_", "")
        color = STUDENT_COLORS.get(student, ACCENT_BLUE)
        ax4.barh(label, gd_pct, color=ACCENT_RED, alpha=0.7, label="Down" if student == sorted(lec["persistent_id"].unique())[0] else "")
        ax4.barh(label, gl_pct, left=gd_pct, color=ACCENT_GREEN, alpha=0.7, label="Level" if student == sorted(lec["persistent_id"].unique())[0] else "")
        ax4.barh(label, gu_pct, left=gd_pct + gl_pct, color=ACCENT_BLUE, alpha=0.7, label="Up" if student == sorted(lec["persistent_id"].unique())[0] else "")
    ax4.set_title("Gaze Vertical Distribution (Lecture)", fontsize=11, color=ACCENT_BLUE, pad=8)
    ax4.set_xlabel("Proportion")
    ax4.legend(fontsize=8)
    ax4.grid(axis="x", alpha=0.2)

    # Panel 5: DownPenalty impact — simulated removal
    ax5 = fig.add_subplot(gs[1, 1:])
    sub = df_win.dropna(subset=["ontask_score", "down_penalty", "attention_score"])
    # Simulate: what would OnTask be WITHOUT DownPenalty? OnTask_noDP = OnTask + 0.40*DP
    sub = sub.copy()
    sub["ontask_no_dp"] = (sub["ontask_score"] + 0.40 * sub["down_penalty"]).clip(0, 1)

    for student in sorted(sub["persistent_id"].unique()):
        s = sub[sub["persistent_id"] == student]
        color = STUDENT_COLORS.get(student, ACCENT_BLUE)
        label = student.replace("student_", "")

        for ctx in [c for c in CONTEXT_ORDER if c in s["context"].unique()]:
            c_sub = s[s["context"] == ctx]
            current = c_sub["ontask_score"].mean()
            simulated = c_sub["ontask_no_dp"].mean()
            ax5.annotate("", xy=(simulated, f"{label}\n{ctx[:5]}"),
                         xytext=(current, f"{label}\n{ctx[:5]}"),
                         arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
            ax5.scatter(current, f"{label}\n{ctx[:5]}", c=color, s=40, zorder=5, marker="o")
            ax5.scatter(simulated, f"{label}\n{ctx[:5]}", c=color, s=40, zorder=5, marker="D", alpha=0.6)

    ax5.set_xlabel("On-Task Score")
    ax5.set_title("Impact of Removing Down Penalty  (o current -> D simulated)",
                  fontsize=11, color=ACCENT_BLUE, pad=8)
    ax5.grid(axis="x", alpha=0.2)
    ax5.set_xlim(0, 1.05)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(OUT_DIR, "09_down_penalty_analysis.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  [9] Saved: {path}")


# ═══════════════════════════════════════════
# PLOT 10 — IMPULSIVITY vs PHYSICAL SCATTER
# ═══════════════════════════════════════════

def plot_impulsivity_physical(df_win):
    """Expose the physical activity → impulsivity contamination."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Impulsivity Contamination by Physical Activity",
                 y=0.98, fontsize=16, fontweight="bold")

    # Panel 1: Scatter Physical vs Impulsivity
    ax1 = axes[0]
    for student in sorted(df_win["persistent_id"].unique()):
        sub = df_win[df_win["persistent_id"] == student]
        color = STUDENT_COLORS.get(student, ACCENT_BLUE)
        label = STUDENT_LABELS.get(student, student)
        ax1.scatter(sub["physical_score"], sub["impulsivity_score"],
                    c=color, alpha=0.5, s=25, label=label, edgecolors="none")

    # Regression line
    valid = df_win.dropna(subset=["physical_score", "impulsivity_score"])
    if len(valid) > 2:
        slope, intercept, r, p, se = stats.linregress(valid["physical_score"], valid["impulsivity_score"])
        x_line = np.linspace(0, valid["physical_score"].max(), 100)
        ax1.plot(x_line, slope * x_line + intercept, "--", color=TEXT_DIM, linewidth=1.5,
                 label=f"r={r:.2f}, p={p:.1e}")

    ax1.set_xlabel("Physical Activity Score", fontsize=11)
    ax1.set_ylabel("Impulsivity Score", fontsize=11)
    ax1.set_title("Physical vs. Impulsivity — All Windows", fontsize=12, color=ACCENT_BLUE, pad=8)
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(alpha=0.2)

    # Panel 2: Decompose impulsivity into its components
    ax2 = axes[1]
    students = sorted(df_win["persistent_id"].unique())
    x = np.arange(len(students))
    width = 0.35

    switch_means = []
    phys_contrib_means = []
    for student in students:
        sub = df_win[df_win["persistent_id"] == student]
        switch_means.append(sub["switch_rate"].mean())
        # Physical contribution = impulsivity - switch contribution
        phys_contrib = sub["impulsivity_score"].mean() - sub["switch_rate"].mean() * 0.65
        phys_contrib_means.append(max(0, phys_contrib))

    bars1 = ax2.bar(x - width/2, switch_means, width, color=ACCENT_BLUE, alpha=0.8,
                    label="Switch Rate Component", edgecolor=ACCENT_BLUE)
    bars2 = ax2.bar(x + width/2, phys_contrib_means, width, color=ACCENT_RED, alpha=0.8,
                    label="Physical Contamination", edgecolor=ACCENT_RED)

    short_labels = [s.replace("student_", "") for s in students]
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=10)
    ax2.set_ylabel("Score Contribution", fontsize=11)
    ax2.set_title("Impulsivity Decomposition by Student", fontsize=12, color=ACCENT_BLUE, pad=8)
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.2)

    # Annotate V3's problem
    v3_idx = students.index("student_V3") if "student_V3" in students else -1
    if v3_idx >= 0:
        ax2.annotate("[!] V3: High physical\nbut NOT impulsive",
                     xy=(v3_idx, phys_contrib_means[v3_idx]),
                     xytext=(v3_idx + 0.5, phys_contrib_means[v3_idx] + 0.08),
                     fontsize=9, color=ACCENT_RED, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=ACCENT_RED, lw=1.5))

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(OUT_DIR, "10_impulsivity_physical_contamination.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [10] Saved: {path}")


# ═══════════════════════════════════════════
# SUMMARY STATISTICS TABLE
# ═══════════════════════════════════════════

def print_summary_stats(df_win, df_frame):
    """Print a comprehensive summary to console and save as text."""
    lines = []
    lines.append("=" * 80)
    lines.append("  SENSITIVITY ANALYSIS -- SUMMARY STATISTICS")
    lines.append("=" * 80)

    # Overall score ranges
    lines.append("\n--- Score Ranges (All Students x All Contexts) ---\n")
    metrics = ["attention_score", "ontask_score", "social_score",
               "physical_score", "impulsivity_score", "fatigue_score",
               "transition_score", "switch_rate", "down_penalty"]
    lines.append(f"{'Metric':<22} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8} {'Median':>8}")
    lines.append("-" * 65)
    for m in metrics:
        if m in df_win.columns:
            col = df_win[m].dropna()
            lines.append(f"{OUTPUT_LABELS.get(m,m):<22} {col.mean():>8.3f} {col.std():>8.3f} "
                          f"{col.min():>8.3f} {col.max():>8.3f} {col.median():>8.3f}")

    # Per student means
    lines.append("\n--- Mean Scores per Student (across all contexts) ---\n")
    score_cols = ["attention_score", "ontask_score", "social_score",
                  "physical_score", "impulsivity_score", "fatigue_score"]
    student_means = df_win.groupby("persistent_id")[score_cols].mean().round(3)
    lines.append(student_means.to_string())

    # Per student × context
    lines.append("\n--- Mean Scores per Student x Context ---\n")
    detail = df_win.groupby(["persistent_id", "context"])[score_cols].mean().round(3)
    lines.append(detail.to_string())

    # Key correlations
    lines.append("\n--- Key Correlation Highlights ---\n")
    highlights = [
        ("physical_score", "impulsivity_score", "Physical <-> Impulsivity (should be LOW)"),
        ("attention_score", "ontask_score", "Attention <-> On-Task (should be HIGH)"),
        ("fatigue_score", "ontask_score", "Fatigue <-> On-Task (should be NEGATIVE)"),
        ("down_penalty", "ontask_score", "Down Penalty <-> On-Task (should be NEGATIVE)"),
        ("social_score", "ontask_score", "Social <-> On-Task (context-dependent)"),
        ("physical_score", "attention_score", "Physical <-> Attention (should be INDEPENDENT)"),
    ]
    for col1, col2, desc in highlights:
        if col1 in df_win.columns and col2 in df_win.columns:
            r = df_win[col1].corr(df_win[col2])
            flag = "  [!]" if (("LOW" in desc and abs(r) > 0.5) or
                              ("HIGH" in desc and abs(r) < 0.5) or
                              ("INDEPENDENT" in desc and abs(r) > 0.3)) else "  [OK]"
            lines.append(f"  r = {r:+.3f}  {desc}{flag}")

    # Frame-level feature statistics
    lines.append("\n--- Raw Input Feature Distributions ---\n")
    feats = [f for f in FRAME_FEATURES if f in df_frame.columns]
    lines.append(f"{'Feature':<22} {'Mean':>8} {'Std':>8} {'%Zero':>8} {'%One':>8}")
    lines.append("-" * 56)
    for f in feats:
        col = df_frame[f].dropna()
        pct_zero = (col == 0).mean() * 100
        pct_one = (col == 1).mean() * 100
        lines.append(f"{FEATURE_LABELS.get(f,f):<22} {col.mean():>8.3f} {col.std():>8.3f} "
                      f"{pct_zero:>7.1f}% {pct_one:>7.1f}%")

    report = "\n".join(lines)
    print(report)

    path = os.path.join(OUT_DIR, "summary_statistics.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"\n  [Summary] Saved: {path}")


# ═══════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════

def main():
    setup_style()
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  SENSITIVITY ANALYSIS")
    print("=" * 60)

    # Load data
    print(f"\nLoading {WINDOW_CSV}...")
    df_win = pd.read_csv(WINDOW_CSV)
    print(f"  {len(df_win)} window rows")

    print(f"Loading {FRAME_CSV}...")
    if not os.path.exists(FRAME_CSV):
        print(f"  [WARN] {FRAME_CSV} not found — running score_behaviors.py first...")
        os.system("python score_behaviors.py")
    df_frame = pd.read_csv(FRAME_CSV)
    print(f"  {len(df_frame)} frame rows")

    # Run all analyses
    print("\n--- Generating Plots ---\n")

    corr1 = plot_output_correlation(df_win)
    corr2, feats, outs = plot_input_output_correlation(df_frame)
    plot_per_context_correlations(df_frame)
    plot_student_radar(df_win)
    plot_sensitivity_tornado(df_frame)
    plot_variance_decomposition(df_frame)
    plot_discrimination_matrix(df_win)
    plot_temporal_profiles(df_win)
    plot_down_penalty_analysis(df_win, df_frame)
    plot_impulsivity_physical(df_win)

    print("\n--- Summary Statistics ---\n")
    print_summary_stats(df_win, df_frame)

    print(f"\n{'=' * 60}")
    print(f"  ANALYSIS COMPLETE")
    print(f"  All outputs in: {OUT_DIR}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
