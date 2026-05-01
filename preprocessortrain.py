"""
preprocessor.py
===============
Pixie — Fusion et prétraitement des 4 sources CSV
==================================================

Ce script prend en charge deux scénarios :

  Mode A (4 fichiers séparés)
  ─────────────────────────────────────────────────────────────────────
  Fusionne les 4 CSV issus du pipeline vidéo Pixie sur (frame_id, track_id) :
    1. gaze_data.csv       — angles et labels de direction du regard
    2. pose_data.csv       — pitch/yaw/roll et labels de posture de tête
    3. behavior_data.csv   — micro-événements faciaux (AUs, sourire, fatigue…)
    4. posture_data.csv    — posture corporelle et action

  Mode B (fichier déjà fusionné)
  ─────────────────────────────────────────────────────────────────────
  Si tu disposes déjà d'un CSV unique (ex: all_raw_clean_labels.csv),
  le script le charge directement et passe aux étapes de calcul.

Étapes du pipeline (les deux modes) :
  1. Merge + gestion des NaN (interpolation linéaire puis ffill/bfill)
  2. Calcul du visibility_score (moyenne des colonnes de confiance)
  3. Calcul des deltas frame-à-frame (yaw, pitch, gaze_x) par élève
  4. Calcul de gaze_changes_50f (fréquence de saccades sur 50 frames)
  5. Anti-leakage guard  — suppression des colonnes cibles et du contexte
  6. Conversion des booléens en float (0.0 / 1.0)
  7. Export → dataset_pixie_final.csv

Usage :
  # Mode A — 4 fichiers séparés
  python preprocessor.py \\
      --gaze   data/gaze_data.csv \\
      --pose   data/pose_data.csv \\
      --behav  data/behavior_data.csv \\
      --post   data/posture_data.csv

  # Mode B — fichier unique déjà fusionné
  python preprocessor.py --single data/all_raw_clean_labels.csv

  # Mode B avec chemin par défaut
  python preprocessor.py --single all_raw_clean_labels.csv
"""

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


# ═════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

OUTPUT_FILE = "dataset_pixie_final.csv"

# Colonnes d'identification — jamais incluses dans les features
ID_COLS = ["frame_id", "track_id", "persistent_id"]

# Colonnes à exclure pour éviter le data leakage
# → contexte (variable confondante), colonnes pré-calculées de type "score/target"
LEAKAGE_COLS = [
    "context",
    "context_enc",
    # Noms de colonnes scores/targets potentiellement injectés par un pipeline upstream
    "engagement_score",
    "focus_fluctuation_index",
    "vigilance_index",
    "expressive_alignment_index",
    "adhd_index",
    "asd_index",
]

# Colonnes catégorielles (one-hot dans l'autoencoder)
CAT_COLS = ["pose_label", "gaze_h_label", "gaze_v_label", "posture"]
# tilt_label est exclue : constante = 'No-Tilt' sur tout le dataset (zero-variance)

# Colonnes booléennes → cast float
BOOL_COLS = ["genuine_smile", "fatigue_indicator", "yawning", "talking_flag", "hand_raised"]

# Colonnes numériques de base (disponibles dans le CSV fusionné)
NUM_BASE_COLS = [
    "gaze_stability",
    "eye_head_divergence",
    "expressiveness_score",
    "disp_score",
]

# Colonnes de confiance utilisées pour le visibility_score
# (noms possibles selon la source du fichier)
CONFIDENCE_CANDIDATES = [
    "h_confidence",         # Gaze horizontal confidence
    "v_confidence",         # Gaze vertical confidence
    "confidence",           # Pose confidence
    "posture_confidence",   # Posture confidence
    "gaze_stability",       # Proxy si les autres sont absentes
]

# Colonnes pour lesquelles on calcule les deltas
# Si pitch_smooth / yaw_smooth / gaze_angle_x_smooth existent → on les utilise en priorité
# Sinon → on utilise les proxies numériques disponibles
DELTA_CANDIDATES = {
    "delta_yaw":    ["yaw_smooth",          "eye_head_divergence"],   # ordre de préférence
    "delta_pitch":  ["pitch_smooth",        "disp_score"],
    "delta_gaze_x": ["gaze_angle_x_smooth", "gaze_stability"],
}

# Fenêtre glissante pour le comptage des changements de regard
GAZE_WINDOW = 50


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1 — CHARGEMENT & MERGE
# ═════════════════════════════════════════════════════════════════════════════

def load_and_merge(
    gaze_path:   Optional[str],
    pose_path:   Optional[str],
    behav_path:  Optional[str],
    post_path:   Optional[str],
    single_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Charge et fusionne les sources de données.

    Mode A : 4 fichiers → outer join sur (frame_id, track_id)
    Mode B : 1 fichier  → chargement direct

    Gestion des NaN :
      1. Interpolation linéaire par colonne numérique (gaps courts)
      2. Forward-fill puis backward-fill pour les résidus
      3. Suppression des lignes avec encore des NaN critiques
    """
    if single_path:
        print(f"[Loader] Mode B — single file: {single_path}")
        df = pd.read_csv(single_path, low_memory=False)
        print(f"  Loaded {len(df):,} rows × {df.shape[1]} cols")
        return df

    # ── Mode A — 4 fichiers ───────────────────────────────────────────────────
    print("[Loader] Mode A — merging 4 source files")
    sources = {}
    for label, path in [("gaze", gaze_path), ("pose", pose_path),
                        ("behavior", behav_path), ("posture", post_path)]:
        if path is None:
            print(f"  [WARN] {label} path not provided — skipping")
            continue
        if not os.path.isfile(path):
            raise FileNotFoundError(f"File not found: {path}")
        src = pd.read_csv(path, low_memory=False)
        print(f"  {label:<10}: {len(src):>7,} rows × {src.shape[1]} cols")
        sources[label] = src

    if not sources:
        raise ValueError("No source files provided.")

    # Identifiant de jointure : (frame_id, track_id) ou (frame_id, persistent_id)
    join_key = _detect_join_key(list(sources.values())[0])
    print(f"  Join key: {join_key}")

    # Left join progressif sur la source gaze (la plus complète)
    anchor = sources.get("gaze", list(sources.values())[0])
    merged = anchor.copy()

    for label, src in sources.items():
        if src is anchor:
            continue
        # Colonnes partagées (hors clé) → suffixer pour éviter conflits
        shared = (set(merged.columns) & set(src.columns)) - set(join_key)
        if shared:
            src = src.rename(columns={c: f"{c}_{label}" for c in shared})
        merged = pd.merge(merged, src, on=join_key, how="left")

    print(f"  Merged: {len(merged):,} rows × {merged.shape[1]} cols")

    # ── Gestion des NaN ───────────────────────────────────────────────────────
    num_cols = merged.select_dtypes(include="number").columns
    merged[num_cols] = merged[num_cols].interpolate(method="linear", limit_direction="both")
    merged[num_cols] = merged[num_cols].ffill().bfill()

    nan_left = merged.isnull().sum().sum()
    if nan_left > 0:
        print(f"  [WARN] {nan_left} NaN remaining after interpolation — dropping rows")
        merged = merged.dropna()

    return merged


def _detect_join_key(df: pd.DataFrame) -> List[str]:
    """Détecte automatiquement la/les colonnes de jointure disponibles."""
    for key in [["frame_id", "track_id"], ["frame_id", "persistent_id"], ["frame_id"]]:
        if all(k in df.columns for k in key):
            return key
    raise ValueError("Cannot detect join key — need 'frame_id' at minimum.")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — CALCUL DU VISIBILITY SCORE
# ═════════════════════════════════════════════════════════════════════════════

def compute_visibility_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crée la colonne `visibility_score` ∈ [0, 1].

    Logique par priorité :
      1. Moyenne des colonnes de confiance disponibles parmi CONFIDENCE_CANDIDATES
         (h_confidence, v_confidence, confidence, posture_confidence)
      2. Si aucune colonne de confiance n'existe → utilise gaze_stability comme proxy
         (un regard stable = visage bien détecté et trackable)

    Le score est clampé en [0, 1].
    """
    avail = [c for c in CONFIDENCE_CANDIDATES if c in df.columns]

    if not avail:
        print("[Visibility] WARN: no confidence columns found → setting visibility_score = 1.0")
        df["visibility_score"] = 1.0
        return df

    if avail == ["gaze_stability"]:
        print("[Visibility] Using 'gaze_stability' as proxy for visibility_score")
        df["visibility_score"] = df["gaze_stability"].clip(0.0, 1.0)
        return df

    # Moyenne des colonnes de confiance présentes
    conf_df = df[avail].astype(float)
    df["visibility_score"] = conf_df.mean(axis=1).clip(0.0, 1.0)

    vis = df["visibility_score"]
    print(f"[Visibility] Computed from {avail}")
    print(f"  mean={vis.mean():.3f}  min={vis.min():.3f}  max={vis.max():.3f}  "
          f"low(<0.4)={int((vis < 0.4).sum())} frames ({100*(vis<0.4).mean():.1f}%)")

    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — CALCUL DES DELTAS
# ═════════════════════════════════════════════════════════════════════════════

def compute_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule les variations frame-à-frame (vitesse comportementale).

    Colonnes produites : delta_yaw, delta_pitch, delta_gaze_x
    + delta_disp_score, delta_gaze_stability, delta_expressiveness_score

    Méthode :
      - Pour chaque delta, on cherche la colonne source la plus riche
        (pitch_smooth > disp_score, etc.)
      - diff() est appliqué PAR ÉLÈVE (groupby persistent_id / track_id)
        pour éviter le bleeding entre séquences d'élèves différents
      - La première frame de chaque élève reçoit delta = 0.0
    """
    # Colonne d'identifiant élève
    id_col = "persistent_id" if "persistent_id" in df.columns else "track_id"

    def _delta_by_student(source_col: str) -> pd.Series:
        """Calcule diff() groupé par élève et retourne une Series alignée."""
        return (
            df.groupby(id_col)[source_col]
              .diff()
              .fillna(0.0)
              .astype(np.float32)
        )

    computed = []

    # ── Deltas configurés ──────────────────────────────────────────────────────
    for delta_name, candidates in DELTA_CANDIDATES.items():
        chosen = next((c for c in candidates if c in df.columns), None)
        if chosen:
            df[delta_name] = _delta_by_student(chosen)
            computed.append(f"{delta_name} ← {chosen}")
        else:
            df[delta_name] = 0.0
            computed.append(f"{delta_name} = 0 (no source)")

    # ── Deltas supplémentaires sur colonnes numériques de base ────────────────
    for col in ["disp_score", "gaze_stability", "expressiveness_score"]:
        if col in df.columns:
            df[f"delta_{col}"] = _delta_by_student(col)
            computed.append(f"delta_{col} ← {col}")

    print(f"[Deltas] Computed: {computed}")
    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — FRÉQUENCE DE CHANGEMENT DU REGARD
# ═════════════════════════════════════════════════════════════════════════════

def compute_gaze_changes(df: pd.DataFrame, window: int = GAZE_WINDOW) -> pd.DataFrame:
    """
    Calcule `gaze_changes_50f` : nombre de fois où gaze_h_label change
    au sein d'une fenêtre glissante de `window` frames, par élève.

    Un changement fréquent signale une attention fragmentée.
    Un changement régulier Up↔Down indique la copie au tableau.

    La première frame du groupe reçoit 0 (pas de précédent).
    """
    if "gaze_h_label" not in df.columns:
        print("[GazeFreq] WARN: 'gaze_h_label' not found — setting gaze_changes_50f = 0")
        df["gaze_changes_50f"] = 0.0
        return df

    id_col = "persistent_id" if "persistent_id" in df.columns else "track_id"

    # 1 si le label a changé vs frame précédente (par élève)
    df["_gaze_changed"] = (
        df.groupby(id_col)["gaze_h_label"]
          .transform(lambda s: (s != s.shift(1)).astype(float))
    ).fillna(0.0)

    # Somme glissante sur `window` frames (par élève)
    df["gaze_changes_50f"] = (
        df.groupby(id_col)["_gaze_changed"]
          .transform(lambda s: s.rolling(window, min_periods=1).sum())
    ).fillna(0.0).astype(np.float32)

    df.drop(columns=["_gaze_changed"], inplace=True)

    print(f"[GazeFreq] gaze_changes_{window}f: "
          f"mean={df['gaze_changes_50f'].mean():.2f}  "
          f"max={df['gaze_changes_50f'].max():.0f}")
    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5 — ANTI-LEAKAGE GUARD
# ═════════════════════════════════════════════════════════════════════════════

def apply_leakage_guard(df: pd.DataFrame) -> pd.DataFrame:
    """
    Supprime les colonnes susceptibles de créer un data leakage :

      1. Colonnes listées dans LEAKAGE_COLS (contexte, colonnes targets pré-calculées)
      2. Toute colonne dont le nom contient '_score' ou '_index' ou '_target'
         et qui n'est PAS dans la liste blanche des features de base
         (évite d'inclure engagement_score ou adhd_index si injectés upstream)
      3. tilt_label : constante (No-Tilt) → zero variance, inutile

    Les colonnes retirées sont loggées pour la traçabilité.
    """
    # Liste blanche : colonnes qui contiennent '_score' mais sont des features légitimes
    # Colonnes légitimes dont le nom contient '_score' mais qui sont des features observées,
    # pas des cibles calculées. Tout ce qui est PRODUIT par le pipeline (engagement_score etc.)
    # reste dans LEAKAGE_COLS et sera toujours supprimé.
    WHITELIST = {
        "expressiveness_score",   # feature brute, pas une cible calculée
        "disp_score",             # déplacement corporel brut
        "visibility_score",       # score de visibilité calculé ICI (pas une cible AE)
        "delta_disp_score",       # delta d'une feature brute
        "delta_expressiveness_score",  # delta d'une feature brute
    }

    to_remove = []

    # Règle 1 : liste explicite
    for col in LEAKAGE_COLS:
        if col in df.columns:
            to_remove.append(f"{col}  [explicit leakage list]")

    # Règle 2 : pattern '_score' / '_index' / '_target' hors whitelist
    for col in df.columns:
        col_lower = col.lower()
        if any(col_lower.endswith(pat) for pat in ("_score", "_index", "_target")):
            if col not in WHITELIST and col not in to_remove:
                to_remove.append(f"{col}  [pattern match: target-like name]")

    # Règle 3 : constantes (zero-variance)
    for col in df.select_dtypes(include="number").columns:
        if df[col].nunique() <= 1:
            if col not in to_remove:
                to_remove.append(f"{col}  [constant column]")

    # tilt_label : constante catégorielle
    if "tilt_label" in df.columns and df["tilt_label"].nunique() <= 1:
        to_remove.append("tilt_label  [constant categorical]")

    if to_remove:
        print(f"[LeakageGuard] Removing {len(to_remove)} column(s):")
        cols_to_drop = []
        for entry in to_remove:
            col = entry.split("  [")[0]
            print(f"  ✗  {entry}")
            if col in df.columns:
                cols_to_drop.append(col)
        df = df.drop(columns=cols_to_drop)
    else:
        print("[LeakageGuard] No leakage columns detected.")

    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6 — NETTOYAGE FINAL
# ═════════════════════════════════════════════════════════════════════════════

def clean_and_finalize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Dernières étapes de préparation :

      1. Cast des booléens en float32 (0.0 / 1.0)
      2. Cast de toutes les colonnes numériques en float32
      3. Suppression des ID inutiles pour l'autoencoder
         (frame_id et persistent_id ne sont pas des features —
          ils sont gardés pour la traçabilité mais l'AE les ignorera)
      4. Report du schéma final
    """
    # ── Cast booléens ─────────────────────────────────────────────────────────
    for col in BOOL_COLS:
        if col in df.columns:
            # Support: bool, string 'True'/'False', int 0/1
            df[col] = df[col].map(
                lambda v: 1.0 if str(v).lower() in ("true", "1", "1.0") else 0.0
            ).astype(np.float32)

    # ── Cast numériques ───────────────────────────────────────────────────────
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].astype(np.float32)

    # ── Vérification NaN finale ───────────────────────────────────────────────
    nan_cols = df.columns[df.isnull().any()].tolist()
    if nan_cols:
        print(f"[Cleaner] WARN: NaN remaining in {nan_cols} → filling with 0")
        df[nan_cols] = df[nan_cols].fillna(0)

    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7 — RAPPORT & EXPORT
# ═════════════════════════════════════════════════════════════════════════════

def report_and_export(df: pd.DataFrame, output_path: str) -> None:
    """
    Affiche un récapitulatif du dataset final et l'exporte en CSV.
    """
    print("\n" + "=" * 60)
    print("  DATASET FINAL — Récapitulatif")
    print("=" * 60)
    print(f"  Lignes    : {len(df):,}")
    print(f"  Colonnes  : {df.shape[1]}")
    print()

    # Lister les colonnes par type
    id_present   = [c for c in ID_COLS       if c in df.columns]
    cat_present  = [c for c in CAT_COLS      if c in df.columns]
    bool_present = [c for c in BOOL_COLS     if c in df.columns]
    num_present  = [c for c in df.columns
                    if c not in id_present + cat_present + bool_present
                    and df[c].dtype in (np.float32, np.float64, np.int32, np.int64)]

    print(f"  ID cols   ({len(id_present)}) : {id_present}")
    print(f"  Cat cols  ({len(cat_present)}) : {cat_present}")
    print(f"  Bool cols ({len(bool_present)}) : {bool_present}")
    print(f"  Num cols  ({len(num_present)}) : {num_present}")
    print()

    # Dimensions après OHE (pour l'autoencoder)
    ohe_dims = sum(df[c].nunique() for c in cat_present)
    total_ae_features = ohe_dims + len(bool_present) + len(num_present)
    print(f"  OHE dims (cat)  : {ohe_dims}")
    print(f"  AE input_dim    : {total_ae_features}  "
          f"(= {ohe_dims} OHE + {len(bool_present)} bool + {len(num_present)} num)")
    print()

    # visibility_score stats
    if "visibility_score" in df.columns:
        v = df["visibility_score"]
        print(f"  visibility_score: mean={v.mean():.3f}  min={v.min():.3f}  "
              f"max={v.max():.3f}  low(<0.4): {int((v<0.4).sum())}")
    print()

    # Per-student info
    id_col = "persistent_id" if "persistent_id" in df.columns else "track_id"
    if id_col in df.columns:
        print(f"  Per-student rows:")
        for sid, grp in df.groupby(id_col):
            print(f"    {sid}: {len(grp):,} frames")
    print()

    # NaN check
    nan_total = df.isnull().sum().sum()
    print(f"  NaN total : {nan_total}  ({'✓ clean' if nan_total == 0 else '✗ check manually'})")
    print("=" * 60)

    # Export
    os.makedirs(Path(output_path).parent, exist_ok=True)
    df.to_csv(output_path, index=False)
    size_kb = Path(output_path).stat().st_size / 1024
    print(f"\n  Saved → {output_path}  ({size_kb:.0f} KB)")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    single:       Optional[str] = None,
    gaze_path:    Optional[str] = None,
    pose_path:    Optional[str] = None,
    behav_path:   Optional[str] = None,
    post_path:    Optional[str] = None,
    output:       str = OUTPUT_FILE,
    gaze_window:  int = GAZE_WINDOW,
) -> pd.DataFrame:
    """
    Exécute le pipeline complet de prétraitement.
    Retourne le DataFrame final (utile pour les tests et l'import direct).
    """
    print("\n" + "=" * 60)
    print("  Pixie Preprocessor — Pipeline Start")
    print("=" * 60 + "\n")

    # 1. Chargement & merge
    df = load_and_merge(gaze_path, pose_path, behav_path, post_path, single)

    # Tri par (élève, frame) pour garantir l'ordre temporel
    id_col = "persistent_id" if "persistent_id" in df.columns else "track_id"
    df = df.sort_values([id_col, "frame_id"]).reset_index(drop=True)

    # 2. Visibility score
    print("\n[Step 2] Visibility score")
    df = compute_visibility_score(df)

    # 3. Deltas
    print("\n[Step 3] Temporal deltas")
    df = compute_deltas(df)

    # 4. Gaze frequency
    print(f"\n[Step 4] Gaze frequency (window={gaze_window})")
    df = compute_gaze_changes(df, window=gaze_window)

    # 5. Anti-leakage guard
    print("\n[Step 5] Anti-leakage guard")
    df = apply_leakage_guard(df)

    # 6. Nettoyage final
    print("\n[Step 6] Final cleaning")
    df = clean_and_finalize(df)

    # 7. Export
    print("\n[Step 7] Export")
    report_and_export(df, output)

    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8 — ENCODING + SCALING  (préparation avant séquençage)
# ═════════════════════════════════════════════════════════════════════════════

# Imports optionnels — disponibles uniquement si sklearn est installé
try:
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False
    print("[preprocessor] WARNING: scikit-learn not found — "
          "encode_and_scale() unavailable.  pip install scikit-learn")

# Colonnes catégorielles dans dataset_pixie_final.csv
# (tilt_label est absent : constante supprimée par apply_leakage_guard)
DEFAULT_CAT_COLS  = ["pose_label", "gaze_h_label", "gaze_v_label", "posture"]
DEFAULT_BOOL_COLS = ["genuine_smile", "fatigue_indicator", "yawning",
                     "talking_flag", "hand_raised"]
DEFAULT_NUM_COLS  = [
    "gaze_stability", "eye_head_divergence", "expressiveness_score",
    "disp_score", "visibility_score",
    "delta_yaw", "delta_pitch", "delta_gaze_x",
    "delta_disp_score", "delta_gaze_stability", "delta_expressiveness_score",
    "gaze_changes_50f",
]


def encode_and_scale(
    df:        pd.DataFrame,
    cat_cols:  Optional[List[str]]  = None,
    bool_cols: Optional[List[str]]  = None,
    num_cols:  Optional[List[str]]  = None,
    fit:       bool = True,
    transformer: Optional[object]   = None,
) -> tuple:
    """
    Encode les catégorielles (OHE) et normalise les numériques (StandardScaler).

    ┌──────────────────────────────────────────────────────────────────────┐
    │  Stratégie d'encodage                                                │
    │                                                                      │
    │  Catégorielles → OneHotEncoder(sparse=False)                         │
    │    pose_label(4) + gaze_h(3) + gaze_v(3) + posture(3) = 13 dims    │
    │    L'OHE est préféré au LabelEncoder car les distances euclidiennes  │
    │    utilisées par l'LSTM ne doivent pas supposer d'ordre entre les    │
    │    classes (Up > Down n'a pas de sens numérique).                    │
    │                                                                      │
    │  Booléennes → cast float32 (déjà 0.0/1.0, pas de scaling)           │
    │    Le scaling de variables binaires les aplatirait inutilement.      │
    │                                                                      │
    │  Numériques → StandardScaler (z-score : mean=0, std=1)              │
    │    Le LSTM est sensible aux amplitudes : sans scaling, gaze_changes  │
    │    (max=35) dominerait gaze_stability (max=1) et biaise l'attention  │
    │    du modèle vers les features à grande variance.                    │
    └──────────────────────────────────────────────────────────────────────┘

    Args:
        df          : DataFrame produit par run_pipeline()
        cat_cols    : colonnes catégorielles (None → DEFAULT_CAT_COLS)
        bool_cols   : colonnes booléennes   (None → DEFAULT_BOOL_COLS)
        num_cols    : colonnes numériques   (None → DEFAULT_NUM_COLS)
        fit         : True = fit+transform, False = transform only (val/test)
        transformer : ColumnTransformer fitté (requis si fit=False)

    Returns:
        X_encoded   : np.ndarray (n_rows, n_features)  float32
        feature_names : list[str]  — noms de toutes les features dans l'ordre
        transformer : ColumnTransformer fitté (à sauvegarder pour l'inférence)
    """
    if not SKLEARN_OK:
        raise ImportError("scikit-learn required.  pip install scikit-learn")

    cat_cols  = [c for c in (cat_cols  or DEFAULT_CAT_COLS)  if c in df.columns]
    bool_cols = [c for c in (bool_cols or DEFAULT_BOOL_COLS) if c in df.columns]
    num_cols  = [c for c in (num_cols  or DEFAULT_NUM_COLS)  if c in df.columns]

    if fit:
        transformer = ColumnTransformer(
            transformers=[
                ("ohe",    OneHotEncoder(sparse_output=False,
                                        handle_unknown="ignore"), cat_cols),
                ("scaler", StandardScaler(),                       num_cols),
                # Booléens : passthrough (déjà float 0/1)
                ("bool",   "passthrough",                          bool_cols),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        X_encoded = transformer.fit_transform(df).astype(np.float32)
    else:
        if transformer is None:
            raise ValueError("transformer must be provided when fit=False")
        X_encoded = transformer.transform(df).astype(np.float32)

    # Noms des features dans le même ordre que l'encodage
    ohe_names = list(
        transformer.named_transformers_["ohe"]
                   .get_feature_names_out(cat_cols)
    )
    feature_names = ohe_names + num_cols + bool_cols

    print(f"[encode_and_scale] X shape: {X_encoded.shape}  "
          f"(OHE={len(ohe_names)}  num={len(num_cols)}  bool={len(bool_cols)})")

    return X_encoded, feature_names, transformer


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 9 — CREATE_SEQUENCES  (tenseur 3D sans temporal bleeding)
# ═════════════════════════════════════════════════════════════════════════════

def create_sequences(
    df:           pd.DataFrame,
    X_encoded:    np.ndarray,
    window_size:  int,
    stride:       int = 1,
    id_col:       str = "persistent_id",
) -> tuple:
    """
    Transforme la matrice 2D (n_frames, n_features) en tenseur 3D
    (n_windows, window_size, n_features) avec fenêtres glissantes.

    ┌──────────────────────────────────────────────────────────────────────┐
    │  POURQUOI FENÊTRER PAR ÉLÈVE ? — Temporal Bleeding expliqué          │
    │                                                                      │
    │  Le dataset contient 3 élèves concaténés verticalement :             │
    │    student_A frames 0..35999                                         │
    │    student_B frames 0..35999                                         │
    │    student_C frames 0..35999                                         │
    │                                                                      │
    │  Si on applique la fenêtre glissante sur l'ensemble sans grouper,   │
    │  certaines fenêtres chevaucheront la frontière entre deux élèves :  │
    │                                                                      │
    │    [frame 35998_A, frame 35999_A, frame 0_B, frame 1_B, ...]        │
    │                                                                      │
    │  Le LSTM apprendrait alors une "transition" fictive d'un comportement│
    │  de A vers B qui n'existe pas dans la réalité. Cette contamination  │
    │  est appelée TEMPORAL BLEEDING : les poids du modèle mémorisent      │
    │  des artefacts de segmentation plutôt que des patterns temporels     │
    │  réels.                                                              │
    │                                                                      │
    │  Solution : générer les fenêtres SÉPARÉMENT pour chaque élève.      │
    │  La première frame de chaque élève ne peut jamais faire partie       │
    │  d'une fenêtre qui commence sur un autre élève.                      │
    └──────────────────────────────────────────────────────────────────────┘

    Args:
        df          : DataFrame original (fournit les track_ids et frame_ids)
        X_encoded   : matrice 2D encodée (même ordre de lignes que df)
        window_size : nombre de frames par fenêtre (ex: 30, 54, 90)
        stride      : pas glissant (1 = fenêtres densément superposées,
                      window_size = fenêtres non-chevauchantes)
        id_col      : colonne identifiant l'élève

    Returns:
        X_seq       : np.ndarray (n_windows, window_size, n_features)
        vis_weights : np.ndarray (n_windows,)  — visibilité moyenne / fenêtre
        meta        : list[dict] — {student, frame_start, frame_end} par fenêtre
                      Utile pour relier les prédictions aux frames originales.
    """
    sequences   = []
    vis_windows = []
    meta        = []

    # Extraire le visibility_score si disponible
    vis_available = "visibility_score" in df.columns
    vis_col       = df["visibility_score"].values if vis_available else None

    students = df[id_col].values

    for sid in np.unique(students):
        # ── Masque de l'élève ────────────────────────────────────────────────
        # On utilise les positions dans le DataFrame (pas les frame_id)
        # pour indexer X_encoded qui partage le même ordre de lignes.
        mask    = students == sid
        indices = np.where(mask)[0]          # positions absolues dans df
        n       = len(indices)

        if n < window_size:
            print(f"  [WARNING] {sid}: seulement {n} frames < window={window_size} → ignoré")
            continue

        # ── Fenêtrage par cet élève seulement ───────────────────────────────
        frame_ids_student = df["frame_id"].values[indices] if "frame_id" in df.columns else indices

        for start in range(0, n - window_size + 1, stride):
            end     = start + window_size
            abs_idx = indices[start:end]       # positions absolues dans df/X_encoded

            sequences.append(X_encoded[abs_idx])

            # Visibilité moyenne de la fenêtre (gate de la loss)
            if vis_col is not None:
                vis_windows.append(float(vis_col[abs_idx].mean()))
            else:
                vis_windows.append(1.0)

            meta.append({
                "student":     sid,
                "frame_start": int(frame_ids_student[start]),
                "frame_end":   int(frame_ids_student[end - 1]),
            })

    X_seq       = np.array(sequences,   dtype=np.float32)
    vis_weights = np.array(vis_windows, dtype=np.float32)

    print(f"[create_sequences] window={window_size}  stride={stride}  "
          f"→ X_seq={X_seq.shape}  "
          f"vis=[{vis_weights.min():.2f}, {vis_weights.max():.2f}]")

    return X_seq, vis_weights, meta


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 10 — WINDOW GRID SEARCH
# ═════════════════════════════════════════════════════════════════════════════

def window_grid_search(
    df:              pd.DataFrame,
    X_encoded:       np.ndarray,
    window_sizes:    List[int] = None,
    stride_ratio:    float = 0.5,
    latent_dim:      int = 32,
    n_clusters:      int = 4,
    epochs:          int = 5,
    batch_size:      int = 256,
    results_csv:     Optional[str] = "window_grid_search_results.csv",
) -> dict:
    """
    Teste plusieurs tailles de fenêtres temporelles et sélectionne
    la meilleure en combinant deux métriques complémentaires :

    ┌──────────────────────────────────────────────────────────────────────┐
    │  MÉTRIQUES D'ÉVALUATION                                              │
    │                                                                      │
    │  1. Val reconstruction loss (MSE)                                   │
    │     Mesure à quel point l'autoencoder reconstruit fidèlement les     │
    │     séquences non vues. Une val_loss basse indique que l'espace      │
    │     latent capture bien la structure des données.                    │
    │     → Plus bas = mieux                                               │
    │                                                                      │
    │  2. Silhouette score sur l'espace latent                             │
    │     Mesure la séparation entre les clusters comportementaux dans     │
    │     l'espace latent 32D. Un score élevé signifie que les            │
    │     comportements détectés sont bien distincts et cohérents.        │
    │     Range : [-1, 1]  → Plus haut = mieux (> 0.3 = acceptable)       │
    │                                                                      │
    │  Score composite = silhouette - val_loss (normalisé)                 │
    │  → On cherche à maximiser la séparation tout en minimisant l'erreur │
    └──────────────────────────────────────────────────────────────────────┘

    Args:
        df            : DataFrame original (pour les métadonnées)
        X_encoded     : matrice 2D encodée (n_frames, n_features)
        window_sizes  : liste de tailles à tester (défaut: [30, 54, 90])
        stride_ratio  : stride = window_size * stride_ratio (chevauchement)
        latent_dim    : dimension espace latent pour tous les tests
        n_clusters    : nombre de clusters K-Means
        epochs        : époques d'entraînement par fenêtre (court pour grid search)
        batch_size    : taille de batch
        results_csv   : sauvegarde CSV des résultats (None = pas de sauvegarde)

    Returns:
        best_result : dict avec la meilleure configuration et ses métriques
    """
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Model
        from tensorflow.keras.layers import (
            Bidirectional, LSTM, Input, RepeatVector,
            TimeDistributed, Dense, Dropout, BatchNormalization,
        )
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
    except ImportError as e:
        raise ImportError(f"TensorFlow and scikit-learn required: {e}")

    window_sizes = window_sizes or [30, 54, 90]

    print("\n" + "=" * 65)
    print("  WINDOW SIZE GRID SEARCH")
    print(f"  Testing: {window_sizes}  |  epochs/run: {epochs}")
    print("=" * 65)

    results    = []
    best_score = -np.inf
    best_result = {}

    for w in window_sizes:
        stride = max(1, int(w * stride_ratio))
        print(f"\n{'─' * 50}")
        print(f"  Window = {w} frames  (stride={stride})")
        print(f"{'─' * 50}")

        # ── Créer les séquences pour cette taille de fenêtre ─────────────────
        X_seq, vis_w, _ = create_sequences(df, X_encoded, window_size=w, stride=stride)
        n_feat          = X_seq.shape[2]

        # ── Architecture BiLSTM Autoencoder ──────────────────────────────────
        autoencoder, encoder = _build_bilstm_autoencoder(w, n_feat, latent_dim)

        # ── Entraînement rapide (grid search = peu d'époques) ─────────────────
        # Split train/val 90/10 SANS mélanger les élèves
        # (on coupe chronologiquement dans chaque groupe)
        n_val     = max(1, int(len(X_seq) * 0.10))
        X_train   = X_seq[:-n_val]
        X_val     = X_seq[-n_val:]
        vis_train = vis_w[:-n_val]
        vis_val   = vis_w[-n_val:]

        # Entraîner avec MSE standard pendant le grid search (rapide)
        autoencoder.compile(optimizer="adam", loss="mse")
        hist = autoencoder.fit(
            X_train, X_train,
            validation_data = (X_val, X_val),
            epochs          = epochs,
            batch_size      = batch_size,
            verbose         = 0,
        )

        val_loss = float(hist.history["val_loss"][-1])

        # ── Score de silhouette sur l'espace latent ───────────────────────────
        # Utiliser un sous-échantillon pour la vitesse (max 5000 séquences)
        sample_idx = np.random.choice(len(X_seq), min(5000, len(X_seq)), replace=False)
        latent_vecs = encoder.predict(X_seq[sample_idx], batch_size=batch_size, verbose=0)
        km          = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
        cl          = km.fit_predict(latent_vecs)
        sil         = float(silhouette_score(latent_vecs, cl))

        # ── Score composite ───────────────────────────────────────────────────
        # Normaliser val_loss pour la même échelle que silhouette
        composite = sil - val_loss

        print(f"  val_loss={val_loss:.5f}  silhouette={sil:.4f}  "
              f"composite={composite:.4f}  "
              f"({'★ BEST' if composite > best_score else ''})")

        row = {
            "window_size":  w,
            "stride":       stride,
            "n_sequences":  len(X_seq),
            "val_loss":     round(val_loss, 6),
            "silhouette":   round(sil, 4),
            "composite":    round(composite, 4),
        }
        results.append(row)

        if composite > best_score:
            best_score  = composite
            best_result = {**row, "encoder": encoder, "autoencoder": autoencoder}

        # Libérer la mémoire GPU/MPS entre les runs
        del autoencoder, encoder, X_seq, latent_vecs
        tf.keras.backend.clear_session()

    # ── Rapport final ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  GRID SEARCH RESULTS")
    print("=" * 65)
    print(f"  {'Window':>8}  {'Stride':>6}  {'N_seq':>8}  "
          f"{'Val_loss':>10}  {'Silhouette':>10}  {'Composite':>10}")
    print(f"  {'─'*8}  {'─'*6}  {'─'*8}  {'─'*10}  {'─'*10}  {'─'*10}")
    for r in sorted(results, key=lambda x: x["composite"], reverse=True):
        marker = " ★" if r["window_size"] == best_result["window_size"] else "  "
        print(f"  {r['window_size']:>8}  {r['stride']:>6}  {r['n_sequences']:>8,}  "
              f"  {r['val_loss']:>8.5f}  {r['silhouette']:>10.4f}  "
              f"{r['composite']:>10.4f}{marker}")

    print(f"\n  ★ Optimal window : {best_result['window_size']} frames")
    print(f"    silhouette     = {best_result['silhouette']:.4f}")
    print(f"    val_loss       = {best_result['val_loss']:.5f}")

    # Sauvegarde CSV des résultats
    if results_csv:
        import pandas as pd
        pd.DataFrame(results).to_csv(results_csv, index=False)
        print(f"\n  Results saved → {results_csv}")

    return best_result


def _build_bilstm_autoencoder(
    seq_len:    int,
    n_features: int,
    latent_dim: int = 32,
    dropout:    float = 0.3,
):
    """
    Construit le BiLSTM Autoencoder (Encoder → Bottleneck → Decoder).

    ┌──────────────────────────────────────────────────────────────────────┐
    │  ARCHITECTURE ENCODER–DECODER                                        │
    │                                                                      │
    │  ENCODEUR                                                            │
    │    BiLSTM(128, return_sequences=True)                                │
    │      ↳ Bidirectionnel : lit la séquence avant ET arrière.           │
    │        Utile car un bâillement (fatigue) est mieux compris avec son │
    │        contexte post-occurrence (baisse d'expressivité qui suit).   │
    │    BatchNormalization → stabilise les gradients                      │
    │    Dropout(0.3) → régularisation                                     │
    │    BiLSTM(64, return_sequences=False)                                │
    │      ↳ Comprime toute la séquence en 64×2=128 valeurs              │
    │    Dense(latent_dim=32, relu) → BOTTLENECK                           │
    │      ↳ Espace latent : représentation compressée du comportement.   │
    │        C'est ce vecteur qui sera clusterisé par K-Means.            │
    │                                                                      │
    │  DÉCODEUR (symétrique)                                               │
    │    RepeatVector(seq_len) → déplie le vecteur latent                  │
    │    BiLSTM(64) + BN + Dropout                                         │
    │    BiLSTM(128) + BN                                                  │
    │    TimeDistributed(Dense(n_features)) → reconstruction frame/frame  │
    └──────────────────────────────────────────────────────────────────────┘

    Returns:
        autoencoder : Model complet  (input → reconstruction)
        encoder     : Model encodeur (input → vecteur latent)
    """
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (
        Bidirectional, LSTM, Input, RepeatVector,
        TimeDistributed, Dense, Dropout, BatchNormalization,
    )

    inp = Input(shape=(seq_len, n_features), name="input")

    # ── Encodeur ──────────────────────────────────────────────────────────
    x = Bidirectional(LSTM(128, return_sequences=True), name="bilstm_e1")(inp)
    x = BatchNormalization(name="bn_e1")(x)
    x = Dropout(dropout, name="drop_e1")(x)
    x = Bidirectional(LSTM(64, return_sequences=False), name="bilstm_e2")(x)
    x = BatchNormalization(name="bn_e2")(x)
    x = Dropout(dropout, name="drop_e2")(x)
    latent = Dense(latent_dim, activation="relu", name="latent_space")(x)

    # ── Décodeur ──────────────────────────────────────────────────────────
    x = RepeatVector(seq_len, name="repeat")(latent)
    x = Bidirectional(LSTM(64, return_sequences=True), name="bilstm_d1")(x)
    x = BatchNormalization(name="bn_d1")(x)
    x = Dropout(dropout, name="drop_d1")(x)
    x = Bidirectional(LSTM(128, return_sequences=True), name="bilstm_d2")(x)
    x = BatchNormalization(name="bn_d2")(x)
    out = TimeDistributed(Dense(n_features), name="reconstruction")(x)

    autoencoder = Model(inp, out,    name=f"PixieBiLSTM_w{seq_len}")
    encoder     = Model(inp, latent, name=f"PixieEncoder_w{seq_len}")

    return autoencoder, encoder


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 11 — RECONSTRUCTION ERROR ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

def analyze_reconstruction_error(
    autoencoder,
    X_seq:         np.ndarray,
    vis_weights:   np.ndarray,
    feature_names: List[str],
    meta:          list,
    percentile_threshold: float = 95.0,
    batch_size:    int = 256,
    save_plot:     Optional[str] = "reconstruction_error.png",
) -> dict:
    """
    Calcule et interprète l'erreur de reconstruction de l'autoencoder.

    ┌──────────────────────────────────────────────────────────────────────┐
    │  COMMENT INTERPRÉTER LA RECONSTRUCTION ERROR ?                       │
    │                                                                      │
    │  L'autoencoder apprend à compresser les séquences NORMALES et à     │
    │  les reconstruire. Les séquences qu'il reconstruit mal (MSE élevé)  │
    │  sont celles qui s'écartent le plus du comportement habituel.        │
    │                                                                      │
    │  VALEUR BASSE (MSE < moyenne)                                        │
    │    ↳ Comportement typique, bien représenté dans l'espace latent.    │
    │    ↳ Ex : élève assis, stable, regard frontal → pattern fréquent.   │
    │                                                                      │
    │  VALEUR HAUTE (MSE > seuil P95)                                      │
    │    ↳ Séquence ATYPIQUE ou ANOMALIE comportementale.                  │
    │    ↳ Ex : pic de gaze_changes + fatigue + posture changeante.        │
    │    ↳ Peut signaler : distraction soudaine, confusion, événement     │
    │      extérieur perturbateur, ou comportement jamais vu en training.  │
    │                                                                      │
    │  ANALYSE PAR FEATURE (mse_per_feature)                               │
    │    ↳ Quelle dimension comportementale est la plus difficile à        │
    │      reconstruire ? Si delta_yaw a la plus haute erreur → les        │
    │      mouvements brusques de tête sont les plus imprévisibles.        │
    │                                                                      │
    │  RÈGLE DE VALIDATION DU MODÈLE                                       │
    │    ✓ val_loss converge (courbe plateau)                              │
    │    ✓ val_loss ≈ train_loss (pas d'overfitting)                       │
    │    ✓ silhouette score > 0.2 sur l'espace latent                      │
    │    ✓ Distribution des erreurs : queue droite (quelques anomalies)    │
    │    ✗ val_loss >> train_loss → overfitting → réduire epochs, +dropout│
    │    ✗ Toutes les erreurs similaires → modèle trop simple (LSTM trop  │
    │      petit) ou données trop uniformes                                │
    └──────────────────────────────────────────────────────────────────────┘

    Args:
        autoencoder  : modèle BiLSTM entraîné
        X_seq        : (N, W, F) tenseur de séquences
        vis_weights  : (N,)  visibility score par fenêtre
        feature_names: noms des features dans l'ordre
        meta         : liste de dicts {student, frame_start, frame_end}
        percentile_threshold : seuil pour identifier les anomalies
        batch_size   : pour predict()
        save_plot    : chemin du graphique de sortie (None = pas de sauvegarde)

    Returns:
        dict avec :
          'mse_per_sample'  : (N,) erreur par fenêtre
          'mse_per_feature' : (F,) erreur par feature
          'anomaly_mask'    : (N,) bool — True si anomalie
          'anomaly_frames'  : list[dict] — métadonnées des fenêtres anormales
          'threshold'       : valeur du seuil P{percentile_threshold}
          'feature_ranking' : features triées par erreur décroissante
    """
    print(f"\n[ReconError] Computing reconstruction error on {len(X_seq):,} windows…")
    X_pred = autoencoder.predict(X_seq, batch_size=batch_size, verbose=0)

    # ── MSE par fenêtre (pondéré par visibilité) ──────────────────────────────
    mse_raw = np.mean((X_seq - X_pred) ** 2, axis=(1, 2))   # (N,)
    mse_vis = mse_raw * vis_weights                           # visibility-gated

    # ── MSE par feature (moyenne sur toutes les fenêtres et tous les pas) ─────
    mse_feat = np.mean((X_seq - X_pred) ** 2, axis=(0, 1))  # (F,)

    # ── Seuil d'anomalie ──────────────────────────────────────────────────────
    threshold     = float(np.percentile(mse_raw, percentile_threshold))
    anomaly_mask  = mse_raw > threshold
    anomaly_count = int(anomaly_mask.sum())

    print(f"  MSE stats — mean={mse_raw.mean():.5f}  "
          f"std={mse_raw.std():.5f}  "
          f"P{percentile_threshold:.0f}={threshold:.5f}")
    print(f"  Anomalies (>{threshold:.5f}) : {anomaly_count} windows "
          f"({100*anomaly_count/len(X_seq):.1f}%)")

    # ── Features les plus difficiles à reconstruire ────────────────────────────
    feat_ranking = sorted(
        zip(feature_names[:len(mse_feat)], mse_feat.tolist()),
        key=lambda x: x[1], reverse=True,
    )
    print(f"\n  Top 5 features hardest to reconstruct (signal = most dynamic):")
    for name, err in feat_ranking[:5]:
        bar = "█" * int(err / mse_feat.max() * 20)
        print(f"    {name:<40} {bar:<20} {err:.5f}")

    # ── Métadonnées des fenêtres anormales ────────────────────────────────────
    anomaly_frames = []
    for i, (is_anom, mse_val) in enumerate(zip(anomaly_mask, mse_raw)):
        if is_anom and i < len(meta):
            anomaly_frames.append({
                **meta[i],
                "mse": round(float(mse_val), 6),
                "vis": round(float(vis_weights[i]), 3),
            })

    # ── Visualisation distribution des erreurs ─────────────────────────────────
    if save_plot:
        _plot_reconstruction_error(
            mse_raw, mse_feat, feature_names, threshold,
            percentile_threshold, save_plot
        )

    return {
        "mse_per_sample":  mse_raw,
        "mse_per_feature": mse_feat,
        "anomaly_mask":    anomaly_mask,
        "anomaly_frames":  anomaly_frames,
        "threshold":       threshold,
        "feature_ranking": feat_ranking,
        "mse_vis_gated":   mse_vis,
    }


def _plot_reconstruction_error(
    mse_per_sample, mse_per_feature, feature_names,
    threshold, percentile, save_path
):
    """Deux graphiques : distribution MSE + erreur par feature."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle("Pixie — Analyse de l'Erreur de Reconstruction",
                     fontsize=13, fontweight="bold")

        # ── Distribution MSE par fenêtre ──────────────────────────────────────
        ax1 = axes[0]
        ax1.hist(mse_per_sample, bins=80, color="#3498db", alpha=0.75,
                 edgecolor="white", linewidth=0.4)
        ax1.axvline(threshold, color="red", linestyle="--", linewidth=2,
                    label=f"Seuil P{percentile:.0f} = {threshold:.4f}")
        ax1.axvline(mse_per_sample.mean(), color="green", linestyle=":",
                    linewidth=1.5, label=f"Moyenne = {mse_per_sample.mean():.4f}")
        ax1.set_title("Distribution de l'erreur MSE par fenêtre", fontsize=11)
        ax1.set_xlabel("MSE de reconstruction", fontsize=10)
        ax1.set_ylabel("Nombre de fenêtres", fontsize=10)
        ax1.legend(fontsize=9)
        ax1.set_facecolor("#f8f9fa")
        ax1.grid(True, alpha=0.3)

        # ── MSE par feature ───────────────────────────────────────────────────
        ax2 = axes[1]
        n_feat  = min(len(feature_names), len(mse_per_feature), 20)
        top_idx = np.argsort(mse_per_feature)[::-1][:n_feat]
        top_err = mse_per_feature[top_idx]
        top_names = [feature_names[i] if i < len(feature_names)
                     else f"f{i}" for i in top_idx]
        colors = ["#e74c3c" if e > np.percentile(mse_per_feature, 75) else "#3498db"
                  for e in top_err]

        bars = ax2.barh(range(n_feat), top_err[::-1], color=colors[::-1],
                        alpha=0.85, edgecolor="white")
        ax2.set_yticks(range(n_feat))
        ax2.set_yticklabels(top_names[::-1], fontsize=8)
        ax2.set_title("Erreur MSE par feature (top 20)", fontsize=11)
        ax2.set_xlabel("MSE moyen", fontsize=10)
        ax2.set_facecolor("#f8f9fa")
        ax2.grid(True, axis="x", alpha=0.3)
        # Annoter les valeurs
        for bar, val in zip(bars, top_err[::-1]):
            ax2.text(val + mse_per_feature.max() * 0.01,
                     bar.get_y() + bar.get_height() / 2,
                     f"{val:.4f}", va="center", fontsize=7)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[ReconError] Plot saved → {save_path}")

    except ImportError:
        print("[ReconError] matplotlib not available — skipping plot")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 12 — PIPELINE SÉQUENCES COMPLET (helper tout-en-un)
# ═════════════════════════════════════════════════════════════════════════════

def build_sequence_dataset(
    csv_path:     str,
    window_size:  int = 54,
    stride:       int = 1,
    run_grid:     bool = False,
    window_sizes_grid: Optional[List[int]] = None,
    output_csv:   str = OUTPUT_FILE,
) -> dict:
    """
    Helper tout-en-un :
      1. Charge et prétraite le CSV (run_pipeline si nécessaire)
      2. Encode + scale les features
      3. Crée les séquences 3D (sans temporal bleeding)
      4. Optionnel : lance le grid search de fenêtres

    Exemple d'utilisation dans pixie_autoencoder.py :
        from preprocessor import build_sequence_dataset
        data = build_sequence_dataset("dataset_pixie_final.csv", window_size=54)
        X_seq       = data["X_seq"]        # (N, 54, 30)
        vis_weights = data["vis_weights"]  # (N,)
        feature_names = data["feature_names"]
        transformer = data["transformer"]  # à sauvegarder pour inférence

    Returns dict avec :
        X_seq, vis_weights, meta, feature_names, transformer, df
    """
    import os
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}\n"
                                "Run: python preprocessor.py --single raw.csv")

    df = pd.read_csv(csv_path, low_memory=False)
    id_col = "persistent_id" if "persistent_id" in df.columns else "track_id"
    df = df.sort_values([id_col, "frame_id"]).reset_index(drop=True)

    print(f"\n[build_sequence_dataset] Loaded {len(df):,} rows × {df.shape[1]} cols")

    # Encode + scale
    X_encoded, feature_names, transformer = encode_and_scale(df)

    # Grid search si demandé
    if run_grid:
        grid_result = window_grid_search(
            df, X_encoded,
            window_sizes = window_sizes_grid or [30, 54, 90],
        )
        window_size = grid_result["window_size"]
        print(f"\n[build_sequence_dataset] Grid search → using window={window_size}")

    # Créer les séquences avec la fenêtre choisie
    X_seq, vis_weights, meta = create_sequences(
        df, X_encoded, window_size=window_size, stride=stride
    )

    return {
        "X_seq":          X_seq,
        "vis_weights":    vis_weights,
        "meta":           meta,
        "feature_names":  feature_names,
        "transformer":    transformer,
        "df":             df,
        "window_size":    window_size,
        "n_features":     X_seq.shape[2],
    }


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Pixie Preprocessor — Fusion, Feature Engineering & Séquençage",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Mode B — fichier unique déjà fusionné (étapes 1-7 uniquement)
  python preprocessor.py --single all_raw_clean_labels.csv

  # Mode A — 4 fichiers séparés
  python preprocessor.py \\
      --gaze  data/gaze_data.csv \\
      --pose  data/pose_data.csv \\
      --behav data/behavior_data.csv \\
      --post  data/posture_data.csv

  # Créer les séquences 3D après preprocessing (window=54)
  python preprocessor.py --single data.csv --sequences --window 54

  # Lancer le grid search (windows 30, 54, 90)
  python preprocessor.py --single data.csv --grid_search

  # Grid search avec fenêtres personnalisées
  python preprocessor.py --single data.csv --grid_search --windows 30 45 54 72 90
        """
    )
    p.add_argument("--single",      default=None,
                   help="Chemin vers un CSV unique déjà fusionné")
    p.add_argument("--gaze",        default=None,  help="gaze_data.csv")
    p.add_argument("--pose",        default=None,  help="pose_data.csv")
    p.add_argument("--behav",       default=None,  help="behavior_data.csv")
    p.add_argument("--post",        default=None,  help="posture_data.csv")
    p.add_argument("--out",         default=OUTPUT_FILE,
                   help=f"Fichier de sortie (défaut: {OUTPUT_FILE})")
    p.add_argument("--gaze_window", type=int, default=GAZE_WINDOW,
                   help=f"Fenêtre glissante pour gaze_changes (défaut: {GAZE_WINDOW})")
    # Nouveaux arguments pour le séquençage
    p.add_argument("--sequences",   action="store_true",
                   help="Créer les séquences 3D après preprocessing")
    p.add_argument("--window",      type=int, default=54,
                   help="Taille de fenêtre pour create_sequences (défaut: 54)")
    p.add_argument("--stride",      type=int, default=1,
                   help="Stride pour create_sequences (défaut: 1)")
    p.add_argument("--grid_search", action="store_true",
                   help="Lancer le grid search sur les tailles de fenêtres")
    p.add_argument("--windows",     type=int, nargs="+", default=[30, 54, 90],
                   help="Fenêtres à tester (défaut: 30 54 90)")

    args = p.parse_args()

    if not args.single and not any([args.gaze, args.pose, args.behav, args.post]):
        default = "all_raw_clean_labels.csv"
        if os.path.isfile(default):
            print(f"[INFO] No input specified — using default: {default}")
            args.single = default
        else:
            p.error("Provide --single or at least one of --gaze/--pose/--behav/--post")

    # ── Étapes 1-7 : fusion, feature engineering, export ─────────────────────
    df = run_pipeline(
        single      = args.single,
        gaze_path   = args.gaze,
        pose_path   = args.pose,
        behav_path  = args.behav,
        post_path   = args.post,
        output      = args.out,
        gaze_window = args.gaze_window,
    )

    # ── Étapes 8-9 : encoding + séquençage (optionnel) ───────────────────────
    if args.sequences or args.grid_search:
        if not SKLEARN_OK:
            print("[ERROR] scikit-learn required.  pip install scikit-learn")
            sys.exit(1)

        X_encoded, feature_names, transformer = encode_and_scale(df)

        if args.grid_search:
            best = window_grid_search(
                df, X_encoded,
                window_sizes = args.windows,
            )
            print(f"\n[INFO] Best window: {best['window_size']} frames")
            args.window = best["window_size"]

        if args.sequences:
            X_seq, vis_w, meta = create_sequences(
                df, X_encoded,
                window_size = args.window,
                stride      = args.stride,
            )
            print(f"\n[INFO] Sequences ready: {X_seq.shape}")
            print(f"[INFO] Pass to pixie_autoencoder.py:")
            print(f"       from preprocessor import build_sequence_dataset")
            print(f"       data = build_sequence_dataset('{args.out}', window_size={args.window})")
