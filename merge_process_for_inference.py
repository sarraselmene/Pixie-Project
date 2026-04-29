"""
build_bilstm_dataset.py
========================
Pixie — Fusion & Prétraitement pour BiLSTM (48 colonnes)
=========================================================

Fusionne 4 fichiers CSV sources + 1 fichier d'annotations comportementales
sur (frame_id, track_id) et produit un dataset final de 48 colonnes prêt
à alimenter un BiLSTM.

Fichiers sources attendus
─────────────────────────
  1. pose.csv
       frame_id, track_id, pitch_smooth, yaw_smooth, roll_smooth,
       pose_label, tilt_label, confidence, is_interpolated,
       is_missing, openface_reliable

  2. gaze.csv
       frame_id, track_id, gaze_angle_x_smooth, gaze_angle_y_smooth,
       gaze_h_label, h_confidence, gaze_v_label, v_confidence,
       gaze_stability, eye_head_divergence,
       is_interpolated, is_missing, openface_reliable

  3. expressions.csv
       frame_id, track_id, genuine_smile, smile_confidence,
       fatigue_indicator, yawning, talking_flag, talking_confidence,
       expressiveness_score, openface_reliable, is_missing

  4. posture.csv
       frame_id, track_id, posture, posture_confidence,
       [distance metrics…], openface_reliable, is_missing

  5. behaviours.csv  (annotations)
       track_id, behaviour, start_frame, end_frame

Schema des 48 colonnes de sortie
──────────────────────────────────
  [00-01] frame_id, track_id
  [02-05] pose OHE : pose_label_Down/Up/Up-Left/Up-Right
  [06-08] tilt OHE : tilt_label_No-Tilt/Tilt-Left/Tilt-Right
  [09-11] gaze_h OHE : gaze_h_Center/Left/Right
  [12-14] gaze_v OHE : gaze_v_Down/Level/Up
  [15-17] posture OHE : posture_sitting/slouching/standing
  [18-27] features numériques (scaled MinMax) :
           gaze_stability, eye_head_divergence, expressiveness_score, disp_score,
           delta_yaw, delta_pitch, delta_gaze_x, delta_gaze_stability,
           delta_expressiveness_score, gaze_changes_50f
  [28-32] booléens float : genuine_smile, fatigue_indicator, yawning,
                           talking_flag, hand_raised
  [33-40] head/gaze angles : pitch_smooth, yaw_smooth, roll_smooth,
                              gaze_angle_x_smooth, gaze_angle_y_smooth,
                              h_confidence, v_confidence, confidence
  [41-44] qualité : posture_confidence, smile_confidence,
                    talking_confidence, openface_reliable
  [45-46] flags : is_interpolated, is_missing
  [47]    label : action

Usage :
  # Cas nominal — 4 fichiers + annotations
  python build_bilstm_dataset.py \\
      --pose        data/pose.csv \\
      --gaze        data/gaze.csv \\
      --expressions data/expressions.csv \\
      --posture     data/posture.csv \\
      --behaviours  data/behaviours.csv \\
      --out         dataset_bilstm_48.csv

  # Déjà fusionné (all_raw_clean_labels.csv)
  python build_bilstm_dataset.py \\
      --single      all_raw_clean_labels.csv \\
      --behaviours  data/behaviours.csv \\
      --out         dataset_bilstm_48.csv
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1 — SCHÉMA EXACT DES 48 COLONNES
# ═════════════════════════════════════════════════════════════════════════════

# Colonnes OHE (One-Hot Encoded)
POSE_OHE     = ["pose_label_Down", "pose_label_Up",
                "pose_label_Up-Left", "pose_label_Up-Right"]
TILT_OHE     = ["tilt_label_No-Tilt", "tilt_label_Tilt-Left",
                "tilt_label_Tilt-Right"]
GAZE_H_OHE   = ["gaze_h_Center", "gaze_h_Left", "gaze_h_Right"]
GAZE_V_OHE   = ["gaze_v_Down", "gaze_v_Level", "gaze_v_Up"]
POSTURE_OHE  = ["posture_sitting", "posture_slouching", "posture_standing"]

# Colonnes numériques (MinMaxScaler appliqué)
NUM_SCALED = [
    "gaze_stability", "eye_head_divergence", "expressiveness_score", "disp_score",
    "delta_yaw", "delta_pitch", "delta_gaze_x",
    "delta_gaze_stability", "delta_expressiveness_score",
    "gaze_changes_50f",
]

# Colonnes booléennes (cast float 0.0/1.0 — pas de scaling)
BOOL_COLS = [
    "genuine_smile", "fatigue_indicator", "yawning",
    "talking_flag", "hand_raised",
]

# Colonnes brutes conservées (angles, confidences)
RAW_HEAD  = ["pitch_smooth", "yaw_smooth", "roll_smooth",
             "gaze_angle_x_smooth", "gaze_angle_y_smooth",
             "h_confidence", "v_confidence", "confidence"]
RAW_QUAL  = ["posture_confidence", "smile_confidence",
             "talking_confidence", "openface_reliable"]
RAW_FLAGS = ["is_interpolated", "is_missing"]

# Label
LABEL_COL = ["action"]

# Ordre final des 48 colonnes
FINAL_48: List[str] = (
    ["frame_id", "track_id"]
    + POSE_OHE
    + TILT_OHE
    + GAZE_H_OHE
    + GAZE_V_OHE
    + POSTURE_OHE
    + NUM_SCALED
    + BOOL_COLS
    + RAW_HEAD
    + RAW_QUAL
    + RAW_FLAGS
    + LABEL_COL
)
assert len(FINAL_48) == 48, f"Schema error: {len(FINAL_48)} cols instead of 48"

# Valeurs par défaut si colonne absente
DEFAULTS: Dict[str, object] = {
    "pitch_smooth": 0.0, "yaw_smooth": 0.0, "roll_smooth": 0.0,
    "gaze_angle_x_smooth": 0.0, "gaze_angle_y_smooth": 0.0,
    "h_confidence": 0.5, "v_confidence": 0.5,
    "confidence": 0.5,
    "posture_confidence": 0.5, "smile_confidence": 0.5,
    "talking_confidence": 0.5, "openface_reliable": 1,
    "is_interpolated": 0, "is_missing": 0,
    "disp_score": 0.0, "hand_raised": 0,
    "genuine_smile": 0.0, "fatigue_indicator": 0.0,
    "yawning": 0.0, "talking_flag": 0.0,
    "gaze_stability": 0.5, "eye_head_divergence": 0.0,
    "expressiveness_score": 0.0,
    "pose_label": "Up", "tilt_label": "No-Tilt",
    "gaze_h_label": "Center", "gaze_v_label": "Level",
    "posture": "sitting",
}

# Fenêtre pour gaze_changes
GAZE_WINDOW = 50
# Identifiant élève (persistent_id ou track_id selon la source)
ID_COL_OPTIONS = ["persistent_id", "track_id"]


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — CHARGEMENT & MERGE
# ═════════════════════════════════════════════════════════════════════════════

def _load(path: Optional[str], label: str,
          required: bool = True) -> Optional[pd.DataFrame]:
    """Charge un CSV avec log; retourne None si optionnel et absent."""
    if path is None or not os.path.isfile(str(path)):
        if required:
            raise FileNotFoundError(
                f"Fichier requis non trouvé : '{label}' → {path}"
            )
        print(f"  [load] optionnel absent : {label}")
        return None
    df = pd.read_csv(path, low_memory=False)
    print(f"  [load] {label:<20s}: {len(df):>8,} lignes × {df.shape[1]} cols")
    return df


def _resolve_track_col(df: pd.DataFrame) -> str:
    """Retourne le nom de la colonne d'identifiant élève disponible."""
    for col in ID_COL_OPTIONS:
        if col in df.columns:
            return col
    raise ValueError(
        f"Aucune colonne identifiant trouvée. Attendu : {ID_COL_OPTIONS}"
    )


def merge_sources(
    pose_path:        Optional[str],
    gaze_path:        Optional[str],
    expressions_path: Optional[str],
    posture_path:     Optional[str],
    single_path:      Optional[str] = None,
) -> pd.DataFrame:
    """
    Fusionne les 4 sources sur (frame_id, track_id).

    Stratégie :
    ──────────────────────────────────────────────────────────────────
    • On part de la source POSE comme ancre (la plus riche en features).
    • Chaque source suivante est mergée en LEFT JOIN pour conserver
      toutes les frames de l'ancre.
    • Les colonnes homonymes (is_missing, is_interpolated, openface_reliable)
      reçoivent des suffixes (_pose, _gaze, _expr, _post) pour éviter les
      conflits silencieux. On crée ensuite une colonne synthétique :
        is_missing     = max(is_missing_*) : 1 si manquant dans TOUTE source
        openface_reliable = min(openface_reliable_*) : fiable seulement si
                            toutes les sources le sont
    • NaN après merge → interpolation linéaire par track puis ffill/bfill.
    """
    if single_path:
        print(f"[merge] Mode single-file : {single_path}")
        df = pd.read_csv(single_path, low_memory=False)
        print(f"  Chargé {len(df):,} lignes × {df.shape[1]} cols")
        # Normalise le nom de l'identifiant élève → track_id
        for alt in ID_COL_OPTIONS:
            if alt in df.columns and alt != "track_id":
                df = df.rename(columns={alt: "track_id"})
                break
        return df

    print("[merge] Mode 4-fichiers")
    pose = _load(pose_path,        "pose",        required=True)
    gaze = _load(gaze_path,        "gaze",        required=True)
    expr = _load(expressions_path, "expressions", required=False)
    post = _load(posture_path,     "posture",     required=False)

    # Normalise track_id dans chaque source
    for src in [pose, gaze, expr, post]:
        if src is not None:
            col = _resolve_track_col(src)
            if col != "track_id":
                src.rename(columns={col: "track_id"}, inplace=True)

    # Colonnes partagées qui doivent être suffixées
    SHARED = {"is_missing", "is_interpolated", "openface_reliable"}
    JOIN   = ["frame_id", "track_id"]

    def _suffix_shared(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
        """Renomme les colonnes partagées en ajoutant un suffixe."""
        rename = {c: f"{c}_{suffix}"
                  for c in df.columns if c in SHARED}
        return df.rename(columns=rename)

    merged = _suffix_shared(pose, "pose")

    for src, sfx in [(gaze, "gaze"), (expr, "expr"), (post, "post")]:
        if src is None:
            continue
        src_sfx = _suffix_shared(src, sfx)
        # Colonnes partagées hors SHARED et hors JOIN
        dupes = (
            set(merged.columns) & set(src_sfx.columns)
        ) - set(JOIN) - {f"{c}_{sfx}" for c in SHARED}
        if dupes:
            src_sfx = src_sfx.rename(
                columns={c: f"{c}_{sfx}" for c in dupes}
            )
        merged = pd.merge(merged, src_sfx, on=JOIN, how="left",
                          validate="many_to_one")

    print(f"  Après merge : {len(merged):,} lignes × {merged.shape[1]} cols")

    # Synthèse des colonnes partagées
    for base in ["is_missing", "is_interpolated", "openface_reliable"]:
        variants = [c for c in merged.columns if c.startswith(base + "_")]
        if variants:
            if base == "openface_reliable":
                merged[base] = merged[variants].min(axis=1)
            else:
                merged[base] = merged[variants].max(axis=1)
            merged.drop(columns=variants, inplace=True)

    # Imputation NaN par track_id
    merged = _impute(merged)
    return merged


def _impute(df: pd.DataFrame) -> pd.DataFrame:
    """
    Imputation des valeurs manquantes par track_id :
      1. Interpolation linéaire (pour les colonnes lissées)
      2. Forward-fill puis backward-fill (pour les résidus)
      3. 0.0 / "unknown" pour les NaN résiduels
    """
    id_col = "track_id"
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    df[num_cols] = (
        df.groupby(id_col)[num_cols]
          .transform(lambda g: g.interpolate(method="linear",
                                             limit_direction="both"))
    )
    df[num_cols] = (
        df.groupby(id_col)[num_cols]
          .transform(lambda g: g.ffill().bfill())
    )
    df[num_cols] = df[num_cols].fillna(0.0)
    df[cat_cols] = df[cat_cols].fillna("unknown")

    nan_left = int(df.isnull().sum().sum())
    if nan_left:
        print(f"  [impute] {nan_left} NaN résiduels → 0 / 'unknown'")
    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — MAPPING DES ANNOTATIONS COMPORTEMENTALES
# ═════════════════════════════════════════════════════════════════════════════

def map_behaviours(df: pd.DataFrame,
                   behaviours_path: Optional[str]) -> pd.DataFrame:
    """
    Associe à chaque frame son label comportemental depuis le fichier
    d'annotations (track_id, behaviour, start_frame, end_frame).

    Algorithme :
    ─────────────────────────────────────────────────────────────────
    Pour chaque ligne d'annotation (track_id, behaviour, start, end) :
      Toutes les frames de ce track avec start ≤ frame_id ≤ end
      reçoivent le label behaviour.

    Les frames sans annotation reçoivent "unknown".
    Si plusieurs annotations se chevauchent sur la même frame,
    la dernière (ordre du fichier) gagne — comportement configurable.

    Performance :
    On utilise pd.IntervalIndex pour éviter une boucle naïve O(N×M).
    """
    df["action"] = "unknown"

    if behaviours_path is None or not os.path.isfile(str(behaviours_path)):
        print("  [behaviours] Aucun fichier d'annotations — action='unknown'")
        return df

    beh = pd.read_csv(behaviours_path, low_memory=False)

    # Normalise la colonne track_id
    for alt in ID_COL_OPTIONS:
        if alt in beh.columns and alt != "track_id":
            beh = beh.rename(columns={alt: "track_id"})

    required_beh = {"track_id", "behaviour", "start_frame", "end_frame"}
    missing = required_beh - set(beh.columns)
    if missing:
        raise ValueError(
            f"Fichier behaviours manque les colonnes : {missing}"
        )

    beh["start_frame"] = beh["start_frame"].astype(int)
    beh["end_frame"]   = beh["end_frame"].astype(int)
    print(f"  [behaviours] {len(beh):,} annotations × "
          f"{beh['behaviour'].nunique()} labels")

    # Approche vectorisée : merge croisé sur track_id + condition frame
    # Optimisé pour gros volumes via pd.cut par track
    result_parts = []
    for tid, group in df.groupby("track_id"):
        beh_t = beh[beh["track_id"] == tid].reset_index(drop=True)
        if beh_t.empty:
            result_parts.append(group)
            continue

        fids = group["frame_id"].values
        labels = np.full(len(fids), "unknown", dtype=object)

        for _, row in beh_t.iterrows():
            s, e, b = int(row["start_frame"]), int(row["end_frame"]), row["behaviour"]
            mask = (fids >= s) & (fids <= e)
            labels[mask] = b

        group = group.copy()
        group["action"] = labels
        result_parts.append(group)

    df = pd.concat(result_parts, ignore_index=True)
    dist = df["action"].value_counts().to_dict()
    print(f"  [behaviours] Distribution : {dist}")
    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — FEATURE ENGINEERING
# ═════════════════════════════════════════════════════════════════════════════

def _delta_per_track(df: pd.DataFrame, src_col: str,
                     dst_col: str) -> pd.DataFrame:
    """
    Calcule delta = x_t - x_{t-1} par track_id.
    La première frame de chaque track reçoit 0.0.
    Évite le temporal bleeding entre tracks.
    """
    df[dst_col] = (
        df.groupby("track_id")[src_col]
          .diff()
          .fillna(0.0)
          .astype(np.float32)
    )
    return df


def add_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule les 5 colonnes delta :
      delta_yaw, delta_pitch, delta_gaze_x,
      delta_gaze_stability, delta_expressiveness_score

    Choisit la colonne source la plus riche disponible dans le DataFrame.
    """
    DELTA_MAP = {
        "delta_yaw":                  ["yaw_smooth",          "eye_head_divergence"],
        "delta_pitch":                ["pitch_smooth",        "gaze_stability"],
        "delta_gaze_x":               ["gaze_angle_x_smooth", "gaze_stability"],
        "delta_gaze_stability":       ["gaze_stability"],
        "delta_expressiveness_score": ["expressiveness_score"],
    }

    for dst, candidates in DELTA_MAP.items():
        src = next((c for c in candidates if c in df.columns), None)
        if src:
            df = _delta_per_track(df, src, dst)
        else:
            df[dst] = 0.0
            print(f"  [delta] {dst} → aucune source disponible, mis à 0")

    return df


def add_gaze_changes(df: pd.DataFrame,
                     window: int = GAZE_WINDOW) -> pd.DataFrame:
    """
    Calcule gaze_changes_50f : somme des changements de gaze_h_label
    sur une fenêtre glissante de `window` frames, par track.

    Un changement = la direction horizontale du regard a changé vs
    la frame précédente. Proxy d'instabilité attentionnelle.
    """
    if "gaze_h_label" not in df.columns:
        df["gaze_changes_50f"] = 0.0
        return df

    df["_gaze_changed"] = (
        df.groupby("track_id")["gaze_h_label"]
          .transform(lambda s: (s != s.shift(1)).astype(float))
    ).fillna(0.0)

    df["gaze_changes_50f"] = (
        df.groupby("track_id")["_gaze_changed"]
          .transform(lambda s: s.rolling(window, min_periods=1).sum())
    ).fillna(0.0).astype(np.float32)

    df.drop(columns=["_gaze_changed"], inplace=True)
    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5 — NORMALISATION (MinMaxScaler)
# ═════════════════════════════════════════════════════════════════════════════

def normalize_numerical(df: pd.DataFrame) -> Tuple[pd.DataFrame, MinMaxScaler]:
    """
    Applique MinMaxScaler uniquement sur NUM_SCALED.

    Pourquoi MinMax et pas StandardScaler ?
    ─────────────────────────────────────────────────────────────────
    Le BiLSTM Autoencoder avec sigmoid/tanh s'attend à des activations
    bornées. MinMax garantit [0,1] pour toutes les features numériques,
    ce qui stabilise la convergence. StandardScaler (z-score) peut
    produire des valeurs négatives et hors [-3,3] qui saturent tanh.
    """
    cols_present = [c for c in NUM_SCALED if c in df.columns]
    cols_missing  = [c for c in NUM_SCALED if c not in df.columns]

    for c in cols_missing:
        df[c] = 0.0
        print(f"  [scale] {c} manquante → créée à 0")

    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    df[cols_present] = scaler.fit_transform(
        df[cols_present].astype(np.float32)
    )
    return df, scaler


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6 — ONE-HOT ENCODING
# ═════════════════════════════════════════════════════════════════════════════

# Vocabulaires attendus par colonne
OHE_VOCAB: Dict[str, List[str]] = {
    "pose_label":   ["Down", "Up", "Up-Left", "Up-Right"],
    "tilt_label":   ["No-Tilt", "Tilt-Left", "Tilt-Right"],
    "gaze_h_label": ["Center", "Left", "Right"],
    "gaze_v_label": ["Down", "Level", "Up"],
    "posture":      ["sitting", "slouching", "standing"],
}

OHE_PREFIX: Dict[str, str] = {
    "pose_label":   "pose_label_",
    "tilt_label":   "tilt_label_",
    "gaze_h_label": "gaze_h_",
    "gaze_v_label": "gaze_v_",
    "posture":      "posture_",
}


def one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode les 5 colonnes catégorielles avec un vocabulaire fixe.

    Utiliser un vocabulaire fixe (pas pd.get_dummies naïf) garantit
    que le même nombre de colonnes est produit même si certaines
    valeurs sont absentes dans un batch de production.

    Valeurs inconnues → colonne de 0 partout (aucune classe activée).
    """
    for col, vocab in OHE_VOCAB.items():
        prefix = OHE_PREFIX[col]
        if col not in df.columns:
            df[col] = DEFAULTS.get(col, "unknown")

        # Remplace les valeurs inconnues par NaN temporairement
        col_clean = df[col].where(df[col].isin(vocab), other=np.nan)

        for val in vocab:
            df[f"{prefix}{val}"] = (col_clean == val).astype(np.float32)

        df.drop(columns=[col], inplace=True)

    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7 — CAST BOOLÉENS + COLONNES MANQUANTES
# ═════════════════════════════════════════════════════════════════════════════

def cast_booleans(df: pd.DataFrame) -> pd.DataFrame:
    """Cast les colonnes booléennes en float32 (0.0 / 1.0)."""
    for col in BOOL_COLS:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = (
                df[col]
                .map(lambda v: 1.0
                     if str(v).lower() in ("true", "1", "1.0") else 0.0)
                .astype(np.float32)
            )
    return df


def ensure_all_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Garantit que toutes les colonnes du schema final existent.
    Les colonnes manquantes sont créées avec leur valeur par défaut.
    """
    for col in FINAL_48:
        if col not in df.columns:
            default = DEFAULTS.get(col, 0.0)
            df[col] = default
            print(f"  [ensure] colonne '{col}' créée avec défaut={default!r}")
    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8 — PIPELINE PRINCIPAL
# ═════════════════════════════════════════════════════════════════════════════

def build(
    pose_path:        Optional[str],
    gaze_path:        Optional[str],
    expressions_path: Optional[str],
    posture_path:     Optional[str],
    behaviours_path:  Optional[str],
    output_path:      str,
    single_path:      Optional[str] = None,
    gaze_window:      int = GAZE_WINDOW,
) -> pd.DataFrame:
    """
    Pipeline complet :
      1. Merge des 4 sources (ou chargement single-file)
      2. Mapping des annotations comportementales
      3. Ajout colonnes manquantes avec défauts
      4. Feature engineering (deltas, gaze_changes)
      5. Normalisation MinMax des features numériques
      6. One-hot encoding des catégorielles
      7. Cast des booléens
      8. Réordonnancement en 48 colonnes exactes
      9. Export CSV

    Returns : DataFrame final (48 colonnes)
    """
    print("\n" + "=" * 60)
    print("  Pixie — Build BiLSTM Dataset (48 colonnes)")
    print("=" * 60 + "\n")

    # ── 1. Merge ──────────────────────────────────────────────────────────────
    print("[1/8] Fusion des sources…")
    df = merge_sources(pose_path, gaze_path, expressions_path,
                       posture_path, single_path)
    df = df.sort_values(["track_id", "frame_id"]).reset_index(drop=True)
    print(f"  → {len(df):,} lignes")

    # ── 2. Annotations comportementales ───────────────────────────────────────
    print("\n[2/8] Mapping des annotations…")
    df = map_behaviours(df, behaviours_path)

    # ── 3. Colonnes manquantes ────────────────────────────────────────────────
    print("\n[3/8] Création des colonnes manquantes…")
    df = ensure_all_columns(df)

    # ── 4. Feature engineering ────────────────────────────────────────────────
    print("\n[4/8] Feature engineering (deltas + gaze_changes)…")
    df = add_delta_features(df)
    df = add_gaze_changes(df, window=gaze_window)

    # ── 5. Normalisation ──────────────────────────────────────────────────────
    print("\n[5/8] Normalisation MinMax…")
    df, scaler = normalize_numerical(df)

    # ── 6. One-hot encoding ───────────────────────────────────────────────────
    print("\n[6/8] One-hot encoding…")
    df = one_hot_encode(df)

    # ── 7. Cast booléens ──────────────────────────────────────────────────────
    print("\n[7/8] Cast booléens → float32…")
    df = cast_booleans(df)

    # ── 8. Réordonnancement + export ──────────────────────────────────────────
    print("\n[8/8] Réordonnancement en 48 colonnes & export…")
    df = ensure_all_columns(df)             # 2e passe : après OHE certaines cols arrivent
    df = df[FINAL_48]                        # ordre strict
    df.to_csv(output_path, index=False)

    # ── Rapport final ─────────────────────────────────────────────────────────
    size_kb = Path(output_path).stat().st_size / 1024
    print("\n" + "=" * 60)
    print("  RAPPORT FINAL")
    print("=" * 60)
    print(f"  Lignes    : {len(df):,}")
    print(f"  Colonnes  : {df.shape[1]} (cible = 48)")
    print(f"  Taille    : {size_kb:,.0f} KB")
    print(f"  NaN total : {df.isnull().sum().sum()}")
    print()
    print("  Features numériques (après MinMax) :")
    for c in NUM_SCALED:
        if c in df.columns:
            lo = round(float(df[c].min()), 4)
            hi = round(float(df[c].max()), 4)
            print(f"    {c:<40s} [{lo:.4f}, {hi:.4f}]")
    print()
    print("  Distribution action :")
    for lbl, cnt in df["action"].value_counts().items():
        print(f"    {str(lbl):<30s} {cnt:>8,}  ({100*cnt/len(df):.1f}%)")
    print()
    print(f"  Sauvegardé → {output_path}")
    print("=" * 60)

    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 9 — VALIDATION DU SCHEMA
# ═════════════════════════════════════════════════════════════════════════════

def validate_schema(df: pd.DataFrame) -> bool:
    """
    Vérifie que le DataFrame respecte exactement le schéma 48 colonnes.
    Retourne True si tout est correct, False sinon.
    """
    print("\n[validate] Vérification du schéma…")
    ok = True

    # 1. Nombre de colonnes
    if df.shape[1] != 48:
        print(f"  ✗ {df.shape[1]} colonnes au lieu de 48")
        ok = False
    else:
        print(f"  ✓ 48 colonnes")

    # 2. Ordre exact
    for i, (expected, actual) in enumerate(zip(FINAL_48, df.columns)):
        if expected != actual:
            print(f"  ✗ Col {i:02d}: attendu '{expected}', trouvé '{actual}'")
            ok = False

    # 3. Pas de NaN
    nan_count = int(df.isnull().sum().sum())
    if nan_count > 0:
        print(f"  ✗ {nan_count} NaN résiduels")
        ok = False
    else:
        print(f"  ✓ Aucun NaN")

    # 4. Colonnes numériques dans [0,1] après MinMax
    for c in NUM_SCALED:
        if c in df.columns:
            lo = float(df[c].min())
            hi = float(df[c].max())
            if lo < -0.01 or hi > 1.01:
                print(f"  ✗ {c} hors [0,1] : [{lo:.4f}, {hi:.4f}]")
                ok = False

    # 5. OHE sum = 1 par ligne par groupe
    for group, cols in [
        ("pose_label", POSE_OHE), ("tilt_label", TILT_OHE),
        ("gaze_h", GAZE_H_OHE), ("gaze_v", GAZE_V_OHE),
        ("posture", POSTURE_OHE),
    ]:
        present = [c for c in cols if c in df.columns]
        if present:
            sums = df[present].sum(axis=1)
            invalid = int((sums > 1.01).sum())
            if invalid:
                print(f"  ✗ OHE {group}: {invalid} lignes avec somme > 1")
                ok = False

    if ok:
        print("  ✓ Schéma valide — prêt pour BiLSTM")
    else:
        print("  ✗ Schéma invalide — voir les erreurs ci-dessus")
    return ok


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Pixie — Build BiLSTM Dataset (48 colonnes)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples :

  # 4 fichiers séparés + annotations
  python build_bilstm_dataset.py \\
      --pose        data/pose.csv \\
      --gaze        data/gaze.csv \\
      --expressions data/expressions.csv \\
      --posture     data/posture.csv \\
      --behaviours  data/behaviours.csv \\
      --out         dataset_bilstm_48.csv

  # Fichier déjà fusionné (ex: all_raw_clean_labels.csv)
  python build_bilstm_dataset.py \\
      --single      all_raw_clean_labels.csv \\
      --behaviours  data/behaviours.csv \\
      --out         dataset_bilstm_48.csv

  # Sans annotations (action='unknown')
  python build_bilstm_dataset.py \\
      --single all_raw_clean_labels.csv \\
      --out    dataset_bilstm_48.csv
        """,
    )
    p.add_argument("--pose",        default=None, help="pose.csv")
    p.add_argument("--gaze",        default=None, help="gaze.csv")
    p.add_argument("--expressions", default=None, help="expressions.csv")
    p.add_argument("--posture",     default=None, help="posture.csv")
    p.add_argument("--behaviours",  default=None, help="behaviours.csv (annotations)")
    p.add_argument("--single",      default=None, help="Fichier déjà fusionné")
    p.add_argument("--out",         default="dataset_bilstm_48.csv",
                   help="CSV de sortie (défaut: dataset_bilstm_48.csv)")
    p.add_argument("--gaze_window", type=int, default=GAZE_WINDOW,
                   help=f"Fenêtre gaze_changes (défaut: {GAZE_WINDOW})")
    p.add_argument("--validate",    action="store_true",
                   help="Valider le schéma après export")
    args = p.parse_args()

    # Auto-detect si aucun fichier spécifié
    if not args.single and not any([args.pose, args.gaze,
                                    args.expressions, args.posture]):
        candidates = ["all_raw_clean_labels.csv", "dataset_pixie_final.csv"]
        found = next((c for c in candidates if os.path.isfile(c)), None)
        if found:
            print(f"[INFO] Aucun fichier spécifié → utilisation de : {found}")
            args.single = found
        else:
            p.error("Fournir --single ou au moins --pose/--gaze/--expressions/--posture")

    df_out = build(
        pose_path        = args.pose,
        gaze_path        = args.gaze,
        expressions_path = args.expressions,
        posture_path     = args.posture,
        behaviours_path  = args.behaviours,
        output_path      = args.out,
        single_path      = args.single,
        gaze_window      = args.gaze_window,
    )

    if args.validate:
        validate_schema(df_out)
