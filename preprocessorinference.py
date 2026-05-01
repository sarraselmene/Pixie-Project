"""
prepare_data.py
===============
Script 1/2 — Traitement & Alignement des données pour PIXIE.

Rôle : transformer un CSV brut YOLO → tableau NumPy prêt pour l'encodeur.

Pipeline :
  CSV brut  →  alignement colonnes (48)  →  StandardScaler  →  final_features.npy

Dimensions garanties en sortie : (N_frames, 48)  dtype=float32
Compatible avec l'encodeur : input_shape=(None, 50, 48)

Usage :
    python prepare_data.py --input raw_data.csv
    python inference/prepare_data.py --input dataset_pixie_final.csv  --output processed/final_features.npy
    python inference/prepare_data.py--input dataset_pixie_final.csv  --output final_features.npy \\
                           --scaler artifacts/pixie_scaler.pkl \\
                           --features artifacts/pixie_feature_names.pkl
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger("prepare_data")


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

# Chemins par défaut (relatifs au répertoire d'exécution)
# Chemins par défaut (relatifs au répertoire d'exécution)
DEFAULT_SCALER   = "pixie_scaler.pkl"
DEFAULT_FEATURES = "pixie_feature_names.pkl"
DEFAULT_OUTPUT   = "processed/final_features.npy"

# Encodages catégoriels one-hot attendus par le modèle
# (doivent correspondre aux colonnes one-hot dans pixie_feature_names.pkl)
ONE_HOT_SPECS = {
    "pose_label": ["Down", "Down-Right", "Missing", "Up", "Up-Left", "Up-Right"],
    "gaze_h_label": ["Center", "Left", "Missing", "Right"],
    "gaze_v_label": ["Down", "Level", "Missing", "Up"],
    "posture":     ["sitting", "standing"],
}

# Colonnes continues qui doivent rester telles quelles
CONTINUOUS_COLS = [
    "gaze_angle_x_smooth", "gaze_angle_y_smooth",
    "h_confidence", "v_confidence", "gaze_stability",
    "eye_head_divergence", "is_interpolated", "is_missing",
    "openface_reliable", "pitch_smooth", "yaw_smooth", "roll_smooth",
    "confidence", "is_interpolated_pose", "is_missing_pose",
    "openface_reliable_pose", "posture_confidence", "action_confidence",
    "genuine_smile", "smile_confidence", "talking_flag", "talking_confidence",
    "expressiveness_score", "openface_reliable_posture", "is_missing_posture",
    "visibility_score", "delta_yaw", "delta_pitch", "delta_gaze_x",
    "delta_gaze_stability", "delta_expressiveness_score", "gaze_changes_50f",
]


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 1 — Chargement des artefacts
# ══════════════════════════════════════════════════════════════════════════════

def load_artifacts(scaler_path: str, features_path: str) -> tuple:
    """
    Charge le StandardScaler et la liste ordonnée de features.

    Returns:
        (scaler, feature_names: list[str])
    """
    log.info("Chargement des artefacts...")

    if not os.path.isfile(scaler_path):
        raise FileNotFoundError(f"Scaler introuvable : {scaler_path}")
    if not os.path.isfile(features_path):
        raise FileNotFoundError(f"Feature names introuvables : {features_path}")

    scaler       = joblib.load(scaler_path)
    feature_names = joblib.load(features_path)

    log.info(f"  Scaler       : {type(scaler).__name__}  "
             f"n_features={scaler.n_features_in_}")
    log.info(f"  Feature names: {len(feature_names)} colonnes")
    log.info(f"  Colonnes attendues : {feature_names[:5]}...{feature_names[-3:]}")

    return scaler, feature_names


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 — Chargement et diagnostic du CSV
# ══════════════════════════════════════════════════════════════════════════════

def load_csv(input_path: str) -> pd.DataFrame:
    """
    Charge le CSV brut avec diagnostic de qualité.
    """
    log.info(f"Chargement du CSV : {input_path}")

    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"CSV introuvable : {input_path}")

    df = pd.read_csv(input_path)
    log.info(f"  Shape brut   : {df.shape[0]} lignes × {df.shape[1]} colonnes")
    log.info(f"  Colonnes CSV : {list(df.columns)}")

    # Diagnostic NaN
    nan_total = df.isna().sum().sum()
    if nan_total > 0:
        nan_by_col = df.isna().sum()
        log.warning(f"  NaN détectés : {nan_total} valeurs manquantes")
        for col, n in nan_by_col[nan_by_col > 0].items():
            log.warning(f"    {col:<40} {n} NaN ({n/len(df)*100:.1f}%)")

    return df


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 — Encodage one-hot des colonnes catégorielles
# ══════════════════════════════════════════════════════════════════════════════

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforme les colonnes catégorielles présentes dans le CSV en colonnes
    one-hot correspondant exactement au format d'entraînement du modèle.

    Exemple :
      pose_label='Up'  →  pose_label_Up=1, pose_label_Down=0, ...

    Les colonnes catégorielles originales sont supprimées après encodage.
    """
    df = df.copy()
    encoded_count = 0

    for col, categories in ONE_HOT_SPECS.items():
        if col not in df.columns:
            # Colonne absente → créer toutes les one-hot à 0
            log.warning(f"  Colonne catégorielle absente : '{col}' "
                        f"→ one-hot créées à 0")
            for cat in categories:
                df[f"{col}_{cat}"] = 0.0
            continue

        # Encodage one-hot
        col_values = df[col].astype(str).str.strip()
        for cat in categories:
            df[f"{col}_{cat}"] = (col_values == cat).astype(float)
            encoded_count += 1

        # Vérification : valeurs inconnues (pas dans categories)
        unknown_mask = ~col_values.isin(categories + ["nan", "None", ""])
        n_unknown    = unknown_mask.sum()
        if n_unknown > 0:
            unknowns = col_values[unknown_mask].value_counts().head(5).to_dict()
            log.warning(f"  Valeurs inconnues dans '{col}' "
                        f"({n_unknown} lignes) : {unknowns}")

        # Supprimer la colonne catégorielle originale
        df.drop(columns=[col], inplace=True)

    log.info(f"  Encodage one-hot : {encoded_count} nouvelles colonnes créées")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 4 — Alignement des colonnes
# ══════════════════════════════════════════════════════════════════════════════

def align_columns(df: pd.DataFrame,
                  feature_names: list[str]) -> pd.DataFrame:
    """
    Réordonne et complète le DataFrame pour qu'il corresponde exactement
    à l'ordre des features du training (pixie_feature_names.pkl).

    Stratégie :
      - Colonnes présentes dans le CSV et dans feature_names → conservées
      - Colonnes dans feature_names mais absentes du CSV → ajoutées à 0.0
      - Colonnes dans le CSV mais pas dans feature_names → ignorées (log)

    Retourne un DataFrame avec exactement len(feature_names) colonnes
    dans l'ordre exact de feature_names.
    """
    log.info(f"Alignement des colonnes ({len(feature_names)} features attendues)...")

    n_expected  = len(feature_names)
    cols_in_csv = set(df.columns)
    cols_needed = set(feature_names)

    # Colonnes présentes
    present  = cols_in_csv & cols_needed
    # Colonnes manquantes → remplies à 0
    missing  = cols_needed - cols_in_csv
    # Colonnes en trop → ignorées
    extra    = cols_in_csv - cols_needed

    log.info(f"  Présentes dans le CSV : {len(present)}/{n_expected}")

    if missing:
        log.warning(f"  Colonnes manquantes ({len(missing)}) → remplies à 0.0 :")
        for col in sorted(missing):
            log.warning(f"    + {col}")
        for col in missing:
            df[col] = 0.0

    if extra:
        ignored = sorted(set(extra) - {"frame_id", "track_id",
                                    "persistent_id", "Unnamed: 0"})
        if ignored:
            log.info(f"  Colonnes ignorées ({len(ignored)}) : "
                     f"{ignored[:5]}{'...' if len(ignored)>5 else ''}")

    # Réordonnancement strict dans l'ordre du training
    df_aligned = df[feature_names].copy()

    log.info(f"  Shape alignée : {df_aligned.shape}")

    # Vérification finale
    assert df_aligned.shape[1] == n_expected, (
        f"ERREUR : {df_aligned.shape[1]} colonnes après alignement, "
        f"{n_expected} attendues"
    )

    return df_aligned


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 5 — Nettoyage des valeurs
# ══════════════════════════════════════════════════════════════════════════════

def clean_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoie les valeurs avant scaling :
      - Remplace les NaN restants par 0.0
      - Remplace inf/-inf par 0.0
      - Convertit en float32
    """
    log.info("Nettoyage des valeurs (NaN, inf)...")

    n_nan_before = df.isna().sum().sum()
    n_inf_before = np.isinf(df.values.astype(float)).sum()

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(0.0)

    n_nan_after = df.isna().sum().sum()
    log.info(f"  NaN corrigés : {n_nan_before} → {n_nan_after}")
    if n_inf_before > 0:
        log.info(f"  Inf corrigés : {n_inf_before}")

    return df.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 6 — Application du StandardScaler
# ══════════════════════════════════════════════════════════════════════════════

def apply_scaler(df: pd.DataFrame, scaler) -> np.ndarray:
    """
    Applique le StandardScaler sauvegardé pendant le training.

    Retourne :
        np.ndarray shape (N, 48) dtype float32
    """
    log.info("Application du StandardScaler...")

    X = df.values.astype(np.float64)  # scaler attend float64

    # Vérification dimensionnelle
    if X.shape[1] != scaler.n_features_in_:
        raise ValueError(
            f"Nombre de features incorrect : {X.shape[1]} fournis, "
            f"{scaler.n_features_in_} attendus par le scaler."
        )

    X_scaled = scaler.transform(X).astype(np.float32)

    log.info(f"  Avant scaling : mean={X.mean():.4f}  std={X.std():.4f}")
    log.info(f"  Après scaling : mean={X_scaled.mean():.4f}  "
             f"std={X_scaled.std():.4f}")
    log.info(f"  Shape finale  : {X_scaled.shape}")

    return X_scaled


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def prepare(
    input_csv:     str,
    scaler_path:   str = DEFAULT_SCALER,
    features_path: str = DEFAULT_FEATURES,
    output_path:   str = DEFAULT_OUTPUT,
) -> np.ndarray:
    """
    Pipeline complet : CSV brut → tableau NumPy scalé.

    Returns:
        np.ndarray shape (N_frames, 48) — prêt pour sliding window BiLSTM
    """
    t0 = time.perf_counter()
    log.info("=" * 58)
    log.info("  PIXIE — PREPARE DATA")
    log.info("=" * 58)

    # ── 1. Artefacts ─────────────────────────────────────────────────────
    scaler, feature_names = load_artifacts(scaler_path, features_path)

    # ── 2. CSV brut ───────────────────────────────────────────────────────
    df = load_csv(input_csv)

    # ── 3. Encodage catégoriels ───────────────────────────────────────────
    log.info("Encodage one-hot des colonnes catégorielles...")
    df = encode_categoricals(df)

    # ── 4. Alignement colonnes ────────────────────────────────────────────
    df = align_columns(df, feature_names)

    # ── 5. Nettoyage ──────────────────────────────────────────────────────
    df = clean_values(df)

    # ── 6. Scaling ────────────────────────────────────────────────────────
    X_scaled = apply_scaler(df, scaler)

    # ── 7. Sauvegarde ─────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.save(output_path, X_scaled)

    size_kb = os.path.getsize(output_path) / 1024
    elapsed = time.perf_counter() - t0

    log.info("=" * 58)
    log.info(f"  ✅  Données préparées et sauvegardées")
    log.info(f"  Fichier  : {output_path}")
    log.info(f"  Shape    : {X_scaled.shape}  (frames × features)")
    log.info(f"  Taille   : {size_kb:.1f} KB")
    log.info(f"  Durée    : {elapsed:.2f}s")
    log.info("=" * 58)

    return X_scaled


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PIXIE prepare_data — aligne et scale le CSV YOLO",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input",    "-i", required=True,
                   help="CSV brut en entrée (issu de l'extracteur YOLO)")
    p.add_argument("--output",   "-o", default=DEFAULT_OUTPUT,
                   help="Fichier .npy de sortie")
    p.add_argument("--scaler",         default=DEFAULT_SCALER,
                   help="Chemin vers pixie_scaler.pkl")
    p.add_argument("--features",       default=DEFAULT_FEATURES,
                   help="Chemin vers pixie_feature_names.pkl")
    p.add_argument("--verbose",  "-v", action="store_true",
                   help="Log DEBUG")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        prepare(
            input_csv     = args.input,
            scaler_path   = args.scaler,
            features_path = args.features,
            output_path   = args.output,
        )
    except Exception as exc:
        log.error(f"Erreur fatale : {exc}")
        import traceback; traceback.print_exc()
        sys.exit(1)
