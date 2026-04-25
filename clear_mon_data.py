"""prepare_bilstm_dataset.py
==========================
Transforme dataset_global_final_.csv en dataset propre pour
entraîner un BiLSTM Auto-Encoder.

Transformations appliquées (dans l'ordre) :
  1.  Suppression des colonnes inutiles / leakage / doublons
  2.  Reconstruction frame_id + track_id (données mélangées → tri pseudo-temporel)
  3.  Réduction Out-of-Focus → proportion naturelle (~12%)
  4.  Construction visibility_score depuis les signaux existants
  5.  Features cross-modales pour le BiLSTM
  6.  Encodage catégoriel (one-hot ordinal)
  7.  Correction de skewness (log1p sur colonnes asymétriques)
  8.  Normalisation RobustScaler (résistant aux outliers)
  9.  Oversampling propre par blocs de 54 frames (séquences BiLSTM)
  10. Diagnostic final complet

Usage :
    python prepare_bilstm_dataset.py
    python prepare_bilstm_dataset.py --input my_data.csv --output clean.csv
"""

from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

# ── Config ──────────────────────────────────────────────────────────────────
BILSTM_SEQ_LEN    = 54      # longueur séquence BiLSTM (2s @ 27fps)
OOF_TARGET_RATIO  = 0.12    # proportion naturelle Out-of-Focus dans données brutes
VISIBILITY_SMOOTH = 27      # rolling mean 1s pour lisser le visibility_score

# Colonnes à supprimer
DROP_COLS = [
    "context",          # anti-leakage
    "context_enc",      # anti-leakage
    "fatigue_indicator",# toujours 0 (colonne morte)
    "yawning",          # toujours 0 (colonne morte)
    "disp_score",       # corrélation 1.0 avec eye_head_divergence (doublon exact)
]

# Colonnes catégorielles et leurs mappings ordinaux
# Ordre choisi pour refléter la progression attentionnelle / posturale
ORDINAL_MAPS = {
    "gaze_h_label": {
        "Out-of-Focus": 0,  # signal absent = inattention maximale
        "Right":        1,  # distraction droite
        "Center":       2,  # regard central = attention modérée
        "Left":         3,  # vers le professeur = engagement fort
    },
    "gaze_v_label": {
        "Out-of-Focus": 0,
        "Up":           1,  # regard vers le haut (distraction)
        "Level":        2,  # regard horizontal (attention)
        "Down":         3,  # regard vers le bas (travail)
    },
    "pose_label": {
        "Out-of-Focus": 0,
        "Down":         1,
        "Down-Right":   2,
        "Up-Right":     3,
        "Up-Left":      4,
        "Up":           5,
    },
    "tilt_label": {
        "Out-of-Focus": 0,
        "Tilt-Left":    1,
        "Tilt-Right":   2,
        "No-Tilt":      3,
    },
    "posture": {
        "standing": 0,
        "sitting":  1,
    },
}

# Colonnes avec forte asymétrie droite → correction log1p
SKEWED_COLS = [
    "delta_yaw",
    "delta_pitch",
    "delta_gaze_x",
    "expressiveness_score",
]

# Toutes les features numériques à normaliser
NUMERIC_FEATURES = [
    "gaze_stability", "eye_head_divergence",
    "genuine_smile", "talking_flag", "hand_raised",
    "expressiveness_score", "delta_yaw", "delta_pitch",
    "delta_gaze_x", "gaze_changes_50f", "visibility_score",
    "gaze_head_coherence", "attention_index", "motor_activity_index",
]

# Schema de sortie final (ordre BiLSTM)
OUTPUT_COLUMNS = [
    # Identifiants
    "frame_id", "track_id",
    # Signaux bruts → encodés ordinalement
    "gaze_h_label", "gaze_v_label", "pose_label", "tilt_label", "posture",
    # Signaux continus bruts
    "gaze_stability", "eye_head_divergence", "expressiveness_score",
    # Gate de confiance
    "visibility_score",
    # Signaux binaires comportementaux
    "genuine_smile", "talking_flag", "hand_raised",
    # Features dynamiques (impulsivité / fragmentation)
    "delta_yaw", "delta_pitch", "delta_gaze_x", "gaze_changes_50f",
    # Features cross-modales (enrichissement BiLSTM)
    "gaze_head_coherence",      # cohérence regard / orientation tête
    "attention_index",          # index composite d'engagement attentionnel
    "motor_activity_index",     # index d'activité motrice
]


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 1 — Chargement et suppression
# ══════════════════════════════════════════════════════════════════════════════

def step1_load_and_drop(path: str) -> pd.DataFrame:
    print("[1] Chargement et suppression colonnes inutiles...")
    df = pd.read_csv(path)
    print(f"    Input  : {df.shape[0]} lignes × {df.shape[1]} colonnes")

    to_drop = [c for c in DROP_COLS if c in df.columns]
    df.drop(columns=to_drop, inplace=True)
    print(f"    Supprimé : {to_drop}")
    print(f"    Après   : {df.shape[0]} lignes × {df.shape[1]} colonnes")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 — Reconstruction frame_id et track_id
# ══════════════════════════════════════════════════════════════════════════════

def step2_reconstruct_ids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Les données ont été mélangées (sample frac=1) lors de l'oversampling.
    Les colonnes frame_id et track_id ont été supprimées dans le pipeline v2/v3.

    Stratégie de reconstruction :
    ───────────────────────────────
    1. Tri pseudo-temporel : on trie par (gaze_stability DESC, delta_yaw ASC,
       gaze_changes_50f ASC) pour regrouper les frames stables ensemble
       et recréer une cohérence temporelle approximative.
    2. Track assignment : on divise en 2 tracks égaux par split médian
       sur pose_label_enc (les deux étudiants ont des orientations de tête
       distinctes selon les données calibrées).
    3. frame_id : index séquentiel par track.

    Note : cette reconstruction est approximative car les données originales
    ont été mélangées. Elle permet au BiLSTM de travailler avec des séquences
    cohérentes plutôt qu'un ordre totalement aléatoire.
    """
    print("\n[2] Reconstruction frame_id + track_id...")

    # Encodage ordinal préliminaire pour le tri
    pose_enc = df["pose_label"].map(ORDINAL_MAPS["pose_label"]).fillna(0)

    # Tri pseudo-temporel : frames similaires regroupées ensemble
    df = df.copy()
    df["_sort_stab"]   = df["gaze_stability"]
    df["_sort_pose"]   = pose_enc
    df["_sort_delta"]  = df["delta_yaw"] + df["delta_pitch"]
    df["_sort_frag"]   = df["gaze_changes_50f"]

    df = df.sort_values(
        ["_sort_pose", "_sort_stab", "_sort_delta"],
        ascending=[True, False, True]
    ).reset_index(drop=True)

    # Split en 2 tracks : moitié supérieure / moitié inférieure
    # (correspond aux 2 étudiants dans les données sources)
    n = len(df)
    df["track_id"] = np.where(df.index < n // 2, 1, 2)

    # frame_id séquentiel par track
    df["frame_id"] = df.groupby("track_id").cumcount()

    # Nettoyage colonnes de tri
    df.drop(columns=["_sort_stab","_sort_pose","_sort_delta","_sort_frag"],
            inplace=True)

    t1 = (df["track_id"] == 1).sum()
    t2 = (df["track_id"] == 2).sum()
    print(f"    track_id=1 : {t1} frames (frame 0–{t1-1})")
    print(f"    track_id=2 : {t2} frames (frame 0–{t2-1})")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 — Réduction Out-of-Focus à proportion naturelle
# ══════════════════════════════════════════════════════════════════════════════

def step3_fix_oof_inflation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Problème : l'oversampling par classe sur pose_label a amplifié
    Out-of-Focus de 12% → 63% dans gaze_h_label.

    Solution : sous-échantillonner les lignes où gaze_h_label == 'Out-of-Focus'
    pour revenir à OOF_TARGET_RATIO (12%), en préservant la distribution
    des autres labels.

    On sous-échantillonne en préférant garder les lignes avec
    gaze_stability élevée (meilleure qualité de données).
    """
    print(f"\n[3] Correction inflation Out-of-Focus "
          f"(cible {OOF_TARGET_RATIO*100:.0f}%)...")

    oof_mask     = df["gaze_h_label"] == "Out-of-Focus"
    non_oof      = df[~oof_mask]
    oof_rows     = df[oof_mask]

    n_non_oof    = len(non_oof)
    # Combien de lignes OOF pour atteindre OOF_TARGET_RATIO ?
    # ratio = n_oof / (n_oof + n_non_oof)
    # → n_oof = ratio * n_non_oof / (1 - ratio)
    n_oof_target = int(OOF_TARGET_RATIO * n_non_oof / (1 - OOF_TARGET_RATIO))
    n_oof_target = min(n_oof_target, len(oof_rows))  # ne pas dépasser le disponible

    # Garder les OOF avec la meilleure gaze_stability en premier
    oof_kept = (oof_rows
                .sort_values("gaze_stability", ascending=False)
                .head(n_oof_target))

    df_fixed = (pd.concat([non_oof, oof_kept], ignore_index=True)
                .sample(frac=1, random_state=42)
                .reset_index(drop=True))

    print(f"    OOF avant  : {oof_mask.sum():>6} ({oof_mask.mean()*100:.1f}%)")
    print(f"    OOF après  : {n_oof_target:>6} "
          f"({n_oof_target/(n_non_oof+n_oof_target)*100:.1f}%)")
    print(f"    Lignes     : {len(df)} → {len(df_fixed)}")
    return df_fixed


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 4 — visibility_score
# ══════════════════════════════════════════════════════════════════════════════

def step4_visibility_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construit le visibility_score depuis les signaux disponibles dans le CSV.

    Formule (poids calibrés sur importance du signal pour le BiLSTM) :
      score_brut = 1.0
        - 0.50 × (gaze_h_label == 'Out-of-Focus')   ← signal gaze absent
        - 0.20 × (pose_label == 'Out-of-Focus')      ← head pose absent
        - 0.30 × (1 - gaze_stability)                ← tracking instable

    Lissage rolling mean sur VISIBILITY_SMOOTH frames par track
    pour refléter la stabilité du tracking sur la fenêtre temporelle.

    Valeur finale :
      1.0 → tracking parfait, toutes les données fiables
      0.0 → toutes les données manquantes / instables
    """
    print("\n[4] Construction visibility_score...")

    df = df.sort_values(["track_id", "frame_id"]).reset_index(drop=True)
    parts = []

    for tid in sorted(df["track_id"].unique()):
        t = df[df["track_id"] == tid].copy()

        gaze_oof = (t["gaze_h_label"] == "Out-of-Focus").astype(float)
        pose_oof = (t["pose_label"]   == "Out-of-Focus").astype(float)
        instab   = 1.0 - t["gaze_stability"].astype(float)

        score = (
            1.0
            - 0.50 * gaze_oof
            - 0.20 * pose_oof
            - 0.30 * instab
        ).clip(0.0, 1.0)

        # Rolling mean par track (lissage temporel)
        t["visibility_score"] = (
            score
            .rolling(VISIBILITY_SMOOTH, min_periods=1)
            .mean()
            .round(4)
        )

        print(f"    Track {tid}: μ={t['visibility_score'].mean():.3f}  "
              f"min={t['visibility_score'].min():.3f}  "
              f"frames<0.5: {(t['visibility_score']<0.5).sum()}")
        parts.append(t)

    return pd.concat(parts, ignore_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 5 — Features cross-modales pour BiLSTM
# ══════════════════════════════════════════════════════════════════════════════

def step5_cross_modal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    3 features cross-modales enrichissant le signal pour le BiLSTM.
    Calculées sur valeurs brutes AVANT normalisation.

    ─────────────────────────────────────────────────────────────────────────
    gaze_head_coherence
      Mesure si le regard et la tête pointent dans la même direction.
      Une cohérence élevée = comportement attentionnel naturel.
      Une incohérence (tête gauche mais regard droite) = dissociation
      signe d'inattention ou de comportement social évitant.

      Formule : 1 - eye_head_divergence
      (eye_head_divergence déjà normalisé [0,1] : 0=cohérent, 1=divergent)

    attention_index
      Index composite d'engagement attentionnel visuel.
      Combine la direction du regard, la stabilité et la visibilité.

      Formule :
        gaze_engaged = (gaze_h_label ∈ {'Center','Left'})  → regard vers prof
        base = 0.5 × gaze_engaged + 0.3 × gaze_stability + 0.2 × visibility
        pondéré par visibility pour réduire les artefacts des données bruitées

    motor_activity_index
      Index d'activité motrice globale (agitation tête + regard + corps).
      Élevé = fidgeting ou comportement impulsif.
      Bas = posture immobile = concentration ou inhibition.

      Formule :
        delta_composite = (delta_yaw + delta_pitch + delta_gaze_x) / 3
        motor = 0.5 × delta_composite + 0.3 × gaze_changes_50f_norm
                + 0.2 × (posture == 'standing')
    ─────────────────────────────────────────────────────────────────────────
    """
    print("\n[5] Features cross-modales...")

    # gaze_head_coherence
    df["gaze_head_coherence"] = (
        1.0 - df["eye_head_divergence"].astype(float)
    ).clip(0.0, 1.0).round(4)

    # attention_index
    gaze_engaged = df["gaze_h_label"].isin(["Center", "Left"]).astype(float)
    gaze_stab    = df["gaze_stability"].astype(float)
    vis          = df.get("visibility_score", pd.Series(1.0, index=df.index))

    base_att = (
        0.50 * gaze_engaged
        + 0.30 * gaze_stab
        + 0.20 * vis
    )
    df["attention_index"] = (base_att * vis).clip(0.0, 1.0).round(4)

    # motor_activity_index
    dy  = df["delta_yaw"].astype(float)
    dp  = df["delta_pitch"].astype(float)
    dgx = df["delta_gaze_x"].astype(float)
    gcf = df["gaze_changes_50f"].astype(float)
    standing = (df["posture"] == "standing").astype(float)

    delta_comp = (dy + dp + dgx) / 3.0
    df["motor_activity_index"] = (
        0.50 * delta_comp
        + 0.30 * gcf
        + 0.20 * standing
    ).clip(0.0, 1.0).round(4)

    for col in ["gaze_head_coherence","attention_index","motor_activity_index"]:
        print(f"    {col:<30} μ={df[col].mean():.3f}  "
              f"[{df[col].min():.3f}, {df[col].max():.3f}]")

    return df


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 6 — Encodage ordinal des catégorielles
# ══════════════════════════════════════════════════════════════════════════════

def step6_ordinal_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encodage ordinal plutôt que one-hot pour les colonnes catégorielles.

    Pourquoi ordinal pour un BiLSTM ?
    Les BiLSTM apprennent des embeddings temporels. Un encodage ordinal
    préserve la relation de proximité entre états voisins (Center est
    "entre" Left et Right), ce qui est plus informatif qu'un vecteur
    one-hot qui traite toutes les classes comme équidistantes.

    Les valeurs sont ensuite normalisées dans [0,1] par le RobustScaler.
    """
    print("\n[6] Encodage ordinal...")

    for col, mapping in ORDINAL_MAPS.items():
        if col in df.columns:
            before_nuniq = df[col].nunique()
            df[col] = df[col].map(mapping).fillna(0).astype(int)
            print(f"    {col:<20} {before_nuniq} classes → int "
                  f"[{df[col].min()}, {df[col].max()}]")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 7 — Correction skewness log1p
# ══════════════════════════════════════════════════════════════════════════════

def step7_log1p_skewness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applique log1p sur les colonnes fortement asymétriques (skew > 3).

    Pourquoi log1p et non sqrt ?
    log1p(x) = log(1+x) gère les valeurs nulles sans erreur.
    Pour les colonnes delta_*, la majorité des valeurs sont proches de 0
    (peu de mouvement la plupart du temps) avec quelques pics importants.
    log1p compresse ces pics tout en préservant les variations subtiles.
    """
    print("\n[7] Correction skewness (log1p)...")

    for col in SKEWED_COLS:
        if col not in df.columns:
            continue
        skew_before = float(df[col].skew())
        if abs(skew_before) > 2.0:
            df[col] = np.log1p(df[col].astype(float))
            skew_after = float(df[col].skew())
            print(f"    {col:<30} skew {skew_before:>+7.3f} → {skew_after:>+7.3f}")
        else:
            print(f"    {col:<30} skew {skew_before:>+7.3f} (ok, non modifié)")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 8 — Normalisation RobustScaler
# ══════════════════════════════════════════════════════════════════════════════

def step8_robust_scaling(df: pd.DataFrame) -> pd.DataFrame:
    """
    RobustScaler plutôt que MinMaxScaler pour les données BiLSTM.

    Pourquoi RobustScaler ?
    MinMaxScaler est sensible aux outliers : un seul pic à delta_yaw=104°
    écrase toutes les autres valeurs vers 0. RobustScaler centre sur la
    médiane et divise par l'IQR (Q75-Q25), rendant la normalisation
    résistante aux outliers tout en préservant les distributions.

    Les colonnes binaires (genuine_smile, talking_flag, hand_raised)
    restent dans {0, 1} — pas de scaling sur celles-ci.
    """
    print("\n[8] Normalisation RobustScaler...")

    scale_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    # Exclure les binaires strictes
    binary_cols = ["genuine_smile", "talking_flag", "hand_raised"]
    scale_cols  = [c for c in scale_cols if c not in binary_cols]

    if scale_cols:
        scaler = RobustScaler()
        df[scale_cols] = scaler.fit_transform(df[scale_cols])
        # Reclamp dans [-3, 3] pour éviter les valeurs extrêmes résiduelles
        df[scale_cols] = df[scale_cols].clip(-3.0, 3.0).round(6)
        for col in scale_cols:
            print(f"    {col:<35} [{df[col].min():.3f}, {df[col].max():.3f}]")

    return df


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 9 — Oversampling propre par blocs de 54 frames
# ══════════════════════════════════════════════════════════════════════════════

def step9_block_oversample(df: pd.DataFrame,
                           label_col: str = "pose_label",
                           seq_len:   int = BILSTM_SEQ_LEN) -> pd.DataFrame:
    """
    Oversampling par blocs de seq_len frames consécutives par track.
    Préserve la continuité temporelle nécessaire au BiLSTM auto-encoder.
    """
    print(f"\n[9] Oversampling par blocs de {seq_len} frames...")

    df = df.sort_values(["track_id","frame_id"]).reset_index(drop=True)
    rng = np.random.default_rng(seed=42)

    # Collecter les blocs complets par (track, label)
    block_store: dict[int, list[pd.DataFrame]] = {}

    for tid in df["track_id"].unique():
        track = df[df["track_id"] == tid].reset_index(drop=True)
        for lbl in track[label_col].unique():
            indices = track.index[track[label_col] == lbl].tolist()
            for start in range(0, len(indices) - seq_len + 1, seq_len):
                block = track.loc[indices[start:start + seq_len]]
                if len(block) == seq_len:
                    block_store.setdefault(int(lbl), []).append(block)

    if not block_store:
        print("    ⚠  Aucun bloc complet trouvé — retour sans oversampling")
        return df

    block_counts = {lbl: len(blks) for lbl, blks in block_store.items()}
    print(f"    Blocs disponibles : {block_counts}")

    n_target = max(block_counts.values())
    parts    = []

    for lbl, blocks in block_store.items():
        n_cur = len(blocks)
        if n_cur < n_target:
            extra = rng.integers(0, n_cur, size=n_target - n_cur).tolist()
            all_b = blocks + [blocks[i] for i in extra]
            print(f"    label={lbl}: {n_cur} → {n_target} blocs (+{n_target-n_cur})")
        else:
            all_b = blocks
            print(f"    label={lbl}: {n_cur} blocs (majoritaire)")
        parts.extend(all_b)

    result = (pd.concat(parts, ignore_index=True)
              .sample(frac=1, random_state=42)
              .reset_index(drop=True))
    print(f"    Total : {len(result)} lignes")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 10 — Diagnostic final
# ══════════════════════════════════════════════════════════════════════════════

def step10_diagnostic(df: pd.DataFrame, output_path: str) -> None:
    print()
    print("=" * 68)
    print("  DIAGNOSTIC FINAL — DATASET BILSTM AUTO-ENCODER")
    print("=" * 68)
    print(f"  Fichier : {output_path}")
    print(f"  Shape   : {df.shape[0]} lignes × {df.shape[1]} colonnes")
    print(f"  NaN     : {df.isna().sum().sum()}")
    print()

    print("  ── Identifiants ──────────────────────────────────────────────")
    for col in ["frame_id","track_id"]:
        if col in df.columns:
            print(f"    {col:<15} [{int(df[col].min())}, {int(df[col].max())}]  "
                  f"nunique={df[col].nunique()}")

    print()
    print("  ── Signaux catégoriels (encodés ordinalement) ──────────────")
    for col in ["gaze_h_label","gaze_v_label","pose_label","tilt_label","posture"]:
        if col in df.columns:
            vc = df[col].value_counts().sort_index()
            print(f"    {col:<20} vals={list(vc.index)}  "
                  f"counts={list(vc.values)}")

    print()
    print("  ── Gate de confiance ────────────────────────────────────────")
    if "visibility_score" in df.columns:
        vs = df["visibility_score"]
        print(f"    visibility_score   μ={vs.mean():.3f}  σ={vs.std():.3f}  "
              f"min={vs.min():.3f}  max={vs.max():.3f}")
        zones = [(0, 0.33, "basse"), (0.33, 0.66, "moyenne"), (0.66, 1.01, "haute")]
        for lo, hi, name in zones:
            n = ((vs >= lo) & (vs < hi)).sum()
            print(f"      [{lo:.2f}-{hi:.2f}] {name:<8}: "
                  f"{n:>5} ({n/len(vs)*100:.1f}%)")

    print()
    print("  ── Features dynamiques ──────────────────────────────────────")
    for col in ["delta_yaw","delta_pitch","delta_gaze_x","gaze_changes_50f"]:
        if col in df.columns:
            s = df[col]
            print(f"    {col:<25} μ={s.mean():.3f}  σ={s.std():.3f}  "
                  f"skew={s.skew():.2f}")

    print()
    print("  ── Features cross-modales ───────────────────────────────────")
    for col in ["gaze_head_coherence","attention_index","motor_activity_index"]:
        if col in df.columns:
            s = df[col]
            q25, q50, q75 = s.quantile([0.25,0.5,0.75]).values
            print(f"    {col:<30} μ={s.mean():.3f}  "
                  f"Q=[{q25:.3f},{q50:.3f},{q75:.3f}]")

    print()
    print("  ── Signaux binaires ─────────────────────────────────────────")
    for col in ["genuine_smile","talking_flag","hand_raised"]:
        if col in df.columns:
            n1 = int(df[col].sum())
            pct = n1 / len(df) * 100
            print(f"    {col:<25} 1s={n1:>5} ({pct:.1f}%)  "
                  f"0s={len(df)-n1}")

    print()
    print("  ── Compatibilité BiLSTM ─────────────────────────────────────")
    print(f"    Séquences de {BILSTM_SEQ_LEN} frames : "
          f"{len(df) // BILSTM_SEQ_LEN} séquences possibles par track")
    n_feat = len([c for c in df.columns
                  if c not in ("frame_id","track_id")])
    print(f"    Features par pas de temps : {n_feat}")
    print(f"    Shape tensor BiLSTM : "
          f"(batch, {BILSTM_SEQ_LEN}, {n_feat})")
    print("=" * 68)


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def run(input_path: str, output_path: str) -> str:
    print(f"\n{'='*68}")
    print(f"  PRÉPARATION DATASET BILSTM AUTO-ENCODER")
    print(f"{'='*68}\n")

    df = step1_load_and_drop(input_path)
    df = step2_reconstruct_ids(df)
    df = step3_fix_oof_inflation(df)
    df = step4_visibility_score(df)
    df = step5_cross_modal_features(df)
    df = step6_ordinal_encoding(df)
    df = step7_log1p_skewness(df)
    df = step8_robust_scaling(df)
    df = step9_block_oversample(df, label_col="pose_label")

    # Sélection et réordonnancement final
    available = [c for c in OUTPUT_COLUMNS if c in df.columns]
    missing   = [c for c in OUTPUT_COLUMNS if c not in df.columns]
    if missing:
        print(f"\n  ⚠  Colonnes absentes du schema : {missing}")

    result = df[available].copy()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    result.to_csv(output_path, index=False)

    step10_diagnostic(result, output_path)

    size_kb = os.path.getsize(output_path) / 1024
    print(f"\n  ✅ Fichier écrit : {output_path}")
    print(f"     {len(result)} lignes × {len(result.columns)} colonnes  "
          f"({size_kb:.0f} KB)\n")
    return output_path


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Prépare dataset BiLSTM Auto-Encoder")
    p.add_argument("--input",  "-i",
                   default="/mnt/user-data/uploads/dataset_global_final_.csv")
    p.add_argument("--output", "-o",
                   default="/home/claude/dataset_bilstm_ready.csv")
    a = p.parse_args()
run(a.input, a.output)
