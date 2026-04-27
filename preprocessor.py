"""
pixie_autoencoder.py
=====================
Pixie — BiLSTM Autoencoder Comportemental (Version Production)
==============================================================

Amélioration majeure de l'architecture de base (LSTM Autoencoder).

Architecture : Encoder-Decoder BiLSTM
  ┌─────────────────────────────────────────────────────────────────┐
  │  ENCODEUR                                                        │
  │    Bidirectional LSTM (128)   ← retourne toute la séquence      │
  │    BatchNormalization                                            │
  │    Dropout (0.3)                                                 │
  │    Bidirectional LSTM (64)    ← produit le vecteur résumé       │
  │    BatchNormalization                                            │
  │    Dropout (0.3)                                                 │
  │    Dense (32, relu)           ← espace latent (bottleneck)      │
  │                                                                  │
  │  DÉCODEUR                                                        │
  │    RepeatVector(SEQ_LEN)      ← déplie le vecteur latent        │
  │    Bidirectional LSTM (64)    ← reconstruction temporelle       │
  │    BatchNormalization                                            │
  │    Dropout (0.3)                                                 │
  │    Bidirectional LSTM (128)                                      │
  │    BatchNormalization                                            │
  │    TimeDistributed Dense(n_features) ← reconstruction           │
  └─────────────────────────────────────────────────────────────────┘

6 améliorations vs version de base :
  1. BiLSTM : LSTM unidirectionnels → Bidirectional LSTM + BN + Dropout
  2. Visibility-Weighted Loss : MSE pondéré par visibility_score ∈ [0,1]
  3. Espace latent 32D + méthode du coude (K=2→8) pour valider n_clusters
  4. Apple Silicon MPS / GPU CUDA / CPU auto-détection
  5. Anti-leakage guard sur les features avant entraînement
  6. Visualisation PCA enrichie : centroids, silhouette, annotations

Clustering : K-Means sur l'espace latent (4 groupes comportementaux)
  0: Engaged / Active
  1: Distracted / Daydreaming
  2: Fatigued / Disengaged
  3: Social / Restless

Usage :
  # Depuis dataset_pixie_final.csv (sortie de preprocessor.py)
  python pixie_autoencoder.py

  # Depuis le CSV source brut
  python pixie_autoencoder.py --csv all_raw_clean_labels.csv

  # Désactiver le visibility gate (ablation)
  python pixie_autoencoder.py --no_vis_weight

  # Nombre de clusters personnalisé
  python pixie_autoencoder.py --n_clusters 5
"""

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # sans display (sauvegarde PNG)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import joblib

warnings.filterwarnings("ignore")

# ── TensorFlow / Keras ─────────────────────────────────────────────────────
try:
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (
        Bidirectional, LSTM, Input, RepeatVector,
        TimeDistributed, Dense, Dropout, BatchNormalization,
    )
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    import tensorflow.keras.backend as K
except ImportError:
    print("[ERROR] TensorFlow not found.\n  pip install tensorflow")
    sys.exit(1)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1 — CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

SEQ_LEN    = 50      # frames par séquence (~1.5s à 30fps)
LATENT_DIM = 32      # dimension de l'espace latent
N_CLUSTERS = 4       # nombre de comportements à découvrir
EPOCHS     = 30
BATCH_SIZE = 64
VAL_SPLIT  = 0.1

# Colonnes catégorielles à one-hot encoder
CAT_COLS  = ["pose_label", "gaze_h_label", "gaze_v_label", "posture"]

# Colonnes booléennes → cast float
BOOL_COLS = ["genuine_smile", "fatigue_indicator", "yawning", "talking_flag", "hand_raised"]

# Colonne de visibilité (pondération de la loss)
VISIBILITY_COL = "visibility_score"

# Colonnes à EXCLURE absolument (leakage)
# context est absent du dataset_pixie_final.csv (retiré par preprocessor.py)
# On l'ajoute quand même par sécurité
LEAKAGE_PATTERNS = ["_score", "_index", "_target"]
LEAKAGE_WHITELIST = {
    # Colonnes légitimes dont le nom finit par '_score'
    "expressiveness_score",
    "disp_score",
    "visibility_score",
    "delta_disp_score",
    "delta_expressiveness_score",
}
LEAKAGE_EXPLICIT = [
    "context", "context_enc",
    "engagement_score", "focus_fluctuation_index",
    "vigilance_index", "expressive_alignment_index",
]

# Cluster labels — English (deployment-ready)
CLUSTER_LABELS: Dict[int, str] = {
    0: "Engaged / Active",
    1: "Distracted / Daydreaming",
    2: "Fatigued / Disengaged",
    3: "Social / Restless",
}
CLUSTER_COLORS = ["#2ecc71", "#e67e22", "#e74c3c", "#3498db"]


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — DEVICE SETUP (MPS > CUDA > CPU)
# ═════════════════════════════════════════════════════════════════════════════

def configure_device() -> str:
    """
    Configure TensorFlow pour utiliser le meilleur accélérateur disponible.

    Priorité :
      1. Apple Silicon MPS (Metal Performance Shaders)
      2. NVIDIA CUDA
      3. CPU

    Returns:
        device_name : str (pour logging)
    """
    # Apple Silicon MPS
    try:
        physical = tf.config.list_physical_devices("GPU")
        if physical:
            for gpu in physical:
                tf.config.experimental.set_memory_growth(gpu, True)
            device = f"MPS/GPU ({len(physical)} device(s) detected)"
        else:
            # MPS via le plugin Apple
            if hasattr(tf.config, "list_physical_devices"):
                mps_devs = [d for d in tf.config.list_physical_devices()
                            if "GPU" in d.device_type.upper()]
                if mps_devs:
                    device = "Apple MPS (Metal)"
                else:
                    device = "CPU"
            else:
                device = "CPU"
    except Exception:
        device = "CPU"

    # TF_METAL plugin detection
    try:
        import tensorflow_metal   # noqa: F401
        device = "Apple Silicon (tensorflow-metal)"
    except ImportError:
        pass

    print(f"[Device] Using: {device}")
    return device


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — PRÉTRAITEMENT & ANTI-LEAKAGE
# ═════════════════════════════════════════════════════════════════════════════

def anti_leakage_guard(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Vérifie et supprime toute colonne target/score avant l'entraînement.

    Règles :
      1. Liste explicite LEAKAGE_EXPLICIT
      2. Colonnes de type constant (zero-variance)
      3. Colonnes dont le nom finit par _score/_index/_target
         ET qui ne sont pas dans LEAKAGE_WHITELIST

    Returns:
        df_clean   : DataFrame sans les colonnes de leakage
        removed    : liste des colonnes supprimées (pour log)
    """
    to_remove = []

    # Règle 1 — liste explicite
    for col in LEAKAGE_EXPLICIT:
        if col in df.columns:
            to_remove.append(col)

    # Règle 2 — colonnes constantes
    for col in df.select_dtypes(include="number").columns:
        if df[col].nunique() <= 1 and col not in to_remove:
            to_remove.append(col)
    for col in df.select_dtypes(include="object").columns:
        if df[col].nunique() <= 1 and col not in to_remove:
            to_remove.append(col)

    # Règle 3 — pattern suspicious
    for col in df.columns:
        if col in to_remove or col in LEAKAGE_WHITELIST:
            continue
        if any(col.lower().endswith(pat) for pat in LEAKAGE_PATTERNS):
            to_remove.append(col)

    if to_remove:
        print(f"[AntiLeakage] Removing {len(to_remove)} col(s): {to_remove}")
        df = df.drop(columns=[c for c in to_remove if c in df.columns])
    else:
        print("[AntiLeakage] No leakage columns found.")

    return df, to_remove


def preprocess(
    df:           pd.DataFrame,
    seq_len:      int = SEQ_LEN,
    use_vis_weight: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str], StandardScaler]:
    """
    Pipeline de prétraitement complet pour l'autoencoder.

    Étapes :
      1. Anti-leakage guard
      2. One-hot encoding des catégorielles
      3. Cast booléens → float
      4. Extraction du visibility_score (pour la loss)
      5. Sélection et normalisation des features numériques (StandardScaler)
      6. Création des séquences 3D (N_windows, seq_len, n_features)
         PAR ÉLÈVE pour éviter le bleeding cross-student
      7. Extraction de la visibilité moyenne par fenêtre

    Returns:
      X            : (N, seq_len, n_features)  float32
      vis_weights  : (N,)                       float32  visibilité moyenne / fenêtre
      feature_names: list des noms de features
      scaler       : StandardScaler fitté
    """
    # ── 0. Sort par (élève, frame) ────────────────────────────────────────────
    id_col = "persistent_id" if "persistent_id" in df.columns else "track_id"
    df = df.sort_values([id_col, "frame_id"]).reset_index(drop=True)

    # ── 1. Anti-leakage ───────────────────────────────────────────────────────
    df, _ = anti_leakage_guard(df)

    # ── 2. Extraction du visibility_score AVANT OHE (feature continue) ────────
    if VISIBILITY_COL in df.columns:
        vis_raw = df[VISIBILITY_COL].values.astype(np.float32)
        vis_raw = np.clip(vis_raw, 0.0, 1.0)
    else:
        print(f"[Preprocess] WARN: '{VISIBILITY_COL}' absent → vis=1.0 pour tout")
        vis_raw = np.ones(len(df), dtype=np.float32)

    # ── 3. One-hot encoding ───────────────────────────────────────────────────
    cat_present = [c for c in CAT_COLS if c in df.columns]
    if cat_present:
        df = pd.get_dummies(df, columns=cat_present)

    # ── 4. Cast booléens ──────────────────────────────────────────────────────
    for col in BOOL_COLS:
        if col in df.columns:
            df[col] = df[col].map(
                lambda v: 1.0 if str(v).lower() in ("true", "1", "1.0") else 0.0
            ).astype(np.float32)

    # ── 5. Sélection des features finales ─────────────────────────────────────
    exclude = set(ID_COLS_RUNTIME) | {id_col}
    feature_cols = [c for c in df.columns
                    if c not in exclude
                    and df[c].dtype in (np.float32, np.float64,
                                        np.int32, np.int64, bool)]

    print(f"[Preprocess] Features ({len(feature_cols)}): {feature_cols[:8]}…")

    data = df[feature_cols].astype(np.float32).values   # (N_frames, F)

    # ── 6. Normalisation ──────────────────────────────────────────────────────
    scaler      = StandardScaler()
    data_scaled = scaler.fit_transform(data).astype(np.float32)

    # Remplacer les NaN/Inf résiduels
    data_scaled = np.nan_to_num(data_scaled, nan=0.0, posinf=1.0, neginf=-1.0)

    # ── 7. Création des séquences par élève (pas de bleeding) ─────────────────
    sequences  = []
    vis_windows = []
    student_ids = df[id_col].values

    for sid in np.unique(student_ids):
        mask       = student_ids == sid
        X_s        = data_scaled[mask]
        vis_s      = vis_raw[mask]
        n          = len(X_s)

        for i in range(n - seq_len + 1):
            sequences.append(X_s[i: i + seq_len])
            vis_windows.append(float(vis_s[i: i + seq_len].mean()))

    X   = np.array(sequences,   dtype=np.float32)   # (N, seq_len, F)
    vis = np.array(vis_windows, dtype=np.float32)   # (N,)

    print(f"[Preprocess] X shape: {X.shape}  vis shape: {vis.shape}")
    print(f"  vis stats: mean={vis.mean():.3f}  min={vis.min():.3f}  "
          f"max={vis.max():.3f}  low<0.4: {int((vis<0.4).sum())}")

    return X, vis, feature_cols, scaler


# Colonnes à exclure lors de la sélection des features (IDs non-features)
ID_COLS_RUNTIME = {"frame_id", "track_id", "persistent_id"}


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — VISIBILITY-WEIGHTED LOSS
# ═════════════════════════════════════════════════════════════════════════════

def build_visibility_loss(vis_weights_batch: tf.Tensor):
    """
    Fabrique une fonction de perte MSE pondérée par la visibilité.

    Logique :
      - Si visibility ≈ 1.0 (élève bien visible) : perte pleine
      - Si visibility ≈ 0.1 (élève de dos/occulté) : perte ÷ 10
        → protège les poids contre des gradients aberrants

    La pondération se fait par fenêtre (scalar par sample du batch),
    puis broadcastée sur (seq_len, n_features).

    Args:
        vis_weights_batch : (B,) tensor de visibilités [0,1]

    Returns:
        loss_fn : callable (y_true, y_pred) → scalar loss
    """
    def visibility_weighted_mse(y_true, y_pred):
        # MSE element-wise : (B, seq_len, n_features)
        mse = K.mean(K.square(y_pred - y_true), axis=[1, 2])   # (B,)

        # Pondération par la visibilité de la fenêtre
        weighted = mse * vis_weights_batch

        return K.mean(weighted)   # scalar

    return visibility_weighted_mse


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5 — ARCHITECTURE BiLSTM AUTOENCODER
# ═════════════════════════════════════════════════════════════════════════════

def build_autoencoder(
    seq_len:    int,
    n_features: int,
    latent_dim: int = LATENT_DIM,
    dropout:    float = 0.3,
) -> Tuple[Model, Model]:
    """
    Construit le BiLSTM Autoencoder.

    Encoder → Decoder avec :
      - LSTM bidirectionnels (capturent les patterns avant ET après)
      - BatchNormalization (stabilise l'entraînement, réduit covariate shift)
      - Dropout (régularisation, évite l'overfitting)
      - Bottleneck Dense (espace latent compressé 32D)

    Args:
        seq_len    : longueur des séquences (50)
        n_features : nombre de features après OHE+normalisation
        latent_dim : dimension de l'espace latent (32)
        dropout    : taux de dropout (0.3)

    Returns:
        autoencoder : modèle complet (encodeur + décodeur)
        encoder     : modèle encodeur seul (pour extraire les vecteurs latents)
    """
    inputs = Input(shape=(seq_len, n_features), name="input")

    # ── ENCODEUR ──────────────────────────────────────────────────────────────

    # BiLSTM 1 : retourne toute la séquence (return_sequences=True)
    # → préserve les informations temporelles pour la couche suivante
    x = Bidirectional(
        LSTM(128, activation="tanh", return_sequences=True),
        name="bilstm_enc_1",
    )(inputs)
    x = BatchNormalization(name="bn_enc_1")(x)
    x = Dropout(dropout, name="drop_enc_1")(x)

    # BiLSTM 2 : retourne uniquement le dernier état (return_sequences=False)
    # → comprime la séquence entière en un vecteur de 64×2=128 dims
    x = Bidirectional(
        LSTM(64, activation="tanh", return_sequences=False),
        name="bilstm_enc_2",
    )(x)
    x = BatchNormalization(name="bn_enc_2")(x)
    x = Dropout(dropout, name="drop_enc_2")(x)

    # Bottleneck : espace latent compressé
    latent = Dense(latent_dim, activation="relu", name="latent_space")(x)

    # ── DÉCODEUR ──────────────────────────────────────────────────────────────

    # RepeatVector : déplie le vecteur latent en une séquence de longueur seq_len
    # → (B, latent_dim) → (B, seq_len, latent_dim)
    x = RepeatVector(seq_len, name="repeat")(latent)

    # BiLSTM 3 : reconstruit les dépendances temporelles
    x = Bidirectional(
        LSTM(64, activation="tanh", return_sequences=True),
        name="bilstm_dec_1",
    )(x)
    x = BatchNormalization(name="bn_dec_1")(x)
    x = Dropout(dropout, name="drop_dec_1")(x)

    # BiLSTM 4 : raffine la reconstruction
    x = Bidirectional(
        LSTM(128, activation="tanh", return_sequences=True),
        name="bilstm_dec_2",
    )(x)
    x = BatchNormalization(name="bn_dec_2")(x)

    # Projection finale : revenir aux n_features originaux à chaque pas de temps
    outputs = TimeDistributed(Dense(n_features), name="reconstruction")(x)

    # ── Modèles ───────────────────────────────────────────────────────────────
    autoencoder = Model(inputs, outputs, name="PixieBiLSTM_Autoencoder")
    encoder     = Model(inputs, latent,  name="PixieBiLSTM_Encoder")

    return autoencoder, encoder


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6 — ENTRAÎNEMENT
# ═════════════════════════════════════════════════════════════════════════════

def train_autoencoder(
    X:              np.ndarray,
    vis_weights:    np.ndarray,
    use_vis_weight: bool = True,
    epochs:         int  = EPOCHS,
    batch_size:     int  = BATCH_SIZE,
    val_split:      float = VAL_SPLIT,
) -> Tuple[Model, Model, object]:
    """
    Entraîne le BiLSTM autoencoder.

    Gestion de la perte :
      - use_vis_weight=True  → visibility_weighted_mse
      - use_vis_weight=False → MSE standard (pour ablation)

    Callbacks :
      - EarlyStopping (patience=5, restaure les meilleurs poids)
      - ReduceLROnPlateau (réduit le LR si la val_loss stagne)

    Returns:
        autoencoder : modèle entraîné
        encoder     : encodeur seul
        history     : historique Keras
    """
    n_features = X.shape[2]
    seq_len    = X.shape[1]

    print(f"\n[Train] X.shape={X.shape}  n_features={n_features}")
    print(f"[Train] Loss: {'visibility_weighted_mse' if use_vis_weight else 'mse'}")

    autoencoder, encoder = build_autoencoder(seq_len, n_features)
    autoencoder.summary(line_length=80, print_fn=lambda x: print(f"  {x}"))

    # ── Choix de la fonction de perte ────────────────────────────────────────
    if use_vis_weight:
        # Créer un Dataset TF pour alimenter les vis_weights en même temps que X
        # TF nécessite une approche avec tf.data quand la loss dépend des inputs
        history = _train_with_vis_loss(
            autoencoder, X, vis_weights, epochs, batch_size, val_split
        )
    else:
        autoencoder.compile(optimizer="adam", loss="mse")
        callbacks = _get_callbacks()
        history = autoencoder.fit(
            X, X,
            epochs          = epochs,
            batch_size      = batch_size,
            validation_split = val_split,
            callbacks       = callbacks,
            verbose         = 1,
        )

    return autoencoder, encoder, history


def _train_with_vis_loss(autoencoder, X, vis, epochs, batch_size, val_split):
    n_val    = max(1, int(len(X) * val_split))
    n_train  = len(X) - n_val

    X_train,   X_val   = X[:n_train],   X[n_val:]
    vis_train, vis_val = vis[:n_train],  vis[n_val:]

    def make_dataset(X_arr, vis_arr, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices(
            ({"input": X_arr, "vis": vis_arr}, X_arr)
        ).batch(batch_size)
        if shuffle:
            ds = ds.shuffle(buffer_size=4096, seed=42)
        return ds.prefetch(tf.data.AUTOTUNE)

    # --- CORRECTION ICI : On utilise directement l'autoencoder passé en paramètre ---
    ae_inner = autoencoder 
    
    @tf.function
    def vis_weighted_loss(y_true, y_pred, vis_batch):
        # MSE par échantillon : (Batch,)
        mse = tf.reduce_mean(tf.square(y_pred - y_true), axis=[1, 2])
        return tf.reduce_mean(mse * vis_batch)

    optimizer  = tf.keras.optimizers.Adam(learning_rate=1e-3)
    best_val   = float("inf")
    best_w     = ae_inner.get_weights()
    no_improve = 0
    patience   = 5
    hist_loss  = {"loss": [], "val_loss": []}
    lr_patience = 0

    for epoch in range(1, epochs + 1):
        # -- Phase d'entraînement --
        tr_losses = []
        for (batch_in, y_batch) in make_dataset(X_train, vis_train, shuffle=True):
            x_b   = batch_in["input"]
            vis_b = batch_in["vis"]
            with tf.GradientTape() as tape:
                preds = ae_inner(x_b, training=True)
                loss  = vis_weighted_loss(y_batch, preds, vis_b)
            grads = tape.gradient(loss, ae_inner.trainable_variables)
            optimizer.apply_gradients(zip(grads, ae_inner.trainable_variables))
            tr_losses.append(float(loss))

        # -- Phase de validation --
        val_losses = []
        for (batch_in, y_batch) in make_dataset(X_val, vis_val):
            x_b   = batch_in["input"]
            vis_b = batch_in["vis"]
            preds = ae_inner(x_b, training=False)
            val_losses.append(float(vis_weighted_loss(y_batch, preds, vis_b)))

        tr_l  = np.mean(tr_losses)
        val_l = np.mean(val_losses)
        hist_loss["loss"].append(tr_l)
        hist_loss["val_loss"].append(val_l)

        # Logique Early Stopping & Checkpoint
        if val_l < best_val:
            best_val = val_l
            best_w = ae_inner.get_weights()
            no_improve = 0
            tag = "  ✓"
        else:
            no_improve += 1
            tag = ""

        print(f"  Epoch {epoch:>3}/{epochs} | loss: {tr_l:.5f} | val_loss: {val_l:.5f}{tag}")

        if no_improve >= patience:
            print(f"[Train] Early stopping at epoch {epoch}.")
            break

    ae_inner.set_weights(best_w)
    return type("History", (), {"history": hist_loss})()


def _get_callbacks():
    return [
        EarlyStopping(
            monitor="val_loss", patience=5,
            restore_best_weights=True, verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3,
            min_lr=1e-6, verbose=1,
        ),
    ]


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7 — MÉTHODE DU COUDE + CLUSTERING
# ═════════════════════════════════════════════════════════════════════════════

def elbow_method(
    latent_vectors: np.ndarray,
    k_min: int = 2,
    k_max: int = 8,
    save_path: Optional[str] = "elbow_method.png",
) -> int:
    """
    Calcule l'inertie (WCSS) pour k ∈ [k_min, k_max] et identifie
    automatiquement le coude optimal.

    Algorithme de détection du coude :
      La dérivée seconde de la courbe WCSS est maximale au point
      de courbure maximale (méthode de la dérivée discrète).

    Affiche le graphe et retourne k_optimal.
    """
    print(f"\n[Elbow] Testing k = {k_min} … {k_max}")
    k_range = range(k_min, k_max + 1)
    wcss    = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(latent_vectors)
        wcss.append(km.inertia_)
        print(f"  k={k}  WCSS={km.inertia_:,.1f}")

    # Détection automatique du coude (dérivée seconde)
    if len(wcss) >= 3:
        d1 = np.diff(wcss)
        d2 = np.diff(d1)
        k_optimal = int(k_range[np.argmax(d2) + 1])
    else:
        k_optimal = k_min + 1

    print(f"[Elbow] Auto-detected optimal k = {k_optimal}")

    # ── Graphe du coude ───────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(list(k_range), wcss, "bo-", linewidth=2, markersize=8, label="WCSS")

    # Annoter le coude
    elbow_idx = list(k_range).index(k_optimal)
    ax.axvline(x=k_optimal, color="red", linestyle="--", linewidth=1.5,
               label=f"Coude optimal k={k_optimal}")
    ax.scatter([k_optimal], [wcss[elbow_idx]], color="red", zorder=5, s=100)

    # Annoter les valeurs
    for k, w in zip(k_range, wcss):
        ax.annotate(f"{w:,.0f}", (k, w), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color="#555")

    ax.set_title("Méthode du Coude — Validation du nombre de clusters",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Nombre de clusters (k)", fontsize=11)
    ax.set_ylabel("Inertie (WCSS)", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Elbow] Saved → {save_path}")
    plt.close()

    return k_optimal


def cluster_behaviors(
    latent_vectors: np.ndarray,
    n_clusters:     int = N_CLUSTERS,
) -> Tuple[np.ndarray, KMeans, float]:
    """
    Applique K-Means sur l'espace latent et calcule le score de silhouette.

    Returns:
        clusters    : (N,) labels de cluster pour chaque séquence
        kmeans      : modèle K-Means fitté
        sil_score   : score de silhouette [−1, 1]
    """
    kmeans   = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(latent_vectors)
    sil      = silhouette_score(latent_vectors, clusters)

    print(f"\n[Clustering] k={n_clusters}  silhouette={sil:.4f}")
    for i in range(n_clusters):
        n = int((clusters == i).sum())
        lbl = CLUSTER_LABELS.get(i, f"Cluster {i}")
        print(f"  [{i}] {lbl:<25}  {n:>6} séquences  ({100*n/len(clusters):.1f}%)")

    return clusters, kmeans, sil


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8 — VISUALISATION PCA ENRICHIE
# ═════════════════════════════════════════════════════════════════════════════

def visualize_clusters(
    latent_vectors: np.ndarray,
    clusters:       np.ndarray,
    kmeans:         KMeans,
    sil_score:      float,
    n_clusters:     int = N_CLUSTERS,
    save_path:      str = "pixie_clusters_pca.png",
) -> None:
    """
    Visualisation PCA 2D de l'espace latent avec :
      - Points colorés par cluster avec transparence
      - Centroids marqués (étoiles noires avec contour)
      - Score de silhouette dans le titre
      - Légende avec noms des comportements
      - Statistiques par cluster (taille, % du total)
      - Flèches d'annotation vers les centroids
    """
    pca = PCA(n_components=2, random_state=42)
    X2  = pca.fit_transform(latent_vectors)
    var = pca.explained_variance_ratio_

    # Projeter les centroids K-Means
    centroids_2d = pca.transform(kmeans.cluster_centers_)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        f"Pixie — Clustering Comportemental  |  Silhouette = {sil_score:.3f}",
        fontsize=14, fontweight="bold", y=1.02,
    )

    # ── Graphe principal ──────────────────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor("#f8f9fa")
    ax.grid(True, alpha=0.2, zorder=0)

    patches = []
    for i in range(n_clusters):
        mask  = clusters == i
        color = CLUSTER_COLORS[i % len(CLUSTER_COLORS)]
        label = CLUSTER_LABELS.get(i, f"Cluster {i}")
        n     = int(mask.sum())

        ax.scatter(
            X2[mask, 0], X2[mask, 1],
            c=color, alpha=0.5, s=12, zorder=2, rasterized=True,
        )
        patches.append(mpatches.Patch(color=color,
                                      label=f"[{i}] {label} (n={n})"))

    # Centroids
    for i, (cx, cy) in enumerate(centroids_2d):
        color = CLUSTER_COLORS[i % len(CLUSTER_COLORS)]
        ax.scatter(cx, cy, marker="*", s=300, c="black",
                   edgecolors=color, linewidths=2, zorder=5)
        ax.annotate(
            f"  C{i}",
            (cx, cy), fontsize=9, fontweight="bold",
            color="black", zorder=6,
        )

    ax.set_title(
        f"Projection PCA  ({var[0]*100:.1f}% + {var[1]*100:.1f}% variance expliquée)",
        fontsize=11,
    )
    ax.set_xlabel(f"PC1 ({var[0]*100:.1f}%)", fontsize=10)
    ax.set_ylabel(f"PC2 ({var[1]*100:.1f}%)", fontsize=10)
    ax.legend(handles=patches, fontsize=9, loc="upper right",
              framealpha=0.9)

    # ── Graphe distribution ───────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor("#f8f9fa")
    counts     = [int((clusters == i).sum()) for i in range(n_clusters)]
    labels_bar = [CLUSTER_LABELS.get(i, f"C{i}") for i in range(n_clusters)]
    colors_bar = [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(n_clusters)]

    bars = ax2.bar(range(n_clusters), counts, color=colors_bar, alpha=0.8,
                   edgecolor="white", linewidth=1.5)

    for bar, count in zip(bars, counts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.01,
            f"{count:,}\n({100*count/len(clusters):.1f}%)",
            ha="center", va="bottom", fontsize=9,
        )

    ax2.set_xticks(range(n_clusters))
    ax2.set_xticklabels(labels_bar, rotation=15, ha="right", fontsize=9)
    ax2.set_title("Distribution des séquences par cluster", fontsize=11)
    ax2.set_ylabel("Nombre de séquences", fontsize=10)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.set_ylim(0, max(counts) * 1.18)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[Viz] Saved → {save_path}")
    plt.close()


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 9 — PIPELINE PRINCIPAL
# ═════════════════════════════════════════════════════════════════════════════

def run(
    csv_path:       str,
    n_clusters:     int  = N_CLUSTERS,
    use_vis_weight: bool = True,
    seq_len:        int  = SEQ_LEN,
    epochs:         int  = EPOCHS,
    batch_size:     int  = BATCH_SIZE,
) -> Dict:
    """
    Exécute le pipeline complet :
      1. Prétraitement
      2. Entraînement du BiLSTM autoencoder
      3. Extraction des vecteurs latents
      4. Méthode du coude (validation k)
      5. Clustering K-Means
      6. Visualisation PCA

    Returns dict avec tous les artefacts produits.
    """
    print("\n" + "=" * 65)
    print("  Pixie BiLSTM Autoencoder — Pipeline Production")
    print("=" * 65)

    # 1. Chargement
    print(f"\n[1/6] Loading {csv_path} …")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  {len(df):,} rows × {df.shape[1]} cols")

    # 2. Prétraitement
    print("\n[2/6] Preprocessing …")
    configure_device()
    X, vis, feature_names, scaler = preprocess(
        df, seq_len=seq_len, use_vis_weight=use_vis_weight
    )

    # 3. Entraînement
    print("\n[3/6] Training …")
    autoencoder, encoder, history = train_autoencoder(
        X, vis,
        use_vis_weight = use_vis_weight,
        epochs         = epochs,
        batch_size     = batch_size,
    )

    # 4. Extraction des vecteurs latents
    print("\n[4/6] Extracting latent vectors …")
    latent_vectors = encoder.predict(X, batch_size=batch_size, verbose=0)
    print(f"  Latent space: {latent_vectors.shape}")

    # 5. Méthode du coude
    print("\n[5/6] Elbow method …")
    k_optimal = elbow_method(latent_vectors, save_path="elbow_method.png")

    # Clustering avec le k demandé (et info sur le k optimal)
    if k_optimal != n_clusters:
        print(f"  [Note] Elbow suggests k={k_optimal}, "
              f"but using requested k={n_clusters}")

    clusters, kmeans, sil = cluster_behaviors(latent_vectors, n_clusters)
    sil_score = silhouette_score(latent_vectors, clusters)

    # 6. Visualisation
    print("\n[6/6] Visualization …")
    visualize_clusters(latent_vectors, clusters, kmeans, sil_score, n_clusters)

    # Courbe d'apprentissage
    _plot_training_history(history, save_path="training_history.png")

    # ── Sauvegarde des modèles Keras ─────────────────────────────────────────
    # Format .keras (recommandé depuis TF 2.12) : sauvegarde l'architecture,
    # les poids ET la configuration de l'optimiseur en un seul fichier.
    # Rechargement : tf.keras.models.load_model('pixie_autoencoder.keras')
    print("\n[Save] Saving Keras models …")
    autoencoder.save("pixie_autoencoder.keras")
    encoder.save("pixie_encoder.keras")
    print("  ✓ pixie_autoencoder.keras")
    print("  ✓ pixie_encoder.keras")

    # ── Sauvegarde des artefacts d'inférence (joblib) ─────────────────────────
    # joblib est préféré à pickle pour les objets numpy/sklearn :
    # il utilise une sérialisation optimisée pour les tableaux numériques
    # et est plus rapide sur les gros objets (KMeans centers, scalers).
    #
    # En production, ces 3 fichiers + les 2 modèles Keras constituent
    # l'ensemble complet nécessaire pour inférer sur de nouvelles séquences
    # sans recharger ni re-entraîner quoi que ce soit.
    print("\n[Save] Saving inference artifacts …")

    # scaler : StandardScaler fitté sur les données d'entraînement.
    # CRITIQUE : doit être appliqué sur toute nouvelle donnée AVANT inference.
    # Rechargement : scaler = joblib.load('pixie_scaler.pkl')
    joblib.dump(scaler, "pixie_scaler.pkl")
    print("  ✓ pixie_scaler.pkl")

    # feature_names : liste ordonnée des features dans l'ordre exact
    # attendu par le modèle (après OHE + scaling).
    # CRITIQUE : garantit que la colonne i en production correspond bien
    # à la colonne i vue pendant l'entraînement.
    # Rechargement : feature_names = joblib.load('pixie_feature_names.pkl')
    joblib.dump(feature_names, "pixie_feature_names.pkl")
    print("  ✓ pixie_feature_names.pkl")

    # kmeans : modèle K-Means avec les centroids appris dans l'espace latent.
    # Rechargement : kmeans = joblib.load('pixie_kmeans_model.pkl')
    # Usage : cluster_id = kmeans.predict(encoder.predict(X_new))[0]
    joblib.dump(kmeans, "pixie_kmeans_model.pkl")
    print("  ✓ pixie_kmeans_model.pkl")

    # Résumé
    print("\n" + "=" * 65)
    print("  RÉSULTATS FINAUX")
    print("=" * 65)
    print(f"  Séquences analysées : {len(X):,}")
    print(f"  Dimension latente   : {latent_vectors.shape[1]}")
    print(f"  Score de silhouette : {sil:.4f}  "
          f"({'bon' if sil > 0.3 else 'moyen' if sil > 0.1 else 'faible'})")
    print(f"  k optimal (coude)   : {k_optimal}")
    print(f"  k utilisé           : {n_clusters}")
    print(f"  Loss type           : {'visibility-weighted MSE' if use_vis_weight else 'MSE'}")
    print()
    for i in range(n_clusters):
        n = int((clusters == i).sum())
        print(f"  [{i}] {CLUSTER_LABELS.get(i, f'Cluster {i}'):<30} "
              f"{n:>6} seq  ({100*n/len(clusters):.1f}%)")
    print()
    print("  Saved artifacts :")
    for f in [
        "pixie_autoencoder.keras", "pixie_encoder.keras",
        "pixie_scaler.pkl", "pixie_feature_names.pkl", "pixie_kmeans_model.pkl",
        "elbow_method.png", "pixie_clusters_pca.png", "training_history.png",
    ]:
        status = "✓" if os.path.isfile(f) else "✗"
        print(f"    {status} {f}")

    return {
        "autoencoder":     autoencoder,
        "encoder":         encoder,
        "latent_vectors":  latent_vectors,
        "clusters":        clusters,
        "kmeans":          kmeans,
        "silhouette":      sil,
        "k_optimal":       k_optimal,
        "feature_names":   feature_names,
        "scaler":          scaler,
        "history":         history,
    }


def _plot_training_history(history, save_path="training_history.png"):
    """Courbe de perte (train + val)."""
    hist = history.history if hasattr(history, "history") else history

    if isinstance(hist, dict):
        train_l = hist.get("loss", [])
        val_l   = hist.get("val_loss", [])
    else:
        return

    if not train_l:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(train_l, label="Train loss", linewidth=2)
    if val_l:
        ax.plot(val_l, label="Val loss", linewidth=2, linestyle="--")
    ax.set_title("BiLSTM Autoencoder — Courbe d'apprentissage", fontsize=13)
    ax.set_xlabel("Époque", fontsize=11)
    ax.set_ylabel("Loss (MSE pondéré)", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[History] Saved → {save_path}")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 10 — CLI
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Pixie BiLSTM Autoencoder — Version Production",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard (depuis dataset_pixie_final.csv)
  python pixie_autoencoder.py

  # Depuis le CSV source brut
  python pixie_autoencoder.py --csv all_raw_clean_labels.csv

  # Désactiver le visibility gate
  python pixie_autoencoder.py --no_vis_weight

  # 5 clusters
  python pixie_autoencoder.py --n_clusters 5

  # Entraînement rapide (test)
  python pixie_autoencoder.py --epochs 5 --batch_size 128
        """
    )
    p.add_argument("--csv",           default="dataset_pixie_final.csv",
                   help="Chemin vers le CSV (dataset_pixie_final.csv ou brut)")
    p.add_argument("--n_clusters",    type=int,   default=N_CLUSTERS)
    p.add_argument("--no_vis_weight", action="store_true",
                   help="Désactiver le visibility gate sur la loss")
    p.add_argument("--seq_len",       type=int,   default=SEQ_LEN)
    p.add_argument("--epochs",        type=int,   default=EPOCHS)
    p.add_argument("--batch_size",    type=int,   default=BATCH_SIZE)

    args = p.parse_args()

    # Si le fichier final n'existe pas, essayer le brut
    if not os.path.isfile(args.csv):
        fallback = "all_raw_clean_labels.csv"
        if os.path.isfile(fallback):
            print(f"[INFO] '{args.csv}' not found → using '{fallback}'")
            print("[INFO] Tip: run 'python preprocessor.py --single "
                  f"{fallback}' first to generate dataset_pixie_final.csv")
            args.csv = fallback
        else:
            print(f"[ERROR] File not found: {args.csv}")
            sys.exit(1)

    run(
        csv_path       = args.csv,
        n_clusters     = args.n_clusters,
        use_vis_weight = not args.no_vis_weight,
        seq_len        = args.seq_len,
        epochs         = args.epochs,
        batch_size     = args.batch_size,
    )
