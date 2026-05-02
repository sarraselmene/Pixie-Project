"""
run_inference.py
================
Script 2/2 — Inférence Offline par lots pour PIXIE.

Rôle : transformer final_features.npy → rapport d'engagement JSON + CSV.

Pipeline :
  final_features.npy  →  sliding window (50, 1)  →  Encoder BiLSTM
                      →  code latent (32D)  →  KMeans  →  cluster  →  label

Dimensions du pipeline :
  Input encoder  : (batch, 50, 48)
  Output encoder : (batch, 32)    ← espace latent
  KMeans input   : (batch, 32)    → 4 clusters

Mapping clusters :
  0 → Attentif
  1 → Distrait (Regard ailleurs)
  2 → Fatigue (Tête basse)
  3 → Actif (Main levée / Parole)

Usage :
    python inference/run_inference.py --data processed/final_features.npy
    python inference/run_inference.py --data processed/final_features.npy \\
                            --encoder artifacts/pixie_encoder.keras \\
                            --kmeans  artifacts/pixie_kmeans_model.pkl \\
                            --fps 27.0 --output results/
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import argparse
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
print("--- DEBUG : Le script démarre ---")
warnings.filterwarnings("ignore")

# ── TensorFlow / Keras ────────────────────────────────────────────────────────
try:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    # Support MPS (Apple Silicon Metal) via TensorFlow-Metal plugin
    # Sur macOS : pip install tensorflow-metal
    _TF_AVAILABLE = True

    # Désactiver les logs GPU verbeux
    tf.get_logger().setLevel("ERROR")

    # Détection MPS / GPU
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        log_device = f"GPU ({gpus[0].name})"
    else:
        log_device = "CPU"

except ImportError:
    _TF_AVAILABLE = False
    log_device    = "CPU (TF absent — simulation)"

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger("run_inference")


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

WINDOW_SIZE  = 50      # frames par séquence — DOIT correspondre au training
STRIDE       = 1       # pas de glissement (1 = prédiction à chaque frame)
DEFAULT_FPS  = 27.12   # fps de la vidéo source (pour les timestamps)

# Chemins par défaut
# Chemins par défaut
DEFAULT_ENCODER = "pixie_encoder.keras"
DEFAULT_KMEANS  = "pixie_kmeans_model.pkl"
DEFAULT_OUTPUT  = "results/"

# ── Mapping cluster → label sémantique ───────────────────────────────────────
# Basé sur l'analyse des centroïdes KMeans dans l'espace latent.
# Cluster 0 : forte gaze_stability, pose Up/Up-Left → Attentif
# Cluster 1 : gaze_h Missing/Right, delta_yaw élevé → Distrait
# Cluster 2 : pose Down, visibility_score bas → Fatigue
# Cluster 3 : hand_raised élevé, expressiveness élevé → Actif
# ── Mapping cluster → label sémantique ───────────────────────────────────────
# Mis à jour suite à l'audit comportemental (audit_clusters.py)
CLUSTER_LABELS = {
    0: "Distracted / Daydreaming",
    1: "Engaged / Active",
    2: "Fatigued / Disengaged",
    3: "Social / Restless"
}

# Score d'engagement par cluster [0,1] pour le calcul du score global
# On ajuste les poids pour refléter la valeur de chaque état pour votre monitoring
ENGAGEMENT_WEIGHTS = {
    0: 0.20,   # Distracted : Faible engagement
    1: 1.00,   # Engaged : Engagement maximal
    2: 0.05,   # Fatigue : Engagement très faible
    3: 0.50    # Social/Restless : Engagement social mais instable
}

# Couleurs hexadécimales pour le rapport HTML (optionnel)
CLUSTER_COLORS_HEX = {
    0: "#00DC50",   # vert
    1: "#FF6400",   # orange
    2: "#C83232",   # rouge
    3: "#00C8FF",   # cyan
}


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Chargement des modèles
# ══════════════════════════════════════════════════════════════════════════════

class ModelLoader:
    """
    Charge et encapsule l'encodeur Keras et le KMeans.
    Fournit une interface unifiée pour l'inférence.
    """

    def __init__(self, encoder_path: str, kmeans_path: str):
        self.encoder = None
        self.kmeans  = None
        self._load_encoder(encoder_path)
        self._load_kmeans(kmeans_path)

    def _load_encoder(self, path: str) -> None:
        log.info(f"Chargement encodeur : {path}")

        if not os.path.isfile(path):
            raise FileNotFoundError(f"Encodeur introuvable : {path}")

        if not _TF_AVAILABLE:
            log.warning("TensorFlow non disponible — mode simulation activé")
            return

        try:
            self.encoder = tf.keras.models.load_model(path, compile=False)
            in_shape  = self.encoder.input_shape
            out_shape = self.encoder.output_shape
            log.info(f"  ✓  Encodeur chargé")
            log.info(f"     Input  : {in_shape}")
            log.info(f"     Output : {out_shape}")
            log.info(f"     Device : {log_device}")

            # Vérification des dimensions
            assert in_shape[1] == WINDOW_SIZE, (
                f"WINDOW_SIZE du modèle ({in_shape[1]}) ≠ "
                f"WINDOW_SIZE du script ({WINDOW_SIZE})"
            )
        except Exception as e:
            log.error(f"Échec chargement encodeur : {e}")
            raise

    def _load_kmeans(self, path: str) -> None:
        log.info(f"Chargement KMeans : {path}")

        if not os.path.isfile(path):
            raise FileNotFoundError(f"KMeans introuvable : {path}")

        self.kmeans = joblib.load(path)
        log.info(f"  ✓  KMeans chargé : {self.kmeans.n_clusters} clusters  "
                 f"dim={self.kmeans.cluster_centers_.shape[1]}")

    def encode_batch(self, windows: np.ndarray) -> np.ndarray:
        """
        Encode un batch de fenêtres.

        Args:
            windows : shape (batch, WINDOW_SIZE, n_features)

        Returns:
            codes   : shape (batch, latent_dim)  ← ici (batch, 32)
        """
        if self.encoder is None:
            # Mode simulation : PCA naïf comme proxy
            flat = windows.reshape(windows.shape[0], -1)
            n    = self.kmeans.cluster_centers_.shape[1]
            return flat[:, :n].astype(np.float32)

        return self.encoder.predict(windows, verbose=0).astype(np.float32)

    def predict_clusters(self, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Assigne chaque code latent au cluster le plus proche.
        Retourne aussi les probabilités softmax pour les 4 clusters.

        Args:
            codes : shape (batch, 32)

        Returns:
            cluster_ids  : shape (batch,)  int
            confidences  : shape (batch,)  float [0,1]
            probabilities: shape (batch, 4) float — softmax over inverse distances
        """
        cluster_ids = self.kmeans.predict(codes).astype(int)

        # Confidence = 1 - (distance_au_centre / distance_max)
        centers    = self.kmeans.cluster_centers_  # (4, 32)
        dists      = np.linalg.norm(
            codes[:, np.newaxis, :] - centers[np.newaxis, :, :],
            axis=2
        )   # shape (batch, 4)

        d_assigned = dists[np.arange(len(codes)), cluster_ids]
        d_max      = dists.max(axis=1)
        confidences = np.clip(1.0 - d_assigned / np.maximum(d_max, 1e-8), 0, 1)

        # Softmax over inverse distances: closer cluster = higher probability
        # Use negative distances as logits (closer = larger value)
        neg_dists = -dists
        # Temperature scaling for sharper/softer distributions
        temperature = 1.0
        scaled = neg_dists / temperature
        # Numerically stable softmax
        shifted = scaled - scaled.max(axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        probabilities = exp_vals / exp_vals.sum(axis=1, keepdims=True)  # (batch, 4)

        return cluster_ids, confidences, probabilities


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Sliding Window Generator
# ══════════════════════════════════════════════════════════════════════════════

def sliding_windows(X: np.ndarray,
                    window_size: int = WINDOW_SIZE,
                    stride:      int = STRIDE
                    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Génère les fenêtres glissantes depuis le tableau de features.

    Args:
        X           : shape (N_frames, n_features)
        window_size : nombre de frames par fenêtre
        stride      : pas de glissement

    Returns:
        windows     : shape (N_windows, window_size, n_features)
        frame_ids   : shape (N_windows,)  — index de la frame CENTRE de chaque fenêtre
    """
    N, n_feat = X.shape
    n_windows = max(0, (N - window_size) // stride + 1)

    log.info(f"Génération des fenêtres glissantes...")
    log.info(f"  Frames totales : {N}")
    log.info(f"  Window size    : {window_size}")
    log.info(f"  Stride         : {stride}")
    log.info(f"  Fenêtres       : {n_windows}")

    if n_windows == 0:
        raise ValueError(
            f"Pas assez de frames ({N}) pour une fenêtre de {window_size}. "
            f"Il faut au moins {window_size} frames."
        )

    windows  = np.empty((n_windows, window_size, n_feat), dtype=np.float32)
    frame_ids = np.empty(n_windows, dtype=np.int32)

    for i in range(n_windows):
        start = i * stride
        end   = start + window_size
        windows[i]   = X[start:end]
        frame_ids[i] = start + window_size // 2  # frame centrale

    log.info(f"  Tensor shape   : {windows.shape}")
    log.info(f"  Mémoire        : {windows.nbytes / 1024 / 1024:.1f} MB")

    return windows, frame_ids


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Inférence par lots (batch processing)
# ══════════════════════════════════════════════════════════════════════════════

def run_inference_batched(
    windows:    np.ndarray,
    frame_ids:  np.ndarray,
    models:     ModelLoader,
    fps:        float,
    batch_size: int = 256,
) -> list[dict]:
    """
    Inférence par lots sur toutes les fenêtres.

    Traite les fenêtres par batch_size pour économiser la mémoire GPU.

    Returns:
        Liste de dicts, un par fenêtre :
          timestamp   : float (secondes)
          frame_id    : int
          cluster_id  : int
          label       : str
          confidence  : float
    """
    n_windows  = len(windows)
    n_batches  = (n_windows + batch_size - 1) // batch_size
    results    = []
    t_start    = time.perf_counter()

    log.info(f"Inférence — {n_windows} fenêtres en {n_batches} batches "
             f"(batch_size={batch_size})...")

    for b in range(n_batches):
        i_start = b * batch_size
        i_end   = min(i_start + batch_size, n_windows)

        batch_windows = windows[i_start:i_end]    # (B, 50, 48)
        batch_fids    = frame_ids[i_start:i_end]  # (B,)

        # ── Encodage BiLSTM ───────────────────────────────────────────
        codes = models.encode_batch(batch_windows)     # (B, 32)

        # ── Clustering ────────────────────────────────────────────────
        cluster_ids, confidences, probabilities = models.predict_clusters(codes)

        # ── Assemblage des résultats ───────────────────────────────────
        weights_arr = np.array([ENGAGEMENT_WEIGHTS.get(i, 0.5) for i in range(4)])

        for j in range(len(batch_windows)):
            fid        = int(batch_fids[j])
            cid        = int(cluster_ids[j])
            conf       = round(float(confidences[j]), 4)
            label      = CLUSTER_LABELS.get(cid, f"Cluster {cid}")
            timestamp  = round(fid / fps, 3)
            probs      = probabilities[j]  # (4,)

            # Softmax-weighted engagement score
            eng_score  = round(float(np.dot(probs, weights_arr)), 4)

            results.append({
                "frame_id":          fid,
                "timestamp":         timestamp,
                "cluster_id":        cid,
                "label":             label,
                "confidence":        conf,
                "prob_distracted":   round(float(probs[0]), 4),
                "prob_engaged":      round(float(probs[1]), 4),
                "prob_fatigued":     round(float(probs[2]), 4),
                "prob_social":       round(float(probs[3]), 4),
                "engagement_score":  eng_score,
            })

        # ── Progression ───────────────────────────────────────────────
        if (b + 1) % max(1, n_batches // 10) == 0 or b == n_batches - 1:
            elapsed = time.perf_counter() - t_start
            pct     = (b + 1) / n_batches * 100
            fps_proc = (i_end) / max(elapsed, 0.01)
            log.info(f"  Batch {b+1:>4}/{n_batches}  "
                     f"({pct:.0f}%)  "
                     f"{fps_proc:.0f} fenêtres/s  "
                     f"Elapsed: {elapsed:.1f}s")

    total_time = time.perf_counter() - t_start
    log.info(f"  ✓  {n_windows} prédictions en {total_time:.2f}s "
             f"({n_windows/total_time:.0f} fenêtres/s)")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Statistiques de session
# ══════════════════════════════════════════════════════════════════════════════

def compute_session_stats(results: list[dict], fps: float, total_frames: int) -> dict:
    """
    Calcule les statistiques d'engagement de la session complète.
    """
    n = len(results)
    if n == 0:
        return {}

    cluster_counts  = {k: 0 for k in CLUSTER_LABELS}
    conf_sum        = 0.0
    engagement_sum  = 0.0

    for r in results:
        cluster_counts[r["cluster_id"]] = cluster_counts.get(r["cluster_id"], 0) + 1
        conf_sum       += r["confidence"]
        engagement_sum += r["engagement_score"]

    session_duration = round(total_frames / fps, 1)

    # Pourcentages de temps
    time_pct = {}
    time_sec = {}
    for cid, label in CLUSTER_LABELS.items():
        count       = cluster_counts.get(cid, 0)
        pct         = round(count / n * 100, 1)
        sec         = round(count / n * session_duration, 1)
        time_pct[label] = pct
        time_sec[label] = sec

    # Transitions entre états (mesure de l'instabilité attentionnelle)
    transitions = sum(
        1 for i in range(1, n)
        if results[i]["cluster_id"] != results[i-1]["cluster_id"]
    )
    transition_rate = round(transitions / max(n - 1, 1) * 100, 2)

    # Score d'engagement global (moyenne pondérée)
    global_engagement = round(engagement_sum / n, 3)

    # Détection des segments d'inattention prolongée (> 3s)
    inattention_segments = []
    i = 0
    while i < n:
        if results[i]["cluster_id"] in (0, 2):  # Distrait ou Fatigue
            j = i
            while j < n and results[j]["cluster_id"] in (0, 2):
                j += 1
            duration = round((results[j-1]["timestamp"] - results[i]["timestamp"]) + 1/fps, 2)
            if duration >= 3.0:
                inattention_segments.append({
                    "start":    results[i]["timestamp"],
                    "end":      results[j-1]["timestamp"],
                    "duration": duration,
                    "type":     CLUSTER_LABELS[results[i]["cluster_id"]],
                })
            i = j
        else:
            i += 1

    return {
        "n_predictions":         n,
        "session_duration_sec":  session_duration,
        "global_engagement":     global_engagement,
        "mean_confidence":       round(conf_sum / n, 3),
        "n_transitions":         transitions,
        "transition_rate_pct":   transition_rate,
        "time_pct":              time_pct,
        "time_sec":              time_sec,
        "inattention_segments":  inattention_segments,
        "n_inattention_segments":len(inattention_segments),
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Export des résultats
# ══════════════════════════════════════════════════════════════════════════════

def export_results(
    results:       list[dict],
    session_stats: dict,
    output_dir:    str,
    fps:           float,
) -> tuple[str, str]:
    """
    Exporte les résultats en deux formats :
      - predictions.csv  : une ligne par fenêtre
      - session_report.json : statistiques complètes de session

    Returns:
        (csv_path, json_path)
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── CSV des prédictions ───────────────────────────────────────────────
    csv_path = os.path.join(output_dir, "predictions.csv")
    df_pred  = pd.DataFrame(results)
    df_pred.to_csv(csv_path, index=False)
    log.info(f"  CSV  : {csv_path}  ({len(df_pred)} lignes)")

    # ── JSON du rapport de session ────────────────────────────────────────
    json_path = os.path.join(output_dir, "session_report.json")

    # Construire le rapport complet
    report = {
        "pixie_version": "1.0",
        "model":         "BiLSTM Auto-Encoder + KMeans",
        "window_size":   WINDOW_SIZE,
        "stride":        STRIDE,
        "fps":           fps,
        "cluster_mapping": CLUSTER_LABELS,
        "session_stats": session_stats,
        "summary": _build_summary(session_stats),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log.info(f"  JSON : {json_path}")

    return csv_path, json_path


def _build_summary(stats: dict) -> dict:
    """Construit un résumé textuel lisible pour le rapport."""
    if not stats:
        return {}

    eng   = stats.get("global_engagement", 0)
    dur   = stats.get("session_duration_sec", 0)
    pct   = stats.get("time_pct", {})
    segs  = stats.get("n_inattention_segments", 0)
    trans = stats.get("n_transitions", 0)

    # Niveau d'engagement
    if eng >= 0.75:
        eng_level = "Élevé"
    elif eng >= 0.50:
        eng_level = "Modéré"
    elif eng >= 0.30:
        eng_level = "Faible"
    else:
        eng_level = "Très faible"

    return {
        "engagement_level": eng_level,
        "engagement_score": eng,
        "session_duration": f"{dur:.0f}s",
        "attentif_pct":     pct.get("Attentif", 0),
        "distrait_pct":     pct.get("Distrait (Regard ailleurs)", 0),
        "fatigue_pct":      pct.get("Fatigue (Tête basse)", 0),
        "actif_pct":        pct.get("Actif (Main levée / Parole)", 0),
        "inattention_episodes": segs,
        "state_transitions": trans,
        "interpretation": (
            f"Sur {dur:.0f}s de session, l'engagement est {eng_level.lower()} "
            f"({eng*100:.0f}%). "
            f"L'élève est attentif {pct.get('Attentif',0):.0f}% du temps "
            f"et présente {segs} épisode(s) d'inattention prolongée."
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Affichage du rapport console
# ══════════════════════════════════════════════════════════════════════════════

def print_report(session_stats: dict, json_path: str, csv_path: str) -> None:
    """Affiche le rapport de session dans le terminal."""
    stats = session_stats
    if not stats:
        return

    print()
    print("  ╔══════════════════════════════════════════════════╗")
    print("  ║           PIXIE — RAPPORT DE SESSION             ║")
    print("  ╠══════════════════════════════════════════════════╣")
    print(f"  ║  Durée session   : {stats['session_duration_sec']:.0f}s")
    print(f"  ║  Prédictions     : {stats['n_predictions']}")
    print(f"  ║  Engagement      : {stats['global_engagement']*100:.0f}%")
    print(f"  ║  Confiance moy.  : {stats['mean_confidence']*100:.0f}%")
    print(f"  ║  Transitions     : {stats['n_transitions']} "
          f"({stats['transition_rate_pct']:.1f}%/frame)")
    print("  ╠══════════════════════════════════════════════════╣")
    print("  ║  Répartition des états :")
    for label, pct in stats["time_pct"].items():
        sec  = stats["time_sec"].get(label, 0)
        bar  = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        cid  = next((k for k,v in CLUSTER_LABELS.items() if v==label), 0)
        print(f"  ║    {label[:26]:<26}{pct:>5.1f}%  {sec:.0f}s")
    print("  ╠══════════════════════════════════════════════════╣")

    segs = stats.get("inattention_segments", [])
    if segs:
        print(f"  ║  Episodes d'inattention ({len(segs)}) :")
        for s in segs[:5]:
            print(f"  ║    t={s['start']:.1f}s → {s['end']:.1f}s  "
                  f"({s['duration']:.1f}s)  {s['type']}")
        if len(segs) > 5:
            print(f"  ║    ... et {len(segs)-5} autre(s)")
    else:
        print("  ║  Aucun épisode d'inattention prolongée")

    print("  ╠══════════════════════════════════════════════════╣")
    print(f"  ║  Fichiers exportés :")
    print(f"  ║    {csv_path}")
    print(f"  ║    {json_path}")
    print("  ╚══════════════════════════════════════════════════╝")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def run(
    data_path:    str,
    encoder_path: str = DEFAULT_ENCODER,
    kmeans_path:  str = DEFAULT_KMEANS,
    output_dir:   str = DEFAULT_OUTPUT,
    fps:          float = DEFAULT_FPS,
    batch_size:   int   = 256,
    metadata_path: str  = "",
) -> dict:
    """
    Pipeline complet d'inférence offline.
    Identity-aware: if metadata_path is provided (CSV with frame_id, track_id),
    inference runs per-student to avoid cross-contamination in sliding windows.

    Args:
        data_path     : chemin vers final_features.npy (sortie de prepare_data.py)
        encoder_path  : chemin vers pixie_encoder.keras
        kmeans_path   : chemin vers pixie_kmeans_model.pkl
        output_dir    : répertoire de sortie des résultats
        fps           : fps de la vidéo source
        batch_size    : taille des lots pour l'encodeur
        metadata_path : (optional) CSV with frame_id, track_id columns

    Returns:
        dict avec "predictions", "session_stats", "csv_path", "json_path"
    """
    t_global = time.perf_counter()

    log.info("=" * 60)
    log.info("  PIXIE -- INFERENCE OFFLINE BATCH")
    log.info("=" * 60)
    log.info(f"  Device   : {log_device}")
    log.info(f"  Window   : {WINDOW_SIZE} frames  |  Stride : {STRIDE}")
    log.info(f"  FPS      : {fps}")

    # ── 1. Load prepared data ─────────────────────────────────────────────
    log.info(f"Loading data: {data_path}")

    if not os.path.isfile(data_path):
        raise FileNotFoundError(
            f"Data not found: {data_path}\n"
            f"Run first: python prepare_data.py --input your_csv.csv"
        )

    data = np.load(data_path)
    df = pd.DataFrame(data)
    X = df.select_dtypes(include=[np.number]).values.astype(np.float32)
    log.info(f"  Shape    : {X.shape}  (frames x features)")
    log.info(f"  Duration : {len(X)/fps:.1f}s  @ {fps} fps")

    # ── 2. Load metadata (identity mapping) ───────────────────────────────
    meta_df = None
    if metadata_path and os.path.isfile(metadata_path):
        meta_df = pd.read_csv(metadata_path)
        if "track_id" in meta_df.columns:
            unique_tracks = sorted(meta_df["track_id"].unique())
            log.info(f"  Identity-aware mode: {len(unique_tracks)} students detected")
            log.info(f"  Track IDs: {unique_tracks}")
        else:
            log.info("  Metadata found but no track_id column -- falling back to single-blob mode")
            meta_df = None
    else:
        log.info("  No metadata -- single-blob mode (all frames treated as one student)")

    # ── 3. Load models ────────────────────────────────────────────────────
    models = ModelLoader(encoder_path, kmeans_path)

    # ── 4. Run inference (per-track or single-blob) ───────────────────────
    all_results = []

    if meta_df is not None and "track_id" in meta_df.columns:
        # ── IDENTITY-AWARE: run sliding windows per student ───────────
        unique_tracks = sorted(meta_df["track_id"].unique())

        for track_id in unique_tracks:
            track_mask = (meta_df["track_id"] == track_id).values
            X_track = X[track_mask]

            if len(X_track) < WINDOW_SIZE:
                log.info(f"  Track {track_id}: only {len(X_track)} frames "
                         f"(need {WINDOW_SIZE}) -- skipping")
                continue

            log.info(f"  Track {track_id}: {len(X_track)} frames -- generating windows...")

            # Get original frame_ids and persistent_ids for this track
            track_meta = meta_df[track_mask]
            track_frame_ids_orig = track_meta["frame_id"].values
            
            # Map track_id to persistent_id (take first one, should be same for whole track)
            persistent_id = "unknown"
            if "persistent_id" in track_meta.columns:
                persistent_id = track_meta["persistent_id"].iloc[0]

            windows, win_local_ids = sliding_windows(X_track, WINDOW_SIZE, STRIDE)
            track_results = run_inference_batched(windows, win_local_ids, models, fps, batch_size)

            # Map local window center indices back to original frame_ids
            # and tag every result with the track_id and persistent_id
            for r in track_results:
                local_idx = r["frame_id"]
                if local_idx < len(track_frame_ids_orig):
                    r["frame_id"] = int(track_frame_ids_orig[local_idx])
                    r["timestamp"] = round(r["frame_id"] / fps, 3)
                r["track_id"] = int(track_id)
                r["persistent_id"] = persistent_id

            all_results.extend(track_results)
            log.info(f"  Track {track_id} ({persistent_id}): {len(track_results)} predictions")

        # Sort by frame_id then track_id for clean output
        all_results.sort(key=lambda r: (r["frame_id"], r.get("track_id", 0)))

    else:
        # ── LEGACY: single-blob mode (no identity) ───────────────────
        windows, frame_ids = sliding_windows(X, WINDOW_SIZE, STRIDE)
        all_results = run_inference_batched(windows, frame_ids, models, fps, batch_size)
        # Add a default track_id and persistent_id for consistency
        for r in all_results:
            r["track_id"] = 0
            r["persistent_id"] = "unknown"

    # ── 5. Session statistics ─────────────────────────────────────────────
    log.info("Computing session statistics...")
    session_stats = compute_session_stats(all_results, fps, len(X))

    # Add per-student stats if identity-aware
    if meta_df is not None and "track_id" in meta_df.columns:
        student_stats = {}
        tracks_in_results = set(r.get("track_id", 0) for r in all_results)
        for tid in sorted(tracks_in_results):
            track_results = [r for r in all_results if r.get("track_id") == tid]
            if track_results:
                track_frames = sum(1 for m in meta_df["track_id"] if m == tid)
                student_stats[str(tid)] = compute_session_stats(track_results, fps, track_frames)
        session_stats["per_student"] = student_stats
        session_stats["n_students"] = len(student_stats)

    # ── 6. Export ─────────────────────────────────────────────────────────
    log.info(f"Exporting results -> {output_dir}")
    csv_path, json_path = export_results(all_results, session_stats, output_dir, fps)

    # ── 7. Console report ─────────────────────────────────────────────────
    print_report(session_stats, json_path, csv_path)

    elapsed = time.perf_counter() - t_global
    log.info(f"Pipeline complete in {elapsed:.2f}s")

    return {
        "predictions":   all_results,
        "session_stats": session_stats,
        "csv_path":      csv_path,
        "json_path":     json_path,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PIXIE run_inference — inférence offline BiLSTM + KMeans",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data",    "-d", required=True,
                   help="Fichier .npy préparé par prepare_data.py")
    p.add_argument("--encoder",       default=DEFAULT_ENCODER,
                   help="Chemin vers pixie_encoder.keras")
    p.add_argument("--kmeans",        default=DEFAULT_KMEANS,
                   help="Chemin vers pixie_kmeans_model.pkl")
    p.add_argument("--output",  "-o", default=DEFAULT_OUTPUT,
                   help="Répertoire de sortie des résultats")
    p.add_argument("--fps",           type=float, default=DEFAULT_FPS,
                   help="FPS de la vidéo source")
    p.add_argument("--batch-size",    type=int, default=256,
                   help="Taille des lots pour l'encodeur")
    p.add_argument("--metadata", "-m", default="",
                   help="CSV with frame_id, track_id (enables per-student inference)")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Log DEBUG")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        run(
            data_path     = args.data,
            encoder_path  = args.encoder,
            kmeans_path   = args.kmeans,
            output_dir    = args.output,
            fps           = args.fps,
            batch_size    = args.batch_size,
            metadata_path = args.metadata,
        )
    except Exception as exc:
        log.error(f"Erreur fatale : {exc}")
        import traceback; traceback.print_exc()
        sys.exit(1)

