"""
╔══════════════════════════════════════════════════════════════════╗
║              PIXIE — Behavioural Analysis Pipeline               ║
║         Extraction Script v2.0  |  macOS / Apple Silicon        ║
╠══════════════════════════════════════════════════════════════════╣
║  Contexte : 1-2 élèves · caméra fixe · distance ≤ 3 m          ║
╠══════════════════════════════════════════════════════════════════╣
║  Modèles v2 (100 % Python, zéro binaire externe) :              ║
║    • YOLOv11-pose  → corps + tracking (inchangé)                ║
║    • YOLOv11-face  → détection visage (inchangé)                ║
║    • WHENet        → head pose  (remplace SixDRepNet)           ║
║    • py-feat       → Action Units  (remplace OpenFace)          ║
║    • L2CS-Net      → Gaze  (remplace OpenFace gaze)             ║
╠══════════════════════════════════════════════════════════════════╣
║  Installation :                                                  ║
║    pip install ultralytics py-feat l2cs                         ║
║    pip install onnxruntime   # ou onnxruntime-silicon sur M1/M2 ║
║    # WHENet : voir section 7 ci-dessous                         ║
╠══════════════════════════════════════════════════════════════════╣
║  Sorties :                                                       ║
║    raw_body_multi.csv                                            ║
║    raw_head_pose_multi.csv                                       ║
║    raw_action_units_multi.csv                                    ║
║    raw_gaze_multi.csv                                            ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ──────────────────────────────────────────────────────────────────
# 0. IMPORTS
# ──────────────────────────────────────────────────────────────────
import sys
import cv2
import csv
import logging
import argparse
import warnings
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

warnings.filterwarnings("ignore", category=UserWarning)

# ──────────────────────────────────────────────────────────────────
# 1. CONFIGURATION UTILISATEUR  ← seule section à éditer
# ──────────────────────────────────────────────────────────────────

# Poids YOLO (téléchargés automatiquement par Ultralytics au 1er lancement)
YOLO_POSE_WEIGHTS = "yolo11n-pose.pt"
YOLO_FACE_WEIGHTS = "yolov11m-face.pt"   # ou "yolov8n-face.pt"

# WHENet — chemin vers le fichier ONNX
WHENET_ONNX = "WHENet.onnx"

# L2CS-Net — chemin vers les poids (.pkl)
L2CS_WEIGHTS = "l2cs_weights.pkl"

# Tracker — BoT-SORT (le plus robuste pour 1-2 sujets, caméra fixe)
# Ultralytics embarque BoT-SORT nativement, aucune install supplémentaire
# Options : "botsort.yaml" | "bytetrack.yaml"
TRACKER_CONFIG = "botsort.yaml"

# Répertoire de sortie
OUTPUT_DIR = Path("pixie_output")

# ──────────────────────────────────────────────────────────────────
# 2. CONSTANTES
# ──────────────────────────────────────────────────────────────────
EXPAND_RATIO     = 0.40   # expansion crop visage pour WHENet / py-feat
MIN_FACE_SIZE    = 20     # px — ignorer les visages trop petits (vidéo basse résolution)
UPSCALE_FACTOR   = 3      # upscale frames avant détection (288px → 864px)
ID_BUFFER_FRAMES = 30     # fenêtre de stabilisation des track IDs

# BoT-SORT — paramètres de re-identification
# track_high_thresh : score de détection minimum pour créer un nouveau track
# track_low_thresh  : seuil bas (association de secours)
# new_track_thresh  : seuil pour initialiser un nouveau track
# track_buffer      : nombre de frames avant de supprimer un track perdu
# match_thresh      : seuil IoU pour l'association
BOTSORT_PARAMS = {
    "track_high_thresh": 0.35,   # plus bas = moins de tracks perdus sur petites vidéos
    "track_low_thresh":  0.05,
    "new_track_thresh":  0.40,
    "track_buffer":      60,     # 60 frames @ 27fps ≈ 2s de mémoire
    "match_thresh":      0.80,
    "with_reid":         False,  # ReID désactivé (1-2 sujets, inutile + lent)
}

# Indices keypoints COCO
KP_LEFT_SHOULDER  = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_WRIST     = 9
KP_RIGHT_WRIST    = 10

# AUs produites par py-feat (FAb-Net) — mêmes colonnes qu'OpenFace
AU_INTENSITY = [
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r",
    "AU09_r", "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r",
    "AU20_r", "AU23_r", "AU25_r", "AU26_r", "AU45_r",
]
AU_BINARY = [
    "AU01_c", "AU02_c", "AU04_c", "AU05_c", "AU06_c", "AU07_c",
    "AU09_c", "AU10_c", "AU12_c", "AU14_c", "AU15_c", "AU17_c",
    "AU20_c", "AU23_c", "AU25_c", "AU26_c", "AU28_c", "AU45_c",
]

# ──────────────────────────────────────────────────────────────────
# 3. LOGGING
# ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pixie")

# ──────────────────────────────────────────────────────────────────
# 4. DEVICE  (MPS → CUDA → CPU)
# ──────────────────────────────────────────────────────────────────
def get_device() -> torch.device:
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        log.info("🍎 Apple Silicon MPS détecté")
        return torch.device("mps")
    if torch.cuda.is_available():
        log.info("⚡ CUDA GPU détecté")
        return torch.device("cuda")
    log.info("💻 CPU uniquement")
    return torch.device("cpu")

DEVICE = get_device()

# ──────────────────────────────────────────────────────────────────
# 5. KALMAN FILTER 2D (stabilisation keypoints)
# ──────────────────────────────────────────────────────────────────
class KalmanFilter2D:
    """Filtre de Kalman à vitesse constante pour un point 2D."""

    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix   = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.kf.transitionMatrix    = np.array([[1,0,1,0],[0,1,0,1],
                                                 [0,0,1,0],[0,0,0,1]], np.float32)
        self.kf.processNoiseCov     = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
        self._init = False

    def update(self, x: float, y: float) -> tuple[float, float]:
        meas = np.array([[np.float32(x)], [np.float32(y)]])
        if not self._init:
            self.kf.statePre = np.array([[x], [y], [0], [0]], np.float32)
            self._init = True
        self.kf.correct(meas)
        pred = self.kf.predict()
        return float(pred[0]), float(pred[1])

# ──────────────────────────────────────────────────────────────────
# 6. TRACK-ID BUFFER (fenêtre 30 frames)
# ──────────────────────────────────────────────────────────────────
class TrackIDBuffer:
    def __init__(self, max_frames: int = ID_BUFFER_FRAMES):
        self._buf: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=max_frames)
        )

    def update(self, track_id: int, frame_id: int) -> int:
        self._buf[track_id].append(frame_id)
        return track_id

# ──────────────────────────────────────────────────────────────────
# 7. WHENet — HEAD POSE ESTIMATOR
#
#  WHENet couvre ±180° en yaw (parfait pour profils en classe) avec
#  une précision ±3° à courte distance. Il tourne via ONNX Runtime,
#  compatible MPS sur Apple Silicon via onnxruntime-silicon.
#
#  Téléchargement du modèle ONNX :
#    https://github.com/Ascend-Research/HeadPoseEstimation-WHENet/releases
#    → WHENet.onnx  (ou WHENet_V2.onnx, meilleur)
#
#  Installation :
#    pip install onnxruntime          # CPU / CUDA
#    pip install onnxruntime-silicon  # Apple M-series
# ──────────────────────────────────────────────────────────────────
class WHENetEstimator:
    """Head pose (pitch, yaw, roll) via WHENet ONNX."""

    # Normalisation ImageNet
    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, onnx_path: str):
        self._session = None
        self._path    = onnx_path
        self._failed  = False   # ← évite le spam de warnings

    def _lazy_load(self):
        if self._session is not None or self._failed:
            return
        try:
            import onnxruntime as ort
            # Providers : CoreML pour MPS sur macOS, puis CPU
            providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            opts = ort.SessionOptions()
            opts.log_severity_level = 3  # silence ONNX verbosity
            self._session = ort.InferenceSession(
                self._path, sess_options=opts, providers=providers
            )
            self._input_name = self._session.get_inputs()[0].name
            log.info("WHENet chargé ✓  (providers: %s)",
                     self._session.get_providers())
        except Exception as e:
            log.warning("WHENet indisponible (%s). Head-pose sera vide.", e)
            self._session = None
            self._failed  = True   # ← ne plus retenter

    def _preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        """BGR → (1,3,224,224) float32 normalisé."""
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (224, 224)).astype(np.float32) / 255.0
        rgb = (rgb - self._MEAN) / self._STD
        return rgb.transpose(2, 0, 1)[np.newaxis]   # (1,3,224,224)

    def predict(self, face_bgr: np.ndarray) -> Optional[tuple[float, float, float]]:
        """Retourne (pitch_deg, yaw_deg, roll_deg) ou None."""
        self._lazy_load()
        if self._session is None or face_bgr is None or face_bgr.size == 0:
            return None
        try:
            inp  = self._preprocess(face_bgr)
            outs = self._session.run(None, {self._input_name: inp})

            # WHENet peut retourner soit :
            #   - 3 sorties séparées (yaw, pitch, roll) chacune shape (1,) ou (1,1)
            #   - 1 seule sortie shape (1,3) selon la version du modèle
            def _extract(arr) -> float:
                """Aplatit n'importe quelle forme numpy en scalaire float."""
                return float(np.array(arr).flatten()[0])

            if len(outs) == 3:
                # Format standard : [yaw_arr, pitch_arr, roll_arr]
                yaw   = _extract(outs[0])
                pitch = _extract(outs[1])
                roll  = _extract(outs[2])
            elif len(outs) == 1:
                # Format alternatif : [[yaw, pitch, roll]]
                flat  = np.array(outs[0]).flatten()
                yaw, pitch, roll = float(flat[0]), float(flat[1]), float(flat[2])
            else:
                log.warning("WHENet : format de sortie inattendu (%d tenseurs)", len(outs))
                return None

            log.debug("WHENet raw → yaw=%.1f pitch=%.1f roll=%.1f", yaw, pitch, roll)
            return pitch, yaw, roll
        except Exception as e:
            log.warning("WHENet predict error: %s", e)
            return None

# ──────────────────────────────────────────────────────────────────
# 8. py-feat — ACTION UNITS ESTIMATOR
#
#  py-feat embarque FAb-Net, un modèle entraîné sur DISFA/AffectNet
#  qui produit les mêmes 17 AUs (intensité _r) que OpenFace.
#  Les colonnes binaires (_c) sont dérivées par seuillage (>0.5).
#
#  Installation : pip install py-feat
#  Docs        : https://py-feat.org
# ──────────────────────────────────────────────────────────────────
class PyFeatAUEstimator:
    """Extraction des Action Units via py-feat (FAb-Net)."""

    # Seuil de binarisation pour les colonnes _c
    _BINARY_THRESHOLD = 0.5

    # Mapping py-feat → noms AU standard
    # py-feat retourne : AU1, AU2, AU4, AU5, AU6, AU7, AU9, AU10,
    #                    AU12, AU14, AU15, AU17, AU20, AU23, AU25, AU26, AU45
    _AU_MAP = {
        "AU1": "AU01_r", "AU2": "AU02_r", "AU4": "AU04_r",
        "AU5": "AU05_r", "AU6": "AU06_r", "AU7": "AU07_r",
        "AU9": "AU09_r", "AU10":"AU10_r", "AU12":"AU12_r",
        "AU14":"AU14_r", "AU15":"AU15_r", "AU17":"AU17_r",
        "AU20":"AU20_r", "AU23":"AU23_r", "AU25":"AU25_r",
        "AU26":"AU26_r", "AU45":"AU45_r",
    }

    def __init__(self):
        self._detector = None
        self._failed   = False   # ← évite le spam de warnings

    def _lazy_load(self):
        if self._detector is not None or self._failed:
            return
        try:
            from feat import Detector
            # face_model="skip" → py-feat n'essaie PAS de re-détecter le visage
            # On lui fournit nous-mêmes la bbox YOLO → landmarks → AUs
            # Cela évite les zéros causés par la double détection
            self._detector = Detector(
                face_model="skip",
                landmark_model="mobilefacenet",
                au_model="svm",
                emotion_model="skip",
                facepose_model="skip",
                device=str(DEVICE) if DEVICE.type != "mps" else "cpu",
            )
            log.info("py-feat (face_model=skip, AU=svm) chargé ✓")
        except Exception as e:
            log.warning("py-feat indisponible (%s). AUs seront vides.", e)
            self._detector = None
            self._failed   = True

    def _extract_aus(self, aus_row) -> dict:
        """Mappe une ligne py-feat vers les colonnes CSV Pixie."""
        out: dict[str, float] = {}
        for feat_key, csv_key in self._AU_MAP.items():
            if feat_key in aus_row.index:
                val = float(aus_row[feat_key])
            else:
                # Fallback : cherche par suffixe numérique (AU1 vs AU01)
                num = feat_key[2:].lstrip("0") or "0"
                candidates = [c for c in aus_row.index
                              if c.upper().replace("AU", "").lstrip("0") == num]
                val = float(aus_row[candidates[0]]) if candidates else 0.0
            out[csv_key] = round(val, 4)
            out[csv_key.replace("_r", "_c")] = 1 if val >= self._BINARY_THRESHOLD else 0
        out["AU28_c"] = 0
        return out

    def predict_with_bbox(
        self,
        frame_bgr: np.ndarray,
        bbox_xyxy: tuple[int, int, int, int],
    ) -> Optional[dict[str, float]]:
        """
        Extraction AUs en deux temps :

        Étape 1 — Crop propre guidé par YOLO
            On découpe le visage depuis frame_bgr avec la bbox YOLO
            (élargie de 20%), on upscale à ≥ 224px.

        Étape 2 — py-feat en mode face_model='skip'
            On fournit le crop à py-feat avec une bbox couvrant
            tout le crop (0, 0, w, h) → py-feat bypass sa détection
            interne et applique directement MobileNet + SVM AUs.

        Args:
            frame_bgr  : frame upscalée BGR
            bbox_xyxy  : (x1,y1,x2,y2) de YOLO dans frame_bgr
        """
        self._lazy_load()
        if self._detector is None or frame_bgr is None:
            return None

        import tempfile, os
        x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
        fw, fh_b = x2 - x1, y2 - y1
        if fw < 32 or fh_b < 32:
            return None

        try:
            H_f, W_f = frame_bgr.shape[:2]

            # ── Étape 1 : crop élargi ──────────────────────────────
            margin_x = int(fw  * 0.20)
            margin_y = int(fh_b * 0.20)
            cx1 = max(0,   x1 - margin_x)
            cy1 = max(0,   y1 - margin_y)
            cx2 = min(W_f, x2 + margin_x)
            cy2 = min(H_f, y2 + margin_y)
            face_crop = frame_bgr[cy1:cy2, cx1:cx2].copy()

            ch, cw = face_crop.shape[:2]
            if cw < 8 or ch < 8:
                return None

            # Upscale à 224 px minimum (FAb-Net / mobilefacenet)
            if cw < 224 or ch < 224:
                sc = 224 / min(cw, ch)
                face_crop = cv2.resize(
                    face_crop,
                    (int(cw * sc), int(ch * sc)),
                    interpolation=cv2.INTER_CUBIC,
                )
                ch, cw = face_crop.shape[:2]

            # ── Étape 2 : sauvegarder + passer à py-feat ──────────
            # On écrit le crop dans un fichier temp
            # La bbox fournie couvre tout le crop → py-feat n'a pas à chercher
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                tmp_path = tf.name
            cv2.imwrite(tmp_path, face_crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # bbox au format py-feat : [[x1, y1, x2, y2, score]]
            # couvre le crop entier avec un score de confiance de 1.0
            full_bbox = [[0.0, 0.0, float(cw), float(ch), 1.0]]

            try:
                result = self._detector.detect_image(
                    tmp_path,
                    detected_faces=[full_bbox],   # injecte la bbox → skip détection
                )
            except TypeError:
                # Ancienne API py-feat : detected_faces non supporté
                result = self._detector.detect_image(tmp_path)
            finally:
                os.unlink(tmp_path)

            if result is None:
                log.debug("py-feat: detect_image retourné None")
                return None

            aus_df = getattr(result, "aus", None)
            if aus_df is None or len(aus_df) == 0:
                log.debug("py-feat: aucune AU dans le résultat")
                return None

            aus_row = aus_df.iloc[0]
            non_zero = {k: round(float(v), 3)
                        for k, v in aus_row.items() if abs(float(v)) > 0.01}
            log.debug("py-feat AUs non-nulles: %s", non_zero)

            return self._extract_aus(aus_row)

        except Exception as e:
            log.warning("py-feat predict_with_bbox error: %s", e)
            return None

    def predict(self, face_bgr: np.ndarray) -> Optional[dict[str, float]]:
        """Compatibilité : traite le crop comme si c'était le frame entier."""
        if face_bgr is None or face_bgr.size == 0:
            return None
        h, w = face_bgr.shape[:2]
        return self.predict_with_bbox(face_bgr, (0, 0, w, h))

# ──────────────────────────────────────────────────────────────────
# 9. L2CS-Net — GAZE ESTIMATOR
#
#  L2CS-Net est entraîné sur MPIIGaze + Gaze360.
#  Il produit yaw/pitch angulaires → on les mappe sur les colonnes
#  gaze_angle_x / gaze_angle_y du CSV original.
#  Les vecteurs 3D gaze_0/gaze_1 sont reconstruits depuis les angles.
#
#  Installation : pip install l2cs
#  Docs        : https://github.com/edavalosanaya/L2CS-Net
# ──────────────────────────────────────────────────────────────────
class L2CSGazeEstimator:
    """Estimation du regard (gaze) via L2CS-Net."""

    def __init__(self):
        self._pipeline = None
        self._failed   = False   # ← évite le spam de warnings

    def _lazy_load(self):
        if self._pipeline is not None or self._failed:
            return
        try:
            from l2cs import Pipeline
            import torch
            from pathlib import Path as _Path

            weights_path = _Path(L2CS_WEIGHTS)
            if not weights_path.exists():
                raise FileNotFoundError(
                    f"Poids L2CS introuvables : {weights_path.resolve()}\n"
                    "  → Télécharger avec :\n"
                    "    pip install gdown\n"
                    '    gdown "https://drive.google.com/uc?id=1Dby7_OEuPAGCLkCBJSOOYMkFE8mUErFl" -O l2cs_weights.pkl'
                )

            # L2CS supporte cpu / cuda ; MPS via CPU fallback
            device = torch.device("cpu")  # plus stable sur macOS M-series
            self._pipeline = Pipeline(
                weights=str(weights_path.resolve()),
                arch="ResNet50",
                device=device,
            )
            log.info("L2CS-Net chargé ✓")
        except Exception as e:
            log.warning("L2CS-Net indisponible (%s). Gaze sera vide.", e)
            self._pipeline = None
            self._failed   = True   # ← ne plus retenter

    @staticmethod
    def _angles_to_vector(pitch_rad: float, yaw_rad: float) -> tuple[float,float,float]:
        """
        Convertit (pitch, yaw) en vecteur unitaire 3D
        convention : x=droite, y=bas, z=profondeur (vers la caméra).
        """
        x =  np.cos(pitch_rad) * np.sin(yaw_rad)
        y = -np.sin(pitch_rad)
        z = -np.cos(pitch_rad) * np.cos(yaw_rad)
        return float(x), float(y), float(z)

    def predict(
        self, face_bgr: np.ndarray
    ) -> Optional[dict[str, float]]:
        """
        Retourne un dict avec toutes les colonnes gaze du CSV,
        ou None si échec.
        """
        self._lazy_load()
        if self._pipeline is None or face_bgr is None or face_bgr.size == 0:
            return None
        try:
            results = self._pipeline.step(face_bgr)
            if results is None or len(results.pitch) == 0:
                return None

            pitch_rad = float(results.pitch[0])
            yaw_rad   = float(results.yaw[0])

            # Vecteur gaze (les deux yeux supposés identiques à cette distance)
            gx, gy, gz = self._angles_to_vector(pitch_rad, yaw_rad)

            return {
                "gaze_0_x":    round(gx, 5),
                "gaze_0_y":    round(gy, 5),
                "gaze_0_z":    round(gz, 5),
                "gaze_1_x":    round(gx, 5),   # même vecteur pour les 2 yeux
                "gaze_1_y":    round(gy, 5),
                "gaze_1_z":    round(gz, 5),
                "gaze_angle_x": round(float(np.degrees(yaw_rad)),   4),
                "gaze_angle_y": round(float(np.degrees(pitch_rad)), 4),
            }
        except Exception as e:
            log.debug("L2CS predict error: %s", e)
            return None

# ──────────────────────────────────────────────────────────────────
# 10. SCHÉMAS CSV (colonnes exactes Pixie)
# ──────────────────────────────────────────────────────────────────
BODY_COLS = [
    "frame_id", "timestamp_sec", "track_id", "landmark_idx",
    "x", "y", "visibility",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "global_desk_y",
]
HEAD_POSE_COLS = [
    "frame_id", "timestamp_sec", "track_id", "pitch", "yaw", "roll",
]
AU_COLS = (
    ["frame_id", "track_id", "confidence", "success"]
    + AU_INTENSITY
    + AU_BINARY
)
GAZE_COLS = [
    "frame_id", "track_id", "confidence", "success",
    "gaze_0_x", "gaze_0_y", "gaze_0_z",
    "gaze_1_x", "gaze_1_y", "gaze_1_z",
    "gaze_angle_x", "gaze_angle_y",
]

def open_csv_writer(path: Path, fieldnames: list) -> tuple:
    fh = open(path, "w", newline="", encoding="utf-8")
    w  = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
    w.writeheader()
    return fh, w

# ──────────────────────────────────────────────────────────────────
# 11. HELPERS GÉOMÉTRIE
# ──────────────────────────────────────────────────────────────────
def shoulder_width(kps: np.ndarray) -> float:
    ls = kps[KP_LEFT_SHOULDER]
    rs = kps[KP_RIGHT_SHOULDER]
    d  = float(np.linalg.norm(ls[:2] - rs[:2]))
    return d if d > 1.0 else 1.0

def expand_bbox(
    x1: int, y1: int, x2: int, y2: int,
    ratio: float, W: int, H: int
) -> tuple[int, int, int, int]:
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w,  h  = (x2 - x1) * (1 + ratio), (y2 - y1) * (1 + ratio)
    return (
        max(0, int(cx - w / 2)),
        max(0, int(cy - h / 2)),
        min(W, int(cx + w / 2)),
        min(H, int(cy + h / 2)),
    )

def match_face_to_track(
    face_cx: float, face_cy: float,
    track_centroids: dict[int, np.ndarray],
) -> int:
    """Retourne le track_id le plus proche du centre du visage détecté."""
    if not track_centroids:
        return -1
    fc = np.array([face_cx, face_cy])
    return min(track_centroids, key=lambda t: np.linalg.norm(track_centroids[t] - fc))

# ──────────────────────────────────────────────────────────────────
# 12. PIPELINE PRINCIPAL
# ──────────────────────────────────────────────────────────────────
def run_extraction(video_path: str, output_dir: Path) -> None:
    from ultralytics import YOLO

    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Chargement des modèles ────────────────────────────────────
    log.info("Chargement YOLOv11-pose …")
    pose_model = YOLO(YOLO_POSE_WEIGHTS)

    log.info("Chargement YOLOv11-face …")
    face_model = YOLO(YOLO_FACE_WEIGHTS)

    log.info("Initialisation WHENet …")
    whenet = WHENetEstimator(WHENET_ONNX)

    log.info("Initialisation py-feat …")
    pyfeat = PyFeatAUEstimator()

    log.info("Initialisation L2CS-Net …")
    l2cs = L2CSGazeEstimator()

    # Chargement paresseux — déclenché à la première frame
    # (évite le délai de démarrage visible à l'écran)

    # ── Ouverture vidéo ───────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        log.error("Impossible d'ouvrir : %s", video_path)
        sys.exit(1)

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Dimensions upscalées (utilisées pour détection visage + crop)
    UW = W * UPSCALE_FACTOR
    UH = H * UPSCALE_FACTOR
    log.info("Vidéo : %dx%d @ %.1f fps — %d frames", W, H, fps, total_frames)
    log.info("Upscale détection : %dx%d → %dx%d (×%d)", W, H, UW, UH, UPSCALE_FACTOR)

    # ── Génération du fichier YAML BoT-SORT custom ────────────────
    botsort_yaml_path = output_dir / "botsort_pixie.yaml"
    botsort_cfg = {
        "tracker_type": "botsort",
        "track_high_thresh": BOTSORT_PARAMS["track_high_thresh"],
        "track_low_thresh":  BOTSORT_PARAMS["track_low_thresh"],
        "new_track_thresh":  BOTSORT_PARAMS["new_track_thresh"],
        "track_buffer":      BOTSORT_PARAMS["track_buffer"],
        "match_thresh":      BOTSORT_PARAMS["match_thresh"],
        "gmc_method":        "sparseOptFlow",  # stabilisation caméra fixe
        "proximity_thresh":  0.5,
        "appearance_thresh": 0.25,
        "with_reid":         BOTSORT_PARAMS["with_reid"],
    }
    with open(botsort_yaml_path, "w") as _yf:
        yaml.dump(botsort_cfg, _yf)
    log.info("BoT-SORT config : %s", botsort_yaml_path)

    # ── Ouverture des CSV ─────────────────────────────────────────
    fh_body, w_body = open_csv_writer(output_dir / "raw_body_multi.csv",      BODY_COLS)
    fh_hp,   w_hp   = open_csv_writer(output_dir / "raw_head_pose_multi.csv", HEAD_POSE_COLS)
    fh_au,   w_au   = open_csv_writer(output_dir / "raw_action_units_multi.csv", AU_COLS)
    fh_gz,   w_gz   = open_csv_writer(output_dir / "raw_gaze_multi.csv",      GAZE_COLS)

    # ── État par track ────────────────────────────────────────────
    kalman_filters: dict[int, list[KalmanFilter2D]] = {}
    id_buffer = TrackIDBuffer()
    wrist_y_history: list[float] = []

    # ── Sélection device YOLO ─────────────────────────────────────
    yolo_device = "mps" if DEVICE.type == "mps" else str(DEVICE)

    # ── Boucle frame par frame ────────────────────────────────────
    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        ts = frame_id / fps

        # ── Upscale frame ─────────────────────────────────────────
        frame_up = cv2.resize(
            frame, (UW, UH), interpolation=cv2.INTER_CUBIC
        )
        scale_inv = 1.0 / UPSCALE_FACTOR

        # ════════════════════════════════════════════════════════
        # A. CORPS — YOLO Pose + BoT-SORT tracking (sur frame upscalée)
        #
        # BoT-SORT avantages vs tracker par défaut :
        #  • Filtre de Kalman + Re-ID optionnel → IDs stables
        #  • Gestion des occlusions (élève baisse la tête)
        #  • gmc_method=sparseOptFlow → compense micro-mouvements caméra
        #  • track_buffer=60 → track maintenu 2s même si non détecté
        # ════════════════════════════════════════════════════════
        pose_results = pose_model.track(
            frame_up,
            persist=True,
            verbose=False,
            device=yolo_device,
            tracker=str(botsort_yaml_path),   # ← BoT-SORT custom
        )

        # Accumulation des Y de poignets pour global_desk_y
        # Les coords sont dans l'espace upscalé → rescale vers original
        if pose_results and pose_results[0].keypoints is not None:
            for kps in pose_results[0].keypoints.data.cpu().numpy():
                for wi in (KP_LEFT_WRIST, KP_RIGHT_WRIST):
                    if kps[wi, 2] > 0.5:
                        # Rescale Y vers espace original
                        wrist_y_history.append(float(kps[wi, 1]) * scale_inv)

        global_desk_y = float(np.median(wrist_y_history)) if wrist_y_history else 0.0

        # Centroïdes des tracks pour le matching visage→personne (espace upscalé)
        track_centroids: dict[int, np.ndarray] = {}

        if (
            pose_results
            and pose_results[0].boxes is not None
            and pose_results[0].keypoints is not None
        ):
            boxes_data = pose_results[0].boxes
            kps_data   = pose_results[0].keypoints.data.cpu().numpy()

            ids  = (
                boxes_data.id.cpu().numpy().astype(int)
                if boxes_data.id is not None
                else np.arange(len(boxes_data))
            )
            xyxy = boxes_data.xyxy.cpu().numpy()

            for pi, raw_tid in enumerate(ids):
                track_id = int(id_buffer.update(int(raw_tid), frame_id))
                kps      = kps_data[pi]

                # Rescale kps et bbox vers espace original pour le CSV
                kps_orig = kps.copy()
                kps_orig[:, :2] *= scale_inv
                sw = shoulder_width(kps_orig)

                bx1, by1, bx2, by2 = [v * scale_inv for v in xyxy[pi].tolist()]

                # Centroïde dans l'espace UPSCALÉ (pour crop visage)
                track_centroids[track_id] = np.array(
                    [(xyxy[pi][0] + xyxy[pi][2]) / 2,
                     (xyxy[pi][1] + xyxy[pi][3]) / 2]
                )

                # Initialisation Kalman si nouveau track
                if track_id not in kalman_filters:
                    kalman_filters[track_id] = [KalmanFilter2D() for _ in range(17)]

                # Écriture keypoints (coords dans espace original, normalisées par SW)
                for lm in range(17):
                    rx, ry, vis = kps_orig[lm]
                    kx, ky = kalman_filters[track_id][lm].update(float(rx), float(ry))
                    w_body.writerow({
                        "frame_id":      frame_id,
                        "timestamp_sec": round(ts, 4),
                        "track_id":      track_id,
                        "landmark_idx":  lm,
                        "x":             round(kx / sw, 5),
                        "y":             round(ky / sw, 5),
                        "visibility":    round(float(vis), 4),
                        "bbox_x1":       round(bx1, 2),
                        "bbox_y1":       round(by1, 2),
                        "bbox_x2":       round(bx2, 2),
                        "bbox_y2":       round(by2, 2),
                        "global_desk_y": round(global_desk_y, 2),
                    })

        # ════════════════════════════════════════════════════════
        # B. VISAGE — YOLO Face sur frame_up → crop → WHENet + py-feat + L2CS
        # Toute la détection et le crop se font sur frame_up (upscalée)
        # ════════════════════════════════════════════════════════
        TARGET_FACE_PX = 224
        AU_FACE_PX     = 160

        face_results = face_model(frame_up, verbose=False, device=yolo_device)

        if face_results and face_results[0].boxes is not None:
            for fi, fb in enumerate(face_results[0].boxes.xyxy.cpu().numpy()):
                fx1, fy1, fx2, fy2 = fb.astype(int)
                fw = fx2 - fx1
                fh_px = fy2 - fy1

                # ── Filtre (dans l'espace upscalé) ──────────────────
                if fw < MIN_FACE_SIZE or fh_px < MIN_FACE_SIZE:
                    log.debug("Frame %d visage #%d ignoré %dx%d (upscalé)",
                              frame_id, fi, fw, fh_px)
                    continue

                log.debug("Frame %d visage #%d détecté %dx%d (upscalé)",
                          frame_id, fi, fw, fh_px)

                fc_x = (fx1 + fx2) / 2
                fc_y = (fy1 + fy2) / 2
                tid  = match_face_to_track(fc_x, fc_y, track_centroids)

                # ── Crop carré sur frame_up ──────────────────────────
                side = max(fw, fh_px)
                cx, cy = int(fc_x), int(fc_y)
                half = int(side * (1 + EXPAND_RATIO) / 2)
                sq_x1 = max(0, cx - half)
                sq_y1 = max(0, cy - half)
                sq_x2 = min(UW, cx + half)
                sq_y2 = min(UH, cy + half)

                square_crop = frame_up[sq_y1:sq_y2, sq_x1:sq_x2]
                if square_crop.size == 0:
                    continue

                face_224 = cv2.resize(
                    square_crop, (TARGET_FACE_PX, TARGET_FACE_PX),
                    interpolation=cv2.INTER_CUBIC
                )

                # ── Crop rect sur frame_up pour py-feat ──────────────
                ex1 = max(0,   int(fx1 - fw    * EXPAND_RATIO))
                ey1 = max(0,   int(fy1 - fh_px * EXPAND_RATIO))
                ex2 = min(UW,  int(fx2 + fw    * EXPAND_RATIO))
                ey2 = min(UH,  int(fy2 + fh_px * EXPAND_RATIO))
                face_rect = frame_up[ey1:ey2, ex1:ex2]
                if face_rect.size == 0:
                    face_rect = face_224

                rh, rw = face_rect.shape[:2]
                if rw < AU_FACE_PX or rh < AU_FACE_PX:
                    sc = AU_FACE_PX / min(rw, rh)
                    face_rect = cv2.resize(
                        face_rect, (int(rw * sc), int(rh * sc)),
                        interpolation=cv2.INTER_CUBIC
                    )

                log.debug("Frame %d tid=%d face_224=%dx%d face_rect=%dx%d",
                          frame_id, tid,
                          face_224.shape[1], face_224.shape[0],
                          face_rect.shape[1], face_rect.shape[0])

                # ── WHENet : Head Pose (crop carré 224×224) ──────────
                hp = whenet.predict(face_224)
                if hp is not None:
                    pitch, yaw, roll = hp
                    w_hp.writerow({
                        "frame_id":      frame_id,
                        "timestamp_sec": round(ts, 4),
                        "track_id":      tid,
                        "pitch":         round(pitch, 4),
                        "yaw":           round(yaw,   4),
                        "roll":          round(roll,  4),
                    })
                else:
                    log.debug("WHENet: pas de résultat frame %d", frame_id)

                # ── py-feat : Action Units — bbox YOLO injectée ─────
                # On passe frame_up + bbox upscalée → py-feat skip sa
                # détection interne et applique landmarks + SVM directement
                aus = pyfeat.predict_with_bbox(
                    frame_up, (fx1, fy1, fx2, fy2)
                )
                au_rec: dict = {
                    "frame_id":   frame_id,
                    "track_id":   tid,
                    "confidence": 1.0 if aus is not None else 0.0,
                    "success":    1   if aus is not None else 0,
                }
                if aus is not None:
                    au_rec.update(aus)
                else:
                    for col in AU_INTENSITY + AU_BINARY:
                        au_rec[col] = 0.0
                    log.debug("py-feat: pas de résultat frame %d", frame_id)
                w_au.writerow(au_rec)

                # ── L2CS-Net : Gaze (crop carré 224×224) ─────────────
                gaze = l2cs.predict(face_224)
                gz_rec: dict = {
                    "frame_id":   frame_id,
                    "track_id":   tid,
                    "confidence": 1.0 if gaze is not None else 0.0,
                    "success":    1   if gaze is not None else 0,
                }
                if gaze is not None:
                    gz_rec.update(gaze)
                else:
                    for col in GAZE_COLS[4:]:
                        gz_rec[col] = 0.0
                w_gz.writerow(gz_rec)

        # ── Progression ───────────────────────────────────────
        frame_id += 1
        if frame_id % 50 == 0:
            pct = frame_id / total_frames * 100 if total_frames > 0 else 0
            log.info("  Frame %d/%d  (%.0f%%)", frame_id, total_frames, pct)

    # ── Fermeture ─────────────────────────────────────────────────
    cap.release()
    for fh in (fh_body, fh_hp, fh_au, fh_gz):
        fh.close()

    log.info("✅ Extraction terminée. Fichiers générés :")
    for f in sorted(output_dir.glob("*.csv")):
        size_kb = f.stat().st_size // 1024
        log.info("   %-42s  %d KB", f.name, size_kb)


# ──────────────────────────────────────────────────────────────────
# 13. POINT D'ENTRÉE CLI
# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pixie v2 — Extraction comportementale en classe"
    )
    parser.add_argument("video", help="Chemin vers la vidéo source")
    parser.add_argument(
        "--out",
        default=str(OUTPUT_DIR),
        help=f"Répertoire de sortie (défaut : {OUTPUT_DIR})",
    )
    args = parser.parse_args()
    run_extraction(args.video, Path(args.out))
