"""
recog_extract_raw.py
=========================
Multi-person behaviour extraction + Face Recognition Identity Layer.
Replaces ephemeral track_ids with stable persistent_ids.
"""

import csv
import gc
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import sqlite3

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from sixdrepnet import SixDRepNet

from config import GlobalConfig, IdentityConfig
from identity_resolver import IdentityResolver

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
INPUT_SOURCE = "real_test"

# Ordered list of videos to process (first video runs first).
# The filename (without extension) becomes the "context" column value.
VIDEO_ORDER = [
    "looking to board",
    "lecture",
    "writing from board",
    "teacher left",
]

BODY_OUTPUT      = "raw_body_multi.csv"
HEAD_POSE_OUTPUT = "raw_head_pose_multi.csv"
AU_OUTPUT        = "raw_action_units_multi.csv"
GAZE_OUTPUT      = "raw_gaze_multi.csv"
FACE_CROPS_DIR   = "face_crops"
OPENFACE_OUT_DIR = "openface_output"

POSE_MODEL_PATH      = "yolov8n-pose.pt"
FACE_YOLO_MODEL_PATH = "yolov11m-face.pt"

# OpenFace
OPENFACE_DIR = r"C:\Users\mouss\Documents\OpenFace_2.2.0_win_x86"
OPENFACE_EXE = os.path.join(OPENFACE_DIR, "FaceLandmarkImg.exe")

TARGET_FPS          = GlobalConfig.FPS
INFERENCE_SIZE      = 480
EXPAND_RATIO        = 0.20
OPENFACE_BATCH_SIZE = 300

# OpenFace output columns
AU_INTENSITY_COLS = [
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r",
    "AU09_r", "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r",
    "AU20_r", "AU23_r", "AU25_r", "AU26_r", "AU45_r",
]
AU_BINARY_COLS = [
    "AU01_c", "AU02_c", "AU04_c", "AU05_c", "AU06_c", "AU07_c",
    "AU09_c", "AU10_c", "AU12_c", "AU14_c", "AU15_c", "AU17_c",
    "AU20_c", "AU23_c", "AU25_c", "AU26_c", "AU28_c", "AU45_c",
]
GAZE_COLS = [
    "gaze_0_x", "gaze_0_y", "gaze_0_z",
    "gaze_1_x", "gaze_1_y", "gaze_1_z",
    "gaze_angle_x", "gaze_angle_y"
]

FILENAME_PATTERN = re.compile(r"frame_(\d+)_track_(\d+)")

# ──────────────────────────────────────────────
# PENDING OUTPUT BUFFER (AVOID CSV ROLLBACKS)
# ──────────────────────────────────────────────
class PendingOutputBuffer:
    def __init__(self, limit=90):
        self.limit = limit
        self.buffers = {} # track_id -> list of (type, row)
        
    def add(self, track_id, r_type, row_data):
        if track_id not in self.buffers:
            self.buffers[track_id] = []
        self.buffers[track_id].append((r_type, row_data))
        
    def flush(self, track_id, pers_id, conf, method, body_writer, head_pose_writer):
        if track_id not in self.buffers:
            return
            
        for r_type, row in self.buffers[track_id]:
            # row: [frame_id, track_id, PERS_ID, CONF, METHOD, ...]
            # We inject the current locked identity info
            row[2] = pers_id
            row[3] = f"{conf:.4f}"
            row[4] = method
            
            if r_type == 'body':
                body_writer.writerow(row)
            elif r_type == 'head':
                head_pose_writer.writerow(row)
                
        del self.buffers[track_id]
        
    def force_flush_stale(self, body_writer, head_pose_writer):
        for tid in list(self.buffers.keys()):
            head_count = sum(1 for r_type, _ in self.buffers[tid] if r_type == 'head')
            if head_count >= self.limit:
                # Flush as unknown to prevent memory bloat
                self.flush(tid, "unknown", 0.0, "none", body_writer, head_pose_writer)
                
    def force_flush_all(self, body_writer, head_pose_writer):
        for tid in list(self.buffers.keys()):
            self.flush(tid, "unknown", 0.0, "none", body_writer, head_pose_writer)

# ──────────────────────────────────────────────
# HELPER FUNCTIONS
# ──────────────────────────────────────────────
def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def expand_bbox(x1, y1, x2, y2, frame_h, frame_w, expand=EXPAND_RATIO):
    w, h = x2 - x1, y2 - y1
    pad_w, pad_h = w * expand / 2, h * expand / 2
    x1 = max(0, int(x1 - pad_w))
    y1 = max(0, int(y1 - pad_h))
    x2 = min(frame_w, int(x2 + pad_w))
    y2 = min(frame_h, int(y2 + pad_h))
    return x1, y1, x2, y2

def setup_db():
    conn = sqlite3.connect(IdentityConfig.DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS id_assignments (
            frame_id        INTEGER,
            track_id        INTEGER,
            persistent_id   TEXT,
            id_confidence   REAL,
            method          TEXT,
            context         TEXT DEFAULT '',
            PRIMARY KEY (frame_id, track_id)
        )
    """)
    conn.commit()
    return conn, cursor

# ──────────────────────────────────────────────
# OPENFACE BACKGROUND WORKER
# ──────────────────────────────────────────────
class OpenFaceWorker:
    def __init__(self, face_crops_dir, openface_out_dir, batch_size=OPENFACE_BATCH_SIZE):
        self.face_crops_dir = face_crops_dir
        self.openface_out_dir = openface_out_dir
        self.batch_size = batch_size
        self.pending_crops = []
        self.batch_count = 0
        self.lock = threading.Lock()
        self.task_queue = queue.Queue()
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.total_processed = 0

    def start(self):
        os.makedirs(self.openface_out_dir, exist_ok=True)
        self.thread.start()
        print("[OpenFace] Background worker started")

    def add_crop(self, filename):
        with self.lock:
            self.pending_crops.append(filename)
            if len(self.pending_crops) >= self.batch_size:
                batch = self.pending_crops.copy()
                self.pending_crops.clear()
                self.batch_count += 1
                batch_id = self.batch_count
                self.task_queue.put(("batch", batch_id, batch))

    def flush_and_stop(self):
        with self.lock:
            if self.pending_crops:
                self.batch_count += 1
                batch_id = self.batch_count
                batch = self.pending_crops.copy()
                self.pending_crops.clear()
                self.task_queue.put(("batch", batch_id, batch))
        self.task_queue.put(("stop", None, None))
        self.thread.join(timeout=600)
        print(f"[OpenFace] Worker stopped. Total crops processed: {self.total_processed}")

    def _worker_loop(self):
        while True:
            action, batch_id, data = self.task_queue.get()
            if action == "stop": break
            elif action == "batch": self._process_batch(batch_id, data)

    def _process_batch(self, batch_id, filenames):
        batch_dir = os.path.join(self.face_crops_dir, f"_batch_{batch_id}")
        os.makedirs(batch_dir, exist_ok=True)
        for fname in filenames:
            src = os.path.join(self.face_crops_dir, fname)
            dst = os.path.join(batch_dir, fname)
            if os.path.exists(src): os.rename(src, dst)

        batch_out_dir = os.path.join(self.openface_out_dir, f"batch_{batch_id}")
        os.makedirs(batch_out_dir, exist_ok=True)
        cmd = [OPENFACE_EXE, "-fdir", os.path.abspath(batch_dir), "-out_dir", 
               os.path.abspath(batch_out_dir), "-aus", "-gaze", "-multi_view", "1"]

        print(f"[OpenFace] Processing batch {batch_id} ({len(filenames)} crops)...")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=OPENFACE_DIR, timeout=300)
            if result.returncode != 0:
                print(f"[OpenFace] Batch {batch_id} warning: exit code {result.returncode}")
            else: print(f"[OpenFace] Batch {batch_id} complete")
        except subprocess.TimeoutExpired:
            print(f"[OpenFace] Batch {batch_id} timed out!")
        except Exception as e:
            print(f"[OpenFace] Batch {batch_id} error: {e}")

        self.total_processed += len(filenames)
        for fname in filenames:
            src = os.path.join(batch_dir, fname)
            dst = os.path.join(self.face_crops_dir, fname)
            if os.path.exists(src): os.rename(src, dst)
        try: os.rmdir(batch_dir)
        except OSError: pass

def merge_openface_outputs(openface_out_dir, au_csv, gaze_csv):
    """Parse OpenFace CSVs and join them with SQLite ID assignments."""
    au_rows = []
    gaze_rows = []

    # Preload identity map from SQLite
    conn = sqlite3.connect(IdentityConfig.DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT frame_id, track_id, persistent_id, id_confidence, method, context FROM id_assignments")
    id_map = {(row[0], row[1]): (row[2], row[3], row[4], row[5]) for row in cur.fetchall()}

    for root, dirs, files in os.walk(openface_out_dir):
        for csv_file in files:
            if not csv_file.endswith(".csv"): continue
            csv_path = os.path.join(root, csv_file)
            basename = os.path.splitext(csv_file)[0]
            match = FILENAME_PATTERN.search(basename)
            if not match: continue

            frame_id = int(match.group(1))
            track_id = int(match.group(2))
            
            pers_id, id_conf, id_meth, ctx = id_map.get((frame_id, track_id), ("unknown", 0.0, "none", ""))

            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cleaned = {k.strip(): v.strip() for k, v in row.items()}
                    confidence = float(cleaned.get("confidence", 0))
                    success = int(cleaned.get("success", 1))

                    common_dict = {
                        "frame_id": frame_id,
                        "track_id": track_id,
                        "persistent_id": pers_id,
                        "id_confidence": f"{id_conf:.4f}" if isinstance(id_conf, float) else id_conf,
                        "id_method": id_meth,
                        "context": ctx or "",
                        "confidence": f"{confidence:.4f}",
                        "success": success,
                    }

                    out_au, out_gaze = dict(common_dict), dict(common_dict)
                    if success:
                        for au_col in AU_INTENSITY_COLS + AU_BINARY_COLS: out_au[au_col] = cleaned.get(au_col, "")
                        for gz_col in GAZE_COLS: out_gaze[gz_col] = cleaned.get(gz_col, "")
                    else:
                        for au_col in AU_INTENSITY_COLS + AU_BINARY_COLS: out_au[au_col] = ""
                        for gz_col in GAZE_COLS: out_gaze[gz_col] = ""

                    au_rows.append(out_au)
                    gaze_rows.append(out_gaze)

    au_rows.sort(key=lambda r: (r["frame_id"], r["track_id"]))
    gaze_rows.sort(key=lambda r: (r["frame_id"], r["track_id"]))

    au_fields = ["frame_id", "track_id", "persistent_id", "id_confidence", "id_method", "context", "confidence", "success"] + AU_INTENSITY_COLS + AU_BINARY_COLS
    gaze_fields = ["frame_id", "track_id", "persistent_id", "id_confidence", "id_method", "context", "confidence", "success"] + GAZE_COLS

    with open(au_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=au_fields)
        writer.writeheader()
        writer.writerows(au_rows)
    with open(gaze_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=gaze_fields)
        writer.writeheader()
        writer.writerows(gaze_rows)

    print(f"[OpenFace] Merged {len(au_rows)} AU and Gaze rows (with injected identities)")

# ──────────────────────────────────────────────
# PROCESS A SINGLE VIDEO (fully independent)
# ──────────────────────────────────────────────
def process_single_video(
    video_path, context, pose_model, face_det_model, sixd_model,
    id_resolver, device, openface_available,
    body_output, head_pose_output, au_output, gaze_output
):
    """Process one video with completely fresh tracker state and separate output files."""
    print(f"\n{'='*60}")
    print(f"  Processing: {context}")
    print(f"  Source: {video_path}")
    print(f"{'='*60}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if video_fps <= 0:
        print(f"[ERROR] Invalid FPS for {video_path}")
        return

    frame_stride = max(1, int(round(video_fps / TARGET_FPS)))
    print(f"[INFO] Video FPS: {video_fps:.1f}, stride: {frame_stride}, estimated output frames: ~{total_frames // frame_stride}")

    # ── Fresh per-video directories ──
    face_crops_dir = f"{FACE_CROPS_DIR}_{context.replace(' ', '_')}"
    openface_out_dir = f"{OPENFACE_OUT_DIR}_{context.replace(' ', '_')}"
    if os.path.exists(face_crops_dir): shutil.rmtree(face_crops_dir, ignore_errors=True)
    if os.path.exists(openface_out_dir): shutil.rmtree(openface_out_dir, ignore_errors=True)
    os.makedirs(face_crops_dir, exist_ok=True)
    os.makedirs(openface_out_dir, exist_ok=True)

    # ── Fresh per-video SQLite table ──
    db_conn, db_cursor = setup_db()

    # ── Fresh per-video output CSV files ──
    body_csv_file      = open(body_output, "w", newline="", encoding="utf-8")
    head_pose_csv_file = open(head_pose_output, "w", newline="", encoding="utf-8")
    body_writer      = csv.writer(body_csv_file)
    head_pose_writer = csv.writer(head_pose_csv_file)

    body_writer.writerow([
        "frame_id", "track_id", "persistent_id", "id_confidence", "id_method", "context",
        "landmark_idx", "x", "y", "visibility", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"
    ])
    head_pose_writer.writerow([
        "frame_id", "track_id", "persistent_id", "id_confidence", "id_method", "context", "pitch", "yaw", "roll"
    ])

    # ── Fresh OpenFace worker for this video ──
    of_worker = None
    if openface_available:
        of_worker = OpenFaceWorker(face_crops_dir, openface_out_dir)
        of_worker.start()

    # ── Fresh pending buffer ──
    pending_buffer = PendingOutputBuffer(limit=IdentityConfig.HOLD_FRAMES)

    # ── Reset identity resolver's per-track caches (keep enrolled DB) ──
    id_resolver.track_cache.clear()
    id_resolver.voter = __import__('identity_voter').IdentityVoter(
        IdentityConfig.VOTE_WINDOW, IdentityConfig.VOTE_SUPERMAJORITY
    )
    id_resolver.holding_buffer = __import__('holding_buffer').HoldingBuffer(
        IdentityConfig.HOLD_FRAMES, IdentityConfig.IOU_RESURRECT_THRESHOLD
    )
    id_resolver.active_tracks = set()
    if hasattr(id_resolver, '_last_locations'):
        id_resolver._last_locations = {}

    # ── Reset ByteTrack by creating a fresh tracker call ──
    # (first call with persist=False resets the tracker)
    _dummy = np.zeros((100, 100, 3), dtype=np.uint8)
    pose_model.track(source=_dummy, tracker="bytetrack.yaml", persist=False, verbose=False)

    # ── Process frames ──
    cap = cv2.VideoCapture(video_path)
    frame_id = 0
    processed_frames = 0
    vid_start = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % frame_stride != 0:
                frame_id += 1
                continue

            results = pose_model.track(
                source=frame, tracker="bytetrack.yaml", persist=True,
                conf=0.25, iou=0.5, classes=[0], imgsz=INFERENCE_SIZE, verbose=False
            )
            boxes = results[0].boxes
            keypoints_data = results[0].keypoints

            if boxes is None or len(boxes) == 0 or boxes.id is None:
                frame_id += 1
                continue

            xyxy_list = boxes.xyxy.cpu().numpy().astype(int)
            raw_track_ids = boxes.id.cpu().numpy().astype(int)
            all_kpts = keypoints_data.data.cpu().numpy() if (keypoints_data and keypoints_data.data is not None) else None

            # LAYER 5: Resurrection Hook
            current_track_data = {t: {"bbox": b} for t, b in zip(raw_track_ids, xyxy_list)}
            resurrected_map = id_resolver.update_frame(frame_id, current_track_data)
            mapped_track_ids = [resurrected_map.get(t, t) for t in raw_track_ids]

            for person_idx, (bbox, tid) in enumerate(zip(xyxy_list, mapped_track_ids)):
                x1, y1, x2, y2 = bbox

                # BODY KPT BUFFERING
                if all_kpts is not None and person_idx < len(all_kpts):
                    kpts = all_kpts[person_idx]
                    for lm_idx in range(kpts.shape[0]):
                        row = [frame_id, tid, None, None, None, context, lm_idx,
                               f"{kpts[lm_idx, 0]:.4f}", f"{kpts[lm_idx, 1]:.4f}", f"{kpts[lm_idx, 2]:.4f}",
                               x1, y1, x2, y2]
                        pending_buffer.add(tid, 'body', row)
                else:
                    pending_buffer.add(tid, 'body', [frame_id, tid, None, None, None, context,
                                                      None, None, None, None, x1, y1, x2, y2])

                # BODY & FACE CROPS
                cx1, cy1, cx2, cy2 = expand_bbox(x1, y1, x2, y2, frame_h, frame_w)
                crop_bgr = frame[cy1:cy2, cx1:cx2]
                face_crop_bgr = None
                p_val, y_val, r_val = None, None, None

                if crop_bgr.size > 0:
                    try:
                        face_results = face_det_model(crop_bgr, verbose=False)
                        face_boxes = face_results[0].boxes if len(face_results) > 0 else None

                        if face_boxes is not None and len(face_boxes) > 0:
                            confidences = face_boxes.conf.cpu().numpy()
                            max_conf_idx = np.argmax(confidences)
                            if confidences[max_conf_idx] > 0.5:
                                fx1, fy1, fx2, fy2 = face_boxes.xyxy.cpu().numpy()[max_conf_idx].astype(int)
                                fw, fh = fx2 - fx1, fy2 - fy1
                                cf1, cf2 = max(0, int(fx1 - fw*0.25)), max(0, int(fy1 - fh*0.25))
                                cf3, cf4 = min(crop_bgr.shape[1], int(fx2 + fw*0.25)), min(crop_bgr.shape[0], int(fy2 + fh*0.25))
                                face_crop_bgr = crop_bgr[cf2:cf4, cf1:cf3]

                                if face_crop_bgr.shape[0] >= 10 and face_crop_bgr.shape[1] >= 10:
                                    face_crop_path = os.path.join(face_crops_dir, f"frame_{frame_id:06d}_track_{tid}.jpg")
                                    cv2.imwrite(face_crop_path, face_crop_bgr)
                                    if of_worker: of_worker.add_crop(f"frame_{frame_id:06d}_track_{tid}.jpg")

                                    pitch, yaw, roll = sixd_model.predict(face_crop_bgr)
                                    p_val, y_val, r_val = float(np.ravel(pitch)[0]), float(np.ravel(yaw)[0]), float(np.ravel(roll)[0])
                    except Exception:
                        pass

                # HEAD POSE BUFFERING
                if p_val is not None:
                    pending_buffer.add(tid, 'head', [frame_id, tid, None, None, None, context,
                                                      f"{p_val:.4f}", f"{y_val:.4f}", f"{r_val:.4f}"])
                else:
                    pending_buffer.add(tid, 'head', [frame_id, tid, None, None, None, context,
                                                      None, None, None])

                # CORE IDENTITY RESOLUTION
                pers_id, conf, method = id_resolver.resolve_person(tid, face_crop_bgr, crop_bgr)

                db_cursor.execute(
                    "INSERT OR REPLACE INTO id_assignments (frame_id, track_id, persistent_id, id_confidence, method, context) VALUES (?, ?, ?, ?, ?, ?)",
                    (int(frame_id), int(tid), pers_id, float(conf), method, context)
                )

                if pers_id != "unknown":
                    pending_buffer.flush(tid, pers_id, conf, method, body_writer, head_pose_writer)

            db_conn.commit()
            pending_buffer.force_flush_stale(body_writer, head_pose_writer)

            processed_frames += 1
            if processed_frames % 50 == 0:
                body_csv_file.flush()
                head_pose_csv_file.flush()
                print(f"[INFO] [{context}] Processed {processed_frames} frames...", end='\r')

            frame_id += 1

    except KeyboardInterrupt:
        print(f"\n[INFO] Interrupted by user during {context}.")

    finally:
        cap.release()
        pending_buffer.force_flush_all(body_writer, head_pose_writer)
        body_csv_file.close()
        head_pose_csv_file.close()
        db_conn.close()

        print(f"\n[INFO] [{context}] Done. {processed_frames} frames extracted.")
        if of_worker:
            of_worker.flush_and_stop()
            print(f"[INFO] [{context}] Merging OpenFace outputs...")
            merge_openface_outputs(openface_out_dir, au_output, gaze_output)

        vid_elapsed = time.time() - vid_start
        print(f"[INFO] [{context}] Video time: {vid_elapsed/60:.2f} mins")


# ──────────────────────────────────────────────
# MAIN — orchestrates per-video execution
# ──────────────────────────────────────────────
def main():
    start_time = time.time()

    device = get_device()
    print(f"[INFO] Using device: {device}")

    # Load models ONCE (shared across all videos)
    print("[INFO] Loading YOLOv8-pose...")
    pose_model = YOLO(POSE_MODEL_PATH).to(device)

    print("[INFO] Loading YOLO-face...")
    face_det_model = YOLO(FACE_YOLO_MODEL_PATH).to(device)

    print("[INFO] Initializing 6DRepNet...")
    sixd_model = SixDRepNet(gpu_id=0 if "cuda" in device else -1)

    print("[INFO] Initializing IdentityResolver...")
    id_resolver = IdentityResolver()

    openface_available = os.path.isfile(OPENFACE_EXE)
    if not openface_available:
        print("[WARN] OpenFace not found. AU/Gaze extraction will be skipped.")

    # ── Discover and order videos ──
    video_files = []
    if os.path.exists(INPUT_SOURCE):
        if os.path.isdir(INPUT_SOURCE):
            all_vids = {os.path.splitext(f)[0]: os.path.join(INPUT_SOURCE, f)
                        for f in os.listdir(INPUT_SOURCE)
                        if f.lower().endswith(('.mov', '.mp4', '.avi'))}
            for title in VIDEO_ORDER:
                if title in all_vids:
                    video_files.append(all_vids.pop(title))
            for remaining in sorted(all_vids.values()):
                video_files.append(remaining)
        else:
            video_files = [INPUT_SOURCE]

    if not video_files:
        print("[ERROR] No videos found.")
        return

    print(f"\n[INFO] Video order ({len(video_files)} files):")
    for i, vf in enumerate(video_files):
        print(f"  {i+1}. {os.path.basename(vf)}")

    # ── Process each video independently ──
    for video_path in video_files:
        context = os.path.splitext(os.path.basename(video_path))[0]
        safe_ctx = context.replace(" ", "_")

        # Per-video output file names
        body_out = f"raw_body_multi_{safe_ctx}.csv"
        head_out = f"raw_head_pose_multi_{safe_ctx}.csv"
        au_out   = f"raw_action_units_multi_{safe_ctx}.csv"
        gaze_out = f"raw_gaze_multi_{safe_ctx}.csv"

        process_single_video(
            video_path=video_path,
            context=context,
            pose_model=pose_model,
            face_det_model=face_det_model,
            sixd_model=sixd_model,
            id_resolver=id_resolver,
            device=device,
            openface_available=openface_available,
            body_output=body_out,
            head_pose_output=head_out,
            au_output=au_out,
            gaze_output=gaze_out,
        )

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  ALL VIDEOS COMPLETE — Total time: {elapsed/60:.2f} mins")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()

