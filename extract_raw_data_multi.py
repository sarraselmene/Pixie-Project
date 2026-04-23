"""
extract_raw_data_multi.py
=========================
Multi-person landmark extraction — optimized for low latency.

Key optimizations vs. original:
  1. Merged detection + pose: YOLOv8-pose.track() does person detection,
     BoT-SORT tracking, AND 17-keypoint extraction in ONE model call.
  2. Frame stride: process every Nth frame (configurable).
  3. Inference resolution cap: YOLO infers at fixed lower res (e.g. 480px).
  4. Each video is processed independently with fresh tracker state.
  5. OpenFace is run via Docker.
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

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from sixdrepnet import SixDRepNet
from config import GlobalConfig

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
INPUT_SOURCE = "real_test"

# Ordered list of videos to process (first video runs first).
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

POSE_MODEL_PATH      = "yolo11n-pose.pt"
FACE_YOLO_MODEL_PATH = "yolov11m-face.pt"

# OpenFace (Docker configuration)
OPENFACE_DOCKER_IMAGE = "algebr/openface:latest"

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

# ──────────────────────────────────────────────
# OPENFACE BACKGROUND WORKER
# ──────────────────────────────────────────────
class OpenFaceWorker(threading.Thread):
    def __init__(self, face_crops_dir, openface_out_dir, batch_size=OPENFACE_BATCH_SIZE):
        super().__init__(daemon=True)
        self.face_crops_dir = face_crops_dir
        self.openface_out_dir = openface_out_dir
        self.batch_size = batch_size
        self.q = queue.Queue()
        self.current_batch = []
        self.batch_id = 0
        self.total_processed = 0
    
    def add_crop(self, filename):
        self.current_batch.append(filename)
        if len(self.current_batch) >= self.batch_size:
            self.batch_id += 1
            self.q.put(("batch", self.batch_id, list(self.current_batch)))
            self.current_batch = []
    
    def flush_and_stop(self):
        if self.current_batch:
            self.batch_id += 1
            self.q.put(("batch", self.batch_id, list(self.current_batch)))
            self.current_batch = []
        self.q.put(("stop", None, None))
        self.join(timeout=600)

    def run(self):
        while True:
            action, batch_id, data = self.q.get()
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
        
        abs_batch = os.path.abspath(batch_dir)
        abs_out = os.path.abspath(batch_out_dir)

        cmd = [
            "docker", "run", "--rm",
            "--entrypoint", "/home/openface-build/build/bin/FaceLandmarkImg",
            "-w", "/home/openface-build",
            "-v", f"{abs_batch}:/in",
            "-v", f"{abs_out}:/out",
            OPENFACE_DOCKER_IMAGE,
            "-fdir", "/in", "-out_dir", "/out", "-aus", "-gaze", "-multi_view", "1"
        ]

        print(f"[OpenFace] Processing batch {batch_id} ({len(filenames)} crops) via Docker...")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if result.returncode != 0:
                print(f"[OpenFace] Batch {batch_id} warning: exit code {result.returncode}")
            else: 
                print(f"[OpenFace] Batch {batch_id} complete")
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
    """Parse OpenFace CSVs and join them."""
    au_rows = []
    gaze_rows = []

    for root, dirs, files in os.walk(openface_out_dir):
        for csv_file in files:
            if not csv_file.endswith(".csv"): continue
            csv_path = os.path.join(root, csv_file)
            basename = os.path.splitext(csv_file)[0]
            match = FILENAME_PATTERN.search(basename)
            if not match: continue

            frame_id = int(match.group(1))
            track_id = int(match.group(2))

            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cleaned = {k.strip(): v.strip() for k, v in row.items()}
                    confidence = float(cleaned.get("confidence", 0))
                    success = int(cleaned.get("success", 1))

                    common_dict = {
                        "frame_id": frame_id,
                        "track_id": track_id,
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

    au_fields = ["frame_id", "track_id", "confidence", "success"] + AU_INTENSITY_COLS + AU_BINARY_COLS
    gaze_fields = ["frame_id", "track_id", "confidence", "success"] + GAZE_COLS

    with open(au_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=au_fields)
        writer.writeheader()
        writer.writerows(au_rows)
    with open(gaze_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=gaze_fields)
        writer.writeheader()
        writer.writerows(gaze_rows)

    print(f"[OpenFace] Merged {len(au_rows)} AU and Gaze rows")

# ──────────────────────────────────────────────
# PROCESS A SINGLE VIDEO
# ──────────────────────────────────────────────
def process_single_video(
    video_path, context, pose_model, face_det_model, sixd_model,
    device, openface_available, body_output, head_pose_output, au_output, gaze_output
):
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
    print(f"[INFO] Video FPS: {video_fps:.1f}, stride: {frame_stride}, target: {TARGET_FPS}")

    # Fresh Directories
    face_crops_dir = f"{FACE_CROPS_DIR}_{context.replace(' ', '_')}"
    openface_out_dir = f"{OPENFACE_OUT_DIR}_{context.replace(' ', '_')}"
    if os.path.exists(face_crops_dir): shutil.rmtree(face_crops_dir, ignore_errors=True)
    if os.path.exists(openface_out_dir): shutil.rmtree(openface_out_dir, ignore_errors=True)
    os.makedirs(face_crops_dir, exist_ok=True)
    os.makedirs(openface_out_dir, exist_ok=True)

    # Output CSV Files
    body_csv_file      = open(body_output, "w", newline="", encoding="utf-8")
    head_pose_csv_file = open(head_pose_output, "w", newline="", encoding="utf-8")
    body_writer      = csv.writer(body_csv_file)
    head_pose_writer = csv.writer(head_pose_csv_file)

    body_writer.writerow([
        "frame_id", "track_id", "landmark_idx", "x", "y", "visibility", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"
    ])
    head_pose_writer.writerow([
        "frame_id", "track_id", "pitch", "yaw", "roll"
    ])

    of_worker = None
    if openface_available:
        of_worker = OpenFaceWorker(face_crops_dir, openface_out_dir)
        of_worker.start()

    # Reset BoT-SORT
    if hasattr(pose_model, 'predictor') and pose_model.predictor is not None:
        pose_model.predictor = None
    _dummy = np.zeros((100, 100, 3), dtype=np.uint8)
    pose_model.track(source=_dummy, tracker="botsort.yaml", persist=False, verbose=False)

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
                source=frame, tracker="botsort.yaml", persist=True,
                conf=0.25, iou=0.5, classes=[0], imgsz=INFERENCE_SIZE, verbose=False
            )
            boxes = results[0].boxes
            keypoints_data = results[0].keypoints

            if boxes is None or len(boxes) == 0 or boxes.id is None:
                frame_id += 1
                continue

            xyxy_list = boxes.xyxy.cpu().numpy().astype(int)
            track_ids = boxes.id.cpu().numpy().astype(int)
            all_kpts = keypoints_data.data.cpu().numpy() if (keypoints_data and keypoints_data.data is not None) else None

            for person_idx, (bbox, tid) in enumerate(zip(xyxy_list, track_ids)):
                x1, y1, x2, y2 = bbox

                if all_kpts is not None and person_idx < len(all_kpts):
                    kpts = all_kpts[person_idx]
                    for lm_idx in range(kpts.shape[0]):
                        body_writer.writerow([
                            frame_id, tid, lm_idx,
                            f"{kpts[lm_idx, 0]:.4f}", f"{kpts[lm_idx, 1]:.4f}", f"{kpts[lm_idx, 2]:.4f}",
                            x1, y1, x2, y2
                        ])
                else:
                    body_writer.writerow([frame_id, tid, None, None, None, None, x1, y1, x2, y2])

                cx1, cy1, cx2, cy2 = expand_bbox(x1, y1, x2, y2, frame_h, frame_w)
                crop_bgr = frame[cy1:cy2, cx1:cx2]

                if crop_bgr.size > 0:
                    try:
                        face_results = face_det_model(crop_bgr, verbose=False)
                        face_boxes = face_results[0].boxes if len(face_results) > 0 else None

                        face_crop_bgr = None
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
                                    head_pose_writer.writerow([frame_id, tid, f"{p_val:.4f}", f"{y_val:.4f}", f"{r_val:.4f}"])
                                    continue
                    except Exception:
                        pass
                
                head_pose_writer.writerow([frame_id, tid, None, None, None])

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
        body_csv_file.close()
        head_pose_csv_file.close()

        print(f"\n[INFO] [{context}] Done. {processed_frames} frames extracted.")
        if of_worker:
            of_worker.flush_and_stop()
            print(f"[INFO] [{context}] Merging OpenFace outputs...")
            merge_openface_outputs(openface_out_dir, au_output, gaze_output)

        vid_elapsed = time.time() - vid_start
        print(f"[INFO] [{context}] Video time: {vid_elapsed/60:.2f} mins")

# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    start_time = time.time()

    device = get_device()
    print(f"[INFO] Using device: {device}")

    print("[INFO] Loading YOLOv8-pose...")
    pose_model = YOLO(POSE_MODEL_PATH).to(device)

    print("[INFO] Loading YOLO-face...")
    face_det_model = YOLO(FACE_YOLO_MODEL_PATH).to(device)

    print("[INFO] Initializing 6DRepNet...")
    sixd_model = SixDRepNet(gpu_id=0 if "cuda" in device else -1)

    try:
        subprocess.run(["docker", "info"], capture_output=True, check=True)
        openface_available = True
    except (subprocess.CalledProcessError, FileNotFoundError):
        openface_available = False
        print("[WARN] Docker daemon not found or running. AU/Gaze extraction will be skipped.")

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

    for video_path in video_files:
        context = os.path.splitext(os.path.basename(video_path))[0]
        safe_ctx = context.replace(" ", "_")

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
