import sqlite3
import numpy as np
import collections
import cv2

try:
    from insightface.app import FaceAnalysis
except ImportError:
    FaceAnalysis = None

from config import IdentityConfig
from collections import deque, Counter

def calculate_iou(box1, box2):
    """
    Calculate IoU between two bounding boxes.
    Boxes are in format: [x1, y1, x2, y2]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    if inter_area == 0:
        return 0.0

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    iou = inter_area / float(box1_area + box2_area - inter_area)
    return iou

class HoldingBuffer:
    """
    Layer 5: Re-entry buffer.
    Tracks disappeared track_ids and allows them to be resurrected
    if a new track appears nearby within the hold period.
    """

    def __init__(self, hold_frames, iou_threshold):
        self.hold_frames = hold_frames
        self.iou_threshold = iou_threshold
        # dict: old_track_id -> {"bbox": [x1,y1,x2,y2], "frame_disappeared": int}
        self.disappeared_tracks = {}

    def update_disappeared(self, active_track_ids, previous_frame_tracking_state, current_frame):
        """
        Record any track that was active last frame but is not active this frame.
        Also prune out tracks that have been disappeared for > hold_frames.
        """
        # Find who disappeared
        for tid, data in previous_frame_tracking_state.items():
            if tid not in active_track_ids:
                # They just disappeared, add to buffer
                self.disappeared_tracks[tid] = {
                    "bbox": data["bbox"],
                    "frame_disappeared": current_frame,
                    "velocity_xy": data.get("velocity_xy", (0.0, 0.0))
                }

        # Prune old tracks
        stale_tids = []
        for tid, info in self.disappeared_tracks.items():
            if (current_frame - info["frame_disappeared"]) > self.hold_frames:
                stale_tids.append(tid)
        
        for tid in stale_tids:
            del self.disappeared_tracks[tid]

    def check_resurrection(self, new_track_bbox, current_frame):
        """
        Check if a newly spawned track's bbox overlaps recently disappeared tracks.
        Returns the original track_id if successful, else None.
        """
        best_iou = 0.0
        best_tid = None

        for tid, info in self.disappeared_tracks.items():
            frames_gone = current_frame - info["frame_disappeared"]
            vx, vy = info.get("velocity_xy", (0.0, 0.0))

            predicted_bbox = [
                info["bbox"][0] + vx * frames_gone,
                info["bbox"][1] + vy * frames_gone,
                info["bbox"][2] + vx * frames_gone,
                info["bbox"][3] + vy * frames_gone,
            ]
            
            iou = calculate_iou(new_track_bbox, predicted_bbox)
            if iou > best_iou:
                best_iou = iou
                best_tid = tid

        if best_iou > self.iou_threshold:
            # We have a match! Remove from buffer (it's active again)
            del self.disappeared_tracks[best_tid]
            return best_tid
        
        return None

class IdentityVoter:
    """
    Layer 3: Temporal Identity Smoothing
    Applies majority voting over a rolling window to prevent spurious identity flips.
    """
    def __init__(self, window_size, supermajority_ratio):
        self.window_size = window_size
        self.supermajority_ratio = supermajority_ratio
        # dict: persistent_id (resolved track target)
        self.active_identity = {}  
        # dict: deque of recent AI votes
        self.history = {}

    def add_vote(self, track_id, persistent_id):
        """
        Add an AI recognition vote for a track and evaluate if the identity should change.
        Returns the resolved identity for this track_id.
        """
        if track_id not in self.history:
            self.history[track_id] = deque(maxlen=self.window_size)
        
        self.history[track_id].append(persistent_id)
        
        return self.resolve_identity(track_id)

    def resolve_identity(self, track_id):
        """
        Determine the current official identity based on the voting history.
        Enforces 3-vote minimum cold-start and 60% supermajority.
        """
        if track_id not in self.history:
            return "unknown"
            
        votes = self.history[track_id]
        total_votes = len(votes)
        
        # Cold start prevention: minimum 3 votes needed.
        if total_votes < 3:
            return "unknown"
            
        counts = Counter(votes)
        top_candidate, top_count = counts.most_common(1)[0]
        
        ratio = top_count / total_votes
        
        if ratio > self.supermajority_ratio:
            self.active_identity[track_id] = top_candidate
            return top_candidate
        
        # If no supermajority, fall back to whatever the active identity was
        # (If it never had an active identity, it stays unknown)
        return self.active_identity.get(track_id, "unknown")
    
    def remove_track(self, track_id):
        """Clean up when a track is dead for good."""
        if track_id in self.history:
            del self.history[track_id]
        if track_id in self.active_identity:
            del self.active_identity[track_id]
            
    def resurrect_track(self, old_track_id, new_track_id):
        """When Layer 5 resurrects a track, seamlessly move its voting history over."""
        if old_track_id in self.history:
            self.history[new_track_id] = self.history.pop(old_track_id)
        if old_track_id in self.active_identity:
            self.active_identity[new_track_id] = self.active_identity.pop(old_track_id)
def cosine_similarity(a, b):
    # Assumes a and b are L2-normalized
    return np.dot(a, b)

class SpatialContinuityFallback:
    """
    When face recognition fails, carry forward the last face-confirmed
    identity IF the track is spatially continuous (hasn't teleported or
    changed size dramatically). Uses NO appearance models.
    """
    def __init__(self):
        # track_id -> {pers_id, confidence, last_bbox, frame_confirmed, velocity_xy}
        self._confirmed_tracks = {}

    def register_face_confirmed(self, track_id, pers_id, confidence, bbox, frame_idx):
        prev = self._confirmed_tracks.get(track_id)
        velocity = (0.0, 0.0)
        if prev:
            cx_prev = (prev["last_bbox"][0] + prev["last_bbox"][2]) / 2
            cy_prev = (prev["last_bbox"][1] + prev["last_bbox"][3]) / 2
            cx_curr = (bbox[0] + bbox[2]) / 2
            cy_curr = (bbox[1] + bbox[3]) / 2
            frames_passed = max(1, frame_idx - prev["frame_confirmed"])
            velocity = ((cx_curr - cx_prev)/frames_passed, (cy_curr - cy_prev)/frames_passed)

        self._confirmed_tracks[track_id] = {
            "pers_id": pers_id,
            "confidence": confidence,
            "last_bbox": bbox,
            "frame_confirmed": frame_idx,
            "velocity_xy": velocity,
        }

    def check_continuity(self, track_id, current_bbox, current_frame, frame_diagonal):
        """
        Returns (pers_id, confidence, "continuity") or ("unknown", 0.0, "none").
        """
        if track_id not in self._confirmed_tracks:
            return "unknown", 0.0, "none"

        info = self._confirmed_tracks[track_id]
        frames_since = current_frame - info["frame_confirmed"]

        # Predict where they should be (linear velocity extrapolation)
        vx, vy = info["velocity_xy"]
        pred_cx = (info["last_bbox"][0] + info["last_bbox"][2]) / 2 + vx * frames_since
        pred_cy = (info["last_bbox"][1] + info["last_bbox"][3]) / 2 + vy * frames_since

        curr_cx = (current_bbox[0] + current_bbox[2]) / 2
        curr_cy = (current_bbox[1] + current_bbox[3]) / 2

        # Position jump check (vs frame diagonal)
        dist = ((curr_cx - pred_cx)**2 + (curr_cy - pred_cy)**2) ** 0.5
        if dist / frame_diagonal > IdentityConfig.CONTINUITY_MAX_JUMP_RATIO:
            return "unknown", 0.0, "none"  # Teleport detected

        # Size change check
        prev_area = (info["last_bbox"][2]-info["last_bbox"][0]) * (info["last_bbox"][3]-info["last_bbox"][1])
        curr_area = (current_bbox[2]-current_bbox[0]) * (current_bbox[3]-current_bbox[1])
        if prev_area > 0 and abs(curr_area - prev_area) / prev_area > IdentityConfig.CONTINUITY_MAX_SIZE_CHANGE:
            return "unknown", 0.0, "none"  # Size changed too much

        # Decayed confidence
        conf = max(0.0, info["confidence"] - IdentityConfig.CONTINUITY_DECAY_PER_FRAME * frames_since)
        if conf < IdentityConfig.CONTINUITY_MIN_CONFIDENCE:
            return "unknown", 0.0, "none"  # Identity expired

        return info["pers_id"], conf, "continuity"

class IdentityResolver:
    """
    Orchestrator for the 5-layer recognition pipeline.
    """
    def __init__(self):
        # Database
        self.conn = sqlite3.connect(IdentityConfig.DB_PATH)
        self.identities_db = self._load_identities()
        
        # Models
        if FaceAnalysis is not None:
            self.face_app = FaceAnalysis(name="buffalo_l", root=".")
            self.face_app.prepare(ctx_id=0, det_size=(640, 640))  # 0=GPU, -1=CPU
        else:
            self.face_app = None
            
        self.continuity_fallback = SpatialContinuityFallback()
        
        # Layers
        self.voter = IdentityVoter(IdentityConfig.VOTE_WINDOW, IdentityConfig.VOTE_SUPERMAJORITY)
        self.holding_buffer = HoldingBuffer(IdentityConfig.HOLD_FRAMES, IdentityConfig.IOU_RESURRECT_THRESHOLD)
        
        # Layer 4 Cache: dict[track_id] -> dict(persistent_id, confidence, frames_since_check, method)
        self.track_cache = {}
        
        # Keep track of active tracks for conflict resolution
        self.active_tracks = set()

    def _load_identities(self):
        """Pre-load enrolled identities from DB for fast cosine similarity."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT persistent_id, embedding FROM identities")
        rows = cursor.fetchall()
        db = {}
        for row in rows:
            persist_id = row[0]
            emb = np.frombuffer(row[1], dtype=np.float32)
            db[persist_id] = emb
        print(f"[INFO] Loaded {len(db)} identities from DB.")
        return db

    def update_frame(self, current_frame_idx, current_track_data):
        active_tids = set(current_track_data.keys())
        
        if not hasattr(self, '_last_locations'):
            self._last_locations = {}
            
        self.holding_buffer.update_disappeared(
            active_tids, 
            self._last_locations, 
            current_frame_idx
        )
        
        resurrected_map = {} 
        for tid in active_tids:
            if tid not in self._last_locations and tid not in self.track_cache:
                bbox = current_track_data[tid]["bbox"]
                old_tid = self.holding_buffer.check_resurrection(bbox, current_frame_idx)
                if old_tid is not None:
                    resurrected_map[tid] = old_tid
                    print(f"[ID-RESOLVER] Resurrected track {old_tid} (was new {tid})")
        
        for new_tid, old_tid in resurrected_map.items():
            self.voter.resurrect_track(old_tid, new_tid)
            if old_tid in self.track_cache:
                self.track_cache[new_tid] = self.track_cache.pop(old_tid)
            if old_tid in self.continuity_fallback._confirmed_tracks:
                self.continuity_fallback._confirmed_tracks[new_tid] = self.continuity_fallback._confirmed_tracks.pop(old_tid)
            current_track_data[old_tid] = current_track_data.pop(new_tid)
            
        active_tids = set(current_track_data.keys())
        self._last_locations = {t: current_track_data[t] for t in active_tids}
        self.active_tracks = active_tids
        
        for tid in list(self.track_cache.keys()):
            if tid not in active_tids and tid not in self.holding_buffer.disappeared_tracks:
                del self.track_cache[tid]
                self.voter.remove_track(tid)
                if tid in self.continuity_fallback._confirmed_tracks:
                    del self.continuity_fallback._confirmed_tracks[tid]

        return resurrected_map

    def _check_conflict(self, winning_track_id, official_id, confidence):
        if official_id == "unknown":
            return "unknown", 0.0, "none"
        for tid, cache in self.track_cache.items():
            if tid == winning_track_id:
                continue
            if self.voter.resolve_identity(tid) == official_id:
                # Conflict! Keep the higher confidence one.
                if cache.get("confidence", 0) > confidence:
                    return "unknown", 0.0, "conflict"
        return official_id, confidence, None

    def resolve_person(self, track_id, current_frame_idx, face_crop_bgr, full_bbox, frame_diagonal):
        # LAYER 4: SPEED CACHE
        if track_id in self.track_cache:
            cache_info = self.track_cache[track_id]
            if cache_info["frames_since_check"] < IdentityConfig.CACHE_REFRESH_FRAMES:
                cache_info["frames_since_check"] += 1
                new_conf = max(0.0, cache_info["confidence"] - IdentityConfig.CONFIDENCE_DECAY_PER_FRAME)
                cache_info["confidence"] = new_conf
                
                official_id = self.voter.resolve_identity(track_id)
                official_id, new_conf, conf_meth = self._check_conflict(track_id, official_id, new_conf)
                if conf_meth == "conflict":
                    return official_id, new_conf, conf_meth
                return official_id, new_conf, "cache"

        # LAYER 1: Face
        best_id = "unknown"
        best_conf = 0.0
        method = "face"
        face_found = False
        
        if self.face_app and face_crop_bgr is not None and face_crop_bgr.size > 0:
            faces = self.face_app.get(face_crop_bgr)
            if faces:
                face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
                emb = face.normed_embedding
                for pid, db_emb in self.identities_db.items():
                    sim = cosine_similarity(emb, db_emb)
                    if sim > best_conf:
                        best_conf = sim
                        best_id = pid
                
                if best_conf >= IdentityConfig.FACE_MATCH_THRESH:
                    face_found = True

        # LAYER 2: Spatial Continuity Fallback if Face failed
        if not face_found:
            best_id, best_conf, method = self.continuity_fallback.check_continuity(
                track_id, full_bbox, current_frame_idx, frame_diagonal
            )

        # LAYER 3: VOTING & CONFLICT
        official_id = self.voter.add_vote(track_id, best_id)
        
        # Register confirmed faces into the spatial fallback
        if face_found and official_id == best_id and official_id != "unknown":
            self.continuity_fallback.register_face_confirmed(
                track_id, official_id, float(best_conf), full_bbox, current_frame_idx
            )

        self.track_cache[track_id] = {
            "confidence": float(best_conf),
            "frames_since_check": 0,
            "method": method
        }

        # Conflict Check
        official_id, best_conf, conflict = self._check_conflict(track_id, official_id, best_conf)
        if conflict == "conflict":
            method = "conflict"

        return official_id, best_conf, method
