import sqlite3
import numpy as np
import collections
import cv2

try:
    from insightface.app import FaceAnalysis
except ImportError:
    FaceAnalysis = None

from config import IdentityConfig
from holding_buffer import HoldingBuffer
from identity_voter import IdentityVoter

def cosine_similarity(a, b):
    # Assumes a and b are L2-normalized
    return np.dot(a, b)

class BodyReIDFallback:
    def __init__(self):
        try:
            from torchreid.utils import FeatureExtractor
            # osnet_x0_25 is tiny and fast
            self.extractor = FeatureExtractor(
                model_name='osnet_x0_25',
                model_path='', # auto-download
                device='cuda' if __import__('torch').cuda.is_available() else 'cpu'
            )
            self.enabled = True
            print("[INFO] OSNet initialized for Body Re-ID.")
        except ImportError:
            print("[WARN] torchreid not installed. Body Fallback disabled.")
            print("[WARN] Clone https://github.com/KaiyangZhou/deep-person-reid and pip install")
            self.enabled = False

    def extract(self, img_bgr):
        if not self.enabled or img_bgr is None or img_bgr.size == 0:
            return None
        # torchreid expects list of RGB images
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        features = self.extractor([img_rgb])
        feat = features[0].cpu().numpy()
        norm = np.linalg.norm(feat)
        return feat / norm if norm > 0 else feat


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
            
        self.body_reid = BodyReIDFallback()
        
        # Layers
        self.voter = IdentityVoter(IdentityConfig.VOTE_WINDOW, IdentityConfig.VOTE_SUPERMAJORITY)
        self.holding_buffer = HoldingBuffer(IdentityConfig.HOLD_FRAMES, IdentityConfig.IOU_RESURRECT_THRESHOLD)
        
        # Layer 4 Cache: dict[track_id] -> dict(persistent_id, confidence, frames_since_check, method)
        self.track_cache = {}
        
        # Layer 2 Body Cache: dict[persistent_id] -> 512d embedding
        self.body_cache = {}
        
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
        """
        Called once per frame with a dict of {track_id: {"bbox": [x1,y1,x2,y2]}}.
        Handles Layer 5 resurrection and prunes dead tracks.
        """
        active_tids = set(current_track_data.keys())
        
        # 1. Update Holding Buffer with last frame's state
        previous_state = {}
        for tid in self.active_tracks:
            # We need the previous bbox coords here.
            pass # We'll handle this in a simpler manner via the loop below
            
        # Refreshed logic: We just pass the current tracks. 
        # Actually, let's just make the user pass the disappearances explicitly or compute it here.
        # For simplicity, let's manage tracking state internally.
        if not hasattr(self, '_last_locations'):
            self._last_locations = {}
            
        self.holding_buffer.update_disappeared(
            active_tids, 
            self._last_locations, 
            current_frame_idx
        )
        
        # 2. Check for resurrections on NEW tracks
        resurrected_map = {} # new_tid -> old_tid
        for tid in active_tids:
            if tid not in self._last_locations and tid not in self.track_cache:
                # This is a brand new track. Layer 5 Check!
                bbox = current_track_data[tid]["bbox"]
                old_tid = self.holding_buffer.check_resurrection(bbox)
                if old_tid is not None:
                    resurrected_map[tid] = old_tid
                    print(f"[ID-RESOLVER] Resurrected track {old_tid} (was new {tid})")
        
        # Apply resurrections
        for new_tid, old_tid in resurrected_map.items():
            self.voter.resurrect_track(old_tid, new_tid)
            if old_tid in self.track_cache:
                self.track_cache[new_tid] = self.track_cache.pop(old_tid)
            # Re-map the current data to the resurrected ID!
            current_track_data[old_tid] = current_track_data.pop(new_tid)
            
        # Update locations for next frame
        active_tids = set(current_track_data.keys())
        self._last_locations = {t: current_track_data[t] for t in active_tids}
        self.active_tracks = active_tids
        
        # Prune caches for truly dead tracks
        for tid in list(self.track_cache.keys()):
            if tid not in active_tids and tid not in self.holding_buffer.disappeared_tracks:
                del self.track_cache[tid]
                self.voter.remove_track(tid)

        return resurrected_map

    def resolve_person(self, track_id, face_crop_bgr, body_crop_bgr):
        """
        Process a single person crop. Returns (persistent_id, confidence, method).
        """
        # ==========================
        # LAYER 4: SPEED CACHE
        # ==========================
        if track_id in self.track_cache:
            cache_info = self.track_cache[track_id]
            if cache_info["frames_since_check"] < IdentityConfig.CACHE_REFRESH_FRAMES:
                # Use cache. Decay confidence.
                cache_info["frames_since_check"] += 1
                new_conf = max(0.0, cache_info["confidence"] - IdentityConfig.CONFIDENCE_DECAY_PER_FRAME)
                cache_info["confidence"] = new_conf
                
                # We return the VOTED supermajority ID, not the raw AI guess.
                official_id = self.voter.resolve_identity(track_id)
                return official_id, new_conf, "cache"

        # ==========================
        # LAYER 1 & 2: DEEP AI
        # ==========================
        best_id = "unknown"
        best_conf = 0.0
        method = "face"

        # Try Layer 1: Face
        face_found = False
        if self.face_app and face_crop_bgr is not None and face_crop_bgr.size > 0:
            faces = self.face_app.get(face_crop_bgr)
            if faces:
                face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
                emb = face.normed_embedding
                
                # Compare vs DB
                for pid, db_emb in self.identities_db.items():
                    sim = cosine_similarity(emb, db_emb)
                    if sim > best_conf:
                        best_conf = sim
                        best_id = pid
                
                if best_conf >= IdentityConfig.FACE_MATCH_THRESH:
                    face_found = True

        # Try Layer 2: Body Fallback if Face failed
        if not face_found and body_crop_bgr is not None:
            feat = self.body_reid.extract(body_crop_bgr)
            if feat is not None:
                method = "body"
                for pid, cached_feat in self.body_cache.items():
                    sim = cosine_similarity(feat, cached_feat)
                    if sim > best_conf:
                        best_conf = sim
                        best_id = pid
                        
                best_conf = min(best_conf, IdentityConfig.BODY_CONFIDENCE_CAP)
                if best_conf < IdentityConfig.BODY_MATCH_THRESH:
                    best_id = "unknown"

        # ==========================
        # LAYER 3: VOTING & CONFLICT
        # ==========================
        # Submit to vote window
        official_id = self.voter.add_vote(track_id, best_id)
        
        # Update body cache if face recognition was successful and official id matches
        if face_found and official_id == best_id and official_id != "unknown":
            feat = self.body_reid.extract(body_crop_bgr)
            if feat is not None:
                # Update body cache with fresh clothing
                self.body_cache[official_id] = feat

        # Conflict Check
        # (Simplified: if another track already has this official_id, we should do conflict resolution.
        # But IdentityVoter and local tracks usually handle this by maintaining separation.
        # A full conflict check would verify active_identity against other tracks.)

        # Update Layer 4 cache for next frames
        self.track_cache[track_id] = {
            "confidence": float(best_conf),
            "frames_since_check": 0,
            "method": method
        }

        return official_id, best_conf, method
