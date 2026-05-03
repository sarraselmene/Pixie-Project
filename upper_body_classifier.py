"""
Movement Labeling Script — ADHD Behavioral Analysis
=====================================================
Designed for hyperactive children: captures sitting/standing transitions,
fidgeting subtypes, leg shaking, posture instability, and computes a
global ADHD behavioral index per track.

INPUT columns (one row per landmark per frame):
  frame_id, timestamp_sec, track_id, kp_idx,
  x, y,          ← normalized 0-100 relative to bounding box
  conf,
  bx1, by1, bx2, by2,
  desk_y

OUTPUT columns (one row per frame × track):
  frame_id, track_id,
  posture_method, shoulder_width_px, desk_y_px,
  knee_angle_left, knee_angle_right, avg_knee_angle,
  spine_tilt_deg, head_desk_norm, shoulder_desk_norm,
  forward_shift_norm, body_height_norm,
  slouch_score, stand_score, posture, posture_confidence,
  bounce_score, bouncing, bound_score, bounding,
  fidget_score, fidget_type, best_joint_var, fidgeting,
  fidget_lower_var, fidget_hip_var, fidget_wrist_var, fidget_fft_score,
  hand_score, wrist_above_shoulder, wrist_vel_up, hand_raised,
  leg_shake_score, leg_shake_freq_hz, leg_shake,
  posture_shift, sitting_restless,
  standup_detected, standup_speed_px_per_frame, standup_abruptness, abrupt_standup,
  adhd_index, adhd_severity

MEDIAPIPE BlazePose landmark indices (33 pts — auto-detected):
  0 nose   11/12 shoulders   13/14 elbows   15/16 wrists
  23/24 hips   25/26 knees   27/28 ankles

COCO 17-pt fallback (YOLO pose):
  0 nose   5/6 shoulders   7/8 elbows   9/10 wrists
  11/12 hips   13/14 knees   15/16 ankles
"""

import argparse
import sys
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.signal import welch, find_peaks

# ─────────────────────────────────────────────────────────────────────
# GLOBAL CONFIG  (overridable via CLI)
# ─────────────────────────────────────────────────────────────────────
CONF_THRESH  = 0.25   # lower than default → catch partially visible kids
HISTORY      = 45     # ~1.5 s at 30 fps — enough for leg-shake cycle
FPS          = 30

# ── ADHD-tuned thresholds ─────────────────────────────────────────────
# Fidget sensitivity: lower than generic (children move a lot more)
FIDGET_WRIST_THR     = 80.0    # px² variance
FIDGET_JOINT_THR     = 0.008   # normalised joint variance
FIDGET_HIP_THR       = 0.004
FIDGET_FFT_THR       = 0.4
FIDGET_SCORE_THR     = 0.22    # score above this → fidgeting=True

# Leg shake: periodic oscillation of knees/ankles at 3-8 Hz
LEG_SHAKE_FREQ_LO    = 2.5     # Hz
LEG_SHAKE_FREQ_HI    = 9.0     # Hz
LEG_SHAKE_POWER_THR  = 0.6     # PSD power threshold
LEG_SHAKE_SCORE_THR  = 0.30

# Posture shift: posture label changed within last N frames
POSTURE_SHIFT_WINDOW = 20

# Bouncing / bounding (pixel-based, so scale with bbox height)
BOUNCE_THR  = 8.0    # px² detrended nose-y variance
BOUND_THR   = 25.0   # px shoulder vertical range

# ── Stand-up detection (sit → stand, desk-anchored) ──────────────────
# The desk is a fixed reference: when sitting, shoulders are NEAR desk_y
# (small shoulder_desk_norm). When standing, shoulders rise well ABOVE desk.
#
#   shoulder_desk_norm = (desk_y - shoulder_y) / shoulder_width
#   sitting  → ~0.5 – 2.0  (shoulders close to / below desk level)
#   standing → ~2.5 – 6.0  (shoulders high above desk)
#
STANDUP_NORM_SIT_MAX   = 2.2   # norm below this → considered sitting
STANDUP_NORM_STAND_MIN = 2.8   # norm above this → considered standing
STANDUP_CONFIRM_FRAMES = 4     # stay "standing" N frames to confirm transition
STANDUP_LOOKBACK       = 10    # frames before transition to verify "was sitting"
# Speed of shoulder rise in norm-units/frame — above this = abrupt
STANDUP_SPEED_ABRUPT   = 0.18

# ─────────────────────────────────────────────────────────────────────
# LANDMARK MAPS
# ─────────────────────────────────────────────────────────────────────
KP_MEDIAPIPE = dict(
    nose=0,
    left_shoulder=11,  right_shoulder=12,
    left_elbow=13,     right_elbow=14,
    left_wrist=15,     right_wrist=16,
    left_hip=23,       right_hip=24,
    left_knee=25,      right_knee=26,
    left_ankle=27,     right_ankle=28,
)
KP_COCO = dict(
    nose=0,
    left_shoulder=5,   right_shoulder=6,
    left_elbow=7,      right_elbow=8,
    left_wrist=9,      right_wrist=10,
    left_hip=11,       right_hip=12,
    left_knee=13,      right_knee=14,
    left_ankle=15,     right_ankle=16,
)

# ─────────────────────────────────────────────────────────────────────
# GEOMETRY HELPERS
# ─────────────────────────────────────────────────────────────────────

def _xy(kps: dict, name: str, KP: dict):
    """Return absolute pixel (x, y) or None. Converts from 0-100 bbox-norm."""
    idx = KP.get(name)
    if idx is None:
        return None
    k = kps.get(idx)
    if k is None or k[2] < CONF_THRESH:
        return None
    x_n, y_n, _, bx1, by1, bx2, by2 = k
    return float(bx1 + x_n / 100.0 * (bx2 - bx1)), float(by1 + y_n / 100.0 * (by2 - by1))


def angle_3pts(a, b, c) -> float:
    if None in (a, b, c):
        return np.nan
    v1 = np.array(a) - np.array(b)
    v2 = np.array(c) - np.array(b)
    cos = np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1)
    return float(np.degrees(np.arccos(cos)))


def dist(a, b) -> float:
    return float(np.linalg.norm(np.array(a) - np.array(b))) if a and b else np.nan


def safe(v):
    if isinstance(v, float) and np.isnan(v):
        return ""
    return round(v, 4) if isinstance(v, float) else v


# ─────────────────────────────────────────────────────────────────────
# PER-FRAME GEOMETRIC FEATURES
# ─────────────────────────────────────────────────────────────────────

def compute_frame_features(kps: dict, desk_y: float, KP: dict) -> dict:
    g = lambda n: _xy(kps, n, KP)

    ls, rs = g("left_shoulder"),  g("right_shoulder")
    lh, rh = g("left_hip"),       g("right_hip")
    lk, rk = g("left_knee"),      g("right_knee")
    la, ra = g("left_ankle"),     g("right_ankle")
    lw, rw = g("left_wrist"),     g("right_wrist")
    nos     = g("nose")

    f = {}

    # shoulder width
    f["shoulder_width_px"] = dist(ls, rs)
    sw = f["shoulder_width_px"] if not np.isnan(f["shoulder_width_px"]) else 100.0

    # knee angles
    f["knee_angle_left"]  = angle_3pts(lh, lk, la)
    f["knee_angle_right"] = angle_3pts(rh, rk, ra)
    vals = [v for v in [f["knee_angle_left"], f["knee_angle_right"]] if not np.isnan(v)]
    f["avg_knee_angle"] = float(np.mean(vals)) if vals else np.nan

    # spine tilt
    if ls and rs and lh and rh:
        smid = ((ls[0]+rs[0])/2, (ls[1]+rs[1])/2)
        hmid = ((lh[0]+rh[0])/2, (lh[1]+rh[1])/2)
        dx, dy = smid[0]-hmid[0], smid[1]-hmid[1]
        f["spine_tilt_deg"] = float(np.degrees(np.arctan2(abs(dx), abs(dy)+1e-9)))
    else:
        f["spine_tilt_deg"] = np.nan

    # normalised distances to desk
    f["head_desk_norm"]     = (desk_y - nos[1]) / (sw+1e-9) if nos else np.nan
    if ls and rs:
        smid_y = (ls[1]+rs[1])/2
        f["shoulder_desk_norm"] = (desk_y - smid_y) / (sw+1e-9)
        if lh and rh:
            f["forward_shift_norm"] = ((ls[0]+rs[0])/2 - (lh[0]+rh[0])/2) / (sw+1e-9)
        else:
            f["forward_shift_norm"] = np.nan
    else:
        f["shoulder_desk_norm"] = np.nan
        f["forward_shift_norm"] = np.nan

    # body height
    if nos:
        ay = (la[1]+ra[1])/2 if la and ra else (la[1] if la else (ra[1] if ra else None))
        f["body_height_norm"] = abs(ay - nos[1]) / (sw+1e-9) if ay else np.nan
    else:
        f["body_height_norm"] = np.nan

    # ── raw coords for temporal analysis ─────────────────────────────
    f["_lw"]      = lw;   f["_rw"]  = rw
    f["_ls"]      = ls;   f["_rs"]  = rs
    f["_lk"]      = lk;   f["_rk"]  = rk    # knees — for leg shake
    f["_la"]      = la;   f["_ra"]  = ra    # ankles — for leg shake
    f["_nose_y"]  = nos[1] if nos else np.nan
    f["_shldr_y"] = (ls[1]+rs[1])/2 if ls and rs else np.nan
    f["_knee_y_l"]= lk[1] if lk else np.nan  # raw knee pixel y
    f["_knee_y_r"]= rk[1] if rk else np.nan
    f["_ankle_y_l"]= la[1] if la else np.nan
    f["_ankle_y_r"]= ra[1] if ra else np.nan

    return f


# ─────────────────────────────────────────────────────────────────────
# POSTURE CLASSIFIER
# ─────────────────────────────────────────────────────────────────────

def classify_posture(f: dict):
    knee  = f.get("avg_knee_angle",   np.nan)
    spine = f.get("spine_tilt_deg",   np.nan)
    bh    = f.get("body_height_norm", np.nan)
    fwd   = f.get("forward_shift_norm", np.nan)

    # slouch: forward tilt + spine bend
    slouch = 0.0
    if not np.isnan(spine): slouch += np.clip(spine / 25.0, 0, 1) * 0.6
    if not np.isnan(fwd):   slouch += np.clip(abs(fwd) / 0.5, 0, 1) * 0.4

    # standing: legs straight + tall body
    stand = 0.0
    if not np.isnan(knee): stand += np.clip((knee - 80.0) / 100.0, 0, 1) * 0.65
    if not np.isnan(bh):   stand += np.clip((bh   -  3.0) /   4.0, 0, 1) * 0.35

    if not np.isnan(spine) and spine > 40:
        label, conf = "bending",  float(np.clip(0.5 + spine/80.0, 0, 1))
    elif stand > 0.50:
        label, conf = "standing", float(stand)
    else:
        label, conf = "sitting",  float(1.0 - stand)

    return "rule_based", float(slouch), float(stand), label, conf


# ─────────────────────────────────────────────────────────────────────
# TEMPORAL STATE
# ─────────────────────────────────────────────────────────────────────

class TrackState:
    def __init__(self):
        self.hist: deque = deque(maxlen=HISTORY)
        self.posture_hist: deque = deque(maxlen=POSTURE_SHIFT_WINDOW)

    def push(self, f: dict, posture: str):
        self.hist.append(f)
        self.posture_hist.append(posture)

    def _series(self, key) -> np.ndarray:
        out = [h[key] for h in self.hist
               if isinstance(h.get(key), (int, float)) and not np.isnan(h.get(key, np.nan))]
        return np.array(out, dtype=float)

    # ── joint variances ───────────────────────────────────────────────
    def joint_variances(self) -> dict:
        return {k: float(np.var(self._series(k))) if len(self._series(k)) >= 5 else 0.0
                for k in ["head_desk_norm", "shoulder_desk_norm", "avg_knee_angle"]}

    def wrist_variance(self) -> float:
        xs = [h["_lw"][0] for h in self.hist if h.get("_lw")] + \
             [h["_rw"][0] for h in self.hist if h.get("_rw")]
        return float(np.var(xs)) if len(xs) >= 5 else 0.0

    def hip_variance(self) -> float:
        s = self._series("shoulder_desk_norm")
        return float(np.var(s)) if len(s) >= 5 else 0.0

    # ── FFT: high-frequency oscillation ──────────────────────────────
    def fft_score(self) -> float:
        s = self._series("_nose_y")
        if len(s) < 16:
            return 0.0
        freqs, psd = welch(s, fs=FPS, nperseg=min(16, len(s)))
        return float(np.sum(psd[freqs > 1.0]))

    # ── LEG SHAKE ────────────────────────────────────────────────────
    def leg_shake_analysis(self) -> dict:
        """
        Detect rhythmic leg oscillation (typical ADHD 'bouncing knee').
        Uses FFT on vertical pixel position of knees and ankles.
        Returns score, dominant frequency, and boolean flag.
        """
        # combine all available lower-body y-series
        series_candidates = {}
        for key in ("_knee_y_l", "_knee_y_r", "_ankle_y_l", "_ankle_y_r"):
            s = self._series(key)
            if len(s) >= 16:
                series_candidates[key] = s

        if not series_candidates:
            return {"leg_shake_score": 0.0, "leg_shake_freq_hz": 0.0, "leg_shake": False}

        best_score = 0.0
        best_freq  = 0.0

        for key, s in series_candidates.items():
            # detrend to remove slow drift
            t = np.arange(len(s))
            s_dt = s - np.poly1d(np.polyfit(t, s, 1))(t)

            n_seg = min(len(s_dt), 32)
            freqs, psd = welch(s_dt, fs=FPS, nperseg=n_seg)

            # look only in the leg-shake band
            band = (freqs >= LEG_SHAKE_FREQ_LO) & (freqs <= LEG_SHAKE_FREQ_HI)
            if not band.any():
                continue

            band_power   = float(np.sum(psd[band]))
            total_power  = float(np.sum(psd)) + 1e-9
            relative_pwr = band_power / total_power

            # dominant frequency in band
            dom_idx  = np.argmax(psd[band])
            dom_freq = float(freqs[band][dom_idx])

            score = float(np.clip(relative_pwr * (band_power / LEG_SHAKE_POWER_THR), 0, 1))
            if score > best_score:
                best_score = score
                best_freq  = dom_freq

        return {
            "leg_shake_score":   round(best_score, 4),
            "leg_shake_freq_hz": round(best_freq,  2),
            "leg_shake":         bool(best_score > LEG_SHAKE_SCORE_THR),
        }

    # ── bounce & bound ────────────────────────────────────────────────
    def bounce_score(self) -> float:
        s = self._series("_nose_y")
        if len(s) < 5:
            return 0.0
        t = np.arange(len(s))
        return float(np.var(s - np.poly1d(np.polyfit(t, s, 1))(t)))

    def bound_score(self) -> float:
        s = self._series("_shldr_y")
        return float(np.ptp(s)) if len(s) >= 5 else 0.0

    # ── wrist upward velocity ─────────────────────────────────────────
    def wrist_vel_up(self) -> float:
        hist_l = list(self.hist)
        vels   = []
        for i in range(1, len(hist_l)):
            for side in ("_lw", "_rw"):
                p, c = hist_l[i-1].get(side), hist_l[i].get(side)
                if p and c:
                    vels.append(p[1] - c[1])
        return float(np.mean(vels)) if vels else 0.0

    # ── abrupt stand-up detection (desk-anchored) ────────────────────
    def standup_analysis(self) -> dict:
        """
        Detects a sit→stand transition using shoulder_desk_norm as the
        primary signal (anchored to the fixed desk surface).

        Logic:
          1. Collect shoulder_desk_norm series from history.
          2. Find the most recent frame where norm crossed from below
             STANDUP_NORM_SIT_MAX to above STANDUP_NORM_STAND_MIN.
          3. Measure the speed of that rise (norm units / frame).
          4. Confirm the child was sitting in the STANDUP_LOOKBACK window
             before the crossing.
          5. Flag abrupt_standup if speed > STANDUP_SPEED_ABRUPT.

        Returns:
          standup_detected          bool  – a sit→stand event occurred recently
          standup_speed_px_per_frame float – rise rate (norm/frame)
          standup_abruptness        float – 0-1 abruptness score
          abrupt_standup            bool  – fast enough to be flagged
        """
        s = self._series("shoulder_desk_norm")
        null = {
            "standup_detected":           False,
            "standup_speed_px_per_frame":  0.0,
            "standup_abruptness":          0.0,
            "abrupt_standup":              False,
        }
        if len(s) < STANDUP_CONFIRM_FRAMES + 2:
            return null

        # Find crossing: last frame where norm was low (sitting) and then rose
        n = len(s)
        transition_frame = None  # index in s[] where the rise starts

        for i in range(n - STANDUP_CONFIRM_FRAMES, 0, -1):
            before = s[i - 1]
            window_after = s[i : i + STANDUP_CONFIRM_FRAMES]
            # check: was below sit threshold, then all confirm frames above stand threshold
            if before < STANDUP_NORM_SIT_MAX and np.all(window_after > STANDUP_NORM_STAND_MIN):
                transition_frame = i
                break

        if transition_frame is None:
            return null

        # verify "was sitting" in lookback before transition
        lookback_start = max(0, transition_frame - STANDUP_LOOKBACK)
        lookback_vals  = s[lookback_start:transition_frame]
        if len(lookback_vals) == 0 or np.mean(lookback_vals) > STANDUP_NORM_SIT_MAX:
            return null  # wasn't clearly sitting before

        # speed: how many norm units did shoulders rise per frame during transition
        rise_window = min(STANDUP_CONFIRM_FRAMES + 2, n - transition_frame)
        delta_norm  = float(np.mean(s[transition_frame : transition_frame + rise_window]) - s[transition_frame - 1])
        speed       = float(delta_norm / max(rise_window, 1))

        abruptness  = float(np.clip(speed / STANDUP_SPEED_ABRUPT, 0, 1))

        return {
            "standup_detected":            True,
            "standup_speed_px_per_frame":  round(speed,      4),
            "standup_abruptness":          round(abruptness, 4),
            "abrupt_standup":              bool(speed > STANDUP_SPEED_ABRUPT),
        }

    # ── posture shift ─────────────────────────────────────────────────
    def posture_shift(self) -> bool:
        """True if posture label changed at least once in last POSTURE_SHIFT_WINDOW frames."""
        if len(self.posture_hist) < 2:
            return False
        return len(set(self.posture_hist)) > 1

    # ── sitting restless ─────────────────────────────────────────────
    def sitting_restless(self, posture: str, fidgeting: bool, leg_shake: bool) -> bool:
        """Child is sitting but clearly agitated (fidgeting or leg shake)."""
        return posture == "sitting" and (fidgeting or leg_shake)


# ─────────────────────────────────────────────────────────────────────
# LABEL CLASSIFIERS
# ─────────────────────────────────────────────────────────────────────

def classify_motion(state: TrackState) -> dict:
    bs  = state.bounce_score()
    bnd = state.bound_score()
    return {
        "bounce_score": round(bs,  4),
        "bouncing":     bool(bs  > BOUNCE_THR),
        "bound_score":  round(bnd, 2),
        "bounding":     bool(bnd > BOUND_THR),
    }


def classify_fidget(state: TrackState) -> dict:
    jv      = state.joint_variances()
    wv      = state.wrist_variance()
    hv      = state.hip_variance()
    fft     = state.fft_score()
    best_jv = max(jv.values()) if jv else 0.0

    score = float(np.clip(
        0.30 * np.clip(wv      / (FIDGET_WRIST_THR * 3), 0, 1) +
        0.25 * np.clip(best_jv /  FIDGET_JOINT_THR,      0, 1) +
        0.25 * np.clip(hv      / (FIDGET_HIP_THR * 2),   0, 1) +
        0.20 * np.clip(fft     /  FIDGET_FFT_THR,        0, 1),
        0, 1
    ))

    # pick most prominent fidget subtype
    if   wv      > FIDGET_WRIST_THR:                        ftype = "wrist_wiggle"
    elif hv      > FIDGET_HIP_THR:                          ftype = "hip_shift"
    elif jv.get("head_desk_norm", 0)    > FIDGET_JOINT_THR: ftype = "head_bob"
    elif jv.get("shoulder_desk_norm",0) > FIDGET_JOINT_THR: ftype = "body_sway"
    else:                                                    ftype = "none"

    return {
        "fidget_score":     round(score, 4),
        "fidget_type":      ftype,
        "best_joint_var":   round(best_jv, 6),
        "fidgeting":        bool(score > FIDGET_SCORE_THR),
        "fidget_lower_var": round(jv.get("avg_knee_angle", 0.0), 6),
        "fidget_hip_var":   round(hv, 6),
        "fidget_wrist_var": round(wv, 4),
        "fidget_fft_score": round(fft, 6),
    }


def classify_hand(f: dict, state: TrackState) -> dict:
    ls, rs = f.get("_ls"), f.get("_rs")
    lw, rw = f.get("_lw"), f.get("_rw")
    above  = (ls and lw and lw[1] < ls[1]) or (rs and rw and rw[1] < rs[1])
    wvu    = state.wrist_vel_up()
    score  = (0.65 if above else 0.0) + float(np.clip(wvu / 8.0, 0, 0.35))
    return {
        "hand_score":           round(score, 4),
        "wrist_above_shoulder": bool(above),
        "wrist_vel_up":         round(wvu, 4),
        "hand_raised":          bool(score > 0.5),
    }


# ─────────────────────────────────────────────────────────────────────
# ADHD BEHAVIORAL INDEX
# ─────────────────────────────────────────────────────────────────────

def compute_adhd_index(
    fidgeting:       bool,
    fidget_score:    float,
    leg_shake:       bool,
    leg_shake_score: float,
    bouncing:        bool,
    bounding:        bool,
    posture_shift:   bool,
    sitting_restless:bool,
    hand_raised:     bool,
    slouch_score:    float,
    abrupt_standup:  bool,
) -> dict:
    """
    Weighted composite score [0-1] of hyperactivity-related behaviours.
    Weights are grounded in ADHD motor symptom literature:
      - Fidgeting / leg shake:  primary hyperactivity markers
      - Abrupt stand-up:        strong impulsivity / hyperactivity marker
      - Posture instability:    secondary marker
      - Bounding / bouncing:    gross motor restlessness
      - Hand raising:           impulsive responsiveness (milder)

    Severity bands:
      < 0.20  → calm
      0.20-0.40 → mild agitation
      0.40-0.60 → moderate hyperactivity
      > 0.60  → high hyperactivity
    """
    score = (
        0.25 * float(fidget_score)      +   # continuous fidget signal
        0.22 * float(leg_shake_score)   +   # continuous leg shake signal
        0.18 * float(abrupt_standup)    +   # impulsive sit→stand transition
        0.13 * float(posture_shift)     +   # posture instability
        0.10 * float(bouncing)          +
        0.07 * float(bounding)          +
        0.05 * float(sitting_restless)  +
        0.00 * float(hand_raised)       +
        0.00 * float(slouch_score)
    )
    score = float(np.clip(score, 0, 1))

    if   score < 0.20: severity = "calm"
    elif score < 0.40: severity = "mild"
    elif score < 0.60: severity = "moderate"
    else:              severity = "high"

    return {
        "adhd_index":    round(score, 4),
        "adhd_severity": severity,
    }


# ─────────────────────────────────────────────────────────────────────
# OUTPUT SCHEMAS
# ─────────────────────────────────────────────────────────────────────

# CSV 1 — full frame-level detail (one row per frame × track)
DETAIL_COLS = [
    "frame_id", "track_id",
    "posture_method", "shoulder_width_px", "desk_y_px",
    "knee_angle_left", "knee_angle_right", "avg_knee_angle",
    "spine_tilt_deg", "head_desk_norm", "shoulder_desk_norm",
    "forward_shift_norm", "body_height_norm",
    "slouch_score", "stand_score", "posture", "posture_confidence",
    "bounce_score", "bouncing", "bound_score", "bounding",
    "fidget_score", "fidget_type", "best_joint_var", "fidgeting",
    "fidget_lower_var", "fidget_hip_var", "fidget_wrist_var", "fidget_fft_score",
    "hand_score", "wrist_above_shoulder", "wrist_vel_up", "hand_raised",
    "leg_shake_score", "leg_shake_freq_hz", "leg_shake",
    "standup_detected", "standup_speed_px_per_frame", "standup_abruptness", "abrupt_standup",
    "posture_shift", "sitting_restless",
    "adhd_index", "adhd_severity",
]

# CSV 2 — compact behavioural segments (one row per continuous behaviour episode)
SEGMENT_COLS = [
    "track_id",
    "behaviour",           # dominant behaviour label for this segment
    "start_frame",
    "end_frame",
    "duration_frames",
    "duration_sec",
    "confidence_avg",      # mean posture_confidence over segment
    "adhd_index_avg",      # mean adhd_index over segment
    "adhd_severity",       # most frequent severity in segment
    "fidget_score_avg",    # mean fidget_score
    "fidgeting_pct",       # % frames flagged as fidgeting
    "leg_shake_pct",       # % frames with leg shake
    "leg_shake_freq_avg",  # mean dominant leg shake frequency (Hz)
    "hand_raised_pct",     # % frames with hand raised
    "bouncing_pct",
    "sitting_restless_pct",
    "posture_shift_pct",
    "abrupt_standup_count",# number of abrupt stand-up events in segment
    "slouch_score_avg",
    "spine_tilt_avg",
    "avg_knee_angle_avg",
]


# ─────────────────────────────────────────────────────────────────────
# SEGMENT BUILDER  (for CSV 2)
# ─────────────────────────────────────────────────────────────────────

def _dominant_behaviour(row: pd.Series) -> str:
    """
    Map a frame's labels to a single human-readable behaviour token.
    Priority order reflects clinical salience for ADHD observation.
    """
    if row.get("abrupt_standup"):
        return "abrupt_standup"
    if row.get("leg_shake"):
        return "leg_shaking"
    if row.get("sitting_restless"):
        return "sitting_restless"
    if row.get("fidgeting"):
        return f"fidgeting_{row.get('fidget_type','')}" if row.get("fidget_type","none") != "none" else "fidgeting"
    if row.get("hand_raised"):
        return "hand_raised"
    if row.get("bouncing"):
        return "bouncing"
    if row.get("bounding"):
        return "bounding"
    # fall back to posture
    return str(row.get("posture", "unknown"))


def build_segments(detail_df: pd.DataFrame, fps: int) -> pd.DataFrame:
    """
    Collapse the per-frame detail into continuous behaviour segments.

    A new segment starts whenever the dominant_behaviour label changes
    for a given track, OR after a gap of more than MIN_SEG_GAP frames
    (handles tracking dropouts).

    Each segment row aggregates the numeric signals over its duration.
    """
    MIN_SEG_GAP = 5   # frames — gap larger than this → new segment

    # attach dominant behaviour to every row
    detail_df = detail_df.copy()
    detail_df["_behaviour"] = detail_df.apply(_dominant_behaviour, axis=1)

    seg_records = []

    for track_id, grp in detail_df.groupby("track_id"):
        grp = grp.sort_values("frame_id").reset_index(drop=True)
        frames = grp["frame_id"].tolist()

        # find segment boundaries: label change OR frame gap
        boundaries = [0]
        for i in range(1, len(grp)):
            label_changed = grp.loc[i, "_behaviour"] != grp.loc[i-1, "_behaviour"]
            frame_gap     = frames[i] - frames[i-1] > MIN_SEG_GAP
            if label_changed or frame_gap:
                boundaries.append(i)
        boundaries.append(len(grp))

        for seg_idx in range(len(boundaries) - 1):
            s_start = boundaries[seg_idx]
            s_end   = boundaries[seg_idx + 1]
            seg     = grp.iloc[s_start:s_end]

            if len(seg) == 0:
                continue

            start_frame = int(seg["frame_id"].iloc[0])
            end_frame   = int(seg["frame_id"].iloc[-1])
            dur_frames  = end_frame - start_frame + 1
            dur_sec     = round(dur_frames / fps, 3)

            # dominant behaviour = most frequent label in window
            behaviour = seg["_behaviour"].value_counts().idxmax()

            # dominant adhd_severity
            adhd_sev = seg["adhd_severity"].value_counts().idxmax() \
                       if "adhd_severity" in seg.columns else ""

            def avg(col):
                if col not in seg.columns:
                    return ""
                vals = pd.to_numeric(seg[col], errors="coerce").dropna()
                return round(float(vals.mean()), 4) if len(vals) > 0 else ""

            def pct(col):
                if col not in seg.columns:
                    return ""
                vals = seg[col]
                # booleans or 0/1
                numeric = pd.to_numeric(vals, errors="coerce").fillna(0)
                return round(float(numeric.mean() * 100), 1)

            seg_records.append({
                "track_id":             track_id,
                "behaviour":            behaviour,
                "start_frame":          start_frame,
                "end_frame":            end_frame,
                "duration_frames":      dur_frames,
                "duration_sec":         dur_sec,
                "confidence_avg":       avg("posture_confidence"),
                "adhd_index_avg":       avg("adhd_index"),
                "adhd_severity":        adhd_sev,
                "fidget_score_avg":     avg("fidget_score"),
                "fidgeting_pct":        pct("fidgeting"),
                "leg_shake_pct":        pct("leg_shake"),
                "leg_shake_freq_avg":   avg("leg_shake_freq_hz"),
                "hand_raised_pct":      pct("hand_raised"),
                "bouncing_pct":         pct("bouncing"),
                "sitting_restless_pct": pct("sitting_restless"),
                "posture_shift_pct":    pct("posture_shift"),
                "abrupt_standup_count": int(seg["abrupt_standup"].sum()) \
                                        if "abrupt_standup" in seg.columns else 0,
                "slouch_score_avg":     avg("slouch_score"),
                "spine_tilt_avg":       avg("spine_tilt_deg"),
                "avg_knee_angle_avg":   avg("avg_knee_angle"),
            })

    seg_df = pd.DataFrame(seg_records, columns=SEGMENT_COLS)
    return seg_df


# ─────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────

def process(input_csv: str, output_detail: str, output_segments: str) -> None:
    print(f"[INFO] Reading '{input_csv}' …")
    raw = pd.read_csv(input_csv)

    required = {
        "frame_id", "track_id", "kp_idx",
        "x", "y", "conf",
        "bx1", "by1", "bx2", "by2",
        "desk_y",
    }
    missing = required - set(raw.columns)
    if missing:
        sys.exit(f"[ERROR] Missing columns: {missing}")

    print(f"[INFO] {len(raw):,} rows | "
          f"{raw['frame_id'].nunique()} frames | "
          f"{raw['track_id'].nunique()} tracks")

    # auto-detect skeleton type
    max_lm  = int(raw["kp_idx"].max())
    sk_name = "mediapipe" if max_lm > 16 else "coco"
    KP      = KP_MEDIAPIPE if sk_name == "mediapipe" else KP_COCO
    print(f"[INFO] Skeleton: {sk_name.upper()} (max kp_idx={max_lm})")

    # build lookup: (frame_id, track_id) → {kp_idx: (x,y,vis,bx1,by1,bx2,by2)}
    kps_map  = defaultdict(dict)
    desk_map = {}
    for _, row in raw.iterrows():
        key = (int(row["frame_id"]), int(row["track_id"]))
        kps_map[key][int(row["kp_idx"])] = (
            float(row["x"]), float(row["y"]), float(row["conf"]),
            float(row["bx1"]), float(row["by1"]),
            float(row["bx2"]), float(row["by2"]),
        )
        desk_map[key] = float(row["desk_y"])

    keys_sorted  = sorted(kps_map.keys())
    track_states = defaultdict(TrackState)
    records      = []

    for i, (frame_id, track_id) in enumerate(keys_sorted):
        if i % 300 == 0:
            print(f"  … {i}/{len(keys_sorted)} (frame {frame_id})", end="\r", flush=True)

        kps    = kps_map[(frame_id, track_id)]
        desk_y = desk_map[(frame_id, track_id)]

        f                              = compute_frame_features(kps, desk_y, KP)
        pm, slouch, stand, posture, pc = classify_posture(f)

        state = track_states[track_id]
        state.push(f, posture)

        motion   = classify_motion(state)
        fidget   = classify_fidget(state)
        hand     = classify_hand(f, state)
        leg_shk  = state.leg_shake_analysis()
        standup  = state.standup_analysis()
        p_shift  = state.posture_shift()
        sit_rest = state.sitting_restless(posture, fidget["fidgeting"], leg_shk["leg_shake"])

        adhd = compute_adhd_index(
            fidgeting        = fidget["fidgeting"],
            fidget_score     = fidget["fidget_score"],
            leg_shake        = leg_shk["leg_shake"],
            leg_shake_score  = leg_shk["leg_shake_score"],
            bouncing         = motion["bouncing"],
            bounding         = motion["bounding"],
            posture_shift    = p_shift,
            sitting_restless = sit_rest,
            hand_raised      = hand["hand_raised"],
            slouch_score     = slouch,
            abrupt_standup   = standup["abrupt_standup"],
        )

        records.append({
            "frame_id":            frame_id,
            "track_id":            track_id,
            "posture_method":      pm,
            "shoulder_width_px":   safe(f["shoulder_width_px"]),
            "desk_y_px":           round(desk_y, 2),
            "knee_angle_left":     safe(f["knee_angle_left"]),
            "knee_angle_right":    safe(f["knee_angle_right"]),
            "avg_knee_angle":      safe(f["avg_knee_angle"]),
            "spine_tilt_deg":      safe(f["spine_tilt_deg"]),
            "head_desk_norm":      safe(f["head_desk_norm"]),
            "shoulder_desk_norm":  safe(f["shoulder_desk_norm"]),
            "forward_shift_norm":  safe(f["forward_shift_norm"]),
            "body_height_norm":    safe(f["body_height_norm"]),
            "slouch_score":        round(slouch, 4),
            "stand_score":         round(stand,  4),
            "posture":             posture,
            "posture_confidence":  round(pc, 4),
            **motion,
            **fidget,
            **hand,
            **leg_shk,
            **standup,
            "posture_shift":       bool(p_shift),
            "sitting_restless":    bool(sit_rest),
            **adhd,
        })

    # ── CSV 1 : frame-level detail ────────────────────────────────────
    print(f"\n[INFO] Writing detail CSV ({len(records):,} rows) → '{output_detail}' …")
    detail_df = pd.DataFrame(records, columns=DETAIL_COLS)
    detail_df.to_csv(output_detail, index=False)

    # ── CSV 2 : behaviour segments ────────────────────────────────────
    print(f"[INFO] Building behaviour segments …")
    seg_df = build_segments(detail_df, FPS)
    print(f"[INFO] Writing segment CSV ({len(seg_df):,} segments) → '{output_segments}' …")
    seg_df.to_csv(output_segments, index=False)
    print("[INFO] Done.\n")

    # ── CONSOLE REPORT ────────────────────────────────────────────────
    print("═"*62)
    print("  ADHD BEHAVIORAL ANALYSIS — SUMMARY")
    print("═"*62)

    for col in [
        "posture", "adhd_severity", "fidget_type",
        "fidgeting", "leg_shake", "abrupt_standup",
        "sitting_restless", "posture_shift",
        "bouncing", "bounding", "hand_raised",
    ]:
        if col not in detail_df.columns:
            continue
        vc  = detail_df[col].value_counts()
        pct = (vc / len(detail_df) * 100).round(1)
        print(f"\n  {col}:")
        for label, count in vc.items():
            bar = "█" * int(pct[label] / 2)
            print(f"    {str(label):<25} {count:>6}  ({pct[label]:>5}%)  {bar}")

    print("\n  ── PER-TRACK ADHD PROFILE ──────────────────────────────")
    for tid, grp in detail_df.groupby("track_id"):
        mean_idx    = grp["adhd_index"].mean()
        top_sev     = grp["adhd_severity"].value_counts().idxmax()
        top_posture = grp["posture"].value_counts().idxmax()
        n_segs      = len(seg_df[seg_df["track_id"] == tid])
        print(
            f"\n  Track {tid}:"
            f"\n    ADHD index (mean)  = {mean_idx:.3f}  → {top_sev}"
            f"\n    Dominant posture   = {top_posture}"
            f"\n    Leg shaking        = {grp['leg_shake'].mean()*100:.1f}%"
            f"\n    Fidgeting          = {grp['fidgeting'].mean()*100:.1f}%"
            f"\n    Sitting restless   = {grp['sitting_restless'].mean()*100:.1f}%"
            f"\n    Posture shifts     = {grp['posture_shift'].mean()*100:.1f}%"
            f"\n    Abrupt stand-ups   = {int(grp['abrupt_standup'].sum())} events"
            f"\n    Behaviour segments = {n_segs}"
        )

    print("\n  ── TOP BEHAVIOUR SEGMENTS ──────────────────────────────")
    top_segs = seg_df.sort_values("adhd_index_avg", ascending=False).head(10)
    print(f"  {'track':>5}  {'behaviour':<25}  {'start':>6}  {'end':>6}  "
          f"{'dur_s':>6}  {'adhd':>6}  {'fidg%':>6}  {'leg%':>6}")
    print("  " + "─"*72)
    for _, s in top_segs.iterrows():
        print(f"  {int(s['track_id']):>5}  {str(s['behaviour']):<25}  "
              f"{int(s['start_frame']):>6}  {int(s['end_frame']):>6}  "
              f"{s['duration_sec']:>6.1f}  "
              f"{s['adhd_index_avg']:>6.3f}  "
              f"{s['fidgeting_pct']:>6.1f}  "
              f"{s['leg_shake_pct']:>6.1f}")

    print("\n" + "═"*62)
    print("  NOTE: Observational only — not a clinical diagnosis tool.")
    print("═"*62 + "\n")


# ─────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    ap = argparse.ArgumentParser(
        description="ADHD-focused movement labeling — outputs 2 CSV files.")
    ap.add_argument("input",
                    help="Keypoints CSV path")
    ap.add_argument("output_detail",
                    help="Output path for frame-level detail CSV  (e.g. labels_detail.csv)")
    ap.add_argument("output_segments",
                    nargs="?",
                    default=None,
                    help="Output path for behaviour-segment CSV   (default: <output_detail stem>_segments.csv)")
    ap.add_argument("--fps",     type=int,   default=30,   help="Video FPS (default 30)")
    ap.add_argument("--history", type=int,   default=45,   help="Temporal window in frames (default 45)")
    ap.add_argument("--conf",    type=float, default=0.25, help="Min landmark conf (default 0.25)")
    args = ap.parse_args()

    # auto-derive segment path if not given
    if args.output_segments is None:
        base, ext = os.path.splitext(args.output_detail)
        args.output_segments = f"{base}_segments{ext}"

    FPS         = args.fps
    HISTORY     = args.history
    CONF_THRESH = args.conf

    process(args.input, args.output_detail, args.output_segments)
