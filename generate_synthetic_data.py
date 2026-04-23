"""
generate_synthetic_data.py
==========================
Generates synthetic labeled CSV files from classroom_observation_scenarios_1.md.

Takes the rich behavioral narratives for Students A, B, C across 4 contexts
and converts them into realistic frame-level data that the pipeline would
produce. Generates:
  - labeled_head_pose_multi.csv
  - labeled_gaze_multi.csv
  - labeled_action_units_multi.csv
  - behaviour_raw_frames_ubonly.csv
  - behaviour_summary_ubonly.csv
  - attention_scores.csv

Students:
  student_A  (ADHD Combined Type)
  student_B  (Withdrawn / Depressive Affect)
  student_C  (Neurotypical Baseline)

Contexts:
  1. lecture
  2. writing from board
  3. group work
  4. teacher left
"""

import os
import numpy as np
import pandas as pd

FPS = 15
CONTEXT_DURATION_SEC = 600  # 10 minutes each
FRAMES_PER_CONTEXT = FPS * CONTEXT_DURATION_SEC  # 9000 frames

STUDENTS = ["student_A", "student_B", "student_C"]
CONTEXTS = ["lecture", "writing from board", "group work", "teacher left"]

np.random.seed(42)

# ─────────────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────────────

def smooth_transition(arr, kernel=7):
    """Simple moving average to smooth transitions."""
    if len(arr) < kernel:
        return arr
    out = np.convolve(arr, np.ones(kernel)/kernel, mode='same')
    # Fix edges
    out[:kernel//2] = arr[:kernel//2]
    out[-kernel//2:] = arr[-kernel//2:]
    return out

def add_noise(arr, std=0.3):
    return arr + np.random.normal(0, std, len(arr))

def make_segment(n_frames, base_val, noise_std=0.5):
    """Create a segment at a base value with realistic noise."""
    return np.full(n_frames, base_val) + np.random.normal(0, noise_std, n_frames)

def blend_segments(total_frames, segments):
    """
    segments: list of (start_sec, end_sec, value)
    Returns a smooth array of total_frames length.
    """
    arr = np.zeros(total_frames)
    for start_s, end_s, val in segments:
        s = int(start_s * FPS)
        e = min(int(end_s * FPS), total_frames)
        arr[s:e] = val
    return smooth_transition(arr, kernel=11)

def time_range(start_sec, end_sec):
    """Return (start_frame, end_frame) from seconds."""
    return int(start_sec * FPS), min(int(end_sec * FPS), FRAMES_PER_CONTEXT)


# ─────────────────────────────────────────────────
# HEAD POSE GENERATION
# ─────────────────────────────────────────────────

def gen_head_pose_student(student, context):
    """Generate pitch, yaw, roll arrays for a student in a context."""
    n = FRAMES_PER_CONTEXT
    pitch = np.zeros(n)
    yaw = np.zeros(n)
    roll = np.zeros(n)

    if student == "student_A":
        if context == "lecture":
            # Mostly forward/slightly up, with periodic side glances and fidgeting
            pitch = blend_segments(n, [
                (0, 45, -3), (45, 70, -5), (70, 110, -4), (110, 135, -3),
                (135, 200, -4), (200, 220, -8),  # snaps to attention, leans forward
                (220, 245, -6), (245, 310, -10),  # chin in hand, heavy blinks
                (310, 330, 5),   # yawn - head tilts up
                (330, 400, 3),   # leaning back
                (400, 415, -12), # hand up, energized, leaning forward
                (415, 450, -5),
                (450, 515, -3), (515, 540, -8),
                (540, 600, -5),
            ])
            yaw = blend_segments(n, [
                (0, 45, 1), (45, 70, -5),  # drift left to window
                (70, 110, 2), (110, 135, 15),  # turns 30deg right to peer
                (135, 200, 3),
                (200, 245, 1), (245, 280, -8),  # glance left
                (280, 310, 2),
                (310, 400, 0), (400, 600, 2),
                (480, 500, 15),  # look right at peer
                (500, 540, -10), # look left
                (540, 600, 3),
            ])
            roll = add_noise(np.zeros(n), 2.0)

        elif context == "writing from board":
            # Rapid head toggling (board=up, desk=down), lots of movement
            toggle_period = int(3 * FPS)  # toggle every ~3s
            for i in range(n):
                cycle = (i % toggle_period) / toggle_period
                if cycle < 0.45:
                    pitch[i] = -25  # looking down at desk
                elif cycle < 0.55:
                    pitch[i] = -12  # transition
                else:
                    pitch[i] = 5   # looking up at board
            # Speed up toggling over time (getting frantic)
            for i in range(n // 2, n):
                fast_period = int(2 * FPS)
                cycle = (i % fast_period) / fast_period
                if cycle < 0.4:
                    pitch[i] = -28
                else:
                    pitch[i] = 8
            yaw = blend_segments(n, [
                (0, 600, 12),  # oriented toward board (slightly right)
            ])
            yaw = add_noise(yaw, 3.0)
            roll = add_noise(np.zeros(n), 2.5)

        elif context == "group work":
            # Animated, lots of head turns toward peers
            yaw = blend_segments(n, [
                (0, 45, 20), (45, 110, 25), (110, 200, 18),
                (200, 245, 30), (245, 310, 22),
                (310, 400, 15), (400, 500, 25),
                (500, 600, 18),
            ])
            pitch = blend_segments(n, [
                (0, 200, -8), (200, 300, -5),
                (300, 360, -22),  # writing
                (360, 420, -6),
                (420, 530, -10),
                (530, 600, -4),
            ])
            roll = add_noise(np.zeros(n), 3.0)

        elif context == "teacher left":
            # Wild movement - standing, walking, high energy
            pitch = blend_segments(n, [
                (0, 40, -3), (40, 100, 2),   # standing
                (100, 150, 5),  # leaning on desk
                (150, 250, 0),  # walking around
                (250, 330, 3),
                (330, 430, -5),
                (430, 530, 2), (530, 600, 5),  # slumped at end
            ])
            yaw = blend_segments(n, [
                (0, 40, 0), (40, 100, -25),
                (100, 200, 30), (200, 300, -20),
                (300, 370, 10), (370, 430, -15),
                (430, 530, 20), (530, 600, 10),
            ])
            roll = add_noise(np.zeros(n), 4.0)

    elif student == "student_B":
        if context == "lecture":
            # Mostly looking down, flat, minimal movement
            pitch = blend_segments(n, [
                (0, 20, -20), (20, 45, -8),  # slowly raises gaze
                (45, 110, -6),  # through teacher
                (110, 200, -5),
                (200, 245, -18),  # gaze drops to desk
                (245, 310, -8),   # back to teacher slowly
                (310, 370, -15),  # hand moving on desk
                (370, 500, -20),  # slumping, chin dropping
                (500, 600, -25),  # fully oriented to desk
            ])
            yaw = blend_segments(n, [
                (0, 600, 1),  # almost no yaw variation
            ])
            yaw = add_noise(yaw, 1.0)
            roll = add_noise(np.zeros(n), 1.0)

        elif context == "writing from board":
            # Very slow toggling, falls behind, eventually stops
            toggle_period = int(8 * FPS)  # very slow toggle
            for i in range(n):
                cycle = (i % toggle_period) / toggle_period
                if cycle < 0.5:
                    pitch[i] = -22
                else:
                    pitch[i] = 2
            # After 6 minutes, stops toggling - just stares
            cutoff = int(360 * FPS)
            pitch[cutoff:] = -18
            yaw = blend_segments(n, [(0, 600, 8)])
            yaw = add_noise(yaw, 1.5)
            roll = add_noise(np.zeros(n), 1.0)

        elif context == "group work":
            # Barely turns toward group, mostly looks down
            yaw = blend_segments(n, [
                (0, 45, 2), (45, 70, 10),  # partial turn
                (70, 130, 8),
                (130, 600, 5),  # barely oriented to group
            ])
            pitch = blend_segments(n, [
                (0, 600, -18),  # mostly looking down
            ])
            # Brief moments of looking up when addressed
            for addr_time in [70, 140, 270, 415, 485]:
                s, e = time_range(addr_time, addr_time + 5)
                pitch[s:e] = -5
            roll = add_noise(np.zeros(n), 1.0)

        elif context == "teacher left":
            # No movement at all, head down
            pitch = blend_segments(n, [
                (0, 200, -20), (200, 400, -22),
                (400, 530, -30),  # head in arms
                (530, 600, -35),
            ])
            yaw = add_noise(np.ones(n) * 2, 0.8)
            roll = add_noise(np.zeros(n), 0.8)

    elif student == "student_C":
        if context == "lecture":
            # Steady forward gaze with occasional note-taking dips
            pitch = blend_segments(n, [
                (0, 70, -3), (70, 95, -20),  # writes note
                (95, 135, -3),
                (135, 155, -22),  # writes note
                (155, 200, -5),
                (200, 220, -8),  # leans forward
                (220, 245, -3),
                (245, 310, -5),  # chin in hand
                (310, 330, 4),   # yawn
                (330, 400, -20),  # writing longer note
                (400, 415, -8),   # thinking
                (415, 450, -3),
                (450, 520, -3),
                (520, 540, -22),  # writing
                (540, 600, -4),
            ])
            yaw = blend_segments(n, [
                (0, 220, 2), (220, 245, 10),  # glance at peer right
                (245, 540, 1),
                (540, 560, -8),  # glance peer left
                (560, 600, 2),
            ])
            roll = add_noise(np.zeros(n), 1.5)

        elif context == "writing from board":
            # Clean, consistent board-desk toggle
            toggle_period = int(4 * FPS)
            for i in range(n):
                cycle = (i % toggle_period) / toggle_period
                if cycle < 0.45:
                    pitch[i] = -24
                elif cycle < 0.55:
                    pitch[i] = -10
                else:
                    pitch[i] = 4
            yaw = blend_segments(n, [(0, 600, 10)])
            yaw = add_noise(yaw, 2.0)
            roll = add_noise(np.zeros(n), 1.5)

        elif context == "group work":
            # Natural orientation toward group, balanced participation
            yaw = blend_segments(n, [
                (0, 45, 15), (45, 130, 20),
                (130, 200, 18), (200, 350, 22),
                (350, 500, 20), (500, 600, 15),
            ])
            pitch = blend_segments(n, [
                (0, 45, -5), (45, 100, -6),
                (100, 200, -8),  # writing on shared sheet
                (200, 300, -5),
                (300, 440, -10),  # writing more
                (440, 530, -5),
                (530, 600, -3),
            ])
            roll = add_noise(np.zeros(n), 1.5)

        elif context == "teacher left":
            # Relaxed social, natural movements
            pitch = blend_segments(n, [
                (0, 100, -3), (100, 200, -5),
                (200, 330, -4), (330, 400, -18),  # reviewing notes
                (400, 530, -3),
                (530, 600, -3),
            ])
            yaw = blend_segments(n, [
                (0, 45, 5), (45, 200, 18),  # turned to peer
                (200, 280, -10),  # glance around
                (280, 420, 15),
                (420, 470, 25),  # walks to other desk
                (470, 530, 15),
                (530, 600, 5),   # back to forward
            ])
            roll = add_noise(np.zeros(n), 2.0)

    # Add realistic noise
    pitch = add_noise(smooth_transition(pitch, 9), 1.2)
    yaw = add_noise(smooth_transition(yaw, 9), 1.5)
    roll = smooth_transition(roll, 7)

    return pitch, yaw, roll


# ─────────────────────────────────────────────────
# GAZE GENERATION
# ─────────────────────────────────────────────────

def gen_gaze_student(student, context):
    """Generate gaze_angle_x, gaze_angle_y (radians)."""
    n = FRAMES_PER_CONTEXT
    gx = np.zeros(n)
    gy = np.zeros(n)

    if student == "student_A":
        if context == "lecture":
            gx = blend_segments(n, [
                (0, 45, 0.02), (45, 70, -0.18),  # drift to window
                (70, 110, 0.03), (110, 135, 0.22),  # look right at peer
                (135, 200, 0.05),
                (200, 310, 0.02),
                (310, 400, 0.01),
                (400, 500, 0.03), (500, 540, -0.15),
                (540, 600, 0.04),
            ])
            gy = blend_segments(n, [
                (0, 200, 0.08), (200, 310, 0.04),
                (310, 400, 0.12),  # looking up/forward
                (400, 600, 0.06),
            ])
        elif context == "writing from board":
            # Gaze follows head toggle
            for i in range(n):
                if i < n // 2:
                    cycle = (i % (3*FPS)) / (3*FPS)
                else:
                    cycle = (i % (2*FPS)) / (2*FPS)
                if cycle < 0.4:
                    gy[i] = -0.20  # looking down at desk
                else:
                    gy[i] = 0.15   # looking up at board
            gx = add_noise(np.ones(n) * 0.08, 0.03)
        elif context == "group work":
            gx = blend_segments(n, [
                (0, 200, 0.18), (200, 400, 0.22),
                (400, 530, 0.15), (530, 600, 0.10),
            ])
            gy = add_noise(np.zeros(n) + 0.05, 0.04)
        elif context == "teacher left":
            gx = add_noise(np.zeros(n), 0.12)  # all over the place
            gy = add_noise(np.zeros(n), 0.08)

    elif student == "student_B":
        if context == "lecture":
            gx = add_noise(np.zeros(n) + 0.01, 0.02)  # barely moves
            gy = blend_segments(n, [
                (0, 20, -0.18), (20, 110, 0.04),
                (110, 200, -0.05), (200, 300, -0.15),
                (300, 400, -0.08), (400, 600, -0.18),
            ])
        elif context == "writing from board":
            # Very slow toggling, mostly looking at desk
            toggle_period = int(10 * FPS)
            for i in range(n):
                cycle = (i % toggle_period) / toggle_period
                gy[i] = -0.15 if cycle < 0.65 else 0.08
            cutoff = int(360 * FPS)
            gy[cutoff:] = -0.15
            gx = add_noise(np.ones(n) * 0.02, 0.02)
        elif context == "group work":
            gx = add_noise(np.ones(n) * 0.04, 0.02)
            gy = add_noise(np.ones(n) * (-0.12), 0.03)  # looking down
        elif context == "teacher left":
            gx = add_noise(np.zeros(n), 0.02)
            gy = blend_segments(n, [
                (0, 300, -0.15), (300, 500, -0.20),
                (500, 600, -0.25),  # head in arms
            ])

    elif student == "student_C":
        if context == "lecture":
            gx = blend_segments(n, [
                (0, 220, 0.03), (220, 245, 0.12),  # glance peer
                (245, 540, 0.02),
                (540, 560, -0.10),  # glance left
                (560, 600, 0.03),
            ])
            gy = blend_segments(n, [
                (0, 70, 0.06),
                (70, 95, -0.18),  # writing
                (95, 200, 0.05),
                (200, 310, 0.04),
                (310, 400, -0.15),  # writing
                (400, 520, 0.04),
                (520, 540, -0.18),
                (540, 600, 0.03),
            ])
        elif context == "writing from board":
            toggle_period = int(4 * FPS)
            for i in range(n):
                cycle = (i % toggle_period) / toggle_period
                if cycle < 0.45:
                    gy[i] = -0.18
                else:
                    gy[i] = 0.12
            gx = add_noise(np.ones(n) * 0.06, 0.02)
        elif context == "group work":
            gx = blend_segments(n, [
                (0, 100, 0.12), (100, 300, 0.15),
                (300, 500, 0.12), (500, 600, 0.08),
            ])
            gy = add_noise(np.zeros(n) + 0.02, 0.03)
        elif context == "teacher left":
            gx = blend_segments(n, [
                (0, 200, 0.12), (200, 330, 0.05),
                (330, 420, -0.05),  # reviewing notes
                (420, 530, 0.12),
                (530, 600, 0.03),
            ])
            gy = add_noise(np.zeros(n) + 0.02, 0.04)

    gx = add_noise(smooth_transition(gx, 7), 0.015)
    gy = add_noise(smooth_transition(gy, 7), 0.015)
    return gx, gy


# ─────────────────────────────────────────────────
# ACTION UNIT GENERATION
# ─────────────────────────────────────────────────

def gen_au_student(student, context):
    """Generate smile, fatigue, yawning, talking, expressiveness."""
    n = FRAMES_PER_CONTEXT
    smile = np.zeros(n, dtype=bool)
    smile_conf = np.zeros(n)
    fatigue = np.zeros(n, dtype=bool)
    fatigue_conf = np.zeros(n)
    yawning = np.zeros(n, dtype=bool)
    yawning_conf = np.zeros(n)
    talking = np.zeros(n, dtype=bool)
    talking_conf = np.zeros(n)
    expressiveness = np.zeros(n)

    if student == "student_A":
        if context == "lecture":
            expressiveness = add_noise(np.ones(n) * 0.35, 0.08)
            # Yawn at 3:10
            s, e = time_range(190, 200)
            yawning[s:e] = True; yawning_conf[s:e] = 0.85
            # Second yawn at 9:10
            s, e = time_range(550, 558)
            yawning[s:e] = True; yawning_conf[s:e] = 0.72
            # Talking when answering question 4:15-4:30
            s, e = time_range(255, 270)
            talking[s:e] = True; talking_conf[s:e] = 0.90
            # Brief fatigue late
            s, e = time_range(540, 600)
            fatigue[s:e] = True; fatigue_conf[s:e] = 0.55
        elif context == "writing from board":
            expressiveness = add_noise(np.ones(n) * 0.25, 0.06)
            # Yawn at 6:15
            s, e = time_range(375, 385)
            yawning[s:e] = True; yawning_conf[s:e] = 0.80
        elif context == "group work":
            expressiveness = add_noise(np.ones(n) * 0.65, 0.10)
            # Lots of smiling & talking
            for start in [135, 220, 340, 440, 530]:
                s, e = time_range(start, start + 15)
                smile[s:e] = True; smile_conf[s:e] = np.random.uniform(0.7, 0.95)
            # Almost always talking
            talking[:] = True; talking_conf[:] = 0.80
            # Brief pauses in talking
            for pause_start in [90, 200, 360]:
                s, e = time_range(pause_start, pause_start + 15)
                talking[s:e] = False; talking_conf[s:e] = 0.0
        elif context == "teacher left":
            expressiveness = add_noise(np.ones(n) * 0.70, 0.12)
            # Many smiles and laughs
            for start in [40, 170, 250, 340, 440, 530]:
                s, e = time_range(start, start + 12)
                smile[s:e] = True; smile_conf[s:e] = np.random.uniform(0.75, 0.95)
            # Talking most of the time
            talking[:] = True; talking_conf[:] = 0.85
            # Yawn at end
            s, e = time_range(565, 575)
            yawning[s:e] = True; yawning_conf[s:e] = 0.78

    elif student == "student_B":
        if context == "lecture":
            expressiveness = add_noise(np.ones(n) * 0.05, 0.02)
            # Suppressed yawn at 6:10
            s, e = time_range(370, 378)
            yawning[s:e] = True; yawning_conf[s:e] = 0.55
            # Fatigue from 4:40 onward
            s, e = time_range(280, 600)
            fatigue[s:e] = True; fatigue_conf[s:e] = 0.65
        elif context == "writing from board":
            expressiveness = add_noise(np.ones(n) * 0.03, 0.01)
            fatigue[int(300*FPS):] = True
            fatigue_conf[int(300*FPS):] = 0.70
        elif context == "group work":
            expressiveness = add_noise(np.ones(n) * 0.04, 0.02)
            # One brief verbal contribution
            s, e = time_range(140, 150)
            talking[s:e] = True; talking_conf[s:e] = 0.60
            # Silent yawn
            s, e = time_range(285, 293)
            yawning[s:e] = True; yawning_conf[s:e] = 0.50
            # Fatigue throughout
            fatigue[:] = True; fatigue_conf[:] = 0.55
        elif context == "teacher left":
            expressiveness = add_noise(np.ones(n) * 0.02, 0.01)
            fatigue[:] = True; fatigue_conf[:] = 0.75
            # No smiling, no talking

    elif student == "student_C":
        if context == "lecture":
            expressiveness = add_noise(np.ones(n) * 0.30, 0.05)
            # Yawn at 3:10
            s, e = time_range(190, 198)
            yawning[s:e] = True; yawning_conf[s:e] = 0.70
            # Second small yawn 9:10
            s, e = time_range(550, 556)
            yawning[s:e] = True; yawning_conf[s:e] = 0.50
            # Brief smile after answering question
            s, e = time_range(260, 270)
            smile[s:e] = True; smile_conf[s:e] = 0.60
            # Talking when answering
            s, e = time_range(255, 270)
            talking[s:e] = True; talking_conf[s:e] = 0.88
        elif context == "writing from board":
            expressiveness = add_noise(np.ones(n) * 0.20, 0.04)
        elif context == "group work":
            expressiveness = add_noise(np.ones(n) * 0.45, 0.08)
            # Natural smiling
            for start in [220, 350, 440]:
                s, e = time_range(start, start + 10)
                smile[s:e] = True; smile_conf[s:e] = np.random.uniform(0.6, 0.80)
            # Regular talking (balanced)
            talking_segs = [(45, 70), (105, 130), (195, 215), (280, 310),
                           (370, 400), (445, 470), (510, 530)]
            for ts, te in talking_segs:
                s, e = time_range(ts, te)
                talking[s:e] = True; talking_conf[s:e] = np.random.uniform(0.70, 0.85)
        elif context == "teacher left":
            expressiveness = add_noise(np.ones(n) * 0.40, 0.06)
            # Relaxed socializing
            for start in [30, 120, 200, 370, 500]:
                s, e = time_range(start, start + 10)
                smile[s:e] = True; smile_conf[s:e] = np.random.uniform(0.6, 0.75)
            talking_segs = [(20, 100), (140, 250), (280, 400), (420, 530)]
            for ts, te in talking_segs:
                s, e = time_range(ts, te)
                talking[s:e] = True; talking_conf[s:e] = np.random.uniform(0.65, 0.80)

    expressiveness = np.clip(expressiveness, 0, 1)
    return smile, smile_conf, fatigue, fatigue_conf, yawning, yawning_conf, talking, talking_conf, expressiveness


# ─────────────────────────────────────────────────
# BODY / POSTURE GENERATION
# ─────────────────────────────────────────────────

def gen_body_student(student, context):
    """Generate posture, hand_raised, fidgeting metrics."""
    n = FRAMES_PER_CONTEXT
    posture = np.full(n, "sitting", dtype=object)
    posture_conf = np.ones(n) * 0.85
    hand_raised = np.zeros(n, dtype=int)
    disp_score = np.zeros(n)
    spine_tilt = np.zeros(n)
    shoulder_width = np.ones(n) * 380

    if student == "student_A":
        if context == "lecture":
            # Mostly sitting, some slouching, hand raise 4:00-4:15
            posture[:] = "sitting"
            # Slouch late
            s, e = time_range(330, 400)
            posture[s:e] = "slouching"; posture_conf[s:e] = 0.72
            # Hand raise
            s, e = time_range(240, 255)
            hand_raised[s:e] = 1
            # High displacement (fidgeting)
            disp_score = add_noise(np.ones(n) * 0.15, 0.05)
            # Brief stillness
            s, e = time_range(200, 225)
            disp_score[s:e] = 0.02
        elif context == "writing from board":
            posture[:] = "sitting"
            # Perched forward 2:00+
            s, e = time_range(120, 400)
            spine_tilt[s:e] = 8
            # High fidget
            disp_score = add_noise(np.ones(n) * 0.20, 0.06)
            # Half hand raise 5:10-5:15
            s, e = time_range(310, 315)
            hand_raised[s:e] = 1
        elif context == "group work":
            posture[:] = "sitting"
            disp_score = add_noise(np.ones(n) * 0.22, 0.07)
            # Standing briefly
            for stand_time in [210, 330, 360, 420]:
                s, e = time_range(stand_time, stand_time + 6)
                posture[s:e] = "standing"; posture_conf[s:e] = 0.70
        elif context == "teacher left":
            # Lots of standing, walking
            posture[:] = "standing"
            # Sitting at desk intermittently
            for sit_time in [180, 300, 410, 540]:
                s, e = time_range(sit_time, sit_time + 20)
                posture[s:e] = "sitting"
            # Slouched at end
            s, e = time_range(570, 600)
            posture[s:e] = "slouching"
            disp_score = add_noise(np.ones(n) * 0.30, 0.08)

    elif student == "student_B":
        if context == "lecture":
            posture[:] = "sitting"
            # Progressive slouching
            s, e = time_range(280, 600)
            posture[s:e] = "slouching"; posture_conf[s:e] = 0.75
            disp_score = add_noise(np.ones(n) * 0.01, 0.005)  # almost no movement
        elif context == "writing from board":
            posture[:] = "sitting"
            s, e = time_range(250, 600)
            posture[s:e] = "slouching"; posture_conf[s:e] = 0.72
            disp_score = add_noise(np.ones(n) * 0.01, 0.003)
        elif context == "group work":
            posture[:] = "sitting"
            s, e = time_range(200, 600)
            posture[s:e] = "slouching"; posture_conf[s:e] = 0.70
            disp_score = add_noise(np.ones(n) * 0.005, 0.002)
        elif context == "teacher left":
            posture[:] = "sitting"
            s, e = time_range(0, 400)
            posture[s:e] = "slouching"
            s, e = time_range(400, 600)
            posture[s:e] = "slouching"  # head in arms
            posture_conf[s:e] = 0.65
            disp_score = add_noise(np.ones(n) * 0.002, 0.001)

    elif student == "student_C":
        if context == "lecture":
            posture[:] = "sitting"
            posture_conf[:] = 0.88
            disp_score = add_noise(np.ones(n) * 0.04, 0.015)
            # Hand raise 4:00-4:15
            s, e = time_range(240, 255)
            hand_raised[s:e] = 1
        elif context == "writing from board":
            posture[:] = "sitting"
            posture_conf[:] = 0.88
            disp_score = add_noise(np.ones(n) * 0.05, 0.015)
        elif context == "group work":
            posture[:] = "sitting"
            posture_conf[:] = 0.85
            disp_score = add_noise(np.ones(n) * 0.06, 0.02)
            # Brief standing 4:20-4:45
            s, e = time_range(260, 285)
            posture[s:e] = "standing"; posture_conf[s:e] = 0.72
        elif context == "teacher left":
            posture[:] = "sitting"
            posture_conf[:] = 0.85
            disp_score = add_noise(np.ones(n) * 0.04, 0.012)
            # Brief stand 4:20-4:45
            s, e = time_range(260, 285)
            posture[s:e] = "standing"; posture_conf[s:e] = 0.70

    disp_score = np.clip(disp_score, 0, 1)
    return posture, posture_conf, hand_raised, disp_score, spine_tilt, shoulder_width


# ─────────────────────────────────────────────────
# ASSEMBLE DATAFRAMES
# ─────────────────────────────────────────────────

def classify_head_pose(pitch, yaw, roll):
    """Replicate the pipeline's pose classification logic."""
    PITCH_UP = 10.0; PITCH_DOWN = -22.0
    YAW_LEFT = 30.0; YAW_RIGHT = -28.0
    ROLL_LEFT = 55.0; ROLL_RIGHT = -55.0
    MARGIN = 10.0

    p_label = ""
    if pitch > PITCH_DOWN:
        p_label = "Up"
    elif pitch < PITCH_UP:
        p_label = "Down"

    # Correct logic matching the actual classifier
    if pitch > PITCH_DOWN and pitch >= 0:
        p_label = "Up"
    elif pitch < PITCH_UP and pitch < 0:
        p_label = "Down"
    else:
        p_label = ""

    # Simplified: use threshold-based
    p_label = ""
    if pitch > PITCH_DOWN:  # pitch > -22 means NOT looking far down
        if pitch > 0:
            p_label = "Up"
    if pitch < PITCH_UP:    # pitch < 10 means NOT looking far up
        if pitch < -22:
            p_label = "Down"

    # Let me just replicate the actual logic cleanly:
    p_label = ""
    if pitch > PITCH_DOWN:  # > -22
        p_label = "Up"
        p_conf = min(1.0, 0.5 + 0.5 * (pitch - PITCH_DOWN) / MARGIN)
    elif pitch < PITCH_UP:  # < 10
        p_label = "Down"
        p_conf = min(1.0, 0.5 + 0.5 * (PITCH_UP - pitch) / MARGIN)
    else:
        p_conf = 0.8

    y_label = ""
    if yaw > YAW_LEFT:
        y_label = "Right"
    elif yaw < YAW_RIGHT:
        y_label = "Left"

    if p_label and y_label:
        pose = f"{p_label}-{y_label}"
    elif p_label:
        pose = p_label
    elif y_label:
        pose = y_label
    else:
        pose = "Center"

    t_label = "No-Tilt"
    if roll > ROLL_LEFT:
        t_label = "Tilt-Left"
    elif roll < ROLL_RIGHT:
        t_label = "Tilt-Right"

    # Confidence
    conf = np.clip(0.7 + np.random.uniform(-0.1, 0.15), 0.5, 1.0)
    return pose, t_label, conf


def classify_gaze_h(gx):
    if gx > 0.15: return "Right", min(1.0, 0.5 + abs(gx)/0.3)
    elif gx < -0.15: return "Left", min(1.0, 0.5 + abs(gx)/0.3)
    else: return "Center", max(0.6, 1.0 - abs(gx)/0.15)

def classify_gaze_v(gy):
    if gy > 0.12: return "Up", min(1.0, 0.5 + abs(gy)/0.24)
    elif gy < -0.12: return "Down", min(1.0, 0.5 + abs(gy)/0.24)
    else: return "Level", max(0.6, 1.0 - abs(gy)/0.12)


# ─────────────────────────────────────────────────
# ATTENTION SCORING (replicate score_attention.py)
# ─────────────────────────────────────────────────

def compute_attention(pose_label, gaze_h, gaze_v, fatigue_flag, posture, expressiveness, disp_score, context):
    """Simplified attention scoring matching score_attention.py logic."""
    # Head forward
    head_forward = 1.0 if "Center" in pose_label or pose_label == "Up" else 0.0
    if "Down" in pose_label and context == "writing from board":
        head_forward = 0.8  # looking at desk = expected

    # Gaze on target
    gaze_on = 1.0 if gaze_h == "Center" else 0.3
    if gaze_v == "Down" and context == "writing from board":
        gaze_on = 0.9

    # Fatigue
    fatigue_sig = 1.0 if fatigue_flag else 0.0

    # Posture upright
    posture_up = 1.0 if posture == "sitting" else (0.3 if posture == "slouching" else 0.6)

    # Weights from score_attention.py
    w_gaze = 0.30
    w_head = 0.25
    w_fatigue = 0.20
    w_posture = 0.15
    w_expr = 0.10

    attention = (w_gaze * gaze_on +
                 w_head * head_forward +
                 w_fatigue * (1 - fatigue_sig) +
                 w_posture * posture_up +
                 w_expr * expressiveness)

    on_task = attention > 0.50

    # Activity level
    if disp_score > 0.20:
        activity = "high"
    elif disp_score > 0.08:
        activity = "moderate" if disp_score > 0.12 else "low"
    else:
        activity = "idle"

    # Engagement state
    if attention > 0.70:
        engagement = "engaged"
    elif attention > 0.50:
        engagement = "passive"
    elif attention > 0.30:
        engagement = "disengaged"
    else:
        engagement = "asleep"

    return head_forward, gaze_on, fatigue_sig, posture_up, expressiveness, disp_score, attention, on_task, activity, engagement


# ─────────────────────────────────────────────────
# MAIN GENERATOR
# ─────────────────────────────────────────────────

def main():
    print("="*60)
    print("  SYNTHETIC DATA GENERATOR")
    print("="*60)

    all_head = []
    all_gaze = []
    all_au = []
    all_body = []
    all_attention = []

    frame_offset = 0

    for ctx_idx, context in enumerate(CONTEXTS):
        print(f"\n[CONTEXT {ctx_idx+1}] {context} ({FRAMES_PER_CONTEXT} frames)")

        for student in STUDENTS:
            print(f"  Generating {student}...")

            track_id = STUDENTS.index(student) + 1
            id_conf = round(np.random.uniform(0.65, 0.90), 4)

            # Generate raw signals
            pitch, yaw, roll_arr = gen_head_pose_student(student, context)
            gx, gy = gen_gaze_student(student, context)
            (smile, smile_conf, fatigue_arr, fatigue_conf,
             yawning, yawning_conf, talking, talking_conf,
             expressiveness) = gen_au_student(student, context)
            (posture, posture_conf, hand_raised, disp_score,
             spine_tilt, shoulder_width) = gen_body_student(student, context)

            for i in range(FRAMES_PER_CONTEXT):
                fid = frame_offset + i

                # id_method variation
                if i % 30 < 2:
                    id_method = "face"
                elif i % 30 < 8:
                    id_method = "cache"
                else:
                    id_method = "continuity"

                # Openface reliability
                of_reliable = abs(yaw[i]) < 35 and abs(pitch[i]) < 20

                # HEAD POSE
                pose_label, tilt_label, conf = classify_head_pose(pitch[i], yaw[i], roll_arr[i])
                all_head.append({
                    "frame_id": fid, "track_id": track_id,
                    "persistent_id": student, "id_confidence": id_conf,
                    "id_method": id_method, "context": context,
                    "pitch_smooth": round(pitch[i], 4),
                    "yaw_smooth": round(yaw[i], 4),
                    "roll_smooth": round(roll_arr[i], 4),
                    "pose_label": pose_label, "tilt_label": tilt_label,
                    "confidence": round(conf, 4),
                    "is_interpolated": False, "is_missing": False,
                    "openface_reliable": of_reliable,
                })

                # GAZE
                gh_label, gh_conf = classify_gaze_h(gx[i])
                gv_label, gv_conf = classify_gaze_v(gy[i])
                stab = round(np.clip(1.0 - abs(gx[i]) * 2, 0, 1), 4)
                ehd = round(abs(gx[i] - yaw[i] * 0.0175) + abs(gy[i] - pitch[i] * 0.0175), 4)

                all_gaze.append({
                    "frame_id": fid, "track_id": track_id,
                    "persistent_id": student, "id_confidence": id_conf,
                    "id_method": id_method, "context": context,
                    "gaze_angle_x_smooth": round(gx[i], 6),
                    "gaze_angle_y_smooth": round(gy[i], 6),
                    "gaze_h_label": gh_label, "h_confidence": round(gh_conf, 4),
                    "gaze_v_label": gv_label, "v_confidence": round(gv_conf, 4),
                    "gaze_stability": stab,
                    "eye_head_divergence": ehd,
                    "is_interpolated": False, "is_missing": False,
                    "openface_reliable": of_reliable,
                })

                # ACTION UNITS
                all_au.append({
                    "frame_id": fid, "track_id": track_id,
                    "persistent_id": student, "id_confidence": id_conf,
                    "id_method": id_method, "context": context,
                    "genuine_smile": bool(smile[i]),
                    "smile_confidence": round(float(smile_conf[i]), 4),
                    "fatigue_indicator": bool(fatigue_arr[i]),
                    "fatigue_confidence": round(float(fatigue_conf[i]), 4),
                    "yawning": bool(yawning[i]),
                    "yawning_confidence": round(float(yawning_conf[i]), 4),
                    "talking_flag": bool(talking[i]),
                    "talking_confidence": round(float(talking_conf[i]), 4),
                    "expressiveness_score": round(float(expressiveness[i]), 4),
                    "openface_reliable": of_reliable,
                    "is_missing": False,
                })

                # BODY
                bnd = 1 if disp_score[i] > 0.25 else 0
                bnd_conf = round(min(1.0, disp_score[i] / 0.25), 4) if bnd else 0.0
                all_body.append({
                    "frame_id": fid, "persistent_id": student,
                    "context": context,
                    "shoulder_width_px": round(float(shoulder_width[i]), 2),
                    "detection_mode": "upper_body",
                    "knee_angle_left": np.nan, "knee_angle_right": np.nan,
                    "avg_knee_angle": np.nan,
                    "spine_tilt_deg": round(float(spine_tilt[i]), 2),
                    "nose_drop_norm": round(float(pitch[i] / 50), 2),
                    "hip_forward_norm": np.nan,
                    "bbox_aspect_ratio": round(np.random.uniform(0.85, 1.1), 2),
                    "shoulder_y_norm": round(np.random.uniform(0.55, 0.70), 2),
                    "torso_compress": round(float(pitch[i] / 50), 2),
                    "head_pitch_used": round(pitch[i], 2),
                    "disp_score": round(float(disp_score[i]), 4),
                    "wrist_above_shoulder": int(hand_raised[i]),
                    "elbow_above_shoulder": int(hand_raised[i]),
                    "wrist_vel_up": round(float(disp_score[i] * 0.3), 4) if hand_raised[i] else 0,
                    "posture": posture[i],
                    "posture_confidence": round(float(posture_conf[i]), 3),
                    "bounding": bnd,
                    "bounding_confidence": bnd_conf,
                    "hand_raised": int(hand_raised[i]),
                })

                # ATTENTION
                (head_fwd, gaze_on, fat_sig, post_up, expr_val,
                 phys_act, att_score, on_task, act_lvl, eng_state) = compute_attention(
                    pose_label, gh_label, gv_label,
                    bool(fatigue_arr[i]), posture[i],
                    float(expressiveness[i]), float(disp_score[i]), context
                )
                all_attention.append({
                    "frame_id": fid, "persistent_id": student,
                    "head_forward": round(head_fwd, 4),
                    "gaze_on_target": round(gaze_on, 4),
                    "fatigue_signal": round(fat_sig, 4),
                    "posture_upright": round(post_up, 4),
                    "expressiveness": round(expr_val, 4),
                    "physical_activity": round(phys_act, 4),
                    "attention_score": round(att_score, 4),
                    "on_task": on_task,
                    "activity_level": act_lvl,
                    "engagement_state": eng_state,
                })

        frame_offset += FRAMES_PER_CONTEXT

    # ─── Save all CSVs ───
    output_dir = "synthetic_test_data"
    os.makedirs(output_dir, exist_ok=True)

    df_head = pd.DataFrame(all_head)
    df_head.to_csv(os.path.join(output_dir, "labeled_head_pose_multi.csv"), index=False)
    print(f"\n  Saved labeled_head_pose_multi.csv: {len(df_head)} rows")

    df_gaze = pd.DataFrame(all_gaze)
    df_gaze.to_csv(os.path.join(output_dir, "labeled_gaze_multi.csv"), index=False)
    print(f"  Saved labeled_gaze_multi.csv: {len(df_gaze)} rows")

    df_au = pd.DataFrame(all_au)
    df_au.to_csv(os.path.join(output_dir, "labeled_action_units_multi.csv"), index=False)
    print(f"  Saved labeled_action_units_multi.csv: {len(df_au)} rows")

    df_body = pd.DataFrame(all_body)
    df_body.to_csv(os.path.join(output_dir, "behaviour_raw_frames_ubonly.csv"), index=False)
    print(f"  Saved behaviour_raw_frames_ubonly.csv: {len(df_body)} rows")

    df_att = pd.DataFrame(all_attention)
    df_att.to_csv(os.path.join(output_dir, "attention_scores.csv"), index=False)
    print(f"  Saved attention_scores.csv: {len(df_att)} rows")

    # ─── Generate behaviour_summary_ubonly.csv ───
    summary_rows = []
    for student in STUDENTS:
        body_s = df_body[df_body["persistent_id"] == student]
        for ctx in CONTEXTS:
            ctx_data = body_s[body_s["context"] == ctx]
            if ctx_data.empty:
                continue

            # Posture episodes
            current_posture = None
            ep_start = None
            for _, row in ctx_data.iterrows():
                if row["posture"] != current_posture:
                    if current_posture is not None:
                        summary_rows.append({
                            "persistent_id": student,
                            "context": ctx,
                            "behaviour": current_posture,
                            "start_frame": ep_start,
                            "end_frame": int(row["frame_id"]) - 1,
                            "duration_frames": int(row["frame_id"]) - ep_start,
                            "duration_sec": round((int(row["frame_id"]) - ep_start) / FPS, 2),
                        })
                    current_posture = row["posture"]
                    ep_start = int(row["frame_id"])
            # Last episode
            if current_posture is not None:
                last_fid = int(ctx_data.iloc[-1]["frame_id"])
                summary_rows.append({
                    "persistent_id": student,
                    "context": ctx,
                    "behaviour": current_posture,
                    "start_frame": ep_start,
                    "end_frame": last_fid,
                    "duration_frames": last_fid - ep_start + 1,
                    "duration_sec": round((last_fid - ep_start + 1) / FPS, 2),
                })

            # Hand raise episodes
            in_raise = False
            for _, row in ctx_data.iterrows():
                if row["hand_raised"] == 1 and not in_raise:
                    in_raise = True
                    raise_start = int(row["frame_id"])
                elif row["hand_raised"] == 0 and in_raise:
                    in_raise = False
                    summary_rows.append({
                        "persistent_id": student,
                        "context": ctx,
                        "behaviour": "hand_raised",
                        "start_frame": raise_start,
                        "end_frame": int(row["frame_id"]) - 1,
                        "duration_frames": int(row["frame_id"]) - raise_start,
                        "duration_sec": round((int(row["frame_id"]) - raise_start) / FPS, 2),
                    })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(output_dir, "behaviour_summary_ubonly.csv"), index=False)
    print(f"  Saved behaviour_summary_ubonly.csv: {len(df_summary)} rows")

    # ─── Print summary stats ───
    print(f"\n{'='*60}")
    print(f"  GENERATION COMPLETE")
    print(f"  Total frames: {frame_offset} ({frame_offset/FPS/60:.1f} minutes)")
    print(f"  Students: {', '.join(STUDENTS)}")
    print(f"  Contexts: {', '.join(CONTEXTS)}")
    print(f"  Output directory: {output_dir}/")
    print(f"{'='*60}")

    # Quick sanity check
    print("\n--- Attention Score Distributions ---")
    for student in STUDENTS:
        s_data = df_att[df_att["persistent_id"] == student]
        print(f"  {student}: mean={s_data['attention_score'].mean():.3f}, "
              f"on_task={s_data['on_task'].mean()*100:.1f}%")
        for ctx in CONTEXTS:
            c_data = s_data[s_data.index.isin(
                df_head[df_head["context"] == ctx].index
            )]

    print("\n--- Engagement State Breakdown ---")
    print(df_att.groupby(["persistent_id", "engagement_state"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
