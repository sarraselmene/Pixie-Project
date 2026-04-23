"""
generate_synthetic_data_v2.py
=============================
Generates synthetic labeled CSV from scanrios2.md (V1-V4 validation students).

KEY FIX: Properly populates ALL behavioral features including the previously
"dead" ones (yawning, talking, slouching, gaze_up) that showed 0% activation
in the V1 sensitivity analysis.

Students:
  student_V1  (Pure Fatigue Arc)
  student_V2  (Deceptive Compliance)
  student_V3  (High Physical Activity, Genuinely On-Task)
  student_V4  (Gradual Social Drift)

Contexts:
  1. lecture
  2. writing from board
  3. group work
  4. teacher left

Output: all_raw_clean_labels.csv  (single merged CSV matching pipeline format)
"""

import os
import numpy as np
import pandas as pd

FPS = 15
CONTEXT_DURATION_SEC = 600  # 10 minutes each
FRAMES_PER_CONTEXT = FPS * CONTEXT_DURATION_SEC  # 9000 frames

STUDENTS = ["student_V1", "student_V2", "student_V3", "student_V4"]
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
    out[:kernel//2] = arr[:kernel//2]
    out[-kernel//2:] = arr[-kernel//2:]
    return out

def add_noise(arr, std=0.3):
    return arr + np.random.normal(0, std, len(arr))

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

def linear_ramp(total_frames, start_sec, end_sec, start_val, end_val):
    """Create a linear ramp between two values over a time range."""
    arr = np.zeros(total_frames)
    s = int(start_sec * FPS)
    e = min(int(end_sec * FPS), total_frames)
    ramp = np.linspace(start_val, end_val, e - s)
    arr[s:e] = ramp
    return arr

def time_range(start_sec, end_sec):
    return int(start_sec * FPS), min(int(end_sec * FPS), FRAMES_PER_CONTEXT)

def scatter_events(n, event_times_sec, event_duration_sec=2.0, noise_frames=5):
    """Create a boolean array with scattered events around specified times."""
    arr = np.zeros(n, dtype=bool)
    for t in event_times_sec:
        center = int(t * FPS) + np.random.randint(-noise_frames, noise_frames+1)
        dur = int(event_duration_sec * FPS)
        s = max(0, center - dur//2)
        e = min(n, center + dur//2)
        arr[s:e] = True
    return arr


# ─────────────────────────────────────────────────
# HEAD POSE GENERATION  (pitch, yaw, roll)
# ─────────────────────────────────────────────────

def gen_head_pose(student, context):
    n = FRAMES_PER_CONTEXT

    if student == "student_V1":
        if context == "lecture":
            # Progressive fatigue: pitch drifts from 0 → -40 over 10 min
            pitch = blend_segments(n, [
                (0, 45, -3),    # fully alert, upright
                (45, 110, -3),  # stable
                (110, 135, -5), # slight increase in blink → minimal pitch change
                (135, 160, -6), # slow blink beginning
                (160, 200, -10),# head drops ~3cm → measurable forward pitch
                (200, 245, -12),# more droop, shoulders dropping
                (245, 285, -10),# voluntary correction at 2:45 → brief recovery
                (285, 310, -14),# first yawn at 3:10 → momentary up
                (310, 320, 3),  # yawn head-tilt back
                (320, 360, -16),# eyelids at 80%, heavier
                (360, 400, -20),# head pitch 20deg, clear droop
                (400, 445, -18),# cluster blinks, partial recovery
                (445, 470, 5),  # second yawn head-tilt back
                (470, 510, -14),# brief post-yawn recovery
                (510, 530, -20),# transient recovery fade
                (530, 570, -25),# spine curving, upper back rounding
                (570, 600, -30),# deep head droop, gaze at desk
                (600, 640, -35),# third yawn at 6:20
                (628, 640, 5),  # yawn tilt back
                (640, 680, -28),# deliberate correction at 6:45
                (680, 700, -12),# self-regulation effort (hands on desk)
                (700, 720, -25),# effort fades, drift resumes faster
                (720, 780, -30),# eyes 60%, slow blinks
                (780, 800, -35),# near micro-sleep, jolt
                (800, 810, -10),# jolt recovery
                (810, 830, -30),# post-jolt alertness fades
                (830, 860, -35),# deepest point
                (860, 900, -38),# maximum fatigue, 40deg pitch
                (900, 960, -40),# no further correction
                (960, 1000, -40),
            ])
            yaw = add_noise(np.ones(n) * 1, 2.0)  # almost no lateral movement
            roll = add_noise(np.zeros(n), 1.5)

        elif context == "writing from board":
            # Similar progressive fatigue but with head toggles that degrade
            toggle_period_start = int(5 * FPS)  # normal toggle ~5s
            toggle_period_end = int(15 * FPS)    # slowing to 15s late
            pitch = np.zeros(n)
            for i in range(n):
                t = i / (n - 1) if n > 1 else 0
                period = toggle_period_start + int(t * (toggle_period_end - toggle_period_start))
                cycle = (i % max(period, 1)) / max(period, 1)
                # Baseline droop increases over time
                baseline_droop = -3 + t * (-35 - (-3))  # -3 → -35
                if t < 0.6:  # first 6 min: still toggling
                    if cycle < 0.45:
                        pitch[i] = -25 + baseline_droop * 0.3  # desk
                    else:
                        pitch[i] = max(5 + baseline_droop * 0.5, -15)  # board (degrading)
                else:  # last 4 min: toggles cease
                    pitch[i] = baseline_droop
            # Yawn events
            for yawn_center in [100, 230, 370, 490]:
                s, e = time_range(yawn_center, yawn_center + 3)
                pitch[s:e] = 5  # head tilt back
            yaw = blend_segments(n, [(0, 600, 10)])  # oriented to board
            yaw = add_noise(yaw, 2.0)
            roll = add_noise(np.zeros(n), 1.5)

        elif context == "group work":
            # Enters already fatigued, progressive collapse
            pitch = blend_segments(n, [
                (0, 20, -15),   # already drooped from prior contexts
                (20, 45, -18),  # slow verbal comment
                (45, 70, -20),  # blinks slowly
                (70, 100, -22), # yawn before 1 min
                (85, 90, 5),    # yawn tilt back
                (90, 120, -25), # heavy, loose writing
                (120, 160, -28),# 70% eyes, 25deg pitch
                (160, 200, -30),# minimal responses
                (200, 220, -28),# jolt → brief recovery
                (210, 215, -8), # jolt snap up
                (215, 240, -28),# fades
                (240, 280, -32),# forearms on desk
                (280, 310, -35),# tapped by peer → brief head lift
                (300, 305, -10),# head lift
                (305, 330, -33),# writes one word, sinks
                (330, 360, -35),# huge yawn at 5:10
                (350, 355, 5),  # yawn tilt
                (355, 400, -38),# near-maximum fatigue
                (400, 420, -35),# last effort at 6:20
                (410, 418, -12),# palms on desk push up
                (418, 440, -35),# effort fades
                (440, 465, -38),# 1-second micro-sleep blink
                (465, 600, -40),# remains fully collapsed
            ])
            yaw = blend_segments(n, [
                (0, 100, 15),   # oriented to group
                (100, 300, 10), # drifting inward
                (300, 600, 5),  # barely oriented
            ])
            yaw = add_noise(yaw, 3.0)
            roll = add_noise(np.zeros(n), 2.0)

        elif context == "teacher left":
            # Enters at maximum fatigue, head down for most of context
            pitch = blend_segments(n, [
                (0, 20, -30),   # already at 30deg
                (20, 45, -35),  # heavy-lidded slow survey
                (45, 70, -38),  # minimal response to peer
                (60, 65, -15),  # partial head raise
                (65, 100, -38), # folds arms
                (100, 120, -40),# full yawn, deepest
                (115, 120, 5),  # yawn tilt
                (120, 150, -42),# lowest point
                (150, 200, -45),# head on folded arms, face down
                (200, 250, -45),# no change
                (250, 310, -45),# profoundly still
                (310, 330, -40),# peer crouches, speaks → slow lift
                (320, 325, -15),# lifted
                (325, 360, -42),# back down
                (360, 480, -45),# head-down for extended period
                (480, 510, -38),# spontaneous lift
                (510, 540, -30),# chin on arms, observes room
                (540, 570, -32),# sits up marginally
                (570, 600, -35),# remains in late-fatigue
            ])
            yaw = add_noise(np.ones(n) * 2, 1.5)
            roll = add_noise(np.zeros(n), 1.0)

    elif student == "student_V2":
        if context == "lecture":
            # Perfectly fixed forward gaze, near-zero movement
            pitch = blend_segments(n, [
                (0, 600, -3),  # slight neutral angle, perfectly steady
            ])
            # Key: head does NOT follow teacher lateral movement
            yaw = add_noise(np.ones(n) * 0.5, 0.8)  # extremely stable
            # One tiny 5deg tilt at 6:20
            s, e = time_range(380, 390)
            pitch[s:e] = -5
            roll = add_noise(np.zeros(n), 0.5)

        elif context == "writing from board":
            # Fixed board gaze with near-zero toggle rate
            pitch = blend_segments(n, [
                (0, 600, 2),  # fixed stare at board center
            ])
            # Occasional fake toggles (very sparse: ~6 in 10 min)
            for toggle_time in [80, 175, 220, 280, 350, 460, 510]:
                s, e = time_range(toggle_time, toggle_time + 4)
                pitch[s:e] = -20  # brief look down to write 1-2 words
            yaw = blend_segments(n, [(0, 600, 10)])  # oriented to board
            yaw = add_noise(yaw, 0.8)
            roll = add_noise(np.zeros(n), 0.5)

        elif context == "group work":
            # Produces correct surface behaviors: eye contact, nodding, turns
            pitch = blend_segments(n, [
                (0, 600, -6),  # group-appropriate slight downward
            ])
            # Occasional writing toggles
            for toggle_time in [80, 150, 240, 330, 410, 500]:
                s, e = time_range(toggle_time, toggle_time + 6)
                pitch[s:e] = -18  # writing
            yaw = blend_segments(n, [
                (0, 600, 18),  # oriented to group center
            ])
            # Brief turns to different speakers
            for look_time in [30, 90, 150, 200, 270, 340, 400, 460, 530]:
                s, e = time_range(look_time, look_time + 8)
                yaw[s:e] = np.random.choice([12, 25, 15])  # different group members
            yaw = add_noise(yaw, 2.0)
            roll = add_noise(np.zeros(n), 1.0)

        elif context == "teacher left":
            # Stays seated, forward-facing, minimal movement
            pitch = blend_segments(n, [
                (0, 110, -3),   # standard sitting
                (110, 200, -5), # brief peer conversation
                (200, 420, -3), # forward facing
                (420, 500, -8), # brief notebook reading
                (500, 600, -3), # back to forward
            ])
            yaw = blend_segments(n, [
                (0, 45, 1),     # forward
                (45, 110, 12),  # peer conversation
                (110, 420, 2),  # forward
                (420, 500, 3),  # notebook
                (500, 600, 2),  # forward
            ])
            yaw = add_noise(yaw, 1.5)
            roll = add_noise(np.zeros(n), 0.8)

    elif student == "student_V3":
        if context == "lecture":
            # Perfect gaze on teacher with constant physical activity
            pitch = blend_segments(n, [
                (0, 50, -4),    # slight forward lean, engaged
                (50, 100, -20), # writing burst
                (100, 140, -3), # gaze snap back to teacher
                (140, 200, -18),# another writing burst
                (200, 240, -4), # back to teacher
                (240, 270, -22),# writing
                (270, 330, -3), # teacher, nods
                (330, 370, -5), # hand up, answer question
                (370, 420, -20),# rapid writing
                (420, 470, -3), # teacher gaze + pen tapping
                (470, 520, -18),# writing again
                (520, 560, -3), # gaze up, nods
                (560, 580, -20),# final writing burst
                (580, 600, -4), # lean back briefly then forward
            ])
            yaw = blend_segments(n, [
                (0, 560, 1),    # almost always center/teacher
                (560, 570, 8),  # brief 2s check of peer page
                (570, 600, 1),  # back
            ])
            yaw = add_noise(yaw, 1.5)
            roll = add_noise(np.zeros(n), 2.0)

        elif context == "writing from board":
            # Fast, accurate head toggles at high rate
            toggle_period = int(3.5 * FPS)  # ~3.5s toggle cycle
            pitch = np.zeros(n)
            for i in range(n):
                cycle = (i % toggle_period) / toggle_period
                if cycle < 0.40:
                    pitch[i] = -26  # desk writing
                elif cycle < 0.50:
                    pitch[i] = -10  # transition
                else:
                    pitch[i] = 6    # board reading
            # Semi-stand events (rises to see board better)
            for stand_time in [135, 360, 530]:
                s, e = time_range(stand_time, stand_time + 4)
                pitch[s:e] = 10  # higher gaze, standing
            yaw = blend_segments(n, [(0, 600, 12)])  # board direction
            yaw = add_noise(yaw, 2.5)
            roll = add_noise(np.zeros(n), 2.5)

        elif context == "group work":
            # Animated, lots of peer interaction, task-directed
            pitch = blend_segments(n, [
                (0, 45, -6),    # leaning forward over task sheet
                (45, 100, -8),  # writing on shared sheet
                (100, 140, -5), # engaged listening
                (140, 200, -10),# writing rapidly
                (200, 220, -2), # standing briefly
                (220, 280, -8), # writing/talking
                (280, 340, -6), # laughs, re-engages
                (340, 440, -10),# major writing section
                (440, 480, -2), # standing review
                (480, 540, -8), # final writing
                (540, 600, -5), # satisfied wind-down
            ])
            yaw = blend_segments(n, [
                (0, 100, 22),   # fully toward group
                (100, 200, 20), (200, 300, 25),
                (300, 400, 22), (400, 500, 20),
                (500, 600, 18),
            ])
            yaw = add_noise(yaw, 4.0)
            roll = add_noise(np.zeros(n), 3.0)

        elif context == "teacher left":
            # Academic consolidation then social
            pitch = blend_segments(n, [
                (0, 30, -5),    # stands, walks to peer
                (30, 70, -8),   # discusses content point
                (70, 100, -18), # writing at own desk
                (100, 140, -5), # walks to note-comparison group
                (140, 220, -8), # animated content discussion
                (220, 260, -18),# returns, updates notes
                (260, 300, -20),# organizing, highlighting
                (300, 360, -18),# summary writing
                (360, 400, -5), # peer comes to ask
                (400, 460, -5), # shifts to social
                (460, 520, -3), # easy social conversation
                (520, 540, -3), # alert to footsteps → upright
                (540, 600, -4), # social continues
            ])
            yaw = blend_segments(n, [
                (0, 70, -15),   # walking to peer
                (70, 100, 2),   # at own desk
                (100, 220, 20), # at group
                (220, 360, 2),  # own desk
                (360, 600, 15), # social
            ])
            yaw = add_noise(yaw, 5.0)
            roll = add_noise(np.zeros(n), 2.5)

    elif student == "student_V4":
        if context == "lecture":
            # On-task → gradual social drift → recovery
            pitch = blend_segments(n, [
                (0, 70, -3),    # fully attentive
                (70, 135, -18), # writes a note
                (135, 200, -4), # glances right increasing
                (200, 245, -4), # whispered comment
                (245, 300, -5), # peer responds, slight turn
                (300, 350, -4), # oscillating at boundary
                (350, 400, -5), # 7s exchange, stops writing
                (400, 435, -5), # more time right than forward
                (435, 470, -3), # teacher sharp statement → snap forward
                (470, 500, -4), # 15s recovered attention
                (500, 560, -3), # drift resumes
                (560, 600, -5), # fully off-task, gaze low
                (600, 640, -4), # continues peer conversation
                (640, 680, -3), # forward spontaneously
                (680, 700, -5), # peer conversation with gestures
                (700, 730, -4), # views other student answer
                (730, 780, -5), # off-task fully
                (780, 830, -4), # spontaneous self-correction
                (830, 870, -3), # transitional
                (870, 900, -5), # yawn, mild gaze
                (900, 960, -4), # gradual recovery
                (960, 1000, -3),# forward, pen in hand
            ])
            yaw = blend_segments(n, [
                (0, 70, 2),     # forward
                (70, 100, 8),   # glance right (2s)
                (100, 130, 2),  # back
                (130, 160, 10), # 3s look, catches eye
                (160, 200, 4),  # glances increasing
                (200, 230, 12), # whispered comment (partial turn)
                (230, 260, 5),  # peer responds → 20deg turn
                (260, 300, 15), # 5s turn, shoulder rotates
                (300, 340, 8),  # transitional oscillation
                (340, 380, 18), # 7s exchange, smiles
                (380, 420, 22), # more sideways than forward
                (420, 445, 5),  # teacher snap → forward
                (445, 475, 3),  # recovered
                (475, 520, 18), # drift resumes fast
                (520, 580, 25), # fully off-task, 30deg
                (580, 630, 30), # continuous conversation
                (630, 665, 28), # laughs quietly
                (665, 700, 5),  # teacher question → forward check
                (700, 770, 28), # back to conversation
                (770, 810, 5),  # spontaneous self-interrupt
                (810, 850, 3),  # transitional
                (850, 900, 5),  # yawn
                (900, 960, 3),  # recovery
                (960, 1000, 2), # forward, on-task
            ])
            roll = add_noise(np.zeros(n), 2.0)

        elif context == "writing from board":
            # On-task → social drift → triggered recovery → drift → self-recovery
            toggle_period = int(5 * FPS)
            pitch = np.zeros(n)
            for i in range(n):
                t_sec = i / FPS
                if t_sec < 90:  # first 1.5 min: normal toggle
                    cycle = (i % toggle_period) / toggle_period
                    pitch[i] = -24 if cycle < 0.45 else 4
                elif t_sec < 180:  # transitional
                    slow_period = int(8 * FPS)
                    cycle = (i % slow_period) / slow_period
                    pitch[i] = -24 if cycle < 0.5 else 2
                elif t_sec < 300:  # 3-5min: peer-first, task-second
                    very_slow = int(15 * FPS)
                    cycle = (i % very_slow) / very_slow
                    pitch[i] = -6 if cycle < 0.3 else -4  # barely toggling
                elif t_sec < 330:  # 5-5:30: forced recovery
                    cycle = (i % toggle_period) / toggle_period
                    pitch[i] = -24 if cycle < 0.45 else 4
                elif t_sec < 450:  # 5:30-7:30: fully off task
                    pitch[i] = -5  # static, not writing
                elif t_sec < 540:  # 7:30-9: slow recovery
                    slow_period = int(7 * FPS)
                    cycle = (i % slow_period) / slow_period
                    pitch[i] = -22 if cycle < 0.45 else 2
                else:  # 9-10: on-task recovery
                    cycle = (i % toggle_period) / toggle_period
                    pitch[i] = -24 if cycle < 0.45 else 4
            yaw = blend_segments(n, [
                (0, 90, 10),    # board direction
                (90, 150, 14),  # starts looking right more
                (150, 300, 20), # right frequently
                (300, 330, 10), # triggered recovery
                (330, 450, 25), # off-task, right
                (450, 540, 12), # recovering
                (540, 600, 10), # back to board
            ])
            yaw = add_noise(yaw, 3.0)
            roll = add_noise(np.zeros(n), 2.0)

        elif context == "group work":
            # On-task → neighboring table drift → completion recovery
            pitch = blend_segments(n, [
                (0, 100, -8),   # fully engaged, reading task sheet
                (100, 200, -10),# contributing well
                (200, 300, -6), # attention splitting
                (300, 360, -5), # transitional
                (360, 420, -4), # off-task social
                (420, 480, -6), # parallel conversations
                (480, 520, -5), # fully off-task
                (520, 560, -8), # notices group wrapping up → re-engages
                (560, 600, -8), # fully on-task completion
            ])
            yaw = blend_segments(n, [
                (0, 100, 20),   # group center
                (100, 200, 18), # group with glances
                (200, 260, 12), # splitting: group + neighbor
                (260, 300, -15),# neighboring table
                (300, 360, -18),# more neighbor
                (360, 420, -20),# parallel conversations
                (420, 480, -25),# rotated 40deg to neighbor
                (480, 520, -20),# fully off
                (520, 560, 18), # notices completion → group
                (560, 600, 20), # back to group
            ])
            yaw = add_noise(yaw, 4.0)
            roll = add_noise(np.zeros(n), 2.0)

        elif context == "teacher left":
            # Relaxed social + phone + drift
            pitch = blend_segments(n, [
                (0, 40, -3),    # relaxes, turns to peer
                (40, 120, -5),  # easy conversation
                (120, 150, -15),# phone check
                (150, 180, -5), # conversation
                (180, 210, -18),# phone again
                (210, 270, -5), # stands to stretch, sits
                (270, 330, -12),# phone showing peer
                (330, 380, -5), # phone + conversation
                (380, 420, -15),# phone dominant
                (420, 450, -3), # footsteps → snap up
                (450, 480, -12),# phone again
                (480, 520, -5), # walks to other group
                (520, 540, -5), # engages three-way
                (540, 570, -5), # drifts back
                (570, 590, -8), # one more phone check
                (590, 600, -3), # forward-facing ready
            ])
            yaw = blend_segments(n, [
                (0, 120, 15),   # peer conversation
                (120, 210, 8),  # phone
                (210, 270, 5),  # varied
                (270, 380, 12), # peer + phone
                (380, 420, 8),  # phone
                (420, 450, 2),  # alert - forward
                (450, 520, -15),# walks to other group
                (520, 570, -10),# other group
                (570, 600, 3),  # back, forward
            ])
            yaw = add_noise(yaw, 4.0)
            roll = add_noise(np.zeros(n), 2.0)

    # Global smoothing
    pitch = add_noise(smooth_transition(pitch, 9), 1.2)
    yaw = add_noise(smooth_transition(yaw, 9), 1.5)
    roll = smooth_transition(roll, 7)
    return pitch, yaw, roll


# ─────────────────────────────────────────────────
# GAZE GENERATION
# ─────────────────────────────────────────────────

def gen_gaze(student, context):
    n = FRAMES_PER_CONTEXT
    gx = np.zeros(n)
    gy = np.zeros(n)

    if student == "student_V1":
        if context == "lecture":
            # Starts forward, progressively drifts down
            gx = add_noise(np.ones(n) * 0.02, 0.02)  # center
            # gy drifts from level to down as fatigue builds
            gy = np.zeros(n)
            for i in range(n):
                t = i / (n - 1)
                gy[i] = 0.06 - t * 0.30  # starts slightly up, ends deeply down
            gy = smooth_transition(gy, 15)
            gy = add_noise(gy, 0.02)

        elif context == "writing from board":
            # Toggle that degrades: starts board-up, ends desk-down
            for i in range(n):
                t = i / (n - 1)
                if t < 0.6:  # first 6 min: toggling
                    period = int((5 + t * 10) * FPS)
                    cycle = (i % max(period, 1)) / max(period, 1)
                    if cycle < 0.45:
                        gy[i] = -0.18  # desk
                    else:
                        gy[i] = 0.12 - t * 0.15  # board (degrading)
                else:
                    gy[i] = -0.20  # stuck looking down
            gx = add_noise(np.ones(n) * 0.05, 0.02)

        elif context == "group work":
            gx = add_noise(np.ones(n) * 0.08, 0.04)
            # Progressive downward as fatigue deepens
            gy = np.zeros(n)
            for i in range(n):
                t = i / (n - 1)
                gy[i] = -0.05 - t * 0.20
            gy = add_noise(smooth_transition(gy, 11), 0.03)

        elif context == "teacher left":
            gx = add_noise(np.zeros(n), 0.02)
            gy = blend_segments(n, [
                (0, 100, -0.18), (100, 300, -0.25),
                (300, 450, -0.30),  # head in arms
                (450, 540, -0.22),  # partial lift
                (540, 600, -0.20),
            ])

    elif student == "student_V2":
        if context == "lecture":
            # Fixed-point stare, no saccades
            gx = add_noise(np.ones(n) * 0.01, 0.008)  # extremely stable
            gy = add_noise(np.ones(n) * 0.04, 0.008)   # forward-level
            # One lateral glance at 9:10 → 1 second
            s, e = time_range(550, 552)
            gx[s:e] = -0.18
        elif context == "writing from board":
            # Fixed board stare, near-zero saccadic movement
            gx = add_noise(np.ones(n) * 0.05, 0.008)
            gy = add_noise(np.ones(n) * 0.08, 0.01)
            # Sparse fake toggles
            for t in [80, 175, 220, 280, 350, 460, 510]:
                s, e = time_range(t, t + 3)
                gy[s:e] = -0.15
        elif context == "group work":
            # Correct social gaze patterns (surface compliance)
            gx = blend_segments(n, [(0, 600, 0.10)])
            for t in [30, 90, 150, 200, 270, 340, 400, 460, 530]:
                s, e = time_range(t, t + 8)
                gx[s:e] = np.random.uniform(0.05, 0.18)
            gx = add_noise(gx, 0.03)
            gy = add_noise(np.ones(n) * 0.02, 0.02)
        elif context == "teacher left":
            gx = add_noise(np.zeros(n) + 0.02, 0.02)
            gy = blend_segments(n, [
                (0, 110, 0.03), (110, 200, 0.06),  # peer conv
                (200, 420, 0.02), (420, 500, -0.08),  # reading
                (500, 600, 0.02),
            ])

    elif student == "student_V3":
        if context == "lecture":
            # Strong center gaze on teacher, occasional rapid note-writing dips
            gx = add_noise(np.ones(n) * 0.02, 0.02)
            gy = blend_segments(n, [
                (0, 50, 0.08),   # forward at teacher (up)
                (50, 100, -0.16),# writing
                (100, 140, 0.10),# teacher
                (140, 200, -0.18),# writing
                (200, 240, 0.08),# teacher
                (240, 270, -0.15),# writing
                (270, 330, 0.10),# teacher, question
                (330, 370, 0.08),# hand up, answer
                (370, 420, -0.18),# writing
                (420, 470, 0.10),# teacher, pen tap
                (470, 520, -0.16),# writing
                (520, 560, 0.08),# teacher, nods
                (560, 580, -0.18),# writing
                (580, 600, 0.08),# teacher
            ])
        elif context == "writing from board":
            # Fast accurate toggles
            toggle_period = int(3.5 * FPS)
            for i in range(n):
                cycle = (i % toggle_period) / toggle_period
                if cycle < 0.40:
                    gy[i] = -0.20  # desk
                else:
                    gy[i] = 0.15   # board (UP gaze)
            gx = add_noise(np.ones(n) * 0.06, 0.02)
        elif context == "group work":
            gx = blend_segments(n, [
                (0, 200, 0.15), (200, 400, 0.18),
                (400, 600, 0.12),
            ])
            gx = add_noise(gx, 0.04)
            gy = add_noise(np.zeros(n) + 0.03, 0.03)
        elif context == "teacher left":
            # Content-driven: notes, then social
            gx = blend_segments(n, [
                (0, 70, -0.10),   # walking to peer
                (70, 100, 0.02),  # own desk
                (100, 220, 0.14), # at group
                (220, 400, 0.02), # notes
                (400, 600, 0.12), # social
            ])
            gx = add_noise(gx, 0.04)
            gy = add_noise(np.zeros(n) + 0.02, 0.04)

    elif student == "student_V4":
        if context == "lecture":
            gx = blend_segments(n, [
                (0, 70, 0.03),   # center
                (70, 130, 0.10), # increasing right glances
                (130, 200, 0.12),# catching peer's eye
                (200, 250, 0.15),# whispers
                (250, 340, 0.18),# oscillating boundary
                (340, 420, 0.22),# more right than forward
                (420, 445, 0.03),# teacher snap → forward
                (445, 475, 0.04),# recovered
                (475, 580, 0.25),# drift resumes
                (580, 640, 0.28),# fully right
                (640, 700, 0.05),# brief forward
                (700, 780, 0.25),# back right
                (780, 850, 0.05),# self-interrupt
                (850, 900, 0.04),# transitional
                (900, 1000, 0.03),# recovery
            ])
            gy = blend_segments(n, [
                (0, 200, 0.06),   # teacher level
                (200, 420, 0.03), # dropping
                (420, 445, 0.06), # recovery
                (445, 580, 0.02), # low
                (580, 850, 0.01), # low
                (850, 1000, 0.05),# recovery
            ])
        elif context == "writing from board":
            # Similar to lecture drift pattern but with board
            gx = blend_segments(n, [
                (0, 90, 0.06),   # board
                (90, 180, 0.12), # starts looking right
                (180, 300, 0.18),# peer-first
                (300, 330, 0.06),# triggered recovery
                (330, 450, 0.22),# off-task right
                (450, 540, 0.10),# recovering
                (540, 600, 0.06),# board
            ])
            gy = blend_segments(n, [
                (0, 90, 0.0),    # toggling
                (90, 300, -0.05),# less board looking
                (300, 330, 0.0), # recovery
                (330, 450, -0.02),# static
                (450, 600, 0.0), # recovery
            ])
            # Add some toggles in on-task periods
            for i in range(n):
                t_sec = i / FPS
                if t_sec < 90 or (300 < t_sec < 330) or t_sec > 540:
                    period = int(5 * FPS)
                    cycle = (i % period) / period
                    if cycle < 0.45:
                        gy[i] = -0.18
                    else:
                        gy[i] = 0.12
        elif context == "group work":
            gx = blend_segments(n, [
                (0, 200, 0.12),  # group
                (200, 300, -0.08),# neighbor glances
                (300, 500, -0.18),# neighbor
                (500, 600, 0.12), # back to group
            ])
            gx = add_noise(gx, 0.04)
            gy = add_noise(np.zeros(n) + 0.02, 0.03)
        elif context == "teacher left":
            gx = blend_segments(n, [
                (0, 120, 0.12),  # peer
                (120, 210, -0.05),# phone
                (210, 380, 0.10), # peer + phone
                (380, 450, 0.02), # alert
                (450, 570, -0.10),# other group
                (570, 600, 0.03), # forward
            ])
            gx = add_noise(gx, 0.04)
            gy = add_noise(np.zeros(n) + 0.01, 0.03)

    gx = add_noise(smooth_transition(gx, 7), 0.012)
    gy = add_noise(smooth_transition(gy, 7), 0.012)
    return gx, gy


# ─────────────────────────────────────────────────
# ACTION UNITS (smile, fatigue, yawning, talking, expressiveness)
# KEY FIX: Proper yawning and talking density
# ─────────────────────────────────────────────────

def gen_action_units(student, context):
    n = FRAMES_PER_CONTEXT
    smile = np.zeros(n, dtype=bool)
    fatigue = np.zeros(n, dtype=bool)
    yawning = np.zeros(n, dtype=bool)
    talking = np.zeros(n, dtype=bool)
    expressiveness = np.zeros(n)

    if student == "student_V1":
        if context == "lecture":
            # Progressive fatigue with 3 yawns, blink rate increasing
            expressiveness = add_noise(np.ones(n) * 0.25, 0.05)
            # Progressive fatigue: ramps from 0 to 1 over 10 min
            for i in range(n):
                t = i / (n - 1)
                if t > 0.15:  # fatigue starts at ~1:30
                    fatigue[i] = np.random.random() < (t - 0.15) * 1.2 # probability ramps
            # 3 yawns: at 3:10, 4:45, 6:20 — each larger and longer
            # Yawn 1: moderate, 2s, partially covered
            s, e = time_range(190, 193)
            yawning[s:e] = True
            # Yawn 2: larger, 2.5s, less suppressed
            s, e = time_range(285, 289)
            yawning[s:e] = True
            # Yawn 3: largest, uncovered, 3s
            s, e = time_range(380, 385)
            yawning[s:e] = True
            # Also sprinkle micro-yawns / suppressed yawns
            for t in [150, 240, 340, 450, 520, 560]:
                s, e = time_range(t, t + 1)
                yawning[s:e] = np.random.random() < 0.5

        elif context == "writing from board":
            expressiveness = add_noise(np.ones(n) * 0.20, 0.04)
            for i in range(n):
                t = i / (n - 1)
                if t > 0.10:
                    fatigue[i] = np.random.random() < (t - 0.10) * 1.3
            # 3 yawns: 1:35, 3:30, 6:00
            for yawn_time, dur in [(95, 2.5), (210, 3.0), (360, 3.5)]:
                s, e = time_range(yawn_time, yawn_time + dur)
                yawning[s:e] = True

        elif context == "group work":
            expressiveness = add_noise(np.ones(n) * 0.12, 0.03)
            # Enters already deeply fatigued
            fatigue[:] = True
            # Yawns: before 1min, 5:10
            s, e = time_range(70, 74)
            yawning[s:e] = True
            s, e = time_range(310, 316)
            yawning[s:e] = True
            # Very sparse talking (brief responses)
            for t in [25, 135, 210, 395]:
                s, e = time_range(t, t + 3)
                talking[s:e] = True

        elif context == "teacher left":
            expressiveness = add_noise(np.ones(n) * 0.05, 0.02)
            fatigue[:] = True
            # Biggest yawn of session at 1:35
            s, e = time_range(95, 100)
            yawning[s:e] = True
            # One brief word at ~4:00 and ~8:00
            for t in [240, 480]:
                s, e = time_range(t, t + 2)
                talking[s:e] = True

    elif student == "student_V2":
        if context == "lecture":
            expressiveness = add_noise(np.ones(n) * 0.03, 0.01)  # blank face
            # NOT fatigued — just zoned out
            # One isolated yawn at 4:20 (not fatigue cascade)
            s, e = time_range(260, 263)
            yawning[s:e] = True

        elif context == "writing from board":
            expressiveness = add_noise(np.ones(n) * 0.03, 0.01)
            # One yawn at 6:20
            s, e = time_range(380, 383)
            yawning[s:e] = True

        elif context == "group work":
            expressiveness = add_noise(np.ones(n) * 0.10, 0.03)
            # Surface-correct social: periodic brief talking
            talking_windows = [(50, 58), (120, 130), (170, 178), (240, 250),
                              (330, 338), (400, 408), (480, 488), (560, 568)]
            for ts, te in talking_windows:
                s, e = time_range(ts, te)
                talking[s:e] = True
            # One controlled small smile at 2:45
            s, e = time_range(165, 167)
            smile[s:e] = True
            # One yawn at 6:00
            s, e = time_range(360, 363)
            yawning[s:e] = True

        elif context == "teacher left":
            expressiveness = add_noise(np.ones(n) * 0.06, 0.02)
            # Brief social conversation 0:45-1:35
            s, e = time_range(45, 110)
            talking[s:e] = True
            # Brief reply at 2:45
            s, e = time_range(165, 170)
            talking[s:e] = True
            # Brief reply at 7:00
            s, e = time_range(420, 430)
            talking[s:e] = True
            # Yawn at 3:30
            s, e = time_range(210, 213)
            yawning[s:e] = True

    elif student == "student_V3":
        if context == "lecture":
            expressiveness = add_noise(np.ones(n) * 0.45, 0.08)
            # Talking: answer at 3:30, question at 8:00
            s, e = time_range(210, 218)
            talking[s:e] = True
            s, e = time_range(480, 490)
            talking[s:e] = True
            # Hand raise nods (no yawning, no fatigue!)
            # One single tiny yawn at 8:00 (brief, no cascade)
            s, e = time_range(480, 482)
            yawning[s:e] = True

        elif context == "writing from board":
            expressiveness = add_noise(np.ones(n) * 0.35, 0.06)
            # Question at 4:00
            s, e = time_range(240, 248)
            talking[s:e] = True
            # One yawn at 8:00 (single minimal event)
            s, e = time_range(480, 482)
            yawning[s:e] = True

        elif context == "group work":
            expressiveness = add_noise(np.ones(n) * 0.65, 0.10)
            # HEAVY talking — this is the key fix! V3 is the most vocal
            # Talking ~70% of the time, only pausing to listen
            talking[:] = True
            listen_windows = [(60, 80), (140, 160), (240, 260),
                             (340, 350), (440, 450), (530, 545)]
            for ts, te in listen_windows:
                s, e = time_range(ts, te)
                talking[s:e] = False
            # Genuine laughs
            for laugh_time in [225, 365]:
                s, e = time_range(laugh_time, laugh_time + 5)
                smile[s:e] = True

        elif context == "teacher left":
            expressiveness = add_noise(np.ones(n) * 0.50, 0.08)
            # Content discussion then social
            # Talking during content exchanges and social
            talking_windows = [(20, 70), (100, 220), (350, 400), (420, 600)]
            for ts, te in talking_windows:
                s, e = time_range(ts, te)
                talking[s:e] = True
            # Social smiles
            for t in [195, 400, 470, 540]:
                s, e = time_range(t, t + 6)
                smile[s:e] = True

    elif student == "student_V4":
        if context == "lecture":
            expressiveness = add_noise(np.ones(n) * 0.30, 0.05)
            # Progressive talking: starts at 0, ramps up with social drift
            # First whisper at 2:00
            s, e = time_range(120, 124)
            talking[s:e] = True
            # Peer responds at 2:20
            s, e = time_range(140, 145)
            talking[s:e] = True
            # Exchange at 2:45
            s, e = time_range(165, 172)
            talking[s:e] = True
            # 3:10 exchange
            s, e = time_range(190, 198)
            talking[s:e] = True
            # 3:30 7s exchange
            s, e = time_range(210, 222)
            talking[s:e] = True
            # Gap (teacher snaps)
            # Resume social after 5:30: continuous
            s, e = time_range(330, 420)
            talking[s:e] = True
            # Off-task period: constant whispers 6:00–8:00
            s, e = time_range(360, 480)
            talking[s:e] = True
            # Spontaneous break, then brief at end
            s, e = time_range(530, 545)
            talking[s:e] = True
            # Smiles
            for t in [145, 210, 380, 420]:
                s, e = time_range(t, t + 4)
                smile[s:e] = True
            # One yawn at 9:10 (late, social not fatigue)
            s, e = time_range(550, 553)
            yawning[s:e] = True

        elif context == "writing from board":
            expressiveness = add_noise(np.ones(n) * 0.28, 0.05)
            # Progressive talking mirrors drift
            for ts, te in [(70, 75), (100, 108), (140, 152), (180, 195),
                          (220, 240), (260, 330), (340, 450)]:
                s, e = time_range(ts, te)
                talking[s:e] = True
            # Laugh at 3:10
            s, e = time_range(190, 194)
            smile[s:e] = True

        elif context == "group work":
            expressiveness = add_noise(np.ones(n) * 0.40, 0.07)
            # Good talking initially, then splits to neighbor
            talking_windows = [(15, 60), (70, 100), (120, 160),
                              (180, 220), (250, 320), (340, 380),
                              (400, 500), (530, 580)]
            for ts, te in talking_windows:
                s, e = time_range(ts, te)
                talking[s:e] = True
            # Smiles
            for t in [80, 170, 300, 520]:
                s, e = time_range(t, t + 5)
                smile[s:e] = True

        elif context == "teacher left":
            expressiveness = add_noise(np.ones(n) * 0.45, 0.06)
            # Continuous social talking
            talking[:] = True
            # Brief phone-checking pauses
            for ts, te in [(120, 135), (145, 155), (270, 285), (380, 400),
                          (450, 465), (570, 582)]:
                s, e = time_range(ts, te)
                talking[s:e] = False
            # Smiles
            for t in [50, 130, 210, 330, 500]:
                s, e = time_range(t, t + 6)
                smile[s:e] = True

    expressiveness = np.clip(expressiveness, 0, 1)
    return smile, fatigue, yawning, talking, expressiveness


# ─────────────────────────────────────────────────
# BODY / POSTURE GENERATION
# KEY FIX: Proper slouching for V1, standing for V3
# ─────────────────────────────────────────────────

def gen_body(student, context):
    n = FRAMES_PER_CONTEXT
    posture = np.full(n, "sitting", dtype=object)
    hand_raised = np.zeros(n, dtype=int)
    disp_score = np.zeros(n)

    if student == "student_V1":
        if context == "lecture":
            posture[:] = "sitting"
            # Progressive slouching from ~5:30 onward
            s, e = time_range(330, 450)
            posture[s:e] = "slouching"
            s, e = time_range(450, 600)
            posture[s:e] = "slouching"
            # Very low displacement (trying to stay still)
            disp_score = add_noise(np.ones(n) * 0.03, 0.01)
            # Self-correction at 6:45 → brief sitting
            s, e = time_range(405, 420)
            posture[s:e] = "sitting"

        elif context == "writing from board":
            posture[:] = "sitting"
            s, e = time_range(300, 600)
            posture[s:e] = "slouching"
            disp_score = add_noise(np.ones(n) * 0.04, 0.012)
            # Post-correction windows
            s, e = time_range(310, 325)
            posture[s:e] = "sitting"

        elif context == "group work":
            posture[:] = "slouching"  # enters already slouched
            disp_score = add_noise(np.ones(n) * 0.02, 0.008)
            # Brief corrections
            s, e = time_range(130, 140)
            posture[s:e] = "sitting"
            s, e = time_range(250, 260)
            posture[s:e] = "sitting"

        elif context == "teacher left":
            posture[:] = "slouching"
            disp_score = add_noise(np.ones(n) * 0.01, 0.004)

    elif student == "student_V2":
        if context == "lecture":
            posture[:] = "sitting"  # perfectly upright throughout
            disp_score = add_noise(np.ones(n) * 0.005, 0.002)  # near-zero

        elif context == "writing from board":
            posture[:] = "sitting"
            disp_score = add_noise(np.ones(n) * 0.008, 0.003)

        elif context == "group work":
            posture[:] = "sitting"
            disp_score = add_noise(np.ones(n) * 0.015, 0.005)

        elif context == "teacher left":
            posture[:] = "sitting"
            disp_score = add_noise(np.ones(n) * 0.006, 0.002)

    elif student == "student_V3":
        if context == "lecture":
            posture[:] = "sitting"
            # High displacement from constant fidgeting
            disp_score = add_noise(np.ones(n) * 0.25, 0.06)
            # Hand raises
            s, e = time_range(210, 220)
            hand_raised[s:e] = 1
            s, e = time_range(370, 380)
            hand_raised[s:e] = 1
            s, e = time_range(480, 490)
            hand_raised[s:e] = 1

        elif context == "writing from board":
            posture[:] = "sitting"
            # Very high displacement
            disp_score = add_noise(np.ones(n) * 0.28, 0.07)
            # Semi-standing to see board
            for st in [135, 360, 530]:
                s, e = time_range(st, st + 5)
                posture[s:e] = "standing"
            # Hand raise at 4:00
            s, e = time_range(240, 248)
            hand_raised[s:e] = 1

        elif context == "group work":
            posture[:] = "sitting"
            # Very high displacement
            disp_score = add_noise(np.ones(n) * 0.30, 0.08)
            # Standing 3x  (at 2:00, 4:20, 8:00)
            for st in [120, 260, 480]:
                s, e = time_range(st, st + 8)
                posture[s:e] = "standing"

        elif context == "teacher left":
            # Walking and standing much of the time
            posture[:] = "sitting"
            # Walking to peer and back
            s, e = time_range(0, 70)
            posture[s:e] = "standing"
            s, e = time_range(100, 220)
            posture[s:e] = "standing"  # at other group
            s, e = time_range(260, 270)
            posture[s:e] = "standing"  # stretch
            disp_score = add_noise(np.ones(n) * 0.22, 0.06)

    elif student == "student_V4":
        if context == "lecture":
            posture[:] = "sitting"
            # Low physical activity — social drift is mental not physical
            disp_score = add_noise(np.ones(n) * 0.04, 0.015)

        elif context == "writing from board":
            posture[:] = "sitting"
            disp_score = add_noise(np.ones(n) * 0.05, 0.015)

        elif context == "group work":
            posture[:] = "sitting"
            disp_score = add_noise(np.ones(n) * 0.06, 0.02)

        elif context == "teacher left":
            posture[:] = "sitting"
            # Stand + walk
            s, e = time_range(130, 140)
            posture[s:e] = "standing"
            s, e = time_range(360, 394)
            posture[s:e] = "standing"  # walks to other group
            disp_score = add_noise(np.ones(n) * 0.05, 0.015)
            # Walking displacement
            s, e = time_range(360, 394)
            disp_score[s:e] = add_noise(np.ones(e-s) * 0.20, 0.04)

    disp_score = np.clip(disp_score, 0, 1)
    return posture, hand_raised, disp_score


# ─────────────────────────────────────────────────
# CLASSIFICATION (matches pipeline's score_behaviors.py input)
# ─────────────────────────────────────────────────

def classify_gaze_h(gx):
    if gx > 0.15: return "Right"
    elif gx < -0.15: return "Left"
    else: return "Center"

def classify_gaze_v(gy):
    if gy > 0.12: return "Up"
    elif gy < -0.12: return "Down"
    else: return "Level"

def classify_pose(pitch):
    """Simplified: Up if pitch > -22, Down if pitch < -22"""
    if pitch > -22:
        return "Up"
    else:
        return "Down"


# ─────────────────────────────────────────────────
# MAIN GENERATOR — produces all_raw_clean_labels.csv
# ─────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  SYNTHETIC DATA GENERATOR V2")
    print("  Fixing dead features: yawning, talking, slouching, gaze_up")
    print("=" * 60)

    rows = []
    frame_counter = 0

    for context in CONTEXTS:
        print(f"\n[CONTEXT] {context}")
        for student in STUDENTS:
            print(f"  Generating {student}...")

            pitch, yaw, roll_arr = gen_head_pose(student, context)
            gx, gy = gen_gaze(student, context)
            smile, fatigue, yawning, talking, expressiveness = gen_action_units(student, context)
            posture, hand_raised, disp_score = gen_body(student, context)

            for i in range(FRAMES_PER_CONTEXT):
                # Classify
                pose_label = classify_pose(pitch[i])
                tilt_label = "No-Tilt"
                gaze_h = classify_gaze_h(gx[i])
                gaze_v = classify_gaze_v(gy[i])

                # Gaze stability: smoother gaze = higher stability
                stab = round(np.clip(1.0 - abs(gx[i]) * 2 - abs(gy[i]) * 0.5, 0.4, 1.0), 4)
                ehd = round(abs(gx[i] - yaw[i] * 0.0175) + abs(gy[i] - pitch[i] * 0.0175), 4)

                rows.append({
                    "frame_id": frame_counter,
                    "persistent_id": student,
                    "context": context,
                    "pose_label": pose_label,
                    "tilt_label": tilt_label,
                    "gaze_h_label": gaze_h,
                    "gaze_v_label": gaze_v,
                    "gaze_stability": stab,
                    "eye_head_divergence": ehd,
                    "genuine_smile": bool(smile[i]),
                    "fatigue_indicator": bool(fatigue[i]),
                    "yawning": bool(yawning[i]),
                    "talking_flag": bool(talking[i]),
                    "expressiveness_score": round(float(expressiveness[i]), 4),
                    "posture": posture[i],
                    "hand_raised": int(hand_raised[i]),
                    "disp_score": round(float(disp_score[i]), 4),
                })
                frame_counter += 1

    df = pd.DataFrame(rows)

    # Save
    output_path = "all_raw_clean_labels.csv"
    df.to_csv(output_path, index=False)
    print(f"\n{'=' * 60}")
    print(f"  SAVED: {output_path}")
    print(f"  Total frames: {len(df)}")
    print(f"  Students: {', '.join(STUDENTS)}")
    print(f"  Contexts: {', '.join(CONTEXTS)}")
    print(f"{'=' * 60}")

    # ─── Feature activation summary ───
    print("\n--- Feature Activation Rates ---")
    total = len(df)
    for feat, col in [("Yawning", "yawning"), ("Talking", "talking_flag"),
                      ("Fatigue", "fatigue_indicator"), ("Smile", "genuine_smile"),
                      ("Hand Raised", "hand_raised")]:
        count = df[col].sum()
        pct = count / total * 100
        print(f"  {feat:15s}: {count:6d} frames ({pct:5.2f}%)")

    print("\n--- Gaze Vertical Distribution ---")
    for v in ["Up", "Level", "Down"]:
        count = (df["gaze_v_label"] == v).sum()
        pct = count / total * 100
        print(f"  Gaze {v:6s}: {count:6d} frames ({pct:5.2f}%)")

    print("\n--- Posture Distribution ---")
    for p in ["sitting", "slouching", "standing"]:
        count = (df["posture"] == p).sum()
        pct = count / total * 100
        print(f"  {p:12s}: {count:6d} frames ({pct:5.2f}%)")

    print("\n--- Per-Student Feature Rates ---")
    for student in STUDENTS:
        sdf = df[df["persistent_id"] == student]
        sn = len(sdf)
        yawn_pct = sdf["yawning"].sum() / sn * 100
        talk_pct = sdf["talking_flag"].sum() / sn * 100
        fat_pct = sdf["fatigue_indicator"].sum() / sn * 100
        slouch_pct = (sdf["posture"] == "slouching").sum() / sn * 100
        gaze_up_pct = (sdf["gaze_v_label"] == "Up").sum() / sn * 100
        print(f"  {student}: yawn={yawn_pct:.1f}% talk={talk_pct:.1f}% "
              f"fatigue={fat_pct:.1f}% slouch={slouch_pct:.1f}% gaze_up={gaze_up_pct:.1f}%")


if __name__ == "__main__":
    main()
