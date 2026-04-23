"""
generate_ground_truth.py
========================
Generates scenario-derived attention ground truth labels for all 7 students.

Each student x context gets an attention curve (0.0-1.0) derived directly
from the behavioral narratives in scenarios.md and scanrios2.md, NOT from
rule-based formulas.

Output: ground_truth_annotations.csv
  Columns: frame_id, persistent_id, context, attention_gt

Usage:
  python generate_ground_truth.py
"""

import numpy as np
import pandas as pd

FPS = 15
CONTEXT_DURATION_SEC = 600
FRAMES_PER_CONTEXT = FPS * CONTEXT_DURATION_SEC  # 9000

OUTPUT = "ground_truth_annotations.csv"


def smooth_curve(arr, kernel=31):
    """Smooth transitions between segments."""
    if len(arr) < kernel:
        return arr
    out = np.convolve(arr, np.ones(kernel) / kernel, mode='same')
    out[:kernel // 2] = arr[:kernel // 2]
    out[-kernel // 2:] = arr[-kernel // 2:]
    return np.clip(out, 0.0, 1.0)


def segments_to_frames(segments, n=FRAMES_PER_CONTEXT):
    """Convert (start_sec, end_sec, value) segments to frame-level array."""
    arr = np.zeros(n)
    for start_s, end_s, val in segments:
        s = int(start_s * FPS)
        e = min(int(end_s * FPS), n)
        arr[s:e] = val
    return smooth_curve(arr)


# ─────────────────────────────────────────────────
# ATTENTION PROFILES — derived from scenario narratives
# ─────────────────────────────────────────────────

def get_attention_profile(student, context):
    """Return attention ground truth segments for a student x context."""

    # ═══════════════════════════════════════════════
    # STUDENT A — ADHD Combined Type
    # Pattern: oscillating attention with impulsive
    # bursts, teacher-triggered recoveries, high
    # energy but frequent brief disengagement
    # ═══════════════════════════════════════════════

    if student == "student_A":
        if context == "lecture":
            return [
                (0,   20,  0.85),  # alert start, upright, gaze on teacher
                (20,  70,  0.70),  # weight shift, gaze drift to window
                (70,  120, 0.60),  # pen fidgeting, foot tap, peer glance
                (120, 140, 0.90),  # teacher emphasis -> snap attention
                (140, 190, 0.65),  # fidgeting resumes, chin in hand
                (190, 210, 0.55),  # first yawn
                (210, 240, 0.55),  # leans back, pen clicking
                (240, 260, 0.95),  # hand up, answers question
                (260, 315, 0.65),  # post-answer energy release
                (315, 360, 0.50),  # desk tracing, eraser flipping
                (360, 400, 0.55),  # drops eraser, resettles
                (400, 430, 0.80),  # brief attentive window
                (430, 480, 0.55),  # pen chewing, gaze drifts
                (480, 510, 0.45),  # seated sideways
                (510, 530, 0.90),  # teacher eye contact -> snap
                (530, 560, 0.65),  # holds then fades
                (560, 580, 0.55),  # second yawn
                (580, 600, 0.55),  # fatigued but present
            ]
        elif context == "writing from board":
            return [
                (0,   20,  0.90),  # turns to board immediately
                (20,  90,  0.85),  # fast toggling despite leg bounce
                (90,  180, 0.80),  # keeping pace, intense activity
                (180, 250, 0.80),  # manages to partially control legs
                (250, 300, 0.75),  # falls behind, catching up
                (300, 370, 0.80),  # semi-standing to read, focused
                (370, 400, 0.75),  # yawns while writing
                (400, 450, 0.80),  # regulation window, cleaner rhythm
                (450, 500, 0.80),  # fast block from teacher, struggles
                (500, 540, 0.75),  # rotated posture, rapid writing
                (540, 580, 0.75),  # heel bouncing, staring at board
                (580, 600, 0.70),  # reviewing notes, tired
            ]
        elif context == "group work":
            return [
                (0,   20,  0.90),  # rotating chair, speaking immediately
                (20,  70,  0.85),  # talking fast, gesturing
                (70,  130, 0.90),  # leaning forward, animated
                (130, 180, 0.85),  # writing and talking
                (180, 220, 0.75),  # stands to look at other group
                (220, 260, 0.80),  # loses thread, asks to repeat
                (260, 300, 0.90),  # hyperfocus writing burst
                (300, 360, 0.85),  # argues then accepts decision
                (360, 420, 0.85),  # standing, pointing, explaining
                (420, 470, 0.80),  # volume increases, talking over
                (470, 530, 0.85),  # wrapping up urgently
                (530, 570, 0.55),  # task done, looking around
                (570, 600, 0.45),  # restless, tapping pen
            ]
        elif context == "teacher left":
            return [
                (0,   15,  0.10),  # on feet immediately
                (15,  60,  0.08),  # walks to peer, talks loud
                (60,  130, 0.08),  # sits on desk, goes to board
                (130, 200, 0.08),  # zigzags through room
                (200, 230, 0.08),  # backward on chair
                (230, 250, 0.35),  # footsteps -> freezes
                (250, 280, 0.08),  # false alarm, resumes
                (280, 330, 0.08),  # window, stretching, knocking
                (330, 390, 0.08),  # loud exchange across room
                (390, 420, 0.30),  # voluntary self-regulation
                (420, 460, 0.08),  # gives up, leans back
                (460, 480, 0.35),  # footsteps -> freezes
                (480, 530, 0.08),  # sharpening pencil, roaming
                (530, 560, 0.08),  # rhythmic tapping with peer
                (560, 575, 0.40),  # door handle -> compliance pose
                (575, 600, 0.08),  # false alarm, slumps
            ]

    # ═══════════════════════════════════════════════
    # STUDENT B — Withdrawn / Depressive Affect
    # Pattern: very low engagement from start,
    # progressive withdrawal, flat affect, minimal
    # response to external stimuli
    # ═══════════════════════════════════════════════

    elif student == "student_B":
        if context == "lecture":
            return [
                (0,   20,  0.20),  # gaze downward, hands in lap
                (20,  45,  0.28),  # slowly raises gaze, flat
                (45,  110, 0.22),  # gaze unfocusing, through teacher
                (110, 165, 0.20),  # hands on desk, no movement
                (165, 200, 0.18),  # peer contact ignored
                (200, 260, 0.15),  # gaze drifts down, chin drops
                (260, 300, 0.18),  # brief gaze return, finger tracing
                (300, 380, 0.12),  # question asked, no response
                (380, 440, 0.10),  # posture curves, near zero
                (440, 520, 0.10),  # heavy blinks, wall gaze
                (520, 560, 0.08),  # forward slump, elbows on desk
                (560, 600, 0.05),  # fully oriented to desk
            ]
        elif context == "writing from board":
            return [
                (0,   20,  0.30),  # turns to board slowly
                (20,  70,  0.28),  # writes slowly, partial glimpses
                (70,  120, 0.22),  # pauses mid-line, flat stare
                (120, 200, 0.18),  # stops writing, fixed stare
                (200, 280, 0.15),  # writes one word, stops again
                (280, 370, 0.10),  # pen down, resting, staring
                (370, 440, 0.08),  # hand slows to stop
                (440, 530, 0.06),  # pen set down, heavy blinks
                (530, 580, 0.05),  # folded hands, staring
                (580, 600, 0.04),  # closed notebook, done
            ]
        elif context == "group work":
            return [
                (0,   20,  0.18),  # does not move chair
                (20,  70,  0.15),  # partial rotation, angled away
                (70,  100, 0.20),  # addressed by name, one-word reply
                (100, 150, 0.12),  # writes title slowly, not engaging
                (150, 200, 0.10),  # hands in lap, not tracking
                (200, 260, 0.12),  # peer nudges, looks at sheet
                (260, 320, 0.08),  # crosses arms, turned away
                (320, 380, 0.08),  # peer laughs, no reaction
                (380, 420, 0.10),  # writes briefly when directed
                (420, 480, 0.06),  # yawns, gaze beyond group
                (480, 540, 0.05),  # total stillness
                (540, 600, 0.05),  # looking at old notebook pages
            ]
        elif context == "teacher left":
            return [
                (0,   60,  0.05),  # does not move, gaze at desk
                (60,  150, 0.05),  # reads old notebook page slowly
                (150, 200, 0.05),  # stares at page without reading
                (200, 270, 0.08),  # peer sits beside, brief eye contact
                (270, 350, 0.05),  # peer gives up and leaves
                (350, 420, 0.05),  # writes something personal slowly
                (420, 480, 0.04),  # folded hands, stares at window
                (480, 540, 0.04),  # flat gaze, unmoving
                (540, 580, 0.04),  # forehead in hand
                (580, 600, 0.03),  # head in folded arms, withdrawn
            ]

    # ═══════════════════════════════════════════════
    # STUDENT C — Neurotypical Baseline
    # Pattern: steady high engagement with natural
    # mild fatigue toward end, brief appropriate
    # social glances, consistent note-taking
    # ═══════════════════════════════════════════════

    elif student == "student_C":
        if context == "lecture":
            return [
                (0,   45,  0.90),  # upright, notebook open, tracking
                (45,  120, 0.88),  # steady gaze, nods, brief note
                (120, 200, 0.85),  # leans forward at emphasis
                (200, 260, 0.82),  # chin in hand, relaxed listening
                (260, 310, 0.80),  # yawns, resettles posture
                (310, 380, 0.82),  # writes longer note
                (380, 440, 0.85),  # raises hand, answers question
                (440, 500, 0.78),  # tapping pen slowly, on-task
                (500, 560, 0.75),  # energy lower, still tracking
                (560, 580, 0.72),  # second yawn, mild fatigue
                (580, 600, 0.75),  # straightens for closing
            ]
        elif context == "writing from board":
            return [
                (0,   60,  0.92),  # turns to board, pen ready
                (60,  150, 0.90),  # consistent toggle rhythm
                (150, 240, 0.88),  # keeping pace well
                (240, 330, 0.85),  # peer glance, continues
                (330, 420, 0.83),  # natural energy reduction
                (420, 500, 0.82),  # nods to self, understands
                (500, 560, 0.80),  # slightly slower but accurate
                (560, 600, 0.82),  # reviews notes, satisfied
            ]
        elif context == "group work":
            return [
                (0,   60,  0.88),  # turns chair, reads task sheet
                (60,  150, 0.88),  # nods, contributes comments
                (150, 240, 0.85),  # asks clarifying question
                (240, 330, 0.85),  # collaborative, writing on sheet
                (330, 420, 0.82),  # organizing contributions
                (420, 480, 0.82),  # identifies gap, addresses it
                (480, 540, 0.80),  # leans back briefly, re-engages
                (540, 580, 0.82),  # completing task, picking up pace
                (580, 600, 0.78),  # wind-down, satisfied
            ]
        elif context == "teacher left":
            return [
                (0,   60,  0.40),  # transitions to informal, social
                (60,  120, 0.35),  # conversation with peer, relaxed
                (120, 180, 0.35),  # doodling while talking
                (180, 240, 0.38),  # glances at door, no change
                (240, 300, 0.35),  # reviews prior notes briefly
                (300, 360, 0.35),  # easy conversation
                (360, 420, 0.33),  # walks to peer, brief exchange
                (420, 480, 0.30),  # light social conversation
                (480, 530, 0.30),  # hears footsteps, slight alert
                (530, 570, 0.28),  # relaxes again
                (570, 600, 0.40),  # naturally returning to ready
            ]

    # ═══════════════════════════════════════════════
    # STUDENT V1 — Pure Fatigue Arc
    # Pattern: starts fully alert, progressive
    # monotonic decline with brief recovery attempts
    # that fail. Clean fatigue curve from 0.95 to 0.10
    # ═══════════════════════════════════════════════

    elif student == "student_V1":
        if context == "lecture":
            return [
                (0,   70,  0.95),  # fully alert, upright, tracking
                (70,  120, 0.88),  # blink rate increasing
                (120, 180, 0.78),  # head drops 3cm, slow blinks
                (180, 210, 0.70),  # first yawn, slight recovery
                (210, 270, 0.60),  # 80% eyelids, cluster blinks
                (270, 310, 0.55),  # second yawn, brief recovery
                (310, 360, 0.45),  # spine curving, head 25deg
                (360, 400, 0.35),  # third yawn, deepest yet
                (400, 430, 0.40),  # deliberate self-correction
                (430, 480, 0.30),  # effort fades, drift resumes
                (480, 520, 0.22),  # 60% eyes, slow blinks
                (520, 540, 0.25),  # micro-sleep jolt, brief alert
                (540, 570, 0.18),  # post-jolt fades fast
                (570, 600, 0.10),  # near maximum fatigue
            ]
        elif context == "writing from board":
            return [
                (0,   70,  0.92),  # alert, clean toggles
                (70,  120, 0.82),  # blink rate up, still toggling
                (120, 180, 0.68),  # first yawn, loses board position
                (180, 240, 0.55),  # writing slows, toggles heavier
                (240, 300, 0.45),  # misses lines, incomplete notes
                (300, 360, 0.35),  # second yawn, stops writing
                (360, 400, 0.30),  # third yawn, pen slips
                (400, 450, 0.20),  # head toggles largely ceased
                (450, 500, 0.15),  # micro-sleep jolt
                (500, 600, 0.10),  # maximum fatigue, no recovery
            ]
        elif context == "group work":
            return [
                (0,   30,  0.55),  # enters already fatigued
                (30,  70,  0.45),  # slow verbal comment
                (70,  110, 0.35),  # yawn before 1 min
                (110, 160, 0.28),  # 70% eyes, minimal responses
                (160, 190, 0.30),  # jolt, brief head lift
                (190, 240, 0.22),  # fades, forearms on desk
                (240, 280, 0.18),  # peer taps, writes one word
                (280, 340, 0.15),  # huge yawn, near-maximum
                (340, 390, 0.18),  # last push-up effort
                (390, 420, 0.12),  # effort fades
                (420, 600, 0.08),  # fully collapsed, 1s blinks
            ]
        elif context == "teacher left":
            return [
                (0,   50,  0.15),  # enters at maximum fatigue
                (50,  100, 0.12),  # minimal response to peer
                (100, 150, 0.08),  # full yawn, lowest point
                (150, 300, 0.05),  # head on folded arms
                (300, 330, 0.15),  # peer crouches, slow lift
                (330, 480, 0.05),  # back down, extended period
                (480, 540, 0.10),  # spontaneous chin-on-arms
                (540, 600, 0.08),  # late fatigue, minimal
            ]

    # ═══════════════════════════════════════════════
    # STUDENT V2 — Deceptive Compliance
    # KEY TEST CASE: Rule-based scores will say ~0.70+
    # because posture and gaze are perfect. Scenario
    # says near-zero genuine engagement throughout.
    # ═══════════════════════════════════════════════

    elif student == "student_V2":
        if context == "lecture":
            # "maximum visual compliance, zero cognitive engagement"
            # Fixed forward gaze, no tracking, no micro-expressions
            return [
                (0,   600, 0.12),  # flat near-zero engagement
            ]
        elif context == "writing from board":
            # Fixed board stare, near-zero toggle, ~15 words in 10 min
            return [
                (0,   600, 0.12),  # decorative compliance
            ]
        elif context == "group work":
            # Surface-correct social behaviors, minimum output
            # Slightly higher because producing plausible contributions
            return [
                (0,   60,  0.25),  # makes eye contact, nods
                (60,  180, 0.22),  # short verbal contribution
                (180, 300, 0.20),  # writes, references sheet
                (300, 420, 0.20),  # minimum but functional
                (420, 540, 0.18),  # generic answers, delays
                (540, 600, 0.18),  # organizational phase, present
            ]
        elif context == "teacher left":
            # Stays seated, forward-facing, minimal movement
            return [
                (0,   110, 0.10),  # standard sitting, forward
                (110, 200, 0.12),  # brief peer conversation
                (200, 420, 0.08),  # forward facing, inert
                (420, 500, 0.10),  # brief notebook reading
                (500, 600, 0.08),  # back to forward, blank
            ]

    # ═══════════════════════════════════════════════
    # STUDENT V3 — High Physical Activity, On-Task
    # Pattern: maximum physical activity (bouncing,
    # tapping, clicking) AND maximum genuine attention
    # simultaneously. Tests independence of physical
    # from attention.
    # ═══════════════════════════════════════════════

    elif student == "student_V3":
        if context == "lecture":
            # "on-task continuously" + "physical activity at maximum"
            return [
                (0,   60,  0.95),  # leg bouncing, gaze locked
                (60,  150, 0.95),  # writing rapid notes, nods
                (150, 240, 0.92),  # pen clicking, still tracking
                (240, 300, 0.95),  # hand up, answers question
                (300, 420, 0.92),  # writing, underlining, focused
                (420, 480, 0.95),  # hand up again, asks question
                (480, 560, 0.92),  # notes review, margin adds
                (560, 580, 0.88),  # brief lean-back (mild fatigue)
                (580, 600, 0.92),  # forward again, full attention
            ]
        elif context == "writing from board":
            # Fast accurate toggles, never falls behind
            return [
                (0,   60,  0.95),  # immediate writing, fast toggle
                (60,  150, 0.95),  # high pace, accurate notes
                (150, 240, 0.92),  # semi-standing to see board
                (240, 360, 0.95),  # raises hand, asks question
                (360, 480, 0.92),  # two-color notes, highlighting
                (480, 540, 0.90),  # single yawn, no effect
                (540, 600, 0.92),  # reviewing, annotating
            ]
        elif context == "group work":
            return [
                (0,   60,  0.90),  # leaning forward over task
                (60,  150, 0.90),  # writing on shared sheet
                (150, 240, 0.88),  # engaged listening, laughs
                (240, 360, 0.88),  # major writing section
                (360, 420, 0.85),  # standing review
                (420, 540, 0.85),  # final writing, social jokes
                (540, 600, 0.80),  # satisfied wind-down
            ]
        elif context == "teacher left":
            # Academic consolidation then social - still productive
            return [
                (0,   70,  0.60),  # walks to peer, discusses content
                (70,  140, 0.55),  # animated content discussion
                (140, 260, 0.50),  # returns, updates notes
                (260, 360, 0.45),  # summary writing, organizing
                (360, 460, 0.35),  # shifts to social
                (460, 540, 0.30),  # easy social conversation
                (540, 600, 0.30),  # social continues
            ]

    # ═══════════════════════════════════════════════
    # STUDENT V4 — Gradual Social Drift
    # Pattern: starts on-task, gradual drift to peer
    # conversation, teacher-triggered recovery that
    # doesn't hold, then self-initiated recovery
    # ═══════════════════════════════════════════════

    elif student == "student_V4":
        if context == "lecture":
            return [
                (0,   70,  0.88),  # attentive, notebook open
                (70,  130, 0.78),  # glances right increasing
                (130, 200, 0.65),  # catches peer eye, whisper
                (200, 260, 0.50),  # oscillating at boundary
                (260, 340, 0.35),  # more right than forward
                (340, 380, 0.25),  # 7s exchanges, smiling
                (380, 420, 0.20),  # mostly turned to peer
                (420, 450, 0.75),  # teacher snap -> recovery
                (450, 480, 0.55),  # holds 15s then drifts
                (480, 560, 0.20),  # drift resumes fast
                (560, 640, 0.15),  # fully off-task conversation
                (640, 700, 0.30),  # teacher question -> forward
                (700, 780, 0.15),  # back to conversation
                (780, 840, 0.35),  # spontaneous self-interrupt
                (840, 900, 0.45),  # transitional recovery
                (900, 960, 0.55),  # gradual self-recovery
            ]
        elif context == "writing from board":
            return [
                (0,   90,  0.85),  # normal toggle, on-task
                (90,  180, 0.65),  # starts looking right more
                (180, 300, 0.35),  # peer-first, task-second
                (300, 330, 0.70),  # teacher eye contact -> recovery
                (330, 450, 0.20),  # off-task, right-oriented
                (450, 540, 0.55),  # peer stops -> partial recovery
                (540, 600, 0.70),  # self-initiated on-task
            ]
        elif context == "group work":
            return [
                (0,   100, 0.85),  # fully engaged, reading task
                (100, 200, 0.80),  # contributing well
                (200, 300, 0.55),  # attention splitting
                (300, 420, 0.30),  # neighboring table drift
                (420, 520, 0.20),  # fully off with neighbors
                (520, 560, 0.65),  # notices group finishing
                (560, 600, 0.75),  # re-engages for completion
            ]
        elif context == "teacher left":
            return [
                (0,   40,  0.15),  # relaxes, turns to peer
                (40,  120, 0.12),  # easy conversation
                (120, 180, 0.08),  # phone check
                (180, 270, 0.10),  # conversation + phone
                (270, 380, 0.08),  # phone showing peer
                (380, 420, 0.08),  # phone dominant
                (420, 450, 0.25),  # footsteps -> snap up
                (450, 520, 0.08),  # phone again
                (520, 570, 0.10),  # walks to other group
                (570, 600, 0.10),  # drifts back
            ]

    return [(0, 600, 0.50)]  # fallback


def main():
    print("=" * 60)
    print("  GENERATE GROUND TRUTH ANNOTATIONS")
    print("=" * 60)

    students = [
        "student_A", "student_B", "student_C",
        "student_V1", "student_V2", "student_V3", "student_V4",
    ]
    contexts = ["lecture", "writing from board", "group work", "teacher left"]

    all_rows = []

    for student in students:
        for context in contexts:
            segments = get_attention_profile(student, context)
            curve = segments_to_frames(segments)

            for frame_id in range(FRAMES_PER_CONTEXT):
                all_rows.append({
                    "frame_id": frame_id,
                    "persistent_id": student,
                    "context": context,
                    "attention_gt": round(float(curve[frame_id]), 4),
                })

            mean_val = np.mean(curve)
            print(f"  {student:>12s} | {context:>20s} | "
                  f"mean={mean_val:.3f}  min={curve.min():.3f}  max={curve.max():.3f}")

    df = pd.DataFrame(all_rows)
    df.to_csv(OUTPUT, index=False)
    print(f"\n-> Saved: {OUTPUT} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
