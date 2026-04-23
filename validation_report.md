# Reverse Engineering Validation Report

> **Purpose:** Prove that the computed behavioral scores faithfully reproduce
> the human-written behavioral narratives from `classroom_observation_scenarios_1.md`.
>
> **Method:** For each (student, context, metric), the narrative was analyzed to extract
> an expected score range. The pipeline's actual mean score is compared against that range.
>
> **Input:** `behavioral_scores_15s.csv` (480 window rows)

---

## Overall Validation Summary

| Metric | Count | Percentage |
|---|---|---|
| Total Checks | 72 | 100% |
| PASS (in range) | 71 | 98.6% |
| CLOSE (within 0.08) | 0 | 0.0% |
| FAIL (out of range) | 1 | 1.4% |

> [!TIP]
> **Validation Grade: STRONG** (99% within or near expected ranges)
> The scoring pipeline faithfully reproduces the behavioral narratives.

---

## student_A -- ADHD Combined Type

**Score: 23/24 PASS, 0 CLOSE**

### Lecture

| Metric | Expected | Actual | Status | Gap | Rationale |
|---|---|---|---|---|---|
| Attention | 0.50 - 0.80 | **0.719** | ✅ PASS | --- | Intermittent focus, frequent drift but snaps back, fidgets constantly |
| Ontask | 0.40 - 0.75 | **0.633** | ✅ PASS | --- | Partially on-task: watches teacher but combined with constant fidgeting |
| Social | 0.00 - 0.15 | **0.030** | ✅ PASS | --- | Minimal social: one hand-raise, brief peer glances, no sustained talk |
| Physical | 0.30 - 0.70 | **0.455** | ✅ PASS | --- | High fidgeting: pen spinning, leg bouncing, weight shifting throughout |
| Impulsivity | 0.05 - 0.30 | **0.136** | ✅ PASS | --- | Moderate: rapid gaze shifts, foot tapping, pen clicking, but not extreme |
| Fatigue | 0.00 - 0.15 | **0.075** | ✅ PASS | --- | Two yawns but mostly energetic/restless, not genuinely tired |

### Writing From Board

| Metric | Expected | Actual | Status | Gap | Rationale |
|---|---|---|---|---|---|
| Attention | 0.50 - 0.80 | **0.706** | ✅ PASS | --- | Head toggles board-to-desk actively, writing fast, but with drift episodes |
| Ontask | 0.30 - 0.70 | **0.569** | ✅ PASS | --- | On-task when writing but loses focus, stands up, talks to peers |
| Social | 0.00 - 0.10 | **0.001** | ✅ PASS | --- | Almost no social interaction during board copying |
| Physical | 0.30 - 0.70 | **0.485** | ✅ PASS | --- | Intense leg bouncing, standing episodes, desk vibration |
| Impulsivity | 0.10 - 0.40 | **0.200** | ✅ PASS | --- | High: rapid head toggling, standing without permission, dropped items |
| Fatigue | 0.00 - 0.10 | **0.013** | ✅ PASS | --- | Energetic throughout, no fatigue signs |

### Group Work

| Metric | Expected | Actual | Status | Gap | Rationale |
|---|---|---|---|---|---|
| Attention | 0.60 - 0.85 | **0.731** | ✅ PASS | --- | Engaged in discussion, talking actively, but with tangents |
| Ontask | 0.55 - 0.85 | **0.711** | ✅ PASS | --- | Participates actively, though sometimes dominates or goes off-topic |
| Social | 0.50 - 0.85 | **0.673** | ✅ PASS | --- | Very high: talking constantly, smiling, looking at peers, hand gestures |
| Physical | 0.30 - 0.65 | **0.491** | ✅ PASS | --- | Moderate-high movement: leaning, gesturing, shifting |
| Impulsivity | 0.15 - 0.45 | **0.299** | ✅ PASS | --- | Moderate: rapid topic switching, interrupting, but context allows it |
| Fatigue | 0.00 - 0.05 | **0.003** | ✅ PASS | --- | Zero fatigue: highly energized in social setting |

### Teacher Left

| Metric | Expected | Actual | Status | Gap | Rationale |
|---|---|---|---|---|---|
| Attention | 0.40 - 0.70 | **0.848** | ❌ FAIL | 0.148 above | Without authority: scanning room, talking to peers, moving around |
| Ontask | 0.10 - 0.55 | **0.458** | ✅ PASS | --- | Very low: stands up, wanders, socializes, barely self-regulates |
| Social | 0.30 - 0.70 | **0.518** | ✅ PASS | --- | High social: talks to multiple peers, smiles, turns head freely |
| Physical | 0.50 - 0.90 | **0.783** | ✅ PASS | --- | Very high: standing, moving, pacing, full-body displacement |
| Impulsivity | 0.20 - 0.50 | **0.326** | ✅ PASS | --- | High: rapid switching, leaving seat, talking out of turn |
| Fatigue | 0.00 - 0.05 | **0.010** | ✅ PASS | --- | Zero fatigue |

---

## student_B -- Withdrawn / Depressive Affect

**Score: 24/24 PASS, 0 CLOSE**

### Lecture

| Metric | Expected | Actual | Status | Gap | Rationale |
|---|---|---|---|---|---|
| Attention | 0.50 - 0.85 | **0.734** | ✅ PASS | --- | Gaze forward but unfocused, slow drifts, minimal tracking |
| Ontask | 0.10 - 0.50 | **0.353** | ✅ PASS | --- | Physically present but mentally checked out, never opens notebook |
| Social | 0.00 - 0.05 | **0.000** | ✅ PASS | --- | Zero: no hand raise, no smile, no response to peers, no talking |
| Physical | 0.00 - 0.10 | **0.032** | ✅ PASS | --- | Near-zero: barely moves, hands in lap, minimal postural shifts |
| Impulsivity | 0.00 - 0.05 | **0.014** | ✅ PASS | --- | Zero: no switching, no fidgeting, no sudden movements |
| Fatigue | 0.20 - 0.60 | **0.369** | ✅ PASS | --- | Moderate-high: heavy blinks, yawning, forward slump, chin drop |

### Writing From Board

| Metric | Expected | Actual | Status | Gap | Rationale |
|---|---|---|---|---|---|
| Attention | 0.50 - 0.85 | **0.705** | ✅ PASS | --- | Copies mechanically but engagement is hollow, delayed responses |
| Ontask | 0.05 - 0.40 | **0.175** | ✅ PASS | --- | Barely writes, falls behind, stops copying, gazes at desk |
| Social | 0.00 - 0.05 | **0.000** | ✅ PASS | --- | Zero social interaction |
| Physical | 0.00 - 0.10 | **0.025** | ✅ PASS | --- | Near-zero movement |
| Impulsivity | 0.00 - 0.10 | **0.038** | ✅ PASS | --- | Zero-to-minimal |
| Fatigue | 0.20 - 0.60 | **0.355** | ✅ PASS | --- | Progressive: heavy lids, slow blinks, head support needed |

### Group Work

| Metric | Expected | Actual | Status | Gap | Rationale |
|---|---|---|---|---|---|
| Attention | 0.40 - 0.80 | **0.700** | ✅ PASS | --- | Listens passively, occasional gaze at speakers, mostly withdrawn |
| Ontask | 0.00 - 0.30 | **0.118** | ✅ PASS | --- | Does not participate, does not speak, does not contribute |
| Social | 0.00 - 0.05 | **0.008** | ✅ PASS | --- | Near-zero: does not talk, does not smile, no peer engagement |
| Physical | 0.00 - 0.10 | **0.011** | ✅ PASS | --- | Motionless in seat |
| Impulsivity | 0.00 - 0.10 | **0.052** | ✅ PASS | --- | Zero: no switching, no movement bursts |
| Fatigue | 0.40 - 0.80 | **0.627** | ✅ PASS | --- | High: deepening withdrawal, head propped, eyes heavy |

### Teacher Left

| Metric | Expected | Actual | Status | Gap | Rationale |
|---|---|---|---|---|---|
| Attention | 0.30 - 0.70 | **0.592** | ✅ PASS | --- | Gazes at desk, minimal scanning, fully disengaged |
| Ontask | 0.00 - 0.15 | **0.000** | ✅ PASS | --- | Completely off-task: no work, no self-regulation, staring at nothing |
| Social | 0.00 - 0.05 | **0.000** | ✅ PASS | --- | Zero: does not interact with anyone |
| Physical | 0.00 - 0.10 | **0.003** | ✅ PASS | --- | Near-zero |
| Impulsivity | 0.00 - 0.10 | **0.033** | ✅ PASS | --- | Zero |
| Fatigue | 0.50 - 0.90 | **0.694** | ✅ PASS | --- | Very high: near-sleep posture, heavy lids, prolonged stillness |

---

## student_C -- Neurotypical Baseline

**Score: 24/24 PASS, 0 CLOSE**

### Lecture

| Metric | Expected | Actual | Status | Gap | Rationale |
|---|---|---|---|---|---|
| Attention | 0.65 - 0.90 | **0.758** | ✅ PASS | --- | Steady gaze, note-taking, natural attention rhythm with mild late dip |
| Ontask | 0.60 - 0.90 | **0.728** | ✅ PASS | --- | Consistently on-task: writes notes, answers questions, tracks teacher |
| Social | 0.00 - 0.10 | **0.021** | ✅ PASS | --- | Minimal: one hand-raise, brief peer glances, appropriate restraint |
| Physical | 0.05 - 0.25 | **0.129** | ✅ PASS | --- | Low: minimal movement, occasional pen tap, postural adjustments |
| Impulsivity | 0.00 - 0.10 | **0.043** | ✅ PASS | --- | Very low: smooth transitions, no abrupt changes |
| Fatigue | 0.00 - 0.10 | **0.005** | ✅ PASS | --- | Minimal: two small yawns but maintains engagement |

### Writing From Board

| Metric | Expected | Actual | Status | Gap | Rationale |
|---|---|---|---|---|---|
| Attention | 0.60 - 0.85 | **0.719** | ✅ PASS | --- | Efficient board-to-desk toggling, complete copying, organized |
| Ontask | 0.40 - 0.70 | **0.545** | ✅ PASS | --- | Solidly on-task with normal variation |
| Social | 0.00 - 0.05 | **0.000** | ✅ PASS | --- | Near-zero: focused on individual work |
| Physical | 0.05 - 0.25 | **0.124** | ✅ PASS | --- | Low: smooth writing movements only |
| Impulsivity | 0.00 - 0.15 | **0.098** | ✅ PASS | --- | Very low |
| Fatigue | 0.00 - 0.10 | **0.012** | ✅ PASS | --- | Minimal |

### Group Work

| Metric | Expected | Actual | Status | Gap | Rationale |
|---|---|---|---|---|---|
| Attention | 0.60 - 0.85 | **0.691** | ✅ PASS | --- | Engaged in discussion, turns to peers, contributes meaningfully |
| Ontask | 0.55 - 0.85 | **0.671** | ✅ PASS | --- | On-task: participates, supports peers, stays on topic |
| Social | 0.10 - 0.40 | **0.198** | ✅ PASS | --- | Moderate: talks when appropriate, smiles, listens actively |
| Physical | 0.05 - 0.25 | **0.148** | ✅ PASS | --- | Low-moderate: natural group work movement |
| Impulsivity | 0.00 - 0.20 | **0.112** | ✅ PASS | --- | Low: smooth transitions between speakers |
| Fatigue | 0.00 - 0.05 | **0.000** | ✅ PASS | --- | Zero |

### Teacher Left

| Metric | Expected | Actual | Status | Gap | Rationale |
|---|---|---|---|---|---|
| Attention | 0.70 - 0.95 | **0.849** | ✅ PASS | --- | Self-regulated: continues working, stays focused, minimal scanning |
| Ontask | 0.60 - 0.95 | **0.829** | ✅ PASS | --- | High: continues task independently, shows self-discipline |
| Social | 0.15 - 0.50 | **0.366** | ✅ PASS | --- | Moderate: brief peer check-ins, appropriate socializing |
| Physical | 0.00 - 0.20 | **0.082** | ✅ PASS | --- | Low: stays seated, works quietly |
| Impulsivity | 0.00 - 0.10 | **0.038** | ✅ PASS | --- | Very low |
| Fatigue | 0.00 - 0.05 | **0.000** | ✅ PASS | --- | Zero |

---

## Priority Tuning Targets (Largest Gaps)

| Student | Context | Metric | Expected | Actual | Gap |
|---|---|---|---|---|---|
| student_A | teacher left | attention | 0.40 - 0.70 | 0.848 | 0.148 above |

> These are the metrics with the largest deviation from expected ranges.
> Adjust the corresponding weights in `score_behaviors.py` or thresholds in `config.py`.

---

*Report generated by `validate_reverse_engineering.py`*