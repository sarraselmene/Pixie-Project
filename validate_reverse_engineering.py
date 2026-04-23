"""
validate_reverse_engineering.py
===============================
Compares the computed behavioral scores against the ground-truth
expectations from the classroom_observation_scenarios_1.md narratives.

Produces:
  validation_report.md  -- Side-by-side Expected vs Actual with PASS/FAIL
  
Usage: python validate_reverse_engineering.py
"""

import pandas as pd
import numpy as np
import os

INPUT = "behavioral_scores_15s.csv"
OUTPUT = "validation_report.md"

# ─────────────────────────────────────────────────
# GROUND TRUTH EXPECTATIONS
# ─────────────────────────────────────────────────
# Extracted manually from classroom_observation_scenarios_1.md
#
# Each entry: (metric, expected_range_low, expected_range_high, rationale)
# Ranges are "what a human observer would rate" based on the narrative.

GROUND_TRUTH = {
    # ─── STUDENT A: ADHD Combined Type ───
    ("student_A", "lecture"): {
        "attention":   (0.50, 0.80, "Intermittent focus, frequent drift but snaps back, fidgets constantly"),
        "ontask":      (0.40, 0.75, "Partially on-task: watches teacher but combined with constant fidgeting"),
        "social":      (0.00, 0.15, "Minimal social: one hand-raise, brief peer glances, no sustained talk"),
        "physical":    (0.30, 0.70, "High fidgeting: pen spinning, leg bouncing, weight shifting throughout"),
        "impulsivity": (0.05, 0.30, "Moderate: rapid gaze shifts, foot tapping, pen clicking, but not extreme"),
        "fatigue":     (0.00, 0.15, "Two yawns but mostly energetic/restless, not genuinely tired"),
    },
    ("student_A", "writing from board"): {
        "attention":   (0.50, 0.80, "Head toggles board-to-desk actively, writing fast, but with drift episodes"),
        "ontask":      (0.30, 0.70, "On-task when writing but loses focus, stands up, talks to peers"),
        "social":      (0.00, 0.10, "Almost no social interaction during board copying"),
        "physical":    (0.30, 0.70, "Intense leg bouncing, standing episodes, desk vibration"),
        "impulsivity": (0.10, 0.40, "High: rapid head toggling, standing without permission, dropped items"),
        "fatigue":     (0.00, 0.10, "Energetic throughout, no fatigue signs"),
    },
    ("student_A", "group work"): {
        "attention":   (0.60, 0.85, "Engaged in discussion, talking actively, but with tangents"),
        "ontask":      (0.55, 0.85, "Participates actively, though sometimes dominates or goes off-topic"),
        "social":      (0.50, 0.85, "Very high: talking constantly, smiling, looking at peers, hand gestures"),
        "physical":    (0.30, 0.65, "Moderate-high movement: leaning, gesturing, shifting"),
        "impulsivity": (0.15, 0.45, "Moderate: rapid topic switching, interrupting, but context allows it"),
        "fatigue":     (0.00, 0.05, "Zero fatigue: highly energized in social setting"),
    },
    ("student_A", "teacher left"): {
        "attention":   (0.40, 0.70, "Without authority: scanning room, talking to peers, moving around"),
        "ontask":      (0.10, 0.55, "Very low: stands up, wanders, socializes, barely self-regulates"),
        "social":      (0.30, 0.70, "High social: talks to multiple peers, smiles, turns head freely"),
        "physical":    (0.50, 0.90, "Very high: standing, moving, pacing, full-body displacement"),
        "impulsivity": (0.20, 0.50, "High: rapid switching, leaving seat, talking out of turn"),
        "fatigue":     (0.00, 0.05, "Zero fatigue"),
    },

    # ─── STUDENT B: Withdrawn / Depressive Affect ───
    ("student_B", "lecture"): {
        "attention":   (0.50, 0.85, "Gaze forward but unfocused, slow drifts, minimal tracking"),
        "ontask":      (0.10, 0.50, "Physically present but mentally checked out, never opens notebook"),
        "social":      (0.00, 0.05, "Zero: no hand raise, no smile, no response to peers, no talking"),
        "physical":    (0.00, 0.10, "Near-zero: barely moves, hands in lap, minimal postural shifts"),
        "impulsivity": (0.00, 0.05, "Zero: no switching, no fidgeting, no sudden movements"),
        "fatigue":     (0.20, 0.60, "Moderate-high: heavy blinks, yawning, forward slump, chin drop"),
    },
    ("student_B", "writing from board"): {
        "attention":   (0.50, 0.85, "Copies mechanically but engagement is hollow, delayed responses"),
        "ontask":      (0.05, 0.40, "Barely writes, falls behind, stops copying, gazes at desk"),
        "social":      (0.00, 0.05, "Zero social interaction"),
        "physical":    (0.00, 0.10, "Near-zero movement"),
        "impulsivity": (0.00, 0.10, "Zero-to-minimal"),
        "fatigue":     (0.20, 0.60, "Progressive: heavy lids, slow blinks, head support needed"),
    },
    ("student_B", "group work"): {
        "attention":   (0.40, 0.80, "Listens passively, occasional gaze at speakers, mostly withdrawn"),
        "ontask":      (0.00, 0.30, "Does not participate, does not speak, does not contribute"),
        "social":      (0.00, 0.05, "Near-zero: does not talk, does not smile, no peer engagement"),
        "physical":    (0.00, 0.10, "Motionless in seat"),
        "impulsivity": (0.00, 0.10, "Zero: no switching, no movement bursts"),
        "fatigue":     (0.40, 0.80, "High: deepening withdrawal, head propped, eyes heavy"),
    },
    ("student_B", "teacher left"): {
        "attention":   (0.30, 0.70, "Gazes at desk, minimal scanning, fully disengaged"),
        "ontask":      (0.00, 0.15, "Completely off-task: no work, no self-regulation, staring at nothing"),
        "social":      (0.00, 0.05, "Zero: does not interact with anyone"),
        "physical":    (0.00, 0.10, "Near-zero"),
        "impulsivity": (0.00, 0.10, "Zero"),
        "fatigue":     (0.50, 0.90, "Very high: near-sleep posture, heavy lids, prolonged stillness"),
    },

    # ─── STUDENT C: Neurotypical Baseline ───
    ("student_C", "lecture"): {
        "attention":   (0.65, 0.90, "Steady gaze, note-taking, natural attention rhythm with mild late dip"),
        "ontask":      (0.60, 0.90, "Consistently on-task: writes notes, answers questions, tracks teacher"),
        "social":      (0.00, 0.10, "Minimal: one hand-raise, brief peer glances, appropriate restraint"),
        "physical":    (0.05, 0.25, "Low: minimal movement, occasional pen tap, postural adjustments"),
        "impulsivity": (0.00, 0.10, "Very low: smooth transitions, no abrupt changes"),
        "fatigue":     (0.00, 0.10, "Minimal: two small yawns but maintains engagement"),
    },
    ("student_C", "writing from board"): {
        "attention":   (0.60, 0.85, "Efficient board-to-desk toggling, complete copying, organized"),
        "ontask":      (0.40, 0.70, "Solidly on-task with normal variation"),
        "social":      (0.00, 0.05, "Near-zero: focused on individual work"),
        "physical":    (0.05, 0.25, "Low: smooth writing movements only"),
        "impulsivity": (0.00, 0.15, "Very low"),
        "fatigue":     (0.00, 0.10, "Minimal"),
    },
    ("student_C", "group work"): {
        "attention":   (0.60, 0.85, "Engaged in discussion, turns to peers, contributes meaningfully"),
        "ontask":      (0.55, 0.85, "On-task: participates, supports peers, stays on topic"),
        "social":      (0.10, 0.40, "Moderate: talks when appropriate, smiles, listens actively"),
        "physical":    (0.05, 0.25, "Low-moderate: natural group work movement"),
        "impulsivity": (0.00, 0.20, "Low: smooth transitions between speakers"),
        "fatigue":     (0.00, 0.05, "Zero"),
    },
    ("student_C", "teacher left"): {
        "attention":   (0.70, 0.95, "Self-regulated: continues working, stays focused, minimal scanning"),
        "ontask":      (0.60, 0.95, "High: continues task independently, shows self-discipline"),
        "social":      (0.15, 0.50, "Moderate: brief peer check-ins, appropriate socializing"),
        "physical":    (0.00, 0.20, "Low: stays seated, works quietly"),
        "impulsivity": (0.00, 0.10, "Very low"),
        "fatigue":     (0.00, 0.05, "Zero"),
    },
}


def main():
    df = pd.read_csv(INPUT)

    # Map metric columns
    metric_map = {
        "attention":   "attention_score",
        "ontask":      "ontask_score",
        "social":      "social_score",
        "physical":    "physical_score",
        "impulsivity": "impulsivity_score",
        "fatigue":     "fatigue_score",
    }

    lines = []
    lines.append("# Reverse Engineering Validation Report")
    lines.append("")
    lines.append("> **Purpose:** Prove that the computed behavioral scores faithfully reproduce")
    lines.append("> the human-written behavioral narratives from `classroom_observation_scenarios_1.md`.")
    lines.append(">")
    lines.append("> **Method:** For each (student, context, metric), the narrative was analyzed to extract")
    lines.append("> an expected score range. The pipeline's actual mean score is compared against that range.")
    lines.append(">")
    lines.append(f"> **Input:** `{INPUT}` ({len(df)} window rows)")
    lines.append("")
    lines.append("---")
    lines.append("")

    total_checks = 0
    total_pass = 0
    total_close = 0
    total_fail = 0
    
    all_results = []

    for (student, context), expectations in sorted(GROUND_TRUTH.items()):
        sub = df[(df["persistent_id"] == student) & (df["context"] == context)]
        if len(sub) == 0:
            continue

        for metric_key, (lo, hi, rationale) in expectations.items():
            col = metric_map[metric_key]
            actual = round(sub[col].mean(), 3)
            total_checks += 1

            if lo <= actual <= hi:
                status = "PASS"
                icon = "✅"
                total_pass += 1
            elif abs(actual - lo) <= 0.08 or abs(actual - hi) <= 0.08:
                status = "CLOSE"
                icon = "🟡"
                total_close += 1
            else:
                status = "FAIL"
                icon = "❌"
                total_fail += 1

            # Distance from nearest boundary (for sorting)
            if actual < lo:
                gap = round(lo - actual, 3)
                direction = "below"
            elif actual > hi:
                gap = round(actual - hi, 3)
                direction = "above"
            else:
                gap = 0
                direction = "in range"

            all_results.append({
                "student": student,
                "context": context,
                "metric": metric_key,
                "expected_lo": lo,
                "expected_hi": hi,
                "actual": actual,
                "status": status,
                "icon": icon,
                "gap": gap,
                "direction": direction,
                "rationale": rationale,
            })

    # ── Overall Summary ──
    pct_pass = round(100 * total_pass / total_checks, 1)
    pct_close = round(100 * total_close / total_checks, 1)
    pct_fail = round(100 * total_fail / total_checks, 1)

    lines.append("## Overall Validation Summary")
    lines.append("")
    lines.append(f"| Metric | Count | Percentage |")
    lines.append(f"|---|---|---|")
    lines.append(f"| Total Checks | {total_checks} | 100% |")
    lines.append(f"| PASS (in range) | {total_pass} | {pct_pass}% |")
    lines.append(f"| CLOSE (within 0.08) | {total_close} | {pct_close}% |")
    lines.append(f"| FAIL (out of range) | {total_fail} | {pct_fail}% |")
    lines.append("")
    
    if pct_pass + pct_close >= 85:
        lines.append("> [!TIP]")
        lines.append(f"> **Validation Grade: STRONG** ({pct_pass + pct_close:.0f}% within or near expected ranges)")
        lines.append("> The scoring pipeline faithfully reproduces the behavioral narratives.")
    elif pct_pass + pct_close >= 70:
        lines.append("> [!NOTE]")
        lines.append(f"> **Validation Grade: MODERATE** ({pct_pass + pct_close:.0f}% within or near expected ranges)")
        lines.append("> Most metrics align. Review FAIL items for threshold tuning.")
    else:
        lines.append("> [!WARNING]")
        lines.append(f"> **Validation Grade: NEEDS WORK** ({pct_pass + pct_close:.0f}% within or near expected ranges)")
        lines.append("> Significant mismatches detected. Formula weights or thresholds need adjustment.")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ── Per-Student Detailed Tables ──
    for student in ["student_A", "student_B", "student_C"]:
        profiles = {
            "student_A": "ADHD Combined Type",
            "student_B": "Withdrawn / Depressive Affect",
            "student_C": "Neurotypical Baseline",
        }
        lines.append(f"## {student} -- {profiles[student]}")
        lines.append("")

        student_results = [r for r in all_results if r["student"] == student]
        s_pass = sum(1 for r in student_results if r["status"] == "PASS")
        s_total = len(student_results)
        s_close = sum(1 for r in student_results if r["status"] == "CLOSE")

        lines.append(f"**Score: {s_pass}/{s_total} PASS, {s_close} CLOSE**")
        lines.append("")

        for context in ["lecture", "writing from board", "group work", "teacher left"]:
            ctx_results = [r for r in student_results if r["context"] == context]
            if not ctx_results:
                continue

            lines.append(f"### {context.title()}")
            lines.append("")
            lines.append("| Metric | Expected | Actual | Status | Gap | Rationale |")
            lines.append("|---|---|---|---|---|---|")

            for r in ctx_results:
                exp_str = f"{r['expected_lo']:.2f} - {r['expected_hi']:.2f}"
                gap_str = f"{r['gap']:.3f} {r['direction']}" if r['gap'] > 0 else "---"
                lines.append(
                    f"| {r['metric'].title()} "
                    f"| {exp_str} "
                    f"| **{r['actual']:.3f}** "
                    f"| {r['icon']} {r['status']} "
                    f"| {gap_str} "
                    f"| {r['rationale']} |"
                )
            lines.append("")

        lines.append("---")
        lines.append("")

    # ── Worst Failures (for tuning priority) ──
    fails = [r for r in all_results if r["status"] == "FAIL"]
    if fails:
        fails.sort(key=lambda x: x["gap"], reverse=True)
        lines.append("## Priority Tuning Targets (Largest Gaps)")
        lines.append("")
        lines.append("| Student | Context | Metric | Expected | Actual | Gap |")
        lines.append("|---|---|---|---|---|---|")
        for r in fails[:10]:
            exp_str = f"{r['expected_lo']:.2f} - {r['expected_hi']:.2f}"
            lines.append(
                f"| {r['student']} | {r['context']} | {r['metric']} "
                f"| {exp_str} | {r['actual']:.3f} | {r['gap']:.3f} {r['direction']} |"
            )
        lines.append("")
        lines.append("> These are the metrics with the largest deviation from expected ranges.")
        lines.append("> Adjust the corresponding weights in `score_behaviors.py` or thresholds in `config.py`.")
    else:
        lines.append("> [!TIP]")
        lines.append("> **No hard failures detected!** All metrics are within or near expected ranges.")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*Report generated by `validate_reverse_engineering.py`*")

    report = "\n".join(lines)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(report)
    
    print(f"Validation report saved to {OUTPUT}")
    print(f"\n{'='*50}")
    print(f"  PASS: {total_pass}/{total_checks}  ({pct_pass}%)")
    print(f"  CLOSE: {total_close}/{total_checks}  ({pct_close}%)")
    print(f"  FAIL: {total_fail}/{total_checks}  ({pct_fail}%)")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
