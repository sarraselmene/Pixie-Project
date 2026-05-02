"""
graph_nodes/score_aggregation_node.py
=====================================
LangGraph Node: score_aggregation

PURPOSE:
    Takes the raw LSTM predictions (with softmax probabilities) and the
    context timeline from the recording screen, then computes:
      - Level 1: Per-frame scores (already in predictions.csv)
      - Level 2: Per-context scores (engagement per Lecture, Writing, etc.)
      - Level 3: Per-session global summary
    
    Writes the enriched session_report.json and saves scores to pixie.db.

STATE CONSUMED:
    lstm_predictions_csv : str  — path to predictions.csv
    work_dir             : str  — output directory
    session_id           : int  — (optional) DB session ID from recording screen

STATE PRODUCED:
    session_report_json  : str  — path to enriched session_report.json
    errors               : List[str]
"""

import json
import os
import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path


# ── Constants ─────────────────────────────────────────────────────
ROOT_DIR = str(Path(__file__).parent.parent)
DB_PATH = os.path.join(ROOT_DIR, "pixie.db")
CONTEXT_TIMELINE_PATH = os.path.join(ROOT_DIR, "context_timeline.json")


def run_score_aggregation(state: dict) -> dict:
    print(f"\n{'='*60}")
    print(f"  [Node: score_aggregation]")
    print(f"{'='*60}\n")

    errors = []
    work_dir = state.get("work_dir", ROOT_DIR)
    session_id = state.get("session_id", None)

    # ── Load predictions CSV ──────────────────────────────────────
    csv_path = state.get("lstm_predictions_csv", "")
    if not csv_path or not os.path.isfile(csv_path):
        csv_path = os.path.join(work_dir, "results", "predictions.csv")

    if not os.path.isfile(csv_path):
        msg = f"[score_aggregation] predictions.csv not found: {csv_path}"
        print(f"  {msg}")
        return {"errors": [msg]}

    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} frame predictions from {csv_path}")

    # ── Load context timeline ─────────────────────────────────────
    timeline_path = state.get("context_timeline_json", CONTEXT_TIMELINE_PATH)
    segments = []

    if os.path.isfile(timeline_path):
        with open(timeline_path, "r", encoding="utf-8") as f:
            timeline = json.load(f)
        segments = timeline.get("segments", [])
        print(f"  Loaded {len(segments)} context segments from {timeline_path}")
    else:
        print(f"  No context timeline found — computing global scores only")

    # ── Level 1: Assign context label to each frame ───────────────
    df["context"] = "unassigned"
    for seg in segments:
        ctx = seg.get("context", "unknown")
        start = seg.get("start_sec", 0)
        end = seg.get("end_sec", 9999999)
        mask = (df["timestamp"] >= start) & (df["timestamp"] < end)
        df.loc[mask, "context"] = ctx

    # Save enhanced CSV with context column
    df.to_csv(csv_path, index=False)
    print(f"  Enhanced predictions.csv with context labels")

    # ── Level 2: Per-context aggregation ──────────────────────────
    context_scores = []

    for seg in segments:
        ctx = seg.get("context", "unknown")
        start = seg.get("start_sec", 0)
        end = seg.get("end_sec", 9999999)
        duration = end - start

        ctx_df = df[(df["timestamp"] >= start) & (df["timestamp"] < end)]

        if len(ctx_df) == 0:
            continue

        score = _compute_context_score(ctx_df, ctx, start, end, duration)
        context_scores.append(score)

    # ── Level 3: Global session aggregation ───────────────────────
    session_summary = _compute_session_summary(df, context_scores)

    # ── Level 4: Per-student aggregation ──────────────────────────
    student_scores = []
    if "track_id" in df.columns:
        unique_tracks = sorted(df["track_id"].unique())
        print(f"  Computing per-student scores for {len(unique_tracks)} students...")
        for tid in unique_tracks:
            student_df = df[df["track_id"] == tid]
            if len(student_df) == 0:
                continue
            
            pid = "unknown"
            if "persistent_id" in student_df.columns:
                pid = student_df["persistent_id"].iloc[0]

            s_score = _compute_student_score(student_df, int(tid), pid, segments)
            student_scores.append(s_score)
        # Rank students by engagement
        student_scores.sort(key=lambda s: s["engagement_score"], reverse=True)
        session_summary["n_students"] = len(student_scores)
    else:
        print(f"  No track_id column -- skipping per-student aggregation")

    # ── Build enriched report ─────────────────────────────────────
    report = {
        "pixie_version": "2.0",
        "model": "BiLSTM Auto-Encoder + KMeans (Softmax)",
        "scoring_method": "softmax_weighted",
        "session_summary": session_summary,
        "context_scores": context_scores,
        "student_scores": student_scores,
        "context_timeline": segments,
    }

    # Save JSON
    output_dir = os.path.join(work_dir, "results")
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "session_report.json")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"  Session report saved: {json_path}")

    # ── Save to DB if session_id is available ─────────────────────
    if session_id and os.path.isfile(DB_PATH):
        _save_scores_to_db(session_id, session_summary, context_scores, student_scores, csv_path, json_path)
        print(f"  Scores saved to DB for session #{session_id}")

    print(f"  [Node: score_aggregation] Done!")

    return {
        "session_report_json": json_path,
        "errors": errors,
    }


# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════

def _compute_context_score(df, context, start, end, duration):
    """Compute engagement metrics for a single context segment."""
    n = len(df)

    # Mean softmax probabilities
    mean_probs = {
        "prob_distracted": round(float(df["prob_distracted"].mean()), 4),
        "prob_engaged":    round(float(df["prob_engaged"].mean()), 4),
        "prob_fatigued":   round(float(df["prob_fatigued"].mean()), 4),
        "prob_social":     round(float(df["prob_social"].mean()), 4),
    }

    # Engagement score (already softmax-weighted in predictions)
    engagement = round(float(df["engagement_score"].mean()), 4)

    # Time distribution (hard cluster assignment)
    cluster_counts = df["cluster_id"].value_counts(normalize=True) * 100
    time_dist = {
        "distracted_pct": round(float(cluster_counts.get(0, 0)), 1),
        "engaged_pct":    round(float(cluster_counts.get(1, 0)), 1),
        "fatigued_pct":   round(float(cluster_counts.get(2, 0)), 1),
        "social_pct":     round(float(cluster_counts.get(3, 0)), 1),
    }

    # Dominant state
    dominant_id = int(df["cluster_id"].mode().iloc[0]) if n > 0 else -1
    cluster_labels = {
        0: "Distracted / Daydreaming",
        1: "Engaged / Active",
        2: "Fatigued / Disengaged",
        3: "Social / Restless"
    }
    dominant_label = cluster_labels.get(dominant_id, "Unknown")

    # Transitions (state changes within this context)
    transitions = int((df["cluster_id"].diff() != 0).sum() - 1)
    transitions = max(transitions, 0)

    # Trend: compare first half vs second half engagement
    mid = n // 2
    if mid > 0:
        first_half = float(df.iloc[:mid]["engagement_score"].mean())
        second_half = float(df.iloc[mid:]["engagement_score"].mean())
        diff = second_half - first_half
        if diff > 0.05:
            trend = "improving"
        elif diff < -0.05:
            trend = "declining"
        else:
            trend = "stable"
    else:
        trend = "stable"

    # Inattention segments within this context (> 3s in cluster 0 or 2)
    inattention = _find_inattention(df)

    return {
        "context": context,
        "start_sec": round(start, 2),
        "end_sec": round(end, 2),
        "duration_sec": round(duration, 1),
        "n_frames": n,
        "engagement_score": engagement,
        "dominant_state": dominant_label,
        "time_distribution": time_dist,
        "mean_probabilities": mean_probs,
        "n_transitions": transitions,
        "trend": trend,
        "inattention_segments": inattention,
    }


def _compute_student_score(df, track_id, persistent_id, segments):
    """Compute engagement metrics for a single student across the session."""
    n = len(df)

    engagement = round(float(df["engagement_score"].mean()), 4)
    confidence = round(float(df["confidence"].mean()), 4)

    # Mean softmax probabilities
    mean_probs = {
        "prob_distracted": round(float(df["prob_distracted"].mean()), 4),
        "prob_engaged":    round(float(df["prob_engaged"].mean()), 4),
        "prob_fatigued":   round(float(df["prob_fatigued"].mean()), 4),
        "prob_social":     round(float(df["prob_social"].mean()), 4),
    }

    # Time distribution
    cluster_counts = df["cluster_id"].value_counts(normalize=True) * 100
    time_dist = {
        "distracted_pct": round(float(cluster_counts.get(0, 0)), 1),
        "engaged_pct":    round(float(cluster_counts.get(1, 0)), 1),
        "fatigued_pct":   round(float(cluster_counts.get(2, 0)), 1),
        "social_pct":     round(float(cluster_counts.get(3, 0)), 1),
    }

    # Dominant state
    cluster_labels = {
        0: "Distracted / Daydreaming",
        1: "Engaged / Active",
        2: "Fatigued / Disengaged",
        3: "Social / Restless"
    }
    dominant_id = int(df["cluster_id"].mode().iloc[0]) if n > 0 else -1
    dominant_label = cluster_labels.get(dominant_id, "Unknown")

    # Transitions
    transitions = int((df["cluster_id"].diff() != 0).sum() - 1)
    transitions = max(transitions, 0)

    # Trend
    mid = n // 2
    if mid > 0:
        first_half = float(df.iloc[:mid]["engagement_score"].mean())
        second_half = float(df.iloc[mid:]["engagement_score"].mean())
        diff = second_half - first_half
        trend = "improving" if diff > 0.05 else ("declining" if diff < -0.05 else "stable")
    else:
        trend = "stable"

    # Per-context breakdown for this student
    per_context = []
    for seg in segments:
        ctx = seg.get("context", "unknown")
        start = seg.get("start_sec", 0)
        end = seg.get("end_sec", 9999999)
        ctx_df = df[(df["timestamp"] >= start) & (df["timestamp"] < end)]
        if len(ctx_df) > 0:
            per_context.append({
                "context": ctx,
                "engagement_score": round(float(ctx_df["engagement_score"].mean()), 4),
                "n_frames": len(ctx_df),
            })

    # Inattention
    inattention = _find_inattention(df)

    # Engagement level
    if engagement >= 0.75:
        level = "High"
    elif engagement >= 0.50:
        level = "Moderate"
    elif engagement >= 0.30:
        level = "Low"
    else:
        level = "Very Low"

    return {
        "track_id": track_id,
        "persistent_id": persistent_id,
        "n_frames": n,
        "engagement_score": engagement,
        "engagement_level": level,
        "mean_confidence": confidence,
        "dominant_state": dominant_label,
        "time_distribution": time_dist,
        "mean_probabilities": mean_probs,
        "n_transitions": transitions,
        "trend": trend,
        "per_context": per_context,
        "inattention_segments": inattention,
    }


def _compute_session_summary(df, context_scores):
    """Compute the global session-level summary."""
    n = len(df)
    if n == 0:
        return {}

    engagement = round(float(df["engagement_score"].mean()), 4)
    confidence = round(float(df["confidence"].mean()), 4)

    # Global time distribution
    cluster_counts = df["cluster_id"].value_counts(normalize=True) * 100
    state_dist = {
        "distracted_pct": round(float(cluster_counts.get(0, 0)), 1),
        "engaged_pct":    round(float(cluster_counts.get(1, 0)), 1),
        "fatigued_pct":   round(float(cluster_counts.get(2, 0)), 1),
        "social_pct":     round(float(cluster_counts.get(3, 0)), 1),
    }

    # Global transitions
    transitions = int((df["cluster_id"].diff() != 0).sum() - 1)
    transitions = max(transitions, 0)

    # Session duration
    duration = round(float(df["timestamp"].max() - df["timestamp"].min()), 1)

    # Global mean probabilities
    mean_probs = {
        "prob_distracted": round(float(df["prob_distracted"].mean()), 4),
        "prob_engaged":    round(float(df["prob_engaged"].mean()), 4),
        "prob_fatigued":   round(float(df["prob_fatigued"].mean()), 4),
        "prob_social":     round(float(df["prob_social"].mean()), 4),
    }

    # Best / worst context
    best_ctx = None
    worst_ctx = None
    if context_scores:
        sorted_ctx = sorted(context_scores, key=lambda x: x["engagement_score"])
        worst_ctx = {"context": sorted_ctx[0]["context"], "score": sorted_ctx[0]["engagement_score"]}
        best_ctx = {"context": sorted_ctx[-1]["context"], "score": sorted_ctx[-1]["engagement_score"]}

    # Context ranking
    context_ranking = [
        {"context": cs["context"], "score": cs["engagement_score"], "trend": cs["trend"]}
        for cs in sorted(context_scores, key=lambda x: x["engagement_score"], reverse=True)
    ]

    # All inattention segments
    all_inattention = _find_inattention(df)

    # Engagement level label
    if engagement >= 0.75:
        level = "High"
    elif engagement >= 0.50:
        level = "Moderate"
    elif engagement >= 0.30:
        level = "Low"
    else:
        level = "Very Low"

    return {
        "n_predictions": n,
        "session_duration_sec": duration,
        "global_engagement": engagement,
        "engagement_level": level,
        "mean_confidence": confidence,
        "n_transitions": transitions,
        "state_distribution": state_dist,
        "mean_probabilities": mean_probs,
        "best_context": best_ctx,
        "worst_context": worst_ctx,
        "context_ranking": context_ranking,
        "inattention_segments": all_inattention,
        "n_inattention_segments": len(all_inattention),
    }


def _find_inattention(df, min_duration=3.0):
    """Find continuous inattention segments (cluster 0 or 2) longer than min_duration."""
    segments = []
    cluster_labels = {
        0: "Distracted / Daydreaming",
        1: "Engaged / Active",
        2: "Fatigued / Disengaged",
        3: "Social / Restless"
    }

    if len(df) == 0:
        return segments

    timestamps = df["timestamp"].values
    clusters = df["cluster_id"].values

    i = 0
    while i < len(clusters):
        if clusters[i] in (0, 2):
            j = i
            while j < len(clusters) and clusters[j] in (0, 2):
                j += 1
            duration = float(timestamps[min(j-1, len(timestamps)-1)] - timestamps[i])
            if duration >= min_duration:
                segments.append({
                    "start": round(float(timestamps[i]), 2),
                    "end": round(float(timestamps[min(j-1, len(timestamps)-1)]), 2),
                    "duration": round(duration, 2),
                    "type": cluster_labels.get(int(clusters[i]), "Unknown"),
                })
            i = j
        else:
            i += 1

    return segments


def _save_scores_to_db(session_id, session_summary, context_scores, student_scores, csv_path, json_path):
    """Save aggregated scores to pixie.db, including per-student rows."""
    try:
        db = sqlite3.connect(DB_PATH)
        db.execute("PRAGMA foreign_keys=ON")

        # Save global session scores
        db.execute("""
            INSERT INTO session_scores 
            (session_id, context, engagement_score, distracted_pct, engaged_pct, fatigued_pct, social_pct, predictions_csv, report_json)
            VALUES (?, 'global', ?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            session_summary.get("global_engagement", 0),
            session_summary.get("state_distribution", {}).get("distracted_pct", 0),
            session_summary.get("state_distribution", {}).get("engaged_pct", 0),
            session_summary.get("state_distribution", {}).get("fatigued_pct", 0),
            session_summary.get("state_distribution", {}).get("social_pct", 0),
            csv_path,
            json_path,
        ))

        # Save per-context scores
        for cs in context_scores:
            db.execute("""
                INSERT INTO session_scores 
                (session_id, context, engagement_score, distracted_pct, engaged_pct, fatigued_pct, social_pct, predictions_csv, report_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                cs["context"],
                cs["engagement_score"],
                cs["time_distribution"]["distracted_pct"],
                cs["time_distribution"]["engaged_pct"],
                cs["time_distribution"]["fatigued_pct"],
                cs["time_distribution"]["social_pct"],
                csv_path,
                json_path,
            ))

        # Ensure student_session_scores table exists
        db.execute("""
            CREATE TABLE IF NOT EXISTS student_session_scores (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id          INTEGER NOT NULL REFERENCES sessions(id),
                persistent_id       TEXT    NOT NULL,
                name                TEXT    DEFAULT '',
                present             INTEGER DEFAULT 1,
                engagement_score    REAL    DEFAULT 0,
                distracted_pct      REAL    DEFAULT 0,
                engaged_pct         REAL    DEFAULT 0,
                fatigued_pct        REAL    DEFAULT 0,
                social_pct          REAL    DEFAULT 0,
                dominant_state      TEXT    DEFAULT '',
                trend               TEXT    DEFAULT 'stable',
                n_transitions       INTEGER DEFAULT 0,
                alerts_json         TEXT    DEFAULT '[]',
                context_scores_json TEXT    DEFAULT '{}',
                created_at          TEXT    DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(session_id, persistent_id)
            )
        """)

        # Save per-student scores (detected students)
        detected_pids = set()
        for ss in student_scores:
            pid = ss.get("persistent_id", f"track_{ss.get('track_id', 0)}")
            detected_pids.add(pid)

            # Resolve name from students table
            name_row = db.execute(
                "SELECT name FROM students WHERE persistent_id = ?", (pid,)
            ).fetchone()
            student_name = name_row[0] if name_row else pid

            # Build context scores JSON
            ctx_json = json.dumps(ss.get("per_context", []))

            # Build alerts JSON from inattention segments
            alerts = ss.get("inattention_segments", [])
            alerts_json_str = json.dumps(alerts)

            td = ss.get("time_distribution", {})
            db.execute("""
                INSERT OR REPLACE INTO student_session_scores
                (session_id, persistent_id, name, present,
                 engagement_score, distracted_pct, engaged_pct, fatigued_pct, social_pct,
                 dominant_state, trend, n_transitions, alerts_json, context_scores_json)
                VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_id, pid, student_name,
                ss.get("engagement_score", 0),
                td.get("distracted_pct", 0),
                td.get("engaged_pct", 0),
                td.get("fatigued_pct", 0),
                td.get("social_pct", 0),
                ss.get("dominant_state", ""),
                ss.get("trend", "stable"),
                ss.get("n_transitions", 0),
                alerts_json_str,
                ctx_json,
            ))

        # Mark absent students (enrolled but not detected)
        enrolled = db.execute("SELECT persistent_id, name FROM students").fetchall()
        for row in enrolled:
            pid, name = row[0], row[1]
            if pid not in detected_pids:
                db.execute("""
                    INSERT OR REPLACE INTO student_session_scores
                    (session_id, persistent_id, name, present,
                     engagement_score, distracted_pct, engaged_pct, fatigued_pct, social_pct,
                     dominant_state, trend, n_transitions, alerts_json, context_scores_json)
                    VALUES (?, ?, ?, 0, 0, 0, 0, 0, 0, '', 'absent', 0, '[]', '{}')
                """, (session_id, pid, name))

        # Update session status to complete
        db.execute("UPDATE sessions SET status = 'complete' WHERE id = ?", (session_id,))

        db.commit()
        db.close()
    except Exception as e:
        print(f"  [score_aggregation] DB error: {e}")
