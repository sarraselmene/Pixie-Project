"""
server.py — Pixie Flask Server
===============================
Lightweight web server that:
  1. Serves the Recording Screen (recording_screen.html)
  2. Serves the Visualization Dashboard (session_dashboard.html)
  3. Manages SQLite DB (pixie.db) for sessions, contexts, and scores
  4. Exposes REST API for the recording screen to log context switches
  5. Triggers the LangGraph pipeline when a session stops
"""

import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

# ── Paths ─────────────────────────────────────────────────────────
ROOT_DIR = str(Path(__file__).parent)
DB_PATH = os.path.join(ROOT_DIR, "pixie.db")

app = Flask(__name__, static_folder=ROOT_DIR)


# ══════════════════════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════════════════════

def get_db():
    """Get a database connection (creates DB + tables if needed)."""
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA foreign_keys=ON")
    return db


def init_db():
    """Create all tables if they don't exist."""
    db = get_db()
    db.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            date            TEXT    NOT NULL,
            class_name      TEXT    DEFAULT '',
            teacher_name    TEXT    DEFAULT '',
            video_path      TEXT    DEFAULT '',
            duration_sec    REAL    DEFAULT 0,
            work_dir        TEXT    DEFAULT '',
            status          TEXT    DEFAULT 'recording'
        );

        CREATE TABLE IF NOT EXISTS context_segments (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      INTEGER NOT NULL REFERENCES sessions(id),
            context         TEXT    NOT NULL,
            start_sec       REAL    NOT NULL,
            end_sec         REAL    DEFAULT NULL
        );

        CREATE TABLE IF NOT EXISTS session_scores (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      INTEGER NOT NULL REFERENCES sessions(id),
            context         TEXT    DEFAULT 'global',
            engagement_score REAL   DEFAULT 0,
            distracted_pct  REAL    DEFAULT 0,
            engaged_pct     REAL    DEFAULT 0,
            fatigued_pct    REAL    DEFAULT 0,
            social_pct      REAL    DEFAULT 0,
            predictions_csv TEXT    DEFAULT '',
            report_json     TEXT    DEFAULT '',
            created_at      TEXT    DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS students (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            persistent_id   TEXT    UNIQUE NOT NULL,
            name            TEXT    DEFAULT '',
            class_name      TEXT    DEFAULT '',
            enrollment_date TEXT    DEFAULT CURRENT_TIMESTAMP
        );
    """)
    db.commit()
    db.close()
    print(f"  [DB] Initialized: {DB_PATH}")


# ══════════════════════════════════════════════════════════════════
# ROUTES — HTML Pages
# ══════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Serve the recording screen."""
    return send_from_directory(ROOT_DIR, "recording_screen.html")


@app.route("/dashboard")
def dashboard():
    """Serve the visualization dashboard."""
    return send_from_directory(ROOT_DIR, "session_dashboard.html")


# ══════════════════════════════════════════════════════════════════
# API — Session Management
# ══════════════════════════════════════════════════════════════════

@app.route("/api/session/start", methods=["POST"])
def api_session_start():
    """
    Create a new session when the teacher presses Record.
    
    Body (JSON):
        class_name   : str (optional)
        teacher_name : str (optional)
    
    Returns:
        { session_id: int }
    """
    data = request.get_json(force=True, silent=True) or {}
    class_name = data.get("class_name", "")
    teacher_name = data.get("teacher_name", "")

    db = get_db()
    cur = db.execute(
        "INSERT INTO sessions (date, class_name, teacher_name, status) VALUES (?, ?, ?, 'recording')",
        (datetime.now().isoformat(), class_name, teacher_name),
    )
    session_id = cur.lastrowid
    db.commit()
    db.close()

    print(f"  [API] Session started: id={session_id}, class={class_name}, teacher={teacher_name}")
    return jsonify({"session_id": session_id})


@app.route("/api/session/context", methods=["POST"])
def api_session_context():
    """
    Log a context switch during recording.
    
    Body (JSON):
        session_id : int
        context    : str   — lecture, writing, board, leaving, group, qa
        start_sec  : float — seconds since recording started
        end_sec    : float — (optional) filled when context ends
    """
    data = request.get_json(force=True, silent=True) or {}
    session_id = data.get("session_id")
    context = data.get("context", "")
    start_sec = data.get("start_sec", 0)
    end_sec = data.get("end_sec")

    if not session_id or not context:
        return jsonify({"error": "session_id and context are required"}), 400

    db = get_db()

    # Close any open context for this session
    if end_sec is not None:
        db.execute(
            "UPDATE context_segments SET end_sec = ? WHERE session_id = ? AND context = ? AND end_sec IS NULL",
            (end_sec, session_id, context),
        )
    else:
        db.execute(
            "INSERT INTO context_segments (session_id, context, start_sec) VALUES (?, ?, ?)",
            (session_id, context, start_sec),
        )

    db.commit()
    db.close()

    action = "closed" if end_sec is not None else "opened"
    print(f"  [API] Context {action}: session={session_id}, context={context}, start={start_sec}, end={end_sec}")
    return jsonify({"ok": True})


@app.route("/api/session/stop", methods=["POST"])
def api_session_stop():
    """
    Finalize a session when the teacher presses Stop.
    
    Body (JSON):
        session_id   : int
        duration_sec : float
        video_path   : str (optional)
        segments     : list[{context, start_sec, end_sec}] (full timeline)
    """
    data = request.get_json(force=True, silent=True) or {}
    session_id = data.get("session_id")
    duration_sec = data.get("duration_sec", 0)
    video_path = data.get("video_path", "")
    segments = data.get("segments", [])

    if not session_id:
        return jsonify({"error": "session_id is required"}), 400

    db = get_db()

    # Update session record
    db.execute(
        "UPDATE sessions SET duration_sec = ?, video_path = ?, status = 'processing' WHERE id = ?",
        (duration_sec, video_path, session_id),
    )

    # Close any still-open context segments
    db.execute(
        "UPDATE context_segments SET end_sec = ? WHERE session_id = ? AND end_sec IS NULL",
        (duration_sec, session_id),
    )

    # Bulk-insert the full timeline if provided
    for seg in segments:
        db.execute(
            "INSERT OR REPLACE INTO context_segments (session_id, context, start_sec, end_sec) VALUES (?, ?, ?, ?)",
            (session_id, seg.get("context", ""), seg.get("start_sec", 0), seg.get("end_sec", duration_sec)),
        )

    db.commit()
    db.close()

    print(f"  [API] Session stopped: id={session_id}, duration={duration_sec:.1f}s, segments={len(segments)}")

    # Save context timeline JSON for the pipeline
    timeline = {
        "session_id": session_id,
        "session_date": datetime.now().isoformat(),
        "total_duration_sec": duration_sec,
        "segments": segments,
    }
    timeline_path = os.path.join(ROOT_DIR, "context_timeline.json")
    with open(timeline_path, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2, ensure_ascii=False)

    print(f"  [API] Context timeline saved: {timeline_path}")

    # TODO: Trigger the LangGraph pipeline here
    # from main_graph import build_graph
    # pipeline = build_graph()
    # pipeline.invoke({...})

    return jsonify({"ok": True, "timeline_path": timeline_path})


# ── Scores API (for later use by the visualization dashboard) ────

@app.route("/api/session/<int:session_id>/results", methods=["GET"])
def api_session_results(session_id):
    """Get the scores and context segments for a given session."""
    db = get_db()

    session = db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if not session:
        db.close()
        return jsonify({"error": "Session not found"}), 404

    segments = db.execute(
        "SELECT context, start_sec, end_sec FROM context_segments WHERE session_id = ? ORDER BY start_sec",
        (session_id,),
    ).fetchall()

    scores = db.execute(
        "SELECT * FROM session_scores WHERE session_id = ?",
        (session_id,),
    ).fetchall()

    db.close()

    return jsonify({
        "session": dict(session),
        "segments": [dict(s) for s in segments],
        "scores": [dict(s) for s in scores],
    })


@app.route("/api/sessions", methods=["GET"])
def api_sessions_list():
    """List all sessions."""
    db = get_db()
    sessions = db.execute("SELECT * FROM sessions ORDER BY id DESC").fetchall()
    db.close()
    return jsonify({"sessions": [dict(s) for s in sessions]})


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    init_db()
    print("")
    print("=" * 58)
    print("  PIXIE -- Flask Server")
    print("=" * 58)
    print("  Recording Screen : http://localhost:5000/")
    print("  Dashboard        : http://localhost:5000/dashboard")
    print("  API              : http://localhost:5000/api/...")
    print("=" * 58)
    print("")
    app.run(host="0.0.0.0", port=5000, debug=True)
