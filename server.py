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
            photo_path      TEXT    DEFAULT '',
            enrollment_date TEXT    DEFAULT CURRENT_TIMESTAMP
        );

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
        );

        CREATE TABLE IF NOT EXISTS school_config (
            key     TEXT PRIMARY KEY,
            value   TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS teachers (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT    NOT NULL,
            email       TEXT    DEFAULT '',
            created_at  TEXT    DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS classes (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            name            TEXT    UNIQUE NOT NULL,
            academic_year   TEXT    DEFAULT '',
            teacher_id      INTEGER REFERENCES teachers(id),
            created_at      TEXT    DEFAULT CURRENT_TIMESTAMP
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


@app.route("/admin")
def admin_page():
    """Serve the admin dashboard."""
    return send_from_directory(ROOT_DIR, "admin_dashboard.html")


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


@app.route("/api/students", methods=["GET"])
def api_students_list():
    """List all enrolled students."""
    db = get_db()
    students = db.execute("SELECT * FROM students ORDER BY name").fetchall()
    db.close()
    return jsonify({"students": [dict(s) for s in students]})


@app.route("/api/session/<int:session_id>/students", methods=["GET"])
def api_session_students(session_id):
    """Get per-student scores for a session, with names resolved."""
    db = get_db()

    rows = db.execute("""
        SELECT ss.*, s.name as student_name, s.photo_path
        FROM student_session_scores ss
        LEFT JOIN students s ON ss.persistent_id = s.persistent_id
        WHERE ss.session_id = ?
        ORDER BY ss.engagement_score DESC
    """, (session_id,)).fetchall()

    db.close()

    students = []
    for row in rows:
        d = dict(row)
        # Resolve name: prefer students table, fallback to stored name, then persistent_id
        d["display_name"] = d.get("student_name") or d.get("name") or d.get("persistent_id", "Unknown")
        students.append(d)

    return jsonify({"students": students})


@app.route("/api/session/<int:session_id>/full", methods=["GET"])
def api_session_full(session_id):
    """
    Full session data for the dashboard: session info, segments,
    class-level scores, per-student scores, and the session report JSON.
    """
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

    student_rows = db.execute("""
        SELECT ss.*, s.name as student_name, s.photo_path
        FROM student_session_scores ss
        LEFT JOIN students s ON ss.persistent_id = s.persistent_id
        WHERE ss.session_id = ?
        ORDER BY ss.engagement_score DESC
    """, (session_id,)).fetchall()

    db.close()

    students = []
    for row in student_rows:
        d = dict(row)
        d["display_name"] = d.get("student_name") or d.get("name") or d.get("persistent_id", "Unknown")
        students.append(d)

    # Load session_report.json if available
    report = {}
    session_dict = dict(session)
    report_json_path = ""
    for sc in scores:
        rj = dict(sc).get("report_json", "")
        if rj and os.path.isfile(rj):
            report_json_path = rj
            break

    if report_json_path:
        try:
            with open(report_json_path, "r", encoding="utf-8") as f:
                report = json.load(f)
        except Exception:
            pass

    return jsonify({
        "session": session_dict,
        "segments": [dict(s) for s in segments],
        "scores": [dict(s) for s in scores],
        "students": students,
        "report": report,
    })


# ══════════════════════════════════════════════════════════════════
# API — Admin (School, Teachers, Classes, Enrollment)
# ══════════════════════════════════════════════════════════════════

@app.route("/api/admin/config", methods=["GET"])
def api_admin_config_get():
    """Get all school config key-value pairs."""
    db = get_db()
    rows = db.execute("SELECT key, value FROM school_config").fetchall()
    db.close()
    return jsonify({r["key"]: r["value"] for r in rows})


@app.route("/api/admin/config", methods=["POST"])
def api_admin_config_set():
    """Set school config values. Body: {key: value, ...}"""
    data = request.get_json(force=True, silent=True) or {}
    db = get_db()
    for k, v in data.items():
        db.execute("INSERT OR REPLACE INTO school_config (key, value) VALUES (?, ?)", (k, str(v)))
    db.commit()
    db.close()
    return jsonify({"ok": True})


# ── Teachers ──

@app.route("/api/admin/teachers", methods=["GET"])
def api_teachers_list():
    db = get_db()
    rows = db.execute("SELECT * FROM teachers ORDER BY name").fetchall()
    db.close()
    return jsonify({"teachers": [dict(r) for r in rows]})


@app.route("/api/admin/teachers", methods=["POST"])
def api_teacher_create():
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name", "").strip()
    if not name:
        return jsonify({"error": "name is required"}), 400
    db = get_db()
    cur = db.execute("INSERT INTO teachers (name, email) VALUES (?, ?)", (name, data.get("email", "")))
    db.commit()
    tid = cur.lastrowid
    db.close()
    return jsonify({"id": tid, "name": name})


@app.route("/api/admin/teachers/<int:tid>", methods=["DELETE"])
def api_teacher_delete(tid):
    db = get_db()
    db.execute("DELETE FROM teachers WHERE id = ?", (tid,))
    db.commit()
    db.close()
    return jsonify({"ok": True})


# ── Classes ──

@app.route("/api/admin/classes", methods=["GET"])
def api_classes_list():
    db = get_db()
    rows = db.execute("""
        SELECT c.*, t.name as teacher_name
        FROM classes c LEFT JOIN teachers t ON c.teacher_id = t.id
        ORDER BY c.name
    """).fetchall()
    db.close()
    return jsonify({"classes": [dict(r) for r in rows]})


@app.route("/api/admin/classes", methods=["POST"])
def api_class_create():
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name", "").strip()
    if not name:
        return jsonify({"error": "name is required"}), 400
    db = get_db()
    try:
        cur = db.execute(
            "INSERT INTO classes (name, academic_year, teacher_id) VALUES (?, ?, ?)",
            (name, data.get("academic_year", ""), data.get("teacher_id"))
        )
        db.commit()
        cid = cur.lastrowid
    except sqlite3.IntegrityError:
        db.close()
        return jsonify({"error": f"Class '{name}' already exists"}), 409
    db.close()
    return jsonify({"id": cid, "name": name})


@app.route("/api/admin/classes/<int:cid>", methods=["DELETE"])
def api_class_delete(cid):
    db = get_db()
    db.execute("DELETE FROM classes WHERE id = ?", (cid,))
    db.commit()
    db.close()
    return jsonify({"ok": True})


# ── Student Enrollment ──

@app.route("/api/admin/students", methods=["GET"])
def api_admin_students():
    db = get_db()
    rows = db.execute("SELECT * FROM students ORDER BY name").fetchall()
    db.close()
    return jsonify({"students": [dict(r) for r in rows]})


@app.route("/api/admin/students", methods=["POST"])
def api_admin_student_create():
    """Register a student manually (without face enrollment)."""
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name", "").strip()
    class_name = data.get("class_name", "").strip()
    if not name:
        return jsonify({"error": "name is required"}), 400

    db = get_db()
    # Generate next persistent_id
    row = db.execute("SELECT COUNT(*) as cnt FROM students").fetchone()
    idx = (row["cnt"] or 0) + 1
    persistent_id = f"student_{idx:03d}"

    try:
        db.execute(
            "INSERT INTO students (persistent_id, name, class_name, photo_path) VALUES (?, ?, ?, ?)",
            (persistent_id, name, class_name, data.get("photo_path", ""))
        )
        db.commit()
    except sqlite3.IntegrityError:
        db.close()
        return jsonify({"error": "Student already exists"}), 409
    db.close()
    return jsonify({"persistent_id": persistent_id, "name": name})


@app.route("/api/admin/students/<pid>", methods=["DELETE"])
def api_admin_student_delete(pid):
    db = get_db()
    db.execute("DELETE FROM students WHERE persistent_id = ?", (pid,))
    db.commit()
    db.close()
    return jsonify({"ok": True})


@app.route("/api/admin/students/upload-photo", methods=["POST"])
def api_upload_photo():
    """Upload a student photo for face enrollment."""
    student_name = request.form.get("student_name", "").strip()
    if not student_name:
        return jsonify({"error": "student_name is required"}), 400

    if "photo" not in request.files:
        return jsonify({"error": "No photo file provided"}), 400

    photo = request.files["photo"]
    if not photo.filename:
        return jsonify({"error": "Empty filename"}), 400

    # Save to enrollment directory
    enrollment_dir = os.path.join(ROOT_DIR, "enrollment", student_name)
    os.makedirs(enrollment_dir, exist_ok=True)

    # Generate unique filename
    ext = os.path.splitext(photo.filename)[1] or ".jpg"
    import uuid
    fname = f"{uuid.uuid4().hex[:8]}{ext}"
    save_path = os.path.join(enrollment_dir, fname)
    photo.save(save_path)

    print(f"  [Admin] Photo saved: {save_path}")
    return jsonify({"ok": True, "path": save_path, "student_name": student_name})


@app.route("/api/admin/enroll", methods=["POST"])
def api_trigger_enrollment():
    """Trigger the face enrollment pipeline."""
    import subprocess
    import sys

    print("  [Admin] Triggering enrollment pipeline...")
    try:
        result = subprocess.run(
            [sys.executable, os.path.join(ROOT_DIR, "enroll_students.py")],
            capture_output=True, text=True, timeout=120, cwd=ROOT_DIR
        )
        output = result.stdout + result.stderr
        success = result.returncode == 0
        print(f"  [Admin] Enrollment {'succeeded' if success else 'failed'}")
        return jsonify({"ok": success, "output": output})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/enrollment/<path:filepath>")
def serve_enrollment_photo(filepath):
    """Serve enrollment photos for the admin dashboard."""
    return send_from_directory(os.path.join(ROOT_DIR, "enrollment"), filepath)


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
    print("  Admin Dashboard  : http://localhost:5000/admin")
    print("  Session Dashboard: http://localhost:5000/dashboard")
    print("  API              : http://localhost:5000/api/...")
    print("=" * 58)
    print("")
    app.run(host="0.0.0.0", port=5000, debug=True)
