"""
main_graph.py
=============
Description:
    The central orchestrator for the Pixie Behavioral Analysis Pipeline. 
    It leverages LangGraph to manage a directed acyclic graph (DAG) of 
    extraction, labeling, merging, LSTM prediction, and analysis nodes.
    
    The pipeline processes video data to generate:
      - full_analysis.csv (merged sensor data)
      - lstm_predictions.csv (engagement scores & risk levels)
      - Clinical behavioral report (via Groq LLM)
      - Session HTML report with alerts

Pipeline Topology (v2 — with merge, LSTM, and output nodes):

    ┌─── tracking ───┬───────────────────────────────────────────┐
    │                │                                           │
    │    openface_raw ──→ head_pose_labeling ──→ gaze_labeling   │
    │          │              ↓                      ↓           │
    │    headpose_raw ────────┘               au_labeling ───┐   │
    │                                                        │   │
    │    body_labeling ──────────────────────────────────────┤   │
    │                                                        │   │
    │    face_recognition ──────────────────────────────────┤   │
    │                                                        │   │
    │                                              merge_node   │
    │                                                  │        │
    │                                         full_analysis.csv │
    │                                                  │        │
    │                                    ┌─────────────┤        │
    │                                    │             │        │
    │                              lstm_node     llm_analysis   │
    │                                    │             │        │
    │                                    └──────┬──────┘        │
    │                                           │               │
    │                                      output_node          │
    │                                           │               │
    │                                      save_report          │
    │                                           │               │
    │                                          END              │
    └───────────────────────────────────────────────────────────┘

Changes Effectuated:
    - Added merge_node: joins all upstream CSVs into full_analysis.csv
    - Added lstm_node: runs BiLSTM engagement/risk prediction
    - Added output_node: generates HTML report + alerts
    - Updated state schema with merge/LSTM/output keys
    - Updated graph topology to route through merge → LSTM/LLM → output
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Load .env (GROQ_API_KEY, GROQ_MODEL, etc.) before anything else ──────────
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).parent / ".env"
    if _env_path.exists():
        load_dotenv(dotenv_path=_env_path, override=False)  # override=False: CLI args win
        print(f"[.env] Loaded → {_env_path}")
except ImportError:
    pass  # python-dotenv not installed — fall back to shell env vars

# ── Make sure graph_nodes is importable ───────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

import operator
from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional, Annotated

# ── Node imports ──────────────────────────────────────────────────────────────
from graph_nodes.tracking_node          import run_yolo_tracking
from graph_nodes.openface_node          import run_openface_parallel
from graph_nodes.head_pose_node         import run_headpose_extraction_parallel  # Raw
from graph_nodes.head_pose_labeling_node import run_head_pose_labeling     # Labeled
from graph_nodes.body_node              import run_body_labeling
from graph_nodes.gaze_node              import run_gaze_labeling
from graph_nodes.action_units_node      import run_action_units_labeling
from graph_nodes.face_recognition_node  import run_face_recognition
from graph_nodes.merge_node             import run_merge_node              # NEW
from graph_nodes.lstm_graph_node        import run_lstm_node               # NEW
from graph_nodes.llm_analysis_node      import run_llm_analysis
from graph_nodes.output_node            import run_output_node             # NEW


# ──────────────────────────────────────────────────────────────────────────────
# STATE SCHEMA
# ──────────────────────────────────────────────────────────────────────────────

from typing import Union
def add_errors(left: Optional[list[str]], right: Union[Optional[list[str]], str, None]) -> list[str]:
    res = list(left) if left is not None else []
    if right is not None:
        if isinstance(right, str):
            res.append(right)
        elif isinstance(right, list):
            res.extend(right)
    return res

class PipelineState(TypedDict, total=False):
    # ── Inputs ──
    video_path:      str
    work_dir:        str
    groq_api_key:    str
    groq_model:      str
    skip_extraction: bool

    # ── Synchronization ──
    tracking_done:    bool
    face_crops_dir:   str

    # ── Raw CSVs (extraction output) ──
    raw_body_csv:      str
    raw_head_pose_csv: str
    raw_au_csv:        str
    raw_gaze_csv:      str
    extraction_done:   bool
    
    # ── Face Recognition ──
    identity_map:     dict
    identity_map_csv: str

    # ── Labeled CSVs ──
    body_label_csv:    str
    body_raw_csv:      str
    head_label_csv:    str
    gaze_label_csv:    str
    au_label_csv:      str
    events_csv:        Optional[str]

    # ── Merge output ──
    full_analysis_csv:  str
    merge_done:         bool

    # ── LSTM output ──
    lstm_predictions_csv: str
    lstm_done:            bool

    # ── Status flags ──
    body_labeling_done:    bool
    head_labeling_done:    bool
    gaze_labeling_done:    bool
    au_labeling_done:      bool
    llm_done:              bool
    output_done:           bool

    # ── LLM output ──
    report_text: str

    # ── Output node ──
    session_report_html:  str
    session_summary_json: str
    n_alerts:             int

    # ── Context ──
    teacher_context: str

    # ── Error ──
    # Using Annotated + add_errors so parallel nodes returning error: None don't crash
    error: Annotated[list[str], add_errors]


def save_report(state: PipelineState) -> PipelineState:
    """Final node: persist the clinical report to disk."""
    work_dir    = state.get("work_dir", ".")
    report_text = state.get("report_text", "")
    video_name  = Path(state.get("video_path", "video")).stem
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(work_dir, f"behavioral_report_{video_name}_{timestamp}.md")

    os.makedirs(work_dir, exist_ok=True)

    header = f"""# Pixie Behavioral Analysis Report
**Video:** {state.get("video_path", "N/A")}
**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Model:** {state.get("groq_model", "llama-3.3-70b-versatile")}
**Pipeline:** LangGraph Multimodal Behavioral Analysis (v2 — with LSTM)

---

"""
    full_report = header + report_text

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(full_report)

    # ── Print session summary ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  ✅ Report saved → {report_path}")

    # Show LSTM results if available
    lstm_csv = state.get("lstm_predictions_csv", "")
    if lstm_csv and os.path.isfile(lstm_csv):
        print(f"  📊 LSTM predictions → {lstm_csv}")

    html_report = state.get("session_report_html", "")
    if html_report and os.path.isfile(html_report):
        print(f"  📄 HTML report → {html_report}")

    n_alerts = state.get("n_alerts", 0)
    print(f"  🚨 Alerts: {n_alerts}")
    print(f"{'='*60}\n")
    print(full_report)

    return {"report_path": report_path}



# ──────────────────────────────────────────────────────────────────────────────
# BUILD GRAPH
# ──────────────────────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(PipelineState)

    # ── Register nodes ──
    graph.add_node("tracking",           run_yolo_tracking)       # GPU/MPS
    graph.add_node("openface_raw",       run_openface_parallel)   # CPU Parallel
    graph.add_node("headpose_raw",       run_headpose_extraction_parallel) # CPU Parallel
    
    graph.add_node("face_recognition",   run_face_recognition)
    graph.add_node("head_pose_labeling", run_head_pose_labeling)
    graph.add_node("gaze_labeling",      run_gaze_labeling)
    graph.add_node("body_labeling",      run_body_labeling)
    graph.add_node("au_labeling",        run_action_units_labeling)

    graph.add_node("merge",              run_merge_node)          # NEW — joins all CSVs
    graph.add_node("lstm",               run_lstm_node)           # NEW — engagement/risk
    graph.add_node("llm_analysis",       run_llm_analysis)
    graph.add_node("output",             run_output_node)         # NEW — HTML + alerts
    graph.add_node("save_report",        save_report)

    # ── Entry point ──
    graph.set_entry_point("tracking")

    # ── Sequential Pipeline ───────────────────────────────────────────────────
    # A linear DAG avoids LangGraph fan-in multiple execution errors and 
    # multi-processing thrashing (since OpenFace/HeadPose already parallelize internally).
    
    graph.add_edge("tracking",           "openface_raw")
    graph.add_edge("openface_raw",       "headpose_raw")
    graph.add_edge("headpose_raw",       "head_pose_labeling")
    
    # Labeling sequences
    graph.add_edge("head_pose_labeling", "gaze_labeling")
    graph.add_edge("gaze_labeling",      "au_labeling")
    graph.add_edge("au_labeling",        "body_labeling")
    graph.add_edge("body_labeling",      "face_recognition")

    # Synthesis 
    graph.add_edge("face_recognition",   "merge")
    graph.add_edge("merge",              "lstm")
    graph.add_edge("lstm",               "llm_analysis")
    
    # Output
    graph.add_edge("llm_analysis",       "output")
    graph.add_edge("output",             "save_report")
    graph.add_edge("save_report",        END)

    return graph.compile()


# ──────────────────────────────────────────────────────────────────────────────
# CLI ENTRYPOINT
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Pixie — Multimodal Behavioral Analysis Pipeline (LangGraph + LSTM + Groq)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--video", "-v",
        default="/Users/sarahselmene/Desktop/langtarak/Pixie/aya2.mov",
        help="Path to the input video file (default: aya2.mov in project dir)",
    )
    parser.add_argument(
        "--api-key", "-k",
        default=None,
        help="Groq API key (or set GROQ_API_KEY env var)",
    )
    parser.add_argument(
        "--model", "-m",
        default="llama-3.3-70b-versatile",
        help="Groq model ID (default: llama-3.3-70b-versatile)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help="Directory to save all output CSVs and the report (default: same as video)",
    )
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Skip extraction step and use existing raw CSVs in --output-dir",
    )
    parser.add_argument(
        "--teacher-context", "-c",
        default="",
        help="Optional qualitative context from the teacher to feed into the clinical evaluation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    video_path = os.path.abspath(args.video)
    work_dir   = os.path.abspath(args.output_dir) if args.output_dir else str(Path(video_path).parent)
    api_key    = args.api_key or os.environ.get("GROQ_API_KEY", "")
    model      = args.model   or os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

    os.makedirs(work_dir, exist_ok=True)

    # Add work_dir to sys.path so config.py is importable from there
    if work_dir not in sys.path:
        sys.path.insert(0, work_dir)
    # Also add project root (where config.py lives)
    project_root = str(Path(__file__).parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║          PIXIE — Behavioral Analysis Pipeline  v2            ║
║          LangGraph + BiLSTM + Groq LLM                       ║
╚══════════════════════════════════════════════════════════════╝
  Video      : {video_path}
  Work dir   : {work_dir}
  Model      : {args.model}
  Skip extrac: {args.skip_extraction}
  API key    : {'✓ set' if api_key else '✗ MISSING — LLM step will fail'}

  Pipeline topology:
    tracking → [openface, headpose, body, face_recog]
           → [head_labeling, gaze_labeling, au_labeling]
           → merge_node → [lstm_node, llm_analysis]
           → output_node → save_report → END
""")

    if not api_key:
        print("⚠️  WARNING: No Groq API key found. Set GROQ_API_KEY or pass --api-key.")
        print("   The pipeline will run all extraction/labeling/LSTM steps but the LLM")
        print("   analysis will fail. To test without a key run with --skip-extraction\n")

    initial_state: PipelineState = {
        "video_path":      video_path,
        "work_dir":        work_dir,
        "groq_api_key":    api_key,
        "groq_model":      model,
        "skip_extraction": args.skip_extraction,
        "teacher_context": args.teacher_context,
        "error":           None,
    }

    pipeline = build_graph()

    t0 = time.time()
    final_state = pipeline.invoke(initial_state)
    elapsed = time.time() - t0

    h, rem = divmod(elapsed, 3600)
    m, s   = divmod(rem, 60)
    print(f"\n[Pipeline] Total elapsed: {int(h):02d}:{int(m):02d}:{s:05.2f}")

    if final_state.get("error"):
        print(f"\n[Pipeline] ⚠️  Completed with warnings/errors: {final_state['error']}")
        # Don't exit 1 just because LLM failed (if the html report was generated, it's mostly a success)
        if not final_state.get("output_done"):
            sys.exit(1)
    
    report_path = final_state.get("report_path", "N/A")
    html_path   = final_state.get("session_report_html", "N/A")
    lstm_csv    = final_state.get("lstm_predictions_csv", "N/A")
    n_alerts    = final_state.get("n_alerts", 0)

    print(f"\n[Pipeline] ✅ Done!")
    print(f"  📝 Clinical Report : {report_path}")
    print(f"  📄 HTML Report     : {html_path}")
    print(f"  📊 LSTM Predictions: {lstm_csv}")
    print(f"  🚨 Alerts          : {n_alerts}")


if __name__ == "__main__":
    main()
