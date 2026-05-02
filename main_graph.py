"""
main_graph.py -- Pixie LangGraph v5 Pipeline Orchestrator

Pipeline:
  video_input -> yolo_pose -> yolo_face --+--> identity_resolver --+
                                          +--> sixdrepnet ---------+
                                          +--> openface -----------+
                                                                   |
  sync_ids --+--> preprocess_head -> label_head_pose --+--> label_gaze --------+
             +--> preprocess_body                      +--> label_au ----------+
             +--> preprocess_au                        +--> label_body --------+
             +--> preprocess_gaze                                              |
                                merge -> preprocessor -> lstm -> score_aggregation -> dashboard -> END
"""

import argparse, os, sys, time, operator
from pathlib import Path
from typing import TypedDict, List, Optional
from typing_extensions import Annotated

sys.path.insert(0, str(Path(__file__).parent))

from langgraph.graph import StateGraph, END

# ── Node imports ──────────────────────────────────────────────────
from graph_nodes.video_input_node      import run_video_input
from graph_nodes.yolo_pose_node        import run_yolo_pose_botsort
from graph_nodes.yolo_face_node        import run_yolo_face
from graph_nodes.identity_resolver_node import run_identity_resolver
from graph_nodes.sixdrepnet_node       import run_sixdrepnet
from graph_nodes.openface_node         import run_openface
from graph_nodes.sync_ids_node         import run_sync_ids
from graph_nodes.preprocess_head_node import run_preprocess_head
from graph_nodes.preprocess_body_node import run_preprocess_body
from graph_nodes.preprocess_au_node   import run_preprocess_au
from graph_nodes.preprocess_gaze_node import run_preprocess_gaze

from graph_nodes.label_head_pose_node   import run_label_head_pose
from graph_nodes.label_gaze_node        import run_label_gaze
from graph_nodes.label_action_units_node import run_label_au
from graph_nodes.label_body_node        import run_label_body

from graph_nodes.merge_node           import run_merge
from graph_nodes.preprocess_inference_node import run_preprocess_inference
from graph_nodes.lstm_inference_node  import run_lstm_inference
from graph_nodes.score_aggregation_node import run_score_aggregation
from graph_nodes.dashboard_visualization_node import run_dashboard_visualization


# ══════════════════════════════════════════════════════════════════
# STATE SCHEMA
# ══════════════════════════════════════════════════════════════════

class PixieState(TypedDict, total=False):
    # Input
    video_paths: List[str]
    context_labels: List[str]
    work_dir: str
    enrollment_dir: str
    db_path: str

    # Extraction intermediates (temp folders)
    body_crops_dir: str
    face_crops_dir: str

    # Raw CSVs
    raw_body_csv: str
    raw_head_pose_csv: str
    raw_au_csv: str
    raw_gaze_csv: str
    id_map_csv: str

    # Cleaned CSVs
    cleaned_head_csv: str
    cleaned_body_csv: str
    cleaned_au_csv: str
    cleaned_gaze_csv: str

    # Labeled CSVs
    labeled_head_csv: str
    labeled_gaze_csv: str
    labeled_au_csv: str
    labeled_events_csv: Optional[str]
    labeled_body_raw_csv: str
    labeled_body_summary_csv: Optional[str]

    # Merge & LSTM
    merged_csv: str
    processed_features_npy: str
    processed_metadata_csv: str
    lstm_predictions_csv: str

    # Score aggregation
    session_id: Optional[int]
    context_timeline_json: str
    session_report_json: str

    # Error accumulator
    errors: Annotated[List[str], operator.add]


# ══════════════════════════════════════════════════════════════════
# ROUTING FUNCTIONS (for parallel fan-out)
# ══════════════════════════════════════════════════════════════════

def _fanout_after_yolo_face(state: PixieState) -> list[str]:
    """After YOLO-Face: run identity_resolver, sixdrepnet, openface in parallel."""
    return ["identity_resolver", "sixdrepnet", "openface"]

def _fanout_after_sync(state: PixieState) -> list[str]:
    """After sync_ids: run 4 preprocessing nodes in parallel."""
    return ["preprocess_head", "preprocess_body", "preprocess_au", "preprocess_gaze"]

def _fanout_after_head_label(state: PixieState) -> list[str]:
    """After label_head_pose: run gaze, AU, body labeling in parallel."""
    return ["label_gaze", "label_au", "label_body"]


# ══════════════════════════════════════════════════════════════════
# BUILD GRAPH
# ══════════════════════════════════════════════════════════════════

def build_graph():
    g = StateGraph(PixieState)

    # ── Register all nodes ────────────────────────────────────────
    g.add_node("video_input",        run_video_input)
    g.add_node("yolo_pose",          run_yolo_pose_botsort)
    g.add_node("yolo_face",          run_yolo_face)
    g.add_node("identity_resolver",  run_identity_resolver)
    g.add_node("sixdrepnet",         run_sixdrepnet)
    g.add_node("openface",           run_openface)
    g.add_node("sync_ids",           run_sync_ids)
    g.add_node("preprocess_head",    run_preprocess_head)
    g.add_node("preprocess_body",    run_preprocess_body)
    g.add_node("preprocess_au",      run_preprocess_au)
    g.add_node("preprocess_gaze",    run_preprocess_gaze)
    g.add_node("label_head_pose",    run_label_head_pose)
    g.add_node("label_gaze",         run_label_gaze)
    g.add_node("label_au",           run_label_au)
    g.add_node("label_body",         run_label_body)
    g.add_node("merge",              run_merge)
    g.add_node("preprocessor",       run_preprocess_inference)
    g.add_node("lstm",               run_lstm_inference)
    g.add_node("score_aggregation",  run_score_aggregation)
    g.add_node("dashboard",          run_dashboard_visualization)

    # ── Entry ─────────────────────────────────────────────────────
    g.set_entry_point("video_input")

    # ── Extraction chain ──────────────────────────────────────────
    g.add_edge("video_input", "yolo_pose")
    g.add_edge("yolo_pose",   "yolo_face")

    # Fan-out: yolo_face → 3 parallel nodes
    g.add_conditional_edges("yolo_face", _fanout_after_yolo_face)

    # Fan-in: all 3 → sync_ids
    g.add_edge("identity_resolver", "sync_ids")
    g.add_edge("sixdrepnet",        "sync_ids")
    g.add_edge("openface",          "sync_ids")

    # Fan-out: sync_ids → 4 parallel preprocessing
    g.add_conditional_edges("sync_ids", _fanout_after_sync)

    # Fan-in: all 4 preprocess → label_head_pose
    g.add_edge("preprocess_head", "label_head_pose")
    g.add_edge("preprocess_body", "label_head_pose")
    g.add_edge("preprocess_au",   "label_head_pose")
    g.add_edge("preprocess_gaze", "label_head_pose")

    # Fan-out: label_head_pose → 3 parallel labeling
    g.add_conditional_edges("label_head_pose", _fanout_after_head_label)

    # Fan-in: all labeling → merge
    g.add_edge("label_gaze", "merge")
    g.add_edge("label_au",   "merge")
    g.add_edge("label_body", "merge")

    # Sequential: merge -> preprocessor -> lstm -> score_aggregation -> dashboard -> END
    g.add_edge("merge",              "preprocessor")
    g.add_edge("preprocessor",       "lstm")
    g.add_edge("lstm",               "score_aggregation")
    g.add_edge("score_aggregation",  "dashboard")
    g.add_edge("dashboard",          END)

    return g.compile()


# ══════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Pixie v4 — LangGraph Pipeline")
    parser.add_argument("--videos", "-v", nargs="+", required=True, help="Video file(s)")
    parser.add_argument("--contexts", "-c", nargs="*", default=[], help="Context labels per video")
    parser.add_argument("--output-dir", "-o", default=None, help="Output directory")
    parser.add_argument("--enrollment", "-e", default="enrollment", help="Enrollment photos dir")
    args = parser.parse_args()

    work_dir = os.path.abspath(args.output_dir) if args.output_dir else str(Path(args.videos[0]).parent)

    print(f"""
╔══════════════════════════════════════════════════════════╗
║           PIXIE v4 — LangGraph Pipeline                  ║
║   YOLO-Pose → YOLO-Face → Identity → 6DRepNet ‖ OpenFace║
║   → Sync → Preprocess → Label → Merge → LSTM            ║
╚══════════════════════════════════════════════════════════╝
  Videos:  {args.videos}
  Output:  {work_dir}
""")

    initial_state: PixieState = {
        "video_paths": [os.path.abspath(v) for v in args.videos],
        "context_labels": args.contexts,
        "work_dir": work_dir,
        "enrollment_dir": args.enrollment,
        "errors": [],
    }

    pipeline = build_graph()
    t0 = time.time()
    final = pipeline.invoke(initial_state)
    elapsed = time.time() - t0

    h, rem = divmod(elapsed, 3600)
    m, s = divmod(rem, 60)
    print(f"\n[Pipeline] Total: {int(h):02d}:{int(m):02d}:{s:05.2f}")

    if final.get("errors"):
        print(f"\n[Pipeline] ⚠ Errors:")
        for e in final["errors"]:
            print(f"  • {e}")

    print(f"\n[Pipeline] ✅ Done!")
    print(f"  LSTM predictions: {final.get('lstm_predictions_csv', 'N/A')}")
    print(f"  Full analysis:    {final.get('merged_csv', 'N/A')}")

if __name__ == "__main__":
    main()
