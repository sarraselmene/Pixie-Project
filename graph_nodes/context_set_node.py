"""
graph_nodes/context_set_node.py
===============================
LangGraph Node: context_set

PURPOSE:
    This node is intended to set or modify the session context
    (e.g., lecture, exam, individual work) for the current video.
    
    The user will fill this in later with specific business logic.
"""

def run_context_set(state: dict) -> dict:
    print(f"\n{'='*60}")
    print(f"  [Node: context_set]")
    print(f"{'='*60}\n")
    
    # Extract current state (optional)
    video_paths = state.get("video_paths", [])
    context_labels = state.get("context_labels", [])
    
    # -------------------------------------------------------------
    # TODO: Add your custom context-setting logic here!
    # For example: parse the video filename to extract context,
    # prompt an API, or update the state with a default context.
    # -------------------------------------------------------------
    
    print("  [Node: context_set] ✅ Context placeholder executed")
    
    # Return updates to the state
    return {
        # "context_labels": updated_contexts,
        "errors": []
    }
