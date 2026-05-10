"""
graph_nodes/recording_screen_node.py
=======================================
LangGraph Node: recording_screen

PURPOSE:
    Serves as the UI interface for initiating recordings, capturing video,
    and monitoring the live classroom feed.
"""

import os
import webbrowser
from pathlib import Path

def run_recording_screen(state: dict) -> dict:
    print(f"\n{'='*60}")
    print(f"  [Node: recording_screen]")
    print(f"{'='*60}\n")
    
    # Get the absolute path to recording_screen.html
    root_dir = str(Path(__file__).parent.parent)
    html_path = os.path.join(root_dir, "recording_screen.html")
    
    if os.path.isfile(html_path):
        print(f"  [Node: recording_screen] Opening Recording Dashboard in your browser...")
        print(f"  Path: {html_path}")
        
        # Open the HTML file in the default web browser
        file_uri = f"file:///{html_path.replace(os.sep, '/')}"
        webbrowser.open(file_uri)
    else:
        print(f"  [Node: recording_screen] ⚠ Warning: recording_screen.html not found at {html_path}")
        return {"errors": [f"[recording_screen] missing UI file: {html_path}"]}
    
    print("  [Node: recording_screen] ✅ Recording dashboard interface executed")
    
    return {"errors": []}
