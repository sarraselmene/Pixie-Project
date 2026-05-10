"""
graph_nodes/dashboard_visualization_node.py
===========================================
LangGraph Node: dashboard_visualization

PURPOSE:
    Renders the behavioral analysis results, sessions statistics, 
    and engagement alerts for the teacher interface.
"""

import os
import webbrowser
from pathlib import Path

def run_dashboard_visualization(state: dict) -> dict:
    print(f"\n{'='*60}")
    print(f"  [Node: dashboard_visualization]")
    print(f"{'='*60}\n")
    
    # Get the absolute path to session_dashboard.html
    root_dir = str(Path(__file__).parent.parent)
    html_path = os.path.join(root_dir, "session_dashboard.html")
    
    if os.path.isfile(html_path):
        print(f"  [Node: dashboard_visualization] Opening Behavioral Dashboard in your browser...")
        print(f"  Path: {html_path}")
        
        # Open the HTML file in the default web browser
        file_uri = f"file:///{html_path.replace(os.sep, '/')}"
        webbrowser.open(file_uri)
    else:
        print(f"  [Node: dashboard_visualization] ⚠ Warning: session_dashboard.html not found at {html_path}")
        return {"errors": [f"[dashboard_visualization] missing UI file: {html_path}"]}
    
    print("  [Node: dashboard_visualization] ✅ Behavioral visualization dashboard executed")
    
    return {"errors": []}
