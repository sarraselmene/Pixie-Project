"""
visualize_scores.py
===================
Reads behavioral_scores_15s.csv and generates a self-contained interactive
HTML dashboard (behavioral_dashboard.html) using Chart.js from CDN.
No matplotlib or seaborn required.

Usage: python visualize_scores.py
"""

import pandas as pd
import json
import os

INPUT  = "behavioral_scores_15s.csv"
OUTPUT = "behavioral_dashboard.html"

def main():
    df = pd.read_csv(INPUT)
    students = sorted(df["persistent_id"].unique())
    contexts = sorted(df["context"].unique())
    
    metrics = ["attention_score", "ontask_score", "social_score",
               "physical_score", "impulsivity_score", "fatigue_score"]
    metric_labels = ["Attention", "On-Task", "Social", "Physical", "Impulsivity", "Fatigue"]

    # ── 1. Radar chart data (mean per student) ──
    radar_data = {}
    for s in students:
        vals = []
        for m in metrics:
            vals.append(round(df[df["persistent_id"] == s][m].mean(), 3))
        radar_data[s] = vals

    # ── 2. Grouped bar: scores per context per student ──
    bar_data = {}
    for s in students:
        bar_data[s] = {}
        for ctx in contexts:
            sub = df[(df["persistent_id"] == s) & (df["context"] == ctx)]
            bar_data[s][ctx] = {m.replace("_score",""): round(sub[m].mean(), 3) for m in metrics}

    # ── 3. Timeline: attention over windows per student ──
    timeline_data = {}
    for s in students:
        sub = df[df["persistent_id"] == s].sort_values("window_start_sec")
        timeline_data[s] = {
            "x": sub["window_start_sec"].tolist(),
            "attention": sub["attention_score"].where(pd.notnull(sub["attention_score"]), None).tolist(),
            "ontask": sub["ontask_score"].where(pd.notnull(sub["ontask_score"]), None).tolist(),
            "fatigue": sub["fatigue_score"].where(pd.notnull(sub["fatigue_score"]), None).tolist(),
            "context": sub["context"].tolist(),
        }

    # ── 4. On-task label rate (% on-task per student per context) ──
    ontask_rate = {}
    for s in students:
        ontask_rate[s] = {}
        for ctx in contexts:
            sub = df[(df["persistent_id"] == s) & (df["context"] == ctx)]
            ontask_rate[s][ctx] = round(sub["ontask_label"].mean() * 100, 1)

    # ── 5. Heatmap: all metrics, all students x contexts ──
    heatmap = []
    for s in students:
        for ctx in contexts:
            sub = df[(df["persistent_id"] == s) & (df["context"] == ctx)]
            row = {"student": s, "context": ctx}
            for m, ml in zip(metrics, metric_labels):
                row[ml] = round(sub[m].mean(), 3)
            heatmap.append(row)

    colors = {
        students[0]: "rgba(99, 202, 183, {a})",   # teal
        students[1]: "rgba(235, 87, 87, {a})",     # red
        students[2]: "rgba(86, 154, 235, {a})",    # blue
    }
    solid = {s: c.format(a="1") for s, c in colors.items()}
    trans = {s: c.format(a="0.25") for s, c in colors.items()}

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Behavioral Scores Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: 'Inter', sans-serif;
    background: #0f172a;
    color: #e2e8f0;
    padding: 30px 40px;
  }}
  h1 {{
    text-align: center;
    font-size: 2.2rem;
    margin-bottom: 8px;
    background: linear-gradient(135deg, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .subtitle {{
    text-align: center;
    color: #94a3b8;
    font-size: 0.95rem;
    margin-bottom: 40px;
  }}
  .grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 28px;
    max-width: 1400px;
    margin: 0 auto;
  }}
  .card {{
    background: #1e293b;
    border-radius: 16px;
    padding: 24px;
    border: 1px solid #334155;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
  }}
  .card.full {{ grid-column: 1 / -1; }}
  .card h2 {{
    font-size: 1.1rem;
    color: #94a3b8;
    margin-bottom: 16px;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 600;
  }}
  canvas {{ max-height: 420px; }}

  /* Heatmap table */
  .heatmap {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  .heatmap th {{ padding: 10px 12px; color: #94a3b8; text-align: left; font-weight: 600; border-bottom: 1px solid #334155; }}
  .heatmap td {{ padding: 10px 12px; text-align: center; font-weight: 600; border-bottom: 1px solid #1e293b; }}
  .heatmap tr:hover {{ background: #334155; }}

  /* Legend strip */
  .legend-strip {{
    display: flex;
    justify-content: center;
    gap: 30px;
    margin: 20px 0;
  }}
  .legend-item {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.9rem;
  }}
  .legend-dot {{
    width: 14px;
    height: 14px;
    border-radius: 50%;
  }}
</style>
</head>
<body>

<h1>Behavioral Scores Dashboard</h1>
<p class="subtitle">Synthetic Data &middot; 3 Students &middot; 4 Contexts &middot; 15-Second Windows</p>

<div class="legend-strip">
  <div class="legend-item"><div class="legend-dot" style="background:{solid[students[0]]}"></div>{students[0]}</div>
  <div class="legend-item"><div class="legend-dot" style="background:{solid[students[1]]}"></div>{students[1]}</div>
  <div class="legend-item"><div class="legend-dot" style="background:{solid[students[2]]}"></div>{students[2]}</div>
</div>

<div class="grid">

  <!-- 1. RADAR -->
  <div class="card">
    <h2>Overall Behavioral Profile</h2>
    <canvas id="radar"></canvas>
  </div>

  <!-- 2. ON-TASK RATE -->
  <div class="card">
    <h2>On-Task Rate by Context (%)</h2>
    <canvas id="ontaskBar"></canvas>
  </div>

  <!-- 3. TIMELINE -->
  <div class="card full">
    <h2>Attention &amp; Fatigue Timeline (all contexts)</h2>
    <canvas id="timeline"></canvas>
  </div>

  <!-- 4. HEATMAP -->
  <div class="card full">
    <h2>Score Heatmap (Student x Context)</h2>
    <table class="heatmap" id="heatmapTable">
      <thead><tr>
        <th>Student</th><th>Context</th>
        {"".join(f"<th>{ml}</th>" for ml in metric_labels)}
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <!-- 5. CONTEXT BARS -->
  <div class="card">
    <h2>Physical Activity by Context</h2>
    <canvas id="physBar"></canvas>
  </div>

  <div class="card">
    <h2>Social Interaction by Context</h2>
    <canvas id="socialBar"></canvas>
  </div>

</div>

<script>
const students = {json.dumps(students)};
const contexts = {json.dumps(contexts)};
const metricLabels = {json.dumps(metric_labels)};
const radarData = {json.dumps(radar_data)};
const barData = {json.dumps(bar_data)};
const timelineData = {json.dumps(timeline_data)};
const ontaskRate = {json.dumps(ontask_rate)};
const heatmap = {json.dumps(heatmap)};
const solidColors = {json.dumps(solid)};
const transColors = {json.dumps(trans)};

Chart.defaults.color = '#94a3b8';
Chart.defaults.borderColor = '#334155';

// ── 1. RADAR ──
new Chart(document.getElementById('radar'), {{
  type: 'radar',
  data: {{
    labels: metricLabels,
    datasets: students.map(s => ({{
      label: s,
      data: radarData[s],
      borderColor: solidColors[s],
      backgroundColor: transColors[s],
      borderWidth: 2,
      pointRadius: 4,
    }}))
  }},
  options: {{
    scales: {{ r: {{ min: 0, max: 1, ticks: {{ stepSize: 0.2, color: '#64748b' }} }} }},
    plugins: {{ legend: {{ display: false }} }}
  }}
}});

// ── 2. ON-TASK BAR ──
new Chart(document.getElementById('ontaskBar'), {{
  type: 'bar',
  data: {{
    labels: contexts,
    datasets: students.map(s => ({{
      label: s,
      data: contexts.map(c => ontaskRate[s][c]),
      backgroundColor: solidColors[s],
      borderRadius: 6,
    }}))
  }},
  options: {{
    scales: {{ y: {{ min: 0, max: 100, title: {{ display: true, text: '% Windows On-Task' }} }} }},
    plugins: {{ legend: {{ display: false }} }}
  }}
}});

// ── 3. TIMELINE ──
const tlDatasets = [];
students.forEach(s => {{
  tlDatasets.push({{
    label: s + ' Attention',
    data: timelineData[s].x.map((x, i) => ({{ x, y: timelineData[s].attention[i] }})),
    borderColor: solidColors[s],
    backgroundColor: 'transparent',
    borderWidth: 1.5,
    pointRadius: 0,
    tension: 0.3,
  }});
  tlDatasets.push({{
    label: s + ' Fatigue',
    data: timelineData[s].x.map((x, i) => ({{ x, y: timelineData[s].fatigue[i] }})),
    borderColor: solidColors[s],
    backgroundColor: 'transparent',
    borderWidth: 1.5,
    borderDash: [6, 3],
    pointRadius: 0,
    tension: 0.3,
  }});
}});
new Chart(document.getElementById('timeline'), {{
  type: 'line',
  data: {{ datasets: tlDatasets }},
  options: {{
    scales: {{
      x: {{ type: 'linear', title: {{ display: true, text: 'Time (seconds)' }} }},
      y: {{ min: 0, max: 1, title: {{ display: true, text: 'Score (0-1)' }} }},
    }},
    plugins: {{ legend: {{ labels: {{ font: {{ size: 10 }} }} }} }},
    interaction: {{ mode: 'index', intersect: false }},
  }}
}});

// ── 4. HEATMAP TABLE ──
const tbody = document.querySelector('#heatmapTable tbody');
function scoreColor(v) {{
  if (v >= 0.7) return '#22c55e';
  if (v >= 0.4) return '#eab308';
  return '#ef4444';
}}
heatmap.forEach(row => {{
  const tr = document.createElement('tr');
  tr.innerHTML = `<td style="text-align:left">${{row.student}}</td><td style="text-align:left">${{row.context}}</td>`
    + metricLabels.map(m => {{
      const v = row[m];
      return `<td style="color:${{scoreColor(v)}}">${{v.toFixed(2)}}</td>`;
    }}).join('');
  tbody.appendChild(tr);
}});

// ── 5. PHYSICAL BAR ──
new Chart(document.getElementById('physBar'), {{
  type: 'bar',
  data: {{
    labels: contexts,
    datasets: students.map(s => ({{
      label: s,
      data: contexts.map(c => barData[s][c].physical),
      backgroundColor: solidColors[s],
      borderRadius: 6,
    }}))
  }},
  options: {{
    scales: {{ y: {{ min: 0, max: 1 }} }},
    plugins: {{ legend: {{ display: false }} }}
  }}
}});

// ── 6. SOCIAL BAR ──
new Chart(document.getElementById('socialBar'), {{
  type: 'bar',
  data: {{
    labels: contexts,
    datasets: students.map(s => ({{
      label: s,
      data: contexts.map(c => barData[s][c].social),
      backgroundColor: solidColors[s],
      borderRadius: 6,
    }}))
  }},
  options: {{
    scales: {{ y: {{ min: 0, max: 1 }} }},
    plugins: {{ legend: {{ display: false }} }}
  }}
}});
</script>
</body>
</html>"""

    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Dashboard saved to {OUTPUT}")
    print(f"Open it in your browser: file:///{os.path.abspath(OUTPUT).replace(os.sep, '/')}")

if __name__ == "__main__":
    main()
