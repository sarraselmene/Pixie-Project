"""
generate_synthetic_data_v3.py — Profile-driven synthetic data for V5-V12.
Output: all_raw_clean_labels_v5_v12.csv (same schema as V1-V4 data)
"""
import numpy as np, pandas as pd

FPS = 15; DUR = 600; N = FPS * DUR  # 9000 frames
STUDENTS = [f"student_V{i}" for i in range(5, 13)]
CONTEXTS = ["lecture", "writing from board", "group work", "teacher left"]
np.random.seed(123)

def blend(segs, n=N, k=11):
    a = np.zeros(n)
    for s, e, v in segs:
        a[int(s*FPS):min(int(e*FPS),n)] = v
    o = np.convolve(a, np.ones(k)/k, mode='same')
    o[:k//2]=a[:k//2]; o[-k//2:]=a[-k//2:]
    return np.clip(o, -90, 90)

def noise(a, s=0.02): return a + np.random.normal(0, s, len(a))
def scatter_bool(n, times, dur=2.0):
    a = np.zeros(n, dtype=bool)
    for t in times:
        c = int(t*FPS)+np.random.randint(-3,4)
        s,e = max(0,c-int(dur*FPS)//2), min(n,c+int(dur*FPS)//2)
        a[s:e] = True
    return a

# ═══════════════════════════════════════════════════════════════
# BEHAVIORAL PROFILES: (student, context) -> dict of raw features
# Each dict has: pitch, gaze_x, gaze_y, stability, smile_times,
#   fatigue_segs, yawn_times, talk_times, express_segs,
#   posture_segs, hand_times, disp_segs
# ═══════════════════════════════════════════════════════════════

def _default():
    return dict(pitch=[(0,600,-5)], gaze_x=[(0,600,0.0)], gaze_y=[(0,600,0.0)],
                stab=[(0,600,0.9)], smile_t=[], fat_segs=[(0,600,False)],
                yawn_t=[], talk_t=[], expr=[(0,600,0.4)],
                post=[(0,600,"sitting")], hand_t=[], disp=[(0,600,0.05)])

def _v5_lecture():
    d = _default()
    d["pitch"] = [(0,600,-3)]  # rigid upright
    d["stab"] = [(0,600,0.95)]  # locked gaze
    d["expr"] = [(0,600,0.25)]  # suppressed expression
    # Periodic leg bounces -> disp spikes
    d["disp"] = [(0,100,0.04),(100,120,0.25),(120,200,0.04),(200,230,0.28),
                 (230,350,0.04),(350,380,0.30),(380,500,0.04),(500,530,0.32),(530,600,0.04)]
    d["hand_t"] = [255]  # one deliberate hand raise
    return d

def _v5_board():
    d = _default()
    d["pitch"] = [(0,600,-15)]  # board toggle with high freq
    d["gaze_y"] = [(0,600,-0.05)]
    d["stab"] = [(0,600,0.92)]
    d["expr"] = [(0,600,0.22)]
    d["disp"] = [(0,120,0.04),(120,140,0.26),(140,300,0.04),(300,330,0.28),
                 (330,500,0.04),(500,530,0.30),(530,600,0.04)]
    return d

def _v5_group():
    d = _default()
    d["pitch"] = [(0,600,-5)]
    d["stab"] = [(0,600,0.88)]
    d["expr"] = [(0,600,0.30)]
    d["talk_t"] = [120,310,480]
    d["disp"] = [(0,150,0.04),(150,170,0.22),(170,350,0.04),(350,380,0.24),(380,600,0.04)]
    return d

def _v5_left():
    d = _default()
    d["pitch"] = [(0,600,-3)]  # stays rigid
    d["stab"] = [(0,600,0.85)]
    d["expr"] = [(0,600,0.15)]
    d["disp"] = [(0,600,0.03)]
    return d

def _v6_lecture():
    d = _default()
    # Cycling: on 0-90, off 135-210, on 250-330, off 370-420, on 460-540, off 570-600
    d["pitch"] = [(0,90,-5),(90,135,-8),(135,210,-12),(210,250,-8),(250,330,-5),
                  (330,370,-8),(370,420,-12),(420,460,-8),(460,540,-5),(540,570,-8),(570,600,-12)]
    d["gaze_x"] = [(0,90,0.0),(90,210,0.08),(210,330,0.0),(330,420,0.08),(420,540,0.0),(540,600,0.06)]
    d["stab"] = [(0,90,0.92),(90,210,0.65),(210,330,0.92),(330,420,0.65),(420,540,0.92),(540,600,0.70)]
    d["expr"] = [(0,90,0.45),(90,210,0.20),(210,330,0.45),(330,420,0.20),(420,540,0.45),(540,600,0.25)]
    d["yawn_t"] = [440]
    return d

def _v6_board():
    d = _default()
    d["pitch"] = [(0,75,-15),(75,185,-8),(185,300,-15),(300,400,-8),(400,530,-15),(530,600,-8)]
    d["gaze_y"] = [(0,75,-0.05),(75,185,0.0),(185,300,-0.05),(300,400,0.0),(400,530,-0.05),(530,600,0.0)]
    d["stab"] = [(0,75,0.90),(75,185,0.60),(185,300,0.90),(300,400,0.60),(400,530,0.90),(530,600,0.65)]
    d["expr"] = [(0,75,0.42),(75,185,0.18),(185,300,0.42),(300,400,0.18),(400,530,0.42),(530,600,0.22)]
    return d

def _v6_group():
    d = _default()
    d["pitch"] = [(0,100,-5),(100,160,-10),(160,280,-5),(280,350,-10),(350,470,-5),(470,540,-10),(540,600,-6)]
    d["stab"] = [(0,100,0.88),(100,160,0.60),(160,280,0.88),(280,350,0.60),(350,470,0.88),(470,540,0.60),(540,600,0.82)]
    d["talk_t"] = [110,290,480]
    return d

def _v6_left():
    d = _default()
    d["pitch"] = [(0,120,-8),(120,200,-15),(200,320,-8),(320,420,-15),(420,540,-8),(540,600,-14)]
    d["stab"] = [(0,120,0.72),(120,200,0.50),(200,320,0.72),(320,420,0.50),(420,540,0.72),(540,600,0.52)]
    return d

def _v7_lecture():
    d = _default()
    # Flat off-task, then spike 210-380, then back
    d["pitch"] = [(0,190,-18),(190,210,-10),(210,380,-3),(380,430,-10),(430,600,-18)]
    d["gaze_x"] = [(0,190,0.12),(190,380,0.0),(380,600,0.10)]
    d["stab"] = [(0,190,0.55),(190,380,0.92),(380,600,0.55)]
    d["expr"] = [(0,190,0.15),(190,380,0.55),(380,600,0.15)]
    d["post"] = [(0,190,"slouching"),(190,380,"sitting"),(380,600,"slouching")]
    d["hand_t"] = [280]
    d["yawn_t"] = [170]  # boredom yawn pre-spike
    d["disp"] = [(0,190,0.08),(190,380,0.18),(380,600,0.08)]
    return d

def _v7_board():
    d = _default()
    d["pitch"] = [(0,200,-18),(200,400,-12),(400,600,-18)]
    d["gaze_y"] = [(0,200,0.0),(200,400,-0.05),(400,600,0.0)]
    d["stab"] = [(0,200,0.50),(200,400,0.90),(400,600,0.50)]
    d["expr"] = [(0,200,0.12),(200,400,0.48),(400,600,0.12)]
    d["post"] = [(0,200,"slouching"),(200,400,"sitting"),(400,600,"slouching")]
    return d

def _v7_group():
    d = _default()
    d["pitch"] = [(0,150,-16),(150,350,-4),(350,600,-16)]
    d["stab"] = [(0,150,0.55),(150,350,0.90),(350,600,0.55)]
    d["expr"] = [(0,150,0.18),(150,350,0.52),(350,600,0.18)]
    d["post"] = [(0,150,"slouching"),(150,350,"sitting"),(350,600,"slouching")]
    d["talk_t"] = [200,280,330]
    return d

def _v7_left():
    d = _default()
    d["pitch"] = [(0,600,-20)]
    d["stab"] = [(0,600,0.45)]
    d["expr"] = [(0,600,0.10)]
    d["post"] = [(0,600,"slouching")]
    d["gaze_x"] = [(0,600,0.08)]
    return d

def _v8_lecture():
    d = _default()
    d["pitch"] = [(0,250,-5),(250,400,-6),(400,560,-7),(560,600,-6)]
    d["stab"] = [(0,250,0.90),(250,500,0.85),(500,600,0.82)]
    d["expr"] = [(0,200,0.42),(200,400,0.38),(400,600,0.35)]
    d["yawn_t"] = [220,430]
    d["talk_t"] = [150]  # brief peer response
    d["hand_t"] = [250]
    return d

def _v8_board():
    d = _default()
    d["pitch"] = [(0,300,-12),(300,560,-14),(560,600,-12)]
    d["gaze_y"] = [(0,600,-0.04)]
    d["stab"] = [(0,300,0.90),(300,600,0.85)]
    d["expr"] = [(0,300,0.40),(300,600,0.35)]
    return d

def _v8_group():
    d = _default()
    d["pitch"] = [(0,600,-6)]
    d["stab"] = [(0,600,0.85)]
    d["expr"] = [(0,600,0.40)]
    d["talk_t"] = [80,200,350,480]
    return d

def _v8_left():
    d = _default()
    d["pitch"] = [(0,100,-8),(100,400,-10),(400,600,-9)]
    d["stab"] = [(0,600,0.72)]
    d["expr"] = [(0,600,0.30)]
    d["talk_t"] = [120,300,450]
    return d

def _v9_lecture():
    d = _default()
    # Episodic discomfort at ~90-200, ~420-530
    d["pitch"] = [(0,90,-5),(90,200,-12),(200,260,-5),(260,420,-5),(420,530,-14),(530,600,-5)]
    d["stab"] = [(0,90,0.90),(90,200,0.62),(200,420,0.90),(420,530,0.60),(530,600,0.90)]
    d["expr"] = [(0,90,0.42),(90,130,0.22),(130,200,0.30),(200,420,0.42),(420,470,0.22),(470,530,0.30),(530,600,0.42)]
    d["disp"] = [(0,90,0.05),(90,200,0.32),(200,260,0.05),(260,420,0.04),(420,530,0.35),(530,600,0.05)]
    d["post"] = [(0,90,"sitting"),(90,200,"slouching"),(200,420,"sitting"),(420,530,"slouching"),(530,600,"sitting")]
    d["hand_t"] = [240]
    return d

def _v9_board():
    d = _default()
    d["pitch"] = [(0,120,-12),(120,200,-18),(200,420,-12),(420,500,-16),(500,600,-12)]
    d["stab"] = [(0,120,0.88),(120,200,0.60),(200,420,0.88),(420,500,0.62),(500,600,0.88)]
    d["disp"] = [(0,120,0.05),(120,200,0.30),(200,420,0.04),(420,500,0.28),(500,600,0.05)]
    d["post"] = [(0,120,"sitting"),(120,200,"slouching"),(200,420,"sitting"),(420,500,"slouching"),(500,600,"sitting")]
    return d

def _v9_group():
    d = _default()
    d["pitch"] = [(0,150,-5),(150,220,-12),(220,350,-5),(350,450,-14),(450,600,-5)]
    d["stab"] = [(0,150,0.88),(150,220,0.60),(220,350,0.88),(350,450,0.58),(450,600,0.88)]
    d["disp"] = [(0,150,0.06),(150,220,0.30),(220,350,0.05),(350,450,0.32),(450,600,0.05)]
    d["talk_t"] = [100,300,520]
    d["smile_t"] = [440]
    return d

def _v9_left():
    d = _default()
    d["pitch"] = [(0,200,-8),(200,280,-15),(280,420,-8),(420,480,-14),(480,600,-8)]
    d["stab"] = [(0,200,0.72),(200,280,0.50),(280,420,0.72),(420,480,0.52),(480,600,0.72)]
    d["disp"] = [(0,200,0.05),(200,280,0.28),(280,420,0.05),(420,480,0.25),(480,600,0.05)]
    d["talk_t"] = [150,350]
    return d

def _v10_lecture():
    d = _default()
    # Oscillating — micro social glances every ~40s
    segs_p, segs_s, segs_gx = [], [], []
    for i in range(15):
        s, e = i*40, min((i+1)*40, 600)
        if i % 2 == 0:
            segs_p.append((s,e,-5)); segs_s.append((s,e,0.88)); segs_gx.append((s,e,0.0))
        else:
            segs_p.append((s,e,-8)); segs_s.append((s,e,0.65)); segs_gx.append((s,e,0.12))
    d["pitch"] = segs_p; d["stab"] = segs_s; d["gaze_x"] = segs_gx
    d["expr"] = [(0,600,0.42)]
    d["talk_t"] = [50,130,250,310,430,510]  # frequent brief whispers
    d["smile_t"] = [55,135,315,515]
    d["hand_t"] = [245]
    d["yawn_t"] = [470]
    return d

def _v10_board():
    d = _default()
    segs_p, segs_s = [], []
    for i in range(12):
        s, e = i*50, min((i+1)*50, 600)
        if i % 2 == 0: segs_p.append((s,e,-12)); segs_s.append((s,e,0.88))
        else: segs_p.append((s,e,-8)); segs_s.append((s,e,0.65))
    d["pitch"] = segs_p; d["stab"] = segs_s
    d["talk_t"] = [60,160,280,380,500]
    d["smile_t"] = [65,285]
    return d

def _v10_group():
    d = _default()
    d["pitch"] = [(0,600,-5)]
    d["stab"] = [(0,600,0.78)]
    d["expr"] = [(0,600,0.48)]
    d["talk_t"] = [40,90,150,210,280,340,400,460,520,570]  # very frequent
    d["smile_t"] = [45,155,285,405,525]
    return d

def _v10_left():
    d = _default()
    d["pitch"] = [(0,600,-8)]
    d["stab"] = [(0,600,0.60)]
    d["expr"] = [(0,600,0.42)]
    d["talk_t"] = [30,80,140,200,260,330,400,470,540]
    d["smile_t"] = [35,145,335,475]
    d["gaze_x"] = [(0,600,0.08)]
    return d

def _v11_lecture():
    d = _default()
    d["pitch"] = [(0,600,-4)]  # steady upright
    d["stab"] = [(0,600,0.90)]
    d["expr"] = [(0,300,0.38),(300,600,0.34)]  # quiet processing
    d["yawn_t"] = [450]
    d["hand_t"] = [260]
    d["disp"] = [(0,600,0.03)]  # very still
    return d

def _v11_board():
    d = _default()
    d["pitch"] = [(0,600,-14)]  # slow board toggle
    d["gaze_y"] = [(0,600,-0.04)]
    d["stab"] = [(0,600,0.85)]
    d["expr"] = [(0,600,0.32)]
    d["disp"] = [(0,600,0.03)]
    return d

def _v11_group():
    d = _default()
    d["pitch"] = [(0,600,-5)]
    d["stab"] = [(0,600,0.85)]
    d["expr"] = [(0,600,0.35)]
    d["talk_t"] = [180,350,500]
    d["disp"] = [(0,600,0.04)]
    return d

def _v11_left():
    d = _default()
    d["pitch"] = [(0,600,-8)]
    d["stab"] = [(0,600,0.70)]
    d["expr"] = [(0,600,0.28)]
    d["talk_t"] = [200,400]
    d["disp"] = [(0,600,0.03)]
    return d

def _v12_lecture():
    d = _default()
    # Frustration arc: ok 0-135, escalate 135-330, recover 330-600
    d["pitch"] = [(0,135,-5),(135,200,-8),(200,270,-12),(270,330,-15),(330,390,-10),(390,600,-5)]
    d["stab"] = [(0,135,0.88),(135,270,0.68),(270,390,0.52),(390,460,0.72),(460,600,0.85)]
    d["expr"] = [(0,135,0.42),(135,270,0.55),(270,390,0.35),(390,600,0.42)]
    d["disp"] = [(0,135,0.05),(135,270,0.22),(270,390,0.35),(390,460,0.15),(460,600,0.05)]
    d["hand_t"] = [170, 420]
    d["yawn_t"] = []
    return d

def _v12_board():
    d = _default()
    d["pitch"] = [(0,180,-12),(180,280,-15),(280,350,-18),(350,420,-14),(420,600,-12)]
    d["stab"] = [(0,180,0.88),(180,350,0.58),(350,420,0.68),(420,600,0.85)]
    d["expr"] = [(0,180,0.40),(180,350,0.52),(350,420,0.38),(420,600,0.40)]
    d["disp"] = [(0,180,0.05),(180,350,0.30),(350,420,0.18),(420,600,0.05)]
    d["hand_t"] = [150]
    return d

def _v12_group():
    d = _default()
    d["pitch"] = [(0,200,-5),(200,300,-10),(300,380,-16),(380,450,-8),(450,600,-5)]
    d["stab"] = [(0,200,0.85),(200,380,0.52),(380,450,0.68),(450,600,0.82)]
    d["expr"] = [(0,200,0.45),(200,380,0.55),(380,450,0.38),(450,600,0.42)]
    d["disp"] = [(0,200,0.06),(200,380,0.32),(380,450,0.18),(450,600,0.06)]
    d["talk_t"] = [80,250,500]
    return d

def _v12_left():
    d = _default()
    d["pitch"] = [(0,150,-8),(150,300,-12),(300,420,-10),(420,600,-9)]
    d["stab"] = [(0,600,0.62)]
    d["expr"] = [(0,150,0.30),(150,300,0.40),(300,600,0.30)]
    d["disp"] = [(0,150,0.06),(150,300,0.18),(300,600,0.08)]
    d["talk_t"] = [100,250,400,550]
    return d

PROFILES = {
    ("student_V5","lecture"):_v5_lecture, ("student_V5","writing from board"):_v5_board,
    ("student_V5","group work"):_v5_group, ("student_V5","teacher left"):_v5_left,
    ("student_V6","lecture"):_v6_lecture, ("student_V6","writing from board"):_v6_board,
    ("student_V6","group work"):_v6_group, ("student_V6","teacher left"):_v6_left,
    ("student_V7","lecture"):_v7_lecture, ("student_V7","writing from board"):_v7_board,
    ("student_V7","group work"):_v7_group, ("student_V7","teacher left"):_v7_left,
    ("student_V8","lecture"):_v8_lecture, ("student_V8","writing from board"):_v8_board,
    ("student_V8","group work"):_v8_group, ("student_V8","teacher left"):_v8_left,
    ("student_V9","lecture"):_v9_lecture, ("student_V9","writing from board"):_v9_board,
    ("student_V9","group work"):_v9_group, ("student_V9","teacher left"):_v9_left,
    ("student_V10","lecture"):_v10_lecture, ("student_V10","writing from board"):_v10_board,
    ("student_V10","group work"):_v10_group, ("student_V10","teacher left"):_v10_left,
    ("student_V11","lecture"):_v11_lecture, ("student_V11","writing from board"):_v11_board,
    ("student_V11","group work"):_v11_group, ("student_V11","teacher left"):_v11_left,
    ("student_V12","lecture"):_v12_lecture, ("student_V12","writing from board"):_v12_board,
    ("student_V12","group work"):_v12_group, ("student_V12","teacher left"):_v12_left,
}

def blend_str(segs, n=N):
    """Blend string-valued segments (posture)."""
    a = ["sitting"] * n
    for s, e, v in segs:
        for i in range(int(s*FPS), min(int(e*FPS), n)):
            a[i] = v
    return a

def classify_gaze_h(gx):
    if gx > 0.15: return "Right"
    elif gx < -0.15: return "Left"
    return "Center"

def classify_gaze_v(gy):
    if gy > 0.12: return "Up"
    elif gy < -0.12: return "Down"
    return "Level"

def classify_pose(pitch):
    return "Up" if pitch > -22 else "Down"

def main():
    print("=" * 60)
    print("  SYNTHETIC DATA GENERATOR V3 — Students V5-V12")
    print("=" * 60)

    rows = []
    for context in CONTEXTS:
        print(f"\n[CONTEXT] {context}")
        for student in STUDENTS:
            print(f"  Generating {student}...")
            d = PROFILES[(student, context)]()

            pitch = noise(blend(d["pitch"]), 1.5)
            gx = noise(blend(d["gaze_x"]), 0.03)
            gy = noise(blend(d.get("gaze_y", [(0,600,0.0)])), 0.02)
            stab_arr = np.clip(noise(blend(d["stab"]), 0.03), 0.3, 1.0)
            expr_arr = np.clip(noise(blend(d["expr"]), 0.04), 0.0, 1.0)
            disp_arr = np.clip(noise(blend(d["disp"]), 0.015), 0.0, 1.0)
            posture = blend_str(d.get("post", [(0,600,"sitting")]))

            smile = scatter_bool(N, d.get("smile_t", []))
            fatigue = np.zeros(N, dtype=bool)
            for s, e, v in d.get("fat_segs", [(0,600,False)]):
                if v:
                    fatigue[int(s*FPS):min(int(e*FPS),N)] = True
            yawning = scatter_bool(N, d.get("yawn_t", []), dur=1.5)
            talking = scatter_bool(N, d.get("talk_t", []), dur=3.0)
            hand_raised = scatter_bool(N, d.get("hand_t", []), dur=4.0)

            for i in range(N):
                ehd = round(abs(gx[i] - pitch[i]*0.0175) + abs(gy[i] - pitch[i]*0.0175), 4)
                rows.append({
                    "frame_id": i,
                    "persistent_id": student,
                    "context": context,
                    "pose_label": classify_pose(pitch[i]),
                    "tilt_label": "No-Tilt",
                    "gaze_h_label": classify_gaze_h(gx[i]),
                    "gaze_v_label": classify_gaze_v(gy[i]),
                    "gaze_stability": round(float(stab_arr[i]), 4),
                    "eye_head_divergence": ehd,
                    "genuine_smile": bool(smile[i]),
                    "fatigue_indicator": bool(fatigue[i]),
                    "yawning": bool(yawning[i]),
                    "talking_flag": bool(talking[i]),
                    "expressiveness_score": round(float(expr_arr[i]), 4),
                    "posture": posture[i],
                    "hand_raised": int(hand_raised[i]),
                    "disp_score": round(float(disp_arr[i]), 4),
                })

    df = pd.DataFrame(rows)
    out = "all_raw_clean_labels_v5_v12.csv"
    df.to_csv(out, index=False)
    print(f"\n{'='*60}")
    print(f"  SAVED: {out}")
    print(f"  Total frames: {len(df):,}")
    print(f"  Students: {', '.join(STUDENTS)}")
    print(f"{'='*60}")

    # Summary
    for student in STUDENTS:
        s = df[df["persistent_id"]==student]
        n = len(s)
        print(f"  {student}: yawn={s['yawning'].sum()/n*100:.1f}% "
              f"talk={s['talking_flag'].sum()/n*100:.1f}% "
              f"slouch={(s['posture']=='slouching').sum()/n*100:.1f}%")

if __name__ == "__main__":
    main()
