import os
import sqlite3
import cv2
import numpy as np

try:
    from insightface.app import FaceAnalysis
except ImportError:
    print("[ERROR] insightface not installed. Run: pip install insightface onnxruntime-gpu")
    FaceAnalysis = None

from config import IdentityConfig

def l2_normalize(x):
    norm = np.linalg.norm(x)
    if norm == 0:
        return x
    return x / norm

def init_db(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS identities")
    cursor.execute("""
        CREATE TABLE identities (
            persistent_id   TEXT PRIMARY KEY,
            name            TEXT NOT NULL,
            embedding       BLOB NOT NULL,
            photo_path      TEXT
        )
    """)
    conn.commit()
    return conn

def main():
    if FaceAnalysis is None:
        return

    # Initialize InsightFace
    print("[INFO] Initializing InsightFace buffalo_l...")
    app = FaceAnalysis(name="buffalo_l", root=".")
    app.prepare(ctx_id=0, det_size=(640, 640))  # 0=GPU, -1=CPU

    # Initialize Database
    conn = init_db(IdentityConfig.DB_PATH)
    cursor = conn.cursor()

    enrollment_dir = IdentityConfig.ENROLLMENT_DIR
    if not os.path.exists(enrollment_dir):
        print(f"[WARN] Enrollment directory '{enrollment_dir}' not found. Please create it and add photos.")
        return

    student_folders = [f for f in os.listdir(enrollment_dir) if os.path.isdir(os.path.join(enrollment_dir, f))]
    if not student_folders:
        print(f"[WARN] No student folders found in '{enrollment_dir}'.")
        return

    print(f"[INFO] Found {len(student_folders)} student folders.")
    
    for idx, student_name in enumerate(student_folders):
        student_path = os.path.join(enrollment_dir, student_name)
        photos = [p for p in os.listdir(student_path) if p.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not photos:
            print(f"[WARN] No photos found for {student_name}.")
            continue
            
        persistent_id = f"student_{idx+1:03d}"
        print(f"Enrolling {student_name} -> {persistent_id} ({len(photos)} photos)")
        
        embeddings = []
        representative_photo = None
        
        for photo_file in photos:
            photo_path = os.path.join(student_path, photo_file)
            
            # Read image using numpy to safely handle Unicode/special characters in the path
            img_array = np.fromfile(photo_path, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            
            if img is None:
                print(f"  - Failed to decode image: {photo_file}")
                continue
                
            faces = app.get(img)
            if not faces:
                print(f"  - No face detected in {photo_file}")
                continue
                
            # If multiple faces, take the largest one
            face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
            embeddings.append(face.normed_embedding)
            
            if representative_photo is None:
                representative_photo = photo_path
                
        if embeddings:
            # Average and normalize
            avg_embedding = np.mean(embeddings, axis=0)
            final_embedding = l2_normalize(avg_embedding)
            
            # Save to Database
            cursor.execute("""
                INSERT OR REPLACE INTO identities (persistent_id, name, embedding, photo_path)
                VALUES (?, ?, ?, ?)
            """, (persistent_id, student_name, final_embedding.tobytes(), representative_photo))
            
            conn.commit()
            print(f"  + Enrolled successfully.")
        else:
            print(f"  ! Failed to extract embeddings for {student_name}.")

    conn.close()
    print("[INFO] Enrollment complete.")

if __name__ == "__main__":
    main()
