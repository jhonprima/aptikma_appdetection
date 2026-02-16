import os
import cv2
import csv
import shutil
import numpy as np
from datetime import datetime
from insightface.app import FaceAnalysis

# ================= KONFIGURASI =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_INPUT = os.path.join(BASE_DIR, 'face_full')
FOLDER_OUTPUT = os.path.join(BASE_DIR, 'hasil_output')
FOLDER_CROP = os.path.join(FOLDER_OUTPUT, 'DATABASE_V10_CENTROID')

if not os.path.exists(FOLDER_CROP): os.makedirs(FOLDER_CROP)

TANGGAL = datetime.now().strftime("%Y-%m-%d")
FILE_CSV = os.path.join(FOLDER_OUTPUT, f"Laporan_V10_Strict_{TANGGAL}.csv")

# === PARAMETER KETAT V10 ===
DET_CONFIDENCE = 0.65      
THRESH_COSINE = 0.58       # Dinaikkan agar tidak sembarang menggabungkan orang
THRESH_EUCLIDEAN = 0.90    
MAX_REPRESENTATIVES = 5    # Batasi jumlah gaya wajah per ID agar tidak "melebar"

def l2_norm(x):
    return x / np.linalg.norm(x)

def calculate_centroid(vectors):
    """Menghitung rata-rata vektor untuk mendapatkan 'Inti Identitas'."""
    return l2_norm(np.mean(vectors, axis=0))

def main_v10():
    print(f"[{datetime.now()}] 🛡️ Mengaktifkan V10: Centroid & Conflict Management...")
    
    if os.path.exists(FOLDER_CROP): shutil.rmtree(FOLDER_CROP)
    os.makedirs(FOLDER_CROP)

    app = FaceAnalysis(name='buffalo_l', root='.')
    app.prepare(ctx_id=0, det_size=(1280, 1280), det_thresh=DET_CONFIDENCE)

    files = sorted([f for f in os.listdir(FOLDER_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    # memory_batch: {'VIS_001': {'vectors': [v1, v2], 'centroid': v_avg}}
    memory_batch = {}     
    
    with open(FILE_CSV, 'w', newline='') as csvfile:
        fieldnames = ['No', 'Filename', 'Wajah_Ke', 'Status', 'ID_Visitor', 'Similarity_Score', 'Conflict_Status']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        total_row = 1
        for filename in files:
            filepath = os.path.join(FOLDER_INPUT, filename)
            img = cv2.imread(filepath)
            if img is None: continue

            faces = app.get(img)
            if not faces:
                img_rot = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                faces = app.get(img_rot)
                if faces: img = img_rot

            # Urutkan wajah dari kiri ke kanan (Sumbu X)
            faces = sorted(faces, key=lambda x: x.bbox[0])

            for f_idx, face in enumerate(faces):
                if face.kps is None: continue 

                emb_baru = l2_norm(face.embedding)
                matches = []

                # --- PENDEKATAN CENTROID: Bandingkan dengan inti identitas ---
                for v_id, data in memory_batch.items():
                    # Cek terhadap centroid (identitas utama)
                    centroid_score = np.dot(emb_baru, data['centroid'])
                    
                    if centroid_score > THRESH_COSINE:
                        matches.append((v_id, centroid_score))

                # Urutkan kandidat berdasarkan skor tertinggi
                matches = sorted(matches, key=lambda x: x[1], reverse=True)

                status, vid, conflict = "BARU", "-", "Normal"
                best_score = 0.0

                if matches:
                    best_id, best_score = matches[0]
                    
                    # LOGIKA KONFLIK: Jika skor kandidat ke-1 dan ke-2 terlalu dekat
                    if len(matches) > 1 and (matches[0][1] - matches[1][1] < 0.05):
                        conflict = f"Conflict with {matches[1][0]}"
                    
                    status, vid = "LAMA", best_id
                    
                    # Update data: Tambahkan vektor baru jika posisi berbeda
                    if best_score < 0.85 and len(memory_batch[vid]['vectors']) < MAX_REPRESENTATIVES:
                        memory_batch[vid]['vectors'].append(emb_baru)
                        memory_batch[vid]['centroid'] = calculate_centroid(memory_batch[vid]['vectors'])
                else:
                    vid = f"VIS_{len(memory_batch)+1:03d}"
                    memory_batch[vid] = {
                        'vectors': [emb_baru],
                        'centroid': emb_baru
                    }

                # Save Crop
                bbox = face.bbox.astype(int)
                y1, y2, x1, x2 = max(0, bbox[1]), min(img.shape[0], bbox[3]), max(0, bbox[0]), min(img.shape[1], bbox[2])
                face_img = img[y1:y2, x1:x2]
                
                path_id = os.path.join(FOLDER_CROP, vid)
                if not os.path.exists(path_id): os.makedirs(path_id)
                cv2.imwrite(os.path.join(path_id, f"{os.path.splitext(filename)[0]}_w{f_idx+1}.jpg"), face_img)

                print(f"[{filename[:10]}] Wajah #{f_idx+1} -> {vid} ({status}) | Score: {best_score:.2f} | {conflict}")

                writer.writerow({
                    'No': total_row, 
                    'Filename': filename, 
                    'Wajah_Ke': f_idx + 1, 
                    'Status': status, 
                    'ID_Visitor': vid,
                    'Similarity_Score': f"{best_score:.4f}",
                    'Conflict_Status': conflict
                })
                total_row += 1

    print("\n" + "="*60)
    print(f"📊 LAPORAN V10 (STRICT MODE)")
    print(f"   Total Orang Unik: {len(memory_batch)}")
    print(f"   Cek 'Conflict_Status' di CSV untuk data meragukan.")
    print("="*60)

if __name__ == "__main__":
    main_v10()