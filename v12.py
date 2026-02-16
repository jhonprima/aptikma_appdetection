import os
import cv2
import csv
import numpy as np
from datetime import datetime
from insightface.app import FaceAnalysis

# ================= KONFIGURASI =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_INPUT = os.path.join(BASE_DIR, 'face_full')
FOLDER_OUTPUT = os.path.join(BASE_DIR, 'hasil_output')
FOLDER_CROP = os.path.join(FOLDER_OUTPUT, 'SESSION_VALIDATION_V12')

if not os.path.exists(FOLDER_CROP): os.makedirs(FOLDER_CROP)

# Reset Harian: File CSV baru setiap kali dijalankan
TANGGAL = datetime.now().strftime("%Y-%m-%d_%H%M")
FILE_CSV = os.path.join(FOLDER_OUTPUT, f"Laporan_Harian_V12_{TANGGAL}.csv")

# === PARAMETER SESI PINTAR (HASIL TUNING) ===
LEARNING_RATE = 0.4 
DET_CONFIDENCE = 0.50 
# UPDATED: Menggunakan threshold 0.45 sesuai hasil scanner untuk wajah bermasker
THRESH_COSINE = 0.45 
MIN_QUALITY_TO_LEARN = 50.0 

def l2_norm(x):
    return x / np.linalg.norm(x)

def get_blur_score(image):
    if image.size == 0: return 0
    return cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()

def main_v12_session():
    print(f"[{datetime.now()}] 🔄 Memulai Batch Harian (Mode Toleran Threshold 0.45)...")
    
    session_memory = {} 
    total_faces_detected = 0 # Counter untuk semua wajah yang ditemukan

    app = FaceAnalysis(name='buffalo_l', root='.')
    app.prepare(ctx_id=0, det_size=(1280, 1280), det_thresh=DET_CONFIDENCE)

    if not os.path.exists(FOLDER_INPUT):
        print(f"❌ Folder input '{FOLDER_INPUT}' tidak ditemukan!")
        return

    files = sorted([f for f in os.listdir(FOLDER_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    with open(FILE_CSV, 'w', newline='') as csvfile:
        fieldnames = ['No', 'Filename', 'Wajah_Ke', 'ID_Visitor', 'Status', 'Similarity', 'Quality_Score', 'Action']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        idx_global = 1
        for filename in files:
            img = cv2.imread(os.path.join(FOLDER_INPUT, filename))
            if img is None: continue

            faces = app.get(img)
            # Urutkan dari kiri ke kanan agar penomoran Wajah_Ke konsisten
            faces = sorted(faces, key=lambda x: x.bbox[0])

            for f_idx, face in enumerate(faces):
                if face.kps is None: continue 
                
                total_faces_detected += 1 # Tambah hitungan setiap wajah ditemukan

                # 1. Ekstraksi & Normalisasi
                emb_baru = l2_norm(face.embedding)
                best_id, best_score = None, 0.0

                # 2. Bandingkan dengan ingatan di sesi ini
                for v_id, data in session_memory.items():
                    score = np.dot(emb_baru, data['vector'])
                    if score > best_score:
                        best_score, best_id = score, v_id

                # 3. Keputusan & Pembelajaran Real-time
                bbox = face.bbox.astype(int)
                y1, y2, x1, x2 = max(0, bbox[1]), min(img.shape[0], bbox[3]), max(0, bbox[0]), min(img.shape[1], bbox[2])
                face_crop = img[y1:y2, x1:x2]
                blur_val = get_blur_score(face_crop)
                
                action = "No Update"
                if best_score > THRESH_COSINE:
                    vid = best_id
                    status = "DUPLIKAT"
                    if blur_val > MIN_QUALITY_TO_LEARN:
                        session_memory[vid]['vector'] = l2_norm(
                            (1 - LEARNING_RATE) * session_memory[vid]['vector'] + 
                            (LEARNING_RATE) * emb_baru
                        )
                        action = "Updated Identity"
                else:
                    vid = f"VIS_{len(session_memory)+1:03d}"
                    status = "BARU"
                    session_memory[vid] = {'vector': emb_baru}
                    action = "Created ID"

                # 4. Simpan Hasil ke Folder
                path_id = os.path.join(FOLDER_CROP, vid)
                if not os.path.exists(path_id): os.makedirs(path_id)
                cv2.imwrite(os.path.join(path_id, f"{os.path.splitext(filename)[0]}_w{f_idx+1}.jpg"), face_crop)

                print(f"📸 {filename[:15]} | Wajah #{f_idx+1} | {vid} | {status} | Sim:{best_score:.2f} | {action}")

                writer.writerow({
                    'No': idx_global,
                    'Filename': filename,
                    'Wajah_Ke': f_idx + 1,
                    'ID_Visitor': vid,
                    'Status': status,
                    'Similarity': f"{best_score:.4f}",
                    'Quality_Score': f"{blur_val:.2f}",
                    'Action': action
                })
                idx_global += 1

    # === RINGKASAN AKHIR (STATISTIK) ===
    print("\n" + "="*60)
    print(f"📊 LAPORAN AKHIR BATCH HARIAN")
    print(f"------------------------------------------------------------")
    print(f"✅ Total Wajah yang Dideteksi    : {total_faces_detected}")
    print(f"👤 Total Pengunjung Sebenarnya  : {len(session_memory)}")
    print(f"⚙️  Threshold yang Digunakan     : {THRESH_COSINE}")
    print(f"------------------------------------------------------------")
    print(f"📁 Laporan CSV: {FILE_CSV}")
    print(f"📂 Folder Hasil: {FOLDER_CROP}")
    print("="*60)

if __name__ == "__main__":
    main_v12_session()