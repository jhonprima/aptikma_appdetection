import os
import cv2
import csv
import shutil
import numpy as np
from datetime import datetime
from insightface.app import FaceAnalysis

# ================= KONFIGURASI SISTEM =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_INPUT = os.path.join(BASE_DIR, 'face_full')
FOLDER_OUTPUT = os.path.join(BASE_DIR, 'hasil_output')
FOLDER_CROP = os.path.join(FOLDER_OUTPUT, 'DATABASE_INCLUSIVE_V8')

if not os.path.exists(FOLDER_CROP): os.makedirs(FOLDER_CROP)

TANGGAL = datetime.now().strftime("%Y-%m-%d")
FILE_CSV = os.path.join(FOLDER_OUTPUT, f"Laporan_Inclusive_V8_{TANGGAL}.csv")

# === PARAMETER INKLUSIF (MENERIMA SEMUA) ===
DET_CONFIDENCE = 0.45      # DITURUNKAN: Biar wajah blur/samar tetap kena
THRESH_COSINE = 0.50       # SEDANG: Menyeimbangkan antara akurasi dan variasi pose
THRESH_EUCLIDEAN = 1.00    # LONGGAR: Memberi ruang untuk wajah yang tidak fokus
MIN_LAPLACIAN_VAR = 40.0   # Hanya untuk LABELING (Bukan filter)

def l2_norm(x):
    return x / np.linalg.norm(x)

def get_blur_score(image):
    if image.size == 0: return 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def main_v8_inclusive():
    print(f"[{datetime.now()}] 👥 Mengaktifkan V8: Mode Inklusif (Hitung Semua Wajah)...")
    
    # Hapus folder lama agar hasil verifikasi visual bersih
    if os.path.exists(FOLDER_CROP): shutil.rmtree(FOLDER_CROP)
    os.makedirs(FOLDER_CROP)

    app = FaceAnalysis(name='buffalo_l', root='.')
    app.prepare(ctx_id=0, det_size=(1280, 1280), det_thresh=DET_CONFIDENCE)

    files = sorted([f for f in os.listdir(FOLDER_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    memory_batch = {}     
    stats_counter = {}
    
    with open(FILE_CSV, 'w', newline='') as csvfile:
        fieldnames = ['No', 'Filename', 'ID_Visitor', 'Status', 'Blur_Score', 'Kualitas', 'Cos', 'Euc']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        idx_global = 1
        for filename in files:
            filepath = os.path.join(FOLDER_INPUT, filename)
            img = cv2.imread(filepath)
            if img is None: continue

            faces = app.get(img)
            
            # Jika tidak ada wajah, coba rotasi (SOP Standar)
            if not faces:
                img_rot = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                faces = app.get(img_rot)
                if faces: img = img_rot

            for f_idx, face in enumerate(faces):
                # PROTEKSI BENDA MATI: Wajah harus punya landmark (mata/hidung)
                if face.kps is None:
                    continue 

                bbox = face.bbox.astype(int)
                # Crop wajah untuk analisis
                y1, y2 = max(0, bbox[1]), min(img.shape[0], bbox[3])
                x1, x2 = max(0, bbox[0]), min(img.shape[1], bbox[2])
                face_img = img[y1:y2, x1:x2]
                
                # Cek tingkat blur (hanya untuk catatan)
                blur_score = get_blur_score(face_img)
                kualitas = "TAJAM" if blur_score > MIN_LAPLACIAN_VAR else "BLUR"

                # Pengenalan
                emb_baru = l2_norm(face.embedding)
                best_id, best_cos, best_euc = None, 0.0, 99.0

                for v_id, list_emb in memory_batch.items():
                    for ref_emb in list_emb:
                        cos = np.dot(emb_baru, ref_emb)
                        euc = np.sum(np.square(emb_baru - ref_emb))
                        if cos > best_cos:
                            best_cos, best_euc, best_id = cos, euc, v_id

                # Keputusan (Sangat Inklusif)
                if best_cos > THRESH_COSINE and best_euc < THRESH_EUCLIDEAN:
                    status, vid = "LAMA", best_id
                    memory_batch[vid].append(emb_baru)
                    stats_counter[vid] += 1
                else:
                    status, vid = "BARU", f"VIS_{len(memory_batch)+1:03d}"
                    memory_batch[vid] = [emb_baru]
                    stats_counter[vid] = 1

                # Simpan Hasil Crop (Walaupun blur tetap disimpan di folder ID-nya)
                path_id = os.path.join(FOLDER_CROP, vid)
                if not os.path.exists(path_id): os.makedirs(path_id)
                cv2.imwrite(os.path.join(path_id, f"{filename}_f{f_idx}.jpg"), face_img)

                print(f"👤 {vid} | {kualitas} ({blur_score:.1f}) | {status} | File: {filename}")
                
                writer.writerow({
                    'No': idx_global, 'Filename': filename, 'ID_Visitor': vid,
                    'Status': status, 'Blur_Score': f"{blur_score:.2f}",
                    'Kualitas': kualitas, 'Cos': f"{best_cos:.4f}", 'Euc': f"{best_euc:.4f}"
                })
                idx_global += 1

    print("\n" + "="*60)
    print(f"📊 DATA FINAL (MODE INKLUSIF):")
    print(f"   Total Pengunjung Unik: {len(memory_batch)}")
    print(f"   Total Wajah (Termasuk Blur): {idx_global - 1}")
    print("="*60)

if __name__ == "__main__":
    main_v8_inclusive()