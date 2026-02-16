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
FOLDER_CLUSTERING = os.path.join(FOLDER_OUTPUT, 'folder_per_orang_v5') # Folder Baru V4

if not os.path.exists(FOLDER_CLUSTERING): os.makedirs(FOLDER_CLUSTERING)

TANGGAL = datetime.now().strftime("%Y-%m-%d_%H-%M")
FILE_CSV = os.path.join(FOLDER_OUTPUT, f"Laporan_Strict_V4_{TANGGAL}.csv")

# === SETTINGAN STRICT (DIPERKETAT) ===
# Sebelumnya 0.40 -> Naik ke 0.55 (Harus lebih mirip polanya)
THRESH_COSINE = 0.55 
# Sebelumnya 1.10 -> Turun ke 0.90 (Jarak harus lebih dekat)
THRESH_EUCLIDEAN = 0.90
# Minimal Kualitas Wajah (Skor Deteksi 0-1)
MIN_DET_SCORE = 0.50

def l2_norm(x):
    return x / np.linalg.norm(x)

def hitung_cosine(emb1, emb2):
    return np.dot(emb1, emb2)

def hitung_euclidean(emb1, emb2):
    diff = np.subtract(emb1, emb2)
    return np.sum(np.square(diff))

def main():
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 🚀 Memulai V4 (High Res & Strict)...")
    
    # BERSIHKAN FOLDER LAMA
    if os.path.exists(FOLDER_CLUSTERING):
        shutil.rmtree(FOLDER_CLUSTERING)
    os.makedirs(FOLDER_CLUSTERING)

    # --- UPGRADE 1: RESOLUSI TINGGI ---
    # Ubah det_size dari (640, 640) menjadi (1280, 1280)
    # Agar wajah kecil di CCTV terlihat lebih jelas bedanya
    app = FaceAnalysis(name='buffalo_l', root='.')
    app.prepare(ctx_id=0, det_size=(1280, 1280), det_thresh=0.1)

    if not os.path.exists(FOLDER_INPUT):
        print(f"❌ Folder '{FOLDER_INPUT}' tidak ditemukan!")
        return

    files = sorted([f for f in os.listdir(FOLDER_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    print(f"[*] Memproses {len(files)} foto dengan mode SUPER KETAT...")
    print("="*100)
    print(f"{'Filename':<25} | {'Status':<15} | {'Folder ID':<15} | {'Size (Px)'}")
    print("-" * 100)

    memory_batch = {}     
    stats_counter = {}

    with open(FILE_CSV, 'w', newline='') as csvfile:
        fieldnames = ['No', 'Filename', 'Status', 'ID_Visitor', 'Lokasi_Folder', 'Skor_Cosine', 'Skor_Euclidean']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for i, filename in enumerate(files):
            filepath = os.path.join(FOLDER_INPUT, filename)
            img = cv2.imread(filepath)
            if img is None: continue

            # A. DETEKSI
            faces = app.get(img)
            
            # Coba Rotasi kalau gagal
            if len(faces) == 0:
                img_rot = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)  
                faces = app.get(img_rot)

            status = "NO FACE"
            vid = "UNKNOWN"
            scos = 0.0  
            seuc = 99.0
            folder_target = "-"
            face_size = 0

            if len(faces) > 0:
                # Ambil wajah terbesar
                face = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]))[-1]
                
                # Hitung ukuran wajah (lebar x tinggi)
                w = face.bbox[2] - face.bbox[0]
                h = face.bbox[3] - face.bbox[1]
                face_size = int(w * h)

                # --- UPGRADE 2: FILTER KUALITAS ---
                # Kalau skor deteksi rendah (buram/ragu-ragu), jangan diproses
                if face.det_score < MIN_DET_SCORE:
                    status = "BAD QUALITY"
                else:
                    emb_baru = l2_norm(face.embedding)

                    # B. BANDINGKAN
                    best_id = None
                    best_cos = 0.0
                    best_euc = 99.0

                    for v_id, list_emb in memory_batch.items():
                        for ref_emb in list_emb:
                            c = hitung_cosine(emb_baru, ref_emb)
                            e = hitung_euclidean(emb_baru, ref_emb)
                            if c > best_cos:
                                best_cos = c
                                best_euc = e
                                best_id = v_id

                    # C. KEPUTUSAN (STRICT MODE)
                    # Cosine harus > 0.55 DAN Euclidean < 0.90
                    if best_cos > THRESH_COSINE and best_euc < THRESH_EUCLIDEAN:
                        status = "DUPLIKAT"
                        vid = best_id
                        scos = best_cos
                        seuc = best_euc
                        # Update memori (Self Learning)
                        memory_batch[best_id].append(emb_baru)
                        stats_counter[best_id] += 1
                    else:
                        status = "BARU"
                        vid = f"VIS_{len(memory_batch)+1:03d}"
                        memory_batch[vid] = [emb_baru]
                        stats_counter[vid] = 1
                        scos = best_cos
                        seuc = best_euc

                    # GROUPING FOLDER
                    folder_orang_ini = os.path.join(FOLDER_CLUSTERING, vid)
                    if not os.path.exists(folder_orang_ini):
                        os.makedirs(folder_orang_ini)
                    
                    shutil.copy2(filepath, os.path.join(folder_orang_ini, filename))
                    folder_target = vid

            # Print
            prefix = "✅ " if status == "DUPLIKAT" else "🆕 " if status == "BARU" else "⚠️ "
            print(f"{prefix}{filename[:23]:<25} | {status:<15} | {folder_target:<15} | {face_size}")

            writer.writerow({
                'No': i+1, 'Filename': filename, 'Status': status, 'ID_Visitor': vid,
                'Lokasi_Folder': folder_target,
                'Skor_Cosine': f"{scos:.4f}", 'Skor_Euclidean': f"{seuc:.4f}"
            })

    print("\n" + "="*60)
    print(f"✅ Selesai V4! Cek folder: {FOLDER_CLUSTERING}")
    print("="*60)

if __name__ == "__main__":
    main()