import os
import cv2
import shutil
import csv
import numpy as np
from datetime import datetime
from insightface.app import FaceAnalysis

# --- KONFIGURASI ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_ANTREAN = os.path.join(BASE_DIR, 'queue_pending')
FOLDER_SELESAI = os.path.join(BASE_DIR, 'queue_completed')

# Pastikan folder ada
if not os.path.exists(FOLDER_SELESAI): os.makedirs(FOLDER_SELESAI)

# --- SETTING VALIDASI HYBRID ---
THRESH_COSINE = 0.40     # Batas Kemiripan (Minimal)
THRESH_EUCLIDEAN = 1.25  # Batas Jarak (Maksimal)

def hitung_cosine(emb1, emb2):
    # Skor 0.0 s/d 1.0 (Semakin tinggi semakin mirip)
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

def hitung_euclidean(emb1, emb2):
    # Skor 0.0 s/d Tak Terhingga (Semakin kecil semakin dekat/mirip)
    diff = np.subtract(emb1, emb2)
    return np.sum(np.square(diff))

def main_worker():
    print(f"[{datetime.now()}] 🌙 Worker Hybrid Bangun. Memulai Validasi Ganda...")

    # 1. LOAD MODEL ARCFACE
    # det_thresh=0.1 --> Agar wajah menunduk/gelap tetap terdeteksi
    app = FaceAnalysis(name='buffalo_l', root='.')
    app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.1)

    # 2. SIAPKAN MEMORI HARIAN (RESET TIAP MALAM)
    memory_batch = {} # Format: {'ID_XXX': [emb1, emb2]}

    files = sorted(os.listdir(FOLDER_ANTREAN))
    if not files:
        print("[-] Tidak ada antrean foto. Worker tidur lagi.")
        return

    # 3. SIAPKAN FILE LAPORAN CSV
    tgl = datetime.now().strftime("%Y-%m-%d")
    nama_csv = f"Laporan_Visitor_{tgl}.csv"
    
    print(f"[*] Memproses {len(files)} foto...")
    print("="*90)
    print(f"{'File':<20} | {'Status':<15} | {'Cos':<6} | {'Euc':<6} | {'Validasi'}")
    print("-" * 90)

    with open(nama_csv, 'w', newline='') as csvfile:
        fieldnames = ['Waktu', 'File', 'Status', 'ID_Visitor', 'Skor_Cosine', 'Skor_Euclidean', 'Ket_Validasi']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for filename in files:
            filepath = os.path.join(FOLDER_ANTREAN, filename)
            img = cv2.imread(filepath)
            
            if img is None: continue

            # A. DETEKSI WAJAH
            faces = app.get(img)
            
            # Trik Rotasi (Jika wajah miring tidak terdeteksi)
            if len(faces) == 0:
                img_rot = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                faces = app.get(img_rot)

            status = "TIDAK ADA"
            visitor_id = "-"
            skor_cos = 0.0
            skor_euc = 99.0
            ket_validasi = "-"

            if len(faces) > 0:
                # Ambil wajah terbesar
                face = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]))[-1]
                emb_baru = face.embedding

                # B. BANDINGKAN DENGAN MEMORI (HYBRID CHECK)
                best_match_id = None
                best_cos = 0.0
                best_euc = 99.0

                for v_id, list_emb in memory_batch.items():
                    for ref_emb in list_emb:
                        c_val = hitung_cosine(emb_baru, ref_emb)
                        e_val = hitung_euclidean(emb_baru, ref_emb)
                        
                        # Cari skor cosine tertinggi sebagai kandidat utama
                        if c_val > best_cos:
                            best_cos = c_val
                            best_euc = e_val
                            best_match_id = v_id

                # C. KEPUTUSAN FINAL (VALIDASI GANDA)
                # Syarat: Cosine TINGGI (>0.40) DAN Euclidean RENDAH (<1.25)
                if best_cos > THRESH_COSINE and best_euc < THRESH_EUCLIDEAN:
                    status = "DUPLIKAT"
                    visitor_id = best_match_id
                    skor_cos = best_cos
                    skor_euc = best_euc
                    ket_validasi = "Lolos Validasi Ganda"
                    
                    # Self-Learning: Tambahkan variasi wajah baru ini ke memori ID tersebut
                    memory_batch[best_match_id].append(emb_baru)
                
                else:
                    status = "BARU"
                    visitor_id = f"VISITOR_{len(memory_batch)+1:04d}"
                    # Simpan orang baru ke memori
                    memory_batch[visitor_id] = [emb_baru]
                    
                    skor_cos = best_cos
                    skor_euc = best_euc
                    if best_cos > THRESH_COSINE:
                        ket_validasi = "Ditolak Euclidean (Jarak Jauh)"
                    else:
                        ket_validasi = "Data Baru"

            # D. OUTPUT & PINDAH FILE
            print(f"{filename[:20]:<20} | {status:<15} | {skor_cos:.3f}  | {skor_euc:.3f}  | {ket_validasi}")
            
            writer.writerow({
                'Waktu': datetime.now().strftime("%H:%M:%S"),
                'File': filename,
                'Status': status,
                'ID_Visitor': visitor_id,
                'Skor_Cosine': f"{skor_cos:.4f}",
                'Skor_Euclidean': f"{skor_euc:.4f}",
                'Ket_Validasi': ket_validasi
            })

            shutil.move(filepath, os.path.join(FOLDER_SELESAI, filename))

    print("="*90)
    print(f"✅ Selesai. Laporan tersimpan: {nama_csv}")

if __name__ == "__main__":
    main_worker()