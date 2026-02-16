import os
import cv2
import csv
import numpy as np
from datetime import datetime
from insightface.app import FaceAnalysis

# ================= KONFIGURASI =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Folder Input (Pastikan folder 'face_full' ada dan berisi foto)
FOLDER_INPUT = os.path.join(BASE_DIR, 'face_full')

# 2. Folder Output (Akan dibuat otomatis)
FOLDER_OUTPUT = os.path.join(BASE_DIR, 'hasil_output')
if not os.path.exists(FOLDER_OUTPUT): os.makedirs(FOLDER_OUTPUT)

# 3. Nama File Laporan
TANGGAL = datetime.now().strftime("%Y-%m-%d_%H-%M")
FILE_CSV = os.path.join(FOLDER_OUTPUT, f"Laporan_Hybrid_{TANGGAL}.csv")

# ================= SETTINGAN VALIDASI HYBRID =================
# Ambang Batas Cosine (Semakin TINGGI = Semakin Mirip)
# Standar: > 0.40
THRESH_COSINE = 0.40  

# Ambang Batas Euclidean (Semakin KECIL = Semakin Dekat/Identik)
# Standar: < 1.25
THRESH_EUCLIDEAN = 1.25 

def hitung_cosine(emb1, emb2):
    # Skor 0.0 s/d 1.0
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

def hitung_euclidean(emb1, emb2):
    # Skor 0.0 s/d Tak Terhingga
    diff = np.subtract(emb1, emb2)
    return np.sum(np.square(diff))

def main():
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 🚀 Memulai Sistem Hybrid (ArcFace + Euclid)...")
    
    # --- LOAD MODEL ARCFACE ---
    # Deteksi agresif (det_thresh=0.1) untuk menangkap wajah CCTV/Menunduk
    print("[*] Menyiapkan Model AI (Downloading pack if needed)...")
    app = FaceAnalysis(name='buffalo_l', root='.')
    app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.1)

    # --- CEK DATA ---
    if not os.path.exists(FOLDER_INPUT):
        print(f"❌ Error: Folder '{FOLDER_INPUT}' tidak ditemukan!")
        return

    files = sorted([f for f in os.listdir(FOLDER_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    if not files:
        print("[-] Folder 'face_full' kosong.")
        return

    print(f"[*] Memproses {len(files)} foto dengan Metode Hybrid...")
    print("="*95)
    print(f"{'Filename':<20} | {'Status':<15} | {'Cos':<6} | {'Euc':<6} | {'Keterangan'}")
    print("-" * 95)

    # --- MEMORI HARIAN (RESET SETIAP RUN) ---
    memory_batch = {} 

    with open(FILE_CSV, 'w', newline='') as csvfile:
        fieldnames = ['No', 'Filename', 'Status', 'ID_Visitor', 'Skor_Cosine', 'Skor_Euclidean', 'Detail_Validasi']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for i, filename in enumerate(files):
            filepath = os.path.join(FOLDER_INPUT, filename)
            img = cv2.imread(filepath)
            
            if img is None: continue

            # A. DETEKSI
            faces = app.get(img)
            
            # Auto-Rotate jika gagal (Fitur Tambahan)
            if len(faces) == 0:
                img_rot = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                faces = app.get(img_rot)

            status = "NO FACE"
            visitor_id = "-"
            skor_cos = 0.0
            skor_euc = 99.0
            ket = "-"

            if len(faces) > 0:
                # Ambil wajah terbesar
                face = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]))[-1]
                emb_baru = face.embedding

                # B. BANDINGKAN DENGAN MEMORI
                best_match_id = None
                best_cos = 0.0
                best_euc = 99.0

                for v_id, list_emb in memory_batch.items():
                    for ref_emb in list_emb:
                        c_val = hitung_cosine(emb_baru, ref_emb)
                        e_val = hitung_euclidean(emb_baru, ref_emb)
                        
                        # Cari kandidat paling mirip (Cosine Tertinggi)
                        if c_val > best_cos:
                            best_cos = c_val
                            best_euc = e_val
                            best_match_id = v_id

                # C. KEPUTUSAN FINAL (HYBRID)
                # SYARAT: Cosine > 0.40 DAN Euclidean < 1.25
                if best_cos > THRESH_COSINE and best_euc < THRESH_EUCLIDEAN:
                    status = "DUPLIKAT"
                    visitor_id = best_match_id
                    skor_cos = best_cos
                    skor_euc = best_euc
                    ket = "Lolos Validasi Ganda"
                    
                    # Update Memori (Self Learning)
                    memory_batch[best_match_id].append(emb_baru)
                
                else:
                    status = "BARU"
                    visitor_id = f"VISITOR_{len(memory_batch)+1:04d}"
                    memory_batch[visitor_id] = [emb_baru] # Simpan data baru
                    skor_cos = best_cos
                    skor_euc = best_euc
                    
                    if best_cos > THRESH_COSINE:
                        ket = "Ditolak Euclidean (Jauh)"
                    elif best_cos == 0.0:
                        ket = "Data Pertama"
                    else:
                        ket = "Beda Orang"

            # Print & Save
            print(f"{filename[:20]:<20} | {status:<15} | {skor_cos:.3f}  | {skor_euc:.3f}  | {ket}")
            
            writer.writerow({
                'No': i+1,
                'Filename': filename,
                'Status': status,
                'ID_Visitor': visitor_id,
                'Skor_Cosine': f"{skor_cos:.4f}",
                'Skor_Euclidean': f"{skor_euc:.4f}",
                'Detail_Validasi': ket
            })

    print("="*95)
    print(f"✅ Selesai! Cek file CSV di folder 'hasil_output'")

if __name__ == "__main__":
    main()