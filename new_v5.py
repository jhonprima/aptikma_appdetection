import os
import cv2
import csv
import shutil
import numpy as np
from datetime import datetime
from insightface.app import FaceAnalysis

# ================= KONFIGURASI TOTAL =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_INPUT = os.path.join(BASE_DIR, 'face_full')
FOLDER_OUTPUT = os.path.join(BASE_DIR, 'hasil_output')
FOLDER_CLUSTERING = os.path.join(FOLDER_OUTPUT, 'VALIDASI_WAJAH_V6_FLEXIBLE')

# Pastikan folder output ada
if not os.path.exists(FOLDER_CLUSTERING): os.makedirs(FOLDER_CLUSTERING)

TANGGAL = datetime.now().strftime("%Y-%m-%d_%H-%M")
FILE_CSV = os.path.join(FOLDER_OUTPUT, f"Laporan_Flexible_V6_{TANGGAL}.csv")

# === SETTINGAN SANGAT FLEKSIBEL (Jaring Ikan Pukat Harimau) ===
# Tujuannya: Menangkap SEMUA data, sortir belakangan.
THRESH_COSINE = 0.40       # Rendah: Wajah buram yang "mirip dikit" akan dianggap orang sama
MIN_DET_SCORE = 0.10       # Sangat Rendah: Wajah hantu/gelap pun akan dideteksi
MIN_FACE_SIZE = 10         # Sangat Kecil: Wajah sekecil icon pun diambil

def l2_norm(x):
    """Normalisasi vektor agar perbandingan adil."""
    return x / np.linalg.norm(x)            

def hitung_cosine(emb1, emb2):
    """Menghitung kemiripan (Makin tinggi makin mirip)."""
    return np.dot(emb1, emb2)

def main():
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 🚀 MEMULAI V6: MODE FLEKSIBEL (SEMUA WAJAH)...")
    print(f"[*] Ambang Deteksi: {MIN_DET_SCORE} | Ambang Kemiripan: {THRESH_COSINE}")
    
    # 1. BERSIHKAN FOLDER LAMA (Opsional, agar bersih)
    if os.path.exists(FOLDER_CLUSTERING):
        try:
            shutil.rmtree(FOLDER_CLUSTERING)
            os.makedirs(FOLDER_CLUSTERING)
        except Exception as e:
            print(f"[!] Gagal membersihkan folder lama: {e}")
    else:
        os.makedirs(FOLDER_CLUSTERING)

    # 2. SETUP AI (Wajib det_thresh rendah di sini juga)
    # ctx_id=0 artinya pakai GPU. Ganti ke -1 jika pakai CPU.
    app = FaceAnalysis(name='buffalo_l', root='.')
    app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=MIN_DET_SCORE)

    if not os.path.exists(FOLDER_INPUT):
        print(f"❌ Folder input '{FOLDER_INPUT}' tidak ditemukan!")
        return

    # Ambil semua file gambar
    files = sorted([f for f in os.listdir(FOLDER_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    print(f"[*] Ditemukan {len(files)} file foto asli.")
    print("="*100)
    print(f"{'Filename':<25} | {'Wajah Ke':<8} | {'Status':<8} | {'ID Visitor':<10} | {'Score':<6}")
    print("-" * 100)

    # Memori Database Wajah
    memory_batch = {}     
    total_wajah_terdeteksi = 0

    # Membuka file CSV untuk laporan
    with open(FILE_CSV, 'w', newline='') as csvfile:
        fieldnames = ['No', 'Filename_Asli', 'Wajah_Ke', 'Status', 'ID_Visitor', 'Akurasi_Deteksi', 'Kemiripan_Cosine', 'Lokasi_File_Crop']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        row_num = 1
        
        # --- LOOPING FILE ---
        for filename in files:
            filepath = os.path.join(FOLDER_INPUT, filename)
            img = cv2.imread(filepath)
            if img is None: continue

            # A. DETEKSI WAJAH
            faces = app.get(img)
            
            # Trik Rotasi: Jika 0 wajah, coba putar gambar 90 derajat siapa tau foto miring
            if len(faces) == 0:
                img_rot = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                faces_rot = app.get(img_rot)
                if len(faces_rot) > 0:
                    img = img_rot
                    faces = faces_rot

            # B. LOOPING SETIAP ORANG DALAM 1 FOTO
            # Kita pakai 'enumerate' agar tau ini wajah ke-0, ke-1, dst.
            for idx, face in enumerate(faces):
                
                # --- FILTER MINIMALIS ---
                # Hapus filter ukuran dan score tinggi. Kita terima apa adanya.
                bbox = face.bbox.astype(int)
                w_box = bbox[2] - bbox[0]
                h_box = bbox[3] - bbox[1]
                area = w_box * h_box

                # Cek score deteksi (sudah sangat rendah di config)
                if face.det_score < MIN_DET_SCORE: continue
                if area < MIN_FACE_SIZE: continue

                total_wajah_terdeteksi += 1
                emb_baru = l2_norm(face.embedding)

                # C. IDENTIFIKASI (SIAPA INI?)
                best_id = None
                best_cos = -1.0 # Mulai dari minus

                # Bandingkan dengan semua orang yang sudah diingat
                for v_id, list_emb in memory_batch.items():
                    # Kita ambil rata-rata embedding atau salah satu contoh (disini pakai max match)
                    for ref_emb in list_emb:
                        sim = hitung_cosine(emb_baru, ref_emb)
                        if sim > best_cos:
                            best_cos = sim
                            best_id = v_id

                # Keputusan
                if best_cos > THRESH_COSINE:
                    status = "LAMA"
                    vid = best_id
                    # Update ingatan AI tentang orang ini
                    memory_batch[best_id].append(emb_baru)
                else:
                    status = "BARU"
                    # Buat ID Baru: VIS_001, VIS_002, dst
                    vid = f"VIS_{len(memory_batch)+1:03d}"
                    memory_batch[vid] = [emb_baru]
                    best_cos = 0.0 # Karena baru, kemiripan = 0

                # D. AUTO-CROP & SIMPAN (BUKTI)
                # Buat folder per orang
                folder_vid = os.path.join(FOLDER_CLUSTERING, vid)
                if not os.path.exists(folder_vid): os.makedirs(folder_vid)

                # Logika Potong (+ Margin agar dagu/rambut tidak kepotong)
                h_img, w_img, _ = img.shape
                margin = 20
                x1 = max(0, bbox[0] - margin)
                y1 = max(0, bbox[1] - margin)
                x2 = min(w_img, bbox[2] + margin)
                y2 = min(h_img, bbox[3] + margin)

                face_crop = img[y1:y2, x1:x2]
                
                # Nama file unik: "event_blabla_face0.jpg"
                nama_file_crop = f"{os.path.splitext(filename)[0]}_face{idx}.jpg"
                path_simpan = os.path.join(folder_vid, nama_file_crop)

                try:
                    cv2.imwrite(path_simpan, face_crop)
                except Exception as e:
                    print(f"   [!] Gagal simpan crop: {e}")

                # E. LOGGING & CSV
                simbol = "🔄" if status == "LAMA" else "🆕"
                # Print singkat di terminal
                print(f"{simbol} {filename[:20]:<25} | #{idx:<8} | {status:<8} | {vid:<10} | {face.det_score:.2f}")

                writer.writerow({
                    'No': row_num,
                    'Filename_Asli': filename,
                    'Wajah_Ke': idx,
                    'Status': status,
                    'ID_Visitor': vid,
                    'Akurasi_Deteksi': f"{face.det_score:.4f}",
                    'Kemiripan_Cosine': f"{best_cos:.4f}",
                    'Lokasi_File_Crop': path_simpan
                })
                row_num += 1

    print("\n" + "="*60)
    print(f"📊 LAPORAN SELESAI")
    print(f"   Total File Input        : {len(files)}")
    print(f"   Total Wajah Terdeteksi  : {total_wajah_terdeteksi}")
    print(f"   Total Pengunjung Unik   : {len(memory_batch)}")
    print("-" * 60)
    print(f"📂 CEK HASIL DI: {FOLDER_CLUSTERING}")
    print("="*60)

if __name__ == "__main__":
    main()