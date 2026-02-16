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
if not os.path.exists(FOLDER_OUTPUT): os.makedirs(FOLDER_OUTPUT)

TANGGAL = datetime.now().strftime("%Y-%m-%d_%H-%M")
FILE_CSV = os.path.join(FOLDER_OUTPUT, f"Laporan_Revisi_{TANGGAL}.csv")

# === SETTING VALIDASI (YANG SUDAH DIPERBAIKI) ===
# Cosine: > 0.40 (Mirip)
THRESH_COSINE = 0.40
# Euclidean: < 1.10 (Sangat Dekat untuk Normalisasi L2)
# Karena sudah dinormalisasi, angkanya pasti kecil (0.0 - 1.4)
THRESH_EUCLIDEAN = 1.10

# ================= FUNGSI MATEMATIKA BARU =================
def l2_norm(x):
    # Fungsi untuk menormalkan vektor biar angkanya gak ribuan
    return x / np.linalg.norm(x)

def hitung_cosine(emb1, emb2):
    return np.dot(emb1, emb2) # Karena sudah dinormalkan, pembaginya pasti 1

def hitung_euclidean(emb1, emb2):
    diff = np.subtract(emb1, emb2)
    return np.sum(np.square(diff))

def main():
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 🚀 Memulai V2 (Dengan Normalisasi)...")
    
    app = FaceAnalysis(name='buffalo_l', root='.')
    app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.1)

    if not os.path.exists(FOLDER_INPUT):
        print(f"❌ Error: Folder '{FOLDER_INPUT}' tidak ditemukan!")
        return

    files = sorted([f for f in os.listdir(FOLDER_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    if not files:
        print("[-] Folder kosong.")
        return

    print(f"[*] Memproses {len(files)} foto...")
    print("="*100)
    print(f"{'Filename':<25} | {'Status':<15} | {'ID':<12} | {'Cos':<6} | {'Euc':<6} | {'Ket'}")
    print("-" * 100)

    # MEMORI
    memory_batch = {}     # Simpan vektor: {'VISITOR_01': [emb1, emb2]}
    stats_counter = {}    # Hitung jumlah: {'VISITOR_01': 1}

    with open(FILE_CSV, 'w', newline='') as csvfile:
        fieldnames = ['No', 'Filename', 'Status', 'ID_Visitor', 'Skor_Cosine', 'Skor_Euclidean', 'Keterangan']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for i, filename in enumerate(files):
            filepath = os.path.join(FOLDER_INPUT, filename)
            img = cv2.imread(filepath)
            if img is None: continue

            # A. Deteksi
            faces = app.get(img)
            if len(faces) == 0:
                img_rot = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                faces = app.get(img_rot)

            status = "NO FACE"
            vid = "-"
            scos = 0.0
            seuc = 99.0
            ket = "-"

            if len(faces) > 0:
                face = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]))[-1]
                
                # --- PERBAIKAN UTAMA: NORMALISASI ---
                emb_baru = l2_norm(face.embedding)

                # B. Bandingkan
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

                # C. Keputusan
                # Syarat: Cosine > 0.40 DAN Euclidean < 1.10
                if best_cos > THRESH_COSINE and best_euc < THRESH_EUCLIDEAN:
                    status = "DUPLIKAT"
                    vid = best_id
                    scos = best_cos
                    seuc = best_euc
                    ket = "Terdeteksi Kembali"
                    
                    # Update Memory & Counter
                    memory_batch[best_id].append(emb_baru)
                    stats_counter[best_id] += 1
                
                else:
                    status = "BARU"
                    vid = f"VIS_{len(memory_batch)+1:03d}"
                    
                    # Simpan Baru
                    memory_batch[vid] = [emb_baru]
                    stats_counter[vid] = 1 # Muncul 1 kali (si dia sendiri)
                    
                    scos = best_cos
                    seuc = best_euc
                    if best_cos == 0.0: ket = "Data Pertama"
                    else: ket = "Beda Orang"

            # Print Hanya yang Penting
            # Kalau DUPLIKAT, kasih tanda bintang biar kelihatan
            prefix = "⭐ " if status == "DUPLIKAT" else "   "
            print(f"{prefix}{filename[:23]:<25} | {status:<15} | {vid:<12} | {scos:.2f}   | {seuc:.2f}   | {ket}")

            writer.writerow({
                'No': i+1, 'Filename': filename, 'Status': status, 'ID_Visitor': vid,
                'Skor_Cosine': f"{scos:.4f}", 'Skor_Euclidean': f"{seuc:.4f}", 'Keterangan': ket
            })

    # --- LAPORAN RINGKASAN (REAL COUNT) ---
    print("\n" + "="*50)
    print("📊 LAPORAN STATISTIK VISITOR")
    print("="*50)
    
    total_unik = len(stats_counter)
    total_duplikat = sum(c - 1 for c in stats_counter.values()) # Dikurangi 1 (orang aslinya)

    print(f"Total Orang Unik (Real) : {total_unik}")
    print(f"Total Kemunculan Ulang  : {total_duplikat}")
    print("-" * 50)
    print("Detail Per ID (Yang muncul lebih dari 1x):")
    
    for vid, count in stats_counter.items():
        if count > 1:
            print(f" - {vid}: Muncul {count} kali (1 Asli + {count-1} Duplikat)")

    print("="*50)
    print(f"✅ Selesai. Laporan: {os.path.basename(FILE_CSV)}")

if __name__ == "__main__":
    main()