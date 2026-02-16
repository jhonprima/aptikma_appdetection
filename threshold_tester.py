import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

# ================= KONFIGURASI =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_INPUT = os.path.join(BASE_DIR, 'face_full')

def l2_norm(x):
    return x / np.linalg.norm(x)

def main_full_scan():
    print("🚀 Memulai Full Scan pada folder face_full...")
    app = FaceAnalysis(name='buffalo_l', root='.')
    app.prepare(ctx_id=0, det_size=(640, 640))

    files = [f for f in os.listdir(FOLDER_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    all_data = []

    # 1. Ekstraksi Fitur dari SEMUA file
    print(f"[*] Mengekstrak fitur dari {len(files)} file...")
    for filename in files:
        img = cv2.imread(os.path.join(FOLDER_INPUT, filename))
        if img is None: continue
        
        faces = app.get(img)
        if faces:
            # Ambil wajah utama dalam frame
            face = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))[-1]
            all_data.append({
                'name': filename,
                'emb': l2_norm(face.embedding)
            })

    # 2. Perbandingan All-to-All
    print("\n" + "="*80)
    print(f"{'File A':<30} | {'File B':<30} | {'Skor Cosine'}")
    print("-" * 80)

    # Kita hanya tampilkan yang skornya di antara 0.40 - 0.60 
    # Karena di rentang inilah 'perdebatan' ID baru vs lama sering terjadi
    for i in range(len(all_data)):
        for j in range(i + 1, len(all_data)):
            score = np.dot(all_data[i]['emb'], all_data[j]['emb'])
            
            if 0.40 <= score <= 0.65:
                print(f"{all_data[i]['name'][:30]:<30} | {all_data[j]['name'][:30]:<30} | {score:.4f}")

    print("="*80)
    print("\n💡 ANALISIS UNTUK MAGANG:")
    print("1. Cari pasangan file yang Anda tahu itu ORANG YANG SAMA.")
    print("2. Lihat skornya. Jika skornya 0.51, berarti threshold harus di bawah itu (misal 0.50).")
    print("3. Cari juga pasangan yang ORANGNYA BERBEDA tapi skornya tinggi (misal 0.45).")
    print("4. Threshold terbaik adalah angka yang berada di TENGAH-TENGAH kedua kondisi tersebut.")

if __name__ == "__main__":
    main_full_scan()