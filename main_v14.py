import os
import cv2
import xlsxwriter
import numpy as np
from datetime import datetime
from insightface.app import FaceAnalysis

# ================= KONFIGURASI =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_INPUT = os.path.join(BASE_DIR, 'face_full')
FOLDER_OUTPUT = os.path.join(BASE_DIR, 'hasil_output')
FOLDER_CROP = os.path.join(FOLDER_OUTPUT, 'DATABASE_V14_EXCEL')

if not os.path.exists(FOLDER_CROP): os.makedirs(FOLDER_CROP)

TANGGAL = datetime.now().strftime("%Y-%m-%d_%H%M")
FILE_EXCEL = os.path.join(FOLDER_OUTPUT, f"Laporan_Visual_V14_{TANGGAL}.xlsx")

# === PARAMETER AI ===
THRESH_COSINE = 0.45 
LEARNING_RATE = 0.4
DET_CONFIDENCE = 0.50

def l2_norm(x):
    return x / np.linalg.norm(x)

def get_body_crop(img, face_bbox):
    h_img, w_img, _ = img.shape
    fx1, fy1, fx2, fy2 = face_bbox.astype(int)
    
    # Logika Crop Badan (4x tinggi wajah ke bawah)
    face_w = fx2 - fx1
    face_h = fy2 - fy1
    bx1 = max(0, fx1 - face_w)
    bx2 = min(w_img, fx2 + face_w)
    by1 = fy1
    by2 = min(h_img, fy2 + (face_h * 4))
    
    return img[by1:by2, bx1:bx2]

def main_v14_xlsx():
    print(f"[{datetime.now()}] 📊 Menyiapkan Laporan Excel Visual...")
    
    # 1. SIAPKAN EXCEL
    workbook = xlsxwriter.Workbook(FILE_EXCEL)
    worksheet = workbook.add_worksheet("Log Pengunjung")
    
    # Format Header
    fmt_header = workbook.add_format({'bold': True, 'bg_color': '#D7E4BC', 'border': 1, 'align': 'center'})
    
    headers = ['No', 'Filename', 'ID_Visitor', 'Similarity', 'Face_Visual', 'Body_Visual']
    for col, h in enumerate(headers):
        worksheet.write(0, col, h, fmt_header)

    # Atur Lebar Kolom agar gambar muat
    worksheet.set_column('A:A', 5)   # No
    worksheet.set_column('B:B', 25)  # Filename
    worksheet.set_column('C:D', 15)  # ID & Sim
    worksheet.set_column('E:F', 20)  # Kolom Gambar Wajah & Badan

    # 2. INISIALISASI AI
    app = FaceAnalysis(name='buffalo_l', root='.')
    app.prepare(ctx_id=0, det_size=(1280, 1280), det_thresh=DET_CONFIDENCE)

    session_memory = {} 
    
    if not os.path.exists(FOLDER_INPUT):
        print(f"❌ Folder {FOLDER_INPUT} tidak ditemukan.")
        return

    files = sorted([f for f in os.listdir(FOLDER_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    row = 1
    print(f"[*] Memproses {len(files)} file gambar...")

    for filename in files:
        img_path = os.path.join(FOLDER_INPUT, filename)
        img = cv2.imread(img_path)
        if img is None: continue
        
        faces = sorted(app.get(img), key=lambda x: x.bbox[0])

        for f_idx, face in enumerate(faces):
            if face.kps is None: continue
            
            # --- LOGIKA PENGENALAN (Sama seperti V12) ---
            emb_baru = l2_norm(face.embedding)
            best_id, best_score = None, 0.0

            for v_id, data in session_memory.items():
                score = np.dot(emb_baru, data['vector'])
                if score > best_score:
                    best_score, best_id = score, v_id

            if best_score > THRESH_COSINE:
                vid = best_id
                # Update ingatan (EMA)
                session_memory[vid]['vector'] = l2_norm((1-LEARNING_RATE)*session_memory[vid]['vector'] + LEARNING_RATE*emb_baru)
            else:
                vid = f"VIS_{len(session_memory)+1:03d}"
                session_memory[vid] = {'vector': emb_baru}

            # --- PROSES SIMPAN GAMBAR KE FOLDER ---
            path_id = os.path.join(FOLDER_CROP, vid)
            os.makedirs(os.path.join(path_id, 'face'), exist_ok=True)
            os.makedirs(os.path.join(path_id, 'body'), exist_ok=True)

            face_fname = f"row{row}_face.jpg"
            body_fname = f"row{row}_body.jpg"
            path_face_save = os.path.join(path_id, 'face', face_fname)
            path_body_save = os.path.join(path_id, 'body', body_fname)

            # Crop Wajah
            bbox = face.bbox.astype(int)
            face_img = img[max(0,bbox[1]):bbox[3], max(0,bbox[0]):bbox[2]]
            cv2.imwrite(path_face_save, face_img)

            # Crop Badan
            body_img = get_body_crop(img, face.bbox)
            has_body = False
            if body_img.size > 0:
                # Resize agar seragam saat masuk Excel
                body_resized = cv2.resize(body_img, (150, 200))
                cv2.imwrite(path_body_save, body_resized)
                has_body = True

            # --- TULIS KE EXCEL ---
            worksheet.set_row(row, 100) # Tinggi baris 100 pixel agar gambar muat
            worksheet.write(row, 0, row)
            worksheet.write(row, 1, filename)
            worksheet.write(row, 2, vid)
            worksheet.write(row, 3, f"{best_score:.4f}")

            # Insert Gambar Wajah
            worksheet.insert_image(row, 4, path_face_save, {'x_scale': 0.5, 'y_scale': 0.5, 'object_position': 1})
            
            # Insert Gambar Badan (Jika ada)
            if has_body:
                worksheet.insert_image(row, 5, path_body_save, {'x_scale': 0.5, 'y_scale': 0.5, 'object_position': 1})

            print(f"✅ Row {row}: {vid} | Sim: {best_score:.2f}")
            row += 1

    workbook.close()
    print("\n" + "="*60)
    print(f"🚀 SELESAI! Laporan Excel Visual siap.")
    print(f"📂 Lokasi File: {FILE_EXCEL}")
    print("="*60)

if __name__ == "__main__":
    main_v14_xlsx()