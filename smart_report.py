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
FOLDER_TEMP = os.path.join(FOLDER_OUTPUT, 'TEMP_COLLAGE')

if not os.path.exists(FOLDER_TEMP): os.makedirs(FOLDER_TEMP)

TANGGAL = datetime.now().strftime("%Y-%m-%d_%H%M")
FILE_EXCEL = os.path.join(FOLDER_OUTPUT, f"Laporan_Smart_V17_{TANGGAL}.xlsx")

# === PARAMETER AI ===
THRESH_COSINE = 0.45 
LEARNING_RATE = 0.4
DET_CONFIDENCE = 0.50
MIN_QUALITY_TO_LEARN = 50.0

def l2_norm(x):
    return x / np.linalg.norm(x)

def get_blur_score(image):
    if image.size == 0: return 0
    return cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()

def get_body_crop(img, face_bbox):
    h_img, w_img, _ = img.shape
    fx1, fy1, fx2, fy2 = face_bbox.astype(int)
    face_w = fx2 - fx1
    face_h = fy2 - fy1
    bx1 = max(0, fx1 - face_w)
    bx2 = min(w_img, fx2 + face_w)
    by1 = fy1
    by2 = min(h_img, fy2 + (face_h * 4))
    return img[by1:by2, bx1:bx2]

def create_collage(image_list, height=100):
    if not image_list: return None
    resized_imgs = []
    for img in image_list:
        if img.size == 0: continue
        h, w, _ = img.shape
        scale = height / h
        new_w = int(w * scale)
        resized = cv2.resize(img, (new_w, height))
        # Border putih tipis
        resized = cv2.copyMakeBorder(resized, 0, 0, 0, 2, cv2.BORDER_CONSTANT, value=[255, 255, 255])
        resized_imgs.append(resized)
    return np.hstack(resized_imgs) if resized_imgs else None

def main_v17_smart():
    print(f"[{datetime.now()}] 📊 Memulai V17: Laporan Excel Statistik Lengkap...")
    
    app = FaceAnalysis(name='buffalo_l', root='.')
    app.prepare(ctx_id=0, det_size=(1280, 1280), det_thresh=DET_CONFIDENCE)

    session_data = {} 
    
    if not os.path.exists(FOLDER_INPUT): return
    files = sorted([f for f in os.listdir(FOLDER_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    print(f"[*] Memproses {len(files)} gambar...")

    # --- TAHAP 1: AI PROCESSING ---
    for filename in files:
        img = cv2.imread(os.path.join(FOLDER_INPUT, filename))
        if img is None: continue
        
        faces = sorted(app.get(img), key=lambda x: x.bbox[0])

        for face in faces:
            if face.kps is None: continue
            
            emb_baru = l2_norm(face.embedding)
            bbox = face.bbox.astype(int)
            face_crop = img[max(0,bbox[1]):bbox[3], max(0,bbox[0]):bbox[2]]
            blur_val = get_blur_score(face_crop)
            
            best_id, best_score = None, 0.0
            for v_id, data in session_data.items():
                score = np.dot(emb_baru, data['vector'])
                if score > best_score:
                    best_score, best_id = score, v_id

            if best_score > THRESH_COSINE:
                vid = best_id
                # Update vector jika gambar tajam
                if blur_val > MIN_QUALITY_TO_LEARN:
                    session_data[vid]['vector'] = l2_norm((1-LEARNING_RATE)*session_data[vid]['vector'] + LEARNING_RATE*emb_baru)
            else:
                vid = f"VIS_{len(session_data)+1:03d}"
                session_data[vid] = {'vector': emb_baru, 'logs': []}

            body_crop = get_body_crop(img, face.bbox)
            if body_crop.size == 0: body_crop = np.zeros((100,100,3), dtype=np.uint8)

            session_data[vid]['logs'].append({
                'filename': filename,
                'score': best_score,
                'quality': blur_val,
                'face_img': face_crop,
                'body_img': body_crop
            })

    # --- TAHAP 2: BUAT EXCEL LENGKAP ---
    print(f"[*] Membuat Excel Statistik...")
    workbook = xlsxwriter.Workbook(FILE_EXCEL)
    worksheet = workbook.add_worksheet("Smart Log")
    
    # Format Style
    fmt_header = workbook.add_format({'bold': True, 'bg_color': '#366092', 'font_color': 'white', 'border': 1, 'align': 'center', 'valign': 'vcenter'})
    fmt_center = workbook.add_format({'align': 'center', 'valign': 'vcenter', 'border': 1, 'text_wrap': True})
    fmt_score_good = workbook.add_format({'align': 'center', 'valign': 'vcenter', 'border': 1, 'bg_color': '#C6EFCE', 'font_color': '#006100'})
    fmt_score_mid = workbook.add_format({'align': 'center', 'valign': 'vcenter', 'border': 1, 'bg_color': '#FFEB9C', 'font_color': '#9C5700'})
    
    # Header yang Anda minta
    headers = [
        'ID Visitor', 'Jml Muncul', 'Status', 
        'Max Similarity', 'Avg Quality', 'Daftar File (History)', 
        'Visual Wajah (Timeline)', 'Visual Badan (Timeline)'
    ]
    
    for col, h in enumerate(headers):
        worksheet.write(0, col, h, fmt_header)

    # Lebar Kolom
    worksheet.set_column('A:A', 12) # ID
    worksheet.set_column('B:C', 10) # Jml & Status
    worksheet.set_column('D:E', 12) # Sim & Quality
    worksheet.set_column('F:F', 30) # Daftar File
    worksheet.set_column('G:H', 50) # Visual

    row = 1
    for vid, data in session_data.items():
        logs = data['logs']
        
        # 1. HITUNG STATISTIK
        count = len(logs)
        scores = [l['score'] for l in logs]
        quals = [l['quality'] for l in logs]
        
        max_sim = max(scores) if scores else 0.0
        avg_qual = sum(quals) / count if count > 0 else 0
        
        # Status Pengunjung
        status = "Baru" if count == 1 else "Berulang"
        
        # Teks Daftar File (Lebih Rapi)
        file_txt = ""
        for l in logs:
            file_txt += f"• {l['filename']}\n  (Sim: {l['score']:.2f}, Q: {l['quality']:.0f})\n"

        # 2. TULIS DATA TEKS
        worksheet.set_row(row, 140) # Tinggi baris
        
        worksheet.write(row, 0, vid, fmt_center)
        worksheet.write(row, 1, count, fmt_center)
        worksheet.write(row, 2, status, fmt_center)
        
        # Format warna untuk Similarity
        fmt_sim = fmt_score_good if max_sim > 0.6 else fmt_center
        worksheet.write(row, 3, f"{max_sim:.4f}", fmt_sim)
        
        # Format warna untuk Quality
        fmt_qual = fmt_score_good if avg_qual > 60 else fmt_score_mid
        worksheet.write(row, 4, f"{avg_qual:.1f}", fmt_qual)
        
        worksheet.write(row, 5, file_txt.strip(), fmt_center)

        # 3. MASUKKAN KOLASE VISUAL
        faces = [l['face_img'] for l in logs]
        bodies = [l['body_img'] for l in logs]
        
        col_face = create_collage(faces, 100)
        col_body = create_collage(bodies, 130)
        
        path_cf = os.path.join(FOLDER_TEMP, f"{vid}_f.jpg")
        path_cb = os.path.join(FOLDER_TEMP, f"{vid}_b.jpg")
        
        scale = 0.8 if count < 8 else 0.4 # Auto scale biar muat

        if col_face is not None:
            cv2.imwrite(path_cf, col_face)
            worksheet.insert_image(row, 6, path_cf, {'x_scale': scale, 'y_scale': scale, 'object_position': 1, 'x_offset': 5, 'y_offset': 5})
            
        if col_body is not None:
            cv2.imwrite(path_cb, col_body)
            worksheet.insert_image(row, 7, path_cb, {'x_scale': scale, 'y_scale': scale, 'object_position': 1, 'x_offset': 5, 'y_offset': 5})

        print(f"✅ {vid} | MaxSim: {max_sim:.2f} | Count: {count}")
        row += 1

    workbook.close()
    print("\n" + "="*60)
    print(f"🚀 SELESAI! Laporan V17 dengan Statistik & Visual Siap.")
    print(f"📂 File: {FILE_EXCEL}")
    print("="*60)

if __name__ == "__main__":
    main_v17_smart()