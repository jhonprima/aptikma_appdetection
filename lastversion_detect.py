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
FOLDER_DATABASE = os.path.join(FOLDER_OUTPUT, 'DATABASE_V19_BY_ID') 
FOLDER_TEMP = os.path.join(FOLDER_OUTPUT, 'TEMP_COLLAGE') 

# Buat folder jika belum ada
if not os.path.exists(FOLDER_DATABASE): os.makedirs(FOLDER_DATABASE)
if not os.path.exists(FOLDER_TEMP): os.makedirs(FOLDER_TEMP)

TANGGAL = datetime.now().strftime("%Y-%m-%d_%H%M")
FILE_EXCEL = os.path.join(FOLDER_OUTPUT, f"Laporan_Grouped_V16_{TANGGAL}.xlsx")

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
        resized = cv2.copyMakeBorder(resized, 0, 0, 0, 5, cv2.BORDER_CONSTANT, value=[255, 255, 255])
        resized_imgs.append(resized)
    
    if not resized_imgs: return None
    return np.hstack(resized_imgs)

def main_v16():
    # Perbaikan: Menghapus emoji agar tidak UnicodeEncodeError
    print(f"[{datetime.now()}] Memulai V16: Grouping ID & Collage Excel...")
    
    app = FaceAnalysis(name='buffalo_l', root='.')
    app.prepare(ctx_id=0, det_size=(1280, 1280), det_thresh=DET_CONFIDENCE)

    session_data = {} 
    
    if not os.path.exists(FOLDER_INPUT):
        print("[ERROR] Folder input tidak ditemukan!")
        return

    files = sorted([f for f in os.listdir(FOLDER_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    print(f"[*] Memproses {len(files)} file gambar...")

    for filename in files:
        img_path = os.path.join(FOLDER_INPUT, filename) 
        img = cv2.imread(img_path)
        if img is None: continue
        
        faces = sorted(app.get(img), key=lambda x: x.bbox[0])

        for f_idx, face in enumerate(faces):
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
                status = "DUPLIKAT"
                if blur_val > MIN_QUALITY_TO_LEARN:
                    session_data[vid]['vector'] = l2_norm((1-LEARNING_RATE)*session_data[vid]['vector'] + LEARNING_RATE*emb_baru)
            else:
                vid = f"VIS_{len(session_data)+1:03d}"
                status = "BARU"
                session_data[vid] = {'vector': emb_baru, 'logs': []}

            path_id_folder = os.path.join(FOLDER_DATABASE, vid)
            os.makedirs(os.path.join(path_id_folder, 'face'), exist_ok=True)
            os.makedirs(os.path.join(path_id_folder, 'body'), exist_ok=True)

            fname_save = f"{filename}_w{f_idx+1}.jpg"
            cv2.imwrite(os.path.join(path_id_folder, 'face', fname_save), face_crop)
            
            body_crop = get_body_crop(img, face.bbox)
            if body_crop.size > 0:
                cv2.imwrite(os.path.join(path_id_folder, 'body', fname_save), body_crop)
            else:
                body_crop = np.zeros((100,100,3), dtype=np.uint8)

            session_data[vid]['logs'].append({
                'filename': filename,
                'score': best_score,
                'face_img': face_crop,
                'body_img': body_crop
            })
            
            # Perbaikan: Menghapus emoji 📸
            print(f"[PROCESS] {filename[:15]}... -> {vid} ({status})")

    print(f"\n[*] Membuat Excel Grouped untuk {len(session_data)} Pengunjung Unik...")
    
    workbook = xlsxwriter.Workbook(FILE_EXCEL)
    worksheet = workbook.add_worksheet("Log Grouped")
    
    fmt_header = workbook.add_format({'bold': True, 'bg_color': '#4F81BD', 'font_color': 'white', 'border': 1, 'align': 'center', 'valign': 'vcenter'})
    fmt_center = workbook.add_format({'align': 'center', 'valign': 'vcenter', 'border': 1, 'text_wrap': True})
    
    headers = ['ID Visitor', 'Jml Muncul', 'Daftar File (Timeline)', 'Visual Wajah (Timeline)', 'Visual Badan (Timeline)']
    for col, h in enumerate(headers):
        worksheet.write(0, col, h, fmt_header)

    worksheet.set_column('A:A', 15)
    worksheet.set_column('B:B', 10)
    worksheet.set_column('C:C', 35)
    worksheet.set_column('D:E', 50)

    row = 1
    for vid, data in session_data.items():
        logs = data['logs']
        file_list_txt = "\n".join([f"{l['filename']} ({l['score']:.2f})" for l in logs])
        
        faces_list = [l['face_img'] for l in logs]
        collage_face = create_collage(faces_list, height=100)
        path_coll_face = os.path.join(FOLDER_TEMP, f"{vid}_face_collage.jpg")
        if collage_face is not None:
            cv2.imwrite(path_coll_face, collage_face)

        bodies_list = [l['body_img'] for l in logs]
        collage_body = create_collage(bodies_list, height=150)
        path_coll_body = os.path.join(FOLDER_TEMP, f"{vid}_body_collage.jpg")
        if collage_body is not None:
            cv2.imwrite(path_coll_body, collage_body)

        worksheet.set_row(row, 160)
        worksheet.write(row, 0, vid, fmt_center)
        worksheet.write(row, 1, len(logs), fmt_center)
        worksheet.write(row, 2, file_list_txt, fmt_center)

        scale = 0.8 if len(logs) < 10 else 0.4
        if os.path.exists(path_coll_face):
            worksheet.insert_image(row, 3, path_coll_face, {'x_scale': scale, 'y_scale': scale, 'object_position': 1, 'x_offset': 5, 'y_offset': 5})
        if os.path.exists(path_coll_body):
            worksheet.insert_image(row, 4, path_coll_body, {'x_scale': scale, 'y_scale': scale, 'object_position': 1, 'x_offset': 5, 'y_offset': 5})
        row += 1

    workbook.close()
    # Perbaikan: Menghapus emoji 🚀
    print("\n" + "="*60)
    print(f"SELESAI! Cek folder 'hasil_output'.")
    print(f"1. Foto per ID tersimpan di: {FOLDER_DATABASE}")
    print(f"2. Laporan Excel Grouped di: {FILE_EXCEL}")
    print("="*60)

if __name__ == "__main__":
    main_v16()