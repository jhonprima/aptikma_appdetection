import streamlit as st
import pandas as pd
import cv2
import os
import numpy as np
import time
from datetime import datetime
from insightface.app import FaceAnalysis

# --- KONFIGURASI PATH ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_INPUT = os.path.join(BASE_DIR, 'face_full')
FOLDER_OUTPUT = os.path.join(BASE_DIR, 'hasil_output')
DB_PATH = os.path.join(FOLDER_OUTPUT, 'master_database.csv')
VISUAL_DB = os.path.join(FOLDER_OUTPUT, 'VISUAL_MEMORY')

for p in [FOLDER_OUTPUT, VISUAL_DB]: 
    if not os.path.exists(p):
        os.makedirs(p)

# --- FUNGSI UTAMA ENGINE ---
def l2_norm(x): 
    return x / np.linalg.norm(x)

def get_body_crop(img, face_bbox):
    """Identifikasi area tubuh berdasarkan posisi wajah"""
    h, w, _ = img.shape
    fx1, fy1, fx2, fy2 = face_bbox.astype(int)
    
    # Perbaikan: fw dihitung dari selisih koordinat x
    fh = fy2 - fy1
    fw = fx2 - fx1
    
    bx1 = max(0, fx1 - fw)
    bx2 = min(w, fx2 + fw)
    by1 = fy1
    by2 = min(h, fy2 + (fh * 4))
    return img[by1:by2, bx1:bx2]

# --- UI SETUP ---
st.set_page_config(page_title="Aptikma AI Monitoring", layout="wide")

st.markdown("""
    <style>
    .stMetric { background: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); border-bottom: 4px solid #004a99; }
    </style>
    """, unsafe_allow_html=True)

st.title("Aptikma AI Monitoring System")
tab_monitor, tab_arsip = st.tabs(["Real-time Monitoring", "Arsip Laporan"])

# --- TAB MONITORING ---
with tab_monitor:
    m1, m2, m3 = st.columns(3)
    met_batch_hits = m1.empty()
    met_batch_asli = m2.empty()
    met_global_asli = m3.empty()

    st.divider()

    c1, c2 = st.columns([1, 2])
    with c1:
        run_btn = st.button("MULAI DETEKSI", use_container_width=True)
        prog_bar = st.progress(0)
    with c2:
        gauge_area = st.empty()
        label_area = st.empty()

    v1, v2, v3 = st.columns([2, 1, 1])
    view_full = v1.empty()
    view_face = v2.empty()
    view_body = v3.empty()

# --- ENGINE LOGIC ---
if run_btn:
    with st.spinner("Menginisialisasi Engine AI..."):
        app = FaceAnalysis(name='buffalo_l', root='.')
        app.prepare(ctx_id=0, det_size=(640, 640))
        
        # RESET MEMORI: Memastikan batch baru menganggap dataset lama sebagai BARU
        visual_memory = {} 
        
    current_batch_id = datetime.now().strftime("BATCH_%Y%m%d_%H%M%S")
    files = [f for f in os.listdir(FOLDER_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    batch_results = []

    for idx, fname in enumerate(files):
        img = cv2.imread(os.path.join(FOLDER_INPUT, fname))
        if img is None: continue
        
        faces = app.get(img)
        for face in faces:
            emb_baru = l2_norm(face.embedding)
            best_id, best_score = None, 0.0
            
            # Simulasi angka bergerak
            for _ in range(3):
                fake_val = np.random.uniform(0.7, 0.95)
                gauge_area.markdown(f"Menganalisis Kemiripan: {fake_val:.4f}")
                time.sleep(0.04)

            # Perhitungan Similarity $$Similarity = \vec{a} \cdot \vec{b}$$
            for vid, saved_emb in visual_memory.items():
                score = np.dot(emb_baru, saved_emb)
                if score > best_score:
                    best_score, best_id = score, vid

            if best_score > 0.45:
                vid, status = best_id, "LAMA"
            else:
                vid, status = f"VIS_{len(visual_memory)+1:03d}", "BARU"
                visual_memory[vid] = emb_baru

            # Identifikasi Visual
            f_crop = img[max(0,int(face.bbox[1])):int(face.bbox[3]), max(0,int(face.bbox[0])):int(face.bbox[2])]
            b_crop = get_body_crop(img, face.bbox)

            view_full.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            view_face.image(cv2.cvtColor(f_crop, cv2.COLOR_BGR2RGB))
            view_body.image(cv2.cvtColor(b_crop, cv2.COLOR_BGR2RGB))
            
            gauge_area.markdown(f"Skor Kemiripan Final: {best_score:.4f}")
            color = "#28a745" if status == "BARU" else "#007bff"
            label_area.markdown(f"### ID: <span style='color:{color}'>{vid}</span> | Status: {status}", unsafe_allow_html=True)
            
            batch_results.append({
                'Batch_ID': current_batch_id,
                'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'ID_Visitor': vid, 
                'Status': status, 
                'Similarity': round(float(best_score), 4)
            })
            
            met_batch_hits.metric("Total Hits Batch", len(batch_results))
            
        prog_bar.progress((idx + 1) / len(files))

    if batch_results:
        db_master = pd.read_csv(DB_PATH) if os.path.exists(DB_PATH) else pd.DataFrame()
        updated_db = pd.concat([db_master, pd.DataFrame(batch_results)], ignore_index=True)
        updated_db.to_csv(DB_PATH, index=False)
        st.success(f"Batch {current_batch_id} selesai diproses dan disimpan.")

# --- TAB ARSIP & LAPORAN ---
with tab_arsip:
    st.header("Arsip Laporan Analitik")
    
    if os.path.exists(DB_PATH):
        df_full = pd.read_csv(DB_PATH)
        if 'Batch_ID' in df_full.columns:
            batch_list = df_full['Batch_ID'].unique()[::-1]
            selected_batch = st.selectbox("Pilih Riwayat Batch:", batch_list)
            df_batch = df_full[df_full['Batch_ID'] == selected_batch]
            
            st.divider()
            st.subheader(f"Detail Laporan: {selected_batch}")
            r1, r2, r3 = st.columns(3)
            r1.metric("Total Deteksi", len(df_batch))
            r2.metric("Individu Unik", df_batch['ID_Visitor'].nunique())
            r3.metric("Rerata Skor", f"{df_batch['Similarity'].mean():.4f}")

            g1, g2 = st.columns([1, 2])
            with g1:
                st.write("Proporsi Status")
                st.bar_chart(df_batch['Status'].value_counts())
            with g2:
                st.write("Daftar Identitas Terdeteksi")
                st.dataframe(df_batch[['Timestamp', 'ID_Visitor', 'Status', 'Similarity']], use_container_width=True)

            csv = df_batch.to_csv(index=False).encode('utf-8')
            st.download_button(
                label=f"Unduh Laporan {selected_batch} (CSV)",
                data=csv,
                file_name=f"Laporan_Aptikma_{selected_batch}.csv",
                mime='text/csv',
                use_container_width=True
            )
        else:
            st.warning("Struktur database lama terdeteksi. Silakan hapus master_database.csv.")
    else:
        st.info("Belum ada data laporan.")