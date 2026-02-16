import streamlit as st
import pandas as pd
import os
import time
from PIL import Image

# --- KONFIGURASI UI ---
st.set_page_config(page_title="Aptikma Analytics v2", layout="wide", page_icon="👤")

# CSS kustom untuk mempercantik UI
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    </style>
    """, unsafe_allow_html=True)

st.title("🚀 Real-time Visitor Analytics - Aptikma")
st.info("Sistem akan otomatis mendeteksi laporan baru di folder 'hasil_output'.")

FOLDER_LOGS = 'hasil_output'

# Fungsi untuk memuat semua data secara otomatis
def get_all_reports():
    if not os.path.exists(FOLDER_LOGS):
        return []
    return sorted([f for f in os.listdir(FOLDER_LOGS) if f.startswith('Laporan_Smart_V17_')], reverse=True)

# --- SIDEBAR ---
st.sidebar.image("https://via.placeholder.com/150x50?text=APTIKMA+AI", use_container_width=True) # Ganti dengan logo Aptikma jika ada
st.sidebar.header("📂 Data Management")

reports = get_all_reports()

if not reports:
    st.sidebar.warning("Menunggu data dari Engine AI...")
    st.warning("📊 **Data Kosong**: Silakan jalankan 'lastversion_detect.py' untuk mulai mengisi dashboard.")
    # Tombol refresh manual
    if st.button("🔄 Cek Data Baru"):
        st.rerun()
else:
    selected_file = st.sidebar.selectbox("Pilih Batch Tanggal", reports)
    st.sidebar.success(f"Terdeteksi {len(reports)} Batch Laporan")

    # Tombol Refresh Otomatis
    if st.sidebar.button("🔄 Refresh Dashboard"):
        st.rerun()

    # --- LOAD DATA ---
    df = pd.read_excel(os.path.join(FOLDER_LOGS, selected_file))
    
    # --- BAGIAN 1: METRIK UTAMA ---
    tgl_display = selected_file.split('_')[-1].replace('.xlsx', '')
    st.subheader(f"📅 Ringkasan Kunjungan: {tgl_display}")
    
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Unique Visitors", f"{len(df)} Orang")
    with m2:
        st.metric("Total Traffic", f"{df['Jml Muncul'].sum()} Kali")
    with m3:
        loyal = len(df[df['Jml Muncul'] > 1])
        st.metric("Repeat Visitors", f"{loyal} Orang")
    with m4:
        avg_q = df['Avg Quality'].mean()
        st.metric("Avg Image Quality", f"{avg_q:.1f}")

    st.markdown("---")

    # --- BAGIAN 2: VISUALISASI TREN ---
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("📈 Tren Pertumbuhan Harian")
        trend_list = []
        for r in reversed(reports): # Urutkan dari yang terlama untuk grafik
            temp_df = pd.read_excel(os.path.join(FOLDER_LOGS, r))
            trend_list.append({
                'Tanggal': r.split('_')[-1].replace('.xlsx', ''),
                'Jumlah': len(temp_df)
            })
        df_trend = pd.DataFrame(trend_list)
        st.line_chart(df_trend.set_index('Tanggal'))

    with col_right:
        st.subheader("🍪 Visitor Status")
        status_counts = df['Status'].value_counts()
        st.bar_chart(status_counts)

    # --- BAGIAN 3: DETAIL AUDIT ---
    st.subheader("📑 Data Detail & Audit Visual")
    
    # Filter pencarian
    search_id = st.text_input("🔍 Cari ID Visitor (contoh: VIS_001)")
    if search_id:
        display_df = df[df['ID Visitor'].str.contains(search_id, case=False)]
    else:
        display_df = df

    st.dataframe(display_df[['ID Visitor', 'Jml Muncul', 'Status', 'Max Similarity', 'Avg Quality', 'Daftar File (History)']], use_container_width=True)

    st.caption("Catatan: Gunakan file Excel V17 untuk melihat kolase gambar secara utuh.")