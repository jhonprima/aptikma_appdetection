import os
from datetime import datetime
from flask import Flask, request, jsonify

app = Flask(__name__)

# --- KONFIGURASI FOLDER ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_ANTREAN = os.path.join(BASE_DIR, 'queue_pending')

# Buat folder jika belum ada
if not os.path.exists(FOLDER_ANTREAN):
    os.makedirs(FOLDER_ANTREAN)

@app.route('/upload_visitor', methods=['POST'])
def upload_visitor():
    # 1. Cek apakah ada file
    if 'file' not in request.files:
        return jsonify({"status": "error", "pesan": "File tidak ditemukan"}), 400
    
    file = request.files['file']
    filename = request.form.get('filename', 'unknown.jpg')
    
    # 2. Beri Nama Unik (Timestamp) agar tidak tertimpa
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_name = f"{timestamp}_{filename}"
    save_path = os.path.join(FOLDER_ANTREAN, save_name)
    
    # 3. Simpan Cepat
    file.save(save_path)
    print(f"[+] Foto diterima: {save_name}")
    
    return jsonify({
        "status": "QUEUED",
        "pesan": "Foto masuk antrean server.",
        "tiket": save_name
    }), 200

if __name__ == '__main__':
    # Jalankan di Port 5001
    app.run(host='0.0.0.0', port=5001)