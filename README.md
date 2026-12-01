# Project Isyarat — Pengenalan Bahasa Isyarat BISINDO

Aplikasi desktop Python yang mengenali **Bahasa Isyarat Indonesia (BISINDO)** secara real-time melalui webcam. Dibangun dengan **Tkinter** (GUI), **MediaPipe** (deteksi landmark tangan), **scikit-learn** (model huruf), dan **TensorFlow** (model kata).

Ada **dua mode** yang berjalan dalam satu aplikasi:

| Mode | Cara kerja | Model | Kegunaan |
|------|------------|-------|----------|
| **Eja Huruf (A–O)** | Pengguna memilih kata, lalu menahan pose tiap huruf. Aplikasi lanjut ke huruf berikutnya setelah 12 frame valid (≥60% confidence). | RandomForest (15 kelas a–o, 126 fitur XYZ) | Mengeja kata per-huruf |
| **Kata Isyarat (otomatis)** | Mendeteksi gerakan tangan; aplikasi mulai merekam saat tangan bergerak, berhenti saat diam. Kelasifikasi otomatis ke 5 kata. | LSTM (5 kelas) | Mengenali gerakan kata tanpa input manual |

---

## Prasyarat & Instalasi

```bash
pip install -r requirements.txt
```

Tergantung versi yang Anda pakai, bisa diperlukan:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**File yang dibutuhkan** (semua ada di repository):

| File | Keterangan |
|------|------------|
| `hand_landmarker.task` | Model detector tangan dari MediaPipe (bundled, ~7.8 MB). Otomatis diunduh saat pertama kali jika belum ada. |
| `bisindo_model_xyz.pkl` | Model RF huruf (Output `train_model.py`). |
| `gesture_model.keras` | Model LSTM kata (Output `train_gesture_model.py`). |
| `gesture_dataset.npz` | Dataset yang dilatih menjadi model kata. |

> **Catatan:** `requirements.txt` mencantumkan `opencv-python`, `mediapipe`, `numpy`, `pandas`, `scikit-learn`, `tensorflow`, `joblib`, `Pillow`. Pastikan Python 3.10+ agar kompatibel dengan TensorFlow/MediaPipe.

### Lingkungan (rekomendasi)

Projek ini menggunakan **Python 3.12** (venv). Jika ingin mengeksekusi script Python, aktifkan venv-nya:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# atau cmd
.\.venv\Scripts\activate.bat
```

---

## Menjalankan Aplikasi

```bash
python project_isyarat.py
```

Aplikasi akan muncul dengan dua mode yang bisa dipilih di atas:

- **Mode Eja Huruf** — `Klik "Kata Baru"`, masukkan kata (hanya huruf a–o), lalu tahan pose huruf sesuai urutannya.
- **Mode Kata Isyarat** — `Peragakan gerakan di depan kamera`, aplikasi merekam otomatis saat tangan bergerak dan menghentikan diri sendiri saat diam.

Tombol **Keluar** menutup aplikasi dan melepas webcam.

---

## Struktur Proyek

```text
Project_Isyarat/
├── project_isyarat.py        # Aplikasi utama (GUI + deteksi + inferensi, 2 mode)
├── record_data.py            # Rekaman data huruf A–O ke CSV (XYZ)
├── record_fresh_data.py      # Rekaman data fresh/test (set tes)
├── record_gesture_data.py    # Rekaman gerakan kata ke folder gesture_data/
├── preprocess_gesture.py     # Kompres .npy → gesture_dataset.npz
├── train_model.py            # Latih RF huruf → bisindo_model_xyz.pkl
├── train_gesture_model.py    # Latih LSTM kata → gesture_model.keras
├── evaluate_fresh.py         # Evaluasi model huruf ke data fresh
├── requirements.txt          # Dependensi
├── hand_landmarker.task      # Model detector tangan (bundled)
├── reference_images/         # Gambar referensi pose per huruf A–Z
├── gesture_data/             # Folder gerakan, masing-masing berisi .npy per sampel
├── bisindo_data_xyz.csv      # Data huruf A–O (XYZ, 15 kelas)
├── bisindo_test_fresh.csv    # Data fresh (set tes) — saat ini dihapus dari repo
├── bisindo_model_xyz.pkl     # Model huruf (RF)
├── gesture_model.keras       # Model kata (LSTM)
└── gesture_dataset.npz       # Dataset kata (npz)
```

---

## Pipeline Data

### 1) Model Huruf (Eja A–O)

```
record_data.py  →  bisindo_data_xyz.csv (15 kelas, 126 fitur XYZ)
       ↓
train_model.py  →  RandomForest (200 pohon) → bisindo_model_xyz.pkl
       ↓
record_fresh_data.py  →  bisindo_test_fresh.csv (set tes)
       ↓
evaluate_fresh.py  →  akurasi + classification report
```

- Setiap baris data = **126 fitur** (`L_x0..L_z20`, `R_x0..R_z20`) + kolom `label`.
- Model hanya mencakup **a–o**. Untuk tambah huruf p–z: rekam data dengan `record_data.py`, lalu latih ulang.

### 2) Model Kata Isyarat

```
record_gesture_data.py  →  gesture_data/<kata>/<nomer>.npy
       ↓
preprocess_gesture.py   →  gesture_dataset.npz
       ↓
train_gesture_model.py  →  gesture_model.keras (LSTM)
```

- Setiap `.npy` = **1 sequence gerakan** (sekumpulan frame fitur `XY` per tangan).
- Dataset: **5 kelas × 25 sampel = 125** → `X_train (100, 61, 84)`, `X_test (25, 61, 84)`.
- Setiap sequence di-*padding* ke panjang maksimum **61 frame**, fitur **84** per frame (42 kiri + 42 kanan).

---

## Model Huruf (RandomForest)

- **Algoritma:** `RandomForestClassifier(n_estimators=200)`
- **Fitur:** XYZ (126 dimensi), dinormalisasi terhadap tulang pergelangan (`y→0`, skala min-max).
- **Kelas:** a–o (15 huruf)
- **Output:** `bisindo_model_xyz.pkl`

### Parameter deteksi huruf

| Konstanta | Nilai | Arti |
|-----------|-------|------|
| `AMBANG_BATAS` | 15 | Jumlah frame history valid yang dijadikan window |
| `MINIMAL_VALID` | 12 | Minimal frame valid agar lanjut ke huruf berikutnya |
| `CONFIDENCE_MIN` | 0.60 | Minimum confidence model |

---

## Model Kata (LSTM)

- **Arsitektur:**
  ```
  Masking(mask_value=0.0)
  → LSTM(64, return_sequences=False)
  → Dropout(0.4)
  → Dense(32, relu)
  → Dropout(0.3)
  → Dense(5, softmax)
  ```
- **Optimizer:** Adam · **Loss:** categorical_crossentropy
- **EarlyStopping** (`patience=15`, restore best weights)
- **Kelas:** `i_love_you, maaf, sama_sama, terima_kasih, tolong`
- **Output:** `gesture_model.keras`

### Parameter deteksi gerakan (manual)

| Konstanta | Nilai | Arti |
|-----------|-------|------|
| `AMBANG_GERAK` | 0.05 | Rata-rata perbedaan landmark — mulai merekam saat > ambang ini |
| `GRACE_PERIOD` | 25 | Frame "diam" berturut-turut → otomatis stop |
| `AMBANG_DIAM` | 0.03 | Di bawah ini dianggap diam |
| `MIN_PANJANG_SEQUENCE` | 10 | Minimal frame agar sequence valid |
| `MAKS_PANJANG_SEQUENCE` | 150 | Batas maksimal frame (stop paksa jika sampai) |

> **Catatan:** Nilai-nilai ini masih *hardcode* dan belum di-tune dari data. Cocok untuk prototyping, perlu kalibrasi untuk aplikasi nyata.

---

## Catatan Penting / Known Issues

1. **`bisindo_test_fresh.csv` dihapus dari repo.**  
   `evaluate_fresh.py` membacanya, sehingga saat ini evaluasi model huruf akan error (`FileNotFoundError`). Periksa ulang (regenerasi test set) sebelum menjalankan `evaluate_fresh.py`.

2. **Kelas di `record_gesture_data.py` vs kelas dataset/model tidak sama.**  
   `DAFTAR_KATA` berisi **7** kata (`salam kenal`, `tolong`, `terima kasih`, `sama sama`, `maaf`, `apa kabar`, `i love you`), tetapi dataset/model hanya punya **5** kelas (`i_love_you, maaf, sama_sama, terima_kasih, tolong`). Pola `salam kenal` & `apa kabar` belum direkam. Jangan lupa selaraskan `DAFTAR_KATA` dengan dataset (hapus atau tambah data).

3. **Referensi gambar A–Z padahal model huruf cuma A–O (15 kelas).**  
   `reference_images/` berisi 26 file, tetapi `bisindo_model_xyz.pkl` hanya mengenali a–o. Gambar p–Z tidak dipakai. Bisa dibiarkan sebagai cadangan, atau hapus untuk hemat ruang.

4. **Data latih terbatas.**  
   Huruf: 3.000 sampel / 15 kelas (yang bagus). Kata: 125 sampel / 5 kelas (terlalu kecil untuk LSTM). Rekomendasi: tambah data kata minimal 3×–5×, dengan pencahayaan & posisi tangan yang bervariasi.

5. **Script `record_*.py` duplikasi kode deteksi.**  
   Setiap script punya salinan sendiri dari inisialisasi MediaPipe + normalisasi + header CSV. Hal ini menyebabkan risiko ketidak-konsistenan fitur (XY vs XYZ). Sarankan ekstrak ke shared module `hand_pipeline.py` yang di-import semua.

6. **Semua script mengasumsikan berjalan dari root repo.**  
   Path relatif (`"hand_landmarker.task"`, `"./gesture_data/"`, dll.) bermasalah kalau dijalankan dari folder lain. Pertimbangkan `Path(__file__).parent` atau absolute config.

---

## Perbaikan & Roadmap yang Disarankan

| Prioritas | Usulan | Alasan |
|-----------|--------|--------|
| **Tinggi** | Restore/regenerasi `bisindo_test_fresh.csv` | `evaluate_fresh.py` saat ini tidak jalan |
| **Tinggi** | Selaraskan `DAFTAR_KATA` (7) ↔ dataset (5) | Hindari kelas yang tidak ada / sampel unmapped |
| **Tinggi** | Tambah data kata (≥ 3×–5× total) | Akurasi LSTM saat ini sangat rentan overfit pada 125 sampel |
| **Sedang** | Calibrasi threshold gerakan dari data nyata | `AMBANG_GERAK/DIAM` masih hardcode; rentan pada webcam/user |
| **Sedang** | Split pengembangan file: pisahkan UI, model, pipeline | `project_isyarat.py` (>400 baris) semua campur di satu file |
| **Sedang** | Refactor normalisasi → shared module | Hindari duplikasi dan mismatch XY/XYZ |
| **Rendah** | Tambah `.gitignore` untuk venv, `__pycache__`, dan biner besar | Hindari commit `.venv`, cache, dan model besar |
| **Rendah** | `requirements.txt` pin version | Hindari break antar-update library |

> **Secara umum**, aplikasi ini sudah punya struktur dasar yang bisa dijalankan. Fokus utamanya: **kualitas data kata**, **konsistensi skrip rekaman**, dan **modulasi kode**.

---

## Kontribusi

1. Fork & clone repo.
2. Buat branch fitur: `git checkout -b feature/nama-fitur`.
3. Jalankan test lokal: `python project_isyarat.py` (UI manual) atau `evaluate_fresh.py` untuk dicek.
4. Commit & push ke branch, buat Pull Request.

---

## Lisensi

(Masukan lisensi yang berlaku, contoh: MIT / Tidak ada lisensi eksplisit saat ini.)
