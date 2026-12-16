# claude.md â€” Konteks Proyek Project_Isyarat

Baca file ini dan `progress.md` di awal chat baru supaya tidak perlu dijelaskan ulang.

## Deskripsi
Aplikasi desktop Python untuk mengenali Bahasa Isyarat Indonesia (BISINDO) lewat webcam, secara real-time.
Stack: Tkinter (GUI), MediaPipe Tasks (landmark tangan, `hand_landmarker.task`), scikit-learn (model huruf), TensorFlow/Keras (model kata).

Dua mode dalam satu aplikasi (`project_isyarat.py`):
1. **Mode Eja Huruf**: pengguna memasukkan kata, lalu menahan pose tiap huruf. Lanjut ke huruf berikutnya jika >= 12 dari 15 frame terakhir valid dan confidence >= 0.60. Model: RandomForest.
2. **Mode Kata Isyarat**: merekam otomatis saat tangan bergerak, berhenti saat tangan diam, lalu mengklasifikasikan urutan gerakan. Model: LSTM.

## Fakta terverifikasi (dicek langsung pada file/data)
- Model huruf `bisindo_model_xyz.pkl`: **26 kelas (a-z)**, **126 fitur** (2 tangan x 21 landmark x XYZ).
- Data huruf `bisindo_data_xyz.csv`: **5.216 baris**, seimbang (200-209 per huruf).
- Data huruf awalnya XY (100 sampel/huruf), lalu diganti XYZ (200 sampel/huruf). Mode huruf sekarang konsisten XYZ di `record_data.py` dan `project_isyarat.py`.
- Fitur: koordinat relatif terhadap pergelangan (landmark 0), dibagi nilai absolut maksimum; frame di-flip horizontal sebelum deteksi; slot Left/Right mengikuti label handedness MediaPipe.
- Cross-validation pada data latih (3 lipatan, tanpa acak): RandomForest 94,8%, ExtraTrees 95,6%. Ini bukan akurasi dunia nyata.
- Huruf terlemah: F (80%, tertukar dengan J dan G), R (81%, dengan U), O (83%, dengan Q), Q (89%), S (91%, dengan R), N (93%, dengan M).
- Folder `gesture_data/` berisi 7 kata x 25 sampel: cantik, ganteng, i_love_you, maaf, sama_sama, terima_kasih, tolong.
- Python yang dipakai: Python sistem 3.12.0 (`python`), `pandas` 3.0.5, `scikit-learn` 1.9.0. Folder `.venv` tidak ditemukan di workspace.

## Belum terverifikasi / mungkin usang
- **README.md usang** di beberapa bagian: menyebut huruf a-o/15 kelas/3.000 sampel (kenyataannya a-z/5.216), dan menyebut model kata 5 kelas (folder data punya 7 kata). Jangan jadikan README sebagai sumber fakta tanpa mengecek.
- Jumlah kelas sebenarnya di `gesture_dataset.npz` / `gesture_model.keras` belum dicek.
- Dugaan masalah mode kata (belum dibuktikan): `maxlen` 61 saat latih vs sequence sampai 150 saat dipakai; 25 frame diam ikut masuk buffer; skor gerakan tidak dinormalisasi dan hanya memakai tangan pertama.
- Penyebab frame drop belum diukur (lihat `progress.md`).

## Struktur file penting
- `project_isyarat.py`: aplikasi utama (GUI + deteksi + inferensi).
- `record_data.py`: rekam data huruf ke `bisindo_data_xyz.csv` (tombol huruf = pilih label, spasi = simpan sampel, backtick = keluar). Mendukung a-z.
- `train_model.py`: latih RandomForest huruf -> `bisindo_model_xyz.pkl`.
- `record_gesture_data.py`, `preprocess_gesture.py`, `train_gesture_model.py`: pipeline model kata.
- `record_fresh_data.py`, `evaluate_fresh.py`, `bisindo_test_fresh.csv`: **tidak dipakai pengguna; abaikan.** (CSV-nya hanya berisi header.)
- File lama XY: `bisindo_data.csv`, `bisindo_model.pkl` (tidak dipakai lagi, belum dihapus).

## Aturan kerja dengan pengguna
- Bahasa: Indonesia.
- **Jangan commit** kecuali diminta. Setelah mengubah file, beri tahu apa yang berubah.
- Perbaiki **satu per satu**, mulai dari mode eja huruf.
- **Jangan minta rekam ulang data yang sudah ada.** Menambah data baru boleh, dengan `record_data.py`.
- Jangan ubah cara menyusun fitur (normalisasi, slot Left/Right) karena memaksa rekam ulang.
- Jangan menyarankan `record_fresh_data.py` atau `evaluate_fresh.py`.
- Perubahan yang membuat aplikasi terasa lebih berat harus bisa dibatalkan dengan mudah.

## Catatan teknis lingkungan (snapgentV3 / VS Code)
- `run_command` punya batas waktu 30 detik; untuk pekerjaan berat, kecilkan beban (misalnya 3 lipatan, 100 pohon).
- Menjalankan proses di latar belakang (`start`) ditolak (akses ditolak).
- Skrip yang butuh webcam/GUI tidak bisa dites dari sini; minta pengguna menjalankannya sendiri.
- Pengecekan sintaks yang aman: `python -m py_compile <file>`.
