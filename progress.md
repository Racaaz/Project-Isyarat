# progress.md â€” Status Project_Isyarat

Terakhir diperbarui: 6 Desember 2026. Baca bersama `claude.md`.

## Kondisi kode saat ini
- Git: branch `main`. Semua perubahan di bawah ada di `project_isyarat.py` dan **belum di-commit**. `git restore -- project_isyarat.py` membatalkan semuanya sekaligus.
- Sintaks lolos `py_compile`. Pengguna sudah mencoba dan melaporkan hasilnya bagus (frame lebih lancar, respons mode kata lebih baik). FPS dan akurasi belum diukur secara angka.

### Perubahan aktif (belum di-commit)
1. **Kamera di thread sendiri** (`KameraThread`): hanya frame terbaru yang disimpan, buffer kamera diset 1, tiap frame diproses sekali. Resize tampilan memakai `cv2.resize`.
2. **MediaPipe mode VIDEO** (`detect_for_video`, timestamp selalu naik lewat fungsi `deteksi()`), ambang deteksi/kehadiran/tracking 0,3. Berlaku untuk mode huruf **dan** mode kata.
3. **Pre-roll** mode kata: 12 frame fitur terakhir (`PREROLL_FRAMES`) dimasukkan ke awal sequence saat gerakan terpicu, supaya awal gerakan tidak hilang.
4. **Toleransi tangan hilang** mode kata: rekaman berhenti hanya jika tangan hilang > 8 frame berturut-turut (`TOLERANSI_HILANG`). Selama hilang frame terakhir diulang, lalu frame ulangan dibuang saat berhenti.
5. **Skor gerakan tampil di layar** (mode kata, pojok kiri bawah), hijau saat melewati `AMBANG_GERAK`.

## Sudah dikerjakan
- [x] Analisis kode `project_isyarat.py` dan skrip rekam/latih mode huruf dan mode kata.
- [x] Verifikasi data dan model huruf: 26 kelas (a-z), 126 fitur, 5.216 sampel seimbang.
- [x] Ukur model huruf dengan cross-validation: RandomForest 94,8%, ExtraTrees 95,6% (di data latih, bukan akurasi dunia nyata).
- [x] Perbaikan kamera dan mode kata (lihat perubahan aktif di atas).
- [x] Dibuat `claude.md` dan `progress.md`.

## Pernah dicoba lalu dibatalkan
Atas permintaan pengguna (program dirasa makin berat), dikembalikan dengan `git restore`, jadi **tidak ada** di kode sekarang:
- Guard `max_val == 0` di fungsi normalisasi (`project_isyarat.py`, `record_data.py`, `record_fresh_data.py`).
- Validasi huruf di `pilih_kata_baru` terhadap `classifier.classes_`.
Keduanya sangat ringan dan bukan penyebab lambat; bisa diterapkan lagi kalau pengguna mau.

## Fakta data mode kata (terverifikasi)
- Dataset: **7 kelas**, 175 sampel (train 140, test 35), `maxlen` 83, 84 fitur per frame (XY dua tangan). Kelas: cantik, ganteng, i_love_you, maaf, sama_sama, terima_kasih, tolong. (README yang menyebut 5 kelas dan 61 frame sudah usang.)
- Panjang sequence (frame), min/median/max: cantik 25/58/83, ganteng 10/29/53, i_love_you 25/25/42, maaf 25/43/61, sama_sama 25/25/50, terima_kasih 20/48/60, tolong 25/25/53.
- Skrip rekam (`record_gesture_data.py`) mulai merekam saat SPASI ditekan dan ikut menyimpan 25 frame diam di akhir; aplikasi melakukan hal yang sama di akhir sequence.
- `DAFTAR_KATA` di skrip rekam berisi 9 kata (termasuk salam kenal dan apa kabar yang belum punya data).

## Risiko yang masih terbuka
- **Mode VIDEO juga memengaruhi mode huruf**: landmark sedikit lebih halus daripada saat data huruf direkam (mode gambar). Perlu dicek apakah akurasi huruf turun.
- **Pre-roll vs batas 83 frame**: pre-roll menambah sampai 12 frame yang tidak ada di data latih, dan sequence > 83 frame dipotong di akhir. Kata panjang (cantik) bisa terdampak; kalau aneh, kecilkan `PREROLL_FRAMES`.
- **Tiga kata dengan median tepat 25 frame** (tolong, i_love_you, sama_sama): artinya seluruh rekaman dinilai diam sejak awal. Kalau geraknya memang statis, wajar; kalau tidak, datanya hanya pose diam. Dugaan (belum terbukti): model membedakan kata dari durasi, bukan dari gerakan.
- `AMBANG_GERAK` (0,05) dan `AMBANG_DIAM` (0,03) masih hardcode; skor sekarang tampil di layar untuk disetel dari data nyata.
- Skor gerakan hanya memakai tangan pertama dan koordinat mentah (bergantung jarak ke kamera).

## Temuan mode huruf
- Huruf terlemah (CV data latih): F 80%, R 81%, O 83%, Q 89%, S 91%, N 93%.
- Pasangan tertukar: R-U (28), F-J (21), O-Q (17), F-G (15), S-R (14), Q-O (13), N-M (10).

## Langkah berikutnya
1. Cek mode huruf setelah perubahan mode VIDEO (huruf yang sering salah, terutama F, R, O).
2. Setel `AMBANG_GERAK`/`AMBANG_DIAM` dari angka `gerak:` di layar saat diam dan bergerak.
3. Tambah data huruf lemah lewat `record_data.py` (F, R, O, Q, S, N; sekitar +100 per huruf, variasi jarak/sudut/cahaya, rekam pasangan seperti R lalu U bergantian), lalu latih ulang `train_model.py`.
4. Mode kata: pertimbangkan menambah data (175 sampel masih kecil untuk LSTM) dan memeriksa tiga kata berdurasi 25 frame.
5. Jika sudah puas, commit perubahan `project_isyarat.py` (hanya atas persetujuan pengguna).

## Pembersihan yang tertunda (butuh izin pengguna)
- README usang (a-o/15 kelas/3.000 sampel, 5 kelas kata).
- Hapus file lama XY: `bisindo_data.csv`, `bisindo_model.pkl`.
- Tambah `.gitignore` (venv, `__pycache__`).
