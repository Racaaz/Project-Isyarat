import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

DATA_FILE = 'bisindo_data_xyz.csv'
OUTPUT_MODEL = 'bisindo_model_xyz_aug.pkl'   # TIDAK menimpa bisindo_model_xyz.pkl
JUMLAH_VARIASI = 4        # tiap sampel latih dibuat 4 variasi tambahan
ROTASI_XY_DERAJAT = 15    # putar di bidang gambar
ROTASI_XYZ_DERAJAT = 8    # miring ke depan/belakang dan kiri/kanan
SKALA_ACAK = 0.10         # peregangan +/- 10% per sumbu
NOISE = 0.02              # getaran kecil pada tiap titik

rng = np.random.default_rng(42)


def matriks_rotasi(ax, ay, az):
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def augment_baris(baris):
    out = baris.copy()
    for awal in (0, 63):                     # tangan kiri, lalu kanan
        blok = baris[awal:awal + 63].reshape(21, 3)
        if not blok.any():                   # tangan tidak terlihat: biarkan nol
            continue
        rz = np.radians(rng.uniform(-ROTASI_XY_DERAJAT, ROTASI_XY_DERAJAT))
        rx = np.radians(rng.uniform(-ROTASI_XYZ_DERAJAT, ROTASI_XYZ_DERAJAT))
        ry = np.radians(rng.uniform(-ROTASI_XYZ_DERAJAT, ROTASI_XYZ_DERAJAT))
        skala = rng.uniform(1 - SKALA_ACAK, 1 + SKALA_ACAK, size=3)
        baru = (blok @ matriks_rotasi(rx, ry, rz).T) * skala
        baru = baru + rng.normal(0, NOISE, size=baru.shape)
        baru[0] = 0.0                        # pergelangan tangan tetap titik acuan
        maks = np.abs(baru).max()
        if maks > 0:
            baru = baru / maks               # normalisasi sama seperti di aplikasi
        out[awal:awal + 63] = baru.reshape(-1)
    return out


df = pd.read_csv(DATA_FILE)
X = df.drop('label', axis=1)
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Pembanding: model tanpa augmentasi pada pembagian data yang sama
model_dasar = RandomForestClassifier(n_estimators=200, random_state=42)
model_dasar.fit(X_train, y_train)
akurasi_dasar = accuracy_score(y_test, model_dasar.predict(X_test))

# Augmentasi hanya pada data latih
X_arr = X_train.to_numpy(dtype=float)
baris_baru, label_baru = [], []
for baris, label in zip(X_arr, y_train):
    for _ in range(JUMLAH_VARIASI):
        baris_baru.append(augment_baris(baris))
        label_baru.append(label)

X_aug = pd.concat([X_train, pd.DataFrame(baris_baru, columns=X.columns)], ignore_index=True)
y_aug = pd.concat([y_train, pd.Series(label_baru)], ignore_index=True)
print(f'Data latih: {len(X_train)} -> {len(X_aug)} setelah augmentasi')

model_aug = RandomForestClassifier(n_estimators=200, random_state=42)
model_aug.fit(X_aug, y_aug)
akurasi_aug = accuracy_score(y_test, model_aug.predict(X_test))

print(f'Akurasi tanpa augmentasi : {akurasi_dasar:.2%}')
print(f'Akurasi dengan augmentasi: {akurasi_aug:.2%}')
print(classification_report(y_test, model_aug.predict(X_test)))

joblib.dump(model_aug, OUTPUT_MODEL)
print(f'Model disimpan ke {OUTPUT_MODEL} (model lama tidak diubah).')
