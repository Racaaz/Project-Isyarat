import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

VARIASI_HURUF = 4     # tiap sampel huruf jadi 1 asli + 4 variasi
VARIASI_KATA = 9      # tiap sampel kata jadi 1 asli + 9 variasi
ROTASI_DERAJAT = 12
SKALA_ACAK = 0.10
NOISE = 0.015
KECEPATAN = (0.8, 1.2)  # perubahan kecepatan gerakan (kata)

rng = np.random.default_rng(42)


def rot_xy(sudut):
    c, s = np.cos(sudut), np.sin(sudut)
    return np.array([[c, -s], [s, c]])


def rot_xyz(ax, ay, az):
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def norm(blok):
    blok = blok.copy()
    blok[0] = 0.0
    m = np.abs(blok).max()
    return blok / m if m > 0 else blok


# ================= HURUF =================
df = pd.read_csv('bisindo_data_xyz.csv')
X = df.drop('label', axis=1)
y = df['label']
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

baris, label = [], []
for row, lab in zip(X_tr.to_numpy(float), y_tr):
    baris.append(row); label.append(lab)
    for _ in range(VARIASI_HURUF):
        out = row.copy()
        for awal in (0, 63):
            blok = row[awal:awal + 63].reshape(21, 3)
            if not blok.any():
                continue
            R = rot_xyz(np.radians(rng.uniform(-8, 8)), np.radians(rng.uniform(-8, 8)),
                        np.radians(rng.uniform(-ROTASI_DERAJAT, ROTASI_DERAJAT)))
            baru = (blok @ R.T) * rng.uniform(1 - SKALA_ACAK, 1 + SKALA_ACAK, 3)
            baru += rng.normal(0, NOISE, baru.shape)
            out[awal:awal + 63] = norm(baru).reshape(-1)
        baris.append(out); label.append(lab)

aug = pd.DataFrame(baris, columns=X.columns)
aug['label'] = label
aug.to_csv('bisindo_train_xyz_aug.csv', index=False)
test = X_te.copy(); test['label'] = y_te.values
test.to_csv('bisindo_test_xyz_split.csv', index=False)
print(f'HURUF: latih {len(X_tr)} -> {len(aug)} baris, uji {len(test)} baris (tidak diubah)')

# ================= KATA =================
d = np.load('gesture_dataset.npz', allow_pickle=True)
Xtr, ytr, maxlen = d['X_train'], d['y_train'], int(d['maxlen'])

X_baru, y_baru = [], []
for seq, lab in zip(Xtr, ytr):
    ada = np.where(np.abs(seq).sum(axis=1) > 0)[0]
    L = int(ada.max()) + 1 if len(ada) else 0
    X_baru.append(seq); y_baru.append(lab)
    if L < 2:
        continue
    asli = seq[:L]
    for _ in range(VARIASI_KATA):
        # ubah kecepatan: resample sumbu waktu
        L2 = max(2, min(maxlen, int(round(L / rng.uniform(*KECEPATAN)))))
        t_baru = np.linspace(0, L - 1, L2)
        warp = np.stack([np.interp(t_baru, np.arange(L), asli[:, k]) for k in range(asli.shape[1])], axis=1)
        sudut = rot_xy(np.radians(rng.uniform(-ROTASI_DERAJAT, ROTASI_DERAJAT)))
        skala = rng.uniform(1 - SKALA_ACAK, 1 + SKALA_ACAK, 2)
        out = np.zeros((maxlen, asli.shape[1]), dtype='float32')
        for i in range(L2):
            for awal in (0, 42):
                blok = warp[i, awal:awal + 42].reshape(21, 2)
                if not blok.any():
                    continue
                baru = (blok @ sudut.T) * skala + rng.normal(0, NOISE, blok.shape)
                out[i, awal:awal + 42] = norm(baru).reshape(-1)
        X_baru.append(out); y_baru.append(lab)

X_baru = np.array(X_baru, dtype='float32'); y_baru = np.array(y_baru)
np.savez('gesture_dataset_aug.npz', X_train=X_baru, X_test=d['X_test'], y_train=y_baru,
         y_test=d['y_test'], classes=d['classes'], maxlen=maxlen)
print(f'KATA: latih {len(Xtr)} -> {len(X_baru)} sampel, uji {len(d["X_test"])} sampel (tidak diubah)')
