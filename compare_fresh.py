import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, recall_score

df = pd.read_csv('bisindo_test_fresh.csv')
X = df.drop('label', axis=1)
y = df['label']
print(f'Data fresh: {len(df)} baris, {y.nunique()} huruf')

hasil = {}
for nama, path in [('lama', 'bisindo_model_xyz.pkl'), ('augmentasi', 'bisindo_model_xyz_aug.pkl')]:
    model = joblib.load(path)
    pred = model.predict(X)
    akurasi = accuracy_score(y, pred)
    print(f'Akurasi model {nama}: {akurasi:.2%}')
    huruf = sorted(set(y))
    hasil[nama] = pd.Series(recall_score(y, pred, labels=huruf, average=None, zero_division=0), index=huruf)

banding = pd.DataFrame(hasil)
banding['selisih'] = banding['augmentasi'] - banding['lama']
print()
print('Recall per huruf (yang lemah sebelumnya):')
print(banding.loc[[h for h in ['f', 'r', 'o', 'q', 's', 'n'] if h in banding.index]].round(3))
print()
print('Huruf yang paling berubah:')
print(banding.reindex(banding['selisih'].abs().sort_values(ascending=False).index).head(8).round(3))
