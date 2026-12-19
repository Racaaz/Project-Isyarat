import json
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential  # type: ignore
from tensorflow.keras.layers import Dense, Dropout, Input  # type: ignore
from tensorflow.keras.callbacks import EarlyStopping  # type: ignore

TRAIN = 'bisindo_train_xyz_aug.csv'
TEST = 'bisindo_test_xyz_split.csv'
OUTPUT = 'web/model_huruf.json'

tr = pd.read_csv(TRAIN)
te = pd.read_csv(TEST)
classes = sorted(tr['label'].unique())
idx = {c: i for i, c in enumerate(classes)}

X_tr = tr.drop('label', axis=1).to_numpy('float32')
y_tr = tr['label'].map(idx).to_numpy()
X_te = te.drop('label', axis=1).to_numpy('float32')
y_te = te['label'].map(idx).to_numpy()

model = Sequential([
    Input(shape=(X_tr.shape[1],)),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(len(classes), activation='softmax'),
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(X_tr, y_tr, validation_data=(X_te, y_te), epochs=60, batch_size=64,
          callbacks=[EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)], verbose=2)

akurasi = float(np.mean(np.argmax(model.predict(X_te, verbose=0), axis=1) == y_te))
print(f'Akurasi jaringan saraf pada data uji: {akurasi:.2%}')

layers = []
for layer in model.layers:
    if isinstance(layer, Dense):
        W, b = layer.get_weights()
        act = layer.get_config()['activation']
        layers.append({'W': W.round(6).tolist(), 'b': b.round(6).tolist(), 'act': act})

with open(OUTPUT, 'w') as f:
    json.dump({'classes': classes, 'layers': layers}, f)
print(f'Disimpan ke {OUTPUT}')
