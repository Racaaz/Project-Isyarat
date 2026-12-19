import json
import numpy as np
from tensorflow.keras.models import load_model  # type: ignore
from tensorflow.keras.layers import LSTM, Dense  # type: ignore

MODEL = 'gesture_model_aug.keras'
DATASET = 'gesture_dataset_aug.npz'
OUTPUT = 'web/model_kata.json'

model = load_model(MODEL)
d = np.load(DATASET, allow_pickle=True)
classes = [str(c) for c in d['classes']]
maxlen = int(d['maxlen'])

lstm = None
dense = []
for layer in model.layers:
    if isinstance(layer, LSTM):
        Wx, Wh, b = layer.get_weights()   # urutan gerbang Keras: i, f, c, o
        lstm = {'Wx': Wx, 'Wh': Wh, 'b': b, 'units': int(Wh.shape[0])}
    elif isinstance(layer, Dense):
        W, bb = layer.get_weights()
        dense.append({'W': W, 'b': bb, 'act': layer.get_config()['activation']})


def sig(x):
    return 1 / (1 + np.exp(-x))


def maju(x):
    u = lstm['units']
    h = np.zeros(u); c = np.zeros(u)
    for t in range(x.shape[0]):
        if not np.any(x[t]):          # langkah kosong = di-mask Keras, dilewati
            continue
        z = x[t] @ lstm['Wx'] + h @ lstm['Wh'] + lstm['b']
        i, f, g, o = z[:u], z[u:2*u], z[2*u:3*u], z[3*u:]
        c = sig(f) * c + sig(i) * np.tanh(g)
        h = sig(o) * np.tanh(c)
    v = h
    for L in dense:
        v = v @ L['W'] + L['b']
        if L['act'] == 'relu':
            v = np.maximum(v, 0)
        elif L['act'] == 'softmax':
            e = np.exp(v - v.max()); v = e / e.sum()
    return v


X = d['X_test'][:10]
ref = model.predict(X, verbose=0)
mine = np.array([maju(x) for x in X])
print(f'Selisih maksimum Keras vs hitungan manual: {np.abs(ref - mine).max():.2e}')
print('Prediksi sama:', bool((ref.argmax(1) == mine.argmax(1)).all()))


def bulat(a):
    return np.asarray(a).round(6).tolist()


out = {
    'classes': classes,
    'maxlen': maxlen,
    'lstm': {'Wx': bulat(lstm['Wx']), 'Wh': bulat(lstm['Wh']), 'b': bulat(lstm['b']), 'units': lstm['units']},
    'dense': [{'W': bulat(L['W']), 'b': bulat(L['b']), 'act': L['act']} for L in dense],
}
with open(OUTPUT, 'w') as f:
    json.dump(out, f)
print(f'Disimpan ke {OUTPUT}')
