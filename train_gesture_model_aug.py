import numpy as np
from tensorflow.keras.models import Sequential, load_model # type: ignore
from tensorflow.keras.layers import Masking, LSTM, Dense, Dropout # type: ignore
from tensorflow.keras.callbacks import EarlyStopping # type: ignore
from sklearn.metrics import classification_report

DATASET_FILE = "gesture_dataset_aug.npz"      # data hasil augmentasi
MODEL_OUTPUT = "gesture_model_aug.keras"      # TIDAK menimpa gesture_model.keras
MODEL_LAMA = "gesture_model.keras"

data = np.load(DATASET_FILE, allow_pickle=True)
X_train, X_test = data['X_train'], data['X_test']
y_train, y_test = data['y_train'], data['y_test']
classes = data['classes']
maxlen = int(data['maxlen'])

jumlah_kelas = len(classes)
jumlah_fitur = X_train.shape[2]

print(f"Kelas: {classes}")
print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")

model = Sequential([
    Masking(mask_value=0.0, input_shape=(maxlen, jumlah_fitur)),
    LSTM(64, return_sequences=False),
    Dropout(0.4),
    Dense(32, activation='relu'),
    Dropout(0.3),
    Dense(jumlah_kelas, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=60,
    batch_size=32,
    callbacks=[early_stop],
    verbose=2
)

y_true = np.argmax(y_test, axis=1)

akurasi_baru = np.mean(np.argmax(model.predict(X_test, verbose=0), axis=1) == y_true)
print(f"\nAkurasi model BARU (augmentasi) pada {len(y_true)} sampel uji: {akurasi_baru:.2%}")

try:
    lama = load_model(MODEL_LAMA)
    akurasi_lama = np.mean(np.argmax(lama.predict(X_test, verbose=0), axis=1) == y_true)
    print(f"Akurasi model LAMA pada sampel uji yang sama: {akurasi_lama:.2%}")
except Exception as e:
    print(f"Model lama tidak bisa dimuat untuk perbandingan: {e}")

print(classification_report(y_true, np.argmax(model.predict(X_test, verbose=0), axis=1), target_names=classes))

model.save(MODEL_OUTPUT)
print(f"Model disimpan ke {MODEL_OUTPUT} (model lama tidak diubah).")
