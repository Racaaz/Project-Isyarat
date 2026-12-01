import numpy as np
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Masking, LSTM, Dense, Dropout # type: ignore
from tensorflow.keras.callbacks import EarlyStopping # type: ignore
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

DATASET_FILE = "gesture_dataset.npz"
MODEL_OUTPUT = "gesture_model.keras"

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
model.summary()

early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    batch_size=8,
    callbacks=[early_stop],
    verbose=1
)

y_pred_proba = model.predict(X_test)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = np.argmax(y_test, axis=1)

print("\n=== Hasil Evaluasi ===")
print(classification_report(y_true, y_pred, target_names=classes))

cm = confusion_matrix(y_true, y_pred)
cm_df = pd.DataFrame(cm, index=classes, columns=classes)
print(cm_df)

model.save(MODEL_OUTPUT)
print(f"\nModel disimpan ke {MODEL_OUTPUT}")