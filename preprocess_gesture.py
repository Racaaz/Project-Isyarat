import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical #type: ignore
from tensorflow.keras.preprocessing.sequence import pad_sequences #type: ignore

GESTURE_DIR = "gesture_data"
OUTPUT_FILE = "gesture_dataset.npz"

sequences = []
labels = []

for kata_folder in sorted(os.listdir(GESTURE_DIR)):
    folder_path = os.path.join(GESTURE_DIR, kata_folder)
    if not os.path.isdir(folder_path):
        continue
    for file in sorted(os.listdir(folder_path)):
        if file.endswith('.npy'):
            data = np.load(os.path.join(folder_path, file))
            sequences.append(data)
            labels.append(kata_folder)

print(f"Total sample: {len(sequences)}")
print(f"Jumlah kelas: {len(set(labels))} -> {sorted(set(labels))}")

panjang_max = max(seq.shape[0] for seq in sequences)
print(f"Panjang sequence terpanjang: {panjang_max} frame")

X = pad_sequences(sequences, maxlen=panjang_max, dtype='float32', padding='post', truncating='post')
print(f"Shape X setelah padding: {X.shape}")

encoder = LabelEncoder()
y_int = encoder.fit_transform(labels)
y = to_categorical(y_int)

print(f"Shape y: {y.shape}")
print(f"Label mapping: {dict(zip(encoder.classes_, range(len(encoder.classes_))))}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y_int
)

np.savez(OUTPUT_FILE,
         X_train=X_train, X_test=X_test,
         y_train=y_train, y_test=y_test,
         classes=encoder.classes_,
         maxlen=panjang_max)

print(f"\nSelesai, disimpan ke {OUTPUT_FILE}")
print(f"Train: {X_train.shape[0]} sample, Test: {X_test.shape[0]} sample")