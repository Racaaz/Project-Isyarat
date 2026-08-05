import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import joblib
import numpy as np
import pandas as pd
import urllib.request
import os
from collections import deque

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"
CLASSIFIER_PATH = "bisindo_model.pkl"
REFERENCE_DIR = "reference_images"

AMBANG_BATAS = 15       # panjang riwayat frame yang dipantau
MINIMAL_VALID = 12      # minimal berapa dari AMBANG_BATAS yang harus valid
CONFIDENCE_MIN = 0.60

if not os.path.exists(MODEL_PATH):
    print("Model belum ada, download dulu...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Selesai.")

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

classifier = joblib.load(CLASSIFIER_PATH)

KOLOM_FITUR = [f'{hand}_{axis}{i}' for hand in ('L', 'R') for i in range(21) for axis in ('x', 'y')]

def normalize_single_hand(hand_landmarks):
    wrist = hand_landmarks[0]
    coords = []
    for point in hand_landmarks:
        coords.append(point.x - wrist.x)
        coords.append(point.y - wrist.y)
    max_val = max(abs(v) for v in coords)
    coords = [v / max_val for v in coords]
    return coords

def get_two_hand_features(result):
    features = {'Left': [0.0] * 42, 'Right': [0.0] * 42}
    for i, hand in enumerate(result.hand_landmarks):
        handedness = result.handedness[i][0].category_name
        features[handedness] = normalize_single_hand(hand)
    return features['Left'] + features['Right']

def predict_with_confidence(features):
    fitur_df = pd.DataFrame([features], columns=KOLOM_FITUR)
    proba = classifier.predict_proba(fitur_df)[0]
    idx_terbaik = np.argmax(proba)
    huruf_tebakan = classifier.classes_[idx_terbaik]
    confidence = proba[idx_terbaik]
    return huruf_tebakan, confidence

kata_input = input("Masukkan kata yang mau dieja: ").strip().lower()
kata_target = [c for c in kata_input if c.isalpha()]

if not kata_target:
    print("Input tidak valid, harus ada huruf.")
    exit()

print(f"Kata yang harus dieja: {''.join(kata_target).upper()}")

index_huruf = 0
riwayat_valid = deque(maxlen=AMBANG_BATAS)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(mp_image)

    h, w, _ = frame.shape
    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            for point in hand:
                x, y = int(point.x * w), int(point.y * h)
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

    huruf_target = kata_target[index_huruf]

    if result.hand_landmarks:
        fitur = get_two_hand_features(result)
        huruf_tebakan, confidence = predict_with_confidence(fitur)

        valid_frame = (huruf_tebakan == huruf_target and confidence >= CONFIDENCE_MIN)
        riwayat_valid.append(valid_frame)
    else:
        riwayat_valid.append(False)

    jumlah_valid = sum(riwayat_valid)

    if jumlah_valid >= MINIMAL_VALID and len(riwayat_valid) == AMBANG_BATAS:
        index_huruf += 1
        riwayat_valid.clear()
        if index_huruf >= len(kata_target):
            print("Selesai! Semua huruf berhasil dieja.")
            break
        huruf_target = kata_target[index_huruf]

    ref_image = cv2.imread(f"{REFERENCE_DIR}/{huruf_target.upper()}.png")
    if ref_image is not None:
        cv2.imshow('Referensi', ref_image)

    progress = f"Kata: {''.join(kata_target).upper()} | Huruf ke-{index_huruf+1}/{len(kata_target)}: {huruf_target.upper()}"
    status = f"Progress: {jumlah_valid}/{MINIMAL_VALID} (dari {len(riwayat_valid)} frame terakhir)"
    cv2.putText(frame, progress, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow('Kamera', frame)

    if cv2.waitKey(1) & 0xFF == ord('`'):
        break

cap.release()
cv2.destroyAllWindows()