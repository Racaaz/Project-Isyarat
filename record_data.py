import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import csv
import os
import urllib.request

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"
CSV_PATH = "bisindo_data_xyz.csv"   # nama baru, biar nggak ketimpa data lama

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

if not os.path.exists(MODEL_PATH):
    print("Model belum ada, download dulu...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Selesai.")

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

def normalize_single_hand(hand_landmarks):
    wrist = hand_landmarks[0]
    coords = []
    for point in hand_landmarks:
        coords.append(point.x - wrist.x)
        coords.append(point.y - wrist.y)
        coords.append(point.z - wrist.z)
    max_val = max(abs(v) for v in coords)
    coords = [v / max_val for v in coords]
    return coords

def get_two_hand_features(result):
    features = {'Left': [0.0] * 63, 'Right': [0.0] * 63}
    for i, hand in enumerate(result.hand_landmarks):
        handedness = result.handedness[i][0].category_name
        features[handedness] = normalize_single_hand(hand)
    return features['Left'] + features['Right']

if not os.path.exists(CSV_PATH):
    with open(CSV_PATH, 'w', newline='') as f:
        writer = csv.writer(f)
        header = [f'{hand}_{axis}{i}' for hand in ('L', 'R') for i in range(21) for axis in ('x', 'y', 'z')]
        header.append('label')
        writer.writerow(header)

cap = cv2.VideoCapture(0)
current_label = None
sample_count = 0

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
            titik_pixel = [(int(p.x * w), int(p.y * h)) for p in hand]

            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(frame, titik_pixel[start_idx], titik_pixel[end_idx], (0, 255, 0), 2)

            for x, y in titik_pixel:
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

    text = f'Label aktif: {current_label} | Sample: {sample_count} | ` = keluar'
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow('Kumpulkan Data BISINDO (X, Y, Z)', frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('`'):
        break
    elif ord('a') <= key <= ord('z'):
        current_label = chr(key)
        sample_count = 0
        print(f'Label diganti ke: {current_label}')
    elif key == ord(' ') and current_label and result.hand_landmarks:
        row = get_two_hand_features(result)
        row.append(current_label)
        with open(CSV_PATH, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)
        sample_count += 1

cap.release()
cv2.destroyAllWindows()