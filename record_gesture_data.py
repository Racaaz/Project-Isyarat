import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os
import math
import numpy as np

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"
OUTPUT_DIR = "gesture_data"

GRACE_PERIOD = 25          # frame diam berturut-turut sebelum otomatis stop
AMBANG_DIAM = 0.03         # di bawah ini dianggap "diam" (beda konsep dari AMBANG_GERAK sebelumnya)
MIN_PANJANG_SEQUENCE = 10
MAKS_PANJANG_SEQUENCE = 150  # pengaman: kalau kelewat ini, kemungkinan ada yang salah, auto-stop paksa

DAFTAR_KATA = [
    "salam kenal", "tolong", "terima kasih", "sama sama",
    "maaf", "apa kabar", "i love you", "cantik", "ganteng"
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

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

def hitung_skor_gerakan(landmarks_sekarang, landmarks_sebelumnya):
    if landmarks_sebelumnya is None:
        return 999.0   # anggap "gerak" kalau belum ada pembanding, biar nggak langsung dianggap diam
    total_selisih = 0.0
    jumlah_titik = min(len(landmarks_sekarang), len(landmarks_sebelumnya))
    for i in range(jumlah_titik):
        dx = landmarks_sekarang[i].x - landmarks_sebelumnya[i].x
        dy = landmarks_sekarang[i].y - landmarks_sebelumnya[i].y
        total_selisih += math.sqrt(dx**2 + dy**2)
    return total_selisih / jumlah_titik

def slug(kata):
    return kata.lower().replace(" ", "_")

def simpan_sequence(kata, buffer_sequence):
    folder = os.path.join(OUTPUT_DIR, slug(kata))
    os.makedirs(folder, exist_ok=True)
    
    file_ada = [f for f in os.listdir(folder) if f.endswith('.npy')]
    nomor_terpakai = [int(f.replace('.npy', '')) for f in file_ada]
    nomor_baru = max(nomor_terpakai, default=0) + 1
    
    path_file = os.path.join(folder, f"{nomor_baru:03d}.npy")
    np.save(path_file, np.array(buffer_sequence))
    print(f"Tersimpan: {path_file} ({len(buffer_sequence)} frame)")

cap = cv2.VideoCapture(0)

status = "IDLE"
landmarks_sebelumnya = None
counter_diam = 0
buffer_sequence = []
kata_aktif = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(mp_image)

    h, w, _ = frame.shape
    skor_gerakan = 0.0
    landmarks_utama = None

    if result.hand_landmarks:
        landmarks_utama = result.hand_landmarks[0]
        skor_gerakan = hitung_skor_gerakan(landmarks_utama, landmarks_sebelumnya)

        for hand in result.hand_landmarks:
            titik_pixel = [(int(p.x * w), int(p.y * h)) for p in hand]
            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(frame, titik_pixel[start_idx], titik_pixel[end_idx], (0, 255, 0), 2)
            for x, y in titik_pixel:
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

    if status == "RECORDING":
        if result.hand_landmarks:
            fitur = get_two_hand_features(result)
            buffer_sequence.append(fitur)
            counter_diam = counter_diam + 1 if skor_gerakan < AMBANG_DIAM else 0
        else:
            counter_diam = GRACE_PERIOD

        berhenti_paksa = len(buffer_sequence) >= MAKS_PANJANG_SEQUENCE

        if counter_diam >= GRACE_PERIOD or berhenti_paksa:
            status = "IDLE"
            if berhenti_paksa:
                print("PERINGATAN: sequence dihentikan paksa (kepanjangan, kemungkinan ada yang salah)")
            if len(buffer_sequence) >= MIN_PANJANG_SEQUENCE:
                simpan_sequence(kata_aktif, buffer_sequence)
            else:
                print(f"Sequence terlalu pendek ({len(buffer_sequence)} frame), dibuang.")
            buffer_sequence = []

    landmarks_sebelumnya = landmarks_utama

    y_offset = 30
    for idx, kata in enumerate(DAFTAR_KATA):
        warna = (0, 255, 255) if kata == kata_aktif else (200, 200, 200)
        cv2.putText(frame, f"{idx+1}. {kata}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.55, warna, 2)
        y_offset += 25

    warna_status = (0, 255, 0) if status == "RECORDING" else (200, 200, 200)
    cv2.putText(frame, f"Status: {status} | SPASI = mulai rekam", (10, y_offset + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna_status, 2)
    if status == "RECORDING":
        cv2.putText(frame, f"Frame: {len(buffer_sequence)} (auto-stop kalau diam)", (10, y_offset + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow('Rekam Gerakan Kata Isyarat', frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('`'):
        break
    elif ord('1') <= key <= ord('9'):
        idx_pilihan = key - ord('1')
        if idx_pilihan < len(DAFTAR_KATA) and status == "IDLE":
            kata_aktif = DAFTAR_KATA[idx_pilihan]
            print(f"Kata aktif: {kata_aktif}")
    elif key == ord(' ') and status == "IDLE":
        if kata_aktif is None:
            print("Pilih kata dulu (tekan angka 1-7) sebelum mulai rekam.")
        else:
            status = "RECORDING"
            buffer_sequence = []
            counter_diam = 0
            print(">> MULAI REKAM (otomatis stop kalau diam)")

cap.release()
cv2.destroyAllWindows()