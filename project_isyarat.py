import tkinter as tk
from tkinter import simpledialog, messagebox
from PIL import Image, ImageTk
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

AMBANG_BATAS = 15
MINIMAL_VALID = 12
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

# ==== STATE APLIKASI ====
kata_target = []
index_huruf = 0
riwayat_valid = deque(maxlen=AMBANG_BATAS)
ref_photo = None  # penting: nyimpen referensi biar nggak kehapus garbage collector

cap = cv2.VideoCapture(0)

# ==== SETUP JENDELA TKINTER ====
root = tk.Tk()
root.title("BISINDO Spelling App")

video_label = tk.Label(root)
video_label.pack()

ref_label = tk.Label(root, borderwidth=2, relief="solid")
ref_label.place(relx=0.98, rely=0.02, anchor="ne")  # pojok kanan atas, nempel di atas video

status_label = tk.Label(root, text="Klik 'Kata Baru' untuk mulai", font=("Arial", 14))
status_label.pack(pady=5)

progress_label = tk.Label(root, text="", font=("Arial", 12), fg="blue")
progress_label.pack(pady=5)

def pilih_kata_baru():
    global kata_target, index_huruf, riwayat_valid
    kata_input = simpledialog.askstring("Kata Baru", "Masukkan kata yang mau dieja:")
    if kata_input is None:
        return
    huruf_valid = [c for c in kata_input.strip().lower() if c.isalpha()]
    if not huruf_valid:
        messagebox.showwarning("Input tidak valid", "Masukkan kata yang mengandung huruf.")
        return
    kata_target = huruf_valid
    index_huruf = 0
    riwayat_valid.clear()
    status_label.config(text=f"Kata: {''.join(kata_target).upper()}")

tombol_frame = tk.Frame(root)
tombol_frame.pack(pady=5)

btn_kata_baru = tk.Button(tombol_frame, text="Kata Baru", command=pilih_kata_baru, font=("Arial", 12))
btn_kata_baru.pack(side="left", padx=5)

btn_keluar = tk.Button(tombol_frame, text="Keluar", command=root.destroy, font=("Arial", 12))
btn_keluar.pack(side="left", padx=5)

def update_frame():
    global index_huruf, ref_photo

    ret, frame = cap.read()
    if not ret:
        root.after(15, update_frame)
        return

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

    if kata_target and index_huruf < len(kata_target):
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
                status_label.config(text="Selesai! Semua huruf berhasil dieja.")
            else:
                huruf_target = kata_target[index_huruf]

        if index_huruf < len(kata_target):
            huruf_target = kata_target[index_huruf]
            status_label.config(
                text=f"Kata: {''.join(kata_target).upper()} | Huruf ke-{index_huruf+1}/{len(kata_target)}: {huruf_target.upper()}"
            )
            progress_label.config(text=f"Progress: {jumlah_valid}/{MINIMAL_VALID}")

            ref_img_cv = cv2.imread(f"{REFERENCE_DIR}/{huruf_target.upper()}.png")
            if ref_img_cv is not None:
                ref_img_cv = cv2.cvtColor(ref_img_cv, cv2.COLOR_BGR2RGB)
                ref_img_pil = Image.fromarray(ref_img_cv).resize((120, 120))
                ref_photo = ImageTk.PhotoImage(ref_img_pil)
                ref_label.config(image=ref_photo)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_pil = Image.fromarray(frame_rgb)
    frame_photo = ImageTk.PhotoImage(frame_pil)
    video_label.imgtk = frame_photo  # simpan referensi biar nggak kehapus
    video_label.config(image=frame_photo)

    root.after(15, update_frame)

def on_close():
    cap.release()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)
update_frame()
root.mainloop()