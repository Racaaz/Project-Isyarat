import tkinter as tk
from tkinter import ttk, simpledialog, messagebox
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
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # ibu jari
    (0, 5), (5, 6), (6, 7), (7, 8),          # telunjuk
    (5, 9), (9, 10), (10, 11), (11, 12),     # jari tengah
    (9, 13), (13, 14), (14, 15), (15, 16),   # jari manis
    (13, 17), (17, 18), (18, 19), (19, 20),  # kelingking
    (0, 17)                                   # dasar telapak
]

AMBANG_BATAS = 15
MINIMAL_VALID = 12
CONFIDENCE_MIN = 0.60

# ==== PALET WARNA ====
BG_DARK = "#1e1e2e"
BG_CARD = "#2a2a3c"
ACCENT = "#7c9fff"
ACCENT_HOVER = "#6a8cf0"
SUCCESS = "#4ade80"
TEXT_MAIN = "#f0f0f5"
TEXT_MUTED = "#9999ad"
DANGER = "#f87171"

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
ref_photo = None
display_size = None

cap = cv2.VideoCapture(0)

# ==== SETUP JENDELA ====
root = tk.Tk()
root.title("BISINDO Spelling App")
root.configure(bg=BG_DARK)

style = ttk.Style()
style.theme_use("clam")

style.configure("Accent.TButton",
    background=ACCENT, foreground="#1e1e2e",
    font=("Segoe UI", 12, "bold"), padding=10, borderwidth=0)
style.map("Accent.TButton", background=[("active", ACCENT_HOVER)])

style.configure("Danger.TButton",
    background=DANGER, foreground="#1e1e2e",
    font=("Segoe UI", 12, "bold"), padding=10, borderwidth=0)
style.map("Danger.TButton", background=[("active", "#d11616")])

style.configure("Custom.Horizontal.TProgressbar",
    troughcolor=BG_CARD, background=SUCCESS,
    bordercolor=BG_CARD, lightcolor=SUCCESS, darkcolor=SUCCESS,
    thickness=18)

# ---- Header ----
header = tk.Frame(root, bg=BG_DARK)
header.pack(fill="x", pady=(10, 5), padx=20)

tk.Label(header, text="BISINDO Spelling App", font=("Segoe UI", 16, "bold"),
          bg=BG_DARK, fg=TEXT_MAIN).pack(side="left")

# ---- Card Video ----
video_card = tk.Frame(root, bg=BG_CARD, highlightbackground=ACCENT, highlightthickness=2)
video_card.pack(padx=20, pady=5)

video_label = tk.Label(video_card, bg=BG_CARD)
video_label.pack(padx=4, pady=4)

ref_label = tk.Label(video_card, bg=BG_DARK, highlightbackground=ACCENT, highlightthickness=2)
ref_label.place(relx=0.98, rely=0.03, anchor="ne")

# ---- Card Status ----
status_card = tk.Frame(root, bg=BG_CARD)
status_card.pack(fill="x", padx=20, pady=5)

status_label = tk.Label(status_card, text="Klik 'Kata Baru' untuk mulai",
                          font=("Segoe UI", 13, "bold"), bg=BG_CARD, fg=TEXT_MAIN)
status_label.pack(pady=(8, 2))

progress_text_label = tk.Label(status_card, text="", font=("Segoe UI", 10),
                                  bg=BG_CARD, fg=TEXT_MUTED)
progress_text_label.pack()

progress_bar = ttk.Progressbar(status_card, style="Custom.Horizontal.TProgressbar",
                                 length=450, maximum=MINIMAL_VALID, value=0)
progress_bar.pack(pady=(2, 10))

# ---- Tombol ----
tombol_frame = tk.Frame(root, bg=BG_DARK)
tombol_frame.pack(pady=10)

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

btn_kata_baru = ttk.Button(tombol_frame, text="Kata Baru", style="Accent.TButton", command=pilih_kata_baru)
btn_kata_baru.pack(side="left", padx=8)

def on_close():
    cap.release()
    root.destroy()

btn_keluar = ttk.Button(tombol_frame, text="Keluar", style="Danger.TButton", command=on_close)
btn_keluar.pack(side="left", padx=8)

def update_frame():
    global index_huruf, ref_photo, display_size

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
            titik_pixel = [(int(p.x * w), int(p.y * h)) for p in hand]

            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(frame, titik_pixel[start_idx], titik_pixel[end_idx], (0, 255, 0), 2)

            for x, y in titik_pixel:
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
            jumlah_valid = 0
            if index_huruf >= len(kata_target):
                status_label.config(text="Selesai! Semua huruf berhasil dieja 🎉", fg=SUCCESS)
                progress_text_label.config(text="")
                progress_bar["value"] = 0
                video_card.config(highlightbackground=SUCCESS)
            else:
                huruf_target = kata_target[index_huruf]

        if index_huruf < len(kata_target):
            huruf_target = kata_target[index_huruf]
            status_label.config(
                text=f"Kata: {''.join(kata_target).upper()}  —  Huruf ke-{index_huruf+1}/{len(kata_target)}: {huruf_target.upper()}",
                fg=TEXT_MAIN
            )
            progress_text_label.config(text=f"Tahan pose dengan stabil  ({jumlah_valid}/{MINIMAL_VALID})")
            progress_bar["value"] = jumlah_valid

            border_color = SUCCESS if jumlah_valid >= MINIMAL_VALID * 0.6 else ACCENT
            video_card.config(highlightbackground=border_color)

            ref_img_cv = cv2.imread(f"{REFERENCE_DIR}/{huruf_target.upper()}.png")
            if ref_img_cv is not None:
                ref_img_cv = cv2.cvtColor(ref_img_cv, cv2.COLOR_BGR2RGB)
                ref_img_pil = Image.fromarray(ref_img_cv).resize((130, 130))
                ref_photo = ImageTk.PhotoImage(ref_img_pil)
                ref_label.config(image=ref_photo)

    if display_size is None:
        orig_h, orig_w = frame.shape[:2]
        target_w = 720
        target_h = int(target_w * orig_h / orig_w)
        display_size = (target_w, target_h)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_pil = Image.fromarray(frame_rgb).resize(display_size)
    frame_photo = ImageTk.PhotoImage(frame_pil)
    video_label.imgtk = frame_photo
    video_label.config(image=frame_photo)

    root.after(15, update_frame)

root.protocol("WM_DELETE_WINDOW", on_close)
update_frame()
root.mainloop()