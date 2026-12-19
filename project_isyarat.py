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
import math
import time
import threading
from collections import deque
from tensorflow.keras.models import load_model #type: ignore
from tensorflow.keras.preprocessing.sequence import pad_sequences #type: ignore

try:
    import pyvirtualcam
except ImportError:
    pyvirtualcam = None

import queue
try:
    import pyttsx3
except ImportError:
    pyttsx3 = None


MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"
# CLASSIFIER_PATH = "bisindo_model_xyz.pkl"          # LAMA (huruf)
CLASSIFIER_PATH = "bisindo_model_xyz_aug.pkl"         # BARU (huruf, augmentasi)
REFERENCE_DIR = "reference_images"
# GESTURE_MODEL_PATH = "gesture_model.keras"         # LAMA (kata)
GESTURE_MODEL_PATH = "gesture_model_aug.keras"        # BARU (kata, augmentasi)
# GESTURE_DATASET_FILE = "gesture_dataset.npz"       # LAMA (kata)
GESTURE_DATASET_FILE = "gesture_dataset_aug.npz"      # BARU (kata, augmentasi)

AMBANG_BATAS = 15
MINIMAL_VALID = 12
CONFIDENCE_MIN = 0.60

AMBANG_GERAK = 0.05
GRACE_PERIOD = 25
AMBANG_DIAM = 0.03
MIN_PANJANG_SEQUENCE = 10
MAKS_PANJANG_SEQUENCE = 150
PREROLL_FRAMES = 12
TOLERANSI_HILANG = 8

FRAME_INTERVAL_MS = 15

# Virtual camera (untuk Discord/Zoom/dll). Set False untuk mematikan sepenuhnya.
VIRTUAL_CAM_AKTIF = True
KAMERA_SUMBER = 0   # 0 = webcam laptop, 1/2 = kamera HP (DroidCam/Iriun/Camo), atau alamat "http://IP:8080/video" (IP Webcam)
HASIL_TAMPIL_DETIK = 5
KONFIDENSI_MIN_KATA = 0.85   # Mode Kata: di bawah ini hasilnya dianggap "belum terdaftar" ubah disini untuk menyesuaikan sensi
VCAM_TAMPIL_LANDMARK = True   # True = garis & titik tangan ikut tampil di Discord/Zoom
TTS_AKTIF = True              # Mode Terjemah: suara (butuh: pip install pyttsx3)
TTS_BACA_TIAP_KATA = True     # True = tiap kata selesai langsung dibacakan; Enter = baca seluruh kalimat
TTS_BACA_SELURUH_KALIMAT = True  # True = saat kata selesai, yang dibacakan seluruh kalimat (bukan hanya kata terakhir)
GESTUR_TOGGLE_AKTIF = True    # Mode Terjemah: tahan tangan di zona atas = mulai/selesai susun kata
ZONA_ATAS_Y = 0.4             # seluruh tangan harus di atas batas ini (0 = atas frame, 1 = bawah)
ZONA_TAHAN_DETIK = 1.0        # lama menahan sebelum gestur terpicu

MAX_VIDEO_W = 880
MAX_VIDEO_H = 500

BG_DARK = "#1e1e2e"
BG_CARD = "#2a2a3c"
ACCENT = "#7c9fff"
ACCENT_HOVER = "#6a8cf0"
SUCCESS = "#4ade80"
WARNING = "#fbbf24"
TEXT_MAIN = "#f0f0f5"
TEXT_MUTED = "#9999ad"
DANGER = "#f87171"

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
options = vision.HandLandmarkerOptions(
    base_options=base_options, num_hands=2,
    running_mode=vision.RunningMode.VIDEO,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3)
detector = vision.HandLandmarker.create_from_options(options)
_ts_terakhir = [0]

def deteksi(mp_image):
    ts = int(time.monotonic() * 1000)
    if ts <= _ts_terakhir[0]:
        ts = _ts_terakhir[0] + 1
    _ts_terakhir[0] = ts
    return detector.detect_for_video(mp_image, ts)

classifier = joblib.load(CLASSIFIER_PATH)
KOLOM_FITUR = [f'{hand}_{axis}{i}' for hand in ('L', 'R') for i in range(21) for axis in ('x', 'y', 'z')]

gesture_model = load_model(GESTURE_MODEL_PATH)
gesture_dataset_info = np.load(GESTURE_DATASET_FILE, allow_pickle=True)
gesture_classes = list(gesture_dataset_info['classes'])
gesture_maxlen = int(gesture_dataset_info['maxlen'])

def normalize_single_hand_xyz(hand_landmarks):
    wrist = hand_landmarks[0]
    coords = []
    for point in hand_landmarks:
        coords.append(point.x - wrist.x)
        coords.append(point.y - wrist.y)
        coords.append(point.z - wrist.z)
    max_val = max(abs(v) for v in coords)
    coords = [v / max_val for v in coords]
    return coords

def get_two_hand_features_xyz(result):
    features = {'Left': [0.0] * 63, 'Right': [0.0] * 63}
    for i, hand in enumerate(result.hand_landmarks):
        handedness = result.handedness[i][0].category_name
        features[handedness] = normalize_single_hand_xyz(hand)
    return features['Left'] + features['Right']

def normalize_single_hand_xy(hand_landmarks):
    wrist = hand_landmarks[0]
    coords = []
    for point in hand_landmarks:
        coords.append(point.x - wrist.x)
        coords.append(point.y - wrist.y)
    max_val = max(abs(v) for v in coords)
    coords = [v / max_val for v in coords]
    return coords

def get_two_hand_features_xy(result):
    features = {'Left': [0.0] * 42, 'Right': [0.0] * 42}
    for i, hand in enumerate(result.hand_landmarks):
        handedness = result.handedness[i][0].category_name
        features[handedness] = normalize_single_hand_xy(hand)
    return features['Left'] + features['Right']

def predict_with_confidence(features):
    fitur_df = pd.DataFrame([features], columns=KOLOM_FITUR)
    proba = classifier.predict_proba(fitur_df)[0]
    idx_terbaik = np.argmax(proba)
    huruf_tebakan = classifier.classes_[idx_terbaik]
    confidence = proba[idx_terbaik]
    return huruf_tebakan, confidence

def hitung_skor_gerakan(landmarks_sekarang, landmarks_sebelumnya):
    if landmarks_sebelumnya is None:
        return 0.0
    total_selisih = 0.0
    jumlah_titik = min(len(landmarks_sekarang), len(landmarks_sebelumnya))
    for i in range(jumlah_titik):
        dx = landmarks_sekarang[i].x - landmarks_sebelumnya[i].x
        dy = landmarks_sekarang[i].y - landmarks_sebelumnya[i].y
        total_selisih += math.sqrt(dx**2 + dy**2)
    return total_selisih / jumlah_titik

def prediksi_gerakan(buffer_sequence):
    X = pad_sequences([buffer_sequence], maxlen=gesture_maxlen, dtype='float32', padding='post', truncating='post')
    proba = gesture_model.predict(X, verbose=0)[0]
    idx_terbaik = np.argmax(proba)
    return gesture_classes[idx_terbaik], proba[idx_terbaik]

# ==== STATE ====
current_mode = "huruf"

kata_target = []
index_huruf = 0
riwayat_valid = deque(maxlen=AMBANG_BATAS)

gesture_status = "IDLE"   # IDLE -> RECORDING -> IDLE (full otomatis)
landmarks_sebelumnya = None
counter_diam = 0
counter_hilang = 0
preroll = deque(maxlen=PREROLL_FRAMES)
buffer_sequence = []
kata_tebakan_terakhir = None
confidence_terakhir = 0.0

ref_photo = None
display_size = None

vcam = None
waktu_hasil_terakhir = 0.0
riwayat_terjemah = deque(maxlen=8)
huruf_terjemah_terakhir = None
susun_aktif = False
kata_susun = []
huruf_terakhir_ditambah = None
waktu_zona_mulai = None
zona_sudah_picu = False
kalimat = []

_antrean_suara = queue.Queue()
_thread_suara = None

def _loop_suara():
    while True:
        teks = _antrean_suara.get()
        mesin = None
        try:
            # Mesin baru tiap pembacaan: mesin yang dipakai ulang sering macet di Windows
            mesin = pyttsx3.init()
            mesin.setProperty('rate', 150)
            for suara in mesin.getProperty('voices'):
                if 'indones' in suara.name.lower():
                    mesin.setProperty('voice', suara.id)
                    break
            mesin.say(teks)
            mesin.runAndWait()
        except Exception as e:
            print(f"Error suara: {e}")
        finally:
            try:
                if mesin is not None:
                    mesin.stop()
            except Exception:
                pass
            del mesin

def ucapkan(teks):
    global _thread_suara
    if not TTS_AKTIF or not teks.strip():
        return
    if pyttsx3 is None:
        print("Suara: pyttsx3 belum terpasang (jalankan: pip install pyttsx3).")
        return
    if _thread_suara is None:
        _thread_suara = threading.Thread(target=_loop_suara, daemon=True)
        _thread_suara.start()
    _antrean_suara.put(teks)

class KameraThread:
    """Baca kamera di thread terpisah supaya frame lama tidak menumpuk di buffer."""
    def __init__(self, index=0):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.lock = threading.Lock()
        self.frame = None
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            frame, self.frame = self.frame, None
        return (frame is not None), frame

    def release(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()

cap = KameraThread(KAMERA_SUMBER)

# ==== SETUP JENDELA ====
root = tk.Tk()
root.title("BISINDO App")
root.configure(bg=BG_DARK)

style = ttk.Style()
style.theme_use("clam")

style.configure("Accent.TButton", background=ACCENT, foreground="#1e1e2e",
    font=("Segoe UI", 12, "bold"), padding=10, borderwidth=0)
style.map("Accent.TButton", background=[("active", ACCENT_HOVER)])

style.configure("Danger.TButton", background=DANGER, foreground="#1e1e2e",
    font=("Segoe UI", 12, "bold"), padding=10, borderwidth=0)
style.map("Danger.TButton", background=[("active", "#e05555")])

style.configure("Mode.TButton", background=BG_CARD, foreground=TEXT_MUTED,
    font=("Segoe UI", 11, "bold"), padding=8, borderwidth=0)
style.map("Mode.TButton", background=[("active", BG_CARD)])

style.configure("ModeActive.TButton", background=ACCENT, foreground="#1e1e2e",
    font=("Segoe UI", 11, "bold"), padding=8, borderwidth=0)

style.configure("Custom.Horizontal.TProgressbar", troughcolor=BG_CARD, background=SUCCESS,
    bordercolor=BG_CARD, lightcolor=SUCCESS, darkcolor=SUCCESS, thickness=18)

# ---- Header ----
header = tk.Frame(root, bg=BG_DARK)
header.pack(fill="x", pady=(8, 4), padx=20)
tk.Label(header, text="BISINDO App", font=("Segoe UI", 16, "bold"), bg=BG_DARK, fg=TEXT_MAIN).pack(side="left")

# ---- Mode Switch ----
mode_frame = tk.Frame(root, bg=BG_DARK)
mode_frame.pack(pady=(0, 4))

# ---- Card Video ----
video_card = tk.Frame(root, bg=BG_CARD, highlightbackground=ACCENT, highlightthickness=2)
video_card.pack(padx=20, pady=4)

video_label = tk.Label(video_card, bg=BG_CARD)
video_label.pack(padx=4, pady=4)

ref_label = tk.Label(video_card, bg=BG_DARK, highlightbackground=ACCENT, highlightthickness=2)
ref_label.place(relx=0.98, rely=0.03, anchor="ne")

# ---- Card Status (Mode Huruf) ----
status_card = tk.Frame(root, bg=BG_CARD)
status_card.pack(fill="x", padx=20, pady=4)

status_label = tk.Label(status_card, text="Klik 'Kata Baru' untuk mulai",
                          font=("Segoe UI", 13, "bold"), bg=BG_CARD, fg=TEXT_MAIN)
status_label.pack(pady=(6, 2))

progress_text_label = tk.Label(status_card, text="", font=("Segoe UI", 10), bg=BG_CARD, fg=TEXT_MUTED)
progress_text_label.pack()

progress_bar = ttk.Progressbar(status_card, style="Custom.Horizontal.TProgressbar",
                                 length=450, maximum=MINIMAL_VALID, value=0)
progress_bar.pack(pady=(2, 8))

# ---- Card Hasil (Mode Gerakan) ----
hasil_card = tk.Frame(root, bg=BG_CARD)

tk.Label(hasil_card, text="HASIL TERDETEKSI", font=("Segoe UI", 9, "bold"),
          bg=BG_CARD, fg=TEXT_MUTED).pack(pady=(8, 0))

hasil_word_label = tk.Label(hasil_card, text="—", font=("Segoe UI", 24, "bold"), bg=BG_CARD, fg=TEXT_MUTED)
hasil_word_label.pack(pady=(0, 2))

hasil_conf_label = tk.Label(hasil_card, text="", font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=TEXT_MUTED)
hasil_conf_label.pack(pady=(0, 10))

# ---- Tombol ----
tombol_frame = tk.Frame(root, bg=BG_DARK)
tombol_frame.pack(pady=8)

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
    if vcam is not None:
        try:
            vcam.close()
        except Exception:
            pass
    root.destroy()

btn_keluar = ttk.Button(tombol_frame, text="Keluar", style="Danger.TButton", command=on_close)
btn_keluar.pack(side="left", padx=8)

def ganti_mode(mode_baru):
    global current_mode, kata_target, index_huruf, riwayat_valid
    global gesture_status, buffer_sequence, counter_diam
    global kata_tebakan_terakhir, confidence_terakhir
    global susun_aktif, huruf_terakhir_ditambah

    susun_aktif = False
    kata_susun.clear()
    kalimat.clear()
    huruf_terakhir_ditambah = None
    root.focus_set()   # supaya tombol Spasi tidak menekan tombol yang sedang fokus
    current_mode = mode_baru
    kata_target = []
    index_huruf = 0
    riwayat_valid.clear()
    gesture_status = "IDLE"
    buffer_sequence = []
    counter_diam = 0
    preroll.clear()
    kata_tebakan_terakhir = None
    confidence_terakhir = 0.0

    if mode_baru == "huruf":
        btn_mode_huruf.config(style="ModeActive.TButton")
        btn_mode_gerakan.config(style="Mode.TButton")
        btn_mode_terjemah.config(style="Mode.TButton")
        btn_kata_baru.pack(side="left", padx=8)
        progress_bar.pack(pady=(2, 8))
        hasil_card.pack_forget()
        status_label.config(text="Klik 'Kata Baru' untuk mulai", fg=TEXT_MAIN)
        progress_text_label.config(text="")
    elif mode_baru == "gerakan":
        btn_mode_gerakan.config(style="ModeActive.TButton")
        btn_mode_huruf.config(style="Mode.TButton")
        btn_mode_terjemah.config(style="Mode.TButton")
        btn_kata_baru.pack_forget()
        progress_bar.pack_forget()
        ref_label.place_forget()
        hasil_card.pack(fill="x", padx=20, pady=(0, 8), before=tombol_frame)
        status_label.config(text="Peragakan gerakan di depan kamera", fg=TEXT_MAIN)
        progress_text_label.config(text="")
        hasil_word_label.config(text="—", fg=TEXT_MUTED)
        hasil_conf_label.config(text="")
    else:
        btn_mode_terjemah.config(style="ModeActive.TButton")
        btn_mode_huruf.config(style="Mode.TButton")
        btn_mode_gerakan.config(style="Mode.TButton")
        btn_kata_baru.pack_forget()
        progress_bar.pack_forget()
        ref_label.place_forget()
        riwayat_terjemah.clear()
        hasil_card.pack(fill="x", padx=20, pady=(0, 8), before=tombol_frame)
        status_label.config(text="Tunjukkan isyarat huruf di depan kamera", fg=TEXT_MAIN)
        progress_text_label.config(text="")
        hasil_word_label.config(text="--", fg=TEXT_MUTED)
        hasil_conf_label.config(text="")

    video_card.config(highlightbackground=ACCENT)

btn_mode_huruf = ttk.Button(mode_frame, text="Mode Eja Huruf", style="ModeActive.TButton",
                              command=lambda: ganti_mode("huruf"))
btn_mode_huruf.pack(side="left", padx=4)

btn_mode_gerakan = ttk.Button(mode_frame, text="Mode Kata Isyarat", style="Mode.TButton",
                                command=lambda: ganti_mode("gerakan"))
btn_mode_gerakan.pack(side="left", padx=4)

btn_mode_terjemah = ttk.Button(mode_frame, text="Mode Terjemah Huruf", style="Mode.TButton",
                                 command=lambda: ganti_mode("terjemah"))
btn_mode_terjemah.pack(side="left", padx=4)

def toggle_susun():
    """Mulai menyusun kata, atau selesaikan kata (masuk ke kalimat dan dibacakan)."""
    global susun_aktif, huruf_terakhir_ditambah
    if not susun_aktif:
        susun_aktif = True
        kata_susun.clear()
        huruf_terakhir_ditambah = None
    else:
        susun_aktif = False
        if kata_susun:
            kata = ''.join(kata_susun)
            kalimat.append(kata)
            kata_susun.clear()
            if TTS_BACA_TIAP_KATA:
                ucapkan(' '.join(kalimat) if TTS_BACA_SELURUH_KALIMAT else kata)

def tombol_spasi(event=None):
    """Mode Terjemah: Spasi = mulai menyusun kata / selesai."""
    if current_mode == "terjemah":
        toggle_susun()

def tombol_hapus(event=None):
    if current_mode != "terjemah":
        return
    if kata_susun:
        kata_susun.pop()
    elif not susun_aktif and kalimat:
        kalimat.pop()

def tombol_enter(event=None):
    """Baca seluruh kalimat (termasuk kata yang sedang disusun)."""
    if current_mode != "terjemah":
        return
    bagian = list(kalimat)
    if kata_susun:
        bagian.append(''.join(kata_susun))
    ucapkan(' '.join(bagian))

def tombol_esc(event=None):
    """Kosongkan kalimat dan kata yang sedang disusun."""
    global susun_aktif, huruf_terakhir_ditambah
    if current_mode != "terjemah":
        return
    kalimat.clear()
    kata_susun.clear()
    susun_aktif = False
    huruf_terakhir_ditambah = None

root.bind("<space>", tombol_spasi)
root.bind("<BackSpace>", tombol_hapus)
root.bind("<Return>", tombol_enter)
root.bind("<Escape>", tombol_esc)

def tulis_teks(img, teks, pos, skala, warna):
    cv2.putText(img, teks, pos, cv2.FONT_HERSHEY_SIMPLEX, skala, (0, 0, 0), 5)
    cv2.putText(img, teks, pos, cv2.FONT_HERSHEY_SIMPLEX, skala, warna, 2)

def kirim_ke_vcam(frame_asli, result=None):
    """Kirim frame asli (tidak mirror) + landmark (opsional) + overlay hasil ke kamera virtual."""
    global vcam, VIRTUAL_CAM_AKTIF
    if not VIRTUAL_CAM_AKTIF or pyvirtualcam is None:
        return
    try:
        out = frame_asli.copy()
        hh, ww = out.shape[:2]

        if VCAM_TAMPIL_LANDMARK and result is not None and result.hand_landmarks:
            # Landmark dihitung dari frame yang sudah di-flip, jadi x dibalik (1 - x)
            for hand in result.hand_landmarks:
                titik = [(int((1 - p.x) * ww), int(p.y * hh)) for p in hand]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(out, titik[a], titik[b], (255, 255, 255), 2)
                for x, y in titik:
                    cv2.circle(out, (x, y), 5, (0, 0, 0), -1)

        if current_mode == "gerakan":
            if gesture_status == "RECORDING":
                tulis_teks(out, "Merekam gerakan...", (10, 40), 0.9, (0, 255, 255))
            elif kata_tebakan_terakhir and time.monotonic() - waktu_hasil_terakhir < HASIL_TAMPIL_DETIK:
                teks = f"{kata_tebakan_terakhir.replace('_', ' ').upper()} ({confidence_terakhir:.0%})"
                tulis_teks(out, teks, (10, hh - 20), 1.2, (0, 255, 0))
        elif current_mode == "terjemah":
            if huruf_terjemah_terakhir:
                tulis_teks(out, huruf_terjemah_terakhir.upper(), (10, hh - 20), 2.0, (0, 255, 0))
            teks_susun = ' '.join(kalimat + ([''.join(kata_susun)] if kata_susun else [])).upper()
            if teks_susun:
                tulis_teks(out, teks_susun[-32:], (10, 50), 1.1, (0, 255, 255))
        elif kata_target:
            kata = ''.join(kata_target).upper()
            if index_huruf >= len(kata_target):
                tulis_teks(out, f"Selesai: {kata}", (10, hh - 20), 1.2, (0, 255, 0))
            else:
                teks = f"{kata}  huruf {index_huruf + 1}/{len(kata_target)}: {kata_target[index_huruf].upper()}"
                tulis_teks(out, teks, (10, hh - 20), 1.0, (255, 255, 255))

        if vcam is None:
            vcam = pyvirtualcam.Camera(width=ww, height=hh, fps=30, fmt=pyvirtualcam.PixelFormat.BGR)
            print(f"Virtual camera aktif: {vcam.device} ({ww}x{hh})")
        vcam.send(out)
    except Exception as e:
        print(f"Virtual camera dimatikan karena error: {e}")
        VIRTUAL_CAM_AKTIF = False

def update_frame():
    global index_huruf, ref_photo, display_size
    global waktu_hasil_terakhir
    global gesture_status, landmarks_sebelumnya, counter_diam, buffer_sequence, counter_hilang
    global kata_tebakan_terakhir, confidence_terakhir, huruf_terjemah_terakhir
    global huruf_terakhir_ditambah, waktu_zona_mulai, zona_sudah_picu

    ret, frame = cap.read()
    if not ret:
        root.after(FRAME_INTERVAL_MS, update_frame)
        return

    frame_asli = frame  # orientasi asli (tidak mirror) untuk virtual camera
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = deteksi(mp_image)

    h, w, _ = frame.shape
    skor_gerakan = 0.0
    landmarks_utama = None

    if result.hand_landmarks:
        landmarks_utama = result.hand_landmarks[0]
        skor_gerakan = hitung_skor_gerakan(landmarks_utama, landmarks_sebelumnya)
        for hand in result.hand_landmarks:
            titik_pixel = [(int(p.x * w), int(p.y * h)) for p in hand]
            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(frame, titik_pixel[start_idx], titik_pixel[end_idx], (255,255 ,255 ), 2)
            for x, y in titik_pixel:
                cv2.circle(frame, (x, y), 5, (0, 0, 0), -1)

    # ==== LOGIC MODE 1: EJA HURUF ====
    if current_mode == "huruf" and kata_target and index_huruf < len(kata_target):
        huruf_target = kata_target[index_huruf]

        if result.hand_landmarks:
            fitur = get_two_hand_features_xyz(result)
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
                fg=TEXT_MAIN)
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
                ref_label.place(relx=0.98, rely=0.03, anchor="ne")

    # ==== LOGIC MODE 2: KATA ISYARAT (FULL OTOMATIS) ====
    elif current_mode == "gerakan":

        if gesture_status == "IDLE":
            if result.hand_landmarks:
                preroll.append(get_two_hand_features_xy(result))
            else:
                preroll.clear()
            if skor_gerakan > AMBANG_GERAK and preroll:
                gesture_status = "RECORDING"
                buffer_sequence = list(preroll)
                preroll.clear()
                counter_diam = 0
                counter_hilang = 0
            status_label.config(text="Peragakan gerakan di depan kamera", fg=TEXT_MAIN)

        elif gesture_status == "RECORDING":
            if result.hand_landmarks:
                fitur = get_two_hand_features_xy(result)
                buffer_sequence.append(fitur)
                counter_diam = counter_diam + 1 if skor_gerakan < AMBANG_DIAM else 0
                counter_hilang = 0
            else:
                counter_hilang += 1
                if buffer_sequence:
                    buffer_sequence.append(buffer_sequence[-1])
                if counter_hilang > TOLERANSI_HILANG:
                    counter_diam = GRACE_PERIOD
                    del buffer_sequence[-counter_hilang:]
                    counter_hilang = 0

            berhenti_paksa = len(buffer_sequence) >= MAKS_PANJANG_SEQUENCE

            if counter_diam >= GRACE_PERIOD or berhenti_paksa:
                gesture_status = "IDLE"
                if len(buffer_sequence) >= MIN_PANJANG_SEQUENCE:
                    kata_tebakan_terakhir, confidence_terakhir = prediksi_gerakan(buffer_sequence)
                    waktu_hasil_terakhir = time.monotonic()

                    if confidence_terakhir < KONFIDENSI_MIN_KATA:
                        tebakan_dekat = kata_tebakan_terakhir.replace('_', ' ').upper()
                        conf_dekat = confidence_terakhir
                        kata_tebakan_terakhir = None   # tidak ditampilkan di Discord
                        hasil_word_label.config(text="BELUM TERDAFTAR", fg=DANGER)
                        hasil_conf_label.config(
                            text=f"Gerakan tidak dikenali (paling mirip: {tebakan_dekat} {conf_dekat:.0%})", fg=DANGER)
                        video_card.config(highlightbackground=DANGER)
                    else:
                        warna_hasil = SUCCESS
                        hasil_word_label.config(
                            text=kata_tebakan_terakhir.replace('_', ' ').upper(), fg=warna_hasil)
                        hasil_conf_label.config(
                            text=f"Keyakinan: {confidence_terakhir:.1%}", fg=warna_hasil)
                        video_card.config(highlightbackground=warna_hasil)
                else:
                    hasil_word_label.config(text="Terlalu pendek", fg=DANGER)
                    hasil_conf_label.config(text="Coba lagi")
                    video_card.config(highlightbackground=ACCENT)
                buffer_sequence = []

            status_label.config(text="MEREKAM GERAKAN...", fg=SUCCESS)
            cv2.putText(frame, f"REKAM: {len(buffer_sequence)} frame", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    elif current_mode == "terjemah":
        if GESTUR_TOGGLE_AKTIF:
            cv2.line(frame, (0, int(ZONA_ATAS_Y * h)), (w, int(ZONA_ATAS_Y * h)), (0, 255, 255), 1)
        di_zona = bool(GESTUR_TOGGLE_AKTIF and result.hand_landmarks and
                       max(p.y for hand in result.hand_landmarks for p in hand) < ZONA_ATAS_Y)
        if di_zona:
            sekarang = time.monotonic()
            if waktu_zona_mulai is None:
                waktu_zona_mulai = sekarang
            if sekarang - waktu_zona_mulai >= ZONA_TAHAN_DETIK and not zona_sudah_picu:
                toggle_susun()
                zona_sudah_picu = True
            riwayat_terjemah.append(None)   # tangan di zona bukan huruf
        else:
            waktu_zona_mulai = None
            zona_sudah_picu = False
            if result.hand_landmarks:
                fitur = get_two_hand_features_xyz(result)
                huruf_tebakan, confidence = predict_with_confidence(fitur)
                riwayat_terjemah.append(str(huruf_tebakan) if confidence >= CONFIDENCE_MIN else None)
            else:
                riwayat_terjemah.append(None)

        kandidat = [x for x in riwayat_terjemah if x]
        huruf_stabil = None
        if kandidat:
            terbanyak = max(set(kandidat), key=kandidat.count)
            if kandidat.count(terbanyak) >= 5:
                huruf_stabil = terbanyak
        huruf_terjemah_terakhir = huruf_stabil

        if susun_aktif and huruf_stabil and huruf_stabil != huruf_terakhir_ditambah:
            kata_susun.append(huruf_stabil)
            huruf_terakhir_ditambah = huruf_stabil
        elif not huruf_stabil:
            huruf_terakhir_ditambah = None

        if huruf_stabil:
            hasil_word_label.config(text=huruf_stabil.upper(), fg=SUCCESS)
            hasil_conf_label.config(text="Huruf terdeteksi", fg=SUCCESS)
            video_card.config(highlightbackground=SUCCESS)
            tulis_teks(frame, huruf_stabil.upper(), (10, h - 20), 2.0, (0, 255, 0))
        else:
            hasil_word_label.config(text="--", fg=TEXT_MUTED)
            hasil_conf_label.config(text="Tunjukkan isyarat huruf", fg=TEXT_MUTED)
            video_card.config(highlightbackground=ACCENT)

        if susun_aktif or kata_susun or kalimat:
            kata_gabung = ''.join(kata_susun).upper()
            kalimat_teks = ' '.join(kalimat).upper()
            tampil = ' '.join(x for x in [kalimat_teks, kata_gabung or ('...' if susun_aktif else '')] if x)
            warna_kata = WARNING if susun_aktif else SUCCESS
            hasil_word_label.config(text=tampil, fg=warna_kata, wraplength=700)
            if susun_aktif:
                hasil_conf_label.config(text="Menyusun kata...  (Spasi = selesai kata, Backspace = hapus)", fg=warna_kata)
                status_label.config(text="MENYUSUN KATA...", fg=WARNING)
            else:
                hasil_conf_label.config(text="Spasi = kata baru, Enter = baca kalimat, Esc = kosongkan", fg=warna_kata)
                status_label.config(text=f"Kalimat: {kalimat_teks}" if kalimat_teks else "Kata selesai", fg=SUCCESS)
            tulis_teks(frame, tampil[-40:], (10, 40), 1.0, (0, 255, 255))

    if current_mode == "gerakan":
        warna_skor = (0, 255, 0) if skor_gerakan > AMBANG_GERAK else (255, 255, 255)
        cv2.putText(frame, f"gerak: {skor_gerakan:.3f} (mulai>{AMBANG_GERAK} diam<{AMBANG_DIAM})",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna_skor, 2)

    landmarks_sebelumnya = landmarks_utama

    if display_size is None:
        orig_h, orig_w = frame.shape[:2]
        skala = min(MAX_VIDEO_W / orig_w, MAX_VIDEO_H / orig_h)
        target_w = int(orig_w * skala)
        target_h = int(orig_h * skala)
        display_size = (target_w, target_h)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_pil = Image.fromarray(cv2.resize(frame_rgb, display_size))
    frame_photo = ImageTk.PhotoImage(frame_pil)
    video_label.imgtk = frame_photo
    video_label.config(image=frame_photo)

    kirim_ke_vcam(frame_asli, result)

    root.after(FRAME_INTERVAL_MS, update_frame)

root.protocol("WM_DELETE_WINDOW", on_close)
update_frame()
root.mainloop()