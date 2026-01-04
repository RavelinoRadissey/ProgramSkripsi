import cv2
from facenet_pytorch import MTCNN
from PIL import Image
import torch
import matplotlib.pyplot as plt
import numpy as np
import random, os

# --- Konfigurasi Path Dataset Lokal ---
# Ganti dengan path sesuai lokasi dataset kamu
DATASET_DIR = r"C:\Games\ProgramSkripsi\Pelatihan\dataset\original"

# --- Inisialisasi MTCNN ---
device = "cuda" if torch.cuda.is_available() else "cpu"
mtcnn = MTCNN(image_size=224, margin=20, device=device)
print("✅ MTCNN siap dijalankan di:", device)

# --- Pilih video acak dari folder ---
video_files = [f for f in os.listdir(DATASET_DIR) if f.endswith(('.mp4', '.avi', '.mov'))]
if not video_files:
    raise FileNotFoundError("❌ Tidak ada video ditemukan di folder: " + DATASET_DIR)

video_path = os.path.join(DATASET_DIR, random.choice(video_files))
print("🎞️ Video contoh:", video_path)

# --- Ambil frame pertama ---
cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()
cap.release()

if not ret:
    print("⚠️ Gagal membaca video.")
else:
    # Konversi BGR → RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)

    # --- Deteksi wajah menggunakan MTCNN ---
    face = mtcnn(img)

    plt.figure(figsize=(12, 5))

    # Gambar asli
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.axis("off")
    plt.title("Frame Asli")

    # Gambar hasil crop
    plt.subplot(1, 2, 2)
    if face is not None:
        face_np = face.permute(1, 2, 0).detach().cpu().numpy()
        face_np = np.clip(face_np, 0, 1)
        plt.imshow(face_np)
        plt.axis("off")
        plt.title("Hasil Crop Wajah (MTCNN)")
    else:
        plt.text(0.3, 0.5, "❌ Tidak ada wajah terdeteksi", fontsize=12)
        plt.axis("off")

    plt.show()
