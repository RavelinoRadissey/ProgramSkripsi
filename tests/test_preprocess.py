import sys, os, random
import time
# Tambahkan path folder "Pelatihan" ke sys.path agar modul bisa ditemukan
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from preprocess import preprocess_video_for_model

# --- Pilih video acak dari semua subfolder dataset ---
dataset_dir = r"dataset"
subfolders = ["original", "deepfake_c23", "faceswap_c40"]

all_videos = []
for sub in subfolders:
    folder_path = os.path.join(dataset_dir, sub)
    if not os.path.exists(folder_path):
        continue
    files = [os.path.join(folder_path, f) for f in os.listdir(folder_path)
             if f.endswith(('.mp4', '.avi', '.mov'))]
    all_videos.extend(files)

if not all_videos:
    raise FileNotFoundError("❌ Tidak ada file video ditemukan di seluruh dataset!")

video_path = random.choice(all_videos)
print(f"🎞️ Video yang dipilih secara acak: {video_path}")

# --- Jalankan proses pra-pemrosesan ---
tensor = preprocess_video_for_model(video_path)

start = time.time()
tensor = preprocess_video_for_model(video_path)
print(f"⏱️ Waktu pemrosesan: {time.time() - start:.2f} detik")

print(f"✅ Preprocessing selesai.")
print(f"Shape tensor: {tensor.shape}")
print(f"Nilai piksel (min–max): {tensor.min().item():.4f} – {tensor.max().item():.4f}")
