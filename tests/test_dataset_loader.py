import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dataset_loader import load_dataset

# Coba muat sebagian dataset untuk pengujian cepat
train_loader, val_loader, test_loader = load_dataset(dataset_dir="dataset", batch_size=1) # Hapus max_videos untuk membaca semua videonya

# Ambil 1 batch contoh dari train_loader
for batch_idx, (videos, labels) in enumerate(train_loader):
    print(f"🎞️ Batch {batch_idx + 1}:")
    print(f"- Shape video tensor: {videos.shape}")  # [B, 3, 32, 224, 224]
    print(f"- Label: {labels}")
    break  # cukup 1 batch saja
