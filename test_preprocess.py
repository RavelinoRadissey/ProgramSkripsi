import torch
from preprocess import preprocess_video_for_model

video_path = "contoh_video.mp4"  # ganti dengan path video uji
print(f"🎞️  Memproses video: {video_path}")

tensor = preprocess_video_for_model(video_path)
print(f"✅ Preprocessing selesai. Tensor shape: {tensor.shape}")

# Harusnya keluar seperti ini: torch.Size([3, 32, 224, 224])
print(f"Tipe data: {tensor.dtype}")
print(f"Nilai min-max: {tensor.min():.4f} - {tensor.max():.4f}")
