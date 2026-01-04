from transformers import TimesformerForVideoClassification
from safetensors.torch import save_file
import torch

# Ganti path ini sesuai model yang kamu gunakan sebelumnya
model_name_or_path = "models/timesformer_best_20251029_123956_epoch12.pth"  # misal: "./saved_model" atau "facebook/timesformer-base-finetuned-k400"

print(f"Memuat model dari: {model_name_or_path}")
model = TimesformerForVideoClassification.from_pretrained(model_name_or_path)

# Simpan ulang dalam format .safetensors
save_path = model_name_or_path.rstrip("/") + "_safetensors"
print(f"Menyimpan model ke: {save_path}")
model.save_pretrained(save_path, safe_serialization=True)

print("✅ Konversi selesai! Model tersimpan sebagai .safetensors")
