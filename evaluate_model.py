import torch
from transformers import TimesformerForVideoClassification
from dataset_loader import load_dataset
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os
import datetime

# Konfigurasi dasar
MODEL_PATH = "models/timesformer_best_20251029_123956_epoch12.pth"
DATASET_PATH = "dataset"
NUM_CLASSES = 3  # ada 0=original, 1=deepfake_c23, 2=faceswap_c40
BATCH_SIZE = 1

#  Persiapan device
device = "cuda" if torch.cuda.is_available() else "cpu"


# Load model
model = TimesformerForVideoClassification.from_pretrained(
    "facebook/timesformer-base-finetuned-k400",
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()
print("Model TimeSformer berhasil dimuat dari:", MODEL_PATH)

# Load dataset
_, _, test_loader = load_dataset(DATASET_PATH, batch_size=BATCH_SIZE)
print(f"Dataset dimuat. Total batch test: {len(test_loader)}")

# Evaluasi
all_preds, all_labels = [], []

with torch.no_grad():
    for videos, labels in tqdm(test_loader, desc="🔍 Evaluasi", total=len(test_loader), dynamic_ncols=True):

        # Pastikan ada dimensi batch
        if videos.ndim == 4:
            videos = videos.unsqueeze(0)

        if videos.shape[1] == 3:
            videos = videos.permute(0, 2, 1, 3, 4)

        videos = videos.to(device)
        labels = labels.to(device)

        # Inference
        outputs = model(videos).logits
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Evaluasi hasil
print("\n📈 Hasil Evaluasi:")
print(classification_report(all_labels, all_preds, target_names=["original", "deepfake_c23", "faceswap_c40"]))

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["original", "deepfake_c23", "faceswap_c40"],
            yticklabels=["original", "deepfake_c23", "faceswap_c40"])
plt.xlabel("Prediksi")
plt.ylabel("Label Sebenarnya")
plt.title("Confusion Matrix TimeSformer")
plt.tight_layout()

# Simpan hasil evaluasi
os.makedirs("results", exist_ok=True)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
save_path = f"results/confusion_matrix_{timestamp}.png"

plt.savefig(save_path)
plt.show()

acc = np.mean(np.array(all_preds) == np.array(all_labels))
print(f"Akurasi keseluruhan: {acc*100:.2f}%")

print("Evaluasi selesai! Hasil disimpan di:  {save_path}")
