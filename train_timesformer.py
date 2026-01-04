import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoModelForVideoClassification
from dataset_loader import load_dataset
from datetime import datetime
import matplotlib.pyplot as plt

# ================================
# 🔧 Konfigurasi dasar
# ================================
MODEL_SAVE_DIR = "models"
RESULTS_DIR = "results"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

DATASET_DIR = "dataset"
BATCH_SIZE = 8
EPOCHS = 4
NUM_CLASSES = 3
LR = 1e-5

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️ Menggunakan device: {device.upper()}")

# ================================
# 📦 Load Dataset (stratified)
# ================================
train_loader, val_loader, test_loader = load_dataset(
    root_dir=DATASET_DIR,
    batch_size=BATCH_SIZE,
    full_class_name=None   # gunakan semua kelas normal
)

train_dataset = train_loader.dataset
print(f"✅ Total dataset training: {len(train_dataset)} video")

# ================================
# 🧠 Load Model Timesformer 
# ================================
print("Memuat model Timesformer pretrained...")
model = AutoModelForVideoClassification.from_pretrained(
    "facebook/timesformer-base-finetuned-k400",
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True
).to(device)

try:
    model.gradient_checkpointing_enable()
    print("Gradient checkpointing diaktifkan.")
except Exception as e:
    print("Tidak dapat mengaktifkan gradient checkpointing:", e)

# ================================
# ⚙️ Optimizer dan Loss
# ================================
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR)
amp_enabled = torch.cuda.is_available()
scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

# ================================
# 🧾 Logging
# ================================
train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []
best_val_acc = 0.0
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# ================================
# 🧮 Fungsi Evaluasi
# ================================
def evaluate(loader):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for videos, labels in loader:
            if videos.shape[1] == 3:
                videos = videos.permute(0, 2, 1, 3, 4)
            videos, labels = videos.to(device), labels.to(device)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                outputs = model(pixel_values=videos).logits
                loss = criterion(outputs, labels)
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / len(loader), correct / total

# ================================
# 🚀 Training Loop
# ================================
print("\n🚀 Memulai pelatihan normal (semua data digunakan setiap epoch)\n")

for epoch in range(EPOCHS):
    model.train()
    running_loss, correct, total = 0, 0, 0
    progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", ncols=100)

    for videos, labels in progress:
        if videos.shape[1] == 3:
            videos = videos.permute(0, 2, 1, 3, 4)
        videos, labels = videos.to(device), labels.to(device)

        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            outputs = model(pixel_values=videos).logits
            loss = criterion(outputs, labels)

        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        progress.set_postfix({"loss": f"{loss.item():.4f}"})

    train_loss = running_loss / len(train_loader)
    train_acc = correct / total
    val_loss, val_acc = evaluate(val_loader)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    print(f"📊 Epoch {epoch+1}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
          f"Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%")

    # Simpan model terbaik
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_path = os.path.join(MODEL_SAVE_DIR, f"timesformer_best_{timestamp}_epoch{epoch+1}.pth")
        torch.save(model.state_dict(), best_model_path)
        print(f"💾 Model terbaik diperbarui! Val Acc: {val_acc*100:.2f}% disimpan di {best_model_path}")

# ================================
# 💾 Simpan Model Akhir & Grafik
# ================================
final_model_path = os.path.join(MODEL_SAVE_DIR, f"timesformer_final_{timestamp}.pth")
torch.save(model.state_dict(), final_model_path)
print(f"\n✅ Model akhir tersimpan di: {final_model_path}")


# Simpan grafik hasil
def save_plot(values, title, ylabel, filename):
    plt.figure(figsize=(6,4))
    plt.plot(range(1, len(values)+1), values, marker="o")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True)
    save_path = os.path.join(RESULTS_DIR, f"{filename}_{timestamp}.png")
    plt.savefig(save_path)
    plt.close()
    print(f"📈 Grafik '{title}' disimpan di {save_path}")

save_plot(train_losses, "Training Loss", "Loss", "train_loss")
save_plot(val_losses, "Validation Loss", "Loss", "val_loss")
save_plot(train_accuracies, "Training Accuracy", "Accuracy", "train_accuracy")
save_plot(val_accuracies, "Validation Accuracy", "Accuracy", "val_accuracy")

print("\n🎯 Pelatihan selesai! Semua video digunakan setiap epoch.")
