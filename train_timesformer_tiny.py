import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, SubsetRandomSampler
from dataset_loader import load_dataset
from datetime import datetime
import matplotlib.pyplot as plt


# Konfigurasi dasar
MODEL_SAVE_DIR = "models"
RESULTS_DIR = "results"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

DATASET_DIR = "dataset"
BATCH_SIZE = 4
VIDEOS_PER_EPOCH = 300
EPOCHS = 12
NUM_CLASSES = 3
LR = 5e-5
IMG_SIZE = 112
NUM_FRAMES = 16

# Setup device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️ Menggunakan device: {device.upper()}")

# Timesformer-Tiny Custom
class PatchEmbed(nn.Module):
    def __init__(self, img_size=96, patch_size=16, in_chans=3, embed_dim=192):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (img_size // patch_size) ** 2
        self.num_patches = num_patches

    def forward(self, x):
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4)  # [B, T, C, H, W]
        x = x.reshape(B * T, C, H, W)
        x = self.proj(x).flatten(2).transpose(1, 2)  # [B*T, N, D]
        x = x.reshape(B, T, -1, x.size(-1))  # [B, T, N, D]
        return x

class TinyTimesformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.temporal_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.spatial_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

    def forward(self, x):
        B, T, N, D = x.shape

        # Temporal attention
        x_temp = x.mean(dim=2)  # [B, T, D]
        x_temp2, _ = self.temporal_attn(x_temp, x_temp, x_temp)
        x = x + x_temp2.unsqueeze(2)

        # Spatial attention
        x_spatial = x.view(B * T, N, D)
        x_spatial2, _ = self.spatial_attn(x_spatial, x_spatial, x_spatial)
        x_spatial2 = x_spatial2.view(B, T, N, D)
        x = x + x_spatial2

        # MLP
        x = x + self.mlp(self.norm2(x))
        return x

class TimesformerTiny(nn.Module):
    def __init__(self, num_classes=3, img_size=96, num_frames=12, embed_dim=192, num_heads=3, depth=4):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size=16, embed_dim=embed_dim)
        self.blocks = nn.ModuleList([TinyTimesformerBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)  # [B, T, N, D]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x.mean(dim=(1, 2)))  
        return self.fc(x)

# Inisialisasi model
model = TimesformerTiny(num_classes=NUM_CLASSES, img_size=IMG_SIZE, num_frames=NUM_FRAMES).to(device)

# AMP & Optimizer
amp_enabled = torch.cuda.is_available()
scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR)

# Load Dataset
train_loader, val_loader, test_loader = load_dataset(
    root_dir=DATASET_DIR,
    batch_size=BATCH_SIZE,
    max_videos=None
)

train_dataset = train_loader.dataset
num_samples = len(train_dataset)
all_indices = np.arange(num_samples)
np.random.shuffle(all_indices)

print(f"Total dataset training: {num_samples} video")
print(f"Training menggunakan {VIDEOS_PER_EPOCH} video/epoch × {EPOCHS} epoch")

# Fungsi Evaluasi
def evaluate(loader):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for videos, labels in loader:
            videos, labels = videos.to(device), labels.to(device)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                outputs = model(videos)
                loss = criterion(outputs, labels)
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / len(loader), correct / total

# Training Loop
train_losses, val_losses, train_accuracies, val_accuracies = [], [], [], []
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
best_val_acc = 0.0
best_model_path = None

cumulative_pbar = tqdm(total=EPOCHS * VIDEOS_PER_EPOCH, desc="Total Training Progress", ncols=100)
current_index = 0

for epoch in range(EPOCHS):
    if current_index + VIDEOS_PER_EPOCH > num_samples:
        np.random.shuffle(all_indices)
        current_index = 0
        print("\nDataset diacak ulang untuk epoch baru.\n")

    subset_indices = all_indices[current_index:current_index + VIDEOS_PER_EPOCH]
    current_index += VIDEOS_PER_EPOCH
    subset_sampler = SubsetRandomSampler(subset_indices)
    train_loader_epoch = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=subset_sampler, num_workers=0)

    model.train()
    running_loss, correct, total = 0, 0, 0

    for videos, labels in train_loader_epoch:
        videos, labels = videos.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            outputs = model(videos)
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
        cumulative_pbar.update(len(labels))

    train_loss = running_loss / len(train_loader_epoch)
    train_acc = correct / total
    val_loss, val_acc = evaluate(val_loader)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_filename = f"timesformer_tiny_best_{timestamp}_epoch{epoch+1}.pth"
        best_model_path = os.path.join(MODEL_SAVE_DIR, best_model_filename)
        torch.save(model.state_dict(), best_model_path)
        print(f"Model terbaik diperbarui! Val Acc: {val_acc*100:.2f}% disimpan di {best_model_path}")

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    print(f"Epoch {epoch+1}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
          f"Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%")

cumulative_pbar.close()

# Simpan model akhir dan grafik
final_model_path = os.path.join(MODEL_SAVE_DIR, f"timesformer_tiny_final_{timestamp}.pth")
torch.save(model.state_dict(), final_model_path)
print(f"\nModel akhir tersimpan di: {final_model_path}")

def save_plot(y_values, title, ylabel, filename):
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(y_values)+1), y_values, marker="o")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True)
    save_path = os.path.join(RESULTS_DIR, f"{filename}_{timestamp}.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Grafik '{title}' disimpan ke: {save_path}")

save_plot(train_losses, "Training Loss", "Loss", "train_loss")
save_plot(val_losses, "Validation Loss", "Loss", "val_loss")
save_plot(train_accuracies, "Training Accuracy", "Accuracy", "train_accuracy")
save_plot(val_accuracies, "Validation Accuracy", "Accuracy", "val_accuracy")

print(f"\nPelatihan selesai sepenuhnya!\n Model akhir: {final_model_path}\n Grafik hasil tersimpan di: {RESULTS_DIR}")
