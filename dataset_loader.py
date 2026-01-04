import os
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from preprocess import preprocess_video_for_model
import numpy as np
import random
from collections import defaultdict

# Label kelas (pastikan sesuai struktur folder dataset)
LABELS = {
    "original": 0,
    "deepfake_c23": 1,
    "faceswap_c40": 2
}

class DeepfakeDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []
        for label_name, label_idx in LABELS.items():
            folder = os.path.join(root_dir, label_name)
            if not os.path.exists(folder):
                print(f"⚠️ Folder tidak ditemukan: {folder}")
                continue
            videos = [
                os.path.join(folder, f)
                for f in os.listdir(folder)
                if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".flv", ".webm", ".m4v"))
            ]
            for v in videos:
                self.samples.append((v, label_idx))
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        video_tensor = preprocess_video_for_model(video_path)

        # Pastikan tensor minimal 4 dimensi [C, T, H, W]
        if video_tensor.ndim == 3:
            video_tensor = video_tensor.unsqueeze(0)

        return video_tensor, torch.tensor(label, dtype=torch.long)


# STRATIFIED SPLIT PER KELAS untuk membagi dataset perkelas agar seimbang
def stratified_split(dataset, train_ratio=0.7, val_ratio=0.1, full_class_id=None):
    class_indices = defaultdict(list)
    for idx, (_, label) in enumerate(dataset.samples):
        class_indices[int(label)].append(idx)

    train_idx, val_idx, test_idx = [], [], []

    for class_id, indices in class_indices.items():
        np.random.shuffle(indices)
        total = len(indices)

        if full_class_id is not None and class_id == full_class_id:
            # Gunakan seluruh data kelas ini di training
            train_idx.extend(indices)
            print(f"📢 Kelas {class_id} (full) → total {total} semua ke training set")
            continue

        n_train = int(total * train_ratio)
        n_val = int(total * val_ratio)
        n_test = total - n_train - n_val

        train_idx.extend(indices[:n_train])
        val_idx.extend(indices[n_train:n_train + n_val])
        test_idx.extend(indices[n_train + n_val:])

        print(f"📊 Kelas {class_id}: total={total}, "
            f"train={n_train}, val={n_val}, test={n_test}")

    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)
    np.random.shuffle(test_idx)

    return (
        Subset(dataset, train_idx),
        Subset(dataset, val_idx),
        Subset(dataset, test_idx)
    )

#  FUNGSI UTAMA PEMUAT DATASET
def load_dataset(root_dir, batch_size=1, train_ratio=0.7, val_ratio=0.1, max_videos=None, full_class_name=None):
    dataset = DeepfakeDataset(root_dir)

    # Batasi jumlah video jika diperlukan
    if max_videos is not None:
        dataset.samples = dataset.samples[:max_videos]
        print(f"⚙️ Dataset dibatasi menjadi {max_videos} video pertama.")

    # Dapatkan ID kelas yang ingin memakai semua data
    full_class_id = LABELS.get(full_class_name) if full_class_name else None

    # Bagi dataset secara stratified
    train_set, val_set, test_set = stratified_split(
        dataset, train_ratio, val_ratio, full_class_id=full_class_id
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    print(f"✅ Dataset dimuat: {len(dataset)} video ditemukan.")
    print(f"📊 Pembagian data: Train={len(train_set)}, Val={len(val_set)}, Test={len(test_set)}")

    return train_loader, val_loader, test_loader
