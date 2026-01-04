import os
import cv2
import numpy as np
from facenet_pytorch import MTCNN
from PIL import Image
import torch

# Konfigurasi dasar
TARGET_FRAMES = 8
TARGET_SIZE = (224, 224)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Inisialisasi detektor wajah
mtcnn = MTCNN(select_largest=True, keep_all=False, device=device)

# Ekstraksi frame dari video
def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    success, frame = cap.read()
    while success:
        frames.append(frame)
        success, frame = cap.read()
    cap.release()
    return frames

# Melakukan sampling frame
def uniform_sample_indices(n_frames, target=TARGET_FRAMES):
    if n_frames <= target:
        return list(range(n_frames)) + [n_frames - 1] * (target - n_frames)
    return [int(round(i * (n_frames - 1) / (target - 1))) for i in range(target)]

# Mendeteksi wajah dengan MTCNN
def detect_and_crop_faces(frames):
    crops = []
    for f in frames:
        img_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img_rgb)
        try:
            face = mtcnn(pil)
            if face is None:
                crops.append(None)
            else:
                face_pil = Image.fromarray((face.permute(1, 2, 0).numpy() * 255).astype('uint8'))
                crops.append(face_pil)
        except Exception as e:
            print(f"⚠️ Error MTCNN: {e}")
            crops.append(None)
    return crops

def preprocess_video_for_model(video_path):
    frames = extract_frames(video_path)
    if len(frames) == 0:
        raise ValueError("Video tidak memiliki frame.")

    indices = uniform_sample_indices(len(frames))
    sampled = [frames[i] for i in indices]
    faces = detect_and_crop_faces(sampled)

    processed = []
    for i, face in enumerate(faces):
        if face is None:
            img = Image.fromarray(cv2.cvtColor(sampled[i], cv2.COLOR_BGR2RGB))
        else:
            img = face
        img = img.resize(TARGET_SIZE)
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))  # [C,H,W]
        processed.append(arr)

    tensor = np.stack(processed, axis=0)  # [T, 3, 224, 224]
    tensor = torch.from_numpy(tensor).permute(1, 0, 2, 3)  # [3, T, 224, 224]
    return tensor

