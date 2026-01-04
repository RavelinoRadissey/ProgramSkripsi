import torch
import cv2
import numpy as np
from preprocess import extract_frames_mtcnn
from model_wrapper import load_model

# 1️⃣ Load model
model, processor = load_model()

# 2️⃣ Path video yang ingin diuji
video_path = "./uploads/test_video.mp4"

# 3️⃣ Ekstraksi wajah dan sampling frame
frames = extract_frames_mtcnn(video_path, num_frames=32)
inputs = processor(list(frames), return_tensors="pt")

# 4️⃣ Prediksi
with torch.no_grad():
    outputs = model(**inputs)
    pred = torch.argmax(outputs.logits, dim=-1).item()

label_map = {0: "original", 1: "deepfake_c23", 2: "faceswap_c40"}
print(f"🎯 Prediksi: {label_map[pred]}")
