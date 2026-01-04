# model_wrapper.py
import os
import torch
import torch.nn.functional as F
from transformers import TimesformerConfig, TimesformerForVideoClassification

# Path default ke model
MODEL_PATH = "./models/timesformer_final_20251109_230736.pth"
NUM_LABELS = 3

def _interpolate_position_embeddings(state_dict, model_state_dict, key_name="timesformer.embeddings.position_embeddings"):
    if key_name not in state_dict or key_name not in model_state_dict:
        return state_dict

    old = state_dict[key_name]
    new = model_state_dict[key_name]

    if old.shape == new.shape:
        return state_dict

    print(f"🔧 Interpolating position embeddings: {old.shape} -> {new.shape}")

    # Biasanya token CLS ada 1
    num_extra_tokens = 1
    old_tokens = old[:, :num_extra_tokens]
    old_grid = old[:, num_extra_tokens:]

    old_size = int((old_grid.shape[1]) ** 0.5)
    new_size = int((new.shape[1] - num_extra_tokens) ** 0.5)

    # reshape (1, L, D) -> (1, D, H, W) for interpolation
    old_grid = old_grid.reshape(1, old_size, old_size, -1).permute(0, 3, 1, 2)  # (1, D, H, W)
    new_grid = F.interpolate(old_grid, size=(new_size, new_size), mode="bilinear")
    new_grid = new_grid.permute(0, 2, 3, 1).reshape(1, new_size * new_size, -1)

    new_pos = torch.cat((old_tokens, new_grid), dim=1)
    state_dict[key_name] = new_pos
    return state_dict


def load_model(
    model_path: str = MODEL_PATH,
    num_labels: int = NUM_LABELS,
    num_frames: int = 8,
    image_size: int = 224,
    device: torch.device = None,
):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 load_model: device = {device}, num_frames = {num_frames}, image_size = {image_size}")

    # Buat konfigurasi yang sesuai dengan hasil training
    config = TimesformerConfig(
        num_labels=num_labels,
        num_frames=num_frames,
        image_size=image_size,
        attention_type="divided_space_time",
    )

    # Buat model dari konfigurasi
    model = TimesformerForVideoClassification(config)

    # Pindah ke device
    model.to(device)

    # Jika ada checkpoint lokal, coba load dengan penyesuaian
    if model_path and os.path.exists(model_path):
        print(f"🔄 Menemukan checkpoint local, memuat dari: {model_path}")
        checkpoint = torch.load(model_path, map_location=device)

        # mecoba deteksi format checkpoint
        if isinstance(checkpoint, dict):
            # coba ambil key yang umum
            possible_keys = ["state_dict", "model_state_dict", "checkpoint", "params"]
            sd = None
            for k in possible_keys:
                if k in checkpoint and isinstance(checkpoint[k], dict):
                    sd = checkpoint[k]
                    break
            if sd is None:
                # jika dict tapi langsung mapping param->tensor biasanya itu sendiri state_dict
                sd = {k: v for k, v in checkpoint.items() if isinstance(v, torch.Tensor)}
            state_dict = sd
        else:
            # kalau checkpoint langsung state_dict
            state_dict = checkpoint

        # Interpolasi bila perlu
        state_dict = _interpolate_position_embeddings(state_dict, model.state_dict())

        # Load matching keys only
        model_state = model.state_dict()
        matched = {}
        for k, v in state_dict.items():
            if k in model_state and v.shape == model_state[k].shape:
                matched[k] = v
            else:
                pass # skip unmatched

        model_state.update(matched)
        model.load_state_dict(model_state)
        print(f"Loaded {len(matched)}/{len(model_state)} parameters from checkpoint.")
    else:
        print("Tidak menemukan checkpoint lokal. Model akan menggunakan bobot inisialisasi acak.")

    model.eval()
    return model, device


def predict_from_tensor(model, video_tensor, device=None, to_label_map=None):
    if device is None:
        device = next(model.parameters()).device

    model = model.to(device)
    video_tensor = video_tensor.to(device)

    with torch.no_grad():
        outputs = model(pixel_values=video_tensor)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
        pred = torch.argmax(probs, dim=-1).cpu().numpy()
        probs_np = probs.cpu().numpy()

    if to_label_map:
        label = to_label_map.get(int(pred[0]), str(int(pred[0])))
        return label, probs_np[0]
    return int(pred[0]), probs_np[0]


def save_model(model, path):
    dirp = os.path.dirname(path)
    if dirp:
        os.makedirs(dirp, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Model saved to: {path}")
