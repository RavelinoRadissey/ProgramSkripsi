import importlib
import torch

REQUIRED_LIBS = [
    "torch",
    "torchvision",
    "opencv-python",
    "av",
    "facenet_pytorch",
    "transformers",
    "accelerate",
    "datasets",
    "huggingface_hub",
    "tqdm",
    "Pillow",
    "flask",
    "scikit-learn",
    "pandas",
    "timm"
]

print("🔍 Mengecek lingkungan Python...\n")

# Pemetaan nama paket -> modul Python
name_map = {
    "opencv-python": "cv2",
    "Pillow": "PIL",
    "scikit-learn": "sklearn"
}

installed = []
missing = []

for lib in REQUIRED_LIBS:
    try:
        mod_name = name_map.get(lib, lib.replace("-", "_"))
        module = importlib.import_module(mod_name)
        version = getattr(module, "__version__", "unknown")
        print(f"✅ {lib:<20} versi {version}")
        installed.append(lib)
    except ImportError:
        print(f"❌ {lib:<20} belum terpasang")
        missing.append(lib)

# GPU status
print("\n🖥️  Status GPU:")
if torch.cuda.is_available():
    print(f"✅ CUDA tersedia. GPU: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️  GPU tidak terdeteksi, menggunakan CPU.")

# Kesimpulan
if missing:
    print("\n⚠️ Beberapa library belum terpasang:")
    print(", ".join(missing))
    print(f"\n💡 Jalankan perintah berikut:\n   pip install {' '.join(missing)}")
else:
    print("\n🎉 Semua dependensi sudah lengkap! Lingkungan siap digunakan.\n")
