from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import os
from werkzeug.utils import secure_filename
import torch
from model_wrapper import load_model
from preprocess import preprocess_video_for_model
import torch.nn.functional as F
import subprocess

# Konfigurasi Flask
app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "wmv", "flv", "webm", "m4v"}

# Load model TimeSformer
print("Memuat model TimeSformer...")
model, processor = load_model()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
label_map = {0: "original", 1: "deepfake_c23", 2: "faceswap_c40"}
print(f"Model berhasil dimuat di: {device}")

# Fungsi Utilitas
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# Fungsi konversi codec otomatis (ke H.264 + AAC)
def convert_to_mp4_safe(input_path):
    # Mengonversi video apapun ke format H.264 agar bisa diputar di browser.
    output_path = input_path.rsplit(".", 1)[0] + "_safe.mp4"

    try:
        print(f"🔄 Mengonversi video ke format H.264 agar bisa diputar di browser...")
        command = [
            "ffmpeg", "-y", "-i", input_path,
            "-c:v", "libx264", "-c:a", "aac", "-strict", "experimental",
            "-movflags", "+faststart",  # agar video bisa mulai diputar tanpa menunggu loading penuh
            output_path
        ]
        subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        print(f"✅ Konversi selesai: {output_path}")
        return output_path
    except Exception as e:
        print(f"⚠️ Gagal mengonversi video: {e}")
        # Jika gagal konversi, gunakan file asli
        return input_path



def predict_video(video_path):
    try:
        print(f"Memproses video: {video_path}")
        # Preprocess video menjadi tensor [3, 32, 224, 224]
        tensor = preprocess_video_for_model(video_path)
        tensor = tensor.permute(1, 0, 2, 3).unsqueeze(0).to(device)  # [1, 32, 3, 224, 224]

        # Inference
        model.eval()
        with torch.no_grad():
            outputs = model(tensor)
            probs = F.softmax(outputs.logits, dim=1)[0]
            conf_values = probs.cpu().numpy()

        # Gabungkan kelas deepfake
        fake_conf = conf_values[1] + conf_values[2]
        original_conf = conf_values[0]

        if fake_conf > original_conf:
            label = "🧠 DeepFake"
            confidence = fake_conf * 100
        else:
            label = "✅ Original"
            confidence = original_conf * 100

        result_text = f"{label} ({confidence:.2f}% keyakinan)"
        print(f"Prediksi akhir: {result_text}")
        return result_text

    except Exception as e:
        print(f"Terjadi error saat prediksi: {e}")
        return "Terjadi error saat memproses video."

# ROUTES FLASK
@app.route("/")
def index():
    # Bersihkan folder upload setiap kali halaman utama diakses
    for f in os.listdir(app.config["UPLOAD_FOLDER"]):
        try:
            os.remove(os.path.join(app.config["UPLOAD_FOLDER"], f))
        except:
            pass
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return "Tidak ada file di request", 400

    file = request.files["file"]
    if file.filename == "":
        return "Tidak ada file yang dipilih", 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)
        print(f"📂 File diunggah: {filename}")

        # Jalankan prediksi
        predicted_label = predict_video(filepath)

        return render_template("index.html", result=predicted_label, filename=filename)
    else:
        return "Format file tidak didukung", 400


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    # Menampilkan file yang diupload
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


# Jalankan aplikasi Flask
if __name__ == "__main__":
    app.run(debug=True)
