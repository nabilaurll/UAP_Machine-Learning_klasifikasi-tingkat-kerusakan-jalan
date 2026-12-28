import base64
import io
import os
import time
import numpy as np
from PIL import Image
import tensorflow as tf
from flask import Flask, jsonify, render_template, request

from gradcam import generate_gradcam_overlay

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # Maks 10 MB

IMG_SIZE = (224, 224)

# Urutan harus sesuai alfabet folder train di Colab
CLASS_NAMES = [
    "D00_Longitudinal_Crack",
    "D10_Transverse_Crack",
    "D20_Alligator_Crack",
    "D40_Pothole",
]

PRIORITY_INFO = {
    "D40_Pothole": {
        "label": "D40 - Pothole",
        "priority": "CRITICAL PRIORITY",
        "color": "#ef4444",
        "badge_bg": "rgba(239, 68, 68, 0.16)",
        "risk": "Berisiko tinggi menyebabkan pengendara sepeda motor kehilangan keseimbangan, pecah ban, hingga kecelakaan fatal.",
        "action": "Penambalan segera (urgent patching) dan pemasangan rambu peringatan sementara."
    },
    "D20_Alligator_Crack": {
        "label": "D20 - Alligator Crack",
        "priority": "MEDIUM PRIORITY",
        "color": "#f59e0b",
        "badge_bg": "rgba(245, 158, 11, 0.16)",
        "risk": "Indikasi kerusakan struktural pada lapisan fondasi jalan yang mudah terkelupas menjadi lubang.",
        "action": "Pelapisan ulang aspal (overlay) atau perbaikan fondasi lokal terjadwal."
    },
    "D00_Longitudinal_Crack": {
        "label": "D00 - Longitudinal Crack",
        "priority": "LOW PRIORITY",
        "color": "#38bdf8",
        "badge_bg": "rgba(56, 189, 248, 0.16)",
        "risk": "Retakan memanjang tahap awal; air hujan dapat meresap ke dalam lapisan aspal jika dibiarkan.",
        "action": "Perawatan preventif penutupan celah (crack sealing) agar tidak melebar."
    },
    "D10_Transverse_Crack": {
        "label": "D10 - Transverse Crack",
        "priority": "LOW PRIORITY",
        "color": "#38bdf8",
        "badge_bg": "rgba(56, 189, 248, 0.16)",
        "risk": "Retakan melintang akibat penyusutan suhu atau beban kendaraan ringan.",
        "action": "Perawatan preventif penutupan celah (crack sealing) berkala."
    },
}

# Load kedua model saat startup
RESNET_PATH = os.path.join("models", "resnet50_cropped_finetuned.keras")
MOBILENET_PATH = os.path.join("models", "mobilenetv3_cropped_finetuned.keras")

print("Memuat model ResNet-50 & MobileNetV3-Large...")
resnet_model = tf.keras.models.load_model(RESNET_PATH, compile=False)
mobilenet_model = tf.keras.models.load_model(MOBILENET_PATH, compile=False)
print("Kedua model berhasil dimuat!")


def image_to_base64(np_rgb_uint8):
    pil_img = Image.fromarray(np_rgb_uint8)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Tidak ada file gambar yang diunggah."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Nama file kosong."}), 400

    try:
        pil_original = Image.open(file.stream).convert("RGB")
        # Resize untuk input model & tampilan visual konsisten
        pil_resized = pil_original.resize(IMG_SIZE)
        orig_uint8 = np.array(pil_resized, dtype=np.uint8)
        img_batch = np.expand_dims(orig_uint8.astype(np.float32), axis=0)

        # 1. Inferensi ResNet-50 (preprocess_input sudah ada di dalam arsitektur model)
        t0 = time.perf_counter()
        res_probs = resnet_model.predict(img_batch, verbose=0)[0]
        res_time_ms = round((time.perf_counter() - t0) * 1000, 2)
        res_idx = int(np.argmax(res_probs))
        res_class = CLASS_NAMES[res_idx]

        # 2. Inferensi MobileNetV3-Large
        t1 = time.perf_counter()
        mob_probs = mobilenet_model.predict(img_batch, verbose=0)[0]
        mob_time_ms = round((time.perf_counter() - t1) * 1000, 2)
        mob_idx = int(np.argmax(mob_probs))
        mob_class = CLASS_NAMES[mob_idx]
        
        print("ResNet probs:", {CLASS_NAMES[i]: round(float(res_probs[i])*100, 1) for i in range(4)})
        print("MobileNet probs:", {CLASS_NAMES[i]: round(float(mob_probs[i])*100, 1) for i in range(4)})

        # 3. Grad-CAM untuk kedua model (menggunakan tampilan resolusi lebih tajam 420x420 untuk display)
        display_img = np.array(pil_original.resize((420, 420)), dtype=np.uint8)
        res_gradcam = generate_gradcam_overlay(resnet_model, img_batch, display_img, class_index=res_idx)
        mob_gradcam = generate_gradcam_overlay(mobilenet_model, img_batch, display_img, class_index=mob_idx)

        # Tentukan rekomendasi utama berdasarkan prediksi ResNet-50
        rec = PRIORITY_INFO[res_class]

        return jsonify({
            "original_image": image_to_base64(display_img),
            "resnet": {
                "class_key": res_class,
                "label": PRIORITY_INFO[res_class]["label"],
                "confidence": round(float(res_probs[res_idx]) * 100, 2),
                "inference_ms": res_time_ms,
                "gradcam_image": image_to_base64(res_gradcam),
                "probs": {CLASS_NAMES[i]: round(float(res_probs[i]) * 100, 2) for i in range(len(CLASS_NAMES))}
            },
            "mobilenet": {
                "class_key": mob_class,
                "label": PRIORITY_INFO[mob_class]["label"],
                "confidence": round(float(mob_probs[mob_idx]) * 100, 2),
                "inference_ms": mob_time_ms,
                "gradcam_image": image_to_base64(mob_gradcam),
                "probs": {CLASS_NAMES[i]: round(float(mob_probs[i]) * 100, 2) for i in range(len(CLASS_NAMES))}
            },
            "recommendation": rec
        })

    except Exception as e:
        return jsonify({"error": f"Gagal memproses gambar: {str(e)}"}), 500
    
    
@app.route("/evaluasi")
def evaluasi():
    # Pastikan keempat file ini sudah dipindahkan ke folder static/
    eval_assets = {
        "confusion_matrix": "confusion_matrix_cropped.png",
        "lc_resnet": "learning_curve_resnet50.png",
        "lc_mobilenet": "learning_curve_mobilenetv3.png",
        "eda": "EDA.png",
    }
    available = {
        key: os.path.exists(os.path.join(app.static_folder, fname))
        for key, fname in eval_assets.items()
    }
    return render_template("evaluasi.html", assets=eval_assets, available=available)


if __name__ == "__main__":
    app.run(debug=True, port=5000)