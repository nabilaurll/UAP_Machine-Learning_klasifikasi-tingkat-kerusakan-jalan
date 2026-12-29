import os
import time
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.cm as cm



# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(
    page_title="RoadSense AI — Audit Kerusakan Jalan",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================================
# CUSTOM CSS (TEMA EDITORIAL KREM + TERAKOTA + SLATE)
# ==========================================================
st.markdown(
    """
    <style>
      header[data-testid="stHeader"] {
        background-color: #f5f3ee;
      }
      .stApp {
        background-color: #f5f3ee;
        color: #1e242b;
      }
      .block-container {
        max-width: 1180px;
        padding-top: 4.5rem;
        padding-bottom: 3rem;
      }
      h1, h2, h3, h4, p, span, label {
        color: #1e242b;
      }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border: 1px solid #e5e1d8 !important;
        border-radius: 18px !important;
        padding: 18px 22px !important;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
      }
      .eyebrow {
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.9px;
        text-transform: uppercase;
        color: #c85a32;
        margin-bottom: 6px;
      }
      .hero-title {
        font-size: 42px;
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -0.8px;
        margin-bottom: 12px;
        color: #1e242b;
      }
      .hero-title span {
        color: #c85a32;
      }
      .hero-sub {
        font-size: 15px;
        color: #5f6b7a;
        line-height: 1.6;
        margin-bottom: 20px;
      }
      .stat-strip {
        display: flex;
        gap: 28px;
        padding-top: 16px;
        border-top: 1px solid #e5e1d8;
        flex-wrap: wrap;
      }
      .stat-strip strong {
        display: block;
        font-size: 20px;
        font-weight: 800;
        color: #1e242b;
      }
      .stat-strip small {
        color: #5f6b7a;
        font-size: 12px;
      }
      .rec-box {
        background: #ffffff;
        border: 1px solid #e5e1d8;
        border-radius: 16px;
        padding: 16px 20px;
        margin-top: 14px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
      }
      .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.4px;
        margin-bottom: 8px;
      }
      .badge-low { background: #ecfdf5; color: #059669; }
      .badge-med { background: #fffbeb; color: #d97706; }
      .badge-crit { background: #fef2f2; color: #dc2626; }

      /* Tombol utama */
      .stButton > button {
        background-color: #c85a32 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 999px !important;
        padding: 10px 22px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
      }
      .stButton > button:hover {
        background-color: #a84725 !important;
        color: #ffffff !important;
      }
      .stButton > button:disabled {
        background-color: #d6c8be !important;
        color: #ffffff !important;
        opacity: 1 !important;
      }

      /* Tab Navigasi */
      div[data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: none !important;
      }
      button[data-baseweb="tab"] {
        background-color: #ffffff !important;
        border: 1px solid #e5e1d8 !important;
        border-radius: 999px !important;
        padding: 6px 18px !important;
        font-weight: 600 !important;
        color: #1e242b !important;
      }
      button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #334155 !important;
        border-color: #334155 !important;
        color: #ffffff !important;
      }
      button[data-baseweb="tab"][aria-selected="true"] p {
        color: #ffffff !important;
      }
      div[data-baseweb="tab-highlight"] {
        display: none !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================================
# KONSTANTA, PATH ABSOLUT & MAPPING KELAS
# ==========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESNET_PATH = os.path.join(BASE_DIR, "models", "resnet50_cropped_finetuned.keras")
MOBILENET_PATH = os.path.join(BASE_DIR, "models", "mobilenetv3_cropped_finetuned.keras")
IMG_SIZE = (224, 224)  # Sesuaikan jika saat training menggunakan 299 atau 320

CLASS_NAMES = [
    "D00_Longitudinal_Crack",
    "D10_Transverse_Crack",
    "D20_Alligator_Crack",
    "D40_Pothole",
]

RECOMMENDATIONS = {
    "D00_Longitudinal_Crack": {
        "priority": "LOW PRIORITY",
        "badge_class": "badge-low",
        "risk": "Retak memanjang tahap awal, risiko kecelakaan relatif rendah.",
        "action": "Lakukan perawatan crack sealing preventif agar tidak meluas.",
    },
    "D10_Transverse_Crack": {
        "priority": "LOW PRIORITY",
        "badge_class": "badge-low",
        "risk": "Retak melintang ringan akibat perubahan suhu/penyusutan aspal.",
        "action": "Penutupan celah ringan secara berkala untuk mencegah rembesan air.",
    },
    "D20_Alligator_Crack": {
        "priority": "MEDIUM PRIORITY",
        "badge_class": "badge-med",
        "risk": "Indikasi kerusakan struktur fondasi aspal, berpotensi berkembang menjadi lubang.",
        "action": "Jadwalkan perbaikan sedang atau pelapisan ulang (overlay).",
    },
    "D40_Pothole": {
        "priority": "CRITICAL PRIORITY",
        "badge_class": "badge-crit",
        "risk": "Lubang terbuka sangat berbahaya bagi pengendara roda dua.",
        "action": "Segera lakukan penambalan darurat untuk mencegah kecelakaan.",
    },
}


def static_path(filename: str) -> str:
    return os.path.join(BASE_DIR, "static", filename)


@st.cache_resource
def load_models():
    errors = []
    resnet = mobilenet = None

    if os.path.exists(RESNET_PATH):
        try:
            resnet = tf.keras.models.load_model(RESNET_PATH, compile=False)
        except Exception as e:
            errors.append(f"ResNet-50 gagal dimuat: {e}")
    else:
        errors.append(f"File tidak ditemukan: {RESNET_PATH}")

    if os.path.exists(MOBILENET_PATH):
        try:
            mobilenet = tf.keras.models.load_model(MOBILENET_PATH, compile=False)
        except Exception as e:
            errors.append(f"MobileNetV3-Large gagal dimuat: {e}")
    else:
        errors.append(f"File tidak ditemukan: {MOBILENET_PATH}")

    return resnet, mobilenet, errors


def get_last_conv_layer_name(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None


def make_gradcam_overlay(model, img_array, orig_pil, alpha=0.45):
    try:
        last_conv = get_last_conv_layer_name(model)
        if not last_conv:
            return orig_pil
        grad_model = tf.keras.models.Model(
            [model.inputs], [model.get_layer(last_conv).output, model.output]
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            pred_index = tf.argmax(predictions[0])
            class_channel = predictions[:, pred_index]

        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()

        jet = cm.get_cmap("jet")
        jet_colors = jet(np.arange(256))[:, :3]
        jet_heatmap = jet_colors[np.uint8(255 * heatmap)]
        jet_heatmap = Image.fromarray(np.uint8(jet_heatmap * 255)).resize(orig_pil.size)
        jet_arr = np.array(jet_heatmap, dtype=np.float32)
        orig_arr = np.array(orig_pil.convert("RGB"), dtype=np.float32)

        superimposed = jet_arr * alpha + orig_arr * (1 - alpha)
        return Image.fromarray(np.uint8(np.clip(superimposed, 0, 255)))
    except Exception:
        return orig_pil


def predict_single(model, pil_img, preprocess_fn):
    resized = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)
    arr = preprocess_fn(arr)

    t0 = time.perf_counter()
    preds = model.predict(arr, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    idx = int(np.argmax(preds))
    label = CLASS_NAMES[idx]
    conf = float(preds[idx] * 100)
    gradcam = make_gradcam_overlay(model, arr, pil_img)
    return label, conf, elapsed_ms, gradcam


# ==========================================================
# ASYMMETRIC SPLIT HERO
# ==========================================================
col_l, col_r = st.columns([1.1, 1], gap="large")

with col_l:
    st.markdown('<div class="eyebrow">UMM Informatics Lab · RDD2022</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-title">Audit Permukaan Jalan Berbasis <span>Computer Vision</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-sub">Identifikasi otomatis 4 jenis kerusakan aspal menggunakan '
        '<b>ResNet-50</b> dan <b>MobileNetV3-Large</b>, dilengkapi visualisasi '
        '<b>Grad-CAM</b> untuk mendukung prioritas perbaikan jalan.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="stat-strip">
          <div><strong>85.93%</strong><small>Akurasi ResNet-50</small></div>
          <div><strong>10.000</strong><small>Total Dataset RDD2022</small></div>
          <div><strong>Grad-CAM</strong><small>Explainable AI (XAI)</small></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_r:
    g1, g2 = st.columns(2)
    samples = [
        (static_path("d00.jpg"), "D00 · Longitudinal"),
        (static_path("d10.jpg"), "D10 · Transverse"),
        (static_path("d20.jpg"), "D20 · Alligator"),
        (static_path("d40.jpg"), "D40 · Pothole"),
    ]
    for i, (path, cap) in enumerate(samples):
        target = g1 if i % 2 == 0 else g2
        with target:
            if os.path.exists(path):
                st.image(path, caption=cap, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================================
# NAVIGASI TAB UTAMA
# ==========================================================
tab_audit, tab_kelas, tab_eval = st.tabs(
    ["🔍 Live Audit & Grad-CAM", "🗂️ Kelas Kerusakan", "📊 Evaluasi Model"]
)

# ---------- TAB 1: LIVE AUDIT ----------
with tab_audit:
    resnet_model, mobilenet_model, model_errors = load_models()
    if model_errors:
        for err in model_errors:
            st.error(err)

    up_col, res_col = st.columns([1, 1.2], gap="large")
    with up_col:
        with st.container(border=True):
            st.subheader("Unggah Foto Jalan")
            uploaded = st.file_uploader(
                "Pilih gambar permukaan jalan (JPG / PNG)", type=["jpg", "jpeg", "png"]
            )
            run_btn = st.button(
                "Mulai Audit AI & Grad-CAM",
                use_container_width=True,
                disabled=uploaded is None,
            )

    # Kalau tombol diklik, jalankan prediksi & simpan ke session_state
    if uploaded is not None and run_btn:
        pil_img = Image.open(uploaded)
        if resnet_model is not None and mobilenet_model is not None:
            with st.spinner("Menganalisis dengan ResNet-50 & MobileNetV3-Large..."):
                r_lbl, r_conf, r_ms, r_cam = predict_single(
                    resnet_model, pil_img, tf.keras.applications.resnet50.preprocess_input
                )
                m_lbl, m_conf, m_ms, m_cam = predict_single(
                    mobilenet_model, pil_img, tf.keras.applications.mobilenet_v3.preprocess_input
                )
            st.session_state["audit_result"] = {
                "filename": uploaded.name,
                "pil_img": pil_img,
                "r_lbl": r_lbl, "r_conf": r_conf, "r_ms": r_ms, "r_cam": r_cam,
                "m_lbl": m_lbl, "m_conf": m_conf, "m_ms": m_ms, "m_cam": m_cam,
            }

    # Kalau user menghapus / mengganti file, bersihkan hasil lama
    if uploaded is None:
        st.session_state.pop("audit_result", None)

    with res_col:
        res = st.session_state.get("audit_result")
        if res is not None and uploaded is not None and res["filename"] == uploaded.name:
            with st.container(border=True):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**ResNet-50 (Akurat)**")
                    st.metric(res["r_lbl"].replace("_", " "), f"{res['r_conf']:.2f}%", f"{res['r_ms']:.1f} ms")
                with c2:
                    st.markdown("**MobileNetV3-Large (Cepat)**")
                    st.metric(res["m_lbl"].replace("_", " "), f"{res['m_conf']:.2f}%", f"{res['m_ms']:.1f} ms")

                cam_choice = st.radio(
                    "Tampilkan Grad-CAM:", ["ResNet-50", "MobileNetV3-Large"], horizontal=True
                )
                show_cam = res["r_cam"] if cam_choice == "ResNet-50" else res["m_cam"]
                i1, i2 = st.columns(2)
                with i1:
                    st.image(res["pil_img"], caption="Foto Asli", use_container_width=True)
                with i2:
                    st.image(show_cam, caption=f"Grad-CAM — {cam_choice}", use_container_width=True)

            rec = RECOMMENDATIONS[res["r_lbl"]]
            st.markdown(
                f"""
                <div class="rec-box">
                  <span class="badge {rec['badge_class']}">{rec['priority']}</span>
                  <p style="margin:4px 0;"><b>Risiko:</b> {rec['risk']}</p>
                  <p style="margin:0;"><b>Tindakan:</b> {rec['action']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info(
                "Unggah foto permukaan jalan di sebelah kiri lalu klik **Mulai Audit AI & Grad-CAM**."
            )

# ---------- TAB 2: KELAS KERUSAKAN ----------
with tab_kelas:
    st.subheader("4 Kelas Kerusakan Jalan (RDD2022)")
    info_kelas = [
        (static_path("d00.jpg"), "D00 — Longitudinal Crack", "LOW PRIORITY", "badge-low",
         "Retak memanjang searah lajur kendaraan pada tahap awal. Disarankan perawatan crack sealing preventif."),
        (static_path("d10.jpg"), "D10 — Transverse Crack", "LOW PRIORITY", "badge-low",
         "Retak melintang tegak lurus arah jalan akibat perubahan suhu atau penyusutan aspal."),
        (static_path("d20.jpg"), "D20 — Alligator Crack", "MEDIUM PRIORITY", "badge-med",
         "Pola retak saling terhubung menyerupai kulit buaya. Indikasi kerusakan fondasi aspal, perlu overlay."),
        (static_path("d40.jpg"), "D40 — Pothole", "CRITICAL PRIORITY", "badge-crit",
         "Lubang terbuka yang berisiko tinggi bagi pengendara roda dua. Memerlukan penambalan darurat segera."),
    ]
    k1, k2 = st.columns(2)
    for idx, (img_p, title, prio, bcls, desc) in enumerate(info_kelas):
        col = k1 if idx % 2 == 0 else k2
        with col:
            with st.container(border=True):
                if os.path.exists(img_p):
                    st.image(img_p, use_container_width=True)
                st.markdown(f'<span class="badge {bcls}">{prio}</span>', unsafe_allow_html=True)
                st.markdown(f"#### {title}")
                st.caption(desc)

# ---------- TAB 3: EVALUASI MODEL ----------
with tab_eval:
    m1, m2 = st.columns(2)
    with m1:
        with st.container(border=True):
            st.markdown("#### ResNet-50 — *Best Accuracy*")
            r1, r2, r3 = st.columns(3)
            r1.metric("Test Acc", "85.93%")
            r2.metric("Macro F1", "85.81%")
            
    with m2:
        with st.container(border=True):
            st.markdown("#### MobileNetV3-Large — *Lightweight*")
            c1, c2, c3 = st.columns(3)
            c1.metric("Test Acc", "82.87%")
            c2.metric("Macro F1", "82.77%")
            

    with st.container(border=True):
        st.subheader("Perbandingan Performa Model")
        labels = ["Accuracy (%)", "Macro F1 (%)", "Recall Pothole (%)", "Waktu (ms/gbr)", "Ukuran (MB)"]
        resnet_vals = [85.93, 85.81, 90.67, 17.12, 96.65]
        mobilenet_vals = [82.87, 82.77, 87.73, 6.58, 14.94]

        x = np.arange(len(labels))
        w = 0.36
        fig, ax = plt.subplots(figsize=(9, 3.8))
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        ax.bar(x - w / 2, resnet_vals, w, label="ResNet-50", color="#334155")
        ax.bar(x + w / 2, mobilenet_vals, w, label="MobileNetV3-Large", color="#c85a32")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 110)
        ax.grid(axis="y", color="#e5e1d8", linestyle="--", linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
        )
        plt.tight_layout()
        st.pyplot(fig)

    cm_path = static_path("confusion_matrix_cropped.png")
    if os.path.exists(cm_path):
        with st.container(border=True):
            st.subheader("Confusion Matrix")
            st.image(cm_path, use_container_width=True)

    lc_candidates = [
        ("ResNet-50 — Accuracy & Loss", static_path("learning_curve_resnet50.png")),
        ("MobileNetV3-Large — Accuracy & Loss", static_path("learning_curve_mobilenetv3.png")),
    ]
    existing_lc = [(title, p) for title, p in lc_candidates if os.path.exists(p)]
    if existing_lc:
        with st.container(border=True):
            st.subheader("Kurva Akurasi & Loss (Training vs Validation)")
            lc_cols = st.columns(len(existing_lc))
            for col, (title, p) in zip(lc_cols, existing_lc):
                with col:
                    st.caption(title)
                    st.image(p, use_container_width=True)

    eda_path = static_path("EDA.png")
    if os.path.exists(eda_path):
        with st.container(border=True):
            st.subheader("Exploratory Data Analysis (EDA)")
            st.image(eda_path, use_container_width=True)

st.markdown(
    '<p style="text-align:center;color:#5f6b7a;font-size:12.5px;margin-top:24px;">'
    'RoadSense AI · UAP Machine Learning · Universitas Muhammadiyah Malang</p>',
    unsafe_allow_html=True,
)