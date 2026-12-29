# 🛣️ RoadSense AI — Road Surface Damage Audit System

**Deep Learning-Based Road Damage Classification & Grad-CAM Interpretability**

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Error Analysis](#-error-analysis)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [Contributors](#-contributors)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview

This project implements a web-based road surface damage audit and repair prioritization system using deep learning to classify road damage into four primary classes from the **RDD2022** dataset: **D00 (Longitudinal Crack)**, **D10 (Transverse Crack)**, **D20 (Alligator Crack)**, and **D40 (Pothole)**. The system compares two neural network architectures (**ResNet-50** and **MobileNetV3-Large**) side-by-side and integrates **Grad-CAM** heatmaps to visualize the exact road regions driving each prediction, supporting motorcycle and road user safety.

### 🎓 Academic Context

- **Course:** Machine Learning - Semester 7
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Assignment (UAP)

### 🌟 Project Highlights

- ✅ Dual-model comparison (**ResNet-50** vs **MobileNetV3-Large**)
- ✅ Interactive **Grad-CAM** heatmap comparison slider
- ✅ Automated repair priority recommendations (_Low_, _Medium_, _Critical_)
- ✅ Dedicated `/evaluasi` dashboard (Confusion Matrix, Learning Curves, & EDA)
- ✅ Real-time inference via Flask web interface
- ✅ Detailed per-class performance metrics

---

## 📊 Dataset

### Dataset Information

- **Source:** RDD2022 (Road Damage Detection 2022)
- **Total Samples:** 10,000 images (balanced across 4 classes)
- **Classes:** 4 road damage types (`D00`, `D10`, `D20`, `D40`)
- **Split Ratio:** 70% Train / 15% Validation / 15% Test
- **Test Set Size:** 1,500 images (375 samples per class)

### Class Distribution

| Class Code | Damage Type        |  Priority Level   | Test Samples |
| :--------- | :----------------- | :---------------: | :----------: |
| **D00**    | Longitudinal Crack |   Low Priority    |     375      |
| **D10**    | Transverse Crack   |   Low Priority    |     375      |
| **D20**    | Alligator Crack    |  Medium Priority  |     375      |
| **D40**    | Pothole            | Critical Priority |     375      |
| **Total**  | —                  |         —         |  **1,500**   |

### 📈 Data Split Visualization

```text
Train (70%)       ███████████████████████████████████
Validation (15%)  ███████
Test (15%)        ███████
```

### Explorative Data Analysis (EDA)

![EDA RDD2022](static/EDA.png)

---

## 🏗️ Models Architecture

### 1️⃣ ResNet-50 (Residual Network)

**Architecture Overview:**

```text
Input (Image)
    ↓
ResNet-50 Preprocess Input
    ↓
ResNet-50 (ImageNet Pretrained)
    ↓
GlobalAveragePooling2D
    ↓
BatchNormalization → Dropout(0.4)
    ↓
Dense(4, softmax)
```

**Transfer Learning Strategy:**

- **Stage 1:** Train custom classifier head (frozen base) — Adam (`lr=1e-3`)
- **Stage 2:** Fine-tune last 40 layers — Adam (`lr=1e-5`) with `EarlyStopping` & `ReduceLROnPlateau`
- **Model Size:** ~96.65 MB

**Preprocessing:**

- Uses ResNet-50-specific preprocessing (`preprocess_input`)
- Mean subtraction and scaling based on ImageNet statistics

### 2️⃣ MobileNetV3-Large (Efficient Mobile Architecture)

**Architecture Overview:**

```text
Input (Image)
    ↓
MobileNetV3 Preprocess Input
    ↓
MobileNetV3-Large (ImageNet Pretrained)
    ↓
GlobalAveragePooling2D
    ↓
BatchNormalization → Dropout(0.4)
    ↓
Dense(4, softmax)
```

**Transfer Learning Strategy:**

- **Stage 1:** Train custom classifier head (frozen base) — Adam (`lr=1e-3`)
- **Stage 2:** Fine-tune last 40 layers — Adam (`lr=1e-5`) with `EarlyStopping` & `ReduceLROnPlateau`
- **Model Size:** ~14.94 MB

**Key Advantages:**

- Lightweight and efficient
- Suitable for mobile/edge deployment
- Faster inference time compared to ResNet-50

---

## 📊 Performance Comparison

### 🏆 Overall Accuracy Comparison (Test Set — 1,500 Images)

| Model                 | Test Accuracy | Macro F1-Score | Recall (D40 Pothole) |  Model Size   | Avg. Inference Time |
| :-------------------- | :-----------: | :------------: | :------------------: | :-----------: | :-----------------: |
| **ResNet-50**         |  **85.93%**   |   **85.81%**   | **90.67%** (340/375) |   ~96.65 MB   |    ~17.12 ms/img    |
| **MobileNetV3-Large** |    82.87%     |     82.77%     |   87.73% (329/375)   | **~14.94 MB** |  **~6.58 ms/img**   |

### 📈 Performance Visualization

```text
Test Accuracy
ResNet-50          ███████████████████████████████████████████  85.93%
MobileNetV3-Large  █████████████████████████████████████████    82.87%

Recall D40 (Pothole)
ResNet-50          █████████████████████████████████████████████ 90.67%
MobileNetV3-Large  ███████████████████████████████████████████   87.73%
```

### 💻 Learning Curve Visualization

|                            ResNet-50                            |                             MobileNetV3-Large                              |
| :-------------------------------------------------------------: | :------------------------------------------------------------------------: |
| ![Learning Curve ResNet-50](static/learning_curve_resnet50.png) | ![Learning Curve MobileNetV3-Large](static/learning_curve_mobilenetv3.png) |

---

## 🔍 Error Analysis

### Confusion Matrix Visualization

![Confusion Matrix Comparison](static/confusion_matrix_cropped.png)

### Key Insights

1. **ResNet-50 (Best Overall Accuracy)** correctly classified **1,289 / 1,500** test images (**85.93%**), outperforming MobileNetV3-Large (**1,243 / 1,500**, **82.87%**) by **+3.06%**.
2. **D40 (Pothole) Detection:** ResNet-50 achieved **90.67% recall** (340/375), which is crucial for minimizing missed high-risk road hazards.
3. **Efficiency Trade-off:** MobileNetV3-Large is approximately **6.5× smaller** (~14.94 MB vs ~96.65 MB) and significantly faster per image, making it ideal for mobile or edge deployment.
4. **Single-Label Limitation:** When two damage types co-occur in a single road image (e.g., a pothole surrounded by alligator cracking), single-label classifiers may assign the image to the visually dominant texture.

### Strengths & Weaknesses

| Model                 | ✅ Strengths                                                                         | ⚠️ Weaknesses                                   | 💡 Best Use Case                                  |
| :-------------------- | :----------------------------------------------------------------------------------- | :---------------------------------------------- | :------------------------------------------------ |
| **ResNet-50**         | Highest accuracy (85.93%), best Macro F1 (85.81%), strongest Pothole recall (90.67%) | Larger model size (~96.65 MB), slower inference | Server-side road audit where accuracy is priority |
| **MobileNetV3-Large** | Lightweight (~14.94 MB), fast inference (~6.58 ms/img)                               | Lower overall accuracy (82.87%)                 | Mobile apps, edge devices, real-time scanning     |

---

## 🎨 Key Features

- **🖼️ Single Image Road Audit:** Upload any road surface photo (JPG/PNG, max 10 MB) and get simultaneous predictions from ResNet-50 and MobileNetV3-Large.
- **🔥 Interactive Grad-CAM Slider:** Slide to compare the original road image against Grad-CAM activation heatmaps, and toggle between ResNet-50 and MobileNetV3-Large views.
- **🚨 Automated Repair Prioritization:** Automatically maps predicted damage classes to risk descriptions and recommended repair actions (_Critical_, _Medium_, or _Low Priority_).
- **📈 Evaluation Dashboard (`/evaluasi`):** Dedicated page showcasing summary metrics, Confusion Matrix, Learning Curves, and EDA charts.

---

## 🚀 Installation

### Prerequisites

- Python 3.9 or higher
- `pip` package manager
- 4GB+ RAM recommended

### Step 1: Clone Repository

```bash
git clone https://github.com/nabilaurll/UAP_Machine-Learning_klasifikasi-tingkat-kerusakan-jalan.git
cd roadsense-ai
```

### Step 2: Create Virtual Environment & Install Dependencies

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Step 3: Verify Model & Static Files

Ensure your trained `.keras` models are placed in `models/` and evaluation images are placed in `static/`.

---

## 💻 Usage

### Running Locally

```bash
python app.py
```

Open your browser and navigate to:

- **Main Dashboard (Detection & Grad-CAM):** `[http://127.0.0.1:5000/](http://127.0.0.1:5000/)`
- **Evaluation Dashboard:** `[http://127.0.0.1:5000/evaluasi](http://127.0.0.1:5000/evaluasi)`

---

## 🌐 Live Demo

- **Local Development:** `[http://127.0.0.1:5000/](http://127.0.0.1:5000/)`
- **Deployed Web Application:** '[https://roadsanse-ai.streamlit.app/]'

### Demo Features

- ✅ Both ResNet-50 and MobileNetV3-Large available
- ✅ Single image road surface audit
- ✅ Interactive Grad-CAM heatmap comparison slider
- ✅ Real-time repair priority recommendation
- ✅ Dedicated `/evaluasi` metrics dashboard

---

## 📁 Project Structure

```text
roadsense-ai/
│
├── app.py                              # Main Flask backend
├── gradcam.py                          # Grad-CAM heatmap generator
├── models/                             # Trained Keras models
│   ├── resnet50_model.keras            # ResNet-50 trained model
│   └── mobilenetv3_model.keras         # MobileNetV3-Large trained model
│
├── static/                             # Static evaluation charts
│   ├── confusion_matrix_cropped.png
│   ├── EDA.png
│   ├── learning_curve_mobilenetv3.png
│   └── learning_curve_resnet50.png
│
├── templates/                          # HTML templates
│   ├── index.html                      # Main dashboard & Grad-CAM slider
│   └── evaluasi.html                   # Evaluation metrics & charts
│
├── requirements.txt                    # Python dependencies
└── README.md                           # Project documentation
```

---

## 🛠️ Technologies Used

- **Deep Learning:** TensorFlow, Keras
- **Web Backend:** Flask
- **Frontend & Charts:** HTML5, CSS3, JavaScript, Chart.js
- **Image Processing:** OpenCV, Pillow, NumPy

---

## 📈 Future Improvements

- **Object Detection Integration:** Upgrade from single-label classification to bounding-box detection (e.g., YOLO) to detect multiple damage types in one frame.
- **Real-Time Video Stream:** Support dashcam video upload or live camera feed for continuous road auditing.
- **Edge Deployment:** Convert MobileNetV3-Large to TensorFlow Lite for mobile/edge devices.
- **GPS Tagging:** Attach geolocation metadata to map road damage locations interactively.

---

## 📚 References

- **Dataset:** Arya, D., et al. (2022). _RDD2022: A Multi-National Image Dataset for Automatic Road Damage Detection_.

---

## 👥 Contributors

- **Nabila Aurellya Putri** — Lead Developer & ML Engineer
  - Model training and optimization
  - Flask web application & Grad-CAM integration
  - Documentation
  - GitHub: [@nabilaurll](https://github.com/nabilaurll)

---

## 📊 Quick Stats

| Metric                 |                 Value                 |
| :--------------------- | :-----------------------------------: |
| 🎯 Best Accuracy       |        **85.93%** (ResNet-50)         |
| 📦 Models Trained      | **2** (ResNet-50 & MobileNetV3-Large) |
| 🛣️ Damage Classes      |  **4** (`D00`, `D10`, `D20`, `D40`)   |
| 📸 Test Images         |        **1,500** (375 / class)        |
| ⚡ Fastest Inference   | **~6.58 ms/img** (MobileNetV3-Large)  |
| 🏆 Best Macro F1-Score |        **85.81%** (ResNet-50)         |

---
