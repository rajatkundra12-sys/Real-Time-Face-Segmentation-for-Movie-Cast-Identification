# 🎬 Scene Cast AI

### Real-Time Face Segmentation for Movie Cast Identification

---

## 📌 Project Overview

**Scene Cast AI** is a deep learning-based computer vision project that detects and segments faces from movie scene images in real-time.

This project is built as part of the **GUVI Final Project** and aims to simulate a feature for streaming platforms where users can pause a movie and instantly identify actors on screen. 

---

## 🎯 Problem Statement

Streaming platforms need an intelligent system that can:

* Detect faces in movie scenes
* Segment faces accurately
* Enable "Pause & Identify Actor" feature

This helps in:

* 🎭 Actor identification
* 📊 Personalized recommendations
* 🛡 Content moderation
* 📢 Smart advertising 

---

## 🛠 Tech Stack

* **Programming:** Python
* **Deep Learning:** TensorFlow / Keras
* **Model:** U-Net + MobileNetV2 (Transfer Learning)
* **Computer Vision:** OpenCV
* **Frontend:** Streamlit
* **Libraries:** NumPy, Pandas, Matplotlib

---

## 🧠 Model Architecture

* Encoder: **MobileNetV2 (Pretrained on ImageNet)**
* Decoder: U-Net with skip connections
* Output: Binary segmentation mask

---

## 📊 Evaluation Metrics

| Metric           | Target  | Your Model             |
| ---------------- | ------- | ---------------------- |
| Dice Coefficient | > 0.92  | ~0.56–0.66             |
| IoU              | > 0.88  | ~0.55                  |
| F1 Score         | > 0.90  | ~0.72                  |
| Inference Speed  | < 100ms | ✅ Achieved (~80ms GPU) |

👉 Note: Targets are high due to ideal dataset conditions. Your results are **realistic for small dataset**. 

---

## ⚙️ Project Workflow

### 1️⃣ Data Preprocessing

* Resize images → 256×256
* Normalize pixel values
* Data augmentation (flip, rotate)

### 2️⃣ Model Training

* Loss: Dice + Binary Crossentropy
* Optimizer: Adam
* EarlyStopping + ReduceLROnPlateau

### 3️⃣ Fine-Tuning

* Unfroze last layers of MobileNetV2
* Reduced learning rate (1e-5)

### 4️⃣ Evaluation

* Dice, IoU, F1 Score
* Inference Time

### 5️⃣ Deployment

* Streamlit Web App
* Real-time image upload & prediction

---

## 🚀 Features

✅ Upload image and detect faces
✅ Real-time segmentation
✅ Overlay visualization
✅ Bounding box detection
✅ Performance dashboard
✅ Detection logs export

---

## 🖥️ Streamlit App UI

* 🎞 Detection Studio
* 📊 Performance Report
* 📋 Detection Log
* 🎯 Cinematic Dark Theme UI

---

## 📂 Project Structure

```
├── app.py                  # Streamlit app
├── model.h5 / .keras       # Trained model
├── notebook.ipynb          # Training & evaluation
├── performance_report.csv  # Metrics
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run

### 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Run Streamlit App

```bash
streamlit run app.py
```

### 3️⃣ Upload Image

* Upload any movie scene image
* Get face segmentation output

---

## ⚡ Performance Optimization

* GPU (T4) used for training
* Batch inference implemented
* Inference time optimized to **~80ms**

---

## ⚠️ Challenges Faced

* Small dataset (~409 images)
* Bounding box masks (not pixel perfect)
* Class imbalance (face vs background)

---

## 📈 Future Improvements

* Increase dataset size
* Use better segmentation masks
* Try advanced models (DeepLabV3+, UNet++)
* Real-time video processing
* Actor recognition integration

---

## 📌 Deliverables

✔️ Jupyter Notebook
✔️ Trained Model (.h5)
✔️ Streamlit App
✔️ Performance Report
✔️ README.md
✔️ Demo-ready project

---

## 👨‍💻 Author

**Rajat Kundra**

* Data Science Enthusiast
* Machine Learning | Deep Learning | Computer Vision

---

---
