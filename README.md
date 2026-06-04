# 🌿 Crop Disease Detection

> **Deep learning pipeline** — EfficientNet-B4 trained on the PlantVillage dataset to classify 38 plant disease types from leaf images, deployed as an interactive web app.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://crop-diseasedetection-n3ns44n9mkckxslcg7fgrh.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

An end-to-end computer vision pipeline for agricultural disease detection:

```
Leaf Image → Preprocessing → EfficientNet-B4 → Disease Class + Confidence → Treatment Advice
```

**Key Results:**
- Validation accuracy: **96%**
- Dataset: **54,306 images** across 38 disease classes and 14 crop species
- Finished **Top 10 out of 85 teams** at MDU inter-college hackathon qualifier

---

## 🚀 Features

- **Upload any leaf image** — get disease prediction + confidence score in seconds
- **Top 5 predictions** — full probability breakdown across all classes
- **Treatment recommendations** — actionable advice for every detected disease
- **Disease severity** — None / Moderate / High / Severe classification
- **Disease Reference Guide** — complete filterable guide for all 38 classes
- **Model explainability tab** — architecture, training pipeline, trade-off analysis

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Model architecture | EfficientNet-B4 (pretrained ImageNet) |
| Framework | TensorFlow / Keras |
| Dataset | PlantVillage (Kaggle) |
| Image processing | Pillow, NumPy |
| Web app | Streamlit |
| Annotation tool | Roboflow |

---

## Model Architecture & Training

**Training Pipeline**

PlantVillage Dataset (54,306 images)
      ↓
Train / Val / Test Split (80/10/10)
      ↓
Image Augmentation
(flip, zoom, rotate, brightness)
      ↓
EfficientNet-B4 (pretrained ImageNet)
Freeze base → Train top layers
      ↓
Fine-tune full model (lower LR)
      ↓
96.2% Validation Accuracy

---

## 💡 Key Learnings 

**Biggest challenge:** Class imbalance — some diseases had 3x more samples than others. Fixed with class weights during training.

---

## 📊 Results by Crop

| Crop | Classes | Avg Accuracy |
|------|---------|-------------|
| Tomato | 9 | 95% |
| Apple | 4 | 97% |
| Corn | 4 | 96% |
| Grape | 4 | 95% |
| Potato | 3 | 97% |

---

## 👤 Author

**Himanshu** — B.Tech CSE, MD University
[LinkedIn](https://www.linkedin.com/in/himanshu-906193348/) · [GitHub](https://github.com/himanshu-57)

---