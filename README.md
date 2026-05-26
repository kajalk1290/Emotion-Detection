# 😊 EmotionAI — Facial Emotion Recognition System
### CNN-based Web Application with Flask + Real-time Training Dashboard

> Detects 7 emotions: **Angry 😠 · Disgust 🤢 · Fear 😨 · Happy 😊 · Neutral 😐 · Sad 😢 · Surprise 😲**

---

## Project Files (Clean)

```
emotion_detection/
├── app.py                  ← Flask web application (START HERE)
├── model.py                ← CNN architecture (Full + Lite)
├── data_preprocessing.py   ← Dataset loading & augmentation
├── train.py                ← CLI training script
├── evaluate.py             ← CLI evaluation script
├── realtime_detection.py   ← Standalone webcam detection (OpenCV)
├── requirements.txt        ← Python dependencies
├── templates/
│   └── index.html          ← Web UI
└── fer2013/                ← Dataset (download separately)
    ├── train/
    └── test/
```

> ❌ **Removed** (useless): `tempCodeRunnerFile.python`, `tempCodeRunnerFile.bat`, `quick_start.bat`, `train_and_eval.bat`

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download FER-2013 dataset
```bash
# From Kaggle: https://www.kaggle.com/datasets/msambare/fer2013
kaggle datasets download -d msambare/fer2013
unzip fer2013.zip -d fer2013
```

### 3. Launch the web app
```bash
python app.py
```
Open → **http://localhost:5000**

---

## Web Interface Features

| Tab | Feature |
|-----|---------|
| 🔍 **Predict** | Upload any image → get emotion with confidence bars |
| 🧠 **Train** | Configure & launch training with live chart updates |
| 📊 **Evaluate** | Full metrics: accuracy, F1, confusion matrix, per-class stats |
| 📷 **Webcam** | Live camera → snap frame → instant emotion detection |

---

## CLI Usage (Alternative)

```bash
# Train
python train.py --epochs 70
python train.py --epochs 50 --lite    # Lite model (faster)

# Evaluate
python evaluate.py --model outputs/emotion_cnn.keras

# Realtime webcam (OpenCV window)
python realtime_detection.py
```

---

## Architecture

### Full CNN (~3.5M params) — Best accuracy
```
Block 1: Conv64×2 → MaxPool → Dropout(0.25)
Block 2: Conv128×2 → MaxPool → Dropout(0.25)
Block 3: ResBlock(256) → MaxPool → Dropout(0.30)
Block 4: ResBlock(512) → MaxPool → Dropout(0.30)
→ GlobalAvgPool → Dense(512) → Dense(256) → Dense(7)
```

### Lite CNN (~400K params) — Real-time optimised
Uses depthwise-separable convolutions. ~5× faster.

---

## Expected Performance (FER-2013)

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Full CNN | 65–70% | ~0.63 |
| Lite CNN | 60–65% | ~0.58 |

> Human-level performance on FER-2013 ≈ 65%

---

## License
MIT
