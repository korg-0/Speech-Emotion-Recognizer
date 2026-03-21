---
title: Speech Emotion Recognizer
emoji: 🎙️
colorFrom: sky
colorTo: indigo
sdk: gradio
sdk_version: "4.0.0"
app_file: app.py
pinned: false
---

# 🎙️ Speech Emotion Recognizer

A machine learning web app that detects **8 emotions** from voice audio using features extracted with `librosa` and a **Random Forest** classifier trained on the [RAVDESS dataset](https://www.kaggle.com/datasets/orvile/ravdess-dataset).

## 🎯 Detected Emotions

| Emotion | Emoji |
|---------|-------|
| Neutral | 😐 |
| Calm | 😌 |
| Happy | 😄 |
| Sad | 😢 |
| Angry | 😠 |
| Fear | 😨 |
| Disgust | 🤢 |
| Surprise | 😲 |

## ✨ Features

- 🎤 **Record** audio directly from your microphone
- 📂 **Upload** any `.wav` or `.mp3` file
- 📊 **Emotion probability chart** — see confidence across all 8 emotions
- 🌊 **Waveform** visualization
- 🌡️ **Mel Spectrogram** visualization

## 🧠 Model Details

| Detail | Value |
|--------|-------|
| Algorithm | Random Forest (200 trees) |
| Features | MFCC (40) + Chroma (12) + Mel (128) = **180 features** |
| Dataset | RAVDESS (2,452 audio files) |
| Test Accuracy | ~65% |
| Sample Rate | 22,050 Hz |

## 📁 Project Structure

```
├── app.py                          # Gradio web app (Hugging Face Spaces)
├── emotion_model.pkl               # Trained Random Forest model ← you provide this
├── requirements.txt                # Python dependencies
├── sentiment_analysis_training.ipynb  # Training notebook (Google Colab)
└── README.md
```

## 🚀 Deployment Guide

### 1. Train & Export the Model (Google Colab)

Open `sentiment_analysis_training.ipynb` in Google Colab:

1. Run all cells — it downloads RAVDESS, trains the model, and **saves `emotion_model.pkl` to your Google Drive**
2. Download `emotion_model.pkl` from Google Drive to your computer

> ✅ You only need to do this **once**. The dataset (~24 GB) is only needed for training — **not for the deployed app**.

### 2. Push to GitHub

```bash
git init
git add app.py requirements.txt README.md sentiment_analysis_training.ipynb
# DO NOT add emotion_model.pkl to GitHub (it's large) — use HF directly
git commit -m "Initial commit: Speech Emotion Recognizer"
git remote add origin https://github.com/YOUR_USERNAME/speech-emotion-recognizer.git
git push -u origin main
```

### 3. Deploy to Hugging Face Spaces

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. Choose **Gradio** as the SDK
3. Clone your Space repo:
   ```bash
   git clone https://huggingface.co/spaces/YOUR_HF_USERNAME/speech-emotion-recognizer
   cd speech-emotion-recognizer
   ```
4. Copy your project files into the cloned folder:
   ```bash
   cp /path/to/app.py .
   cp /path/to/requirements.txt .
   cp /path/to/README.md .
   cp /path/to/emotion_model.pkl .   # ← add the .pkl here
   ```
5. Push to Hugging Face:
   ```bash
   git add .
   git commit -m "Deploy Speech Emotion Recognizer"
   git push
   ```
6. 🎉 Your app will be live at `https://huggingface.co/spaces/YOUR_HF_USERNAME/speech-emotion-recognizer`

### Why not push `emotion_model.pkl` to GitHub?

Large binary files don't belong in Git. Hugging Face Spaces uses **Git LFS** which handles large files (like `.pkl`) automatically when you push to the Space repo. Your GitHub repo stays clean; the model lives on Hugging Face.

## 🛠️ Local Development

```bash
pip install -r requirements.txt
# Place emotion_model.pkl in the same directory
python app.py
```

Then open `http://localhost:7860` in your browser.

## 📦 Dependencies

```
gradio>=4.0.0
librosa==0.10.2
numpy>=1.24
scikit-learn>=1.3
joblib>=1.3
matplotlib>=3.7
soundfile>=0.12
```

## 🔮 Potential Improvements

- [ ] Try SVM or MLP classifier for better accuracy
- [ ] Add LSTM/CNN deep learning model
- [ ] Augment training data (pitch shift, time stretch, noise)
- [ ] Add real-time streaming inference
- [ ] Support multi-language emotion datasets

## 📄 License

MIT — feel free to use and modify.

---

*Trained on the [RAVDESS Emotional Speech Audio](https://www.kaggle.com/datasets/orvile/ravdess-dataset) dataset.*
