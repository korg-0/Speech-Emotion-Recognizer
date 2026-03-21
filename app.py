import gradio as gr
import numpy as np
import librosa
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import soundfile as sf
import os
import tempfile

# ── Load model ──────────────────────────────────────────────────────────────
MODEL_PATH = "emotion_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
    MODEL_LOADED = True
except Exception as e:
    model = None
    MODEL_LOADED = False
    print(f"Warning: Could not load model: {e}")

EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fear", "disgust", "surprise"]

EMOTION_COLORS = {
    "neutral":  "#94a3b8",
    "calm":     "#67e8f9",
    "happy":    "#fde68a",
    "sad":      "#818cf8",
    "angry":    "#f87171",
    "fear":     "#c084fc",
    "disgust":  "#86efac",
    "surprise": "#fb923c",
}

EMOTION_EMOJI = {
    "neutral":  "😐", "calm": "😌", "happy": "😄", "sad": "😢",
    "angry":    "😠", "fear": "😨", "disgust": "🤢", "surprise": "😲",
}

# ── Feature extraction ───────────────────────────────────────────────────────
def extract_features(audio: np.ndarray, sr: int) -> np.ndarray:
    mfcc  = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sr).T, axis=0)
    mel   = np.mean(librosa.feature.melspectrogram(y=audio, sr=sr).T, axis=0)
    return np.hstack([mfcc, chroma, mel])


def load_audio(path: str):
    audio, sr = librosa.load(path, sr=22050, mono=True)
    return audio, sr


# ── Plots ────────────────────────────────────────────────────────────────────
def plot_waveform(audio, sr):
    fig, ax = plt.subplots(figsize=(10, 2.5))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    time = np.linspace(0, len(audio) / sr, len(audio))
    ax.plot(time, audio, color="#38bdf8", linewidth=0.6, alpha=0.9)
    ax.fill_between(time, audio, alpha=0.15, color="#38bdf8")
    ax.set_xlabel("Time (s)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Amplitude", color="#94a3b8", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e293b")
    ax.set_title("Waveform", color="#e2e8f0", fontsize=11, pad=8)
    fig.tight_layout()
    return fig


def plot_spectrogram(audio, sr):
    fig, ax = plt.subplots(figsize=(10, 2.8))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_dB, sr=sr, x_axis="time", y_axis="mel",
                                   ax=ax, cmap="magma")
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.set_xlabel("Time (s)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Hz", color="#94a3b8", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e293b")
    ax.set_title("Mel Spectrogram", color="#e2e8f0", fontsize=11, pad=8)
    fig.tight_layout()
    return fig


def plot_probabilities(probs: dict):
    emotions = list(probs.keys())
    values   = list(probs.values())
    colors   = [EMOTION_COLORS.get(e, "#64748b") for e in emotions]

    fig, ax = plt.subplots(figsize=(10, 3.5))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    bars = ax.barh(emotions, values, color=colors, height=0.55, edgecolor="none")

    for bar, val in zip(bars, values):
        ax.text(min(val + 0.01, 0.97), bar.get_y() + bar.get_height() / 2,
                f"{val:.1%}", va="center", ha="left",
                color="#e2e8f0", fontsize=9, fontweight="bold")

    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Probability", color="#94a3b8", fontsize=9)
    ax.tick_params(colors="#e2e8f0", labelsize=9)
    ax.xaxis.set_tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Emotion Probabilities", color="#e2e8f0", fontsize=11, pad=8)
    fig.tight_layout()
    return fig


# ── Core prediction ──────────────────────────────────────────────────────────
def predict(audio_path: str):
    if not MODEL_LOADED:
        return "❌ Model not loaded. Please add emotion_model.pkl.", None, None, None

    if audio_path is None:
        return "⚠️ No audio provided.", None, None, None

    try:
        audio, sr = load_audio(audio_path)
    except Exception as e:
        return f"❌ Error loading audio: {e}", None, None, None

    features = extract_features(audio, sr).reshape(1, -1)

    predicted = model.predict(features)[0]
    emoji = EMOTION_EMOJI.get(predicted, "")

    # Probabilities (use predict_proba if available)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        classes = model.classes_
        probs = dict(zip(classes, proba))
    else:
        probs = {e: (1.0 if e == predicted else 0.0) for e in EMOTIONS}

    result_label = f"{emoji}  Detected Emotion: **{predicted.upper()}**"

    fig_wave  = plot_waveform(audio, sr)
    fig_spec  = plot_spectrogram(audio, sr)
    fig_probs = plot_probabilities(probs)

    return result_label, fig_wave, fig_spec, fig_probs


# ── Gradio UI ────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

:root {
    --bg:        #0f172a;
    --surface:   #1e293b;
    --border:    #334155;
    --accent:    #38bdf8;
    --accent2:   #818cf8;
    --text:      #e2e8f0;
    --muted:     #94a3b8;
}

body, .gradio-container { background: var(--bg) !important; font-family: 'DM Sans', sans-serif; }

h1, h2, h3, label { color: var(--text) !important; }

.gr-button-primary {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    border: none !important;
    color: #0f172a !important;
    font-weight: 700 !important;
    font-family: 'Space Mono', monospace !important;
    letter-spacing: 0.05em !important;
    border-radius: 8px !important;
    padding: 10px 24px !important;
}

.gr-button-secondary {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    color: var(--muted) !important;
    border-radius: 8px !important;
}

.gr-box, .gr-panel, .gr-form {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}

.gr-input, textarea, input {
    background: var(--bg) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}

#result-box {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid var(--accent);
    border-radius: 12px;
    padding: 20px;
    font-family: 'Space Mono', monospace;
    font-size: 1.2rem;
    color: var(--accent);
    text-align: center;
}

footer { display: none !important; }
"""

HEADER_MD = """
<div style="text-align:center; padding: 24px 0 8px;">
  <h1 style="font-family:'Space Mono',monospace; font-size:2rem; 
             background: linear-gradient(90deg,#38bdf8,#818cf8); 
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;
             margin:0;">🎙️ Speech Emotion Recognizer</h1>
  <p style="color:#94a3b8; font-size:0.9rem; margin-top:8px;">
    Upload or record audio · Detects 8 emotions from voice using RAVDESS-trained RF model
  </p>
</div>
"""

with gr.Blocks(css=CUSTOM_CSS, title="Speech Emotion Recognizer") as demo:

    gr.HTML(HEADER_MD)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 🎤 Input Audio")
            audio_upload = gr.Audio(
                label="Upload or Record",
                type="filepath",
                sources=["upload", "microphone"],
            )
            analyze_btn = gr.Button("Analyze Emotion", variant="primary")
            clear_btn   = gr.Button("Clear", variant="secondary")

            gr.Markdown("""
---
**Supported emotions:**  
😐 Neutral · 😌 Calm · 😄 Happy · 😢 Sad  
😠 Angry · 😨 Fear · 🤢 Disgust · 😲 Surprise

> Model trained on RAVDESS dataset  
> Features: MFCC (40) + Chroma (12) + Mel (128)
            """)

        with gr.Column(scale=2):
            gr.Markdown("### 📊 Results")
            result_md    = gr.Markdown(
                value="*Awaiting audio input…*",
                elem_id="result-box"
            )
            prob_plot    = gr.Plot(label="Emotion Probabilities")
            wave_plot    = gr.Plot(label="Waveform")
            spec_plot    = gr.Plot(label="Mel Spectrogram")

    analyze_btn.click(
        fn=predict,
        inputs=[audio_upload],
        outputs=[result_md, wave_plot, spec_plot, prob_plot],
    )
    clear_btn.click(
        fn=lambda: ("*Awaiting audio input…*", None, None, None),
        inputs=[],
        outputs=[result_md, wave_plot, spec_plot, prob_plot],
    )

if __name__ == "__main__":
    demo.launch()
