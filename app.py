"""Streamlit interface for AI-powered speech emotion analytics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from emotion_ai.config import (  # noqa: E402
    EMOTION_COLORS,
    EMOTION_GUIDANCE,
    EMOTION_ICONS,
)
from emotion_ai.inference import EmotionPredictor  # noqa: E402


MODEL_PATH = ROOT / "artifacts" / "emotion_model.joblib"
REPORTS_DIR = ROOT / "reports"

st.set_page_config(
    page_title="EmotionAI Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(145deg, #07111f 0%, #0f172a 52%, #111827 100%); }
      [data-testid="stSidebar"] { background: rgba(8, 15, 29, 0.96); }
      .hero {
        padding: 2.2rem 2.4rem; border: 1px solid rgba(148,163,184,.2);
        border-radius: 24px; background: linear-gradient(120deg, rgba(20,184,166,.18), rgba(59,130,246,.14));
        margin-bottom: 1.2rem;
      }
      .hero h1 { font-size: 2.7rem; margin: 0 0 .35rem; letter-spacing: -0.04em; }
      .hero p { color: #cbd5e1; font-size: 1.05rem; margin: 0; max-width: 820px; }
      .emotion-card {
        border-radius: 22px; padding: 1.7rem; text-align: center;
        border: 1px solid rgba(255,255,255,.13); background: rgba(15,23,42,.72);
      }
      .emotion-card .icon { font-size: 3.4rem; }
      .emotion-card .label { font-size: 2rem; font-weight: 750; text-transform: capitalize; }
      .emotion-card .confidence { color: #94a3b8; font-size: 1.02rem; }
      .small-note { color: #94a3b8; font-size: .88rem; }
      div[data-testid="stMetric"] { background: rgba(15,23,42,.7); border: 1px solid rgba(148,163,184,.16); padding: .8rem; border-radius: 16px; }
      .stButton > button { border-radius: 12px; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_predictor(path: str, modified_ns: int) -> EmotionPredictor:
    del modified_ns
    return EmotionPredictor(path)


def confidence_chart(probabilities: dict[str, float]) -> go.Figure:
    frame = pd.DataFrame(
        {"emotion": list(probabilities), "probability": list(probabilities.values())}
    ).sort_values("probability")
    figure = px.bar(
        frame,
        x="probability",
        y="emotion",
        orientation="h",
        color="emotion",
        color_discrete_map=EMOTION_COLORS,
        text=frame["probability"].map(lambda value: f"{value:.1%}"),
    )
    figure.update_layout(
        title="Model confidence across emotions",
        showlegend=False,
        xaxis_title="Probability",
        yaxis_title="",
        xaxis_tickformat=".0%",
        height=390,
        margin=dict(l=10, r=10, t=55, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#cbd5e1",
    )
    return figure


def waveform_chart(y: np.ndarray, sample_rate: int) -> go.Figure:
    step = max(1, len(y) // 6_000)
    sampled = y[::step]
    time = np.arange(len(sampled)) * step / sample_rate
    figure = go.Figure(go.Scattergl(x=time, y=sampled, mode="lines", line=dict(color="#2dd4bf", width=1)))
    figure.update_layout(
        title="Waveform",
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        height=300,
        margin=dict(l=10, r=10, t=50, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#cbd5e1",
    )
    return figure


def mel_chart(y: np.ndarray, sample_rate: int) -> go.Figure:
    mel = librosa.feature.melspectrogram(y=y, sr=sample_rate, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    duration = len(y) / sample_rate
    frequencies = librosa.mel_frequencies(n_mels=64, fmax=sample_rate / 2)
    figure = go.Figure(
        go.Heatmap(
            z=mel_db,
            x=np.linspace(0, duration, mel_db.shape[1]),
            y=frequencies,
            colorscale="Turbo",
            colorbar=dict(title="dB"),
        )
    )
    figure.update_layout(
        title="Mel spectrogram",
        xaxis_title="Time (seconds)",
        yaxis_title="Frequency (Hz)",
        height=300,
        margin=dict(l=10, r=10, t=50, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#cbd5e1",
    )
    return figure


def timeline_chart(timeline: list[dict]) -> go.Figure:
    frame = pd.DataFrame(timeline)
    frame["middle"] = (frame["start"] + frame["end"]) / 2
    figure = px.scatter(
        frame,
        x="middle",
        y="confidence",
        color="emotion",
        size="confidence",
        hover_data={"start": True, "end": True, "middle": False},
        color_discrete_map=EMOTION_COLORS,
        size_max=24,
    )
    figure.update_traces(mode="lines+markers")
    figure.update_layout(
        title="Emotion timeline",
        xaxis_title="Time (seconds)",
        yaxis_title="Window confidence",
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1.05],
        height=330,
        margin=dict(l=10, r=10, t=55, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#cbd5e1",
    )
    return figure


def render_result(result: dict) -> None:
    emotion, confidence = result["emotion"], result["confidence"]
    color = EMOTION_COLORS.get(emotion, "#14B8A6")
    left, right = st.columns([0.85, 1.65], gap="large")
    with left:
        st.markdown(
            f"""
            <div class="emotion-card" style="box-shadow: inset 0 3px 0 {color};">
              <div class="icon">{EMOTION_ICONS.get(emotion, '🎙️')}</div>
              <div class="label">{emotion}</div>
              <div class="confidence">{confidence:.1%} model confidence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info(EMOTION_GUIDANCE.get(emotion, "Model prediction complete."))
        if confidence < 0.45:
            st.warning("Low-confidence result: try a clearer 2–8 second speech sample with less background noise.")
    with right:
        st.plotly_chart(confidence_chart(result["probabilities"]), use_container_width=True)

    st.subheader("Acoustic profile")
    acoustics = result["acoustics"]
    metrics = st.columns(4)
    metrics[0].metric("Duration", f"{acoustics['duration_seconds']:.2f} s")
    metrics[1].metric("Median pitch", f"{acoustics['average_pitch_hz']:.1f} Hz")
    metrics[2].metric("Average energy", f"{acoustics['energy_db']:.1f} dB")
    metrics[3].metric("Brightness", f"{acoustics['spectral_brightness_hz']:.0f} Hz")

    y = result["audio"]["samples"]
    sample_rate = result["audio"]["sample_rate"]
    waveform_tab, mel_tab, timeline_tab = st.tabs(["Waveform", "Mel spectrogram", "Emotion over time"])
    with waveform_tab:
        st.plotly_chart(waveform_chart(y, sample_rate), use_container_width=True)
    with mel_tab:
        st.plotly_chart(mel_chart(y, sample_rate), use_container_width=True)
    with timeline_tab:
        st.plotly_chart(timeline_chart(result["timeline"]), use_container_width=True)


def add_history(result: dict, source_name: str) -> None:
    if "history" not in st.session_state:
        st.session_state.history = []
    row = {
        "timestamp_utc": result["created_at"],
        "source": source_name,
        "emotion": result["emotion"],
        "confidence": round(result["confidence"], 4),
        **result["acoustics"],
    }
    if not st.session_state.history or st.session_state.history[-1] != row:
        st.session_state.history.append(row)


st.markdown(
    """
    <div class="hero">
      <h1>EmotionAI Studio</h1>
      <p>Record or upload speech to explore its predicted emotional expression, confidence distribution,
      acoustic profile, and emotion timeline—powered by a speaker-independent machine-learning pipeline.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("🎙️ EmotionAI")
    page = st.radio("Workspace", ["Analyze speech", "Model insights", "Prediction history", "About"])
    st.divider()
    if MODEL_PATH.exists():
        st.success("Model artifact is ready")
        predictor = load_predictor(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
        metadata = predictor.metadata
        st.caption(f"Model: {metadata.get('selected_model', 'trained classifier')}")
        st.caption(f"Classes: {len(predictor.classes)}")
    else:
        predictor = None
        st.warning("Model has not been trained yet")
        st.code(
            "python download_data.py\n"
            "python train.py --model svm_rbf --no-compare --n-jobs -1",
            language="bash",
        )
    st.divider()
    st.caption("For educational analytics—not a medical or psychological diagnostic tool.")

if page == "Analyze speech":
    st.subheader("Analyze a speech sample")
    st.caption("For best results, speak naturally for 2–8 seconds in a quiet environment.")
    record_tab, upload_tab = st.tabs(["Record with microphone", "Upload audio"])
    with record_tab:
        recorded = st.audio_input("Record your voice", sample_rate=16_000)
    with upload_tab:
        uploaded = st.file_uploader("Choose a WAV, FLAC, or OGG file", type=["wav", "flac", "ogg"])

    audio_input, source_name = None, ""
    if recorded is not None:
        audio_input, source_name = recorded.getvalue(), "microphone.wav"
    elif uploaded is not None:
        audio_input, source_name = uploaded.getvalue(), uploaded.name

    if audio_input is not None:
        st.audio(audio_input)
        if st.button("Analyze emotion", type="primary", use_container_width=True):
            if predictor is None:
                st.error("Train the model first using the commands shown in the sidebar.")
            else:
                try:
                    with st.spinner("Extracting acoustic features and running the model..."):
                        prediction = predictor.predict_source(audio_input, include_timeline=True)
                    st.session_state.latest_prediction = prediction
                    st.session_state.latest_source = source_name
                    add_history(prediction, source_name)
                except Exception as error:
                    st.error(f"Could not analyze this audio: {error}")

    if "latest_prediction" in st.session_state:
        st.divider()
        render_result(st.session_state.latest_prediction)

elif page == "Model insights":
    st.subheader("Model evaluation")
    metrics_path = REPORTS_DIR / "metrics.json"
    comparison_path = REPORTS_DIR / "model_comparison.csv"
    confusion_path = REPORTS_DIR / "confusion_matrix.csv"
    if not metrics_path.exists():
        st.info("Evaluation reports appear here after training.")
    else:
        metrics = json.loads(metrics_path.read_text())["metrics"]
        cols = st.columns(4)
        cols[0].metric("Holdout accuracy", f"{metrics['accuracy']:.1%}")
        cols[1].metric("Balanced accuracy", f"{metrics['balanced_accuracy']:.1%}")
        cols[2].metric("Macro F1", f"{metrics['macro_f1']:.1%}")
        cols[3].metric("Log loss", f"{metrics['log_loss']:.3f}")
        st.caption("Holdout actors are completely excluded from model training.")
        if comparison_path.exists():
            comparison = pd.read_csv(comparison_path)
            st.plotly_chart(
                px.bar(
                    comparison,
                    x="model",
                    y=["accuracy_mean", "macro_f1_mean"],
                    barmode="group",
                    title="Actor-grouped cross-validation comparison",
                ),
                use_container_width=True,
            )
            st.dataframe(comparison, use_container_width=True, hide_index=True)
        if confusion_path.exists():
            matrix = pd.read_csv(confusion_path, index_col=0)
            figure = px.imshow(matrix, text_auto=True, aspect="auto", color_continuous_scale="Blues")
            figure.update_layout(title="Holdout confusion matrix")
            st.plotly_chart(figure, use_container_width=True)

elif page == "Prediction history":
    st.subheader("Session prediction history")
    history = st.session_state.get("history", [])
    if not history:
        st.info("Analyze some recordings to build a session history.")
    else:
        history_frame = pd.DataFrame(history)
        st.dataframe(history_frame, use_container_width=True, hide_index=True)
        st.download_button(
            "Download history as CSV",
            history_frame.to_csv(index=False),
            file_name="emotion_prediction_history.csv",
            mime="text/csv",
        )
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()

else:
    st.subheader("About this AI project")
    st.markdown(
        """
        This project converts raw speech into a fixed acoustic feature vector using MFCCs, MFCC deltas,
        chroma, log-mel statistics, energy, spectral shape, and zero-crossing behaviour. It benchmarks
        SVM, Random Forest, and MLP classifiers and selects the best macro-F1 model using actor-grouped
        cross-validation.

        **Why it is stronger than the tutorial:** unseen-speaker evaluation, eight emotion classes,
        probability output, explainable acoustic statistics, time-window analysis, model comparison,
        cached feature engineering, reproducible artifacts, and a deployment-ready interface.

        **Important limitation:** emotion is subjective. RAVDESS contains acted expressions from 24
        North American English speakers, so predictions may not generalize equally across accents,
        languages, ages, microphones, or real-world settings. Never use this output for diagnosis,
        hiring, surveillance, or high-stakes decisions.
        """
    )
