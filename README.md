# EmotionAI Studio — Speech Emotion Analytics

[![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Live App](https://img.shields.io/badge/Live%20App-Open%20EmotionAI-FF4B4B?logo=streamlit&logoColor=white)](https://emotion-ai-studio.streamlit.app/)
[![Tests](https://github.com/guptasakshi06/emotion-ai-studio/actions/workflows/tests.yml/badge.svg)](https://github.com/guptasakshi06/emotion-ai-studio/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

## 🚀 Live Application

### [Open EmotionAI Studio →](https://emotion-ai-studio.streamlit.app/)

Record your voice or upload a speech sample to view the predicted emotion, model confidence, acoustic profile, waveform, mel spectrogram, and emotion timeline.

> **Live now:** [emotion-ai-studio.streamlit.app](https://emotion-ai-studio.streamlit.app/)

An end-to-end Data Science and AI project that listens to speech and predicts its emotional expression. It includes a reproducible training pipeline, actor-independent model evaluation, microphone and file input, confidence scores, acoustic analytics, emotion-over-time visualization, batch inference, and a deployable Streamlit application.

> This is an educational emotion-expression classifier, not a medical, psychological, or lie-detection system.

## What makes this more than the original mini-project

The [DataFlair tutorial](https://data-flair.training/blogs/python-mini-project-speech-emotion-recognition/) demonstrates four labels, one MLP model, a random train/test split, and accuracy. This project turns that starting point into a portfolio-ready ML product:

| Area | Tutorial baseline | This project |
|---|---|---|
| Labels | 4 emotions | All 8 RAVDESS speech emotions |
| Features | MFCC, chroma, mel means | 324 features: mean + variation, MFCC deltas, spectral and energy descriptors |
| Evaluation | Random file split | Actor-grouped holdout and actor-grouped cross-validation |
| Models | One MLP | SVM, Random Forest, and MLP comparison |
| Metrics | Accuracy | Accuracy, balanced accuracy, macro/weighted F1, log loss, confusion matrix |
| Inference | Notebook variables | Microphone, upload, CLI, and folder batch inference |
| Product | None | Interactive dashboard, confidence, acoustics, timeline, CSV history |
| Engineering | Hard-coded paths | Configured package, feature cache, tests, Docker, reproducible artifacts |

## Product features

- Record speech directly in the browser or upload WAV/FLAC/OGG audio.
- Predict `neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, or `surprised`.
- Show top prediction, calibrated-style probability distribution, and low-confidence warning.
- Visualize waveform, mel spectrogram, and overlapping emotion windows over time.
- Report descriptive pitch, energy, spectral brightness, zero-crossing rate, and flatness.
- Explore model-comparison results and the unseen-speaker confusion matrix.
- Save session history as CSV and process entire audio folders from the command line.
- Cache expensive feature extraction and optionally augment training recordings.

## Measured baseline

The SVM baseline was evaluated on an actor-grouped 25% holdout, meaning every test voice was absent from training.

| Metric | Score |
|---|---:|
| Accuracy | 45.28% |
| Balanced accuracy | 43.23% |
| Macro F1 | 43.64% |
| Weighted F1 | 45.47% |
| Log loss | 1.648 |

These results are intentionally reported without using a random file split. Speaker-independent evaluation is harder, but gives a more honest estimate for unseen voices.

## Architecture

```mermaid
flowchart TD
    A["RAVDESS speech WAV files"] --> B["Filename parser and actor groups"]
    B --> C["Audio cleaning and 324 acoustic features"]
    C --> D["Actor-grouped model comparison"]
    D --> E["Honest unseen-actor holdout"]
    E --> F["Production model artifact"]
    F --> G["Streamlit, CLI, and batch inference"]
    G --> H["Emotion, confidence, acoustics, timeline"]
```

## Quick start

Use Python 3.10–3.12.

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install, download, train a reliable SVM baseline, and run:

```bash
pip install -r requirements.txt
python download_data.py
python train.py --model svm_rbf --no-compare --n-jobs -1
streamlit run app.py
```

The official speech-only archive is approximately 209 MB and contains 1,440 recordings from 24 actors. The full training mode can compare three models using macro-F1 and creates `artifacts/emotion_model.joblib` plus evaluation files under `reports/`.

To run the complete actor-grouped model comparison after the first successful baseline:

```bash
python train.py --augment --n-jobs -1
```

## Command-line prediction

Single file:

```bash
python predict.py path/to/speech.wav
```

Whole folder:

```bash
python batch_predict.py path/to/audio_folder --output predictions.csv
```

## Training options

```text
--model auto|svm_rbf|random_forest|mlp
--no-compare        skip cross-validation benchmark
--augment           add light gain/noise/time-shift augmentation
--n-jobs -1         use all CPU cores for feature extraction
--force-features    rebuild the cached acoustic feature matrix
--seed 42           control data split and model randomness
```

The holdout is grouped by actor: voices used for testing are absent from training. After reporting that holdout result, the deployment model is refitted on every labelled recording. This provides honest evaluation and a stronger final artifact.

## Generated reports

| File | Purpose |
|---|---|
| `dataset_manifest.csv` | Tidy dataset metadata parsed from filenames |
| `model_comparison.csv` | Actor-grouped cross-validation score comparison |
| `metrics.json` | Holdout metrics and per-class report |
| `classification_report.csv` | Precision, recall, and F1 by emotion |
| `confusion_matrix.csv` | Error pattern across emotion classes |
| `holdout_predictions.csv` | Per-file prediction audit table |

The included notebook at `notebooks/01_eda_and_results.ipynb` provides a Data Science view of label balance, actor balance, model comparison, and evaluation output.

## Deployment

### Streamlit Community Cloud

1. Train the model locally.
2. Commit `artifacts/emotion_model.joblib` with the source code. Do **not** commit `feature_cache.joblib` or the dataset.
3. Create a Streamlit app and select `app.py` as the entry point.
4. No environment variables or API keys are required.

### Docker

```bash
docker build -t emotion-ai-studio .
docker run --rm -p 8501:8501 emotion-ai-studio
```

Open `http://localhost:8501`.

## Dataset and responsible-AI notes

This project uses the official [RAVDESS dataset](https://zenodo.org/records/1188976), which contains 24 professional actors, balanced by reported gender, speaking two scripted statements in a North American English accent. The speech subset contains 1,440 WAV files. The dataset is licensed CC BY-NC-SA 4.0; check the official page before commercial use.

Important limitations:

- These are acted emotional expressions, not direct measurements of inner feelings.
- Accuracy can change with accent, language, age, microphone, noise, and speaking style.
- A high model probability does not mean psychological certainty.
- Do not use predictions for healthcare, hiring, surveillance, discipline, or other high-stakes decisions.
- Before a real deployment, collect consented domain data, test subgroup performance, calibrate confidence, and monitor drift.

## Suggested resume bullets

- Built an end-to-end Speech Emotion Recognition system using librosa and scikit-learn, extracting 324 MFCC, chroma, mel, temporal, and spectral features from 1,440 audio recordings.
- Designed actor-independent validation to prevent speaker leakage, benchmarked SVM, Random Forest, and MLP classifiers using macro-F1, and generated automated evaluation reports.
- Developed a Streamlit analytics application with microphone inference, confidence visualization, emotion timelines, acoustic insights, batch prediction, and downloadable history.

## Project structure

```text
speech-emotion-ai/
├── app.py                         # interactive product
├── train.py                       # training CLI
├── predict.py                     # single-file inference
├── batch_predict.py               # folder inference to CSV
├── download_data.py               # official dataset setup
├── src/emotion_ai/
│   ├── config.py                  # labels and feature settings
│   ├── dataset.py                 # RAVDESS parsing and grouped split
│   ├── features.py                # audio features and analytics
│   ├── inference.py               # deployable predictor
│   └── training.py                # comparison, evaluation, artifacts
├── notebooks/                     # EDA and results walkthrough
├── tests/                         # automated checks
├── artifacts/                     # model and feature cache
└── reports/                       # training output
```

## Acknowledgements

- Livingstone, S. R., & Russo, F. A. (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS).* [Zenodo record and license](https://zenodo.org/records/1188976).
- Project inspiration: [DataFlair Speech Emotion Recognition tutorial](https://data-flair.training/blogs/python-mini-project-speech-emotion-recognition/).
