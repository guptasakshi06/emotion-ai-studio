# AI Speech Emotion Analytics — Project Report

## 1. Abstract

Speech carries information beyond words. Changes in pitch, energy, rhythm, and spectral shape can express emotional states. This project develops an end-to-end Speech Emotion Recognition system that classifies eight acted emotional expressions from a voice recording and explains the result through probability, acoustic statistics, waveform, mel spectrogram, and an emotion timeline.

The system is trained on the RAVDESS audio-only speech dataset. It compares Support Vector Machine, Random Forest, and Multi-Layer Perceptron classifiers. To prevent speaker leakage, model selection and testing group recordings by actor. The final solution includes data ingestion, feature engineering, model benchmarking, evaluation, saved artifacts, individual and batch inference, automated tests, and a Streamlit user interface.

## 2. Problem statement

Build an AI application that accepts recorded or uploaded speech and predicts its expressed emotion as one of:

`neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, or `surprised`.

The project must also answer Data Science questions:

- Is the dataset balanced by class, intensity, speaker, and reported gender?
- Which acoustic representation works for a small labelled audio dataset?
- Which classical ML model generalizes best to speakers not seen during training?
- Which emotion pairs are confused by the model?
- How confident is each prediction, and when should the application warn the user?

## 3. Objectives

1. Convert unstructured WAV recordings into a tidy metadata table.
2. Extract informative and reproducible speech features.
3. Avoid actor leakage between model-training and evaluation partitions.
4. Benchmark several model families using macro-F1.
5. Report performance beyond accuracy.
6. Build a simple product that supports live recording and uploaded files.
7. Document limitations and responsible-use constraints.

## 4. Dataset

RAVDESS contains audio-video recordings from 24 professional actors. This project uses its audio-only speech subset: 1,440 WAV recordings, 60 per actor. Each filename encodes modality, vocal channel, emotion, intensity, statement, repetition, and actor ID.

Example: `03-01-06-02-02-01-12.wav`

| Field | Value | Meaning |
|---|---:|---|
| Modality | 03 | Audio-only |
| Channel | 01 | Speech |
| Emotion | 06 | Fearful |
| Intensity | 02 | Strong |
| Statement | 02 | Second scripted statement |
| Repetition | 01 | First repetition |
| Actor | 12 | Actor 12; female according to the dataset convention |

Neutral has fewer samples because it has no strong-intensity condition. The notebook visualizes these distributions before modeling.

## 5. Methodology

### 5.1 Audio preprocessing

- Decode audio to mono.
- Resample to 22,050 Hz.
- Trim leading and trailing low-energy regions.
- Reject empty or extremely short recordings.
- Center-crop or zero-pad to four seconds for a fixed model input.

### 5.2 Feature engineering

Every recording becomes a 324-dimensional vector:

| Feature family | Purpose | Statistics |
|---|---|---|
| 40 MFCCs | Vocal-tract and short-term spectral envelope | Mean and standard deviation |
| 40 MFCC deltas | Change in MFCCs over time | Mean and standard deviation |
| 12 chroma bins | Pitch-class energy | Mean and standard deviation |
| 64 log-mel bands | Perceptually scaled frequency energy | Mean and standard deviation |
| Spectral centroid | Perceived brightness | Mean and standard deviation |
| Spectral bandwidth | Frequency spread | Mean and standard deviation |
| Spectral rolloff | High-frequency energy boundary | Mean and standard deviation |
| Zero-crossing rate | Rapid waveform sign changes | Mean and standard deviation |
| RMS | Signal energy | Mean and standard deviation |
| Spectral flatness | Noise-like versus tone-like spectrum | Mean and standard deviation |

Feature extraction is cached using a fingerprint of file metadata and configuration. Repeated model experiments therefore reuse the same feature matrix.

### 5.3 Model candidates

- **RBF SVM:** strong nonlinear decision boundaries for medium-size tabular feature sets.
- **Random Forest:** nonlinear tree ensemble, robust scaling behaviour, and a complementary bias.
- **MLP:** a feed-forward neural network similar to the tutorial baseline, improved with scaling, two hidden layers, regularization, and early stopping.

### 5.4 Validation strategy

Randomly splitting audio files can leak the same actor's voice into training and testing. The model may then exploit speaker identity rather than general emotion patterns. This project instead uses:

- `StratifiedGroupKFold` for model comparison, with actor ID as the group.
- A 25% actor-grouped holdout for final evaluation.
- Macro-F1 as the main selection metric so minority classes matter equally.

Optional augmentation—gain, low-level noise, and small time shifts—is applied only to training audio during holdout evaluation. The test audio remains untouched.

## 6. Evaluation

The training command creates measured results instead of hard-coding a claimed score:

- Accuracy
- Balanced accuracy
- Macro-F1
- Weighted-F1
- Multiclass log loss
- Per-class precision, recall, and F1
- Confusion matrix
- Per-file holdout predictions

After honest evaluation, the deployment artifact is refitted on all labelled recordings. This is standard when the evaluation result has already been recorded and the goal is to maximize the final model's training information.

## 7. Application design

The Streamlit interface contains four workspaces:

1. **Analyze speech:** microphone/upload, audio playback, prediction, probability chart, acoustics, waveform, mel spectrogram, and emotion timeline.
2. **Model insights:** holdout metrics, cross-validation comparison, and confusion matrix.
3. **Prediction history:** session audit table and CSV export.
4. **About:** methods, upgrades, and responsible-AI warnings.

CLI tools also support single-file and folder-level batch inference for data workflows.

## 8. Additions beyond the tutorial

- Four additional emotion classes
- Dynamic feature names and strict vector validation
- Speaker-independent model selection and testing
- Three-model comparison
- Probability output and low-confidence warning
- Richer acoustic feature engineering
- Emotion detection across overlapping time windows
- Descriptive audio analytics
- Dataset downloader with checksum and safe ZIP extraction
- Cached features, model metadata, and reproducible reports
- Browser microphone input and deployment-ready UI
- Batch inference and CSV export
- Tests, Docker setup, model card, and EDA notebook

## 9. Limitations

The model recognizes patterns resembling labelled acted expressions; it cannot know a person's internal emotional state. RAVDESS is small, scripted, recorded in controlled conditions, and limited to North American English actors. Real speech may contain multiple speakers, mixed emotions, background noise, different accents, languages, ages, microphones, and social contexts.

This project must not be presented as diagnosis, truth detection, intent detection, or a high-stakes decision system.

## 10. Future improvements

- Fine-tune a self-supervised speech encoder such as wav2vec 2.0 or HuBERT.
- Train on multiple public emotion datasets with harmonized labels.
- Add voice-activity detection before window inference.
- Calibrate class probabilities and add explicit abstention for out-of-distribution audio.
- Evaluate across accent, language, noise, device, age, and other consented subgroups.
- Add streaming inference and a rolling timeline.
- Add experiment tracking, data versioning, and model monitoring.
- Extend to multimodal analysis only with clear consent and privacy controls.

## 11. Viva questions and short answers

**Why are MFCCs useful?**  
They compactly represent the short-term spectral envelope of speech on a perceptual frequency scale.

**Why use macro-F1?**  
It gives every emotion class equal weight and is more informative when class counts differ.

**What is speaker leakage?**  
It occurs when recordings from the same person appear in both training and testing, making results overly optimistic.

**Why compare three algorithms?**  
They represent different learning assumptions: kernel-based, tree-ensemble, and neural-network models.

**What does the confusion matrix show?**  
It shows which true emotions are predicted correctly and which pairs the model confuses.

**Is model confidence the same as certainty?**  
No. It is a probability-like model output conditioned on the training data, features, and assumptions.

**Why refit after evaluation?**  
Once performance has been measured on an untouched holdout, refitting the deployment model on all labelled data can improve its available training signal.

## 12. Conclusion

EmotionAI Studio demonstrates the full Data Science and AI lifecycle: data parsing, EDA, audio signal processing, feature engineering, leakage-aware validation, model benchmarking, evaluation, inference, product development, testing, deployment, and responsible-AI documentation. It is deliberately stronger and more realistic than a notebook-only accuracy demo while remaining runnable on an ordinary laptop without an API key or GPU.
