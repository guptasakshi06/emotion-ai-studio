# Model Card: EmotionAI Studio

## Intended use

EmotionAI Studio is an educational Data Science and AI demonstration that classifies the expressed emotion in short speech recordings. Intended uses include portfolio demonstrations, classroom exploration, and low-stakes prototyping with informed consent.

It is not intended to infer a person's true mental state or to support medical, employment, academic, policing, insurance, or surveillance decisions.

## Data

- Dataset: RAVDESS audio-only speech subset
- Size: 1,440 recordings
- Speakers: 24 professional actors (12 female, 12 male as reported by the dataset)
- Language/accent: two English statements in a neutral North American accent
- Classes: neutral, calm, happy, sad, angry, fearful, disgust, surprised
- License: CC BY-NC-SA 4.0; see the official Zenodo record

## Features and model selection

The pipeline extracts 324 aggregate audio descriptors: MFCCs and their deltas, chroma, log-mel bands, spectral centroid, spectral bandwidth, rolloff, zero-crossing rate, RMS energy, and spectral flatness. SVM-RBF, Random Forest, and MLP candidates are compared using actor-grouped stratified cross-validation and macro-F1.

The exact selected model and measured scores are written to `reports/metrics.json` after training. This repository deliberately does not claim a score before the code is run in the target environment.

## Evaluation protocol

The test partition contains actors that do not appear in training. Metrics include accuracy, balanced accuracy, macro-F1, weighted-F1, log loss, per-class precision/recall/F1, and a confusion matrix. After evaluation, the deployment artifact is fitted using all available labelled data.

## Limitations and risks

- Acted emotion differs from spontaneous real-world emotion.
- Emotion labels are subjective and culturally dependent.
- The small speaker pool does not represent global accents, languages, ages, identities, or recording environments.
- Confidence values are model outputs, not certainty about a person.
- Background music, multiple speakers, clipping, and poor microphones can cause unreliable results.
- The model may encode dataset-specific vocal or recording cues.

## Recommended validation before broader use

Collect consented in-domain data, preserve speaker-disjoint testing, evaluate by relevant subgroups, test noisy and out-of-distribution samples, calibrate probabilities, add abstention thresholds, document human review, and monitor performance drift.
