# PixelProbe – AI Image Detection System

PixelProbe is a full-stack application that classifies images as **real** or **AI-generated**. It is built on the EfficientNet CNN family and prioritises cross-dataset robustness, so predictions stay reliable on unseen data.

**Student:** Naoise O'Loughlin
**Programme:** Software & Electronic Engineering, ATU Galway
**Supervisor:** Dr. Fergus Downey
**Academic Year:** 2025/26

## Motivation

AI systems were producing roughly 34 million images per day in 2023, just a year after the release of ChatGPT. This surge in synthetic media is a growing challenge for media verification, digital forensics and public trust online. PixelProbe gives users a simple way to check whether an image is authentic.

## Features

- Binary classification of images (AI-generated vs. authentic) with a confidence score
- Image upload through a React web interface
- User registration and login
- Per-user history of uploads and predictions
- Images stored in AWS S3, predictions stored in SQLite

## Model

- **Base model:** EfficientNet (B0, B1, B2 variants), pretrained on ImageNet
- **Approach:** Transfer learning with a custom classifier head and an integrated multi-head self-attention (MHSA) layer
- **Pre-processing:** Resize to 224×224, normalisation, augmentation (flip, zoom, rotation)
- **Loss:** Binary cross-entropy
- **Callbacks:** Early stopping and model checkpointing to retain the best model

### Training pipeline

1. **Phase 1:** Freeze the base and train the classifier head only, to stabilise learning.
2. **Phase 2:** Unfreeze the top layers and fine-tune with a low learning rate.

### Datasets

Six datasets used to date, including CIFAKE, GenImage and Places365, plus the ZHANG and GHAI sets used for evaluation.

## Results

Accuracy (%) of each model on each test dataset:

| Model | Train Set | ZHANG | CIFAKE | GEN/P365 | GHAI |
|---|---|---|---|---|---|
| PixelProbeB0 | ZHANG | 86 | 50 | 58 | 70 |
| PixelProbeB1_V3 | ZHANG | 94 | 51 | 57 | 78 |
| PixelProbeB1CFV2 | CIFAKE | 44 | 95 | 51 | 26 |
| PixelProbeB1GI | GenImage | 52 | 61 | 80 | 77 |
| PixelProbeB2GI | GenImage | 50 | 56 | 79 | 75 |
| PixelProbeB2GIV3 | GenImage/Places365 | 56 | 54 | 78 | 73 |

**PixelProbeB1GI** shows the strongest cross-dataset generalisation, performing competitively across ZHANG, CIFAKE, GenImage and GHAI.

## System Architecture

| Layer | Technology | Responsibilities |
|---|---|---|
| Front-end | React | Login/registration, image upload, live inference display, prediction history |
| Back-end | Python, Keras, FastAPI | Model training, evaluation, file upload endpoint, user auth, inference |
| Storage | AWS S3, SQLite, local disk | Uploaded images (S3), prediction results (SQLite), datasets and model weights (local) |

### Key components

- `training.py` – pre-processes data, customises the classifier head, integrates the MHSA layer, fine-tunes, and saves weights, training history and plots
- `analysis.py` – loads trained models, evaluates on test sets, visualises performance and generates metrics
- **FastAPI app** – serves the web app, handles uploads and authentication, loads the model and returns predictions to the front-end

## Future Work

- Video frame-by-frame detection
- Mobile app deployment

## Acknowledgements

Many thanks to Dr. Fergus Downey for his guidance throughout this project.
