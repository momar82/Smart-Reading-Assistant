<div align="center">

![Smart Reading Assistant Banner](docs/images/banner.png)

# 📖 Smart Reading Assistant

### Wearable Computer-Vision Assistive Reader Using MediaPipe Hand-Gesture Pointing, Tesseract OCR & Text-to-Speech

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Tracking-0097A7?style=for-the-badge)](https://developers.google.com/mediapipe)
[![Tesseract OCR](https://img.shields.io/badge/OCR-Tesseract-F59E0B?style=for-the-badge)](https://github.com/tesseract-ocr/tesseract)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-10B981?style=for-the-badge)](LICENSE)

[Overview](#-overview) • [Pipeline Flowchart](#-processing-pipeline) • [Structure](#-repository-structure) • [Quick Start](#-installation--usage) • [Author](#-author--license)

</div>

---

## 🎯 Overview

**Smart Reading Assistant** is an assistive AI & computer-vision project designed to help visually impaired and learning-assisted readers interact naturally with printed books and documents.

Simply point a finger beneath a word or line of text — the system tracks your fingertip in real time, extracts the region of interest above the finger, recognizes the printed text with **Tesseract OCR**, smooths predictions across frames (`deque` temporal voting), and converts the recognized text into spoken audio!

### Key Highlights
- **Real-Time Fingertip Tracking**: Uses **MediaPipe Hands** (`min_detection_confidence=0.7`) to detect pointing gestures and fingertip dwell time.
- **Temporal OCR Stabilization**: Uses a rolling `deque` history with statistical mode filtering to eliminate noisy single-frame OCR glitches.
- **Included Test Dataset**: Sample images and test videos in `scr/Dataset/` plus reference research materials in `ref/`.

---

## 🗺️ Processing Pipeline

```mermaid
flowchart LR
    CAM["📷 Camera / Video Stream<br/>(OpenCV)"] --> MP["✋ MediaPipe Hands<br/>Fingertip Landmark Detection"]
    MP -->|"Dwell / Pointing Detected"| ROI["🔍 Crop Text ROI<br/>Above Index Fingertip"]
    ROI --> OCR["🔤 Tesseract OCR<br/>(pytesseract)"]
    OCR --> SMOOTH["📊 Temporal Mode Filter<br/>(deque Smoothing)"]
    SMOOTH --> TTS["🔊 Spoken Audio Output<br/>(Text-to-Speech)"]
```

---

## 📂 Repository Structure

```text
Smart-Reading-Assistant/
├── docs/images/banner.png        # Project hero banner
├── scr/
│   ├── Handtrack_video_final.py  # Main MediaPipe hand-tracking + OCR pipeline
│   ├── setup.txt                 # Setup dependency notes
│   └── Dataset/                  # Test images & video samples
├── ref/                          # Reference papers & design documentation
└── LICENSE                       # GNU General Public License v3.0
```

---

## 🚀 Installation & Usage

### 1. Install Tesseract OCR Engine
- **macOS**: `brew install tesseract`
- **Ubuntu / Raspberry Pi OS**: `sudo apt install tesseract-ocr`
- **Windows**: Download installer from [UB-Mannheim Tesseract Wiki](https://github.com/UB-Mannheim/tesseract/wiki)

### 2. Clone & Install Python Packages
```bash
git clone https://github.com/momar82/Smart-Reading-Assistant.git
cd Smart-Reading-Assistant
pip install opencv-python mediapipe pytesseract
```

### 3. Run the Hand-Tracking OCR Pipeline
```bash
python3 scr/Handtrack_video_final.py
```
*(Edit `file_path` in `scr/Handtrack_video_final.py` to point to `0` for a live webcam or any test video in `scr/Dataset/`.)*

---

## 👤 Author & License

- **Author**: **Dr. Mohammed Salameh** — GitHub [@momar82](https://github.com/momar82) · 📧 `m.omar82@gmail.com`
- **License**: Released under the [GNU General Public License v3.0 (GPL-3.0)](LICENSE).
