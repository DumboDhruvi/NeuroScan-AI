# NeuroScan AI — Brain Tumor MRI Detection

[![CI](https://github.com/DumboDhruvi/NeuroScan-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/DumboDhruvi/NeuroScan-AI/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B.svg)](https://streamlit.io/)

A deep learning-powered **Streamlit web app** that analyzes axial brain MRI scans for potential tumor indicators. Runs out of the box in **Offline Demo Mode** using a lightweight heuristic fallback when TensorFlow or the trained Keras model file is unavailable, and seamlessly uses the full CNN when `[ml]` dependencies are installed.

---

## Features

- **Upload MRI Scans**: Supports PNG, JPG, and JPEG images in RGB, grayscale, or RGBA formats.
- **Interactive Demo Mode**: Test instantly with built-in synthetic normal and focal-lesion MRI scans.
- **Lazy Optional TensorFlow Backend**: Automatically uses a local Keras model (or downloads from Google Drive when enabled) without crashing on CPU-only/offline setups.
- **Adjustable Threshold & Report**: Tune the detection threshold from the sidebar and inspect confidence score, active engine, and clinical disclaimer.
- **Training Notebook Included**: Preserves `Brain_tumor_Detection.ipynb` documenting the 4-layer CNN architecture (reported 92.68% validation accuracy).

---

## Project Structure

```text
NeuroScan-AI/
├── neuroscan/
│   ├── __init__.py       # Public package exports & version
│   └── inference.py      # Preprocessing, lazy Keras loader, offline fallback, demo MRI generator
├── tests/
│   └── test_inference.py # Offline unit tests + Streamlit AppTest smoke test
├── .github/workflows/
│   └── ci.yml            # CI pipeline (ruff + pytest)
├── app.py                # Streamlit dashboard
├── style.css             # Custom responsive styling
├── Brain_tumor_Detection.ipynb # Model training notebook
├── pyproject.toml        # Package metadata, optional [ml]/[dev] extras, ruff/pytest config
├── requirements.txt      # Core runtime dependencies
├── .env.example          # Optional model path / Drive ID variables
├── CHANGELOG.md          # Release history
└── LICENSE               # Apache-2.0 License
```

---

## Quickstart

### 1. Install (Lightweight Demo Mode)

```bash
git clone https://github.com/DumboDhruvi/NeuroScan-AI.git
cd NeuroScan-AI
pip install -e ".[dev]"
```

### 2. Optional: Enable TensorFlow CNN Inference

```bash
pip install -e ".[ml]"
```

### 3. Run the Streamlit App

```bash
streamlit run app.py
```

---

## Configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `NEUROSCAN_MODEL_PATH` | `brain_tumor_model.h5` | Local path to the trained Keras `.h5`/`.keras` model. |
| `NEUROSCAN_MODEL_GDRIVE_ID` | bundled Drive ID | Google Drive file ID used only when download is enabled in the sidebar. |

---

## Running Tests & Lint

```bash
ruff check neuroscan tests app.py
pytest -v
```

---

## Developers & License

- Originally developed by **Akshint**, **Dhruv**, and **Pranav**.
- Licensed under the [Apache License 2.0](LICENSE).

> **Disclaimer:** This tool is strictly for educational and research purposes. It is not a medical device and must not be used for clinical diagnosis. Always consult a qualified medical professional.
