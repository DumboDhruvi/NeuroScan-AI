# Changelog

All notable changes to **NeuroScan-AI** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-21

### Added
- **Reusable Inference Package** (`neuroscan/`): `preprocess_mri_image()`, lazy optional `load_keras_model()` with local cache check and env var overrides (`NEUROSCAN_MODEL_PATH`, `NEUROSCAN_MODEL_GDRIVE_ID`), `ScanResult`, `predict_mri()`, deterministic `generate_demo_mri()`, and offline demo heuristic fallback.
- **Interactive Demo Mode** in `app.py` (Normal vs. Focal Lesion synthetic MRI scans) alongside MRI file upload, adjustable detection threshold, and clear backend indicator.
- **Offline Test Suite** (`tests/test_inference.py`): 9 tests covering RGB/grayscale/RGBA preprocessing, heuristic differentiation, mocked Keras inference, validation, and Streamlit `AppTest` smoke testing.
- **CI Workflow** (`.github/workflows/ci.yml`) running `ruff` and `pytest` on Python 3.11 & 3.12.
- Added `pyproject.toml`, `.gitignore`, `.env.example`, and polished `README.md`.

### Fixed
- Fixed crash when uploading grayscale (`L`) or `RGBA` MRI images by converting all inputs to `RGB` before resizing and normalizing.
- Stopped `gdown.download()` from re-downloading the model on every cold start when cached locally.
- Replaced deprecated `st.image(..., use_column_width=True)` with `use_container_width=True`.
- Fixed text contrast inside `.result-box` cards in `style.css`.
