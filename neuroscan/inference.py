"""Brain MRI preprocessing, optional TensorFlow/gdown model loading, and demo fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DEFAULT_IMAGE_SIZE: tuple[int, int] = (150, 150)
DEFAULT_GDRIVE_FILE_ID = "16TsTtcWskH8HTiM1K3FI12EPK1hR3Fb0"
DEFAULT_MODEL_PATH = "brain_tumor_model.h5"


@dataclass(frozen=True)
class ScanResult:
    """Structured result returned by NeuroScan MRI analysis."""

    label: str
    tumor_detected: bool
    probability: float
    confidence: float
    recommendation: str
    backend: str
    image_size: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "tumor_detected": self.tumor_detected,
            "probability": round(self.probability, 4),
            "confidence": round(self.confidence, 4),
            "recommendation": self.recommendation,
            "backend": self.backend,
            "image_size": list(self.image_size),
        }


def preprocess_mri_image(
    image: Image.Image,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> np.ndarray:
    """Convert any PIL image (RGB, grayscale, RGBA) to a normalized CNN batch tensor."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL.Image.Image instance.")

    rgb = image.convert("RGB").resize(target_size)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def load_keras_model(
    model_path: str | None = None,
    gdrive_file_id: str | None = None,
    allow_download: bool = False,
) -> Any | None:
    """Lazily load a local Keras model (optionally downloading via gdown if requested)."""
    resolved_path = Path(model_path or os.environ.get("NEUROSCAN_MODEL_PATH", DEFAULT_MODEL_PATH))
    file_id = gdrive_file_id or os.environ.get("NEUROSCAN_MODEL_GDRIVE_ID", DEFAULT_GDRIVE_FILE_ID)

    try:
        import tensorflow as tf  # type: ignore[import-not-found]
    except ImportError:
        return None

    if not resolved_path.exists():
        if not allow_download or not file_id:
            return None
        try:
            import gdown  # type: ignore[import-not-found]
        except ImportError:
            return None
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, str(resolved_path), quiet=True)
        if not resolved_path.exists():
            return None

    return tf.keras.models.load_model(str(resolved_path))


def _offline_heuristic_probability(batch_tensor: np.ndarray) -> float:
    """Deterministic intensity/contrast heuristic used only when TensorFlow/model is absent."""
    gray = batch_tensor[0].mean(axis=2)
    h, w = gray.shape
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4
    center = gray[y0:y1, x0:x1]
    peak_fraction = float(np.mean(center > 0.78))
    contrast = float(np.std(center))
    # Map localized bright focal mass signals into [0.08, 0.94]
    raw_score = 0.12 + 4.8 * peak_fraction + 0.65 * max(0.0, contrast - 0.18)
    return float(np.clip(raw_score, 0.08, 0.94))


def predict_mri(
    image: Image.Image,
    model: Any | None = None,
    threshold: float = 0.5,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> ScanResult:
    """Analyze a brain MRI scan using a Keras model or deterministic offline demo fallback."""
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    batch = preprocess_mri_image(image, target_size=target_size)

    if model is not None:
        raw_pred = model.predict(batch, verbose=0)
        probability = float(np.clip(np.asarray(raw_pred).reshape(-1)[0], 0.0, 1.0))
        backend = "tensorflow-keras"
    else:
        probability = _offline_heuristic_probability(batch)
        backend = "offline-demo-heuristic"

    tumor_detected = probability > threshold
    confidence = probability if tumor_detected else (1.0 - probability)
    label = "Tumor Detected" if tumor_detected else "No Tumor Detected"
    recommendation = (
        "Abnormality flagged. Please consult a qualified neurologist/radiologist for clinical evaluation."
        if tumor_detected
        else "Scan appears within normal heuristic/model bounds. Consult a clinician for any symptoms."
    )

    return ScanResult(
        label=label,
        tumor_detected=tumor_detected,
        probability=probability,
        confidence=confidence,
        recommendation=recommendation,
        backend=backend,
        image_size=target_size,
    )


def generate_demo_mri(scenario: str = "normal", size: tuple[int, int] = (240, 240)) -> Image.Image:
    """Generate a synthetic axial brain MRI-like image for offline demos and tests."""
    img = Image.new("RGB", size, (8, 10, 14))
    draw = ImageDraw.Draw(img)
    w, h = size
    cx, cy = w // 2, h // 2

    # Outer skull & cortical oval
    draw.ellipse((w * 0.14, h * 0.08, w * 0.86, h * 0.92), fill=(52, 56, 62), outline=(145, 150, 158), width=4)
    draw.ellipse((w * 0.19, h * 0.13, w * 0.81, h * 0.87), fill=(88, 92, 100))
    # Subtle hemispheres & ventricles
    draw.line((cx, int(h * 0.15), cx, int(h * 0.85)), fill=(35, 38, 44), width=3)
    draw.ellipse((cx - w * 0.08, cy - h * 0.12, cx - w * 0.01, cy + h * 0.06), fill=(32, 35, 40))
    draw.ellipse((cx + w * 0.01, cy - h * 0.12, cx + w * 0.08, cy + h * 0.06), fill=(32, 35, 40))

    if scenario == "tumor":
        # Bright focal hyperintense lesion in upper-right central quadrant
        draw.ellipse((cx + w * 0.03, cy - h * 0.22, cx + w * 0.25, cy + h * 0.02), fill=(238, 240, 245))
        draw.ellipse((cx + w * 0.06, cy - h * 0.18, cx + w * 0.21, cy - h * 0.02), fill=(252, 252, 255))

    return img.filter(ImageFilter.GaussianBlur(radius=2.0))
