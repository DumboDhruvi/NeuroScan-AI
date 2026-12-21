"""Offline unit and UI smoke tests for NeuroScan AI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from neuroscan import (
    DEFAULT_IMAGE_SIZE,
    generate_demo_mri,
    load_keras_model,
    predict_mri,
    preprocess_mri_image,
)


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
def test_preprocess_mri_normalizes_modes(mode: str):
    img = Image.new(mode, (200, 180), 128)
    tensor = preprocess_mri_image(img)
    assert tensor.shape == (1, DEFAULT_IMAGE_SIZE[0], DEFAULT_IMAGE_SIZE[1], 3)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0


def test_preprocess_rejects_non_image():
    with pytest.raises(TypeError):
        preprocess_mri_image("not-an-image")  # type: ignore[arg-type]


def test_demo_mri_offline_heuristic_distinguishes_scenarios():
    normal_img = generate_demo_mri("normal")
    tumor_img = generate_demo_mri("tumor")

    normal_res = predict_mri(normal_img, model=None)
    tumor_res = predict_mri(tumor_img, model=None)

    assert normal_res.backend == "offline-demo-heuristic"
    assert tumor_res.backend == "offline-demo-heuristic"
    assert not normal_res.tumor_detected
    assert tumor_res.tumor_detected
    assert tumor_res.probability > normal_res.probability
    assert "label" in tumor_res.to_dict()


def test_predict_mri_with_mocked_keras_model():
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([[0.87]], dtype=np.float32)

    img = generate_demo_mri("normal")
    res = predict_mri(img, model=mock_model, threshold=0.5)
    assert res.backend == "tensorflow-keras"
    assert res.tumor_detected is True
    assert res.confidence == pytest.approx(0.87, rel=1e-3)
    mock_model.predict.assert_called_once()


def test_predict_mri_invalid_threshold():
    with pytest.raises(ValueError):
        predict_mri(generate_demo_mri("normal"), threshold=1.2)


def test_load_keras_model_returns_none_without_download_or_tf(tmp_path):
    assert load_keras_model(model_path=str(tmp_path / "missing.h5"), allow_download=False) is None


def test_streamlit_app_smoke():
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = streamlit_testing.AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert any("NeuroScan AI" in title.value for title in at.title)
