"""NeuroScan AI — Streamlit web interface for brain tumor MRI analysis."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from neuroscan import __version__, generate_demo_mri, load_keras_model, predict_mri

st.set_page_config(
    page_title="NeuroScan AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = Path(__file__).resolve().parent / "style.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource
def get_model(allow_download: bool = False):
    return load_keras_model(allow_download=allow_download)


st.title("🧠 NeuroScan AI — Brain Tumor MRI Detection")
st.caption(
    "Educational & research tool for analyzing axial brain MRI scans. "
    "Runs seamlessly offline in Demo Mode when TensorFlow or the trained model file is not present."
)

with st.sidebar:
    st.markdown(f"### NeuroScan AI `v{__version__}`")
    threshold = st.slider("Detection threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05)
    allow_download = st.checkbox(
        "Download CNN model from Google Drive (requires TensorFlow & gdown)",
        value=False,
    )
    model = get_model(allow_download=allow_download)
    if model is not None:
        st.success("Backend: TensorFlow Keras CNN")
    else:
        st.info("Backend: Offline Demo Heuristic (install `tensorflow` & model for real CNN inference)")

    st.markdown("---")
    st.markdown(
        "**Model Card**\n"
        "- Architecture: Custom 4-layer CNN\n"
        "- Input Size: `150 x 150 x 3` (RGB)\n"
        "- Reported Validation Accuracy: `92.68%`\n"
        "- License: Apache-2.0"
    )
    st.markdown("---")
    st.warning("Disclaimer: Not a medical device. Always consult a qualified clinician.")

tab_upload, tab_demo = st.tabs(["Upload MRI Scan", "Interactive Demo Mode"])


def _render_analysis(image: Image.Image, label_prefix: str = "") -> None:
    col_img, col_res = st.columns([2, 3])
    with col_img:
        st.image(image, caption=f"{label_prefix}MRI Scan ({image.size[0]}×{image.size[1]}, mode={image.mode})", use_container_width=True)
    with col_res:
        result = predict_mri(image, model=model, threshold=threshold)
        st.subheader("Analysis Report")
        if result.tumor_detected:
            st.error(f"⚠️ {result.label}")
            box_class = "tumor"
        else:
            st.success(f"✅ {result.label}")
            box_class = "healthy"

        st.markdown(
            f"""
            <div class="result-box {box_class}">
                <h3>{result.label}</h3>
                <p><strong>Confidence:</strong> {result.confidence * 100:.2f}% (raw score: {result.probability:.3f})</p>
                <p><strong>Engine:</strong> <code>{result.backend}</code></p>
                <p>{result.recommendation}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(float(result.confidence))


with tab_upload:
    uploaded_file = st.file_uploader(
        "Upload an axial brain MRI image (PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"],
    )
    if uploaded_file is not None:
        uploaded_img = Image.open(uploaded_file)
        _render_analysis(uploaded_img, label_prefix="Uploaded ")
    else:
        st.info("Upload an MRI image above, or try the **Interactive Demo Mode** tab to test instantly.")

with tab_demo:
    scenario = st.radio(
        "Choose a synthetic MRI demo scan",
        options=["normal", "tumor"],
        format_func=lambda s: "Normal Brain MRI (synthetic)" if s == "normal" else "Focal Lesion / Tumor MRI (synthetic)",
        horizontal=True,
    )
    demo_img = generate_demo_mri(scenario=scenario)
    _render_analysis(demo_img, label_prefix="Demo ")
