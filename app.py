"""
app.py — Streamlit frontend for AI-Assisted Lymph Node Slide Analysis.

Provides an interactive web UI to:
  • Upload a lymph node slide image
  • Run tissue detection and ViT-based patch inference
  • Display the cancer probability heatmap overlay
  • Show prediction results, metrics, and download buttons

Usage:
    streamlit run app.py
"""

import os
import time
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from utils import DISCLAIMER, CLASS_NAMES, get_device
from infer_patch import load_model
from slide_heatmap import generate_heatmap


# ──────────────────────────────────────────────
#  Page Config
# ──────────────────────────────────────────────

st.set_page_config(
    page_title="Lymph Node AI — Cancer Detection",
    page_icon="🔬",
    layout="wide",
)

# ──────────────────────────────────────────────
#  Custom CSS
# ──────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 0.8rem;
    }
    .metric-card h3 {
        margin: 0;
        font-size: 0.9rem;
        opacity: 0.85;
    }
    .metric-card p {
        margin: 0.3rem 0 0 0;
        font-size: 1.6rem;
        font-weight: 700;
    }
    .tumor-detected {
        background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%) !important;
    }
    .no-tumor {
        background: linear-gradient(135deg, #27ae60 0%, #2ecc71 100%) !important;
    }
    .disclaimer-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
        color: #856404;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
#  Header
# ──────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🔬 AI-Assisted Lymph Node Slide Analysis</h1>
        ResNet18 CNN based cancer detection in histopathology slides
    </p>
</div>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown(f'<div class="disclaimer-box">{DISCLAIMER}</div>', unsafe_allow_html=True)


# ──────────────────────────────────────────────
#  Model Loading (cached)
# ──────────────────────────────────────────────

MODEL_PATH = os.path.join("models", "best_model_colab.pth")


@st.cache_resource
def load_cached_model():
    """Load the ViT model once and cache it across Streamlit reruns."""
    if not os.path.exists(MODEL_PATH):
        return None, None
    device = get_device()
    model, device = load_model(MODEL_PATH, device)
    return model, device


model, device = load_cached_model()

if model is None:
    st.error(
        f"⚠️ Trained model not found at `{MODEL_PATH}`. "
        "Please train the model first using `python train.py`."
    )
    st.info(
        "**Quick start:**\n"
        "1. Place image patches in `dataset/tumor/` and `dataset/normal/`\n"
        "2. Run: `python train.py --epochs 10 --max_samples 1000`\n"
        "3. Refresh this page"
    )
    st.stop()


# ──────────────────────────────────────────────
#  Sidebar — Settings
# ──────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Settings")

    patch_size = st.slider("Patch Size", 96, 448, 224, step=32,
                           help="Size of each analysis patch (pixels)")
    stride = st.slider("Stride", 56, 448, 224, step=28,
                       help="Sliding window step size (smaller = more overlap)")
    tissue_thresh = st.slider("Tissue Threshold", 0.1, 0.8, 0.3, step=0.05,
                              help="Min tissue fraction to analyse a patch")
    batch_size = st.slider("Batch Size", 4, 64, 16, step=4,
                           help="Inference batch size")

    st.markdown("---")
    st.markdown("**Model:** `resnet18`")
    st.markdown(f"**Device:** `{device}`")


# ──────────────────────────────────────────────
#  File Upload
# ──────────────────────────────────────────────

st.markdown("### 📤 Upload a Lymph Node Slide Image")
uploaded_file = st.file_uploader(
    "Choose a slide image (JPG, PNG)",
    type=["jpg", "jpeg", "png"],
    help="Upload a downsampled lymph node slide or a large tissue image"
)

if uploaded_file is not None:
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    # Read and display original
    original_pil = Image.open(tmp_path).convert("RGB")
    original_np = np.array(original_pil)
    
    # Auto-adjust parameters for small images
    h, w = original_np.shape[:2]
    if h < 500 or w < 500:
        st.warning(f"⚠️ Low resolution image detected ({w}x{h}). Analying with smaller patch size automatically.")
        # Override user settings for this run (visual only in UI, logic handled in backend if passed)
        # However, since we pass 'patch_size' to generate_heatmap, we should update it here.
        if patch_size > min(h, w):
           patch_size = min(h, w) // 2
           stride = patch_size // 2 
           # Ensure min size constraints
           if patch_size < 32: patch_size = 32
           if stride < 16: stride = 16
           st.info(f"Auto-adjusted: Patch Size={patch_size}, Stride={stride}")

    st.markdown("---")

    # ── Run Analysis ──
    with st.spinner("🔍 Analysing slide — this may take a moment..."):
        results = generate_heatmap(
            slide_path=tmp_path,
            model=model,
            device=device,
            patch_size=patch_size,
            stride=stride,
            tissue_threshold=tissue_thresh,
            batch_size=batch_size,
        )

    # Clean up temp file
    os.unlink(tmp_path)

    # ── Results Layout ──
    is_tumor = results["prediction"] == "Tumor Detected"
    css_class = "tumor-detected" if is_tumor else "no-tumor"

    # Metrics row
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)

    with col_m1:
        st.markdown(f"""
        <div class="metric-card {css_class}">
            <h3>Prediction</h3>
            <p>{'🔴 ' + results['prediction'] if is_tumor else '🟢 ' + results['prediction']}</p>
        </div>
        """, unsafe_allow_html=True)

    with col_m2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Max Tumor Probability</h3>
            <p>{results['max_prob']:.1%}</p>
        </div>
        """, unsafe_allow_html=True)

    with col_m3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Avg Tumor Probability</h3>
            <p>{results['avg_prob']:.1%}</p>
        </div>
        """, unsafe_allow_html=True)

    with col_m4:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Suspicious Patches</h3>
            <p>{results['suspicious']} / {results['total_patches']}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # Images side by side
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 🖼️ Original Slide")
        st.image(original_np, use_container_width=True)

    with col2:
        st.markdown("#### 🌡️ Cancer Probability Heatmap")
        # Convert BGR overlay to RGB for display
        overlay_rgb = cv2.cvtColor(results["overlay"], cv2.COLOR_BGR2RGB)
        st.image(overlay_rgb, use_container_width=True)

    # Additional info
    st.markdown("---")
    info_col1, info_col2 = st.columns(2)

    with info_col1:
        st.markdown("#### 📊 Analysis Details")
        st.markdown(f"""
        | Metric | Value |
        |---|---|
        | Total tissue patches | {results['total_patches']} |
        | Suspicious patches (>50%) | {results['suspicious']} |
        | Max tumor probability | {results['max_prob']:.4f} |
        | Average tumor probability | {results['avg_prob']:.4f} |
        | Inference time | {results['inference_sec']:.2f} s |
        | Patch size | {patch_size}×{patch_size} px |
        | Stride | {stride} px |
        """)

    with info_col2:
        st.markdown("#### 🌡️ Heatmap Only")
        heatmap_rgb = cv2.cvtColor(results["heatmap"], cv2.COLOR_BGR2RGB)
        st.image(heatmap_rgb, use_container_width=True)

    # Download button
    st.markdown("---")
    # Encode overlay as PNG bytes for download
    _, overlay_buffer = cv2.imencode(".png", results["overlay"])

    st.download_button(
        label="📥 Download Heatmap Overlay",
        data=overlay_buffer.tobytes(),
        file_name="heatmap_overlay.png",
        mime="image/png",
    )

else:
    # No file uploaded — show instructions
    st.info(
        "👆 Upload a lymph node slide image above to begin analysis.\n\n"
        "**Supported formats:** JPG, PNG  \n"
        "**Recommended:** Downsampled whole-slide images or large tissue regions"
    )


# ──────────────────────────────────────────────
#  Footer
# ──────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#aaa; font-size:0.85rem;'>"
    "B.Tech Final Year Project — AI-Assisted Lymph Node Pathology Slide Analysis<br>"
    "Powered by ResNet18 &amp; Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
