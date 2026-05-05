from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import pandas as pd
import numpy as np
import streamlit as st
from PIL import Image

from analyze import analyze_person

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "sample_images"
MODEL_DIR = BASE_DIR / "model"

SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FLAG_MAP = {
    "Indian": "🇮🇳",
    "American": "🇺🇸",
    "African": "🌍",
    "Asian": "🌏",
    "Latino": "🌎",
    "Middle Eastern": "🟣",
    "Other": "⚪",
}

BADGE_CLASS = {
    "Indian": "badge-indian",
    "American": "badge-american",
    "African": "badge-african",
    "Asian": "badge-asian",
    "Latino": "badge-latino",
    "Middle Eastern": "badge-middle-eastern",
    "Other": "badge-other",
}

EMOJI_MAP = {
    "angry": "😠",
    "disgust": "🤢",
    "fear": "😨",
    "happy": "😊",
    "sad": "😔",
    "surprise": "😲",
    "neutral": "😐",
}

st.set_page_config(layout="wide", page_title="Nationality Detector", page_icon="🌍")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Main app background */
    .stApp {
        background-color: #0f172a;
        color: #f1f5f9;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #1e293b;
        border-right: 1px solid #334155;
    }
    
    [data-testid="stSidebar"] .stMarkdown h2 {
        color: #f8fafc !important;
        font-size: 1rem !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
        margin-bottom: 1.5rem !important;
    }

    /* Center the title */
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 1rem;
        color: #f8fafc;
        letter-spacing: -0.025em;
    }
    
    .subtitle {
        text-align: center;
        color: #94a3b8;
        margin-bottom: 2.5rem;
        font-size: 1.1rem;
    }

    /* Card styling */
    .custom-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }

    /* Button styling */
    .stButton > button {
        background-color: #334155;
        color: #f1f5f9;
        border: 1px solid #475569;
        border-radius: 8px;
        font-weight: 600;
        height: 3rem;
        width: 100%;
        transition: all 0.2s;
        text-transform: uppercase;
        font-size: 0.875rem;
    }
    
    .stButton > button:hover {
        background-color: #475569;
        border-color: #64748b;
        color: #ffffff;
    }

    /* Section headers */
    .section-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-bottom: 1.25rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        border-bottom: 1px solid #334155;
        padding-bottom: 0.5rem;
    }

    /* Badge styling */
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        color: white;
        margin-bottom: 1rem;
    }
    .badge-indian { background: #ea580c; }
    .badge-american { background: #2563eb; }
    .badge-african { background: #16a34a; }
    .badge-asian { background: #d97706; }
    .badge-latino { background: #dc2626; }
    .badge-middle-eastern { background: #9333ea; }
    .badge-other { background: #4b5563; }

    /* Result box */
    .result-box {
        background-color: #0f172a;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 1.25rem;
        margin-top: 1rem;
    }
    
    .result-row {
        display: flex;
        justify-content: space-between;
        margin-bottom: 0.75rem;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 0.5rem;
    }
    
    .label { color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .value { color: #f8fafc; font-weight: 600; }

    .swatch {
        display: inline-block;
        width: 14px;
        height: 14px;
        border-radius: 3px;
        margin-right: 8px;
        border: 1px solid #334155;
    }

    /* Hide default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "uploaded_image_bytes" not in st.session_state:
    st.session_state.uploaded_image_bytes = None
if "uploaded_file_name" not in st.session_state:
    st.session_state.uploaded_file_name = None
if "uploaded_dimensions" not in st.session_state:
    st.session_state.uploaded_dimensions = None


def _load_image_from_upload(uploaded_file) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    image_bytes = uploaded_file.getvalue()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    rgb = np.array(image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    dimensions = (image.width, image.height)
    return rgb, bgr, dimensions


def _nationality_badge(nationality: str) -> tuple[str, str]:
    return FLAG_MAP.get(nationality, "⚪"), BADGE_CLASS.get(nationality, BADGE_CLASS["Other"])


def _emotion_text(emotion: str) -> str:
    emoji = EMOJI_MAP.get(emotion, "🙂")
    return f"{emoji} {emotion.title()}"


st.markdown('<h1 class="main-title">Identity & Nationality Analysis</h1>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Biometric profiling with automated ethnicity, emotion, and age detection.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Scanner Controls")
    uploaded_file = st.file_uploader("Upload Subject Image", type=["jpg", "jpeg", "png"])
    show_breakdown = st.checkbox("Show Race Probability Breakdown", value=False)
    with st.expander("Supported Nationalities"):
        st.markdown(
            "- Indian\n- American\n- African\n- Asian\n- Latino\n- Middle Eastern"
        )

if uploaded_file is not None:
    rgb_image, bgr_image, dimensions = _load_image_from_upload(uploaded_file)
    st.session_state.uploaded_image_bytes = uploaded_file.getvalue()
    st.session_state.uploaded_file_name = uploaded_file.name
    st.session_state.uploaded_dimensions = dimensions
else:
    rgb_image = None
    bgr_image = None

left_col, right_col = st.columns(2, gap="large")

with left_col:
    st.markdown('<div class="section-header">📥 Input Preview</div>', unsafe_allow_html=True)
    if rgb_image is not None:
        st.image(rgb_image, use_container_width=True)
        st.caption(f"File: {st.session_state.uploaded_file_name} | Dimensions: {st.session_state.uploaded_dimensions[0]} x {st.session_state.uploaded_dimensions[1]}")
    else:
        st.info("Upload a JPG, JPEG, or PNG image to begin.")
    analyze_clicked = st.button("Start Analysis", use_container_width=True)

    if analyze_clicked:
        if bgr_image is None:
            st.warning("Please upload an image first.")
        else:
            with st.spinner("Scanning identity..."):
                st.session_state.analysis_result = analyze_person(bgr_image)
            st.success("Analysis complete.")

with right_col:
    st.markdown('<div class="section-header">📊 Analysis Results</div>', unsafe_allow_html=True)
    result = st.session_state.analysis_result
    if result is None:
        st.info("Results will appear here after analysis.")
    else:
        nationality = result.get("nationality", "Other")
        flag, badge_class = _nationality_badge(nationality)
        st.markdown(
            f'<div class="badge {badge_class}">{flag} {nationality}</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        
        st.markdown(f'<div class="result-row"><span class="label">Nationality</span><span class="value">{nationality}</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result-row"><span class="label">Emotion</span><span class="value">{_emotion_text(result.get("emotion", "unknown"))}</span></div>', unsafe_allow_html=True)

        # Show age for Indian and American only
        age_value = result.get("age")
        if nationality in {"Indian", "American"} and age_value is not None:
            try:
                st.markdown(f'<div class="result-row"><span class="label">Predicted Age</span><span class="value">{int(age_value)} years</span></div>', unsafe_allow_html=True)
            except (ValueError, TypeError):
                pass

        # Show dress color for Indian and African only
        if nationality in {"Indian", "African"} and result.get("dress_color"):
            color_name = result.get("dress_color", "unknown")
            color_hex = result.get("dress_color_hex", "#808080")
            st.markdown(
                f'<div class="result-row"><span class="label">Dress Colour</span><span class="value"><span class="swatch" style="background:{color_hex}"></span>{color_name.title()}</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown('</div>', unsafe_allow_html=True)

        if show_breakdown:
            st.markdown('<div style="margin: 2rem 0;"></div>', unsafe_allow_html=True)
            st.markdown('<div class="section-header">📉 Probability Breakdown</div>', unsafe_allow_html=True)
            race_series = pd.Series(result.get("race_probabilities", {}), name="probability")
            st.bar_chart(race_series)

        st.markdown('<div style="margin-top: 2rem;"></div>', unsafe_allow_html=True)
        st.info("Note: Biometric features (Age/Dress) are conditionally extracted based on predicted nationality.")
