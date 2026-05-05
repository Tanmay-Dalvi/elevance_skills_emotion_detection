from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from carnivore_list import CARNIVORES
from detect import detect_animals_in_image, detect_animals_in_video

st.set_page_config(page_title="Animal Detection System", page_icon="🐾", layout="wide")


def inject_css() -> None:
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
        
        [data-testid="stSidebar"] .stMarkdown h3 {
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

        /* Metric styling - Symmetrical */
        [data-testid="stMetric"], .custom-metric-card {
            background-color: #1e293b;
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 1.5rem 1rem !important;
            text-align: center;
            height: 130px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
        }
        
        [data-testid="stMetricLabel"] {
            color: #94a3b8 !important;
            font-size: 0.8rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            margin-bottom: 0.5rem !important;
        }
        
        [data-testid="stMetricValue"] {
            color: #f8fafc !important;
            font-size: 1.75rem !important;
            font-weight: 700 !important;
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

        /* Table/Dataframe styling */
        .results-table {
            width: 100%;
            border-collapse: collapse;
            background-color: #1e293b;
            border-radius: 8px;
            overflow: hidden;
            margin: 1rem 0;
        }
        
        .results-table th {
            background-color: #334155;
            color: #94a3b8;
            padding: 0.75rem;
            text-align: left;
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        
        .results-table td {
            padding: 0.75rem;
            border-bottom: 1px solid #334155;
            color: #f1f5f9;
        }
        
        .carnivore-row { background-color: rgba(239, 68, 68, 0.05); }
        .herbivore-row { background-color: rgba(34, 197, 94, 0.05); }

        /* Legend box */
        .legend-box {
            background-color: #0f172a;
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 1rem;
            margin-top: 2rem;
        }
        
        .legend-row {
            display: flex;
            justify-content: space-between;
            margin-bottom: 0.5rem;
            font-size: 0.8rem;
            color: #94a3b8;
        }
        
        .legend-green { color: #22c55e; font-weight: 600; }
        .legend-red { color: #ef4444; font-weight: 600; }

        /* Hide default elements */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)


def load_image_from_upload(uploaded_file) -> np.ndarray:
    image = Image.open(uploaded_file).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def save_upload_to_temp(uploaded_file, suffix: str) -> str:
    temp_dir = Path(tempfile.gettempdir()) / "task2_animal_detection"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_file = temp_dir / f"{uuid.uuid4().hex}{suffix}"
    temp_file.write_bytes(uploaded_file.getbuffer())
    return str(temp_file)


def build_results_table(detections: List[Dict[str, object]]) -> str:
    rows = [
        "<table class='results-table'>",
        "<thead><tr><th>Animal</th><th>Confidence</th><th>Type</th></tr></thead>",
        "<tbody>",
    ]
    for detection in detections:
        animal = str(detection["name"]).upper()
        confidence = f"{float(detection['confidence']) * 100:.1f}%"
        is_carnivore = bool(detection["is_carnivore"])
        row_class = "carnivore-row" if is_carnivore else "herbivore-row"
        animal_type = "Carnivore" if is_carnivore else "Herbivore"
        rows.append(
            f"<tr class='{row_class}'><td>{animal}</td><td>{confidence}</td><td>{animal_type}</td></tr>"
        )
    rows.extend(["</tbody>", "</table>"])
    return "".join(rows)


def show_detection_alert(detections: List[Dict[str, object]]) -> None:
    carnivores = [d["name"] for d in detections if d["is_carnivore"]]
    if carnivores:
        unique_carnivores = ", ".join(sorted(set(str(name).upper() for name in carnivores)))
        st.error(f"⚠️ ALERT: {len(carnivores)} carnivorous animal(s) detected! {unique_carnivores}")


def summarize_detections(detections: List[Dict[str, object]]) -> Dict[str, object]:
    total = len(detections)
    carnivores = [d for d in detections if d["is_carnivore"]]
    herbivores = total - len(carnivores)
    carnivore_species = sorted({str(d["name"]) for d in carnivores})
    unique_animals = sorted({str(d["name"]) for d in detections})
    return {
        "total": total,
        "carnivores": len(carnivores),
        "herbivores": herbivores,
        "carnivore_species": carnivore_species,
        "unique_animals": unique_animals,
    }


inject_css()

st.markdown('<h1 class="main-title">Animal Detection System</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">AI-powered wildlife monitoring with instant carnivore alerts.</div>',
    unsafe_allow_html=True,
)

st.sidebar.markdown("<h3>Control Panel</h3>", unsafe_allow_html=True)
mode = st.sidebar.radio("Detection Mode", ["📷 Image Mode", "🎬 Video Mode"], index=0)
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.45, 0.01)

st.sidebar.markdown(
    """
    <div class="legend-box">
        <div style="font-weight:600; color:#f8fafc; font-size:0.75rem; letter-spacing:0.1em; margin-bottom:0.75rem; text-transform:uppercase;">Detection Legend</div>
        <div class="legend-row"><span>🟢 HERBIVORE</span><span class="legend-green">GREEN BOX</span></div>
        <div class="legend-row"><span>🔴 CARNIVORE</span><span class="legend-red">RED BOX</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if mode == "📷 Image Mode":
    uploaded_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_image is not None:
        image_bgr = load_image_from_upload(uploaded_image)
        annotated_image, detections = detect_animals_in_image(image_bgr, confidence_threshold=confidence_threshold)
        stats = summarize_detections(detections)

        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown("<div class='panel-box'><h3>ORIGINAL IMAGE</h3></div>", unsafe_allow_html=True)
            st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
        with right_col:
            st.markdown("<div class='panel-box'><h3>ANNOTATED IMAGE</h3></div>", unsafe_allow_html=True)
            st.image(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB), use_container_width=True)

        st.markdown('<div class="section-header">📊 Detection Statistics</div>', unsafe_allow_html=True)
        stat_cols = st.columns(3)
        stat_cols[0].metric("Total Animals", stats["total"])
        stat_cols[1].metric("Carnivores", stats["carnivores"])
        stat_cols[2].metric("Herbivores", stats["herbivores"])

        st.markdown('<div style="margin: 2rem 0;"></div>', unsafe_allow_html=True)
        show_detection_alert(detections)

        st.markdown('<div class="section-header">📋 Results Table</div>', unsafe_allow_html=True)
        if detections:
            st.markdown(build_results_table(detections), unsafe_allow_html=True)
        else:
            st.info("No animal-related detections matched the selected threshold.")

        st.markdown(
            f"<div class='small-note'>Carnivore list loaded: {', '.join(CARNIVORES).upper()}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("Upload a JPG, JPEG, or PNG image to start detection.")

else:
    uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if uploaded_video is not None:
        input_video_path = save_upload_to_temp(uploaded_video, Path(uploaded_video.name).suffix)
        st.markdown("<div class='panel-box'><h3>ORIGINAL VIDEO</h3></div>", unsafe_allow_html=True)
        st.video(input_video_path)

        if st.button("Run Detection", use_container_width=True):
            progress_bar = st.progress(0)
            status = st.empty()

            output_video_path = str(Path(tempfile.gettempdir()) / "task2_animal_detection" / f"annotated_{uuid.uuid4().hex}.mp4")

            def update_progress(processed_frames: int, total_frames: int) -> None:
                if total_frames > 0:
                    percent = int((processed_frames / total_frames) * 100)
                    progress_bar.progress(min(percent, 100))
                    status.text(f"Processing video frame {processed_frames}/{total_frames}...")
                else:
                    progress_bar.progress(min(processed_frames % 100, 99))
                    status.text(f"Processing video frame {processed_frames}...")

            status.text("Processing video frame by frame...")
            output_video_path, collected_detections = detect_animals_in_video(
                input_video_path,
                output_video_path,
                confidence_threshold=confidence_threshold,
                progress_callback=update_progress,
            )
            progress_bar.progress(100)
            status.text("Processing complete.")

            st.markdown("<div class='panel-box'><h3>ANNOTATED VIDEO</h3></div>", unsafe_allow_html=True)
            st.video(output_video_path)

            unique_animals = sorted({str(d["name"]) for d in collected_detections})
            carnivore_species = sorted({str(d["name"]) for d in collected_detections if d["is_carnivore"]})

            summary_cols = st.columns(2)
            summary_cols[0].metric("TOTAL UNIQUE ANIMALS", len(unique_animals))
            summary_cols[1].metric("CARNIVORE SPECIES", len(carnivore_species))

            if collected_detections:
                show_detection_alert(collected_detections)
                st.markdown(
                    f"<div class='small-note'>Unique animals detected: {', '.join(unique_animals).upper() or 'NONE'}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='small-note'>Carnivore species found: {', '.join(carnivore_species).upper() or 'NONE'}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("No animal-related detections were found in the sampled frames.")
    else:
        st.info("Upload an MP4, AVI, or MOV file to start video detection.")
