"""Streamlit dashboard for real-time drowsiness detection."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

import streamlit_detector as detector


BASE_DIR = Path(__file__).resolve().parent


st.set_page_config(page_title="Driver Drowsiness Detection", page_icon="🚗", layout="wide")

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
    
    .metric-label {
        color: #94a3b8 !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.5rem !important;
    }
    
    .metric-value {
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
    
    .status-safe { color: #22c55e; font-weight: 600; }
    .status-warn { color: #eab308; font-weight: 600; }
    .status-danger { color: #ef4444; font-weight: 700; }

    /* Hide default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


def _sidebar() -> detector.DetectionConfig:
    st.sidebar.markdown("## Controls")
    st.sidebar.caption("Tune the detector using the original repo thresholds.")

    eye_threshold = st.sidebar.slider("Eye aspect ratio threshold", 0.15, 0.45, 0.30, 0.01)
    yawn_threshold = st.sidebar.slider("Yawn threshold", 10.0, 40.0, 20.0, 1.0)
    consecutive_frames = st.sidebar.slider("Consecutive sleepy frames", 1, 15, 5, 1)
    debug = st.sidebar.checkbox("Show debug overlays", value=False)

    st.sidebar.markdown(
        """
        <div class="legend-box">
            <div style="font-weight:600; color:#f8fafc; font-size:0.75rem; letter-spacing:0.1em; margin-bottom:0.75rem; text-transform:uppercase;">Detection Legend</div>
            <div class="legend-row"><span>🟢 Awake</span><span class="status-safe">ACTIVE</span></div>
            <div class="legend-row"><span>🟡 Yawning</span><span class="status-warn">WARNING</span></div>
            <div class="legend-row"><span>🔴 Sleeping</span><span class="status-danger">DANGER</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    return detector.DetectionConfig(
        eye_threshold=eye_threshold,
        yawn_threshold=yawn_threshold,
        consecutive_frames=consecutive_frames,
        debug=debug,
    )


def _metric_cards(summary: dict) -> None:
    cols = st.columns(5)
    metrics = [
        ("Total Faces", summary.get("total_people", 0)),
        ("Awake", summary.get("awake_count", 0)),
        ("Sleeping", summary.get("sleeping_count", 0)),
        ("Drowsy", summary.get("drowsy_count", 0)),
        ("Yawning", summary.get("yawning_count", 0)),
    ]
    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown(
                f'<div class="custom-metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>',
                unsafe_allow_html=True,
            )


def _results_table(detections: list[dict]) -> None:
    if not detections:
        st.info("No faces detected in the uploaded media.")
        return

    rows = []
    for row in detections:
        rows.append(
            {
                "Face": row["face_id"],
                "Status": row["status"],
                "EAR": row["ear"],
                "Yawn": row["yawn"],
                "BBox": row["bbox"],
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)


def _status_banner(summary: dict) -> None:
    if summary.get("alert"):
        st.error("Drowsiness alert triggered. A face was classified as sleeping or yawning.")
    else:
        st.success("No drowsiness alert detected in the current media.")


def _handle_image_mode(config: detector.DetectionConfig) -> None:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"])
    if not uploaded:
        return

    file_bytes = uploaded.getvalue()
    image_array = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    if image_array is None:
        st.error("Could not read the uploaded image.")
        return

    annotated, detections, _, summary = detector.process_frame(image_array, config)
    _metric_cards(summary)
    _status_banner(summary)

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="section-header">📷 Original Image</div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB), use_container_width=True)
    with right:
        st.markdown('<div class="section-header">🔍 Detection Result</div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

    _results_table(detections)


def _handle_video_mode(config: detector.DetectionConfig) -> None:
    uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"])
    if not uploaded:
        return

    uploaded_bytes = uploaded.getvalue()
    st.video(uploaded_bytes)

    if st.button("Analyze Video", type="primary"):
        temp_output = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp_output.close()
        output_path = Path(temp_output.name)
        progress = st.progress(0)
        status = st.empty()

        def _progress_callback(processed: int, total: int) -> None:
            if total:
                progress.progress(min(int(processed / total * 100), 100))

        # Process video frame by frame using the repo's original EAR/yawn logic.
        summary = detector.process_video_file(uploaded_bytes, config, output_path, _progress_callback)

        status.success("Video processing complete.")
        progress.progress(100)

        st.session_state["annotated_video_path"] = str(output_path)
        st.session_state["video_summary"] = summary

    summary = st.session_state.get("video_summary")
    annotated_path = st.session_state.get("annotated_video_path")
    if summary:
        _metric_cards(summary)
        _status_banner({"alert": summary.get("sleeping_count", 0) > 0 or summary.get("yawning_count", 0) > 0})
        if annotated_path and Path(annotated_path).exists():
            st.subheader("Annotated Video")
            st.video(Path(annotated_path).read_bytes())


def main() -> None:
    st.markdown('<h1 class="main-title">Drowsiness Detection System</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Real-time driver fatigue monitoring with automated EAR & yawn analysis.</div>',
        unsafe_allow_html=True,
    )

    config = _sidebar()

    mode = st.radio("Mode", ["Image", "Video"], horizontal=True)

    try:
        detector.load_detectors()
    except Exception as exc:
        st.error(f"Detection assets could not be loaded: {exc}")
        st.stop()

    if mode == "Image":
        _handle_image_mode(config)
    else:
        _handle_video_mode(config)


if __name__ == "__main__":
    main()