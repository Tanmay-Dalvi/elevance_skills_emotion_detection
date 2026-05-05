import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
from detector import detect, detect_video

# PAGE CONFIG
st.set_page_config(layout="wide", page_title="Traffic Car Detector", page_icon="🚦")

# UI THEME (CSS)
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
    
    [data-testid="stSidebar"] .stMarkdown h1 {
        color: #f8fafc !important;
        font-size: 1.25rem !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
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

    /* Alert box */
    .alert-box {
        background-color: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.2);
        color: #f87171;
        padding: 1rem;
        border-radius: 8px;
        font-weight: 600;
        text-align: center;
        margin-top: 1.5rem;
        margin-bottom: 1.5rem;
    }

    /* Table styling */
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
    }
    .results-table td {
        padding: 0.75rem;
        border-bottom: 1px solid #334155;
        color: #f1f5f9;
    }
    .blue-car-row { background-color: rgba(59, 130, 246, 0.05); }

    /* Hide default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-title">Traffic Analysis System</h1>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Real-time vehicle and pedestrian monitoring with color-coded classification.</div>', unsafe_allow_html=True)

st.sidebar.title("Controls")
mode = st.sidebar.radio("Mode", ["📷 Image", "🎬 Video"])

st.sidebar.markdown("---")
st.sidebar.markdown("### Detection Legend")
st.sidebar.markdown("🔴 **Red rectangle** = Blue colored car")
st.sidebar.markdown("🔵 **Blue rectangle** = Any other car color")
st.sidebar.markdown("🟢 **Green rectangle** = Person detected")

st.sidebar.markdown("---")
st.sidebar.info("Model: YOLOv8 Nano (Pretrained COCO)")

if mode == "📷 Image":
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        with st.spinner("Analyzing image..."):
            result = detect(image_bgr)
            
        annotated_rgb = cv2.cvtColor(result["annotated"], cv2.COLOR_BGR2RGB)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-header">📥 Original Image</div>', unsafe_allow_html=True)
            st.image(image, use_container_width=True)
        with col2:
            st.markdown('<div class="section-header">🔍 Detection Result</div>', unsafe_allow_html=True)
            st.image(annotated_rgb, use_container_width=True)
            
        blue_cars = sum(1 for c in result["car_details"] if c["color"] == "Blue")
        
        # Metrics Cards
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f'<div class="custom-metric-card"><div class="metric-label">Total Cars</div><div class="metric-value">{result["car_count"]}</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="custom-metric-card"><div class="metric-label">People Detected</div><div class="metric-value">{result["person_count"]}</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="custom-metric-card"><div class="metric-label">Blue Cars Found</div><div class="metric-value">{blue_cars}</div></div>', unsafe_allow_html=True)
            
        # Alert Box
        if blue_cars > 0:
            st.markdown(f'<div class="alert-box">⚠️ {blue_cars} Blue car(s) detected — marked with RED rectangles</div>', unsafe_allow_html=True)
            
        # Car Details Table
        if result["car_details"]:
            st.markdown('<div class="section-header" style="margin-top: 2rem;">📋 Vehicle Details</div>', unsafe_allow_html=True)
            table_html = '<table class="results-table"><tr><th>Car #</th><th>Detected Color</th><th>Rectangle Color</th><th>Confidence %</th></tr>'
            for car in result["car_details"]:
                row_class = "blue-car-row" if car["color"] == "Blue" else ""
                rect_color = "Red" if car["color"] == "Blue" else "Blue"
                table_html += f'<tr class="{row_class}"><td>{car["id"]}</td><td>{car["color"]}</td><td>{rect_color}</td><td>{car["confidence"]}%</td></tr>'
            table_html += "</table>"
            st.markdown(table_html, unsafe_allow_html=True)

elif mode == "🎬 Video":
    uploaded_file = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])
    
    if uploaded_file is not None:
        st.markdown("### 📥 Original Video")
        st.video(uploaded_file)
        
        if st.button("▶ Analyze Video"):
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_file.read())
            video_path = tfile.name
            
            output_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
            
            progress_bar = st.progress(0, text="Analyzing video...")
            
            with st.spinner("Processing frames..."):
                summary = detect_video(video_path, output_path)
                progress_bar.progress(100, text="Analysis complete!")
                
            st.markdown("### 🔍 Detected Video")
            try:
                with open(output_path, 'rb') as v_file:
                    st.video(v_file.read())
            except Exception:
                st.error("Could not load output video.")
            
            m1, m2 = st.columns(2)
            with m1:
                st.markdown(f'<div class="custom-metric-card"><div class="metric-label">Max Cars in Frame</div><div class="metric-value">{summary["max_cars"]}</div></div>', unsafe_allow_html=True)
            with m2:
                st.markdown(f'<div class="custom-metric-card"><div class="metric-label">Max People in Frame</div><div class="metric-value">{summary["max_people"]}</div></div>', unsafe_allow_html=True)
                
            # Clean up
            try:
                os.unlink(video_path)
                os.unlink(output_path)
            except:
                pass
