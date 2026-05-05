import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import detector

st.set_page_config(layout="wide", page_title="Sign Language Detector", page_icon="🤟")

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

        /* Status bar */
        .status-bar {
            text-align: center;
            padding: 0.75rem;
            margin-bottom: 2rem;
            font-weight: 600;
            border-radius: 8px;
            font-size: 0.875rem;
        }
        .status-active {
            background-color: rgba(34, 197, 94, 0.1);
            color: #4ade80;
            border: 1px solid rgba(34, 197, 94, 0.2);
        }
        .status-inactive {
            background-color: rgba(239, 68, 68, 0.1);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.2);
        }

        /* Result card */
        .result-card {
            background-color: #1e293b;
            padding: 2rem;
            border-radius: 12px;
            border: 1px solid #334155;
            text-align: center;
            margin-bottom: 1.5rem;
        }
        .giant-emoji {
            font-size: 5rem;
            margin-bottom: 1rem;
        }
        .gesture-name {
            color: #f8fafc;
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }
        .gesture-meaning {
            color: #94a3b8;
            font-size: 1rem;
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
        }
        .stButton > button:hover {
            background-color: #475569;
            border-color: #64748b;
            color: #ffffff;
        }

        /* Progress bar */
        .stProgress > div > div > div > div {
            background-color: #3b82f6;
        }

        /* Hide default elements */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)

st.markdown('<h1 class="main-title">Sign Language Recognition</h1>', unsafe_allow_html=True)
st.markdown('<div style="text-align: center; color: #94a3b8; margin-bottom: 2rem;">Real-time hand gesture analysis powered by AI.</div>', unsafe_allow_html=True)

is_active, status_msg = detector.check_time_window()

if is_active:
    st.markdown(f'<div class="status-bar status-active">✅ {status_msg}</div>', unsafe_allow_html=True)
else:
    st.markdown(f'<div class="status-bar status-inactive">⏰ {status_msg}</div>', unsafe_allow_html=True)
    st.warning("System is currently offline.")
    st.stop()

st.sidebar.title("Settings")
mode = st.sidebar.radio("Mode", ["📷 Image Upload", "📹 Live Camera"])

with st.sidebar.expander("📖 Gesture Guide"):
    for key, val in detector.GESTURES.items():
        st.write(f"{val['emoji']} **{key}**: {val['meaning']}")

st.sidebar.info("Using: MediaPipe Gesture Recognizer (Pretrained)")

def display_result(result, is_camera=False):
    if result.get("detected"):
        st.markdown(f"""
        <div class="result-card">
            <div class="giant-emoji">{result['emoji']}</div>
            <div class="gesture-name">{result['gesture']}</div>
            <div class="gesture-meaning">{result['meaning']}</div>
            <div style="color: #94a3b8; font-size: 0.875rem;">
                <strong>Hand Alignment:</strong> {result['hand']} {"🫲" if result['hand']=="Left" else "🫱"}
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.progress(result["confidence"] / 100.0, text=f"Recognition Confidence: {result['confidence']}%")
    else:
        msg = "✋ No hand gesture found." if is_camera else "✋ No hand gesture found. Try another image."
        st.warning(msg)

if mode == "📷 Image Upload":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        image = Image.open(uploaded_file)
        
        with col1:
            st.markdown('<div class="section-header">📥 Input Image</div>', unsafe_allow_html=True)
            st.image(image, use_container_width=True)
            
        result = detector.detect_from_image(image)
        
        with col2:
            st.markdown('<div class="section-header">🔍 Analysis Result</div>', unsafe_allow_html=True)
            if result.get("detected"):
                # Draw simple hint overlay using PIL
                annotated_img = image.copy()
                draw = ImageDraw.Draw(annotated_img)
                # Drawing a subtle text overlay since we don't extract bounding boxes
                draw.text((10, 10), result['gesture'], fill=(132, 204, 22))
                st.image(annotated_img, use_container_width=True)
            
            display_result(result)

elif mode == "📹 Live Camera":
    st.markdown("""
    <div class="result-card" style="margin-bottom: 20px;">
        <h3>Show your hand gesture clearly to the camera</h3>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    with col1:
        start_btn = st.button("▶ Start Camera", type="primary")
    with col2:
        stop_btn = st.button("⏹ Stop Camera", type="primary")
        
    if "camera_running" not in st.session_state:
        st.session_state.camera_running = False
        
    if start_btn:
        st.session_state.camera_running = True
    if stop_btn:
        st.session_state.camera_running = False
        
    if "history" not in st.session_state:
        st.session_state.history = []
        
    if st.session_state.camera_running:
        cap = cv2.VideoCapture(0)
        st_frame = st.empty()
        st_result = st.empty()
        st_history = st.empty()
        
        while st.session_state.camera_running:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to access camera.")
                break
                
            frame = cv2.flip(frame, 1) # Mirror image for natural feel
            result = detector.detect_from_frame(frame)
            annotated = result.get("annotated_frame", frame)
            
            # Display frame
            st_frame.image(annotated, channels="BGR", use_container_width=True)
            
            # Display result
            with st_result.container():
                display_result(result, is_camera=True)
                
            # Log history
            if result.get("detected"):
                if len(st.session_state.history) == 0 or st.session_state.history[-1] != result["emoji"]:
                    st.session_state.history.append(result["emoji"])
                    if len(st.session_state.history) > 8:
                        st.session_state.history.pop(0)
                        
            with st_history.container():
                st.markdown('<div class="section-header" style="margin-top: 2rem;">📋 Detection Log</div>', unsafe_allow_html=True)
                log_html = "".join([f"<span style='font-size: 1.5rem; background: #1e293b; padding: 10px; border-radius: 8px; margin: 4px; border: 1px solid #334155;'>{e}</span>" for e in st.session_state.history])
                st.markdown(f'<div style="display: flex; flex-wrap: wrap; gap: 10px;">{log_html}</div>', unsafe_allow_html=True)
                
        cap.release()
