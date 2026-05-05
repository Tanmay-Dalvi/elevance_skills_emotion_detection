import time
import cv2
import streamlit as st
import pandas as pd
from datetime import datetime
from attendance_engine import (
    AttendanceEngine,
    get_allowed_window_for_today,
    get_remaining_seconds,
    is_within_allowed_time,
)

st.set_page_config(
    page_title="Face Attendance System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Dark Theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Main app background */
    .stApp {
        background-color: #0f172a;
        color: #f1f5f9;
        font-family: 'Inter', sans-serif;
    }
    
    /* Center the title and give it some breathing room */
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 2rem;
        color: #f8fafc;
        letter-spacing: -0.025em;
    }

    /* Card styling */
    .custom-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }

    /* Metric styling */
    [data-testid="stMetric"], .custom-metric-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1.5rem 1rem !important;
        text-align: center;
        height: 140px; /* Fixed height for symmetry */
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
    }
    
    [data-testid="stMetricLabel"], .metric-label {
        color: #94a3b8 !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.5rem !important;
    }
    
    [data-testid="stMetricValue"], .metric-value {
        color: #f8fafc !important;
        font-size: 1.75rem !important;
        font-weight: 700 !important;
        line-height: 1.2 !important;
    }

    /* Button styling - Slate theme */
    .stButton > button {
        background-color: #334155;
        color: #f1f5f9;
        border: 1px solid #475569;
        border-radius: 8px;
        font-weight: 600;
        height: 3rem;
        width: 100%;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        text-transform: uppercase;
        font-size: 0.875rem;
        letter-spacing: 0.025em;
    }
    
    .stButton > button:hover {
        background-color: #475569;
        border-color: #64748b;
        color: #ffffff;
        transform: translateY(-1px);
    }

    .stButton > button:active {
        transform: translateY(0);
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
    }

    /* Table/Dataframe styling */
    [data-testid="stTable"], [data-testid="dataframe"] {
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #334155;
    }

    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #0f172a;
    }
    ::-webkit-scrollbar-thumb {
        background: #334155;
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #475569;
    }

    /* Hide default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "camera_active" not in st.session_state:
    st.session_state.camera_active = False

if "engine" not in st.session_state:
    try:
        st.session_state.engine = AttendanceEngine()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

if "last_detections" not in st.session_state:
    st.session_state.last_detections = []


def format_time(seconds: int) -> str:
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def main():
    st.markdown('<h1 class="main-title">Face Attendance System</h1>', unsafe_allow_html=True)
    
    # Header info
    with st.container():
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="section-header">🕒 Time Window</div>', unsafe_allow_html=True)
            start, end = get_allowed_window_for_today()
            time_str = f"{start.strftime('%I:%M %p')} - {end.strftime('%I:%M %p')}"
            st.markdown(f'''
                <div class="custom-metric-card">
                    <div class="metric-label">Allowed Range</div>
                    <div class="metric-value" style="font-size: 1.2rem !important;">{time_str}</div>
                </div>
            ''', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="section-header">⏳ Session Info</div>', unsafe_allow_html=True)
            remaining = get_remaining_seconds()
            if is_within_allowed_time():
                st.metric("Time Remaining", format_time(remaining))
            else:
                st.markdown('''
                    <div class="custom-metric-card">
                        <div class="metric-label">Status</div>
                        <div class="metric-value" style="font-size: 1.2rem !important; color: #ef4444 !important;">Closed</div>
                    </div>
                ''', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="section-header">👥 Database</div>', unsafe_allow_html=True)
            st.metric("Total Students", f"{len(st.session_state.engine.known_names)}")
    
    st.markdown('<div style="margin: 2rem 0;"></div>', unsafe_allow_html=True)
    
    # Control buttons
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Start Camera", use_container_width=True, key="start_btn"):
            if is_within_allowed_time():
                if st.session_state.engine.start_camera():
                    st.session_state.camera_active = True
                    st.success("Camera started!")
                else:
                    st.error("Failed to start camera")
            else:
                st.error("Outside attendance window")
    
    with col2:
        if st.button("Stop Camera", use_container_width=True, key="stop_btn"):
            st.session_state.camera_active = False
            st.session_state.engine.stop_camera()
            st.session_state.engine.save_attendance_csv()
            st.success("Attendance saved!")
    
    st.divider()
    
    # Camera feed and detection
    if st.session_state.camera_active and is_within_allowed_time():
        frame_col, stats_col = st.columns([2, 1])
        
        with frame_col:
            st.markdown('<div class="section-header">📹 Live Camera Feed</div>', unsafe_allow_html=True)
            frame_placeholder = st.empty()
            status_placeholder = st.empty()
        
        with stats_col:
            st.markdown('<div class="section-header">📊 Recognition Results</div>', unsafe_allow_html=True)
            detected_placeholder = st.empty()
            summary_placeholder = st.empty()
        
        # Continuous camera loop
        frame_count = 0
        while st.session_state.camera_active and is_within_allowed_time():
            frame = st.session_state.engine.read_frame()
            
            if frame is None:
                status_placeholder.warning("⏳ Camera initializing...")
                time.sleep(0.1)
                continue
            
            frame_count += 1
            
            # Process frame
            processed_frame, detections = st.session_state.engine.process_frame(frame)
            
            # Display frame
            rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_frame, width=500)
            
            # Update status
            if detections:
                status_placeholder.success(f"✅ {len(detections)} face(s) detected")
                st.session_state.last_detections = detections
            else:
                status_placeholder.info(f"Scanning... (Frame {frame_count})")
            
            # Update detected students
            detected = st.session_state.engine.detected_students
            detected_placeholder.metric("Present", len(detected))
            
            # Update attendance summary (only in sidebar to avoid infinite scroll)
            summary = st.session_state.engine.get_attendance_summary()
            summary_df = pd.DataFrame({
                "Student": list(summary.keys()),
                "Status": list(summary.values())
            })
            summary_placeholder.dataframe(summary_df, hide_index=True, height=300)
            
            time.sleep(0.05)
        
        if not is_within_allowed_time():
            st.warning("⏰ Attendance window closed. Saving...")
            st.session_state.engine.save_attendance_csv()
            st.session_state.camera_active = False
    
    # Show attendance logs (only when camera is not active)
    if not st.session_state.camera_active:
        st.markdown('<div style="margin: 3rem 0;"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-header">📋 Daily Attendance Report</div>', unsafe_allow_html=True)
        
        summary = st.session_state.engine.get_attendance_summary()
        present_count = sum(1 for s in summary.values() if s == "Present")
        absent_count = len(summary) - present_count
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Present", present_count)
        with col2:
            st.metric("Absent", absent_count)
        with col3:
            percentage = (present_count / len(summary) * 100) if summary else 0
            st.metric("Attendance %", f"{percentage:.1f}%")
        
        # Detailed table with fixed height
        attendance_data = []
        for name, status in summary.items():
            if name in st.session_state.engine.detected_students:
                timestamp = st.session_state.engine.detected_students[name]["Timestamp"]
            else:
                timestamp = "N/A"
            
            attendance_data.append({
                "Name": name,
                "Status": "✅ Present" if status == "Present" else "❌ Absent",
                "Check-in Time": timestamp
            })
        
        st.dataframe(
            pd.DataFrame(attendance_data),
            hide_index=True,
            height=300
        )


if __name__ == "__main__":
    main()
