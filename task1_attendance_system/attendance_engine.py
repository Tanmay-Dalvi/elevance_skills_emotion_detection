import csv
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import face_recognition
import numpy as np

WINDOW_START_HOUR = 10
WINDOW_START_MINUTE = 0
WINDOW_END_HOUR = 22
WINDOW_END_MINUTE = 0

BASE_DIR = Path(__file__).resolve().parent
ENCODINGS_FILE = BASE_DIR / "encodings.pkl"
LOGS_DIR = BASE_DIR / "attendance_logs"


def get_allowed_window_for_today(now: Optional[datetime] = None) -> Tuple[datetime, datetime]:
    now = now or datetime.now()
    start_time = now.replace(
        hour=WINDOW_START_HOUR,
        minute=WINDOW_START_MINUTE,
        second=0,
        microsecond=0,
    )
    end_time = now.replace(
        hour=WINDOW_END_HOUR,
        minute=WINDOW_END_MINUTE,
        second=0,
        microsecond=0,
    )
    return start_time, end_time


def is_within_allowed_time(now: Optional[datetime] = None) -> bool:
    now = now or datetime.now()
    start_time, end_time = get_allowed_window_for_today(now)
    return start_time <= now <= end_time


def get_remaining_seconds(now: Optional[datetime] = None) -> int:
    now = now or datetime.now()
    _, end_time = get_allowed_window_for_today(now)
    if now >= end_time:
        return 0
    return max(0, int((end_time - now).total_seconds()))


class AttendanceEngine:
    def __init__(self, tolerance: float = 0.6) -> None:
        self.tolerance = tolerance
        self.known_names, self.known_encodings = self._load_encodings()
        self.camera: Optional[cv2.VideoCapture] = None
        self.detected_students: Dict[str, Dict[str, str]] = {}
        self.csv_path = self._get_csv_path()
        self._init_attendance_log()

    def _load_encodings(self) -> Tuple[List[str], List[np.ndarray]]:
        if not ENCODINGS_FILE.exists():
            raise FileNotFoundError(
                "encodings.pkl not found. Run train_model.py first to register students."
            )

        with ENCODINGS_FILE.open("rb") as file:
            payload = pickle.load(file)

        names = payload.get("names", [])
        encodings = payload.get("encodings", [])
        return names, encodings

    def _get_csv_path(self) -> Path:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_date = datetime.now().strftime("%Y-%m-%d")
        return LOGS_DIR / f"attendance_{file_date}.csv"

    def _init_attendance_log(self) -> None:
        """Initialize attendance CSV with all students marked absent"""
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["Name", "Status", "Timestamp"])
                writer.writeheader()
                for name in self.known_names:
                    writer.writerow({
                        "Name": name,
                        "Status": "Absent",
                        "Timestamp": "N/A",
                    })
        self._load_attendance_log()

    def _load_attendance_log(self) -> None:
        """Load existing attendance from CSV"""
        self.detected_students = {}
        if self.csv_path.exists():
            try:
                with self.csv_path.open("r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if row["Status"] == "Present":
                            self.detected_students[row["Name"]] = row
            except Exception as e:
                print(f"Error loading attendance: {e}")

    def mark_present(self, name: str) -> None:
        """Mark a student as present"""
        if name in self.known_names and name not in self.detected_students:
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.detected_students[name] = {
                "Name": name,
                "Status": "Present",
                "Timestamp": timestamp,
            }
            self._save_attendance_log()

    def _save_attendance_log(self) -> None:
        """Save attendance to CSV"""
        rows = []
        for name in self.known_names:
            if name in self.detected_students:
                rows.append(self.detected_students[name])
            else:
                rows.append({
                    "Name": name,
                    "Status": "Absent",
                    "Timestamp": "N/A",
                })

        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["Name", "Status", "Timestamp"])
            writer.writeheader()
            writer.writerows(rows)

    def start_camera(self, camera_index: int = 0) -> bool:
        """Try to open camera with DSHOW backend"""
        for idx in [camera_index, 1, 2]:
            try:
                # Try DSHOW first (more stable on Windows)
                self.camera = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                
                if not self.camera.isOpened():
                    self.camera.release()
                    continue
                
                # Set properties
                self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.camera.set(cv2.CAP_PROP_FPS, 30)
                self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                
                # Test read
                ret, frame = self.camera.read()
                if ret and frame is not None and frame.size > 0:
                    # Warm up
                    for _ in range(5):
                        self.camera.read()
                    print(f"Camera opened successfully on index {idx}")
                    return True
                
                self.camera.release()
            except Exception as e:
                print(f"Error with camera index {idx}: {e}")
                if self.camera:
                    self.camera.release()
                continue
        
        self.camera = None
        return False

    def stop_camera(self) -> None:
        if self.camera:
            self.camera.release()
            self.camera = None

    def read_frame(self) -> Optional[np.ndarray]:
        if not self.camera or not self.camera.isOpened():
            return None
        
        ret, frame = self.camera.read()
        return frame if ret and frame is not None else None

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, str]]]:
        """Detect faces and recognize students"""
        if frame is None or frame.size == 0:
            return frame, []

        detections = []
        
        try:
            # Resize for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            locations = face_recognition.face_locations(rgb_small_frame)
            encodings = face_recognition.face_encodings(rgb_small_frame, locations)
            
            for (top, right, bottom, left), face_encoding in zip(locations, encodings):
                # Scale back up
                top, right, bottom, left = top*4, right*4, bottom*4, left*4
                
                name = "UNKNOWN"
                confidence = 0.0
                
                if self.known_encodings:
                    distances = face_recognition.face_distance(self.known_encodings, face_encoding)
                    best_match_index = np.argmin(distances)
                    best_distance = distances[best_match_index]
                    
                    if best_distance < self.tolerance:
                        name = self.known_names[best_match_index]
                        confidence = 1 - best_distance
                        self.mark_present(name)
                
                # Draw rectangle - Simple white look
                color = (255, 255, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 1)
                cv2.putText(
                    frame, f"{name} ({confidence:.2f})",
                    (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1
                )
                
                detections.append({
                    "Name": name,
                    "Confidence": f"{confidence:.2%}",
                    "Time": datetime.now().strftime("%H:%M:%S"),
                })
        except Exception as e:
            print(f"Error processing frame: {e}")
        
        return frame, detections

    def get_attendance_summary(self) -> Dict[str, str]:
        """Get current attendance summary"""
        summary = {}
        for name in self.known_names:
            if name in self.detected_students:
                summary[name] = "Present"
            else:
                summary[name] = "Absent"
        return summary

    def save_attendance_csv(self) -> Path:
        """Finalize and save attendance"""
        self._save_attendance_log()
        return self.csv_path
