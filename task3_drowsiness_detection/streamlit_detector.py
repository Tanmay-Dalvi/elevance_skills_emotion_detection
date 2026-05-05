"""Reusable drowsiness detection helpers for the Streamlit app."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import dlib
import imutils
import numpy as np
from imutils import face_utils
from scipy.spatial import distance as dist


BASE_DIR = Path(__file__).resolve().parent
PREDICTOR_PATH = BASE_DIR / "shape_predictor_68_face_landmarks.dat"


@dataclass
class DetectionConfig:
    eye_threshold: float = 0.30
    yawn_threshold: float = 20.0
    consecutive_frames: int = 5
    debug: bool = False


@dataclass
class DetectionState:
    counter: int = 0


@lru_cache(maxsize=1)
def load_detectors() -> Tuple[cv2.CascadeClassifier, dlib.shape_predictor]:
    """Load the bundled face detector and landmark predictor."""

    if not PREDICTOR_PATH.exists():
        raise FileNotFoundError(f"Missing shape predictor: {PREDICTOR_PATH}")

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise RuntimeError("Failed to load Haar cascade face detector.")

    predictor = dlib.shape_predictor(str(PREDICTOR_PATH))
    return detector, predictor


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """Compute the eye aspect ratio used by the original repo."""

    a = dist.euclidean(eye[1], eye[5])
    b = dist.euclidean(eye[2], eye[4])
    c = dist.euclidean(eye[0], eye[3])
    if c == 0:
        return 0.0
    return float((a + b) / (2.0 * c))


def final_ear(shape: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Return average EAR and the left/right eye landmarks."""

    left_start, left_end = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    right_start, right_end = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

    left_eye = shape[left_start:left_end]
    right_eye = shape[right_start:right_end]

    left_ear = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)
    return (left_ear + right_ear) / 2.0, left_eye, right_eye


def lip_distance(shape: np.ndarray) -> float:
    """Compute lip distance used for yawning detection."""

    top_lip = shape[50:53]
    top_lip = np.concatenate((top_lip, shape[61:64]))

    low_lip = shape[56:59]
    low_lip = np.concatenate((low_lip, shape[65:68]))

    top_mean = np.mean(top_lip, axis=0)
    low_mean = np.mean(low_lip, axis=0)
    return float(abs(top_mean[1] - low_mean[1]))


def process_frame(frame_bgr: np.ndarray, config: DetectionConfig, state: Optional[DetectionState] = None) -> Tuple[np.ndarray, List[Dict[str, object]], DetectionState, Dict[str, object]]:
    """Annotate one frame and return detections plus summary flags."""

    detector, predictor = load_detectors()
    working_state = state or DetectionState()

    frame = imutils.resize(frame_bgr, width=900)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    detections: List[Dict[str, object]] = []
    sleeping_faces = 0
    yawning_faces = 0
    annotated = frame.copy()

    for face_id, (x, y, w, h) in enumerate(rects, start=1):
        rect = dlib.rectangle(int(x), int(y), int(x + w), int(y + h))
        shape = predictor(gray, rect)
        shape_np = face_utils.shape_to_np(shape)

        ear, left_eye, right_eye = final_ear(shape_np)
        yawn = lip_distance(shape_np)

        left_hull = cv2.convexHull(left_eye)
        right_hull = cv2.convexHull(right_eye)
        lip = shape_np[48:60]

        cv2.drawContours(annotated, [left_hull], -1, (0, 255, 0), 1)
        cv2.drawContours(annotated, [right_hull], -1, (0, 255, 0), 1)
        cv2.drawContours(annotated, [lip], -1, (0, 255, 0), 1)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 180, 255), 2)

        status = "Awake"
        if ear < config.eye_threshold:
            working_state.counter += 1
            sleeping_faces += 1
            status = "Sleeping"
            if working_state.counter >= config.consecutive_frames:
                status = "Drowsy"
        else:
            working_state.counter = 0

        if yawn > config.yawn_threshold:
            yawning_faces += 1
            if status == "Awake":
                status = "Yawning"

        if status in {"Sleeping", "Drowsy"}:
            color = (0, 0, 255)
        elif status == "Yawning":
            color = (0, 165, 255)
        else:
            color = (0, 255, 0)

        label = f"Face {face_id} | {status} | EAR: {ear:.2f} | YAWN: {yawn:.2f}"
        cv2.putText(annotated, label, (x, max(y - 10, 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        if config.debug:
            cv2.putText(annotated, f"left EAR: {eye_aspect_ratio(left_eye):.2f}", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 215, 0), 1)
            cv2.putText(annotated, f"right EAR: {eye_aspect_ratio(right_eye):.2f}", (x, y + h + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 215, 0), 1)

        detections.append(
            {
                "face_id": face_id,
                "status": status,
                "ear": round(float(ear), 3),
                "yawn": round(float(yawn), 3),
                "bbox": (x, y, w, h),
            }
        )

    summary = {
        "total_people": len(detections),
        "sleeping_count": sleeping_faces,
        "awake_count": sum(1 for item in detections if item["status"] == "Awake"),
        "drowsy_count": sum(1 for item in detections if item["status"] == "Drowsy"),
        "yawning_count": yawning_faces,
        "alert": any(item["status"] in {"Sleeping", "Drowsy", "Yawning"} for item in detections),
    }

    return annotated, detections, working_state, summary


def process_video_file(
    video_bytes: bytes,
    config: DetectionConfig,
    output_path: Path,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, object]:
    """Process an uploaded video buffer and write an annotated MP4."""

    input_path = output_path.with_suffix(".input.mp4")
    input_path.write_bytes(video_bytes)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError("Unable to open uploaded video.")

    fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width == 0 or height == 0:
        capture.release()
        raise ValueError("Could not read video dimensions.")

    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (900, int(height * 900 / width)))
    state = DetectionState()
    summary = {
        "total_people": 0,
        "sleeping_count": 0,
        "awake_count": 0,
        "drowsy_count": 0,
        "yawning_count": 0,
    }

    processed_frames = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            annotated, detections, state, frame_summary = process_frame(frame, config, state)
            writer.write(annotated)
            processed_frames += 1
            summary["total_people"] += frame_summary["total_people"]
            summary["sleeping_count"] += frame_summary["sleeping_count"]
            summary["awake_count"] += frame_summary["awake_count"]
            summary["drowsy_count"] += frame_summary["drowsy_count"]
            summary["yawning_count"] += frame_summary["yawning_count"]

            if progress_callback is not None and total_frames:
                progress_callback(processed_frames, total_frames)
    finally:
        capture.release()
        writer.release()
        input_path.unlink(missing_ok=True)

    summary["processed_frames"] = processed_frames
    summary["output_path"] = str(output_path)
    return summary