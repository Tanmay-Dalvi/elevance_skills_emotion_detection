"""Reusable YOLOv8 detection helpers for images and videos."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from carnivore_list import CARNIVORES

# These are the COCO classes that are commonly animal-related in the pretrained model.
ANIMAL_RELEVANT_COCO_CLASSES = {
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "lion",
    "tiger",
    "wolf",
    "fox",
    "deer",
}

# Lowercase lookup set for quick checks.
CARNIVORE_SET = {name.lower() for name in CARNIVORES}


@lru_cache(maxsize=1)
def load_model() -> YOLO:
    """Load the YOLOv8 model once and reuse it across detections."""

    return YOLO("yolov8n")


def _get_class_name(model: YOLO, class_id: int) -> str:
    names = model.names
    if isinstance(names, dict):
        return str(names.get(class_id, class_id)).lower()
    return str(names[class_id]).lower()


def _draw_detection_box(
    image_bgr: np.ndarray,
    box: Tuple[int, int, int, int],
    label: str,
    is_carnivore: bool,
) -> None:
    color = (0, 0, 255) if is_carnivore else (0, 255, 0)
    x1, y1, x2, y2 = box
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 3)

    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size, baseline = cv2.getTextSize(label, font, 0.6, 2)
    text_width, text_height = text_size
    top = max(y1 - text_height - baseline - 10, 0)
    label_bg_bottom = top + text_height + baseline + 10
    cv2.rectangle(image_bgr, (x1, top), (x1 + text_width + 12, label_bg_bottom), color, -1)
    cv2.putText(image_bgr, label, (x1 + 6, label_bg_bottom - 7), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def detect_animals_in_image(
    image_bgr: np.ndarray,
    confidence_threshold: float = 0.45,
) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    """Detect animal-related classes in a BGR image.

    Returns an annotated BGR image and a list of normalized detection dictionaries.
    """

    model = load_model()
    results = model.predict(image_bgr, verbose=False, conf=confidence_threshold)

    annotated_image = image_bgr.copy()
    detections: List[Dict[str, object]] = []

    if not results:
        return annotated_image, detections

    result = results[0]
    if result.boxes is None:
        return annotated_image, detections

    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        class_name = _get_class_name(model, class_id)

        if class_name not in ANIMAL_RELEVANT_COCO_CLASSES:
            continue

        is_carnivore = class_name in CARNIVORE_SET
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        label = f"{class_name.upper()} {confidence:.2f}"

        _draw_detection_box(annotated_image, (x1, y1, x2, y2), label, is_carnivore)
        detections.append(
            {
                "name": class_name,
                "confidence": round(confidence, 4),
                "is_carnivore": is_carnivore,
            }
        )

    return annotated_image, detections


def detect_animals_in_video(
    video_path: str,
    output_path: str,
    confidence_threshold: float = 0.45,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[str, List[Dict[str, object]]]:
    """Run detection on a video and save an annotated copy."""

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_file), fourcc, fps, (width, height))

    frame_index = 0
    all_detections: List[Dict[str, object]] = []
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            annotated_frame, frame_detections = detect_animals_in_image(
                frame,
                confidence_threshold=confidence_threshold,
            )
            writer.write(annotated_frame)
            frame_index += 1
            all_detections.extend(frame_detections)

            if progress_callback is not None:
                progress_callback(frame_index, total_frames)

            if total_frames and frame_index >= total_frames:
                break
    finally:
        capture.release()
        writer.release()

    return str(output_file), all_detections
