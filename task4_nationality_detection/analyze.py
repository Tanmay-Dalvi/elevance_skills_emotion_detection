from __future__ import annotations

import cv2
import numpy as np
from deepface import DeepFace

from color_detector import get_dress_color

RACE_ORDER = ["asian", "indian", "black", "white", "middle eastern", "latino hispanic"]


def _normalize_deepface_output(result):
    if isinstance(result, list):
        return result[0]
    return result


def _extract_race_probabilities(face_result: dict) -> dict[str, float]:
    race_values = face_result.get("race", {}) or {}
    return {race: float(race_values.get(race, 0.0)) for race in RACE_ORDER}


def _predict_nationality(race_probabilities: dict[str, float]) -> str:
    max_race = max(race_probabilities, key=race_probabilities.get)
    max_probability = race_probabilities.get(max_race, 0.0)
    
    # Require minimum confidence threshold
    if max_probability < 0.15:
        return "Other"
    
    NATIONALITY_MAP = {
        "asian": "Asian",
        "indian": "Indian",
        "black": "African",
        "white": "American",
        "middle eastern": "Middle Eastern",
        "latino hispanic": "Latino",
    }
    return NATIONALITY_MAP.get(max_race, "Other")


def analyze_person(image_bgr: np.ndarray) -> dict:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    face_result = DeepFace.analyze(
        img_path=image_rgb,
        actions=["race", "emotion", "age"],
        enforce_detection=False,
    )
    face_result = _normalize_deepface_output(face_result)

    race_probabilities = _extract_race_probabilities(face_result)
    nationality = _predict_nationality(race_probabilities)
    emotion = str(face_result.get("dominant_emotion", "unknown")).lower()
    
    # Robustly extract age - try multiple keys and formats
    age = None
    for age_key in ["age", "apparent_age"]:
        if age_key in face_result:
            try:
                age_value = face_result.get(age_key)
                if age_value is not None:
                    age = int(round(float(age_value)))
                    break
            except (ValueError, TypeError):
                continue

    dress_color = None
    dress_color_hex = None

    if nationality == "Indian":
        dress_color, dress_color_hex = get_dress_color(image_bgr)
    elif nationality == "African":
        dress_color, dress_color_hex = get_dress_color(image_bgr)

    result = {
        "nationality": nationality,
        "emotion": emotion,
        "age": age if nationality in {"Indian", "American"} else None,
        "dress_color": dress_color if nationality in {"Indian", "African"} else None,
        "dress_color_hex": dress_color_hex if nationality in {"Indian", "African"} else None,
        "race_probabilities": race_probabilities,
    }
    return result
