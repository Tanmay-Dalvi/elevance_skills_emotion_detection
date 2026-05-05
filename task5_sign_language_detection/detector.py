import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from datetime import datetime
import cv2

GESTURES = {
    "Thumb_Up":    {"emoji": "👍", "meaning": "Thumbs Up / Approval"},
    "Thumb_Down":  {"emoji": "👎", "meaning": "Thumbs Down / Disapproval"},
    "Victory":     {"emoji": "✌️", "meaning": "Victory / Peace Sign"},
    "Pointing_Up": {"emoji": "☝️", "meaning": "Pointing Up / Important"},
    "Closed_Fist": {"emoji": "✊", "meaning": "Closed Fist / Power"},
    "Open_Palm":   {"emoji": "👋", "meaning": "Open Palm / Hello/Stop"},
    "ILoveYou":    {"emoji": "🤟", "meaning": "I Love You (ASL)"},
}

# Global recognizer instance (loaded on startup)
_recognizer = None

def get_recognizer():
    global _recognizer
    if _recognizer is None:
        try:
            base_options = python.BaseOptions(model_asset_path="model/gesture_recognizer.task")
            options = vision.GestureRecognizerOptions(base_options=base_options)
            _recognizer = vision.GestureRecognizer.create_from_options(options)
        except Exception as e:
            print(f"Error loading model: {e}")
            _recognizer = None
    return _recognizer

def check_time_window():
    now = datetime.now()
    if 10 <= now.hour < 22:
        return True, f"System Active | {now.strftime('%I:%M %p')}"
    else:
        return False, "Offline | Active 10:00 AM – 10:00 PM"

def _process_result(recognition_result):
    if not recognition_result or not recognition_result.gestures:
        return {"detected": False, "gesture": "None", "emoji": "❓", "confidence": 0.0, "hand": "N/A"}
        
    top_gesture = recognition_result.gestures[0][0]
    handedness = recognition_result.handedness[0][0].display_name
    cat_name = top_gesture.category_name
    
    # Check fallback
    if cat_name == "None" or cat_name not in GESTURES:
        return {"detected": False, "gesture": "None", "emoji": "❓", "confidence": 0.0, "hand": "N/A"}
        
    emoji = GESTURES.get(cat_name, {}).get("emoji", "🤔")
    meaning = GESTURES.get(cat_name, {}).get("meaning", "Unknown")
    confidence = round(top_gesture.score * 100, 2)
    
    return {
        "detected": True,
        "gesture": cat_name,
        "emoji": emoji,
        "meaning": meaning,
        "confidence": confidence,
        "hand": handedness
    }

def detect_from_image(pil_image):
    recognizer = get_recognizer()
    if not recognizer:
        return {"detected": False, "gesture": "Error", "emoji": "⚠️", "confidence": 0.0, "hand": "N/A"}
        
    np_array = np.array(pil_image.convert('RGB'))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np_array)
    
    recognition_result = recognizer.recognize(mp_image)
    return _process_result(recognition_result)

def detect_from_frame(bgr_frame):
    recognizer = get_recognizer()
    if not recognizer:
        return {"detected": False, "gesture": "Error", "emoji": "⚠️", "confidence": 0.0, "hand": "N/A", "annotated_frame": bgr_frame}
        
    rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    recognition_result = recognizer.recognize(mp_image)
    result_dict = _process_result(recognition_result)
    
    annotated_frame = bgr_frame.copy()
    
    # Draw hand landmarks if detected using cv2
    if recognition_result and recognition_result.hand_landmarks:
        h, w, _ = annotated_frame.shape
        
        # Hand connection indices (based on MediaPipe hand model)
        HAND_CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),  # Index
            (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
            (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
            (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
            (5, 9), (9, 13), (13, 17),  # Palm connections
        ]
        
        for hand_landmarks in recognition_result.hand_landmarks:
            # Draw connections (white lines)
            for start, end in HAND_CONNECTIONS:
                if start < len(hand_landmarks) and end < len(hand_landmarks):
                    start_pos = (int(hand_landmarks[start].x * w), int(hand_landmarks[start].y * h))
                    end_pos = (int(hand_landmarks[end].x * w), int(hand_landmarks[end].y * h))
                    cv2.line(annotated_frame, start_pos, end_pos, (255, 255, 255), 2)
            
            # Draw landmarks (cyan circles)
            for landmark in hand_landmarks:
                pos = (int(landmark.x * w), int(landmark.y * h))
                cv2.circle(annotated_frame, pos, 3, (255, 255, 0), -1)
            
    result_dict["annotated_frame"] = annotated_frame
    return result_dict
