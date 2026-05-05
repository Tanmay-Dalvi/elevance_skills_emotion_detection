from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from datetime import datetime

# Load once at top of file
model = YOLO("yolov8n.pt")

def get_car_color(image_bgr, bbox):
    x1, y1, x2, y2 = bbox
    crop = image_bgr[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    
    if h < 4 or w < 4:
        return "Other"
        
    # Take only the CENTER 50% of the cropped region (to avoid background/windows)
    center_crop = crop[h//4 : 3*h//4, w//4 : 3*w//4]
    
    # Reshape to (N, 3) pixel array
    pixels = center_crop.reshape((-1, 3))
    
    # Run KMeans(n_clusters=3, n_init=5) on pixels
    kmeans = KMeans(n_clusters=3, n_init=5, random_state=42)
    kmeans.fit(pixels)
    
    # Find dominant cluster (largest count)
    counts = np.bincount(kmeans.labels_)
    dominant_cluster = np.argmax(counts)
    
    # Get dominant BGR color
    dominant_color_bgr = kmeans.cluster_centers_[dominant_cluster]
    dominant_color_bgr_img = np.uint8([[dominant_color_bgr]])
    
    # Convert BGR to HSV
    hsv_color = cv2.cvtColor(dominant_color_bgr_img, cv2.COLOR_BGR2HSV)[0][0]
    H, S, V = hsv_color
    
    # Map HSV to color name
    if V < 50: return "Black"
    if V > 200 and S < 40: return "White"
    if S < 40: return "Gray/Silver"
    if H < 10 or H > 160: return "Red"
    if 10 <= H < 25: return "Orange"
    if 25 <= H < 35: return "Yellow"
    if 35 <= H < 85: return "Green"
    if 85 <= H < 130: return "Blue"
    return "Other"

def detect(image_bgr):
    # Run YOLO
    results = model(image_bgr, conf=0.4, verbose=False)
    boxes = results[0].boxes
    
    # Initialize
    car_count = 0
    person_count = 0
    car_details = []
    annotated = image_bgr.copy()
    
    # Loop through each detected box
    for box in boxes:
        cls = int(box.cls)
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf)
        
        # car = 2, bus = 5, truck = 7
        if cls in [2, 5, 7]:
            car_count += 1
            color_name = get_car_color(image_bgr, (x1, y1, x2, y2))
            car_details.append({
                "id": car_count, 
                "color": color_name, 
                "confidence": round(conf * 100, 1)
            })
            
            if color_name == "Blue":
                rect_color = (0, 0, 255)    # RED rectangle for blue cars (BGR)
                label_color = (0, 0, 255)
            else:
                rect_color = (255, 0, 0)    # BLUE rectangle for other cars (BGR)
                label_color = (255, 0, 0)
                
            cv2.rectangle(annotated, (x1, y1), (x2, y2), rect_color, 2)
            cv2.putText(annotated, f"{color_name} Car", (x1, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, label_color, 2)
                        
        # person = 0
        elif cls == 0:
            person_count += 1
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)  # green for people
            cv2.putText(annotated, "Person", (x1, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        
    return {
        "annotated": annotated,          # numpy BGR array
        "car_count": car_count,
        "person_count": person_count,
        "car_details": car_details       # list of dicts
    }

def detect_video(video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Provide a default valid fps if it's somehow not available
    if fps == 0 or np.isnan(fps):
        fps = 30.0
        
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    max_cars = 0
    max_people = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        result = detect(frame)
        out.write(result["annotated"])
        
        # Track max car_count and person_count across all frames
        if result["car_count"] > max_cars:
            max_cars = result["car_count"]
        if result["person_count"] > max_people:
            max_people = result["person_count"]
            
    cap.release()
    out.release()
    
    return {"max_cars": max_cars, "max_people": max_people}
