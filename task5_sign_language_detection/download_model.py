import os
import urllib.request

def download_model():
    model_dir = "model"
    model_path = os.path.join(model_dir, "gesture_recognizer.task")
    url = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
    
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    if os.path.exists(model_path):
        print("Model already exists")
        return
        
    print(f"Downloading model from {url}...")
    try:
        urllib.request.urlretrieve(url, model_path)
        print("Model downloaded successfully")
    except Exception as e:
        print(f"Error downloading model: {e}")

if __name__ == "__main__":
    download_model()
