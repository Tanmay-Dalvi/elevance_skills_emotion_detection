# Traffic Car Color Detection

A simple Python Streamlit app that detects cars and people in traffic images/videos using YOLOv8, detects car colors using OpenCV KMeans clustering, and draws color-coded rectangles based on the car's color.

## Features

- **Object Detection:** Detects cars (car, bus, truck) and people using the `yolov8n` pretrained model.
- **Color Classification:** Extracts the center 50% of detected cars and applies OpenCV KMeans clustering to find the dominant color.
- **Color-Coded Alert System:**
  - 🔴 **RED** rectangle for **Blue** colored cars.
  - 🔵 **BLUE** rectangle for **all other** car colors.
  - 🟢 **GREEN** rectangle for people.
- **Interactive UI:** Dark-themed traffic command center aesthetic built with Streamlit.

## Project Structure

```
task6_car_color_detection/
├── app.py            # Main Streamlit app containing UI and routing
├── detector.py       # All detection logic and OpenCV processing
├── requirements.txt  # Project dependencies
└── README.md         # Documentation
```

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

*Note: The YOLOv8 model (`yolov8n.pt`) will automatically download on the first run. No datasets or custom training are required.*
