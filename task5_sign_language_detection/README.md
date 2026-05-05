# Task 5: Sign Language Detection System

This project is a Streamlit web application that uses Google MediaPipe's pre-trained gesture recognizer to identify 7 different hand gestures in real-time or from static images.

## Features
- **No Training Needed**: Utilizes the robust, pre-trained `gesture_recognizer.task` model from Google MediaPipe.
- **Two Modes**: Support for Image Uploads and Live Web Camera (`cv2.VideoCapture`).
- **Time Restriction**: The system is only accessible between 10:00 AM and 10:00 PM.
- **Cyberpunk UI**: A highly stylized, dark neon Streamlit interface.

## Supported Gestures
The system accurately recognizes the following 7 gestures:
1. 👍 Thumb_Up (Thumbs Up / Approval)
2. 👎 Thumb_Down (Thumbs Down / Disapproval)
3. ✌️ Victory (Victory / Peace Sign)
4. ☝️ Pointing_Up (Pointing Up / Important)
5. ✊ Closed_Fist (Closed Fist / Power)
6. 👋 Open_Palm (Open Palm / Hello/Stop)
7. 🤟 ILoveYou (I Love You (ASL))

## Folder Structure
```
task5_sign_language_detection/
├── app.py                        # Main Streamlit app
├── detector.py                   # Detection logic using MediaPipe gesture recognizer
├── download_model.py             # Script to download the .task model file
├── model/                        # Folder where gesture_recognizer.task is saved
├── requirements.txt              # Dependency list
└── README.md                     # This file
```

## Setup & Running Instructions

**Step 1: Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 2: Download the pre-trained model**
```bash
python download_model.py
```
This will create a `model/` directory and download `gesture_recognizer.task` into it.

**Step 3: Run the application**
```bash
streamlit run app.py
```
*Note: Due to system configurations, the application logic is fully active only between 10 AM and 10 PM. Outside these hours, the system will show an Offline message.*
