# Task 1 Attendance System

A Python-based Attendance System with Face Detection and Emotion Recognition using OpenCV, `face_recognition`, and DeepFace.

## Features

- Register students from images stored in `known_faces/`
- Detect faces from webcam and mark attendance
- Recognize emotion for each detected face
- Restrict attendance session to **9:30 AM - 10:00 AM**
- Save attendance logs as CSV files in `attendance_logs/`
- Streamlit dark dashboard for live attendance, logs, and registration

## Project Structure

```text
task1_attendance_system/
|- app.py
|- train_model.py
|- attendance_engine.py
|- known_faces/
|- attendance_logs/
|- requirements.txt
|- README.md
```

## How To Register Students

1. Add student images to `known_faces/`.
2. Keep each file name as the student name, for example:
   - `Rahul_Sharma.jpg`
   - `Priya_Mehta.png`
3. Run:

```bash
python train_model.py
```

This generates `encodings.pkl` for known students.

## How To Run The App

```bash
streamlit run app.py
```

Use the sidebar to navigate:

- **Live Attendance**: Start webcam and mark attendance (10 AM - 10 PM window)
- **View Logs**: Open and download CSV logs
- **Register Students**: Upload images and trigger training

## Time Window Rule

Attendance is allowed only between **10:00 AM and 10:00 PM**.

- If started outside this window, the system exits with a warning.
- During attendance, session auto-stops when the window closes.

## Sample CSV Output

```csv
Name,Status,Emotion,Timestamp
Rahul_Sharma,Present,happy,2025-06-10 09:34:12
Priya_Mehta,Present,neutral,2025-06-10 09:41:05
Amit_Joshi,Absent,N/A,N/A
```
