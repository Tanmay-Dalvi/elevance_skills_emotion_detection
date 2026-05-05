#!/usr/bin/env python3
"""
Train model script - registers student faces and creates encodings
"""

import os
import pickle
from pathlib import Path
from typing import Dict, List
import numpy as np
import face_recognition
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
KNOWN_FACES_DIR = BASE_DIR / "known_faces"
ENCODINGS_FILE = BASE_DIR / "encodings.pkl"


def train_model() -> None:
    """
    Load all student images from known_faces directory and create encodings
    
    Directory structure expected:
    known_faces/
        john_doe/
            photo1.jpg
            photo2.jpg
        jane_smith/
            photo1.jpg
    """
    
    if not KNOWN_FACES_DIR.exists():
        print(f"Error: {KNOWN_FACES_DIR} does not exist")
        return
    
    known_names = []
    known_encodings = []
    
    print("🔄 Training face recognition model...")
    print(f"📁 Loading images from: {KNOWN_FACES_DIR}")
    
    student_dirs = [d for d in KNOWN_FACES_DIR.iterdir() if d.is_dir()]
    print(f"Found {len(student_dirs)} student(s)\n")
    
    for student_dir in sorted(student_dirs):
        student_name = student_dir.name
        images = list(student_dir.glob("*.jpg")) + list(student_dir.glob("*.png"))
        
        if not images:
            print(f"⚠️  No images found for {student_name}")
            continue
        
        print(f"👤 Processing {student_name}:")
        student_encodings = []
        
        for image_path in images:
            try:
                # Load image
                image = face_recognition.load_image_file(str(image_path))
                
                # Get face locations
                face_locations = face_recognition.face_locations(image)
                
                if not face_locations:
                    print(f"   ⚠️  No face detected in {image_path.name}")
                    continue
                
                # Get encodings
                face_encodings = face_recognition.face_encodings(image, face_locations)
                
                if face_encodings:
                    student_encodings.append(face_encodings[0])
                    print(f"   ✅ {image_path.name}")
                else:
                    print(f"   ⚠️  Could not encode face in {image_path.name}")
            
            except Exception as e:
                print(f"   ❌ Error processing {image_path.name}: {e}")
        
        if student_encodings:
            # Use average encoding for the student
            avg_encoding = np.mean(student_encodings, axis=0)
            known_names.append(student_name)
            known_encodings.append(avg_encoding)
            print(f"   ✨ Created encoding from {len(student_encodings)} image(s)\n")
        else:
            print(f"   ❌ Failed to create encoding for {student_name}\n")
    
    if not known_encodings:
        print("❌ No encodings created. Please add student photos to known_faces/")
        return
    
    # Save encodings
    payload = {
        "names": known_names,
        "encodings": known_encodings,
    }
    
    with ENCODINGS_FILE.open("wb") as f:
        pickle.dump(payload, f)
    
    print(f"✅ Model training complete!")
    print(f"   📊 Registered students: {len(known_names)}")
    print(f"   💾 Encodings saved to: {ENCODINGS_FILE}")
    print(f"\nStudents registered:")
    for name in known_names:
        print(f"   - {name}")


if __name__ == "__main__":
    train_model()
