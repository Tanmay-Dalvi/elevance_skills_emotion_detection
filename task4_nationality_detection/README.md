# Nationality Detection System

A Python Streamlit app that predicts a person's nationality from an uploaded image, then runs conditional analysis for emotion, age, and clothing colour based on the detected nationality. The nationality classifier is trained on synthetic DeepFace race-probability vectors and the analysis pipeline uses DeepFace plus a clothing colour detector.

## Features

- Predict nationality from DeepFace race probabilities
- Conditionally run age and dress colour analysis depending on nationality
- Use DeepFace for race, emotion, and age estimation
- Extract dress/clothing colour using MediaPipe Selfie Segmentation and KMeans
- Modern biometric-style Streamlit interface

## How To Train

```bash
python train_model.py
```

This generates `model/nationality_model.pkl`.

## How To Run

```bash
streamlit run app.py
```

Upload an image, click Analyze, and inspect the nationality result plus any conditional outputs.

## Nationality Mapping

| DeepFace Race | Nationality Label |
| --- | --- |
| asian | Asian |
| indian | Indian |
| black | African |
| white | American |
| middle eastern | Middle Eastern |
| latino hispanic | Latino |

## Conditional Output Rules

| Predicted Nationality | Returned Fields |
| --- | --- |
| Indian | nationality, emotion, age, dress_color |
| American | nationality, emotion, age |
| African | nationality, emotion, dress_color |
| Asian | nationality, emotion |
| Latino | nationality, emotion |
| Middle Eastern | nationality, emotion |
| Other | nationality, emotion |

## Dress Colour Detection

The clothing colour detector uses MediaPipe Selfie Segmentation to isolate the person, crops the lower 60% of the detected body area, clusters the remaining pixels with KMeans, and converts the dominant RGB value to the nearest CSS colour name using `webcolors`.

## DeepFace Analysis

DeepFace is used with `actions=["race", "emotion", "age"]` and `enforce_detection=False`. The race probability vector is fed into the custom RandomForest nationality classifier to select the final nationality label.

## Folder Structure

```text
task4_nationality_detection/
├── app.py
├── train_model.py
├── analyze.py
├── color_detector.py
├── model/
│   └── nationality_model.pkl
├── sample_images/
├── requirements.txt
└── README.md
```
