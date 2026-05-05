# Animal Detection System

A compact Streamlit application for animal detection and classification using a custom-friendly YOLOv8 workflow. The app uses the `ultralytics` library, supports both images and videos, highlights carnivorous animals in red bounding boxes, and shows a popup-style alert whenever carnivores are detected.

## Features

- Image and video detection modes
- YOLOv8 pretrained on COCO for quick demo inference
- Red bounding boxes for carnivores, green bounding boxes for herbivores
- Neon cyberpunk dark UI theme
- Results table with confidence scores and animal type
- Video processing with a progress bar and annotated output video

## How To Run

```bash
streamlit run app.py
```

If needed, install dependencies first:

```bash
pip install -r requirements.txt
```

## How The Model Works

The demo uses `YOLO("yolov8n")`, which Ultralytics resolves from its pretrained model hub when needed. That makes it a fast baseline for common animal classes such as dog, cat, horse, sheep, cow, elephant, bear, zebra, giraffe, bird, and more.

For this project, the app is designed so you can later swap in a custom-trained animal detector if you want species beyond COCO. The reusable detection code is kept separate in `detect.py` so that training and inference stay modular.

## Custom Training With Roboflow

If you need species such as lion, tiger, leopard, or any other custom wildlife category, fine-tune YOLOv8 on your own labeled dataset. A simple workflow is:

1. Collect and label images of your target animals.
2. Export the dataset in YOLO format.
3. Use Roboflow or your own dataset pipeline to prepare the training data.
4. Replace the demo-only load step in `train_model.py` with a real `model.train(...)` call.

The `train_model.py` script in this project intentionally stays lightweight and only verifies that the pretrained model loads successfully.

## Carnivore List

The carnivore list is stored in `carnivore_list.py` as a lowercase Python list named `CARNIVORES`.

The app uses that list to decide whether a detection should be highlighted in red. In demo mode, this mainly becomes useful when you use a custom-trained model that can actually predict those species.

## Color Coding

- Red = carnivore
- Green = herbivore

Detected carnivores also trigger a red alert box in the Streamlit UI.

## Sample Output Screenshots

You can add screenshots later in a `sample_images/` folder or use your own screenshots from the app.

Suggested outputs to capture:

- Image mode with a single animal detection
- Image mode with a carnivore alert
- Video mode with an annotated video preview
- Results table showing red-highlighted carnivore rows

## Project Structure

```text
task2_animal_detection/
├── app.py
├── train_model.py
├── detect.py
├── carnivore_list.py
├── sample_images/
├── runs/
├── requirements.txt
└── README.md
```
