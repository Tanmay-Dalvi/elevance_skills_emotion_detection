from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "nationality_model.pkl"

RACE_ORDER = ["asian", "indian", "black", "white", "middle eastern", "latino hispanic"]
NATIONALITY_MAP = {
    "asian": "Asian",
    "indian": "Indian",
    "black": "African",
    "white": "American",
    "middle eastern": "Middle Eastern",
    "latino hispanic": "Latino",
}


def _build_synthetic_sample(class_index: int, rng: np.random.Generator) -> np.ndarray:
    dominant = rng.uniform(0.55, 0.9)
    remainder = 1.0 - dominant
    noise = rng.random(len(RACE_ORDER) - 1)
    noise = noise / noise.sum() * remainder

    values = []
    noise_index = 0
    for index in range(len(RACE_ORDER)):
        if index == class_index:
            values.append(dominant)
        else:
            values.append(noise[noise_index])
            noise_index += 1

    return np.array(values, dtype=np.float32)


def build_dataset(samples_per_class: int = 200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    features = []
    labels = []

    for class_index, race in enumerate(RACE_ORDER):
        for _ in range(samples_per_class):
            features.append(_build_synthetic_sample(class_index, rng))
            labels.append(NATIONALITY_MAP[race])

    return np.vstack(features), np.array(labels)


def train_model() -> float:
    features, labels = build_dataset()
    classifier = RandomForestClassifier(n_estimators=200, random_state=42)
    classifier.fit(features, labels)
    predictions = classifier.predict(features)
    accuracy = accuracy_score(labels, predictions)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": classifier,
            "race_order": RACE_ORDER,
            "nationality_map": NATIONALITY_MAP,
        },
        MODEL_PATH,
    )
    return accuracy


if __name__ == "__main__":
    accuracy = train_model()
    print(f"Training accuracy: {accuracy:.4f}")
    print(f"Saved model to: {MODEL_PATH}")
