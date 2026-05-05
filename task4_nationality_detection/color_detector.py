from __future__ import annotations

from collections import Counter

import cv2
import numpy as np
from sklearn.cluster import KMeans

try:
    import webcolors
except ImportError:  # pragma: no cover - dependency is declared in requirements.txt
    webcolors = None


FALLBACK_COLORS = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "red": (255, 0, 0),
    "green": (0, 128, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "orange": (255, 165, 0),
    "purple": (128, 0, 128),
    "pink": (255, 192, 203),
    "brown": (165, 42, 42),
    "gray": (128, 128, 128),
    "navy": (0, 0, 128),
    "teal": (0, 128, 128),
    "maroon": (128, 0, 0),
    "olive": (128, 128, 0),
    "silver": (192, 192, 192),
    "gold": (255, 215, 0),
}


def _hex_from_rgb(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _nearest_css_color(rgb: tuple[int, int, int]) -> tuple[str, str]:
    color_hex = _hex_from_rgb(rgb)

    if webcolors is not None:
        try:
            color_name = webcolors.rgb_to_name(rgb)
            return color_name.replace("_", " "), color_hex
        except ValueError:
            closest_name = None
            closest_distance = float("inf")
            color_names = webcolors.names(spec="css3")
            for name in color_names:
                reference_rgb = webcolors.name_to_rgb(name, spec="css3")
                distance = sum(
                    (component - reference_component) ** 2
                    for component, reference_component in zip(rgb, reference_rgb)
                )
                if distance < closest_distance:
                    closest_distance = distance
                    closest_name = name

            if closest_name is not None:
                return closest_name.replace("_", " "), color_hex

    closest_name = None
    closest_distance = float("inf")
    for name, reference_rgb in FALLBACK_COLORS.items():
        distance = sum((component - reference_component) ** 2 for component, reference_component in zip(rgb, reference_rgb))
        if distance < closest_distance:
            closest_distance = distance
            closest_name = name

    return (closest_name or "unknown"), color_hex


def get_dress_color(image_bgr: np.ndarray) -> tuple[str, str]:
    """Extract dominant clothing color from image by cropping lower 50% (clothing area)."""
    if image_bgr is None or image_bgr.size == 0:
        return "unknown", "#808080"

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    height, width = image_rgb.shape[:2]

    # Crop lower 50% of image (clothing area, below neck)
    crop_start = int(height * 0.5)
    clothing_region = image_rgb[crop_start:, :]

    # Reshape to 2D for clustering
    pixels = clothing_region.reshape(-1, 3).astype(np.uint8)

    # Filter out very dark pixels (shadows, hair, etc.)
    pixels = pixels[np.any(pixels > 20, axis=1)] if pixels.ndim == 2 and pixels.size else pixels

    if pixels.size == 0:
        return "unknown", "#808080"

    # Need at least 3 pixels for KMeans
    if len(pixels) < 3:
        dominant_rgb = tuple(int(value) for value in np.mean(pixels, axis=0))
        return _nearest_css_color(dominant_rgb)

    # Use KMeans to find dominant color clusters
    cluster_count = min(3, len(pixels))
    kmeans = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    labels = kmeans.fit_predict(pixels)
    dominant_cluster = Counter(labels).most_common(1)[0][0]
    dominant_rgb = tuple(int(value) for value in np.clip(kmeans.cluster_centers_[dominant_cluster], 0, 255))

    return _nearest_css_color(dominant_rgb)
