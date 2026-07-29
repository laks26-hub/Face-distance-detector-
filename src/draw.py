"""OpenCV drawing helpers for face-distance results."""

import cv2
import numpy as np

from src.detector import FaceDetection


GREEN = (0, 255, 0)
WHITE = (255, 255, 255)


def draw_face_measurements(
    image: np.ndarray,
    face: FaceDetection,
    distance_cm: float,
    angle_degrees: float,
) -> np.ndarray:
    """Draw the bounding box, face centre, and calculated values."""
    result = image.copy()
    x, y, width, height = face.bounding_box
    cv2.rectangle(result, (x, y), (x + width, y + height), GREEN, 2)
    cv2.circle(result, (face.center_x, face.center_y), 4, GREEN, -1)
    lines = [
        f"Distance: {distance_cm:.1f} cm",
        f"Horizontal angle: {angle_degrees:.1f} deg",
        f"Face width: {face.width_pixels} px",
        f"Confidence: {face.confidence:.2f}",
    ]
    _draw_text(result, lines, x, max(25, y - 12))
    return result


def draw_message(image: np.ndarray, message: str) -> np.ndarray:
    """Draw an error or status message on a copy of an image."""
    result = image.copy()
    _draw_text(result, [message], 20, 35)
    return result


def _draw_text(image: np.ndarray, lines: list[str], x: int, y: int) -> None:
    """Draw outlined text for contrast on variable image backgrounds."""
    for index, line in enumerate(lines):
        position = (x, y + index * 28)
        cv2.putText(image, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    WHITE, 1, cv2.LINE_AA)
