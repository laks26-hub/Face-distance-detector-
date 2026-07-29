"""MediaPipe-based detection of exactly one face."""

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from src.config import CONFIDENCE


@dataclass(frozen=True)
class FaceDetection:
    """Measurements extracted from one detected face."""

    bounding_box: tuple[int, int, int, int]
    confidence: float
    center_x: int
    center_y: int
    width_pixels: int


class FaceDetector:
    """Find one face in an OpenCV BGR image."""

    def __init__(self, confidence: float = CONFIDENCE) -> None:
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=confidence,
        )

    def detect(self, image: np.ndarray) -> FaceDetection | None:
        """Return a detection only when exactly one valid face is found."""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb_image)
        detections = results.detections or []
        if len(detections) != 1:
            return None

        image_height, image_width = image.shape[:2]
        detection = detections[0]
        box = detection.location_data.relative_bounding_box
        x = max(0, int(box.xmin * image_width))
        y = max(0, int(box.ymin * image_height))
        width = min(image_width - x, int(box.width * image_width))
        height = min(image_height - y, int(box.height * image_height))
        if width <= 0 or height <= 0:
            return None

        return FaceDetection(
            bounding_box=(x, y, width, height),
            confidence=float(detection.score[0]),
            center_x=x + width // 2,
            center_y=y + height // 2,
            width_pixels=width,
        )

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._detector.close()

    def __enter__(self) -> "FaceDetector":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
