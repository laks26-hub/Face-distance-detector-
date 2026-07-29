"""Estimate face distance and horizontal angle from a single input image."""

from pathlib import Path

import cv2

from src.detector import FaceDetector
from src.distance import estimate_angle, estimate_distance
from src.draw import draw_face_measurements, draw_message


PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_ROOT / "assets" / "input.jpg"
OUTPUT_PATH = PROJECT_ROOT / "output" / "result.jpg"


def main() -> None:
    """Read, process, save, and display one image."""
    image = cv2.imread(str(INPUT_PATH))
    if image is None:
        print(f"Could not read input image: {INPUT_PATH}")
        return

    with FaceDetector() as detector:
        face = detector.detect(image)

    if face is None:
        print("No face detected")
        result = draw_message(image, "No face detected")
    else:
        distance_cm = estimate_distance(face.width_pixels)
        angle_degrees = estimate_angle(face.center_x, image.shape[1])
        result = draw_face_measurements(
            image, face, distance_cm, angle_degrees
        )
        print(f"Estimated distance: {distance_cm:.1f} cm")
        print(f"Horizontal angle: {angle_degrees:.1f} degrees")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(OUTPUT_PATH), result):
        raise RuntimeError(f"Could not save output image: {OUTPUT_PATH}")

    cv2.imshow("Monocular Face Distance Estimation", result)
    print("Press any key in the image window to close it.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
