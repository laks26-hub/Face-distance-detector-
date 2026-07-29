import math

from src.config import FOCAL_LENGTH, FACE_WIDTH_CM


def estimate_distance(face_width_pixels: int) -> float:
    """
    Estimate face distance using the pinhole camera model.

    Z = (f * W) / w_px
    """
    if face_width_pixels <= 0:
        raise ValueError("Face width must be greater than zero.")

    distance_cm = (
        FOCAL_LENGTH * FACE_WIDTH_CM
    ) / face_width_pixels

    return distance_cm


def estimate_angle(face_center_x: int, image_width: int) -> float:
    """
    Estimate horizontal angle of the face relative to image center.

    theta = atan((x - cx) / f)
    """
    if image_width <= 0:
        raise ValueError("Image width must be greater than zero.")

    image_center_x = image_width / 2

    angle_radians = math.atan(
        (face_center_x - image_center_x) / FOCAL_LENGTH
    )

    return math.degrees(angle_radians)