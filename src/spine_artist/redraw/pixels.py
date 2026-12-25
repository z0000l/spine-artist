"""What the modules beside this one share. Pictures are float32 (H, W, 3, 0..255), boxes left, top, right and bottom."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .. import cutout

Box = tuple[int, int, int, int]
OFF_GROUND = 40     # levels from which a pixel is not the ground


def load(path, size: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as file:
        image = file.convert('RGB')
    if size and image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(image, np.float32)


def as_image(picture: np.ndarray) -> Image.Image:
    return Image.fromarray(np.uint8(np.rint(picture.clip(0, 255))))


def cut(picture: np.ndarray, box: Box) -> np.ndarray:
    return picture[box[1]:box[3], box[0]:box[2]]


def figure(picture: np.ndarray, ground: np.ndarray, inside: int = 0) -> np.ndarray:
    """Where the figure is, at least `inside` pixels from the ground; the edge of the picture is no ground."""
    mask = np.uint8(np.abs(picture - ground).max(2) > OFF_GROUND)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.erode(mask, np.ones((inside * 2 + 1,) * 2, np.uint8), borderValue=1) > 0 if inside else mask > 0


def luma(picture: np.ndarray) -> np.ndarray:
    return picture @ np.array([.299, .587, .114], np.float32)


def slope(values: np.ndarray) -> np.ndarray:
    """How steep `values` (H, W) is, in levels per pixel."""
    return np.hypot(cv2.Sobel(values, cv2.CV_32F, 1, 0), cv2.Sobel(values, cv2.CV_32F, 0, 1)) / 8


def lab(picture: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(picture / 255, np.float32), cv2.COLOR_RGB2LAB)


def rgb(picture: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(picture.astype(np.float32), cv2.COLOR_LAB2RGB).clip(0, 1) * 255


def blur(picture: np.ndarray, radius: float) -> np.ndarray:
    return cv2.GaussianBlur(picture, (0, 0), radius)


def ramp(values: np.ndarray, low: float, high: float) -> np.ndarray:
    t = np.clip((values - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def ground_share(picture: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """How much of the key colour `ground` each pixel shows (H, W, 0..1)."""
    sides = cutout._sides(ground)
    return np.clip(cutout.excess(picture, sides) / float(cutout.excess(ground, sides)), 0, 1)
