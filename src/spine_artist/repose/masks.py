"""Small operations on masks and pictures the modules beside this one share. Masks are bool arrays, pictures float32."""
from __future__ import annotations

import cv2
import numpy as np


LARGE = 12          # px of a radius from which on it is quicker to measure how far every pixel is than to go round each with a disc


def disc(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def grow(mask: np.ndarray, radius: int) -> np.ndarray:
    mask, out = mask.astype(np.uint8), np.zeros(mask.shape, bool)
    left, top, wide, high = cv2.boundingRect(mask)
    at = np.s_[max(top - radius, 0):top + high + radius, max(left - radius, 0):left + wide + radius]      # (it reaches no further)
    if wide and radius > LARGE:
        out[at] = cv2.distanceTransform(1 - mask[at], cv2.DIST_L2, cv2.DIST_MASK_PRECISE) < radius + .5
    elif wide:
        out[at] = cv2.dilate(mask[at], disc(radius)) > 0
    return out


def wear(mask: np.ndarray, radius: int) -> np.ndarray:
    """The mask worn down by `radius`; the edge of the picture wears nothing."""
    return cv2.erode(mask.astype(np.uint8), disc(radius), borderValue=1) > 0


def opened(mask: np.ndarray, radius: int) -> np.ndarray:
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disc(radius)) > 0


def closed(mask: np.ndarray, radius: int) -> np.ndarray:
    """The mask with gaps up to `radius` closed, also where it lies at the edge of the picture."""
    pad = radius + 4
    return cv2.morphologyEx(np.pad(mask, pad, mode='edge').astype(np.uint8), cv2.MORPH_CLOSE, disc(radius))[pad:-pad, pad:-pad] > 0


def far(mask: np.ndarray) -> np.ndarray:
    """How far every pixel is from the mask; a million where the mask is empty."""
    if not mask.any():
        return np.full(mask.shape, 1e6, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def deep(mask: np.ndarray) -> np.ndarray:
    """How far every pixel of the mask is from its edge; 0 outside. The edge of the picture is an edge too."""
    return cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]


def blobs(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """The connected pieces of a mask: their labels (0 is outside) and, per label, left, top, width, height and area."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=connectivity)
    return labels, stats


def among(labels: np.ndarray, keep) -> np.ndarray:
    """Where the labels are one of `keep`."""
    table = np.zeros(int(labels.max()) + 1, bool)
    table[[i for i in keep]] = True
    return table[labels]


def soft(picture: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(picture.astype(np.float32), (0, 0), sigma)


def step(t: np.ndarray) -> np.ndarray:
    """0 below 0, 1 above 1, smooth between."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def edges(picture: np.ndarray) -> np.ndarray:
    """How much the paint changes at a pixel, 0..255, in its strongest channel."""
    return cv2.morphologyEx(np.uint8(np.clip(picture, 0, 255)), cv2.MORPH_GRADIENT, disc(1)).max(-1)


def nearest_paint(picture: np.ndarray, known: np.ndarray) -> np.ndarray:
    """At every pixel the colour the picture has at the nearest one of `known`, which must not be empty."""
    _, labels = cv2.distanceTransformWithLabels(np.uint8(~known), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    paint = np.zeros((int(labels.max()) + 1, picture.shape[-1]), np.float32)
    paint[labels[known]] = picture[known]
    return paint[labels]


def nearest(a: np.ndarray, b: np.ndarray, radius: int = 3) -> np.ndarray:
    """How far each pixel's colour in `a` is from the closest one in `b` within `radius`: a line moved by a pixel is
    the same line."""
    height, width = a.shape[:2]
    best = np.abs(a - b).max(-1)
    rows, cols = np.nonzero(best > 1)
    if not len(rows):
        return best
    # only where the two differ at all
    at = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    wide = cv2.copyMakeBorder(b, radius, radius, radius, radius, cv2.BORDER_REPLICATE)
    part, found = a[at], best[at]
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            other = wide[dy + at[0].start:dy + at[0].stop, dx + at[1].start:dx + at[1].stop]
            np.minimum(found, np.abs(part - other).max(-1), out=found)
    return best


def around(mask: np.ndarray, margin: int) -> tuple[slice, slice]:
    """The rows and columns of a mask with a margin, as an index; the first pixel when it is empty."""
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return slice(0, 1), slice(0, 1)
    return (slice(max(0, rows.min() - margin), rows.max() + margin + 1),
            slice(max(0, cols.min() - margin), cols.max() + margin + 1))


def ink(picture: np.ndarray, depth: float = 14) -> np.ndarray:
    """The picture's drawn lines: strokes darker than what lies on both sides of them, by more than `depth` (of 255)."""
    darkest = picture.min(-1).astype(np.float32)
    return darkest - cv2.morphologyEx(darkest, cv2.MORPH_CLOSE, disc(3)) < -depth
