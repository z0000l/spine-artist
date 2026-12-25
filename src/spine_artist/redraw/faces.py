"""Every expression on the redrawn head, without another drawing.

The expressions of a portrait differ from the one its picture shows in the eyes, brows, mouth, blush and shadow. Around
every pixel the old expression is read as a * the old picture + b (a shadow or a blush over the lines that are there, a
blush gone), and the redrawn lines take the same a and b. Where the expression draws something else instead, its own
drawing goes in with a soft edge, in the tones the redraw gave that place."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from ..cutout import key_cut
from .pixels import Box, blur

MOVED = 4           # levels from which an expression changes a pixel
NEAR = 5.           # px around a pixel that tell how the expression changes it
OTHER = 7           # levels from which it shows something else
PIECE = 20          # px: a smaller piece of something else is none
GROW, FEATHER = 5, 2.
TONE = 14.          # px over which the redraw's shift of colour is read
BEYOND = 4          # px the pictures reach beyond the face slots
ROOM = 200          # px around the face that tell its ground
GROUND = 48         # levels up to which a pixel is the ground


def _soft(mask: np.ndarray) -> np.ndarray:
    grown = cv2.dilate(np.uint8(mask), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GROW * 2 + 1,) * 2))
    return blur(grown.astype(np.float32), FEATHER)[..., None]


def on_new_head(old: np.ndarray, new: np.ndarray, face: np.ndarray) -> np.ndarray:
    """The expression `face`, drawn on the picture `old`, on its redrawing `new` (all of one place, three channels)."""
    tone = blur(new - old, TONE)
    moved = np.abs(face - old).max(2) > MOVED
    if not moved.any():
        return new
    mean_old, mean_face = blur(old, NEAR), blur(face, NEAR)
    a = (blur(old * face, NEAR) - mean_old * mean_face) / (blur(old * old, NEAR) - mean_old * mean_old + 6)
    a = a.clip(0, 1.2)
    other = blur(np.abs(face - (a * (old - mean_old) + mean_face)).max(2), 1.) > OTHER
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(other & moved), connectivity=8)
    other = np.isin(labels, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= PIECE])
    lines = (a * (new - blur(new, NEAR)) + mean_face + tone).clip(0, 255)
    m, t = _soft(moved), _soft(other)
    return (new * (1 - m) + lines * m) * (1 - t) + (face + tone).clip(0, 255) * t


def around(cover: np.ndarray) -> Box:
    """The face slots' box with room around it."""
    ys, xs = np.nonzero(cover)
    height, width = cover.shape
    return (max(0, int(xs.min()) - ROOM), max(0, int(ys.min()) - ROOM),
            min(width, int(xs.max()) + 1 + ROOM), min(height, int(ys.max()) + 1 + ROOM))


def kept(picture: np.ndarray, cover: np.ndarray, ground: np.ndarray) -> Image.Image:
    """`picture` where the face slots cover (`cover`, bool) and a little beyond, clear elsewhere and where it shows the
    ground, as in a gap of the hair beside the chin."""
    solid = cv2.dilate(np.uint8(cover), np.ones((2 * BEYOND + 1,) * 2, np.uint8)) > 0
    alpha, colour = solid.astype(np.float32), picture.clip(0, 255)
    if (np.abs(colour - ground).max(2)[solid] < GROUND).any():
        share, own = key_cut(colour, tuple(float(v) for v in ground))
        alpha, colour = share * alpha, np.where((share < 1)[..., None], own, colour)
    return Image.fromarray(np.uint8(np.rint(np.dstack([colour.clip(0, 255), alpha * 255]))), 'RGBA')
