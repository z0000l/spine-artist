"""The redrawn picture in the old one's own colours.

A model shifts colours a little, bare skin most of all. Around every pixel the old colour is read as an affine function
of the redrawn one, mostly from flat places (lines count little, the ground not at all), drawn towards no change; the
redrawn picture then goes through that function, and its lines and shading stay its own."""
from __future__ import annotations

import cv2
import numpy as np

from .pixels import lab, rgb

NEAR = 14.          # px of the half-size picture
PULL = 6.           # towards no change
LINE = 9            # levels of Lab lightness between neighbours from which a place is no flat one
LINES = .15         # what a line counts against a flat place
GROUND = 48         # levels up to which a pixel is the ground


def own_colours(old: np.ndarray, new: np.ndarray, ground: np.ndarray) -> np.ndarray:
    height, width = new.shape[:2]
    half = width // 2, height // 2
    small_old, small_new = (cv2.resize(v, half, interpolation=cv2.INTER_AREA) for v in (old, new))
    was, now = lab(small_old), lab(small_new)

    def on_ground(picture):
        return np.abs(picture - ground).max(2) < GROUND

    def edge(values):
        steps = cv2.morphologyEx(values[..., 0], cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        return cv2.dilate(steps, np.ones((3, 3), np.uint8)) > LINE

    off = cv2.dilate(np.uint8(on_ground(small_old) | on_ground(small_new)), np.ones((5, 5), np.uint8)) > 0
    weight = np.where(off, 0, np.where(edge(was) | edge(now), LINES, 1)).astype(np.float32)

    def near(values):
        return cv2.GaussianBlur(values, (0, 0), NEAR)

    count = near(weight) + 1e-6

    def mean(values):
        return near(values * weight) / count

    apart = was - now
    mean_now, mean_apart = (np.dstack([mean(v[..., i]) for i in range(3)]) for v in (now, apart))
    spread, along = (np.zeros((*weight.shape, 3, 3), np.float32) for _ in range(2))
    for i in range(3):
        for j in range(3):
            spread[..., i, j] = mean(now[..., i] * now[..., j]) - mean_now[..., i] * mean_now[..., j]
            along[..., i, j] = mean(now[..., i] * apart[..., j]) - mean_now[..., i] * mean_apart[..., j]
    slope = np.linalg.solve(spread + PULL * np.eye(3, dtype=np.float32), along)
    shift = mean_apart - np.einsum('...i,...ij->...j', mean_now, slope)
    told = np.dstack([slope.reshape(*weight.shape, 9), shift])
    wide = np.dstack([near(told[..., i] * count) for i in range(12)]) / near(count)[..., None]
    wide *= np.clip(count / .02, 0, 1)[..., None]
    wide = np.dstack([cv2.resize(wide[..., i], (width, height), interpolation=cv2.INTER_LINEAR) for i in range(12)])
    drawn = lab(new)
    out = rgb(drawn + np.einsum('...i,...ij->...j', drawn, wide[..., :9].reshape(height, width, 3, 3)) + wide[..., 9:])
    return np.where(on_ground(new)[..., None], new, out)
