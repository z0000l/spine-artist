"""Redrawn parts of a portrait laid back on the old picture and joined into the whole figure.

A redraw moves things by a few pixels, smoothly over the picture. `lay` follows textured places from the old picture to
the drawing, fits one smooth field (cubic in x and y, outliers left out) and samples the drawing through it. The next
part starts from the drawing above it (`next_view`), takes its tones (`matched`) and meets it along the row where the two
drawings differ least (`joined`)."""
from __future__ import annotations

import cv2
import numpy as np

from .pixels import Box, blur, cut, figure, ground_share, lab, luma, ramp, rgb, slope
from .split import HOLD, SEAM

ORDER = 3           # of the field in x and y
FOLLOWED = 60       # places: fewer tell no field, and the drawing stays where it is
SOFT = 5            # rows to each side over which the parts go over into each other along the seam
PULL = 30.          # towards no change of tone
SAME = 500          # px of flat places: fewer tell no change of tone


def _field(old: np.ndarray, new: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """The smooth displacement new - old of places over a picture, as the two maps `cv2.remap` takes."""
    powers = [(i, j) for i in range(ORDER + 1) for j in range(ORDER + 1 - i)]
    x, y = old[:, 0] / width * 2 - 1, old[:, 1] / height * 2 - 1
    a = np.stack([x ** i * y ** j for i, j in powers], 1).astype(np.float64)
    moved, weight = (new - old).astype(np.float64), np.ones(len(old))
    for _ in range(30):
        root = np.sqrt(weight)[:, None]
        k = np.linalg.lstsq(a * root, moved * root, rcond=None)[0]
        left = np.hypot(*(moved - a @ k).T)
        weight = np.clip(1 - (left / (4 * max(.3, 1.4826 * np.median(left)))) ** 2, 0, None) ** 2
    cube = np.zeros((ORDER + 1, ORDER + 1, 2))
    for (i, j), value in zip(powers, k):
        cube[i, j] = value
    grid = np.polynomial.polynomial.polygrid2d(np.arange(width) / width * 2 - 1, np.arange(height) / height * 2 - 1, cube)
    # where nothing was followed (the flat ground) the field stays in the range seen
    seen = a @ k
    dx, dy = (np.clip(grid[i].T, seen[:, i].min() - 1, seen[:, i].max() + 1) for i in (0, 1))
    return (np.arange(width)[None] + dx).astype(np.float32), (np.arange(height)[:, None] + dy).astype(np.float32)


def _follow(old: np.ndarray, new: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    before, after = (np.uint8(blur(luma(v), 1.).clip(0, 255)) for v in (old, new))
    places = cv2.goodFeaturesToTrack(before, 8000, .005, 6, mask=np.uint8(mask) * 255)
    if places is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    look = {'winSize': (25, 25), 'maxLevel': 3}
    there, found, _ = cv2.calcOpticalFlowPyrLK(before, after, places, None, **look)
    back, again, _ = cv2.calcOpticalFlowPyrLK(after, before, there, None, **look)
    good = (found[:, 0] > 0) & (again[:, 0] > 0) & (np.abs(back - places).max((1, 2)) < .5)
    return places[good, 0], there[good, 0]


def _on_key(new: np.ndarray, old: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """The drawing's own ground, a little off, made the key colour again, at edges in proportion to it."""
    clear = cv2.erode(np.uint8(~figure(old, ground)), np.ones((13, 13), np.uint8)) > 0
    if not clear.any():
        return new
    drawn = np.median(new[clear], 0)
    if ground_share(drawn[None], ground)[0] < .5:
        return new
    return (new + ground_share(new, drawn)[..., None] * (ground - drawn)).clip(0, 255)


def lay(old: np.ndarray, new: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """The drawing `new` of the picture `old`, with everything back in its old place."""
    height, width = old.shape[:2]
    places, there = _follow(old, new, figure(old, ground, 2) & figure(new, ground, 2))
    new = _on_key(new, old, ground)
    if len(places) < FOLLOWED:
        return new
    x, y = _field(places, there, width, height)
    return cv2.remap(new, x, y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=ground.tolist()).clip(0, 255)


def next_view(old: np.ndarray, done: np.ndarray, box: Box) -> np.ndarray:
    """What the part `box` is drawn from: the old picture, its top rows as the part above was drawn."""
    t = ramp(np.arange(old.shape[0]), box[1] + HOLD[0], box[1] + HOLD[1])[:, None, None]
    return cut(done * (1 - t) + old * t, box)


def _terms(values: np.ndarray) -> np.ndarray:
    light, a, b = (values / 50.).T
    return np.stack([np.ones_like(light), light, a, b, light * light, light * a, light * b, a * a, a * b, b * b], 1)


def matched(old: np.ndarray, done: np.ndarray, new: np.ndarray, box: Box, ground: np.ndarray) -> np.ndarray:
    """The part `new` in the tones of the part above it.

    The shift between them is read where both drew the same flat places, as one smooth function of the colour (quadratic
    in Lab, drawn towards no shift, outliers left out), and is never more than was seen there."""
    rows = box[0], box[1] + 8, box[2], box[1] + 142
    above, below, was = cut(done, rows), new[8:142], cut(old, rows)
    flat = figure(was, ground, 4) & (cv2.blur(slope(luma(was)), (7, 7)) < 4)
    if flat.sum() < SAME:
        return new
    x = lab(blur(below, 2))[flat].astype(np.float64)
    apart = lab(blur(above, 2))[flat] - x
    a, weight = _terms(x), np.ones(len(x))
    for _ in range(20):
        k = np.linalg.solve(a.T @ (a * weight[:, None]) + np.eye(a.shape[1]) * PULL, a.T @ (apart * weight[:, None]))
        left = np.sqrt(((apart - a @ k) ** 2).sum(1))
        weight = 1 / np.maximum(1, left / (1.5 * max(.5, np.median(left))))
    low, high = np.quantile(a @ k, (.005, .995), 0)
    whole = lab(new)
    # by the colour of the surface, not of the pixel: the faint upright bands a model leaves would be deepened
    calm = cv2.bilateralFilter(whole, 31, 12, 14)
    shift = (_terms(calm.reshape(-1, 3).astype(np.float64)) @ k).clip(low, high).reshape(whole.shape)
    return rgb(whole + shift * (1 - ground_share(new, ground))[..., None])


def _seam(above: np.ndarray, below: np.ndarray, low: list[int], step: int = 3) -> np.ndarray:
    """The row, per column, of the cheapest way from left to right through the rows both parts drew.

    `low`: the highest row it may have at the left and at the right end."""
    cost = blur(np.abs(above - below).sum(2), 1.5) + 2.
    height, width = cost.shape
    cost[:low[0], 0] = cost[:low[1], -1] = 1e6
    bend = 1.5 * np.abs(np.arange(-step, step + 1))
    total, back = cost[:, 0].copy(), np.zeros((height, width), np.int32)
    for x in range(1, width):
        near = np.pad(total, step, constant_values=np.inf)
        ways = np.stack([near[i:i + height] + bend[i] for i in range(2 * step + 1)])
        best = ways.argmin(0)
        back[:, x] = np.arange(height) + best - step
        total = ways[best, np.arange(height)] + cost[:, x]
    rows = np.zeros(width, np.int32)
    rows[-1] = total.argmin()
    for x in range(width - 1, 0, -1):
        rows[x - 1] = back[rows[x], x]
    return rows


def joined(old: np.ndarray, done: np.ndarray, new: np.ndarray, box: Box, ground: np.ndarray) -> np.ndarray:
    """The drawing so far with the part `new` below the seam; what lies beside the part's box is the part's above."""
    first, last = box[1] + SEAM[0], box[1] + SEAM[1]
    shown, ends = figure(old, ground)[first:last], []
    for x in (box[0], box[2]):
        # only the part above draws whole what runs out of the box here
        rows = np.flatnonzero(shown[:, max(0, x - 6):x + 6].any(1))
        ends.append(min(int(rows[-1]) + 6, last - first - 1) if len(rows) else 0)
    seam = _seam(done[first:last, box[0]:box[2]], new[SEAM[0]:SEAM[1]], ends) + SEAM[0]
    t = ramp(np.arange(new.shape[0])[:, None] - seam[None], -SOFT, SOFT)[..., None]
    out = done.copy()
    out[box[1]:box[3], box[0]:box[2]] = cut(done, box) * (1 - t) + new * t
    return out
