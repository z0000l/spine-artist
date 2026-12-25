"""How a portrait is split for redrawing at its own density.

The figure is cut from the top down into as few parts as fit one drawing each, at the width the figure has in the rows
a part is needed for. A drawing has at most MOST pixels; a part may ask for a tenth more and is then drawn a little
smaller. Each part shares its first LAP rows with the one above. In those the seam runs (SEAM), and the picture the part
is drawn from goes over from the new drawing to the old picture (HOLD), so the face lies wholly above or below them.
Among equal numbers of parts the seams with the least detail win."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .pixels import Box, figure, luma, slope

MOST = 1504 * 1504
SLACK = 1.1
GRID = 32
LAP = 330
SEAM, HOLD = (24, 136), (122, 162)      # rows below a part's top
NEED = 100          # rows below a part's top from which it has to show the figure's whole width
EDGE = 16           # px of ground around the figure
LEAST = 320         # rows a part draws of its own
SPECK = 200         # px: a smaller piece is no part of the figure
DETAIL = 4          # levels per pixel


def _body(picture: np.ndarray, ground: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(figure(picture, ground)), connectivity=8)
    return np.isin(labels, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= SPECK])


def split(picture: np.ndarray, ground: np.ndarray, face: Box | None = None) -> list[Box]:
    """The boxes of the parts, from the top down, each a multiple of GRID wide and high; none without a figure."""
    body = _body(picture, ground)
    if not body.any():
        return []
    height, width = body.shape
    rows = np.flatnonzero(body.any(1))
    top, bottom = max(0, int(rows[0]) - EDGE), min(height, int(rows[-1]) + 1 + EDGE)
    busy = (body & (cv2.blur(slope(luma(picture)), (9, 9)) > DETAIL)).sum(1)

    def up(length: int) -> int:
        return -(-length // GRID) * GRID

    def box(y0: int, y1: int, first: bool) -> Box:
        high = up(y1 - y0)
        y0 = max(0, min(y0, height - high))
        y1 = y0 + high
        shown = np.flatnonzero(body[y0 if first else y0 + NEED:y1].any(0))
        if not len(shown):
            shown = np.flatnonzero(body.any(0))
        x0, x1 = max(0, int(shown[0]) - EDGE), min(width, int(shown[-1]) + 1 + EDGE)
        wide = up(x1 - x0)
        x0 = min(max(0, x0 - (wide - (x1 - x0)) // 2), max(0, width - wide))
        return x0, y0, x0 + wide, y1

    def share(b: Box) -> float:
        return (b[2] - b[0]) * (b[3] - b[1]) / MOST

    @lru_cache(None)
    def rest(y0: int, first: bool) -> tuple[int, float, tuple[Box, ...]]:
        last = box(y0, bottom, first)
        ways = [(1, max(0, share(last) - 1) * 10, (last,))] if share(last) <= SLACK else []
        for y1 in range(y0 + LEAST, bottom - LAP, GRID // 2):
            b = box(y0, y1 + LAP, first)
            if share(b) > SLACK:
                break
            if face and not (face[3] <= y1 + SEAM[0] or face[1] >= y1 + HOLD[1]):
                continue
            count, cost, more = rest(y1, False)
            detail = busy[y1 + SEAM[0]:y1 + SEAM[1]].mean() / 100
            ways.append((count + 1, cost + max(0, share(b) - 1) * 10 + detail, (b, *more)))
        return min(ways, default=(1000, 0, ()))

    count, _, boxes = rest(top, True)
    return list(boxes) if count < 1000 else []


def drawn_size(box: Box) -> tuple[int, int]:
    """The width and height a part is drawn at: its own, or as large as one drawing may be."""
    width, height = box[2] - box[0], box[3] - box[1]
    scale = min(1, (MOST / (width * height)) ** .5)
    return max(GRID, int(width * scale) // GRID * GRID), max(GRID, int(height * scale) // GRID * GRID)
