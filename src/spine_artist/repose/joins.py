"""Whether the limbs of a drawing run on into their own hands.

Where two arms cross, a model may lead the one in front into the other's hand. Both are in their places then, and of the right
colours: only the lines tell. From the lower end of an arm up to its shoulder nothing has to be crossed but lines of its clothes;
from the other's there is the outline of the one in front between."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .masks import around, blobs, closed, disc, grow, soft, wear

CELL = 2            # px of the still that are looked at as one
FAINT = 8           # what is less darker (of 255) than what lies beside it is shading and no line
GAP = 2             # a gap of twice as many px in a line is closed
CROSSED = 25        # an outline's darkness times its width in px (4 drawings: 36 to 75; along one arm 0)
LOWER, UPPER = (1., .75), (0., .35)     # the lower and the upper end of a limb, by the way down it, from its very end
CORE = .4           # of a limb's width: so far beside the line through its middle nothing else is meant
SEEN = .3           # an end of which less than this share shows is none to go by


def strokes(picture: np.ndarray) -> np.ndarray:
    """How much darker each place is than what lies on both sides of it."""
    light = soft(picture, .7).mean(-1)
    return cv2.morphologyEx(cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, disc(4)), cv2.MORPH_CLOSE, disc(GAP))


def reach(price: np.ndarray, start: np.ndarray, area: np.ndarray) -> np.ndarray:
    """What it costs at least to come from `start` to each place without leaving `area`, by the `price` of a step on each."""
    cost = np.where(start & area, 0, np.inf).astype(np.float32)
    price = np.where(area, price, np.inf).astype(np.float32)
    for _ in range(price.size):
        near = cv2.erode(cost, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=np.inf)
        new = np.minimum(cost, near + price)
        if (new == cost).all():
            break
        cost = new
    return cost


def finely(line: np.ndarray) -> np.ndarray:
    """A line with a point at every px of its way."""
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    return np.stack([np.interp(np.arange(0, max(way[-1], 1)), way, line[:, k]) for k in (0, 1)], 1)


def end(line: np.ndarray, part: tuple[float, float], thick: float, seen: np.ndarray) -> np.ndarray | None:
    """One end of a limb as far as a picture shows it from there on; none where that is not enough to go by.

    Args:
        line: The points of the limb from its upper end to its lower one.
        part: Which end, `LOWER` or `UPPER`.
        thick: How wide the limb is.
        seen: Where nothing else lies over the limb or beside it.
    """
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    at = np.linspace(*part, 64) * way[-1]
    points = np.stack([np.interp(at, way, line[:, k]) for k in (0, 1)], 1)
    whole = np.zeros(seen.shape, np.uint8)
    cv2.polylines(whole, [np.int32(np.rint(points * 16))], False, 1, max(round(2 * CORE * thick), 1), cv2.LINE_8, 4)
    labels, _ = blobs((whole > 0) & seen)
    first = np.rint(points).astype(int)
    first = first[(first >= 0).all(1) & (first[:, 0] < seen.shape[1]) & (first[:, 1] < seen.shape[0])]
    first = labels[first[:, 1], first[:, 0]]
    if not first.any():
        return None
    out = labels == first[first > 0][0]
    return out if out.sum() >= SEEN * whole.sum() else None


def between(picture: np.ndarray, area: np.ndarray, lower: dict[str, np.ndarray],
            upper: dict[str, np.ndarray]) -> dict[tuple[str, str], float]:
    """How much of a drawing's lines has to be crossed at least to come from each limb's lower end to each one's upper end.

    Args:
        area: Where the drawing shows limbs.
        lower: Where those ends are, by the limb's name.
        upper: The same for the upper ends.
    """
    if not area.any():
        return {}
    at = around(area, 8)
    rows, cols = (n // CELL for n in area[at].shape)        # (that ends with the picture)
    pool = lambda a: a[at][:rows * CELL, :cols * CELL].reshape(rows, CELL, cols, CELL).max((1, 3))
    price = pool(np.maximum(strokes(picture) - FAINT, 0)) * CELL
    out, inside = {}, pool(area)
    for low, start in lower.items():
        cost = reach(price, pool(start), inside)
        for high, place in upper.items():
            there = cost[pool(place) & inside]
            out[low, high] = float(np.median(there)) if there.size else np.inf      # (both ways cross what a sleeve ends in)
    return out


@dataclass
class Limb:
    line: np.ndarray        # its points from the upper end to the lower one
    shape: np.ndarray       # where it is
    level: float            # its place in the draw order
    hand: np.ndarray        # what ends it and is no part of it


def astray(picture: np.ndarray, limbs: dict[str, Limb], area: np.ndarray, thick: float) -> list[str]:
    """The limbs whose upper end a drawing joins to another one's lower end: on the way from there one outline less is crossed
    than on the way from their own.

    Args:
        limbs: Limbs of one kind, as they should be, by name.
        area: Where the drawing shows such limbs.
        thick: How wide her wrist is.
    """
    none, lower, upper = np.zeros(area.shape, bool), {}, {}
    hands = np.any([none] + [limb.hand for limb in limbs.values()], axis=0)
    for name, limb in limbs.items():
        others = [other for key, other in limbs.items() if key != name]
        beside = grow(np.any([none] + [other.shape for other in others], axis=0), 4)
        over = np.any([none] + [other.shape for other in others if other.level > limb.level], axis=0)
        points = np.rint(limb.line).astype(int)
        inside = limb.hand[np.clip(points[:, 1], 0, area.shape[0] - 1), np.clip(points[:, 0], 0, area.shape[1] - 1)]
        line = limb.line[:np.argmax(inside)] if inside.any() else limb.line
        if len(line) < 2:
            continue
        for ends, part, hidden in ((lower, LOWER, beside), (upper, UPPER, over)):
            place = end(line, part, thick, limb.shape & ~hidden)
            if place is not None:
                ends[name] = place
    out = []
    if len(lower) > 1 and upper:
        found = between(picture, wear(closed(area, 3), 2) & ~hands, lower, upper)
        for high in upper:
            other = min([cost for (low, to), cost in found.items() if to == high and low != high], default=np.inf)
            if np.isfinite(other) and found.get((high, high), np.inf) - other > CROSSED:
                out.append(high)
    return out
