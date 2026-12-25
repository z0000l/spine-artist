"""Where what is cut out of a drawing ends: along the drawing's own line, to a part of a pixel.

A segmenter's mask is a pixel or two off here and there. An edge like that takes the line along in one place and leaves it
behind in the next, and the eye sees a hand that shook."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .masks import among, blobs, deep, far, grow, nearest_paint, soft, wear

WIDE = 1.5          # px: how wide the drawing's lines are, about
BESIDE = 2.         # px on either side of one whose paint it is told from
REACH = 5.          # px from the mask's edge where the line is looked for
STEP = .5           # px between the places looked at
DARK = 60.          # a line this much darker (of 255) than what lies beside it is as sure as one can be
STAYS = 4.          # what a px away from the mask's edge costs, in such darkness
BENDS = 24.         # and a step more or less from one px of the edge to the next, squared
FEW = 12            # px: a shorter edge is a speck's and stays as it is
SURE = 24.          # a line this much darker than what lies beside it is one
EVEN = 8.           # px along the edge over which it is evened where nothing is drawn that it could follow
FINE = 4            # parts of a pixel to a side in which the edge is drawn


@dataclass
class Edge:
    """The edge of a mask brought to the lines of a drawing."""

    within: np.ndarray          # how far (px) a pixel lies inside; less than nothing outside
    lined: np.ndarray           # how surely the drawing has a line at the edge next to a pixel, 0 to 1


def _along(values: np.ndarray, sigma: float) -> np.ndarray:
    """Values along a closed edge, evened."""
    more = min(len(values), int(4 * sigma) + 1)
    wide = np.concatenate([values[-more:], values, values[:more]]).astype(np.float32)
    return cv2.GaussianBlur(wide.reshape(len(wide), -1), (1, 0 if len(wide) > 1 else 1), sigmaX=sigma, sigmaY=sigma)[more:-more].reshape(values.shape)


def _paced(points: np.ndarray) -> np.ndarray:
    """A closed edge as points one px apart."""
    long = np.hypot(*np.diff(np.vstack([points, points[:1]]), axis=0).T)
    way = np.concatenate([[0], np.cumsum(long)])
    count = max(4, int(round(way[-1])))
    at = np.arange(count) * way[-1] / count
    closed = np.vstack([points, points[:1]])
    return np.stack([np.interp(at, way, closed[:, i]) for i in (0, 1)], 1).astype(np.float32)


def _outwards(points: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """At every point of a closed edge the way out of the mask, one px long. (`inside`: the mask, soft.)"""
    ahead = np.roll(points, -2, 0) - np.roll(points, 2, 0)
    out = np.stack([ahead[:, 1], -ahead[:, 0]], 1)
    out /= np.maximum(np.hypot(*out.T), 1e-6)[:, None]
    here, there = (_look(inside, points + out * step) for step in (-1.5, 1.5))
    return out if (here - there).sum() >= 0 else -out


def _look(picture: np.ndarray, at: np.ndarray) -> np.ndarray:
    """A picture at places (x, y) that need not be whole pixels."""
    flat = at.reshape(len(at), -1, 2).astype(np.float32)
    return cv2.remap(picture, flat[..., 0], flat[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(
        at.shape[:-1] + picture.shape[2:])


def _way(worth: np.ndarray) -> np.ndarray:
    """Per point of a closed edge the column to take, so that what they are worth is most and neighbours differ least."""
    count, columns = worth.shape
    turn = min(count, 120)
    rows = np.concatenate([worth[-turn:], worth, worth[:turn]])
    moves = np.arange(-2, 3)
    cost = BENDS * STEP * STEP * moves.astype(np.float32) ** 2
    best, came = rows[0].copy(), np.zeros(rows.shape, np.int8)
    for n in range(1, len(rows)):
        wide = np.full(columns + 4, -1e9, np.float32)
        wide[2:-2] = best
        from_ = np.stack([wide[2 + move:2 + move + columns] - c for move, c in zip(moves, cost)])
        which = from_.argmax(0)
        came[n], best = moves[which], from_[which, np.arange(columns)] + rows[n]
    out = np.empty(len(rows), np.int64)
    out[-1] = best.argmax()
    for n in range(len(rows) - 1, 0, -1):
        out[n - 1] = out[n] + came[n, out[n]]
    return out[turn:turn + count]


def _first(worth: np.ndarray, places: np.ndarray) -> np.ndarray:
    """How surely no other line lies between each place and the mask's edge, 0 to 1: what lies behind a line is not the edge, as
    the letters on a cap are not, however dark they are."""
    gap, start = int((WIDE + 1) / STEP), int(np.abs(places).argmin())
    out = np.zeros_like(worth)
    for way in (1, -1):         # outwards and inwards, from a px on the other side of the mask's edge
        first = max(start - way * int(1 / STEP), 0)
        met = np.maximum.accumulate(worth[:, first::way], 1)
        out[:, first::way][:, gap:] = np.maximum(out[:, first::way][:, gap:], met[:, :-gap])
    return 1 - np.clip(out / (2 * SURE), 0, 1)


def _ends(tone: np.ndarray, way: np.ndarray, offsets: np.ndarray, inner: np.ndarray, outer: np.ndarray) -> np.ndarray:
    """Where across an edge the line found there ends on its outer side: where it is half as dark as at its darkest.

    Before something as dark as itself it shows no such end: there it is as wide as the drawing's other lines are.

    Args:
        tone: How light the drawing is, per point of the edge and place across it.
        way: The place found, a little beyond the line.
        offsets: How far the places are from the point, outwards.
        inner, outer: How light it is on the two sides of the line.
    """
    rows, count = np.arange(len(tone)), tone.shape[1]
    back = int((WIDE + 1) / STEP)
    near = np.stack([tone[rows, np.clip(way - n, 0, count - 1)] for n in range(back + 1)], 1)
    core = np.clip(way - near.argmin(1), 0, count - 1)
    darkest = tone[rows, core]

    def half(side: np.ndarray, step: int) -> np.ndarray:
        level, at = (side + darkest) / 2, np.full(len(tone), np.nan, np.float32)
        for n in range(1, back + 3):
            a, b = (np.clip(core + step * m, 0, count - 1) for m in (n - 1, n))
            low, high = tone[rows, a], tone[rows, b]
            here = np.isnan(at) & (high >= level) & (high > low)
            at[here] = (offsets[a] + (offsets[b] - offsets[a]) * ((level - low) / np.maximum(high - low, 1e-3)).clip(0, 1))[here]
        return np.where(side - darkest >= SURE, at, np.nan)

    starts, ends = half(inner, -1), half(outer, 1)
    wide = ends - starts
    usual = float(np.clip(np.nanmedian(wide), 1, 2 * WIDE)) if np.isfinite(wide).any() else WIDE
    out = np.where(np.isfinite(ends) & ~(wide > 2 * WIDE + 1), ends, starts + usual)
    return np.where(np.isfinite(out), out, offsets[way])


def _border(paint: np.ndarray, offsets: np.ndarray, way: np.ndarray, line: int, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Where across an edge the paint within turns into the paint beyond, and whether the two are different ones.

    Args:
        paint: The drawing, per point of the edge and place across it.
        offsets: How far the places are from the point, outwards.
        way: The place found, a little beyond the line.
        line, side: How many places a line is wide, and the paint on either side of it that is looked at.
    """
    rows, count = np.arange(len(paint))[:, None], paint.shape[1]
    mean = lambda first, last: paint[rows, np.clip(way[:, None] + np.arange(first, last), 0, count - 1)].mean(1)
    inner, outer = mean(-line - side, -line), mean(0, side)
    axis = outer - inner
    share = ((paint - inner[:, None]) * axis[:, None]).sum(-1) / np.maximum((axis ** 2).sum(-1), 1)[:, None]
    at = np.clip(way[:, None] + np.arange(-line - side, side), 0, count - 1)
    over = np.take_along_axis(share, at, 1) >= .5
    here = np.where(over.any(1), over.argmax(1), line + side)
    last = np.clip(here, 1, at.shape[1] - 1)
    a, b = at[rows[:, 0], last - 1], at[rows[:, 0], last]
    low, high = share[rows[:, 0], a], share[rows[:, 0], b]
    part = np.clip((.5 - low) / np.maximum(high - low, 1e-3), 0, 1)
    return offsets[a] + (offsets[b] - offsets[a]) * part, (np.abs(axis).max(-1) > SURE) & over.any(1)


def _beyond(mask: np.ndarray, drawn: np.ndarray, seen: np.ndarray | None) -> np.ndarray:
    """Where a mask goes on over the paint beside it, past the drawing's own edge."""
    band = int(REACH) + 2
    inner, outer = wear(mask, band), ~grow(mask, band)
    if not inner.any() or not outer.any():
        return mask & False
    paint = soft(np.float32(drawn), .5)
    into, beside = nearest_paint(paint, inner), nearest_paint(paint, outer)
    to_part, to_room = np.abs(paint - into).max(-1), np.abs(paint - beside).max(-1)
    # (beside something as dark as a line, that line would pass for it)
    room = mask & ~inner & (to_room < SURE) & (to_room < to_part / 2) & (beside.min(-1) > DARK)
    if seen is not None:
        room &= seen
    labels, stats = blobs(room)
    ends = np.bincount(labels[room & ~wear(mask, 1)], minlength=len(stats))
    # (what lies behind a line and only meets the paint beside it where that breaks off is a light on the part's own edge)
    return among(labels, [i for i in range(1, len(stats)) if ends[i] > max(stats[i, 2], stats[i, 3]) / 2])


def edge(mask: np.ndarray, drawn: np.ndarray, seen: np.ndarray | None = None) -> Edge:
    """A mask's edge brought to the outer side of the drawing's line next to it, evenly.

    Args:
        mask: What is cut out, a pixel or two off at its edge.
        drawn: The drawing.
        seen: Where the drawing shows that edge; elsewhere another piece lies on it, whose lines tell nothing. Everywhere by
            default.
    """
    pad = 8
    mask = mask & ~_beyond(mask, drawn, seen)
    wide = np.pad(mask, pad, mode='edge').astype(np.uint8)
    picture = np.pad(drawn, ((pad, pad), (pad, pad), (0, 0)), mode='edge').astype(np.float32)
    shows = np.ones(wide.shape, np.float32) if seen is None else soft(np.pad(seen, pad, mode='edge').astype(np.float32), 1)
    dark, inside = picture.min(-1), soft(wide.astype(np.float32), 1.5)
    found, _ = cv2.findContours(wide, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    offsets = np.arange(-REACH - WIDE - BESIDE, REACH + BESIDE + STEP / 2, STEP, np.float32)
    line, side = int(WIDE / STEP), int(BESIDE / STEP)
    first = line + side
    places = offsets[first:len(offsets) - side]
    polygons, marks = [], []
    for contour in found:
        points = contour[:, 0].astype(np.float32)
        if len(points) < FEW:
            polygons.append(points)
            continue
        points = _paced(_along(_paced(points), 2))
        out = _outwards(points, inside)
        ways = points[:, None] + out[:, None] * offsets[None, :, None]
        tone = _look(dark, ways)
        paint = _look(picture, ways)
        total = np.concatenate([np.zeros((len(points), 1), np.float32), np.cumsum(tone, 1)], 1)
        colours = np.concatenate([np.zeros((len(points), 1, 3), np.float32), np.cumsum(paint, 1)], 1)
        n = np.arange(first, len(offsets) - side)
        ink = (total[:, n] - total[:, n - line]) / line
        inner, outer = (total[:, n - line] - total[:, n - first]) / side, (total[:, n + side] - total[:, n]) / side
        within, beyond = inner - ink, outer - ink
        other = np.abs((colours[:, n + side] - colours[:, n]) - (colours[:, n - line] - colours[:, n - first])).max(-1) / side
        shown = _look(shows, points)[:, None]
        worth = np.clip(within, 0, DARK) + np.clip(beyond, 0, DARK) + .5 * np.clip(other, 0, DARK)
        worth = worth * _first(worth, places) * shown - STAYS * np.abs(places - .5)[None]
        way = _way(worth.astype(np.float32))
        rows = np.arange(len(points))
        sure = np.clip((np.maximum(within, 0) + np.maximum(beyond, 0))[rows, way] / SURE - .5, 0, 1) * shown[:, 0]
        found_ = _ends(tone, way + first, offsets, inner[rows, way], outer[rows, way])
        # (where the drawing only has a soft shade the edge runs on evenly: it must not step from one faint line to the next)
        firm, place = _along(np.clip(2 * sure, 0, 1).astype(np.float32), 4), places[way].astype(np.float32)
        # (but one paint that ends at another tells where, with a faint line between them or none)
        ends, plain = _border(paint, offsets, way + first, line, side)
        plain = _along((plain * (shown[:, 0] > .5)).astype(np.float32), 2)
        soft_ = plain * _along(np.where(plain > .5, ends, place).astype(np.float32), EVEN / 2) + (1 - plain) * _along(place, EVEN)
        lies = firm * _along(np.where(sure > 0, found_, place).astype(np.float32), 1.5) + (1 - firm) * soft_
        calm = _along(points, EVEN) - points
        calm *= (shown[:, 0] * (1 - firm) * (1 - plain) * np.clip((REACH - STEP - np.hypot(*calm.T)) / WIDE, 0, 1))[:, None]       # (but a corner is one)
        new = points + calm + out * lies[:, None]
        polygons.append(new)
        marks.append((new, _along(sure, 3)))
    fine = np.zeros((wide.shape[0] * FINE, wide.shape[1] * FINE), np.uint8)
    # (a pixel's middle is where its number says; `shift` gives parts of a pixel)
    cv2.fillPoly(fine, [np.int32(np.rint(((p + .5) * FINE - .5) * 16)) for p in polygons], 1, shift=4)
    fine = fine > 0
    away = (deep(fine) - far(fine)).reshape(wide.shape[0], FINE, wide.shape[1], FINE).mean((1, 3)) / FINE
    lined = np.zeros(wide.shape, np.float32)
    if marks:
        spots, value = np.zeros(wide.shape, bool), np.zeros(wide.shape + (3,), np.float32)
        for new, sure in marks:
            x, y = np.rint(new).astype(int).T
            x, y = x.clip(0, wide.shape[1] - 1), y.clip(0, wide.shape[0] - 1)
            spots[y, x], value[y, x] = True, sure[:, None]
        lined = nearest_paint(value, spots)[..., 0]
    cut = np.s_[pad:-pad, pad:-pad]
    return Edge(away[cut].astype(np.float32), lined[cut])
