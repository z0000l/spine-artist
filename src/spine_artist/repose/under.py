"""How her outline goes on under what hangs before her, and beside it.

A drawing is made on a picture that has her head and her hair already. Where her new body meets those there is one line only, the hair's own,
and a little beside it the drawing may have that line again. When the hair swings aside, her outline is missing there, or bits of the other line
are left. So where her outline goes in under a lock, or into the narrow strip beside it that the two have mixed, it is made anew from what is
sound a little further off: it goes on the way it went, to where it comes out again, with the line it has at both ends.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .masks import among, blobs, far, grow, ink, nearest_paint
from .paint import straight_on

TELLS, SHORT = 16, 6    # px of an outline that tell which way it goes, and so many it has at least
DEEP = 5                # px from her outline inwards that its line takes, with the light or the shade beside it
BENT = 100              # degrees that it turns at most, at each end, from the straight way to where it comes out again
STRAIGHT = 30           # and so many when it only passes behind something narrow
WITHIN = .8             # of that way lies under what hangs there, or beside it
PASSES = .3             # of what tells lies on both sides of the place: it only runs past
SCRAP = 48              # px of a bit of the other line, at most
NEAR = 12               # px from where it goes on that she is told anew, at least
RUNS_ON, ROUND = 45, 75 # degrees that a line turns at most where it goes on along the place, and does not end there; round a fingertip
LINED, GAP = 3, 4       # px within which her line lies along her edge there, and so many it may be missing for


@dataclass
class End:
    """Where her outline goes in: the place (x, y), its way there, on which side of that she is (1: right), and its tones from the rim inwards."""

    at: np.ndarray
    way: np.ndarray
    side: int
    tones: np.ndarray


def _disc(points: np.ndarray, at: np.ndarray, wide: float) -> np.ndarray:
    return points[np.hypot(*(points - at).T) <= wide]


def ended(drawn: np.ndarray, hers: np.ndarray, room: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """Where her edge along a `zone` has her own outline: the line she has beside the `room` goes on there the way it went, or runs
    past a tip. Nothing of her lies beyond that."""
    hers, room, out = hers & ~zone, room & ~zone, hers & False
    if not (hers & grow(zone, 1)).any():
        return out
    lined = far(ink(drawn) & hers) <= LINED
    beside = np.where(grow(zone, 1), 2, np.where(grow(room, 1), 1, 0))
    for edge in cv2.findContours(hers.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        cols, rows = edge[:, 0].T
        if len(cols) < 2 * TELLS or not (beside[rows, cols] == 2).any() or not (beside[rows, cols] == 1).any():
            continue
        for step in (1, -1):
            xy = np.stack([cols, rows], 1)[::step].astype(float)
            kind, has = _unbroken(beside[rows, cols][::step]), lined[rows, cols][::step]
            for i in np.flatnonzero((kind == 2) & (np.roll(kind, 1) != 2)):
                at = lambda k: np.take(xy, i + k, axis=0, mode='wrap')
                before, after = at(0) - at(-TELLS), at(TELLS) - at(0)
                came = np.take(kind, i - np.arange(1, TELLS + 1), mode='wrap')
                if not (came == 1).any() or (came[:SHORT] == 2).any():
                    continue
                run = np.take(kind, i + np.arange(len(kind)), mode='wrap') == 2
                long = int(np.argmin(run)) if not run.all() else len(run)
                has_it = np.take(has, i + np.arange(long), mode='wrap')
                misses = np.flatnonzero(np.convolve(~has_it, np.ones(GAP), 'valid') >= GAP) if long >= GAP else []
                if len(misses) and misses[0] < TELLS:       # (it breaks off there: that is where it goes in)
                    continue
                long = int(misses[0]) if len(misses) else long
                turns = RUNS_ON if long < 2 * TELLS else ROUND
                if before @ after < np.cos(np.radians(turns)) * np.hypot(*before) * np.hypot(*after):
                    continue
                on = np.take(np.arange(len(kind)), i + np.arange(long), mode='wrap')
                out[rows[::step][on], cols[::step][on]] = True
    return grow(out, 2) & hers


def _unbroken(kind: np.ndarray) -> np.ndarray:
    """What lies along an edge all round, with the place (2) going on over a gap of a few px in it."""
    there = np.concatenate([kind, kind, kind]) == 2
    wide = np.ones(GAP | 1, bool)
    shut = ~np.convolve(~np.convolve(there, wide, 'same'), wide, 'same')
    return np.where(shut[len(kind):2 * len(kind)] | (kind == 2), 2, kind)


def ends(drawn: np.ndarray, hers: np.ndarray, room: np.ndarray, zone: np.ndarray, closed: np.ndarray) -> list[End]:
    """Where the line between her and the `room`, as far as both are sound, goes into a `zone`; it does not where she has `ended`."""
    hers, room = hers & ~zone, room & ~zone
    line = hers & grow(room, 1)
    depth = cv2.distanceTransform((~room).astype(np.uint8), cv2.DIST_L2, 5)
    labels, stats = blobs(line & grow(zone, 2))
    into, out = far(zone), []
    height, width = zone.shape
    for i in range(1, len(stats)):
        left, top, wide, high = stats[i, :4]
        reach = 2 * TELLS
        at = np.s_[max(top - reach, 0):min(top + high + reach, height), max(left - reach, 0):min(left + wide + reach, width)]
        corner = np.array([at[1].start, at[0].start], float)
        spot = labels[at] == i
        rows, cols = np.nonzero(spot & (into[at] <= into[at][spot].min() + .5))
        place = np.array([cols.mean(), rows.mean()])
        strokes, _ = blobs(grow(line[at], 2))       # (a line may miss a few px, where a corner of the room is narrow)
        rows, cols = np.nonzero(line[at] & (strokes == strokes[rows[0], cols[0]]))
        stroke = _disc(np.stack([cols, rows], 1).astype(float), place, TELLS)
        if len(stroke) < SHORT:
            continue
        middle = stroke.mean(0)
        if np.hypot(*(place - middle)) < PASSES * TELLS / 2 or (closed[at] & grow(spot, 2 * GAP)).any():
            continue
        way = np.linalg.svd(stroke - middle, full_matrices=False)[2][0]
        way *= np.sign(way @ (place - middle)) or 1
        place = middle + way * ((place - middle) @ way)
        mine, other = (np.stack(np.nonzero(mask[at])[::-1], 1).astype(float) for mask in (hers, room))
        mine, other = _disc(mine, place, DEEP + 1), _disc(other, place, DEEP + 1)
        if not len(mine) or not len(other):
            continue
        across = mine.mean(0) - other.mean(0)
        rows, cols = np.nonzero(hers[at] & (depth[at] < DEEP + 1.5))
        about = np.hypot(cols - place[0], rows - place[1]) <= 1.5 * TELLS
        deep, paint = np.rint(depth[at][rows, cols][about]).astype(int), drawn[at][rows, cols][about]
        tones = np.full((DEEP + 2, 3), np.nan)
        for k in range(1, DEEP + 2):
            if (deep == k).sum() >= 3:
                tones[k] = np.median(paint[deep == k], axis=0)
        if np.isnan(tones[1:]).any():
            continue
        tones[0] = tones[1]
        out.append(End(place + corner, way, int(np.sign(way[0] * across[1] - way[1] * across[0])) or 1, tones))
    return out


def _curve(a: End, b: End | None, zone: np.ndarray) -> np.ndarray | None:
    """Points along the way from one end to the other, or straight on from the one to where the zone is left; None: it is no way."""
    height, width = zone.shape

    def lies(points):
        cols, rows = np.rint(points).astype(int).T
        inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        return inside & zone[rows.clip(0, height - 1), cols.clip(0, width - 1)]

    if b is None:
        points = a.at + a.way * np.arange(0, np.hypot(height, width), .5)[:, None]
        within = lies(points)
        first = np.argmax(within) if within[:16].any() else len(points)
        last = first + (np.argmin(within[first:]) if not within[first:].all() else len(within) - first)
        return points[:last + 1] if last - first > 2 else None
    long = np.hypot(*(b.at - a.at))
    t = np.linspace(0, 1, int(3 * long) + 8)[:, None]
    points = ((2 * t ** 3 - 3 * t ** 2 + 1) * a.at + (t ** 3 - 2 * t ** 2 + t) * a.way * long
              + (3 * t ** 2 - 2 * t ** 3) * b.at + (t ** 2 - t ** 3) * b.way * long)
    return points if lies(points).mean() >= WITHIN else None


def ways(found: list[End], zone: np.ndarray, farthest: float) -> list[tuple[End, End | None, np.ndarray]]:
    """Which ends belong together, and the way between them; an end that has no other goes straight on."""
    pairs = []
    for i, a in enumerate(found):
        for j in range(i + 1, len(found)):
            b = found[j]
            way, long = b.at - a.at, np.hypot(*(b.at - a.at))
            if a.side != -b.side or not 1 < long < farthest:
                continue
            one, two = float(a.way @ way / long), float(b.way @ -way / long)
            if min(one, two) > np.cos(np.radians(BENT)):
                pairs.append((long * (3 - one - two), i, j))
    out, taken = [], set()
    for _, i, j in sorted(pairs):
        if not taken & {i, j} and (points := _curve(found[i], found[j], zone)) is not None:
            out.append((found[i], found[j], points))
            taken |= {i, j}
    for i, a in enumerate(found):
        if i not in taken and (points := _curve(a, None, zone)) is not None:
            out.append((a, None, points))
    return out


def bitten(drawn: np.ndarray, hers: np.ndarray, sure: np.ndarray, zone: np.ndarray, farthest: float) -> tuple[np.ndarray, np.ndarray]:
    """Round where something narrow, as the tip of an ear, lies over the edge of a limb, and where that edge goes on there: its outline
    goes in at one side of such a thing and comes out at the other, straight on, and none of its own runs round the bite."""
    out, edge, room = np.zeros(zone.shape, bool), np.zeros(zone.shape, bool), sure & ~hers
    for a, b, points in ways(ends(drawn, hers, room, zone, ended(drawn, hers, room, zone)), zone, farthest):
        if b is not None:
            long = float(np.hypot(*(b.at - a.at)))
            if min(a.way @ (b.at - a.at), b.way @ (a.at - b.at)) > np.cos(np.radians(STRAIGHT)) * long:
                way = _drawn(points, zone.shape) > 0
                out, edge = out | grow(way, round(NEAR + long / 2)), edge | grow(way, 2)
    return out, edge


def _until_she_shows(points: np.ndarray, over: np.ndarray, hers: np.ndarray) -> np.ndarray:
    """A way that goes straight on, as far as it is one: where it has passed under what hangs there and comes out with her on both
    sides of it, her outline would be seen, and none is. It turned away underneath, and stops short of there."""
    step = np.gradient(points, axis=0)
    across = DEEP * step[:, ::-1] * (-1, 1) / np.maximum(np.hypot(*step.T), 1e-6)[:, None]

    def on(mask, spots):
        cols, rows = np.rint(spots).astype(int).T
        return mask[rows.clip(0, mask.shape[0] - 1), cols.clip(0, mask.shape[1] - 1)]

    if len(points) < 2 * DEEP:
        return points
    hidden = on(over, points)
    shows = np.maximum.accumulate(hidden) & ~hidden & on(hers, points) & on(hers, points + across) & on(hers, points - across)
    # (the steps of such a way are half a px: it has to be out for as far as her line is wide, not only at its very end)
    out = np.flatnonzero(np.convolve(shows, np.ones(2 * DEEP), 'valid') == 2 * DEEP)
    # (and what lies round its last point is told by its sides as well)
    return points[:max(int(out[0]) - 2 * (DEEP + 2), 2)] if len(out) else points


def whole(drawn: np.ndarray, hers: np.ndarray, over: np.ndarray, beside: np.ndarray, head: np.ndarray, room: np.ndarray,
          sure: np.ndarray, farthest: float, lies_on: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A drawing and where it has her, with her outline whole under what hangs before her.

    Args:
        hers: Where she is, as far as that is told yet, also under what hangs there: that has no paint of hers.
        over: What hangs before her.
        beside: The strip beside that, and beside the rest of her head, where the drawing has mixed her with them.
        head: The rest of what lies before her: nobody sees how she goes on there.
        room: The paint of the room without her.
        sure: Where that room is seen beside her, and not through a crack.
        farthest: How long the hidden part of an outline may be, px.
        lies_on: What of her comes before that instead: its outline ends there and goes on under nothing.
    """
    zone = (over | beside) & ~head
    closed = ended(drawn, hers, sure & ~hers, zone)
    if lies_on is not None:
        closed |= lies_on
    lines = ways(ends(drawn, hers, sure & ~hers, zone, closed), zone, farthest)
    lines = [(a, b, points if b else _until_she_shows(points, over, hers)) for a, b, points in lines]
    if not lines and not (over & hers).any():
        return drawn, hers
    # (what ends beside there with an outline of its own tells nothing of the place)
    known, other = hers & ~zone & ~closed, sure & ~hers & ~zone
    wall, about = np.zeros(zone.shape, np.uint8), np.zeros(zone.shape, bool)
    for a, b, points in lines:      # (from a little before it goes in to a little behind where it comes out)
        ends_at = [points[-1:]] if b is None else [points[-1:], (b.at - 3 * b.way)[None]]
        cv2.polylines(wall, [np.rint(np.concatenate([(a.at - 3 * a.way)[None], points, *ends_at])).astype(np.int32)], False, 1)
    away = [cv2.distanceTransform(1 - _drawn(points, zone.shape), cv2.DIST_L2, 5) for _, _, points in lines]
    for (_, b, points), dist in zip(lines, away):
        about |= dist <= max(NEAR, .5 * np.hypot(*(points[-1] - points[0])) if b else 0)
    # (all of a lock that such a way goes under, for that shows neither; of what is seen beside it no more than lies near)
    hangs, _ = blobs(over & zone, 4)
    about = about & zone | among(hangs, sorted(set(np.unique(hangs[grow(wall > 0, 1)]).tolist()) - {0}))
    labels, stats = blobs(about & (wall == 0), 4)
    # which of the places between them are she: those that have more of her beside them than of the room
    out, before = hers.copy(), hers
    mine, theirs = (np.zeros(len(stats)) for _ in range(2))
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        beside_it = np.roll(np.pad(labels, 1), (dy, dx), (0, 1))[1:-1, 1:-1]
        mine += np.bincount(beside_it[known], minlength=len(stats))
        theirs += np.bincount(beside_it[other], minlength=len(stats))
    # (and those that lie on her side of the way that her outline goes on)
    for (a, _, points), dist in zip(lines, away):
        rows, cols = np.nonzero((dist <= 3) & (labels > 0))
        inner = _deep(np.stack([cols, rows], 1).astype(float), points, a.side)[0] > 0
        mine += np.bincount(labels[rows, cols][inner], minlength=len(stats))
        theirs += np.bincount(labels[rows, cols][~inner], minlength=len(stats))
    parted = set(np.unique(labels[grow(wall > 0, 1)]).tolist())
    for i in range(1, len(stats)):
        if i in parted and max(mine[i], theirs[i]) > 2 * min(mine[i], theirs[i]):
            out[labels == i] = mine[i] > theirs[i]
    repaint, bands = np.zeros(zone.shape, bool), []
    for (a, b, points), dist in zip(lines, away):
        rows, cols = np.nonzero((dist <= DEEP + 2) & (zone | grow(zone, 1) & (dist < 1.5)))
        deep, nearest = _deep(np.stack([cols, rows], 1).astype(float), points, a.side)
        out[rows, cols] = deep >= -.5
        tones = a.tones[None] if b is None else a.tones + (b.tones - a.tones) * (nearest / max(len(points) - 1, 1))[:, None, None]
        tones = np.broadcast_to(tones, (len(rows), *a.tones.shape))
        at = np.clip(deep + 1, 1, DEEP + 1)
        low = np.minimum(at.astype(int), DEEP)
        some = np.arange(len(rows))
        tone = tones[some, low] + (tones[some, low + 1] - tones[some, low]) * (at - low)[:, None]
        bands.append((rows, cols, deep, tone / np.maximum(tones[:, DEEP + 1], 1)))
        repaint[rows, cols] = True
    out &= ~head
    # her paint goes on within, without the lines that end there, and the room's where she is not
    line = far(sure & ~before) <= DEEP
    repaint |= zone & out & ~before | over & out | about & grow(line & zone, 2)
    # (nor with what is left there of the outline of her head)
    labels, stats = blobs(ink(drawn) & out)
    farthest_off = np.zeros(len(stats))
    np.maximum.at(farthest_off, labels.ravel(), far(head | over).ravel())
    repaint |= grow(among(labels, (np.flatnonzero(farthest_off[1:] <= LINED + 1) + 1).tolist()), 2) & out
    sound = out & ~repaint & ~grow(line, 1)
    if lies_on is not None:     # (what comes before a lock stays as it is, and lends no paint to what lies beneath it)
        repaint, out, sound = repaint & ~lies_on, out | before & lies_on, sound & ~lies_on
    if sound.any():
        at = _box(repaint & out, 3 * DEEP + 2)
        drawn = drawn.astype(np.float32).copy()
        drawn[at] = np.where((repaint & out)[at][..., None], straight_on(drawn[at], sound[at], (repaint & out)[at])
                             if sound[at].any() else nearest_paint(drawn, sound)[at], drawn[at])
    for rows, cols, deep, share in bands:
        on = out[rows, cols] & (deep < DEEP + 1)
        weight = np.clip((DEEP + 1 - deep[on]) / 2, 0, 1)[:, None]
        drawn[rows[on], cols[on]] = np.clip(drawn[rows[on], cols[on]] * (1 + (share[on] - 1) * weight), 0, 255)
    gone = zone & before & ~out
    return np.where(gone[..., None], room, drawn), out


def _deep(spots: np.ndarray, points: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """How far on her side of a way each of the spots (x, y) lies, less than none on the other; and which point of it is nearest."""
    step = np.gradient(points, axis=0)
    nearest = np.concatenate([np.hypot(*(some[:, None] - points[None]).transpose(2, 0, 1)).argmin(1)
                              for some in np.array_split(spots, len(spots) // 4000 + 1)])
    gone = spots - points[nearest]
    turned = step[nearest, 0] * gone[:, 1] - step[nearest, 1] * gone[:, 0]
    return np.hypot(*gone.T) * np.where(np.sign(turned) == side, 1, -1), nearest


def scraps(hers: np.ndarray, zone: np.ndarray, room: np.ndarray) -> np.ndarray:
    """What lies in a `zone` beside the room and not beside her: a bit of the line of the hair that the drawing had there."""
    labels, stats = blobs(hers & zone)
    of_her, of_it = (set(np.unique(labels[grow(mask & ~zone, 1)]).tolist()) for mask in (hers, room & ~hers))
    return among(labels, [i for i in range(1, len(stats)) if stats[i, 4] < SCRAP and i in of_it and i not in of_her])


def _drawn(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, np.uint8)
    cv2.polylines(out, [np.rint(points).astype(np.int32)], False, 1)
    return out


def _box(mask: np.ndarray, margin: int):
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return np.s_[0:1, 0:1]
    return np.s_[max(rows.min() - margin, 0):rows.max() + margin + 1, max(cols.min() - margin, 0):cols.max() + margin + 1]
