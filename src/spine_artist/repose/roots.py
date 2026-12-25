"""Her hair where what she wore in it was taken off: no cut ends.

The artists painted her hair under a flower, a bow or a visor only as far as anybody would see. Without it a lock ends there in a
straight or jagged cut with no outline, or two locks leave a notch between them. `mends` finds those stretches of her outline and
gives each a small sheet that goes on under the lock it mends: its outline led on smoothly from both sides, drawn as the lock is
lined beside the cut, and filled with the paint of the lock. The rig's own pixels are not changed."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .. import pose
from .masks import among, blobs, closed, disc, grow, ink, nearest_paint, opened, soft, wear
from .scene import Scene

NEAR = 5            # px round what was taken off in which an end of her hair was under it
DEEP = 6, 12        # px inside her outline where the paint of a lock is told, past its line
RIM = 4             # and px from the outline within which its drawn line lies
LINED = 3           # px that the line round her new body takes up beside it
DARKER = .13        # so much darker than the paint inside (of 1) is a drawn line...
BRIGHTER = .3       # ...and so much brighter is light painted along an edge: the artist's too
FIRM = 9.           # and by this many levels at least
CUT = 9             # px: a shorter stretch without a line is the tip of a lock
JOINED = 8          # px: stretches with less line between them are one
TANGENT = 16        # px of her outline on either side of a cut that say which way it goes there
BENT = 70.          # degrees from the straight way across that the new outline sets out at, at most
WIDE = .75          # by the size of her face: a wider cut wants new hair, not a mend...
FAR = .2            # ...and so does one that would reach further out than this
LEAST = 30          # px: a smaller mend is none
GAP = .25           # by the size of her face, squared: a larger hole in her hair is no crack between two locks
CRACK = 6           # px: and a smaller one is the fray of their rims
UNSEEN = .9         # so much of a hole lay under what was taken off, or it was in sight and is meant
HAIRED = .95        # and so much of its rim is hair of hers
SEAM = 6            # px round the seam of two locks under which they are backed, and as far inside her outline
SHOWS = 2.5         # px: and one that nowhere reaches further out than this
BESIDE = 60         # px along her outline on either side of a cut in which its line is measured
FINE = 4            # times as fine as the still, a mend is drawn
UNDER = 2           # px it goes on under the lock it mends
ACROSS = 1.         # by the size of her face: hair on both sides of her neck that far apart at most goes on behind it
STRANDS = .06       # by that size: half as wide as a strand that is no hair down her back
SEVERED = .6        # so much of the hair's edge along the gap has no line: the collar cut it, the artist did not end it there
HELD = .55          # so much of the new hair's edge lies on hair or other parts of hers: else it is a bar across the open
CHIN = .2           # and by that size, from this far above her mouth down to her shoulders
NECKLINE = .45      # which lie about this far below it where no joint tells
UNDER_IT = .06      # and by that size, so far under her shoulders' line: new clothes do not begin right at it
NODS = .15          # and by that size, so far it goes on under her head, which does not keep still


@dataclass
class Mend:
    """A small sheet of hair that goes on under a lock."""

    slot: str               # the piece it goes with
    index: int              # and that piece's place in the draw order
    at: tuple[int, int]     # the column and row of the still where its picture begins
    picture: np.ndarray     # RGBA, straight alpha, 0 to 255
    behind: bool = False    # it is of her hair down her back, behind her neck: it lies before nothing of her new body
    over: bool = False      # it lies over its piece, on a place of it that was never finished, and not under it
    shows: np.ndarray | None = None     # where of its picture it is seen in the still: the rest goes on under her head (None: all of it)

    def mask(self, size: tuple[int, int], least: int = 128) -> np.ndarray:
        out = np.zeros(size, bool)
        (x, y), (high, wide) = self.at, self.picture.shape[:2]
        spot = self.picture[..., 3] >= least
        out[y:y + high, x:x + wide] = spot if self.shows is None else spot & self.shows
        return out


def mends(scene: Scene, figure: dict, old: set[str], gone, size: float) -> tuple[list[Mend], list[tuple[int, int, int, int]]]:
    """The mends of her hair where the pieces `gone` were on it, and the boxes of the cuts that are too large for one.

    Args:
        scene: The rig, with what hangs in front of her lifted off.
        old: The slots that go with her old clothes.
        gone: Those of them that may have been worn in her hair.
        size: How large her face is, in px.
    """
    pieces = scene.pieces((), scene.everything)
    hers = [p for p in scene.pieces(old, scene.everything)
            if p.slot in figure['slots'] and 'shadow' not in p.slot.lower() and 'halo' not in pose._words(p.slot)]
    taken = [p for p in pieces if p.slot in gone and 'shadow' not in p.slot.lower()]
    if not hers or not taken or not size:
        return [], []
    top, over = np.full(scene.size, -1, np.int32), np.full(scene.size, -1, np.int32)
    paint = np.zeros(scene.size + (4,), np.float32)
    for piece in hers:
        top[piece.at][piece.alpha > .5] = piece.index
        paint[piece.at] = piece.sample + paint[piece.at] * (1 - piece.sample[..., 3:])
    for piece in taken:
        spot = grow(piece.whole(piece.alpha > .3), NEAR)
        over[spot] = np.maximum(over[spot], piece.index)
    grown = {p.index: p.slot for p in hers if _grown(p.slot)}
    colour = paint[..., :3] / np.maximum(paint[..., 3:], 1e-3) * 255
    return found(colour, top, over, grown, size)


def room_again(drawn: np.ndarray, was: np.ndarray, mended: list[Mend], near: float, hers: np.ndarray | None = None) -> np.ndarray:
    """Where a drawing has the room again that shows no more behind her neck, with the lines it drew round that: nothing of
    hers, though it is no more what the drawing was made on.

    Args:
        was: That picture without the mends.
        near: As near to it (of 255) is the room, that a model may have drawn in her shade.
        hers: Her neck and what she wears, where that is known: neither it nor the line round it is the room.
    """
    lies = np.any([np.zeros(drawn.shape[:2], bool), *(mend.mask(drawn.shape[:2]) for mend in mended if mend.behind)], axis=0)
    if hers is None or not lies.any():
        return grow(opened(lies & (np.abs(drawn - was).max(-1) < near), 2), RIM) & lies
    spot = opened(lies & shaded(drawn, was, near) & ~hers, 2)
    body = opened(hers & ~ink(drawn) & ~grow(spot, 1), 1)
    return grow(spot, RIM) & lies & ~hers & ~grow(body, LINED)


def shaded(seen: np.ndarray, behind: np.ndarray, near: float) -> np.ndarray:
    """Where one picture has what another has there, or that in a shade of up to a half."""
    seen, behind = np.float32(seen), np.float32(behind)
    shade = np.clip((seen * behind).sum(-1) / np.maximum((behind ** 2).sum(-1), 1), .5, 1)
    return np.abs(seen - shade[..., None] * behind).max(-1) < near


def backs(scene: Scene, figure: dict, old: set[str], level: float, hid: np.ndarray, head: dict | None,
          joints: np.ndarray | None = None) -> list[Mend]:
    """The mends of her hair down her back where her old collar hid that it breaks off beside her neck.

    Args:
        level: The place of her trunk in the draw order: only hair behind that goes on.
        hid: Where her old clothes lay in the still.
        joints: Her 17 joints: they tell the line of her shoulders.
    """
    if not head:
        return []
    hers = [p for p in scene.pieces(old, scene.everything)
            if p.slot in figure['slots'] and 'shadow' not in p.slot.lower() and 'halo' not in pose._words(p.slot)]
    back = np.full(scene.size, -1, np.int32)
    covered = np.zeros(scene.size, bool)
    paint = np.zeros(scene.size + (4,), np.float32)
    grown = {}
    for piece in hers:
        covered |= piece.body()
        if piece.index < level and _grown(piece.slot):
            back[piece.at][piece.alpha > .5] = piece.index
            paint[piece.at] = piece.sample + paint[piece.at] * (1 - piece.sample[..., 3:])
            grown[piece.index] = piece.slot
    colour = paint[..., :3] / np.maximum(paint[..., 3:], 1e-3) * 255
    shoulders = joints[[5, 6], :2].mean(0) if joints is not None else None
    return joined(colour, back, covered, hid, head, grown, shoulders)


def joined(colour: np.ndarray, back: np.ndarray, covered: np.ndarray, hid: np.ndarray, head: dict, grown: dict[int, str],
           shoulders: np.ndarray | None = None) -> list[Mend]:
    """The sheet by which her hair on the two sides of her neck goes on behind it.

    Args:
        colour: Her hair behind her trunk, RGB from 0 to 255.
        back: The place in the draw order of the uppermost piece of that at each pixel; -1 where there is none.
        covered: Where any piece of hers that stays is.
        head: Where her head is (`outfit.head`).
        shoulders: The point between her shoulders.
    """
    size, mouth, up = head['size'], np.array(head['mouth'], float), np.array(head['up'], float)
    hair = back >= 0
    if not hair.any():
        return []
    # (turned so that her neck stands upright, from between her shoulders to her mouth: across is then along a row)
    if shoulders is not None and np.linalg.norm(mouth - shoulders):
        up = (mouth - shoulders) / np.linalg.norm(mouth - shoulders)
    turn = cv2.getRotationMatrix2D((float(mouth[0]), float(mouth[1])), float(np.degrees(np.arctan2(up[0], -up[1]))), 1.)
    high, wide = back.shape
    # (of its broad locks only: between two thin strands there was never any hair)
    broad = opened(hair, max(int(STRANDS * size), 1))
    turned = cv2.warpAffine(broad.astype(np.uint8), turn, (wide, high), flags=cv2.INTER_NEAREST) > 0
    line = (turn[:, :2] @ shoulders + turn[:, 2])[1] if shoulders is not None else mouth[1] + NECKLINE * size
    line += UNDER_IT * size
    across, x = np.zeros(back.shape, np.uint8), int(round(mouth[0]))
    for row in range(max(int(mouth[1] - CHIN * size), 0), min(int(line), high)):
        left, right = np.flatnonzero(turned[row, :x]), np.flatnonzero(turned[row, x:])
        if len(left) and len(right) and x + right[0] - left[-1] <= ACROSS * size:
            across[row, left[-1]:x + right[0] + 1] = 1
    across = cv2.warpAffine(across, turn, (wide, high), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    gap = opened(across & hid & ~covered, 1)
    if gap.sum() < LEAST:
        return []
    gap |= closed(gap | hair, 3) & grow(gap, 3) & ~covered       # (no dots are left along a slanting cut)
    if _severed(colour.mean(-1).astype(np.float32), hair, grow(gap, 3) & ~covered) < SEVERED:
        return []
    ring = grow(gap & ~hair, 2) & ~(gap & ~hair)
    if (ring & (hair | covered)).sum() < HELD * ring.sum():
        return []
    rim = back[grow(gap, 3) & hair]
    firm = wear(hair, RIM + 2)
    if not len(rim) or not firm.any():
        return []
    index = int(np.bincount(rim).argmax())
    spot = gap | grow(gap, UNDER) & hair
    labels, _ = blobs(gap | across & covered & ~hair)
    nods = among(labels, sorted(set(np.unique(labels[gap]).tolist()) - {0})) & grow(gap, round(NODS * size)) & ~spot
    rows, cols = np.nonzero(spot | nods)
    pad = 12
    at = np.s_[max(rows.min() - pad, 0):rows.max() + pad, max(cols.min() - pad, 0):cols.max() + pad]
    fill = soft(nearest_paint(colour.astype(np.float32), firm)[at], 4.)
    picture = np.uint8(np.clip(np.rint(np.dstack([fill, (spot | nods)[at] * 255.])), 0, 255))
    return [Mend(grown[index], index, (int(at[1].start), int(at[0].start)), picture, True, shows=spot[at])]


def _severed(lum: np.ndarray, hair: np.ndarray, beside: np.ndarray) -> float:
    """Of the edge of her hair that borders `beside`, the share without a line of its own."""
    contours, _ = cv2.findContours(hair.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    flags = []
    for contour in contours:
        points = contour[:, 0].astype(float)
        if len(points) >= TANGENT:
            outward = _outward(points, hair)
            flags += (~_lines(points, outward, lum, hair)[0])[_at(beside, points + 3 * outward)].tolist()
    return float(np.mean(flags)) if flags else 0.


def _grown(slot: str) -> bool:
    words = pose._words(slot)
    return any(pose.GROWN.fullmatch(word) for word in words) and 'tail' not in words or pose._label(slot) == 'hair'


def found(colour: np.ndarray, top: np.ndarray, over: np.ndarray, grown: dict[int, str],
          size: float) -> tuple[list[Mend], list[tuple[int, int, int, int]]]:
    """The mends of a figure, and the boxes of the cuts too large for one.

    Args:
        colour: Her paint that stays, RGB from 0 to 255.
        top: The place in the draw order of the uppermost piece of hers at each pixel; -1 where there is none.
        over: Of what was taken off there, the highest place; -1 where nothing was.
        grown: The slots of her hair and head, by their places.
        size: How large her face is, in px.
    """
    body = top >= 0
    lum = colour.mean(-1).astype(np.float32)
    out, large = _gaps(colour, top, over, grown, size) + _seams(colour, top, over, grown), []
    holes = np.any([np.zeros(body.shape, bool), *(mend.mask(body.shape) for mend in out)], axis=0)
    contours, _ = cv2.findContours((body | holes).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        points = contour[:, 0].astype(float)
        if len(points) < 3 * TANGENT:
            continue
        x, y = contour[:, 0].T
        hidden = over[y, x] > top[y, x]
        if not hidden.any():
            continue
        outward = _outward(points, body)
        lined, line, width = _lines(points, outward, lum, body)
        ours = np.isin(top[y, x], list(grown))
        for first, count in _stretches(hidden & ~lined & ours):
            run = np.arange(first - 1, first + count + 1) % len(points)
            owned = np.bincount(top[y[run], x[run]])
            index = int(owned.argmax())
            made = _curve(points, outward, run, top > index) if index in grown else None
            # (under the lowest lock that was cut there, or a rim of it would stay along the sheet)
            lowest = min((int(i) for i in np.flatnonzero(owned >= CUT) if int(i) in grown), default=index)
            if made is None:
                continue
            beside = np.arange(first - BESIDE, first + count + BESIDE) % len(points)
            beside = beside[lined[beside] & (width[beside] > 0)]
            if not len(beside):
                continue        # (nothing beside it is lined: it is no lock that was cut)
            chord = np.linalg.norm(points[run[-1]] - points[run[0]])
            mend, reach = _sheet(colour, top, lowest, grown[lowest], made, points[run],
                                 np.median(colour[line[beside, 1], line[beside, 0]], axis=0), float(np.median(width[beside])))
            if chord > WIDE * size or reach > FAR * size:
                left, up = points[run].min(0).astype(int)
                right, down = points[run].max(0).astype(int)
                large.append((int(left), int(up), int(right), int(down)))
            elif mend is not None and reach > SHOWS:
                out.append(mend)
    return out, large


def _gaps(colour, top, over, grown, size) -> list[Mend]:
    """Sheets for the holes in her hair that only what she wore in it ever covered: hair lies on all sides of them. They are
    filled with its paint, and no line is drawn round them."""
    body = top >= 0
    labels, stats = blobs(~body, 4)
    out = []
    for n in range(1, len(stats)):
        x, y, wide, high, area = stats[n]
        if not (CRACK <= area <= (GAP * size) ** 2) or not x or not y or x + wide >= top.shape[1] or y + high >= top.shape[0]:
            continue
        left, up = max(x - DEEP[1] - 2, 0), max(y - DEEP[1] - 2, 0)
        at = np.s_[up:y + high + DEEP[1] + 2, left:x + wide + DEEP[1] + 2]
        hole = labels[at] == n
        ring = grow(hole, 1) & ~hole
        indices = top[at][ring]
        haired = np.isin(indices, list(grown))
        if haired.mean() < HAIRED:
            continue
        index = int(indices[haired].min())
        if (over[at][hole] > index).mean() < UNSEEN:
            continue
        firm = wear(body[at], RIM + 2)
        if not firm.any():
            continue
        fill = soft(nearest_paint(colour[at].astype(np.float32), firm), 2.)
        share = (hole | grow(hole, UNDER) & body[at]).astype(np.float32)      # (and a little under the locks round it)
        picture = np.uint8(np.clip(np.rint(np.dstack([fill, share * 255])), 0, 255))
        out.append(Mend(grown[index], index, (int(left), int(up)), picture))
    return out


def _seams(colour, top, over, grown) -> list[Mend]:
    """Sheets under the locks that lay side by side under what she wore: they swing each its own way, and nobody was to see
    them part there."""
    body = top >= 0
    hair = np.where(np.isin(top, list(grown)), top, -1).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    least = cv2.erode(np.where(hair < 0, 1e6, hair).astype(np.float32), kernel)
    seam = (hair >= 0) & ((cv2.dilate(hair, kernel) != hair) | (least < hair))
    backed = grow(seam & (over > top), SEAM) & wear(body, SEAM) & (over > top) & (hair >= 0)
    labels, stats = blobs(backed)
    out = []
    for n in range(1, len(stats)):
        x, y, wide, high, area = stats[n]
        if area < LEAST:
            continue
        at = np.s_[y:y + high, x:x + wide]
        spot = labels[at] == n
        index = int(top[at][spot].min())
        if len(np.unique(top[at][spot])) < 2:
            continue
        picture = np.uint8(np.clip(np.rint(np.dstack([colour[at], spot * 255.])), 0, 255))
        out.append(Mend(grown[index], index, (int(x), int(y)), picture))
    return out


def _outward(points: np.ndarray, body: np.ndarray) -> np.ndarray:
    """At each point of an outline the way out of the figure."""
    along = np.roll(points, -5, 0) - np.roll(points, 5, 0)
    normal = np.stack([along[:, 1], -along[:, 0]], 1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-6)[:, None]
    inside = [_at(body, points + sign * 3 * normal).sum() for sign in (1, -1)]
    return normal if inside[0] < inside[1] else -normal


def _at(values: np.ndarray, points: np.ndarray) -> np.ndarray:
    x = np.clip(np.rint(points[..., 0]).astype(int), 0, values.shape[1] - 1)
    y = np.clip(np.rint(points[..., 1]).astype(int), 0, values.shape[0] - 1)
    return values[y, x]


def _lines(points, outward, lum, body) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each point of her outline whether it has a line of its own, the pixel of it that is most that line, and its width."""
    depths = np.arange(DEEP[1] + 1)
    probes = points[:, None] - outward[:, None] * depths[None, :, None]
    there = _at(body, probes)
    value = _at(lum, probes)
    inner = np.ma.median(np.ma.array(value[:, DEEP[0]:], mask=~there[:, DEEP[0]:]), axis=1).filled(np.nan)
    inner = np.where(np.isnan(inner), value[:, RIM], inner)
    rim = np.where(there[:, :RIM + 1], value[:, :RIM + 1], np.nan)
    rim = np.where(np.isnan(rim), inner[:, None], rim)
    darkest = rim.min(1)
    dark = (inner - darkest > np.maximum(FIRM, DARKER * inner))
    lit = (np.median(rim[:, :3], axis=1) - inner > np.maximum(2 * FIRM, BRIGHTER * inner))
    wide = (rim < ((inner + darkest) / 2)[:, None]).sum(1) * dark
    at = np.clip(np.rint(probes[np.arange(len(points)), rim.argmin(1)]).astype(int), 0, np.array(lum.shape[::-1]) - 1)
    return dark | lit, at, wide


def _stretches(flags: np.ndarray) -> list[tuple[int, int]]:
    """The stretches of a closed outline that are flagged, each by its first point and how many it has."""
    n = len(flags)
    if flags.all() or not flags.any():
        return []
    start = int(np.flatnonzero(~flags)[0])
    turned = np.roll(flags, -start)
    ends = np.flatnonzero(np.diff(np.r_[0, turned.astype(np.int8), 0]))
    runs: list[list[int]] = []
    for a, b in zip(ends[::2], ends[1::2]):
        if runs and a - runs[-1][1] < JOINED:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    return [((int(a) + start) % n, int(b - a)) for a, b in runs if b - a >= CUT]


def _curve(points: np.ndarray, outward: np.ndarray, run: np.ndarray, under: np.ndarray) -> np.ndarray | None:
    """The outline led on from one end of a cut to the other: it sets out the way it came and arrives the way it goes on, and bends
    outward only. Where an end runs under something of hers that lies over the lock (`under`), her outline tells no way there, and
    the curve is as round at that end as at the other."""
    a, b = points[run[0]], points[run[-1]]
    chord = b - a
    long = np.linalg.norm(chord)
    if long < 3:
        return None
    chord /= long
    out = np.array([chord[1], -chord[0]])
    if out @ outward[run].sum(0) < 0:
        out = -out
    angles = []
    for end, sign in ((run[0] - TANGENT, 1), (run[-1] + TANGENT, -1)):
        further = points[end % len(points)]
        way = a - further if sign > 0 else further - b
        angle = np.clip(sign * np.arctan2(way @ out, way @ chord), 0, np.radians(BENT))
        angles.append(None if _at(under, further) else angle)
    told = [angle for angle in angles if angle is not None]
    ways = [chord * np.cos(angle) + sign * out * np.sin(angle)
            for angle, sign in zip((told[0] if told and angle is None else angle or 0. for angle in angles), (1, -1))]
    one, two = a + ways[0] * long * .4, b - ways[1] * long * .4
    t = np.linspace(0, 1, max(8, int(long)))[:, None]
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * one + 3 * (1 - t) * t ** 2 * two + t ** 3 * b


def _sheet(colour, top, index, slot, curve, cut, line, width) -> tuple[Mend | None, float]:
    """The sheet between a cut and the outline led round it, and how far out of her it reaches."""
    every = np.concatenate([curve, cut])
    x0, y0 = np.maximum(every.min(0).astype(int) - 12, 0)
    x1, y1 = np.minimum(every.max(0).astype(int) + 13, np.array(top.shape[::-1]))
    at = np.s_[y0:y1, x0:x1]
    body = top[at] >= 0
    size = ((x1 - x0) * FINE, (y1 - y0) * FINE)
    fine = lambda mask: cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > .5
    loop = np.concatenate([curve, cut[::-1]]) - (x0, y0)
    poly = np.zeros(size[::-1], np.uint8)
    cv2.fillPoly(poly, [np.rint((loop + .5) * FINE - .5).astype(np.int32)], 1)
    big = fine(body)
    new = (poly > 0) & ~big
    new = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_OPEN, np.ones((FINE, FINE), np.uint8)) > 0
    if new.sum() < LEAST * FINE ** 2:
        return None, 0.
    labels, stats = blobs(new)
    new = np.isin(labels, [i for i in range(1, len(stats)) if stats[i, 4] >= LEAST * FINE ** 2])
    if not new.any():
        return None, 0.
    reach = float(cv2.distanceTransform((~big).astype(np.uint8), cv2.DIST_L2, 5)[new].max()) / FINE
    firm = wear(body, int(round(width)) + 3)
    if not firm.any():
        return None, reach
    fill = soft(nearest_paint(colour[at].astype(np.float32), firm), 2.)
    fill = cv2.resize(fill, size, interpolation=cv2.INTER_LINEAR)
    # (a crack between the sheet and the lock is no outline)
    whole = cv2.morphologyEx((big | new).astype(np.uint8), cv2.MORPH_CLOSE, disc(2 * FINE))
    inner = cv2.distanceTransform(np.pad(whole, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    edge = new & (inner <= np.clip(width, 1., RIM) * FINE)
    fill[edge] = line
    # (under the lock it goes on a little, so that no seam shows along the cut)
    under = grow(new, UNDER * FINE) & big & ~new
    alpha = (new | under).astype(np.float32)
    small = lambda a: cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    share = small(alpha)
    paint = small(fill * alpha[..., None]) / np.maximum(share, 1e-3)[..., None]
    picture = np.uint8(np.clip(np.rint(np.dstack([paint, share * 255])), 0, 255))
    return Mend(slot, index, (int(x0), int(y0)), picture), reach


def laid(picture: np.ndarray, mended: list[Mend], scene: Scene, old: set[str]) -> np.ndarray:
    """A picture of the scene with the mends in it, each under the piece it goes with and all that lies over that."""
    if not mended:
        return picture
    out = picture.copy()
    pieces = scene.pieces(old, scene.everything)
    for mend in sorted(mended, key=lambda mend: (mend.index, mend.over)):
        (x, y), (high, wide) = mend.at, mend.picture.shape[:2]
        at = np.s_[y:y + high, x:x + wide]
        clear = np.ones(picture.shape[:2], np.float32)
        behind = np.zeros(picture.shape[:2] + (3,), np.float32)
        for piece in pieces:
            if piece.index > mend.index or piece.index == mend.index and not mend.over:
                clear[piece.at] *= 1 - piece.alpha
            else:
                behind[piece.at] = behind[piece.at] * (1 - piece.alpha[..., None]) + piece.sample[..., :3] * 255
        # (what lies over it stays as it is: the sheet takes the place of what is behind it)
        share = (mend.picture[..., 3] / 255 * clear[at])[..., None]
        out[at] = np.clip(out[at] + share * (mend.picture[..., :3] - behind[at]), 0, 255)
    return out
