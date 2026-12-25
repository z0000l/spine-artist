"""Her body in the place of the old clothes, as a plain flat form: what a small drawing of the new ones is made on.

A model keeps to the outline it is shown and invents where it is shown none. On a picture of the old clothes it drew her
thinner than she is, let the arm in front end at the other one's hand, and left rims of the old cloth along her hair and her
gloves. So the old clothes are gone before it draws, and her trunk and each of her limbs is a shape of its own there: where
the rig has it, as wide as she is, in front of what it lies in front of. A plain shape says how she stands and how wide she
is, and nothing else of her."""
from __future__ import annotations

import heapq
import re
from dataclasses import dataclass

import cv2
import numpy as np

from .. import pose
from . import outfit
from .binding import Moments
from .build import BROAD, ENDS, SURE, Waist, largest
from .masks import among, blobs, closed, deep, grow, opened, wear
from .outfit import TIED, grown
from .scene import Scene, owners

SLIM = .23              # her wrist against her waist, for a face that is out of sight (.20 to .26)
WRIST = .34             # her wrist, against the root of the area of her face (7 scenes: .30 to .36)
# how wide a limb is on its way down, against her wrist (the median of 88 bare limbs in 42 portraits)
UPPER = {'arm': (1.65, 1.62, 1.60, 1.49, 1.44), 'leg': (3.8, 3.7, 3.35, 2.7, 2.55)}
LOWER = {'arm': (1.66, 1.69, 1.44, 1.13, 1.0), 'leg': (2.55, 2.68, 2.4, 1.77, 1.5)}
NECK = 1.6              # and her neck
# her trunk against her waist, by the way from her head to that: the neck, her shoulders, her chest, the waist, her hips. A plain,
# nearly straight shape: a model draws loose clothes along its outline, and every curve of it would show in them
TRUNK = (.20, .40, .70, 1.0, 1.32, 2.0), (0., 1.45, 1.14, 1.0, 1.18, 1.22)
SHOULDER, HIP = .46, 1.25       # and where on it her arms and her legs begin
# her trunk by the joints of the still, against her wrist: how wide her neck is and how far her shoulder and her hip go on beyond
# their joints; and no two shoulders lie farther apart than this, whatever a wide coat makes of them
THROAT, DELTOID, THIGH = 2.1, .80, 1.2
CHESTED = .78                       # half her chest against half her shoulders with the round of them,
SLENDER, FULL = .65, 1.25           # her waist against those at the least, her hips against her waist at the most
CHEST, BELLY = .34, .66             # where on the way from her shoulders to her hips those two are
WIDER = 1.35                        # she is as wide as the old bodice there, up to this share of what her shoulders say
PROFILE = .3            # half her trunk from her middle to a side at the least, against her shoulders' width by her measures
AGREE = .75, 1.25       # her shoulders' width and her trunk's length by joints against her measures, in joints that hold
ROUND = .9              # wrists: no end or spur of her trunk is sharper than a circle of this radius
NOTCH = 1.              # wrists: and no notch in its outline is narrower than twice this
LEAST_LONG = .6         # of her length by her head: her trunk is made so long at the least, whatever her old clothes cover
HOLE = 2.               # wrists: a hole in her trunk no wider than this is filled, though something lies before her there
SCANT = 20.             # a trunk of fewer squares of her wrist than this is not told right
DOWN_TO = 3., 8.        # wrists from there to her hips, by what her clothes cover: with less they lie all round her, and a dress goes on down
ASLANT = 2., 1.2        # wrists from the middle of her chest to a shoulder and of her lap to a hip, when no joint says how she is turned
AS_LONG, SHORT = .95, .9            # of her length by her head: how long her trunk is made, when it is shorter than this share of that
SOCKS = re.compile('socks?|stockings?|tights')
# (worn open over the rest)
OPEN = re.compile(r'outer\w*|coat|overcoat|jacket|cape|cloak|cardigan|blazer|hoodie|haori|kimono|robe|poncho|shawl')
LONG_AS, NEAR = (4.5, 12.), 4.5                 # joints are not hers when they have her trunk not so long, or away from her head
SPAN = 4.7          # widths of her wrist between her shoulders, at least
# how sure her hips need be at the least where they lie on her and her shoulders are sure: both of them, or one that the other
# is told by
FAINT, ONE = .2, .3
FACE_GAP, FACE_LEAST = 8, 1 / 8     # px a lock may part her face by; a smaller blob, against the largest face, is none
SCRAP = 4           # so many times as large as the one at her head is a face of which that is only a scrap
TIGHT = 1.3             # an old sleeve no wider than this share of the limb is as wide as that
LIKELY = .85            # a line that does so nearly as well as the best is as good
LONG = {'arm': 11, 'leg': 18}       # her arm from the shoulder to the wrist, her leg from the hip to the ankle (6 scenes: up to 11.0, 15.4)
RUNS = .4               # a line is a limb's when the old sleeve lies along it by this share
FAR = .85               # and the far end of a garment is what lies as far as this share of the farthest
SHOULDERS = 2           # a joint this near to where her trunk has a limb begin, against her wrist, is that limb's first
GREYS = {'front': 188, 'trunk': 158, 'back': 128}       # flat, and none of them a colour of hers or of a cloth's
APART = 14              # and so much lighter in front, or darker behind, is the next limb there
INK, LINE = 52, 3       # the grey and the width in px of the line round each
GAPS = .6               # between two frills of the old clothes she goes on: gaps as wide as twice this share of her wrist
# against her wrist: a gap in the old clothes no wider than twice this tells nothing of where she ends, and so narrow a dent
# and a spur of her outline are evened
GAP, DENT, SPUR = .11, .3, .5
CELL = 8                # px: how finely the way through a sleeve is looked for


@dataclass
class Form:
    """Her body, flat, in the scene without the old clothes."""

    picture: np.ndarray
    shapes: dict[str, np.ndarray]       # where it has her trunk and each limb, whatever lies over them
    body: np.ndarray                    # where that shows her
    level: dict[str, float]             # the place of each in the draw order
    thick: float                        # how wide her wrist is, in px; 0 when nothing tells, and then it has nothing of her
    bare: np.ndarray | None = None      # where it shows her arms and legs as they are, for they have nothing on


def _radii(kind: str, thick: float) -> np.ndarray:
    """Half the width of a limb from its upper end to its lower one."""
    return np.array(UPPER[kind] + LOWER[kind][1:]) * thick / 2


def _along(line: np.ndarray, radii: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """What lies within `radii` of a line, which change evenly from its one end to the other."""
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    at = np.arange(0, way[-1] + 1, 2)
    places = np.linspace(0, way[-1], len(radii))
    out = np.zeros(size, np.uint8)
    for x, y, r in zip(np.interp(at, way, line[:, 0]), np.interp(at, way, line[:, 1]), np.interp(at, places, radii)):
        cv2.circle(out, (round(x * 16), round(y * 16)), round(r * 16), 1, -1, cv2.LINE_8, 4)
    return out > 0


def _drawn(line: np.ndarray, radii: np.ndarray, hand: np.ndarray) -> np.ndarray:
    """A limb along a line from its upper end to its lower one, round at both, as thick on its way as `radii` say. It ends in
    the hand, not beside it."""
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    # the elbow is the joint nearest to the middle
    bend = way[1:-1][np.argmin(np.abs(way[1:-1] - way[-1] / 2))] if 2 < len(line) < 8 else way[-1] / 2
    places = np.concatenate([np.linspace(0, bend, 5), np.linspace(bend, way[-1], 5)[1:]])
    at = np.arange(0, way[-1], 2)
    x, y = (np.clip(np.rint(np.interp(at, way, line[:, k])).astype(int), 0, hand.shape[1 - k] - 1) for k in (0, 1))
    inside = np.flatnonzero((deep(hand)[y, x] > .8 * radii[-1]) & (at > bend))
    end = at[inside[0]] if len(inside) else way[-1]
    line = np.vstack([line[way < end], [[np.interp(end, way, line[:, k]) for k in (0, 1)]]])
    return _along(line, np.interp(np.linspace(0, end, 24), places, radii), hand.shape)


def _ridge(whole: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A sleeve without its frills, how deep each place of it lies, and the line through its middle."""
    body = opened(closed(whole, 4), max(2, round(radius / 3)))
    depth = deep(body)
    return body, depth, body & (depth >= cv2.dilate(np.float32(depth), np.ones((5, 5), np.uint8)) - .75) & (depth > radius / 3)


def _slim(whole: np.ndarray, radius: float) -> np.ndarray:
    """A loose sleeve or trouser leg no wider than its limb: what lies within `radius` of the line through its middle."""
    body, depth, ridge = _ridge(whole, radius)
    out = np.zeros(whole.shape, bool)
    for r in np.linspace(radius / 3, radius, 8):
        out |= grow(ridge & (depth >= r), round(r))
    return closed(out, 4) & body


def _even(mask: np.ndarray, by: float) -> np.ndarray:
    """A shape without the frills and corners along its edge."""
    return cv2.GaussianBlur(np.float32(mask), (0, 0), by) > .5


def _whole(mask: np.ndarray) -> np.ndarray:
    """A shape without holes: what it goes all round is its own."""
    labels, stats = blobs(~mask, 4)
    rows, cols = mask.shape
    return mask | among(labels, [n for n, (x, y, w, h, _) in enumerate(stats.tolist()) if n and x and y and x + w < cols and y + h < rows])


def _through(sleeve: np.ndarray, trunk: np.ndarray, start: np.ndarray, goal: np.ndarray, radius: float) -> np.ndarray | None:
    """The way from a point to the far end of `goal` that keeps to the middle of a sleeve, and to her trunk only where there is
    none; none where there is no way."""
    rows, cols = sleeve.shape[0] // CELL, sleeve.shape[1] // CELL
    cells = lambda picture: cv2.resize(np.float32(picture), (cols, rows), interpolation=cv2.INTER_AREA)
    depth, room = cells(deep(sleeve)), cells(sleeve | trunk) > 0
    inside = np.argwhere(room)
    if not len(inside):
        return None
    first = tuple(int(v) for v in inside[np.argmin(np.hypot(*(inside - start[::-1] / CELL).T))])
    price = 1 + 6 * (1 - np.clip(depth / radius, 0, 1)) ** 2
    cost, before, heap = {first: 0.}, {}, [(0., first)]
    while heap:
        so_far, here = heapq.heappop(heap)
        if so_far > cost[here]:
            continue
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            there = (here[0] + dy, here[1] + dx)
            if not (0 <= there[0] < rows and 0 <= there[1] < cols) or not room[there]:
                continue
            total = so_far + float(price[there]) * (dy * dy + dx * dx) ** .5
            if total < cost.get(there, np.inf):
                cost[there], before[there] = total, here
                heapq.heappush(heap, (total, there))
    goals = np.argwhere(cells(goal) > 0).tolist()
    ends = {place: cost[place] for place in map(tuple, goals) if place in cost}
    if not ends:
        return None
    # the middle of what lies farthest, not one corner of it
    far = np.array([place for place, so_far in ends.items() if so_far >= FAR * max(ends.values())], float)
    last = min(ends, key=lambda place: float(np.hypot(*(far.mean(0) - place))))
    if last == first:
        return None
    path = [last]
    while path[-1] != first:
        path.append(before[path[-1]])
    line = (np.array(path[::-1], np.float32)[:, ::-1] + .5) * CELL
    by = max(1., radius / CELL)
    pad = min(round(3 * by), len(line) - 1)
    line = np.pad(line, ((pad, pad), (0, 0)), 'reflect', reflect_type='odd')
    return cv2.GaussianBlur(line, (1, 0), 1, sigmaY=by, borderType=cv2.BORDER_REPLICATE)[pad:len(line) - pad]


def _between(line: np.ndarray, half: np.ndarray, behind: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """What lies within `half` of a line at each of its points, but to neither side beyond the first of what is `behind`; and
    how far that is to its left (-1) and its right (1)."""
    way = np.gradient(line, axis=0)
    aside = np.stack([-way[:, 1], way[:, 0]], 1) / np.maximum(np.hypot(*way.T), 1e-6)[:, None]
    steps, reach = np.arange(0, int(half.max()) + 1), {}
    for side in (-1, 1):
        x, y = (np.rint(line[:, k, None] + side * aside[:, k, None] * steps).astype(int) for k in (0, 1))
        inside = (x >= 0) & (y >= 0) & (x < behind.shape[1]) & (y < behind.shape[0])
        hits = np.zeros(x.shape, bool)
        hits[inside] = behind[y[inside], x[inside]]
        reach[side] = np.minimum(np.where(hits.any(1), np.maximum(hits.argmax(1) - 1, 0), np.inf), half)
    ends = [line + side * aside * reach[side][:, None] for side in (-1, 1)]
    out = np.zeros(behind.shape, np.uint8)
    for n in range(len(line) - 1):
        corners = np.float32([end[k] for end in ends for k in (n, n + 1)])
        cv2.fillConvexPoly(out, cv2.convexHull(np.rint(corners).astype(np.int32)), 1)
    return out > 0, reach


def _trunk(hers: Waist, body: np.ndarray, thick: float, behind: np.ndarray, skirt: np.ndarray) -> tuple[np.ndarray, dict]:
    """Her trunk with her neck, and where her limbs begin on each side of it: as wide as she is built, but never so wide that
    she would hide what the still shows `behind` her."""
    line = hers.axis
    along, _ = line.of(behind.shape)
    # (whatever gaps two frills leave, and not the train of a coat)
    low, high = line.sides(largest(closed(body, round(GAPS * thick)) & (along >= 0) & (along < TRUNK[0][-1] * hers.at)))
    known, rows = np.flatnonzero(np.isfinite(low)), np.arange(len(low))
    if not len(known):
        return behind & False, {}
    middle = np.interp(rows, known, ((low + high) / 2)[known])
    middle = cv2.GaussianBlur(np.float32(middle)[None], (0, 0), .06 * line.length)[0]
    half = lambda at: np.interp(at, TRUNK[0], (NECK * thick / hers.wide, *TRUNK[1][1:])) * hers.wide / 2
    rows, aside = rows[:round(HIP * hers.at) + 1], np.array([-line.way[1], line.way[0]])
    spine = line.head + line.way * rows[:, None] + aside * middle[rows, None]
    whole, reach = _between(spine, half(rows / hers.at), behind)
    starts = {}
    for kind, share in (('arm', SHOULDER), ('leg', HIP)):
        at = min(round(share * hers.at), len(rows) - 1)
        for side in (-1, 1):
            starts[kind, side] = spine[at] + aside * side * max(reach[side][at] - UPPER[kind][0] * thick / 2, 0)
    lap = skirt & (along > HIP * hers.at)
    return _with_lap(whole, spine[-1], spine[-1] - spine[-9], float(half(HIP)), lap, behind, thick), starts


def _with_lap(whole: np.ndarray, hip: np.ndarray, down: np.ndarray, wide: float, skirt: np.ndarray, behind: np.ndarray,
              thick: float) -> np.ndarray:
    """Her trunk with what is below her hips, half as wide as `wide` there: it runs as the skirt lies, down, or along the seat."""
    if skirt.any() and np.hypot(*(np.argwhere(skirt).mean(0)[::-1] - hip)) > thick:
        ends = _on(np.stack([hip, np.argwhere(skirt).mean(0)[::-1]]), skirt)
        at = np.linspace(0, 1, max(round(np.hypot(*(ends[-1] - hip))), 2))
        way = np.stack([np.interp(at, (0, 1), (hip[k], ends[-1][k])) for k in (0, 1)], 1)
        whole = whole | _between(way, np.interp(at, (0, .33, .67, 1), (1, 1, .95, .85)) * wide, behind)[0]
        # (and round the bend between the two)
        beyond = lambda run: (cols - hip[0]) * run[0] + (rows - hip[1]) * run[1] >= 0
        rows, cols = np.mgrid[:behind.shape[0], :behind.shape[1]]
        whole |= beyond(down) & ~beyond(way[1] - way[0]) & (np.hypot(cols - hip[0], rows - hip[1]) < wide) & ~behind
    # an even outline within that: no body has a dent or a spur narrower than its wrist
    return largest(opened(closed(whole, round(DENT * thick)), round(SPUR * thick)))


def her_face(face: np.ndarray, head: np.ndarray) -> np.ndarray:
    """Her face alone of what a segmenter calls faces: a cat beside her has one as well. Hers is the one at her `head`, with what
    else of one lies no farther from that than it is wide: a hand or a mask may part it. Where that is only a scrap, as her ear is when
    she turns her side to the camera, a far larger one near it is hers."""
    labels, stats = blobs(closed(face, FACE_GAP))
    if len(stats) <= 2:
        return face
    away = {n: _from(labels == n, head) for n in range(1, len(stats)) if stats[n, 4] >= FACE_LEAST * stats[1:, 4].max()}
    hers = min(away, key=away.get)
    wide = stats[:, 4] ** .5
    larger = [n for n in away if stats[n, 4] > SCRAP * stats[hers, 4] and away[n] < 2 * wide[n]]
    reach = max([2 * wide[n] for n in larger], default=wide[hers])
    return face & among(labels, [hers] + [n for n in away if away[n] < reach])


def _from(mask: np.ndarray, point: np.ndarray) -> float:
    """How far a mask begins from a point."""
    return float(np.hypot(*(np.argwhere(mask)[:, ::-1] - point).T).min())


def _at(mask: np.ndarray, point: np.ndarray) -> bool:
    """Whether a point of the picture lies on a mask."""
    x, y = np.rint(point).astype(int)
    return 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and bool(mask[y, x])


def _jaw(face: np.ndarray, bone: np.ndarray, worn: np.ndarray) -> np.ndarray:
    """The point her neck comes out under: where the way from the middle of her face to her old clothes leaves her face. (A rig's
    head bone may sit at her chin, at her nose or between her eyes, and everything measured from it is that much off.)

    Args:
        face: Where the skin of her face is painted.
        bone: Where the rig's head bone is, taken when her face or her clothes tell nothing.
        worn: Where the old clothes of her trunk are.
    """
    if not face.any() or not (worn & ~face).any():
        return bone
    middle = np.argwhere(face)[:, ::-1].mean(0)
    unit = lambda way: way / max(float(np.hypot(*way)), 1e-6)
    way = unit(np.argwhere(worn & ~face)[:, ::-1].mean(0) - middle)
    # (her head bone tells which way her chin points, when it is well below the middle of her face)
    if np.hypot(*(bone - middle)) > .15 * face.sum() ** .5 and way @ unit(bone - middle) > 0:
        way = unit(way + unit(bone - middle))
    at = np.rint(middle + way * np.arange(0, int(2 * face.sum() ** .5))[:, None]).astype(int)
    at = at[(at >= 0).all(1) & (at < face.shape[::-1]).all(1)]
    on = np.flatnonzero(face[at[:, 1], at[:, 0]])
    return at[on[-1]].astype(float) if len(on) else bone


def _chin(scene: Scene, moments: Moments, figure: dict, clothes, held=()) -> np.ndarray:
    """Where her head sits on her neck, in px of the scene (`_jaw`)."""
    bone = moments.pixels(np.array([moments.still['bones'][figure['head']][4:6]], float), scene.everything)[0]
    pieces = scene.pieces((), scene.everything)
    painted = lambda of: np.any([np.zeros(scene.size, bool), *[piece.body() for piece in of]], axis=0)
    worn = [piece for piece in pieces if piece.slot in clothes.groups.get('trunk', ()) and _of_trunk(piece.slot, held)]
    return _jaw(_her_face_skin(scene, figure), bone, painted(worn))


def _her_face_skin(scene: Scene, figure: dict) -> np.ndarray:
    """Where the still paints the skin of her face."""
    head = figure.get('head_slots', ())
    pieces = scene.pieces((), scene.everything)
    skin = [piece.body() for piece in pieces if piece.slot in head and _face(piece.slot) or piece.slot in figure.get('her_face', ())]
    return np.any([np.zeros(scene.size, bool), *skin], axis=0)


def _under_her_face(shape: np.ndarray, face: np.ndarray, chin: np.ndarray, thick: float) -> np.ndarray:
    """Her trunk with nothing of it standing up beside her face: farther up than a wrist from the tip of her chin, it lies under
    her face only."""
    if not face.any() or not shape.any():
        return shape
    down = _down(shape, chin)
    rows, cols = np.mgrid[:shape.shape[0], :shape.shape[1]]
    along = cols * down[0] + rows * down[1]
    return largest(shape & (face | (along >= np.quantile(along[face], .995) - thick)))


def _face(slot: str) -> bool:
    """Whether the rig names a piece of the skin of her face: no hair of her head, however it is called."""
    words = pose._words(slot)
    return (outfit._of_her_face(slot) or 'head' in words) and not (outfit.hairy(slot) or {'back', 'shadow'} & set(words))


def no_small_holes(shape: np.ndarray, thick: float) -> np.ndarray:
    """A shape without the holes that a small thing lying on her leaves: it lies over her again in the rig."""
    labels, stats = blobs(_whole(shape) & ~shape, 4)
    return shape | among(labels, [n for n in range(1, len(stats)) if stats[n, 4] < (HOLE * thick) ** 2])


def _with_neck(shape: np.ndarray, chin: np.ndarray, thick: float) -> np.ndarray:
    """Her trunk with her neck up into her face, so no gap shows between the two wherever the trunk came from."""
    inner = np.argwhere(deep(shape) >= NECK * thick / 2)[:, ::-1]
    if not len(inner):
        return shape
    target = inner[np.argmin(np.hypot(*(inner - chin).T))].astype(float)
    long = float(np.hypot(*(target - chin)))
    if long < 1:
        return shape
    neck = np.zeros(shape.shape, np.uint8)
    ends = [tuple(np.rint(end * 16).astype(int).tolist()) for end in (chin - (target - chin) / long * .8 * thick, target)]
    cv2.line(neck, *ends, 1, round(NECK * thick), cv2.LINE_8, 4)
    return shape | (neck > 0)


def told(joints, chin: np.ndarray, thick: float, on: np.ndarray | None = None,
         hands: np.ndarray | None = None, tall: dict | None = None) -> np.ndarray | None:
    """Her shoulders and her hips (the left and the right one of each, x and y) by the joints of the still, each with how sure
    that is, when they can be hers: a detector that sees too little of her may put them anywhere.

    Args:
        on: Where the still shows her or what she wears: a hip it is less sure of counts there.
        hands: Where her hand pieces are: a shoulder on one is a fist, and so are two that each have one within a wrist.
        tall: Her measures (`build.tall`): joints that agree with them hold, though she has her hands before her shoulders.
    """
    if joints is None or not thick:
        return None
    joints = np.asarray(joints, float).reshape(-1, 3)[[*ENDS]]
    ends, sure = joints[:, :2].reshape(2, 2, 2).copy(), joints[:, 2].reshape(2, 2)
    if sure[0].min() < SURE:
        return None
    agree = False
    if tall:
        lengths = np.hypot(*(ends[0, 0] - ends[0, 1])), np.hypot(*(ends[1].mean(0) - ends[0].mean(0)))
        agree = all(AGREE[0] < length / tall[name] < AGREE[1] for length, name in zip(lengths, ('shoulders', 'trunk')))
    if hands is not None and not agree and (any(_at(hands, at) for at in ends[0])
                                            or all(_at(grow(hands, round(thick)), at) for at in ends[0])):
        return None
    if sure[1].min() < SURE:
        lies = [on is not None and _at(on, hip) for hip in ends[1]]
        if not (all(lies) and sure[1].min() >= FAINT):
            known = [k for k in (0, 1) if lies[k] and sure[1][k] >= ONE]
            if not known:
                return None
            k = max(known, key=lambda k: sure[1][k])
            ends[1, 1 - k] = ends[1, k] + ends[0, 1 - k] - ends[0, k]        # (her other side runs as this one does)
    # (a face half covered tells of too narrow a wrist; nobody is broader than `BROAD`, whatever her shoulders say)
    ruler = max(thick, min(float(np.hypot(*(ends[0, 0] - ends[0, 1]))), BROAD * thick) / SPAN)
    long = float(np.hypot(*(ends[1].mean(0) - ends[0].mean(0)))) / ruler
    away = float(np.hypot(*(ends[0].mean(0) - chin))) / ruler
    return ends if LONG_AS[0] < long < LONG_AS[1] and away < NEAR else None


def _to_her_chest(joints, chin: np.ndarray, tall: dict) -> np.ndarray | None:
    """The same for a close-up that ends above her hips: her shoulders by the joints, when those are sure, and her hips straight on
    from there as far as she is built (`build.tall`)."""
    if joints is None:
        return None
    at = np.asarray(joints, float).reshape(-1, 3)[[*ENDS[:2]]]
    way = at[:, :2].mean(0) - chin
    if at[:, 2].min() < SURE or not np.hypot(*way):
        return None
    way /= np.hypot(*way)
    hip, aside = at[:, :2].mean(0) + way * tall['trunk'], np.array([way[1], -way[0]]) * tall['hips'] / 2
    aside = aside if aside @ (at[0, :2] - at[1, :2]) > 0 else -aside
    return np.array([at[:, :2], [hip + aside, hip - aside]])


def _carried(slot: str) -> bool:
    """Whether a piece is by its name a weapon or a thing she has with her: that is no part of her trunk, wherever it lies."""
    return pose._label(slot) == 'weapon' or any(pose.CARRIED.fullmatch(word) for word in pose._words(slot))


def _of_trunk(slot: str, held=()) -> bool:
    """Whether a piece of those a rig leaves to her trunk tells of its shape and its place in the draw order: no hand, arm or
    sleeve does, whatever the rig makes of it, nor what she wears on her feet, and nothing she holds."""
    words = pose._words(slot)
    return not (slot in held or _carried(slot) or pose._is_hand(slot) or pose._says(words, pose.ARM_PART)
                or any(SOCKS.fullmatch(word) or outfit.FOOTWEAR.fullmatch(word) for word in words))


def _level(scene: Scene, slots, held=()) -> float:
    """The place in the draw order of the clothes of her trunk (`slots`)."""
    at = [n for n, a in enumerate(scene.attachments) if a['slot'] in slots]
    own = [n for n in at if _of_trunk(scene.attachments[n]['slot'], held)]
    return float(np.median(own or at)) if at else 0.


def _at_chin(mask: np.ndarray, chin: np.ndarray, thick: float) -> np.ndarray:
    """What of a mask hangs together with the place below her chin: the largest piece within reach of her neck, or else the
    nearest one."""
    labels, stats = blobs(closed(mask, round(GAPS * thick)))
    if len(stats) <= 2:
        return mask
    away = {n: _from(labels == n, chin) for n in range(1, len(stats))}
    near = [n for n in away if away[n] < 2 * NECK * thick]
    return mask & (labels == (max(near, key=lambda n: stats[n, 4]) if near else min(away, key=away.get)))


def _by_pieces(worn: np.ndarray, chin: np.ndarray, thick: float) -> np.ndarray | None:
    """Those by what the old clothes of her trunk cover, for one who lies so that no detector finds her joints and no waist shows: her
    chest is what of that is next to her chin, her hips are what is farthest from it."""
    at = np.argwhere(largest(closed(worn, round(GAPS * thick))))[::7, ::-1].astype(float)
    away = np.hypot(*(at - chin).T)
    if not len(at) or np.quantile(away, .95) < LONG_AS[0] * thick:
        return None
    hip = at[away > np.quantile(away, .8)].mean(0)
    near = at[(away > 1.5 * thick) & (away < 3.5 * thick)]
    mid = near.mean(0) if len(near) else chin + (hip - chin) * 2.5 * thick / np.hypot(*(hip - chin))
    long = float(np.hypot(*(hip - mid)))
    if long < DOWN_TO[0] * thick:
        return None
    down = (hip - mid) / long
    hip = mid + down * min(long, DOWN_TO[1] * thick)
    aside = np.array([-down[1], down[0]]) * thick
    return np.array([[at + side * wide * aside for side in (1, -1)] for at, wide in zip((mid, hip), ASLANT)])


def _by_joints(ends: np.ndarray, chin: np.ndarray, thick: float, waist: float, bodice: np.ndarray, behind: np.ndarray,
               skirt: np.ndarray, tall: dict | None = None) -> tuple[np.ndarray, dict]:
    """As `_trunk`, by her shoulders and her hips in the still: the old clothes tell little of how broad she is, for a coat is
    wider than she is and its belt far narrower.

    Args:
        ends: Her shoulders and her hips (`told`).
        chin: Where her head sits on her neck.
        waist: How wide the old clothes have her at the narrowest place; 0 when nothing tells.
        bodice: Where the still shows those of her trunk.
        tall: Her measures (`build.tall`): seen from her side her shoulders lie one behind the other, and she is not thin for that.
    """
    mid, hip = ends[0].mean(0), ends[1].mean(0)
    long = float(np.hypot(*(hip - mid)))
    down, up = (hip - mid) / long, (chin - mid) / max(float(np.hypot(*(chin - mid))), 1e-6)
    # (the right of her way down and of her neck's way up by the picture, never by her shoulders: one may lie above the other)
    aside, beside = np.array([down[1], -down[0]]), np.array([-up[1], up[0]])
    shoulders, hips = ends if (ends[0][0] - ends[0][1]) @ aside >= 0 else ends[:, ::-1]        # (the one on that side first)
    wide = max(float(np.hypot(*(shoulders[0] - shoulders[1]))), 1.)
    shoulders = mid + (shoulders - mid) * min(BROAD * thick / wide, 1)
    least = PROFILE * tall['shoulders'] if tall else 0.
    broad = [max(abs((shoulder - mid) @ aside) + DELTOID * thick, least) for shoulder in shoulders]
    waist = max(waist, SLENDER * sum(broad)) / 2
    rings, starts, widest = [], {}, 0.
    for k, side in ((0, 1), (1, -1)):
        out, neck = aside * side, beside * side * THROAT * thick / 2
        shoulder = mid + down * ((shoulders[k] - mid) @ down) + out * (broad[k] - DELTOID * thick)
        chest = CHESTED * broad[k]
        levels = CHEST + np.array([-.06, 0, .06])
        seen = np.median([_as_far(bodice, mid + down * long * at, out, 1.2 * WIDER * chest) for at in levels])
        chest = float(np.clip(seen, chest, WIDER * chest))
        seat = min(abs((hips[k] - hip) @ aside) + THIGH * thick, FULL * waist)
        low, slope = chin + (mid - chin) * .52 + neck, shoulder - down * .42 * thick
        # (her shoulder slopes down from her neck, even where she has it by her chin: above that it would leave a notch beside it)
        level = lambda point: point + up * min((low - point) @ up, 0.)
        slope, tip = level(slope), level(shoulder + (out * .8 * DELTOID - down * .02) * thick)
        rings.append([chin + up * 1.5 * thick + neck, chin + neck, low, low * .55 + slope * .45 + down * .10 * thick, slope,
                      tip, shoulder + (out * DELTOID + down * .6) * thick,
                      shoulder + down * 1.7 * thick + out * (chest - (shoulder - mid) @ out),      # (under her arm: her chest, not her shoulder)
                      mid + down * long * CHEST + out * chest, mid + down * long * BELLY + out * waist,
                      hip - down * .15 * thick + out * .97 * seat, hip + down * .9 * thick + out * .92 * seat,
                      hip + down * 1.9 * thick + out * .5 * seat])
        starts['arm', side], widest = shoulder, max(widest, seat)
        starts['leg', side] = hip + out * max(seat - UPPER['leg'][0] * thick / 2, 0)
    whole = np.zeros(behind.shape, np.uint8)
    cv2.fillPoly(whole, [np.rint(_round(rings[0] + rings[1][::-1])).astype(np.int32)], 1)
    rows, cols = np.mgrid[:behind.shape[0], :behind.shape[1]]
    below = skirt & ((cols - hip[0]) * down[0] + (rows - hip[1]) * down[1] > 0)
    return _with_lap((whole > 0) & ~behind, hip, down, widest, below, behind, thick), starts


def _as_far(mask: np.ndarray, start: np.ndarray, way: np.ndarray, most: float) -> float:
    """How far a mask goes on from a point, over the narrow gaps in it."""
    at = np.rint(start + way * np.arange(max(int(most), 1))[:, None]).astype(int)
    inside = (at >= 0).all(1) & (at < mask.shape[::-1]).all(1)
    on = np.zeros(len(at), bool)
    on[inside] = mask[at[inside, 1], at[inside, 0]]
    known = np.flatnonzero(on)
    if not len(known) or known[0] > CELL:
        return 0.
    holes = np.flatnonzero(np.diff(known) > CELL)
    return float(known[holes[0]] if len(holes) else known[-1])


def _round(points, steps: int = 24) -> np.ndarray:
    """A smooth closed line through some points (Catmull and Rom's)."""
    points, at = np.asarray(points, float), np.linspace(0, 1, steps, endpoint=False)[:, None]
    a, b, c, d = (np.roll(points, by, axis=0)[:, None] for by in (1, 0, -1, -2))
    line = .5 * (2 * b + (c - a) * at + (2 * a - 5 * b + 4 * c - d) * at ** 2 + (3 * b - a - 3 * c + d) * at ** 3)
    return line.reshape(-1, 2)


def _on(line: np.ndarray, room: np.ndarray) -> np.ndarray:
    """A line drawn on as it ends, to where `room` ends."""
    back = line[-1] - line[max(len(line) - 1 - 8, 0)]
    way = back / max(float(np.hypot(*back)), 1e-6)
    for step in range(0, max(room.shape), 2):
        x, y = np.rint(line[-1] + way * step).astype(int)
        if not (0 <= y < room.shape[0] and 0 <= x < room.shape[1] and room[y, x]):
            break
    return np.vstack([line, line[-1:] + way * step])


def _side(begins: list[np.ndarray], sleeve: np.ndarray, joints: np.ndarray, thick: float) -> np.ndarray:
    """Where on her trunk a limb begins: at its first joint, when that lies there, for an arm may cross to her other side; or
    else (a rig may give an arm no bone but its hand's) on the side where most of its sleeve is."""
    away = lambda points, p: float(np.hypot(*(points - p).T).mean())
    first = min(begins, key=lambda p: away(joints[:1], p)) if len(joints) else None
    if first is not None and away(joints[:1], first) < SHOULDERS * thick:
        return first
    return min(begins, key=lambda p: away(np.argwhere(sleeve)[:, ::-1], p))


def _no_longer(line: np.ndarray, most: float) -> np.ndarray:
    """A line up to where it has run `most` px."""
    run = np.concatenate([[0.], np.hypot(*np.diff(line, axis=0).T).cumsum()])
    if run[-1] <= most:
        return line
    end = np.array([[np.interp(most, run, line[:, n]) for n in (0, 1)]])
    return np.vstack([line[run < most], end])


def _limb(kind: str, sleeve: np.ndarray, hand: np.ndarray, wrist: np.ndarray, joints: np.ndarray, trunk: np.ndarray,
          begins: np.ndarray | None, thick: float) -> np.ndarray:
    """A limb where the old sleeve and the bare `wrist` that goes with it were: along its bones, or along the way through the
    sleeve from the trunk to the hand, whichever explains the sleeve better."""
    radii = _radii(kind, thick)
    mean = float(radii.mean())
    body, depth, ridge = _ridge(sleeve, mean)
    if not ridge.any() or np.median(depth[ridge]) <= TIGHT * mean:
        return body                             # it lies close on her: that is how wide she is
    band, bare = _slim(sleeve, mean), sleeve | wrist
    room = grow(closed(bare | hand, 8), 2) | trunk
    if len(joints) > 1:
        joints = joints[np.concatenate([[True], np.hypot(*np.diff(joints, axis=0).T) > thick / 2])]
    lines = []
    if len(joints) > 2:                         # (the first bone may begin below her shoulder)
        up = (joints[0] - joints[1]) / np.hypot(*(joints[0] - joints[1]))
        for step in range(0, round(2 * np.hypot(*(joints[0] - joints[1]))), 2):
            x, y = np.rint(joints[0] + up * (step + radii[0])).astype(int)
            if not (0 <= y < sleeve.shape[0] and 0 <= x < sleeve.shape[1] and sleeve[y, x]):
                break
        lines.append(np.vstack([joints[:1] + up * step, joints[1:]]))
    if begins is not None:
        if len(joints) > 1:
            lines.append(np.vstack([begins[None], joints]))
        meets = grow(hand, CELL) & bare
        way = _through(closed(bare | hand, CELL), trunk, begins, meets if meets.any() else sleeve & ~trunk, mean)
        lines += [way] if way is not None and len(way) > 1 else []
    if not hand.any():                          # (a wide sleeve hangs down further than she reaches in it)
        lines = [_no_longer(line, LONG[kind] * thick) for line in lines]
    drawn = [_drawn(line, radii, hand) for line in lines]
    worth = [(grow(limb, round(thick)) & band).sum() / band.sum() * (limb & room).sum() / max(limb.sum(), 1) for limb in drawn]
    if not worth or max(worth) < RUNS:
        return band
    return drawn[next(n for n, share in enumerate(worth) if share > LIKELY * max(worth))] & room       # (the rig's own first)


def _down(shape: np.ndarray, chin: np.ndarray) -> np.ndarray:
    """The way her trunk runs from her chin."""
    way = np.argwhere(shape)[:, ::-1] - chin
    if not len(way):
        return np.array([0., 1.])
    far_ = np.hypot(*way.T)
    way = way[far_ > .75 * float(np.percentile(far_, 98))].mean(0)
    return way / max(float(np.hypot(*way)), 1e-6)


def line(shape: np.ndarray, chin: np.ndarray, tall: dict) -> tuple[np.ndarray, np.ndarray]:
    """The middle between her shoulders and that between her hips on such a shape."""
    way = _down(shape, chin)
    return chin + way * tall['neck'], chin + way * (tall['neck'] + AS_LONG * tall['trunk'])


def as_long(shape: np.ndarray, chin: np.ndarray, thick: float, tall: dict, waist: float, behind: np.ndarray,
            within: tuple[int, int, int, int] | None = None, upon: np.ndarray | None = None) -> np.ndarray:
    """Her trunk as long as she is built, when the still has it shorter: there she may lie or lean away from the viewer behind her head,
    and drawn along that short shape she would have a grown girl's head on a small child's body.

    Args:
        tall: How long her neck and her trunk are and how far apart her shoulders and her hips, px of the scene, by her head
            (`build.tall`).
        within: The box of the picture; where she runs on out of it her trunk is cut, and not short.
        upon: Where the old clothes of her trunk are: it is made no longer than they reach, for past them it would lie along her
            legs or in the room.
    """
    way, thick = np.argwhere(shape)[:, ::-1] - chin, tall.get('wrist') or thick
    if not len(way):
        return shape
    far_ = np.hypot(*way.T)
    reach, long = float(np.percentile(far_, 98)), tall['neck'] + AS_LONG * tall['trunk']
    if reach >= SHORT * (long + thick):
        return shape
    way = _down(shape, chin)
    if upon is not None and upon.any():
        covered = float(np.percentile((np.argwhere(upon)[:, ::-1] - chin) @ way, 98))
        long = min(long, max(covered, reach, tall['neck'] + LEAST_LONG * tall['trunk']))
    aside = np.array([-way[1], way[0]])
    mid, hip = chin + way * tall['neck'], chin + way * long
    left, top, right, bottom = within or (0, 0, *shape.shape[::-1])
    if not (left <= hip[0] < right and top <= hip[1] < bottom) and not shape[top + 3:bottom - 3, left + 3:right - 3].sum() == shape.sum():
        return shape
    ends = np.array([[mid - aside * tall['shoulders'] / 2, mid + aside * tall['shoulders'] / 2],
                     [hip - aside * tall['hips'] / 2, hip + aside * tall['hips'] / 2]])
    return _by_joints(ends, chin, thick, waist, behind & False, behind, behind & False, tall)[0]


def _her_trunk(scene: Scene, moments: Moments, figure: dict, clothes, hers: Waist | None, body: np.ndarray, thick: float,
               behind: np.ndarray, skirt: np.ndarray, joints=None, held=(), tall: dict | None = None) -> tuple[np.ndarray, dict]:
    """Her trunk by what tells of it, and where her limbs begin on it when that is known."""
    chin = _chin(scene, moments, figure, clothes, held)
    pieces = scene.pieces((), scene.everything)
    union = lambda masks: np.any([behind & False, *masks], axis=0)
    on = union(piece.whole(piece.seen > .5) for piece in pieces if piece.slot in figure['slots'] | clothes.old)
    # (not the small thing a name calls a ring)
    hands = opened(union(piece.body() for piece in pieces if pose._is_hand(piece.slot)), round(thick / 4))
    ends = told(joints, chin, thick, on, hands, tall)
    # (her arms and what she carries lie on her and before her, and say nothing of how she is turned)
    on_it = [piece for piece in pieces if piece.slot in clothes.groups.get('trunk', ()) and _of_trunk(piece.slot, held)]
    bodice = closed(union(piece.whole(piece.seen > .5) for piece in on_it), 3)
    worn = lambda of: union(piece.body() for piece in of if 'shadow' not in piece.slot.lower())
    hung = _at_chin(worn(on_it), chin, thick)
    skirt = skirt & hung
    if ends is not None:
        return _by_joints(ends, chin, thick, hers.wide if hers else 0., bodice, behind, skirt, tall)
    # (a skirt lies where her lap and the wind have it, and a long ribbon where it fell: her trunk does not run with them)
    loose = lambda slot: pose._label(slot) == 'bottom' or any(TIED.fullmatch(word) for word in pose._words(slot))
    upper = [piece for piece in on_it if not loose(piece.slot)]
    own = body & hung
    shape, starts = behind & False, {}
    if hers:
        above = own & worn(upper)
        shape, starts = _trunk(hers, above if above.any() else own, thick, behind, skirt)
    if not hers or shape.sum() < SCANT * thick ** 2:     # (a rig may hang her head on a branch of its own, beside her trunk)
        # (a jacket may be spread out under her: what she wears beneath it tells better)
        inner = [piece for piece in upper if not any(OPEN.fullmatch(word) for word in pose._words(piece.slot))]
        for of in (inner, upper, on_it):
            ends = _by_pieces(hung & worn(of), chin, thick)
            if ends is not None:
                return _by_joints(ends, chin, thick, 0., bodice, behind, skirt, tall)
        if not hers:
            shape = opened(own, 8)
    return shape, starts


def trunk(scene: Scene, moments: Moments, figure: dict, clothes, hers: Waist | None, body: np.ndarray, thick: float, over: np.ndarray,
          joints=None, held=(), tall: dict | None = None) -> tuple[np.ndarray, float]:
    """Her trunk alone, for a new pose of all her limbs, and its place in the draw order: down to her hips, for her old lap or her
    skirts say nothing of how she is going to sit. (The arguments are those of `form`; `held` are the pieces of what she holds.)"""
    pieces = scene.pieces((), scene.everything)
    level = _level(scene, clothes.groups.get('trunk', ()), held)
    if not thick:
        return opened(body, 8), level
    height = np.float32([-1] + [np.inf if piece.slot in clothes.old else piece.index for piece in pieces])[owners(pieces) + 1]
    goes = np.zeros(scene.size, np.float32)
    for piece in pieces:
        if piece.slot in clothes.old:
            goes[piece.at] += piece.seen
    # (where no one piece shows, as through two layers of a thin robe, what goes may still be most of what is seen)
    behind = opened((height < level) & (goes < .5), round(GAP * thick)) & ~over
    shape, _ = _her_trunk(scene, moments, figure, clothes, hers, body, thick, behind, behind & False, joints, held, tall)
    chin = _chin(scene, moments, figure, clothes, held)
    if shape.sum() < SCANT * thick ** 2:
        if tall and (ends := _to_her_chest(joints, chin, tall)) is not None:
            shape = _by_joints(ends, chin, thick, 0., behind & False, behind, behind & False, tall)[0]
        elif hers:      # (the bones of a waist that a close-up never shows may lie anywhere: what it shows of her clothes tells more)
            shape = _her_trunk(scene, moments, figure, clothes, None, body, thick, behind, behind & False, joints, held, tall)[0]
    if tall:
        upon = [piece.body() for piece in pieces if piece.slot in clothes.groups.get('trunk', ()) and _of_trunk(piece.slot, held)]
        shape = as_long(shape, chin, thick, tall, hers.wide if hers else 0., behind, scene.painted(),
                        np.any([behind & False, *upon], axis=0))
    shape = _under_her_face(_tidy(shape, chin, thick), _her_face_skin(scene, figure), chin, thick)
    return _whole(_even(shape, max(3., .3 * thick))), level       # (where the room showed between her arm and her side is she now)


def _tidy(shape: np.ndarray, chin: np.ndarray, thick: float) -> np.ndarray:
    """Her trunk as one body with its neck: no hole or narrow notch in it, and no hook, spur or point, which what lies behind
    her or the bend of her old clothes may cut into any shape."""
    if not shape.any():
        return shape
    full = _whole(closed(shape, round(NOTCH * thick)))
    rounded = opened(full, round(ROUND * thick))
    # (a shoulder she has up by her chin leaves a slit beside the neck that comes down there)
    return closed(_with_neck(largest(rounded) if rounded.any() else full, chin, thick), round(NOTCH * thick / 2))


def form(scene: Scene, moments: Moments, figure: dict, clothes, parts: dict, lines: dict[str, list[int]], hers: Waist | None,
         body: np.ndarray, thick: float, over: np.ndarray, joints=None) -> Form:
    """Her body in the scene without the old clothes.

    Args:
        clothes: What she takes off (`outfit.Wardrobe`).
        parts: What moves with each limb.
        lines: The bones of each limb (`outfit.chains`).
        hers: Her waist, when the old clothes show it.
        body: Where those of them lie that hang on her own bones.
        thick: How wide her wrist is, in px; 0 when nothing tells.
        over: What hung over the old clothes: they may end under it, and she does not.
        joints: Her 17 joints in the still, as a detector of people tells them: x, y and how sure it is.
    """
    none = np.zeros(scene.size, bool)
    pieces = scene.pieces((), scene.everything)
    whole = lambda slots: np.any([none] + [piece.body() for piece in pieces if piece.slot in slots], axis=0)
    # how high in the draw order the still shows what stays, and the place of what she wears in it
    height = np.float32([-1] + [np.inf if piece.slot in clothes.old else piece.index for piece in pieces])[owners(pieces) + 1]
    places = {name: [n for n, a in enumerate(scene.attachments) if a['slot'] in slots] for name, slots in clothes.groups.items()}
    level = {'trunk': 0.} | {name: float(np.median(at)) if at else 0. for name, at in places.items()}
    level['trunk'] = _level(scene, clothes.groups.get('trunk', ()))
    if not thick:
        return Form(clothes.bare.copy(), {}, none, level, thick)
    legs = whole([slot for name, slots in clothes.groups.items() if name.startswith('leg') for slot in slots])
    # (she is nowhere where the still shows the room, her hair down her back or her chin, which lie behind her clothes)
    behind = opened(height < level['trunk'], round(GAP * thick)) & ~over
    trunk, begins = _her_trunk(scene, moments, figure, clothes, hers, body, thick, behind, whole(clothes.groups.get('trunk', ())) & ~legs, joints)
    shapes = {'trunk': trunk}
    for name, slots in clothes.groups.items():
        if not places[name] or not name.startswith(('arm', 'leg')):
            continue
        sleeve, kind = whole(slots), name[:3]
        if not sleeve.any():
            continue
        joints = moments.pixels(np.array([moments.still['bones'][b][4:6] for b in lines.get(name, ())], float).reshape(-1, 2),
                                scene.everything)
        start = _side([begins[kind, side] for side in (-1, 1)], sleeve, joints, thick) if begins else None
        hand = whole(clothes.hands & parts[name]['slots'])
        shapes[name] = _limb(kind, sleeve, hand & ~clothes.wrists, hand & clothes.wrists, joints, trunk, start, thick)
    picture, seen = clothes.bare.copy(), none.copy()
    shown = {piece.slot: piece.whole(piece.seen > .5) for piece in scene.pieces(clothes.old, scene.everything)
             if piece.slot not in figure['slots']}
    skin = np.any([none] + [piece.whole(piece.seen > .5) for piece in pieces if piece.slot in figure['slots'] - clothes.old
                            and not grown(piece.slot)], axis=0)
    for name in sorted(shapes, key=level.get):
        shape = shapes[name] = _even(shapes[name], max(3., .3 * thick) if name == 'trunk' else 3)
        # what stays lies over her as the rig has it: her hair on her shoulder, the desk before her, on each limb its hand; and
        # so does all else of her that the still shows, but her hair and her wings
        own = clothes.hands & parts[name]['slots']
        ahead = np.any([skin] + [
            piece.body() if piece.slot in figure['slots'] else shown[piece.slot] for piece in pieces
            if piece.slot not in clothes.old and (piece.index > level[name] or piece.slot in own)], axis=0) & ~clothes.wrists
        way = np.sign(level[name] - level['trunk'])
        nearer = [other for other in shapes if (level[other] - level['trunk']) * way > 0 and (level[name] - level[other]) * way > 0]
        picture[shape & ~ahead] = GREYS['trunk' if name == 'trunk' else 'front' if way > 0 else 'back'] + way * APART * len(nearer)
        picture[shape & ~wear(shape, LINE) & ~ahead] = INK
        seen |= shape & ~ahead
    return Form(picture, shapes, seen, level, thick)
