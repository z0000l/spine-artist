"""Her tail, and what hangs on it, while she is drawn anew: it lies under her and moves by itself, so it is left out of the drawing
and the rig lays it back. What of it had ended out of sight under the old clothes goes on to her here, and where it lay over her old
limbs it lies over the new ones."""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from .. import pose
from .limb import creatures
from .masks import blobs, grow, nearest_paint, step
from .outfit import SWAY

TAIL = re.compile('tails?|wings?')
NO_TAIL = re.compile('shadow|head|bag')                                     # what has a tail or wings in its name is this thing
SIDE = re.compile('[lrbf]|left|right|back|front|upper|lower')
A_HEAD, A_BODY = re.compile('head|face|eyes?'), re.compile('body|torso|trunk|belly|hip|legs?|paws?')
GLOW = re.compile('lights?|glow|shadows?|shade|effects?|fx|ef')      # what of her own body lies on it, and is no name

LEAST = 400         # px: less of a tail is none
CLOTHES = 4         # px: so near to the old clothes it ended under them
THERE = 3           # px: nearer to her than this it comes out of her as it is
BACK = 8            # px that what goes on lies under the end of the tail
INNER = 6           # px before its end from where its paint is taken
ROUND = 9           # px of its middle that are looked at as one
ASLANT = 8          # times half its width: as far as this it is looked for ahead of where both its outlines are whole
FINE = .25          # px between two places of its paint across
RIM = 4             # px that its edge and the soft rim beside it take up
WIDER = .2          # it goes on growing as wide as it grew before its end, by no more than this
CELL = 4            # px: how finely it is told which of two places is nearer along a tail
FIRM = .9           # what covers less of what lies behind it is no limb and no cloth
OVER = .3           # over her sheets, which lie this near to each other in the order
MAIN = .5           # a bone that holds less of a tail than this share of what its first bone does is none of the tail's own


def of_her(moments, body: set[int], head: int | None = None) -> set[str]:
    """The slots that are a tail or wings of her own, by their names and by what they hang on.

    A lock, a ribbon or a bag may have one in its name as well, and so may a cat in her lap or a bird on the rail: the words before it
    then name something of its own, or a body that is not hers lies on the branch of the bones that it hangs on.

    Args:
        body: The bones her own body moves on (`outfit.bodily`).
        head: The bone of her head: what is called a tail there is a lock of her hair (a pigtail), and stays with her head.
    """
    bones = moments.rig['bones']
    number = {bone['name']: i for i, bone in enumerate(bones)}
    above = [number.get(bone.get('parent'), bone.get('parent')) for bone in bones]
    words = {slot['name']: pose._words(slot['name']) for slot in moments.rig['slots']}
    beings = set().union(*creatures(moments.rig).values())
    tail = {slot for slot, said in words.items() if any(TAIL.fullmatch(word) for word in said)} - beings
    bound = moments.bound(sorted(words))

    def branch(slot: str) -> int | None:        # (the bone next to her body that it hangs below, -1 on her body itself, -2 on her head)
        share = np.zeros(len(bones))
        for row in bound.get(slot, ()):
            np.add.at(share, np.int32(row[::2]), row[1::2])
        if not share.any():
            return None
        bone = int(share.argmax())
        while bone not in body and above[bone] is not None and above[bone] not in body:
            bone = above[bone]
        if head is not None and head in (bone, above[bone]):
            return -2
        return -1 if bone in body else bone

    def whose(slot: str) -> set[str]:           # (Cat_01_Tail)
        at = next(i for i, word in enumerate(words[slot]) if TAIL.fullmatch(word))
        return {word for word in words[slot][:at] if not SIDE.fullmatch(word)}
    on = {slot: branch(slot) for slot in words}

    def another(slot: str) -> bool:     # (Cat_01_Body. Her own hips, or the hammock she lies in, may carry her tail besides her leg)
        said = words[slot]
        return any(map(A_HEAD.fullmatch, said)) or any(map(A_BODY.fullmatch, said)) and any(
            not (SIDE.fullmatch(word) or A_BODY.fullmatch(word) or GLOW.fullmatch(word)) and pose._label(word) == 'prop' for word in said)
    others = {on[slot] for slot in words if slot not in tail and another(slot)} - {None, -1, -2}
    strange = ({word for slot in words if slot not in tail and on[slot] not in (None, -1, -2) for word in words[slot]}
               - {word for slot in words if on[slot] in (-1, -2) for word in words[slot]})
    return {slot for slot in tail if on[slot] not in (None, -2) and on[slot] not in others and not whose(slot) & strange and all(
        TAIL.fullmatch(word) or pose._label(word) == 'prop' and not NO_TAIL.fullmatch(word) for word in words[slot])}


def with_all(moments, slots: set[str], body: set[int], head: int | None = None) -> set[str]:
    """Those of the `slots` of a figure that are her tail or her wings or hang on those, and not on her `body`."""
    tail = of_her(moments, body, head) & slots
    if not tail:
        return tail
    return tail | hung_with(moments, sorted(tail), sorted(slot for slot in slots - tail if int(_on(moments, slot).argmax()) not in body))


def _on(moments, slot: str) -> np.ndarray:
    """How firmly a slot hangs on each bone, 1 at the one that holds the most of it."""
    out = np.zeros(len(moments.rig['bones']))
    for row in moments.bound([slot]).get(slot, ()):
        np.add.at(out, np.int32(row[::2]), row[1::2])
    return out / max(out.max(), 1e-6)


def hung_with(moments, tail: list[str], others: list[str]) -> set[str]:
    """Those of the `others` that hang on the bones of a tail or on bones below those: the ribbon at its end, its shadow. A tail
    holds its main bones only: a rig may bind it a little to a bone that all of the room hangs on."""
    bones = moments.rig['bones']
    number = {bone['name']: i for i, bone in enumerate(bones)}
    under, hung = np.any([_on(moments, slot) > MAIN for slot in tail], axis=0), {slot: _on(moments, slot) for slot in others}
    # (not the bone that the whole of her or of the room hangs on as well)
    under &= ~np.any([np.zeros(len(bones), bool)] + [on > .5 for on in hung.values() if on.argmax() == 0], axis=0)
    for i, bone in enumerate(bones):
        up = number.get(bone.get('parent'), bone.get('parent'))
        under[i] |= up is not None and bool(under[up])
    return {slot for slot, on in hung.items() if on.any() and under[on.argmax()]}


@dataclass
class Root:
    """What of a tail goes on from where it ended to her."""

    sheet: np.ndarray       # its paint, RGBA from 0 to 255, as large as the scene
    on: np.ndarray          # how far on from the tail's end each place is: 0 there, 1 where it reaches her
    mask: np.ndarray


def root(paint: np.ndarray, gone: np.ndarray, body: np.ndarray) -> Root | None:
    """A tail that went out of sight under the old clothes goes on to her in its own bend, with its own outline and its stripes.

    Args:
        paint: The tail alone, premultiplied RGBA from 0 to 1.
        gone: Where the old clothes were.
        body: Where she is.
    """
    labels, stats = blobs(paint[..., 3] > .5)
    away = cv2.distanceTransform(np.uint8(~body), cv2.DIST_L2, 5)
    # (it comes out of her in one place: of what of it ended under her clothes, the piece that ended nearest to her)
    ends = {}
    for i in range(1, len(stats)):
        cut = (labels == i) & grow(gone & (labels != i), CLOTHES)
        if stats[i, 4] >= LEAST and cut.any():
            ends[i] = float(away[cut].min())
    if not ends:
        return None
    tail = labels == min(ends, key=ends.get)
    cut = tail & grow(gone & ~tail, CLOTHES)
    ys, xs = np.nonzero(cut)
    end = np.array([xs, ys], float).T[np.argmin(away[ys, xs])]
    if away[ys, xs].min() < THERE:
        return None
    line, half = _middle(paint[..., 3], tail, cut, end)
    if len(line) < 2 * ROUND:
        return None
    # it goes on in its own bend as far as there is anything of it, for the clothes may have cut it off aslant
    back = np.arange(min(len(line), int(4 * half[0])))
    fit = np.polyfit(back, line[back], 2)
    way = -fit[1] / max(float(np.hypot(*fit[1])), 1e-6)
    rest = np.argwhere(tail)[:, ::-1] - line[0]
    rest = rest[(np.abs(rest @ (-way[1], way[0])) < half[0]) & (np.hypot(*rest.T) < ASLANT * half[0])]
    more = np.arange(1, int(np.clip((rest @ way).max(initial=0), 0, ASLANT * half[0])))
    first = np.concatenate([line[:1], np.stack([np.polyval(fit[:, k], -more) for k in (0, 1)], 1)])
    if len(first) > ROUND:
        way = _ways(first)[-ROUND // 2]
    # and from there to the place of her that lies ahead of it, and on under her
    c, (ty, tx) = first[-1], np.nonzero(body)
    goal = np.array([tx, ty], float).T
    p = goal[np.argmin(np.hypot(*(goal - (c + way * .5 * away[int(c[1]), int(c[0])])).T))]
    mid, s = c + way * .55 * np.hypot(*(p - c)), np.linspace(0, 1, 200)[:, None]
    bend = (1 - s) ** 2 * c + 2 * s * (1 - s) * mid + s ** 2 * p
    beyond = (p - mid) / max(float(np.hypot(*(p - mid))), 1e-6)
    path = np.concatenate([first[:-1], bend, p + beyond * np.arange(1, int(2 * half[0]))[:, None]])
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    last = run[len(first) + len(bend) - 2]
    look = _across(paint, line, half)
    # as wide as it is at its end, and wider as it was getting wider
    back = min(len(line) - 1, int(4 * half[0]))
    grows = np.clip((half[0] - half[back]) / max(back, 1) * last / half[0], 0, WIDER) if back > half[0] else 0.
    x0, y0 = np.maximum(np.floor(path.min(0) - 2 * half[0]).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(path.max(0) + 2 * half[0]).astype(int) + 1, [body.shape[1], body.shape[0]])
    gy, gx = np.mgrid[y0:y1, x0:x1]
    points = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    nearest, u = _beside(points, path)
    along = run[nearest] / max(last, 1e-6)
    ends_ = (nearest == 0) | (nearest == len(path) - 1)
    u = u / (1 + grows * np.clip(along, 0, 1))
    fine, reach = np.arange(len(look)) * FINE, (len(look) - 1) * FINE / 2
    values = np.stack([np.interp(u + reach, fine, look[:, k], 0, 0) for k in range(4)], 1)
    values[ends_ & (np.abs(np.sum((points - path[nearest]) * _ways(path)[nearest], 1)) > 1)] = 0
    # (it begins a little under the end of the tail, wherever across the tail that lies)
    on_it, ahead = tail[y0:y1, x0:x1].ravel() & ~ends_, run[nearest]
    slot = np.clip(np.rint(u + reach), 0, int(2 * reach)).astype(int)
    stops = np.full(int(2 * reach) + 1, -1.)
    np.maximum.at(stops, slot[on_it], ahead[on_it])
    # (its soft rim ends where what lies beside it does)
    stops = np.max([np.roll(np.pad(stops, RIM, constant_values=-1), n)[RIM:-RIM] for n in range(-RIM, RIM + 1)], axis=0)
    stops = np.interp(np.arange(len(stops)), np.flatnonzero(stops >= 0), stops[stops >= 0]) if (stops >= 0).any() else stops * 0
    # (where it was cut off aslant that is measured across the cut)
    aslant = np.abs(np.gradient(stops))
    values[ahead < (stops - BACK * np.hypot(1, aslant) - RIM * aslant)[slot]] = 0
    # (where both are soft they cover together as much as the one that covers more: two outlines on each other would be darker)
    above = paint[y0:y1, x0:x1, 3].ravel()
    above, own = np.where(above > FIRM, 0, above), values[:, 3]
    values *= (np.clip((own - above) / (1 - above), 0, 1) / np.maximum(own, 1e-6))[:, None]
    start = max(float(np.median(stops)), 0.)
    along = np.clip((run[nearest] - start) / max(last - start, 1e-6), 0, 1)
    sheet, on = np.zeros(body.shape + (4,), np.float32), np.zeros(body.shape, np.float32)
    rgb = values[:, :3] / np.maximum(values[:, 3:], 1e-3) * 255
    sheet[y0:y1, x0:x1] = np.concatenate([np.clip(rgb, 0, 255), values[:, 3:] * 255], 1).reshape(y1 - y0, x1 - x0, 4)
    on[y0:y1, x0:x1] = np.clip(along, 0, 1).reshape(y1 - y0, x1 - x0)
    mask = sheet[..., 3] > 0
    # (a rim takes its colour from the paint beside it, not from nothing)
    firm = sheet[..., 3] > 128
    sheet[..., :3] = np.where((mask & ~firm)[..., None], nearest_paint(sheet[..., :3], firm), sheet[..., :3])
    return Root(sheet, on, mask)


def _ways(path: np.ndarray) -> np.ndarray:
    """Which way a line runs at each of its points."""
    way = np.gradient(path, axis=0)
    return way / np.maximum(np.hypot(*way.T), 1e-6)[:, None]


def _beside(points: np.ndarray, path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The point of a line that is nearest to each of the `points`, and how far beside the line these lie, on its right above zero."""
    nearest = np.concatenate([np.argmin(((some[:, None] - path[None]) ** 2).sum(-1), axis=1) for some in np.array_split(points, len(points) // 4000 + 1)])
    way, off = _ways(path)[nearest], points - path[nearest]
    return nearest, way[:, 0] * off[:, 1] - way[:, 1] * off[:, 0]


def _middle(alpha: np.ndarray, tail: np.ndarray, cut: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The middle of a tail backwards from the last place where both its edges are its own, a point every pixel, and half its
    width at each.

    Args:
        cut: Its pixels at the old clothes, where it ended.
        end: The place of that where it goes on.
    """
    inside = cv2.distanceTransform(np.uint8(tail), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(tail)
    away, off = np.hypot(xs - end[0], ys - end[1]), cv2.distanceTransform(np.uint8(~cut), cv2.DIST_L2, 5)
    half = float(inside[ys, xs][away < 90].max())
    inner = (away < ASLANT * half) & (inside[ys, xs] > .8 * half) & (off[ys, xs] > 1.2 * half)
    if not inner.any():
        return np.zeros((0, 2)), np.zeros(0)
    start = np.flatnonzero(inner)[np.argmin(away[inner])]
    start = np.array([xs[start], ys[start]], float)
    ahead = end - start
    look = lambda picture, at: cv2.remap(picture, np.float32(at[:, 0])[None], np.float32(at[:, 1])[None], cv2.INTER_LINEAR, borderValue=0)[0]
    steps, alpha = np.arange(-1.6 * half, 1.6 * half + .25, .25), alpha.astype(np.float32)

    def section(at, way):
        """The middle between the edges on both sides of a place, half the way between them, and whether both are the tail's own."""
        side = np.array([-way[1], way[0]])
        full = look(alpha, at + steps[:, None] * side) > .5
        middle = int(np.argmin(np.abs(steps)))
        if not full[middle]:
            return at, 0., False
        low = middle - int(np.argmin(full[middle::-1])) if not full[:middle + 1].all() else 0
        high = middle + int(np.argmin(full[middle:])) if not full[middle:].all() else len(full) - 1
        rims = at + steps[[low, high], None] * side
        sound = low > 0 and high < len(full) - 1 and look(off, rims).min() > CLOTHES
        return at + steps[[low, high]].mean() * side, float(steps[high] - steps[low]) / 2, sound

    def trace(way, most):
        line, wide, at = [], [], start
        for _ in range(most):
            at, h, sound = section(at, way)
            if not sound or h < .4 * half or line and abs(h - wide[-1]) > .15 * half:
                break
            line.append(at)
            wide.append(h)
            if len(line) > ROUND:
                turned = line[-1] - line[-1 - ROUND]
                way = turned / max(float(np.hypot(*turned)), 1e-6)
            at = at + way
        return line, wide

    way = ahead / max(float(np.hypot(*ahead)), 1e-6)
    # (which way it runs: where the section is narrowest)
    turns = [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ way for a in np.radians(np.arange(-60, 61, 4))]
    way = min(turns, key=lambda w: section(start, w)[1] or np.inf)
    (front, wide_front), (rear, wide_rear) = trace(way, int(4 * half)), trace(-way, int(8 * half))
    line, wide = np.array(front[::-1] + rear[1:]).reshape(-1, 2), np.array(wide_front[::-1] + wide_rear[1:])
    if len(line) > 2 * ROUND:       # (smooth, or its rim would tremble)
        k, half_ = np.ones(ROUND) / ROUND, ROUND // 2
        line = np.stack([np.convolve(_longer(line[:, n], half_), k, 'valid') for n in (0, 1)], 1)
        wide = np.convolve(_longer(wide, half_), k, 'valid')
    return line, wide


def _longer(values: np.ndarray, by: int) -> np.ndarray:
    """A run of values going on at both ends as it runs there."""
    first, last = (values[0] - values[by]) / by, (values[-1] - values[-1 - by]) / by
    return np.concatenate([values[0] + first * np.arange(by, 0, -1), values, values[-1] + last * np.arange(1, by + 1)])


def _across(paint: np.ndarray, line: np.ndarray, half: np.ndarray) -> np.ndarray:
    """The paint of a tail from the one side of it to the other, as it is a little before its end: premultiplied RGBA every `FINE`
    pixels. (Told from its pixels by how far each lies from the middle, and from no place between two: a line one pixel wide would
    come out half as dark.)"""
    reach = int(np.ceil(half[0])) + 3
    wanted = np.arange(-reach, reach + FINE / 2, FINE)
    way = -np.gradient(line, axis=0)
    way /= np.maximum(np.hypot(*way.T), 1e-6)[:, None]
    first = min(INNER, len(line) - 2)
    last = min(len(line) - 1, first + max(int(2 * half[0]), 1))
    x0, y0 = np.maximum(np.floor(line[first:last + 1].min(0) - reach).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(line[first:last + 1].max(0) + reach).astype(int) + 1, [paint.shape[1], paint.shape[0]])
    gy, gx = np.mgrid[y0:y1, x0:x1]
    points = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    near = np.argmin(((points[:, None] - line[None, first:last + 1]) ** 2).sum(-1), axis=1) + first
    off = points - line[near]
    beside = np.abs(np.sum(off * way[near], 1)) < 1
    u = (way[near, 0] * off[:, 1] - way[near, 1] * off[:, 0])[beside]
    # (its edges lie on each other: as wide everywhere as at its end)
    wide = half[near][beside]
    u = np.where(np.abs(u) < wide, u / wide * half[0], u + np.sign(u) * (half[0] - wide))
    values, order = paint[y0:y1, x0:x1].reshape(-1, 4)[beside], np.argsort(u)
    u, values = u[order], values[order]
    out = np.zeros((len(wanted), 4), np.float32)
    for k, (low, high) in enumerate(zip(np.searchsorted(u, wanted - FINE), np.searchsorted(u, wanted + FINE))):
        out[k] = np.median(values[low:high], axis=0) if high > low else out[k - 1]
    return out


def hung(root_: Root, tail, body):
    """The weights of what goes on: at the tail's end the tail's own, where it reaches her hers, and evenly between."""
    near = nearest_paint(root_.on[..., None], root_.mask)[..., 0]

    def weigh(points: np.ndarray) -> np.ndarray:
        at = np.float32(points)
        on = cv2.remap(near, at[:, 0][None], at[:, 1][None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        share = step(on)[:, None]
        return tail(points) * (1 - share) + body(points) * share
    return weigh


def over_her(pieces: list, things, old, limbs, new: np.ndarray, goes_on: np.ndarray | None = None) -> list[tuple]:
    """Which pieces of a tail lie over her new limbs, and where: those places of it that lay over her old ones, or are nearer to
    such a place, along the tail, than to one where she lay over it.

    From one of her outlines to the next it lies on the same side of her. And it comes out from under her: where it ends at her it
    does not lie on her, or its end would show there.

    Args:
        pieces: All of the official still's.
        things: The slots of her tail and of what hangs on it.
        old: The slots that are gone: her old clothes and limbs.
        limbs: Her old arms and legs. (That it lay on the skirts of her coat says nothing of them.)
        new: Where she is drawn anew.
        goes_on: Where it goes on from its end to her (`root`).
    """
    out, none = [], np.zeros(new.shape, bool)
    goes_on = none if goes_on is None else grow(goes_on, CLOTHES)
    for piece in pieces:
        if piece.slot not in things or 'shadow' in piece.slot.lower():
            continue
        body = piece.body()
        # (her shadow is none of her: on that a tail lies wherever it lies on the floor)
        gone = [p for p in pieces if p.slot in old and p.slot not in things and 'shadow' not in p.slot.lower()]
        above = body & np.any([none] + [p.whole(p.alpha > FIRM) for p in gone if p.index > piece.index], axis=0)
        below = body & np.any([none] + [p.whole(p.alpha > FIRM) for p in gone if p.index < piece.index and p.slot in limbs], axis=0) & ~above
        if below.sum() < CELL ** 2 or not (grow(body, SWAY) & new).any():
            continue
        spot = nearer(body, below, above | body & goes_on)
        labels, stats = blobs(body & new)
        over = [i for i in range(1, len(stats)) if spot[labels == i].mean() > .5 and not goes_on[labels == i].any()]
        if not over:
            continue
        lies = np.isin(labels, over)
        spot = nearer(body, lies, body & (new & ~lies | goes_on))
        spot &= ~np.any([none] + [p.body() for p in pieces if p.index > piece.index and p.slot not in old], axis=0)
        labels, _ = blobs(grow(spot, 1))
        met = set(np.unique(labels[grow(new, SWAY) & spot]).tolist()) - {0}
        spot &= np.isin(labels, list(met))
        if spot.any():
            out.append((piece, spot))
    return out


def nearer(area: np.ndarray, one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Where in an area it is nearer to `one` than to the `other`, on the way through the area."""
    height, width = area.shape
    rows, cols = -(-height // CELL), -(-width // CELL)
    cells = lambda mask: np.pad(mask, ((0, rows * CELL - height), (0, cols * CELL - width))).reshape(rows, CELL, cols, CELL).any((1, 3))
    free, near, off = cells(area), cells(one & area), cells(other & area)
    near &= ~off
    while True:
        more, less = grow(near, 1) & free & ~near & ~off, grow(off, 1) & free & ~near & ~off
        if not (more | less).any():
            break
        near, off = near | more, off | less & ~more
    return np.repeat(np.repeat(near, CELL, 0), CELL, 1)[:height, :width] & area
