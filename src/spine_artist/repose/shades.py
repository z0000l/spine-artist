"""The shadows of a figure on the room: those of her old pose, which go with it, and that of the new one, which a drawing shows."""

from __future__ import annotations

import cv2
import numpy as np

from . import outfit
from .masks import among, around, blobs, closed, far, grow, opened, soft, wear
from .rest import CRACK
from .scene import solid, uncovered
from .seams import ASTRAY

VEIL = .05          # a piece of hers that shows as much as this is no shadow, however thin its paint
TINT = .7           # an old shadow has at most this share of the lighter tone round it, in every colour...
DEEPEST = .15       # ...and at least this one: a black thing on the floor is no shadow
ROUND_IT = .8       # so much of what lies round it is one lighter tone,
OF_IT = .5          # so much of it lies near her,
ITS = .7            # and so much of what lies round it is the same piece of the room
LARGE = 14.         # squares of her wrist: a larger dark place is no shadow of hers
FLAT = 5            # levels from one pixel to the next: a flat tone has no more
DARKER, DENSE = 7., .62     # levels that a shadow is darker than the bare room at least; and no shadow is denser
FAINT = .1          # the share of its light a shadow takes from most of its place: a sky drawn a little deeper is none
RIM = 5             # px round her that show her outline too
WRONG = 26.         # levels: so far off the drawing, what the rig has behind the old clothes is no finished room
AROUND, LIGHTER, UNEVEN = 24, .04, .2       # px round a dark place that has moved, what share of its size has become lighter there, and
                                            # how much of its own darkness no smooth shade explains
TINTED = .3         # so much of its size beside a dark place that a drawing has in another colour than the room makes it the edge of a thing
SPOT = 500          # px: a smaller place that differs from the rig's room may be but a leaf
EVEN = 13.          # levels: a plain ground in the shade varies less
ON_IT = .8          # so much of a place lies on the thing she leans on, and is darker than that, when it is her shadow there
SOFT_EDGE = 3       # px over which a patch of the room fades out


def left(scene, clothes, figure: dict, thick: float) -> tuple[np.ndarray, np.ndarray]:
    """What is left on the room's own paint of the shadows of her old pose, and the room without it: small islands of shade where
    she was, each with a lighter tone of the same piece all round it.

    Args:
        thick: How wide her wrist is.
    """
    bare = np.clip(clothes.bare, 0, 255).astype(np.float32)
    rest = [piece for piece in scene.pieces((), scene.everything) if piece.slot not in clothes.old]
    own = solid(rest, scene.size)
    # (her hair against the light is as thin as a shadow, and none)
    own[np.any([own < -1] + [piece.whole(piece.seen > VEIL) for piece in rest if piece.slot in figure['slots']
                             and 'shadow' not in piece.slot.lower()], axis=0)] = -1
    out, paint = np.zeros(scene.size, bool), bare.copy()
    near, look = grow(clothes.worn, round(1.2 * thick)), cv2.bilateralFilter(bare, 7, 20, 5)
    step = np.max([np.abs(np.gradient(look[..., c])[axis]) for c in range(3) for axis in (0, 1)], axis=0)
    for i in np.unique(own[near]):
        if i < 0 or rest[i].slot in figure['slots'] or rest[i].slot in scene.lights:
            continue
        mine = own == i
        flat = mine & (step < FLAT)
        labels, stats = blobs(flat)
        for n in np.unique(labels[near & flat]):
            if n == 0 or not (DEEPEST * thick) ** 2 < stats[n, 4] < LARGE * thick ** 2:
                continue
            x, y, w, h = stats[n, :4]
            at = slice(max(0, y - 12), y + h + 12), slice(max(0, x - 12), x + w + 12)
            spot = labels[at] == n
            if (spot & near[at]).sum() < OF_IT * spot.sum():
                continue
            ring = grow(spot, 8) & ~grow(spot, 4)
            on = ring & flat[at]
            if not on.any() or (ring & mine[at]).sum() < ITS * ring.sum():
                continue
            beside = np.bincount(labels[at][on])
            k = int(np.argmax(beside))
            if k == n or beside[k] < ROUND_IT * on.sum() or stats[k, 4] < stats[n, 4]:
                continue
            tone = labels[at] == k
            light = np.median(look[at][on & tone], 0)
            tint = np.median(look[at][spot], 0) / np.maximum(light, 1)
            if tint.max() > TINT or tint.min() < DEEPEST or tint[0] > tint[2] + .03:
                continue
            whole = grow(spot, 4) & wear(mine[at], 2)       # (the outline of the piece stays)
            # (filled from the lighter tone alone, not from the line or the piece beside it)
            filled = cv2.inpaint(np.uint8(np.where(tone[..., None], bare[at], light)), np.uint8(~tone & grow(whole, 6)), 5, cv2.INPAINT_TELEA)
            paint[at] = np.where((whole & ~out[at])[..., None], filled, paint[at])
            out[at] |= whole
    return out, paint


def unfinished(clothes, ahead: np.ndarray, drawn: np.ndarray, hers: np.ndarray, ends: np.ndarray | None = None,
               lain: np.ndarray | None = None) -> np.ndarray:
    """Where the rig has something behind the old clothes that nobody was to see: a map that ends under the coat lying on it. A room that
    it has painted whole there stays as it is, whatever a drawing makes of it: a larger pillow, another cloud.

    Args:
        ahead: What of her stays in front of her new body: her head, with her hair.
        hers: Where the drawing has her below that.
        ends: Where a piece of the room breaks off or nothing is painted; every large place counts when that is not known.
        lain: What of the room before her trunk she leans on, as a desk: her shadow on it is finished too, however whole it is.
    """
    spots, hid = hers & False, clothes.worn if clothes.hid is None else clothes.hid

    def shaded(spot, rim):      # (she is all round it, or it is even shade: else so small a spot is a blossom drawn a little aside)
        ring = grow(spot, rim + 3) & ~grow(spot, rim + 1)
        even = drawn[grow(spot, 2)].std(0).max() < EVEN
        return ((clothes.bare - drawn).min(-1)[spot] > 0).mean() > .5 and ((hers & ring).sum() > .6 * ring.sum() or even)

    def cast_on_it(spot):       # (no other sheet would hold that shadow: the one she casts lies under all that is before her trunk)
        return lain is not None and lain[spot].mean() > ON_IT and ((clothes.bare - drawn).min(-1)[spot] > 0).mean() > ON_IT

    def breaks(spot):
        return stats_of(spot) > SPOT if ends is None else (ends & grow(spot, RIM + 3)).any()
    stats_of = lambda spot: int(spot.sum())
    beside = far(ahead)     # (all along her hair a drawing has the lines and the tips of its own, a little aside: that is no room)

    # (a small one too where it is lit and lies in her shade now, and one as narrow as the gap between her shoes)
    for least, even, rim, deep, much in ((WRONG, 3, RIM, 5, 8 * outfit.LEAST), (2 * WRONG, 3, RIM, 2, outfit.LEAST // 4),
                                         (2 * WRONG, 1, 3, 1, 2 * outfit.SPECK)):
        off = np.abs(soft(drawn, even) - soft(clothes.bare, even)).max(-1)
        labels, stats = blobs(opened((off > least) & grow(hid, 6) & ~grow(hers, rim) & ~grow(ahead, rim), deep))
        new = [i for i in range(1, len(stats)) if stats[i, 4] > much]
        spots |= among(labels, [i for i in new if breaks(labels == i) or cast_on_it(labels == i)
                               or stats[i, 4] <= SPOT and shaded(labels == i, rim) and beside[labels == i].max() > ASTRAY + rim])
    out = closed(grow(spots, 7) & grow(hid, 10) & ~hers & ~ahead, 4) & ~hers & ~ahead
    # (and so is a notch that is left of the room between that and her: lit as the rig has it, it would be a white dot in her shade)
    labels, stats = blobs(~(out | hers | ahead))
    touches = np.bincount(labels[grow(out, 1)], minlength=len(stats))
    out |= among(labels, [i for i in range(1, len(stats)) if stats[i, 4] <= SPOT and touches[i]])
    # (a line of the rig that the drawing has a little aside is gone from there: none of it stays along the rim in dots)
    differs = np.abs(drawn - clothes.bare).max(-1) > outfit.PAINTED
    off = differs & ~(out | hers | ahead)
    labels, _ = blobs(off & ~opened(off, 2) & grow(out, 7))
    out |= among(labels, sorted(set(np.unique(labels[grow(out, 2)]).tolist()) - {0}))
    # (its edge is soft: where it would end on such a line it goes on over the even room beside it)
    return out | grow(out & ~wear(out, 2) & differs, SOFT_EDGE) & ~hers & ~ahead


def _moved(spot: np.ndarray, deep: np.ndarray, was: np.ndarray, out: np.ndarray) -> bool:
    """Whether the room is only drawn a little aside there, as a tree in blossom far behind her. A shadow takes its share of the light
    evenly and makes nothing lighter; that is darker in spots, and lighter close by."""
    rows, cols = np.nonzero(spot)
    at = tuple(slice(max(0, line.min() - AROUND), line.max() + AROUND + 1) for line in (rows, cols))
    lighter = (deep[at] < -DARKER) & out[at] & grow(spot[at], AROUND)
    if lighter.sum() <= LIGHTER * spot.sum():
        return False
    here, light = np.float32(spot[at]), was[at].mean(-1)
    kept = soft(here * (light - deep[at]), AROUND / 2) / np.maximum(soft(here * light, AROUND / 2), 1e-3)
    return np.abs(light - deep[at] - light * kept)[spot[at]].mean() > UNEVEN * deep[spot].mean()


def _edge_of_a_thing(spot: np.ndarray, tinted: np.ndarray) -> bool:
    """Whether a dark place is the shaded side of something that the drawing has there and the room has not, as a larger pillow: beside it
    that is of another colour, and a shadow makes no colour lighter."""
    at = around(spot, AROUND)
    return (tinted[at] & grow(spot[at], AROUND)).sum() > TINTED * spot.sum()


def cast(scene, clothes, ahead: np.ndarray, drawn: np.ndarray, hers: np.ndarray, wrong: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The shadow that the drawing has her cast on the room: how dense it is everywhere (it goes on under her), and its colour.

    Args:
        wrong: Where the room is not finished (`unfinished`).
    """
    empty = grow(uncovered(scene.pieces(clothes.old, scene.everything)) > CRACK, 3)
    now, was = soft(drawn, 2), soft(clothes.bare, 2)
    out = ~grow(hers, RIM) & ~grow(ahead, RIM) & ~empty & ~grow(wrong, 3)
    deep = (was - now).mean(-1)
    dark, tinted = opened((deep > DARKER) & ((was - now).min(-1) > -2) & out, 4), out & ((was - now).min(-1) < -DARKER)
    labels, stats = blobs(dark)
    beside = grow(hers | ahead, 3 * RIM)        # (her hair casts one too)
    near = np.bincount(labels[beside], minlength=len(stats))
    takes = deep / np.maximum(was.mean(-1), 1)
    dark = among(labels, [i for i in range(1, len(stats)) if stats[i, 4] > 4 * outfit.LEAST and near[i]
                          and np.percentile(takes[labels == i], 75) > FAINT and not _moved(labels == i, deep, was, out)
                          and not _edge_of_a_thing(labels == i, tinted)])
    if dark.sum() < 8 * outfit.LEAST:
        return np.zeros(scene.size, np.float32), np.zeros(3, np.float32)
    core = dark & (deep >= np.percentile(deep[dark], 60))
    over, under = now[core].mean(0), was[core].mean(0)
    most = float(np.clip((1 - over / np.maximum(under, 1)).max() + .02, .05, DENSE))
    colour = np.clip((over - under * (1 - most)) / most, 0, 255)
    # (a small spot, between her shoes, lies in it too where it is as dark as that)
    as_dark = np.abs(was + (colour - was) * most - now).max(-1) < WRONG
    labels, stats = blobs(opened(as_dark & (deep > DARKER) & out, 1) & ~dark)
    near = np.bincount(labels[beside], minlength=len(stats))
    dark = dark | among(labels, [i for i in range(1, len(stats))
                                 if stats[i, 4] > outfit.LEAST // 4 and near[i] and not _moved(labels == i, deep, was, out)])
    dense = np.clip(((was - now) * (was - colour)).sum(-1) / np.maximum(((was - colour) ** 2).sum(-1), 1), 0, DENSE)
    known = out & grow(dark, 8)
    dense = np.where(known, dense, 0) * soft(known | ~out, 3)
    # under her, and in the rim that her outline spoils, it goes on as beside it
    lies, weight = np.where(out, dense, 0).astype(np.float32), out.astype(np.float32)
    for wide in (12, 36):
        filled = soft(lies, wide) / np.maximum(soft(weight, wide), 1e-3)
        reached = soft(weight, wide) > .02
        lies, weight = np.where(weight > .5, lies, np.where(reached, filled, 0)), np.maximum(weight, reached)
    return soft(np.where(out, dense, lies), 2.5).astype(np.float32), colour.astype(np.float32)
