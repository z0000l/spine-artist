"""The closed eyes of an expression drawn anew.

An official portrait closes its eyes in one picture (`99`), with the brows and the mouth of its normal face (`01`). A new
expression has other brows, another mouth and eyes of another size, so its blink takes a picture of its own: the new face,
its eyes covered by the official closed ones.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from .cutout import _label
from .derive import _blur, _convex_hull, _feather, _grow, _shrink
from .mesh import rasterize

DIFF = 16             # two pictures show another thing where a channel differs by more than this (0..255)
STRONG = 32           # and more than another shade of the skin by more than this
SAME = 6              # the same thing up to this
SKIN = 40             # skin is this near to the colour of the closed lid
SMALL = .15           # a change under this share of the larger eye's is no eye (the mouth, a brow that moved a little)
JOIN = .04            # an eye crossed by a strand is one eye: pieces this share of both eyes' width apart
REACH = .6            # how far a new eye may stand out of the official one, in the height of that
THIN = .04            # a line is up to twice this share of the eye's height wide
LASH = .25            # a lash or a fold stands out of the eye by up to this share of its height
SOFT = .1             # the closed eye fades into the face over this share of its height
SHUT = .65            # an eye that differs from the official closed one by less than this share of the open one is shut


def shut(face: np.ndarray, opened: np.ndarray, closed: np.ndarray) -> np.ndarray | None:
    """The closed eyes to lay over the new expression `face` (RGBA 0..255, clear beside them), or None when it has none
    to close.

    opened, closed: the official normal face and the official closed eyes, on the canvas of `face`.
    """
    solid = np.minimum(np.minimum(face[..., 3], opened[..., 3]), closed[..., 3]) >= 254
    lids = (np.abs(closed[..., :3] - opened[..., :3]).max(-1) > DIFF) & solid
    if not lids.any():
        return None
    ys, xs = np.nonzero(lids)
    width, height = int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
    m = max(width, height) // 2
    y0, x0 = max(0, int(ys.min()) - m), max(0, int(xs.min()) - m)
    crop = np.s_[y0:int(ys.max()) + m + 1, x0:int(xs.max()) + m + 1]
    new, one, shown, lids, solid = (a[crop].astype(np.float32) if a.ndim == 3 else a[crop]
                                    for a in (face[..., :3], opened[..., :3], closed[..., :3], lids, solid))
    apart = new - shown
    out = np.zeros((*lids.shape, 4), np.float32)
    eyes = _eyes(lids, max(2, round(JOIN * width)))
    skin = np.percentile(shown[lids], 60, axis=0)
    line = lids & (np.abs(shown - skin).max(-1) > DIFF)
    bare = solid & (np.abs(shown - skin).max(-1) < SKIN)
    regions = [_hull(eye) for eye in eyes]
    for _ in range(2):                               # the new eyes are found beside a blush, the blush beside the eyes
        tone = _tone(apart, bare & ~_grow(np.logical_or.reduce(regions), max(3, width // 30)), m)
        off = np.where(solid, np.abs(apart - tone).max(-1), 0)
        other = off > DIFF
        own = [_own(eye, other, off > STRONG, line) for eye in eyes]
        regions = [_hull(o) for o in own]
    for eye, taken, region in zip(eyes, own, regions):
        if taken.sum() > SHUT * eye.sum():
            alpha, _ = _feather(_grow(region, 1), max(2, round(SOFT * (int(np.ptp(np.nonzero(eye)[0])) + 1))))
            out[..., 3] = np.maximum(out[..., 3], alpha * (solid & ~_grow(other & ~taken, 1)))
    if out[..., 3].max() < .5:
        return None
    keep = (np.abs(apart).max(-1) <= SAME)[..., None]
    out[..., :3] = np.where(keep, new, np.clip(shown + tone, 0, 255))
    out[..., 3] *= 255
    whole = np.zeros((*face.shape[:2], 4), np.float32)
    whole[crop] = out
    return whole


def _eyes(lids: np.ndarray, join: int) -> list[np.ndarray]:
    """What the official blink changes, eye by eye."""
    labels, n = _label(_grow(lids, join))
    size = np.bincount(labels[lids], minlength=n + 1)
    return [lids & (labels == i) for i in range(1, n + 1) if size[i] >= SMALL * size.max()]


def _own(eye: np.ndarray, other: np.ndarray, strong: np.ndarray, line: np.ndarray) -> np.ndarray:
    """What gives way to the closed eye, where the official one opens: the lines of the official closed eye (`line`), the
    new eye, which is the broad piece among all that differs strongly, and its lashes and folds, the small pieces close
    to it. What goes on past them is a brow, a strand or a shade, and stays."""
    height = int(np.ptp(np.nonzero(eye)[0])) + 1
    near = other & _grow(eye, max(2, round(REACH * height)))
    r = max(1, round(THIN * height))
    pieces, _ = _label(_grow(_shrink(near & strong, r), r) & near & strong)
    broad = near & _grow(np.isin(pieces, np.unique(pieces[eye & (pieces > 0)])), 2)
    own = broad | (line & near & eye)
    # a lash may lie in a shade that stays, and the white of an eye is but another shade beside light skin
    for part, most in ((near & ~own & strong, 0), (near & ~own & ~strong, .5)):
        pieces, n = _label(part)
        beyond = np.bincount(pieces[~_grow(_hull(own), max(2, round(LASH * height)))], minlength=n + 1)
        own = own | (part & (beyond <= most * np.bincount(pieces.ravel(), minlength=n + 1))[pieces])
    return own


def _hull(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    ys, xs = np.nonzero(mask)
    corners = np.concatenate([np.stack([xs + dx, ys + dy], -1) for dx in (0, 1) for dy in (0, 1)])
    return rasterize([_convex_hull(corners)], mask.shape)


def _tone(apart: np.ndarray, where: np.ndarray, reach: int) -> np.ndarray:
    """How much the new skin differs in colour (a blush, a shadow), read `where` neither picture shows an eye."""
    calm = np.stack([np.asarray(Image.fromarray(np.uint8(np.clip(apart[..., c] / 2 + 128, 0, 255)))
                                .filter(ImageFilter.MedianFilter(7)), np.float32) * 2 - 256 for c in range(3)], -1)
    total, weight = np.zeros(apart.shape, np.float32), np.full((*where.shape, 1), 1e-6, np.float32)
    for r, share in ((max(1, reach // 12), 1.), (max(1, reach // 4), .02)):
        total += share * _blur(calm * where[..., None], r)
        weight += share * _blur(where[..., None].astype(np.float32), r)
    return total / weight
