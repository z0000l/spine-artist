"""The pictures a drawing model is shown: the scene with the old limb pointed at, what that limb wears, and what is drawn on.

A model cannot see which limb is meant: a figure whose other arm shows looks whole to it. So the first picture is the old
scene with a red line round the limb; the second shows what it wears, alone on white. The drawing itself is made on the
scene without the limb, of which the model lets go only where the new one may come (`place`)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .limb import Limb
from .masks import among, blobs, closed, grow, soft
from .scene import Place, Scene, as_image

RED, BLUE = (255, 0, 0), (0, 60, 255)
ROOM = .6           # room round the old limb in a small drawing, as a share of its longer side: an arm may be held out any way
HELD = 6            # px round the other limbs that are held with them
SPECK, GAP = 400, 3000      # px: a piece of the limb smaller than this gets no line of its own, a gap in it neither


@dataclass
class Views:
    """The scene three ways, each the size of the still, without lights."""

    before: np.ndarray      # as it is
    without: np.ndarray     # without the old limb and its shadow: what is drawn on
    old: np.ndarray         # what the still shows of the old limb, with its outline


def shown(scene: Scene, slots, line: int = 4) -> np.ndarray:
    """What the still shows of some slots, with their outline (`line` px round them)."""
    out = np.zeros(scene.size, bool)
    for piece in scene.pieces((), scene.everything):
        if piece.slot in slots:
            out |= piece.whole(piece.seen > .5)
    out = closed(out, 2)
    return grow(out, line) if line else out


def views(scene: Scene, limb: Limb) -> Views:
    return Views(scene.picture(), limb.gone(scene).picture(limb.slots), shown(scene, limb.slots))


def outlined(picture: np.ndarray, limb: np.ndarray, colour=RED) -> np.ndarray:
    """A picture with a line round a limb in it: only round its outside, for lines inside it look like its drawing."""
    whole = closed(limb, 4)
    labels, stats = blobs(whole)
    whole = among(labels, [i for i in range(1, len(stats)) if stats[i, 4] > SPECK])
    labels, stats = blobs(~whole)
    whole = ~among(labels, [i for i in range(1, len(stats)) if stats[i, 4] > GAP])
    line = max(6, round(max(whole.shape) / 260))
    out = picture.copy()
    out[grow(whole, line) & ~whole] = colour
    return out


def garments(scene: Scene, limb: Limb) -> tuple[Image.Image, np.ndarray]:
    """The limb with everything it wears, whole, with the pieces of the trunk it joins, alone on white; and where they are."""
    keep = set(limb.shown) | set(limb.joins)
    others = {a['slot'] for a in scene.attachments} - keep
    place = scene.everything
    out = np.full(scene.size + (3,), 255., np.float32)
    cover = np.zeros(scene.size, np.float32)
    for piece in scene.pieces(others, place):
        out[piece.at] = out[piece.at] * (1 - piece.alpha[..., None]) + piece.sample[..., :3] * 255
        cover[piece.at] = np.maximum(cover[piece.at], piece.alpha)
    rows, cols = np.nonzero(cover > 0)
    at = slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1)
    return as_image(out[at]), cover[at] > .5


def frame(scene: Scene, limb: Limb, old: np.ndarray) -> Place:
    """What a small drawing shows: the figure and the old limb, with room for the limb held out any way, inside the painted
    scene (a room may be far wider than its figure)."""
    left, top, right, bottom = scene.painted()
    figure = limb.body
    rows, cols = np.nonzero(old)
    limb_box = cols.min(), rows.min(), cols.max() + 1, rows.max() + 1
    room = ROOM * max(limb_box[2] - limb_box[0], limb_box[3] - limb_box[1])
    return (int(max(left, min(figure[0], limb_box[0]) - room)), int(max(top, min(figure[1], limb_box[1]) - room)),
            int(min(right, max(figure[2], limb_box[2]) + room)), int(min(bottom, max(figure[3], limb_box[3]) + room)))


def side(old: np.ndarray, other: np.ndarray) -> str:
    """On which side of the picture the old limb lies, as seen from the other one of its kind (or the trunk): the words for a
    model that moved the wrong one."""
    if not old.any() or not other.any():
        return ''
    y, x = (float(a.mean() - b.mean()) for a, b in zip(np.nonzero(old), np.nonzero(other)))
    return ('left', 'right')[x > 0] if abs(x) >= abs(y) else ('upper', 'lower')[y > 0]


def free(others: np.ndarray) -> np.ndarray:
    """How far a small drawing is let go, 1 wholly, 0 not at all: everywhere but on the limbs nobody asked to move. A model
    that finds no room for the new pose where the limb hangs will raise the other arm instead when it may."""
    return 1 - soft(grow(others, HELD), HELD / 2)


def drawn_at(place: Place, pixels: float) -> tuple[int, int]:
    """The width and height a place is drawn at: about `pixels` of them, each side a multiple of 32."""
    width, height = place[2] - place[0], place[3] - place[1]
    scale = (pixels / (width * height)) ** .5
    return round(width * scale / 32) * 32, round(height * scale / 32) * 32


def cut(picture: np.ndarray, place: Place) -> np.ndarray:
    return picture[place[1]:place[3], place[0]:place[2]]
