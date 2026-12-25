"""Where the large drawing of a new limb may be made, read off a small free one.

The small drawing says where the new limb goes; nothing else of it is kept but that. The large one is drawn on the scene
without the old limb. Its weights say how freely: 1 is drawn from nothing, 0 stays the picture, and a place between stays the
picture until the drawing's noise has come down to it. Round the new limb the small drawing is the start, so that the pose
stays and every line is drawn anew."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .masks import blobs, deep, far, grow, opened, soft, step, wear
from .scene import Place, as_image
from .show import Views, cut, drawn_at

START = .85         # the noise the large drawing takes the small one over at: at .9 a hand may lose a finger, at .8 the lines are rough
FINISH = .45        # and at which it may finish what lay under the old limb
PIXELS = 1_000_000  # how large the large drawing is
CELL = 16       # px of a drawing that the model lets go as one
LAST = .42          # the noise the model's last step starts at: what is let go later than this is not drawn at all
LATE = .75          # what lies right beside a place that is let go is let go for the last steps, to meet it
CHANGED = 20        # a colour this far (of 255) from both stills' is new paint
NEW = .4            # a mask's piece is the new limb when at least this share of it is new paint
LEAST = 400         # px: smaller pieces of a mask say nothing
ROOM = 200          # px, and .35 of the limb's own size, that the place of the large drawing leaves round it


@dataclass
class Draft:
    """A small drawing at its place in the still."""

    picture: np.ndarray             # the scene without the old limb, the drawing on its place
    new: np.ndarray                 # where the new limb is
    beside: np.ndarray              # what went with it: clothes that hang on it
    masks: dict[str, np.ndarray]    # the segmenter's masks, the size of the still


def in_still(picture: Image.Image | np.ndarray, place: Place, size: tuple[int, int]) -> np.ndarray:
    """A mask of a drawing, at the drawing's place in the still."""
    image = picture if isinstance(picture, Image.Image) else Image.fromarray(np.uint8(picture) * 255)
    out = np.zeros(size, bool)
    small = np.asarray(image.convert('L').resize((place[2] - place[0], place[3] - place[1]), Image.BILINEAR)) > 127
    out[place[1]:place[3], place[0]:place[2]] = small
    return out


def read(drawing: Image.Image, place: Place, views: Views, masks: dict[str, np.ndarray], words: list[str]) -> Draft:
    """What a small drawing put in.

    Args:
        drawing: The drawing of `place`.
        masks: The segmenter's masks in it, the size of the still (`in_still`).
        words: Those of them that name the limb and what it wears.
    """
    picture = views.without.copy()
    size = (place[2] - place[0], place[3] - place[1])
    picture[place[1]:place[3], place[0]:place[2]] = np.asarray(drawing.convert('RGB').resize(size, Image.LANCZOS), np.float32)
    calm = soft(picture, 3)
    from_before, from_without = (np.abs(calm - soft(p, 3)).max(-1) for p in (views.before, views.without))
    changed = np.minimum(from_before, from_without) > CHANGED
    new, left = np.zeros(changed.shape, bool), np.zeros(changed.shape, bool)
    for word in words:
        if word not in masks:
            continue
        labels, stats = blobs(masks[word])
        for i in range(1, len(stats)):
            if stats[i, 4] > LEAST:
                piece = labels == i
                if changed[piece].mean() > NEW:
                    new |= piece
                else:
                    left |= piece
    beside = np.zeros(changed.shape, bool)
    if new.any():
        # clothes that hang on the limb and were drawn anew beside it (a jacket's flap), not the old limb where it was left
        left &= from_before <= CHANGED
        other = (from_without > CHANGED) & ~grow(left, 10) & ~new & (far(new) < 1.2 * deep(new).max())
        labels, stats = blobs(opened(other, 5))
        for i in np.unique(labels[grow(new, 14)]):
            if i > 0 and stats[i, 4] > 1.5 * LEAST:
                beside |= labels == i
    return Draft(picture, new, beside, masks)


@dataclass
class Large:
    """What the large drawing is made from."""

    place: Place
    size: tuple[int, int]       # the width and height it is drawn at
    start: Image.Image          # the scene without the old limb, the small drawing's limb on it
    weights: np.ndarray         # how freely each pixel is drawn, height by width of the drawing


def large(draft: Draft, views: Views, inside: Place, start: float = START, pixels: float = PIXELS) -> Large:
    """The place, the picture and the weights of the large drawing.

    Args:
        inside: The place of the small drawing: the large one never reaches out of it.
        start: The noise it takes the small one over at: the lower, the more of its pose and of its roughness stays.
    """
    new = draft.new | draft.beside
    away = far(new)
    half = float(deep(new).max())
    rows, cols = np.nonzero(new)
    old_rows, old_cols = np.nonzero(views.old)
    room = [max(ROOM, .35 * (cols.max() - cols.min())), max(ROOM, .35 * (rows.max() - rows.min()))]
    # the limb that is pointed at has to be in sight too
    place = (int(max(inside[0], min(cols.min() - room[0], old_cols.min() - 60))),
             int(max(inside[1], min(rows.min() - room[1], old_rows.min() - 60))),
             int(min(inside[2], max(cols.max() + room[0], old_cols.max() + 60))),
             int(min(inside[3], max(rows.max() + room[1], old_rows.max() + 60))))
    paste = step(1 - (away - 10) / 30)[..., None]
    picture = views.without * (1 - paste) + draft.picture * paste
    weights = start * step(1 - (away - (.5 * half + 24)) / 60)
    weights = np.maximum(weights, FINISH * step(1 - (far(views.old) - 8) / 30))
    if 'face' in draft.masks:   # the face stays as it is, but for what the limb comes near
        weights = np.minimum(weights, 1 - .55 * soft(draft.masks['face'], 8) * np.clip((away - 40) / 30, 0, 1))
    size = drawn_at(place, pixels)
    small = cv2.resize(cut(weights, place), size, interpolation=cv2.INTER_AREA).astype(np.float32)
    return Large(place, size, as_image(cut(picture, place)), np.minimum(small, 1))


def by_cells(weights: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """`weights` at a drawing's size, each of the model's cells let go as early as the earliest pixel in it, and the cells round
    those for the last steps, but for the ones that hold something of `keep` (her eyes, a mask of that size).

    A cell is drawn as one. Let go by its mean, one that lies half on what stays kept the old paint of its other half for most
    of the drawing, and that showed as a rim of crumbs along her hair and her hands. And one that is held to the end right
    beside another picture than the one it was read from is no paint to the model's decoder: it showed as a green dot."""
    rows, cols = weights.shape
    cells, kept = (a.reshape(rows // CELL, CELL, cols // CELL, CELL).max((1, 3)) for a in (weights, keep))
    drawn = cells > LAST
    cells = np.where(grow(drawn, 1) & ~drawn & ~kept, LATE, cells)
    return cells.astype(np.float32).repeat(CELL, 0).repeat(CELL, 1)


def drawn_where(weights: np.ndarray, size: tuple[int, int], less: int = 0) -> np.ndarray:
    """Where the model drew at all, 0 to 1 for each pixel of a place `size` large (width, height), over a few pixels.

    A cell that it was held at to the end is the picture; what its decoder makes of one between new ones is a smear or a green
    dot, and may reach `less` pixels out of it. `weights` are those it was given, the drawing's size."""
    rows, cols = weights.shape
    cells = weights.reshape(rows // CELL, CELL, cols // CELL, CELL)
    free = (cells.mean((1, 3)) > LAST) | (cells.max((1, 3)) >= 1)
    whole = free.repeat(CELL, 0).repeat(CELL, 1).astype(np.float32)
    whole = cv2.resize(whole, size, interpolation=cv2.INTER_LINEAR)
    return np.clip(soft(wear(whole > .5, less) if less else whole, 1.5), 0, 1)[..., None]


def back(drawing: Image.Image, made: Large, views: Views) -> np.ndarray:
    """The large drawing at its place in the still: the still's own pixels where the model was held to the picture."""
    return over(drawing, made, views.without)


def over(drawing: Image.Image, made: Large, scene: np.ndarray) -> np.ndarray:
    """The large drawing at its place in a picture of the scene, which stays where the model was held to it."""
    left, top, right, bottom = made.place
    size = (right - left, bottom - top)
    share = drawn_where(made.weights, size)
    drawn = np.asarray(drawing.convert('RGB').resize(size, Image.LANCZOS), np.float32)
    out = np.rint(scene)
    out[top:bottom, left:right] = out[top:bottom, left:right] * (1 - share) + drawn * share
    return np.rint(out)
