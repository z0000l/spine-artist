"""The rest scene of a rig, taken apart: what each slot paints in the still and how much of it is in sight.

A `place` is a rectangle of the still (left, top, right, bottom); masks and pictures of a place have its size. Slots that
only light the scene or tint it (`pose.effects`, but for `Scene.painted_lights`) are left out everywhere: the drawing is
made without them, and the rig puts them over it again.

A scene's room may be made of skeletons of its own beside hers. The game draws them behind hers, at the same place; here
they are one picture at the far back of the scene (`BEHIND`), which an edit never changes."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from .. import edit, pose
from ..composite import Composite, compose

EMPTY = 128.    # the grey a still's empty ground is shown as
ROOMED = .7     # where less than this share of what the camera shows is painted, no room is drawn behind her
PAINT = .005    # a slot named as a light that alone covers this share of the still is paint of the room, not a light
BEHIND = '~'    # the slot of what lies behind all of a rig, a room's own skeletons (no word is in it, so no rule of names takes it)

Place = tuple[int, int, int, int]


@dataclass
class Piece:
    """What one slot paints in a place."""

    index: int              # where it is in the draw order: its number among the composite's attachments
    slot: str
    at: tuple[slice, slice]     # the part of the place it is drawn in
    sample: np.ndarray      # its paint there, premultiplied RGBA from 0 to 1
    seen: np.ndarray        # how much of the picture there is this paint, 0 to 1
    shape: tuple[int, int]

    @property
    def alpha(self) -> np.ndarray:
        return self.sample[..., 3]

    def whole(self, values: np.ndarray) -> np.ndarray:
        """Values of its own part as a picture of the place, 0 elsewhere."""
        out = np.zeros(self.shape + values.shape[2:], values.dtype)
        out[self.at] = values
        return out

    def body(self) -> np.ndarray:
        """Where it covers what lies under it."""
        return self.whole(self.alpha > .5)


class Scene:
    """A rig in the pose of its still."""

    behind = 0      # how many attachments at the back of the draw order are none of the rig's: 1 with `BEHIND`

    def __init__(self, reference: Path, official: Path, keep: Path | None = None):
        """
        Args:
            reference: The folder of the skeleton, the atlas and the pages.
            official: The folder of the still and its ``posed.json``.
            keep: A folder the composite is kept in between calls.
        """
        self.info = json.loads((Path(official) / 'posed.json').read_text(encoding='utf-8'))
        self.composite, self.skel, self.atlas, self.box, self.figure = edit._posed_scene(
            Path(reference), self.info['skeleton'], self.info['animation'], self.info['time'], keep, edit._view(self.info))
        if room := _room_picture(Path(reference), self.skel, self.info, self.composite):
            self.composite, self.behind = _with_behind(self.composite, room), 1
        self.attachments = self.composite.geometry['attachments']
        self.lights = pose.effects(self.attachments)
        self.layers = self.composite.layers
        self.size = (self.box[3] - self.box[1], self.box[2] - self.box[0])
        self.lights -= self.painted_lights()
        self.lifted: set[str] = set()

    def painted_lights(self) -> set[str]:
        """Of the slots whose names make them lights, those that paint the room: drawn as paint is, and firm where nothing of
        the rig lies behind, so that there would be a hole without them. A wall may be called an effect of the background."""
        under, out = np.zeros(self.size, bool), set()
        for attachment, layer in zip(self.attachments, self.layers):
            y0, y1, x0, x1 = layer['box']
            top, left = max(y0, self.box[1]), max(x0, self.box[0])
            bottom, right = max(min(y1, self.box[3]), top), max(min(x1, self.box[2]), left)
            alpha = layer['sample'][top - y0:bottom - y0, left - x0:right - x0, 3]
            at = slice(top - self.box[1], bottom - self.box[1]), slice(left - self.box[0], right - self.box[0])
            if attachment['blend'] != 0:
                continue
            if attachment['slot'] in self.lights:
                if ((alpha > .9) & ~under[at]).sum() <= PAINT * under.size:
                    continue
                out.add(attachment['slot'])
            under[at] |= alpha > .5
        return out

    def lifting(self, slots) -> Scene:
        """The same scene with `slots` lifted off it: what lies over a thing that is to be drawn whole, and is over it again
        as soon as the rig shows it."""
        out = copy.copy(self)
        out.lifted = self.lifted | set(slots)
        return out

    def painted_from(self, pages: dict[str, Image.Image], slots) -> Scene:
        """The same scene with `slots` painted from other pages, those of `pages`."""
        numbers = [n for n, a in enumerate(self.attachments) if a['slot'] in slots]
        if not numbers or not pages:
            return self
        c = self.composite
        new = compose(c.geometry | {'attachments': [self.attachments[n] for n in numbers]}, c.pages | pages, density=c.density,
                      frame=c.frame)
        out = copy.copy(self)
        out.layers = list(self.layers)
        for n, layer in zip(numbers, new.layers):
            out.layers[n] = layer
        return out

    @property
    def everything(self) -> Place:
        return 0, 0, self.size[1], self.size[0]

    @property
    def window(self) -> Place:
        """The part of the still the game's camera is at; all of it for a rig that lies elsewhere."""
        c = self.composite
        k = c.density * c.geometry['textureDensity']
        left, top = c.frame[0] + self.box[0] / k, c.frame[3] - self.box[1] / k
        x0, x1 = (min(max(round((x - left) * k), 0), self.size[1]) for x in (pose.CAMERA[0], pose.CAMERA[2]))
        y0, y1 = (min(max(round((top - y) * k), 0), self.size[0]) for y in (pose.CAMERA[3], pose.CAMERA[1]))
        return (x0, y0, x1, y1) if x1 - x0 >= 64 and y1 - y0 >= 64 else self.everything

    def _drawn(self, place: Place):
        """The slots that paint something in the place, from the back: number, slot, where in the place, sample."""
        left, top = self.box[0] + place[0], self.box[1] + place[1]
        right, bottom = self.box[0] + place[2], self.box[1] + place[3]
        for index, (attachment, layer) in enumerate(zip(self.attachments, self.layers)):
            slot = attachment['slot']
            if attachment['blend'] != 0 or slot in self.lights or slot in self.lifted:
                continue
            y0, y1, x0, x1 = layer['box']
            ys, ye, xs, xe = max(y0, top), min(y1, bottom), max(x0, left), min(x1, right)
            if ye <= ys or xe <= xs:
                continue
            yield (index, slot, (slice(ys - top, ye - top), slice(xs - left, xe - left)),
                   layer['sample'][ys - y0:ye - y0, xs - x0:xe - x0])

    def pieces(self, away, place: Place) -> list[Piece]:
        """What the slots but `away` paint in the place, from the back to the front."""
        shape = (place[3] - place[1], place[2] - place[0])
        clear = np.ones(shape, np.float32)
        out = []
        for index, slot, at, sample in reversed([d for d in self._drawn(place) if d[1] not in away]):
            out.append(Piece(index, slot, at, sample, sample[..., 3] * clear[at], shape))
            clear[at] *= 1 - sample[..., 3]
        return out[::-1]

    def picture(self, away=(), place: Place | None = None) -> np.ndarray:
        """The scene without the slots `away`: RGB from 0 to 255."""
        place = place or self.everything
        out = np.full((place[3] - place[1], place[2] - place[0], 3), EMPTY, np.float32)
        for _, slot, at, sample in self._drawn(place):
            if slot not in away:
                out[at] = out[at] * (1 - sample[..., 3:]) + sample[..., :3] * 255
        return out

    def painted(self) -> Place:
        """The part of the still the room at the camera fills: a turned room leaves empty corners."""
        shown = np.abs(self.picture() - EMPTY).max(-1) > 2
        left, top, right, bottom = self.window
        if shown[top:bottom, left:right].mean() < ROOMED:
            return self.window
        x0, x1 = _run(shown[top:bottom].mean(0) > .5, left, right)
        y0, y1 = _run(shown[:, left:right].mean(1) > .5, top, bottom)
        return x0, y0, x1, y1


def _room_picture(folder: Path, hers: Path, info: dict, c: Composite) -> Image.Image | None:
    """What the other skeletons of `folder` show at the still's moment, seen as her composite `c` is; None when there is
    nothing of them. A skeleton with an idle is part of the room: what only plays as the scene opens has none, and one
    without an atlas of its own is not drawn by the game."""
    attachments, specs, pages, density = [], [], {}, None
    for skel in sorted(folder.iterdir(), key=lambda p: p.name):     # (paths sort ignoring case on Windows)
        atlas = skel.with_suffix('.atlas')
        if skel.suffix not in ('.skel', '.json') or skel.name == hers.name or not atlas.is_file():
            continue
        lengths = pose.frames(skel, atlas, [{'name': 'probe', 'tracks': []}])['animations']
        idle = pose.idle_name(lengths, None)
        if not idle:
            continue
        animation = info['animation'] if info['animation'] in lengths else idle
        geometry, more = edit._geometry(folder, skel, atlas, animation, info['time'])
        attachments += geometry['attachments']
        specs += geometry['pages']
        pages |= more
        density = c.density * c.geometry['textureDensity']
    if not attachments:
        return None
    geometry = {'textureDensity': 1., 'attachments': attachments, 'pages': specs}
    return compose(geometry, pages, density=density, frame=c.frame, inverse=False).image


def _with_behind(c: Composite, picture: Image.Image) -> Composite:
    """The composite with a picture of its whole frame behind it, as one more attachment at the back of the draw order."""
    scale = c.density * c.geometry['textureDensity']
    left, top, (width, height) = c.frame[0], c.frame[3], picture.size
    right, bottom = left + width / scale, top - height / scale
    sheet = {'slot': BEHIND, 'blend': 0, 'region': {'page': BEHIND}, 'uvs': [0, 0, 1, 0, 1, 1, 0, 1],
             'vertices': [left, top, right, top, right, bottom, left, bottom], 'triangles': [0, 1, 2, 0, 2, 3]}
    spec = {'name': BEHIND, 'width': width, 'height': height, 'pma': False}
    geometry = c.geometry | {'attachments': [sheet], 'pages': [spec]}
    one = compose(geometry, {BEHIND: picture}, density=c.density, frame=c.frame)
    geometry = c.geometry | {'attachments': [sheet, *c.geometry['attachments']], 'pages': [*c.geometry['pages'], spec]}
    return replace(c, geometry=geometry, pages=c.pages | {BEHIND: picture}, layers=[*one.layers, *c.layers],
                   inverse=[*one.inverse, *c.inverse])


def _run(full: np.ndarray, start: int, end: int) -> tuple[int, int]:
    """The unbroken stretch of `full` that has the most of start to end, or that itself when none has any."""
    edges = np.flatnonzero(np.diff(np.r_[0, full.astype(np.int8), 0]))
    shares = [(min(int(b), end) - max(int(a), start), int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
    share, a, b = max(shares, default=(0, start, end))
    return (a, b) if share > 0 else (start, end)


def owners(pieces: list[Piece]) -> np.ndarray:
    """Which piece shows at each pixel, by its number in `pieces`; -1 where none does."""
    shape = pieces[0].shape
    own, most = np.full(shape, -1, np.int32), np.full(shape, .5, np.float32)
    for i, piece in enumerate(pieces):
        more = piece.seen > most[piece.at]
        own[piece.at][more] = i
        most[piece.at][more] = piece.seen[more]
    return own


def solid(pieces: list[Piece], size: tuple[int, int]) -> np.ndarray:
    """The highest piece that hides what lies behind it, for every pixel: a veil or a drop of water is none."""
    own = np.full(size, -1, np.int32)
    for i, piece in enumerate(pieces):
        own[piece.whole(piece.alpha) > .9] = i
    return own


def uncovered(pieces: list[Piece]) -> np.ndarray:
    """How much of each pixel no piece covers, from 0 to 1."""
    clear = np.ones(pieces[0].shape, np.float32)
    for piece in pieces:
        clear[piece.at] *= 1 - piece.alpha
    return clear


def flat(pieces: list[Piece]) -> np.ndarray:
    """What the pieces show together, RGB from 0 to 255."""
    out = np.full(pieces[0].shape + (3,), EMPTY / 255, np.float32)
    for piece in pieces:
        out[piece.at] = out[piece.at] * (1 - piece.sample[..., 3:]) + piece.sample[..., :3]
    return out * 255


def behind(pieces: list[Piece], deep: int = 3) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The scene with the uppermost one, two, .. `deep` opaque pieces away at every pixel, and per depth which piece that
    took away: what a drawing shows where it took official paint away."""
    shape = pieces[0].shape
    front = np.full(shape + (3,), EMPTY, np.float32)
    under = [front.copy() for _ in range(deep)]
    top = [np.full(shape, -1, np.int32) for _ in range(deep)]
    for i, piece in enumerate(pieces):
        solid = piece.alpha > .5
        for k in reversed(range(1, deep)):
            under[k][piece.at][solid] = under[k - 1][piece.at][solid]
            top[k][piece.at][solid] = top[k - 1][piece.at][solid]
        under[0][piece.at][solid] = front[piece.at][solid]
        top[0][piece.at][solid] = i
        front[piece.at] = front[piece.at] * (1 - piece.alpha[..., None]) + piece.sample[..., :3] * 255
    return under, top


def as_image(picture: np.ndarray) -> Image.Image:
    return Image.fromarray(np.uint8(np.clip(np.rint(picture), 0, 255)))
