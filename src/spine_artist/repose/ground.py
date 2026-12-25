"""The room finished where she and her old things hid it. Nobody was ever to look there, and whoever painted it knew: a map on the
floor breaks off under the coat that lies on it, a sofa has a hole where she sits. In other clothes or in another pose that is seen.

``broken``  finds such places, ``asked`` makes the picture in which a model paints the room without her there, once for a scene
``fallen``  is one more: her old shadow, where it is painted into the room itself
``taken``   takes from that drawing what the rig lacks
``laid``    is the scene with it, as if it were the rig's own paint; ``sheets`` are the parts a plan holds for that"""

from __future__ import annotations

import copy
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import outfit
from . import place as placing
from . import show as showing
from .binding import Moments, border
from .masks import among, around, blobs, closed, far, grow, opened, soft, wear
from .plan import Part, _part
from .scene import Piece, Scene, as_image, flat, owners, uncovered
from .steps import _drawing, _grey

SHORT = 100         # px: a shorter rim that nobody ever saw is no break
SMALL = 400         # px: a smaller place is none either
SEEN = .3           # so much of a pixel says that it was in sight
FIRM = .9           # what covers less has a soft end, as a shadow has
THIN = .2           # a piece with a smaller share of firm paint is a shadow or a glass
MEETS = .1          # so much of a hole's rim makes a piece one that it ends at
NEAR = 3            # px from what was in sight that say nothing
CUT = 3             # px: an end so near to the border of the piece's own mesh was cut off there
SEAM = 12           # px of the rig's own paint round such a place that may be drawn anew with it...
BEYOND = 28         # ...and where nobody saw that either: a map's torn edge needs room
UNLIKE = 26.        # levels: so far off the rig's paint is another
FADE = 6            # px over which the drawn paint and the rig's run into each other
LEVEL = .3          # how far over the piece it finishes a sheet lies
GREY = 128          # what a model is shown where it is to paint
MARGIN = 220        # px of the room round that
BLANK, PAINTED = 16, .1     # levels: what is so near to that grey is not painted yet, and so much of a place may be left so
LIES_ON = .15       # a piece with a smaller share of a shadow is not what that lies on
FALLEN = .3         # so much of a shade on the floor lies where she was when it is her shadow
STEP, FAR, LIGHTER = 4, 48, 1.5     # px by px such a shadow goes on, so far at most, while the floor gets lighter by as many levels
RIM, JUMP = 4, 20.          # px on either side of an old break, and levels: paint that differs by more there still breaks off
NAME = 'Room_drawn_'        # (rigs have pieces called Room_01 of their own)


@dataclass
class Broken:
    """Where pieces of the room break off."""

    picture: np.ndarray                 # the room without her as the rig has it
    hidden: np.ndarray                  # where she or her old things hid it
    goes_on: dict[int, np.ndarray] = field(default_factory=dict)       # where a piece, by its number in the draw order, would go on
    slots: dict[int, str] = field(default_factory=dict)
    shows: dict[int, np.ndarray] = field(default_factory=dict)         # and where it shows now

    @property
    def spot(self) -> np.ndarray:
        return np.any([self.hidden & False, *self.goes_on.values()], axis=0)

    @property
    def free(self) -> np.ndarray:
        """What a model may paint anew."""
        spot = self.spot
        return grow(spot, SEAM) | grow(spot, BEYOND) & self.hidden

    def jumps(self, drawn: np.ndarray) -> float:
        """Along how much of the breaks the paint of a drawing is another on either side: a map that goes on has none there, and one
        that got a patch has. (Blossoms before the sky always have.)"""
        off = [np.zeros(1)]
        for i, spot in self.goes_on.items():
            to_piece, to_spot = far(self.shows[i]), far(spot)
            sides, share = [], []
            for side in (spot & (to_piece > RIM) & (to_piece < 3 * RIM), self.shows[i] & (to_spot > RIM) & (to_spot < 3 * RIM)):
                share.append(soft(side, RIM + 1))
                sides.append(soft(drawn * side[..., None], RIM + 1) / np.maximum(share[-1], 1e-3)[..., None])
            rim = spot & (to_piece < 2) & (np.minimum(*share) > .05)
            off.append(np.abs(sides[0] - sides[1]).max(-1)[rim])
        return float((np.concatenate(off) > JUMP).mean())


def broken(scene: Scene, away, before: Path | None = None, shade: np.ndarray | None = None) -> Broken:
    """Where a piece of the room was cut off, at an end that nobody ever saw, and something farther back shows beyond it now: as far
    as the piece would reach if its ends in sight were joined.

    Args:
        away: The pieces of her, of her old things and of what goes with them.
        before: The folder `taken` wrote for the scene as it is `laid`: what was painted then is not asked for again.
        shade: Where a segmenter saw a shadow on the floor.
    """
    away, everything = set(away), scene.everything
    pieces = scene.pieces((), everything)
    was = {piece.index: grow(piece.whole(piece.seen > SEEN), NEAR) for piece in pieces if piece.slot not in away}
    rooms = scene.pieces(away, everything)
    if not rooms:       # (nothing of a room behind her: nothing breaks off)
        return Broken(np.full(scene.size + (3,), float(GREY), np.float32), np.zeros(scene.size, bool))
    own = owners(rooms)
    left, top, right, bottom = scene.painted()
    inside = np.zeros(scene.size, bool)
    inside[top:bottom, left:right] = True
    hidden = inside & np.any([own < -1] + [piece.whole(piece.alpha > .5) for piece in pieces if piece.slot in away], axis=0)
    if before:
        hidden &= ~grow(_done(before), SEAM)
    out = Broken(flat(rooms), hidden)
    for i, piece in enumerate(rooms):
        body = piece.body()
        end = body & ~wear(body, 1) & hidden & ~was[piece.index] & (own == i)
        if end.sum() < SHORT:
            continue
        end &= _cut(scene, piece)
        end &= grow(piece.whole(piece.alpha > FIRM), NEAR) & grow((own < i) & ~body, 2)
        labels, stats = blobs(grow(end, 2))
        long = np.bincount(labels[end], minlength=len(stats))
        end &= among(labels, [n for n in range(1, len(stats)) if long[n] >= SHORT])
        if not end.any():
            continue
        whole, reach = blobs(body)[0], np.zeros(scene.size, np.uint8)
        for n in np.unique(whole[end]):
            cv2.fillConvexPoly(reach, cv2.convexHull(np.argwhere(whole == n)[:, ::-1].astype(np.int32)), 1)
        labels, stats = blobs(opened(hidden & (own < i) & ~body & (reach > 0), 3))
        touch = np.bincount(labels[grow(end, 8)], minlength=len(stats))
        spot = among(labels, [n for n in range(1, len(stats)) if touch[n] and stats[n, 4] > SMALL])
        if spot.any():
            out.goes_on[piece.index], out.slots[piece.index] = closed(spot, 3) & hidden, piece.slot
            out.shows[piece.index] = body & (own == i)
    # (and where the rig has nothing at all: that belongs to what lies farthest back beside it, all else is in front of it)
    labels, stats = blobs(opened(hidden & (uncovered(rooms) > .5) & ~out.spot, 3))
    for n in range(1, len(stats)):
        hole = labels == n
        beside = own[grow(hole, 4)]
        if stats[n, 4] <= SMALL or not (beside >= 0).any():
            continue
        shares = np.bincount(beside[beside >= 0])
        i = int(np.argmax(shares > MEETS * shares.sum()))
        at = rooms[i].index
        out.goes_on[at] = out.goes_on.get(at, hidden & False) | closed(hole, 3) & hidden
        out.slots[at], out.shows[at] = rooms[i].slot, rooms[i].body() & (own == i)
    if shade is not None and (old := fallen(out.picture, hidden, shade & inside) & ~out.spot).any():
        whose = np.bincount(own[old & (own >= 0)], minlength=1)
        for i in np.flatnonzero(whose > LIES_ON * whose.sum()).tolist():     # (a thing that stands in the shadow is none of the floor)
            at = rooms[i].index
            out.goes_on[at] = out.goes_on.get(at, hidden & False) | old & (own == i)
            out.slots[at], out.shows[at] = rooms[i].slot, rooms[i].body() & (own == i)
    if out.goes_on:     # (a shadow or a glass over it lies there again afterwards: drawn along it would be there twice)
        veils = {piece.index for piece in rooms if piece.index > min(out.goes_on) and _veils(piece, out.spot)}
        out.picture = flat([piece for piece in rooms if piece.index not in veils])
    return out


def fallen(picture: np.ndarray, hidden: np.ndarray, shade: np.ndarray) -> np.ndarray:
    """Her old shadow, painted into the room's own `picture`: of the `shade` a segmenter saw there what lies for a good part where she
    `hidden` it, and round that its soft edge, as far as the floor gets lighter outward."""
    labels, stats = blobs(closed(shade, STEP))
    lies = np.bincount(labels[hidden], minlength=len(stats))
    out, light = shade & False, soft(np.clip(picture, 0, 255).astype(np.float32).mean(-1), 2)
    for n in range(1, len(stats)):
        if stats[n, 4] <= SMALL or lies[n] <= FALLEN * stats[n, 4]:
            continue
        at = around(labels == n, FAR + STEP)
        spot = labels[at] == n
        away, reach = far(spot), STEP
        tone = np.median(light[at][spot & (far(~spot) <= STEP)])
        while reach < FAR:
            ring = (away > reach) & (away <= reach + STEP)
            lighter = np.median(light[at][ring]) if ring.any() else tone
            if lighter < tone + LIGHTER:
                break
            tone, reach = lighter, reach + STEP
        lies_ = away <= reach
        # (a segmenter leaves a hole here and there: where that is no lighter than the shadow it is of it)
        dark, lit = (float(np.median(light[at][where])) if where.any() else tone for where in (spot, (away > reach) & (away <= reach + STEP)))
        holes, sizes = blobs(~lies_)
        rim = {*np.unique(holes[[0, -1]]).tolist(), *np.unique(holes[:, [0, -1]]).tolist()}
        for hole in range(1, len(sizes)):
            if hole not in rim and (sizes[hole, 4] <= SMALL or np.median(light[at][holes == hole]) < (dark + lit) / 2):
                lies_ |= holes == hole
        out[at] |= lies_
    return out


def _cut(scene: Scene, piece: Piece) -> np.ndarray:
    """Where the paint of a piece reaches the border of its mesh as firm as it is: it was cut off there. What was painted whole has
    its outline within the mesh, however closely that follows it, and a gap in it, between the bars of a railing or in the back of
    a chair, is one that was meant."""
    out, layer = np.zeros(scene.size, np.uint8), scene.layers[piece.index]
    if 'screen' in layer:       # (a sheet laid on the scene has no mesh yet)
        corners = np.asarray(layer['screen'], np.float32).reshape(-1, 2) - scene.box[:2]
        points, which = np.unique(np.round(corners, 2), axis=0, return_inverse=True)
        sides = border(which.ravel()[np.asarray(scene.attachments[piece.index]['triangles']).reshape(-1, 3)])
        for start, end in np.rint((points[sides[:, :2]] - .5) * 16).astype(int):
            cv2.line(out, start.tolist(), end.tolist(), 1, 1, cv2.LINE_8, 4)
    return grow((out > 0) & grow(piece.whole(piece.alpha > FIRM), 1), CUT)


def _veils(piece, spot: np.ndarray) -> bool:
    """Whether a piece is thin all over, as a shadow is, and lies over a place."""
    paint = piece.alpha > .05
    return (piece.alpha > FIRM).sum() < THIN * paint.sum() and (piece.whole(paint) & spot).sum() > SMALL


def asked(scene: Scene, away, places: Broken, out: Path) -> dict:
    """Writes ``start.png``, the room without her with flat grey where it breaks off, and ``free.png``, how early each pixel of that
    is let go. Says where it lies, how large it is drawn, and what `taken` has to know."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    left, top, right, bottom = scene.painted()
    rows, cols = np.nonzero(places.spot)
    place = (max(left, int(cols.min()) - MARGIN), max(top, int(rows.min()) - MARGIN),
             min(right, int(cols.max()) + MARGIN), min(bottom, int(rows.max()) + MARGIN))
    size = showing.drawn_at(place, outfit.PIXELS)
    picture = np.where(places.spot[..., None], GREY, places.picture)
    as_image(showing.cut(picture, place)).resize(size, Image.LANCZOS).save(out / 'start.png')
    let_go = showing.cut(soft(places.free, 4), place).astype(np.float32)
    let_go = np.asarray(Image.fromarray(let_go).resize(size, Image.BILINEAR))
    _grey(placing.by_cells(let_go * (let_go > .1), let_go < .02)).save(out / 'free.png')
    return {'place': list(place), 'size': list(size), 'away': sorted(away), 'slots': sorted(set(places.slots.values()))}


def painted(places: Broken, given: dict, drawing: Path) -> tuple[np.ndarray, float]:
    """The scene without her with a drawing in it, and how much of what the drawing was to paint is grey still."""
    left, top, right, bottom = given['place']
    size = right - left, bottom - top
    picture = np.asarray(_drawing(drawing, given).convert('RGB').resize(size, Image.LANCZOS), np.float32)
    spot, out = showing.cut(wear(places.spot, 3), given['place']), places.picture.astype(np.float32)
    out[top:bottom, left:right] = picture
    left_so = (np.abs(picture[spot] - GREY).max(-1) < BLANK) & (np.ptp(picture[spot], axis=-1) < BLANK / 2)
    return out, float(left_so.mean()) if spot.any() else 0.


def taken(scene: Scene, away, places: Broken, drawn: np.ndarray, out: Path, before: Path | None = None) -> dict:
    """Writes what the drawing of the room has where the rig's breaks off, a sheet per place and piece, ``room.json`` and
    ``done.png``, all the places that were asked for. Where the drawing has nothing else than the rig, the rig's paint stays.

    Args:
        drawn: The scene without her with the drawing in it.
        before: The folder written for the scene as it is `laid`: what it holds comes first.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rooms, free = scene.pieces(set(away), scene.everything), places.free
    own, index = owners(rooms), np.array([piece.index for piece in rooms] + [-1])
    # (where the rig has nothing at all any paint is new)
    off = np.where(uncovered(rooms) > .5, 255, np.abs(soft(drawn, 2) - soft(places.picture, 2)).max(-1))
    labels, stats = blobs(places.spot)
    found, done = _told(before) if before else [], places.spot
    if before:
        done = done | _done(before)
        for one in found:
            shutil.copyfile(Path(before) / one['picture'], out / one['picture'])
    for n in range(1, len(stats)):
        spot = labels == n
        whose = _parted(places, spot)
        near = grow(spot, BEYOND) & free & (index[own] <= max(whose))
        parts, sizes = blobs(opened(near & (off > UNLIKE), 2))
        new = among(parts, [k for k in range(1, len(sizes)) if sizes[k, 4] > SMALL and (spot & (parts == k)).any()])
        if not new.any():
            continue
        # (one paint over all of the place: what happens to look like the rig's there would be an island in it)
        new = grow(closed(new | spot, 2 * FADE), FADE) & near
        # (what a model leaves as it was comes back a shade off: by one tone for all of the place, or a river would lend it to a road)
        beside = grow(new, SEAM) & ~grow(new, 1) & (off < UNLIKE / 2)
        look = drawn + (np.median((places.picture - drawn)[beside], axis=0) if beside.sum() > SHORT else 0)
        away_from = {i: far(place) for i, place in whose.items()}
        nearest = np.min(list(away_from.values()), axis=0)
        nearer = new & False
        for i in sorted(whose, reverse=True):       # (each goes on a little under the ones before it, in the same paint)
            mine = new & (away_from[i] <= nearest) & ~nearer
            nearer |= mine
            mine |= grow(mine, 2 * FADE) & nearer
            cover = soft(mine.astype(np.float32), FADE / 3) * grow(mine, FADE) * ((index[own] <= i) | nearer)
            at = around(cover > .01, 0)
            name = f'room-{len(found)}.png'
            Image.fromarray(np.uint8(np.clip(np.rint(np.dstack([look[..., :3], cover * 255])[at]), 0, 255)), 'RGBA').save(out / name)
            found.append({'picture': name, 'at': [int(at[1].start), int(at[0].start)], 'slot': places.slots[i], 'pixels': int(mine.sum())})
    Image.fromarray(np.uint8(done) * 255).save(out / 'done.png')
    (out / 'room.json').write_text(json.dumps(found), encoding='utf-8')
    return {'finished': found}


def _parted(places: Broken, spot: np.ndarray) -> dict[int, np.ndarray]:
    """Whose a place is, piece by piece: a shadow that lies between two of them falls only on the one behind it. What would be a scrap
    goes with the rest."""
    left, out = spot.copy(), {}
    pieces = sorted(i for i, mask in places.goes_on.items() if (mask & spot).any())
    for i in reversed(pieces):
        mine = places.goes_on[i] & left
        if mine.sum() > SMALL:
            out[i], left = mine, left & ~mine
    if not out:
        return {pieces[0]: spot}
    back = min(out)
    out[back] = out[back] | left
    return out


def _told(folder: Path) -> list[dict]:
    return json.loads((Path(folder) / 'room.json').read_text(encoding='utf-8'))


def _done(folder: Path) -> np.ndarray:
    return np.asarray(Image.open(Path(folder) / 'done.png')) > 127


def _read(scene: Scene, folder: Path) -> list[tuple[str, int, str, list[int], np.ndarray]]:
    """What `taken` wrote and the rig has not: one that was made with it has the sheets as pieces of its own. Each with its name, the
    number of the piece it finishes, that one's slot, where it lies and its paint."""
    numbers = {attachment['slot']: n for n, attachment in enumerate(scene.attachments)}
    named = [(f'{NAME}{n}', one) for n, one in enumerate(_told(folder))]
    return [(name, numbers[one['slot']], one['slot'], one['at'], np.asarray(Image.open(Path(folder) / one['picture']).convert('RGBA')))
            for name, one in named if one['slot'] in numbers and name not in numbers]


def laid(scene: Scene, folder: Path) -> Scene:
    """The scene with what `taken` wrote as paint of the pieces it finishes."""
    out = copy.copy(scene)
    out.layers = list(scene.layers)
    for _, index, _, at, sheet in _read(scene, folder):
        layer, x, y = out.layers[index], at[0] + scene.box[0], at[1] + scene.box[1]
        y0, y1, x0, x1 = layer['box']
        box = min(y0, y), max(y1, y + sheet.shape[0]), min(x0, x), max(x1, x + sheet.shape[1])
        sample = np.zeros((box[1] - box[0], box[3] - box[2], 4), np.float32)
        sample[y0 - box[0]:y1 - box[0], x0 - box[2]:x1 - box[2]] = layer['sample']
        at = slice(y - box[0], y - box[0] + sheet.shape[0]), slice(x - box[2], x - box[2] + sheet.shape[1])
        cover = sheet[..., 3:] / np.float32(255)
        sample[at] = sample[at] * (1 - cover) + np.dstack([sheet[..., :3] / np.float32(255) * cover, cover])
        out.layers[index] = layer | {'box': box, 'sample': sample}
    return out


def sheets(scene: Scene, moments: Moments, folder: Path) -> list[Part]:
    """The parts of a plan that paint it."""
    out = []
    for name, index, slot, (x, y), sheet in _read(scene, folder):
        whole = np.zeros(scene.size + (4,), np.uint8)
        whole[y:y + sheet.shape[0], x:x + sheet.shape[1]] = sheet
        out.append(_part(name, index + LEVEL, whole, whole[..., 3] > 0,
                         lambda points, slot=slot: moments.as_on(slot, points), ('finishes', slot)))
    return out
