"""Her hair finished where her old hat hid it. What lay under a hat or a flower was never to be seen, and whoever painted it
knew: a flat patch, strands cut off straight, no lines, a gap with the room in it. Without the hat that is seen. (What her old
clothes hid of her hair down her back is not asked for here: her new body covers it, or the large drawing goes on with it.)

``where``  finds what shows of her hair now that no moment of the official animation ever showed, and such gaps in it
``ask``    makes the close-up of her head in which a model finishes it, once for a scene
``take``   takes from that drawing the sheets that finish her hair (`roots.Mend`)"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import pose
from ..composite import _rasterize_attachment
from . import ground, outfit, roots
from . import show as showing
from .binding import Moments
from .masks import among, around, blobs, closed, far, grow, opened, soft, wear
from .place import CELL
from .scene import Scene, as_image, owners
from .steps import _grey

LOG = logging.getLogger(__name__)

PIXELS = 1_200_000      # how large the close-up of her head is drawn, at most...
LARGER = 2.5            # ...and so many times as large as in the still at most
AROUND = 1.             # by the size of her face: the margin of that close-up, on both sides together
SPECK = 2               # px: a thinner sliver of unseen paint is the rim of what was in sight
ENCLOSED = .5           # by the size of her face: a gap in her hair is looked for this far round the places
HAIRED = .25            # and so much of the rim of such a gap is hair of hers
DEEP = .3               # by that size: so far inside the shape of her new trunk nothing of her hair will show
UNLIKE = 10.            # levels: so far off the rig's paint what is drawn is another, and is laid
SAME = 30.              # ...and nearer than this both have the same finished paint, which tells the tone of the drawing
RING = 12               # px round a place in which that is told
TOLD = 48               # px round a place from which her hair has its tones, and a gap those of the room
TONE = 12.              # CIELAB: so near to one of those tones a paint is one of them
STRAY = 30              # px: a smaller shape of another tone is a line or the rim of one
MOSTLY = .8             # so much of what is drawn anew in one place has tones of her hair: then all of the place is laid
FOREIGN = 200           # px: else a shape of another tone from this size on is cut off, with what hangs on it
RIM = 3                 # px a sheet goes on softly beyond its place, and under the sheet of the next piece
BLEED = 4               # px its colours go on unseen: a renderer mixes the neighbours of an edge into it
PROMPT = (
    'A close-up of the head of an anime girl from a finished game illustration. Her hat and the ornaments in her hair are off, '
    'and where they were her hair was never drawn to the end: there are flat patches of one tone, strands cut off in straight '
    'edges, stray scribbles, missing lines and gaps where the background shows through her hair. Finish her hair in those '
    'places only. Let the strands run on naturally from the hair drawn round them, in the same direction and with the same '
    'colours, the same thin clean lines, the same crisp cel shading and the same light. Her head is bare: no hat, no ribbon, '
    'no clip, no flower and no other ornament of any kind, and no new lock that hangs down. Her face, the rest of her hair, '
    'the background beside her and everything else stay exactly as they are. No text.')


@dataclass
class Crown:
    """What of her hair and head was never in sight."""

    places: np.ndarray      # where her hair is to be finished
    hid: np.ndarray         # where what she wore on her head lay in the still
    face: np.ndarray        # which nothing is to touch


def where(scene: Scene, moments: Moments, figure: dict, bare, given: dict) -> Crown:
    """Where the paint of her hair shows now that what she wore on her head is gone, and no moment of the official animation
    shows it: under her hat or a flower, and in the mends that were led on there. And where the room shows there that was never
    in sight either, shut in all round by her hair and her head.

    Args:
        scene: The rig's own, with all of her hair.
        bare: The scene without all that goes (`whole.Bare`).
        given: What `whole.show` wrote.
    """
    none = np.zeros(scene.size, bool)
    hats = {*given['headwear'], *(slot for other in given.get('others') or () for slot in other['hats'])}
    everything = scene.pieces((), scene.everything)
    hid = np.any([none] + [piece.whole(piece.seen > ground.SEEN) for piece in everything if piece.slot in hats], axis=0)
    head_of = set(figure['slots']) | set(figure.get('head_slots', ()))
    rest = scene.pieces(bare.clothes.old | hats, scene.everything)
    own = owners(rest)
    # (her face where it shows: the whole head under her hair is painted too)
    face = np.isin(own, [i for i, piece in enumerate(rest) if piece.slot in head_of and outfit._of_her_face(piece.slot)
                         and 'shadow' not in piece.slot.lower()])
    left, top, right, bottom = scene.painted()
    inside = none.copy()
    inside[top:bottom, left:right] = True       # (beyond what the camera shows nobody ever looks)
    shown = bare.ahead if bare.hung is None else bare.ahead | bare.hung
    near, unseen = grow(hid, ground.SEAM) & inside & ~face, none.copy()
    for i, piece in enumerate(rest):
        if piece.slot not in head_of or not _hair(piece.slot):
            continue
        mine = (own == i) & near
        if piece.slot in given['front']:        # (a lock that was lifted and is not shown again is no paint of the picture)
            mine &= shown
        if mine.sum() > SPECK ** 2:
            unseen |= mine & ~_in_sight(scene, moments, piece.index, piece.slot, mine)
    for gap, i in _gaps(rest, own, head_of, near & ~shown, bare, given['head']['size'] if given.get('head') else 0.):
        unseen |= gap if i is None else gap & ~_in_sight(scene, moments, rest[i].index, rest[i].slot, gap)
    # (a mend is paint that nobody painted: it is as unseen as what it goes on from)
    mended = np.any([none] + [mend.mask(scene.size) for mend in bare.mends], axis=0)
    unseen = opened((unseen | mended & near) & ~_deep(bare, given['head']['size'] if given.get('head') else 0.), SPECK)
    labels, stats = blobs(unseen)
    places = among(labels, [n for n in range(1, len(stats)) if stats[n, 4] > ground.SMALL])
    return Crown(closed(places, ground.NEAR) & ~face, hid, face)


def _hair(slot: str) -> bool:
    """Whether a piece is by its name hair of hers, or the head it grows on."""
    words = set(pose._words(slot))
    return (outfit.hairy(slot) or 'head' in words) and not {'shadow', 'halo'} & words


def _deep(bare, size: float) -> np.ndarray:
    """Where the shape of her new trunk will hide her hair for certain: well inside it, not at its neck and shoulders."""
    return wear(bare.trunk & ~bare.ahead, max(ground.BEYOND, round(DEEP * size)))


def _gaps(rest: list, own: np.ndarray, head_of: set[str], near: np.ndarray, bare, size: float):
    """The room that shows in a gap that her hair and her head shut in all round: each piece of it there, by its number in
    `rest`, with where it shows, and None with where nothing is painted at all. Room that is open to what lies round her, under
    the cut end of her hair too, is not hers; what the edge of the picture cuts off does not open a gap."""
    hers = [i for i, piece in enumerate(rest) if piece.slot in head_of and 'halo' not in pose._words(piece.slot)]
    hair = np.isin(own, [i for i in hers if _hair(rest[i].slot)])
    solid = np.isin(own, hers) | bare.ahead
    deep = _deep(bare, size)
    if not size or not near.any():
        return
    at = around(near, max(ground.NEAR, round(ENCLOSED * size)))
    labels, stats = blobs(~closed(solid[at], ground.NEAR), 4)
    high, wide = labels.shape
    keep = []
    for n in range(1, len(stats)):
        x, y, across, down = stats[n, :4]
        # (a side of the window that is not the picture's own edge: what reaches it goes on outside)
        if (x == 0 and at[1].start > 0 or y == 0 and at[0].start > 0
                or x + across == wide and at[1].start + wide < near.shape[1] or y + down == high and at[0].start + high < near.shape[0]
                or stats[n, 4] > (2 * size) ** 2):
            continue
        here = around(labels == n, ground.NEAR + 3)
        rim = grow(labels[here] == n, ground.NEAR + 1) & ~(labels[here] == n)
        if (rim & hair[at][here]).sum() > HAIRED * rim.sum():
            keep.append(n)
    gap = solid & False
    gap[at] = among(labels, keep)
    gap &= near & ~deep
    for i in np.unique(own[gap]).tolist():
        yield gap & (own == i), None if i < 0 else i


def _in_sight(scene: Scene, moments: Moments, index: int, slot: str, mine: np.ndarray) -> np.ndarray:
    """Which of these pixels of a piece's paint show at one of the moments, past all that lies over the piece then."""
    rows, cols = np.nonzero(mine)
    points = moments.world(np.stack([cols, rows], 1) + .5, scene.everything)
    corners, shares = moments.corners(slot, points)
    rest = moments.vertices(moments.still, slot)
    geometry, pages = scene.composite.geometry, scene.composite.pages
    specs = {page['name']: page for page in geometry['pages']}
    stills = {a['slot']: a for a in scene.attachments}
    textures, seen = {}, np.zeros(len(rows), bool)
    for frame in moments.frames.values():
        at = moments.vertices(frame, slot)
        if at is None or len(at) != len(rest):
            continue
        spot = moments.pixels((at[corners] * shares[..., None]).sum(1), (0, 0))
        left, top = np.floor(spot.min(0)).astype(int) - 1
        right, bottom = np.ceil(spot.max(0)).astype(int) + 2
        x, y = moments.world(np.array([[left, top]], float), (0, 0))[0]
        clear = np.ones((bottom - top, right - left), np.float32)
        order = frame['order']
        for other in order[order.index(slot) + 1:]:
            shows, still = frame['slots'].get(other), stills.get(other)
            look = frame.get('looks', {}).get(other)
            if shows is None or other in scene.lights:
                continue
            if look is None:
                if still is None or len(shows['vertices']) != len(still['vertices']):
                    continue
                look = still | {'vertices': shows['vertices']}
            if look['blend'] != 0:
                continue
            page = look['region']['page']
            box, sample, *_ = _rasterize_attachment(look, specs[page], pages[page], textures, x, y, moments.scale,
                                                    right - left, bottom - top)
            if box is not None:
                clear[box[1]:box[3], box[0]:box[2]] *= 1 - sample[..., 3]
        inside = np.clip(spot.astype(int) - (left, top), 0, (right - left - 1, bottom - top - 1))
        seen |= clear[inside[:, 1], inside[:, 0]] > ground.SEEN
    out = mine & False
    out[rows, cols] = seen
    return grow(out, ground.NEAR)


def ask(scene: Scene, bare, found: Crown, given: dict, out: Path) -> dict:
    """Writes ``start.png``, the close-up of her head as she is shown without her old things, ``free.png``, the cells a model may
    paint anew, ``places.png``, what `where` found, ``prompt.txt`` and ``place.json``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    head = given['head']
    (x, y), margin = head['at'], round(AROUND / 2 * head['size'])
    left, top, right, bottom = scene.painted()
    # (with all of the hair on her head where that fits without drawing her smaller than she is, else her face and the places)
    for shown in (found.places | outfit.on_head(scene.size, head) & grow(found.face, margin), found.places | found.face):
        rows, cols = around(shown, margin)
        place = (max(left, cols.start), max(top, rows.start), min(right, cols.stop), min(bottom, rows.stop))
        if (place[2] - place[0]) * (place[3] - place[1]) <= PIXELS:
            break
    wide, high = place[2] - place[0], place[3] - place[1]
    size = showing.drawn_at(place, min(PIXELS, wide * high * LARGER ** 2))
    # (her head as it is, with the locks on it, and the room round it without the grey shapes of her new body)
    picture = np.where(bare.ahead[..., None], bare.picture, bare.room)
    as_image(showing.cut(picture, place)).resize(size, Image.LANCZOS).save(out / 'start.png')
    let_go = (grow(found.places, ground.SEAM) | grow(found.places, ground.BEYOND) & found.hid) & ~found.face
    let_go = np.asarray(_grey(showing.cut(let_go, place).astype(np.float32)).resize(size, Image.NEAREST)) > 127
    cells = let_go.reshape(size[1] // CELL, CELL, size[0] // CELL, CELL).max((1, 3))
    Image.fromarray(np.uint8(cells.repeat(CELL, 0).repeat(CELL, 1)) * 255, 'L').save(out / 'free.png')
    _grey(found.places.astype(np.float32)).save(out / 'places.png')
    _grey(found.hid.astype(np.float32)).save(out / 'hid.png')
    (out / 'prompt.txt').write_text(PROMPT + '\n', encoding='utf-8')
    given = {'place': [int(v) for v in place], 'size': list(size), 'at': [float(x), float(y)], 'pixels': int(found.places.sum())}
    (out / 'place.json').write_text(json.dumps(given), encoding='utf-8')
    return given


def take(scene: Scene, moments: Moments, figure: dict, folder: Path, picture: Path, old: set[str], level: float,
         shown: np.ndarray | None = None) -> tuple[list[roots.Mend], int]:
    """The sheets that finish her hair as the drawing of the close-up has it, each for the piece of her hair or head that shows
    at its place, and how many px were left out, for the drawing has something there that is no hair of hers.

    Args:
        scene: The rig's own, with all of her hair.
        folder: The one `ask` wrote: the places and where the close-up lies.
        picture: The finished close-up.
        old: The slots that go with her old things.
        level: The place of her new trunk in the draw order: a sheet behind that lies before nothing of her new body.
        shown: The rig as the drawing was made on it, without mends; the scene without the old things when not given.
    """
    folder = Path(folder)
    left, top, right, bottom = json.loads((folder / 'place.json').read_text(encoding='utf-8'))['place']
    shown = scene.picture(old) if shown is None else np.asarray(shown, np.float32)
    drawn = shown.copy()
    close = Image.open(picture).convert('RGB').resize((right - left, bottom - top), Image.LANCZOS)
    drawn[top:bottom, left:right] = np.asarray(close, np.float32)
    let_go, places, hid = (np.zeros(scene.size, bool) for _ in range(3))
    for mask, name in ((let_go, 'free.png'), (places, 'places.png'), (hid, 'hid.png')):
        if (folder / name).exists():
            read = Image.open(folder / name).convert('L')
            if name == 'free.png':      # (in px of the close-up; the two others in px of the still)
                mask[top:bottom, left:right] = np.asarray(read.resize((right - left, bottom - top), Image.NEAREST)) > 127
            else:
                mask[top:bottom, left:right] = np.asarray(read)[top:bottom, left:right] > 127
    head_of = set(figure['slots']) | set(figure.get('head_slots', ()))
    hers = {slot for slot in head_of - old if _hair(slot)}
    pieces = scene.pieces({a['slot'] for a in scene.attachments} - hers, scene.everything)
    if not pieces or not places.any():
        return [], 0
    own = owners(pieces)
    face = [piece for piece in scene.pieces(old, scene.everything)
            if piece.slot in head_of and outfit._of_her_face(piece.slot) and 'shadow' not in piece.slot.lower()]
    face = np.any([places & False] + [piece.whole(piece.seen > .5) for piece in face], axis=0)
    # (all that the model was let paint round them, not only the places: a flat patch partly in one goes altogether)
    region = let_go & (far(places | hid) <= ground.BEYOND) & ~face
    soft_shown, out, left_out = soft(shown, 1), {}, 0
    off_shown = np.abs(soft(drawn, 1) - soft_shown).max(-1)
    labels, stats = blobs(region)
    for n in range(1, len(stats)):
        at = around(labels == n, TOLD)
        spot, hair = labels[at] == n, own[at] >= 0
        paint, was, kept = drawn[at], shown[at], ~region[at]
        same = grow(spot, RING) & kept & hair & (off_shown[at] < SAME)
        if same.sum() > STRAY:      # (a model gives back what it leaves a shade off)
            paint = np.clip(paint + np.median((was - paint)[same], axis=0), 0, 255)
        off = np.abs(soft(paint, 1) - soft_shown[at]).max(-1)
        new = spot & (off >= UNLIKE) & (np.abs(paint - was).max(-1) >= UNLIKE / 2)
        if not new.any():
            continue
        near = grow(spot, TOLD) & kept
        of_hair = _among_tones(paint, spot, was[near & hair])
        wrong = new & ~of_hair
        wrong &= ~(~hair & _among_tones(paint, wrong & ~hair, was[near & ~hair]))
        shapes, sizes = blobs(opened(wrong, 1))
        wrong = among(shapes, [k for k in range(1, len(sizes)) if sizes[k, 4] > STRAY])
        share = 1 - wrong.sum() / new.sum()
        lay = spot
        if share < MOSTLY:
            foreign = among(shapes, [k for k in range(1, len(sizes)) if sizes[k, 4] >= FOREIGN])
            rest, many = blobs(spot & ~foreign, 4)
            fresh = new & ~grow(foreign, RIM)
            lay = among(rest, [k for k in range(1, len(many)) if (grow(rest == k, 2) & kept & hair).any() and (fresh & (rest == k)).sum() > STRAY])
        # (room is laid only where hair is drawn into it: the room itself belongs on no piece of her hair)
        lay = lay & (hair | new & of_hair)
        left_out += int((new & ~lay).sum())
        LOG.info('crown place %d: %d px, %d drawn anew, share of hair %.2f, %d laid', n, spot.sum(), new.sum(), share, lay.sum())
        whose = np.where(hair, own[at], -1)
        holes, many = blobs(lay & ~hair)
        for k in range(1, len(many)):
            hole = holes == k
            if (i := _behind_gap(pieces, own[at], hole, level)) is not None:
                whose[hole] = i
        lay &= whose >= 0
        if not lay.any():
            continue
        # (out over the rig's paint where both agree, else the edge is softened within the place)
        agree = hair & (off < SAME) & ~face[at]
        inward = np.clip(far(~lay & hair & ~agree) / (RIM + 1), 0, 1)
        cover = np.where(lay, inward, np.clip(1 - far(lay) / (RIM + 1), 0, 1) * agree)
        for i in np.unique(whose[lay]).tolist():
            mine = lay & (whose == i)
            if mine.sum() <= STRAY:
                continue
            under = grow(mine, RIM) & lay
            alpha = np.where(mine | under, cover, np.where(~lay & grow(mine, RIM), cover, 0))
            whole = out.setdefault(i, np.zeros(scene.size + (4,), np.uint8))
            sheet = np.uint8(np.clip(np.rint(np.dstack([paint, alpha * 255])), 0, 255))
            write = (sheet[..., 3] > whole[at][..., 3]) | grow(alpha > 0, BLEED) & (whole[at][..., 3] == 0)
            whole[at][write] = sheet[write]
    mends = []
    for i, whole in sorted(out.items()):
        box = around(whole[..., 3] > 0, BLEED)
        piece = pieces[i]
        mends.append(roots.Mend(piece.slot, piece.index, (int(box[1].start), int(box[0].start)), whole[box].copy(),
                                behind=piece.index < level, over=True))
    return mends, left_out


def _among_tones(paint: np.ndarray, where: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Which of the pixels `where` have one of the tones of the samples (RGB from 0 to 255)."""
    out = where & False
    if not where.any() or not len(samples):
        return out
    lab = lambda rgb: cv2.cvtColor(np.float32(rgb).reshape(-1, 1, 3) / 255, cv2.COLOR_RGB2Lab).reshape(-1, 3)
    tones = np.unique(np.rint(lab(samples) / 3), axis=0) * 3
    values = lab(paint[where])
    near = np.concatenate([((values[i:i + 2000, None] - tones[None]) ** 2).sum(-1).min(1) for i in range(0, len(values), 2000)])
    out[where] = near <= TONE ** 2
    return out


def _behind_gap(pieces: list, own: np.ndarray, hole: np.ndarray, level: float) -> int | None:
    """Which piece a gap in her hair is finished on: of those round it one behind her trunk, her back hair, and of these the one
    that has most of its rim."""
    rim = own[grow(hole, RING) & ~hole]
    rim = rim[rim >= 0]
    if not len(rim):
        return None
    counts = np.bincount(rim)
    back = [i for i in np.flatnonzero(counts) if pieces[i].index < level]
    return int(max(back, key=lambda i: counts[i])) if back else int(counts.argmax())
