"""The steps of a figure drawn anew below her head, in another pose and in other clothes at once. They are those of other clothes
alone (`dressing`), but the model is free to lay her arms, her hands and her legs as the words say.

``show``   what the model is shown for a small drawing: the scene without her old clothes, her limbs, what she held, the shadows of
           her old pose and her tail, with her trunk in it as a plain form
``judge``  whether that drawing is worth drawing large, and what the large one is made from; the driver draws again
``count``  whether the large drawing has a hand at each wrist and no finger too many; the driver draws once more
``put``    the large drawing taken apart, bound to the rig and checked at every moment"""

from __future__ import annotations

import json
import re
import shutil
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import pose
from ..pose import PoseError
from . import body as reading
from . import build, closeup, crown, dressing, form, ground, limbs, outfit, roots, seams, shades, standing, swing, tails, tone, under
from . import check as checks
from . import place as placing
from . import plan as planning
from . import show as showing
from .binding import Moments
from .limb import of_the_room
from .masks import among, around, blobs, closed, deep, disc, far, grow, ink, nearest_paint, opened, soft, step, wear
from .paint import STEP, smoothly_on, straight_on
from .plan import Plan, _part
from .rest import CRACK, breaks_off, finished, torn
from .scene import EMPTY as GREY
from .scene import Scene, as_image, flat, owners, uncovered
from .steps import EMPTY, PEOPLE, UNLIKE, _drawing, _grey, _masks, _part as _part_of, _write

WORDS = ('arm', 'sleeve', 'hand', 'finger', 'leg', 'shorts', 'shirt', 'foot', 'shoe', 'sock')      # what is looked for in a drawing
HAND_WORDS = ('hand', 'finger', 'glove')
LEG_WORDS = ('leg', 'foot', 'shoe', 'sock')
CLOTHES = ('sleeve', 'shorts', 'shirt', 'shoe', 'sock')
REACH = 14.         # widths of her wrist from her trunk that a new limb may lie away
MOVES = 56          # px beyond what the camera shows: she moves, and may not end at its edge
MOSTLY = .4         # of all that goes with her old clothes, limbs and all: with more bare skin than this among it, she wears little
BALD = .3           # as wide as this share of her face is a bare place on her head no gap between two strands
HOLDS = .9          # the noise a small drawing may paint on her head from: held for its first steps, that keeps the view and how large she is
ROUND = 72          # px round her that the large drawing has at least
HANDS = .7          # the noise her hands are drawn from at most: from more, two hands that lie on one another come out as one
SIDEWAYS = .6       # of the wrist her face tells: with less than this between her shoulders she turns her side to the camera, and they tell nothing
TOUCHES, LOOSE = 4, 60   # px between two things of hers that hang together, and of a piece of her hair that hangs in the air
SKY = 4                     # and so many times further from the room's paint may that be which shows in a gap no mask of her has
RUNS_IN = 40                # px that the room can run in under a mask of her that goes too far
ASIDE = 4.          # widths of her wrist from her finished hair that a drawing has the same strands aside, at most
FALLS = .04         # a shadow no denser than this is none
LEANS = .5          # so many squares of her wrist a thing before her trunk has of her over it, at least, when she leans on it
OUTLINE = 3         # px, half of what is left of a limb beside where it was found, at most
GAP, BLURRED = .15, .3      # so many widths of her wrist a gap in her hair is narrow, twice; so little of its rim is a line where it was cut
SOME_OF_IT = .3     # and so much of it under locks that were lifted: she is what shows between them
SHUT = .05          # of its rim that a place before her may have beside her hair behind her and still be shut in by her
GOES_ON = .3          # and of it from which on it is that hair itself, where the rig's ends
ASLANT = 25         # degrees that what lies across a crack may be off the straight way over it
TOUCHES_HER = .25       # of what a crack between her and her head has beside that, so much it has beside her
NECK = 4            # px beside her head where a drawing has mixed her neck with it
INSIDE = 10         # px between her head and her new clothes, twice: there the drawing has her neck and the inside of her collar
EVEN, APART = 4, 48     # levels: what her old hat hid is not finished where it is this even and this far from the tone of her hair beside it
AGAIN, ALIKE = .5, .6    # an old thing is on her again when this share of its lines in the still is there again, line for line so much alike
SOME = .15          # of the lines of her old clothes there again: a piece of them is, a badge or a hem
HUE, GREYISH = 20, 8.   # a tone under her hat is another than her hair's when it turns so many degrees from it (CIELAB); below so
                        # much colour a tone has no hue, and is another than one with twice that
FINE, TIP = 6, 48  # levels by which a line of a lock is darker than what it lies on, at least; and px its tip is long, at most
STRAND, ON_HER = 4, .8   # px round a strand that has its line and its shadow; it lies on her when so much of its rim is hers
LOCK_ON_HER = .22       # and a lock that comes down from her head when so much of it has her on both sides
TINTED = 3          # so many times as far from the room as the bare room is may the model's own tint of it be
CROSSED = .1        # how far apart in height the sheets of limbs lie that are laid on each other


@dataclass
class Bare:
    """The scene she is drawn into, without all that goes with her old pose and her old clothes."""

    scene: Scene                    # without what of her hair hung over the old clothes
    before: np.ndarray              # the still as it was
    clothes: outfit.Wardrobe        # what she takes off: her hands and what they held as well
    waist: build.Waist | None
    thick: float                    # how wide her wrist is
    trunk: np.ndarray               # where the model is shown her trunk
    level: float                    # and its place in the draw order
    ahead: np.ndarray               # what of her stays in front of that: her head, her hair
    over: list[str]                 # and what of the room does: the desk she sits at
    picture: np.ndarray             # what the model draws on
    room: np.ndarray                # that without her trunk
    left: np.ndarray                # where a shadow of her old pose is gone from the room's own paint
    below: list[str]                # the pieces of her tail or her wings, with what hangs on them: they are in none of her drawings
    tail: np.ndarray                # where the still shows those
    root: tails.Root | None         # what of them goes on to her
    tailed: np.ndarray              # the scene with them
    hung: np.ndarray | None = None  # what of `ahead` is a lock before her that the model was shown: nothing of hers lies under it
    ends: np.ndarray | None = None  # where the room breaks off behind her or has no paint, and no drawing of it has mended that
    mends: tuple[roots.Mend, ...] = ()  # the sheets that mend her hair where what she wore in it was taken off
    unmended: np.ndarray | None = None  # `room` as it was before her hair down her back was mended

    def longer(self) -> np.ndarray:
        return self.root.mask & ~self.tail if self.root else self.tail & False


def _bared(scene: Scene, moments: Moments, figure: dict, parts: dict, given: dict) -> Bare:
    """The scene she is drawn into, by what `show` found out."""
    none, everything = np.zeros(scene.size, bool), scene.everything
    union = lambda masks: np.any([none, *masks], axis=0)
    before, figure = scene.picture(), figure | {'her_face': set(given.get('her_face') or ())}
    over = union(piece.body() for piece in scene.pieces((), everything) if piece.slot in given['front'])
    whole, scene = scene, scene.lifting(given['front'])
    clothes = outfit.wardrobe(scene, figure, parts, given['headwear'], (), (), given.get('skin'), limbs=True)
    pieces = scene.pieces((), everything)
    if given['gone']:
        clothes.worn = clothes.worn | union(piece.whole(piece.seen > .3) for piece in pieces if piece.slot in given['gone']
                                            and outfit.sewn(piece.slot) and 'shadow' not in piece.slot.lower())
        clothes.groups['shadow'] = list(given['gone'])
        clothes.bare = flat(scene.pieces(clothes.old, everything))
    clothes.hid = clothes.worn & grow(union(piece.whole(piece.seen > .05) for piece in pieces if piece.slot in clothes.old
                                            and 'shadow' not in piece.slot.lower()), outfit.GAP)
    waist, old = dressing._waist(scene, moments, figure, parts, clothes, given['wrist'])
    thick = given['wrist'] or (form.SLIM * waist.wide if waist else 0.)
    joints = np.array(given['joints']) if given.get('joints') else None
    if joints is not None and joints[[5, 6], 2].min() > limbs.SURE:
        # (her head is nearer to a camera above her than the rest of her: then her shoulders tell)
        wide = float(np.linalg.norm(joints[5, :2] - joints[6, :2])) / form.SPAN
        thick = min(thick or np.inf, wide) if wide > SIDEWAYS * thick else thick
    trunk, level = form.trunk(scene, moments, figure, clothes, waist, old, thick, over, given.get('joints'), given.get('props', ()),
                              given.get('tall'))
    trunk, before_her = _behind_the_room(scene, figure, clothes, trunk, level, thick)
    left, filled = shades.left(scene, clothes, figure, thick)
    clothes.bare = np.where(left[..., None], filled, clothes.bare)
    # her tail lies under her and moves by itself: it is in no picture that is drawn on, and the rig lays it under her again. (A leg
    # that lies across it is drawn whole so.)
    hers = tails.of_her(moments, outfit.bodily(moments, figure, parts), figure['head'])
    stay = [piece for piece in pieces if piece.slot not in clothes.old]
    share = np.zeros(scene.size, np.float32)    # (of all of them together: her blush alone hides half of the face beneath it)
    left_on = scene.pieces(clothes.old, everything)     # (seen with all that goes lifted: a hand or a rifle hid her face)
    for piece in left_on:
        if piece.index > level and (piece.slot in figure['slots'] or piece.slot in hers):
            share[piece.at] += piece.seen
    # (and her face and the hair of her head wherever they are seen, whatever their place in the draw order: her neck rises over
    # her chin)
    head_of = [piece for piece in left_on if piece.slot in figure.get('head_slots', ())]
    # (a rig may call the hair down her back the back of her head: that is no skin, and counts as her hair does, round her head)
    down = lambda piece: ('back' in pose._words(piece.slot) and piece.index < level
                          and _runs_behind(whole, clothes.old, piece))
    face = union(piece.body() for piece in head_of if _face_skin(piece.slot) and not down(piece) or piece.slot in figure['her_face'])
    hair = union(piece.whole(piece.seen > .5) for piece in head_of
                 if (outfit.hairy(piece.slot) or _face_skin(piece.slot) and down(piece)) and 'shadow' not in piece.slot.lower())
    ahead = (share > .5) | face | (hair & outfit.on_head(scene.size, given['head']) if given.get('head') else False)
    mine = [piece for piece in stay if piece.slot in hers and piece.index < level]
    tail, below, root = union(piece.whole(piece.seen > .3) for piece in mine), [], None
    own = [piece for piece in mine if 'shadow' not in piece.slot.lower()]
    room, tailed = clothes.bare.copy(), clothes.bare.copy()
    if any((piece.seen > .3).any() for piece in own):
        paint = np.zeros(scene.size + (4,), np.float32)      # (alone, what lies on it lifted off)
        for piece in own:
            paint = piece.whole(piece.sample) + paint * (1 - piece.whole(piece.alpha)[..., None])
        root = tails.root(paint, clothes.worn, trunk)
        slots = {piece.slot for piece in mine}
        others = [piece.slot for piece in stay if piece.slot not in slots and piece.index < level
                  and (piece.slot not in figure['slots'] or 'shadow' in piece.slot.lower())]
        below = sorted(slots | tails.hung_with(moments, sorted({piece.slot for piece in own}), others))
        lies = grow(union(piece.whole(piece.seen > .02) for piece in scene.pieces(clothes.old, everything) if piece.slot in below), 2)
        without = np.where(left[..., None], filled, flat(scene.pieces(clothes.old | set(below), everything)))
        room = np.where(lies[..., None], without, room)
        if root:        # (it lies under the soft end of the tail, on the room)
            tailed += (root.sheet[..., 3] / 255 * (1 - paint[..., 3]))[..., None] * (root.sheet[..., :3] - room)
    picture, head = _with_her_head(whole, scene, clothes, given, _with_hair_there(scene, clothes, given, thick, room), face, level)
    hung = head & ~ahead
    ahead |= head       # (it lies before her trunk too when she bends to the camera)
    mended, _ = roots.mends(whole, figure, clothes.old, {*given['headwear'], *given['gone']},
                            given['head']['size'] if given.get('head') else 0.)
    for other in given.get('others') or ():        # (and the hair of her other heads, where what goes from them was)
        goes = set(other['hats'])
        mended += roots.mends(whole, {'slots': set(other['slots'])}, clothes.old | goes, goes, other['size'])[0]
    mended += roots.backs(whole, figure, clothes.old, level, clothes.worn, given.get('head'),
                         joints if joints is not None and joints[[5, 6], 2].min() > limbs.SURE else None)
    if given.get('crown'):      # (her hair as a drawing has finished it, where no mend can)
        folder = Path(given['crown'])
        finished, _ = crown.take(whole, moments, figure, folder, folder / 'drawing.png', clothes.old, level,
                                 np.where(ahead[..., None], picture, room))
        done = np.any([none, *(mend.mask(scene.size) for mend in finished)], axis=0)
        mended = [mend for mend in mended if (mend.mask(scene.size) & done).sum() <= .5 * mend.mask(scene.size).sum()] + finished
    unmended = room.copy() if any(mend.behind for mend in mended) else None
    if mended:      # (her hair is mended in every picture there is of the scene without what she wore in it)
        picture, room, tailed, clothes.bare = (roots.laid(a, mended, whole, clothes.old) for a in (picture, room, tailed, clothes.bare))
        ahead |= _joined(np.any([none, *(mend.mask(scene.size) for mend in mended if not mend.behind)], axis=0), ahead)
    ahead &= ~(trunk & _hid_behind(whole, scene, figure, clothes.old, level))
    picture[trunk & ~ahead] = form.GREYS['trunk']
    picture[trunk & ~outfit.wear(trunk, form.LINE) & ~ahead] = form.INK
    # (her arms and her legs too, once a first drawing has said how they lie)
    for limb in standing.shapes(np.array(given['stand']), given['tall']['wrist'], scene.size) if given.get('stand') else ():
        limb, more = _behind_the_room(scene, figure, clothes, limb, level, thick)
        before_her = sorted({*before_her, *more})
        picture[limb & ~ahead] = form.GREYS['trunk']
        picture[limb & ~outfit.wear(limb, form.LINE) & ~ahead] = form.INK
    return Bare(scene, before, clothes, waist, thick, trunk, level, ahead, before_her, picture, room, left, below, tail, root, tailed, hung,
                mends=tuple(mended), unmended=unmended)


def _joined(mends: np.ndarray, ahead: np.ndarray) -> np.ndarray:
    """Those of the mends before her that go on from something of hers there. One that lies by itself mends a lock behind her, and
    her trunk hides it."""
    labels, _ = blobs(mends)
    return mends & among(labels, sorted(set(np.unique(labels[mends & grow(ahead & ~mends, TOUCHES)]).tolist()) - {0}))


def _hid_behind(whole: Scene, scene: Scene, figure: dict, old: set[str], level: float) -> np.ndarray:
    """Where the back of her head, a sheet behind her trunk in the draw order, shows now and did not in the still: her old
    clothes hid it there, and her new body does.

    Args:
        whole: The scene with what hangs in front of her.
        scene: That without it.
    """
    then, now = whole.pieces((), whole.everything), scene.pieces(old, scene.everything)
    was = {piece.index: piece.whole(piece.seen > .5) for piece in then}
    # (not what a lock before her hid: that is laid over it again)
    worn = np.isin(owners(then), [i for i, piece in enumerate(then) if piece.slot in old])
    own, out = owners(now), np.zeros(scene.size, bool)
    for i, piece in enumerate(now):
        words = set(pose._words(piece.slot))    # (a rig may call her face her head too: only the back one is meant)
        if (piece.index < level and piece.slot in figure.get('head_slots', ())
                and (words & {'backhead', 'basehead'} or 'head' in words and words & {'b', 'back', 'base'})):
            out |= (own == i) & ~was.get(piece.index, False) & worn
    return out


def _adrift(bare: Bare, figure: dict, head: dict) -> set[str]:
    """The locks of hers that hang on neither her head nor her trunk in the picture the model draws on, though they reach what she
    takes off: the rig ends them under that. A model that is shown one draws it as it is, in the air."""
    pieces = bare.scene.pieces(bare.clothes.old, bare.scene.everything)
    hers = (figure['slots'] | set(figure.get('head_slots', ()))) - figure.get('others', {}).get('slots', set())
    shown: dict[str, np.ndarray] = {}
    for piece in pieces:
        if piece.slot in hers and 'shadow' not in piece.slot.lower() and 'halo' not in piece.slot.lower():
            shown[piece.slot] = shown.get(piece.slot, False) | piece.whole(piece.seen > .3)
    labels, _ = blobs(closed(np.any([bare.ahead, *shown.values()], axis=0), TOUCHES))
    of = lambda mask: sorted(set(np.unique(labels[mask]).tolist()) - {0})
    held = of(bare.trunk | bare.ahead & outfit.on_head(bare.scene.size, head))
    loose = (labels > 0) & ~among(labels, held)
    loose &= among(labels, of(loose & grow(bare.clothes.worn, TOUCHES)))
    locks = _locks(figure, set(shown)) | {slot for slot in shown if outfit.hairy(slot)}
    return {slot for slot in locks & set(shown) - set(bare.below)
            if shown[slot].sum() >= LOOSE and (shown[slot] & loose).sum() > .9 * shown[slot].sum()}


def _behind_the_room(scene: Scene, figure: dict, clothes: outfit.Wardrobe, trunk: np.ndarray, level: float,
                     thick: float) -> tuple[np.ndarray, list[str]]:
    """Her trunk as far as nothing of the room lies before it, and what does: a desk she sits at hides her lap, and her old arms lie
    on it. (Drawn over it, she would sit on the desk.)"""
    hides, over = trunk & False, []
    for piece in scene.pieces((), scene.everything):
        if piece.index > level and piece.slot not in figure['slots'] and piece.slot not in clothes.old:
            lies = opened(piece.whole(piece.alpha > ground.FIRM), 3) & trunk
            if lies.sum() > thick ** 2 / 4:
                hides |= lies
                over.append(piece.slot)
    return form.no_small_holes(opened(trunk & ~closed(hides, 6), 3), thick) if over else trunk, sorted(set(over))


def _face_skin(slot: str) -> bool:
    """Whether the rig names a piece of her face or of the skin of her head: the trunk is painted nowhere on that."""
    return 'shadow' not in slot.lower() and (outfit._of_her_face(slot) or 'head' in pose._words(slot))


def _with_her_head(whole: Scene, scene: Scene, clothes: outfit.Wardrobe, given: dict, picture: np.ndarray,
                   face: np.ndarray | None = None, level: float = -1.) -> tuple[np.ndarray, np.ndarray]:
    """The picture with what hangs in front of her on her head again, and where that lies before her: each lock that reaches her
    head, whole, when she would be bald without them, and else those that lie on her face. None is cut off at the line of her mouth or
    elsewhere, for a model that sees where one breaks off draws it on, down over her new clothes. (A single lock beside her
    cheek leaves no bare place; it stays away.)

    Args:
        whole: The scene with what hangs in front of her.
        face: Where her face is painted.
        level: The place of her trunk in the draw order: what runs on behind that is painted in the picture, but not before her.
    """
    none = np.zeros(scene.size, bool)
    if not given.get('head') or not given['front']:
        return picture, none
    pieces, rest = whole.pieces(clothes.old, whole.everything), scene.pieces(clothes.old, scene.everything)
    front = [i for i, piece in enumerate(pieces) if piece.slot in given['front'] and 'halo' not in piece.slot.lower()]
    own, on = owners(pieces), outfit.on_head(scene.size, given['head'])
    hair = np.isin(owners(rest), [i for i, piece in enumerate(rest) if outfit.hairy(piece.slot) and 'shadow' not in piece.slot.lower()])
    bald = opened(np.isin(own, front) & on & ~hair, round(BALD * given['head']['size'] / 2)).any()
    least = (BALD * given['head']['size'] / 2) ** 2      # px: a lock that lies on her face has this much there at least
    hung, behind = none.copy(), none.copy()
    for i in front:
        labels, stats = blobs(own == i)
        for n in range(1, len(stats)):
            lock = labels == n
            if (bald and (lock & on).sum() > outfit.SPECK) or (face is not None and (lock & face).sum() > least):
                hung |= lock
                if pieces[i].index < level and _runs_behind(whole, clothes.old, pieces[i]):
                    behind |= lock
    return (np.where(hung[..., None], flat(pieces), picture), hung & ~behind) if hung.any() else (picture, none)


def _runs_behind(scene: Scene, old: set[str], strand) -> bool:
    """Whether her old clothes and limbs cover more of a strand than it lies over them: it is the hair down her back, though a
    part of it lies on what she wears there, as on the back of her coat."""
    pieces = scene.pieces((), scene.everything)     # (with the old ones on it: they tell what of it is seen)
    covers = strand.body()
    under, over, shows = covers & False, covers & False, covers & False
    for piece in pieces:
        if piece.index == strand.index:
            shows = piece.whole(piece.seen > .5)
    for piece in pieces:
        if piece.slot in old and 'shadow' not in piece.slot.lower():
            if piece.index > strand.index:
                under |= piece.body() & covers
            else:
                over |= piece.body() & shows
    return bool(under.sum() > over.sum())


def _another_hue(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether two tones differ in hue, and not only as a light and a shade of one paint do."""
    lab = cv2.cvtColor(np.float32([[one, other]]) / 255, cv2.COLOR_RGB2LAB)[0]
    colour = np.hypot(lab[:, 1], lab[:, 2])
    if colour.min() < GREYISH:
        return bool(colour.max() > 2 * GREYISH)
    turn = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    return bool(abs((turn[0] - turn[1] + 180) % 360 - 180) > HUE)


def _with_hair_there(scene: Scene, clothes: outfit.Wardrobe, given: dict, thick: float, picture: np.ndarray) -> np.ndarray:
    """The picture with her hair going on where the rig has only one flat tone of another hue than hers under her old hat. Nobody was
    to see that, and a model that is shown it draws the hat again, or a cap. (A light or a shade of her own hue is painting.)"""
    hat = np.any([clothes.worn & False] + [piece.whole(piece.seen > .05) for piece in scene.pieces((), scene.everything)
                                           if piece.slot in given['headwear']], axis=0)
    rest = scene.pieces(clothes.old, scene.everything)
    own = owners(rest)
    hair = np.isin(own, [i for i, piece in enumerate(rest) if outfit.grown(piece.slot)])
    beside, shown = hair & ~grow(hat, 3), np.uint8(np.clip(picture, 0, 255))
    even = (cv2.dilate(shown, disc(3)).astype(int) - cv2.erode(shown, disc(3))).max(-1) < EVEN
    labels, stats = blobs(opened(wear(hat & hair, 3) & even, 2))
    hole, source, flat = hat & False, beside.copy(), hat & False
    for n in (n for n in range(1, len(stats)) if stats[n, 4] > thick ** 2 and beside.any()):
        tone, away = np.median(picture[labels == n], axis=0), far(labels == n)
        near = beside & (away < away[beside].min() + thick)
        hair_tone = np.median(picture[near], axis=0)
        if np.abs(hair_tone - tone).max() > APART and _another_hue(tone, hair_tone):
            mine = own == np.bincount(own[labels == n]).argmax()
            hole |= hat & mine
            source &= ~mine         # (what of it was in sight beside the hat is as flat)
            flat |= mine
    firm = wear(source, 4)          # (its soft rim has the paint of what lies behind it)
    if not hole.any() or not firm.any():
        return picture.copy()
    hole |= closed(hole, int(thick / 2)) & flat
    hole = grow(closed(hole, 3), 3) & (grow(hat, 3) | flat) & ~source
    share = soft(firm.astype(np.float32), thick / 3)
    tone = soft(picture.astype(np.float32) * firm[..., None], thick / 3) / np.maximum(share, 1e-4)[..., None]
    return np.where(hole[..., None], soft(nearest_paint(tone, share > .02), thick / 6), picture).astype(picture.dtype)


def show(rig: Path, still: Path, looked: Path, masks: Path, out: Path, headwear=(), held=(), worn=(), keep: Path | None = None,
         joints: Path | None = None, view=None, room: Path | None = None, built: dict | None = None) -> dict:
    """Writes ``start.png``, what the model draws on, ``close.png``, of that what the camera shows, ``still.png``, the scene as it was but for what is not to be drawn again,
    ``greyed.png``, that with flat grey for all she wears, which ``worn.png`` has as a segmenter sees it, ``free.png``, how early each
    pixel of the first is let go, and ``show.json``, which holds besides what `dressing.show` writes the pieces of the room that go with
    her (``gone``), those that lie before her trunk (``over``) and what of a tail or of wings she has (``tail``): none is to be drawn,
    for the rig lays it under her. When it is told how she is built there is a folder ``pose`` too, with the pictures for a quick drawing
    of how she stands, on a canvas that has room for all of her: its size is under ``pose``, and `stand` makes these pictures again by it.

    Args:
        view: What the camera shows, in the rig's own units: its left, its right, its lower and its upper edge.
        room: The folder `dressing.room` wrote for this scene.
        built: How she is built by her portrait (`build.built`).
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scene, moments, figure, parts, given, found, face = dressing.told(rig, still, looked, masks, headwear, held, worn, keep, joints, room, True)
    clothes = outfit.wardrobe(scene, figure, parts, given['headwear'], (), (), given['skin'], limbs=True)
    given['view'] = list(view) if view is not None else None
    given['head'], front, last = outfit.head(scene, moments, figure, face, given.get('joints')), set(given['front']), None
    given['joints'] = build.believed(given.get('joints'), given['head'])
    given['tall'] = build.tall(built or {}, given['head']['size'], given['wrist'], given.get('joints')) if given['head'] else None
    while last != front:
        last = set(front)
        front |= outfit.hanging_with(scene, set(figure['head_slots']) - front, front, clothes.old)
        front |= outfit.going_under(scene, set(figure['head_slots']) - front, front, given['head'], clothes.groups.get('trunk', ()))
    given['front'] = sorted(front)
    given['gone'] = dressing.goes_too(scene, figure, clothes, found, dressing.lines(moments.rig) if moments else None)
    if moments:
        given['gone'] = dressing.leave_to_the_room(moments.rig, figure, parts, given['gone'], given)
        front = set(given['front'])
    pieces = scene.pieces(clothes.old | set(given['gone']), scene.everything)
    hairs = {i for i, piece in enumerate(pieces) if piece.slot in figure['slots'] and outfit.lock(piece.slot) and 'shadow' not in piece.slot.lower()}
    scraps = {pieces[i].slot for i in torn(pieces, hairs, clothes.worn)}
    given['gone'], given['front'] = sorted({*given['gone'], *scraps}), sorted(front - scraps)
    bare = _bared(scene, moments, figure, parts, given)
    # (lifted like the other hair before her: the rig has it in the result all the same)
    while given['head'] and (adrift := _adrift(bare, figure, given['head']) - set(given['front'])):
        given['front'] = sorted({*given['front'], *adrift})
        bare = _bared(scene, moments, figure, parts, given)
    old = bare.clothes.old | set(given['front'])
    given['away'] = sorted(dressing.without(scene, moments, figure, parts, old))
    given['broken'] = dressing.breaks(scene, moments, figure, parts, old, out, room, view=view)
    worn = dressing._found(found, set(found) - set(dressing.HER_BODY) | {'glove'}, scene.size)
    _grey(worn.astype(np.float32)).save(out / 'worn.png')
    _grey(face.astype(np.float32)).save(out / 'face.png')
    if given['tall']:
        chin = moments.pixels(np.array([moments.still['bones'][figure['head']][4:6]], float), scene.everything)[0]
        given['axis'] = np.round(form.line(bare.trunk, chin, given['tall']), 1).tolist()
    return _shown(out, scene, moments, figure, bare, given, face, worn, view)


def stand(rig: Path, still: Path, shown: Path, drawing: Path, masks: Path, joints: Path, out: Path, keep: Path | None = None) -> dict:
    """What `show` wrote, with plain shapes for her arms and her legs too: as a first quick drawing has them, and as long as she is
    built (`standing.longer`). The small drawing is made on that.

    Args:
        drawing: What was drawn on ``pose/start.png``, for no more than to see how she stands.
        joints: Her 17 joints in it.
    """
    out, shown = Path(out), Path(shown)
    shutil.copytree(shown, out, dirs_exist_ok=True)
    given = json.loads((shown / 'show.json').read_text(encoding='utf-8'))
    if not given.get('tall'):
        raise PoseError('nothing tells how tall she is')
    scene, moments, figure, parts = dressing._figure_of(rig, still, keep, given['hers'], room=given.get('room'), listed=given.get('listed'))
    left, top, right, bottom = given['pose']['place']
    _drawing(drawing, given['pose'])
    size, at = (bottom - top, right - left), np.array([left, top])
    found = _masks(masks, (0, 0, *size[::-1]), size)
    posed = np.array(dressing._joints(joints, tuple(given['pose']['size']), (0, 0, *size[::-1])))
    longer = standing.longer(posed, {kind: found.get(kind, np.zeros(size, bool)) for kind in standing.LIMBS}, given['tall'],
                             *(np.array(given['axis']) - at))
    given['stand'] = (longer + [left, top, 0]).round(2).tolist()
    worn, face = (np.asarray(Image.open(shown / f'{name}.png')) > 127 for name in ('worn', 'face'))
    return _shown(out, scene, moments, figure, _bared(scene, moments, figure, parts, given), given, face, worn, given['view'])


def _as_she_was(bare: Bare, scene: Scene, given: dict) -> np.ndarray:
    """The still for a model to see how she is built and how she and the room are painted, in what light: with her old clothes, but
    without what it is not to draw again, what she had on her head, her tail and her wings."""
    hat = np.any([bare.trunk & False] + [piece.whole(piece.seen > .05) for piece in scene.pieces((), scene.everything)
                                         if piece.slot in given['headwear']], axis=0)
    return np.where(grow(bare.tail, 2)[..., None], bare.room, np.where(grow(hat, 2)[..., None], bare.picture, bare.before))


def _greyed(seen: np.ndarray, bare: Bare, scene: Scene, given: dict, worn: np.ndarray) -> np.ndarray:
    """That picture of her as she was with flat grey for all she wears and holds in it, for a model that draws some of it again when it
    sees it. (Another one fills the grey as it lies there, and her arms stay where they were.)

    Args:
        worn: Where a segmenter sees something she wears: a red shirt has the tint of skin in the shade.
    """
    slots = (bare.clothes.old | {slot for slot in given['gone'] if 'shadow' not in slot.lower()}) - set(given['headwear'])
    off = np.any([bare.trunk & False] + [piece.whole(piece.seen > .3) for piece in scene.pieces((), scene.everything)
                                         if piece.slot in slots], axis=0)
    if given.get('skin'):
        skin = off & ~worn & outfit._bare_skin(soft(bare.before, 1), given['skin'])
        # (of one in a bathing suit all is grey but her head: what is left of her would be a body with nothing on)
        off &= ~skin | (skin.sum() > MOSTLY * off.sum())
    return np.where(grow(off, 2)[..., None], ground.GREY, seen)


def _stills(out: Path, scene: Scene, bare: Bare, given: dict, worn: np.ndarray, place: tuple[int, int, int, int], size: tuple[int, int],
            wide: tuple[int, int, int, int] | None = None) -> None:
    """Both pictures of her as she was, cut out and as large as a drawing: ``still.png`` and ``greyed.png``."""
    seen = _as_she_was(bare, scene, given)
    for name, was in (('still', seen), ('greyed', _greyed(seen, bare, scene, given, worn))):
        as_image(standing.lay(was, place, wide or place, GREY)).convert('RGB').resize(size, Image.LANCZOS).save(out / f'{name}.png')


def _on_a_canvas(out: Path, scene: Scene, bare: Bare, given: dict, worn: np.ndarray, free: np.ndarray, keep: np.ndarray,
                 place: tuple[int, int, int, int], wide: tuple[int, int, int, int], pixels: float, finer: float) -> list[int]:
    """What a drawing is made from, on a canvas that holds more than the camera shows of her when `wide` does: grey there, but for the
    shapes that hold her place, and free. Its size in px."""
    out.mkdir(exist_ok=True)
    size, large = showing.drawn_at(wide, pixels), showing.drawn_at(wide, finer)
    picture = standing.lay(bare.picture, place, wide, GREY)
    if wide != place:
        beyond, at = standing.lay(bare.trunk, place, wide, -1) < 0, np.array(wide[:2])
        shapes = [standing.trunk(np.array(given['axis']) - at, given['tall']['wrist'], beyond.shape)]
        if given.get('stand'):
            shapes += standing.shapes(np.array(given['stand']) - [*at, 0], given['tall']['wrist'], beyond.shape)
        for shape in shapes:
            picture[shape & beyond] = form.GREYS['trunk']
            picture[shape & ~outfit.wear(shape, form.LINE) & beyond] = form.INK
    as_image(picture).convert('RGB').resize(large, Image.LANCZOS).save(out / 'start.png')
    _stills(out, scene, bare, given, worn, place, size, wide)
    let_go, kept = (np.asarray(Image.fromarray(standing.lay(a, place, wide, fill)).resize(size, Image.BILINEAR))
                    for a, fill in ((soft(free, 8), 1), (keep, 0)))
    _grey(placing.by_cells(let_go * (let_go > .1), kept > .1)).resize(large, Image.NEAREST).save(out / 'free.png')
    return list(size)


def _shown(out: Path, scene: Scene, moments: Moments, figure: dict, bare: Bare, given: dict, face: np.ndarray, worn: np.ndarray,
           view=None) -> dict:
    keep = grow(outfit.features(bare.scene, figure, face) | face, 6)
    near = grow(bare.trunk, round(REACH * bare.thick)) | grow(bare.clothes.worn, 24) | grow(bare.longer(), 24)
    for limb in standing.shapes(np.array(given['stand']), given['tall']['wrist'], scene.size) if given.get('stand') else ():
        near |= grow(limb, round(REACH / 3 * bare.thick))
    free = near & ~keep
    left, top, right, bottom = dressing.in_view(scene, moments, view, MOVES)
    rows, cols = np.nonzero(free)
    place = (max(left, int(cols.min()) - outfit.EDGE), max(top, int(rows.min()) - outfit.EDGE),
             min(right, int(cols.max()) + outfit.EDGE), min(bottom, int(rows.max()) + outfit.EDGE))
    # (with no more than her face to go by, a model that is told of her shorts steps back until it has them in the picture)
    free = np.where(bare.ahead & outfit.on_head(scene.size, given['head']), HOLDS, 1.) * free if given.get('head') else free
    wide = place
    if given.get('stand'):
        wide = standing.around(place, np.array(given['stand']), np.array(given['axis']), given['tall'])
    elif given.get('axis'):
        roomy = standing.roomy(place, np.array(given['axis']), given['tall'])
        given['pose'] = {'place': list(roomy), 'size': _on_a_canvas(out / 'pose', scene, bare, given, worn, free, keep, place, roomy,
                                                                    standing.QUICK, standing.QUICK)}
    larger = min((wide[2] - wide[0]) * (wide[3] - wide[1]) / ((place[2] - place[0]) * (place[3] - place[1])), standing.FINER)
    size = _on_a_canvas(out, scene, bare, given, worn, free, keep, place, wide, larger * outfit.DRAFT, larger * outfit.PIXELS)
    as_image(showing.cut(bare.picture, place)).resize(showing.drawn_at(place, outfit.PIXELS), Image.LANCZOS).save(out / 'close.png')
    tail = [word for word in ('tail', 'wing') if any(word in slot.lower() for slot in bare.below)]
    return _write(out, 'show.json', given | {'place': list(place), 'size': size, 'wide': list(wide), 'tail': tail, 'over': bare.over,
                                             'words': [*WORDS, *['tail'] * bool(tail)], 'people': list(PEOPLE)})


def _read(bare: Bare, figure: dict, drawn: np.ndarray, found: dict[str, np.ndarray],
          gone: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[reading.Body, np.ndarray]:
    """Where a drawing has her below her head, and where it finishes the room that the old clothes hid.

    Args:
        gone: A thing in her hands that was the rig's and has gone from it (`_in_her_new_hands`): the room with it, and where
            that paints it. What the drawing has of it is hers too.
    """
    room = copy(bare.clothes)       # (it has no tail: what it is compared with has none either)
    room.bare = bare.room
    hers = reading.found(drawn, found, room, bare.ahead, bare.trunk, gone and (*gone, bare.thick / 2))
    return hers, shades.unfinished(room, bare.ahead, drawn, hers.hers, bare.ends, _leant_on(bare, figure, hers.hers))


def _leant_on(bare: Bare, figure: dict, hers: np.ndarray) -> np.ndarray:
    """Where the rig shows a thing before her trunk that she leans on, as a desk under her elbows: the drawing has her over it."""
    pieces = bare.scene.pieces(bare.clothes.old, bare.scene.everything)
    on = [i for i, piece in enumerate(pieces) if piece.slot not in figure['slots'] and piece.slot not in bare.scene.lights
          and piece.index > bare.level and (hers & piece.body()).sum() > LEANS * bare.thick ** 2]
    return np.isin(owners(pieces), on)


def _ends(scene: Scene, moments: Moments, figure: dict, parts: dict, bare: Bare, given: dict) -> np.ndarray:
    """Where the rig's room breaks off behind her or has no paint, and nobody has finished it yet: only there is a drawing asked."""
    away = dressing.without(scene, moments, figure, parts, bare.clothes.old | set(given['front']))
    return ground.broken(scene, away, Path(given['room']) if given.get('room') else None).spot


def _again(scene: Scene, bare: Bare, given: dict, drawing: Image.Image, place: tuple[int, int, int, int]) -> dict[str, float]:
    """How much of what she took off a small drawing has once more, by kind: the share of the lines the still has there. (What lies
    under her own head is not looked at, for no drawing says how that is, nor is her skin: a leg may stay as it was.)"""
    kinds = {'headwear': set(given['headwear']), 'gone': {slot for slot in given['gone'] if 'shadow' not in slot.lower()}}
    kinds['clothes'] = bare.clothes.old - kinds['headwear'] - set(given['gone']) - set(given['hands'])
    pieces, skin = scene.pieces((), scene.everything), given.get('skin')
    other = bare.ahead | (outfit._bare_skin(soft(bare.before, 1), skin) if skin else False)

    def lines(picture):
        grey = soft(np.asarray(picture, np.float32).mean(-1), 1.2)
        return grey - soft(grey, 5)
    now, was = lines(drawing), lines(as_image(showing.cut(bare.before, place)).resize(drawing.size, Image.LANCZOS))
    out = {}
    for kind, slots in kinds.items():
        mask = np.any([other & False] + [piece.whole(piece.seen > .5) for piece in pieces if piece.slot in slots], axis=0) & ~other
        mask = cv2.resize(showing.cut(mask, place).astype(np.uint8), drawing.size, interpolation=cv2.INTER_NEAREST) > 0
        if mask.sum() > outfit.LEAST:
            alike = soft(now * was * mask, 10) / np.sqrt(np.maximum(soft(now * now * mask, 10) * soft(was * was * mask, 10), 1e-6))
            strong = was * was * mask
            out[kind] = round(float(strong[alike > ALIKE].sum() / max(strong.sum(), 1e-6)), 2)
    return out


def judge(rig: Path, still: Path, shown: Path, drawing: Path, masks: Path, out: Path, keep: Path | None = None,
          joints: Path | None = None, crossed: bool = False) -> dict:
    """What a small drawing is worth. When nothing is wrong with it, writes ``start.png`` and ``free.png`` for the large one,
    ``still.png`` and ``greyed.png``, what `show` calls so as large as that, ``new.png``, where she is, ``round.png``, the whole of the
    small one's place as the large one is made in it, and ``judge.json``, which has ``dressed`` when a piece of her old clothes is drawn
    again.

    Args:
        joints: Her 17 joints in the drawing: they tell what her limbs rest on and which of them move by themselves.
        crossed: Whether one of her legs is laid over the other.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    given = json.loads((Path(shown) / 'show.json').read_text(encoding='utf-8'))
    given.pop('stand', None)        # (the shapes of her limbs have done their work: beside what is drawn now lies the room)
    scene, moments, figure, parts = dressing._figure_of(rig, still, keep, given['hers'], room=given.get('room'),
                                                    listed=given.get('listed'))
    bare, place = _bared(scene, moments, figure, parts, given), tuple(given['place'])
    bare.ends = _ends(scene, moments, figure, parts, bare, given)
    wide = tuple(given.get('wide') or place)
    found, size = _masks(masks, place, scene.size, wide), (place[2] - place[0], place[3] - place[1])
    drawn = bare.room.copy()
    small = _part_of(_drawing(drawing, given).convert('RGB'), place, wide)
    drawn[place[1]:place[3], place[0]:place[2]] = np.asarray(small.resize(size, Image.LANCZOS), np.float32)
    her, unfinished = _read(bare, figure, drawn, found)
    if afloat := _afloat(scene, bare, figure, her.hers, unfinished):
        given = Afloat(afloat).told(given)
        bare, ends = _bared(scene, moments, figure, parts, given), bare.ends
        bare.ends = ends
    said, wrong, odd = {'new': int(her.hers.sum())}, [], 0
    if her.hers.sum() < outfit.LEAST:
        wrong.append('nothing new')
    said['again'] = _again(scene, bare, given, small, place)
    if said['again'].get('clothes', 0) > AGAIN:
        wrong.append('she has her old clothes on')
    posed = dressing._joints(joints, tuple(given['size']), wide) if joints else None
    if posed and given.get('tall'):
        left, top, right, bottom = wide
        said['tall'] = build.share(np.array(posed) - [left, top, 0], given['tall'], (right - left, bottom - top))
    if posed and given.get('joints'):
        said['build'] = build.shares(posed, given['joints'], given['wrist'])
    # (by the still only what her head does not tell: of one who is turned the shoulders look narrow, however broad they are)
    if (said.get('tall') or min(said.get('build', {}).get('shoulders', 1), said.get('build', {}).get('trunk', 1))) < build.SMALL:
        wrong.append('smaller than she is')
    if posed:
        # (a hand beyond what the camera shows is in no mask, and is not missed: nor is one that ends an arm at its edge)
        left, top, right, bottom = (at + side * bare.thick for at, side in zip(place, (1, 1, -1, -1)))
        seen = [(x, y, sure if left <= x < right and top <= y < bottom else 0.) for x, y, sure in posed]
        said['hands'] = limbs.hands(dressing._found(found, HAND_WORDS, scene.size), np.array(seen), bare.thick)
        odd = said['hands']['odd']
    odd += sum(said['again'].get(kind, 0) > AGAIN for kind in ('headwear', 'gone'))
    report = {'wrong': wrong, 'odd': odd, 'dressed': said['again'].get('clothes', 0) > SOME, 'said': said, 'posed': posed,
              'crossed': bool(crossed and posed and limbs.may_cross(np.array(posed), bare.thick)), 'thick': bare.thick} | {
        k: given.get(k) for k in ('headwear', 'hands', 'props', 'front', 'gone', 'hers', 'head', 'wrist', 'skin', 'tone', 'joints',
                                  'tall', 'room', 'crown', 'loose', 'listed', 'others', 'her_face')}
    if not wrong:
        made, about = _large(bare, figure, drawn, her, unfinished, found, place)
        made.start.save(out / 'start.png')
        as_image(showing.cut(about, place)).convert('RGB').save(out / 'round.png')
        _stills(out, scene, bare, given, np.asarray(Image.open(Path(shown) / 'worn.png')) > 127, made.place, made.size)
        _grey(made.weights).save(out / 'free.png')
        _grey(showing.cut(her.hers, made.place).astype(np.float32)).resize(made.size, Image.NEAREST).save(out / 'new.png')
        report |= {'place': list(made.place), 'size': list(made.size), 'round': list(place)}
    return _write(out, 'judge.json', report)


def count(judged: Path, drawing: Path, masks: Path) -> dict:
    """What is odd about the hands of a large drawing (`limbs.hands`), told in a moment, before the long work of `put`: a reason to
    draw again, not to refuse."""
    given = json.loads((Path(judged) / 'judge.json').read_text(encoding='utf-8'))
    left, top, right, bottom = given['place']
    size = (bottom - top, right - left)
    _drawing(drawing, given)
    if not given['posed']:
        return {'fingers': {}, 'odd': 0}
    found = _masks(masks, (0, 0, right - left, bottom - top), size)
    return limbs.hands(dressing._found(found, HAND_WORDS, size), np.array(given['posed']) - (left, top, 0), given['thick'])


def hands(judged: Path, drawing: Path, masks: Path, out: Path) -> dict:
    """Writes the close-ups in which the hands of a large drawing are drawn once more (`closeup.asked`), every hand of it, for so small
    in the picture none has clear fingers: ``<n>/start.png``, what the model draws on, ``<n>/free.png``, how early each pixel of it is
    let go, and ``hands.json``: their boxes in the drawing, their sizes and the arms they end, and ``beyond``, how many odd things
    no close-up mends: a wrist without a hand, a hand with a finger too many that is not found again. The driver draws all of her
    again then."""
    judged = Path(judged)
    given = json.loads((judged / 'judge.json').read_text(encoding='utf-8'))
    arms, beyond = closeup.wanted(count(judged, drawing, masks))
    told = []
    if given['posed']:
        picture, found, joints, thick = _in_the_drawing(given, drawing, masks)
        told = closeup.asked(
            picture, dressing._found(found, HAND_WORDS, picture.size[::-1]), joints, thick,
            np.asarray(Image.open(judged / 'free.png').convert('L').resize(picture.size), np.float32) / 255, Path(out))
    Path(out).mkdir(parents=True, exist_ok=True)
    beyond += len(arms - {arm for hand in told for arm in hand['arms']})
    return _write(Path(out), 'hands.json', {'hands': told, 'beyond': beyond})


def laid(judged: Path, drawing: Path, masks: Path, asked: Path, number: int, made: Path, seen: Path, out: Path) -> dict:
    """Lays the close-up `made` of the hand `number` into the large drawing (`closeup.laid`): ``drawing.png`` and ``masks`` in `out`, and
    ``laid.json``, which says what is `wrong` with a close-up that does not fit there; both are then as they were. The next hand is
    laid into what this wrote, and `count` and `put` take it for the drawing.

    Args:
        drawing: The large drawing, or the ``drawing.png`` this wrote for another hand, with its ``masks``.
        asked: The folder `hands` wrote.
        seen: The segmenter's masks of `made`: ``hand`` and ``finger``.
    """
    given, asked, out = json.loads((Path(judged) / 'judge.json').read_text(encoding='utf-8')), Path(asked), Path(out)
    told = json.loads((asked / 'hands.json').read_text(encoding='utf-8'))['hands'][number]
    picture, found, *_ = _in_the_drawing(given, drawing, masks)
    side = told['size'][0]
    close = _masks(seen, (0, 0, side, side), (side, side))
    picture, found, wrong = closeup.laid(picture, found, told, Image.open(asked / str(number) / 'free.png'), _drawing(made, told), close)
    (out / 'masks').mkdir(parents=True, exist_ok=True)
    picture.save(out / 'drawing.png')
    for word, mask in found.items():
        _grey(mask.astype(np.float32)).save(out / 'masks' / f'{word}.png')
    return _write(out, 'laid.json', {'wrong': [wrong] if wrong else []})


def _in_the_drawing(given: dict, drawing: Path, masks: Path):
    """A large drawing, its masks, her joints in it (None when they are not told) and how wide her wrist is there, in its pixels."""
    picture = _drawing(drawing, given).convert('RGB')
    left, top, right, _ = given['place']
    larger = picture.width / (right - left)
    joints = (np.array(given['posed'], float) - (left, top, 0)) * (larger, larger, 1) if given['posed'] else None
    return picture, _masks(masks, (0, 0, *picture.size), picture.size[::-1]), joints, given['thick'] * larger


def _large(bare: Bare, figure: dict, drawn: np.ndarray, her: reading.Body, unfinished: np.ndarray, found: dict[str, np.ndarray],
           within: tuple[int, int, int, int]) -> tuple[placing.Large, np.ndarray]:
    """What the large drawing is made from: the small one's figure in the rig's own room, with the shadow she casts there, under the
    rig's own head. And the scene as it is there, also beyond the large one's place: a shadow may reach further."""
    scene, clothes, none = bare.scene, copy(bare.clothes), her.hers & False
    clothes.bare = bare.room
    keep = grow(outfit.features(scene, figure, found.get('face', none)), 2) & ~grow(her.before, 4)
    away, stays = far(her.hers), bare.ahead & ~grow(her.before, 4)
    paste = step(1 - (away - 6) / 18) * (1 - soft(stays, 1))
    # (where the rig has no room behind the old clothes the small drawing has one)
    empty = grow(uncovered(scene.pieces(clothes.old, scene.everything)) > CRACK, 3)
    paste = np.max([paste, soft(empty, 1.5), soft(grow(unfinished, 2), 1.5)], axis=0)[..., None]
    dense, colour = shades.cast(scene, clothes, bare.ahead, drawn, her.hers, unfinished)
    falls = (dense * ~bare.ahead)[..., None]
    own = np.where((bare.trunk & ~bare.ahead)[..., None], bare.room, bare.picture)      # (under all of her own hair, as the small one)
    picture = (own * (1 - falls) + colour * falls) * (1 - paste) + drawn * paste
    weights = np.maximum(placing.START * step(1 - (away - 18) / 24), placing.FINISH * step(1 - (far(clothes.worn) - 8) / 30))
    weights *= 1 - soft(grow(stays, 1), 1.5)
    hands = dressing._found(found, ('hand', 'finger'), scene.size) & her.hers
    weights = np.where(grow(hands, 6), np.minimum(weights, HANDS), weights)
    # round her, for more pixels on her, and with all of her head: the drawing has to see whose body it is
    rows, cols = np.nonzero(her.hers | her.before)
    over, beside = np.nonzero(bare.ahead) if bare.ahead.any() else (rows, cols)
    place = (max(within[0], min(int(cols.min()) - ROUND, int(np.percentile(beside, 1)))),
             max(within[1], min(int(rows.min()) - ROUND, int(over.min()) - 8)),
             min(within[2], max(int(cols.max()) + ROUND, int(np.percentile(beside, 99)))), min(within[3], int(rows.max()) + ROUND))
    size = showing.drawn_at(place, outfit.PIXELS)
    fit = lambda a: cv2.resize(showing.cut(a, place).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    start = as_image(showing.cut(picture, place)).resize(size, Image.LANCZOS)
    return placing.Large(place, size, start, placing.by_cells(np.clip(fit(weights), 0, 1), fit(keep) > .1)), picture


def put(rig: Path, still: Path, judged: Path, drawing: Path, masks: Path, out: Path, keep: Path | None = None) -> dict:
    """Takes the large drawing apart and writes the plan (`plan.save`), ``still.png`` and ``put.json``: what is wrong with it
    (nothing when the list is empty) and the measures."""
    out, judged = Path(out), Path(judged)
    out.mkdir(parents=True, exist_ok=True)
    given = json.loads((judged / 'judge.json').read_text(encoding='utf-8'))
    if given['wrong']:
        raise PoseError(f"the small drawing was refused: {', '.join(given['wrong'])}")
    scene, moments, figure, parts = dressing._figure_of(rig, still, keep, given['hers'], every=True, room=given.get('room'),
                                                    listed=given.get('listed'))
    if given.get('others') is None:      # (judged before her other heads were told)
        given['others'] = outfit.other_heads(scene, moments, figure, set(given['headwear']))
    bare, found = _bared(scene, moments, figure, parts, given), _masks(masks, tuple(given['place']), scene.size)
    bare.ends = _ends(scene, moments, figure, parts, bare, given)
    made = placing.Large(tuple(given['place']), tuple(given['size']), Image.open(judged / 'start.png'),
                         np.asarray(Image.open(judged / 'free.png'), np.float32) / 255)
    about = bare.room.copy()
    left, top, right, bottom = given['round']
    about[top:bottom, left:right] = np.asarray(Image.open(judged / 'round.png').convert('RGB'), np.float32)
    plan_of = lambda bare, given: planned(scene, moments, figure, parts, bare, _drawing(drawing, given), made, about, found, given)
    plan = None
    try:
        while plan is None:
            try:
                plan = plan_of(bare, given)
            except Afloat as loose:     # (a lock may hang on another one that goes)
                if loose.slots <= set(given.get('loose') or ()):
                    raise
                given, ends = loose.told(given), bare.ends
                bare = _bared(scene, moments, figure, parts, given)
                bare.ends = ends
    except planning.NothingNew:
        return _write(out, 'put.json', {'wrong': ['nothing new']})
    planning.save(plan, scene, moments, out)
    measures, wrong = checks.check(scene, moments, plan, plan.notes['drawn'], drawn_on=plan.notes['scene']), []
    if measures['still']['share'] > UNLIKE:
        wrong.append('the still is not the drawing')
    if measures['empty']['pixels'] > EMPTY:
        wrong.append('a hole at ' + measures['empty']['at'])
    picture = checks.Player(scene, moments, plan, scene.everything).picture('still')
    behind = Image.new('RGBA', picture.size, (int(GREY),) * 3 + (255,))
    behind.alpha_composite(picture)
    behind.convert('RGB').save(out / 'still.png')
    return _write(out, 'put.json', {'wrong': wrong, 'measures': measures, 'turns': [turn.name for turn in plan.turns]})


class Afloat(Exception):
    """Pieces of her hair that hang in the air beside her new body: the rig has no more of them than showed round the old one."""

    def __init__(self, slots: set[str]):
        super().__init__(', '.join(sorted(slots)))
        self.slots = slots

    def told(self, given: dict) -> dict:
        """What `show` found out, without them."""
        return given | {'gone': sorted({*given['gone'], *self.slots}), 'front': sorted(set(given['front']) - self.slots),
                        'loose': sorted({*(given.get('loose') or ()), *self.slots})}


def _locks(figure: dict, slots: set[str]) -> set[str]:
    """Those of the `slots` that are locks of hers: her figure's, and those named as one of these is but for its number. The end of
    her braid comes out so far from her, from behind what she wears, that the rig's picture does not count it to her."""
    stem = lambda slot: re.sub(r'[\W_\d]+$', '', slot.lower())
    own = {slot for slot in figure['slots'] if outfit.lock(slot) and 'shadow' not in slot.lower()}
    named = {stem(slot) for slot in own}
    others = figure.get('others', {}).get('slots', set())
    return own | {slot for slot in slots - others if outfit.lock(slot) and 'shadow' not in slot.lower() and stem(slot) in named}


def _afloat(scene: Scene, bare: Bare, figure: dict, hers: np.ndarray, painted: np.ndarray) -> set[str]:
    """The pieces of her hair that hung on to her in the still and touch nothing of her any more, neither themselves nor by another: her
    new body lies elsewhere, or the drawing has the room (`painted`) where they ran up to her. And those of which nothing shows but a cut
    end, that lay under her old clothes and comes out from behind her now with no other hair beside it: nobody was to see that."""
    clothes, everything = bare.clothes, scene.everything
    union = lambda masks: np.any([hers & False, *masks], axis=0)
    shows = lambda piece: piece.whole(piece.seen > .3)
    apart = lambda mask: blobs(closed(mask, TOUCHES))[0]
    pieces = scene.pieces((), everything)
    locks = _locks(figure, {piece.slot for piece in pieces})
    was = [piece for piece in pieces if piece.slot in figure['slots'] or piece.slot in clothes.old or piece.slot in locks]
    hair = [piece for piece in scene.pieces(clothes.old, everything) if piece.slot in locks and piece.slot not in bare.below]
    covers, now = grow(painted, TOUCHES), {}      # (the rim of a strand that is left beside what is painted over it holds nothing)
    for piece in hair:
        now[piece.slot] = now.get(piece.slot, False) | shows(piece) & ~(hers & (piece.index < bare.level)) & ~covers
    before, after = apart(union(map(shows, was))), apart(union(now.values()) | hers | bare.ahead)
    held, holds = set(np.unique(before[bare.ahead]).tolist()) - {0}, set(np.unique(after[hers | bare.ahead]).tolist()) - {0}
    # (a rim of it that is left beside her holds the rest of it no more)
    on = lambda labels, mask, them: int(np.isin(labels[mask], list(them)).sum())
    out = {slot for slot, mask in now.items() if mask.sum() >= LOOSE and on(before, mask, held)
           and on(after, mask, holds) < max(LOOSE, .1 * mask.sum())}
    alone, seen = apart(union(now.values()) | bare.ahead), union(shows(piece) for piece in pieces if piece.slot in now)
    long, known = (np.bincount(alone[mask], minlength=alone.max() + 1) for mask in (alone > 0, seen & (alone > 0)))
    ends = set(np.flatnonzero(known < .5 * long).tolist()) - set(np.unique(alone[bare.ahead]).tolist()) - {0}
    for piece in hair:
        mask = now[piece.slot]
        if (mask.sum() >= LOOSE and piece.index < bare.level and on(alone, mask, ends) > .9 * mask.sum()
                and breaks_off(piece, mask & ~seen & ~grow(hers, TOUCHES))):
            out.add(piece.slot)
    return out


def planned(scene: Scene, moments: Moments, figure: dict, parts: dict, bare: Bare, drawing: Image.Image, made: placing.Large,
            about: np.ndarray, found: dict[str, np.ndarray], given: dict, log=lambda *a: None) -> Plan:
    """The plan of a large drawing.

    Args:
        scene: The rig's own, with all of her hair.
        about: The scene the drawing was made in, also beyond its place.
        given: What `judge` wrote.
    """
    clothes, edge = _but_for_mends(bare, scene.size), scene.painted()
    drawn = dressing.in_her_tone(placing.over(drawing, made, about), made, found, given)
    drawn, found = outfit.to_the_edge(drawn, edge), {word: outfit.to_the_edge(mask, edge) for word, mask in found.items()}
    as_drawn, hair = drawn, found.get('hair', np.zeros(scene.size, bool))
    her, unfinished = _read(bare, figure, drawn, found)
    slots, thing = _in_her_new_hands(scene, bare, figure, given, found, her)
    if slots:       # (they go as her old clothes do, and all of the thing is drawn anew)
        rig, given = clothes.bare, given | {'gone': sorted({*given['gone'], *slots})}
        bare = _lifted_too(scene, moments, figure, parts, bare, given, set())
        clothes = _but_for_mends(bare, scene.size)
        her, unfinished = _read(bare, figure, drawn, found, (rig, thing))
    hers = her.hers & ~_as_in_the_rig(made, drawn, clothes.bare, her.hers)
    if hers.sum() < outfit.LEAST:
        raise planning.NothingNew
    if afloat := _afloat(scene, bare, figure, hers, unfinished):
        raise Afloat(afloat)
    if slots := _over_her(bare, figure, hers):
        shown, bare = bare, _lifted_too(scene, moments, figure, parts, bare, given, slots)
        hung = shown.ahead & ~bare.ahead
        # (the model had those on her head: beside the rig's it has them again)
        hung |= grow(hung, seams.ASTRAY) & found.get('hair', hers & False) & ~bare.ahead
        clothes, drawn = _but_for_mends(bare, scene.size), np.where((hung & ~hers)[..., None], bare.clothes.bare, drawn)
        unfinished &= ~hung
    if bare.unmended is not None:       # (a drawing that was made without the mends may have the room there)
        of_her = hers & dressing.clothed(found, scene.size) & ~grow(_seen_beside(drawn, bare.unmended, hers, ~hers, scene.size[1]), 1)
        again = roots.room_again(drawn, bare.unmended, bare.mends, TINTED * reading.ROOM, of_her)
        drawn, hers = np.where(again[..., None], clothes.bare, drawn), hers & ~again
    if given.get('loose'):
        lies = grow(np.any([piece.whole(piece.seen > .02) for piece in scene.pieces((), scene.everything) if piece.slot in given['loose']], axis=0), 3)
        drawn, unfinished = np.where((lies & ~hers)[..., None], clothes.bare, drawn), unfinished & ~grow(lies, 3)
    room = copy(clothes)
    room.bare = bare.room
    kept, aside = _finished_hair(bare, figure, hers, found)
    if kept.any():
        drawn = np.where((kept | aside)[..., None], clothes.bare, drawn)
        unfinished = shades.unfinished(room, bare.ahead | kept, drawn, hers, bare.ends, _leant_on(bare, figure, hers))
    drawn, again, hers, filled = _in_her_hair(bare, figure, hers, found, drawn)
    unfinished, found = unfinished & ~again | filled, found | {'hair': found.get('hair', filled) | filled}
    dense, colour = shades.cast(bare.scene, room, bare.ahead, drawn, hers, unfinished)
    if bare.below:      # her tail lies under her as the rig has it
        lies = np.any([hers & False] + [piece.whole(piece.seen > .02) for piece in bare.scene.pieces(clothes.old, scene.everything)
                                        if piece.slot in bare.below], axis=0) | bare.longer()
        drawn = np.where((grow(lies, 3) & ~hers)[..., None], bare.tailed, drawn)
        unfinished &= ~grow(lies, 6)
    if bare.hung is not None:       # (a lock before her that is drawn a few px aside is no hair behind her there)
        aside = hair & grow(bare.hung, seams.ASTRAY) & ~bare.hung & (np.abs(as_drawn - clothes.bare).max(-1) > outfit.PAINTED)
    left = bare.left & ~grow(hers, 3)
    drawn = np.where(left[..., None], clothes.bare, drawn)       # (the shadows of her old pose are gone from the room's own paint)
    clothes.stays = clothes.stays & ~her.before
    head = bare.ahead & ~grow(her.before, 3)
    # (beside a limb that lies on her hair that hair is under her: the limb ends there with its own outline)
    over = head & ~grow(her.before, NECK + 6)
    raw = drawn
    drawn, hers = _under_her_chin(np.where(head[..., None], clothes.bare, drawn), hers, head, clothes.bare, found.get('girl', hers & False), over, drawn,
                                  found.get('hair'), found.get('face'), bare.ahead)
    drawn = np.where((bare.ahead & ~head & ~hers)[..., None], clothes.bare, drawn)      # (round such a limb her head is as it was)
    hangs = _hangs_before_her(bare.scene, bare.level, clothes.old)
    raised = dressing._found(found, ('arm', *HAND_WORDS), scene.size)
    drawn, hers = _without_strands(drawn, hers, found, head, clothes.bare, hangs, again)
    rest = bare.scene.pieces(clothes.old, scene.everything)       # (a lock that hangs before her is none behind her)
    behind = np.isin(owners(rest), [i for i, piece in enumerate(rest) if piece.slot in figure['slots'] and outfit.hairy(piece.slot)])
    behind |= _mends_in(bare, scene.size)
    hole = _hair_in_her(hers, head, found.get('hair', hers & False), behind, bare.thick, raised, bare.trunk)
    limb = dressing._found(found, ('arm', *HAND_WORDS, *LEG_WORDS), scene.size)
    drawn, hers = _whole_there(drawn, hers, hole, head, dressing._found(found, WORDS, scene.size), limb), hers | hole
    own = _of_its_own(bare, figure, hers, head, found.get('hair', hers & False)) & ~filled
    drawn = np.where((own & ~unfinished)[..., None], clothes.bare, drawn)
    if (gaps := own & unfinished).any():        # (the room as the drawing goes on with it, round that hair)
        drawn = np.where(gaps[..., None], nearest_paint(np.float32(drawn), ~(grow(hers | head | own, 2))), drawn)
    if bare.hung is not None:
        drawn = _but_for_their_rims(raw, drawn, hers, bare.hung & ~hers, own & ~(hers | head), found.get('hair', hers & False),
                                    dressing._found(found, HAND_WORDS, scene.size) | her.before)
    was, (drawn, hers, head) = hers, _under_her_locks(bare, drawn, hers, head, her.before, edge, own, raised)
    her.limb = her.limb | _of_the_same(was & grow(raised, OUTLINE), was, hers & ~was & grow(her.before, round(bare.thick)))
    if bare.hung is not None:
        drawn, hers = _up_to_her_locks(drawn, hers, aside & ~head)
    hers |= _between_locks(bare, drawn, hers, head, unfinished | left)
    head |= bare.ahead & ~hers & grow(her.before, 3)         # (up to the outline of such a limb her head is the rig's again)
    posed = np.array(given['posed']) if given['posed'] else None
    hands, legs = (dressing._found(found, words, scene.size) for words in (HAND_WORDS, LEG_WORDS))
    front = _before_her_hair(bare, her, head, hands, legs, posed, hangs, drawn)
    front = _with_its_outline(front, hers, head & ~grow(her.before, NECK + OUTLINE))
    drawn = _room_between_strands(drawn, bare.ahead, hers, unfinished | left)
    freer = outfit.Freer(head, unfinished | left, left, front, set(clothes.groups['trunk']), bare.level, kept=kept, hands=hands,
                         light=tone.light(drawn, hers, found, given.get('tone'), given.get('skin'), bare.thick),
                         mended=[(_level(mend), mend.mask(scene.size), mend.behind) for mend in bare.mends],
                         cloth=tone.clothed(drawn, hers, dressing._found(found, CLOTHES, scene.size)))
    layers, turns, base = _hung(scene, moments, figure, parts, bare, hers, her, drawn, found, posed, given['crossed'], log)
    under = _falls_on(scene, figure, bare, dense) if dense.max() > FALLS else None
    if under is not None:       # (the room as it is without it: the shadow is a sheet of its own, over all that is drawn no higher)
        pieces = bare.scene.pieces(clothes.old, scene.everything)
        higher = np.array([piece.index > under.index for piece in pieces] + [False])[owners(pieces)]
        freer.shaded, freer.falls, seen = drawn, under.index, np.where(hers | bare.ahead | higher, 0, dense)
        drawn = np.float32(np.clip((drawn - colour * seen[..., None]) / (1 - seen[..., None]), 0, 255))
    people = {word: found.get(word, hers & False) for word in PEOPLE}
    # (below her head she is what was read as hers: the rest of that mask is the rim of a gap)
    people['girl'] = people['girl'] & ~her.not_hers & (people['hair'] | people['face'] | head) | hers
    clothes.hands, clothes.wrists = set(), clothes.wrists & False
    plan = outfit.dress(bare.scene, moments, clothes, drawn, layers, people, figure, parts, log, freer)
    if freer.light is not None:
        plan.notes['drawn'] = np.where(plan.notes['part'][..., None], freer.light(plan.notes['drawn']), plan.notes['drawn'])
    plan.turns = turns
    plan.hidden = sorted({*plan.hidden, *(slot for other in given.get('others') or () for slot in other['hats'])})
    # (what moves away from under her, as the sea far behind her does, shows her shadow lying bare in another shot: she casts none there)
    if under is not None and outfit._slides(moments, under.slot, base, dense > .012) < outfit.SLIDES_OUT:
        _cast(plan, moments, under, seen, dense, colour)
    _tailed(plan, scene, moments, parts, bare, hers, base)
    plan.parts.extend(_mended(moments, bare))
    plan.notes['scene'] = bare.scene
    if given.get('room'):
        plan.parts.extend(ground.sheets(scene, moments, Path(given['room'])))
    plan.parts.sort(key=lambda part: part.level)
    return plan


def _but_for_mends(bare: Bare, size: tuple[int, int]):
    """What was taken off her; where her hair is mended nothing is missing, and no patch is cut from the drawing."""
    if not bare.mends:
        return bare.clothes
    out = copy(bare.clothes)
    out.worn = out.worn & ~np.any([mend.mask(size) for mend in bare.mends], axis=0)
    return out


def _in_her_new_hands(scene: Scene, bare: Bare, figure: dict, given: dict, found: dict[str, np.ndarray],
                      her: reading.Body) -> tuple[set[str], np.ndarray]:
    """The pieces of the room before her trunk that are part of a thing in her new hands (`body.held_by_her`), with those named
    as one of them is and their shadows, and where the rig paints them. The thing is one: a piece of it that stayed in the rig
    would not move with her hands."""
    none = np.zeros(scene.size, bool)
    rest = bare.scene.pieces(bare.clothes.old, scene.everything)
    others = {*figure['slots'], *figure.get('head_slots', ()), *figure.get('others', {}).get('slots', ()),
              *bare.clothes.old, *bare.over, *bare.below}
    others |= of_the_room({piece.slot for piece in rest})
    bodies, before = {}, set()
    for piece in (piece for piece in rest if piece.slot not in others):
        bodies[piece.slot] = bodies.get(piece.slot, none) | piece.body()
        if piece.index > bare.level and 'shadow' not in piece.slot.lower():
            before.add(piece.slot)
    hands = {slot for slot in bare.clothes.old if pose._is_hand(slot)} or set(given.get('hands') or ())
    held = np.any([none] + [piece.body() for piece in scene.pieces((), scene.everything) if piece.slot in hands], axis=0)
    new = dressing._found(found, HAND_WORDS, scene.size) & her.hers
    out = {slot for slot in before if reading.held_by_her(bodies[slot], new, held, her.holds, bare.thick)}
    if not out:
        return out, none
    thing = np.any([bodies[slot] for slot in out], axis=0)
    stem = lambda slot: re.sub(r'[\W\d_]+$', '', slot.lower())
    for slot, body in bodies.items():
        alike = stem(slot) in {stem(name) for name in out} and (grow(thing, reading.GRIP) & body).any()
        if alike or 'shadow' in slot.lower() and (body & thing).sum() > .5 * body.sum():
            out.add(slot)
    return out, np.any([bodies[slot] for slot in out], axis=0)


def _over_her(bare: Bare, figure: dict, hers: np.ndarray) -> set[str]:
    """The locks that her head could not do without for the drawing, and that hang before her new body, or touch it with their tip: they
    swing over it."""
    about, out = grow(hers, NECK + 1), set()
    for piece in bare.scene.pieces(bare.clothes.old, bare.scene.everything):
        if piece.index > bare.level and piece.slot in figure['slots'] and outfit.hairy(piece.slot) and 'shadow' not in piece.slot.lower():
            if (piece.body() & about).sum() > outfit.SPECK:
                out.add(piece.slot)
    return out


def _lifted_too(scene: Scene, moments: Moments, figure: dict, parts: dict, bare: Bare, given: dict, slots: set[str]) -> Bare:
    """The scene the model drew in, with more of her hair lifted off it."""
    out = _bared(scene, moments, figure, parts, given | {'front': sorted({*given['front'], *slots})})
    shown = bare.ahead & ~out.ahead
    out.hung = shown if out.hung is None else out.hung | shown
    out.waist, out.thick, out.trunk, out.level, out.over, out.ends = bare.waist, bare.thick, bare.trunk, bare.level, bare.over, bare.ends
    return out


def _mended(moments: Moments, bare: Bare) -> list[planning.Part]:
    """The sheets of the plan that mend her hair, each just under the piece it goes with, or just over it, and bent as that
    bends."""
    out = []
    for n, mend in enumerate(bare.mends):
        (x, y), (high, wide) = mend.at, mend.picture.shape[:2]
        sheet = np.zeros(bare.scene.size + (4,), np.uint8)
        sheet[y:y + high, x:x + wide] = mend.picture
        go = lambda points, slot=mend.slot: moments.as_on(slot, points)
        out.append(outfit._part(f'Patch_root_{n}', _level(mend), sheet, sheet[..., 3] > 0, go, ('finishes', mend.slot)))
    return out


def _level(mend: roots.Mend) -> float:
    """The place of a mend's sheet in the draw order."""
    return mend.index + (ground.LEVEL if mend.over else -.5)


def _as_in_the_rig(made: placing.Large, drawn: np.ndarray, room: np.ndarray, hers: np.ndarray) -> np.ndarray:
    """Where a drawing shows the rig's own: nothing of her, though the mask of her foot goes on over the hat which lies there. Wherever
    the model was held to it, and else where that runs in under the mask from beside her with no line between: what is hers and only as
    white as the wall has its outline."""
    left, top, right, bottom = made.place
    held = np.ones(drawn.shape[:2], bool)
    held[top:bottom, left:right] = placing.drawn_where(made.weights, (right - left, bottom - top))[..., 0] < .5
    same = opened(np.abs(drawn - room).max(-1) < reading.ROOM, 2)
    labels, stats = blobs(same)
    beside = np.bincount(labels[same & ~hers], minlength=len(stats))
    runs = among(labels, [n for n in range(1, len(stats)) if beside[n] > outfit.SPECK])
    return same & (held | runs & hers & (far(~hers) < RUNS_IN))


def _to_its_tip(drawn: np.ndarray, strand: np.ndarray, hers: np.ndarray) -> np.ndarray:
    """A strand that a drawing lays over her, with what the segmenter leaves out of it: the lines round it, and its tip where they come
    together. (A line that goes on further than that is one of hers, of a collar or a fold.)"""
    lines = grow(ink(drawn, FINE), 1) & hers & ~grow(strand, 2)
    labels, stats = blobs(lines)
    near = sorted(set(np.unique(labels[grow(strand, STRAND)]).tolist()) - {0})
    tips = among(labels, [i for i in near if stats[i, 2:4].max() < TIP])
    return closed(strand | tips, STRAND) & (strand | hers) if tips.any() else strand


def _mends_in(bare: Bare, size: tuple[int, int]) -> np.ndarray:
    """Where her hair goes on in a mend."""
    return np.any([np.zeros(size, bool)] + [mend.mask(size) for mend in bare.mends or ()], axis=0)


def _between_locks(bare: Bare, drawn: np.ndarray, hers: np.ndarray, head: np.ndarray, unfinished: np.ndarray) -> np.ndarray:
    """What shows of her between the locks that were lifted, or between them and her head: now that she goes on under those, she is all
    round it. (Where the drawing has the room there, that is seen through a gap.)"""
    out = hers & False
    if bare.hung is None:
        return out
    under_them, off = hers & bare.hung, np.abs(drawn - bare.clothes.bare).max(-1) > outfit.PAINTED
    labels, stats = blobs(~(hers | head), 4)
    for i in sorted(set(np.unique(labels[grow(under_them, 1)]).tolist()) - {0}):
        if outfit.SPECK // 2 < stats[i, 4] < (4 * bare.thick) ** 2:
            at = around(labels == i, 3)
            spot = labels[at] == i
            rim = grow(spot, 2) & ~spot
            if ((rim & (hers | head)[at]).sum() > ON_HER * rim.sum() and (rim & under_them[at]).sum() > SOME_OF_IT * rim.sum()
                    and (spot & off[at] & ~unfinished[at]).sum() > ON_HER * spot.sum()):
                out[at] |= spot
    return out


def _hair_in_her(hers: np.ndarray, ahead: np.ndarray, hair: np.ndarray, behind: np.ndarray, thick: float = 0.,
                 raised: np.ndarray | None = None, trunk: np.ndarray | None = None) -> np.ndarray:
    """Where a drawing has a lock of its own before her with her on all sides of it, or her head: she goes on under that, and the room
    never shows there. (Not the hair down her back beside her neck, which the rig has there as well, `behind`, nor what goes on from that
    where the rig's ends.) A place that is open to that hair, runs out of the picture, or lies at an arm she raises, counts when she is
    on both sides of it: beside her neck she is on one, and an arm (`raised`) is before both. One at such an arm lies on her where her
    `trunk` is, as the model was shown that."""
    out = hers & False
    hair, body = hair & ~behind, hers if raised is None else opened(hers & ~raised, STRAND)     # (not the rim its mask leaves)
    labels, stats = blobs(~closed(hers | ahead | behind, 2), 4)
    runs_out = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])).tolist())
    for i in range(1, len(stats)):
        if stats[i, 4] > outfit.SPECK:
            at = around(labels == i, 2 * STRAND + round(2 * thick))
            hole = labels[at] == i
            if (hole & hair[at]).sum() <= ON_HER * hole.sum():
                continue
            rim = grow(hole, 2 * STRAND) & ~closed(hole, 2)
            if (rim & (behind & ~(hers | ahead))[at]).sum() > GOES_ON * rim.sum():
                continue
            if i in runs_out or (rim & (behind & ~(hers | ahead) | hers & ~body)[at]).sum() > SHUT * rim.sum():
                on_her = _between(hole, body[at], max(1, round(2 * thick))).sum() > LOCK_ON_HER * hole.sum()
            else:       # (a slit between two locks of her head shows what is behind her)
                on_her = (rim & hers[at]).sum() > LOCK_ON_HER * (rim & (hers | ahead)[at]).sum()
            at_arm = raised is not None and (rim & (hers & raised)[at]).sum() > SHUT * rim.sum()
            if on_her or at_arm and trunk is not None and (hole & trunk[at]).sum() > ON_HER * hole.sum():
                out[at] |= grow(hole, 2) & ~(hers | ahead | behind)[at]
    return out


def _whole_there(drawn: np.ndarray, hers: np.ndarray, holes: np.ndarray, head: np.ndarray, cloth: np.ndarray,
                 limb: np.ndarray | None = None) -> np.ndarray:
    """A drawing with one thing of hers in each of these holes, that which most of what lies round it is, her skin or her clothes: her
    neck goes on up to the collar, and the line where the other begins stays. A lock that ends at an arm or a leg (`limb`) hangs behind
    that, on her clothes; only one with the same limb on both its sides hangs before it."""
    labels, stats = blobs(holes)
    for i in range(1, len(stats)):
        at = around(labels == i, 8 * STRAND)
        spot = labels[at] == i
        ring, worn = grow(spot, 3 * STRAND) & hers[at] & ~spot, cloth[at]
        same = worn if (ring & worn).sum() > .5 * ring.sum() else ~worn
        lines, arm = spot & False, limb[at] & hers[at] if limb is not None else spot & False
        if same is worn and (ring & arm).any() and (ring & worn & ~grow(arm, OUTLINE)).sum() > outfit.SPECK:
            if _between(spot, arm, round(2 * far(~spot).max()) + 3 * STRAND).sum() < .5 * spot.sum():
                same = worn & ~grow(arm, OUTLINE)
                lines = grow(ink(drawn[at], FINE), 1) & hers[at] & ~cloth[at] & ~grow(arm, OUTLINE)      # (its own outline is in no mask)
        lies = (spot | grow(spot, STRAND) & same | grow(spot, STRAND + OUTLINE) & lines) & ~head[at]
        lies |= grow(_to_its_tip(drawn[at], lies, hers[at] & same & ~grow(hers[at] & ~same, 2)), 1) & same & hers[at] & ~head[at]
        sound = hers[at] & ~holes[at] & ~lies & same & ~grow(ink(drawn[at], FINE), 1)
        if sound.any():
            near, share = nearest_paint(np.float32(drawn[at]), sound) * lies[..., None], np.maximum(soft(lies, STRAND / 2), 1e-3)
            drawn = drawn.copy()
            drawn[at] = np.where(lies[..., None], soft(near, STRAND / 2) / share[..., None], drawn[at])
    return drawn


def _finished_hair(bare: Bare, figure: dict, hers: np.ndarray, found: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Where her hair behind her new body is the rig's own, for it is finished there, and the room beside it where the drawing has
    the same hair a little aside: a model that may draw her anew shades her hair otherwise, and what it has of that ends at the desk
    before her, where the rig's own goes on as it swings."""
    clothes, none = bare.clothes, hers & False
    pieces = bare.scene.pieces(clothes.old, bare.scene.everything)
    whose = owners(pieces)
    has = np.isin(whose, [i for i, piece in enumerate(pieces) if piece.slot in figure['slots']])
    done = finished(clothes.bare, whose, has, clothes.worn, hers)
    # (her head before her is none of it, however well it is finished; a lock or a net of it may go on behind her, past the round of
    # her head, and that is her own hair as much as what is before her)
    ends = [i for i in done if bare.ahead[whose == i].mean() < .5]
    goes_on = np.isin(whose, [i for i in done if i not in ends and outfit.hairy(pieces[i].slot)]) & ~hers & ~bare.ahead
    kept = np.isin(whose, ends) & ~hers
    if not kept.any():
        return goes_on, none
    # (without the rim of its masks, which goes all round her and holds together what lies on both sides of her)
    labels, _ = blobs(opened((found.get('hair', none) | found.get('girl', none)) & ~(hers | has), 2))
    aside = grow(among(labels, sorted(set(np.unique(labels[grow(kept, 6)]).tolist()) - {0})), 5) & (far(kept) < ASIDE * bare.thick)
    aside &= ~closed(hers | bare.ahead, INSIDE)      # (between her chin and her collar it is her neck)
    aside &= ~_hair_in_her(hers, bare.ahead, found.get('hair', none), kept | has, bare.thick)
    return kept | goes_on, aside & ~(hers | has) & (uncovered(pieces) < CRACK)


def _no_end(line: np.ndarray, hair: np.ndarray, near: np.ndarray) -> bool:
    """Whether the rig's hair ends at a place without a line: there it was cut off under something that nobody was to see it beyond."""
    rim = hair & grow(~hair, 2) & near
    return rim.sum() >= STRAND and line[rim].mean() < BLURRED


def _seen_beside(drawn: np.ndarray, room: np.ndarray, hers: np.ndarray, hair: np.ndarray, reach: int) -> np.ndarray:
    """Where a drawing has the `room`, the rig's behind all of her, between her outline and her hair, and a mask gives that to her:
    a gap in her hair."""
    out, body = hers & False, hers & ~ink(drawn)
    seen, behind = np.float32(soft(drawn, 1)), np.float32(soft(room, 1))
    shade = np.clip((seen * behind).sum(-1) / np.maximum((behind ** 2).sum(-1), 1), .5, 1)      # (dark beside the line round her)
    room = np.abs(seen - shade[..., None] * behind).max(-1) < STEP / 2
    labels, stats = blobs(body & room)
    for i in range(1, len(stats)):
        at = around(labels == i, 3 * STRAND)
        blob = labels[at] == i
        beside = opened(body[at] & ~room[at], 1) & grow(blob, 2 * STRAND) & ~grow(blob, 1)
        if deep(blob).max() > reach or not (grow(blob, 2) & hair[at]).any() or not beside.any():
            continue
        if np.abs(np.median(drawn[at][blob], axis=0) - np.median(drawn[at][beside], axis=0)).max() >= STEP:
            out[at] |= grow(blob, OUTLINE) & hers[at] & ~grow(beside, OUTLINE)      # (up to the line round her)
    return out


def _in_her_hair(bare: Bare, figure: dict, hers: np.ndarray, found: dict[str, np.ndarray],
                 drawn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A drawing with the hair behind her new body as the rig has it, and where that is the rig's own: a model shades it anew round
    her neck, which would end in a hard edge where the rig's begins, and has the room in a gap beside it. The rig's hair may end
    under her old collar: from there its own paint goes on, and farther off what the drawing adds, in the tone of the rig's.

    Returns:
        The drawing, where it shows the rig's own hair now, where she is, and where a gap became hair that the rig has not.
    """
    clothes, again, out, free = bare.clothes, hers & False, drawn.copy(), ~hers & ~bare.ahead
    narrow = again.copy()
    pieces = bare.scene.pieces(clothes.old, bare.scene.everything)
    mine = np.isin(owners(pieces), [i for i, piece in enumerate(pieces) if piece.slot in figure['slots'] and outfit.hairy(piece.slot)])
    mine = free & np.any([mine, *(mend.mask(mine.shape) for mend in bare.mends if outfit.hairy(mend.slot))], axis=0)
    theirs = mine & ~grow(~mine & free, OUTLINE - 1)        # (its own edge is mixed with the room)
    hair, reach = theirs.copy(), max(round(GAP * bare.thick), 2 * STRAND)
    # (a lock that ends in the room with a line of the rig's own is whole there: a drawing has that line a little aside)
    aside = free & ~mine & grow(ink(clothes.bare) & mine & ~theirs, seams.ASTRAY)
    ended = grow(uncovered(pieces) > CRACK, OUTLINE + 1)    # (where the picture ends there is no edge of hair to keep)
    # (where a drawing has the room as the rig has it, between two locks, that is no hair, whatever a mask says)
    room = ~mine & (np.abs(soft(drawn, 1) - soft(clothes.bare, 1)).max(-1) < 2 * reading.ROOM)
    labels, stats = blobs(opened(found.get('hair', again) & free & ~room, 1))
    on = drawn.astype(np.float32)
    for i in range(1, len(stats)):
        at = around(labels == i, 2 * reach)
        blob = labels[at] == i
        # (past the rig's edge no farther than the drawing has hair, with its line: a ring round that would end anyhow in a gap)
        spot = grow(blob, STRAND) & (mine[at] | grow(blob, OUTLINE)) & free[at] & ~room[at]
        off = np.float32(clothes.bare[at] - drawn[at])
        same = wear(spot & theirs[at], 2) & (np.abs(off).max(-1) < STEP)
        if same.sum() < outfit.LEAST:
            continue
        further, own = np.clip(drawn[at] + soft(smoothly_on(off, same), 2), 0, 255), grow(blob, 2 * reach) & theirs[at]
        goes_on = np.float32(smoothly_on(np.float32(clothes.bare[at]), wear(own, 1)))
        far_off = np.clip(far(own) / bare.thick, 0, 1)[..., None]
        near = np.abs(further - goes_on).max(-1) < STEP      # (a light lock before it, or the room, is another thing)
        paint = np.where(near[..., None], goes_on + (further - goes_on) * far_off, further)
        # (where the drawing has no more hair than that, the rig's keeps its edge, for the paint from within has no line, and the
        # room beside it: with a line a little aside there would be bits of two)
        more = opened(blob & near & ~mine[at] & ~aside[at], 1)
        more = grow(more | grow(more, seams.ASTRAY + OUTLINE) & blob & aside[at], OUTLINE)
        own |= grow(blob, 2 * reach) & mine[at] & ~theirs[at] & ~more & ~ended[at]
        past = spot & aside[at] & ~more
        spot &= ~past
        out[at] = np.where((own | past)[..., None], clothes.bare[at], np.where(spot[..., None], paint, out[at]))
        on[at] = np.where((spot | own)[..., None], goes_on, on[at])
        again[at] |= own
        hair[at] |= own | spot & near
    if again.any():
        # (by the hair as it goes on now: a sliver that a mask has of her in it is none of her)
        gaps = _seen_beside(on, flat([piece for piece in pieces if piece.slot not in figure['slots']]), hers, hair, reach)
        hers = hers & ~gaps
        labels, stats = blobs(closed(hers | hair | bare.ahead, reach) & (free | gaps) & ~hair)
        line = np.where(grow(mine, 2), grow(ink(clothes.bare), 2), grow(ink(on) & ~grow(hers, OUTLINE), 2))
        apart = ~grow(bare.ahead, 2 + OUTLINE)      # (the line of her cheek is no end of her hair)
        for i in range(1, len(stats)):
            at = around(labels == i, 3 * STRAND)
            narrow[at] |= (labels[at] == i) & _no_end(line[at], hair[at], grow(labels[at] == i, STRAND + OUTLINE) & apart[at])
        narrow &= grow(clothes.worn, OUTLINE)       # (where nothing of the old clothes was, a gap between two locks is the rig's own)
        if narrow.any():
            rim = grow(narrow, OUTLINE) & hair & ~mine      # (it is mixed with what the drawing had there)
            paint = nearest_paint(np.where(hair[..., None], np.float32(out), on), wear(hair & ~rim, 1))
            out = np.where((narrow | rim)[..., None], paint, out)
    return out, again, hers, narrow & ~mine & ~hers


def _hangs_before_her(scene: Scene, level: float = -1., old=()) -> np.ndarray:
    """Where the rig has hair of hers hanging before her body, whose trunk has this place in the draw order, once the `old` pieces
    are gone that hid some of it: a lock may have come out below her old arm."""
    whole = copy(scene)
    whole.lifted = set()
    return np.any([np.zeros(scene.size, bool)] + [piece.whole(piece.seen > .02) for piece in whole.pieces(old, scene.everything)
                                                  if piece.slot in scene.lifted and piece.index > level], axis=0)


def _without_strands(drawn: np.ndarray, hers: np.ndarray, found: dict[str, np.ndarray], head: np.ndarray,
                     room: np.ndarray, hangs: np.ndarray, behind: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A drawing without the hair it lays over her new clothes, which go on there: the rig has her own hair in front of them, and as
    that swings a second strand would stay behind on the cloth, or a gap that has its shape.

    Args:
        hangs: Where the rig has hair of hers before her body: a lock that comes from her head is on her only there.
        behind: Where the drawing shows the rig's own hair behind her (`_in_her_hair`): that is on nothing of her.
    """
    none = hers & False
    hair, cloth, on_her = found.get('hair', none) & ~head, dressing._found(found, WORDS, hers.shape), none.copy()
    her = found.get('girl', ~none) | hers       # (what shows through the crook of her arm lies behind her: no mask of her has it)
    labels, stats = blobs(hair)
    for i in range(1, len(stats)):
        if stats[i, 4] > outfit.SMALL:
            at = around(labels == i, STRAND + 2)
            spot = labels[at] == i
            rim = grow(spot, STRAND) & ~grow(spot, 1) & ~hair[at]
            # (the inner side of a collar is taken for hair as well, but it lies at her outline and is cloth for the other words)
            if rim.any() and hers[at][rim].mean() > ON_HER and (cloth[at] & spot).sum() < (1 - ON_HER) * spot.sum() and her[at][spot].mean() > .5:
                on_her |= labels == i
    # (what a lock that comes down from her head has of her on both sides is on her too, where the rig has one before her)
    labels, stats = blobs(hair & grow(hangs, outfit.SWAY) & ~on_her)
    for i in range(1, len(stats)):
        if stats[i, 4] > outfit.SMALL:
            wide = int(np.ceil(far(labels != i).max())) + 2
            at = around(labels == i, wide)
            spot, rest = labels[at] == i, (hers & ~hair)[at]
            on = spot & closed(rest, wide)
            if on.sum() > max(LOCK_ON_HER * spot.sum(), outfit.SMALL):
                on = opened(on, 2)
                # (and up to her head what the rig's own lock hides; of the rest only what is broad stays)
                on |= spot & wear(hangs[at], 2 * STRAND) & closed(rest | head[at], wide)
                left, sizes = blobs(opened(spot & ~grow(on, STRAND), STRAND))
                broad = among(left, [n for n in range(1, len(sizes)) if sizes[n, 4] > outfit.SMALL])
                on_her[at] |= on | spot & ~grow(broad, 2 * STRAND)
    # (and the rest of such a strand, where the model has it run elsewhere than the rig's own does)
    labels, stats = blobs(hair & ~on_her)
    for i in sorted(set(np.unique(labels[grow(on_her, 2)]).tolist()) - {0}) if on_her.any() else ():
        at = around(labels == i, STRAND + 2)
        spot = labels[at] == i
        rim = grow(spot, STRAND) & ~grow(spot, 1) & ~hair[at]
        if rim.any() and hers[at][rim].mean() > ON_HER:
            on_her |= labels == i
    on_her = _to_its_tip(drawn, on_her, hers) if on_her.any() else on_her
    behind = none if behind is None else behind
    return _goes_on(drawn, hers, grow(on_her & ~behind, STRAND) & ~head & ~behind, head, room)


def _of_its_own(bare: Bare, figure: dict, hers: np.ndarray, head: np.ndarray, hair: np.ndarray) -> np.ndarray:
    """The hair that a drawing has where the rig shows the room: a model draws her more locks, beside her jaw and before her shoulder,
    and in a patch of the room they would stay in the air when hers move on. What goes on from a lock that the rig has cut off is none."""
    pieces = bare.scene.pieces(bare.clothes.old, bare.scene.everything)
    whose = owners(pieces)
    of_her = {i for i, piece in enumerate(pieces) if piece.slot in figure['slots']}
    mended = _mends_in(bare, hers.shape)
    out, taken = hers & False, hers | head | mended | np.isin(whose, list(of_her))
    line, mine = grow(ink(bare.clothes.bare), 2), np.isin(whose, [i for i in of_her if outfit.hairy(pieces[i].slot)])
    labels, stats = blobs(opened(hair & ~taken, 1))
    for i in range(1, len(stats)):
        if stats[i, 4] >= outfit.SPECK:
            spot = labels == i
            near = grow(spot, STRAND)
            cut = any(breaks_off(pieces[n], near) for n in set(np.unique(whose[near]).tolist()) & of_her) or _no_end(line, mine, near)
            if not (near & mended).any() and not cut:
                out |= spot
    return grow(out, seams.ASTRAY // 2) & ~taken & (uncovered(pieces) < CRACK)


def _but_for_their_rims(raw: np.ndarray, drawn: np.ndarray, hers: np.ndarray, hung: np.ndarray, own: np.ndarray, hair: np.ndarray,
                        limb: np.ndarray) -> np.ndarray:
    """The drawing without what it has of the locks before her beside the rig's own: a model draws them once more, a little wider,
    aside or longer. She goes on under them from the paint beside them, and a streak of hair would run across her neck there.

    Args:
        raw: The drawing, also where the rig's paint lies over it.
        hung: Where the rig's locks lie before her.
        own: What hair the drawing has besides (`_of_its_own`).
        hair: What is hair in the drawing.
        limb: Her hands, and what lies before her head: their lines are their own.
    """
    if not hung.any():
        return drawn
    at = around(hung, 2 * TIP)
    theirs, out = _beside_her_locks(raw[at], hers[at], hung[at], own[at], hair[at], limb[at]), np.float32(drawn)
    out[at] = np.where(theirs[..., None], straight_on(out[at], hers[at] & ~theirs, theirs), out[at])
    return out


def _beside_her_locks(raw: np.ndarray, hers: np.ndarray, hung: np.ndarray, own: np.ndarray, hair: np.ndarray, limb: np.ndarray) -> np.ndarray:
    """Where a drawing has the locks before her beside the rig's own, with their lines and up to their tips (`_but_for_their_rims`)."""
    may = hers & ~grow(limb, OUTLINE + 2)
    labels, _ = blobs(((seams.doubled(raw, hung, raw) | hair) & grow(hung, seams.ASTRAY) | grow(hung, 2)) & may)
    lies = hung | among(labels, sorted(set(np.unique(labels[grow(hung, 1)]).tolist()) - {0}))
    out, away, near = lies, far(lies), grow(lies, 1)
    ends = grow((hung | own) & ~grow(opened(hung | own, 2), 3), 2)
    # (their lines may be light, or of a tone that only one colour tells; from a tip they go farther than from an edge)
    for lines in (raw, *(np.abs(raw[..., i:i + 1] - of) for i in range(3) for of in (0, 255))):
        labels, stats = blobs(ink(lines, FINE) & may)
        most, tips = np.zeros(len(stats)), set(np.unique(labels[ends]).tolist())
        np.maximum.at(most, labels.ravel(), away.ravel())
        out = out | grow(among(labels, [i for i in np.unique(labels[near]).tolist()
                                        if i and most[i] <= (TIP / 2 if i in tips else seams.ASTRAY)]), 1) & may
    out = closed(out, 1) & may
    labels, stats = blobs(hers & ~out, 4)       # (and no speck of hers between them)
    return out | among(labels, [i for i in range(1, len(stats)) if stats[i, 4] < outfit.SPECK]) & grow(out, 1) & may


def _under_her_locks(bare: Bare, drawn: np.ndarray, hers: np.ndarray, head: np.ndarray, before: np.ndarray | None = None,
                     painted=None, own: np.ndarray | None = None, limb: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The drawing, where it has her, and where it has her head, with her new body going on under the locks before it that the model
    was shown on her head: they swing as those do that were lifted off, and a gap that has their shape would open there.

    Args:
        own: What hair the drawing has besides (`_of_its_own`), that nobody is to see.
        limb: Where it has her arms and hands: what of them comes before a lock (`before`) has its whole outline there, and none of it
            under that.
    """
    hung = hers & False if bare.hung is None else bare.hung & ~hers
    own = hers & False if own is None else own & ~(hers | head | hung)
    hung |= own
    # (and what shows in a slit of such a lock: the model has her old clothes there, or the room)
    slits, stats = blobs(~(hers | head), 4)
    for i in range(1, len(stats)):
        if outfit.SPECK // 2 < stats[i, 4] < bare.thick ** 2 / 4:
            at = around(slits == i, 3)
            rim = grow(slits[at] == i, 2) & (slits[at] != i)
            if (rim & hung[at]).sum() > ON_HER * rim.sum():
                hung[at] |= slits[at] == i
    hung &= far(hers) < 2 * bare.thick
    room = bare.clothes.bare
    beside = grow(head, NECK + 1) & ~head
    if before is not None:
        beside &= ~grow(before, NECK + 6)
    scraps = under.scraps(hers, beside, ~head)
    hers = hers & ~scraps
    # (a crack beside her cheek is no room)
    # (and where the picture ends she has no outline)
    left, top, right, bottom = painted or (0, 0, *hers.shape[::-1])
    shows = np.zeros(hers.shape, bool)
    shows[top + 2 * STRAND:bottom - 2 * STRAND, left + 2 * STRAND:right - 2 * STRAND] = True
    sure = lambda: _but_for_cracks(~hers & ~head & ~beside) & shows
    lies_on = hers & False if before is None or limb is None else hers & grow(limb, OUTLINE) & grow(before, round(bare.thick))
    if lies_on.any():       # (but the tip of an ear that lies over her finger is before it, with its line)
        bite, edge = under.bitten(drawn, hers, sure(), (hung | beside) & ~(head & ~hung), bare.thick)
        edge |= grow(hung, OUTLINE) & hers & bite
        lies_on, hung, hers = lies_on & ~bite, hung | edge, hers & ~edge
    # (specks that a mask has beside the outline of a hand, on the lock behind it, tell nothing of what goes on under that)
    labels, stats = blobs(hers & ~lies_on)
    near = set(np.unique(labels[grow(lies_on, seams.ASTRAY)]).tolist())
    specks = among(labels, [i for i in range(1, len(stats)) if stats[i, 4] < outfit.SPECK and i in near])
    if bare.hung is not None and specks.any():
        hung, hers = hung | specks & bare.hung, hers & ~(specks & bare.hung)
    # (beneath hair of its own she goes on only as far as her outline tells: it may lie beside her neck as well)
    hers |= _under_strands(hers, hung & ~own, head & ~hung, lies_on | under.ended(drawn, hers, sure(), (hung | beside) & ~(head & ~hung)))
    drawn = np.where((hung & ~hers | scraps)[..., None], room, drawn)
    drawn, hers = under.whole(drawn, hers, hung, beside, head & ~hung, room, sure(), 3 * bare.thick, lies_on)
    return drawn, hers, head & ~(hung & hers)


def _up_to_her_locks(drawn: np.ndarray, hers: np.ndarray, aside: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A drawing and where it has her, with her in the few px that it has a lock before her `aside` of the rig's: she lies on both sides of
    those, and neither the room nor the hair behind her shows there."""
    if not (gap := _between(aside & ~hers, hers, seams.ASTRAY)).any():
        return drawn, hers
    at = around(gap, 4 * STRAND)
    spot = grow(gap[at], 2) & (hers | gap)[at]
    drawn = drawn.astype(np.float32)
    drawn[at] = np.where(spot[..., None], straight_on(drawn[at], hers[at] & ~spot, spot), drawn[at])
    return drawn, hers | gap


def _of_the_same(limb: np.ndarray, hers: np.ndarray, more: np.ndarray) -> np.ndarray:
    """What of the places where she goes on now (`more`) is her limb's: they border on hardly anything else of her."""
    labels, stats = blobs(more)
    of_it, of_her = (np.bincount(labels[grow(mask, 1) & more], minlength=len(stats)) for mask in (limb, hers))
    return among(labels, [i for i in range(1, len(stats)) if of_it[i] > ON_HER * of_her[i]])


def _goes_on(drawn: np.ndarray, hers: np.ndarray, on_her: np.ndarray, head: np.ndarray, room: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A drawing and where it has her, with both going on under strands (`on_her`) as they are beside them."""
    if not on_her.any():
        return drawn, hers
    rest, mine = hers & ~on_her, _under_strands(hers, on_her, head)
    drawn = np.where((on_her & ~mine)[..., None], room, drawn)
    return np.where(mine[..., None], straight_on(drawn, rest, mine), drawn), rest | mine


def _but_for_cracks(free: np.ndarray) -> np.ndarray:
    """What is free without its cracks, and with its corners."""
    return free & grow(opened(free, STRAND), STRAND)


def _under_strands(hers: np.ndarray, on_her: np.ndarray, head: np.ndarray, ended: np.ndarray | None = None) -> np.ndarray:
    """Where she is under strands. What ends beside one with its own outline (`ended`) does not go on there."""
    # (where she ends under a strand, she and the room go on up to its middle; her outline goes across it)
    rest, ended = hers & ~on_her, hers & False if ended is None else ended & hers & ~on_her
    beside = _but_for_cracks(~on_her & ~head & ~rest)       # (a crack beside her cheek is no room)
    mine = on_her & (nearest_paint(np.float32(rest)[..., None], rest & ~ended | beside)[..., 0] > .5)
    labels, _ = blobs(on_her)
    for i in range(1, int(labels.max()) + 1):
        wide = 2 * int(np.ceil(far(labels != i).max()))
        at = around(labels == i, wide)
        mine[at] |= (labels[at] == i) & closed(rest[at] & ~grow(ended[at], wide), wide)
    labels, _ = blobs(mine)     # (what hangs on none of her is none of her)
    return among(labels, [i for i in np.unique(labels[grow(rest & ~ended, 1)]).tolist() if i])


def _between(spot: np.ndarray, there: np.ndarray, reach: int) -> np.ndarray:
    """What of a spot has something `there` on two sides of it, the nearest and the one across; not what lies in a corner, open to the rest."""
    if not (spot.any() and there.any()):
        return spot
    at = around(spot, 2 * reach)
    rows, cols = np.nonzero(spot[at])
    _, nearest = cv2.distanceTransformWithLabels((~there[at]).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    places = np.zeros((int(nearest.max()) + 1, 2))
    places[nearest[there[at]]] = np.stack(np.nonzero(there[at]), 1)
    way = np.stack([rows, cols], 1) - places[nearest[rows, cols]]
    way /= np.maximum(np.hypot(*way.T), 1e-6)[:, None]
    across, (height, width) = np.zeros(len(rows), bool), there[at].shape
    for turn in np.radians([-ASLANT, 0, ASLANT]):
        ray = way @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
        for far_off in range(1, reach + 1):
            y, x = np.rint(rows + ray[:, 0] * far_off).astype(int), np.rint(cols + ray[:, 1] * far_off).astype(int)
            across |= there[at][y.clip(0, height - 1), x.clip(0, width - 1)]
    out = spot.copy()
    out[at][rows, cols] = across
    return spot & closed(out, 2)


def _past_her_line(drawn: np.ndarray, hers: np.ndarray, own: np.ndarray) -> np.ndarray:
    """What a mask of her has beyond her own outline, along an edge that has one."""
    band = hers & own
    plain = band & ~ink(drawn)
    labels, _ = blobs(plain, 4)
    inside = set(np.unique(labels[grow(hers & ~own, 1) & plain]).tolist())
    return among(labels, sorted(set(np.unique(labels[grow(~hers, 1) & plain]).tolist()) - inside - {0}))


def _under_her_chin(drawn: np.ndarray, hers: np.ndarray, head: np.ndarray, room: np.ndarray, girl: np.ndarray,
                    over: np.ndarray | None = None, raw: np.ndarray | None = None,
                    hair: np.ndarray | None = None, face: np.ndarray | None = None,
                    ahead: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A drawing with her neck going on under her chin as it is a little below that, and where it has her with what neither the rig
    nor the drawing has between the two. (Where the drawing has the `room` itself there, between her chin and her collar, that is no
    crack.)

    Args:
        over: What of her head lies before her; all of it when nothing else is said.
        raw: The drawing with its own head: where the line of her chin lies in it, a little beside the rig's.
        hair: Where the drawing has hair: what of that is seen between the two is no crack.
        face: Where it has her face. Elsewhere a hand or a sleeve may end beside her hair with an outline of its own, that stays.
        ahead: All of her head, also where a limb lies before it.
    """
    over = head if over is None else over
    limb = hers & False if ahead is None else grow(hers & ahead, OUTLINE)       # (what of a limb lies before her head is no neck)
    twice = seams.doubled(raw, over, room, ahead) & ~limb if raw is not None else hers & False
    between = lambda wide: closed(hers | head, wide) & ~hers & ~head & grow(hers, 2 * wide) & grow(over, 2 * wide)
    crack = (between(NECK) | between(INSIDE) & girl) & ~grow(limb, 2 * NECK)
    off = np.abs(soft(drawn, .7) - soft(room, .7)).max(-1)
    crack &= ~grow(opened(crack & (off < np.where(grow(girl, 1), 1, SKY) * reading.ROOM), 1), 1)
    if (beside := twice & ~hers & ~head).any():         # (a second line of her head beside her: what lies beyond it goes on there)
        drawn = np.where(beside[..., None], nearest_paint(np.float32(drawn), ~grow(hers | head | beside, 2)), drawn)
    if hair is not None:
        crack &= ~opened(hair, NECK)
    # (nor is a gap between two locks one, that her finger is near to or touches)
    labels, stats = blobs(crack)
    beside = lambda mask: np.bincount(labels[grow(mask, 1) & crack], minlength=len(stats))
    crack = among(labels, np.flatnonzero(TOUCHES_HER * beside(over) <= beside(hers))[1:].tolist() if len(stats) > 1 else [])
    # (only her chin may lie so far off the neck that is drawn beneath it, not a lock)
    crack = _between(crack, hers | head, 2 * NECK) | _between(crack, hers | head, 2 * INSIDE) & (face is None or grow(face, 2 * NECK))
    labels, _ = blobs(crack)
    crack = among(labels, [i for i in np.unique(labels[grow(hers, 1)]).tolist() if i])
    if raw is not None and face is not None:
        own = under.ended(raw, hers, _but_for_cracks(~hers & ~head), over) & ~grow(face, 2 * NECK)
        own = grow(own, NECK + 2)
        crack, over, twice = crack & ~own, over & ~own, twice & ~own
        # (and she ends at that outline: what a mask of her has beyond it is the hair she is drawn on)
        past = _past_her_line(raw, hers, own)
        hers, drawn = hers & ~past, np.where(past[..., None], room, drawn)
        strip = hers & (grow(over, NECK) | twice) & ~head & ~own | crack
        sound = hers & ~grow(over, NECK) & ~twice
    else:
        strip, sound = hers & (grow(over, NECK) | twice) & ~head | crack, hers & ~grow(over, NECK) & ~twice
    if not sound.any():
        return drawn, hers | crack
    _, nearest = cv2.distanceTransformWithLabels((~sound).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    rows, cols = (np.zeros(int(nearest.max()) + 1, int) for _ in range(2))
    rows[nearest[sound]], cols[nearest[sound]] = np.nonzero(sound)
    near = far(sound) < seams.ASTRAY + NECK + 2
    return np.where((strip & near)[..., None], drawn[rows[nearest], cols[nearest]], drawn), hers | crack


def _room_between_strands(drawn: np.ndarray, ahead: np.ndarray, hers: np.ndarray, unfinished: np.ndarray) -> np.ndarray:
    """A drawing with the room going on in the narrow gaps of her head where the rig has none finished: what it has there is its own
    hair, which is not her hair here, and a patch of the room would keep it in the air when hers moves on."""
    gaps = closed(ahead, 2 * INSIDE) & ~ahead & ~hers & unfinished
    known = ~(grow(ahead | hers, 2) | unfinished | gaps)
    if not gaps.any() or not known.any():
        return drawn
    at = around(gaps, 8 * INSIDE)
    if known[at].any():
        drawn = drawn.copy()
        drawn[at] = np.where(gaps[at][..., None], nearest_paint(np.float32(drawn[at]), known[at]), drawn[at])
    return drawn


def _before_her_hair(bare: Bare, her: reading.Body, head: np.ndarray, hands: np.ndarray, legs: np.ndarray,
                     posed: np.ndarray | None, hangs: np.ndarray, drawn: np.ndarray | None = None) -> np.ndarray:
    """The limbs that come before what of her hair hangs in front of her: her legs, her hands and the forearms she raises. An upper
    arm hangs from her shoulder, and a sleeve too, so her hair falls over those. Of a lock that comes over the bend of her elbow, where
    no line parts the one from the other, the end would be cut off there: it lies over both."""
    limb = her.limb
    labels, stats = blobs(limb)         # (a scrap that is taken for an arm in the middle of her clothes is none)
    limb = among(labels, [i for i in range(1, len(stats)) if stats[i, 4] > bare.thick ** 2])
    labels, _ = blobs(limb)
    crossing = opened(limb & grow(bare.trunk, 4), 3)
    out = among(labels, sorted(set(np.unique(labels[crossing]).tolist()) - {0})) & limb & ~her.sleeves
    for a, b, c in limbs.ARMS.values() if posed is not None else ():
        if posed[[a, b, c], 2].min() > limbs.SURE:
            rows, cols = np.nonzero(out)
            points, at = np.stack([cols, rows], 1).astype(float), posed[:, :2]
            up = limbs.to_line(points, at[[a, b]])
            # (a hand at her cheek is as near to her shoulder, a folded forearm lies on the upper arm, and her knee may come up to both)
            fore = limbs.to_line(points, at[[b, c]])
            upper = (up < fore) & (up < 2 * bare.thick) & (fore > .75 * bare.thick) & ~(hands | legs)[rows, cols]
            out[rows[upper], cols[upper]] = False
    # (her neck is none of them: the line of her chin lies over it; but over her head a limb lies that comes before it)
    out = opened(out, 2) & ~((grow(head, 4) & ~hands | grow(head, 1)) & ~grow(her.before, OUTLINE))
    if drawn is not None:
        bend = grow(out, 2) & limb & ~grow(out, 1) & ~grow(ink(drawn), 2)
        labels, _ = blobs(hangs & limb)
        for n in sorted(set(np.unique(labels[bend & wear(limb, 3)]).tolist()) - {0}):
            lock = labels == n
            if (lock & out).sum() > outfit.SPECK and (lock & hands).sum() < outfit.SPECK:
                out &= ~grow(lock, outfit.SWAY)
        out = opened(out, 2)
    # only those that come near any: the rest stay at her own height, each in its order
    labels, stats = blobs(out)
    near = set(np.unique(labels[out & grow(hangs, outfit.SWAY)]).tolist())
    return among(labels, [i for i in range(1, len(stats)) if i in near and stats[i, 4] > outfit.SMALL])


def _with_its_outline(limb: np.ndarray, hers: np.ndarray, head: np.ndarray) -> np.ndarray:
    """A limb that comes before her hair, with its own outline: the few px of her that are left between it and the room, or in a hole of
    it. (Left with the rest of her they lie beneath the hair, and a lock that swings there cuts the line.)"""
    left = hers & ~limb & ~grow(head, NECK)
    return limb | left & ~opened(left, OUTLINE) & grow(limb, 2 * OUTLINE)


def _hung(scene: Scene, moments: Moments, figure: dict, parts: dict, bare: Bare, hers: np.ndarray, her: reading.Body, drawn: np.ndarray,
          found: dict[str, np.ndarray], posed: np.ndarray | None, crossed: bool, log) -> tuple[list, list[swing.Turn], object]:
    """Her new body as the layers of the rig it is laid in, the bones that turn by themselves, and the weights of her as a whole: her
    trunk hangs as her old clothes did there, and each limb goes on from it evenly. What rests on the room stays with that."""
    clothes, thick = bare.clothes, bare.thick
    old, slots = sorted(clothes.old), set(clothes.groups['trunk'])
    body = outfit.bodily(moments, figure, parts, clothes.hands)
    how = limbs.Resting([], [], [])
    if posed is not None:
        how = limbs.resting(scene, moments, figure, parts, clothes.old, hers, found, posed, thick, drawn, bare.over, bare.level)
    get = lambda *words: dressing._found(found, words, scene.size) & hers
    holds = her.holds & hers
    limbs.holding(how, holds, get('hand', 'finger'))
    laid = None
    if crossed:
        at = posed[:, :2]
        over, under = limbs.crossed(at)
        rest = opened(hers & ~grow(get('arm', 'hand', 'finger', 'leg', 'foot', 'shoe', 'sock'), 3), 4)
        arms = get('arm', 'hand', 'finger') | holds
        held, leg = limbs.taken_apart(drawn, hers, arms, get('foot', 'shoe', 'sock'), over, under, rest, thick)
        held, hands = limbs.on_the_leg(held, leg, get('hand', 'finger'))
        # (what hangs or lies on her rests on nothing of the room)
        left = [(spot & ~leg & ~held, slot, spot.sum()) for spot, slot in how.on]
        how.on = [(spot, slot) for spot, slot, all_ in left if spot.sum() > .5 * all_]
        how.hers = [spot & ~leg & ~held for spot in how.hers if (spot & ~leg & ~held).sum() > .5 * spot.sum()]
        # it swings as her old leg did, on what of her the lap is
        name = 'leg_L' if np.allclose(over[0], at[11]) else 'leg_R'
        was = parts.get(name) or parts.get('trunk') or next(iter(parts.values()))
        lap = limbs.hers_at(scene, figure, clothes.old, at[[11, 12]].mean(0), parts)
        laid = limbs.turning(scene, moments, name, over, lap, was['slots'])
        how.turns = how.turns + laid
    walk, legs = [] if posed is None or crossed else limbs.steps(scene, moments, parts, posed, thick), []
    if walk:        # (each leg goes as the old one did, and neither rests on what it goes past)
        lines, soles, arms = [line for line, _ in walk], get('foot', 'shoe', 'sock'), get('arm', 'hand', 'finger') | holds
        legs = limbs.legs_apart(drawn, hers, get(*LEG_WORDS), soles, arms, lines, thick)
        spots = legs or [hers & ~arms & (limbs.off_line(hers.shape, line[1:]) < limbs.MIDDLE * thick) for line in lines]
        how.on = [(spot, slot) for spot, slot in how.on if (spot & grow(spots[0] | spots[1], 3)).sum() < .5 * spot.sum()]
        log('walks', [sorted(was) for _, was in walk], [int(spot.sum()) for spot in spots], 'apart' if legs else 'as one')
    swing.add(moments, how.turns)
    number, trunk = moments.names.index, bare.trunk & hers
    face = outfit._hangs_on(scene, moments, figure, found.get('face', hers & False))
    lies = [(trunk & ~grow(her.limb & hers, 2), outfit.Cloth(scene, moments, slots, body)(trunk)),
            *[(spot, lambda points, slot=slot: moments.as_on(slot, points)) for spot, slot in how.on],
            *[(spot, lambda points: np.repeat(np.eye(len(moments.names))[None, face], len(points), 0)) for spot in how.face]]
    log('rests', [(slot, int(spot.sum())) for spot, slot in how.on], 'at her face', [int(spot.sum()) for spot in how.face],
        'on her', [int(spot.sum()) for spot in how.hers],
        'turns', [turn.name for turn in how.turns])
    free = [(spot, line, [number(bone) for bone in names], *where) for spot, line, names, *where in how.free
            if laid is None or not (spot & held).any()]
    hangs = hers & ~np.any([hers & False, *legs], axis=0)
    goes = [outfit.Cloth(scene, moments, was, body) for _, was in walk]
    if walk:        # (the hem goes with the leg that comes out of it, and where the two are close with the one in front)
        hems = [grow(spot, round(.5 * thick)) & hangs & ~arms if legs else spot for spot in spots]
        if legs:
            hems[0] &= ~grow(hems[1], round(thick))
        lies += [(hem, cloth(spot)) for hem, spot, cloth in zip(hems, spots, goes) if hem.any()]
    whole = limbs.Carried(scene, moments, slots, body, hangs, lies, free)
    if how.hers:        # (such a hand goes with what lies under it, but is not bent as that is)
        there = whole(hers)
        alone = [(spot, limbs.as_one(there, spot)) for spot in limbs.apart(how.hers)]
        whole = limbs.Carried(scene, moments, slots, body, hangs, lies + alone, free)
    if laid is None:
        below = [outfit.Layer(name, old, bare.level - (2 - n) * CROSSED, spot, cloth)
                 for n, (name, spot, cloth) in enumerate(zip(limbs.LEGS, legs, goes))]
        return [*below, outfit.Layer('trunk', old, bare.level, hangs, whole)], how.turns, whole(hers)
    line = np.vstack([over, over[2] + limbs.SOLE * (over[2] - over[1])])
    swings = limbs.Carried(scene, moments, slots, body, leg, [(leg, whole(hers))], [(None, line, [number(turn.name) for turn in laid], None)])
    layers = [outfit.Layer('trunk', old, bare.level, hers & ~leg & ~held, whole), outfit.Layer('leg', old, bare.level + CROSSED, leg, swings)]
    if held.any():
        roots = limbs.roots(held & ~hands, [at[list(arm)] for arm in limbs.ARMS.values()], thick)
        # (her other hand may be at her chin)
        follows = limbs.Carried(scene, moments, slots, body, held, [(hands, limbs.with_the_leg(swings, leg, hands)), (roots, whole(hers)),
                                                                    *[(spot & held & ~hands, whole(hers)) for spot in how.face]],
                                gives=False)
        layers.append(outfit.Layer('held', old, bare.level + 2 * CROSSED, held, follows))
    return layers, how.turns, whole(hers)


def _falls_on(scene: Scene, figure: dict, bare: Bare, dense: np.ndarray):
    """The highest piece of the room under her that the shadow falls on which she casts. (Her own tail is none: the shadow lies on the
    ground below it, and would wag with it.)"""
    lies, pieces = grow(dense > .012, 2), scene.pieces((), scene.everything)
    own = owners(pieces)
    hers = {*figure['slots'], *bare.clothes.old, *bare.below}
    rooms = [piece for i, piece in enumerate(pieces) if piece.slot not in hers
             and piece.index < bare.level and (lies & (own == i)).sum() > 50]
    return max(rooms, key=lambda piece: piece.index, default=None)


def _cast(plan: Plan, moments: Moments, under, falls: np.ndarray, dense: np.ndarray, colour: np.ndarray):
    """Lay the shadow she casts on the room as a sheet of its own.

    Args:
        falls: How dense it is where it is seen; `dense` goes on under her.
    """
    lies = grow(dense > .012, 2)
    sheet = np.uint8(np.clip(np.dstack([np.broadcast_to(colour, dense.shape + (3,)), dense * 255]), 0, 255))
    plan.parts.append(_part('Cast_0', under.index + .45, sheet, lies, lambda points: moments.as_on(under.slot, points), ('casts', under.slot)))
    share = falls[..., None]
    plan.notes['drawn'] = plan.notes['drawn'] * (1 - share) + colour * share


def _tailed(plan: Plan, scene: Scene, moments: Moments, parts: dict, bare: Bare, hers: np.ndarray, body):
    """Let her tail go on to her where it went out of sight under the old clothes, and lie over her new limbs where it lay over the
    old ones."""
    if not bare.below:
        return
    pieces, tall = scene.pieces((), scene.everything), lambda sheet: np.uint8(np.clip(np.rint(sheet), 0, 255))
    if bare.root:
        root, ends = bare.root, grow(bare.longer(), 6)
        on = max((piece for piece in pieces if piece.slot in bare.below and 'shadow' not in piece.slot.lower()),
                 key=lambda piece: (piece.body() & ends).sum())
        hung = tails.hung(root, lambda points: moments.as_on(on.slot, points), body)
        plan.parts.append(_part('Tail_0', on.index - .45, tall(root.sheet), root.mask, hung, ('goes on', on.slot)))
        plan.notes['drawn'] = np.where((root.mask & ~hers)[..., None], bare.tailed, plan.notes['drawn'])
        _no_more_of_it(plan, bare.below, grow(root.mask, 2))
    limbs_ = {slot for name, limb in parts.items() if name.startswith(('arm', 'leg')) for slot in limb['slots']}
    for n, (piece, spot) in enumerate(tails.over_her(pieces, bare.below, bare.clothes.old, limbs_, hers, bare.longer()), 1):
        paint = piece.whole(piece.sample)
        cover, colour = paint[..., 3:], paint[..., :3] / np.maximum(paint[..., 3:], 1e-3) * 255
        rim = grow(spot, 1) & (cover[..., 0] > 0)
        plan.parts.append(_part(f'Tail_{n}', bare.level + tails.OVER, tall(np.dstack([colour, cover * 255])), rim,
                                lambda points, slot=piece.slot: moments.as_on(slot, points), ('lies over her', piece.slot)))
        share = cover * rim[..., None]
        plan.notes['drawn'] = plan.notes['drawn'] * (1 - share) + colour * share


def _no_more_of_it(plan: Plan, tail: list[str], root: np.ndarray):
    """Take away what was to go on under her in the place of a tail's root."""
    for part in [part for part in plan.parts if part.name.startswith('Behind_') and part.stands[1] in tail]:
        x, y = (int(v) for v in part.points.min(0))
        sheet = np.asarray(part.picture).copy()
        there = root[y:y + sheet.shape[0], x:x + sheet.shape[1]]
        sheet[:there.shape[0], :there.shape[1], 3][there] = 0
        labels, stats = blobs(sheet[..., 3] > 0)
        sheet[..., 3][among(labels, [i for i in range(1, len(stats)) if stats[i, 4] < outfit.LEAST // 4])] = 0
        part.picture = Image.fromarray(sheet)
        if not sheet[..., 3].any():
            plan.parts.remove(part)
