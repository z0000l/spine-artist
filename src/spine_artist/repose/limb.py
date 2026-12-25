"""The limb a new drawing replaces, as the rig knows it: its slots, where it hangs on the body, what it casts on the room."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .. import pose
from .binding import Moments
from .masks import blobs, grow
from .scene import Place, Scene

SIDES = ('left', 'right')
LIMBS = ('arm_L', 'arm_R', 'leg_L', 'leg_R')
JOINS = 3       # how many pieces of the trunk a limb is said to join
STEP = 4        # px of the still a pixel of the pieces' masks stands for when it is told which of them touch
LED = .1        # a piece at least this much of whose weight hangs on the other side's bones follows them
PAD = 60        # px of room round the figure
ENOUGH = 2000   # px that a segmenter saw of a slot tell of it, whatever lies beyond
OF_HER = ('top', 'bottom', 'outer', 'sleeve', 'gloves', 'socks', 'shoes')   # a take without a head: hers by such a name...
ON_HER = .5     # ...and so is a piece that lies with more than this share of itself on her
TABLE = re.compile('tables?|desk|counter')      # what things are set down on, beside her
MEETS = .05     # a thing on such a table lies there though this share of itself meets her: a bar beside her skirt
SURE = .5       # how far from one line her eyes and her mouth must lie (the sine of the angle) to tell her left from her right
A_FACE = re.compile('head|eyes?')       # what a being of its own has...
A_BODY = re.compile('body|torso|belly|neck|legs?|paws?|foot|feet|tail|wings?')  # ...beside what makes it one
WEARS = re.compile('ears?|hairs?|hairband|band|hat|hood')       # what she wears may be named after an animal
NO_BEING = re.compile('blur|bloom|glow|fx|chr|char|cut|op|ed')      # an effect on her, or a shot of her, has all the parts she has
MOST_NAMES = 1 / 3      # a word in more names than this share is what a rig calls her and all of hers


@dataclass
class Limb:
    name: str                       # the rig's own group: arm_L, leg_R; another name for a thing she wears
    slots: list[str]                # every slot of it, shown in the still or not
    shown: list[str]                # those the still shows
    joins: list[str]                # pieces of the trunk it hangs on: the coat its sleeve belongs to
    joint: tuple[float, float]      # where it hangs on the body, in pixels of the still
    body: Place                     # the box the figure fills in the still, with some room
    figure: set[str] = field(default_factory=set)               # every slot of the figure
    others: set[str] = field(default_factory=set)               # those of her other limbs
    cast: list[str] = field(default_factory=list)               # pieces of the room that carry its shadow
    pages: dict[str, Image.Image] = field(default_factory=dict)     # their pages without that shadow

    @property
    def worn(self) -> bool:
        """Whether it is a thing she wears, not a limb that was moved."""
        return self.name not in LIMBS

    def gone(self, scene: Scene) -> Scene:
        """The scene without what the limb casts on the room; what else casts there stays. A new drawing is made on this
        scene's picture without the limb's `slots`."""
        return scene.painted_from(self.pages, self.cast)


def creatures(rig: dict) -> dict[str, set[str]]:
    """The beings the rig names beside her, a cat or a bird with its Cat_01_Head, Cat_01_Body and L_Cat_01_Leg: what comes before
    the name of a head or an eye, and before that of a body or a leg as well, is one's own name. Its slots, by that word."""
    words = {slot['name']: pose._words(slot['name']) for slot in rig['slots']}
    faces, bodies = set(), set()
    for said in words.values():
        if 'shadow' not in said:
            for i, word in enumerate(said):
                faces |= set(said[:i]) if A_FACE.fullmatch(word) else set()
                bodies |= set(said[:i]) if A_BODY.fullmatch(word) else set()
    names = {word for word in faces & bodies if len(word) > 1 and pose._label(word) == 'prop' and word not in pose.SIDE_WORDS
             and not pose.CONTROL.fullmatch(word) and not NO_BEING.fullmatch(word)}
    out = {name: {slot for slot, said in words.items() if name in said and not any(map(WEARS.fullmatch, said))} for name in names}
    return {name: slots for name, slots in out.items() if len(slots) < MOST_NAMES * len(words)}


def _figure(scene: Scene, moments: Moments, hers: dict[str, float] | None = None) -> tuple[dict, dict]:
    away = moments.away if moments.spans else None
    figure = pose.figure(moments.rig, moments.still, _in_sight(scene), hers, away)
    if figure is None:
        raise pose.PoseError(f'{scene.skel.name}: no head bone found, so the figure cannot be told from the room')
    # (a being beside her is whole and by itself: a cat's legs are none of hers, and its body is no garment of hers)
    figure['creatures'] = creatures(moments.rig)
    beings = set().union(*figure['creatures'].values())
    if beings:
        bones = {i for i, bone in enumerate(moments.rig['bones']) if set(pose._words(bone['name'])) & set(figure['creatures'])}
        figure['slots'], figure['head_slots'] = figure['slots'] - beings, figure['head_slots'] - beings
        figure['others'] = {'slots': figure['others']['slots'] | beings, 'bones': figure['others']['bones'] | bones - {figure['head']}}
    # a hand may ride a bone outside the figure's branch (an IK target, a hand held at the chin): its name says whose
    named = {s['name'] for s in moments.rig['slots'] if pose._arm_side(s['name'])}
    figure['slots'] = figure['slots'] | named - figure['others']['slots']
    if away is not None:
        figure['slots'] = figure['slots'] - away | of_the_take(scene, moments, figure, hers)
        figure['slots'] -= set_down(scene, moments, figure['slots'])
    # (the glass of a window she stands at, a wall: the picture lays it over her, and it is the room's all the same)
    figure['slots'] = figure['slots'] - of_the_room(figure['slots'])
    # (what the caller says is hers, or is not)
    figure['slots'] = (figure['slots'] | moments.listed.get('hers', set())) - moments.listed.get('not_hers', set())
    figure['head_slots'] = figure['head_slots'] - moments.listed.get('not_hers', set())
    parts = pose.groups(moments.rig, figure, moments.still)
    for name in parts:
        parts[name]['slots'] = parts[name]['slots'] - (away or set())
    # what a hand holds goes with it, though a bone of the room carries it
    figure['slots'] = figure['slots'] | parts['arm_L']['held'] | parts['arm_R']['held']
    for one, other in (('arm_L', 'arm_R'), ('arm_R', 'arm_L'), ('leg_L', 'leg_R'), ('leg_R', 'leg_L')):
        wrong = _of_the_other(scene, moments, parts, one, other)
        parts[one]['slots'] = parts[one]['slots'] - wrong
        parts[other]['slots'] = parts[other]['slots'] | wrong
    return figure, parts


def of_the_room(slots) -> set[str]:
    """Those of the `slots` that are by their names the room's (`pose.GROUND`) and no part of her: no garment, no limb, nothing that
    has grown on her, and no shadow."""
    from .outfit import GARMENT, grown, of_hair      # (which reads this module's limbs)

    return {slot for slot in slots
            if any(map(pose.GROUND.fullmatch, pose._words(slot))) and not (grown(slot) or of_hair(slot) or pose._limb_named(slot))
            and not any(GARMENT.fullmatch(word) or word == 'shadow' for word in pose._words(slot))}


def set_down(scene: Scene, moments: Moments, hers: set[str]) -> set[str]:
    """Of the pieces counted as hers, a table or a desk, if any is, what lies on one (no name of her or her clothes,
    drawn over it, mostly on it and scarcely meeting her) and the lights whose middle lies on those."""
    pieces = scene.pieces((), scene.everything)
    tables = {p.slot for p in pieces if any(TABLE.fullmatch(w) for w in pose._words(p.slot))}
    if not tables:
        return set()
    top = np.any([p.body() for p in pieces if p.slot in tables], axis=0)
    under = min(p.index for p in pieces if p.slot in tables)
    named = {p.slot for p in pieces if p.slot not in tables and _of_her(p.slot)}
    person = grow(np.any([np.zeros(scene.size, bool)] + [p.body() for p in pieces if p.slot in named & hers], axis=0), pose.OUTLINE)
    over = [p for p in pieces if p.slot in hers - tables - named and p.index > under]
    lying = {p.slot for p in over
             if (p.body() & top).sum() > ON_HER * p.body().sum() and (p.body() & person).sum() < MEETS * p.body().sum()}
    down = np.any([top] + [p.body() for p in over if p.slot in lying], axis=0)
    for slot in hers & scene.lights - named:     # (no piece of the picture: a light goes with what it lights)
        if (points := moments.vertices(moments.still, slot)) is not None:
            x, y = np.clip(moments.pixels(points, (0, 0)).mean(0).astype(int), 0, (scene.size[1] - 1, scene.size[0] - 1))
            if down[y, x] and not person[y, x]:
                lying.add(slot)
    return (tables & hers) | lying


def _of_her(slot: str) -> bool:
    """Whether a name tells of a part of her body or of her clothes."""
    from .outfit import for_her, grown      # (which reads this module's limbs)

    return for_her(slot) or grown(slot) or pose._label(slot) in OF_HER + ('eyes', 'face')


def of_the_take(scene: Scene, moments: Moments, figure: dict, hers: dict[str, float] | None = None) -> set[str]:
    """What a take has of her that no line of bones from her head leads to: a take may show a body without a head, drawn and
    hung beside the room. Those are the pieces the camera sees that are by their names a part of her (a limb, a garment, what
    grows on her, what she carries), and what lies for the most part on her and them: a belt, a key chain.

    Args:
        hers: Which share of what shows of each slot lies on the girl a segmenter found (`on_her`): the town outside a window lies
            behind her for the most part, and not on her.
    """
    pieces = scene.pieces((), scene.everything)
    others = figure['others']['slots'] | moments.away
    bodies: dict[str, np.ndarray] = {}
    for piece in pieces:
        if piece.slot not in others and (piece.seen > .5).any():
            bodies[piece.slot] = bodies.get(piece.slot, False) | piece.body()
    room = {slot for slot in bodies if any(pose.GROUND.fullmatch(w) or pose.NO_LIMB.fullmatch(w) for w in pose._words(slot))}
    out = {slot for slot in set(bodies) - room if _of_her(slot) and not pose.CAST_NAME.search(slot)}
    whole = np.any([np.zeros(scene.size, bool)] + [body for slot, body in bodies.items() if slot in out | figure['slots']], axis=0)
    # (a thing before her or behind her that is no larger than she is there: the room is, and shows round her)
    reach = grow(whole, pose.OUTLINE)
    for slot in set(bodies) - out - figure['slots'] - room:
        body = bodies[slot]
        if hers and hers.get(slot, 1.) < pose.HER_SHARE and pose._label(slot) != 'weapon':
            continue
        # (a gun hangs beside her: it only has to meet her)
        if (body & reach).sum() > ON_HER * body.sum() or pose._label(slot) == 'weapon' and (body & reach).any():
            out.add(slot)
    return out


def on_her(scene: Scene, girl: np.ndarray, known: np.ndarray | None = None) -> dict[str, float]:
    """Which share of what the still shows of each slot lies on the girl a segmenter found in it.

    Args:
        known: Where the segmenter looked. Beyond that nothing is known: a slot that shows mostly there, and little within, has no
            share at all.
    """
    seen: dict[str, np.ndarray] = {}
    for piece in scene.pieces((), scene.everything):
        looked = piece.seen if known is None else piece.seen * known[piece.at]
        mine = np.array([piece.seen.sum(), looked.sum(), looked[girl[piece.at]].sum()], float)
        seen[piece.slot] = seen.get(piece.slot, 0.) + mine
    return {slot: round(float(on / in_it), 3) for slot, (whole, in_it, on) in seen.items() if whole >= 1 and (in_it > .5 * whole or in_it > ENOUGH)}


def _in_sight(scene: Scene) -> dict[str, float]:
    """How much of what the camera shows is each slot's paint."""
    left, top, right, bottom = place = scene.window
    clear = np.ones(((bottom - top) // STEP + 1, (right - left) // STEP + 1), np.float32)
    out: dict[str, float] = {}
    for _, slot, at, sample in reversed(list(scene._drawn(place))):
        y, x = -at[0].start % STEP, -at[1].start % STEP
        alpha = sample[y::STEP, x::STEP, 3]
        rows, cols = (at[0].start + y) // STEP, (at[1].start + x) // STEP
        under = clear[rows:rows + alpha.shape[0], cols:cols + alpha.shape[1]]
        out[slot] = out.get(slot, 0.) + float((alpha * under).sum())
        under *= 1 - alpha
    return out


def mirrored(scene: Scene, moments: Moments) -> bool:
    """Whether the rig names her sides as the picture has them, her own left hand R: told by her eyes, which a picture always
    shows from the front. Seen from her mouth up, her own left eye is the one on the right."""
    figure = pose.figure(moments.rig, moments.still, _in_sight(scene), None, moments.away if moments.spans else None)
    bone = {s['name']: moments.names[s['bone']] for s in moments.rig['slots']}
    eyes: dict[str, list] = {'L': [], 'R': []}
    mouth: list = []
    for _, slot, at, sample in scene._drawn(scene.everything):
        if figure is None or slot not in figure['slots']:
            continue
        is_eye = re.search(r'eye|brow|iris|pupil', slot, re.I)
        side = pose._side(slot) or pose._side(bone[slot])
        lines = eyes[side] if is_eye and side else mouth if not is_eye and re.search(r'mouth|nose|lips?($|[^a-z])', slot, re.I) else None
        paint = sample[..., 3]
        if lines is not None and paint.any():      # (an eye behind her hair is where it is all the same: not only what shows counts)
            n = float(paint.sum())
            lines.append((n, (at[1].start + float((paint.sum(0) * np.arange(paint.shape[1])).sum()) / n,
                              at[0].start + float((paint.sum(1) * np.arange(paint.shape[0])).sum()) / n)))
    if not mouth or not eyes['L'] or not eyes['R']:
        return False
    left, right, low = (np.average([at for _, at in some], axis=0, weights=[n for n, _ in some]) for some in (*eyes.values(), mouth))
    up, across = (left + right) / 2 - low, left - right
    size = np.hypot(*up) * np.hypot(*across)
    return bool(size) and float(up[0] * across[1] - up[1] * across[0]) / size < -SURE


def _of_the_other(scene: Scene, moments: Moments, parts: dict, one: str, other: str) -> set[str]:
    """The slots of the limb `one` that are really the limb `other`'s: a rig may name the pieces of a right hand L_Hand.

    A limb is one body of paint. Pieces apart from the rest of their limb that touch the other one and hang in part on its
    bones belong to that one; a hand that only lies on the other arm hangs on its own bones."""
    mine, theirs = parts[one]['slots'], parts[other]['slots']
    if not mine or not theirs:
        return set()
    masks: dict[str, np.ndarray] = {}
    for _, slot, at, sample in scene._drawn(scene.everything):
        if slot in mine or slot in theirs:
            y, x = -at[0].start % STEP, -at[1].start % STEP
            small = sample[y::STEP, x::STEP, 3] > .5
            mask = masks.setdefault(slot, np.zeros((scene.size[0] // STEP + 1, scene.size[1] // STEP + 1), bool))
            top, left = (at[0].start + y) // STEP, (at[1].start + x) // STEP
            mask[top:top + small.shape[0], left:left + small.shape[1]] |= small
    masks = {slot: grow(mask, 1) for slot, mask in masks.items() if mask.any()}

    def bodies(slots) -> list[set[str]]:
        out: list[tuple[set[str], np.ndarray]] = []
        for slot in slots:
            if slot in masks:
                touching = [b for b in out if (b[1] & masks[slot]).any()]
                out = [b for b in out if not any(b is t for t in touching)]
                out.append(({slot}.union(*(t[0] for t in touching)), np.logical_or.reduce([masks[slot]] + [t[1] for t in touching])))
        return sorted((b[0] for b in out), key=lambda b: -sum(int(masks[s].sum()) for s in b))

    main, *apart = bodies(mine) or [set()]
    if not apart:
        return set()
    bones = parts[other]['bones']
    reach = np.logical_or.reduce([masks[s] for s in theirs if s in masks] or [np.zeros((1, 1), bool)])
    wrong: set[str] = set()
    for body in apart:
        led = max(sum(w for b, w in (pose._bound(moments.still, s) or {}).items() if b in bones) for s in body)
        if led >= LED and any((masks[s] & reach).any() for s in body):
            wrong |= body
    return wrong


def limb(scene: Scene, moments: Moments, which: str) -> Limb:
    """The limb `which` names: one of `LIMBS`, or 'left' or 'right' for the arm on that side of the picture."""
    if which not in SIDES + LIMBS:
        raise pose.PoseError(f'the limb must be one of {", ".join(SIDES + LIMBS)}, not {which!r}')
    figure, parts = _figure(scene, moments)
    feet = {slot: at for slot, at in pose._feet(scene.composite, figure, scene.box).items()
            if slot not in scene.lights and (slot not in figure['head_slots'] or pose._arm_side(slot))}

    def across(name: str) -> float | None:
        """Where the limb lies across the still: its upper part when that shows, for a hand may lie anywhere."""
        for words in (r'upper|shoulder|thigh', r'.'):
            xs = [feet[s][0] for s in parts[name]['slots'] if s in feet and re.search(words, s, re.I)]
            if xs:
                return float(np.concatenate(xs).mean())
        return None

    if which in SIDES:
        where = {name: across(name) for name in ('arm_L', 'arm_R')}
        if None in where.values():
            raise pose.PoseError(f'{scene.skel.name}: the rig does not name both arms')
        which = (min if which == 'left' else max)(where, key=where.get)
    slots, bones = parts[which]['slots'], parts[which]['bones']
    shown = sorted(s for s in slots if s in feet)
    if not shown:
        raise pose.PoseError(f'{scene.skel.name}: the still shows no part of {which}')
    trunk = parts['trunk']['bones']
    root = pose._shoulder(moments.rig, bones, moments.still, slots, trunk)
    if root is None:
        raise pose.PoseError(f'{scene.skel.name}: {which} hangs on no bone')
    joint = moments.pixels(np.array([moments.still['bones'][root][4:6]], np.float64), (0, 0, 0, 0))[0]
    pages, cast = pose._cast(scene.skel, scene.atlas, moments.at_rest, moments.rig, figure, parts[which], scene.composite,
                             scene.box)
    return Limb(which, sorted(slots), shown, _joined(moments, slots, shown, parts['trunk'], feet, scene.size),
                (float(joint[0]), float(joint[1])), _around(feet, scene.size), set(figure['slots']),
                set().union(*(parts[name]['slots'] for name in LIMBS if name != which)), cast, pages)


def _around(feet: dict, size: tuple[int, int]) -> Place:
    """The box of the largest body of paint among what the still shows of the figure: a rig may park spare parts of it
    elsewhere."""
    lay = np.zeros((size[0] // STEP + 1, size[1] // STEP + 1), bool)
    for xs, ys in feet.values():
        lay[ys // STEP, xs // STEP] = True
    _, stats = blobs(grow(lay, 2))
    left, top, width, height = (int(v) * STEP for v in stats[1 + int(np.argmax(stats[1:, 4])), :4])
    return max(0, left - PAD), max(0, top - PAD), min(size[1], left + width + PAD), min(size[0], top + height + PAD)


def _joined(moments: Moments, slots, shown, trunk: dict, feet: dict, size: tuple[int, int]) -> list[str]:
    """The pieces of the trunk bound to the bones that carry the limb's joint and touching the limb."""
    still, bones = moments.still, trunk['bones']
    carry = {b for s in pose._joints(slots, still, bones) for b in (pose._bound(still, s) or {}) if b in bones}
    lay = np.zeros(size, bool)
    for slot in shown:
        lay[feet[slot][1], feet[slot][0]] = True
    lay = pose._filter(lay, pose.OUTLINE, True)
    touch = {s: int(lay[feet[s][1], feet[s][0]].sum()) for s in trunk['slots'] if s in feet and
             sum(w for b, w in (pose._bound(still, s) or {}).items() if b in carry) >= pose.JOINT_SHARE}
    return sorted((s for s, n in touch.items() if n >= pose.FINISHED), key=lambda s: (-touch[s], s))[:JOINS]
