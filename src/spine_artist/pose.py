"""Carry a pose edit of a posed still back into the rig as added parts.

An edit that moves a limb cannot be painted back: the limb's new place holds no mesh of the figure. Instead every
area the edit really changed becomes one added part, a flat mesh with the edited picture on it, whose vertices ride
the official bones that move the official parts around them; official parts the edit replaced are hidden; all else
stays official. This module only plans (`parts.json` and the part pictures): writing the skeleton is the caller's.
"""
from __future__ import annotations

import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

POSED_FRAMES = Path(__file__).with_name('posed_frames.mjs')
HEAD_BONE = re.compile(r'(^|[^a-z])head(?!set|phone|band|dress|gear|light|rest)', re.I)     # the head's bone, by the rig's own naming
# words that rigs misspell, put right before any list of words sees them (`_spelt`)
MISSPELT = (('hiar', 'hair'), ('haed', 'head'), ('tigh(?!t)', 'thigh'), ('finky', 'pinky'), ('pigtaile', 'pigtail'),
            ('ahogae', 'ahoge'),
            ('defualt', 'default'), ('ribborn|ribon', 'ribbon'), ('(?<=twin|pony|side)[_ ]*(?:tale|tail)|(?<=pig)[_ ]*(?:tale|tail)', 'tail'),
            (r'(?<![a-z])tale(?=[\W_\d]*$)', 'tail'))
FACE_BONE = re.compile(r'(^|[^a-z])face', re.I)     # ...or the face's, in a rig that names no head
HALO_BONE = re.compile(r'halo', re.I)
SIDE_WORDS = {'l': 'L', 'r': 'R', 'left': 'L', 'right': 'R', 'letf': 'L'}     # (letf: so one rig spells it)
# a limb's parts by the whole words of their names: no arm in an armour, no ring in a string or an earring
_WHERE, _KIND = r'(?:upper|lower|low|up|under|mid|forer?)?', r'(?:twist|rot|pos|ik|band|cover|frill|shadow|arm)?'
_FINGERS = r'\w*fing\w*|\w*thumb\w*|pinky|palm'
HAND_PART = re.compile(rf'(?:fore)?hands?{_KIND}|{_FINGERS}')
ARM_PART = re.compile(rf'{_WHERE}(?:arm|hand)s?{_KIND}|elbows?|wrist\w*|sleeves?|cuffs?|gloves?|{_FINGERS}')
LEG_PART = re.compile(rf'{_WHERE}(?:leg|thigh|calf)s?{_KIND}|calves|lag|knees?|shins?|foot|feet|\w*toes?|shoe\w*|boots?|'
                      r'socks?|stockings?|leggings?|heels?|ankles?|sandals?')
ARM_JOINT = re.compile(r'shoulders?|clavicle')     # where an arm hangs from: the arm's or the trunk's, by what hangs under it
FINGER = re.compile(rf'i?index|middle(?:ring|\w)?|ring|little|{_FINGERS}')     # a finger's, unless the name tells of something else that has one
NO_FINGER = re.compile(r'ears?|foot|feet|toes?|hairs?|eyes?|iris|pupil|wings?|fin|ribbon|shirts?|skirt|swimsuit|legs?|keys?|'
                       r'neck|chest|tail|halo|head|bag|gun|weapon|string|chair')
# the water of the room, whatever limb stands in it (a drop on her skin is none)
WATER = re.compile(r'(?:water)?(?:surface|wave)\w*|ripples?|splash\w*|foam')
NO_LIMB = re.compile(rf'chair|sofa|table|desk|bed|bags?|glasses|{WATER.pattern}')    # what has arms, legs or feet of its own
# what stands in the room and is never hers, though the picture has most of the little it shows of it on her: the stool under her;
# or what she has a hand on: the wheel of a car
FURNITURE = re.compile(r'chair|stool|sofa|couch|bench|table|desk|bed|car|helicopter|joystick|steering|\w*rail(?:ing)?|piano')
# what is no limb's though a limb's bones move it: hair lying on an arm, a headphone held to an ear
NEVER_LIMB = re.compile(r'\w*hairs?|(?:pony|twin|side|pig)?tails?|bangs?|braids?|ahoge|'
                        r'head\w*|face|eye\w*|ears?|halo|wings?|horns?')
LOCK = re.compile(r'(?!\w*chair)\w*hairs?|bangs?|(?:pony|twin|side|pig)tails?|braids?|ahoge|sideburns?')
FRINGE = re.compile(r'katyusha|ahoge|bangs?|sideburns?')      # what is her head's by its name alone, wherever the rig hangs it
FACE_WORD = re.compile(r'whites?|flush|line|default|def')       # what a piece of her eyes or her face may be called besides
# the animals whose ears a rig may name in one word with them, or in Japanese (mimi: an ear)
ANIMAL = re.compile(r'kemo|neko|usa|usagi|rabbit|bunny|cat|dog|fox|wolf|rat')
ANIMAL_EARS = re.compile(rf'\w*mimi|(?:{ANIMAL.pattern})ears?')
# what is part of her body and no clothes, beside her limbs and her head
GROWN = re.compile(rf'wings?|tails?|horns?|ears?|halo|{ANIMAL_EARS.pattern}')
CARRIED = re.compile(r'\w*bags?|backpack|rucksack')     # ...and what hangs on a shoulder, unless a hand holds it
TRUNK_PART = re.compile(r'torso|chest|breasts?|bust|belly|navel|waist|pelvis')      # what is no part of a head, whatever bone it rides
CONTROL = re.compile(r'head|face|ik|fk|rot|pos|root|con|ctrl|control|bone|base|add|end|sub|main|copy|light|shadow|re|back|front|up|low|upper|'
                     r'lower|top|bottom|mid|middle|center|idle|intro|start|talk|\w')     # words that name no body, an animation's too
GROUND = re.compile(r'bg|back_?ground|sky|floor|ground|wall')       # what names the room
#: Where the game's camera is in a scene, in world units (left, bottom, right, top): the box a plain room fills. A room
#: turned with the pose reaches out of it, rain falls from above it, and the shots of an opening may lie beside it.
CAMERA = -1740., -332., 1740., 2260.
CAST_NAME = re.compile(r'shadow', re.I)     # a part the rig names a shadow is cast on the room, not worn (`_cast` takes a limb's)
OWN_SHARE = .5          # a part no limb names is a limb's when that limb's bones carry at least this much of its weight
FACE_SHARE = .8         # her head's line starts at the lowest bone that carries this much of the eyes and the face
FIGURE_SHARE = .75      # the figure's root is the head's highest ancestor whose parts cover at most this much of the scene
GROUND_SHARE = .5       # ...and that carries no ground filling this much of what the camera shows
HER_SHARE = .5          # a part is hers by the picture when at least this much of what the still shows of it lies on her...
NAMED_SHARE = .25       # ...or this much of one that hangs on her and is named for a limb or a garment
HAIR_SHARE = .15        # ...or this much of a lock that hangs on something else: a segmenter leaves out much of hair that lies spread
OUTLINE = 4             # an arm's mask takes in this much round what the still shows of it, its outline with it, in pixels
FINISHED = 24           # px: a place smaller than this that a drawing changed where the old limb lay is its noise
CAST_SOFT = 4.          # how softly, in pixels, the paint a limb's bones hold of a shadow ends inside the shadow's paint
HARD = 128              # paint this solid (alpha, 0..255) right beside none ends hard: it was cut off, not ended
CAST_SHARE = .02        # a part of the room bound at least this much to a limb's bones carries what that limb casts on the room
CAST_OPACITY = .9       # ...if it only tints the room: paint more opaque than this covers what lies under it, a thing of the room
CAST_BOUND = .1         # a place of such a part bound this much to the limb's bones counts as the limb's cast whole, less in proportion
JOINT_SHARE = .1        # a part of a limb bound at least this much to the trunk's bones is the limb's joint with the body
SHADOW_REACH = 100      # a limb's shadow falls this far from the limb at most, in pixels
SHADOW_BLURS = (0, 3, 6, 12, 24)    # how soft a shadow is tried to be, as a gaussian's sigma in pixels
SHADOW_MIN = 1500       # a limb's shadow smaller than this near the limb, in pixels, is not measured
SHADOW_FIT = .5         # a shadow is the limb's cast only if the cast limb explains at least this much of it
SHADOW_DARK = .5        # a part tints the room into a shadow only if its colour is darker than this (0..1)


class PoseError(Exception):
    pass


def frames(skel: Path, atlas: Path, spec: list[dict], weights: list[str] | None = None, looks: bool = False) -> dict:
    """Pose the rig at each moment of `spec` (`posed_frames.mjs`); with `weights`, those slots' vertices' own bindings too, and
    with `looks` whatever looks otherwise than at the first moment."""
    from . import runtime

    with tempfile.TemporaryDirectory(prefix='spine-artist-') as tmp:
        file = Path(tmp) / 'frames.json'
        file.write_text(json.dumps({'frames': spec, 'weights': list(weights or []), 'looks': looks}), encoding='utf-8')
        result = runtime.node(POSED_FRAMES, atlas, skel, file)
    if result.returncode:
        raise PoseError(f'posing {Path(skel).name} failed: {result.stderr.strip()[-1000:]}')
    return json.loads(result.stdout)


def run(skel: Path, atlas: Path, animation: str, fps: int) -> dict:
    """What each slot shows at every frame of an animation (`posed_frames.mjs`): ``length`` in seconds and ``moments``."""
    from . import runtime

    with tempfile.TemporaryDirectory(prefix='spine-artist-') as tmp:
        file = Path(tmp) / 'run.json'
        file.write_text(json.dumps({'run': {'animation': animation, 'fps': fps}}), encoding='utf-8')
        result = runtime.node(POSED_FRAMES, atlas, skel, file)
    if result.returncode:
        raise PoseError(f'posing {Path(skel).name} failed: {result.stderr.strip()[-1000:]}')
    return json.loads(result.stdout)


def _tracks(animation: str | None, time: float) -> list[dict]:
    return [{'track': 0, 'animation': animation, 'time': time}]


def idle_name(animations: dict, animation: str | None) -> str | None:
    """The idle the still was posed in: the named one, else `Idle_01`, else the first one named idle."""
    if animation:
        return animation
    if 'Idle_01' in animations:
        return 'Idle_01'
    return next((n for n in animations if n.lower().startswith('idle')), None)


def _bound(frame: dict | None, slot: str) -> dict[int, float] | None:
    """The bones the part a slot shows is bound to, each with its share of the part's weights; None when not known."""
    shown = frame['slots'].get(slot) if frame else None
    if not shown or not shown.get('bones'):
        return None
    return {int(b): float(w) for b, w in shown['bones']}


def _held(size: tuple[int, int], attachment: dict, weights: list[list[float]], bones: set[int],
          others: set[int] = frozenset()) -> np.ndarray | None:
    """How much of each texel of a part the bones `bones` hold, 0..1, as the rig binds it: a measure, never a cut.

    A shadow is one painting: the rig binds its outline to the limb only as much as it sways with it, the rest to
    the room it lies on. So a place bound to `bones` at all (`CAST_BOUND`) is the limb's, less in proportion. A
    place bound to nothing that moves is the room's, but where it lies nearer to the limb's places than to any
    other moving part's, and no farther from them than they spread, it is the limb's too: the rig binds only the
    outline of a shadow to what casts it, and what lies inside goes with it.

    The measure says about where the limb's shadow is and how much of the paint is its own; where the paint is
    taken away is decided by the shadow's own shape (`shadow_fit`, `_cast`), not by this mesh.

    Args:
        size: The page's size (width, height).
        attachment: The posed part (its ``uvs`` and ``triangles``).
        weights: Per vertex of the part, the bones it is bound to (bone index, weight, ...).
        bones: The limb's bones.
        others: The bones of other moving parts (not `bones`, nor what they hang from): places bound to them are
            theirs, and nearer them than to `bones` stay.

    Returns:
        The share per texel (rows, columns); None when the vertices do not match the part's or none is bound to
        `bones`.
    """
    from .composite import _tri_map

    uv = np.asarray(attachment['uvs'], np.float32).reshape(-1, 2) * size
    if len(weights) != len(uv):
        return None
    share = np.array([sum(w for b, w in zip(row[::2], row[1::2]) if int(b) in bones) for row in weights], np.float32)
    if share.max() <= 0:
        return None
    if len(attachment.get('vertices', [])) == 2 * len(uv):
        at = np.asarray(attachment['vertices'], np.float32).reshape(-1, 2)
        theirs = np.array([sum(w for b, w in zip(row[::2], row[1::2]) if int(b) in others) > 0 for row in weights])
        mine = share > 0
        far = np.hypot(*(at[mine].max(0) - at[mine].min(0)))
        to_mine = np.hypot(*(at[:, None] - at[None, mine]).transpose(2, 0, 1)).min(1)
        to_theirs = np.hypot(*(at[:, None] - at[None, theirs]).transpose(2, 0, 1)).min(1) if theirs.any() else np.full(len(at), np.inf)
        share = np.where(~mine & ~theirs & (to_mine <= far) & (to_mine < to_theirs), CAST_BOUND, share)
    share = np.minimum(share / CAST_BOUND, 1)
    return np.clip(np.nan_to_num(_tri_map(uv, np.stack([share, share], -1), attachment['triangles'], size)[..., 0], nan=0.), 0, 1)


def _alpha(page: Image.Image) -> np.ndarray:
    return np.asarray(page if page.mode == 'RGBA' else page.convert('RGBA'))[..., 3]


def _whole(points: np.ndarray) -> np.ndarray:
    """A part's places are points, one a texel: a place none fell on between them is the part's too."""
    return _filter(_filter(points, 1, True), 1, False)


def _cast(skel: Path, atlas: Path, tracks: list[dict], rig: dict, fig: dict, limb: dict, c, box) -> tuple[dict, list[str]]:
    """The pages without what the limb `limb` casts on the room, and the parts that carried it.

    The rig's weights choose the part: a part of the room bound in part to a limb's bones that only tints what lies
    under it (dark see-through paint) holds what the limb casts there: the hand's shadow on the desk follows the
    hand. A part that covers what lies under it is a thing of the room the limb pushes, and stays whole; so does one
    that lightens the room. The figure's own parts are never touched: there a binding to the limb is cloth the limb
    pulls.

    What of the paint goes: the limb's silhouette moved and blurred the way that explains the paint the limb's bones
    hold (`shadow_fit`), a little larger, and that paint itself, the hold smoothed so it ends softly wherever it
    ends inside the paint and never along an edge of the part's mesh. A part whose paint the silhouette does not
    explain stays as it is.

    Returns:
        The pages that changed, and the slots whose paint was taken.
    """
    bones, (parents, _) = limb['bones'], _tree(rig)
    hung = set()
    for b in bones:
        while parents[b] is not None:
            b = parents[b]
            hung.add(b)
    others = set(range(len(rig['bones']))) - bones - hung
    g0 = rig['frames']['still']
    cast = [slot for slot in g0['slots'] if slot not in fig['slots'] and slot not in limb['slots'] and
            sum(w for b, w in (_bound(g0, slot) or {}).items() if b in bones) >= CAST_SHARE]
    if not cast:
        return {}, []
    bound = frames(skel, atlas, [{'name': 'still', 'tracks': tracks}], cast).get('weights') or {}
    specs = {p['name']: p for p in c.geometry['pages']}
    size = (box[3] - box[1], box[2] - box[0])
    old = np.zeros(size, bool)
    for a, mp in zip(c.geometry['attachments'], c.inverse):
        if a['slot'] in limb['slots']:
            px, py, _ = _drawn(_alpha(c.pages[a['region']['page']]), mp, box)
            old[py, px] = True
    old = _whole(_whole(old))
    sheets: dict[str, np.ndarray] = {}
    found = []
    for a, mp in zip(c.geometry['attachments'], c.inverse):
        slot, name = a['slot'], a['region']['page']
        if slot not in cast or slot not in bound or a.get('blend'):
            continue
        sheet = sheets[name] if name in sheets else np.asarray(c.pages[name].convert('RGBA')).copy()
        held = _held((sheet.shape[1], sheet.shape[0]), a, bound[slot], bones, others)
        px, py, rows = _drawn(sheet[..., 3], mp, box)
        if held is None or not len(rows):
            continue
        ty, tx = mp['y'][rows], mp['x'][rows]
        paint = sheet[ty, tx, 3].astype(np.float32) / 255
        mine = held[ty, tx]
        tint = np.prod([a.get(k, (1, 1, 1, 1)) for k in ('slotColor', 'attachmentColor', 'skeletonColor')], 0)
        # how dark the shadow's paint is where it is whole: a shadow is faint by its part's colour or by its paint
        level = float(np.percentile(paint[mine > 0], 95)) if (mine > 0).any() else 0.
        if level <= 0 or tint[3] <= 0 or level * tint[3] > CAST_OPACITY:
            continue
        pma = specs[name].get('pma', False)
        texel = sheet[ty, tx, :3].astype(np.float32) / 255
        if pma:
            texel = texel / np.maximum(paint, 1 / 255)[:, None]
        weight = paint * mine
        colour = np.clip((texel * weight[:, None]).sum(0) / max(float(weight.sum()), 1e-6) * tint[:3], 0, 1)
        if float(colour.mean()) > SHADOW_DARK:
            continue
        whole, seen = np.zeros(size, np.float32), np.zeros(size, np.float32)
        # (measured as a shadow of full cover: the faintness of the paint is its opacity, not its shape)
        whole[py, px] = np.minimum(paint / level, 1)
        seen[py, px] = np.minimum(weight / level, 1)
        fit = shadow_fit(old, seen, _whole(whole > 0).astype(np.float32), paint=whole)
        if fit is None:
            continue
        # the limb's shadow is its silhouette cast as measured, a little larger, and the paint the limb's bones hold;
        # the hold is taken smoothly (`CAST_SOFT`), so the paint never ends along an edge of the part's mesh
        grow = int(np.ceil(2 * fit['blur'])) + 2
        region = np.clip(_gauss(_shifted(_filter(old, grow, True).astype(np.float32), *fit['offset']), max(1., fit['blur'])), 0, 1)
        hold = np.zeros(size, np.float32)
        hold[py, px] = mine
        region = np.maximum(region, np.clip(_gauss(hold, CAST_SOFT), 0, 1))
        keep = (1 - region[py, px]) ** 2
        if pma:
            sheet[ty, tx, :3] = np.uint8(np.rint(sheet[ty, tx, :3] * keep[:, None]))
        sheet[ty, tx, 3] = np.uint8(np.rint(sheet[ty, tx, 3] * keep))
        sheets[name] = sheet
        found.append(slot)
    return {name: Image.fromarray(sheet) for name, sheet in sheets.items()}, sorted(set(found))


def _shifted(a: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """`a` moved dx pixels to the right and dy down, the room it leaves empty."""
    out = np.zeros_like(a)
    h, w = a.shape[:2]
    if abs(dx) >= w or abs(dy) >= h:
        return out
    out[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = a[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    return out


def _gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    """`a` (floats) blurred by a gaussian of `sigma` pixels."""
    if sigma < .3:
        return a
    r = int(np.ceil(3 * sigma))
    weights = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
    weights /= weights.sum()
    out = a.astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        padded = np.pad(out, pad)
        n = out.shape[axis]
        out = sum(w * (padded[i:i + n] if axis == 0 else padded[:, i:i + n]) for i, w in enumerate(weights))
    return out


def shadow_softness(paint: np.ndarray, near: np.ndarray) -> float:
    """How soft the edge of a shadow's paint (0..1) is near `near`: the sigma of the gaussian that ramps it, in pixels."""
    hard = paint > .5
    edge = hard & ~_filter(hard, 1, False) & near
    if not edge.any():
        return 0.
    ramp = ((paint > .1) & (paint < .9) & near).sum()
    return float(min(max(SHADOW_BLURS), ramp / edge.sum() / 2.56))


def shadow_fit(old: np.ndarray, seen: np.ndarray, clip: np.ndarray, reach: int = SHADOW_REACH,
               paint: np.ndarray | None = None) -> dict | None:
    """How a limb casts its shadow: where the shadow part's paint the limb owned lies against the limb's silhouette.

    The shadow is taken as the limb's silhouette moved by an offset, blurred, and kept to where the shadow part has
    paint at all. The offset and the blur are those that leave the least between that and what the limb's shadow
    really is.

    Args:
        old: The old limb's silhouette (the still's size, bool or 0..1).
        seen: How much of the shadow part's paint was the limb's (0..1, the still's size).
        clip: Where the shadow part has paint (0..1, the still's size).
        reach: The farthest a shadow is looked for from the limb, in pixels.
        paint: The shadow part's whole paint (0..1): its edge's softness is the blur; without it the blur is the one that fits best.

    Returns:
        ``offset`` (dx, dy in pixels, y down), ``blur`` (sigma, pixels), ``fit`` (the share of the shadow the cast
        silhouette explains, 0..1) and ``seen`` (the shadow's area near the limb, pixels); None when there is too
        little of it near the limb, or the silhouette explains too little of it.
    """
    q = 4
    near = _filter(old[::q, ::q] > .5, max(1, reach // q), True)
    if (seen[::q, ::q] * near).sum() * q * q < SHADOW_MIN:
        return None
    ys, xs = np.nonzero(near)
    box = (max(0, ys.min() * q - 8), max(0, xs.min() * q - 8), ys.max() * q + 8, xs.max() * q + 8)
    wide = np.kron(near, np.ones((q, q), bool))
    wide = np.pad(wide, ((0, max(0, old.shape[0] - wide.shape[0])), (0, max(0, old.shape[1] - wide.shape[1]))))[:old.shape[0], :old.shape[1]]
    near_full = wide[box[0]:box[2], box[1]:box[3]]
    s_full = (old[box[0]:box[2], box[1]:box[3]] > .5).astype(np.float32)
    r_full = seen[box[0]:box[2], box[1]:box[3]].astype(np.float32) * near_full
    m_full = clip[box[0]:box[2], box[1]:box[3]].astype(np.float32)
    total = float((r_full ** 2).sum())
    if total <= 0:
        return None

    def cut(a):
        h, w = (a.shape[0] // q) * q, (a.shape[1] // q) * q
        return a[:h, :w].reshape(h // q, q, w // q, q).mean((1, 3))

    s_c, r_c, m_c, w_c = cut(s_full), cut(r_full), cut(m_full), cut(near_full.astype(np.float32))
    steps = range(-(reach // q), reach // q + 1)

    def search(sigma: float, offsets, s, r, m, w, scale: int):
        blurred = _gauss(s, sigma / scale)
        best = None
        for dy in offsets[0]:
            for dx in offsets[1]:
                miss = float((((r - _shifted(blurred, dx, dy) * m) ** 2) * w).sum()) * (1 + 2e-4 * np.hypot(dx, dy) * scale)
                if best is None or miss < best[0]:
                    best = (miss, dx * scale, dy * scale)
        return best

    coarse = search(6, (steps, steps), s_c, r_c, m_c, w_c, q)
    blur = shadow_softness(paint, wide[:paint.shape[0], :paint.shape[1]]) if paint is not None else min(SHADOW_BLURS, key=lambda sg: search(sg, ([coarse[2] // q], [coarse[1] // q]), s_c, r_c, m_c, w_c, q)[0])
    near_d = range(-q, q + 1)
    miss, dx, dy = search(blur, ([coarse[2] + i for i in near_d], [coarse[1] + i for i in near_d]), s_full, r_full, m_full,
                          near_full.astype(np.float32), 1)
    miss /= 1 + 2e-4 * np.hypot(dx, dy)
    fit = 1 - miss / total
    if fit < SHADOW_FIT:
        return None
    return {'offset': (int(dx), int(dy)), 'blur': float(blur), 'fit': round(float(fit), 3),
            'seen': int(round(float(r_full.sum())))}


def _shoulder(rig: dict, bones: set[int], frame: dict | None = None, slots=(), trunk=()) -> int | None:
    """The bone an arm hangs from, of the bones of `bones` whose parent is no arm bone.

    The arm's own parts tell: a part bound to the arm's bones and to the trunk's is the arm's joint with the body, and
    the arm hangs from the bone that carries it (given the `frame` the arm's `slots` are seen in and the `trunk`'s
    bones). A hand does not tell: one resting on the lap is bound to the lap as well. Where no part is bound to both,
    it is the one deepest in the rig: an arm hangs from the chest, high up the trunk's chain of bones; a hand held by
    an IK target, a helper or a prop hangs from the hip or the root, nearer the top of the rig. Among bones as deep,
    the one more of the arm hangs from.
    """
    parents, under = _tree(rig)
    roots = [b for b in bones if parents[b] not in bones]
    if not roots:
        return None
    trunk = set(trunk)
    joint = dict.fromkeys(roots, 0.)
    for slot in slots:
        bound = {} if _is_hand(slot) else _bound(frame, slot) or {}
        body = sum(w for b, w in bound.items() if b in trunk)
        if body > 0:
            for root in roots:
                mine = set(under(root))
                joint[root] += body * sum(w for b, w in bound.items() if b in mine)
    if max(joint.values()) > 0:
        return max(roots, key=lambda b: (joint[b], -b))

    def depth(b: int) -> int:
        n = 0
        while parents[b] is not None:
            b, n = parents[b], n + 1
        return n

    return max(roots, key=lambda b: (depth(b), len(set(under(b)) & bones), -b))


def _tree(rig: dict):
    parents = [b['parent'] for b in rig['bones']]
    kids: dict[int, list[int]] = {}
    for i, p in enumerate(parents):
        if p is not None:
            kids.setdefault(p, []).append(i)

    def under(i: int, but=lambda k: False) -> list[int]:
        """The bone and those under it, but for the ones `but` names and what hangs on them."""
        out, todo = [], [i]
        while todo:
            n = todo.pop()
            out.append(n)
            todo += [k for k in kids.get(n, []) if not but(k)]
        return out

    return parents, under


def _is_water(name: str) -> bool:
    """Whether a name is that of the room's water: a surface, a ripple, a wave, a splash or its foam. A surface alone may be
    that of a thing she holds (a bottle's): it is water's beside nothing but the words for water, the room or a limb."""
    said = _words(name)
    found = [word for word in said if WATER.fullmatch(word)]
    if not found or not all(word.startswith('surface') for word in found):
        return bool(found)
    kin = (WATER, CONTROL, GROUND, ARM_PART, LEG_PART)
    return all(word == 'water' or any(words.fullmatch(word) for words in kin) for word in said)


def _of_the_body(name: str, arms: bool = True) -> bool:
    """Whether a name is that of a part of a leg, the trunk or (with `arms`) an arm, and of no lock of hair that lies there."""
    said = _words(name)
    return not any(map(LOCK.fullmatch, said)) and (
        _says(said, LEG_PART) or arms and _says(said, ARM_PART) or any(map(TRUNK_PART.fullmatch, said)))


def _head_of(names: list[str], slot_bone: dict[str, int], top: int, up, under) -> int:
    """Her head's bone, on the line of the topmost head bone `top`.

    A rig may hang a control of a hammock, of her spine or of an opening above her head and name it for the head too, or
    name the bone that carries her hats and the whites of her eyes for her face, above the one named for her head. So the
    line is taken from the lowest bone that still carries `FACE_SHARE` of the eyes and the face: of the bones from there
    up that are named for a head or a face and for nothing else (`CONTROL`), or for whatever body if none is so plain
    (Aru_Head), the highest one reached before a bone under which a part of a leg or of the trunk hangs besides (one
    fastened to such a bone itself is worn on the head, whatever its name), or another head with eyes of its own, hers of
    the opening. Above `top` a part of an arm ends the line too: below it, a hand may rest on her head and ride it. Nor is a
    bone reached over one of her neck. Where `top` carries just what the one reached does, it is `top`, whose place the rig
    gave as her head's.
    """
    below_top = set(under(top))
    face = [bone for name, bone in slot_bone.items() if bone in below_top and _label(name) in ('eyes', 'face')]
    if not face:
        return top
    holds = Counter(i for bone in face for i in up(bone))      # how many of them hang under each bone of their lines
    lowest = max((i for i, n in holds.items() if n >= FACE_SHARE * len(face) and top in up(i)), key=lambda i: len(up(i)))
    head_named = lambda i: bool(HEAD_BONE.search(_spelt(names[i])) or FACE_BONE.search(names[i]))
    named = [i for i in up(lowest) if head_named(i)]
    line = [i for i in named if all(CONTROL.fullmatch(word) for word in _words(names[i]))] or named

    def carried(i: int) -> set[str]:
        below = set(under(i))
        return {name for name, bone in slot_bone.items() if bone in below}

    eyes = {bone for name, bone in slot_bone.items() if _label(name) == 'eyes'}

    def another(i: int, head: int) -> bool:
        """Whether another head with eyes hangs under `i`, off the line of her `head`."""
        hers = set(up(head)) | set(under(head))
        return any(k not in hers and head_named(k) and not eyes.isdisjoint(under(k)) for k in under(i))

    head = line[0]
    for i in line[1:]:
        added = carried(i) - carried(head)
        over = up(head)[1:up(head).index(i)]        # (the bones between the two)
        arms = i != top and i in up(top)
        if (any('neck' in _words(names[k]) for k in over) or another(i, head) or
                any(slot_bone[name] != i and _of_the_body(name, arms) for name in added)):
            break
        head = i
    return top if top in line and carried(top) == carried(head) else head


def figure(rig: dict, frame: dict, seen: dict[str, float] | None = None, on_her: dict[str, float] | None = None,
           away: frozenset[str] | None = None) -> dict | None:
    """The figure of a rig, found from its head: its root bone, its slots, its head's slots and its box in the world.

    A scene may hold more heads than hers: a cat's in her lap, a robot's, her own of the opening. Of the topmost bones
    named for a head, only those that carry eyes count, if any does (if none does, those named for a face that carry eyes).
    Given how much the still shows of each slot
    (`seen`), hers is the one of them it shows the most of; without it, the one nearest the top of the rig. Which bone on
    that line is her head's, `_head_of` says. What hangs with a head off that line, or bears the word that names it
    (Cat_01_Head, Cat_02_R_Arm), is that other body's (``others``: its bones and slots), never hers, though it has arms
    and legs by name.

    A rig may hang the table on her hip, or her legs beside her neck on the room. Given which share of what the still shows
    of each slot lies on her in the picture (`on_her`), her root is the ancestor of her head whose parts show the most of her
    and the least of the room, and each part the still shows is hers or not by its own share, but her head's. The room's
    water and furniture are never hers. Then what of her is named for her eyes, her face, her fringe or her hairband is her head's,
    wherever the rig hangs it.

    A rig may keep one figure for its idle and another for a take of its opening, the one parked beside the other. For such a
    take `away` names the slots that are never in the camera's view then: they are nobody's, and of several heads the one is
    hers whose body, all of its own branch of the rig, the camera shows the most of (her head itself may be out of sight).

    Returns None for a rig without a bone named as a head or a face.
    """
    parents, under = _tree(rig)
    names = [b['name'] for b in rig['bones']]
    faces = [i for i, n in enumerate(names) if FACE_BONE.search(n)]
    heads = [i for i, n in enumerate(names) if HEAD_BONE.search(_spelt(n))] or faces
    if not heads:
        return None

    def up(i: int) -> list[int]:
        out = [i]
        while parents[out[-1]] is not None:
            out.append(parents[out[-1]])
        return out

    slot_bone = {s['name']: s['bone'] for s in rig['slots']}
    carried: dict[int, set[str]] = {}

    def topmost(some: list[int]) -> list[int]:
        out = sorted({[b for b in up(h) if b in some][-1] for h in some})
        for h in out:
            below = set(under(h))
            carried[h] = {n for n, b in slot_bone.items() if b in below} - (away or set())
        return out

    def with_eyes(some: list[int]) -> list[int]:
        return [h for h in some if any(_label(n) == 'eyes' for n in carried[h])]

    # (a rig may name only the back of her head for the head, and her eyes' bone for her face)
    tops = topmost(heads)
    eyed = with_eyes(tops) or with_eyes(topmost(faces)) or tops

    def of_its_own(h: int) -> float:        # (what shows of the body that goes with this head and no other)
        shared = {b for one in tops if one != h for b in up(one)}
        below = set(under([b for b in up(h) if b == h or b not in shared][-1]))
        return sum(seen.get(n, 0) for n, b in slot_bone.items() if b in below and n not in away)

    def shown(h: int) -> float:
        return sum(seen.get(n, 0) for n in carried[h]) if seen else 0

    if away is not None and seen:
        shown = of_its_own
    top = max(eyed, key=lambda h: (shown(h), -len(up(h))))
    head = _head_of(names, slot_bone, top, up, under)
    at_top = set(under(top))
    others: set[int] = set()
    named: set[str] = set()
    if seen:
        hers = set(up(head))
        known = {w for b in hers | set(under(head)) for w in _words(names[b])}
        faces = [n for n in slot_bone if _label(n) in ('eyes', 'face')]
        limbs = [n for n in [*slot_bone, *names] if _limb_named(n)]
        for h in tops:
            if h in hers or head in up(h):
                continue
            if any(n in carried[h] for n in faces):
                # (as far up as it is that body's alone; one that sits on her hand hangs under her hand)
                line = up(h)
                ends = [i for i, b in enumerate(line) if b in hers or any(_part_side(names[b], w) for w in (ARM_PART, ARM_JOINT, LEG_PART))]
                others |= set(under(line[max(0, ends[0] - 1)] if ends else line[-1]))
            named |= {w for w in _words(names[h]) if w not in known and not CONTROL.fullmatch(w) and
                      any(w in _words(n) for n in faces + limbs)}
        for b in range(len(names)):
            if b not in hers and named & set(_words(names[b])):
                # (but not her own hand, lying on it)
                others |= set(under(b, lambda k: _limb_named(names[k]) and not named & set(_words(names[k]))))
        others -= hers | set(under(head))
    apart = {n for n, b in slot_bone.items() if b in others or named & set(_words(n))}
    boxes = {}
    for name, shown in frame['slots'].items():
        v = np.asarray(shown['vertices']).reshape(-1, 2)
        boxes[name] = (*v.min(0), *v.max(0))
    if not boxes:
        return None
    seen_box = np.array([(max(x0, CAMERA[0]), max(y0, CAMERA[1]), min(x1, CAMERA[2]), min(y1, CAMERA[3])) for x0, y0, x1, y1 in boxes.values()])
    fills = np.clip(seen_box[:, 2:] - seen_box[:, :2], 0, None).prod(1) / ((CAMERA[2] - CAMERA[0]) * (CAMERA[3] - CAMERA[1]))
    ground = {slot_bone[n] for n, share in zip(boxes, fills) if share >= GROUND_SHARE and any(GROUND.fullmatch(w) for w in _words(n))}
    every = np.array(list(boxes.values()))
    scene = float((every[:, 2].max() - every[:, 0].min()) * (every[:, 3].max() - every[:, 1].min()))

    def box_of(bones: set[int]):
        rows = np.array([b for n, b in boxes.items() if slot_bone[n] in bones and n not in apart])
        return None if not len(rows) else (rows[:, 0].min(), rows[:, 1].min(), rows[:, 2].max(), rows[:, 3].max())

    root, at = head, head
    while parents[at] is not None:
        at = parents[at]
        b = box_of(set(under(at)))
        if ground & set(under(at)):
            break
        if b is not None and (b[2] - b[0]) * (b[3] - b[1]) > FIGURE_SHARE * scene:
            break
        root = at
    if seen and on_her:
        lies = {n: seen.get(n, 0.) * on_her.get(n, 0.) for n in slot_bone if n not in apart}

        def fits(bone: int) -> float:
            below = set(under(bone))
            on, all_of = (sum(part[n] for n in lies if slot_bone[n] in below) for part in (lies, defaultdict(float, seen)))
            return on / max(sum(lies.values()) + all_of - on, 1e-9)

        line = up(head)
        best = max(map(fits, line))
        root = [bone for bone in line if fits(bone) >= best - 1e-6][-1]
    body = set(under(root)) - others
    head_bones = set(under(head)) - others
    for i, n in enumerate(names):
        if i in body and HALO_BONE.search(n):
            head_bones |= set(under(i))
    slots, head_slots = ({n for n, b in slot_bone.items() if b in bones} - apart for bones in (body, head_bones))
    head_slots -= {n for n in head_slots if any(TRUNK_PART.fullmatch(w) for w in _words(n)) and not any(LOCK.fullmatch(w) for w in _words(n))}
    if seen and on_her:
        # (what hangs above the bone the rig itself names for her head, a tag in the air, is hers only where it lies on her)
        loose = {n for n in head_slots if slot_bone[n] not in at_top and _label(n) not in ('eyes', 'face', 'hair', 'halo')}
        head_slots -= loose

        def needs(name: str) -> float:      # (hair on her own bones is hers, whatever a segmenter takes it for)
            on = slot_bone[name] in body
            if _is_lock(name):
                return 0. if on else HAIR_SHARE
            return NAMED_SHARE if on and _label(name) != 'prop' else HER_SHARE
        # (what shows less than a pixel in the still, and so has no share there, goes by its bone)
        told = {n: on_her[n] >= needs(n) for n in set(slot_bone) - head_slots - apart if seen.get(n, 0.) > 0 and n in on_her}
        # (no garment is half hers: the end of a skirt may lie where nobody would see it is one)
        sewn = {n: re.sub(r'[\W_\d]+$', '', n.lower()) for n in told if slot_bone[n] in body and _label(n) != 'prop'}
        whole = {thing for n, thing in sewn.items() if told[n]}
        told |= {n: True for n, thing in sewn.items() if thing in whole}
        slots = slots - {n for n, on in told.items() if not on} | {n for n, on in told.items() if on}
        head_slots |= {n for n in loose if told.get(n, True)}
    stands = {n for n in slot_bone if _is_water(n) or any(map(FURNITURE.fullmatch, _words(n)))}
    slots, head_slots = slots - stands, head_slots - stands
    # (the skin of her face may hang on a bone beside her head's, or on the room; the face of a toy she holds has a word of
    # its own in its name)
    own = {w for n in head_slots for w in _words(n)}

    def of_the_head(name: str) -> bool:
        said = _words(name)
        if _label(name) in ('eyes', 'face'):
            kin = lambda w: FACE_WORD.fullmatch(w) or _label(w) in ('eyes', 'face')
        elif any(map(FRINGE.fullmatch, said)):
            kin = lambda w: FRINGE.fullmatch(w) or LOCK.fullmatch(w)
        else:
            return False
        return all(w in own or CONTROL.fullmatch(w) or kin(w) for w in said)

    head_slots |= set(filter(of_the_head, slots))
    if away:        # (a figure parked beside the take's: the rig's bones told as above whose is whose, and these are not seen)
        slots, head_slots = slots - away, head_slots - away
    return {'root': root, 'head': head, 'bones': body, 'head_bones': head_bones, 'box': box_of(body),
            'slots': slots, 'head_slots': head_slots,
            'others': {'bones': others, 'slots': apart}}


def _filter(mask: np.ndarray, radius: int, grow: bool) -> np.ndarray:
    """`mask` grown (or shrunk) by a square `radius` pixels round, the edge going on beyond the picture: the largest
    (smallest) value within the square, as a rank filter gives it, in time that grows with the radius' logarithm."""
    mask = np.asarray(mask, bool)
    if radius <= 0 or not mask.size:
        return mask.copy()
    m = mask if grow else ~mask
    width = 2 * radius + 1
    for axis in (0, 1):
        n = m.shape[axis]
        cut = lambda a, i, j: a[(slice(i, j), slice(None)) if axis == 0 else (slice(None), slice(i, j))]
        run = np.pad(m, [(radius, radius) if a == axis else (0, 0) for a in (0, 1)], mode='edge')
        # (any of `span` places on: doubled until the next doubling would pass the window)
        span = 1
        while 2 * span <= width:
            run = cut(run, 0, -span) | cut(run, span, None)
            span *= 2
        m = cut(run, 0, n) | cut(run, width - span, width - span + n)
    return m if grow else ~m


def _feet(c, fig: dict, box) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """What the still shows of each of the figure's slots, as still pixel columns and rows."""
    x0, y0, x1, y1 = box
    foot: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for a, mp in zip(c.geometry['attachments'], c.inverse):
        if a['slot'] not in fig['slots']:
            continue
        ok = mp['visible'] & (mp['gain'].max(-1) > .5)
        px = np.floor(mp['xy'][ok, 0]).astype(int) - x0
        py = np.floor(mp['xy'][ok, 1]).astype(int) - y0
        inside = (px >= 0) & (px < x1 - x0) & (py >= 0) & (py < y1 - y0)
        if inside.sum() >= 30:
            sx, sy = foot.get(a['slot'], (np.zeros(0, int), np.zeros(0, int)))
            foot[a['slot']] = (np.concatenate([sx, px[inside]]), np.concatenate([sy, py[inside]]))
    return foot


def _arm_side(name: str) -> str | None:
    """'L' or 'R' when a slot or bone name marks a part of that arm (L_Hand_01, F_R_ForeArm_01, R_Index_02), else None."""
    return _part_side(name, ARM_PART)


def _part_side(name: str, words: re.Pattern) -> str | None:
    """'L' or 'R' when a slot or bone name marks a part of that side's limb `words` names, else None."""
    side = _side(name)
    return side if side and _says(_words(name), words) else None


def _side(name: str) -> str | None:
    """'L' or 'R' when a name says a side, else None."""
    return next((SIDE_WORDS[w] for w in _words(name) if w in SIDE_WORDS), None)


def _is_hand(name: str) -> bool:
    """Whether a slot's name tells of a hand or a finger."""
    return _says(_words(name), HAND_PART)


def _says(said: list[str], words: re.Pattern) -> bool:
    """Whether the words of a name tell of a limb's part (`words`). An index, a ring or a middle is a finger's, but not
    beside an ear, a foot or a skirt; the arms of a chair and the legs of glasses are none of hers."""
    if any(NO_LIMB.fullmatch(w) for w in said):
        return False
    arm = words in (ARM_PART, HAND_PART)
    if any(words.fullmatch(w) and not (arm and FINGER.fullmatch(w)) for w in said):
        return True
    return arm and any(FINGER.fullmatch(w) for w in said) and not any(NO_FINGER.fullmatch(w) for w in said)


def _limb_named(name: str) -> bool:
    """Whether a name tells of a part of an arm or a leg, whichever side's."""
    said = _words(name)
    return _says(said, ARM_PART) or _says(said, LEG_PART)


def _bone_sides(rig: dict, words: re.Pattern) -> dict[int, str]:
    """'L' or 'R' for each bone of a limb that `words` name: the side its name says, but the one its own slots are named
    for when they say otherwise (a rig may hang R_Hand on L_Hand, or name every bone for the other side), and the side of
    the bones above and under it when both are of the other one."""
    named = {i: side for i, b in enumerate(rig['bones']) if (side := _part_side(b['name'], words))}
    votes: dict[int, list[str]] = {}
    for slot in rig['slots']:
        side = _part_side(slot['name'], words)
        if side and slot['bone'] in named:
            votes.setdefault(slot['bone'], []).append(side)
    said = {i: max('LR', key=lambda s: (v.count(s), s == named[i])) for i, v in votes.items()}
    against = sum(said[i] != named[i] for i in said)
    swap = {'L': 'R', 'R': 'L'}
    out = {i: said.get(i) or (swap[side] if against > len(said) - against else side) for i, side in named.items()}
    parents = [b['parent'] for b in rig['bones']]

    def above(i: int) -> int | None:
        i = parents[i]
        while i is not None and i not in out:
            i = parents[i]
        return i

    upper = {i: above(i) for i in out}
    for i, side in list(out.items()):
        over = upper[i]
        if over is not None and out[over] != side and any(out[k] == out[over] for k, u in upper.items() if u == i):
            out[i] = out[over]
    return out


def _spelt(name: str) -> str:
    """A name with the words that rigs misspell put right (`MISSPELT`), written as the rig wrote them: Haed_rot is Head_rot."""
    def right(found: re.Match, word: str) -> str:
        return word.upper() if found[0].isupper() else word.capitalize() if found[0][0].isupper() else word

    for wrong, word in MISSPELT:
        name = re.sub(wrong, lambda found: right(found, word), name, flags=re.I)
    return name


def _words(name: str) -> list[str]:
    """The words of a name in lower case, without its numbers. A capital begins one (ForeArm), unless the whole is a limb's
    word written oddly (l_arM); a side's letter may be written onto a limb's word (Lshoulder, elbowR)."""
    limbs = (ARM_PART, LEG_PART, ARM_JOINT, FINGER)
    said = []
    for run in re.findall(r'[A-Za-z]+', _spelt(name)):
        if any(p.fullmatch(run.lower()) for p in limbs):
            said.append(run.lower())
            continue
        for word in re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+', run):
            if word[0] in 'LR' and any(p.fullmatch(word[1:]) for p in limbs):
                said += [word[0].lower(), word[1:]]
            else:
                said.append(word.lower())
    return said


def groups(rig: dict, fig: dict, frame: dict | None = None) -> dict[str, dict[str, set]]:
    """The figure taken apart: the head, the trunk and each arm and leg, as their slots and the bones that move them.

    A limb is what its parts' names say (L_/R_ with arm, hand or finger words; leg, knee or foot words) and what rides
    that limb's own bones (a cuff or a strap on the sleeve). Rigs do not hang a hand under its arm (a hand resting on
    the lap rides the hip, one held at the chin the head): its name still says whose it is. Nor is a limb's branch
    the other side's: one hand clasped in the other may hang under it (Toki's right hand under her left), and the
    bones down from a bone named for the other side are that side's, with what rides them. The head is what its bones
    carry but no limb; the trunk is the rest of the figure.

    A shoulder is where an arm meets the trunk, and its name alone says nothing: a bone named for it is the arm's when
    the arm hangs under it, and a part no limb names is a limb's when that limb's bones carry most of its weight (given
    the `frame`; without it, when they carry its slot). So a strap or a frill on the shoulder that the trunk carries
    stays the trunk's.

    A limb's bones may hang outside the figure's branch (an IK chain on a controller at the top of the rig), and so
    may the slot of a sleeve weighted to them (a coat on one body bone, its sleeves bent by the arm's bones): a part
    blended normally that the limb's bones carry most of is the limb's wherever its slot hangs (but a shadow, which
    the limb casts on the room). It is listed in ``held`` as well, being outside the figure's branch.

    What a hand holds (a pen between its fingers) may ride a bone of the room that a constraint makes follow the hand
    (the rig's ``follows``), drawn among that hand's parts and over it: given the `frame` the figure is seen in, a
    part outside the figure blended normally and no shadow, drawn between the first and the last of a hand's parts,
    lying on them and led by the arm's bones, goes with that arm. The room drawn between a hand's parts (a desk the
    fingers curl over, a background, a mirror) is led by none of them and is never the arm's.

    Returns:
        ``head``, ``trunk``, ``arm_L``, ``arm_R``, ``leg_L``, ``leg_R``, each ``{"slots": {...}, "bones": {...}}``
        (bone indices); a limb the rig does not name is empty. Each arm also has ``held``, the parts of the room
        among its slots, and ``grips``, those of them that lie between the hand's parts.
    """
    names = [b['name'] for b in rig['bones']]
    others, apart = (fig.get('others', {}).get(k, set()) for k in ('bones', 'slots'))      # (another body's arms are named as hers are)
    parents, under = _tree(rig)
    kids: dict[int, list[int]] = {}
    for i, p in enumerate(parents):
        if p is not None:
            kids.setdefault(p, []).append(i)

    def branch(top: int, other) -> set[int]:
        """`top` and the bones under it, but none down from a bone of another limb (`other`), of the hair that lies on
        this one, or of a bag on its shoulder."""
        out, todo = set(), [(top, _is_hand(names[top]))]
        while todo:
            n, held = todo.pop()
            out.add(n)
            todo += [(k, held or _is_hand(names[k])) for k in kids.get(n, []) if not other(k) and not foreign(names[k], held)]
        return out

    def foreign(name: str, held: bool = False) -> bool:
        said = _words(name)
        return (_is_water(name) or
                any(NEVER_LIMB.fullmatch(w) or not held and CARRIED.fullmatch(w) for w in said) and not _limb_named(name))

    # a bone a constraint moves after another follows it: what hangs under the moved bone follows too
    follows: dict[int, set[int]] = {}
    for moved, target in rig.get('follows') or []:
        follows.setdefault(int(moved), set()).add(int(target))

    def led(bone: int, by: set[int]) -> bool:
        """Whether the bones `by` move `bone`: it hangs under them, or it or a bone it hangs under follows them."""
        seen = set()
        while bone is not None and bone not in seen:
            seen.add(bone)
            if bone in by or follows.get(bone, set()) & by:
                return True
            bone = parents[bone]
        return False

    slot_bone = {s['name']: s['bone'] for s in rig['slots']}
    blend = {s['name']: s.get('blend', 0) for s in rig['slots']}
    out: dict[str, dict[str, set]] = {}
    taken_slots: set[str] = set()
    taken_bones: set[int] = set()
    for kind, words, joint in (('arm', ARM_PART, ARM_JOINT), ('leg', LEG_PART, None)):
        sides = _bone_sides(rig, words)
        for letter in 'LR':
            own = {i for i, side in sides.items() if side == letter and i not in fig['head_bones'] and i not in others}
            if joint is not None:
                own |= {i for i, n in enumerate(names) if i not in fig['head_bones'] and i not in others and _part_side(n, joint) and
                        own & set(under(i)) and not {k for k in under(i) if sides.get(k, letter) != letter}}

            def other(k: int, sides=sides, letter=letter, joint=joint, own=own) -> bool:
                return sides.get(k, letter) != letter or (joint is not None and not own & set(under(k)) and
                                                          _part_side(names[k], joint) not in (None, letter))

            bones = (set().union(*(branch(b, other) for b in own)) if own else set()) - fig['head_bones'] - taken_bones - others

            def rides(slot: str, bones=bones) -> bool:
                bound = _bound(frame, slot)
                if bound is None:
                    return slot_bone[slot] in bones
                return sum(w for b, w in bound.items() if b in bones) >= OWN_SHARE

            slots = {n for n in fig['slots'] - apart if _part_side(n, words) == letter} | {
                n for n in fig['slots'] - fig['head_slots'] - apart if _part_side(n, words) in (None, letter) and
                not foreign(n, slot_bone[n] in bones) and rides(n)}
            # (beyond the figure's branch only by weight: a slot of the room merely hung on a limb bone is a prop)
            beyond = {n for n in set(slot_bone) - fig['slots'] - fig['head_slots'] - apart if frame is not None and
                      not blend.get(n) and not CAST_NAME.search(n) and _part_side(n, words) in (None, letter) and
                      not foreign(n, slot_bone[n] in bones) and
                      _bound(frame, n) is not None and
                      rides(n)} if bones else set()
            slots = (slots | beyond) - taken_slots
            out[f'{kind}_{letter}'] = {'slots': slots, 'bones': bones, 'beyond': beyond - taken_slots}
            taken_slots |= slots
            taken_bones |= bones
    for letter in 'LR':
        out[f'arm_{letter}'] |= {'held': set(out[f'arm_{letter}'].pop('beyond')), 'grips': set()}
    for letter in 'LR':
        out[f'leg_{letter}'].pop('beyond')
    if frame is not None:
        order = {n: i for i, n in enumerate(frame.get('order', []))}
        boxes = {}
        for n, shown in frame['slots'].items():
            v = np.asarray(shown['vertices'], float).reshape(-1, 2)
            if len(v):
                boxes[n] = (*v.min(0), *v.max(0))
        room = [x['name'] for x in rig['slots'] if x['name'] not in fig['slots'] and x['name'] in order and x['name'] in boxes
                and not _is_water(x['name'])]
        for letter in 'LR':
            arm = out[f'arm_{letter}']
            hand = [n for n in arm['slots'] if n in order and n in boxes and _is_hand(n)]
            if len(hand) < 2:
                continue
            lo, hi = min(order[n] for n in hand), max(order[n] for n in hand)
            at = np.array([boxes[n] for n in hand])
            hx0, hy0, hx1, hy1 = *at[:, :2].min(0), *at[:, 2:].max(0)
            for n in room:
                x0, y0, x1, y1 = boxes[n]
                if blend.get(n) or CAST_NAME.search(n) or not led(slot_bone[n], arm['bones']):
                    continue
                if lo < order[n] < hi and x0 < hx1 and x1 > hx0 and y0 < hy1 and y1 > hy0 and n not in taken_slots:
                    arm['slots'].add(n)
                    arm['held'].add(n)
                    arm['grips'].add(n)
                    taken_slots.add(n)
    out['head'] = {'slots': fig['head_slots'] - taken_slots, 'bones': set(fig['head_bones'])}
    out['trunk'] = {'slots': fig['slots'] - fig['head_slots'] - taken_slots,
                    'bones': set(fig['bones']) - set(fig['head_bones']) - taken_bones}
    return out


#: The words a part is labelled with, shared by every edit that picks parts (most specific first: a glove is gloves
#: before it is a hand, a sleeve before an arm).
LABELS = [
    ('prop', r'(?:water)?(?:surface|wave)|ripple|splash|foam'),
    ('halo', r'halo'), ('wings', r'wing'), ('tail', r'tail'), ('horns', r'horn'), ('eyes', r'eye|pupil|iris|lash|brow'),
    ('face', r'face|mouth|cheek|nose|blush|flush|tear'),
    ('hair', r'(?!\w*chair)\w*hair|bang(?!le)|ponytail|twintail|sidetail|pigtail|braid|ahoge|sideburn|katyusha'),
    ('weapon', r'gun|rifle|weapon|sword|blade|knife'), ('gloves', r'glove'), ('sleeve', r'sleeve|cuff'),
    ('hand', r'hand|finger|thumb|index|middle|ring|pinky|palm'), ('arm', rf'{_WHERE}arm|elbow|wrist|shoulder|clavicle'),
    ('shoes', r'shoe|boot|heel'), ('socks', r'sock|stocking|tights'), ('leg', rf'{_WHERE}(?:leg|thigh|calf)|knee|shin|foot|toe'),
    ('outer', r'coat|jacket|cape|cloak|hood|parka'), ('bottom', rf'{_WHERE}skirt|pants|short|trouser'),
    ('top', r'shirt|blouse|apron|dress|vest|collar|ribbon|tie|bow|frill|chest|breast|bust|body|torso|cloth'),
    ('skin', r'neck|skin|navel|belly'), ('accessory', r'acc|ornament|bangle|bracelet|badge|pin|clip|earring|necklace|hat|cap|band'),
    ('prop', r'.'),
]


#: a part showing over this share of the still is the whole figure drawn as one layer (a portrait), labelled whole
WHOLE = .15


def _is_lock(name: str) -> bool:
    """Whether a name is that of hair and of nothing else: no band in it, no fur of a coat (Coats_Hair_01)."""
    words = [word for word in _words(name) if not CONTROL.fullmatch(word)]
    return bool(words) and all(LOCK.fullmatch(word) for word in words)


def _label(name: str) -> str:
    """The first of `LABELS` whose words begin one of the name's words (Forearm and Fore_Arm both hold arm; sunshine
    holds no shin)."""
    words = [w.lower() for w in re.split(r'[_\W\d]+', re.sub(r'([a-z])([A-Z])', r'\1 \2', _spelt(name))) if w]
    return next(label for label, pattern in LABELS if any(re.match(pattern, w) for w in words) or pattern == r'.')


def _owner_index(c, box, size) -> tuple[np.ndarray, list[str]]:
    """Which slot each still pixel shows, as its place in a list of slot names (-1 where none does), and that list:
    the one whose light reaches the pixel the most once the slots drawn over it have taken theirs. Pixels between the
    samples take their nearest sampled neighbour's slot, so a mask has no holes."""
    x0, y0 = box[0], box[1]
    best = np.zeros(size[::-1], np.float32)
    index = np.full(size[::-1], -1, np.int32)
    names = []
    for a, mp in zip(c.geometry['attachments'], c.inverse):
        ok = mp['visible']
        px = np.floor(mp['xy'][ok, 0]).astype(int) - x0
        py = np.floor(mp['xy'][ok, 1]).astype(int) - y0
        g = mp['gain'][ok].max(-1)
        inside = (px >= 0) & (px < size[0]) & (py >= 0) & (py < size[1]) & (g > .5)
        px, py, g = px[inside], py[inside], g[inside]
        if not len(g):
            continue
        k = len(names)
        names.append(a['slot'])
        # the strongest sample per pixel wins; ties go to what is drawn later
        order = np.argsort(g, kind='stable')
        px, py, g = px[order], py[order], g[order]
        take = g >= best[py, px]
        best[py[take], px[take]] = g[take]
        index[py[take], px[take]] = k
    lit = np.asarray(c.image.convert('RGBA'))[box[1]:box[3], box[0]:box[2], 3] > 127
    for _ in range(3):
        gap = (index < 0) & lit
        if not gap.any():
            break
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            moved = np.roll(index, (dy, dx), (0, 1))
            take = gap & (index < 0) & (moved >= 0)
            index[take] = moved[take]
    # (one place per slot)
    slots = sorted(set(names))
    code = np.array([slots.index(n) for n in names] + [-1], np.int32)
    return code[index], slots


def _joints(slots, frame: dict, trunk: set[int]) -> set[str]:
    """The parts of a limb that join it to the body: those the trunk's bones carry too (a hand on the lap is no joint)."""
    return {slot for slot in slots if not _is_hand(slot) and
            sum(w for b, w in (_bound(frame, slot) or {}).items() if b in trunk) >= JOINT_SHARE}


def parts_table(skeleton_dir: Path, still_dir: Path, out: Path) -> dict:
    """The figure's parts as the rig already splits them: one row per part the still shows, written to `parts.json`.

    Every row: ``slot``, ``attachment``, ``bone``, ``order`` (draw order), ``bbox`` (still pixels), ``mask_path``
    (what the still shows of it once the parts drawn over it are drawn, white on black, the still's size),
    ``group`` (head, trunk, arm_L, arm_R, leg_L, leg_R, or room for what is not the figure), ``label`` (from
    `LABELS`) and ``label_source`` (``meta``: read from the rig's names; an edit model may relabel it).
    """
    from . import edit

    still_dir, out = Path(still_dir), Path(out)
    posed, renders = still_dir / 'posed.json', still_dir / 'renders.json'
    try:
        if posed.is_file():
            info = json.loads(posed.read_text(encoding='utf-8'))
        else:
            info = json.loads(renders.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise PoseError(f'{still_dir}: neither posed.json nor renders.json can be read: {e}') from e
    if posed.is_file():
        # a posed still (a rigged scene): the pose it was rendered in
        c, skel, atlas, box, _ = edit._posed_scene(skeleton_dir, info['skeleton'], info['animation'], info['time'],
                                                       view=edit._view(info))
        idle = idle_name(frames(skel, atlas, [{'name': 'probe', 'tracks': []}])['animations'], info['animation'])
        tracks = _tracks(idle, info['time']) if idle else []
    else:
        # an official base pose (a portrait): composed again in the frame `official` drew it in, so every mask lies
        # on still.png pixel for pixel
        from .composite import compose
        from .reference import load_reference

        core = info['core']
        ref = load_reference(Path(skeleton_dir), core)
        base = dict(ref.poses['base'])
        base['attachments'] = [a for a in base['attachments'] if edit._keep(a)]
        c = compose(base, ref.pages, density=1.0, frame=tuple(info['frame']), inverse=True, textures=ref.textures)
        box = (0, 0, *c.image.size)
        skel, atlas = edit._posed_files(Path(skeleton_dir), None)
        info = {**info, 'skeleton': skel.name}
        tracks = []
    rig = frames(skel, atlas, [{'name': 'still', 'tracks': tracks}])
    g0 = rig['frames']['still']
    fig = figure(rig, g0)
    if fig is None:
        # a rig with no head bone (a portrait drawn as a few whole layers): its parts are all one figure
        fig = {'slots': {x['name'] for x in rig['slots']}, 'head_slots': set(), 'bones': set(range(len(rig['bones']))),
               'head_bones': set()}
    fig['slots'] = fig['slots'] | {n for n in (x['name'] for x in rig['slots']) if _arm_side(n)}
    parted = groups(rig, fig, g0)
    group_of = {slot: g for g, v in parted.items() for slot in v['slots']}
    names = [b['name'] for b in rig['bones']]
    slot_bone = {x['name']: x['bone'] for x in rig['slots']}
    order = {n: i for i, n in enumerate(g0['order'])}
    size = (box[2] - box[0], box[3] - box[1])
    owner, owned = _owner_index(c, box, size)
    foot = {slot: np.nonzero(owner == k)[::-1] for k, slot in enumerate(owned)}
    foot = {k: v for k, v in foot.items() if len(v[0]) >= 30}
    masks = out / 'masks'
    masks.mkdir(parents=True, exist_ok=True)
    rows = []
    for slot, (xs, ys) in sorted(foot.items(), key=lambda kv: order.get(kv[0], 0)):
        shown = np.zeros(size[::-1], bool)
        shown[ys, xs] = True
        index = len(rows)
        Image.fromarray(np.uint8(shown) * 255).save(masks / f'{index:03d}.png')
        attachment = g0['slots'].get(slot, {}).get('attachment')
        rows.append({'slot': slot, 'attachment': attachment, 'bone': names[slot_bone[slot]], 'order': order.get(slot),
                     'bbox': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                     'mask_path': f'masks/{index:03d}.png', 'group': group_of.get(slot, 'room'),
                     'label': 'whole' if shown.mean() > WHOLE else _label(f'{slot} {attachment or ""}'),
                     'label_source': 'meta'})
    table = {'still': list(size), 'still_path': str(still_dir / 'still.png'), 'skeleton': info['skeleton'], 'parts': rows}
    (out / 'parts.json').write_text(json.dumps(table, indent=1), encoding='utf-8', newline='\n')
    return table


# words of a slot's name that make it an effect or a light drawn at normal blend: in a word (a part of the name split at
# case changes and at anything but letters), and as a whole word
EFFECT_IN = ('light', 'glow', 'bloom', 'flare', 'shine', 'sparkle', 'twinkle', 'glitter', 'boke')
EFFECT_WORDS = frozenset({'ray', 'rays', 'kira', 'fx', 'effect', 'effects', 'eff', 'particle', 'particles', 'steam', 'smoke',
                          'fog', 'mist', 'rain', 'snow', 'bubble', 'bubbles'})


def effects(attachments) -> set[str]:
    """The rig's effect and light slots among `attachments` (a scene's): every slot drawn with a blend other than the
    normal one (additive, multiply, screen), and every slot whose name names a light or an effect (`EFFECT_IN`,
    `EFFECT_WORDS`: a glow, bloom or highlight, rain, steam or particles). A picture a model draws on, and every
    picture shown with it, leaves them out: the rig draws them over what is saved, so nothing is lit twice."""
    out = set()
    for a in attachments:
        words = [w.lower() for w in re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+', a['slot'])]
        if a.get('blend', 0) not in (0, 'normal') or any(w in EFFECT_WORDS or any(x in w for x in EFFECT_IN) for w in words):
            out.add(a['slot'])
    return out


def _drawn(alpha: np.ndarray, mp: dict, box) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the still has an attachment's paint, shown or under another part.

    Args:
        alpha: The alpha of the attachment's page.
        mp: The attachment's map from its texels to the composite (`Composite.inverse`).
        box: The still's box in the composite.

    Returns:
        The still pixel columns and rows of its texels that hold paint, and which rows of `mp` they are.
    """
    x0, y0, x1, y1 = box
    px = np.floor(mp['xy'][:, 0]).astype(int) - x0
    py = np.floor(mp['xy'][:, 1]).astype(int) - y0
    rows = np.nonzero((px >= 0) & (px < x1 - x0) & (py >= 0) & (py < y1 - y0) & (alpha[mp['y'], mp['x']] > 0))[0]
    return px[rows], py[rows], rows


