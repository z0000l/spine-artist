"""How a figure drawn anew below her head hangs on the rig: which leg is laid over the other, what a hand rests on, and how the
sheets of her follow each other."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import binding, outfit, swing
from . import judge as judging
from .masks import among, around, blobs, closed, far, grow, ink, opened, soft, step, wear
from .matte import parted, spread
from .scene import flat, owners

CELL = binding.CELL
ARMS, LEGS = {'arm_L': (5, 7, 9), 'arm_R': (6, 8, 10)}, {'leg_L': (11, 13, 15), 'leg_R': (12, 14, 16)}      # of the 17 joints
SURE = .3           # a joint that is less sure than this tells nothing
PALM, SOLE = .6, .25        # how far a hand goes on beyond the wrist, against the forearm, and a foot beyond the ankle
HIPS = 3.5              # wrists: how wide her hips are from the front
STILL, ALONG = 3., .5     # px a thing may move that she rests on, or as a share of its way how far she may be from going with it
LAID = .2           # and the least of what shows round a hand, against the most, that it may lie on
RAISED = .5         # share of the forearm by which a raised hand is above the elbow
LIES = .1           # share of what is round a hand that is she, and not the arm it ends, where it lies on her
SLEEVED = .8        # widths of her wrist from the line of a limb within which it is that limb itself, whatever the masks say
TOUCH, TOUCHES = 6, .06     # px round a hand, and the share of that where something of her lies when it touches her
MIDDLE = .5         # widths of her wrist within which what lies along the middle of a leg is that leg's (and a forearm's lead)
APART = 1.2         # and beyond which what lies along the other one is not
ROUND = 5           # cells of her round a limb that turns over which she goes with it less and less, at least
PRESSED = 2.5       # and so many times as far as it moves there: else her clothes beside it would be folded over each other
BEND = .3           # share of the shorter stretch beside a joint over which a limb bends there
TORN, EVENED = 1.2, 8       # how far side by side cells of her may be pulled apart or pressed, against all of her, and rounds of evening out
BACK = .5           # widths of her wrist that a hand, the heel of its palm and the ball of its thumb reach back past the wrist
ROOT = 1.           # widths of her wrist from where an arm comes into sight that go with her shoulder
STEPS = 8.          # degrees the rig's own legs turn against each other, from end to end, where each goes its own way
STANDS = .6         # share of the middle of both her thighs that lies where the old ones were, for them to go as those did
HAND, AT = .5, 2.   # widths of her wrist, squared, that a hand covers at least, and from her wrist within which it begins


def along(points: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """How far on, in pixels, points lie along a limb that runs through these joints, by the stretch of it nearest to each."""
    out, best, start = np.zeros(len(points)), np.full(len(points), np.inf), 0.
    for n, (a, b) in enumerate(zip(joints, joints[1:])):
        way = np.asarray(b, float) - a
        length = float(np.linalg.norm(way))
        s = (points - a) @ way / max(length, 1e-6)
        inside = np.clip(s, 0 if n else -np.inf, length if n < len(joints) - 2 else np.inf)
        off = np.linalg.norm(points - a - np.clip(s, 0, length)[:, None] * way / max(length, 1e-6), axis=1)
        closer = off < best
        best[closer], out[closer] = off[closer], (start + inside)[closer]
        start += length
    return out


def to_line(points: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """How far points lie from a line through joints."""
    best = np.full(len(points), np.inf)
    for a, b in zip(joints, joints[1:]):
        way = np.asarray(b, float) - a
        s = np.clip((points - a) @ way / max(float(way @ way), 1e-6), 0, 1)
        best = np.minimum(best, np.linalg.norm(points - a - s[:, None] * way, axis=1))
    return best


def off_line(shape: tuple[int, int], joints: np.ndarray) -> np.ndarray:
    """How far each pixel lies from a line through joints."""
    rows, cols = np.mgrid[:shape[0], :shape[1]]
    return to_line(np.stack([cols.ravel(), rows.ravel()], 1).astype(float), joints).reshape(shape)


def at_wrists(seen: np.ndarray, joints: np.ndarray, thick: float) -> tuple[dict[str, int], np.ndarray]:
    """Which piece of a mask of hands lies at each of her wrists, by the arm's name (0: none), and the pieces. A wrist that the
    picture does not have is left out.

    Args:
        seen: Where the drawing has hands.
        joints: Her joints, in its pixels.
        thick: How wide her wrist is.
    """
    labels, stats = blobs(closed(seen, 1))
    places = {n: np.argwhere(labels == n)[:, ::-1] for n in range(1, len(stats)) if stats[n, 4] > HAND * thick ** 2}
    at = {}
    for arm, (*_, wrist) in ARMS.items():
        x, y, sure = joints[wrist]
        if sure < SURE or not (0 <= x < seen.shape[1] and 0 <= y < seen.shape[0]):
            continue
        away = {n: float(np.hypot(*(place - (x, y)).T).min()) for n, place in places.items()}
        nearest = min(away, key=away.get, default=None)
        at[arm] = 0 if nearest is None or away[nearest] > AT * thick else nearest
    return at, labels


def hands(seen: np.ndarray, joints: np.ndarray, thick: float) -> dict:
    """The hands of a drawing: how many ``fingers`` stick out of the one at each of her wrists, by the arm's name (None where two
    hands lie together), and how many things are ``odd``: a wrist in the picture without a hand, a finger too many. Its arguments are
    those of `at_wrists`."""
    at, labels = at_wrists(seen, joints, thick)
    there = {arm: n for arm, n in at.items() if n}
    fingers = {arm: None if list(there.values()).count(n) > 1 else judging.fingers(labels == n) for arm, n in there.items()}
    return {'fingers': fingers, 'odd': len(at) - len(there) + sum(max(0, many - judging.FINGERS) for many in fingers.values() if many)}


@dataclass
class Resting:
    """What of her new limbs lies on something and what of them moves by itself."""

    on: list[tuple[np.ndarray, str]]        # where a hand, an elbow or a foot rests on the room, and the piece it rests on
    free: list[tuple]                       # an arm that turns by itself: where, its joints, its bones, its forearm, its hand
    turns: list[swing.Turn]                 # those bones
    face: list[np.ndarray] = field(default_factory=list)        # a hand at her face: her head lies in it, or it on her
    hers: list[np.ndarray] = field(default_factory=list)        # a hand that lies on her


def _on_her(rim: np.ndarray, itself: np.ndarray, hers: np.ndarray) -> bool:
    """Whether some of what is round a hand is she and not the arm it ends: her knee has an edge, and a hand that lies on it goes
    beyond that."""
    return (rim & hers & ~grow(itself, TOUCH // 2)).sum() > LIES * max(int(rim.sum()), 1)


def _way(moments, slot: str, spot: np.ndarray) -> np.ndarray:
    """How far from its place in the still a point goes with a piece, at each moment, in px."""
    here, at = spot[None].astype(float), (0, 0)
    weights, world = moments.as_on(slot, here), moments.world(here, at)
    return np.array([(moments.pixels(binding.posed(weights, world, moments.still, frame), at) - here)[0] for frame in moments.frames.values()])


def resting(scene, moments, figure: dict, parts: dict, old: set[str], hers: np.ndarray, masks: dict[str, np.ndarray],
            joints: np.ndarray, thick: float, drawn: np.ndarray, desk=(), level: float = 1e6) -> Resting:
    """What of her new limbs rests on something, and on what; and the arms that are raised and touch nothing, which turn by themselves.

    Args:
        old: The pieces she takes off with her old limbs.
        joints: Her 17 joints in the still: x, y and how sure each is.
        desk: What of the room lies before her trunk.
        level: Her trunk's place in the draw order.
    """
    at, sure, none = joints[:, :2], joints[:, 2], np.zeros(scene.size, bool)
    rows, cols = np.nonzero(hers)
    points = np.stack([cols, rows], 1).astype(float)
    arms, legs = (np.any([none] + [masks[word] for word in words if word in masks], axis=0)
                  for words in (('arm', 'hand', 'finger'), ('leg', 'foot', 'shoe', 'sock')))
    lines = {}
    for name, own in (ARMS | LEGS).items():
        if sure[list(own)].min() > SURE:
            line = at[list(own)]
            lines[name] = np.vstack([line, line[2] + (line[2] - line[1]) * (PALM if name in ARMS else SOLE)])
    off = {name: to_line(points, line) / thick for name, line in lines.items()}
    if not off:
        return Resting([], [], [])
    limb = np.array(list(off))[np.argmin(np.array(list(off.values())), axis=0)]
    if sure[[5, 6, 11, 12]].min() > SURE:
        off['trunk'] = to_line(points, np.array([at[[5, 6]].mean(0), at[[11, 12]].mean(0)])) / (.5 * np.linalg.norm(at[5] - at[6]) + 1)
    nearest = np.array(list(off))[np.argmin(np.array(list(off.values())), axis=0)]

    # (which way up is for her: one who lies on her back with her hands on her belly raises no arm)
    up = at[[5, 6]].mean(0) - at[[11, 12]].mean(0) if sure[[5, 6, 11, 12]].min() > SURE else np.array([0., -1.])
    up /= max(float(np.linalg.norm(up)), 1e-6)

    def spot(of):
        out = none.copy()
        out[rows[of], cols[of]] = True
        return out

    pieces = scene.pieces(old, scene.everything)
    own = owners(pieces)
    room = {i for i, piece in enumerate(pieces) if piece.slot not in figure['slots']}
    new = lambda: np.abs(soft(drawn, 1) - soft(flat(pieces), 1)).max(-1) > outfit.PAINTED

    def carries(i, zone) -> bool:
        """Whether she can lie on a piece there: what is before her only where she is drawn over it (no leaf that hides her elbow),
        and nothing that goes its own way beneath her (a bush in the wind, the sea)."""
        if pieces[i].index > level and (zone & pieces[i].body() & new()).sum() < outfit.LEAST // 2:
            return False
        lap = at[[11, 12]].mean(0)
        goes, hers_go = (_way(moments, slot, spot) for slot, spot in
                         ((pieces[i].slot, np.argwhere(zone).mean(0)[::-1]), (hers_at(scene, figure, old, lap, parts), lap)))
        far_off = np.linalg.norm(goes, axis=1).max()
        return far_off < STILL or np.linalg.norm(goes - hers_go, axis=1).max() < ALONG * far_off

    def beneath(zone):
        rim = grow(zone, 10) & ~grow(hers, 2)
        rim[:int(np.median(np.nonzero(zone)[0]))] = False
        i, n = np.unique(own[rim], return_counts=True)
        known = sorted(((int(m), int(k)) for k, m in zip(i, n) if int(k) in room), reverse=True)
        return next((pieces[k].slot for m, k in known if m > LAID * known[0][0] and carries(k, zone)), None)

    out = Resting([], [], [])
    for name, line in lines.items():
        words = ('hand', 'finger') if name in ARMS else ('foot', 'shoe')
        # (up to the tips of fingers that are stretched out, however slender her wrist is)
        end = np.any([none] + [masks[w] for w in words if w in masks], axis=0) & spot(limb == name)
        labels, _ = blobs(end)
        end = among(labels, sorted(set(np.unique(labels[spot(np.linalg.norm(points - line[2], axis=1) < 3.5 * thick)]).tolist()) - {0}))
        far_on = along(points, line[:3]) > np.linalg.norm(line[1] - line[0]) + .85 * np.linalg.norm(line[2] - line[1])
        mine = nearest == name
        # (what is a hand by name is this arm's, however near her trunk its thumb ends)
        zone = end & spot((limb == name) & (off[name] < 9)) | spot(far_on & mine & (off[name] < 2.5))
        if zone.sum() < outfit.LEAST // 2:        # (it ends out of sight)
            continue
        # (what the masks call her leg is none of an arm that lies along it, nor the other way round)
        this, that = (arms, legs) if name in ARMS else (legs, arms)
        whole, rim = spot(mine & (off[name] < 2.6)) & ~(that & ~this) | zone, grow(zone, TOUCH) & ~zone
        if name in ARMS and (rim & masks.get('face', none) & ~hers).sum() > TOUCHES * max(int(rim.sum()), 1):
            out.face.append(zone)
            continue
        fore = line[2] - line[1]
        itself = zone | whole & (this | spot(off[name] < SLEEVED))
        if name in ARMS and fore @ up <= RAISED * np.linalg.norm(fore) and _on_her(rim, itself, hers):
            out.hers.append(zone)
            continue
        if (rim & masks.get('face', none)).sum() > TOUCHES * max(int(rim.sum()), 1):
            continue
        if name in LEGS or line[1][1] - line[2][1] <= RAISED * np.linalg.norm(line[2] - line[1]):
            if slot := beneath(zone):
                out.on.append((zone, slot))
            continue
        # (beside an arm that is raised before her lies her shirt, and what the masks call that is none of it; nor is the sleeve on her upper arm
        # any of a bare forearm folded up before that)
        if name in ARMS and 'shirt' in masks and 'sleeve' in masks:
            lower = to_line(points, line[1:]) < to_line(points, line[:2]) + MIDDLE * thick
            middle, sleeve = spot(lower & (off[name] < MIDDLE)), masks['sleeve'] & ~arms
            bare = (middle & arms).sum() > 2 * (middle & sleeve).sum()
            shirt = opened((masks['shirt'] | sleeve) & ~arms & ~(sleeve & ~(bare & spot(lower))), outfit.LINE)
            whole, zone = whole & ~shirt, zone & ~shirt
        # (its outline goes with it: no mask has that whole)
        rest = hers & ~whole
        whole |= rest & grow(whole, 2 * outfit.LINE) & ~grow(opened(rest, outfit.LINE), outfit.LINE)
        chest = hers_at(scene, figure, old, at[[5, 6]].mean(0) * .7 + at[[11, 12]].mean(0) * .3, parts)
        turns = turning(scene, moments, name, line[:3], chest, parts[name]['slots'])
        out.turns += turns
        # (a forearm that is raised beside its own upper arm ends at its outline, not halfway to that)
        at_, (first, second) = np.argwhere(whole)[:, ::-1].astype(float), (line[:2], line[1:])
        fore = none.copy()
        # (it is before that where the two run over each other, folded up: there it has the say by half a wrist)
        fore[whole] = to_line(at_, second) < to_line(at_, first) + MIDDLE * thick
        # (and her hand is all of it the forearm's, also where it is folded back to lie beside her shoulder)
        hand = beyond_wrist(zone, line, thick)
        fore = up_to_its_line(fore, drawn, whole, thick) | hand
        out.free.append((whole, line, [turn.name for turn in turns], fore, hand))
    for name in ARMS.keys() & lines.keys():
        # (an elbow drawn over the desk before her lies on that)
        elbow = spot(np.linalg.norm(points - lines[name][1], axis=1) < 1.5 * thick)
        slot = beneath(elbow) if desk and elbow.any() else None
        lies = elbow & np.any([none] + [piece.body() for piece in pieces if piece.slot == slot], axis=0)
        if slot in desk and lies.sum() > outfit.LEAST // 2:
            out.on.append((lies, slot))
    return out


def beyond_wrist(hand: np.ndarray, joints: np.ndarray, thick: float) -> np.ndarray:
    """What of a hand lies from her wrist on, by the way her forearm goes: what the masks call a hand may take some of the arm."""
    elbow, wrist = joints[1], joints[2]
    way = (wrist - elbow) / max(float(np.linalg.norm(wrist - elbow)), 1e-6)
    rows, cols = np.nonzero(hand)
    on = (np.stack([cols, rows], 1) - wrist) @ way > -BACK * thick
    out = np.zeros(hand.shape, bool)
    out[rows[on], cols[on]] = True
    return out


def holding(how: Resting, holds: np.ndarray, hands: np.ndarray):
    """Let what she holds go with the hand that holds it: that rests, turns or lies as before, the thing with it.

    What two hands hold is stiff with them, or it would be torn between two arms that swing each by itself.

    Args:
        holds: The things in her hands.
        hands: Her hands.
    """
    things, stats = blobs(holds)
    pieces, sizes = blobs(hands & ~holds)
    for i in range(1, len(stats)):
        thing = things == i
        near = set(np.unique(pieces[grow(thing, outfit.LINE * 2)]).tolist()) - {0}
        mine = among(pieces, near)
        zone, two = thing | mine, sum(sizes[k, 4] >= outfit.LEAST for k in near) > 1
        turns = [n for n, (spot, *_) in enumerate(how.free) if (spot & mine).sum() > outfit.LEAST // 2]
        rests = [n for n, (spot, _) in enumerate(how.on) if (spot & mine).any()]
        faces = [n for n, spot in enumerate(how.face) if (spot & mine).any()]
        if faces:
            how.face[faces[0]] = how.face[faces[0]] | zone
        elif rests:
            how.on[rests[0]] = (how.on[rests[0]][0] | zone, how.on[rests[0]][1])
        elif len(turns) == 1 and not two:
            spot, line, names, fore, *hand = how.free[turns[0]]
            how.free[turns[0]] = (spot | zone, line, names, fore | thing, *(all_of_it | thing for all_of_it in hand))
        else:
            how.free = [arm for n, arm in enumerate(how.free) if n not in turns]
            how.hers = [spot for spot in how.hers if not (spot & mine).any()] + [zone]


def up_to_its_line(part: np.ndarray, drawn: np.ndarray, within: np.ndarray, reach: float) -> np.ndarray:
    """A part of a place with its border at the drawing's strongest line no further than `reach` from it, and with that line."""
    near = within & grow(part, round(reach)) & grow(within & ~part, round(reach))
    if not near.any():
        return part
    at = around(near, 4)
    picture = np.where(within[at][..., None], drawn[at], -1e3).astype(np.float32)       # (nothing is told by what lies beyond the place)
    out = part & ~near
    out[at] |= near[at] & (spread(picture, near[at], (part & ~near)[at], np.zeros(near[at].shape, np.float32)) > .5)
    return out | grow(out, 3) & ink(drawn) & within


def hers_at(scene, figure: dict, old: set[str], spot: np.ndarray, parts: dict) -> str:
    """What of the rig is her at a place of the still, her chest or her lap: the largest piece of her trunk or her legs that lies there,
    also under her old arms. (Those go their own way, and so does her hair.)"""
    x, y = np.rint(spot).astype(int)
    here = slice(max(y - 9, 0), y + 9), slice(max(x - 9, 0), x + 9)
    others = {slot for name in ('arm_L', 'arm_R', 'head') if name in parts for slot in parts[name]['slots']}
    mine = [piece for piece in scene.pieces((), scene.everything) if piece.slot in figure['slots'] or piece.slot in old]
    mine = [piece for piece in mine if piece.slot not in others] or mine
    shapes = [piece.whole(piece.alpha > .5) for piece in mine]
    return mine[max(range(len(mine)), key=lambda i: (bool(shapes[i][here].any()), int(shapes[i].sum())))].slot


def turning(scene, moments, name: str, joints: np.ndarray, on: str, was: set[str]) -> list[swing.Turn]:
    """The bones of a limb that turns by itself, hung on the piece `on` where that carries its first joint, in the rhythm of the
    limb the rig had there (`was`)."""
    rhythm, seconds = swing.rhythm(scene, moments, sorted(was), on)
    parent = moments.names[int(moments.as_on(on, joints[:1])[0].argmax())]
    return swing.limb(moments, name, parent, moments.world(joints, scene.everything), rhythm, seconds, swing.at_still(scene, seconds))


def steps(scene, moments, parts: dict, joints: np.ndarray, thick: float) -> list[tuple[np.ndarray, set[str]]]:
    """Her legs where each goes its own way as the rig's own do, in a walk: the one behind first, of each its line from the hip on, and
    the pieces of the old leg it goes with. None when the old ones stay side by side, or she does not stand where she stood.

    Args:
        joints: Her 17 joints in the still: x, y and how sure each is.
    """
    at, sure = joints[:, :2], joints[:, 2]
    if sure[[11, 12, 13, 14]].min() <= SURE or any(name not in parts for name in LEGS):
        return []
    pieces = scene.pieces((), scene.everything)
    old = {name: max((p for p in pieces if p.slot in parts[name]['slots']), key=lambda p: p.body().sum(), default=None) for name in LEGS}
    if any(piece is None for piece in old.values()):
        return []
    lines = {name: np.array([at[hip], at[knee], at[ankle] if sure[ankle] > SURE else 2 * at[knee] - at[hip]])
             for name, (hip, knee, ankle) in LEGS.items()}
    height, width = scene.size
    thighs = {}
    for name, (hip, knee, _) in lines.items():
        spots = hip + np.linspace(.3, 1, 24)[:, None] * (knee - hip)
        thighs[name] = spots[((spots >= 0) & (spots <= (width - 1, height - 1))).all(1)]
    if min(map(len, thighs.values())) < 4:
        return []
    near = {name: far(piece.body()) <= thick for name, piece in old.items()}

    def stands(pairs):
        return min(float(near[was][tuple(np.rint(thighs[name][:, ::-1]).astype(int).T)].mean()) for name, was in pairs)

    # (a pose model takes one of her legs for the other when it sees her from the side)
    pairs = max([(('leg_L', 'leg_L'), ('leg_R', 'leg_R')), (('leg_L', 'leg_R'), ('leg_R', 'leg_L'))], key=stands)
    if stands(pairs) < STANDS:
        return []

    def turned(name, was):
        upper, lower = (_way(moments, old[was].slot, spot) + spot for spot in thighs[name][[0, -1]])
        return np.unwrap(np.arctan2(*(lower - upper).T))

    if np.degrees(np.ptp(np.subtract(*(turned(*pair) for pair in pairs)))) < STEPS:
        return []
    return [(lines[name], set(parts[was]['slots'])) for name, was in sorted(pairs, key=lambda pair: old[pair[1]].index)]


def legs_apart(drawn: np.ndarray, hers: np.ndarray, legs: np.ndarray, soles: np.ndarray, others: np.ndarray,
               lines: list[np.ndarray], thick: float) -> list[np.ndarray]:
    """Her legs where each goes its own way (`steps`), the one behind first, from the hem on they come out of: that and its line are her
    clothes'. None when they are not to be told from those.

    Args:
        legs, soles, others: What the segmenter says is a leg or a foot, a foot or a shoe, and an arm or a hand.
        lines: Of each its line from the hip on.
    """
    none, (behind, before) = hers & False, lines
    cloth = opened(hers & ~grow(legs | others, 3), 4)
    bare = hers & grow(legs, 2 * TOUCH) & ~others & ~outfit.to_the_lines(cloth, drawn, hers)
    _, near = taken_apart(drawn, bare, none, soles, before, np.vstack([behind[:1], behind]), none, thick)
    out = [bare & ~near, near]
    return out if min(spot.sum() for spot in out) >= outfit.LEAST else []


def may_cross(at: np.ndarray, thick: float) -> bool:
    """Whether her legs may be laid over each other, by her 17 joints: her feet are then no further apart than her hips are wide."""
    up = at[[5, 6], :2].mean(0) - at[[11, 12], :2].mean(0)
    side = np.array([-up[1], up[0]]) / max(float(np.hypot(*up)), 1.)
    hips, feet = (abs(float((at[a, :2] - at[b, :2]) @ side)) for a, b in ((11, 12), (15, 16)))
    return feet < max(hips, HIPS * thick)       # (seen from the side her hips have no width)


def crossed(at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The joints of the leg that is laid over the other one, and of the other.

    Its knee is the higher one, along her trunk, and it comes from the hip that is further away from there. (A pose model takes
    one hip for the other where knees lie on each other.)

    Args:
        at: Her 17 joints.
    """
    up = at[[5, 6]].mean(0) - at[[11, 12]].mean(0)
    knee = max((13, 14), key=lambda k: float(at[k] @ up))
    hip = max((11, 12), key=lambda h: float(np.linalg.norm(at[h] - at[knee])))
    return at[[hip, knee, knee + 2]], at[[23 - hip, 27 - knee, 29 - knee]]


def taken_apart(drawn: np.ndarray, hers: np.ndarray, arms: np.ndarray, feet: np.ndarray, front: np.ndarray, back: np.ndarray,
                rest: np.ndarray, thick: float) -> tuple[np.ndarray, np.ndarray]:
    """Where the drawing has her arms and the leg in front, told apart at the lines between them.

    Args:
        hers: Her below her head.
        arms, feet: What the segmenter says is an arm or a hand, a foot or a shoe.
        front, back: The joints of the leg in front and of the other one.
        rest: What is neither an arm nor a leg: her shirt.
        thick: How wide her wrist is.
    """
    arms = outfit.to_the_lines(closed(arms & hers, 2), drawn, hers)
    legs = hers & ~arms
    labels, stats = blobs(feet & legs)
    ends = np.zeros(hers.shape, bool)
    for n in range(1, len(stats)):
        if stats[n, 4] > thick ** 2 / 8:
            spot = labels == n
            to_front, to_back = (float(np.hypot(*(np.argwhere(spot)[:, ::-1] - ankle).T).min()) for ankle in (front[-1], back[-1]))
            if to_front < to_back + thick:      # (of two ankles at one foot the one in front has it)
                ends |= spot
    # (a bit of her trousers between two fingers that no word names is no shirt)
    labels, stats = blobs(rest)
    rest = among(labels, [n for n in range(1, len(stats)) if stats[n, 4] > thick ** 2])
    over, under = off_line(hers.shape, front), off_line(hers.shape, back[1:])
    seeds = [(over < MIDDLE * thick) & legs & ~grow(rest, 3) | wear(ends, 2),
             ((under < MIDDLE * thick) & (over > APART * thick) | wear(rest, 4)) & legs & ~ends]
    leg = outfit.to_the_lines(parted(drawn, legs, seeds) == 0, drawn, legs) & ~arms
    arms, leg, _ = settled([arms, leg, legs & ~leg])
    return arms, leg


def settled(sheets: list[np.ndarray]) -> list[np.ndarray]:
    """A scrap of a sheet that lies apart from the rest of it goes to the one it lies at: the line between her two hands is no
    part of her trousers."""
    sheets = [sheet.copy() for sheet in sheets]
    for n, sheet in enumerate(sheets):
        labels, stats = blobs(sheet)
        for i in range(1, len(stats)):
            if stats[i, 4] < outfit.CHIP:
                scrap = labels == i
                round_ = grow(scrap, 2)
                beside = [int((round_ & other).sum()) if m != n else 0 for m, other in enumerate(sheets)]
                if max(beside):
                    sheets[n] &= ~scrap
                    sheets[int(np.argmax(beside))] |= scrap
    return sheets


def torn(scene, moments, spread: np.ndarray, bones: np.ndarray, region: np.ndarray, left: int, top: int) -> np.ndarray:
    """Where a field of weights pulls what it holds out of its shape at some moment, against the whole of it then.

    Args:
        spread: The share of each of the `bones` (numbers) at every cell of `region`, whose first cell is number `left`, `top` of the scene.
    """
    y, x = np.mgrid[:region.shape[0], :region.shape[1]]
    whole, out = region[:-1, :-1] & region[:-1, 1:] & region[1:, :-1], region & False
    if not whole.any() or not moments.frames:
        return out
    at = moments.world(np.stack([(x.ravel() + left) * CELL + CELL / 2, (y.ravel() + top) * CELL + CELL / 2], 1).astype(float), scene.everything)
    share, step_ = spread.reshape(len(bones), -1).T.astype(np.float64), CELL / moments.scale
    for frame in moments.frames.values():
        goes = []
        for bone in bones:
            (was, base), (now, to) = binding._matrix(moments.still['bones'][bone]), binding._matrix(frame['bones'][bone])
            turn = now @ np.linalg.inv(was)
            goes.append([*turn.ravel(), *(to - turn @ base)])
        a, b, c, d, e, f = (share @ np.array(goes)).T
        to = np.stack([a * at[:, 0] + b * at[:, 1] + e, c * at[:, 0] + d * at[:, 1] + f], -1).reshape(region.shape + (2,))
        (a, c), (b, d) = (np.moveaxis(side, -1, 0)[:, whole] / step_ for side in (to[:-1, 1:] - to[:-1, :-1], to[:-1, :-1] - to[1:, :-1]))
        most, least = np.hypot(a + d, c - b) / 2, np.hypot(a - d, c + b) / 2        # (their sum and difference: the longest and the shortest way)
        size = max(float(np.median(np.sqrt(np.abs(a * d - b * c)))), 1e-6)
        out[:-1, :-1][whole] |= (most + least > TORN * size) | (most - least < size / TORN)
    return out


class Carried(outfit.Cloth):
    """How a sheet of her new body hangs: what is `held` as told there, the rest of it evenly between that. Limbs turn on bones of
    their own from where they begin.

    Args:
        region: Where it is.
        held: Places of it, each with the function that gives the weights at points there: her trunk first, which gives way to a limb that
            turns before it, then what does not.
        turning: Limbs: where each is (None: all of it), its joints and where it ends, the numbers of its three bones, where it is
            beyond its second joint (None: wherever that stretch of it is the nearest) and, of an arm, where its hand is: that moves
            as one, and the arm bends for it before the wrist.
        gives: Whether the first of the places that are held gives way: where it is no trunk, but a hand on her knee, it stays.
    """

    def __init__(self, scene, moments, slots, body, region: np.ndarray, held, turning=(), gives: bool = True):
        super().__init__(scene, moments, slots, body)
        self.region, self.held, self.turning, self.gives, self._field = region, held, turning, gives, None

    def _moves(self, joints: np.ndarray, own) -> float:
        """How far the end of a limb goes, in px, from where it would be if it hung with what it begins on."""
        if not self.moments.frames:
            return 0.
        here = np.asarray(joints[2], float)[None]
        turned = np.zeros((1, len(self.moments.names)))
        turned[0, own[-1]] = 1
        world, still = self.moments.world(here, (0, 0)), self.moments.still
        ways = [[self.moments.pixels(binding.posed(weights, world, still, frame), (0, 0))[0] for frame in self.moments.frames.values()]
                for weights in (turned, self.held[0][1](here))]
        return float(np.linalg.norm(np.subtract(*ways), axis=1).max())

    def _spread(self):
        height, width = self.region.shape
        rows, cols = -(-height // CELL), -(-width // CELL)

        def small(mask):
            full = np.zeros((rows * CELL, cols * CELL), np.float32)
            full[:height, :width] = mask
            return cv2.resize(full, (cols, rows), interpolation=cv2.INTER_AREA)

        region = grow(small(self.region) > 0, 1)
        r, c = np.nonzero(region)
        at, (top, left) = (slice(r.min(), r.max() + 1), slice(c.min(), c.max() + 1)), (r.min(), c.min())
        region, fixed, known, loose = region[at], np.zeros_like(region[at]), [], np.zeros_like(region[at])
        for n, (spot, weights) in enumerate(self.held):
            here = (small(spot) > .5)[at] & region & ~fixed
            if not here.any():
                here = (small(spot) > .1)[at] & region & ~fixed
            y, x = np.nonzero(here)
            if len(y):
                known.append((y, x, weights(np.stack([(x + left) * CELL + CELL / 2, (y + top) * CELL + CELL / 2], 1).astype(float))))
                fixed |= here
                loose |= here & (n == 0 and self.gives)
        if not known:       # (her arms may hide all of the trunk that is told: then she hangs as that does)
            fixed, loose, (y, x) = region.copy(), region & self.gives, np.nonzero(region)
            known.append((y, x, self.held[0][1](np.stack([(x + left) * CELL + CELL / 2, (y + top) * CELL + CELL / 2], 1).astype(float))))
        labels, _ = blobs(region)
        region = among(labels, list(set(np.unique(labels[fixed]).tolist()) - {0}))
        bones = np.flatnonzero(np.max([w.max(0) for _, _, w in known], axis=0) > .01)
        values = np.zeros((len(bones),) + region.shape)
        for y, x, w in known:
            values[:, y, x] = w[:, bones].T
        spread = binding.even(region, fixed, values, close=1e-3)
        # (frills and ribbons of the old clothes swing by themselves: what lies over them now goes evenly with what is round it)
        loose &= region
        labels, _ = blobs(region)
        for n in range(EVENED):
            gives = grow(torn(self.scene, self.moments, spread, bones, region, left, top), 1 + 2 * n) & loose
            gives &= ~among(labels, list(set(np.unique(labels[region]).tolist()) - set(np.unique(labels[fixed & ~gives]).tolist())))
            if not gives.any():
                break
            fixed, loose = fixed & ~gives, loose & ~gives
            spread = binding.even(region, fixed, values, close=1e-3)
        _, nearest = cv2.distanceTransformWithLabels((~region).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        n = np.zeros(int(nearest.max()) + 1, int)
        n[nearest[region]] = np.flatnonzero(region)
        spread = spread.reshape(len(bones), -1)[:, n[nearest.ravel()]].reshape(spread.shape).astype(np.float32)
        y, x = np.mgrid[:region.shape[0], :region.shape[1]]
        middle = np.stack([(x + left) * CELL + CELL / 2, (y + top) * CELL + CELL / 2], -1).astype(float).reshape(-1, 2)

        def nearest_to(spot):
            """How far a cell goes with a place and not with the rest. (A finger is narrower than a cell, and the mesh goes a little
            beyond it: each cell goes with what is nearest to it.)"""
            here, rest = small(spot)[at], small(self.region & ~spot)[at]
            mine = far((here > .02) & (here >= rest)) < far((rest > .02) & (rest > here))
            return step((soft(mine.astype(np.float32), .8) - .2) / .6)

        there = small(self.region)[at] > .02
        _, next_to = cv2.distanceTransformWithLabels((~there).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        cells = np.zeros(int(next_to.max()) + 1, int)
        cells[next_to[there]] = np.flatnonzero(there)

        def beside(spot, others, told, most):
            """A limb that turns and she beside it: how many cells she is from its outline there, not across a gap nor in what holds on to
            something else, and what its own cells are `told` gone on evenly over so many (`most`) of hers."""
            can = there & ~np.any([there & False] + [small(other & ~spot)[at] > .5 for other in others], axis=0)
            its = (nearest_to(spot) > .5) & can
            ring = grow(its, 1) & can
            rings = np.where(ring, np.float32(0), np.inf)
            for k in range(1, most):
                ring = grow(ring, 1) & can
                rings[ring & np.isinf(rings)] = k
            told, known = np.stack(told, -1).astype(np.float32), its
            out = told * its[..., None]
            for _ in range(3 * most):
                mean = cv2.blur(out, (3, 3)) / np.maximum(cv2.blur(known.astype(np.float32), (3, 3)), 1e-6)[..., None]
                known = grow(known, 1) & ring
                out = np.where(its[..., None], told, mean * known[..., None])
            out = np.where(known[..., None], out, told).reshape(-1, told.shape[-1])[cells[next_to.ravel()]]
            return rings.ravel()[cells[next_to.ravel()]].reshape(rings.shape), [a.reshape(rings.shape) for a in out.T]

        spots = [spot for spot, *_ in self.turning]
        for n, (spot, joints, own, beyond, *hand) in enumerate(self.turning):
            first, second = (float(np.linalg.norm(b - a)) for a, b in zip(joints[:2], joints[1:3]))
            bend = BEND * min(first, second)

            last = first + second - (bend if hand else 0)       # (where the bend at her wrist has its middle: a hand has none of it)

            def shares(on):
                on = on.reshape(region.shape)
                return [step((on - a) / (b - a)) for a, b in ((0, .7 * first), (first - bend, first + bend), (last - bend, last + bend))]

            if beyond is None:
                on = along(middle, joints)
                share = shares(on)
            else:       # (all of its outline goes with it: where it parts from the first stretch lies beyond that)
                by = nearest_to(grow(beyond, round(1.5 * CELL)) & self.region)
                on, after = np.minimum(along(middle, joints[:2]), first), first + np.maximum(along(middle, joints[1:]), 0)
                share = [a * (1 - by) + b * by for a, b in zip(shares(on), shares(after))]
                on = on * (1 - by.ravel()) + after * by.ravel()
            if hand:
                stiff = nearest_to(grow(hand[0], round(1.5 * CELL)) & self.region)
                share = [np.maximum(a, stiff) for a in share]
            near = np.float32(1)
            if spot is not None:
                # (what of her lies beside it goes with that place of it less and less: were it at once, the limb would be pressed flat along
                # its edge when it moves towards her)
                wide = PRESSED * self._moves(joints, own) / CELL * np.clip(on / max(first + second, 1e-6), 0, 1.5).reshape(region.shape)
                others = [other for other, _ in self.held[1:]] + spots[:n] + spots[n + 1:]
                rings, (wide, *share) = beside(spot, others, [wide, *share], int(np.ceil(max(ROUND, wide.max()))))
                near = np.clip(1 - rings / np.maximum(ROUND, wide), 0, 1)
            turned = [near * a for a in (share[0] * (1 - share[1]), share[1] * (1 - share[2]), share[1] * share[2])]
            spread = np.concatenate([spread * (1 - near * share[0]), np.stack(turned).astype(np.float32)])
            bones = np.append(bones, own)
        return spread, bones, left, top

    def __call__(self, whole: np.ndarray):
        if self._field is None:
            self._field = self._spread()
        spread, bones, left, top = self._field

        def weigh(points: np.ndarray) -> np.ndarray:
            x, y = np.float32(points[:, 0] / CELL - .5 - left)[None], np.float32(points[:, 1] / CELL - .5 - top)[None]
            out = np.zeros((len(points), len(self.moments.names)))
            for k, bone in enumerate(bones):
                out[:, bone] += cv2.remap(spread[k], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
            np.put_along_axis(out, np.argsort(-out, axis=1)[:, binding.MOST_BONES:], 0, axis=1)
            return out / np.maximum(out.sum(1, keepdims=True), 1e-9)

        return weigh


def on_the_leg(arms: np.ndarray, leg: np.ndarray, hands: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Of her arms before her trunk those with a hand on the leg in front, and what of her hands lies there. (An arm whose hand is at her
    chin or behind that leg hangs from her shoulder as in any other pose.)"""
    labels, stats = blobs(hands & arms)
    rest = hands & False
    for n in range(1, len(stats)):
        spot = labels == n
        rim = grow(spot, TOUCH) & ~spot
        if (rim & leg).sum() > TOUCHES * max(int(rim.sum()), 1):
            rest |= spot
    labels, _ = blobs(arms)
    return among(labels, np.unique(labels[rest])), rest


def with_the_leg(on: outfit.Cloth, leg: np.ndarray, hands: np.ndarray):
    """The weights of hands that rest on a leg: at every place those the leg has at their rim, so that they stay as drawn."""
    return as_one(on(leg), grow(hands, 6) & leg)


def apart(places: list[np.ndarray]) -> list[np.ndarray]:
    """Places as those that touch each other: one hand on the other lies there with it."""
    if not places:
        return []
    every = np.any(places, axis=0)
    labels, stats = blobs(grow(every, 3))
    return [every & (labels == n) for n in range(1, len(stats))]


def as_one(weigh, place: np.ndarray):
    """The weights of what is stiff, such as a hand: at every one of its points those that `weigh` gives the whole `place`."""
    rows, cols = np.nonzero(place)
    row = weigh(np.stack([cols, rows], 1).astype(float)[::7]).mean(0)
    row[np.argsort(-row)[binding.MOST_BONES:]] = 0
    row /= row.sum()
    return lambda points: np.repeat(row[None], len(points), 0)


def roots(arms: np.ndarray, lines: list[np.ndarray], thick: float) -> np.ndarray:
    """Where arms come out of their sleeves."""
    out = np.zeros(arms.shape, bool)
    rows, cols = np.nonzero(arms)
    points = np.stack([cols, rows], 1).astype(float)
    whose = np.argmin([to_line(points, line) for line in lines], axis=0)
    for n, line in enumerate(lines):
        mine = whose == n
        if mine.any():
            on = along(points[mine], line)
            first = on < np.percentile(on, 1) + ROOT * thick
            out[rows[mine][first], cols[mine][first]] = True
    return out
