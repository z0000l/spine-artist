"""What carries a new part when the rig moves.

A new part has no bones of its own. It is carried by what it touches: where it hangs on the body it moves as the body does
there, a hand against the face goes with the face, an elbow on a desk stays on the desk. Between those places the part
bends evenly. For the rig all of it is weights on the official bones."""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from .. import pose
from .masks import among, blobs, far, grow
from .order import Order
from .scene import BEHIND, Piece, Scene

ROOT = 45           # px: the part hangs on the body within this of the place nearest to where the old part ended
BESIDE = 200        # px round that place, in which the body is looked for
RESTS = .3          # px: a piece that never moves further is the room's, whatever shows of it between her hair
TOUCH = 8           # px between the part and the face that still count as touching
SHOWS = 400         # px: a piece of the body of which less shows carries nothing
CELL = 6            # px: the side of a cell of the grid the shares are spread over
MOST_BONES = 8      # a vertex hangs on at most this many bones
TALK = ('Talk', 'Look_', 'Pat_')    # what a scene plays over its idle
PLAIN = '00'        # the plain face, played over the idle where a rig has one

HAIR = re.compile(r'(?<!c)hair', re.I)       # a segmenter may miss hair spread on a bed; a chair is none

FPS = 30            # of a rig's keys: a cut lies between two frames of them
LEAP = 100          # units: a piece that goes at most this far from one frame to the next has not jumped...
SPIKE = 3           # ...nor one that goes less than so many times as far as on the frames beside: a pan, however fast, keeps going
NUDGE = .002        # s: off a take's ends, where a key stored as a float may not count yet


def is_take(animation: str | None) -> bool:
    """Whether a still of this animation is one of a take, not of an idle."""
    return bool(animation) and not animation.lower().startswith('idle')


def shows(box) -> float:
    """How much of the camera's view a box (left, lower, right, upper edge) covers, in square units; 0 when it lies out of it."""
    left, low, right, high = box
    x0, y0, x1, y1 = pose.CAMERA
    return max(min(right, x1) - max(left, x0), 0) * max(min(high, y1) - max(low, y0), 0)


def cuts(moments: list[dict]) -> list[int]:
    """The frames at which an animation cuts hard: most of what is seen shows another thing than on the frame before, or has
    jumped from there. (A pan moves all of it alike, on and on.)

    Args:
        moments: Per frame, what each slot shows: ``[attachment, blend, left, lower, right, upper]`` (`pose.run`).
    """
    def went(k: int, slot: str) -> float | None:
        """How far a slot went into frame `k`; None when it does not show the same thing on both."""
        a, b = moments[k - 1].get(slot), moments[k].get(slot)
        return max(abs(x - y) for x, y in zip(a[2:], b[2:])) if a and b and a[0] == b[0] else None

    out = []
    for k in range(1, len(moments)):
        seen, jumped = 0., 0.
        for slot in moments[k - 1].keys() | moments[k].keys():
            weight = max((shows(m[slot][2:]) for m in moments[k - 1:k + 1] if slot in m and not m[slot][1]), default=0.) ** .5
            seen += weight
            far = went(k, slot)
            if far is not None and far > LEAP:
                beside = [went(n, slot) for n in (k - 1, k + 1) if 0 < n < len(moments)]
                far = None if far > SPIKE * max((b for b in beside if b is not None), default=0.) else far
            if far is None:
                jumped += weight
        if jumped > seen / 2:
            out.append(k)
    return out


def takes(run: dict) -> list[tuple[float, float]]:
    """The spans of an animation between its hard cuts: the first and the last frame of each, in seconds.

    Args:
        run: The animation frame by frame (`pose.run` at `FPS`).
    """
    edges = [0, *cuts(run['moments']), len(run['moments'])]
    return [(a / FPS, min((b - 1) / FPS, run['length'])) for a, b in zip(edges, edges[1:])]


def looked_at(time: float, given, run: dict) -> list[tuple[float, float]]:
    """The spans a still of an animation that is no idle is looked at in: those its ``posed.json`` lists under ``spans``,
    and the take the still lies in when none of them holds it."""
    out = [(float(a), float(b)) for a, b in given or ()]
    if not any(a - NUDGE <= time <= b + NUDGE for a, b in out):
        found = takes(run)
        out.append(next((span for span in found if time < span[1] + 1 / FPS - NUDGE), found[-1]))
    return out


def never_in_view(run: dict, spans: list[tuple[float, float]]) -> set[str]:
    """The slots that show in a run of an animation and lie out of the camera's view at every frame of these spans."""
    moments, after = run['moments'], set(cuts(run['moments']))
    every = {slot for moment in moments for slot in moment}
    # (a span may be told to end at a cut: that frame shows what comes next)
    seen = {slot for a, b in spans for k in range(round(a * FPS), min(round(b * FPS) + 1, len(moments)))
            if k == round(a * FPS) or k not in after or k < round(b * FPS)
            for slot, shown in moments[k].items() if shows(shown[2:])}
    return every - seen


def shared(spans: list[tuple[float, float]], count: int) -> list[float]:
    """About `count` times shared among spans by their length, in each from its first frame to its last."""
    whole = max(sum(b - a for a, b in spans), 1e-9)
    return [round(float(t), 4) for a, b in spans
            for t in np.linspace(a + NUDGE, max(b - NUDGE, a + NUDGE), max(2, round(count * (b - a) / whole)))]


class Moments:
    """The rig at its still, all through its idle, and all through what plays over the idle. A still of an animation that is
    no idle has the moments of the take it lies in instead (`looked_at`), in ``spans``."""

    spans: list = []                    # of a take: the spans it is seen in, in seconds...
    away: frozenset = frozenset()       # ...and the slots that are out of the camera's view all through them
    listed: dict[str, set] = {}         # the slots a caller says are hers (``hers``) and are not (``not_hers``)
    _bound: dict[str, list] | None = None       # what every slot hangs on, and as `hung` tells it, once asked for
    _hung: dict[str, np.ndarray] | None = None

    def __init__(self, scene: Scene, idle_steps: int = 12, over_steps: int = 8):
        self.scene = scene
        probe = pose.frames(scene.skel, scene.atlas, [{'name': 'probe', 'tracks': []}])
        lengths = probe['animations']
        self.idle = pose.idle_name(lengths, scene.info['animation'])
        if is_take(self.idle):
            run = pose.run(scene.skel, scene.atlas, self.idle, FPS)
            self.spans = looked_at(scene.info['time'], scene.info.get('spans'), run)
            self.away = frozenset(never_in_view(run, self.spans))
        at_rest = [{'track': 0, 'animation': self.idle, 'time': scene.info['time']}] if self.idle else []
        if scene.info['animation'] is None and PLAIN in lengths:       # as the still was posed
            at_rest.append({'track': 1, 'animation': PLAIN, 'time': 0})
        over = at_rest[1:]
        spec = [{'name': 'still', 'tracks': at_rest}]
        # (an idle goes round: its end is its beginning. A take is seen from its first frame to its last)
        for t in shared(self.spans, idle_steps + 5 * over_steps) if self.spans else ():
            length = lengths[self.idle]
            spec.append({'name': f'{self.idle} {round(t * 1000)}/{round(length * 1000)}',       # (`swing.when` reads that)
                         'tracks': [{'track': 0, 'animation': self.idle, 'time': min(t, length), 'loop': False}] + over})
        for i in range(idle_steps if self.idle and not self.spans else 0):
            spec.append({'name': f'{self.idle} {i}/{idle_steps}',
                         'tracks': [{'track': 0, 'animation': self.idle, 'time': lengths[self.idle] * i / idle_steps}] + over})
        for name in lengths:
            if self.idle and not self.spans and name.startswith(TALK) and name.endswith('_M'):
                for i in range(over_steps):
                    spec.append({'name': f'{name} {i}/{over_steps}',
                                 'tracks': [{'track': 0, 'animation': self.idle, 'time': 0},
                                            {'track': 1, 'animation': name, 'time': lengths[name] * i / over_steps}]
                                 + [{'track': 2, 'animation': face, 'time': lengths[name] * i / over_steps}
                                    for face in [f'{name[:-1]}A'] if face in lengths]})       # (its face, as the game plays it)
        self.rig = pose.frames(scene.skel, scene.atlas, spec, looks=True)
        self.frames = self.rig['frames']
        self.still = self.frames['still']
        self.names = [b['name'] for b in self.rig['bones']]
        self.at_rest = at_rest          # the animations the still is posed in
        left, _, _, top = scene.composite.frame
        self.scale = scene.composite.density * scene.composite.geometry['textureDensity']   # still pixels a world unit
        self._origin = (left + scene.box[0] / self.scale, top - scene.box[1] / self.scale)

    def in_view(self, slots) -> np.ndarray:
        """Where of the still the camera looks at one of the moments: at each its view lies elsewhere on her, as far as the
        rig pans and zooms the scene under it. Told by the way `slots`, hers, lie then against the still."""
        x0, y0, x1, y1 = pose.CAMERA
        view = np.array([complex(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
        out = np.zeros(self.scene.size, np.uint8)
        for frame in self.frames.values():
            both = [(a, b) for slot in slots for a, b in [(self.vertices(self.still, slot), self.vertices(frame, slot))]
                    if a is not None and b is not None and len(a) == len(b)]
            if not both:
                continue
            before, now = (np.concatenate(side) @ (1, 1j) for side in zip(*both))
            here, there = before - before.mean(), now - now.mean()
            turn = np.vdot(here, there) / max(np.vdot(here, here).real, 1e-9)      # (turned and zoomed, as one complex number)
            if abs(turn) < 1e-6:
                continue
            at = (view - now.mean()) / turn + before.mean()
            corners = self.pixels(np.stack([at.real, at.imag], 1), (0, 0))
            cv2.fillConvexPoly(out, np.rint(corners).astype(np.int32), 1)
        return out > 0

    def world(self, points: np.ndarray, place) -> np.ndarray:
        """Points of a place (x, y in pixels) in the rig's world."""
        points = np.asarray(points, np.float64)
        return np.stack([self._origin[0] + (points[:, 0] + place[0]) / self.scale,
                         self._origin[1] - (points[:, 1] + place[1]) / self.scale], 1)

    def pixels(self, points: np.ndarray, place) -> np.ndarray:
        return np.stack([(points[:, 0] - self._origin[0]) * self.scale - place[0],
                         (self._origin[1] - points[:, 1]) * self.scale - place[1]], 1)

    def vertices(self, frame: dict, slot: str) -> np.ndarray | None:
        if slot == BEHIND:      # (the rig has no such slot: it lies still)
            return np.asarray(self.scene.attachments[0]['vertices'], np.float64).reshape(-1, 2)
        shown = frame['slots'].get(slot)
        return None if shown is None else np.asarray(shown['vertices'], np.float64).reshape(-1, 2)

    def rests(self, slot: str) -> bool:
        """Whether a piece stays where the still has it at every moment."""
        rest = self.vertices(self.still, slot)
        if rest is None:
            return False
        shown = [v for v in (self.vertices(frame, slot) for frame in self.frames.values()) if v is not None and len(v) == len(rest)]
        return max(float(np.abs(v - rest).max()) for v in shown) * self.scale < RESTS

    def corners(self, slot: str, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For points of the world the corners of the triangle of the slot's mesh they lie in or nearest to, and their shares."""
        v = self.vertices(self.still, slot)
        sides = self.scene.attachments[0]['triangles'] if slot == BEHIND else self.rig['triangles'][slot]
        t = np.asarray(sides, int).reshape(-1, 3)
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        area = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        area = np.where(np.abs(area) < 1e-9, 1e-9, area)
        corners, shares = np.zeros((len(p), 3), int), np.zeros((len(p), 3), np.float32)
        for start in range(0, len(p), 4000):
            d = p[start:start + 4000, None] - c[None]
            u = ((b[:, 1] - c[:, 1]) * d[..., 0] + (c[:, 0] - b[:, 0]) * d[..., 1]) / area
            w = ((c[:, 1] - a[:, 1]) * d[..., 0] + (a[:, 0] - c[:, 0]) * d[..., 1]) / area
            three = np.stack([u, w, 1 - u - w], -1)
            nearest = np.maximum(-three, 0).sum(-1).argmin(1)
            corners[start:start + 4000], shares[start:start + 4000] = t[nearest], three[np.arange(len(d)), nearest]
        beside = (shares < 0).any(1)
        if beside.any():
            corners[beside], shares[beside] = _on_the_edge(p[beside], v, t)
        return corners, shares

    def hung(self, slot: str) -> np.ndarray:
        """The share of every bone in every corner of a piece's mesh."""
        if self._hung is None:
            self._hung = {}
        if slot not in self._hung:
            bound = self.bound([slot])[slot]
            rows = self._hung[slot] = np.zeros((len(bound), len(self.names)), np.float32)
            for n, row in enumerate(bound):
                np.add.at(rows[n], np.asarray(row[::2], int), np.asarray(row[1::2], np.float32))
        return self._hung[slot]

    def as_on(self, slot: str, points: np.ndarray) -> np.ndarray:
        """Weights with which points of the still go wherever the piece there goes, bend as it bends; beside it as its edge."""
        corners, shares = self.corners(slot, self.world(points, (0, 0)))
        return _most((self.hung(slot)[corners] * shares[..., None]).sum(1).astype(float))

    def bound(self, slots) -> dict[str, list]:
        """The bones each vertex of these slots hangs on, with their shares."""
        if self._bound is None:     # (all of them at once: every question has the rig loaded anew)
            spec = [{'name': 'still', 'tracks': self.at_rest}]
            self._bound = pose.frames(self.scene.skel, self.scene.atlas, spec, sorted(s['name'] for s in self.rig['slots']))['weights']
        root = {BEHIND: [[0, 1.]] * 4} if self.scene.behind else {}       # (on the root, which carries the whole rig)
        return {slot: (self._bound | root)[slot] for slot in set(slots) if slot in self._bound | root}


def border(t: np.ndarray) -> np.ndarray:
    """The sides of a mesh that belong to one of its triangles only, each with the third corner of that triangle."""
    sides = np.concatenate([t[:, [0, 1, 2]], t[:, [1, 2, 0]], t[:, [2, 0, 1]]])
    _, which, count = np.unique(np.sort(sides[:, :2], axis=1), axis=0, return_inverse=True, return_counts=True)
    return sides[count[which.ravel()] == 1]


def _on_the_edge(p: np.ndarray, v: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For points beside a mesh the place on its edge nearest to each: the corners of the triangle there, and their shares."""
    sides = border(t)
    start, along = v[sides[:, 0]], v[sides[:, 1]] - v[sides[:, 0]]
    length = np.maximum((along ** 2).sum(1), 1e-9)
    corners, shares = np.zeros((len(p), 3), int), np.zeros((len(p), 3), np.float32)
    for first in range(0, len(p), 4000):
        off = p[first:first + 4000, None] - start[None]
        far = np.clip((off * along).sum(-1) / length, 0, 1)
        nearest = ((off - far[..., None] * along) ** 2).sum(-1).argmin(1)
        far = far[np.arange(len(off)), nearest]
        corners[first:first + 4000] = sides[nearest]
        shares[first:first + 4000] = np.stack([1 - far, far, far * 0], 1)
    return corners, shares


@dataclass
class Hold:
    """One place of the part and the official piece that carries it there."""

    why: str
    slot: str
    place: np.ndarray       # where on the part
    zone: np.ndarray        # where on the piece
    motion: dict            # per moment the rigid motion of that zone: turn, from, to
    bones: dict[int, float]


class Carrier:
    """Reads how places on the official pieces move."""

    def __init__(self, scene: Scene, moments: Moments, place):
        self.moments, self.place = moments, place

    def _corners(self, slot: str, zone: np.ndarray, most: int = 80) -> tuple[np.ndarray, np.ndarray]:
        """Points of the zone as shares of the corners of the mesh triangles they lie in."""
        rows, cols = np.nonzero(zone)
        pick = np.random.default_rng(0).permutation(len(rows))[:most]
        return self.moments.corners(slot, self.moments.world(np.stack([cols[pick], rows[pick]], 1), self.place))

    def motion(self, slot: str, zone: np.ndarray) -> dict[str, tuple]:
        """The rigid motion that best carries the zone, at every moment; none where the slot shows nothing."""
        corners, shares = self._corners(slot, zone)
        at = lambda v: (v[corners] * shares[..., None]).sum(1)
        rest = self.moments.vertices(self.moments.still, slot)
        p0 = at(rest)
        out = {}
        for name, frame in self.moments.frames.items():
            v = self.moments.vertices(frame, slot)
            if v is None or len(v) != len(rest):
                out[name] = (np.eye(2), np.zeros(2), np.zeros(2))
                continue
            p = at(v)
            m0, m1 = p0.mean(0), p.mean(0)
            turn = np.eye(2)
            if len(p0) > 2:
                u, _, vt = np.linalg.svd((p0 - m0).T @ (p - m1))
                turn = vt.T @ np.diag([1, np.sign(np.linalg.det(vt.T @ u.T)) or 1]) @ u.T
            out[name] = (turn, m0, m1)
        return out

    def bones(self, slot: str, zone: np.ndarray, weights: list, most: int = 4) -> dict[int, float]:
        """The bones the piece hangs on in the zone, each with its share."""
        corners, shares = self._corners(slot, zone)
        out: dict[int, float] = {}
        for triangle, share in zip(corners, shares):
            for vertex, part in zip(triangle, share):
                row = weights[int(vertex)]
                for bone, weight in zip(row[::2], row[1::2]):
                    out[int(bone)] = out.get(int(bone), 0.) + part * weight / len(corners)
        out = dict(sorted(out.items(), key=lambda item: -item[1])[:most])
        total = sum(out.values())
        return {bone: float(weight / total) for bone, weight in out.items()}


def moved(motion: tuple, points: np.ndarray) -> np.ndarray:
    turn, start, end = motion
    return (points - start) @ turn.T + end


class People:
    """What the official pieces are of the girl, told by the segmenter's masks ``girl``, ``face`` and ``hair``.

    The pieces are judged where the new part does not lie, for it is the girl's itself, and where the segmenter looked
    (``looked``, everywhere when that is not given): the drawing may show no more than the end of her hair. A wall may show only between her hair:
    what never moves is not hers."""

    def __init__(self, pieces: list[Piece], own: np.ndarray, part: np.ndarray, found: dict[str, np.ndarray], moments: Moments,
                 figure: set[str]):
        clear = (own >= 0) & ~grow(part, 3) & found.get('looked', True)
        count = np.bincount(own[clear], minlength=len(pieces))
        shown = [i for i in range(len(pieces)) if (own == i).any()]
        share = {word: np.bincount(own[clear & found[word]], minlength=len(pieces)) / np.maximum(count, 1)
                 for word in ('girl', 'face', 'hair') if word in found and found[word].any()}
        self.hers = {i for i, p in enumerate(pieces) if (share['girl'][i] > .5 if 'girl' in share else p.slot in figure)}
        self.hers = {i for i in self.hers if not moments.rests(pieces[i].slot)} or self.hers
        self.hairy = {i for i, p in enumerate(pieces) if HAIR.search(p.slot) or 'hair' in share and share['hair'][i] > .5}
        self.features = {i for i in range(len(pieces)) if 'face' in share and share['face'][i] > .5}     # eyes, brows, a mouth
        self.face = None
        if 'face' in share:
            i = int(np.argmax(share['face'] * count))
            if share['face'][i] * count[i] > .3 * found['face'].sum():
                self.face = i
        else:
            named = [i for i in shown
                     if re.search('face', pieces[i].slot, re.I) and not re.search('shadow|fx', pieces[i].slot, re.I)]
            self.face = max(named, key=lambda i: float(pieces[i].seen.sum()), default=None)


def holds(scene: Scene, moments: Moments, place, pieces: list[Piece], own: np.ndarray, part: np.ndarray, whole: np.ndarray,
          shadow: np.ndarray, order: Order, people: People, limb, old: dict[str, np.ndarray], rests: bool = True) -> list[Hold]:
    """What carries the part, and where.

    Args:
        part: The part as drawn; `whole` also has what goes on under other pieces.
        limb: The old part (`limb.Limb`).
        old: Where each of its slots painted, what other pieces cover too.
        rests: Whether it may lie on a thing of the room. A shadow that meets it does not tell a desk under it from a wall
            close behind; an eye on the drawing does.
    """
    carrier = Carrier(scene, moments, place)
    still, face = moments.still, people.face
    found_holds: list[tuple] = []       # why, the slot, where on the part, where on the slot
    trunk, root = None, np.zeros(part.shape, bool)
    if limb.worn:
        found_holds += _in_place_of(whole, old)
    else:
        hung = _hangs_on(moments, carrier, place, pieces, own, part, whole, people, limb, old)
        if hung:
            trunk, root, zone = hung
            found_holds.append(('hangs on', pieces[trunk].slot, root, zone))

    def touch(i, where, why):
        if where.sum() > 60:
            covers = pieces[i].body()
            zone = grow(where, 6) & covers
            found_holds.append((why, pieces[i].slot, where, zone if zone.sum() > 60 else covers))

    if face is not None:
        against = whole & grow(own == face, TOUCH)
        if against.sum() > 150:
            touch(face, against, 'against')
    for i, run in order.under.items():
        if i != face and i not in people.hairy and pieces[i].slot in still['slots']:
            touch(i, grow(run, 12) & whole & ~(grow(root, 2 * ROOT) if i == trunk else False), 'goes under')
    # where its own shadow on a piece of the room meets its outline, the part lies on that piece: it stays there with its shadow
    foot = (shadow > .06) & grow(part, 4)
    for i in np.unique(own[foot]) if rests else ():
        run = foot & (own == i)
        if i >= 0 and i not in people.hers and run.sum() >= 150 and pieces[i].slot in still['slots']:
            touch(int(i), part & (own == i) & grow(run, 60), 'rests on')
    if not found_holds:
        return []
    weights = moments.bound(slot for _, slot, _, _ in found_holds)
    return [Hold(why, slot, where, zone, carrier.motion(slot, zone), carrier.bones(slot, zone, weights[slot]))
            for why, slot, where, zone in found_holds]


def _in_place_of(whole: np.ndarray, old: dict[str, np.ndarray]) -> list[tuple]:
    """A thing she wears is carried as the old one was, piece by piece: she did not move."""
    out, free = [], whole.copy()
    for slot, body in sorted(old.items(), key=lambda item: -int((item[1] & whole).sum())):
        where = body & free
        if where.sum() >= SHOWS:
            out.append(('in place of', slot, where, where))
            free &= ~where
    if not out and whole.any():     # it lies beside the old one
        slot, body = max(old.items(), key=lambda item: int(item[1].sum()))
        away = far(body)
        out.append(('in place of', slot, whole & (away <= away[whole].min() + ROOT), body))
    return out


def _hangs_on(moments: Moments, carrier: Carrier, place, pieces: list[Piece], own: np.ndarray, part: np.ndarray, whole: np.ndarray,
              people: People, limb, old: dict[str, np.ndarray]) -> tuple[int, np.ndarray, np.ndarray] | None:
    """The piece of her body a limb hangs on, where on the limb, and where on that piece."""
    still, face = moments.still, people.face
    rows, cols = np.mgrid[0:part.shape[0], 0:part.shape[1]]

    def path(motion, at):
        return np.stack([moved(motion[name], at)[0] for name in moments.frames]) - at[0]

    # where the old limb's meshes ended at the joint
    spot = moments.world(np.array([limb.joint], np.float64), (0, 0, 0, 0))[0]
    ends = sorted((float(np.hypot(*(q - spot))), slot, j) for slot in limb.slots if slot in still['slots']
                  for j, q in enumerate(moments.vertices(still, slot)))[:12]
    end = np.mean([moments.vertices(still, slot)[j] for _, slot, j in ends], axis=0)[None]

    # her body: neither hair nor what goes with her head
    head = path(carrier.motion(pieces[face].slot, own == face), end) if face is not None else None
    trunks = {}
    for i, piece in enumerate(pieces):
        shows = piece.whole(piece.seen > .5)        # (under the new limb as well: it is made on the scene without the old one)
        if shows.sum() < SHOWS or piece.slot not in still['slots'] or i in people.hairy or i not in people.hers:
            continue
        way = path(carrier.motion(piece.slot, shows), end)
        with_head = i in people.features or head is not None and np.abs(way - head).max() <= .15 * np.abs(head).max()
        moves = np.abs(way).max() * moments.scale > RESTS
        # (what the rig says the old limb hung on before anything else that only lies there)
        # (an arm hangs on no other limb, near as that may lie, but where there is nothing else)
        trunks[i] = shows, (1 + (piece.slot not in limb.others) + (piece.slot in limb.joins)) * int(moves and not with_head)

    # the new limb hangs where the old one met the body; the joint says only which of these places is meant: a rig may turn
    # an arm that lies under a head round its elbow
    (x, y), = moments.pixels(end, place)
    met = np.zeros(part.shape, bool)
    for i, (_, body) in trunks.items():
        if body and body == max(b for _, b in trunks.values()):
            met |= pieces[i].body()
    met &= grow(np.logical_or.reduce(list(old.values()) or [np.zeros(part.shape, bool)]), TOUCH)
    if met.any():
        y, x = np.unravel_index(int(np.argmin(np.where(met, np.hypot(cols - x, rows - y), 1e9))), met.shape)
    away = np.hypot(cols - x, rows - y)
    nearest = int(np.argmin(np.where(whole, away, 1e9)))
    root = whole & (np.hypot(cols - nearest % part.shape[1], rows - nearest // part.shape[1]) < ROOT)
    there = [(body, int((shows & (away < BESIDE)).sum()), i) for i, (shows, body) in trunks.items()]
    there = [row for row in there if row[1] >= SHOWS]
    if not there:
        return None
    trunk = max(there)[2]
    return trunk, root, trunks[trunk][0] & (away < BESIDE)


def even(region: np.ndarray, fixed: np.ndarray, values: np.ndarray, rounds: int = 3000, close: float = 1e-5) -> np.ndarray:
    """Spread `values` (one picture per hold), given on `fixed`, evenly over the rest of `region`; nothing crosses its edge."""
    free = region & ~fixed
    links = []
    for dy, dx in ((0, 1), (1, 0)):
        link = region & np.roll(region, (-dy, -dx), (0, 1))
        link[(-1, slice(None)) if dy else (slice(None), -1)] = False
        links.append((link.astype(np.float64), dy, dx))

    def ties(v):
        out = np.zeros_like(v)
        for link, dy, dx in links:
            out += link * np.roll(v, (-dy, -dx), (-2, -1)) + np.roll(link * v, (dy, dx), (-2, -1))
        return out

    diagonal = np.maximum(ties(np.ones(region.shape)), 1)
    count = ties(np.ones(region.shape))

    def apply(v):
        return np.where(free, count * v - ties(v), 0)

    known = np.where(fixed, values, 0.)
    u = np.where(free, 1 / len(values), 0.) * np.ones_like(known)
    r = np.where(free, ties(known), 0) - apply(u)
    z = r / diagonal
    p = z.copy()
    rz = (r * z).sum((-2, -1))
    start = np.maximum(rz, 1e-12)
    for _ in range(rounds):
        q = apply(p)
        a = rz / np.maximum((p * q).sum((-2, -1)), 1e-30)
        u += a[:, None, None] * p
        r -= a[:, None, None] * q
        z = r / diagonal
        new = (r * z).sum((-2, -1))
        if (new < close ** 2 * start).all():
            break
        p = z + (new / np.maximum(rz, 1e-30))[:, None, None] * p
        rz = new
    return known + np.where(free, u, 0)


class Shares:
    """How much each hold carries every place of the part."""

    def __init__(self, carried: list[Hold], whole: np.ndarray, stiff: list[np.ndarray] = ()):
        """`stiff`: masks of what keeps its shape (a hand with what it holds): it moves as its middle does."""
        height, width = whole.shape
        self.cells = (-(-width // CELL), -(-height // CELL))
        small = lambda m: self._cells(m) > 0
        region = grow(small(whole), 2)
        fixed = np.zeros(region.shape, bool)        # where a hold carries it alone
        values = np.zeros((len(carried),) + region.shape)
        for k, hold in enumerate(carried):
            here = small(hold.place) & region & ~fixed
            values[k][here] = 1
            fixed |= here
        labels, _ = blobs(region)       # what shows apart from every hold goes with the nearest place that has one
        region = among(labels, list(set(np.unique(labels[fixed])) - {0}))
        spread = even(region, fixed, values)
        for mask in stiff:
            here = small(grow(mask, 3)) & region
            if here.any():
                spread[:, here] = spread[:, here].mean(1, keepdims=True)
        # outside the part the nearest place on it decides
        _, labels = cv2.distanceTransformWithLabels((~region).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        at = np.zeros(int(labels.max()) + 1, int)
        at[labels[region]] = np.flatnonzero(region)
        self.spread = spread.reshape(len(carried), -1)[:, at[labels.ravel()]].reshape(spread.shape).astype(np.float32)

    def _cells(self, mask: np.ndarray) -> np.ndarray:
        pad = (self.cells[1] * CELL - mask.shape[0], self.cells[0] * CELL - mask.shape[1])
        full = np.pad(mask, ((0, pad[0]), (0, pad[1])))
        return cv2.resize(full.astype(np.float32), self.cells, interpolation=cv2.INTER_AREA)

    def at(self, points: np.ndarray) -> np.ndarray:
        """The shares at points (x, y in pixels of the place): one row a point, one column a hold; rows sum to 1."""
        x, y = (np.float32(points[:, i] / CELL - .5)[None] for i in (0, 1))
        out = np.stack([cv2.remap(s, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0] for s in self.spread], 1)
        return out / np.maximum(out.sum(1, keepdims=True), 1e-6)


def on_bones(shares: np.ndarray, carried: list[Hold], count: int) -> np.ndarray:
    """The holds' shares of every point as weights on the rig's bones (`count` of them)."""
    out = np.zeros((len(shares), count))
    for k, hold in enumerate(carried):
        for bone, weight in hold.bones.items():
            out[:, bone] += shares[:, k] * weight
    return _most(out)


def _most(weights: np.ndarray) -> np.ndarray:
    """Each point's weights without the least of more than `MOST_BONES`."""
    np.put_along_axis(weights, np.argsort(-weights, axis=1)[:, MOST_BONES:], 0, axis=1)
    return weights / weights.sum(1, keepdims=True)


def _matrix(bone) -> tuple[np.ndarray, np.ndarray]:
    return np.array([[bone[0], bone[1]], [bone[2], bone[3]]], np.float64), np.array([bone[4], bone[5]], np.float64)


def posed(weights: np.ndarray, points: np.ndarray, still: dict, frame: dict) -> np.ndarray:
    """Where points bound to bones go in a frame, as the player moves them."""
    out = np.zeros_like(points)
    for bone in np.flatnonzero(weights.any(0)):
        (m0, o0), (m1, o1) = _matrix(still['bones'][bone]), _matrix(frame['bones'][bone])
        out += weights[:, bone, None] * ((points - o0) @ np.linalg.inv(m0).T @ m1.T + o1)
    return out


def local(points: np.ndarray, still: dict, bone: int) -> np.ndarray:
    """Points of the world in a bone's own axes at the still."""
    turn, origin = _matrix(still['bones'][bone])
    return (points - origin) @ np.linalg.inv(turn).T


def off_bones(hold: Hold, moments: Moments, place) -> tuple[float, str]:
    """How far, in pixels, the bones of a hold take its place from where the official piece itself goes, at most, and when."""
    rows, cols = np.nonzero(hold.place)
    points = moments.world(np.stack([cols[::40], rows[::40]], 1), place)
    weights = on_bones(np.ones((len(points), 1)), [hold], len(moments.names))
    worst = (0., 'still')
    for name, frame in moments.frames.items():
        off = np.abs(posed(weights, points, moments.still, frame) - moved(hold.motion[name], points)).max() * moments.scale
        worst = max(worst, (float(off), name))
    return worst
