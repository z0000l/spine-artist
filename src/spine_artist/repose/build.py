"""Her build under other clothes. A model that draws a tight top in the place of a wide dress may make her thinner than she is.
How wide she was drawn at the waist is measured against the old clothes, which lay close on it, and a drawing that has her
clearly thinner is refused. So is one that has her smaller, as if she were years younger: a detector of people tells where her
joints are in the still and in the drawing, and how broad her shoulders and how long her trunk are is measured between them."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .binding import Moments
from .masks import blobs, opened
from .scene import Place

HERS = .25              # clothes that hang on her own bones by this share are as wide as she is
HANGS = .01             # her hip is the last bone below her head that this share of the trunk's clothes hangs on by itself
WAIST = .5, 1.15        # where on the way from her head to her hip, and beyond it, the waist is looked for
LOOSE = .8              # and where it is taken to be under clothes that show none
WIDEST = .5             # no waist is wider than this share of that way: clothes that are hang loose
THINNEST = .22          # nor so wide that her wrist is less than this share of it
LEANEST = .3            # and none is thinner than this one: there the clothes end
SLANT, TURN = 30, 5     # degrees: how far from straight across a waistline may run, and the steps it is looked for in
NEAR = .25              # how far above and below her waist, as a share of that way, a new outfit may have its own
THIN = .75              # a waist less than this share as wide as hers is not hers: the old clothes were a little wider than she
BESIDE = 4              # px beside where a trunk ends that say whether something hides more of it
DOWN = .5               # how far beyond where a waist may be, as a share of that way, her sides are told
GOES_ON = 12            # px up and down along her axis that her side goes on for there
LEAST = 40              # px: on a shorter way nothing can be measured
SURE = .38              # a joint that a detector is less sure of than this tells nothing
BROAD = 6.2             # wrists: nobody's shoulders are broader, only the puffed sleeves or the coat over them
CUT = .02               # this near to the edge of a picture, as a share of it, a limb may go on beyond
TELLS = 3               # so many lengths at least say how large she is drawn
CERTAIN = .5            # so sure is a detector of shoulders that it sees
SMALL = .8              # a drawing that has less than this share of a measure of hers has her smaller than she is
#: Her two shoulders and her two hips among the 17 joints of a detector, and each arm and leg from where it begins to its end.
SHOULDERS, HIPS = (5, 6), (11, 12)
ENDS = *SHOULDERS, *HIPS
ARMS, LEGS = ((5, 7, 9), (6, 8, 10)), ((11, 13, 15), (12, 14, 16))


@dataclass
class Axis:
    """The line of her trunk in the still: from where her head sits on it to her hip."""

    head: np.ndarray
    way: np.ndarray         # one px along it
    length: float

    def of(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """How far along it each pixel lies, and how far to its side."""
        rows, cols = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
        x, y = cols - self.head[0], rows - self.head[1]
        return x * self.way[0] + y * self.way[1], y * self.way[0] - x * self.way[1]

    def sides(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The two sides of a mask at each px along the axis, evened; nan where there is none of it."""
        count = int(self.length * (WAIST[1] + DOWN)) + 1
        low, high = np.full(count, np.inf, np.float32), np.full(count, -np.inf, np.float32)
        along, aside = self.of(mask.shape)
        at, aside = np.rint(along[mask]).astype(int), aside[mask]
        inside = (at >= 0) & (at < count)
        np.minimum.at(low, at[inside], aside[inside])
        np.maximum.at(high, at[inside], aside[inside])
        out = []
        for side in (low, high):
            known = np.isfinite(side)
            level, share = (cv2.GaussianBlur(np.float32(row)[None], (0, 0), 3, borderType=cv2.BORDER_CONSTANT)[0]
                            for row in (np.where(known, side, 0), known))
            out.append(np.where(known, level / np.maximum(share, 1e-6), np.nan))
        return out[0], out[1]


def axis(moments: Moments, figure: dict, slots, everything: Place) -> Axis | None:
    """The axis of her trunk, whose clothes are the pieces in `slots`; none when the rig has no hip for them."""
    bones = moments.rig['bones']
    number = {b['name']: i for i, b in enumerate(bones)}
    hangs = np.zeros(len(bones))
    for rows in moments.bound(sorted(slots)).values():
        for row in rows:
            np.add.at(hangs, np.int32(row[::2]), row[1::2])
    bone, path = figure['head'], []
    while bone is not None:
        path.append(bone)
        parent = bones[bone].get('parent')
        bone = number.get(parent, parent)
    below = [b for b in path[1:] if hangs[b] > HANGS * hangs.sum()]
    if not below:
        return None
    head, hip = moments.pixels(np.array([moments.still['bones'][b][4:6] for b in (path[0], below[-1])], float), everything)
    length = float(np.hypot(*(hip - head)))
    return Axis(head, (hip - head) / length, length) if length > LEAST else None


def largest(mask: np.ndarray) -> np.ndarray:
    """The largest piece of a mask, without what only a thread ties to it."""
    labels, stats = blobs(opened(mask, 3))
    return labels == 1 + int(np.argmax(stats[1:, 4])) if len(stats) > 1 else mask & False


@dataclass
class Waist:
    """How wide she is where the old clothes lie closest on her trunk."""

    axis: Axis
    at: int                 # px along the axis
    wide: float             # px

    def share(self, trunk: np.ndarray, above: np.ndarray) -> float | None:
        """How wide a drawn trunk is at the waist, against hers. None where the drawing does not show it from side to side.

        Args:
            trunk: Where the drawing shows it.
            above: What lies over it.
        """
        found = narrowest(self.axis, trunk, above, self.at, round(NEAR * self.axis.length))
        return None if found is None else found[1] / self.wide


def _at(mask: np.ndarray, places: np.ndarray) -> np.ndarray:
    """A mask at some places (x, y); not where they lie outside it."""
    x, y = np.rint(places).astype(int).T
    inside = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
    out = np.zeros(len(places), bool)
    out[inside] = mask[y[inside], x[inside]]
    return out


def narrowest(line: Axis, trunk: np.ndarray, above: np.ndarray, middle: float, reach: int) -> tuple[float, float] | None:
    """The narrowest way across a trunk, at whatever slant: how far along the axis it is and how wide. None where there is none
    that shows from its one end to the other.

    Args:
        above: What lies over it, and hides how far it goes on.
        middle: Where on the axis it is looked for, up to `reach` px above and below.
    """
    whole = largest(trunk)
    rows, cols = np.nonzero(whole)
    best = None
    for slant in np.deg2rad(np.arange(-SLANT, SLANT + 1, TURN)):
        way = np.array([line.way[0] * np.cos(slant) - line.way[1] * np.sin(slant),
                        line.way[0] * np.sin(slant) + line.way[1] * np.cos(slant)])
        side, start = np.array([-way[1], way[0]]), line.head + line.way * middle
        x, y = cols - start[0], rows - start[1]
        at, aside = np.rint(x * way[0] + y * way[1]).astype(int) + reach, (x * side[0] + y * side[1]).astype(np.float32)
        inside = (at >= 0) & (at <= 2 * reach)
        low, high = np.full(2 * reach + 1, np.inf, np.float32), np.full(2 * reach + 1, -np.inf, np.float32)
        np.minimum.at(low, at[inside], aside[inside])
        np.maximum.at(high, at[inside], aside[inside])
        # (it has to cross her axis, or it is a flap beside that)
        known = np.flatnonzero((low < 0) & (high > 0) & (high - low > LEANEST * line.length))
        for end, out in ((low, -BESIDE), (high, BESIDE)):
            places = start + way * (known - reach)[:, None] + side * end[known][:, None]
            fine = _at(~above, places + side * out)
            for on in (-GOES_ON, GOES_ON):      # (where the trunk ends, or a leg begins, there is no side of hers)
                fine &= _at(whole, places - side * 2 * out + line.way * on)
            known = known[fine]
        if len(known):
            n = known[np.argmin(high[known] - low[known])]
            if best is None or high[n] - low[n] + 1 < best[1]:
                best = float(middle + (n - reach) * np.cos(slant)), float(high[n] - low[n] + 1)
    return best


def waist(line: Axis | None, body: np.ndarray, wrist: float = 0) -> Waist | None:
    """Her waist under the old clothes; none where the still shows none.

    Args:
        body: Where those of them lie that hang on her own bones (``HERS``).
        wrist: How wide that is; 0 when nothing tells.
    """
    if line is None or not body.any():
        return None
    low, high = line.sides(largest(body))
    first, last = (int(share * line.length) for share in WAIST)
    wide = (high - low)[first:last]
    wide[~(wide > LEANEST * line.length)] = np.nan
    if np.isnan(wide).mean() > .5:
        return None
    # the narrowest place with more of her above and below it; clothes that only widen on their way down have none
    known = np.where(np.isnan(wide), 0, wide)
    rim = np.minimum(np.maximum.accumulate(known), np.maximum.accumulate(known[::-1])[::-1])
    valley = np.where((known > 0) & (rim > 1.02 * known), known, np.inf)
    at = int(np.argmin(valley))
    if not np.isfinite(valley[at]):
        at = min(max(int(LOOSE * line.length) - first, 0), len(wide) - 1)
        if np.isnan(wide[at]):
            return None
    # (a waistband seldom runs straight across her axis)
    slanted = narrowest(line, body, body & False, at + first, round(NEAR * line.length / 2))
    least = min([float(wide[at])] + ([slanted[1]] if slanted else []))
    return Waist(line, at + first, min([least, WIDEST * line.length] + ([wrist / THINNEST] if wrist else [])))


def measures(joints: list | np.ndarray, wrist: float) -> dict[str, float]:
    """How broad her shoulders are and how long her trunk, an arm and a leg of hers, by her joints in a picture (`SHOULDERS`): each
    x, y and how sure it is. What hangs on an unsure one is left out; of two limbs the one that looks longer counts, for the other
    may point at the viewer."""
    at, out = np.asarray(joints, float).reshape(-1, 3), {}

    def sure(*which: int) -> bool:
        return bool((at[list(which), 2] >= SURE).all())

    def far(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.hypot(*(a - b)))

    where = at[:, :2]
    if sure(*SHOULDERS):
        out['shoulders'] = min(far(*where[list(SHOULDERS)]), BROAD * wrist or np.inf)
        if sure(*HIPS):
            out['trunk'] = far(where[list(SHOULDERS)].mean(0), where[list(HIPS)].mean(0))
    for name, limbs in (('arm', ARMS), ('leg', LEGS)):
        if long := [far(*where[[a, b]]) + far(*where[[b, c]]) for a, b, c in limbs if sure(a, b, c)]:
            out[name] = max(long)
    return out


#: What is measured of her below her head: her trunk and each half of a limb, the longer of the two sides, for the other may point at
#: the viewer.
HALVES = {'upper': ((5, 7), (6, 8)), 'fore': ((7, 9), (8, 10)), 'thigh': ((11, 13), (12, 14)), 'shin': ((13, 15), (14, 16))}


def lengths(joints: list | np.ndarray, size: tuple[int, int] | None = None) -> dict[str, float]:
    """How long her trunk and each half of her limbs are by her joints in a picture; what hangs on an unsure one is left out, and so is
    what the edge of a picture of that `size` (width, height) cuts off."""
    at, out = np.asarray(joints, float).reshape(-1, 3), {}
    where, told = at[:, :2], at[:, 2] >= SURE
    if size:
        told &= ((where > CUT * np.array(size)) & (where < (1 - CUT) * np.array(size))).all(1)
    if told[list(ENDS)].all():
        out['trunk'] = float(np.hypot(*(where[list(SHOULDERS)].mean(0) - where[list(HIPS)].mean(0))))
    for name, pairs in HALVES.items():
        if long := [float(np.hypot(*(where[a] - where[b]))) for a, b in pairs if told[a] and told[b]]:
            out[name] = max(long)
    return out


def share(joints: list | np.ndarray, tall: dict[str, float], size: tuple[int, int] | None = None) -> float | None:
    """How large a picture has her against `tall`, the mean over all that it tells; what is longer there counts as right, for it makes
    up for nothing. None when it tells too little."""
    told = [min(long / tall[name], 1.) for name, long in lengths(joints, size).items() if tall.get(name)]
    return round(float(np.mean(told)), 2) if len(told) >= TELLS else None


def built(joints: list | np.ndarray, face: np.ndarray, hair: np.ndarray) -> dict[str, float]:
    """How she is built, by a picture that shows all of her, such as her portrait: her lengths by her joints there (`measures`), her neck
    and each half of a limb, how high her head is and how large her face (the root of its area), px of that picture. What hangs on a
    joint that is not sure is left out."""
    if not face.any():
        return {}
    face = largest(face)
    at = np.asarray(joints, float).reshape(-1, 3)
    where, out = at[:, :2], {'face': float(face.sum()) ** .5}
    far = lambda a, b: float(np.hypot(*(a - b)))
    sure = lambda *which: bool((at[list(which), 2] >= SURE).all())
    middle = np.argwhere(face)[:, ::-1].mean(0)
    if sure(*SHOULDERS):
        mid = where[list(SHOULDERS)].mean(0)
        up = (middle - mid) / max(far(middle, mid), 1e-6)
        along = lambda mask: (np.argwhere(mask)[:, ::-1] - middle) @ up
        beside = np.abs((np.argwhere(hair)[:, ::-1] - middle) @ np.array([-up[1], up[0]])) < .4 * out['face']
        chin = float(np.quantile(along(face), .005))
        crown = along(hair)[beside]
        out |= {'neck': far(middle, mid) + chin, 'shoulders': far(*where[list(SHOULDERS)])}
        out['head'] = float(np.quantile(crown, .98) if len(crown) else np.quantile(along(face), .995)) - chin
        if sure(*HIPS):
            out |= {'trunk': far(mid, where[list(HIPS)].mean(0)), 'hips': far(*where[list(HIPS)])}
    return {name: round(value, 1) for name, value in (out | lengths(joints)).items()}


#: What stands in, in sizes of her face, for what a portrait does not tell (the middle of 180 portraits, each by its eyes and its chin).
COMMON = {'head': 2.4, 'neck': .72, 'shoulders': 2.1, 'trunk': 3.7, 'hips': 1.25, 'upper': 2.1, 'fore': 1.7, 'thigh': 3.15, 'shin': 3.3}
FAR_OFF = .6, 1.6       # shares of the common length beyond which a joint in her portrait lies where it is not
POINTS = .85            # and what half a limb has at least of the common share of her trunk
APART = 5.2             # wrists between two shoulders at the most: what she wears hides where they are


def believed(joints, head: dict | None):
    """Her joints in the still, or none of them when a detector that is not sure of her shoulders has them higher than her mouth, on her cap:
    in a close-up of a face it sees no body at all, and guesses."""
    if not joints or not head:
        return joints
    at = np.array([joints[i] for i in (5, 6)], float)
    higher = (at[:, :2].mean(0) - head['mouth']) @ head['up'] > 0
    return None if higher and at[:, 2].min() < CERTAIN else joints


def tall(built: dict[str, float], face: float, wrist: float, joints: list | None = None) -> dict[str, float]:
    """Her lengths in a scene, px, by how large her head is in it: those of `built`, and the common ones for what that does not tell.

    How much of her face shows says little of how large her head is: a lock or a bent head hides half of it. ``look`` in `built` is what
    her whole head says her face should measure there, in the unit of ``face``: her eyes' distance, her crown and her chin, against her
    portrait's. Without it her `joints` in the still may say that she is larger than her face there; that she is smaller they never say, as
    whatever points at the camera or away from it is short in it. ``wrist`` is how wide hers is by the same head."""
    size = built.get('face') or 1.
    face, wrist = face * (large := built.get('look', size) / size), wrist * large
    told = {name: built[name] / size for name in COMMON if built.get(name, 0.) > 0}
    least, most = FAR_OFF
    out = {name: (told[name] if name in told and (name in HALVES or told[name] > least * common) and told[name] < most * common else common) * face
           for name, common in COMMON.items()}
    # (half a limb that is much shorter than her trunk says points at the viewer there, or lies behind her)
    out |= {name: max(out[name], POINTS * COMMON[name] / COMMON['trunk'] * out['trunk']) for name in HALVES}
    if wrist:
        out['shoulders'], out['hips'] = min(out['shoulders'], APART * wrist), min(out['hips'], .75 * APART * wrist)
    told = [long / out[name] for name, long in lengths(joints).items()] if joints is not None and 'look' not in built else []
    seen = max(float(np.median(told)), 1.) if len(told) >= TELLS else 1.
    return {name: round(value * (seen if name != 'head' else 1.), 1) for name, value in out.items()} | {'wrist': round(wrist, 1)}


def shares(joints: list | np.ndarray, hers: list | np.ndarray, wrist: float) -> dict[str, float]:
    """Her measures in a drawing as shares of those in the still, for all that both tell."""
    new, old = measures(joints, wrist), measures(hers, wrist)
    return {name: round(new[name] / old[name], 2) for name in new if old.get(name)}
