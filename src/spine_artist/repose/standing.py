"""Her pose in a small drawing, with every limb as long as she is built.

A model that is shown a large head draws a small body under it, whatever it is told: the arms and the legs of its first drawings are two
thirds as long as her portrait has them. How each limb lies is right in them, and what her hands rest on; only the lengths are not. So the
joints of such a drawing are set farther apart, limb by limb, and the next one is made on plain shapes along them, as on that of her trunk."""
from __future__ import annotations

import cv2
import numpy as np

from . import form
from .masks import deep

LIMBS = {'arm': ((5, 7, 9), (6, 8, 10)), 'leg': ((11, 13, 15), (12, 14, 16))}
PARTS = {'arm': ('upper', 'fore'), 'leg': ('thigh', 'shin')}
QUICK = .35e6           # px of the drawing that only says how she stands
HEADS, BELOW = 5.2, 1.6 # its canvas is so many times as wide and high as her head, its middle so many below her chin
AROUND = 3              # widths of her wrist round a joint for her hand or her foot
WIDER = 1.05            # a canvas that would hold no more than so much of the view is the view
FARTHER = 3.            # and one that would hold more than so many times as much is smaller: what the camera shows would come out coarse
FINER = 1.5             # it is drawn with so many times as many px as the view alone at the most
SURE = .3               # how sure a joint need be at the least
MOST = 1.8              # so many times as long as it is drawn a limb becomes at the most
NEARLY = .93            # and one that has this share of its length or its width stays as it is
PALM = 1.5              # widths of her wrist from there to the middle of her palm
RESTS = .8              # a hand rests on what it lies no farther beside than so many widths of her wrist
SLIM = {'arm': .95, 'leg': .9}      # a shape is so much slimmer than most girls' limbs: a model fills it, and no more than that
WIDE = {'arm': (form.UPPER['arm'], form.LOWER['arm']), 'leg': (form.UPPER['leg'], form.LOWER['leg'])}
TRUNK = (4.6, 4.5, 4.2, 4.3, 4.6)       # and her trunk from her shoulders to her hips, widths of her wrist: nearly straight, as `form.TRUNK`
STATIONS = np.linspace(0, 1, 5)


Box = tuple[int, int, int, int]


def lay(picture: np.ndarray, view: Box, box: Box, fill: float) -> np.ndarray:
    """What the camera shows of a picture, on a canvas that holds more."""
    out = np.full((box[3] - box[1], box[2] - box[0], *picture.shape[2:]), fill, np.float32)
    out[view[1] - box[1]:view[3] - box[1], view[0] - box[0]:view[2] - box[0]] = picture[view[1]:view[3], view[0]:view[2]]
    return out


def _with(view: Box, points: np.ndarray, far: float) -> Box:
    low, high = points.min(0) - far, points.max(0) + far
    return tuple(int(v) for v in (min(view[0], np.floor(low[0])), min(view[1], np.floor(low[1])),
                                  max(view[2], np.ceil(high[0])), max(view[3], np.ceil(high[1]))))


def roomy(view: Box, axis: np.ndarray, tall: dict[str, float]) -> Box:
    """A canvas with room for the whole of her, whatever she does. (A model draws no girl too large for her picture: it steps back
    until she fits in, and her body comes out too small for the head that stays.)

    Args:
        axis: The middle between her shoulders and that between her hips, px of the scene.
    """
    way = axis[1] - axis[0]
    way = way / max(float(np.hypot(*way)), 1e-6)
    return _with(view, (axis[0] + way * (BELOW * tall['head'] - tall['neck']))[None], HEADS * tall['head'] / 2)


def around(view: Box, joints: np.ndarray, axis: np.ndarray, tall: dict[str, float]) -> Box:
    """The canvas that holds what the camera shows and all of her as she will lie there, or as much of her as leaves the view a third of
    it; the view when she does not leave it."""
    limbs = sorted({n for lines in LIMBS.values() for line in lines for n in line if joints[n, 2] >= SURE})
    box = _with(view, np.vstack([axis, joints[limbs, :2]]), AROUND * tall['wrist'])
    size = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    if size(box) <= WIDER * size(view):
        return view
    share = np.linspace(1, 0, 101)
    smaller = np.rint(np.array(view) + share[:, None] * (np.array(box) - view)).astype(int)
    return tuple(int(v) for v in next(b for b in smaller if size(b) <= max(FARTHER * size(view), size(view))))


def drawn_at(kind: str, joints: np.ndarray, mask: np.ndarray, tall: dict[str, float]) -> float:
    """How large a drawing has her arms or her legs against how she is built: by the longest bone of them, or by how wide they are where
    that is more, for a thigh that points at the viewer is short and not small."""
    longest, wide, depth = 0., [], deep(mask)
    for line in LIMBS[kind]:
        for part, table, a, b in zip(PARTS[kind], WIDE[kind], line, line[1:]):
            if min(joints[a, 2], joints[b, 2]) < SURE:
                continue
            begin, way = joints[a, :2], joints[b, :2] - joints[a, :2]
            longest = max(longest, float(np.hypot(*way)) / tall[part])
            for at in (.35, .5, .65):
                expected = float(np.interp(at, STATIONS, table)) * tall['wrist']
                x, y = np.rint(begin + way * at).astype(int)
                r = max(round(expected / 5), 1)
                near = depth[max(y - r, 0):max(y + r, 0) + 1, max(x - r, 0):max(x + r, 0) + 1]
                if near.size and near.max() > 1:
                    wide.append(2 * float(near.max()) / expected)
    return max(longest, float(np.percentile(wide, 25)) if wide else 0.)


def _bent(start: np.ndarray, end: np.ndarray, upper: float, lower: float, side: float) -> tuple[np.ndarray, np.ndarray]:
    """Where the joint between two bones lies and where the second one ends that reaches for a point."""
    way = end - start
    far = max(float(np.hypot(*way)), 1e-6)
    way, reach = way / far, float(np.clip(far, abs(upper - lower) + 1, .999 * (upper + lower)))
    along = (upper ** 2 - lower ** 2 + reach ** 2) / (2 * reach)
    aside = max(upper ** 2 - along ** 2, 0) ** .5 * side
    return start + way * along + np.array([-way[1], way[0]]) * aside, start + way * reach


def _side(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    way, bend = c - a, b - a
    return 1. if way[0] * bend[1] - way[1] * bend[0] >= 0 else -1.


def longer(joints: np.ndarray, masks: dict[str, np.ndarray], tall: dict[str, float], shoulders: np.ndarray, hips: np.ndarray) -> np.ndarray:
    """The joints of a small drawing with each limb as long as she is built, and her hands where they rested.

    Args:
        joints: Her 17 joints in the drawing, px of the scene: x, y and how sure it is.
        masks: Where it has her arms and her legs (``arm``, ``leg``).
        tall: How she is built (`build.tall`).
        shoulders: The middle between her shoulders on the shape that holds the place of her trunk.
        hips: And that between her hips.
    """
    old, new = np.asarray(joints, float), np.array(joints, float)
    size = {kind: np.clip(drawn_at(kind, old, masks[kind], tall), 1 / MOST, None) for kind in LIMBS}
    size = {kind: 1. if share > NEARLY else share for kind, share in size.items()}
    for kind, mid, apart in (('arm', shoulders, tall['shoulders']), ('leg', hips, tall['hips'])):
        a, b = LIMBS[kind][0][0], LIMBS[kind][1][0]
        across = (old[a, :2] - old[b, :2]) / size[kind]
        across *= min(apart / max(float(np.hypot(*across)), 1e-6), 1.)
        new[a, :2], new[b, :2] = mid + across / 2, mid - across / 2
        for line in LIMBS[kind]:
            for part, c, d in zip(PARTS[kind], line, line[1:]):
                way = (old[d, :2] - old[c, :2]) / size[kind]
                new[d, :2] = new[c, :2] + way * min(tall[part] / max(float(np.hypot(*way)), 1e-6), 1.)
    # what a hand rested on it rests on again: her knee, her lap, her belly
    bones = [(old[a], old[b], new[a], new[b], size['leg'], table) for line in LIMBS['leg'] for a, b, table in zip(line, line[1:], WIDE['leg'])]
    middle = lambda at, line: np.append(at[line, :2].mean(0), at[line, 2].min())
    trunk = [middle(old, [5, 6]), middle(old, [11, 12]), np.append(shoulders, 1.), np.append(hips, 1.)]
    grown = float(np.hypot(*(hips - shoulders)) / max(np.hypot(*(trunk[1] - trunk[0])[:2]), 1e-6))
    bones.append((*trunk, 1 / min(max(grown, 1.), MOST), TRUNK))
    for shoulder, elbow, wrist in LIMBS['arm']:
        if old[[shoulder, elbow, wrist], 2].min() < SURE:
            continue
        fore = old[wrist, :2] - old[elbow, :2]
        fore /= max(float(np.hypot(*fore)), 1e-6)
        palm, best = old[wrist, :2] + fore * PALM * tall['wrist'] * size['arm'], None
        for a, b, begins, ends, share, table in bones:
            if min(a[2], b[2]) < SURE:
                continue
            way = b[:2] - a[:2]
            long = max(float(np.hypot(*way)), 1e-6)
            at = float(np.clip((palm - a[:2]) @ way / long ** 2, 0, 1))
            off = palm - a[:2] - way * at
            half = float(np.interp(at, STATIONS, table)) * tall['wrist'] * share / 2
            beside = (float(np.hypot(*off)) - half) / (tall['wrist'] * size['arm'])
            if beside < RESTS and (best is None or beside < best[0]):
                turned = ends[:2] - begins[:2]
                turn = np.array([[way @ turned, way[1] * turned[0] - way[0] * turned[1]],
                                 [way[0] * turned[1] - way[1] * turned[0], way @ turned]]) / (long * max(float(np.hypot(*turned)), 1e-6))
                best = beside, begins[:2] + turned * at + turn @ off / share
        if best is None:
            continue
        upper, lower = (float(np.hypot(*(new[b, :2] - new[a, :2]))) for a, b in ((shoulder, elbow), (elbow, wrist)))
        bend = _side(old[shoulder, :2], old[elbow, :2], old[wrist, :2])
        for _ in range(3):          # (which way her hand points comes of where her elbow lies)
            end = best[1] - fore * PALM * tall['wrist']
            far = float(np.hypot(*(end - new[shoulder, :2])))
            more = float(np.clip(far / max(.98 * (upper + lower), 1e-6), 1, (tall['upper'] + tall['fore']) / max(upper + lower, 1e-6)))
            new[elbow, :2], new[wrist, :2] = _bent(new[shoulder, :2], end, upper * more, lower * more, bend)
            fore = new[wrist, :2] - new[elbow, :2]
            fore /= max(float(np.hypot(*fore)), 1e-6)
    return new


def _band(begin: np.ndarray, end: np.ndarray, half: np.ndarray, shape: np.ndarray) -> None:
    """A shape along a line, so wide at five stations of it, with a round cap where it begins and one where it ends."""
    way = end - begin
    aside = np.array([-way[1], way[0]]) / max(float(np.hypot(*way)), 1e-6)
    along = begin + STATIONS[:, None] * way
    cv2.fillPoly(shape, [np.rint(np.vstack([along + aside * half, (along - aside * half)[::-1]])).astype(np.int32)], 1)
    for at, r in ((begin, half[0, 0]), (end, half[-1, 0])):
        cv2.circle(shape, tuple(int(v) for v in np.rint(at)), round(float(r)), 1, -1)


def trunk(axis: np.ndarray, wrist: float, size: tuple[int, int]) -> np.ndarray:
    """Her trunk as such a shape, for where the canvas holds more than the rig's own one."""
    shape = np.zeros(size, np.uint8)
    _band(axis[0], axis[1], np.array(TRUNK)[:, None] * wrist / 2, shape)
    return shape > 0


def shapes(joints: np.ndarray, wrist: float, size: tuple[int, int]) -> list[np.ndarray]:
    """Each limb as a plain shape along its joints, from her shoulder to her wrist and from her hip to her ankle; her legs first."""
    out = []
    for kind in ('leg', 'arm'):
        for line in LIMBS[kind]:
            shape = np.zeros(size, np.uint8)
            for table, a, b in zip(WIDE[kind], line, line[1:]):
                if min(joints[a, 2], joints[b, 2]) < SURE:
                    break
                _band(joints[a, :2], joints[b, :2], np.array(table)[:, None] * wrist * SLIM[kind] / 2, shape)
            if shape.any():
                out.append(shape > 0)
    return out
