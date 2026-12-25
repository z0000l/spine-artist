"""Soft colour laid on a rig's own pages, where a picture of its still says: a tint of skin, the roundness of a cloth.

Nothing is drawn or resampled. Each texel takes a change of its own colour, by weights read from the still through the
posed meshes, so that lines, outline and rig stay as they are, the change moves with its part in every animation, and what
only lights the scene lies over it as before.

The changes come as a JSON file, its pictures beside it:

    {"lays": [{"name": "knee", "weight": "knee.png", "at": [left, top], "add": [-5, 8.5, 1.5],
               "bare": "skin.png", "dark": [55, 80], "shade": [98, 18, 0.45]}]}

- ``weight``: how much of ``add`` (L*, a*, b*) each pixel of the still takes: 8 or 16 bit grey, its corner at ``at``.
- ``bare`` (same place): the surface it is for. The lay then goes on that surface alone, also where the still hides it: a
  hidden texel takes it as far as its colour is that of the surface its part shows.
- ``dark``: no change below the first lightness, all of it from the second one on.
- ``shade``: the lightness of the lit surface, how much darker its shade is, and the share of the change that takes there.

Lays with ``bare`` that meet do not add up: the strongest counts. The others are summed.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from . import edit
from .composite import _sample, compose
from .repose.scene import Scene, as_image

SHOWS = .03             # a part showing this share of a lay takes it
NEAR = 14., 22.         # a hidden texel this far (a* and b*; L*) from the surface its part shows is another one
LEAST = 30              # texels of the surface a part must show to know its colour
STEP = .25              # a smaller change (L*a*b*) is none
ELSEWHERE, ALSO = 3, 30     # texels another slot shows this many px away, and how many of them count

_TO_XYZ = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]], np.float32)
_WHITE = np.array([.95047, 1., 1.08883], np.float32)


def _lab(rgb: np.ndarray) -> np.ndarray:
    v = np.asarray(rgb, np.float32) / 255
    xyz = np.where(v > .04045, ((v + .055) / 1.055) ** 2.4, v / 12.92) @ _TO_XYZ.T / _WHITE
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _rgb(lab: np.ndarray) -> np.ndarray:
    f1 = (np.clip(lab[..., 0], 0, 100) + 16) / 116
    f = np.stack([f1 + lab[..., 1] / 500, f1, f1 - lab[..., 2] / 200], -1)
    linear = np.clip(np.where(f > .206893, f ** 3, (f - 16 / 116) / 7.787) * _WHITE @ np.linalg.inv(_TO_XYZ).T, 0, 1)
    return np.where(linear > .0031308, 1.055 * linear ** (1 / 2.4) - .055, 12.92 * linear) * 255


def unlit(folder: Path, still: Path, out: Path) -> dict:
    """Write the still without the slots that only light or tint the scene."""
    scene = Scene(folder, still)
    out.parent.mkdir(parents=True, exist_ok=True)
    as_image(scene.picture()).save(out)
    return {'picture': str(out), 'size': [scene.size[1], scene.size[0]]}


def _numbers(lay: dict, key: str, count: int) -> list[float] | None:
    value = lay.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != count or not all(type(v) in (int, float) and np.isfinite(v) for v in value):
        raise edit.EditError(f'{key}: {count} numbers expected')
    return value


def _grey(plan: Path, lay: dict, key: str, size: tuple[int, int]) -> np.ndarray | None:
    """A picture of the plan on the whole still, from 0 to 1."""
    if key not in lay:
        return None
    name = lay[key]
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise edit.EditError(f'{key}: a file name expected')
    with Image.open(plan.parent / name) as image:
        values = np.asarray(image, np.float32) / (255 if image.mode == 'L' else 65535)
    left, top = (int(v) for v in _numbers(lay, 'at', 2) or (0, 0))
    if values.ndim != 2 or left < 0 or top < 0 or top + values.shape[0] > size[0] or left + values.shape[1] > size[1]:
        raise edit.EditError(f'{key}: does not lie on the still')
    out = np.zeros(size, np.float32)
    out[top:top + values.shape[0], left:left + values.shape[1]] = values
    return out


def _carried(xy: np.ndarray, field: np.ndarray) -> np.ndarray:
    """The values of a picture of the still at the places of texels, 0 outside it."""
    inside = (xy >= 0).all(1) & (xy[:, 0] < field.shape[1]) & (xy[:, 1] < field.shape[0])
    out = np.zeros(len(xy), np.float32)
    out[inside] = _sample(field[..., None], xy[inside])[:, 0]
    return out


def _twice(scene: Scene, index: int, on: np.ndarray) -> list[str]:
    """The slots that show the texels `on` of an attachment at another place."""
    texels, name = scene.composite.inverse[index], scene.attachments[index]['region']['page']
    lies = np.full(scene.composite.pages[name].size[::-1] + (2,), np.nan, np.float32)
    lies[texels['y'][on], texels['x'][on]] = texels['xy'][on]
    out = []
    for other, (attachment, theirs) in enumerate(zip(scene.attachments, scene.composite.inverse)):
        if other != index and attachment['region']['page'] == name:
            off = np.abs(lies[theirs['y'], theirs['x']] - theirs['xy']).max(1)
            if (off > ELSEWHERE).sum() > ALSO:
                out.append(attachment['slot'])
    return out


def shade(folder: Path, still: Path, plan: Path, out: Path, shown: Path | None = None) -> dict:
    """Write the rig of `folder` with the lays of `plan` on its pages into `out`; skeleton and atlas are copies.

    A part whose texels another slot shows at another place takes none: the lay would show there too. It is reported.
    `shown` gets the still of the new rig, what `posed-still` would write of it.
    """
    folder, plan, out = Path(folder), Path(plan), Path(out)
    lays = json.loads(plan.read_text(encoding='utf-8')).get('lays')
    if not isinstance(lays, list) or not all(isinstance(lay, dict) and 'weight' in lay for lay in lays):
        raise edit.EditError(f'{plan}: a list of lays expected')
    scene = Scene(folder, still)
    c = scene.composite
    pages = {name: np.asarray(page.convert('RGBA')) for name, page in c.pages.items()}
    pma = {p['name']: bool(p.get('pma')) for p in c.geometry['pages']}
    pieces = scene.pieces((), scene.everything)
    change = {name: np.zeros(page.shape[:2] + (3,), np.float32) for name, page in pages.items()}
    colours: dict[int, np.ndarray] = {}
    most: dict[int, np.ndarray] = {}
    total: dict[int, np.ndarray] = {}
    rows = []

    def own(index: int) -> np.ndarray:
        if index not in colours:
            name, at = scene.attachments[index]['region']['page'], c.inverse[index]
            texels = pages[name][at['y'], at['x']].astype(np.float32)
            colours[index] = _lab(np.clip(texels[:, :3] * 255 / np.maximum(texels[:, 3:], 1), 0, 255) if pma[name] else texels[:, :3])
        return colours[index]

    for number, lay in enumerate(lays):
        weight, bare = _grey(plan, lay, 'weight', scene.size), _grey(plan, lay, 'bare', scene.size)
        add, dark, lit = _numbers(lay, 'add', 3), _numbers(lay, 'dark', 2), _numbers(lay, 'shade', 3)
        if add is None:
            raise edit.EditError('add: 3 numbers expected')
        core = weight > .5 * weight.max()
        row = {'name': str(lay.get('name', number)), 'slots': [], 'twice': []}
        rows.append(row)
        if not weight.max():
            continue
        for piece in pieces:
            if (piece.seen[core[piece.at]] > .5).sum() < SHOWS * core.sum():
                continue
            index = piece.index
            at, slot = c.inverse[index], piece.slot
            xy = at['xy'] - np.float32(scene.box[:2])
            share = _carried(xy, weight)
            if bare is not None:
                lab, on_it, seen = own(index), _carried(xy, bare), at['visible']
                surface = seen & (on_it > .9) & (share > .5 * weight.max())
                if surface.sum() < LEAST:
                    continue
                off = np.abs(lab - np.median(lab[surface], 0))
                like = np.clip(2 - np.hypot(off[:, 1], off[:, 2]) / NEAR[0], 0, 1) * np.clip(2 - off[:, 0] / NEAR[1], 0, 1)
                share = share * np.where(seen, on_it, like)
            if dark is not None:
                share = share * np.clip((own(index)[:, 0] - dark[0]) / max(dark[1] - dark[0], 1e-3), 0, 1)
            if lit is not None:
                share = share * (1 - (1 - lit[2]) * np.clip((lit[0] - own(index)[:, 0]) / max(lit[1], 1e-3), 0, 1))
            if not (share > .02).any():
                continue
            if also := _twice(scene, index, share > .1):
                row['twice'] += also
                continue
            row['slots'].append(slot)
            delta = share[:, None] * np.float32(add)
            if bare is None:
                total[index] = total.get(index, 0) + delta
            else:
                old = most.get(index, np.zeros_like(delta))
                most[index] = np.where(np.abs(delta).sum(1, keepdims=True) > np.abs(old).sum(1, keepdims=True), delta, old)
    for index in most.keys() | total.keys():
        at, page = c.inverse[index], change[scene.attachments[index]['region']['page']]
        delta, now = most.get(index, 0) + total.get(index, 0), page[at['y'], at['x']]
        page[at['y'], at['x']] = np.where(np.abs(delta).sum(1, keepdims=True) > np.abs(now).sum(1, keepdims=True), delta, now)
    out.mkdir(parents=True, exist_ok=True)
    painted, images = 0, dict(c.pages)
    for name, page in pages.items():
        target = edit._safe_relpath(out, name, 'page')
        target.parent.mkdir(parents=True, exist_ok=True)
        y, x = np.nonzero((np.abs(change[name]).max(-1) > STEP) & (page[..., 3] > 0))
        painted += len(y)
        if not len(y):      # an untouched page stays the file it was
            source = scene.atlas.parent / name
            if source.resolve() != target.resolve():
                shutil.copy(source, target)
            continue
        new, alpha = page.copy(), page[y, x, 3:].astype(np.float32)
        colour = page[y, x, :3] * 255 / alpha if pma[name] else page[y, x, :3]
        colour = _rgb(_lab(np.clip(colour, 0, 255)) + change[name][y, x])
        new[y, x, :3] = np.uint8(np.rint(np.clip(colour * (alpha / 255 if pma[name] else 1), 0, 255)))
        images[name] = Image.fromarray(new)
        images[name].save(target)
    for source in (scene.skel, scene.atlas):
        if source.resolve() != (out / source.name).resolve():
            shutil.copy(source, out / source.name)
    if shown is not None:
        shown = Path(shown)
        shown.mkdir(parents=True, exist_ok=True)
        picture = compose(c.geometry, images, density=c.density, frame=c.frame, inverse=False)
        edit._posed_flat(picture).crop(tuple(scene.box)).save(shown / 'still.png')
        shutil.copy(Path(still) / 'posed.json', shown / 'posed.json')
    return {'skeleton': scene.skel.name, 'atlas': scene.atlas.name, 'pages': list(pages), 'texels': painted, 'lays': rows}
