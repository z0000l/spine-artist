"""Editing an existing portrait as one picture: render the official poses, then turn an edited picture back into a
project that `build` takes.

`official` renders the reference's base pose and every numbered expression (and `99`, the eye-close pose) on one
canvas, halo and non-Normal slots left out, at the pages' own texel density, so the poses line up pixel for pixel.
`still.png` is the base pose on a flat key colour that the portrait shows none of (`cutout.key_colour`): the picture
an image model edits.

`adopt` takes the edited still (same size, RGB on the same ground) and writes `full.png`, `expressions/NN.png` and
`eyeclose.png`: every expression is the edited picture with the official expression's face changes laid in, and
the alpha is the official one where the edit kept the official pixels and, where it changed them, the key's
(`cutout`).

`official` also works out what an edit may leave to the official portrait: the face group (the expression slots and the
slots that overlap them, such as glasses) and a pulsing glow (see `official.py`), with the official render without
each (`without-*.png`) and the masks. `adopt` carries a group when the edit left its pixels as they were: the body
there becomes the official render without the group, no face patches or eye-close are written for the face group, and
`official.json` tells `build` what to carry and the exact frame of the official render. What the edit laid over a
kept face (a raised hand), named by a mask, goes into `front.png`, which `build` draws above the face group. An
expression drawn anew goes into `drawn/NN.png`, which `build` shows over the face group in that expression alone. Hair
before the face that only changed its colour is recoloured in the face group itself (`official.Tint`).

A rigged skeleton (for example a whole room scene) is edited the same way but is not rebuilt: `posed_still` poses its skeleton once at the pages' own
texel density and writes the figure as one picture (`still.png`); `paint_back` carries the edited picture's colours
back into the atlas pages through the posed meshes, so the skeleton, atlas, meshes, bones, animations and each
page's alpha stay the official ones.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image, ImageFilter

from . import blink, cutout, second
from .official import BLINKING, CarryError, Tint, read_tint

GREY = (128, 128, 128)     # the ground of a posed still (a rigged scene)
HALO = re.compile(r'halo', re.I)
# a pixel counts as changed by an expression above this difference (0..255); by the edit: `cutout.EDIT_DIFF`
FACE_DIFF = 4
# a group stays the official's when the edit changed at most this share of the pixels it covers
CARRY_FACE_SHARE = 0.01
CARRY_GLOW_SHARE = 0.05
# a whole redraw changes every pixel of a face it meant to keep (softer lines, a tone off): the face is still the
# official one when the picture under the face group still shows the official face in its place, blurred luminance
# correlating at least this much (a kept face redrawn in place reads 0.93 and up, one a few percent off its place 0.77,
# another place 0.4)
CARRY_FACE_ALIKE = 0.88
CARRY_FACE_BLUR = 2.0
# around a handed face the official picture fades into the edit over this many pixels, where the two show the same
# thing (hair, skin, a spectacle rim; compared blurred by CARRY_FACE_SOFT): the face group's edge does not cut
# a redrawn strand
CARRY_FACE_RING = 20
CARRY_FACE_SOFT = 3.0
CARRY_FACE_SAME = 40
# the expressions drawn anew over a handed face, on the still's canvas: `NN.png` each
DRAWN = 'drawn'
# the same with its eyes closed, for the blink
CLOSED = 'closed'
# what an edit laid over a handed face, on the still's canvas: `build` draws it above the face group
FRONT = 'front.png'
# how much of the official glow shows over the edit
GLOW = 'glow-show.png'
# which of the official face's pixels are hair that only changed its colour
TINT = 'tint-{}.png'


class EditError(Exception):
    """A step of `official` or `adopt` that cannot go on, with the reason for the driver."""


def _keep(attachment: dict) -> bool:
    names = ' '.join(str(attachment.get(k, '')) for k in ('slot', 'bone', 'name'))
    blend = str(attachment.get('blend', attachment.get('blendMode', 'normal'))).lower()
    return not HALO.search(names) and blend in ('normal', '0', '')


def _flat(rgba: np.ndarray, grey=GREY) -> np.ndarray:
    a = rgba[..., 3:4] / 255
    return rgba[..., :3] * a + np.asarray(grey, np.float32) * (1 - a)


def _open_image(path: Path, mode: str, label: str | None = None) -> Image.Image:
    try:
        with Image.open(path) as im:
            return im.convert(mode)
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as e:
        raise EditError(f'cannot read {label or path}: {e}') from e


def _safe_relpath(folder: Path, name: str, label: str = 'page', *, allow_subdirs: bool = True) -> Path:
    if not isinstance(name, str) or not name or '\x00' in name or '\\' in name or name.endswith('/'):
        raise EditError(f'invalid {label} name: {name!r}')
    if not allow_subdirs and '/' in name:
        raise EditError(f'invalid {label} name: {name!r}')
    rel = Path(name)
    win = PureWindowsPath(name)
    if rel.is_absolute() or win.is_absolute() or win.drive or '..' in rel.parts or '..' in win.parts:
        raise EditError(f'{label} {name!r} leaves {folder}')
    root = folder.resolve()
    target = (root / rel).resolve()
    if target == root or not target.is_relative_to(root):
        raise EditError(f'{label} {name!r} leaves {folder}')
    return folder / rel


class _Pngs:
    """Writes PNGs on a few threads (the encoder releases the GIL) with light compression: they are a cache, and
    encoding them is what one waits for. Leaving the block waits for them all."""

    def __enter__(self):
        self._pool = ThreadPoolExecutor(min(4, os.cpu_count() or 1))
        self._written = []
        return self

    def save(self, image: Image.Image, path: Path) -> None:
        self._written.append(self._pool.submit(image.save, path, compress_level=1))

    def __exit__(self, kind, error, traceback):
        self._pool.shutdown()
        if kind is None:
            for written in self._written:
                written.result()


def official(reference: Path, core: str, out: Path) -> dict:
    """Render the official base pose, the expressions and the still into `out`; returns renders.json's content."""
    from .composite import ComposeCache, compose, compose_over
    from .reference import load_reference

    reference, out = Path(reference), Path(out)
    if not reference.is_dir():
        raise EditError(f'{reference} is not a folder')
    if out.exists() and not out.is_dir():
        raise EditError(f'{out} is not a folder')
    try:
        ref = load_reference(reference, core)
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as e:
        raise EditError(str(e)) from e
    base = ref.poses['base']
    kept = [a for a in base['attachments'] if _keep(a)]
    if not kept:
        raise EditError(f'{core}: the base pose shows nothing to render')
    v = np.concatenate([np.asarray(a['vertices']).reshape(-1, 2) for a in kept])
    pad = 0.03 * (v[:, 1].max() - v[:, 1].min())
    frame = (v[:, 0].min() - pad, v[:, 1].min() - pad, v[:, 0].max() + pad, v[:, 1].max() + pad)
    # pixels per world unit of every render here (compose draws at density 1 times the atlas's own texel density)
    info = {'core': core, 'frame': [float(x) for x in frame],
            'density': float(base.get('textureDensity', 1.)), 'poses': {}}
    # the expressions of a second set are drawn like the others, but are none of the portrait's numbered ones
    pose_names = [n for n in ref.poses if n == 'base' or n.isdigit() or second.EXPRESSION.match(n)]
    pose_kept = {}
    for name in pose_names:
        atts = [a for a in ref.poses[name]['attachments'] if _keep(a)]
        if not atts:
            raise EditError(f'{core}: pose {name} shows nothing to render')
        pose_kept[name] = atts
    base_density = float(base.get('textureDensity', 1.))
    cache = ComposeCache(tuple(frame), base_density, textures=ref.textures)
    rendered = {}
    for name in ['base', *(n for n in pose_names if n != 'base')]:
        g = dict(ref.poses[name])
        g['attachments'] = pose_kept[name]
        g['textureDensity'] = base_density           # a pose may show parts of another density: all pictures have one size
        try:
            if name == 'base':
                image = compose(g, ref.pages, density=1.0, frame=frame, inverse=False,
                                textures=ref.textures, cache=cache).image
                under = pose_kept[name], np.asarray(image)
            else:
                image = Image.fromarray(compose_over(g, ref.pages, cache, *under)[0])
        except ValueError as e:
            raise EditError(str(e)) from e
        rendered[name] = image
    for name in pose_names:
        if not second.EXPRESSION.match(name):
            info['poses'][name] = list(rendered[name].size)
    out.mkdir(parents=True, exist_ok=True)
    with _Pngs() as pngs:
        for name in pose_names:
            pngs.save(rendered[name], out / f'{name}.png')
        carry = _carry_plan(ref, reference, core, frame, out, under, cache=cache, save=pngs.save)
        if carry:
            info['carry'] = carry
        group = {key: set((carry.get(key) or {}).get('slots') or ()) for key in ('face', 'glow')}
        if others := second.render(ref, frame, out, group['face'], group['glow'], _keep, under, cache=cache, save=pngs.save):
            info['second'] = others
        layers = _slot_layers(ref, frame, out, cache=cache, save=pngs.save)
        if layers:
            info['layers'] = layers
        rgba = np.asarray(rendered['base'], np.float32)
        ground = cutout.key_colour(rgba)
        pngs.save(Image.fromarray(np.uint8(np.rint(_flat(rgba, ground)))), out / 'still.png')
    info['still'] = list(info['poses']['base'])
    # no expression looks other than the base pose: `adopt` takes an edit of it with --one-face only
    info['oneFace'] = not any(name not in ('base', '99') and np.any(np.asarray(image) != under[1])
                              for name, image in rendered.items())
    info['ground'] = list(ground)
    (out / 'renders.json').write_text(json.dumps(info, indent=1) + '\n', encoding='utf-8', newline='\n')
    return info


SLOTS_MOST = 12


def _slot_layers(ref, frame, out: Path, *, cache, save) -> list[str]:
    """What each slot of the base pose draws, alone and whole: `slot-<n>.png` in `out` (RGBA on the still's frame, in
    draw order from the lowest up), the file names returned. A slot is hidden where a higher one covers it, and only
    its own picture shows it there: a prop the figure stands before, hair that falls behind. Which slots are the figure
    is not known here; whoever edits the still tells that from the still. Nothing for a portrait of one slot, or of
    more than `SLOTS_MOST`."""
    from .composite import compose

    base = ref.poses['base']
    kept = [a for a in base['attachments'] if _keep(a)]
    slots = list(dict.fromkeys(a['slot'] for a in kept))
    if not 2 <= len(slots) <= SLOTS_MOST:
        return []
    names = []
    for slot in slots:
        g = dict(base)
        g['attachments'] = [a for a in kept if a['slot'] == slot]
        image = compose(g, ref.pages, density=1.0, frame=frame, inverse=False,
                        textures=ref.textures, cache=cache).image
        if image.getchannel('A').getbbox() is None:
            continue
        names.append(f'slot-{len(names)}.png')
        save(image, out / names[-1])
    return names


def _render_without(ref, under: tuple[list[dict], np.ndarray], drop: set[str], *, cache) -> Image.Image | None:
    """The base pose as `official` renders it (`under`: what it draws, and its picture), without the slots in `drop`
    (None when nothing is left)."""
    from .composite import compose_over

    g = dict(ref.poses['base'])
    g['attachments'] = [a for a in under[0] if a['slot'] not in drop]
    if not g['attachments']:
        return None
    return Image.fromarray(compose_over(g, ref.pages, cache, *under)[0])


def _coverage(ref, pose: str, frame, slots: set[str], *, cache=None) -> np.ndarray | None:
    """Where the `slots` draw in `pose` (alpha above 0, bool), None when they draw nothing there."""
    from .composite import compose_alpha

    g = ref.poses[pose]
    atts = [a for a in g['attachments'] if a['slot'] in slots]
    if not atts:
        return None
    scale = g.get('textureDensity', 1.)
    out = np.zeros((math.ceil((frame[3] - frame[1]) * scale), math.ceil((frame[2] - frame[0]) * scale)), bool)
    res = compose_alpha(g, ref.pages, frame=frame, density=1.0, attachments=atts,
                        textures=ref.textures, cache=cache)
    if res is not None:
        (bx0, by0, bx1, by1), alpha_box = res
        out[by0:by1, bx0:bx1] = np.uint8(np.rint(alpha_box * 255)) > 0
    return out


def _alpha(ref, frame, slots: set[str], *, cache=None) -> np.ndarray:
    """The alpha (0..255) of the `slots` drawn together in the base pose."""
    from .composite import compose_alpha

    g = ref.poses['base']
    atts = [a for a in g['attachments'] if a['slot'] in slots]
    scale = g.get('textureDensity', 1.)
    out = np.zeros((math.ceil((frame[3] - frame[1]) * scale), math.ceil((frame[2] - frame[0]) * scale)), np.float32)
    res = compose_alpha(g, ref.pages, frame=frame, density=1.0, attachments=atts,
                        textures=ref.textures, cache=cache)
    if res is not None:
        (bx0, by0, bx1, by1), alpha_box = res
        out[by0:by1, bx0:bx1] = np.uint8(np.rint(alpha_box * 255)).astype(np.float32)
    return out


def _carry_plan(ref, reference: Path, core: str, frame, out: Path, under: tuple[list[dict], np.ndarray], *,
                cache, save) -> dict:
    """What the official portrait can keep of an edit, written into `out`; returns renders.json's `carry`.

    `face`: its slots, the pixels they cover in any pose (`face-cover.png`) and the render without them. `glow`: its
    slots, the alpha of the slots drawn above it (`glow-above.png`) and the render without it. Both: the render
    without both. Empty when the official has none (or its skeleton cannot be read: no converter).
    """
    from . import official as carried
    from .composite import compose_alpha

    base = ref.poses['base']
    shape = under[1].shape[:2]
    order = list(base.get('slotAttachments', {}))
    poses = [n for n in ref.poses if n == 'base' or n.isdigit()]
    plan: dict = {}
    face = set(ref.face_slots)
    if face:
        initial_face = set(face)
        pose_alphas = {}
        cover = np.zeros(shape, bool)
        for pose in poses:
            g = ref.poses[pose]
            atts = [a for a in g['attachments'] if a['slot'] in initial_face]
            res = compose_alpha(g, ref.pages, frame=frame, density=1.0, attachments=atts,
                                textures=ref.textures, cache=cache)
            pose_alphas[pose] = res
            if res is not None:
                (bx0, by0, bx1, by1), alpha_box = res
                cover[by0:by1, bx0:bx1] |= np.uint8(np.rint(alpha_box * 255)) > 0
        first = min(order.index(s) for s in face if s in order)
        added = set()
        for slot in order[first + 1:]:
            if slot in face or HALO.search(slot):
                continue
            atts = [a for a in base['attachments'] if a['slot'] == slot]
            res = compose_alpha(base, ref.pages, frame=frame, density=1.0, attachments=atts,
                                textures=ref.textures, cache=cache)
            if res is not None:
                (sx0, sy0, sx1, sy1), slot_alpha = res
                slot_cov = np.uint8(np.rint(slot_alpha * 255)) > 0
                if (slot_cov & cover[sy0:sy1, sx0:sx1]).any():
                    face.add(slot)
                    added.add(slot)
        if added:
            for pose in poses:
                g = ref.poses[pose]
                atts = [a for a in g['attachments'] if a['slot'] in face]
                if not atts:
                    continue
                last_init = max((i for i, a in enumerate(atts) if a['slot'] in initial_face), default=-1)
                first_add = min((i for i, a in enumerate(atts) if a['slot'] in added), default=len(atts))
                if first_add > last_init:
                    added_atts = [a for a in atts if a['slot'] in added]
                    if not added_atts:
                        continue
                    res = compose_alpha(g, ref.pages, frame=frame, density=1.0, attachments=added_atts,
                                        textures=ref.textures, cache=cache, base_alpha=pose_alphas[pose])
                else:
                    res = compose_alpha(g, ref.pages, frame=frame, density=1.0, attachments=atts,
                                        textures=ref.textures, cache=cache)
                if res is not None:
                    (bx0, by0, bx1, by1), alpha_box = res
                    cover[by0:by1, bx0:bx1] |= np.uint8(np.rint(alpha_box * 255)) > 0
        image = _render_without(ref, under, face, cache=cache)
        if image is not None:
            save(image, out / 'without-face.png')
            save(Image.fromarray(np.uint8(cover) * 255), out / 'face-cover.png')
            plan['face'] = {'slots': [s for s in order if s in face] + sorted(face - set(order)),
                            'cover': 'face-cover.png', 'without': 'without-face.png'}
    try:
        with tempfile.TemporaryDirectory(prefix='spine-artist-') as scratch:
            skel, _ = carried.official_skeleton(reference, core, _converter(), Path(scratch))
    except carried.CarryError:
        skel = None                                  # no converter: the glow cannot be told from the skeleton
    shown = {a['slot'] for a in base['attachments']}
    glow = {s for s in (carried.glow_slots(skel, face) if skel else []) if s in shown}
    if glow:
        draw = [a['slot'] for a in base['attachments'] if _keep(a)]
        above = {s for s in draw[min(draw.index(s) for s in glow if s in draw) + 1:] if s not in glow}
        without = _render_without(ref, under, glow, cache=cache)
        if without is not None:
            save(without, out / 'without-glow.png')
            # the alpha of what the official draws above the glow (it hides the glow where it covers it)
            alpha = _alpha(ref, frame, above, cache=cache) if above else np.zeros(shape, np.float32)
            save(Image.fromarray(np.uint8(np.rint(alpha)), 'L'), out / 'glow-above.png')
            plan['glow'] = {'slots': [s for s in order if s in glow], 'above': 'glow-above.png',
                            'without': 'without-glow.png'}
    if 'face' in plan and 'glow' in plan:
        both = _render_without(ref, under, face | glow, cache=cache)
        if both is not None:
            save(both, out / 'without-both.png')
            plan['both'] = 'without-both.png'
    return plan


def _converter() -> Path | None:
    value = os.environ.get('SPINE_ARTIST_CONVERTER')
    return Path(value) if value else None


def still_ground(official_dir: Path) -> tuple[int, int, int] | None:
    """The key colour `official` laid the still in `official_dir` on (`renders.json`), None when it records none."""
    try:
        ground = json.loads((Path(official_dir) / 'renders.json').read_text(encoding='utf-8')).get('ground')
    except (OSError, ValueError, AttributeError):
        return None
    if (isinstance(ground, list) and len(ground) == 3 and all(type(v) is int and 0 <= v <= 255 for v in ground)
            and cutout.key_sides(ground) is not None):
        return tuple(ground)
    return None


def _grow(mask: np.ndarray, r: int) -> np.ndarray:
    from .derive import _grow as grow

    return grow(mask, r)


def _drawn(faces: dict[str, np.ndarray], drawn: dict[str, tuple[Path, str]], shape) -> dict[str, tuple[np.ndarray, str]]:
    """The expressions drawn anew: number -> its picture (RGBA 0..255) and the expression it was drawn on."""
    known = {'00', *faces} - {'99'}                  # 00 is the base pose; 99 is the eye-close pose
    out = {}
    for number, (picture, of) in drawn.items():
        for name in (number, of):
            if name not in known:
                raise EditError(f'{name!r} is not a numbered expression of this portrait')
        image = np.asarray(_open_image(Path(picture), 'RGBA', Path(picture)), np.float32)
        if image.shape[:2] != shape:
            raise EditError(f'the picture of expression {number} is {image.shape[1]}x{image.shape[0]}, '
                            f'the official one {shape[1]}x{shape[0]}')
        if not image[..., 3].any():
            raise EditError(f'the picture of expression {number} is empty')
        out[number] = image, of
    return out


def adopt(official_dir: Path, edited: Path, project: Path, over: Path | None = None,
          drawn: dict[str, tuple[Path, str]] | None = None, tint: list[tuple[Path, Path]] | None = None,
          one_face: tuple[float, float, float] | None = None) -> dict:
    """Write full.png, expressions/ and eyeclose.png (RGBA) for `build` from an edited still; returns the report.

    The face patches keep the official expression pixels, so face or hair colour edits in the changing areas do not
    carry into expressions.

    over: a mask of the still's size (white: yes) of what the edit drew in front of the face, or uncovered beside it:
    the picture there shows in every expression, and it does not count when the face is judged kept or changed.

    drawn: expressions drawn anew, number -> (a picture of the still's size, transparent where the expression it was
    drawn on shows; that expression's number, `00` for the base pose). Each takes the place of the official one. Those
    the blink plays in close their eyes with the official closed ones (`blink`).

    tint: hair before the face that the edit only recoloured, alike in every expression: a mask of the still's size
    (how much of each pixel) and a JSON file of 256 colours, the new one for each lightness; several where it was
    recoloured several times, in that order. The official pictures take them, and the face is judged kept or changed
    beside them.

    one_face: the picture is a new portrait with a face of its own, which no official expression fits: every expression
    shows it and it does not blink. Its values lay the picture (scale, x, y: a pixel p goes to scale * p + (x, y)) so
    that the new face is where the official one is, under the halo and where the game looks for it.
    """
    if one_face is not None and (over is not None or drawn or tint):
        raise EditError('a portrait with one face takes nothing of the official one: no --over, --drawn or --tint')
    if one_face is not None and not (np.isfinite(one_face).all() and one_face[0] > 0):
        raise EditError(f'the new face cannot be laid by {list(one_face)}: a positive scale, x and y')
    official_dir, edited, project = Path(official_dir), Path(edited), Path(project)
    if not official_dir.is_dir():
        raise EditError(f'{official_dir} is not a folder')
    if project.exists() and not project.is_dir():
        raise EditError(f'{project} is not a folder')
    base = np.asarray(_open_image(official_dir / 'base.png', 'RGBA', official_dir / 'base.png'), np.float32)
    picture = np.asarray(_open_image(edited, 'RGB', edited), np.float32)
    if picture.shape[:2] != base.shape[:2]:
        raise EditError(f'the edited picture is {picture.shape[1]}x{picture.shape[0]}, '
                        f'the official one {base.shape[1]}x{base.shape[0]}')
    recolour = None
    if tint:
        try:
            recolour = read_tint(tint)
        except CarryError as e:
            raise EditError(str(e)) from e
        for share, _ in recolour.steps:
            if share.shape != base.shape[:2]:
                raise EditError(f'the mask of the recoloured hair is {share.shape[1]}x{share.shape[0]}, '
                                f'the edited picture {base.shape[1]}x{base.shape[0]}')
        base = recolour.on(base)
    expr_files = [p for p in sorted(official_dir.glob('[0-9][0-9].png')) if p.stem != '00']
    others = _second_set(official_dir)
    # a rig without expressions has one face to show; without a closed one it keeps its eyes open in the blink
    if one_face is None and not any(p.stem != '99' for p in expr_files):
        if not (others and others.get('poses')):
            raise EditError(f'{official_dir} holds no numbered expressions: it can only be adopted with --one-face')
    ground = still_ground(official_dir)
    if ground is None:
        raise EditError(f'{official_dir} records no key colour the still was laid on: run `official` again')
    flat_base = _flat(base, ground)
    # the alpha: official where the edit kept the official pixels, the key's where it changed them (`cutout`)
    changed = cutout.changed_mask(base, picture, ground)
    full = cutout.cut_out(base, picture, ground)
    laid = np.zeros(base.shape[:2], bool)
    if over is not None:
        mask = np.asarray(_open_image(Path(over), 'L', Path(over)))
        if mask.shape != laid.shape:
            raise EditError(f'the mask is {mask.shape[1]}x{mask.shape[0]}, the edited picture {base.shape[1]}x{base.shape[0]}')
        laid = mask > 127
    faces = {}
    for p in expr_files:
        face = np.asarray(_open_image(p, 'RGBA', p), np.float32)
        if face.shape[:2] != base.shape[:2]:
            raise EditError(f'{p.name} is {face.shape[1]}x{face.shape[0]}, the official one {base.shape[1]}x{base.shape[0]}')
        faces[p.stem] = recolour.on(face) if recolour else face
    faces.setdefault('99', base)
    new = _drawn(faces, drawn or {}, base.shape[:2])
    if one_face is not None:
        return _one_face(official_dir, project, full, one_face, float(changed.mean()))
    whole = full
    handed, full = _carry(official_dir, project, base, changed, full, laid, {number: of for number, (_, of) in new.items()},
                          recolour)
    second.clear(project)
    if others and 'face' not in handed and not any(name != '99' and (face != base).any() for name, face in faces.items()):
        # its numbered expressions all show the one picture: only those of the second set differ from it
        report = _one_face(official_dir, project, whole, (1., 0., 0.), float(changed.mean()))
        second.plan(project, second.adopt(official_dir, project, others, whole, base, carried=False, ground=ground, tint=recolour))
        return report
    straight, alpha = full[..., :3] / 255, full[..., 3] / 255

    def save(rgb_arr: np.ndarray, a_arr: np.ndarray, path: Path) -> None:
        out = np.concatenate([np.rint(np.clip(rgb_arr, 0, 1) * 255), np.rint(np.clip(a_arr, 0, 1) * 255)[..., None]],
                             -1)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out.astype(np.uint8), 'RGBA').save(path)

    def shown(of: str, picture: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The edit with expression `of` (`picture` drawn over it): colours, alpha and where it is not the edit's."""
        face = faces.get(of, base)
        diff = (np.abs(_flat(face, ground) - flat_base).max(-1) > FACE_DIFF) | (np.abs(face[..., 3] - base[..., 3]) > FACE_DIFF)
        lay = _grow(diff, 3)
        # the expression's own pixels (straight colour and alpha) where it differs from the base; the edit elsewhere
        out = np.where(lay[..., None], face[..., :3] / 255, straight)
        out_a = np.where(lay, face[..., 3] / 255, alpha)
        if picture is not None:
            lay = lay | (picture[..., 3] > 0)
            out, out_a = _laid(picture / 255, out, out_a)
        return out, out_a, lay

    report = {'changed_share': float(changed.mean()), 'expressions': {}, 'carried': handed}
    # a project folder adopted before holds no stale faces beside a carried face group, nor stale drawn ones
    for name in (DRAWN, CLOSED, *(('expressions', 'eyeclose.png') if 'face' in handed else ())):
        target = project / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
    normal = '01' if '01' in faces else '00'         # the face the blink opens on
    if 'face' in handed:
        # the official face group carries every expression and the blink
        save(straight, alpha, project / 'full.png')
        for number, (picture, of) in new.items():
            if number in BLINKING:
                picture, lids = _blinking(picture, faces.get(of, base), faces.get(normal, base), faces['99'])
                if lids is not None:
                    save(lids[..., :3] / 255, lids[..., 3] / 255, project / CLOSED / f'{number}.png')
            save(picture[..., :3] / 255, picture[..., 3] / 255, project / DRAWN / f'{number}.png')
            report['expressions'][number] = int((picture[..., 3] > 0).sum())
    else:
        # the picture of a changed face is expression 00 itself, drawn anew or not
        for stem in ('00', *faces):
            picture, of = new.get(stem, (None, stem))
            out, out_a, lay = shown(of, picture)
            save(out, out_a, project / {'00': 'full.png', '99': 'eyeclose.png'}.get(stem, f'expressions/{stem}.png'))
            if stem != '00':
                report['expressions'][stem] = int(lay.sum())
            if stem in BLINKING and stem in new:
                opened, closed = (np.dstack(shown(name)[:2]) * 255 for name in (normal, '99'))
                lids = blink.shut(np.dstack([out, out_a]) * 255, opened, closed)
                # the whole face, for the blink lays the official closed one, with another mouth, over the open picture
                save(*((out, out_a) if lids is None else _laid(lids / 255, out, out_a)), project / CLOSED / f'{stem}.png')
        # the base pose is expression 00; without a picture of its own it plays the first numbered face
        own, first = project / 'expressions' / '00.png', project / 'expressions' / f'{min(faces)}.png'
        if (project / 'full.png').read_bytes() != first.read_bytes():
            shutil.copyfile(project / 'full.png', own)
        else:
            own.unlink(missing_ok=True)
    if others:
        body, own = full, None
        if 'face' not in handed:
            body = np.asarray(_open_image(project / 'full.png', 'RGBA', project / 'full.png'), np.float32)
            own = new['00'][0][..., 3] > 0 if '00' in new else None
        second.plan(project, second.adopt(official_dir, project, others, body, base, carried='face' in handed, ground=ground,
                                          tint=recolour, own=own))
    (project / 'adopt_report.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8', newline='\n')
    return report


def _second_set(official_dir: Path) -> dict | None:
    """What `official` recorded of a second set of expressions (second.py), None for a portrait without one."""
    try:
        spec = json.loads((official_dir / 'renders.json').read_text(encoding='utf-8')).get('second')
    except (OSError, ValueError, AttributeError):
        return None
    return spec if isinstance(spec, dict) and spec.get('poses') else None


def _blinking(picture: np.ndarray, on: np.ndarray, opened: np.ndarray, closed: np.ndarray):
    """An expression the blink plays in, drawn anew (RGBA 0..255, clear where `on` shows): its picture, solid wherever
    the official faces of the blink differ (`opened`, `closed`), for they play under it, and its closed eyes, None when
    it has none to close."""
    rgb, alpha = _laid(picture / 255, on[..., :3] / 255, on[..., 3] / 255)
    face = np.dstack([rgb, alpha]) * 255
    moves = np.maximum(np.abs(opened - on), np.abs(closed - on)).max(-1) > FACE_DIFF
    return np.where(_grow(moves, 3)[..., None], face, picture), blink.shut(face, opened, closed)


def _one_face(official_dir: Path, project: Path, full: np.ndarray, laid: tuple[float, float, float], changed: float) -> dict:
    """Write the project of a portrait whose picture (RGBA 0..255) is its only face, laid by scale, x and y."""
    try:
        frame = _frame(json.loads((official_dir / 'renders.json').read_text(encoding='utf-8')), full.shape[:2])
    except (OSError, ValueError):
        frame = None
    if frame is None:
        raise EditError(f'{official_dir} records no frame: run `official` again')
    project.mkdir(parents=True, exist_ok=True)
    second.clear(project)
    for name in (DRAWN, CLOSED, 'expressions', 'eyeclose.png', FRONT, GLOW, *(path.name for path in project.glob(TINT.format('*')))):
        target = project / name
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink(missing_ok=True)
    scale, x, y = (float(v) for v in laid)
    (ox, oy), unit = frame['origin'], frame['scale']
    frame.update(origin=[(ox - x) / scale, (oy - y) / scale], scale=unit * scale)
    Image.fromarray(np.uint8(np.rint(np.clip(full, 0, 255))), 'RGBA').save(project / 'full.png')
    (project / 'official.json').write_text(json.dumps({'frame': frame, 'oneFace': True}, indent=1) + '\n', encoding='utf-8',
                                           newline='\n')
    report = {'changed_share': changed, 'expressions': {}, 'carried': {}, 'one_face': [scale, x, y]}
    (project / 'adopt_report.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8', newline='\n')
    return report


def _frame(info: dict, shape: tuple[int, int]) -> dict | None:
    """The exact frame of the official render: the world's origin in its pixels, a pixel in world units and its size.
    None when the render's record has none."""
    frame = info.get('frame')
    if not (isinstance(frame, list) and len(frame) == 4 and all(isinstance(v, (int, float)) for v in frame)):
        return None
    h, w = shape
    # canvas px (x, y) is world (left + x / k, top - y / k), k the render's pixels per world unit: the origin is
    # the world's (0, 0) in px and a pixel is 1 / k world units. A record made before the density was kept
    # takes it from the canvas width, which compose rounded up (under a pixel of error across the canvas).
    k = info.get('density')
    if not isinstance(k, (int, float)) or k <= 0:
        k = w / (frame[2] - frame[0])
    k = float(k)
    return {'origin': [-float(frame[0]) * k, float(frame[3]) * k], 'scale': 1.0 / k, 'size': [w, h]}


def _laid(over: np.ndarray, rgb: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`over` (straight RGBA 0..1) drawn over a picture: its straight colours and its alpha."""
    share = over[..., 3]
    out_a = share + alpha * (1 - share)
    mixed = over[..., :3] * share[..., None] + rgb * (alpha * (1 - share))[..., None]
    return np.where(out_a[..., None] > 0, mixed / np.maximum(out_a, 1e-6)[..., None], rgb), out_a


def _carry(official_dir: Path, project: Path, base: np.ndarray, changed: np.ndarray, full: np.ndarray,
           laid: np.ndarray, drawn: dict[str, str], tint: Tint | None = None):
    """Decide what the edit left to the official portrait; write `official.json` (and the glow mask) into `project`.

    Returns what is handed over (group -> share of its pixels the edit changed) and the body (RGBA 0..255) with the
    official render without each handed group laid in where the group covers. The exact
    frame goes into `official.json` whenever the official dir records one, so the build places the art where the
    official render stood. Where the edit laid something over a handed face (`laid`, bool) the body keeps the edit's
    pixels, and `front.png` holds them where the group covers: the group would hide them. Beside a handed face the
    plan names the expression each one drawn anew was drawn on (`drawn`), and holds the new colours of its hair (`tint`).
    """
    for path in (project / FRONT, *project.glob(TINT.format('*'))):
        path.unlink(missing_ok=True)
    try:
        info = json.loads((official_dir / 'renders.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}, full
    project.mkdir(parents=True, exist_ok=True)
    plan: dict = {}
    if frame := _frame(info, base.shape[:2]):
        plan['frame'] = frame
    handed: dict[str, float] = {}
    spec = info.get('carry') if isinstance(info.get('carry'), dict) else {}

    def image(name, mode):
        path = official_dir / name
        if not path.is_file():
            return None
        arr = np.asarray(_open_image(path, mode, path), np.float32)
        if arr.shape[:2] != base.shape[:2]:
            return None
        # the hair an expression's picture leaves to the body under it changes its colour too
        return tint.on(arr) if tint is not None and mode == 'RGBA' else arr

    face = spec.get('face') or {}
    cover, without_face = image(face.get('cover', ''), 'L'), image(face.get('without', ''), 'RGBA')
    glow = spec.get('glow') or {}
    without_glow, above = image(glow.get('without', ''), 'RGBA'), image(glow.get('above', ''), 'L')
    both = image(spec.get('both', ''), 'RGBA') if spec.get('both') else None
    face_on = glow_on = False
    if cover is not None and without_face is not None and (cover > 0).any():
        # judged beside what was laid over it, out of reach of its edge (`changed` is grown, `_alike` compares blurred)
        rest = (cover > 0) & ~(_grow(laid, 5) if laid.any() else laid)
        share = float(changed[rest].mean()) if rest.any() else 0.0
        if share <= CARRY_FACE_SHARE or _alike(base, full, rest) >= CARRY_FACE_ALIKE:
            face_on, handed['face'] = True, share
            plan['face'] = list(face['slots'])
            if drawn:
                plan['drawn'] = dict(sorted(drawn.items()))
            if tint is not None:
                plan['tint'] = []
                for n, (part, table) in enumerate(tint.steps):
                    Image.fromarray(np.uint8(np.rint(part * 255)), 'L').save(project / TINT.format(n))
                    plan['tint'].append({'mask': TINT.format(n), 'table': np.rint(table).astype(int).tolist()})
    if without_glow is not None and above is not None:
        # where the glow shows in the official render: the render without it differs there
        shows = (np.abs(without_glow - base).max(-1) > 0) & (above < 255)
        if shows.any():
            share = float(changed[shows].mean())
            if share <= CARRY_GLOW_SHARE:
                glow_on, handed['glow'] = True, share
                keep = shows & ~changed
                # the glow shows where no official slot above it covers it and the edit left the picture alone
                show = (1 - above / 255) * ~changed
                Image.fromarray(np.uint8(np.rint(show * 255)), 'L').save(project / GLOW)
                plan['glow'] = {'slots': list(glow['slots']), 'show': GLOW}
    out = full
    if face_on or glow_on:
        out = full.copy()
        if glow_on:
            out[keep] = without_glow[keep]
        if face_on:
            where = (cover > 0) & ~laid
            if handed['face'] > CARRY_FACE_SHARE:
                out = np.where(laid[..., None], out, _eased(out, base, where))
            out[where] = without_face[where]
            front = (cover > 0) & laid
            if front.any():
                over = np.uint8(np.rint(np.clip(np.where(front[..., None], out, 0), 0, 255)))
                Image.fromarray(over, 'RGBA').save(project / FRONT)
            if glow_on and both is not None:
                overlap = where & keep
                out[overlap] = both[overlap]
    (project / 'official.json').write_text(json.dumps(plan, indent=1) + '\n', encoding='utf-8', newline='\n')
    return handed, out


def _luma(rgba: np.ndarray, sigma: float) -> np.ndarray:
    """The blurred luminance of an RGBA picture (0..255) laid on mid grey."""
    image = Image.fromarray(np.uint8(np.rint(_flat(rgba)))).convert('L')
    return np.asarray(image.filter(ImageFilter.GaussianBlur(sigma)), np.float32)


def _alike(base: np.ndarray, full: np.ndarray, where: np.ndarray) -> float:
    """How much `full` still shows what `base` shows inside `where`: the correlation of their blurred luminance."""
    a, b = _luma(base, CARRY_FACE_BLUR)[where], _luma(full, CARRY_FACE_BLUR)[where]
    if a.size < 16 or a.std() < 1e-3 or b.std() < 1e-3:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _eased(full: np.ndarray, base: np.ndarray, where: np.ndarray) -> np.ndarray:
    """`full` with `base` faded in around `where` (CARRY_FACE_RING pixels), only where the two show the same thing."""
    mask = Image.fromarray(np.uint8(where) * 255)
    near = np.asarray(mask.filter(ImageFilter.MaxFilter(2 * CARRY_FACE_RING + 1))
                      .filter(ImageFilter.GaussianBlur(CARRY_FACE_RING / 2)), np.float32) / 255
    # blurred, so a line the redraw put two pixels off still counts as the same line

    def soft(rgba):
        image = Image.fromarray(np.uint8(np.rint(np.concatenate([_flat(rgba), rgba[..., 3:]], -1))), 'RGBA')
        return np.asarray(image.filter(ImageFilter.GaussianBlur(CARRY_FACE_SOFT)), np.float32)

    same = np.abs(soft(full) - soft(base)).max(-1) <= CARRY_FACE_SAME
    weight = (near * same)[..., None]
    return full * (1 - weight) + base * weight


# -- rigged scenes --------------------------------------------------------------------------------------------------

POSED_POSE = Path(__file__).with_name('posed.mjs')
POSED_PIXELS = 2.0e6        # the edit model draws about this many pixels, on a 16-pixel grid
POSED_PAD = 40              # room around the figure in the still, in pixels
POSED_RIM = 2                # texels beside a mesh a renderer may blend into its edge
POSED_CHANGE = 12           # an attachment counts as repainted when its texels change by this much on average (0..255)
POSED_BACKDROP = 0.2        # an attachment covering this share of the scene is the room, not the figure
POSED_FILL_ROUNDS = 600


def _posed_files(folder: Path, skeleton: str | None) -> tuple[Path, Path]:
    """The skeleton and the atlas of a rig folder."""
    folder = Path(folder)
    if not folder.is_dir():
        raise EditError(f'{folder} is not a folder')
    if skeleton is not None:
        skel = _safe_relpath(folder, skeleton, 'skeleton', allow_subdirs=False)
    else:
        found = [p for p in sorted(folder.iterdir()) if p.suffix in ('.skel', '.json') and p.with_suffix('.atlas').is_file()]
        if len(found) != 1:
            raise EditError(f'{folder} holds {len(found)} skeletons with an atlas; name the one to edit')
        skel = found[0]
    if not skel.is_file():
        raise EditError(f'{skel} not found')
    atlas = skel.with_suffix('.atlas')
    if not atlas.is_file():
        atlases = sorted(folder.glob('*.atlas'))
        if len(atlases) != 1:
            raise EditError(f'no atlas for {skel.name} in {folder}')
        atlas = atlases[0]
    return skel, atlas


def _view(info: dict) -> tuple[tuple[float, ...], float, list[int]] | None:
    """How a still sees its scene, from its record: the frame, the pixels a world unit takes, the box; None for a record
    that does not say."""
    frame, scale, box = info.get('frame'), info.get('scale'), info.get('box')
    if frame is None:
        return None
    numbers = [*frame, scale, *box] if isinstance(frame, list) and isinstance(box, list) else []
    if len(numbers) != 9 or not all(isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n) for n in numbers):
        raise EditError('invalid posed metadata: frame, scale or box')
    return tuple(frame), float(scale), [int(n) for n in box]


def _geometry(folder: Path, skel: Path, atlas: Path, animation: str | None, time: float) -> tuple[dict, dict]:
    """What a skeleton of `folder` draws in a pose, and the pages it draws from."""
    from . import runtime

    spec = json.dumps({'animation': animation, 'time': time}, allow_nan=False) if animation is not None else None
    with tempfile.TemporaryDirectory(prefix='spine-artist-') as tmp:
        args = [atlas, skel]
        if spec:
            (Path(tmp) / 'pose.json').write_text(spec, encoding='utf-8')
            args.append(Path(tmp) / 'pose.json')
        result = runtime.node(POSED_POSE, *args)
    if result.returncode:
        raise EditError(f'posing {skel.name} failed: {result.stderr.strip()[-1000:]}')
    try:
        geometry = json.loads(result.stdout)
    except json.JSONDecodeError as e:
        raise EditError(f'posing {skel.name} returned invalid JSON: {e}') from e
    pages = {}
    for p in geometry['pages']:
        path = _safe_relpath(folder, p['name'], 'page')
        if not path.is_file():
            raise EditError(f'page {p["name"]} not found in {folder}')
        pages[p['name']] = _open_image(path, 'RGBA', f'page {p["name"]}')
    return geometry, pages


def _posed_scene(folder: Path, skeleton: str | None, animation: str | None, time: float, keep: Path | None = None, view=None):
    """Pose the rig once and compose it at the figure's own texel density.

    With `keep`, a folder the composite is kept in by everything it is made from (the rig's files and the pose):
    a rig composed once is read from there. With `view` (`_view`) the scene is seen as that still sees it, whatever
    was added to the rig since; without it the rig's own parts say what is seen, and how large.

    Returns the composite, the skeleton and atlas files, the box (left, top, right, bottom in composite pixels) the
    edit sees, and the slots of the figure (everything but the room).
    """
    folder = Path(folder)
    if not isinstance(time, (int, float)) or isinstance(time, bool) or not math.isfinite(time) or time < 0:
        raise EditError(f'invalid pose time: {time!r}')
    if animation is not None and (not isinstance(animation, str) or not animation):
        raise EditError(f'invalid animation name: {animation!r}')
    skel, atlas = _posed_files(folder, skeleton)
    geometry, pages = _geometry(folder, skel, atlas, animation, time)
    if not geometry['attachments']:
        raise EditError(f'{skel.name} shows nothing in this pose')
    attachments = geometry['attachments']
    specs = {p['name']: p for p in geometry['pages']}

    def area(x, t):
        e1, e2 = x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]
        return float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2)

    # the pages hold the figure finer than the room: render at the figure's own texel density (its upper quartile)
    every = np.concatenate([np.asarray(a['vertices']).reshape(-1, 2) for a in attachments])
    total = float(np.prod(every.max(0) - every.min(0)))
    backdrop, dens = [], []
    for a in attachments:
        p = specs[a['region']['page']]
        v = np.asarray(a['vertices']).reshape(-1, 2)
        uv = np.asarray(a['uvs']).reshape(-1, 2) * (p['width'], p['height'])
        t = np.asarray(a['triangles']).reshape(-1, 3)
        world = area(v, t)
        room = a['blend'] != 0 or world > POSED_BACKDROP * total
        backdrop.append(room)
        if not room and world > 0:
            uv_area = area(uv, t)
            if uv_area > 0:
                dens.append((np.sqrt(uv_area / world), world))
    if not dens:
        raise EditError(f'{skel.name}: no figure found in this pose')
    dens.sort()
    cumulative = np.cumsum([w for _, w in dens]) / sum(w for _, w in dens)
    density = float(dens[int(np.searchsorted(cumulative, .75))][0] / geometry['textureDensity'])
    if view is not None:
        density = view[1] / geometry['textureDensity']      # (measured by the largest part, which may be an added one)
    c = _kept_scene(keep, geometry, pages, density, view and view[0],
                    [skel, atlas] + [_safe_relpath(folder, p['name'], 'page') for p in geometry['pages']])
    slots = {a['slot'] for a, room in zip(attachments, backdrop) if not room}
    if view is not None:
        x0, y0, x1, y1 = view[2]
        if not (0 <= x0 < x1 <= c.image.width and 0 <= y0 < y1 <= c.image.height):
            raise EditError(f'{skel.name}: the box {view[2]} lies outside the scene')
        return c, skel, atlas, [x0, y0, x1, y1], slots
    figure = np.concatenate([np.asarray(a['vertices']).reshape(-1, 2) for a, room in zip(attachments, backdrop) if not room])
    left, _, _, top = c.frame
    k = density * geometry['textureDensity']
    box = [max(0, int((figure[:, 0].min() - left) * k) - POSED_PAD), max(0, int((top - figure[:, 1].max()) * k) - POSED_PAD),
           min(c.image.width, int((figure[:, 0].max() - left) * k) + POSED_PAD),
           min(c.image.height, int((top - figure[:, 1].min()) * k) + POSED_PAD)]
    # the model draws about POSED_PIXELS on a 16-pixel grid: pick that size in the box's shape, then the largest box
    # of exactly that shape inside the figure's box (what is trimmed keeps its pixels)
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        raise EditError(f'{skel.name}: no figure found in this pose')
    f0 = min(1., (POSED_PIXELS / (bw * bh)) ** .5) if bw * bh >= POSED_PIXELS / 2 else min(2., (POSED_PIXELS / 2 / (bw * bh)) ** .5)
    rw, rh = max(16, round(bw * f0 / 16) * 16), max(16, round(bh * f0 / 16) * 16)
    f = min(bw / rw, bh / rh)
    w, h = int(rw * f), int(rh * f)
    if w <= 0 or h <= 0:
        raise EditError(f'{skel.name}: no figure found in this pose')
    x0, y0 = x0 + (bw - w) // 2, y0 + (bh - h) // 2
    return c, skel, atlas, [x0, y0, x0 + w, y0 + h], slots


SCENE_VERSION = 2           # of the composites `_kept_scene` keeps: another number, and they are composed again
SCENES_KEPT = 2             # composites kept in one folder at most (the latest used; about 1 GB each for a whole scene)


def _kept_scene(keep: Path | None, geometry: dict, pages: dict, density: float, frame, files: list[Path]):
    """The scene composed with its inverse maps, or read from where it was kept."""
    import hashlib
    import shutil
    from . import composite

    kept = None
    if keep is not None:
        digest = hashlib.sha256(json.dumps([SCENE_VERSION, geometry, density, frame], sort_keys=True).encode())
        for file in files:
            digest.update(Path(file).read_bytes())
        kept = Path(keep) / f'scene-{digest.hexdigest()[:20]}'
        if (kept / 'meta.json').is_file():
            try:
                c = composite.load(kept, pages)
                os.utime(kept)
                return c
            except (OSError, ValueError, KeyError) as e:
                # (a broken copy is composed again)
                print(f'kept scene {kept.name} unreadable, composing again: {e}', file=sys.stderr)
    try:
        c = composite.compose(geometry, pages, density=density, frame=frame, inverse=True)
    except ValueError as e:
        raise EditError(str(e)) from e
    if kept is not None:
        composite.save(c, kept)
        others = sorted((p for p in kept.parent.glob('scene-*') if p.is_dir() and p != kept), key=lambda p: p.stat().st_mtime)
        for old in others[: max(0, len(others) - (SCENES_KEPT - 1))]:
            shutil.rmtree(old, ignore_errors=True)
        # (read back as kept: its arrays are then mapped from the files, not held, as when it is read next time)
        del c
        return composite.load(kept, pages)
    return c


def _posed_flat(c) -> Image.Image:
    flat = Image.new('RGBA', c.image.size, GREY + (255,))
    flat.alpha_composite(c.image)
    return flat.convert('RGB')


def posed_still(skeleton_dir: Path, out: Path, animation: str | None = None, time: float = 0., skeleton: str | None = None,
                like: Path | None = None) -> dict:
    """Render one pose of a rigged skeleton into `out`: `still.png` (the figure on grey) and `posed.json`; returns posed.json's content.

    `animation` None poses the default idle at time 0. The still's size is what the edit model works at; the picture it
    returns must keep that size. `like` is the folder of another still: the scene is seen as that one shows it, so the
    stills of a rig and of one parts were added to lie on each other pixel for pixel.
    """
    out = Path(out)
    if out.exists() and not out.is_dir():
        raise EditError(f'{out} is not a folder')
    view = None
    if like is not None:
        try:
            view = _view(json.loads((Path(like) / 'posed.json').read_text(encoding='utf-8')))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError) as e:
            raise EditError(f'{like}: {e}') from e
        if view is None:
            raise EditError(f'{like} does not say how it sees the scene: render that still again')
    c, skel, atlas, box, _ = _posed_scene(skeleton_dir, skeleton, animation, time, view=view)
    out.mkdir(parents=True, exist_ok=True)
    flat = _posed_flat(c)
    flat.crop(tuple(box)).save(out / 'still.png')
    info = {'skeleton': skel.name, 'atlas': atlas.name, 'animation': animation, 'time': time, 'size': list(c.image.size),
            'box': box, 'still': [box[2] - box[0], box[3] - box[1]], 'density': c.density, 'frame': list(c.frame),
            'scale': c.density * c.geometry['textureDensity'], 'pages': [p['name'] for p in c.geometry['pages']]}
    (out / 'posed.json').write_text(json.dumps(info, indent=1) + '\n', encoding='utf-8', newline='\n')
    return info


def _fill(arr: np.ndarray, olds: np.ndarray, painted: np.ndarray, yy: np.ndarray, xx: np.ndarray,
          wanted: np.ndarray | None = None) -> int:
    """Grow the painted colours of one attachment over its texels no pass saw, ring by ring; returns the texels filled.

    With `wanted` (a mask of the page), only those texels are filled; the others no pass saw keep their colours.
    """
    bx0, bx1, by0, by1 = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
    inside = np.zeros((by1 - by0, bx1 - bx0), bool)
    inside[yy - by0, xx - bx0] = olds[yy, xx, 3] > 5
    have = painted[by0:by1, bx0:bx1] & inside
    col = arr[by0:by1, bx0:bx1, :3].astype(np.float32)
    todo = inside & ~have & (wanted[by0:by1, bx0:bx1] if wanted is not None else True)
    for _ in range(POSED_FILL_ROUNDS):
        if not (todo & ~have).any():
            break
        acc = np.zeros_like(col)
        cnt = np.zeros(have.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            sh = np.roll(have, (dy, dx), (0, 1))
            sc = np.roll(col, (dy, dx), (0, 1))
            if dy == 1:
                sh[0] = False
            if dy == -1:
                sh[-1] = False
            if dx == 1:
                sh[:, 0] = False
            if dx == -1:
                sh[:, -1] = False
            acc += sc * sh[..., None]
            cnt += sh
        new = (cnt > 0) & ~have
        if not new.any():
            break
        col[new] = acc[new] / cnt[new][:, None]
        have |= new
    chosen = todo & have
    arr[by0:by1, bx0:bx1, :3][chosen] = np.uint8(np.clip(col, 0, 255))[chosen]
    return int(chosen.sum())


def _bleed(arr: np.ndarray, have: np.ndarray, wanted: np.ndarray, rounds: int) -> int:
    """Give the texels `wanted` of a page the colours of the texels `have` beside them, ring by ring; alpha stays."""
    ys, xs = np.nonzero(wanted)
    y0, y1, x0, x1 = max(ys.min() - rounds, 0), ys.max() + rounds + 1, max(xs.min() - rounds, 0), xs.max() + rounds + 1
    col = arr[y0:y1, x0:x1, :3].astype(np.float32)
    have, todo = have[y0:y1, x0:x1].copy(), wanted[y0:y1, x0:x1]
    done = np.zeros_like(todo)
    for _ in range(rounds):
        acc, cnt = np.zeros_like(col), np.zeros(have.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            sh, sc = np.zeros_like(have), np.zeros_like(col)
            src = (slice(max(-dy, 0), have.shape[0] - max(dy, 0)), slice(max(-dx, 0), have.shape[1] - max(dx, 0)))
            dst = (slice(max(dy, 0), have.shape[0] - max(-dy, 0)), slice(max(dx, 0), have.shape[1] - max(-dx, 0)))
            sh[dst], sc[dst] = have[src], col[src]
            acc += sc * sh[..., None]
            cnt += sh
        new = (cnt > 0) & todo & ~have
        if not new.any():
            break
        col[new] = acc[new] / cnt[new][:, None]
        have |= new
        done |= new
    arr[y0:y1, x0:x1, :3][done] = np.uint8(np.clip(np.rint(col), 0, 255))[done]
    return int(done.sum())


def paint_back(skeleton_dir: Path, still_dir: Path, edited: Path, out: Path, fill: bool = True,
               matte: Path | None = None) -> dict:
    """Carry an edited posed still's colours back into the atlas pages.

    Poses the rig as `posed_still` did, lays the edited picture over the figure and writes the new pages, the
    skeleton and the atlas (unchanged) into `out`.

    Where the picture was changed, each part of the figure takes the picture's own colours, whole: none of what it
    showed there is kept under the new paint or beside it. With `matte` (the figure in the edited picture, white, the
    still's size), a part is cleared where the new picture shows no figure: parts are cut along the new picture's
    paint. With `fill`, what the pose hides there takes colours grown from the part's new paint. Everywhere else
    every texel stays as it is. What the new picture paints beyond the figure's old outline needs parts of its own
    and is not written.
    """
    still_dir, edited, out = Path(still_dir), Path(edited), Path(out)
    posed_file = still_dir / 'posed.json'
    if not posed_file.is_file():
        raise EditError(f'missing {posed_file}: run `posed-still` first')
    try:
        info = json.loads(posed_file.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise EditError(f'{posed_file}: {e}') from e
    if (not isinstance(info, dict) or not {'skeleton', 'animation', 'time', 'box', 'size'} <= set(info)
            or not isinstance(info['skeleton'], str) or not info['skeleton']):
        raise EditError(f'{posed_file}: invalid posed metadata')
    c, skel, atlas, box, slots = _posed_scene(skeleton_dir, info['skeleton'], info['animation'], info['time'], view=_view(info))
    if box != info['box'] or list(c.image.size) != info['size']:
        raise EditError('the rig no longer poses as its still did: render the still again')
    x0, y0, x1, y1 = box
    picture = _open_image(edited, 'RGB', edited)
    if picture.size != (x1 - x0, y1 - y0):
        picture = picture.resize((x1 - x0, y1 - y0), Image.LANCZOS)
    scene = _posed_flat(c)
    scene.paste(picture, (x0, y0))
    generated = scene.convert('RGBA')
    generated.putalpha(c.image.getchannel('A'))
    from .composite import _rgba, _sample, movement_check
    movement = movement_check(c.image, generated, density=c.density)
    # Where the picture differs from the still, the parts take the picture's own colours, whole: a part keeps nothing
    # of what it showed there, neither under the new paint (the old lines of a garment drawn finer than the picture)
    # nor beside it. The difference is told place by place, a line that moved a little is a change at both its
    # places, and the pixel next to a change goes with it (an outline is a pixel wide on either side). Everywhere
    # else every texel stays as it is.
    before = _posed_flat(c)
    differs = np.abs(np.asarray(scene, np.int16) - np.asarray(before, np.int16)).max(-1) >= POSED_CHANGE
    changed = np.asarray(Image.fromarray(np.uint8(differs) * 255).filter(ImageFilter.MaxFilter(5))) > 0
    # Where the new picture shows no figure (`matte`, the figure in the new picture as a segmenter found it), the
    # figure's parts are cleared: they are cut along the new picture's paint, not their old outline.
    stays = None
    if matte is not None:
        cover = _open_image(matte, 'L', matte)
        if cover.size != (x1 - x0, y1 - y0):
            cover = cover.resize((x1 - x0, y1 - y0), Image.LANCZOS)
        whole = Image.new('L', c.image.size, 255)
        whole.paste(cover, (x0, y0))
        stays = np.asarray(whole, np.float32) / 255.
        changed = changed | (stays < .5)
    target = _rgba(generated)[..., :3]
    specs = {p['name']: p for p in c.geometry['pages']}
    olds = {n: np.asarray(p.convert('RGBA')) for n, p in c.pages.items()}
    pma = {n: bool(specs[n].get('pma', False)) for n in olds}
    arrays = {n: a.copy() for n, a in olds.items()}
    for n, a in arrays.items():
        if pma[n]:
            # colours are grown from texel to texel as they look, not as they are stored
            alpha = a[..., 3:4].astype(np.float32)
            a[..., :3] = np.uint8(np.clip(np.rint(np.divide(a[..., :3] * 255., alpha, out=np.zeros(a.shape[:2] + (3,), np.float32),
                                                            where=alpha > 0)), 0, 255))
    touched = {n: np.zeros(a.shape[:2], bool) for n, a in olds.items()}
    have = {n: np.zeros(a.shape[:2], bool) for n, a in olds.items()}
    todo = {n: np.zeros(a.shape[:2], bool) for n, a in olds.items()}
    height, width = changed.shape
    rows, work = [], []
    for a, mp in zip(c.geometry['attachments'], c.inverse):
        if a['slot'] not in slots:
            continue
        page, yy, xx = a['region']['page'], mp['y'], mp['x']
        px = np.clip(np.rint(mp['xy'][:, 0] - .5).astype(int), 0, width - 1)
        py = np.clip(np.rint(mp['xy'][:, 1] - .5).astype(int), 0, height - 1)
        there = changed[py, px] & (olds[page][yy, xx, 3] > 0)
        if not there.any():
            continue
        # every texel the pose shows at all takes the picture's colour at its place: an edge that kept its old
        # colour, or took one grown from inside the part, would draw the old part's outline on the new picture.
        # What the pose hides cannot be read from the picture: it is grown from the part's own new paint
        ok = mp['visible']
        cleared = there & (stays[py, px] <= 0) if stays is not None else np.zeros_like(there)
        paint = there & ok & ~cleared
        tint = np.prod([a.get(k, [1, 1, 1, 1]) for k in ('slotColor', 'attachmentColor', 'skeletonColor')], axis=0)[:3]
        colour = _sample(target, mp['xy'][paint])
        colour = np.clip(np.divide(colour, tint, out=np.ones_like(colour), where=np.broadcast_to(tint > 1e-4, colour.shape)), 0, 1)
        arrays[page][yy[paint], xx[paint], :3] = np.uint8(np.rint(colour * 255))
        if stays is not None:
            arrays[page][yy[there], xx[there], 3] = np.uint8(np.rint(olds[page][yy[there], xx[there], 3] * stays[py[there], px[there]]))
        touched[page][yy[there], xx[there]] = True
        # (pages are packed by outline: a texel may serve two parts, and what one of them shows is not grown over)
        have[page][yy[ok & ~cleared], xx[ok & ~cleared]] = True
        rest = there & ~ok & ~cleared
        todo[page][yy[rest], xx[rest]] = True
        rows.append({'slot': a['slot'], 'painted': int(paint.sum()), 'cleared': int(cleared.sum())})
        work.append((page, yy, xx, rows[-1]))
    filled = 0
    for page, yy, xx, row in work:
        todo[page] &= ~have[page]
        if fill:
            row['filled'] = _fill(arrays[page], olds[page], have[page], yy, xx, todo[page])
            filled += row['filled']
    # A renderer blends each texel with its neighbours, the clear ones beside a part's paint too: on a page that is
    # not premultiplied their colour shows as a thin line along the part's outline, the old outline's dark where the
    # part was drawn with one. The texels right beside repainted paint that no pass painted (clear ones, and the rim
    # round a mesh) take the colour of the paint they are blended with.
    for n, a in arrays.items():
        near = np.asarray(Image.fromarray(np.uint8(touched[n]) * 255).filter(ImageFilter.MaxFilter(2 * POSED_RIM + 1))) > 0
        rim = near & ~touched[n] & ~have[n]
        if fill and rim.any():
            filled += _bleed(a, touched[n] & (a[..., 3] > 0), rim, POSED_RIM)
            touched[n] |= rim
    for n, a in arrays.items():
        if pma[n]:
            a[..., :3] = np.uint8(np.rint(a[..., :3] * (a[..., 3:4] / 255.)))
        # every texel the change did not reach is the official one, byte for byte
        arrays[n] = np.where(touched[n][..., None], a, olds[n])
    report = {'movement': movement}
    if out.exists() and not out.is_dir():
        raise EditError(f'{out} is not a folder')
    targets = {name: _safe_relpath(out, name, 'page') for name in arrays}
    out.mkdir(parents=True, exist_ok=True)
    exts = Image.registered_extensions()
    for name, array in arrays.items():
        target = targets[name]
        target.parent.mkdir(parents=True, exist_ok=True)
        kwargs = {} if target.suffix.lower() in exts else {'format': 'PNG'}
        Image.fromarray(array).save(target, **kwargs)
    for src in (skel, atlas):
        dst = out / src.name
        if src.resolve() != dst.resolve():
            shutil.copy(src, dst)
    changed = [r for r in rows if r['painted']]
    return {'skeleton': skel.name, 'atlas': atlas.name, 'pages': list(arrays), 'painted_attachments': len(changed),
            'painted_texels': sum(r['painted'] for r in changed), 'filled': filled, 'movement': report['movement'],
            'cleared_texels': sum(r['cleared'] for r in rows),
            'attachments': sorted(changed, key=lambda r: -r['painted'])[:25]}
