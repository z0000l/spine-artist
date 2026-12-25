"""Parts carried over unchanged from the target's official portrait: its halo, and, when the edit left them as they
were, its face group and its glow.

A redraw keeps the character's official halo instead of drawing one. The halo slots (Normal and Additive), their
attachments and region pixels, the bones they hang from and their keys in the animations the build also has
move into the new skeleton. The top carried bone keeps its official world transform, plus the driver's offset,
scale and rotation (`target.halo`). It hangs from the new body bone when the official body's bone is above it
(so it bobs with the body, as in the official idle), else from the root. A halo slot that lies under what the official
shows goes behind the new art, one that lies over it in front. One between two parts, an umbrella behind it and the
head before it, goes in front with the pixels the head covers taken out.

Face group and glow (`edit.adopt` decides, per edit, which of them stay as they were and writes `official.json`):

  face group  the slots that switch expressions (the face and the eye-close slot) plus the slots drawn after them that
              overlap them (glasses, front hair). They are carried whole, with the official attachments and every
              key that touches them (expressions 00..NN, 99, Eye_Close_01 with its deforms), so the blink has its
              official half-closed frames. The body under the group's coverage is the official render without the
              group, so the group lies on what it lay on in the official. The build's own face patches and eye-close
              are then dropped (`derive`'s body-only mode); they stay for an edit that changed the face.
  glow        a Normal-blend slot that is not a halo, is drawn below the face group, shows in the base pose and whose
              colour Idle_01 keys: the portrait pulses it (a small light, alpha 0.42 -> 1 -> 0.42), the still bakes it
              at the setup colour. Where the edit left the pixels it covers as they were, the body there is the
              official render without the glow, and the glow is drawn above the body on the body bone with its alpha
              keys, hidden where official slots drawn above it cover it (`glow-show.png`, baked into the region's
              texels) and where the edit changed the picture.

A face group takes the new colour of hair an edit recoloured before it (`Tint`): the strands are part of every
expression's picture, and only their colour changed.

Both hang from the body bone with the official world transform (the exact frame `official.json` carries), so
they ride the body's idle as the new art does; the official body bone's own keys are not carried.

Halo slots are those whose name or bone names a halo (nearly all of them hang from a halo bone). Region pixels are resampled to the build's texel density, so the whole portrait
shares one density on the page.
"""
from __future__ import annotations

import copy
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import atlasfile as remap
from . import process
from .project import CONVENTIONS
from .skeleton import bone_world, stamp

# every animation that shows a face: the numbered ones, and those of a second figure in the same skeleton (`S2_01`)
OTHER_FACE = re.compile(r'^(S\d+_)?\d{2}$')
BLINK = 'Eye_Close_01'
ANY_BLINK = re.compile(r'^Eye_Close_(S\d+_)?\d+$')
# a halo lies under or over a part where that covers more of it than this
TOUCHES = .01
# the expressions the blink plays in: its open frames show the normal face
BLINKING = ('00', '01')
CLEAR, SEEN = 'ffffff00', 'ffffffff'
# marks the face of a portrait that has no slot for it
FACE_BONE = 'face_box'
HALO = re.compile(r'halo', re.I)
BONES_SCRIPT = Path(__file__).with_name('bones.mjs')
REGION_TYPES = ('region', 'mesh', 'linkedmesh')


class CarryError(ValueError):
    pass


def halo_setting(data: dict):
    """The resolved `target.halo` control: None (no official halo) or {'offset', 'scale', 'rotate'}."""
    value = (data.get('target') or {}).get('halo')
    if value in (None, 'none'):
        return None
    if value == 'official':
        value = {}
    return {'offset': [float(v) for v in value.get('offset', (0, 0))], 'scale': float(value.get('scale', 1)),
            'rotate': float(value.get('rotate', 0))}


def official_skeleton(folder: Path, core: str, converter: Path | None, scratch: Path) -> tuple[dict, Path]:
    """The official skeleton as Spine JSON, from <core>.json or converted from <core>.skel, and the file read."""
    js = folder / f'{core}.json'
    if js.is_file():
        return json.loads(js.read_text(encoding='utf-8')), js
    skel = folder / f'{core}.skel'
    if not skel.is_file():
        raise CarryError(f'{core}.skel (or .json) is missing in {folder}')
    if not converter or not Path(converter).is_file():
        raise CarryError(f'the official halo is read from {skel.name}: configure the converter (SPINE_ARTIST_CONVERTER)')
    scratch.mkdir(parents=True, exist_ok=True)
    out = scratch / f'{core}.json'
    r = process.convert(converter, skel, out)
    if r.returncode or not out.is_file():
        raise CarryError(f'cannot read {skel.name}: {(r.stderr or r.stdout).strip()[-300:]}')
    return json.loads(out.read_text(encoding='utf-8')), skel


def world_bones(atlas_file: Path, skeleton_file: Path) -> dict:
    """Setup-pose world transform per bone ({x, y, a, b, c, d, parent}), posed by the vendored runtime."""
    from . import runtime
    r = runtime.node(BONES_SCRIPT, atlas_file, skeleton_file)
    if r.returncode:
        raise CarryError(f'reading the official bones failed: {r.stderr.strip()[-1000:]}')
    return json.loads(r.stdout)


def region_image(atlas: remap.Atlas, region: remap.Region, pages: dict[str, Image.Image]) -> Image.Image:
    """A region's pixels upright and untrimmed (its original size), as the attachment maps them."""
    page = atlas.pages[region.page]
    image = remap._page_image(atlas, region.page, pages)
    cut = remap._rotate(image.crop(remap._box(region, page, image, atlas.file)), -region.degrees)
    sx, sy = image.width / (page.size[0] or image.width), image.height / (page.size[1] or image.height)
    full = Image.new('RGBA', (round(region.original[0] * sx), round(region.original[1] * sy)), (0, 0, 0, 0))
    full.paste(cut, (round(region.offset[0] * sx), round((region.original[1] - region.offset[1] - region.size[1]) * sy)))
    return full


def _local(world: dict, parent_xy, setting: dict) -> dict:
    """Local transform under an unrotated, unscaled parent at parent_xy, with the driver's adjustments."""
    a, b, c, d = world['a'], world['b'], world['c'], world['d']
    sx = math.hypot(a, c)
    if sx < 1e-9:
        raise CarryError('a halo bone has zero scale')
    sy = (a * d - b * c) / sx
    if abs(a * b + c * d) > 1e-3 * sx * max(abs(sy), 1e-9):
        raise CarryError('a halo bone is sheared in the official setup pose: not supported')
    out = {'x': world['x'] - parent_xy[0] + setting['offset'][0], 'y': world['y'] - parent_xy[1] + setting['offset'][1],
           'rotation': math.degrees(math.atan2(c, a)) + setting['rotate'],
           'scaleX': sx * setting['scale'], 'scaleY': sy * setting['scale']}
    return {k: round(v, 4) for k, v in out.items()}


LUMA = np.float32([.299, .587, .114])


@dataclass
class Tint:
    """Colours that changed alike in every expression, one change after the other. In each (share, table), of a pixel of
    the canvas `share` (h, w; 0..1) takes the colour `table` (256, 3; 0..255) names for the lightness it had."""
    steps: list[tuple[np.ndarray, np.ndarray]]

    def on(self, picture: np.ndarray, shares: list[np.ndarray] | None = None) -> np.ndarray:
        """`picture` (RGBA 0..255, straight colours) in the new colours; `shares` for one that is not the canvas."""
        out = picture.copy()
        for share, (_, table) in zip(shares or [share for share, _ in self.steps], self.steps):
            part = share[..., None]
            light = np.uint8(np.clip(np.rint(out[..., :3] @ LUMA), 0, 255))
            out[..., :3] = out[..., :3] * (1 - part) + table[light] * part
        return out


def read_tint(changes, size: tuple[int, int] | None = None) -> Tint:
    """The `Tint` of the `changes`: a mask picture and its table each, 256 colours or a JSON file of them.

    With `size` (w, h) the masks are brought to it."""
    steps = []
    for mask, table in changes:
        try:
            if isinstance(table, (str, Path)):
                table = json.loads(Path(table).read_text(encoding='utf-8'))
            colours = np.asarray(table, np.float32)
            with Image.open(mask) as image:
                grey = image.convert('L')
        except (OSError, ValueError, TypeError) as e:
            raise CarryError(f'cannot read the recoloured hair: {e}') from e
        if colours.shape != (256, 3) or not (np.isfinite(colours).all() and colours.min() >= 0 and colours.max() <= 255):
            raise CarryError('a table of new colours is 256 times [red, green, blue], each from 0 to 255')
        if size is not None and grey.size != size:
            grey = grey.resize(size, Image.Resampling.BILINEAR)
        steps.append((np.asarray(grey, np.float32) / 255, colours))
    return Tint(steps)


def _on_canvas(attachment: dict, frame: dict) -> np.ndarray:
    """Where the vertices of `attachment` are on the canvas, in pixels.

    The frame maps canvas pixels to world units: x = (px - ox) * s, y = (oy - py) * s."""
    ox, oy = frame['origin']
    k = frame.get('scale', 1.)
    v = np.asarray(attachment['vertices'], np.float32).reshape(-1, 2)
    return np.stack([v[:, 0] / k + ox, oy - v[:, 1] / k], -1).astype(np.float32)


def _on_page(attachment: dict, size) -> np.ndarray:
    return np.asarray(attachment['uvs'], np.float32).reshape(-1, 2) * size


def _bake_tint(page: Image.Image, shown: list[tuple[dict, np.ndarray]], tint: Tint, frame: dict, pma: bool) -> Image.Image:
    """`page` with the new colours on the texels of the attachments `shown`, each with what lies over it on the canvas
    (h, w; 0..1). A texel two of them draw is recoloured once."""
    from .composite import _sample, _tri_map_box, _window
    shares = [np.zeros((page.height, page.width), np.float32) for _ in tint.steps]
    done = np.zeros((page.height, page.width), bool)
    for attachment, above in shown:
        uv = _on_page(attachment, page.size)
        x0, y0, x1, y1 = _window(uv, page.size)
        mapping = _tri_map_box(uv, _on_canvas(attachment, frame), attachment['triangles'], (x0, y0, x1, y1))
        new = np.isfinite(mapping[..., 0]) & ~done[y0:y1, x0:x1]
        for share, (whole, _) in zip(shares, tint.steps):
            share[y0:y1, x0:x1][new] = _sample((whole * (1 - above))[..., None], mapping[new])[..., 0]
        done[y0:y1, x0:x1] |= new
    arr = np.asarray(page.convert('RGBA'), np.float32)
    alpha = np.maximum(arr[..., 3:], 1) / 255 if pma else 1
    out = tint.on(np.concatenate([np.minimum(arr[..., :3] / alpha, 255), arr[..., 3:]], -1), shares)
    out[..., :3] *= alpha
    some = np.max(shares, axis=0) > 0
    return Image.fromarray(np.uint8(np.rint(np.where(some[..., None], np.clip(out, 0, 255), arr))), 'RGBA')


def _above(attachments: list[dict], pages: dict[str, Image.Image], frame: dict, size, known: dict) -> list[np.ndarray]:
    """For each of the `attachments` (draw order): how much of the canvas (`size`, w and h) the later ones hide of it, 0..1.
    `known` keeps what one attachment covers, by its slot and vertices."""
    from .composite import _sample, _tri_map_box, _window
    out, over = [], np.zeros((size[1], size[0]), np.float32)
    for a in reversed(attachments):
        out.append(over)
        key = a['slot'], a['region']['page'], tuple(a['vertices']), tuple(a['uvs'])
        if key not in known:
            page, screen = pages[remap.texture_key(a['region']['page'])], _on_canvas(a, frame)
            x0, y0, x1, y1 = _window(screen, size)
            mapping = _tri_map_box(screen, _on_page(a, page.size), a['triangles'], (x0, y0, x1, y1))
            found, cover = np.isfinite(mapping[..., 0]), np.zeros((y1 - y0, x1 - x0), np.float32)
            cover[found] = _sample(np.asarray(page.getchannel('A'), np.float32)[..., None], mapping[found])[..., 0] / 255
            known[key] = (y0, y1, x0, x1), cover
        (y0, y1, x0, x1), cover = known[key]
        over = over.copy()
        over[y0:y1, x0:x1] = 1 - (1 - over[y0:y1, x0:x1]) * (1 - cover)
    return out[::-1]


def _bake_show(page: Image.Image, attachment: dict, show: np.ndarray, frame: dict, pma: bool) -> Image.Image:
    """`page` with the texels `attachment` draws scaled in alpha by `show` (canvas factor 0..1) where they land."""
    from .composite import _sample, _tri_map
    mapping = _tri_map(_on_page(attachment, page.size), _on_canvas(attachment, frame), attachment['triangles'], page.size)
    found = np.isfinite(mapping[..., 0])
    factor = np.ones((page.height, page.width), np.float32)
    factor[found] = _sample(np.asarray(show, np.float32)[..., None], mapping[found])[..., 0]
    arr = np.asarray(page.convert('RGBA'), np.float32).copy()
    arr[..., 3] *= factor
    if pma:
        arr[..., :3] *= factor[..., None]
    return Image.fromarray(np.uint8(np.rint(np.clip(arr, 0, 255))), 'RGBA')


@dataclass
class Carried:
    """The official halo, ready to pack (crops, masks) and to merge into a built skeleton."""
    crops: dict[str, tuple[Image.Image, tuple[int, int, int, int]]]
    masks: dict[str, np.ndarray]
    slots: list[str]                               # our slot names, in official draw order
    bones: list[dict]
    behind: list[dict]
    front: list[dict]
    attachments: dict[str, dict]
    animations: dict[str, dict]
    report: dict = field(default_factory=dict)
    add: set[str] = field(default_factory=set)      # animations the build lacks that the carried keys create
    stands: str | None = None                       # the expression drawn anew whose official face the setup pose shows

    def redraw(self, drawn: dict[str, str]) -> None:
        """Make room for the expressions drawn anew: number -> the official expression it was drawn on.

        In animation NN the parts stand as that official expression starts, and stay so: the picture drawn over them
        does not follow the official breath. The blink keeps its keys, for the one of its two expressions that stays:
        the picture of the other covers all it moves. An attachment nothing shows any more leaves the pages.
        """
        missing = sorted(set(drawn) - set(self.animations))
        if missing:
            raise CarryError(f'the official portrait has no animation for the expressions {missing}')
        official = self.animations
        setup = {s['name']: s.get('attachment') for s in (*self.behind, *self.front)}

        def start(name):
            slots = (_held(official.get(name)) or {}).get('slots', {})
            return {**setup, **{slot: t['attachment'][0].get('name') for slot, t in slots.items() if t.get('attachment')}}
        # the blink's own name is that of 01: it is the one shown where both are drawn anew
        self.stands = next((n for n in reversed(BLINKING) if n in drawn and start(n) == setup), None)
        self.animations = {name: (_held(official.get(drawn[name])) or {}) if name in drawn else parts
                           for name, parts in official.items()}
        shown = set(setup.items())
        for parts in self.animations.values():
            for slot, timelines in parts.get('slots', {}).items():
                shown |= {(slot, key.get('name')) for key in timelines.get('attachment', [])}
        for slot, own in self.attachments.items():
            kept = {name for name in own if (slot, name) in shown}
            kept |= {own[name].get('parent') for name in kept}                    # a linked mesh needs its mesh
            self.attachments[slot] = {name: att for name, att in own.items() if name in kept}
        for parts in self.animations.values():
            for key in ('attachments', 'deform'):          # a key on an attachment that is gone stops the runtime
                for slot, own in parts.get(key, {}).items():
                    parts[key][slot] = {name: t for name, t in own.items() if name in self.attachments.get(slot, {})}
        used = {att.get('path', name) for own in self.attachments.values() for name, att in own.items()}
        self.crops = {name: crop for name, crop in self.crops.items() if name in used}
        self.masks = {name: mask for name, mask in self.masks.items() if name in used}

    def merge(self, skeleton: dict, above: frozenset[str] = frozenset()) -> dict:
        """Put the carried parts into `skeleton`; its own slots named in `above` are drawn over all of them."""
        begin = len(skeleton['bones'])
        skeleton['bones'] += copy.deepcopy(self.bones)
        own = [s for s in skeleton['slots'] if s['name'] not in above]
        over = [s for s in skeleton['slots'] if s['name'] in above]
        skeleton['slots'] = copy.deepcopy(self.behind) + own + copy.deepcopy(self.front) + over
        skin = next(s for s in skeleton['skins'] if s['name'] == 'default')
        attachments = copy.deepcopy(self.attachments)
        for own in attachments.values():
            for att in own.values():
                _rebind(att, lambda i: begin + i)
        skin['attachments'].update(attachments)
        for name, parts in self.animations.items():
            if name not in skeleton['animations']:
                if name not in self.add:
                    continue                         # only the animations the build has (the game's contract)
                skeleton['animations'][name] = {}
            anim = skeleton['animations'][name]
            for key in ('bones', 'slots'):
                if parts.get(key):
                    anim.setdefault(key, {}).update(copy.deepcopy(parts[key]))
            for key in ('attachments', 'deform'):          # a skeleton names its deform keys either way
                if parts.get(key):
                    anim.setdefault(key, {}).setdefault('default', {}).update(copy.deepcopy(parts[key]))
        return stamp(skeleton)


def _weights(attachment: dict) -> list[int]:
    """Where the vertices of a weighted mesh name a bone by its number; nothing for one that hangs from its slot's bone."""
    vertices, uvs = attachment.get('vertices'), attachment.get('uvs')
    if attachment.get('type') != 'mesh' or not vertices or not uvs or len(vertices) == len(uvs):
        return []
    at, out = 0, []
    while at < len(vertices):
        count = int(vertices[at])
        out += range(at + 1, at + 1 + 4 * count, 4)
        at += 1 + 4 * count
    return out


def _bound(attachment: dict) -> set[int]:
    return {int(attachment['vertices'][at]) for at in _weights(attachment)}


def _rebind(attachment: dict, number) -> None:
    for at in _weights(attachment):
        attachment['vertices'][at] = number(int(attachment['vertices'][at]))


def _held(timelines):
    """Timelines, nested as a skeleton nests them, each held at its start: its first key alone, without the curve.

    A timeline that starts at the setup pose (an empty first key, or a first key that comes later) is left out; None
    when nothing is left.
    """
    if isinstance(timelines, list):
        first = timelines[0] if timelines else {}
        start = {k: v for k, v in first.items() if k not in ('time', 'curve')}
        return [start] if start and not first.get('time') else None
    if not isinstance(timelines, dict):
        return None
    kept = {name: _held(inner) for name, inner in timelines.items()}
    return {name: inner for name, inner in kept.items() if inner} or None


def show_drawn(skeleton: dict, slot: str, drawn: dict[str, str], stands: str | None = None) -> dict:
    """Key the slot of the expressions drawn anew (an attachment per number): each shows in its own animation alone, and
    through the blink where that plays in it. `stands`: the one the setup pose shows, None for the official face."""
    if stands:
        next(s for s in skeleton['slots'] if s['name'] == slot)['attachment'] = stands
    for name, anim in skeleton['animations'].items():
        if name in drawn:
            # held for the length an expression has
            keys = [{'name': name}, {'time': CONVENTIONS['loop'], 'name': name}]
        elif OTHER_FACE.match(name) or (name == BLINK and not any(number in drawn for number in BLINKING)):
            keys = [{'name': None}]
        else:
            continue
        anim.setdefault('slots', {})[slot] = {'attachment': keys}
    return stamp(skeleton)


def show_closed(skeleton: dict, closed: dict[str, str], stands: str | None = None) -> dict:
    """Let the blink close the eyes of the expressions drawn anew. `closed`: number -> the slot of its closed eyes.

    The blink shows all of them, whatever expression it plays over; each slot is clear in every expression but its own.
    `stands`: the one the setup pose shows, whose closed eyes are seen where the blink plays without an expression.
    """
    slots = {s['name']: s for s in skeleton['slots']}
    begin, end = CONVENTIONS['blink']['closed']
    for number, slot in closed.items():
        if number != stands:
            slots[slot]['color'] = CLEAR
        picture = next(iter(next(s for s in skeleton['skins'] if s['name'] == 'default')['attachments'][slot]))
        for name, anim in skeleton['animations'].items():
            if OTHER_FACE.match(name):
                keys = {'rgba': [{'color': SEEN if name == number else CLEAR}]}
            elif name == BLINK:
                keys = {'attachment': [{'name': None}, {'time': begin, 'name': picture}, {'time': end, 'name': None}]}
            else:
                continue
            anim.setdefault('slots', {})[slot] = keys
    return stamp(skeleton)


def _is_halo(slot: str, bone: str | None) -> bool:
    return bool(HALO.search(slot) or HALO.search(bone or ''))


def _halo_sides(ref, others: frozenset[str], data: dict) -> tuple[set[str], dict[str, np.ndarray]]:
    """How the halo lies among what the official base pose shows: the slots of it that go behind the new art, and, for
    those with one part under them and another over them, how much of them shows (0..1, on the canvas of `data`).

    others: halo slots this does not look at."""
    from .composite import compose_alpha
    base = ref.poses['base']
    parts = [a for a in base['attachments'] if a['slot'] not in others]
    halo = [_is_halo(a['slot'], a.get('bone')) for a in parts]
    rest = [a for a, own in zip(parts, halo) if not own]
    w, h = data['canvas']['width'], data['canvas']['height']
    (ox, oy), unit = data['frame']['origin'], data['frame'].get('scale', 1.)

    def alpha(attachments):
        out = np.zeros((h, w), np.float32)
        found = compose_alpha(base, ref.pages, attachments=attachments, textures=ref.textures,
                              frame=(-ox * unit, (oy - h) * unit, (w - ox) * unit, oy * unit),
                              density=1 / unit / base.get('textureDensity', 1.)) if attachments else None
        if found:
            (x0, y0, x1, y1), drawn = found
            out[y0:y1, x0:x1] = drawn[:h - y0, :w - x0]
        return out
    behind, show, known, below = set(), {}, {}, 0
    for a, own in zip(parts, halo):
        if not own:
            below += 1
            continue
        if below in (0, len(rest)):
            if not below:
                behind.add(a['slot'])
            continue
        if below not in known:
            known[below] = alpha(rest[:below]), alpha(rest[below:])
        under, over = known[below]
        mine = alpha([a])
        on, off = (float((mine * part).sum()) > TOUCHES * float(mine.sum()) for part in (under, over))
        if on and off:
            show[a['slot']] = 1 - over
        elif off or not on and over.sum() > under.sum():
            behind.add(a['slot'])
    return behind, show


def carry_halo(data: dict, reference_folder: Path, converter: Path | None, scratch: Path,
               reserved: dict[str, set[str]], others: frozenset[str] = frozenset()) -> Carried | None:
    """The target's official halo for the project `data` (frame and bones resolved), or None when it has none.

    reserved: the build's own 'bones', 'slots' and 'regions' names; carried names are renamed around them.
    others: halo slots that come with another figure's parts (`carry_parts`).
    """
    from .reference import load_reference
    setting = halo_setting(data)
    if setting is None:
        return None
    behind, show = _halo_sides(load_reference(reference_folder, data['target']['core']), others, data)
    return carry(data, reference_folder, converter, scratch, reserved, setting=setting, show=show, under=behind,
                 select=lambda slots: [s for s in slots if _is_halo(s['name'], s.get('bone')) and s['name'] not in others])


IDENTITY = {'offset': [0., 0.], 'scale': 1., 'rotate': 0.}


def carry(data: dict, reference_folder: Path, converter: Path | None, scratch: Path, reserved: dict[str, set[str]], *,
          select, setting: dict, create: bool = False, show: dict[str, np.ndarray] | None = None,
          tint: tuple[Tint, set[str]] | None = None, tight: frozenset[str] = frozenset(),
          under: set[str] = frozenset()) -> Carried | None:
    """Official slots for the project `data`, carried whole (bones, attachments, pixels, keys), or None when none match.

    select: the official slots (skeleton JSON dicts, draw order) to carry.
    setting: the driver's offset, scale and rotation of the carried top bones (`IDENTITY` for none).
    create: the animations that key the carried slots and the build lacks are added (the face group's 00..NN, 99 and
        Eye_Close_01); otherwise only the animations the build has take the keys.
    show: official slot name -> (height, width) factor 0..1 on the build's canvas; the slot's texels are drawn
        that much (0 hides them): where the official slots above it cover it, or where the edit changed the picture.
    under: official slots that go behind the new art, as those drawn before every other official slot do.
    tight: official slots whose meshes leave much of their regions clear (whole figures): what lies outside these meshes
        is free for other regions on the page.
    tint: new colours on the build's canvas, and the official slots that take them, in each of their expressions.
    """
    from .derive import _grow
    from .mesh import rasterize
    from .reference import load_reference
    core = data['target']['core']
    skel, skel_file = official_skeleton(reference_folder, core, converter, scratch)
    atlas_file = reference_folder / f'{core}.atlas'
    atlas = remap.parse_atlas(atlas_file.read_text(encoding='utf-8'), atlas_file.name)
    ref = load_reference(reference_folder, core)
    pages = {remap.texture_key(name): image for name, image in ref.pages.items()}
    official_bones = {b['name']: b for b in skel.get('bones', [])}
    slots = skel.get('slots', [])
    halo = select(slots)
    if not halo:
        return None
    others = [i for i, s in enumerate(slots) if s not in halo]
    first_other = min(others) if others else len(slots)
    # the body bone: the one most non-halo slots hang from (the carried face group and glow hang from it too)
    body_bone = Counter(s.get('bone') for s in slots
                        if not _is_halo(s['name'], s.get('bone'))).most_common(1)
    body_bone = body_bone[0][0] if body_bone else None

    # the bones the halo slots hang from, with their halo ancestors, parents first
    carried = set()
    for s in halo:
        b = s['bone']
        carried.add(b)
        parent = official_bones[b].get('parent')
        while parent and HALO.search(parent) and parent not in carried:
            carried.add(parent)
            parent = official_bones[parent].get('parent')
    skins = skel.get('skins', [])
    skin = next((s for s in skins if s.get('name') == 'default'), skins[0] if skins else {'attachments': {}})
    # and those that pull the vertices of their meshes
    for s in halo:
        for att in (skin.get('attachments', {}).get(s['name']) or {}).values():
            carried |= {skel['bones'][i]['name'] for i in _bound(att)}
    order = [b['name'] for b in skel['bones'] if b['name'] in carried]
    taken = {kind: set(reserved.get(kind, ())) for kind in ('bones', 'slots', 'regions')}
    def rename(kind: str, name: str) -> str:
        new = name if name not in taken[kind] else f'official_{name}'
        while new in taken[kind]:
            new = f'official_{new}'
        taken[kind].add(new)
        return new
    bone_names = {b: rename('bones', b) for b in order}

    def ancestors(name):
        out, p = [], official_bones[name].get('parent')
        while p:
            out.append(p)
            p = official_bones[p].get('parent')
        return out
    ours = bone_world(data)
    body = next((l['bone'] for l in data['layers'] if l['role'] == 'body'), 'root')
    world = world_bones(atlas_file, skel_file)
    bones, tops = [], {}
    for name in order:
        # a skin-only bone would stay inactive: the build's one skin lists no bones
        entry = {k: v for k, v in official_bones[name].items() if k not in ('shearX', 'shearY', 'skin')}
        entry['name'] = bone_names[name]
        parent = official_bones[name].get('parent')
        if parent in carried:
            entry['parent'] = bone_names[parent]
        else:
            hang = body if body_bone and (name == body_bone or body_bone in ancestors(name)) else 'root'
            entry['parent'] = hang
            for k in ('x', 'y', 'rotation', 'scaleX', 'scaleY'):
                entry.pop(k, None)
            entry.update({k: v for k, v in _local(world[name], ours[hang], setting).items()
                          if v != (1 if k.startswith('scale') else 0)})
            tops[entry['name']] = {'official': name, 'parent': hang, 'world': [round(world[name]['x'], 3),
                                                                             round(world[name]['y'], 3)]}
        bones.append(entry)

    slot_names = {s['name']: rename('slots', s['name']) for s in halo}
    behind, front = [], []
    for i, s in enumerate(slots):
        if s not in halo:
            continue
        entry = {**s, 'name': slot_names[s['name']], 'bone': bone_names[s['bone']]}
        (behind if i < first_other or s['name'] in under else front).append(entry)

    regions: dict[str, str] = {}                     # official region name -> our atlas region name
    attachments = {}
    for s in halo:
        for att_name, att in (skin.get('attachments', {}).get(s['name']) or {}).items():
            att = copy.deepcopy(att)
            kind = att.get('type', 'region')
            if kind in REGION_TYPES:
                if 'sequence' in att:
                    raise CarryError(f'attachment {att_name} of a carried slot uses a sequence: not supported')
                region = att.get('path', att_name)
                if region not in regions:
                    regions[region] = rename('regions', region)
                if regions[region] != att_name:
                    att['path'] = regions[region]
                else:
                    att.pop('path', None)
            _rebind(att, lambda i: order.index(skel['bones'][i]['name']))    # `merge` knows where these bones begin
            attachments.setdefault(slot_names[s['name']], {})[att_name] = att

    # texels of a slot with a `show` factor: the factor sampled where the attachment draws them, baked into the page
    # copy the region is cut from (the cached reference pages stay as they were)
    hidden: dict[str, list[tuple[str, dict]]] = {}
    for s in halo:
        if show and s['name'] in show:
            for a in ref.poses['base']['attachments']:
                if a['slot'] == s['name']:
                    hidden.setdefault(a['region']['page'], []).append((s['name'], a))
    # and the texels of the slots that take new colours, where nothing lies over them
    tinted: dict[str, list[tuple[dict, np.ndarray]]] = {}
    if tint:
        size, known = tint[0].steps[0][0].shape[::-1], {}
        for pose in ref.poses.values():
            own = [a for a in pose['attachments'] if a['slot'] in tint[1]]
            for a, above in zip(own, _above(own, pages, data['frame'], size, known)):
                tinted.setdefault(a['region']['page'], []).append((a, above))
    def shown_pages(region):
        if region.page in baked or (region.page not in hidden and region.page not in tinted):
            return pages
        baked[region.page] = True
        key = remap.texture_key(region.page)
        pma = next((p.get('pma', False) for p in ref.poses['base']['pages'] if p['name'] == region.page), False)
        if region.page in tinted:
            pages[key] = _bake_tint(pages[key], tinted[region.page], tint[0], data['frame'], pma)
        for slot_name, a in hidden.get(region.page, []):
            pages[key] = _bake_show(pages[key], a, show[slot_name], data['frame'], pma)
        return pages
    baked: dict[str, bool] = {}
    # region pixels at the build's texel density (canvas pixels per world unit), before the pack's density
    density = (1. / data['frame'].get('scale', 1.)) / ref.poses['base'].get('textureDensity', 1.)
    crops, masks, region_report = {}, {}, {}
    drawn_by: dict[str, list[tuple[str, dict]]] = {}
    for s in halo:
        for att_name, att in (skin.get('attachments', {}).get(s['name']) or {}).items():
            drawn_by.setdefault(att.get('path', att_name), []).append((s['name'], att))
    for official_name, name in regions.items():
        found = [r for r in atlas.regions.values() if r.name == official_name and r.index == -1]
        if not found:
            raise CarryError(f'region {official_name} is not in {atlas_file.name}')
        image = region_image(atlas, found[0], shown_pages(found[0]))
        size = (max(1, round(image.width * density)), max(1, round(image.height * density)))
        if size != image.size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        crops[name] = (image, (0, 0, *size))
        masks[name] = np.ones((size[1], size[0]), bool)   # attachments map the whole region
        meshes = drawn_by.get(official_name)
        if meshes and all(slot in tight and att.get('type') == 'mesh' for slot, att in meshes):
            corners = [np.asarray(att['uvs'], np.float64).reshape(-1, 2) * size for _, att in meshes]
            masks[name] = _grow(rasterize([uv[t] for uv, (_, att) in zip(corners, meshes)
                                           for t in np.asarray(att['triangles']).reshape(-1, 3)], (size[1], size[0])), 2)
        region_report[name] = {'official': official_name, 'size': list(size)}

    animations = {}
    official_anims = skel.get('animations', {})
    for anim_name, anim in official_anims.items():
        parts = {}
        moved = {bone_names[b]: copy.deepcopy(t) for b, t in (anim.get('bones') or {}).items()
                 if b in carried and b != body_bone}
        if moved:
            parts['bones'] = moved
        keyed = {slot_names[s]: copy.deepcopy(t) for s, t in (anim.get('slots') or {}).items() if s in slot_names}
        if keyed:
            parts['slots'] = keyed
        for key in ('attachments', 'deform'):
            deform = {}
            for skin_name, by_slot in (anim.get(key) or {}).items():
                if skin_name != skin.get('name', 'default'):
                    continue
                for s, t in by_slot.items():
                    if s in slot_names:
                        deform[slot_names[s]] = copy.deepcopy(t)
            if deform:
                parts[key] = deform
        # an expression without keys (it shows the setup pose) is still one the game plays by its number
        if parts or (create and (OTHER_FACE.match(anim_name) or ANY_BLINK.match(anim_name))):
            animations[anim_name] = parts
    report = {'from': core, 'skeleton': skel_file.name, 'setting': setting, 'bones': tops,
              'slots': {'behind': [s['name'] for s in behind], 'front': [s['name'] for s in front]},
              'regions': region_report, 'animations': sorted(animations)}
    return Carried(crops, masks, [slot_names[s['name']] for s in halo], bones, behind, front, attachments,
                   animations, report, add=set(animations) if create else set())




def hold_face(skeleton: dict, names, face: tuple[float, float, float, float] | None = None) -> dict:
    """Give a portrait whose picture is its only face the expressions and the blink among the official animation `names`:
    each holds the picture as it is, for the length it usually has. `face`: where the official face is (world left,
    bottom, right, top), and so the new one; as no slot tells it, an inert bone does, as long as the face is wide."""
    slot = next(s for s in skeleton['slots'] if s.get('attachment'))
    for name in names:
        if ANY_BLINK.match(name) or OTHER_FACE.match(name):
            end = CONVENTIONS['blink']['duration'] if ANY_BLINK.match(name) else CONVENTIONS['loop']
            keys = [{'name': slot['attachment']}, {'time': end, 'name': slot['attachment']}]
            skeleton['animations'][name] = {'slots': {slot['name']: {'attachment': keys}}}
    if face:
        root, (left, bottom, right, top) = skeleton['bones'][0], face
        skeleton['bones'].append({'name': FACE_BONE, 'parent': root['name'], 'x': round((left + right) / 2 - root.get('x', 0), 2),
                                  'y': round((bottom + top) / 2 - root.get('y', 0), 2), 'length': round(right - left, 2)})
    return stamp(skeleton)


PLAN = 'official.json'


def glow_slots(skel: dict, face=()) -> list[str]:
    """The glow slots of an official skeleton (JSON). `face`: the face group's slot names.

    The rule: a Normal-blend slot that is not a halo slot, is drawn below the face group and whose colour (`rgba` or
    `alpha`) Idle_01 keys. The portrait pulses such a slot (a small light, alpha 0.42 -> 1 -> 0.42 over the 3.333 s
    loop); the still bakes it at its setup colour, so an edit that left its pixels alone gets it back as a slot with
    the official keys, drawn above the new body and hidden where official slots above it cover it.
    """
    slots = skel.get('slots', [])
    keyed = (skel.get('animations', {}).get('Idle_01', {}) or {}).get('slots', {}) or {}
    first = min((i for i, s in enumerate(slots) if s['name'] in face), default=len(slots))
    return [s['name'] for i, s in enumerate(slots)
            if i < first and any(k in (keyed.get(s['name']) or {}) for k in ('rgba', 'alpha'))
            and not _is_halo(s['name'], s.get('bone'))
            and str(s.get('blend', 'normal')).lower() == 'normal']


def read_plan(folder: Path) -> dict | None:
    """`official.json` of an images project (what `edit.adopt` hands the build), None when there is none."""
    path = Path(folder) / PLAN
    if not path.is_file():
        return None
    try:
        plan = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise CarryError(f'cannot read {PLAN}: {e}') from e
    return plan if isinstance(plan, dict) else None


def carry_parts(data: dict, reference_folder: Path, converter: Path | None, scratch: Path,
                reserved: dict[str, set[str]], plan: dict, folder: Path) -> Carried | None:
    """The face group and the glow `plan` (`official.json`) leaves to the official portrait, or None for neither."""
    names = list(plan.get('face') or []) + list((plan.get('glow') or {}).get('slots') or [])
    # what the second set of expressions shows over the face
    names += (plan.get('second') or {}).get('slots') or []
    if not names:
        return None
    show, tint = {}, None
    size = (data['canvas']['width'], data['canvas']['height'])
    if plan.get('face') and plan.get('tint'):
        try:
            tint = read_tint([(Path(folder) / step['mask'], step['table']) for step in plan['tint']], size)
        except (KeyError, TypeError) as e:
            raise CarryError(f'cannot read the recoloured hair of {PLAN}: {e}') from e
    glow = plan.get('glow') or {}
    if glow.get('slots'):
        try:
            with Image.open(Path(folder) / glow['show']) as im:
                mask = im.convert('L')
        except (OSError, KeyError) as e:
            raise CarryError(f'cannot read the glow mask of {PLAN}: {e}') from e
        if mask.size != size:
            mask = mask.resize(size, Image.Resampling.BILINEAR)
        factor = np.asarray(mask, np.float32) / 255
        show = {s: factor for s in glow['slots']}
    return carry(data, reference_folder, converter, scratch, reserved, setting=IDENTITY,
                 select=lambda slots: [s for s in slots if s['name'] in names], create=bool(plan.get('face')),
                 show=show, tint=tint and (tint, set(plan['face'])),
                 tight=frozenset((plan.get('second') or {}).get('slots') or ()))
