"""The second set of expressions some portraits have (`S2_01`...), with its own blink (`Eye_Close_S2_01`).

It shows the same figure another way: a mask taken off, glasses put on, other clothes, a hat gone, a second person in
its place. So it switches slots the numbered expressions leave alone, some of them parts of the body the edit redrew.

`render` (from `edit.official`) sorts the slots by what an edit does to them:

  slots    hidden in the base pose and drawn over the face: they are carried whole, as the face group is
  states   what the rest shows, one picture for each way it looks in the set, without the face group and those slots

`adopt` lays each state on the edited picture: the official pixels where the set looks other than the base pose, the
edit everywhere else. A state is a patch over the body. What it takes away (a hat) is cut out of the body and lies over
the hole as a picture of its own, the `rest`, which the first set shows; where a state takes most of the body away, it
is a whole body that takes its place. Where the edit changed the face and nothing of the official one is carried,
the same is done with the whole poses, and each expression of a state is a patch over the state's first one.

`show` keys the pictures in the animations of the built skeleton.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .project import CONVENTIONS
from .skeleton import attachment_name, stamp

EXPRESSION = re.compile(r'^(S\d+)_\d{2}$')
BLINK = re.compile(r'^Eye_Close_(S\d+)_\d+$')
FILE = re.compile(r'^(rest|body_\d+|S\d+_\d{2}|closed_S\d+)$')
FOLDER = 'second'
ROLE = 'second'
# an expression picture differs from another where a channel does by more (0..255)
DIFF = 4
# a set may draw the same body from another texture, its lines a hair beside: it looks other than the base pose only
# where a channel leaves the range of the pixels next to it by more than this, on more pixels than a speck has
OTHER, SPECK = 12, 40
# a state takes something away where it is clearer than the base pose by more, on more pixels than an outline leaves
GONE, GONE_PIXELS = 48, 150
# a state that takes more of the figure away than this is a body of its own
MOST = .3
HOLE = 'hole.png'


def render(ref, frame, out: Path, face: set[str], glow: set[str], keep, under, *, cache, save) -> dict:
    """Write what `adopt` needs of the second set into `out`; returns renders.json's `second`, empty without a set.

    face, glow: the slots of the two carried groups. keep: tells which attachments the renders draw. under: what the
    base pose draws and its picture, which the others are composed over. save: writes a picture."""
    from .composite import attachment_key, compose_over

    names = [n for n in ref.poses if EXPRESSION.match(n)]
    if not names:
        return {}
    base = ref.poses['base']
    order = list(base.get('slotAttachments', {}))
    first = min((order.index(s) for s in face if s in order), default=len(order))
    slots = [s for s in order[first + 1:] if s not in face and base['slotAttachments'][s] is None
             and any(ref.poses[n]['slotAttachments'].get(s) is not None for n in names)]
    apart = {*face, *slots}

    def rest(name, without):
        return [a for a in ref.poses[name]['attachments'] if keep(a) and a['slot'] not in without]

    def picture(name, file):
        attachments = rest(name, apart | glow)
        if not attachments:
            return None
        # (a state may have parts of another texture density: its picture keeps the size of the base pose)
        geometry = {**ref.poses[name], 'attachments': attachments, 'textureDensity': base.get('textureDensity', 1.)}
        save(Image.fromarray(compose_over(geometry, ref.pages, cache, *under)[0]), out / file)
        return file

    def look(name):
        return tuple(attachment_key(a) for a in rest(name, apart))
    known, states, poses = {look('base'): None}, [], {}
    for name in names:
        key = look(name)
        if key not in known:
            known[key] = len(states)
            states.append(picture(name, f'second-{len(states)}.png'))
        poses[name] = known[key]
    return {'slots': slots, 'base': picture('base', 'second-base.png'), 'states': states, 'poses': poses,
            'blinks': [n for n in ref.animations if BLINK.match(n)]}


def _other(a: np.ndarray, b: np.ndarray, ground) -> np.ndarray:
    """Where the picture `a` shows something other than `b` does (RGBA 0..255), however the lines both have were sampled."""
    from .cutout import _label
    from .edit import _flat, _grow

    a, b = (np.dstack([_flat(x, ground), x[..., 3]]) for x in (a, b))

    def leaves(x, y):
        image = Image.fromarray(np.uint8(np.rint(np.clip(y, 0, 255))), 'RGBA')
        low, high = (np.asarray(image.filter(rank(3)), np.float32) for rank in (ImageFilter.MinFilter, ImageFilter.MaxFilter))
        return ((x > high + OTHER) | (x < low - OTHER)).any(-1)
    labels, _ = _label(leaves(a, b) | leaves(b, a))
    large = np.bincount(labels.ravel()) >= SPECK
    large[0] = False
    return _grow(large[labels], 2)


def adopt(official_dir: Path, project: Path, spec: dict, full: np.ndarray, base: np.ndarray, *, carried: bool, ground,
          tint=None, own: np.ndarray | None = None) -> dict:
    """Write the pictures of the second set into `project`; returns the `second` of its plan.

    full: the picture the body shows (RGBA 0..255), without the face where the official one is `carried`.
    base: the official base pose. own: where the body shows a face drawn anew (bool), which no other expression has.
    """
    from .edit import _flat, _grow, _open_image

    folder = project / FOLDER
    folder.mkdir(parents=True, exist_ok=True)

    def read(name):
        if name is None:
            return np.zeros_like(base)
        path = Path(official_dir) / name
        image = np.asarray(_open_image(path, 'RGBA', path), np.float32)
        return tint.on(image) if tint is not None else image

    def differs(a, b):
        return (np.abs(_flat(a, ground) - _flat(b, ground)).max(-1) > DIFF) | (np.abs(a[..., 3] - b[..., 3]) > DIFF)

    def file_of(name):
        if not carried:
            return f'{name}.png'
        state = spec['poses'][name]
        return spec['base'] if state is None else spec['states'][state]

    def write(name, picture, where=None):
        picture = np.uint8(np.rint(np.clip(picture, 0, 255)))
        if where is not None:
            picture = np.where(where[..., None], picture, np.uint8(0))
        if not picture[..., 3].any():
            return None
        Image.fromarray(picture, 'RGBA').save(folder / f'{name}.png')
        return name
    start = read(spec['base']) if carried else base
    names = sorted(spec['poses'], key=lambda n: (n.endswith('_99'), n))
    sets, stands = {}, {}
    for name in names:
        sets.setdefault(EXPRESSION.match(name).group(1), []).append(name)
        stands.setdefault(spec['poses'][name], name)         # the pose a state is taken from, never the closed one first
    # where the states look other than the base pose, and what they take away of it
    other = {state: _other(read(file_of(name)), start, ground) for state, name in stands.items() if state is not None}
    hole, whole, figure = np.zeros(base.shape[:2], bool), set(), max(1, int((start[..., 3] > GONE).sum()))
    for state, where in other.items():
        less = np.where(where, start[..., 3] - read(file_of(stands[state]))[..., 3], 0)
        gone = int((less > GONE).sum())
        if gone > MOST * figure:
            whole.add(state)
        elif gone > GONE_PIXELS:
            hole |= less > DIFF
    over = _grow(hole, 3) if hole.any() else hole
    if hole.any():
        write('rest', full, over)
        Image.fromarray(np.uint8(hole) * 255).save(folder / HOLE)
    first = {None: (start, {'body': None, 'whole': False})}
    if own is not None:
        # the face drawn anew stays with its own expression: under this set lies the edit with the official one
        first[None] = start, {'body': write('body_0', np.where(own[..., None], start, full), own | over), 'whole': False}
    poses = {}
    for name in names:
        state = spec['poses'][name]
        if state not in first:
            picture = read(file_of(name))
            where = other[state] if own is None else other[state] | own
            if carried and spec['states'][state] is None:
                shown = picture                              # nothing of the figure stays: nothing of the edit does
            else:
                shown = np.where(where[..., None], picture, full)
            body = write(f'body_{len(first)}', shown, None if state in whole else where | over)
            first[state] = picture, {'body': body, 'whole': state in whole}
        under, body = first[state]
        face = None
        if not carried and (state is None or stands[state] != name):
            picture = read(file_of(name))
            where = _grow(differs(picture, under), 3)
            if where.any():
                face = write(name, picture, where)
        poses[name] = {**body, 'face': face}
    # the blink shows the closed eyes over whatever expression of the set it plays in
    blinks = {}
    for blink in spec['blinks']:
        group = BLINK.match(blink).group(1)
        closed = f'{group}_99'
        blinks[blink] = None
        if closed in sets.get(group, ()):
            picture, where, seen = read(file_of(closed)), np.zeros(base.shape[:2], bool), set()
            for name in sets[group]:
                file = file_of(name)
                if file not in seen:
                    seen.add(file)
                    where |= differs(picture, read(file))
            if where.any():
                blinks[blink] = write(f'closed_{group}', picture, _grow(where, 3))
    return {'slots': list(spec['slots']) if carried else [], 'poses': poses, 'blinks': blinks,
            'hole': f'{FOLDER}/{HOLE}' if hole.any() else None}


def cut(folder: Path, second: dict, body: Image.Image) -> Image.Image:
    """The body's picture without what the second set takes away (`rest` shows it)."""
    if not second.get('hole'):
        return body
    with Image.open(Path(folder) / FOLDER / HOLE) as image:
        hole = image.convert('L')
    if hole.size != body.size:
        hole = hole.resize(body.size, Image.Resampling.NEAREST)
    pixels = np.asarray(body.convert('RGBA')).copy()
    pixels[np.asarray(hole) > 0, 3] = 0
    return Image.fromarray(pixels, 'RGBA')


def clear(project: Path) -> None:
    shutil.rmtree(Path(project) / FOLDER, ignore_errors=True)


def plan(project: Path, second: dict) -> None:
    """Add the second set to the plan of `project` (`official.json`)."""
    from .official import PLAN
    path = Path(project) / PLAN
    held = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    path.write_text(json.dumps({**held, 'second': second}, indent=1) + '\n', encoding='utf-8', newline='\n')


def layers(names, save) -> tuple[list[dict], list[dict]]:
    """The layers of the pictures `names` (of `FOLDER`): those over the body and those over the face."""
    made = [{'id': f'second_{name}', 'file': save(name), 'role': ROLE} for name in names]
    bodies = sorted((l for l in made if l['id'].startswith(('second_body_', 'second_rest'))), key=lambda l: l['id'] != 'second_rest')
    for l in bodies[:1]:
        l['shown'] = l['id'] == 'second_rest'                # the setup pose shows it too
    # the closed eyes last, over every expression
    rest = sorted((l for l in made if l not in bodies), key=lambda l: l['id'].startswith('second_closed_'))
    return bodies, rest


def show(skeleton: dict, project: dict, second: dict) -> dict:
    """Key the pictures of the second set: each in its own expressions, with what it takes the place of hidden."""
    pictures: dict[str, list[tuple[str, str]]] = {}
    under = {'body': [], 'face': []}
    for l in project['layers']:
        if l['role'] == ROLE:
            name = l.get('piece', {}).get('of', l['id']).removeprefix('second_')
            pictures.setdefault(name, []).append((l['slot'], attachment_name(l)))
        elif l['role'] in ('body', 'front'):
            under['body'].append((l['slot'], attachment_name(l)))
        elif l['role'] in ('features', 'eyeclose') and l['slot'] not in under['face']:
            under['face'].append(l['slot'])
    loop = CONVENTIONS['loop']
    whole = any(pose['whole'] for pose in second['poses'].values())

    def key(anim, slot, name):
        keys = [{'name': name}, {'time': loop, 'name': name}] if name else [{'name': None}]
        anim.setdefault('slots', {}).setdefault(slot, {})['attachment'] = keys
    animations = skeleton['animations']
    for name, anim in animations.items():
        pose = second['poses'].get(name)
        if pose is None and not re.match(r'^\d{2}$', name):
            continue
        shown = {pose['body'], pose['face']} if pose else set()
        if not pose or not (pose['body'] or pose['whole']):
            shown.add('rest')
        for picture, parts in pictures.items():
            for slot, attachment in parts:
                key(anim, slot, attachment if picture in shown else None)
        if whole:
            for slot, attachment in under['body']:
                key(anim, slot, None if pose and pose['whole'] else attachment)
        if pose:
            for slot in under['face']:
                key(anim, slot, None)
    begin, end = CONVENTIONS['blink']['closed']
    for name, picture in second['blinks'].items():
        for slot, attachment in pictures.get(picture, ()):
            animations[name].setdefault('slots', {})[slot] = {'attachment': [
                {'name': None}, {'time': begin, 'name': attachment}, {'time': end, 'name': None}]}
    return stamp(skeleton)
