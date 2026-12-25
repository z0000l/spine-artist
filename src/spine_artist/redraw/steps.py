"""The steps of a redraw as files, for a driver that runs the drawing model between them.

``plan``    the parts of the picture, from the top down
``show``    what the model draws a part from; the driver has it drawn
``lay``     the drawing back in place and joined to the parts before it
``finish``  the whole picture, in its old colours
``faces``   every expression on the redrawn head"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..edit import EditError, still_ground
from . import colours, faces as heads, join, split
from .pixels import as_image, cut, load

PLAN, DONE = 'plan.json', 'done.npy'


def _ground(official: Path) -> np.ndarray:
    ground = still_ground(official)
    if ground is None:
        raise EditError(f'{official} records no key colour the still was laid on: run `official` again')
    return np.asarray(ground, np.float32)


def _cover(official: Path, size: tuple[int, int]) -> np.ndarray | None:
    """Where the face slots cover (bool), None for a portrait without any."""
    path = official / 'face-cover.png'
    if not path.is_file():
        return None
    with Image.open(path) as file:
        cover = np.asarray(file.convert('L')) > 0
    if cover.shape != size:
        raise EditError(f'the face cover is {cover.shape[1]}x{cover.shape[0]}, the picture {size[1]}x{size[0]}')
    return cover if cover.any() else None


def _read(folder: Path, part: int | None = None):
    plan = json.loads((folder / PLAN).read_text(encoding='utf-8'))
    ground, boxes = np.asarray(plan['ground'], np.float32), [tuple(p['box']) for p in plan['parts']]
    if part is not None and not 0 <= part < len(boxes):
        raise EditError(f'there is no part {part}: the plan has {len(boxes)}')
    return load(plan['picture']), ground, boxes


def _done(folder: Path, part: int) -> np.ndarray:
    """The picture with the parts before `part` redrawn."""
    try:
        return np.load(folder / f'{part - 1}-{DONE}')
    except OSError as error:
        raise EditError(f'part {part - 1} is not laid yet') from error


def plan(official: Path, picture: Path, out: Path) -> dict:
    ground, old = _ground(official), load(picture)
    cover = _cover(official, old.shape[:2])
    face = None
    if cover is not None:
        ys, xs = np.nonzero(cover)
        face = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    boxes = split.split(old, ground, face)
    if not boxes:
        raise EditError('the picture cannot be split into parts to redraw')
    parts = []
    for box in boxes:
        width, height = split.drawn_size(box)
        whole = face is None or box[1] <= face[1] and face[3] <= box[3]
        parts.append({'box': list(box), 'width': width, 'height': height, 'face': whole})
    out.mkdir(parents=True, exist_ok=True)
    report = {'picture': str(Path(picture).absolute()), 'ground': [int(v) for v in ground], 'parts': parts}
    (out / PLAN).write_text(json.dumps(report) + '\n', encoding='utf-8', newline='\n')
    return report


def show(folder: Path, part: int) -> dict:
    old, _, boxes = _read(folder, part)
    box = boxes[part]
    view = as_image(cut(old, box) if part == 0 else join.next_view(old, _done(folder, part), box))
    size = split.drawn_size(box)
    if view.size != size:
        view = view.resize(size, Image.Resampling.LANCZOS)
    path = (folder / f'part-{part}.png').absolute()
    view.save(path)
    return {'path': str(path), 'width': size[0], 'height': size[1]}


def lay(folder: Path, part: int, drawing: Path) -> dict:
    old, ground, boxes = _read(folder, part)
    box = boxes[part]
    new = join.lay(cut(old, box), load(drawing, (box[2] - box[0], box[3] - box[1])), ground)
    if part == 0:
        done = old.copy()
        done[box[1]:box[3], box[0]:box[2]] = new
    else:
        done = _done(folder, part)
        done = join.joined(old, done, join.matched(old, done, new, box, ground), box, ground)
        (folder / f'{part - 1}-{DONE}').unlink()
    np.save(folder / f'{part}-{DONE}', done.astype(np.float32))
    return {'part': part, 'left': len(boxes) - part - 1}


def finish(folder: Path, out: Path) -> dict:
    old, ground, boxes = _read(folder)
    done = colours.own_colours(old, _done(folder, len(boxes)), ground)
    as_image(done).save(out)
    return {'path': str(Path(out).absolute())}


def faces(official: Path, before: Path, after: Path, looks: dict[str, Path], at: tuple[int, int], out: Path,
          over: Path | None = None) -> dict:
    """Write `out`/NN.png, as `adopt --drawn NN:00=` takes them: `00`, the redrawn picture's own face, and each of `looks`.

    looks: number -> what the expression shows over the picture `before` (RGBA), its left top corner `at`.
    over: a mask of the still's size (white: yes) of what the picture shows in front of the face, in every expression."""
    ground, old, new = _ground(official), load(before), load(after)
    if old.shape != new.shape:
        raise EditError(f'the redrawn picture is {new.shape[1]}x{new.shape[0]}, the old one {old.shape[1]}x{old.shape[0]}')
    cover = _cover(official, old.shape[:2])
    if cover is None:
        raise EditError('the portrait has no face slots')
    front = None
    if over is not None:
        with Image.open(over) as file:
            front = Image.fromarray(np.uint8(np.asarray(file.convert('L')) > 127) * 255)
        if front.size != old.shape[1::-1]:
            raise EditError(f'the mask is {front.width}x{front.height}, the picture {old.shape[1]}x{old.shape[0]}')
    box = heads.around(cover)
    was, now, where = cut(old, box), cut(new, box), cut(cover, box)
    shown = as_image(old)
    out.mkdir(parents=True, exist_ok=True)

    def write(picture: np.ndarray, number: str) -> None:
        whole = Image.new('RGBA', shown.size)
        whole.paste(heads.kept(picture, where, ground), box[:2])
        whole.save(out / f'{number}.png')

    write(now, '00')
    for number, look in sorted(looks.items()):
        face = shown.copy()
        with Image.open(look) as file:
            layer = file.convert('RGBA')
        face.paste(layer.convert('RGB'), at, layer.getchannel('A'))
        if front is not None:
            face = Image.composite(shown, face, front)
        write(heads.on_new_head(was, now, np.asarray(face.crop(box), np.float32)), number)
    return {'faces': ['00', *sorted(looks)]}
