"""The steps of a new pose as files, for a driver that runs the drawing model and the segmenter between them.

``arms``   the scene with a line round each arm, for an eye that has to say which one some words mean
``show``   what the model is shown for a small drawing; the driver has the segmenter look at the scene
``worn``   whether the old limb is bare, by its masks; the driver draws the new one and has the segmenter look at it
``judge``  whether that drawing is worth drawing large, and what the large one is made from; the driver draws again
``put``    the large drawing taken apart, bound to the rig and checked at every moment"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import check as checks
from . import judge as judging
from . import place as placing
from . import plan as planning
from . import show as showing
from ..pose import PoseError
from .binding import Moments
from .limb import LIMBS, Limb, limb, mirrored
from .masks import grow
from .scene import EMPTY as GREY
from .scene import Scene, as_image

SMALL = 736 ** 2            # how many pixels a small drawing has
PEOPLE = ('girl', 'face', 'hair')
WORDS = {'arm': ('arm', 'hand', 'sleeve', 'glove'), 'leg': ('leg', 'foot', 'stocking', 'shoe')}
UNLIKE = .03                # more of the still than this share of the new part unlike the drawing: it was put back wrongly
EMPTY = 60                  # px: a hole this large at any moment is one
KEPT = .93                  # a large drawing with less of the small one's limb than this made something else of a piece of it
STRAYS = 10                 # px a limb's edge may lie elsewhere in the large drawing


def _scene(rig: Path, still: Path, which: str, keep: Path | None, every: bool = False) -> tuple[Scene, Moments, Limb]:
    scene = Scene(rig, still, keep)
    moments = Moments(scene) if every else Moments(scene, 1, 1)
    return scene, moments, limb(scene, moments, which)


def _masks(folder: Path, place, size, wide=None) -> dict[str, np.ndarray]:
    """The segmenter's masks of a drawing of `place`, one ``<word>.png`` each, the size of the still.

    Args:
        wide: What the drawing holds when that is more than `place`.
    """
    found = {p.stem: placing.in_still(_part(Image.open(p), place, wide), place, size) for p in sorted(Path(folder).glob('*.png'))}
    if not found:
        raise PoseError(f'no masks in {folder}')
    return found


def _part(picture: Image.Image, place, wide=None) -> Image.Image:
    """The part of a drawing that shows `place`, when it was made on a canvas that holds more."""
    if not wide or tuple(wide) == tuple(place):
        return picture
    x, y = picture.width / (wide[2] - wide[0]), picture.height / (wide[3] - wide[1])
    return picture.crop((round((place[0] - wide[0]) * x), round((place[1] - wide[1]) * y),
                         round((place[2] - wide[0]) * x), round((place[3] - wide[1]) * y)))


def _drawing(file: Path, given: dict) -> Image.Image:
    picture = Image.open(file)
    if picture.size != tuple(given['size']):
        raise PoseError(f"{file} is {picture.size[0]} x {picture.size[1]}, not {given['size'][0]} x {given['size'][1]}")
    return picture


def _words(limb: Limb, worn) -> list[str]:
    return list(WORDS[limb.name[:3]]) + [w for w in worn if w not in WORDS[limb.name[:3]]]


def _grey(shares: np.ndarray) -> Image.Image:
    return Image.fromarray(np.uint8(np.rint(np.clip(shares, 0, 1) * 255)))


def _write(folder: Path, name: str, data: dict) -> dict:
    (folder / name).write_text(json.dumps(data), encoding='utf-8')
    return data


def arms(rig: Path, still: Path, out: Path, keep: Path | None = None) -> dict:
    """Writes ``arms.png``, the scene with a line round each arm it shows, and ``arms.json``: those arms by the rig's names,
    each with the colour of its line, whether it is her own ``left`` or ``right`` one and the side of the picture it is on.
    A scene that shows none gets no picture, but the reason (``why``)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scene, found, why = Scene(rig, still, keep), {}, []
    moments = Moments(scene, 1, 1)
    for name in ('arm_R', 'arm_L'):
        try:
            found[name] = limb(scene, moments, name)
        except PoseError as error:
            why.append(str(error))
    if not found:
        return _write(out, 'arms.json', {'arms': [], 'why': '; '.join(dict.fromkeys(why))})
    seen = {name: showing.shown(scene, one.slots) for name, one in found.items()}
    frames = np.array([showing.frame(scene, one, seen[name]) for name, one in found.items()])
    place = (*frames[:, :2].min(0).tolist(), *frames[:, 2:].max(0).tolist())
    picture, rows, swapped = scene.picture(), [], mirrored(scene, moments)
    for (name, colour), line in zip((('arm_R', 'red'), ('arm_L', 'blue')), (showing.RED, showing.BLUE)):
        if name in found:
            picture = showing.outlined(picture, seen[name], line)
            other = seen.get('arm_L' if name == 'arm_R' else 'arm_R')
            own = 'left' if (name == 'arm_L') != swapped else 'right'
            rows.append({'limb': name, 'line': colour, 'own': own, 'side': '' if other is None else showing.side(seen[name], other)})
    as_image(showing.cut(picture, place)).resize(showing.drawn_at(place, SMALL), Image.LANCZOS).save(out / 'arms.png')
    return _write(out, 'arms.json', {'arms': rows})


def show(rig: Path, still: Path, which: str, out: Path, keep: Path | None = None) -> dict:
    """Writes ``plain.png`` (the scene), ``before.png`` (the same with a red line round the old limb), ``garments.png``
    (what it wears), ``start.png`` (the scene without it: what is drawn on), ``free.png`` (how early each pixel of that is
    let go, white from the first step, black never), ``old.png`` (where the old limb shows) and ``show.json``: the limb's name,
    its side of the picture, whether the other one of its kind shows as well (``both``), the place in the still and the size
    to draw it at."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scene, moments, old = _scene(rig, still, which, keep)
    views = showing.views(scene, old)
    place = showing.frame(scene, old, views.old)
    size = showing.drawn_at(place, SMALL)
    for name, picture in (('plain', views.before), ('before', showing.outlined(views.before, views.old)), ('start', views.without)):
        as_image(showing.cut(picture, place)).resize(size, Image.LANCZOS).save(out / f'{name}.png')
    parts = judging.whose(scene, moments, old)
    others = np.isin(parts, [name for name in LIMBS if name != old.name])
    held = showing.cut(showing.free(others), place).astype(np.float32)
    _grey(np.asarray(Image.fromarray(held).resize(size, Image.BOX))).save(out / 'free.png')
    showing.garments(scene, old)[0].save(out / 'garments.png')
    Image.fromarray(np.uint8(showing.cut(views.old, place)) * 255).resize(size, Image.BOX).save(out / 'old.png')
    twin = parts == old.name[:-1] + {'L': 'R', 'R': 'L'}[old.name[-1]]
    both = bool(twin.sum() > 400)
    side = showing.side(views.old, twin if both else parts == 'trunk')
    return _write(out, 'show.json', {'limb': old.name, 'side': side, 'both': both, 'place': list(place), 'size': list(size),
                                     'words': list(WORDS[old.name[:3]]), 'people': list(PEOPLE)})


def worn(shown: Path, masks: Path) -> dict:
    """Adds to ``show.json`` whether the old limb is bare skin from end to end (``bare``; null when the masks of
    ``plain.png`` do not tell). A bare one is to be said bare: a model that is asked what it wears finds clothes on it."""
    shown = Path(shown)
    given = json.loads((shown / 'show.json').read_text(encoding='utf-8'))
    old = np.asarray(Image.open(shown / 'old.png')) > 127
    found = {p.stem: np.asarray(Image.open(p).convert('L').resize(old.shape[::-1], Image.BILINEAR)) > 127
             for p in sorted(Path(masks).glob('*.png'))}
    return _write(shown, 'show.json', given | {'bare': judging.bare(given['limb'], old, found)})


def judge(rig: Path, still: Path, shown: Path, drawing: Path, masks: Path, out: Path, worn=(), keep: Path | None = None) -> dict:
    """What a small drawing is worth. When nothing is wrong with it, writes ``start.png``, ``before.png`` and
    ``free.png`` for the large one, ``limb.png``, where that has to show the limb, and ``judge.json``: its place and size, and
    how many fingers it has to show."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    given = json.loads((Path(shown) / 'show.json').read_text(encoding='utf-8'))
    scene, moments, old = _scene(rig, still, given['limb'], keep)
    views, place = showing.views(scene, old), tuple(given['place'])
    draft = placing.read(_drawing(drawing, given), place, views, _masks(masks, place, scene.size), _words(old, worn))
    said, wrong = judging.judge(draft, views, old, judging.whose(scene, moments, old), *showing.garments(scene, old),
                               given.get('bare'))
    report = {'limb': old.name, 'wrong': wrong, 'said': said}
    if not wrong:
        made = placing.large(draft, views, place)
        made.start.resize(made.size, Image.LANCZOS).save(out / 'start.png')
        as_image(showing.cut(showing.outlined(views.before, views.old), made.place)).resize(made.size, Image.LANCZOS).save(out / 'before.png')
        _grey(made.weights).save(out / 'free.png')
        _grey(showing.cut(draft.new, made.place).astype(np.float32)).resize(made.size, Image.NEAREST).save(out / 'limb.png')
        report |= {'place': list(made.place), 'size': list(made.size), 'words': _words(old, worn)}
    return _write(out, 'judge.json', report)


def kept(limb: np.ndarray, drawn: np.ndarray) -> float:
    """How much of the small drawing's limb a large one shows as one, by where each has it: an upper arm may become hair."""
    return float((limb & grow(drawn, STRAYS)).sum() / max(limb.sum(), 1))


def count(judged: Path, drawing: Path, masks: Path) -> dict:
    """What a large drawing is worth, told in a moment, before the long work of `put`: what is ``wrong`` with it, how many
    fingers it shows (``fingers``) and how many the small one did (``wanted``). A count that is off may be the drawing's
    fault or the mask's: it is a reason to draw again, not to refuse."""
    judged = Path(judged)
    given = json.loads((judged / 'judge.json').read_text(encoding='utf-8'))
    near = np.asarray(Image.open(judged / 'free.png')) > 127

    def seen(words) -> np.ndarray:
        files = [file for word in words if (file := Path(masks) / f'{word}.png').is_file()]
        return np.any([near & False] + [np.asarray(Image.open(file).convert('L').resize(near.shape[::-1], Image.BILINEAR)) > 127
                                        for file in files], axis=0)

    kind = given['limb'][:3]
    share = kept(np.asarray(Image.open(judged / 'limb.png').convert('L')) > 127, seen(given.get('words', WORDS[kind])))
    return {'wrong': ['a piece of the limb is gone'] if share < KEPT else [], 'kept': round(share, 3),
            'fingers': judging.fingers(seen(judging.ENDS[kind]) & near), 'wanted': given['said']['fingers']}


def put(rig: Path, still: Path, judged: Path, drawing: Path, masks: Path, out: Path, worn=(), stiff=(), rests: bool = True,
        keep: Path | None = None) -> dict:
    """Takes the large drawing apart and writes the plan (`plan.save`), ``still.png`` and ``put.json``: what is wrong with
    it (nothing when the list is empty) and the measures. ``rests`` says whether the new limb may lie on a thing of the
    room; without it a shadow behind the limb pins it to nothing."""
    out, judged = Path(out), Path(judged)
    out.mkdir(parents=True, exist_ok=True)
    given = json.loads((judged / 'judge.json').read_text(encoding='utf-8'))
    if given['wrong']:
        raise PoseError(f"the small drawing was refused: {', '.join(given['wrong'])}")
    scene, moments, old = _scene(rig, still, given['limb'], keep, every=True)
    place = tuple(given['place'])
    found = _masks(masks, place, scene.size)
    made = placing.Large(place, tuple(given['size']), Image.open(judged / 'start.png'),
                         np.asarray(Image.open(judged / 'free.png'), np.float32) / 255)
    drawn = placing.back(_drawing(drawing, given), made, showing.views(scene, old))
    words = {w: found[w] for w in _words(old, worn) if w in found}
    people = {w: found[w] for w in PEOPLE if w in found}
    people['looked'] = np.zeros(scene.size, bool)
    people['looked'][place[1]:place[3], place[0]:place[2]] = True
    try:
        plan = planning.make(scene, moments, old, drawn, words, people, list(stiff), rests)
    except planning.NothingNew:
        return _write(out, 'put.json', {'limb': old.name, 'wrong': ['nothing new']})
    planning.save(plan, scene, moments, out)
    measures = checks.check(scene, moments, plan, drawn)
    wrong = []
    if measures['still']['share'] > UNLIKE:
        wrong.append('the still is not the drawing')
    if measures['empty']['pixels'] > EMPTY:
        wrong.append('a hole at ' + measures['empty']['at'])
    picture = checks.Player(scene, moments, plan, scene.everything).picture('still')
    ground = Image.new('RGBA', picture.size, (int(GREY),) * 3 + (255,))
    ground.alpha_composite(picture)
    ground.convert('RGB').save(out / 'still.png')
    return _write(out, 'put.json', {'limb': old.name, 'wrong': wrong, 'measures': measures})
