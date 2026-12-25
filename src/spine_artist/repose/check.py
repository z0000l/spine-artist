"""The rig with a plan's parts, seen at every moment of its idle and of what plays over it."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from PIL import Image

from ..composite import ComposeCache, compose
from . import swing
from .binding import Moments, off_bones, posed
from .masks import around, blobs, opened, soft
from .plan import Plan
from .scene import BEHIND, Scene

MARK = (255, 0, 255)
UNLIKE = 24         # a colour this far (of 255) from the drawing's is not the drawing's
SPOT = 40           # px: a smaller place is a line moved by a hair's breadth
RIM = 24            # px at the still's edges that may lie beyond the edge of the room's picture
PULLED = .35        # paint that is longer or shorter by more than this share of itself no longer looks as it was drawn


class _Samples(dict):
    """What was drawn of the attachments at this moment and the last: a piece that looks the same is not drawn again."""

    def __init__(self):
        super().__init__()
        self.last: dict = {}

    def __contains__(self, key) -> bool:
        if not super().__contains__(key) and key in self.last:
            self[key] = self.last[key]
        return super().__contains__(key)

    def turn(self) -> None:
        """To the next moment."""
        self.last = dict(self)
        self.clear()


class Player:
    """Composes the rig with the plan's parts, or the official rig, at any of the moments."""

    def __init__(self, scene: Scene, moments: Moments, plan: Plan, window: tuple[int, int, int, int]):
        """`window`: what is composed: left, top, right, bottom in pixels of the still."""
        self.scene, self.moments, self.plan = scene, moments, plan
        swing.add(moments, plan.turns)
        (x0, y1), (x1, y0) = moments.world(np.array([[window[0], window[3]], [window[2], window[1]]], float), scene.everything)
        # (a hair less, for a size that comes out a rounding error too large would be a pixel larger)
        hair = 1e-3 / moments.scale
        self.frame = (float(x0), float(y1) + hair, float(x1) - hair, float(y0))
        self.world = [moments.world(p.points, scene.everything) for p in plan.parts]
        self.own = {f'{p.name}.part': p.picture for p in plan.parts}
        # (every picture under a name of its own: what was drawn is kept by the names)
        marked = {f'{p.name}.marked': _with_marks(p) for p in plan.parts}
        changed = {f'{name}.changed': page for name, page in plan.pages.items()}
        geometry = scene.composite.geometry
        self.geometry = geometry | {'pages': geometry['pages'] + [
            page | {'name': f"{page['name']}.changed"} for page in geometry['pages'] if page['name'] in plan.pages] + [
            {'name': name, 'width': p.width, 'height': p.height, 'pma': False} for name, p in (self.own | marked).items()]}
        self.pages = scene.composite.pages | changed | self.own | marked

    def _official(self, attachment: dict, frame: dict, ours: bool) -> dict | None:
        if attachment['slot'] == BEHIND:       # (no slot of the rig's: it shows at every moment)
            return attachment
        shown, look = frame['slots'].get(attachment['slot']), frame.get('looks', {}).get(attachment['slot'])
        if shown is None:
            return None
        if look is None:
            look = attachment | ({'vertices': shown['vertices']} if len(shown['vertices']) == len(attachment['vertices']) else {})
        page = look['region']['page']
        return look | ({'region': look['region'] | {'page': f'{page}.changed'}} if ours and page in self.plan.pages else {})

    def _not_in_the_still(self, frame: dict) -> dict[str | None, list[dict]]:
        """What shows at a moment and not in the still, an eye that closes: after which slot of the still it is drawn."""
        still, after, out = {a['slot'] for a in self.scene.attachments}, None, {}
        for slot in frame['order'] if frame.get('looks') else ():
            if slot in still:
                after = slot
            elif slot in frame['looks']:
                out.setdefault(after, []).append(frame['looks'][slot])
        return out

    def attachments(self, moment: str, ours: bool = True, marked: bool = False) -> list[dict]:
        frame = self.moments.frames[moment]
        sheet = 'marked' if marked else 'part'
        added = [] if not ours else [
            (p.level, {'slot': p.name, 'blend': 0, 'region': {'page': f'{p.name}.{sheet}'}, 'uvs': p.uvs.ravel().tolist(),
                       'triangles': p.triangles.ravel().tolist(),
                       'vertices': posed(p.weights, world, self.moments.still, frame).ravel().tolist()})
            for p, world in zip(self.plan.parts, self.world)]
        official = lambda some: [shown for a in some if a['slot'] not in self.scene.lifted and (not ours or a['slot'] not in self.plan.hidden)
                                 for shown in [self._official(a, frame, ours)] if shown is not None]
        others = self._not_in_the_still(frame)
        out = official(others.get(None, ()))
        for index, attachment in enumerate(self.scene.attachments):
            out += [a for level, a in added if index - 1 <= level < index]
            out += official([attachment, *others.get(attachment['slot'], ())])
        return out + [a for level, a in added if level >= len(self.scene.attachments) - 1]

    def cache(self, density: float) -> ComposeCache:
        """What `picture` at `density` may keep from one call to the next."""
        return ComposeCache(self.frame, density * self.geometry.get('textureDensity', 1.), samples=_Samples())

    def picture(self, moment: str, ours: bool = True, density: float | None = None, lit: bool = True, marked: bool = False,
                cache: ComposeCache | None = None) -> Image.Image:
        attachments = [a for a in self.attachments(moment, ours, marked)
                       if lit or a['blend'] == 0 and a['slot'] not in self.scene.lights]
        return compose(self.geometry | {'attachments': attachments}, self.pages, density=density or self.scene.composite.density,
                       frame=self.frame, inverse=False, cache=cache).image.convert('RGBA')


def _with_marks(part) -> Image.Image:
    """A part's picture, the places where its paint simply stops in the marking colour."""
    if part.cut is None or not part.cut.any():
        return part.picture
    sheet = np.asarray(part.picture).copy()
    sheet[part.cut & (sheet[..., 3] > 0), :3] = MARK
    return Image.fromarray(sheet)


def window(scene: Scene, plan: Plan, margin: int = 130) -> tuple[int, int, int, int]:
    """The part of the still round the new part and round the place the old one lay at, as far as the room goes: beyond it
    nobody ever looks."""
    rows, cols = around(plan.notes['part'] | plan.notes['old'], margin)
    left, top, right, bottom = scene.painted()
    return max(cols.start, left), max(rows.start, top), min(cols.stop, right), min(rows.stop, bottom)


def _marked(picture: np.ndarray) -> np.ndarray:
    return (picture[..., 0] > 200) & (picture[..., 1] < 90) & (picture[..., 2] > 200)


def _without_strands(scene: Scene, moments: Moments, plan: Plan) -> tuple[Scene, Moments, Plan]:
    """What the drawing was made on: with no strand of her hair over her, nor one that is painted once more over her."""
    return scene, moments, replace(plan, parts=[part for part in plan.parts if (part.stands or ('',))[-1] not in scene.lifted or part.stands[0] != 'finishes'])


def unlike(scene: Scene, moments: Moments, plan: Plan, drawn: np.ndarray) -> dict:
    """Where the still round the new part and the old one, everything put back and no light on, is not the drawing: an outline lost, a strand
    that should have gone, a hole. The drawing was good when it was taken, so every such place is a fault of the putting back."""
    left, top, right, bottom = frame = window(scene, plan, 60)
    picture = Player(scene, moments, plan, frame).picture('still', lit=False).resize((right - left, bottom - top))
    ours = np.asarray(picture).astype(np.float32)
    off = np.abs(soft(ours[..., :3], 1) - soft(drawn[top:bottom, left:right], 1)).max(-1)
    _, stats = blobs(opened((off > UNLIKE) & (ours[..., 3] > 250), 1))
    places = sorted(([int(x + left), int(y + top), int(w), int(h), int(n)] for x, y, w, h, n in stats[1:] if n >= SPOT),
                    key=lambda place: -place[4])
    pixels = sum(place[4] for place in places)
    return {'pixels': pixels, 'share': pixels / plan.size, 'places': places[:8]}


def _beyond(painted: np.ndarray, rim: int) -> np.ndarray:
    """The rows and columns at the edges that the official rig does not paint from end to end: the picture of the room ends
    before them, and only what she wears went on."""
    out = np.zeros(painted.shape, bool)
    for lines, mark in ((painted.all(1), out), (painted.all(0), out.T)):
        for side in (slice(None), slice(None, None, -1)):
            first = lines[side][:rim]
            mark[side][:len(first) if not first.any() else int(first.argmax())] = True
    return out


def _largest(mask: np.ndarray) -> int:
    """How many pixels the largest piece of it has: specks here and there are no hole."""
    return max((int(n) for n in blobs(mask)[1][1:, 4]), default=0)


def bent(scene: Scene, moments: Moments, plan: Plan) -> dict:
    """How much paint of the new parts is pulled or pressed out of its shape at the worst moment, as a finger is whose tip goes with
    another bone than its root: in pixels of the still, and when."""
    pixels = dict.fromkeys(moments.frames, 0.)
    for part in plan.parts:
        corners = part.points[part.triangles].astype(float)
        sides = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
        area = np.abs(np.linalg.det(sides)) / 2
        keep = area > 1e-3
        alpha = np.asarray(part.picture)[..., 3]
        inside = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], float)
        spots = np.einsum('ni,tij->tnj', inside / inside.sum(1, keepdims=True), part.uvs[part.triangles[keep]].astype(float))
        columns, rows = ((spots[..., n] * alpha.shape[1 - n]).astype(int).clip(0, alpha.shape[1 - n] - 1) for n in (0, 1))
        paint = area[keep] * (alpha[rows, columns] > 127).mean(1)
        back, world = np.linalg.inv(sides[keep]), moments.world(part.points, scene.everything)
        for name, frame in moments.frames.items():
            goes = moments.pixels(posed(part.weights, world, moments.still, frame), scene.everything)[part.triangles[keep]]
            turn = (goes[:, 1:] - goes[:, :1]).transpose(0, 2, 1) @ back
            sizes = np.linalg.svd(turn, compute_uv=False)
            pixels[name] += float(paint[(sizes[:, 0] > 1 + PULLED) | (sizes[:, 1] < 1 / (1 + PULLED)) | (np.linalg.det(turn) < 0)].sum())
    at = max(pixels, key=pixels.get)
    return {'pixels': round(pixels[at]), 'at': at}


def check(scene: Scene, moments: Moments, plan: Plan, drawn: np.ndarray | None = None, half: float = .5,
          drawn_on: Scene | None = None) -> dict:
    """How the plan holds at every moment, at half the still's size.

    Args:
        drawn_on: The scene `drawn` was made on, when some of its pieces were lifted off for that.

    Returns:
        ``cut``: how many pixels of the still at most show a place where the new part's paint simply stops, and when;
        ``empty``: how large the largest hole is in what the official rig fills; ``bent``: `bent`; ``bones``: how far a hold's
        bones take it from the piece it is held to, in pixels; ``worst``: the moments that show most; ``still``: with `drawn`,
        `unlike`.
    """
    player = Player(scene, moments, plan, window(scene, plan))
    density = scene.composite.density * half
    cache = player.cache(density)
    rows = []
    for name in moments.frames:
        if name == 'still':
            continue
        cache.samples.turn()
        ours = np.asarray(player.picture(name, True, density, lit=False, marked=True, cache=cache)).astype(int)
        theirs = np.asarray(player.picture(name, False, density, lit=False, cache=cache)).astype(int)
        painted = theirs[..., 3] >= 250
        rows.append((int((_marked(ours) & ~_marked(theirs)).sum() / half ** 2),
                     int(_largest((ours[..., 3] < 200) & painted & ~_beyond(painted, round(RIM * half))) / half ** 2), name))
    cut, empty = max(rows, default=(0, 0, 'still')), max(rows, key=lambda r: r[1], default=(0, 0, 'still'))
    bones = {f'{h.why} {h.slot}': off_bones(h, moments, scene.everything) for h in plan.notes['holds']}
    return {'moments': len(rows), 'cut': {'pixels': cut[0], 'share': cut[0] / plan.size, 'at': cut[2]},
            'empty': {'pixels': empty[1], 'at': empty[2]},
            'bent': bent(scene, moments, plan),
            'bones': {k: {'pixels': round(v, 2), 'at': at} for k, (v, at) in bones.items()},
            'worst': [r[2] for r in sorted(rows, reverse=True)[:3]]} | (
                {'still': unlike(*_without_strands(drawn_on, moments, plan) if drawn_on else (scene, moments, plan), drawn)}
                if drawn is not None else {})
