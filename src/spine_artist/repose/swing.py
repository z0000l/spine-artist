"""New limbs that move by themselves: bones of their own at the new joints, in the rhythm of the old limb, and what they rest on."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import pose
from .binding import _matrix

STEPS = 48                  # moments through the idle at which an added bone is set
LEAST, MOST = 5., 8.        # degrees a free forearm turns through the idle, from end to end: at least, at most
PART = .08                  # share of the old limb that one of its pieces has at least to tell its rhythm
UPPER, HAND, LATE = .3, .55, 2      # how much of that the upper arm and the hand turn; steps that each comes after the one it hangs on
THIGH, FOOT = .25, .5               # how much of what the shin turns the thigh and the foot of a leg laid over the other one do
SWINGS = 3.5, 5.                    # degrees such a shin turns through the idle


@dataclass
class Turn:
    """A bone added at a new joint."""

    name: str
    parent: str                 # the bone it hangs on, of the rig or an added one
    at: tuple[float, float]     # the joint in the world of the still
    angles: np.ndarray          # degrees off the still, at even steps through the idle
    seconds: float = 0.         # how long the idle is


def rhythm(scene, moments, slots, trunk: str) -> tuple[np.ndarray | None, float]:
    """How a limb of the official rig turns against her trunk through the idle, in degrees: as that of its larger pieces that turns
    most; None when none of them can tell. And how long the idle is, in seconds."""
    if not moments.idle:
        return None, 0.
    length = pose.frames(scene.skel, scene.atlas, [{'name': 'probe', 'tracks': []}])['animations'][moments.idle]
    spec = [{'name': str(i), 'tracks': [{'track': 0, 'animation': moments.idle, 'time': length * i / STEPS}] + moments.at_rest[1:]}
            for i in range(STEPS)]
    frames = pose.frames(scene.skel, scene.atlas, spec)['frames']
    sizes = {p.slot: int(p.body().sum()) for p in scene.pieces((), scene.everything) if p.slot in slots or p.slot == trunk}

    def turn(slot):
        rest = moments.vertices(moments.still, slot)
        out = []
        for i in range(STEPS):
            now = moments.vertices(frames[str(i)], slot)
            if rest is None or now is None or len(now) != len(rest):
                return None
            a, b = rest - rest.mean(0), now - now.mean(0)
            h = a.T @ b
            out.append(np.degrees(np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])))
        return np.array(out)

    base = turn(trunk)
    whole = sum(size for slot, size in sizes.items() if slot in slots)
    found = [t - (0 if base is None else base) for t in (turn(s) for s in slots if sizes.get(s, 0) > PART * whole) if t is not None]
    return max(found, key=np.ptp) if found else None, length


def calm(angles: np.ndarray, wide: float = 1.) -> np.ndarray:
    """A loop without its jerks."""
    n = np.arange(len(angles))
    near = np.minimum(n, len(n) - n)
    share = np.exp(-.5 * (near / wide) ** 2)
    return np.real(np.fft.ifft(np.fft.fft(angles) * np.fft.fft(share / share.sum())))


def limb(moments, name: str, parent: str, joints: np.ndarray, turns: np.ndarray | None, seconds: float, at_still: float) -> list[Turn]:
    """The bones of a free arm, or of a leg that hangs: joints are its shoulder, its elbow and its wrist, or its hip, its knee and
    its ankle, in the world of the still."""
    leg = name.startswith('leg')
    least, most = SWINGS if leg else (LEAST, MOST)
    if turns is None or np.ptp(turns) < .05:        # (nothing to go by: a slow breath)
        turns = np.sin(np.arange(STEPS) * 2 * np.pi / STEPS)
    turns = calm(turns)
    size = np.clip(np.ptp(turns), least, most) / np.ptp(turns)

    def angles(share, late):
        one = np.roll(turns, late) * size * share
        return one - np.interp(at_still * STEPS, np.arange(STEPS + 1), np.append(one, one[0]))

    names = [_free(f'{name}_new_{k}', moments.names) for k in (('thigh', 'shin', 'foot') if leg else ('upper', 'fore', 'hand'))]
    return [Turn(n, on, tuple(map(float, at)), angles(share, late), seconds)
            for n, on, at, share, late in zip(names, [parent, *names[:2]], joints, (THIGH, 1., FOOT) if leg else (UPPER, 1., HAND), (0, LATE, 2 * LATE))]


def _free(name: str, taken) -> str:
    """The name, or the first one like it that no bone has: a limb may be moved for the second time."""
    k, out = 1, name
    while out in taken:
        k, out = k + 1, f'{name}_{k + 1}'
    return out


def added(moments, turns: list[Turn]) -> list[dict]:
    """The added bones for a writer: where each hangs on its parent, with no turn of its own, and through the idle at which second
    it stands at how many degrees, at the end as at the beginning."""
    out = []
    for t in turns:
        axes, origin = _matrix(moments.still['bones'][moments.names.index(t.parent)])
        x, y = np.linalg.inv(axes) @ (np.array(t.at) - origin)
        out.append({'name': t.name, 'parent': t.parent, 'x': round(float(x), 4), 'y': round(float(y), 4),
                    'turns': [[t.seconds * i / STEPS, round(float(a), 3)] for i, a in enumerate(np.append(t.angles, t.angles[0]))]})
    return out


def at_still(scene, seconds: float) -> float:
    """How far through the idle, which is so long, the still is."""
    return scene.info['time'] / seconds % 1. if seconds else 0.


def when(moments, name: str) -> float | None:
    """How far through the idle a moment is; what plays over the idle does so over its first one."""
    if name == 'still':
        return None
    if name.startswith(f'{moments.idle} '):
        k, of = name.rsplit(' ', 1)[1].split('/')
        return int(k) / int(of)
    return 0.


def add(moments, turns: list[Turn], times: dict[str, float] | None = None):
    """Give the moments the added bones, in the still and at every moment. `times` tells how far the idle is at a moment."""
    if not turns or turns[0].name in moments.names:
        return
    names = moments.names + [t.name for t in turns]
    parents = [names.index(t.parent) for t in turns]
    rest = [list(row) for row in moments.still['bones']]
    spots = []
    for t, p in zip(turns, parents):
        axes, origin = _matrix(rest[p])
        spots.append(np.linalg.inv(axes) @ (np.array(t.at) - origin))
        rest.append([*axes.ravel().tolist(), *t.at])

    def rows(frame, share):
        out = list(frame['bones'])
        for t, p, spot in zip(turns, parents, spots):
            axes, origin = _matrix(out[p])
            angle = 0. if share is None else np.radians(np.interp(share * STEPS, np.arange(STEPS + 1), np.append(t.angles, t.angles[0])))
            turned = axes @ np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            out.append([*turned.ravel().tolist(), *(axes @ spot + origin).tolist()])
        return out

    for name, frame in moments.frames.items():
        share = times[name] if times and name in times else when(moments, name)
        frame['bones'] = rows(frame, share)
    by_number = any(isinstance(b.get('parent'), int) for b in moments.rig['bones'])
    moments.rig['bones'] = moments.rig['bones'] + [{'name': t.name, 'parent': p if by_number else t.parent} for t, p in zip(turns, parents)]
    moments.names[:] = names
    moments._hung = None
