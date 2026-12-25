"""Whether a small drawing is worth drawing large, read from its pixels, the segmenter's masks and the rig; no model is asked.

A model that is asked for a new pose may move another limb, redraw the figure, leave out the hand or change the clothes. Each
of these is told by a measure, so that a bad drawing is drawn again with another seed before the long one is made."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .binding import Moments
from .limb import LIMBS, Limb, _figure
from .masks import blobs, closed, deep, disc, far, grow, soft, wear
from .place import Draft
from .scene import Scene
from .show import Views

OTHER = .5          # a new limb lying this much where another limb is, is that limb moved
MOVED = .15         # more than this share of a part of the figure away from the new limb changed: it was not kept
OFF = 40            # a colour this far (of 255) from both stills' is a changed one
STRANGE = 16        # a colour this far (in Lab, lightness counting .6) from all of the old limb's is none of its clothes'
OTHER_CLOTHES = .3  # a new limb with more than this share of such colours wears something else
ENDS = {'arm': ('hand', 'glove'), 'leg': ('foot', 'shoe')}
SKIN = {'arm': ('arm', 'hand'), 'leg': ('leg', 'foot')}
CLOTHES = {'arm': ('sleeve', 'glove'), 'leg': ('stocking', 'shoe')}
BARE, CLOTHED = .05, .3     # a limb with less than this share under clothes is bare, one with more than that wears something
REACH = .85         # what sticks out of a palm at least this many of its radii is a finger; a wrist's stump reaches .8
FINGERS = 5


def _lab(picture: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(np.uint8(np.clip(picture, 0, 255)), cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab * np.float32([.6 * 100 / 255, 1, 1])


def whose(scene: Scene, moments: Moments, limb: Limb) -> np.ndarray:
    """Which part of the figure shows at each pixel of the still without the old limb: head, trunk or a limb's name."""
    _, parts = _figure(scene, moments)
    belongs = {slot: name for name, part in parts.items() for slot in part['slots']}
    out = np.full(scene.size, '', object)
    most = np.full(scene.size, .5, np.float32)
    for piece in limb.gone(scene).pieces(limb.slots, scene.everything):
        more = piece.seen > most[piece.at]
        most[piece.at][more] = piece.seen[more]
        out[piece.at][more] = belongs.get(piece.slot, '')
    return out


def bare(name: str, limb: np.ndarray, masks: dict[str, np.ndarray]) -> bool | None:
    """Whether a limb is bare skin from end to end, by the segmenter's masks of the picture; None when they do not tell."""
    def share(words):
        return np.logical_or.reduce([masks[w][limb] for w in words if w in masks] or [np.zeros(1, bool)]).mean()
    if not limb.any():
        return None
    clothes = share(CLOTHES[name[:3]])
    if clothes >= CLOTHED:
        return False
    return True if clothes < BARE and share(SKIN[name[:3]]) > .5 else None


def fingers(end: np.ndarray) -> int:
    """How many fingers (or toes) stick out of a hand's mask: what a disc of half the palm's radius cannot get into.

    Two fingers whose tips touch are one piece: it counts as often as it falls apart into fingers when it is made thinner."""
    labels, stats = blobs(closed(end, 2))
    if len(stats) < 2:
        return 0
    x, y, w, h, _ = stats[1 + int(np.argmax(stats[1:, 4]))]
    hand = np.pad((labels[y:y + h, x:x + w] == 1 + int(np.argmax(stats[1:, 4]))) & end[y:y + h, x:x + w], 4)
    radius = float(cv2.distanceTransform(np.uint8(hand), cv2.DIST_L2, 5).max())
    hand = closed(hand, round(.025 * radius))       # cracks in the mask, not the space between a small hand's fingers
    palm = cv2.morphologyEx(np.uint8(hand), cv2.MORPH_OPEN, disc(max(1, round(.5 * radius)))) > 0
    if not palm.any():
        return 0
    labels, stats = blobs(hand & ~grow(palm, max(1, int(.08 * radius))))
    away = far(palm)
    count = 0
    for i in range(1, len(stats)):
        if stats[i, 4] <= .1 * radius ** 2 or away[labels == i].max() < REACH * radius:
            continue
        inside, apart = deep(labels == i), 1
        for thinner in (.05, .1, .15):
            parts, sizes = blobs(inside > thinner * radius)
            tall = [away[parts == j] for j in range(1, len(sizes))]
            apart = max(apart, sum(bool(a.max() >= (REACH - thinner) * radius and np.ptp(a) >= .5 * radius) for a in tall))
        count += apart
    return count


def judge(draft: Draft, views: Views, limb: Limb, parts: np.ndarray, garments: Image.Image, worn: np.ndarray,
          was_bare: bool | None = None) -> tuple[dict, list[str]]:
    """What a small drawing shows, in numbers, and what is wrong with it (nothing when the list is empty).

    Args:
        parts: `whose` of the scene.
        garments, worn: What the limb wears, alone on white, and where it is there (`show.garments`).
        was_bare: `bare` of the old limb.
    """
    new = draft.new
    if not new.any():
        return {'new': 0}, ['nothing new']
    said, wrong = {'new': int(new.sum())}, []
    end = np.zeros(new.shape, bool)
    for word in ENDS[limb.name[:3]]:
        if word in draft.masks:
            end |= draft.masks[word] & new
    said['end'] = round(float(end.sum() / new.sum()), 2)
    said['fingers'] = fingers(end)
    if said['fingers'] > FINGERS:
        wrong.append('too many fingers')
    if end.sum() < 400:
        wrong.append('no ' + ENDS[limb.name[:3]][0])
    near = grow(new, 40)
    off = np.minimum(*(np.abs(draft.picture - p).max(-1) for p in (views.before, views.without)))
    for name in ('head', 'trunk') + LIMBS:
        if name == limb.name:
            continue
        there = parts == name
        if name in LIMBS and there.sum() > 400:
            share = float((new & there).sum() / new.sum())
            said[f'on {name}'] = round(share, 2)
            if share > OTHER:
                wrong.append(f'moved {name}')
        rest = there & ~near
        if rest.sum() > 2000:
            share = float((off[rest] > OFF).mean())
            said[f'{name} changed'] = round(share, 2)
            if share > MOVED:
                wrong.append(f'{name} not kept')
    # a sleeve on a bare arm has the colours of the shirt the arm joins: they do not tell it
    said['bare'] = bare(limb.name, new, draft.masks)
    if None not in (was_bare, said['bare']) and was_bare != said['bare']:
        wrong.append('dressed, was bare' if was_bare else 'bare, was dressed')
    colours = _lab(np.asarray(garments, np.float32))[worn][::7]
    palette = colours
    if len(colours) > 14:       # (a thin veil shows hardly any)
        palette = cv2.kmeans(colours, 14, None, (3, 30, .5), 2, cv2.KMEANS_PP_CENTERS)[2]
    if 'face' in draft.masks:
        skin = _lab(draft.picture)[draft.masks['face'] & ~grow(new, 3)]
        if len(skin):
            palette = np.concatenate([palette, np.median(skin, 0)[None]])
    inner = _lab(soft(draft.picture, 2))[wear(new, 5)]
    if len(inner) and len(palette):
        strange = np.min([((inner - c) ** 2).sum(-1) for c in palette], axis=0) > STRANGE ** 2
        said['strange colours'] = round(float(strange.mean()), 2)
        if strange.mean() > OTHER_CLOTHES:
            wrong.append('other clothes')
    return said, wrong
