"""Her hands in close-ups. In a drawing of all of her a hand is a hundred pixels wide: fingers run together there, double or lose a
line. A hand that came out with a finger too many is drawn once more from itself, about three times as large, and laid back into the
drawing when it fits there: the same hand in the same place, in the tone of the old one, with lines that meet those round it.

`wanted` tells which hands those are, `asked` what is to be drawn, `laid` takes such a drawing in."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import judge as judging
from . import limbs, tone
from .masks import among, blobs, closed, disc, grow, ink, nearest_paint, opened, soft, wear

ROUND = 2.          # a close-up is so many times as wide as the hand in it: the model sees what the hand does there
SIDE, GRID = 960, 32    # px: how wide it is drawn, and what the model wants its sides to be multiples of
CLOSER = 3.5        # at most so many times larger than in the drawing of all of her
TOGETHER = 1.3      # two hands whose common close-up is no wider than this share of one hand's are drawn in one
BESIDE = .1         # of a hand's width round it is let go with it: a finger may end a little aside
LONG, SPECK = 3., 60    # a hand is so many times as long as her wrist is wide; px: a smaller piece of its mask is none
BORDER = .05        # of a close-up's width at its border, where nothing is let go
AGAIN = 1.          # how far the noise goes: the hand is drawn from nothing; what is round it tells where it is and what it does
CHANGED = .4        # a hand with so much more or less paint than before is another hand,
MOVED = .25         # and so is one whose middle lies this share of its own width from where it was
ENDS, ASIDE = .15, 1.      # of her wrist's width: how softly a hand ends on her forearm, and how far aside of its middle that is
BROAD, BESIDE_IT = 1.6, .2      # and how far aside its outline may be, for the line from joint to joint does not run down the middle of
                                # every arm, and how far from the old outline the new one
OTHER = .25         # of the larger hand: a second piece as large as this is the other hand of two
LIGHT, ANOTHER = .4, 20.       # what lightness counts beside tone, and how far off (in Lab) the paint of a hand is no skin of hers
LINES = 3           # px: a line in a drawing is at most twice as wide
AROUND, SHADE = 20, 16      # px round a hand that tell what paint lies there, in shades so many levels wide
LINED, RIM = 1.5, 3    # px of the drawing round a hand that are its outline, and that may have more of a rough one
SHADED = .15        # of her wrist's width: beside the skin of her forearm that is still the shade on its edge, or its outline
MEETS, SEAM = 40, .25       # a colour this far (of 255) from the drawing's, where the two are mixed, is another thing than lies
                            # there; a stretch of that as long as this share of her wrist's width is a seam: a line that does not
                            # meet its other half, a finger that is cut off
STAYS = 12          # and one no further off than this is painted as it was


def _box(hand: np.ndarray) -> tuple[int, int, int, int]:
    """The square round a hand that its close-up shows: left, top, right, bottom."""
    y, x = np.nonzero(hand)
    side = int(min(max(ROUND * (max(np.ptp(x), np.ptp(y)) + 1), SIDE / CLOSER), *hand.shape))
    left = int(np.clip((x.min() + x.max() + 1 - side) // 2, 0, hand.shape[1] - side))
    top = int(np.clip((y.min() + y.max() + 1 - side) // 2, 0, hand.shape[0] - side))
    return left, top, left + side, top + side


def _hands(seen: np.ndarray, joints: np.ndarray, thick: float) -> list[tuple[list[str], np.ndarray]]:
    """Her hands in a drawing, each with the arm it ends; two that lie together or side by side are one with both arms.

    A strand of hair that lies over a hand parts its mask: what is no farther from a wrist than a hand is long belongs to that one."""
    at, labels = limbs.at_wrists(seen, joints, thick)
    away = {arm: _from(joints[limbs.ARMS[arm][-1]], seen.shape) for arm, n in at.items() if n}
    of = {n: min(away, key=lambda arm: away[arm][labels == n].min()) for n in range(1, labels.max() + 1)} if away else {}
    out = []
    for arm in away:
        hand = labels == at[arm]
        for n, nearest in of.items():
            piece = labels == n
            if nearest == arm and n not in at.values() and piece.sum() >= SPECK and away[arm][piece].min() <= LONG * thick:
                hand |= piece
        out.append(([arm], hand))
    if len(out) == 2:
        wide = lambda hand: _box(hand)[2] - _box(hand)[0]
        both = out[0][1] | out[1][1]
        if (out[0][1] & out[1][1]).any() or wide(both) <= TOGETHER * max(wide(hand) for _, hand in out):
            out = [(out[0][0] + out[1][0], both)]
    return out


def _from(joint: np.ndarray, size) -> np.ndarray:
    y, x = np.mgrid[:size[0], :size[1]]
    return np.hypot(x - joint[0], y - joint[1])


def wanted(said: dict) -> tuple[set[str], int]:
    """The arms whose hands a close-up is drawn of, from what `limbs.hands` said: those with a finger too many. And how many odd
    things are left that no close-up mends: a wrist without a hand."""
    arms = {arm for arm, many in said['fingers'].items() if many and many > judging.FINGERS}
    return arms, said['odd'] - sum(said['fingers'][arm] - judging.FINGERS for arm in arms)


def asked(drawing: Image.Image, seen: np.ndarray, joints: np.ndarray, thick: float, free: np.ndarray, out: Path,
          only: set[str] | None = None) -> list[dict]:
    """Writes for each hand of a drawing ``<n>/start.png``, the close-up a model draws on, and ``<n>/free.png``, how early each pixel
    of it is let go, and tells for each its ``box`` in the drawing, its ``size``, the ``arms`` it ends, how wide her ``wrist`` is and
    where in the box those arms have their ``ends``: elbow and wrist.

    Args:
        seen: Where the drawing has hands.
        joints: Her joints in it.
        thick: How wide her wrist is there.
        free: How early each pixel of the drawing itself was let go, 0 to 1: what was held is held here too.
        only: The arms whose hands are drawn, all of them when None. Another hand that lies with one of them is drawn with it.
    """
    told = []
    hands = [(arms, hand) for arms, hand in _hands(seen, joints, thick) if only is None or only & set(arms)]
    for n, (arms, hand) in enumerate(hands):
        box = _box(hand)
        left, top, right, bottom = box
        side = right - left
        size = int(round(min(SIDE, CLOSER * side) / GRID)) * GRID
        near = grow(hand, max(2, round(BESIDE * side / ROUND))) & (free > 0)
        edge = np.zeros(hand.shape, bool)
        rim = round(BORDER * side)
        edge[top + rim * (top > 0):bottom - rim * (bottom < hand.shape[0]), left + rim * (left > 0):right - rim * (right < hand.shape[1])] = True
        let = cv2.resize(np.float32(near & edge)[top:bottom, left:right], (size, size), interpolation=cv2.INTER_LINEAR)
        to = Path(out) / str(n)
        to.mkdir(parents=True, exist_ok=True)
        drawing.convert('RGB').crop(box).resize((size, size), Image.LANCZOS).save(to / 'start.png')
        Image.fromarray(np.uint8(np.rint(soft(let, .006 * size) * AGAIN * 255))).save(to / 'free.png')
        ends = [[[round(float(x - left), 1), round(float(y - top), 1)] for x, y, _ in joints[list(limbs.ARMS[arm][-2:])]]
                for arm in arms if joints[limbs.ARMS[arm][-2]][2] >= limbs.SURE]
        told.append({'box': list(box), 'size': [size, size], 'arms': arms, 'pixels': int(hand[top:bottom, left:right].sum()),
                     'wrist': round(float(thick), 1), 'ends': ends})
    return told


def laid(drawing: Image.Image, masks: dict[str, np.ndarray], told: dict, free: Image.Image, made: Image.Image,
         seen: dict[str, np.ndarray]) -> tuple[Image.Image, dict[str, np.ndarray], str]:
    """A drawing and its masks with a hand as its close-up has it, and why not when that cannot be used: both are then as they were.

    Args:
        told: What `asked` told of this hand.
        free: Its ``free.png``.
        made: The close-up as the model drew it.
        seen: Where that has ``hand`` and ``finger``, in its own pixels.
    """
    left, top, right, bottom = told['box']
    at, side = np.s_[top:bottom, left:right], right - left
    small = lambda mask: cv2.resize(np.float32(mask), (side, side), interpolation=cv2.INTER_AREA) > .5
    new = closed(np.any([seen[word] for word in ('hand', 'finger') if word in seen] or [np.zeros(made.size[::-1], bool)], axis=0), 3)
    weight = np.clip(cv2.resize(np.asarray(free, np.float32), (side, side), interpolation=cv2.INTER_AREA) / 255 / AGAIN * 1.6, 0, 1)
    was = np.any([masks[word][at] for word in ('hand', 'finger') if word in masks], axis=0)
    close = np.asarray(made.convert('RGB').resize((side, side), Image.LANCZOS), np.float32)
    both, fore, _ = _up_to_one_end(was, small(new), told)
    let, weight = weight, weight * both
    inside = weight > .5
    if (small(new) & inside).any():     # (a mask ends askew: what the close-up still shows of her arm at that end is hers)
        hers = np.abs(_without_lines(close) - np.median(close[small(new) & inside], axis=0)).max(-1) < MEETS
        # (no line parts that from her hand: the sky under her arm may be nearly as light as she is)
        hers &= closed(_with((small(new) | was & fore & inside & hers) & ~ink(close), wear(small(new), LINES)), LINES)
        new = new | (cv2.resize(np.float32(was & fore & inside & hers), new.shape[::-1], interpolation=cv2.INTER_LINEAR) > .5)
    now = np.where(inside, small(new), was)
    if abs(now[inside].sum() / max(was[inside].sum(), 1) - 1) > CHANGED:
        return drawing, masks, 'another hand'
    one, other = was & (both > .5), small(new) & (both > .5)
    if not other.any() or np.hypot(*(_middle(other) - _middle(one))) > MOVED * np.sqrt(one.sum()):
        return drawing, masks, 'a hand in another place'
    if _too_many(new, len(told['arms'])):
        return drawing, masks, 'a finger too many'
    out = np.asarray(drawing.convert('RGB'), np.float32).copy()
    close = _in_its_tone(close, out[at], now & inside, was & inside)
    if close is None:
        return drawing, masks, 'skin of another tone'
    arm = np.any([was] + [masks[word][at] for word in ('arm', 'girl') if word in masks][:1], axis=0)
    arms, had, edged, further = _on_her_forearms(close, out[at], now & inside, was & inside, let, was, small(new), arm, told)
    weight = let * further
    # (its hand alone is laid in, with the line round it: what it was drawn before is known, and it guesses at that)
    hand = cv2.resize(np.float32(grow(new, round(LINED / side * made.width))), (side, side), interpolation=cv2.INTER_AREA)
    hand = np.maximum(hand, soft(np.float32(edged), 1))
    mixed = (weight > .05) & (weight < .95) & (hand > .5)
    _, other = blobs(mixed & (np.abs(soft(close, 1) - soft(out[at], 1)).max(-1) > MEETS))
    if other[1:, 2:4].max(initial=0) > SEAM * told['wrist']:
        return drawing, masks, 'its lines do not meet those round it'
    old = grow(was | had, RIM) & (weight > .5)
    beside = np.where(old[..., None], _beside(close, out[at], old, small(new)), out[at]) if old.any() else out[at]
    out[at] += (beside + (close - beside) * hand[..., None] - out[at]) * weight[..., None]
    # (what the old hand hid and the new one does not is what lies beside it; what held the old one holds the new one; her arm is bare)
    changed, most = {}, lambda mask, of: (mask & of).sum() > .5 * max(of.sum(), 1)
    was_drawn = np.asarray(drawing.convert('RGB'), np.float32)[at]
    stays = opened(np.abs(soft(out[at], 1) - soft(was_drawn, 1)).max(-1) < STAYS, 2)       # (her wrist is painted as before: it is no sleeve)
    hand, lost = now & inside, (was & inside | had) & ~stays
    for word, mask in masks.items():
        part, mask = mask[at], mask.copy()
        if word in ('hand', 'finger') and word in seen:
            mask[at] = np.where(inside, small(seen[word]) | (now if word == 'hand' else False), part)
        else:
            beside = nearest_paint(np.float32(part)[..., None], ~(was | had))[..., 0] > .5
            mask[at] = np.where(hand, most(part, was), np.where(arms, word in tone.BARE and most(part, had), np.where(lost, beside, part)))
        changed[word] = mask
    return Image.fromarray(np.uint8(np.rint(np.clip(out, 0, 255)))), changed, ''


def _middle(mask: np.ndarray) -> np.ndarray:
    return np.argwhere(mask).mean(0)


def _beside(close: np.ndarray, before: np.ndarray, old: np.ndarray, hers: np.ndarray) -> np.ndarray:
    """What lies beside the new hand where the old one was, or its outline. The close-up has it whole, with the line of a thigh that the
    hand lies behind; but it was drawn without a look at the rest of her. So its paint is taken where the drawing has such paint round
    the hand, in the tone it has there, and else what lies nearest."""
    nearest = soft(nearest_paint(before, ~old), 2)
    ring = grow(old, AROUND) & ~old
    off = before - close
    alike = np.float32(ring & ~grow(hers, RIM) & (np.abs(off).max(-1) < MEETS))
    close = close + soft(off * alike[..., None], AROUND / 2) / (soft(alike, AROUND / 2) + .01)[..., None]
    shade = lambda paint: np.moveaxis(np.uint8(np.clip(paint, 0, 255)) // SHADE + 1, -1, 0)
    seen = np.zeros((256 // SHADE + 2,) * 3, np.int64)
    np.add.at(seen, tuple(shade(before[ring])), 1)
    for axis in range(3):
        seen = seen + np.roll(seen, 1, axis) + np.roll(seen, -1, axis)
    known = wear(closed(opened(seen[tuple(shade(close))] >= SPECK / 4, 1), 2), 2)       # (a line may be a shade darker than any there)
    return nearest + (close - nearest) * soft(np.float32(known), 1)[..., None]


def _without_lines(paint: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(paint, cv2.MORPH_CLOSE, disc(LINES))


def _up_to_one_end(one: np.ndarray, other: np.ndarray, told: dict, ends: dict[int, float] | None = None
                   ) -> tuple[np.ndarray, np.ndarray, dict[int, tuple]]:
    """How far each pixel counts for two masks of one hand, 0 to 1, where her forearms are, and for each where a pixel lies along it and
    aside of it, px from her wrist, and where it is cut. One mask ends at her wrist and another takes some of her forearm with it: what
    only one of them has there is her arm, which stays as it was, unless `ends` says where else to cut. A hand that ends short of her
    wrist is still one that moved."""
    out, fore, cuts = np.ones(one.shape, np.float32), np.zeros(one.shape, bool), {}
    y, x = np.mgrid[:one.shape[0], :one.shape[1]]
    for n, (elbow, wrist) in enumerate(told.get('ends', [])):
        along = np.subtract(wrist, elbow) / max(np.hypot(*np.subtract(wrist, elbow)), 1e-6)
        to, aside = (x - wrist[0]) * along[0] + (y - wrist[1]) * along[1], (x - wrist[0]) * along[1] - (y - wrist[1]) * along[0]
        near = np.abs(aside) <= ASIDE * told['wrist']
        fore |= near & (to < .5 * told['wrist'])
        if (one & near).any() and (other & near).any():
            end = (ends or {}).get(n, min(max(to[one & near].min(), to[other & near].min()), .5 * told['wrist']))
            cuts[n] = to, aside, end
            out *= np.where(near, np.clip((to - end) / (ENDS * told['wrist']), 0, 1), 1).astype(np.float32)
    return out, fore, cuts


def _on_her_forearms(close: np.ndarray, before: np.ndarray, now: np.ndarray, was: np.ndarray, let: np.ndarray, one: np.ndarray,
                     other: np.ndarray, arm: np.ndarray, told: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """What of her forearms is laid in with a hand: where the close-up has it, where the drawing has it, the first with its outline, and
    how far each pixel counts then.

    A hand drawn anew may be a little broader or lie a little beside the old one, and where it is cut off at her wrist the outlines of
    her arm have a step. The close-up brings them together, for it goes on into what was held. So it is cut where the two are most alike.

    Args:
        close, before: The close-up, its skin in her tone, and its place in the drawing.
        now, was: Where they have the hand.
        let: How far the close-up was let go there, 0 to 1.
        one, other: The whole masks of the old hand and the new one (`_up_to_one_end`).
        arm: Where the drawing has her arm, with that hand.
    """
    ends, new, old = {}, np.zeros(was.shape, bool), np.zeros(was.shape, bool)
    both, _, cuts = _up_to_one_end(one, other, told)
    if not now.any() or not was.any():
        return new, old, new, both
    skin = [np.abs(_without_lines(paint) - np.median(paint[on], axis=0)).max(-1) < MEETS for paint, on in ((close, now), (before, was))]
    off = np.abs(soft(close, 1) - soft(before, 1)).max(-1)
    for n, (to, aside, end) in cuts.items():
        near, row, apart = np.abs(aside) <= ASIDE * told['wrist'], np.rint(end - to).astype(int), []
        for k in range(int(told['wrist'])):     # (from her wrist towards her elbow)
            here = near & (row == k)
            if min((here & (let > .95) & arm).sum() for arm in skin) < .25 * told['wrist']:
                break
            apart.append(off[here].mean())
        if len(apart) < 4:
            continue
        apart = np.convolve(apart, np.ones(3) / 3, 'valid')
        k = int(np.nonzero(apart <= apart.min() + .1 * (apart[0] - apart.min()))[0][0])
        if k:
            ends[n] = end - k - 1
            # (it goes on a little into her hand, whose mask may have its corner rounded there)
            strip = (np.abs(aside) <= BROAD * told['wrist']) & (to < end + .5 * told['wrist']) & (to >= ends[n] - ENDS * told['wrist'])
            middle, reach = np.abs(aside) < .25 * told['wrist'], max(round(BESIDE_IT * told['wrist']), 2)
            # (a mask of her arm has the sleeve beside it too: her forearm ends at its own lines)
            its = closed(_with(strip & arm & ~ink(before), middle), LINES) & strip & arm
            old |= its
            # (up to the lines on both its sides: a pale sky beside it is nearly as light as she is, the shade along its edge is darker;
            # and where there is no line it ends as it did)
            its_new = closed(_with(strip & grow(its, reach) & ~ink(close), middle & skin[0]), LINES) & strip & grow(its, reach)
            new |= its_new & ~_with(its_new & ~its, ~grow(its, reach - 1))
    if not ends:
        return new, old, new, both
    return new, old, grow(new, round(SHADED * told['wrist'])), _up_to_one_end(one, other, told, ends)[0]


def _with(mask: np.ndarray, on: np.ndarray) -> np.ndarray:
    """Those pieces of a mask that have some of a place in them."""
    labels, _ = blobs(mask, 4)
    return among(labels, list(set(np.unique(labels[on]).tolist()) - {0}))


def _too_many(hand: np.ndarray, hands: int) -> bool:
    """Whether a close-up's hand has a finger too many. Of two hands each is counted by itself; where they lie on one another
    nothing is counted, as `limbs.hands` counts nothing there."""
    if hands == 1:
        return judging.fingers(hand) > judging.FINGERS
    labels, stats = blobs(closed(hand, 2))
    large = [n for n in range(1, len(stats)) if stats[n, 4] >= max(SPECK, OTHER * stats[1:, 4].max())]
    return len(large) >= hands and any(judging.fingers((labels == n) & hand) > judging.FINGERS for n in large)


def _in_its_tone(close: np.ndarray, before: np.ndarray, now: np.ndarray, was: np.ndarray) -> np.ndarray | None:
    """A close-up, as large as its place in the drawing, with the skin of its hand in the tone that the old hand has there
    (`tone.corrected`: its lightness and its shading stay). None when it is no skin of hers: too far off to be brought there.

    Args:
        before: That place in the drawing.
        now: Where the close-up has the hand.
        was: Where the drawing has it.
    """
    old, new = opened(was, 2), opened(now, 2)
    if min(old.sum(), new.sum()) < tone.LEAST:      # (too little of either to tell a tone from)
        return close
    hers, its = tone._lab(before)[old], tone._lab(close)[new]
    off = np.median(its, axis=0) - np.median(hers, axis=0)
    if np.hypot(LIGHT * off[0], np.hypot(*off[1:])) > ANOTHER:
        return None
    # (a hand drawn from nothing is as light as skin in the sun, whatever shade she is in)
    by = np.median(before[old], axis=0) / np.maximum(np.median(close[new], axis=0), 1)
    close = np.clip(close * (1 + soft(np.float32(grow(now, 2)), 1)[..., None] * (by - 1)), 0, 255)
    its = tone._lab(close)[new]
    known = tone._read(hers)
    if not known:
        return close
    # (at a lightness that the old hand does not have, the tone of the nearest one that it has)
    many = {shade: count for shade, *_, count in known}
    wanted = [[shade, *map(float, tone._at(np.float32(shade), known)), many.get(shade, tone.FEW)] for shade, *_ in tone._read(its)]
    return tone.corrected(close, {'hand': now}, grow(now, 2), wanted, np.median(before[old], axis=0))
