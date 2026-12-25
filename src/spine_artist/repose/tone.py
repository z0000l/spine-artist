"""A drawing in the light and in the tone that the rig has for her. A model may light the new figure as if the sun of the scene were on it
(`light`), and it draws skin yellower or pinker than it is shown (`corrected`): beside the rig's own face both are seen at once."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from .masks import around, blobs, disc, far, grow, ink, nearest_paint, opened, soft
from .outfit import _bare_skin

SHADES = np.arange(35., 101., 3.)       # the lightnesses (L*) at which a tone is read,
REACH, LEAST = 3., 150                  # how far round each, and from how many pixels at least
AS_HER_FACE = 4., 8.         # what is so nearly as light as her face has the tone of her face, and what is not at all that of the shades
BARE = ('arm', 'hand', 'finger', 'leg', 'foot', 'girl')     # words for what may be bare of her,
SURE = ('hand', 'finger', 'foot')                           # and for what is, when she wears neither gloves nor shoes there
HER_OWN = ('face', 'hair')
MANY, ENOUGH = 1500, 2000       # px of her hands and feet, or of all her bare skin, that tell how it is drawn
CLOSE = 12.         # what lies further from the tone of her hands at its lightness is no skin: a sleeve of nearly that colour
GOES_ON = .25       # and what lies within half of that is, whatever its mask says, when so much of its edge is on her skin
NEAR, FAR = 16., 26.        # what lies so far from the skin of its lightness is moved whole, and not at all
EVENS, FEW = 6., 600.       # lightnesses over which it evens out how far she is off, and px that say little about it: rims, a cuff
LINES, WHOLE = 35., 60.     # below the first lightness nothing is moved, for lines stay, and from the second on all
# lightness, a* and b* of her skin and how many px say so, for each lightness that is known; a fifth value says that only her face shows
Tone = list[list[float]]
MAIN, SPAN = .2, 6.         # a main tone of her skin holds this share of it at least, and more than any lightness this near,
APART = 8.                  # and its shade is a main tone this far below its lit part at least,
SHADED = .1                 # with this share of it at least
SEEN, FULL = 5., 9.         # lit skin so far off in lightness is not seen as another light, and from the second on it is moved whole;
ALONE = 2.                  # by her face only, which her hair may shade, both are so many times as far
KEPT = .9                   # where the scene's skin shows no shade of its own, the drawn shade is at most this much darker than the lit,
TINGED = .35                # her clothes take this share of the change of colour that her skin shows between the two lights,
# and what is so much lighter than the lit part of its own, so many widths of her wrist from her outline, is the sun on her
GLINT, RIM = 8., .35
SMOOTH = 4.                 # levels over which the curve of the light is rounded
LINE = 2                    # px: half as wide as a line of hers is, at most (more, and the tips of a shade are lines too)
LUMA = (.299, .587, .114)   # how bright each channel looks
COLLAR, NEARER = 12, .8     # px: how far beside her clothes their paint may go on, and how much nearer to it than to her skin it then is
HER_HEAD = ('eye', 'mouth', 'head', 'tail', 'wing', 'halo')   # words for what is her own and no skin or clothes


def _lab(picture: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.float32(np.clip(picture, 0, 255) / 255), cv2.COLOR_RGB2LAB)


def _rgb(lab: np.ndarray) -> np.ndarray:
    return np.clip(cv2.cvtColor(np.float32(lab), cv2.COLOR_LAB2RGB), 0, 1) * 255


def _read(lab: np.ndarray) -> Tone:
    out = []
    for shade in SHADES:
        near = lab[np.abs(lab[:, 0] - shade) < REACH]
        if len(near) >= LEAST:
            out.append([float(shade), *(float(v) for v in np.median(near[:, 1:], axis=0)), len(near)])
    return out


def _at(lightness: np.ndarray, tone: Tone) -> np.ndarray:
    known = np.array(tone)
    return np.stack([np.interp(lightness, known[:, 0], known[:, k]) for k in (1, 2)], -1)


def _masked(found: dict[str, np.ndarray], words, size) -> np.ndarray:
    return np.any([np.zeros(size, bool)] + [found[word] for word in words if word in found], axis=0)


def _limbs(found: dict[str, np.ndarray], size) -> tuple[np.ndarray, np.ndarray]:
    """Where a picture has more of her than her face and her clothes, and where her hair is, with its rim: blond hair has the hue of
    skin."""
    hair = grow(_masked(found, ('hair',), size), 4)
    worn = _masked(found, set(found) - set(BARE) - set(HER_OWN), size)
    return _masked(found, BARE, size) & ~hair & ~worn & ~_masked(found, ('face',), size), hair


def _skin(looks: np.ndarray, where: np.ndarray, colour) -> np.ndarray:
    return opened(where & _bare_skin(looks, colour), 2)


def _mains(rows: Tone) -> tuple[np.ndarray, np.ndarray | None]:
    """The colours of her skin's main tones, the lit one and the shaded one, if it shows one: the lightnesses most of it has."""
    known = np.array([row[:4] for row in rows], float)
    light, many = known[:, 0], known[:, 3]
    total = many.sum() * 3. / (2 * REACH)       # (a px is counted at every lightness within reach of its own)
    top = [i for i in range(len(known)) if many[i] == many[np.abs(light - light[i]) <= SPAN].max()]
    peaks = [i for i in top if many[i] >= MAIN * total] or [int(many.argmax())]

    def colour(near):
        return _rgb(np.float32((many[near] @ known[near, :3] / many[near].sum())[None, None]))[0, 0]

    lit = colour(np.abs(light - light[peaks[-1]]) <= REACH + .5)
    # (a shade is a tone of its own: what lies between lines and lit skin is smeared over all lightnesses)
    low = [i for i in top if many[i] >= SHADED * total and light[i] <= light[peaks[-1]] - APART]
    return lit, colour(np.abs(light - light[low[-1]]) <= REACH + .5) if low else None


def _drawn_skin(drawn: np.ndarray, found: dict[str, np.ndarray], where: np.ndarray, skin) -> np.ndarray | None:
    """Her bare skin in a drawing; None where nothing shows it."""
    size = drawn.shape[:2]
    looks, limbs = soft(np.float32(drawn), 1), _limbs(found, size)[0] & where
    core, palm = opened(limbs, 6), opened(limbs & _masked(found, SURE, size), 3)
    bare = _skin(looks, core, skin)
    # (her hands and her feet are bare for sure, a leg may be in trousers of nearly that colour)
    sure = palm if palm.sum() > MANY else bare if bare.sum() > ENOUGH else core
    if not sure.any():
        return None
    here, lab = _skin(looks, limbs, np.median(drawn[sure], axis=0)), _lab(drawn)
    if palm.sum() > MANY and (known := _read(lab[palm & here])):
        off = np.linalg.norm(lab[..., 1:] - _at(lab[..., 0], known), axis=-1)
        here &= opened(off < CLOSE, 1)
        # (the mask of a shirt may run over her wrist: what goes on from her skin in its very tone is skin)
        alike = _masked(found, ('girl',), size) & ~_limbs(found, size)[1] & ~_masked(found, ('face',), size) & where & ~here
        labels, stats = blobs(opened(alike & (off < CLOSE / 2), 2))
        for i in sorted(set(np.unique(labels[grow(here, 2)]).tolist()) - {0}):
            at = around(labels == i, 4)
            spot = labels[at] == i
            rim = grow(spot, 3) & ~spot
            if stats[i, 4] > LEAST and (rim & here[at]).sum() > GOES_ON * rim.sum():
                here[at] |= grow(spot, 2) & alike[at]
    return here


def _curve(have: tuple, want: tuple) -> np.ndarray:
    """For each channel, what a level of the drawing becomes in the light of the scene, for her skin and her clothes alike."""
    (lit, shade), (to, under) = have, want
    bright = lambda colour: float(np.dot(colour, LUMA))
    levels, reach = np.arange(256.), int(3 * SMOOTH)
    rounding = np.exp(-(np.arange(-reach, reach + 1) / SMOOTH) ** 2 / 2)
    out = []
    for k in range(3):
        top = float(lit[k])
        gain = float(to[k]) / max(top, 1.)
        at = min(top * gain, 255.)
        points = [(0., 0.), (top, at), (255., min(255. * gain, 255.))]
        if shade is not None and 1. < shade[k] < top - 1:
            ratio = max(bright(shade) / bright(lit), float(shade[k]) / top)
            dark = at * (bright(under) / max(bright(to), 1.) if under is not None else max(ratio, KEPT))
            points.insert(1, (float(shade[k]), min(dark, at)))
        curve = np.interp(levels, *np.maximum.accumulate(np.array(points), axis=0).T)
        wide = np.pad(curve, reach, mode='reflect', reflect_type='odd')      # (black and white stay where they were)
        out.append(np.convolve(wide, rounding / rounding.sum(), 'valid'))
    return np.stack(out, -1)


def light(drawn: np.ndarray, hers: np.ndarray, found: dict[str, np.ndarray], known: Tone | None, skin, thick: float) -> Callable | None:
    """What brings a drawn figure, her skin and her clothes, into the light of the scene: by how much lighter or darker her skin is drawn
    than it is there. None when the two agree.

    It is for her finished sheets: what of a drawing is hers, and where its lines run, is told in the light it was drawn in.

    Args:
        hers: Where she is.
        found: Where the segmenter has found what in the drawing.
        known: `of_hers`.
        skin: The colour of her face.
        thick: How wide her wrist is.
    """
    if not known or len(known[0]) < 4 or skin is None or (here := _drawn_skin(drawn, found, hers, skin)) is None:
        return None
    lab = _lab(drawn)
    if not (rows := _read(lab[here])):
        return None
    want, have = _mains(known), _mains(rows)
    seen = [float(_lab(np.float32(tone[0])[None, None])[0, 0, 0]) for tone in (have, want)]
    wary = ALONE if len(known[0]) > 4 else 1.
    whole = float(np.clip((abs(seen[0] - seen[1]) - SEEN * wary) / ((FULL - SEEN) * wary), 0, 1))
    if not whole:
        return None
    # (the sun on her outline stays as it is: it is much lighter than the lit part of the same skin or cloth)
    lit, rim, worn = np.full(drawn.shape[:2], 100., np.float32), far(~hers) < RIM * thick, hers & False
    for word in ('girl', *sorted(set(found) - set(BARE) - set(HER_OWN) - set(HER_HEAD))):
        there = here if word == 'girl' else found.get(word, here & False) & hers
        worn |= there & (word != 'girl')
        if (rows := _read(lab[opened(there, 2)])):
            lit[there] = _lab(np.float32(_mains(rows)[0])[None, None])[0, 0, 0]
    lit = np.where(lit < 100, lit, seen[0])
    share = whole * (1 - soft(np.float32(rim) * np.clip((lab[..., 0] - lit) / GLINT - .5, 0, 1), .7))
    # (skin in the shade is painted redder than in the light, cloth hardly: her clothes get as much darker as her skin and keep their colour)
    curve = _curve(have, want)
    bright = _curve(*([None if tone is None else np.full(3, np.dot(tone, LUMA)) for tone in of] for of in (have, want)))
    cloth = soft(np.float32(worn & ~here), .7)

    def relit(sheet: np.ndarray) -> np.ndarray:
        rows_, cols = np.nonzero(sheet[..., 3] if sheet.shape[2] > 3 else hers)
        if not len(rows_):
            return sheet
        at = slice(rows_.min(), rows_.max() + 1), slice(cols.min(), cols.max() + 1)
        old, out = np.clip(sheet[at][..., :3], 0, 255).astype(np.float32), sheet.copy()
        # (a line is as much darker than the paint it lies on as it was drawn: what the curve does to a shade is not for it)
        plain = np.maximum(cv2.morphologyEx(old, cv2.MORPH_CLOSE, disc(LINE)), 1)
        skin = np.stack([np.interp(plain[..., k], np.arange(256.), curve[:, k]) for k in range(3)], -1)
        luma = plain @ np.float32(LUMA)
        worn_ = plain * (np.interp(luma, np.arange(256.), bright[:, 0]) / luma)[..., None]
        moved = (skin + cloth[at][..., None] * (1 - TINGED) * (worn_ - skin)) * (old / plain)
        new = old + share[at][..., None] * (moved - old)
        out[at + (slice(0, 3),)] = np.rint(new) if sheet.dtype == np.uint8 else new
        return out
    return relit


def of_hers(picture: np.ndarray, found: dict[str, np.ndarray]) -> Tone:
    """The tone of her skin in the scene as it is, wherever it is bare: in the light, where it is that of her face, and in the shade.

    Args:
        found: Where the segmenter has found what in it.
    """
    size, looks = picture.shape[:2], soft(np.float32(picture), 1)
    limbs, hair = _limbs(found, size)
    face = _masked(found, ('face',), size) & ~hair
    core = opened(face, 6)
    if not core.any():
        return []
    colour = np.median(picture[core], axis=0)
    own = _lab(np.float32(colour)[None, None])[0, 0]
    out, alone = [], _skin(looks, limbs, colour).sum() < ENOUGH
    for shade, *tone, many in _read(_lab(picture)[_skin(looks, face | limbs, colour)]):
        # (between light and shade there is little of her to read a tone from, and an arm that is not of her face's is seen)
        share = float(np.clip((AS_HER_FACE[1] - abs(shade - own[0])) / (AS_HER_FACE[1] - AS_HER_FACE[0]), 0, 1))
        out.append([shade, *(float(share * a + (1 - share) * b) for a, b in zip(own[1:], tone)), many, *([1.] if alone else [])])
    return out


def clothed(drawn: np.ndarray, hers: np.ndarray, cloth: np.ndarray) -> np.ndarray:
    """The mask of her clothes with what close beside it is of their colour and not of her skin's: it leaves out the lit end of a
    collar at her neck, and that would then pass for her neck."""
    beside = hers & ~cloth & grow(cloth, COLLAR)
    bare = hers & ~cloth & ~beside
    if not beside.any() or not bare.any():
        return cloth
    at = around(beside, COLLAR + 4)
    lab, lines = _lab(drawn[at]), ink(drawn[at])
    cloth_, bare_ = cloth[at] & hers[at] & ~lines, bare[at] & ~lines
    if not cloth_.any() or not bare_.any():
        return cloth
    off = [np.hypot(*np.moveaxis(lab[..., 1:] - nearest_paint(np.float32(lab), of)[..., 1:], -1, 0)) for of in (cloth_, bare_)]
    out = cloth.copy()
    out[at] |= beside[at] & (off[0] < NEARER * off[1])
    return out


def corrected(drawn: np.ndarray, found: dict[str, np.ndarray], where: np.ndarray, hers: Tone, skin) -> np.ndarray:
    """A drawing with her bare skin in her own tone.

    Args:
        found: Where the segmenter has found what in the drawing.
        where: Where it was drawn: the rest is the rig's own paint.
        hers: `of_hers`.
        skin: The colour of her face.
    """
    if not hers or skin is None:
        return drawn
    if (here := _drawn_skin(drawn, found, where, skin)) is None:
        return drawn
    lab = _lab(drawn)
    drawn_in = _read(lab[here])
    both = sorted({shade for shade, *_ in hers} & {shade for shade, *_ in drawn_in})
    if not both:
        return drawn
    # (known only where both show that lightness; and even from one to the next, or a shade would break into patches)
    want, have = ({row[0]: (np.array(row[1:3]), row[3] if len(row) > 3 else FEW) for row in tone} for tone in (hers, drawn_in))
    off, many = np.array([want[s][0] - have[s][0] for s in both]), np.array([min(want[s][1], have[s][1]) for s in both])
    near = np.exp(-((np.array(both)[:, None] - both) / EVENS) ** 2 / 2) * many ** 2 / (many + FEW)
    by = np.c_[both, near @ off / near.sum(1, keepdims=True)]
    rows, cols = np.nonzero(grow(here, 8))
    at = slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1)
    lab, light = lab[at], lab[at][..., 0]
    off = np.linalg.norm(lab[..., 1:] - _at(light, drawn_in), axis=-1)
    share = soft(np.float32(grow(here, 2)[at]), 2) * np.clip((light - LINES) / (WHOLE - LINES), 0, 1) * np.clip((FAR - off) / (FAR - NEAR), 0, 1)
    share = share * where[at]
    lab[..., 1:] += share[..., None] * _at(soft(light, 1), by)
    out = drawn.copy()
    out[at] = np.where(share[..., None] > 0, np.rint(_rgb(lab)), drawn[at])
    return out
