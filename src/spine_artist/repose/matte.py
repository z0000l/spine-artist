"""Where a new part ends in a drawing made on a known picture.

What the part is comes from a segmenter's masks, one per word. Where it ends is one energy over the band round those masks:
labels spread through flat paint and stop at ink lines (the weights come from the drawing's own colours), pulled a little
towards "not the part" where the drawing left the picture alone, took official paint away or only darkened it, and towards
"the part" where the paint is new. What the drawing only darkened beside the part is the part's shadow: a sheet of its own,
black, as strong as the picture was darkened."""
from __future__ import annotations

import cv2
import numpy as np

from .masks import among, around, blobs, closed, disc, edges, grow, ink, nearest, nearest_paint, opened, soft, wear

SAME = 18           # a colour this close (of 255) to the picture's is the picture's own paint
FLAT = 14           # a pixel whose surroundings change less than this lies in flat paint
BAND = 12           # px beyond the segmenter's masks the part may reach
INNER = 6           # px inside them that are surely the part
PULL = .004         # how strongly the kind of paint speaks against the lines
NEW = .3            # a mask's piece counts when at least this share of it was painted anew
RIM = 8             # px: a border of new paint this narrow beside the part is the part's
CLOSE, PLAIN = 3, 40    # px beside the part where paint this far (of 255) off is new even next to a line like it
PALE = 6            # a stroke there this much darker than what lies beside it is an outline
SPECK = 200         # px: a hole or a piece smaller than this is the segmenter's mistake
DARK = .08          # a shadow somewhere darkens the picture this much
OUTLINED = .08      # a dark place this much of whose edge is a line of the drawing's own is no shadow: a shadow has no outline
LINE = 4            # px: no line is wider
FAINT = 6           # a stroke this much (of 255) darker than what lies beside it is told from a fainter one
GROUND = .1        # a shadow has at least this share of its border on the ground it falls on
SPOT = 150          # px: a shadow smaller than this that has not is none
OPEN = 30           # px of the part right beside it, no line between, that make it the part's shaded side
STROKES = .02       # nor is one with this share of new lines in it
APART = 40          # paint on the two sides of a border is told apart when it is this far off (of 255)...
MIXED = 14          # ...and a pixel this near a mixture of the two is that mixture
LIGHT = 8           # what is lighter by this much than the paint on both sides is a light, no outline
RUN = 12            # px: a smaller place of the paint beyond the part's border is none
GAP = 120           # px: a smaller hole in a part is none...
NEARLY = 8          # ...when it is this far (of 255) from the paint the rig has there


def spread(picture: np.ndarray, free: np.ndarray, one: np.ndarray, pull: np.ndarray, sigma: float = 9.,
           leak: float = 1e-4, rounds: int = 600, close: float = 1e-3) -> np.ndarray:
    """Labels from 0 to 1 over `free`: 1 on `one`, 0 elsewhere outside, as even as the picture's lines allow.

    A positive `pull` draws a pixel to 1, a negative one to 0. Solved by conjugate gradients."""
    x = one.astype(np.float32)
    ties_to = []
    for dy, dx in ((0, 1), (1, 0)):
        change = np.abs(picture - np.roll(picture, (-dy, -dx), (0, 1))).max(-1)
        weight = np.exp(-(change / sigma) ** 2) + leak
        weight[(-1, slice(None)) if dy else (slice(None), -1)] = 0
        ties_to.append((weight.astype(np.float32), dy, dx))

    def ties(v):
        out = np.zeros_like(v)
        for weight, dy, dx in ties_to:
            out += weight * np.roll(v, (-dy, -dx), (0, 1))
            out += np.roll(weight * v, (dy, dx), (0, 1))
        return out

    hold = np.abs(pull)
    diagonal = ties(np.ones_like(x)) + hold

    def apply(v):
        return np.where(free, diagonal * v - ties(v), 0)

    b = np.where(free, ties(np.where(free, 0, x)) + np.maximum(pull, 0), 0)
    u = np.where(free, .5, 0).astype(np.float32)
    r = b - apply(u)
    z = r / diagonal
    p = z.copy()
    rz = float((r * z).sum())
    start = max(float((b * b / diagonal).sum()), 1e-9)
    for _ in range(rounds):
        q = apply(p)
        a = rz / max(float((p * q).sum()), 1e-12)
        u += a * p
        r -= a * q
        z = r / diagonal
        new = float((r * z).sum())
        if new < close ** 2 * start:
            break
        p = z + new / rz * p
        rz = new
    return np.where(free, u, x)


def parted(picture: np.ndarray, area: np.ndarray, seeds: list[np.ndarray]) -> np.ndarray:
    """Which of the `seeds` each place of the `area` belongs to, by its number; -1 where none gets.

    Each seed takes what no drawn line keeps it from, then what the faintest lines do, and so on: two of them meet at the
    strongest line there is between them, however small the one and however large the other. Where nothing is drawn between, as
    beside a black sleeve, the step from one colour to the other counts for half a line."""
    darkest = picture.min(-1).astype(np.float32)
    lines = np.maximum(cv2.morphologyEx(darkest, cv2.MORPH_CLOSE, disc(LINE)) - darkest, edges(picture) / 2)
    out = np.full(area.shape, -1, np.int32)
    for n, seed in enumerate(seeds):
        out[seed & area & (out < 0)] = n
    for faintest in (*range(FAINT, 128, FAINT), 256):
        labels, stats = blobs(area & ((lines < faintest) | (out >= 0)), 4)
        held = np.zeros((len(stats), len(seeds)), bool)
        held[labels[out >= 0], out[out >= 0]] = True
        held[0] = False
        one = np.where(held.sum(1) == 1, held.argmax(1), -1)[labels]
        several = (held.sum(1) > 1)[labels] & (out < 0)
        if several.any():
            _, nearest = cv2.distanceTransformWithLabels(np.uint8(out < 0), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            of = np.full(nearest.max() + 1, -1, np.int32)
            of[nearest[out >= 0]] = out[out >= 0]
            one = np.where(several, of[nearest], one)
        out = np.where(out < 0, one, out)
    return out


def darkened(drawn: np.ndarray, picture: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much the drawing darkened the picture without changing its colour, 0 to 1, and where that is all it did."""
    ratio = (soft(drawn, 1.2) + 4) / (soft(picture, 1.2) + 4)
    dark = 1 - ratio.mean(-1)
    even = ratio.max(-1) - ratio.min(-1) < .10 + .25 * dark
    return np.clip(dark, 0, 1), (dark > .025) & (dark < .55) & even & (ratio.max(-1) < 1.01)


def shadows(drawn: np.ndarray, picture: np.ndarray, where: np.ndarray, core: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much the drawing darkened the picture, and where that is a shadow: it has neither an outline nor lines of its own.

    A sleeve's shaded corner on a white desk only darkens the desk too, and so does darker hair on unfinished lighter hair."""
    strength, dark = darkened(drawn, picture)
    dark &= where & ~core
    fresh = ink(drawn) & ~grow(ink(picture), 2)
    beyond = ~grow(core, BAND)      # what lies between is the part's own outline
    labels, stats = blobs(opened(dark, 2))
    keep = []
    for i, (x, y, w, h, area) in enumerate(stats):
        if i == 0 or area < 60:
            continue
        at = (slice(max(0, y - 5), y + h + 5), slice(max(0, x - 5), x + w + 5))
        piece = labels[at] == i
        ring = grow(piece, 4) & ~piece & beyond[at]
        if np.percentile(strength[at][piece], 90) < DARK:
            continue
        away = piece & beyond[at]
        if away.sum() >= 60 and (fresh[at][away].mean() > STROKES or grow(fresh[at], 1)[ring].mean() > OUTLINED):
            continue
        keep.append(i)
    return strength, dark & grow(among(labels, keep), 3)


def fallen(shadow: np.ndarray, own: np.ndarray, same: np.ndarray, part: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    """The shadow without what only looks like one. A shadow ends on the ground it falls on; what has none of that ground
    beside it and runs on from the part's paint without a line between is the shaded side of a flap, a small one a line.

    Args:
        own: The number of the piece that shows at each pixel of what the drawing was made on.
        same: Where the drawing left that alone.
    """
    dark, out = shadow > .03, shadow.copy()
    line = ink(drawn)
    for i in np.unique(own[dark]):
        labels, stats = blobs(opened(dark & (own == i), 2))
        for n, (x, y, w, h, area) in enumerate(stats):
            if n == 0 or area < 60:
                continue
            at = (slice(max(0, y - 8), y + h + 8), slice(max(0, x - 8), x + w + 8))
            piece = labels[at] == n
            ring = grow(piece, 6) & ~grow(piece, 1)
            open_ = grow(piece, 4) & part[at] & ~grow(line[at], 1)
            ground = (ring & same[at] & (own[at] == i) & ~part[at]).sum()
            if ground < GROUND * ring.sum() and (open_.sum() > OPEN or area < SPOT):
                out[at][grow(piece, 3) & (own[at] == i)] = 0
    return out


def left_alone(drawn: np.ndarray, picture: np.ndarray, near: np.ndarray, tolerance: int = 14) -> np.ndarray:
    """Flat patches of official paint the drawing left alone though a mask took them in: nearly all of the patch is the
    picture's own paint, and so is the line round it."""
    now, was = edges(drawn), edges(picture)
    off = np.abs(drawn - picture).max(-1)
    off = np.minimum(off, cv2.erode(off, disc(1)))
    labels, stats = blobs((now < FLAT) & near, 4)
    out = np.zeros(near.shape, bool)
    for i, (x, y, w, h, area) in enumerate(stats):
        if i == 0 or area < 60:
            continue
        at = (slice(max(0, y - 5), y + h + 5), slice(max(0, x - 5), x + w + 5))
        patch = labels[at] == i
        if (off[at][patch] <= tolerance).mean() <= .85:
            continue
        ring = grow(patch, 3) & ~grow(patch, 1) & (now[at] >= FLAT)
        if ring.sum() > 20 and ((off[at] <= tolerance + 8) & (was[at] >= 10))[ring].mean() > .55:
            out[at] |= grow(patch, 1)
    return out


def flats(drawn: np.ndarray, near: np.ndarray, behind: list[np.ndarray], tolerance: int = 11, least: int = 25) -> np.ndarray:
    """Flat patches of the drawing judged whole: -1 where the patch is the paint of something the scene has there, 1 where
    it is nothing the scene has, 0 outside flat patches.

    Noise averages out over a patch, so its mean colour tells what a pixel cannot: a white cuff before a pale wall."""
    labels, stats = blobs((edges(drawn) < FLAT) & near, 4)
    count = np.maximum(np.bincount(labels.ravel(), minlength=len(stats)), 1)
    best = np.full(len(stats), 1e9)
    for picture in behind:
        off = [np.abs(np.bincount(labels.ravel(), (drawn[..., c] - picture[..., c]).ravel(), minlength=len(stats)) / count)
               for c in range(3)]
        best = np.minimum(best, np.max(off, axis=0))
    side = np.where(best <= tolerance, -1, 1)
    side[stats[:, 4] < least] = 0
    side[0] = 0
    return side[labels].astype(np.int8)


def _core(masks: list[np.ndarray], changed: np.ndarray) -> np.ndarray:
    """The pieces of the segmenter's masks the drawing painted anew: the same word finds the official parts too."""
    core = np.zeros(changed.shape, bool)
    for mask in masks:
        mask = mask | closed(mask, 4) & changed     # a crack in it, not what shows between two fingers
        labels, stats = blobs(wear(mask, 3))
        for i in range(1, len(stats)):
            if stats[i, 4] > 60:
                piece = labels == i
                if (changed & piece).sum() > NEW * stats[i, 4]:
                    core |= grow(piece, 3) & mask
    if not core.any():
        return core
    return _filled(core | closed(core, 4) & changed, SPECK)


def _filled(mask: np.ndarray, below: float) -> np.ndarray:
    """The mask with its holes smaller than `below` pixels closed."""
    labels, stats = blobs(~mask, 4)
    return mask | among(labels, [i for i in range(1, len(stats)) if stats[i, 4] < below])


def matte(drawn: np.ndarray, picture: np.ndarray, masks: list[np.ndarray], others: np.ndarray, gone: np.ndarray,
          same: np.ndarray, old: np.ndarray, behind: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The new part, its shadow and the other new paint.

    Args:
        drawn: The drawing.
        picture: What it was drawn on: the scene without the old part.
        masks: What the segmenter found for the part's words.
        others: What it takes for hair or a face.
        gone: Where the drawing shows what lay behind official paint.
        same: Where it left the picture alone.
        old: Where the old part lay; what shows there now is new to the picture though it is not the new part's.
        behind: The scene with its uppermost pieces taken away (`scene.behind`).

    Returns:
        The part as a mask; how strong its shadow is, 0 to 1; and where else the drawing holds paint the scene has not.
    """
    shape = same.shape
    nothing = np.zeros(shape, np.float32)
    changed = ~same
    core = _core(masks, changed)
    if not core.any():
        return core, nothing, changed & ~gone
    others = wear(others, 2) & ~core
    alone = left_alone(drawn, picture, grow(core, BAND))
    # (a grey shadow on a desk is by chance the colour of the wall behind it: what only darkens is a shadow before all else)
    strength, dark = shadows(drawn, picture, changed, core)
    gone = gone & ~dark
    new = changed & ~gone & ~dark
    # new paint that hangs on the part though no word named it: a flap, a ribbon, a saucer
    labels, stats = blobs(opened(new & ~wear(core, 2), 1))
    more = among(labels, [i for i in set(np.unique(labels[grow(core, 3)])) - {0} if stats[i, 4] >= 150])
    near = (grow(core, BAND) | grow(more, 3)) & ~others
    wide = grow(core | changed & old, 3 * BAND) | near
    at = around(wide, 0)
    one = wear(core, INNER) & ~grow(alone, 2)
    free = near & ~one
    pull = np.where((new & ~old) | core, PULL, np.where(same | gone | dark, -PULL, 0)).astype(np.float32)
    pull[core & (same | gone)] = PULL / 2   # the segmenter's word counts where the paint cannot tell: a white cuff before a white wall
    pull[alone] = -.1
    whole = flats(drawn[at], wide[at], [picture[at]] + [b[at] for b in behind])
    part = pull[at]
    part[(whole > 0) & ~dark[at]] = PULL
    part[(whole < 0) & ~core[at]] = -PULL
    pull[at] = part
    label = np.zeros(shape, bool)
    label[at] = spread(drawn[at], free[at], one[at], pull[at]) > .5
    label = opened(label, 1)
    labels, stats = blobs(label)
    if len(stats) < 2:
        return np.zeros(shape, bool), nothing, changed & ~gone
    label = among(labels, [i for i in range(1, len(stats)) if stats[i, 4] > max(SPECK, .01 * stats[1:, 4].max())])
    label = _filled(label, 60)
    own = np.zeros(shape, bool)
    own[at] = whole > 0
    label = _to_its_lines(label, drawn, changed & ~others, own & ~others, dark)
    label = closed_round(label, core, own & ~others, alone, same)
    # the whole width of its own outline
    label |= grow(label, 2) & ink(drawn) & changed & ~gone & ~alone
    label = soft(label, 1) > .5
    cast = opened(dark & ~label, 2)
    labels, stats = blobs(cast)
    keep = [i for i in set(np.unique(labels[grow(label, 5)])) - {0}
            if stats[i, 4] >= 150 and np.median(strength[labels == i]) < .45]
    cast = among(labels, keep)
    shadow = _to_the_lines(cast, strength, drawn, picture) * ~label
    # a flat patch is new or not as a whole, by its mean colour: a pixel of a pale sleeve is a pale desk's as well
    rest = changed & ~gone
    rest[at] = np.where(whole > 0, True, np.where(whole < 0, False, rest[at]))
    return label, shadow, rest & ~label & (shadow < .02)


def whole(part: np.ndarray, drawn: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """The part with its gaps filled: small holes, and nicks a pixel or two wide along its edge, where the drawing has nearly the
    paint that is there anyhow (a white seam before a pale wall) and yet is not that paint."""
    off = np.abs(drawn - seen).max(-1)
    labels, stats = blobs(~part, 4)
    # (the place between two fingers shows what is behind them)
    holes = [i for i in range(1, len(stats)) if stats[i, 4] < GAP and off[labels == i].mean() > NEARLY]
    return part | among(labels, holes) | closed(part, 2) & (off > NEARLY)


def rim(part: np.ndarray, drawn: np.ndarray, seen: np.ndarray, others: np.ndarray,
        patched: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What of the drawing beside the part nothing shows yet: a narrow border, its outline above all, is the part's, but not
    where the paint beyond it runs on: a frill drawn a little wider than it is.

    Args:
        seen: What the still shows with everything else put back.
        others: Hair and face, whose own lines a drawing moves a little.
        patched: Where that is the drawing's own paint, so that no line of it can be a pixel off.

    Returns:
        The part with its border, where the paint beyond it runs on though the still does not show it there, and where that
        paint is a light along its edge.
    """
    at = around(part, RIM + 4)
    now, near = part[at], grow(part[at], RIM)
    off = nearest(drawn[at], seen[at]) > SAME
    # (a line may lie a pixel off, so a line beside another is taken for it; right at the part it is its outline's end)
    off |= grow(now, CLOSE) & (np.abs(drawn[at] - seen[at]).max(-1) > np.where(patched[at], SAME, PLAIN))
    # (nor need its outline be dark: a pale stroke right beside it, where the still has no line, is its)
    pale = grow(now, CLOSE) & ink(drawn[at], PALE) & (np.abs(drawn[at] - seen[at]).max(-1) > PALE) & ~grow(ink(seen[at]), 2)
    off |= closed(now | pale, 1)
    off &= near & ~now & ~(others[at] & ~grow(now, 3))
    labels, _ = blobs(off | now, 4)
    out = part.copy()
    out[at] |= among(labels, list(set(np.unique(labels[now])) - {0})) & (off | now)
    none = np.zeros(part.shape, bool)
    same = none.copy()
    same[at] = nearest(drawn[at], seen[at]) <= SAME
    out = closed_round(out, out, none, none, same)
    out[at] = whole(out[at], drawn[at], seen[at])
    runs, light = none.copy(), none
    runs[at], light[at] = _runs_on(drawn[at], seen[at], part[at], out[at], patched[at])
    return out & ~runs, runs, light


def _runs_on(drawn: np.ndarray, seen: np.ndarray, part: np.ndarray, whole: np.ndarray,
             patched: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the border between `part` and `whole` is the paint of what lies beyond, or more that than the part's: it is a
    mixture with little of the part in it, or lighter than both, as no outline is (the light along a knee's edge; second)."""
    core, away = wear(part, 1), ~grow(whole, 1)
    if not core.any() or not away.any():
        return np.zeros(part.shape, bool), np.zeros(part.shape, bool)
    theirs = nearest_paint(drawn, away)
    runs, light = np.zeros(part.shape, bool), np.ones(part.shape, bool)
    for mine in (nearest_paint(drawn, core), nearest_paint(drawn, part)):
        way = mine - theirs
        share = np.clip(((drawn - theirs) * way).sum(-1) / np.maximum((way ** 2).sum(-1), 1), 0, 1)
        mixed = np.abs(theirs + share[..., None] * way - drawn).max(-1) <= MIXED
        light &= drawn.mean(-1) > np.maximum(mine.mean(-1), theirs.mean(-1)) + LIGHT
        runs |= (np.abs(way).max(-1) > APART) & mixed & (share < .5)
    border = whole & ~part
    lacks = np.abs(theirs - seen).max(-1) > SAME
    light &= border & (lacks | patched)
    runs = runs & border & lacks & ~ink(drawn, PALE) | light
    # (else a strip a pixel or two wide is a line drawn a little finer than it is)
    labels, stats = blobs(runs)
    lights = np.bincount(labels[light], minlength=len(stats))
    wide = set(np.unique(labels[opened(runs, 1)]))
    runs = among(labels, [i for i in range(1, len(stats)) if stats[i, 4] >= RUN and i in wide or lights[i] >= RUN])
    return runs, light & runs


def _to_the_lines(cast: np.ndarray, strength: np.ndarray, drawn: np.ndarray, picture: np.ndarray) -> np.ndarray:
    """A shadow's strength going on to the lines beside it, where a line moved by a pixel hides how much darker it is."""
    if not cast.any():
        return np.zeros(cast.shape, np.float32)
    darker = drawn.mean(-1) < .97 * picture.mean(-1)
    whole = cast | (grow(cast, 7) & (darker | grow(cast, 3)))
    at = around(whole, 4)
    known = np.uint8(np.clip(strength[at] * 255, 0, 255))
    out = np.zeros(cast.shape, np.float32)
    out[at] = cv2.inpaint(known, np.uint8(whole[at] & ~cast[at]), 3, cv2.INPAINT_TELEA) / 255. * soft(whole[at], 1)
    return out


def _to_its_lines(label: np.ndarray, drawn: np.ndarray, changed: np.ndarray, own: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """The part's flat paint going on past the band is the part's as long as no line lies between them."""
    level = edges(drawn) < FLAT
    for _ in range(3):
        labels, stats = blobs(level & (changed | own) & ~label & ~dark, 4)
        seam = grow(label, 1) & ~label
        touching = np.bincount(labels[seam].ravel(), minlength=len(stats))
        size, more = label.sum(), []
        for i in range(1, len(stats)):
            if touching[i] >= 5 and 20 <= stats[i, 4] < .05 * size:
                x, y, w, h = stats[i, :4]
                box = slice(max(0, y - LINE), y + h + LINE), slice(max(0, x - LINE), x + w + LINE)
                if touching[i] > .6 * (grow(labels[box] == i, LINE) & seam[box]).sum():
                    more.append(i)
        if not more:
            break
        label = label | among(labels, more)
    return label


def closed_round(label: np.ndarray, core: np.ndarray, own: np.ndarray, alone: np.ndarray, same: np.ndarray) -> np.ndarray:
    """What a mask took in, or nothing behind can explain, is the part's when the part closes round it; and so is a small
    gap it closes round (between a wrist and a cuff), unless what it was drawn on shows there, as between two fingers."""
    for _ in range(2):
        labels, stats = blobs((core | own) & ~label & ~alone, 4)
        for i in range(1, len(stats)):
            if stats[i, 4] >= 12:
                piece = labels == i
                rim = grow(piece, 1) & ~piece
                if (rim & label).sum() > .55 * rim.sum():
                    label = label | piece
    labels, stats = blobs(closed(label, 8) & ~label, 4)
    least = .01 * label.sum()
    for i in range(1, len(stats)):
        if 12 <= stats[i, 4] <= least:
            piece = labels == i
            if same[piece].mean() > .5:
                continue
            rim = grow(piece, 1) & ~piece
            if (rim & label).sum() > .6 * rim.sum():
                label = label | piece
    return label
