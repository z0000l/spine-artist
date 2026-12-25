"""The paint of a new part's sheets: its own, what goes on under the pieces it ends at, its soft outline, its shadow."""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from .edge import edge
from .masks import among, around, blobs, closed, deep, disc, far, grow, ink, nearest_paint, opened, soft, wear
from .matte import _filled
from .order import ASIDE, BAND, SLIP, _beyond, _ends, outlines

EDGE = 2            # px on either side of a part's border where the drawing mixed it with what lies beneath
REACH = 3           # px from there in which its own paint is looked for
BESIDE = 2          # px beside a new part where a patch cannot take the drawing's paint: the part's outline is in it
EXPLAINED = 14      # a colour (of 255) this near a mixture is that mixture
LIKE = 20           # a paint this near the ground's cannot be told from it...
COVER = .8          # px: ...and ends this softly
LINE = 2            # px: the outline round new clothes
HOLE = 24           # px: a smaller hole in a patch is the segmenter's
SMOOTH = 6          # px along it over which its paint is evened
NEARER = 6          # a line's paint a px further off is worth this much (of 255) less
ALIKE = 30          # paint this far (of 255) from the paint beyond the edge goes on there
USUAL = (25, 55)    # which of its own lines' paint a new line takes, in percent from the darkest
UNLINED, LINED = .3, .6     # what `edge` says where the drawing has no line, and where it has one
DARKER = .65        # the line of a cloth that is itself darker than the lines, as a share of its paint
WEAK, ENOUGH = .35, .7      # a line so much of the way from the paint beside it to that of the other lines is none yet, and is one of them
HINT = .06          # and one that is no more than this is not even a faint one
NEARBY, TOLD, FEW = 24, 24., .0015     # px: how far along an outline its lines are one; so different paints tell an outline; so few lines are none
ROUND = 5           # px round a pixel that say how clothes go on there
ALONG = 1.6         # how much more those say that lie along the lines from it
PLAIN = 30          # a change of paint (squared) below this shows no line
LEAST = .06         # a cover below this is the drawing's noise
SAME = .06          # the tints of one cloth in light and in shade differ less
FAINT = .03         # a shadow fainter than this is none
SEAM = 8            # px beside a patch in which the rig's own paint says its tone
STEP = 64           # (of 255) further from the drawing's it is no tone, but light where the drawing has shade


def carried_on(picture: np.ndarray, known: np.ndarray) -> np.ndarray:
    """The paint at `known` carried on over the rest of the picture. Nothing else is looked at: what lies beside a piece in the
    drawing is another piece's paint, and would show as soon as the two part."""
    picture = np.uint8(np.clip(picture, 0, 255))
    return cv2.inpaint(picture, np.uint8(~known), 3, cv2.INPAINT_TELEA) if known.any() else picture


def smoothly_on(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Values known here and there, carried smoothly over all the rest."""
    values, share = np.where(known[..., None], values, 0).astype(np.float32), known.astype(np.float32)
    if known.all() or not known.any() or min(known.shape) < 2:
        return values if known.all() else np.full_like(values, values[known].mean(0) if known.any() else 0)
    size = (known.shape[1] + 1) // 2, (known.shape[0] + 1) // 2
    small, had = cv2.resize(values, size, interpolation=cv2.INTER_AREA), cv2.resize(share, size, interpolation=cv2.INTER_AREA)
    rest = smoothly_on(small / np.maximum(had, 1e-6)[..., None], had > 0)
    return np.where(known[..., None], values, cv2.resize(rest, known.shape[::-1], interpolation=cv2.INTER_LINEAR))


def _span(paint: np.ndarray) -> np.ndarray:
    """How much the paint changes round each pixel."""
    return (cv2.dilate(paint, disc(BESIDE)).astype(np.float32) - cv2.erode(paint, disc(BESIDE))).max(-1)


def met(picture: np.ndarray, patch: np.ndarray, paint: np.ndarray, beside: np.ndarray) -> np.ndarray:
    """A patch in the tone of the rig's own paint where it ends at that: the drawing has the room in the shade of her new pose
    there, and a step would show between the two.

    Args:
        paint: What the rig shows of the same piece.
        beside: Where that is seen, in the drawing as in the rig.
    """
    at = around(grow(patch, SEAM), 2)
    off = paint[at].astype(np.float32) - picture[at][..., :3]
    seam = (beside & grow(patch, SEAM) & ~grow(patch, 1))[at] & (np.abs(off).max(-1) < STEP)
    # (at the outline of a thing the two differ by where it lies, a pixel to the side, not by their tone)
    plain = seam & np.all([_span(np.uint8(p[at][..., :3])) < STEP / 2 for p in (paint, picture)], axis=0)
    seam = plain if plain.sum() >= SEAM else seam
    if seam.sum() < SEAM:
        return picture
    off = smoothly_on(off, seam)
    out = picture.copy()
    out[at + (slice(3),)] = np.uint8(np.clip(np.rint(picture[at][..., :3] + soft(off, 2)), 0, 255))
    return out


def straight_on(picture: np.ndarray, known: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """The same for clothes, at `wanted`: every stripe, fold and outline goes on the way it went where it was last seen.

    Pixel by pixel outwards, each is a mean of those round it that have paint already, above all of those that lie from it
    along the way of the lines there."""
    out = picture.astype(np.float32)
    todo = wanted & ~known
    if not known.any() or not todo.any():
        return out
    # which way the lines run: from how the paint changes, of known pixels alone
    grey = out.mean(-1) * known
    share = np.maximum(soft(known.astype(np.float32), 1), 1e-3)
    grey = soft(grey, 1) / share
    down, right = (cv2.Sobel(grey, cv2.CV_32F, *way, ksize=3) for way in ((0, 1), (1, 0)))
    sure = wear(known, 1)
    changes = np.dstack([down * down, down * right, right * right]) * sure[..., None]
    weight = np.maximum(soft(sure.astype(np.float32), 2), 1e-3)[..., None]
    changes = soft(changes, 2) / weight
    away = far(known)
    dy, dx = (d.ravel() for d in np.mgrid[-ROUND:ROUND + 1, -ROUND:ROUND + 1])
    near = (np.hypot(dy, dx) <= ROUND) & (np.hypot(dy, dx) > 0)
    dy, dx = dy[near], dx[near]
    long = np.hypot(dy, dx)
    done = known.copy()
    ys, xs = np.nonzero(todo)
    order = np.argsort(away[ys, xs], kind='stable')
    ys, xs = ys[order], xs[order]
    ends = np.searchsorted(away[ys, xs], np.arange(1, float(away[ys, xs].max()) + 2))
    start = 0
    for end in ends:
        y, x = ys[start:end], xs[start:end]
        start = end
        if not len(y):
            continue
        ny, nx = y[:, None] + dy, x[:, None] + dx
        inside = (ny >= 0) & (ny < known.shape[0]) & (nx >= 0) & (nx < known.shape[1])
        ny, nx = ny.clip(0, known.shape[0] - 1), nx.clip(0, known.shape[1] - 1)
        has = (inside & done[ny, nx]).astype(np.float32)
        found = has.any(1)
        there = changes[ny, nx]
        a, b, c = (there * (has / long)[..., None]).sum(1).T / np.maximum((has / long).sum(1), 1e-6)
        turn = .5 * np.arctan2(2 * b, a - c)            # the way across the lines
        clear = np.hypot(a - c, 2 * b) / (a + c + PLAIN)
        across = dy * np.cos(turn)[:, None] + dx * np.sin(turn)[:, None]
        share = has / long * np.exp(-.5 * (across * (clear * ALONG)[:, None]) ** 2) + has * 1e-6
        total = np.maximum(share.sum(1), 1e-12)[:, None]
        at = y[found], x[found]
        out[at] = ((out[ny, nx] * share[..., None]).sum(1) / total)[found]
        changes[at] = np.stack([a, b, c], 1)[found]
        done[at] = True
    left = todo & ~done
    if left.any():
        out[left] = nearest_paint(out, done)[left]
    return out


def extent(part: np.ndarray, band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where a part's sheet has paint: the part, what goes on under other pieces (`band`) and its soft edge; and where that
    is hidden."""
    hidden = band & ~part
    return part | hidden | grow(part, EDGE) & ~grow(hidden, EDGE), hidden


def unmixed(drawn: np.ndarray, beneath: np.ndarray, inner: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The part's own paint and its cover at the pixels `at`, where the drawing mixed it with what lies beneath.

    What lies beneath is known, so the mixture can be undone: of the paints a little further in, the one that explains the
    pixel best over `beneath` is the part's. Laid over the same ground it gives the drawing again; over another, no fringe.

    Returns:
        The paint, the cover from 0 to 1, and whether a paint was found that explains the pixel, one row per pixel of `at`.
    """
    ys, xs = np.nonzero(at)
    dy, dx = (d.ravel() for d in np.mgrid[-REACH:REACH + 1, -REACH:REACH + 1])
    near_y, near_x = ys[:, None] + dy, xs[:, None] + dx
    outside = (near_y < 0) | (near_y >= at.shape[0]) | (near_x < 0) | (near_x >= at.shape[1])
    near_y, near_x = near_y.clip(0, at.shape[0] - 1), near_x.clip(0, at.shape[1] - 1)
    here, ground = drawn[ys, xs][:, None], beneath[ys, xs][:, None]
    way = drawn[near_y, near_x] - ground
    cover = np.clip(((here - ground) * way).sum(-1) / np.maximum((way ** 2).sum(-1), 1), 0, 1)
    off = np.abs(ground + cover[..., None] * way - here).max(-1) + .5 * np.hypot(dy, dx)
    off[outside | ~inner[near_y, near_x]] = 1e6
    best = off.argmin(1)
    rows = np.arange(len(ys))
    return drawn[near_y[rows, best], near_x[rows, best]], cover[rows, best], off[rows, best] < EXPLAINED


def part_sheet(drawn: np.ndarray, part: np.ndarray, hidden: np.ndarray, beneath: np.ndarray,
               covers: np.ndarray | None = None) -> np.ndarray:
    """The part's paint as one sheet (RGBA, straight alpha), whole: what the drawing shows of it, what goes on under other
    pieces, and its soft edge.

    Args:
        drawn: The drawing.
        part: Where the part is in it.
        hidden: Where it goes on under other pieces (`extent`).
        beneath: What the still shows without the part.
        covers: Where it lies over a piece that it goes on under elsewhere: there its outline is its own.
    """
    at = around(grow(part, BAND + 30), 4)
    colour = drawn.copy()
    # (beside a piece it goes on under, the drawing mixed that piece's line in; the piece brings the line itself)
    own = part & ~grow(hidden, EDGE)
    if covers is not None:
        own |= covers
    colour[at] = np.where(own[at][..., None], drawn[at], carried_on(drawn[at], (wear(part, 1) & own)[at]))
    cover = np.where(part | hidden, 1., 0.).astype(np.float32)
    edge = grow(part, EDGE) & ~wear(part, EDGE) & ~grow(hidden, EDGE)
    paint, share, told = unmixed(drawn, beneath, wear(part, 1), edge)
    # a paint like the ground says nothing about its cover: there the edge is only softened
    plain = np.abs(paint - beneath[edge]).max(-1) < LIKE
    share = np.where(plain, soft(part, COVER)[edge], np.where(share < LEAST, 0, share))
    mine = part[edge]
    colour[edge] = np.where(told[:, None], paint, drawn[edge])
    cover[edge] = np.where(told, share, mine)
    return np.uint8(np.rint(np.clip(np.dstack([colour, cover * 255]), 0, 255)))


def _to_the_edge(picture: np.ndarray, within: np.ndarray, own: np.ndarray) -> np.ndarray:
    """A picture with its last px before an edge, which a drawing mixed with what lies beyond, in the paint next to it that is
    wholly inside: the line's where one runs there."""
    ys, xs = np.nonzero(own & (within < .5))
    dy, dx = (d.ravel() for d in np.mgrid[-EDGE:EDGE + 1, -EDGE:EDGE + 1])
    ny, nx = (ys[:, None] + dy).clip(0, own.shape[0] - 1), (xs[:, None] + dx).clip(0, own.shape[1] - 1)
    inner = own[ny, nx] & (within[ny, nx] >= .5)
    tone = picture[ny, nx].min(-1) + NEARER * np.hypot(dy, dx) + np.where(inner, 0, 1e6)
    rows, best = np.arange(len(ys)), tone.argmin(1)
    out, found = picture.copy(), inner[rows, best]
    out[ys[found], xs[found]] = picture[ny[rows, best], nx[rows, best]][found]
    return out


def _whole(within: np.ndarray) -> np.ndarray:
    """How far inside each pixel lies, without pinholes: a line would run round each."""
    outside = within <= 0
    labels, stats = blobs(outside)
    holes = among(labels, [i for i in range(1, len(stats)) if stats[i, 4] < HOLE])
    if not holes.any():
        return within
    return np.where(grow(holes, LINE + 2), np.maximum(within, far(outside & ~holes) - .5), within)


def _ink_of(even: np.ndarray, lined: np.ndarray, mine: np.ndarray, beside: np.ndarray, rim: np.ndarray, light) -> np.ndarray:
    """The paint of a line along the outline `rim`: what the middle of the lines has that the drawing itself draws round the same
    cloth, round a white shirt that of the shirt's and round dark trousers that of theirs (`mine`: the paint inside of the rim;
    `beside`: that beyond it, which is no line, however dark)."""
    tint = mine / np.maximum(np.linalg.norm(mine, axis=-1, keepdims=True), 1)
    dark = light(even)
    middle = rim & (dark <= cv2.erode(np.where(rim, dark, 255).astype(np.float32), np.uint8(disc(LINE))) + 1) & (np.minimum(light(mine), light(beside)) - dark > PLAIN)
    middle = middle & (lined > .5) if (middle & (lined > .5)).any() else middle
    if not middle.any():
        return mine
    out, left = np.zeros_like(even), rim.copy()
    while left.any():
        cells, counts = np.unique(np.floor(tint[left] / SAME).astype(int), axis=0, return_counts=True)
        usual = np.median(tint[left & (np.floor(tint / SAME).astype(int) == cells[counts.argmax()]).all(-1)], axis=0)
        cloth = np.abs(tint - usual).max(-1) < SAME
        its = middle & cloth if (middle & cloth).sum() >= 2 * HOLE else middle
        spot = left & cloth
        if its is middle:       # (its own paint, as dark as the lines round the others, or darker than itself where that is dark)
            out[spot] = mine[spot] * min(DARKER, float(np.median(dark[its]) / max(np.median(light(mine)[spot]), 1)))
            left &= ~cloth
            continue
        least, most = np.percentile(dark[its], USUAL)
        its = its & (dark >= least) & (dark <= most)
        share = soft(its, SMOOTH)[..., None]
        paint_ = np.where(share > .001, soft(even * its[..., None], SMOOTH) / np.maximum(share, .001), nearest_paint(even, its))
        out[spot] = paint_[spot]
        left &= ~cloth
    return nearest_paint(out, rim)


def cloth_sheet(drawn: np.ndarray, part: np.ndarray, hidden: np.ndarray, covers: np.ndarray, hers: np.ndarray,
                mates: np.ndarray, gave_up: np.ndarray | None = None, seen: np.ndarray | None = None,
                sure: np.ndarray | None = None) -> np.ndarray:
    """The same for new clothes and what of her they leave bare: what goes on unseen goes straight on, and the whole ends where
    the drawing's own line does (`edge`), in that line's own paint.

    Where the drawing has none, as between white cloth and a white window, a line is put in the paint of the others; but not
    where she goes on beyond it (`hers`: what else of her there is) in the same paint, as skin does, nor before another
    piece of the drawing (`mates`), which has every line there is between the two. Where a hand gave up what the old sleeve hid
    of it (`gave_up`), the drawing goes on with that hand: its paint is meant, however near the hand is. So is it where nothing
    covers a narrow end between this and what lies over it (`seen`), and beside another new layer (`sure`), for the line between
    the two is that one's already: a fold along an arm is the dress's."""
    whole = part | hidden
    at = around(grow(whole, EDGE), 4 * SMOOTH)
    drawn, part, hidden, covers, hers, mates, inside, gave_up, seen, sure = (
        whole[at] & False if picture is None else picture[at]
        for picture in (drawn, part, hidden, covers, hers, mates, whole, gave_up, seen, sure))
    ends = edge(_filled(inside, HOLE), drawn, part & ~grow(hidden, EDGE))       # (a line would run round a pinhole)
    hidden = hidden | grow(hidden, EDGE) & ~inside      # (its edge comes out a little beyond it)
    within = _whole(ends.within)
    inside = within > 0
    part = inside & ~hidden
    own = part & ~grow(hidden, EDGE) | covers & part
    theirs, its = hidden & ~grow(part, EDGE), part & ~grow(hidden, ASIDE)
    if theirs.any() and its.any():      # what hides it was drawn a little aside: its outline, all beyond that, and what has its paint
        cover, mine = nearest_paint(drawn, theirs), nearest_paint(drawn, its)
        own &= ~(part & ~gave_up & grow(hidden, ASIDE) & (np.abs(drawn - cover).max(-1) < np.abs(drawn - mine).max(-1)))
        own &= ~grow(closed(hidden | outlines(drawn, part, hidden), ASIDE // 2), 1)
    sure &= part & ~grow(hidden, EDGE)
    onward = straight_on(drawn, wear(part, 1) & (own | sure & ~grow(ink(drawn), 1)), grow(inside & ~own, 3))
    # (where it comes out from behind that, its own outline begins, though the other one is still near: it stays, but tells nothing
    # of how the paint goes on)
    own = own | part & (far(~whole[at]) < far(hidden)) | part & seen | sure
    # (up to the line of another new layer goes what lies beside it, a fold too)
    if sure.any():
        onward = np.where((part & ~own & grow(sure, EDGE + 1))[..., None], nearest_paint(drawn, own), onward)
    colour = np.where(own[..., None], drawn, onward)
    colour = _to_the_edge(colour, within, own)
    line = own & (within < LINE + 1) & ink(drawn)
    if line.any():
        light = lambda paint: paint @ np.float32([.3, .59, .11])
        even = soft(drawn, 1)
        beside, mine = (nearest_paint(even, there) for there in (~grow(inside, 2 * EDGE), wear(part, 2 * EDGE)))
        ink_ = _ink_of(soft(drawn, .6), ends.lined, mine, beside, part & ~grow(hidden, EDGE) & (within < LINE + 1), light)
        alike = grow(hers & ~inside, 2 * EDGE) & (np.abs(beside - mine).max(-1) < ALIKE)
        plain = part & (within < 1) & (alike | grow(mates & ~inside, 2 * EDGE))
        # (a line that is hardly darker than her clothes is none either: beside the others it looks forgotten. Where those near by
        # are as faint, that is how it is drawn: light falls on that side of a leg)
        shown = part & ~grow(hidden, EDGE)
        rim = shown & (within < LINE + 1)
        there = cv2.erode(np.where(rim, light(soft(drawn, .6)), 255).astype(np.float32), np.uint8(disc(LINE)))
        there = soft(there * rim, SMOOTH) / np.maximum(soft(rim, SMOOTH), 1e-3)
        depth = (light(mine) - there) / np.maximum(light(mine) - light(ink_), 1)
        faint = shown * np.clip((ENOUGH - depth) / (ENOUGH - WEAK), 0, 1)
        none = np.clip((LINED - ends.lined) / (LINED - UNLINED), 0, 1)
        # (as its own lines near by where one stands out, for neither a dark floor behind her nor an edge without a line tells; far
        # from them as all of them, but where the paints are alike it needs one)
        told = np.abs(beside - mine).max(-1) >= TOLD
        lines = rim & (within < 1) & (light(beside) > there)
        lines = lines * np.clip(depth / HINT - 1, 0, 1).astype(np.float32)
        deep_ = np.clip(depth, 0, 1) * lines
        all_ = deep_.sum() / lines.sum() if lines.sum() > HOLE else 1
        usual = (soft(deep_, NEARBY) + FEW * np.where(told, all_, 1)) / (soft(lines, NEARBY) + FEW)
        lacks = np.maximum(none, faint) * np.clip((usual - WEAK) / (ENOUGH - WEAK), 0, 1)
        lacks *= 1 - soft(grow(plain, LINE + 1), 1)
        colour += (np.minimum(colour, ink_) - colour) * (np.clip(LINE + .5 - within, 0, 1) * lacks)[..., None]
    out = np.zeros(whole.shape + (4,), np.float32)
    out[at] = np.dstack([np.where(inside[..., None], colour, nearest_paint(colour, inside)), np.clip(within + .5, 0, 1) * 255])
    return np.uint8(np.rint(np.clip(out, 0, 255)))


def tinted(shadow: np.ndarray, drawn: np.ndarray, ground: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The one paint a shadow is, and how much of it lies at every pixel. Drawn shadows are seldom black: on white cloth they
    are violet, on skin red, and black there would be a grey stain.

    Args:
        shadow: How much the drawing darkened the ground (`matte.matte`).
        ground: What it falls on.
    """
    at = shadow > 2 * FAINT
    if not at.any():
        return np.zeros(3, np.float32), shadow
    lost = 1 - (soft(drawn, 1.2)[at] + 4) / (soft(ground, 1.2)[at] + 4)
    ways = np.clip(np.median(lost / shadow[at][:, None], axis=0), 0, None)      # how strongly each channel is darkened
    most = max(float(ways.max()), 1.)
    return np.float32(ground[at].mean(0) * (1 - ways / most)), np.clip(shadow * most, 0, 1)


def shadow_sheet(shadow: np.ndarray, part: np.ndarray, tint: np.ndarray) -> np.ndarray:
    """The part's shadow in its paint (`tinted`), going on a little under the part (`part`: where a sheet of it lies over the
    shadow)."""
    known = np.uint8(np.clip(shadow * 255, 0, 255))
    under = grow(shadow > FAINT, 20) & part
    at = around(grow(shadow > FAINT, 24), 4)
    deep = known.copy()
    deep[at] = cv2.inpaint(known[at], np.uint8(under[at]), 3, cv2.INPAINT_TELEA)
    out = np.zeros(shadow.shape + (4,), np.uint8)
    out[..., :3] = np.rint(np.clip(tint, 0, 255))
    out[..., 3] = np.where(under, deep, known)
    return out


def _onward(patch: np.ndarray, reach: int) -> np.ndarray:
    """A patch with what lies as near to it as it is wide there, up to `reach` px: the end of a thin strand is no fan."""
    out = patch
    for half in range(3, reach // 2 + 1):
        core = opened(patch, half)
        if not core.any():
            break
        out = out | grow(core, 2 * half)
    return out


def _between(patch: np.ndarray, above: np.ndarray) -> np.ndarray:
    """A patch with what lies beside it under sheets that are all round it there: the gap between an arm and her side ends in a
    point, and the hair behind it does not. Never as far as another edge of those sheets."""
    free, out = deep(closed(patch | above, 2)), patch       # (the soft edge between two of them is no end)
    for reach in range(6, BAND + SLIP, 4):
        core = patch & (free > reach + SLIP)
        if not core.any():
            break
        out = out | grow(core, reach)
    return closed(out, 2)


def _past_its_outline(patch: np.ndarray, above: np.ndarray, lacks: np.ndarray) -> np.ndarray:
    """Where a patch would not be if the outline it has in the drawing went straight on under what lies over it: each piece of it
    by its own outline, as far as no other piece is nearer. (A thin strand is all end, and has no outline to go on.)"""
    rim = patch & grow(lacks & ~patch, 1)
    runs, wide = rim & grow(above & ~patch, 2), grow(patch & (deep(patch) > ROUND + 1), 3 * ROUND)
    labels, stats = blobs(patch)
    whose = np.int32(nearest_paint(np.repeat(np.float32(labels)[..., None], 3, 2), patch)[..., 0]) if patch.any() else labels
    out = np.zeros(patch.shape, bool)
    for n in range(1, len(stats)):
        mine = labels == n
        ends = [end for end in _ends(mine, rim & mine, runs & mine) if wide[int(end.at[0]), int(end.at[1])]]
        out |= _beyond(ends, mine) & (whose == n) & ~patch
    return out


def patch_sheet(drawn: np.ndarray, patch: np.ndarray, over: np.ndarray, above: np.ndarray, part: np.ndarray,
                beside: np.ndarray, lacks: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """What the drawing shows of an official piece where the old part lay, going on a little under what lies over it.

    Args:
        patch: Where the drawing painted the piece anew.
        over: Where patches of higher pieces lie.
        above: Where those sheets of the new part lie that are drawn over it.
        part: Where the drawing shows the new part.
        beside: Where it mixed that part's outline into what lies beside it.
        lacks: Beside new clothes, which slide further: where the piece has no paint of its own.
    """
    full = patch | grow(patch, 6) & (above | over) | _onward(patch, 20) & above
    if lacks is not None:
        full = grow(patch, 6) & above | (_onward(patch, BAND) | _between(patch, above)) & above & lacks
        full = _filled(patch | grow(patch, 6) & over | full & ~_past_its_outline(patch, above, lacks), HOLE)
    at = around(grow(full, 4), 4)
    known = patch & ~part & ~beside
    known = known if known.sum() > 20 else patch
    if lacks is not None:       # (a line runs along the patch's end, not on from it)
        for plain in (known & ~grow(ink(drawn), 1), wear(patch, 2) & known):       # (nor on from its soft edge)
            known = plain & known if (plain & known).sum() > 20 else known
    colour = drawn.copy()
    unseen = ~known & (above | over | part | beside | full & ~patch)
    colour[at] = np.where(unseen[at][..., None], carried_on(drawn[at], known[at]), drawn[at])
    alpha = np.where(full, 1, soft(full, 1))
    # (its soft edge would lie as a pale line on a sheet of the part that is drawn below it, and on what is beside the part)
    alpha[(part | beside) & ~full] = 0
    return np.uint8(np.clip(np.dstack([colour, alpha * 255]), 0, 255)), grow(full, 2)


def off_mixtures(colours: np.ndarray, paints: list[np.ndarray]) -> np.ndarray:
    """How far colours are from all that two or three of the paints can be mixed to."""
    apart = np.full(colours.shape[:-1], np.inf)
    for a, b in combinations(paints, 2):
        share = np.clip(((colours - a) * (b - a)).sum(-1) / max(((b - a) ** 2).sum(), 1), 0, 1)
        apart = np.minimum(apart, np.abs(colours - (a + share[..., None] * (b - a))).max(-1))
    for a, b, c in combinations(paints, 3):
        sides = np.stack([b - a, c - a])
        shares = (colours - a) @ np.linalg.pinv(sides)
        inside = (shares >= 0).all(-1) & (shares.sum(-1) <= 1)
        apart = np.where(inside, np.minimum(apart, np.abs(colours - a - shares @ sides).max(-1)), apart)
    return apart
