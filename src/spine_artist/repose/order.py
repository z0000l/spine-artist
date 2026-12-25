"""What a new part lies over and under, read from the drawing's own pixels.

A drawing made on the scene without the old part shows the order: where the new part covers an official piece it lies over
it, where it ends along that piece's own line it goes on under it. Nothing is asked of a model."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from .masks import among, around, blobs, closed, deep, disc, far, grow, ink, nearest_paint, opened, wear
from .scene import Piece

SOLID = 60      # px: a covered patch at least this large (after opening) says "over"
LEAST = 30      # px: an outline that ends at a piece over at least this length says "under"
CROSSING = 8    # px of a line the drawing left alone: fewer are only where a new line crosses it
INTO = .2       # ...unless more than this share of it is drawn into the piece
VEIL = .05      # a piece covers what lies under it from this much on
BAND = 44       # px the part goes on under what it ends at: no piece of a scene slides further
SLIP = 14       # px an arm slides on her side, at most, while she moves
LEAN = .3       # and so much does her outline lean towards it from where the two part
LONG = 140      # px clothes do at most: as far as the old ones did, which had to be enough
CHINK = 8       # px: a gap between strands up to twice this wide shows the cloth behind them, not the room
ASIDE = 6       # px a drawing may have the outline of a piece beside where that has it
TANGENT = 24    # px of an outline that tell which way it goes on
SLIDE = 16      # px it stays inside that piece's other edges, so that it does not look out there
ALIKE = .6      # two outlines that go on this much the same way (the cosine) are the two sides of a limb...
THIN = 8        # px: ...at least this wide
ROPE = 6        # px: half of what is no more than a strip: her outline goes on across its end
FIRM = .3       # of a thing's paint that is solid: it is no veil
SEAM = 12       # px of the edge of her clothes that tell which way her skin goes on beside them...
OUTLINE = 3     # ...which has a line this wide
BLUR = 3        # px of half-clear paint at the rim of a thing that lies out of focus before her


@dataclass
class Order:
    """How the part lies to the pieces it meets, by their number in the list of pieces."""

    over: dict[int, np.ndarray] = field(default_factory=dict)       # the place where it covers the piece
    under: dict[int, np.ndarray] = field(default_factory=dict)      # its outline where it goes on under the piece...
    lines: np.ndarray | None = None                                 # the pieces' own lines, which the drawing left alone
    aside: dict[int, np.ndarray] = field(default_factory=dict)      # what of it is a piece's own, drawn a little aside (`ends_at`)
    slide: Callable[[int, np.ndarray], float] = lambda i, place: 0.     # px a piece that it covers in a place slides under it at most

    def ends_at(self, covers, part: np.ndarray, own: np.ndarray, drawn: np.ndarray):
        """The part goes on under the pieces `covers`, and what it seems to have over their very edge is none of it: their own
        outline, which the drawing has a little further in, and what lies between that and where they have it."""
        edge = part & ~wear(part, 1)
        for i in covers:
            over = part & (own == i)
            if over.any():
                line = grow(outlines(drawn, part, edge & grow((own == i) & ~part, 2)), 2)
                self.aside[i] = self.aside.get(i, over & False) | over & (line | grow(line, ASIDE) & (far(part & ~over) <= ASIDE))


def read(pieces: list[Piece], part: np.ndarray, own: np.ndarray, drawn: np.ndarray, picture: np.ndarray) -> Order:
    """How the part lies to each official piece it meets.

    Whose line it ends at decides: a line the picture had and the drawing left alone is the official piece's; one the
    drawing put there is the part's own outline, and what lies beyond it says nothing.
    """
    off = np.abs(drawn - picture).max(-1)
    off = np.minimum(off, cv2.erode(off, disc(1)))
    official = ink(picture) & (off <= 22)
    fresh = ink(drawn) & ~grow(ink(picture), 1)
    edge = part & ~wear(part, 1)
    mine = edge & grow(fresh, 1) & ~grow(official, 1)
    near = grow(part, 5)
    labels, stats = blobs(official)
    out = Order(lines=grow(among(labels, [i for i in range(1, len(stats)) if stats[i, 4] >= CROSSING]), 1))
    for i, piece in enumerate(pieces):
        shows = own == i
        if not (shows & near).any():
            continue
        hit = shows & part
        solid = opened(hit, 4)
        body = piece.body() | shows         # (`own` may give it a border the drawing made a little wider)
        rim = grow(body & ~wear(body, 1), 3)
        run = edge & rim & ~mine & grow(shows & ~part, 4) & (grow(official & rim, 2) | ~grow(fresh, 2)) & ~wear(solid, 2)
        # (a strand is too thin for a patch: it lies under where nothing of it is left in the drawing)
        thin = hit & wear(part, 2 * ASIDE) & ~solid
        gone = thin.sum() >= SOLID and (thin & grow(off > 22, 1)).sum() > .8 * thin.sum()
        covers = solid.sum() >= SOLID and not _smaller(piece, body, solid, mine) or gone
        if covers:   # it cannot lie over a piece and under it in one place: the patch it covers says more than a line
            run &= ~grow(solid, 20)
        run &= ~_across(body, run)
        labels, stats = blobs(grow(run, 9))
        run &= among(labels, [j for j in range(1, len(stats)) if (run & (labels == j)).sum() >= LEAST])
        if run.any():
            run = edge & rim & grow(closed(run, 12), 2) & ~wear(solid, 2)
            # (a contact beside which its own outline is drawn into the piece, be it by a few pixels, is one over it)
            into = mine & grow(opened(hit, 1), 1)
            labels, stats = blobs(grow(run, 3))
            out.under[i] = run & among(labels, [j for j in range(1, len(stats)) if (into & grow(labels == j, 12)).sum()
                                                <= INTO * (run & (labels == j)).sum()])
            if not out.under[i].any():
                del out.under[i]
        if covers:
            if i in out.under:
                labels, stats = blobs(hit)
                hit = among(labels, [j for j in range(1, len(stats)) if ((solid | thin) & (labels == j)).sum() >= SOLID])
            out.over[i] = hit
        else:
            labels, stats = blobs(hit)
            if (rims := [j for j in range(1, len(stats)) if _smaller(piece, body, labels == j, mine)]):
                out.aside[i] = among(labels, rims)
    # a veil (a see-through copy of the fringe over the eyes) shows nowhere as itself; the drawing has no veil over the part
    for i, piece in enumerate(pieces):
        veil = np.zeros(part.shape, bool)
        veil[piece.at] = (piece.alpha > VEIL) & (piece.alpha <= .5) & ~_firm(piece.alpha)
        hit = veil & part & (own < i)
        if i not in out.over and i not in out.under and opened(hit, 4).sum() >= SOLID:
            out.over[i] = hit
    return out


def _firm(alpha: np.ndarray) -> np.ndarray:
    """The pieces of a picture that are no veil: what is half clear of them is the rim of a thing out of focus."""
    labels, stats = blobs(alpha > VEIL)
    solid = np.bincount(labels[alpha > .5], minlength=len(stats))
    return among(labels, [i for i in range(1, len(stats)) if solid[i] > FIRM * stats[i, 4]])


def _across(body: np.ndarray, run: np.ndarray) -> np.ndarray:
    """What of an outline `run` only goes across the end of a strip of a piece, a rope or a bough: that lies under the part."""
    labels, stats = blobs(run)
    out = []
    for i in range(1, len(stats)):
        at = around(labels == i, 3 * ROPE)
        half = float(deep(body[at])[grow(labels[at] == i, 5)].max(initial=0.))
        if 0 < half <= ROPE and stats[i, 4] <= 3 * half + ROPE:
            out.append(i)
    return among(labels, out)


def _smaller(piece: Piece, body: np.ndarray, solid: np.ndarray, mine: np.ndarray) -> bool:
    """Whether a part covers no more of a thing out of focus than its rim: the drawing has that a little smaller, and no outline of
    the part's own there."""
    ramp = piece.whole((piece.alpha > .1) & (piece.alpha < .9))
    far_in = deep(body)
    if deep(grow(solid, 3) & ramp).max() < BLUR or far_in[solid].max() > 2 * ASIDE or far_in[grow(solid, 4 * ASIDE)].max() <= 3 * ASIDE:
        return False        # (a net of thin strings has no more than a rim)
    ends = solid & grow(body & ~solid, 1)
    return bool((ends & grow(mine, 2)).sum() < .3 * max(ends.sum(), 1))


def outlines(drawn: np.ndarray, part: np.ndarray, beside: np.ndarray) -> np.ndarray:
    """The lines of a drawing that run along the place `beside` which a part goes out of sight at: the outline of what hides
    it, drawn a little aside of where that has it. One that leads there, a fold, is the part's own."""
    labels, stats = blobs(ink(drawn) & part & grow(beside, ASIDE))
    return among(labels, [n for n in range(1, len(stats)) if np.hypot(*stats[n, 2:4]) > 1.5 * ASIDE])


def bands(pieces: list[Piece], part: np.ndarray, order: Order) -> dict[int, np.ndarray]:
    """Where the part goes on under each piece it ends at: narrower the further in it goes, so that it does not look out
    at that piece's other sides when they slide. Nowhere does it go on where the piece has no paint to hide it."""
    edge = part & ~wear(part, 1)
    out = {}
    for i, run in order.under.items():
        away = far(run)
        body = pieces[i].body()
        # (it does not end where the picture does)
        inside = deep(np.pad(body, SLIDE, mode='edge'))[SLIDE:-SLIDE, SLIDE:-SLIDE] >= np.minimum(.6 * away, SLIDE)
        band = (away <= BAND) & (away <= far(edge & ~run) + 1) & body & inside & ~part
        # no crack between the two at the piece's soft edge
        out[i] = band | closed(part | band, 3) & grow(band, 4) & pieces[i].whole(pieces[i].alpha > VEIL) & ~part
    return out


@dataclass
class End:
    """Where an outline of a part goes out of sight under another piece, and how it would go straight on there."""

    at: tuple[float, float]         # its row and column
    ahead: tuple[float, float]      # the way it goes on, a pixel long
    inner: float                    # 1 or -1: on which side of that way the part lies

    def from_it(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """How far each pixel lies beside that way, above 0 on the part's side, and how far on it."""
        rows, cols = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
        down, right = rows - self.at[0], cols - self.at[1]
        return (self.ahead[0] * right - self.ahead[1] * down) * self.inner, self.ahead[0] * down + self.ahead[1] * right

    def moved(self, rows: int, cols: int) -> End:
        """The same in a picture that begins at that row and column."""
        return End((self.at[0] - rows, self.at[1] - cols), self.ahead, self.inner)


def tucked(pieces: list[Piece], part: np.ndarray, own: np.ndarray, bands: dict[int, np.ndarray], covers: list[int],
           within: np.ndarray, limb: bool, touching=(), cloth: np.ndarray | None = None) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """The bands of clothes. Strands that slide apart show one cloth between them: so it goes on under all of them (`covers`)
    as under one piece, wherever the old clothes did (`within`), and its outlines go on there as they went in. A `limb` goes
    on by its whole width and ends round (`_round_end`). `touching` are those of her own new parts that lie over it. Where some of the
    part is `cloth` and some her skin, each goes on as its own edge tells (`_beside_her_clothes`).

    Returns:
        The bands, where its outlines go on in them, and what of them is a limb with its round end.
    """
    edge = part & ~wear(part, 1)
    runs = edge & grow(np.isin(own, covers) & ~part, 2)
    lines, round_ = np.zeros(part.shape, bool), np.zeros(part.shape, bool)
    if not runs.any():
        return bands, lines, round_
    roof = closed(np.any([pieces[i].body() for i in covers], axis=0), CHINK)
    away = far(runs)
    inside = deep(np.pad(roof, SLIDE, mode='edge'))[SLIDE:-SLIDE, SLIDE:-SLIDE] >= np.minimum(.6 * away, SLIDE)
    ends = _ends(part, edge, runs)
    beyond = _beyond(ends, part, runs, cloth)
    # (but where the two touch in the drawing no slit opens between them when they slide; and it has no blunt end that looks out)
    tips = np.zeros(part.shape, bool)
    for end in ends:
        tips[int(end.at[0]), int(end.at[1])] = True
    beyond &= ~(np.any([pieces[i].body() for i in touching] or [part & False], axis=0) & (away <= np.minimum(SLIP, LEAN * far(tips))))
    out = {i: band & ~beyond for i, band in bands.items()}
    known = part | np.any(list(out.values()) or [part & False], axis=0)
    more = (away <= LONG) & (away <= far(edge & ~runs) + 1) & roof & inside & within & ~known & ~beyond
    for end in ends + [seam for end in ends if (seam := _beside_her_clothes(end, part, runs, cloth)) is not None]:
        beside, on = end.from_it(part.shape)
        lines |= (np.abs(beside) < 3) & (on > -3) & (on < LONG)
    for pair in _sides(ends) if limb else ():
        goes, way_in = _round_end(*pair, part, runs, roof)
        if goes.any():
            other = nearest_paint(np.repeat(way_in[..., None], 3, 2).astype(np.float32), runs)[..., 0] < .5
            out, more = {i: band & other for i, band in out.items()}, more & other
            goes = closed(part | goes, SLIDE // 2) & grow(goes, SLIDE // 2) & roof      # (no notch where the two meet)
            round_ |= goes & ~part
            lines |= grow(goes & ~wear(goes, 1), 3)
    more |= round_ & ~np.any(list(out.values()) or [part & False], axis=0)
    # (each place under the lowest of the pieces the part goes under there)
    for i in sorted(covers, key=lambda i: pieces[i].index):
        there = more & grow(pieces[i].body(), CHINK + 1)
        if there.any():
            out[i] = out.get(i, part & False) | there
            more &= ~there
    return out, lines, round_


def _ends(part: np.ndarray, edge: np.ndarray, runs: np.ndarray) -> list[End]:
    """The ends of a part's outlines at the `runs`, along which it goes under another piece."""
    free = edge & ~grow(runs, 1)
    rows, cols = np.mgrid[:part.shape[0], :part.shape[1]]
    out = []
    labels, stats = blobs(grow(free, 2) & grow(runs, 2))
    for n in range(1, len(stats)):
        y, x = (float(v.mean()) for v in np.nonzero(labels == n))
        reach = np.hypot(rows - y, cols - x)
        near, _ = blobs(free & (reach < TANGENT))
        starts = near[(near > 0) & (reach < 6)]
        if not len(starts):
            continue
        ys, xs = np.nonzero(near == np.bincount(starts).argmax())
        if len(ys) < LEAST / 3:
            continue
        ahead = np.array([y - ys.mean(), x - xs.mean()])
        ahead /= max(np.hypot(*ahead), 1e-6)
        end = End((y, x), (float(ahead[0]), float(ahead[1])), 1.)
        mine = part & (np.hypot(rows - ys.mean(), cols - xs.mean()) < TANGENT / 2)
        end.inner = float(np.sign(end.from_it(part.shape)[0][mine].mean())) if mine.any() else 0.
        out.append(end)
    return out


def _beside_her_clothes(end: End, part: np.ndarray, runs: np.ndarray, cloth: np.ndarray | None) -> End | None:
    """Where an outline is that of her clothes and her skin goes under beside them: the way on which that begins there. Her neck does
    not take the end of her collar along."""
    if cloth is None:
        return None
    worn, off = grow(cloth, OUTLINE), lambda where: np.hypot(*(np.argwhere(where) - end.at).T)
    bare = opened(part & ~worn, 1)      # (a mask of her clothes ends a little inside their outline)
    if min((runs & bare).sum(), (runs & worn).sum()) < THIN or off(runs & worn).min() > off(runs & bare).min():
        return None
    places = np.argwhere(runs & bare)
    begins = places[off(runs & bare).argmin()]
    seam = np.argwhere(bare & grow(worn, 2))
    seam = seam[np.hypot(*(seam - begins).T) <= SEAM]
    way = begins - seam.mean(0) if len(seam) else np.zeros(2)
    if np.hypot(*way) < 1:
        return None
    way /= np.hypot(*way)
    out = End((float(begins[0]), float(begins[1])), (float(way[0]), float(way[1])), 1.)
    out.inner = float(np.sign(out.from_it(part.shape)[0][runs & bare].mean())) or 1.
    return out


def _beyond(ends: list[End], part: np.ndarray, runs: np.ndarray | None = None, cloth: np.ndarray | None = None) -> np.ndarray:
    """Where a part would not be if each of its outlines went straight on. Where the part itself shows beyond that way, along the
    `runs` at which it goes under, the outline has turned before: her neck rises out of the line of her shoulder behind her chin. (Out of
    her collar it rises by itself, `cloth`.)"""
    out = np.zeros(part.shape, bool)
    for end in ends:
        beside, on = end.from_it(part.shape)
        reach = np.hypot(beside, on)
        past = (beside < -1.5) & (on > -.75 * reach) & (reach < LONG)
        if runs is not None and (shows := past & runs).sum() >= LEAST:
            goes = nearest_paint(np.float32(shows)[..., None], runs)[..., 0] >= .5
            if (seam := _beside_her_clothes(end, part, runs, cloth)) is not None:
                goes &= seam.from_it(part.shape)[0] > -OUTLINE - 1
            past &= ~goes
        out |= past
    return out & ~part


def _sides(ends: list[End]) -> list[tuple[End, End]]:
    """Those of the outlines that are the two sides of a limb: they go on alike, each with the limb on the side of the other."""
    pairs = []
    for n, a in enumerate(ends):
        for b in ends[n + 1:]:
            down, right = b.at[0] - a.at[0], b.at[1] - a.at[1]
            faces = [(end.ahead[0] * right - end.ahead[1] * down) * end.inner * way for end, way in ((a, 1), (b, -1))]
            if a.inner * b.inner < 0 and np.dot(a.ahead, b.ahead) > ALIKE and min(faces) > THIN:
                pairs.append((sum(faces), n, a, b))
    out, taken = [], set()
    for _, _, a, b in sorted(pairs, key=lambda pair: pair[:2]):
        if not {id(a), id(b)} & taken:
            taken |= {id(a), id(b)}
            out.append((a, b))
    return out


def _round_end(a: End, b: End, part: np.ndarray, runs: np.ndarray, roof: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How a limb goes on whose two sides go out of sight at `a` and `b`: as wide and as straight as it went in, as far as the
    `roof` hides it, and round where it ends, as an elbow or a knee is. And at which of the `runs` it goes in. Nothing where
    there is no room for that."""
    ahead = np.add(a.ahead, b.ahead) / np.hypot(*np.add(a.ahead, b.ahead))
    middle = End(tuple(np.add(a.at, b.at) / 2), tuple(ahead), 1.)
    beside, on = middle.from_it(part.shape)
    down, right = np.subtract(b.at, a.at) / 2
    half, last = ahead[0] * right - ahead[1] * down, ahead[0] * down + ahead[1] * right
    since = on - beside * last / half       # how far beyond the line from one of the two to the other
    half, last = abs(half), abs(last)
    bow = np.sqrt(np.maximum(half ** 2 - beside ** 2, 0))
    # each place in the open that it would reach ends it there
    bare = opened(~(wear(roof, 3) | grow(part, 3)), 1) & (np.abs(beside) < half - 2) & (since > SLIDE / 2)
    long = min(last + LONG, float((on - bow)[bare].min()) if bare.any() else 1e6)
    if long + half < last + SLIDE:
        return part & False, part & False
    goes = (np.abs(beside) <= half) & (since > -SLIDE / 2) & (on <= long + bow) & (roof | part)
    return goes, runs & (np.abs(beside) <= half + 4) & (np.abs(since) < SLIDE)


def joined(pieces: list[Piece], part: np.ndarray, order: Order, bands: dict[int, np.ndarray], reach: float,
           lies_on: dict[int, np.ndarray] | None = None) -> dict[int, np.ndarray]:
    """The bands with what lies between two places of the part, up to twice `reach` apart: the strands over a skirt hide one
    skirt, however little of it shows between them. What `lies_on` a piece, an elbow on a desk, ends there at its outline."""
    if not order.under:
        return bands
    known = part | np.any(list(bands.values()), axis=0)
    between = (far(far(known) > reach) > reach) & ~known
    out = {i: band.copy() for i, band in bands.items()}
    # (each place under the lowest of the pieces the part goes under there)
    for i in sorted(order.under, key=lambda i: pieces[i].index):
        there = between & pieces[i].body()
        if lies_on and i in lies_on:
            there &= ~grow(lies_on[i], int(2 * reach))
        out[i] = out[i] | there
        between &= ~there
    return out
