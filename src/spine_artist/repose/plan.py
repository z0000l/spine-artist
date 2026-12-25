"""From a drawing of a new pose to what the rig needs for it: added parts bound to the official bones, official slots that
are hidden, and official pages that changed.

The drawing is made once, on the scene without the old limb. Everything else is read from it and from the rig: where the new
part is (`matte`), what it lies over and under (`order`), what carries it (`binding`). The new part becomes as many sheets as
its places in the draw order need; its shadow and what the drawing shows of the pieces the old limb hid are parts of their
own, carried by the pieces they lie on."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .binding import HAIR, MOST_BONES, Carrier, Hold, Moments, People, Shares, holds, local, on_bones
from .limb import Limb
from .masks import among, around, blobs, closed, deep, far, grow, ink, nearest, opened, wear
from .matte import RUN, SAME, fallen, matte, rim
from .matte import whole as whole_of
from .order import Order, bands, read
from .paint import BESIDE, FAINT, carried_on, extent, part_sheet, patch_sheet, shadow_sheet, tinted
from .rest import bared, in_tone, on_figure, on_from, rest
from .scene import BEHIND, Piece, Scene, behind, flat, owners
from .swing import Turn, add, added

GRID = 24           # px between two vertices of a part's mesh
FINE, TORN = 4, .1  # a cell of it is parted so many times each way where it would carry so much of its paint's weight elsewhere
LEAST = 400         # px: a new part smaller than this is none
SHADOW = 150        # px: a shadow smaller than this is none
ELSEWHERE, ALSO = 3, 30    # texels that another slot shows this many px away, and how many of them count
OVER_PIECE = .15    # a sheet lies wholly over a piece it covers this share of what shows of it...
OVER_PART = .08     # ...or that takes up this share of the new part; over one it covers less of, only there
TUCK = 10           # px a part goes behind a piece it ends at beside the band drawn for that
LINE = 4            # px round where it ends at a piece in which that piece's line may be drawn into the part
DARKEST = .3        # so much of the light a shadow leaves, to tell the paint that lies in it
SPECK = 24          # px: a smaller place for a patch is none
LOOSE, THIN = 200, 2    # px: a smaller place along the line where a part goes under a piece, nowhere twice this wide, does not lie on that piece
LONG = 6            # nor does a strip along that line, within it (`LINE`) and so many times as long as it reaches past it: that line was drawn aside
FOLD = 20           # px round a place that lies over a piece higher up, which go up with it


class NothingNew(Exception):
    """The drawing holds no new part."""


@dataclass
class Part:
    """One added sheet of the rig."""

    name: str
    level: float                # where it is drawn: between the official pieces of these numbers
    picture: Image.Image        # straight alpha
    points: np.ndarray          # its mesh's vertices, in pixels of the still
    uvs: np.ndarray             # and on its picture, 0 to 1
    triangles: np.ndarray
    weights: np.ndarray         # each vertex's share of every bone of the rig
    stands: tuple[str, str] | None = None   # ('finishes' or 'shadow_of', slot): shown when that slot is; else as the old limb
    cut: np.ndarray | None = None           # where on its picture the paint simply stops, under another piece


@dataclass
class Plan:
    parts: list[Part]
    pages: dict[str, Image.Image]       # official pages without the old limb's shadow and what the drawing took away
    hidden: list[str]
    idle: str
    limb: Limb
    size: int                           # how many pixels of the still the new part covers
    notes: dict = field(default_factory=dict)       # what was read, for the log and the checks
    turns: list[Turn] = field(default_factory=list)     # the bones of new limbs that move by themselves


def _mesh(mask: np.ndarray, at: tuple[slice, slice]) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """A grid of triangles over the paint of a mask: vertices and triangles in pixels of the still, and the cells' box."""
    top, left = at[0].start // GRID * GRID, at[1].start // GRID * GRID
    rows, cols = -(-(at[0].stop - top) // GRID), -(-(at[1].stop - left) // GRID)
    full = np.zeros((rows * GRID, cols * GRID), bool)
    inside = mask[top:top + rows * GRID, left:left + cols * GRID]
    full[:inside.shape[0], :inside.shape[1]] = inside
    used = full.reshape(rows, GRID, cols, GRID).any((1, 3))
    r, c = np.nonzero(used)
    corner = r * (cols + 1) + c
    triangles = np.concatenate([np.stack([corner, corner + 1, corner + cols + 1], 1),
                                np.stack([corner + 1, corner + cols + 2, corner + cols + 1], 1)])
    kept, triangles = np.unique(triangles, return_inverse=True)
    points = np.stack([left + kept % (cols + 1) * GRID, top + kept // (cols + 1) * GRID], 1).astype(np.float64)
    return points, triangles.reshape(-1, 3), (left, top, left + cols * GRID, top + rows * GRID)


def _finer(mask: np.ndarray, points: np.ndarray, triangles: np.ndarray, weigh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The vertices, triangles and weights of a grid with finer cells wherever the corners of one would carry the paint within it
    elsewhere than it goes itself: a thumb beside her shoulder, in one cell with it, would be torn between the two."""
    weights, n = weigh(points), len(triangles) // 2
    (one, two, three), four = triangles[:n].T, triangles[n:, 1]     # (of each cell: top left, top right, bottom left, bottom right)
    side, corner = GRID // FINE, np.rint(points[one]).astype(int)
    full = np.zeros((-(-mask.shape[0] // GRID) * GRID, -(-mask.shape[1] // GRID) * GRID), bool)
    full[:mask.shape[0], :mask.shape[1]] = mask
    small = full.reshape(full.shape[0] // side, side, -1, side).any((1, 3))
    row, col = (axis.ravel() for axis in np.mgrid[:FINE, :FINE])
    painted = small[corner[:, 1:] // side + row, corner[:, :1] // side + col]       # (cells, the small ones in each)
    cell, spot = np.nonzero(painted)
    at = np.stack([col[spot], row[spot]], 1) + .5
    (u, v), w = (at / FINE).T[:, :, None], [weights[k[cell]] for k in (one, two, three, four)]
    held = np.where(u + v <= 1, w[0] * (1 - u - v) + w[1] * u + w[2] * v, w[3] * (u + v - 1) + w[1] * (1 - v) + w[2] * (1 - u))
    off = np.abs(weigh(corner[cell] + at * side) - held).sum(1) / 2
    fine = np.bincount(cell, off > TORN, minlength=n) > 0
    if not fine.any():
        return points, triangles, weights
    names = {tuple(p): k for k, p in enumerate(np.rint(points).astype(int).tolist())}
    nodes, made = [], []

    def number(*p):
        if p not in names:
            names[p] = len(points) + len(nodes)
            nodes.append(p)
        return names[p]

    for k in np.flatnonzero(fine):
        x, y = corner[k].tolist()
        for i in np.flatnonzero(painted[k]):
            left, top = x + int(col[i]) * side, y + int(row[i]) * side
            a, b, c, d = (number(left + u * side, top + v * side) for u, v in ((0, 0), (1, 0), (0, 1), (1, 1)))
            made += [[a, b, c], [b, d, c]]
    # (a cell that stays whole has the new vertices on its sides as well: the paint would part at one that only its neighbour has)
    ring = [(n, 0) for n in range(FINE)] + [(FINE, n) for n in range(FINE)] + [(n, FINE) for n in range(FINE, 0, -1)] + [(0, n) for n in range(FINE, 0, -1)]
    split = np.zeros(n, bool)
    for k in np.flatnonzero(~fine):
        x, y = corner[k].tolist()
        rim = [names[p] for p in ((x + u * side, y + v * side) for u, v in ring) if p in names]
        if len(rim) > 4:
            split[k], middle = True, number(x + GRID // 2, y + GRID // 2)
            made += [[middle, a, b] for a, b in zip(rim, rim[1:] + rim[:1])]
    points = np.concatenate([points, np.array(nodes, float).reshape(-1, 2)])
    stays = ~fine & ~split
    triangles = np.concatenate([triangles[:n][stays], triangles[n:][stays], np.array(made, triangles.dtype).reshape(-1, 3)])
    kept, triangles = np.unique(triangles, return_inverse=True)
    points = points[kept]
    return points, triangles.reshape(-1, 3), weigh(points)


def _part(name: str, level: float, sheet: np.ndarray, mask: np.ndarray, weigh, stands=None, cut=None, turns=()) -> Part:
    """A part of the plan. (Of limbs in it that turn by themselves `turns` has the bones: the further on a limb, the later it is painted,
    so that a hand which comes over her lies on her.)"""
    points, triangles, (x0, y0, x1, y1) = _mesh(mask, around(mask, 0))
    if len(turns):
        points, triangles, weights = _finer(mask, points, triangles, weigh)
        on = sum((n + 1) * weights[:, bone] for bones in turns for n, bone in enumerate(bones))
        triangles = triangles[np.argsort(on[triangles].mean(1), kind='stable')]
        (x0, y0), (x1, y1) = (np.rint(edge(0)).astype(int).tolist() for edge in (points.min, points.max))
    else:
        weights = weigh(points)
    height, width = mask.shape
    picture = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    inside = sheet[y0:min(y1, height), x0:min(x1, width)].copy()
    inside[~mask[y0:min(y1, height), x0:min(x1, width)], 3] = 0
    picture[:inside.shape[0], :inside.shape[1]] = inside
    if cut is not None:
        whole = np.zeros(picture.shape[:2], bool)
        whole[:inside.shape[0], :inside.shape[1]] = (cut & mask)[y0:min(y1, height), x0:min(x1, width)]
        cut = whole
    return Part(name, level, Image.fromarray(picture), points, (points - (x0, y0)) / (x1 - x0, y1 - y0), triangles,
                weights, stands, cut)


def _covers(part: np.ndarray, own: np.ndarray, i: int) -> np.ndarray:
    """Where the part as drawn lies over a piece: more than the border of one drawn a pixel into the other."""
    there = part & (own == i)
    return grow(opened(there, 1), 1) & there


def sheets(pieces: list[Piece], own: np.ndarray, part: np.ndarray, body: np.ndarray, hidden: np.ndarray, order: Order,
           band: dict[int, np.ndarray], was: float, stays: bool = False) -> tuple[float, list[tuple[float, np.ndarray]]]:
    """The part's own place in the draw order, and the sheets it needs: over every piece it covers a good share of and
    under what it ends at. Where the rig's order has no one place for that, it is split round the contact.

    Args:
        part: The part as drawn; `body` with its soft edge and what goes on under other pieces, which is `hidden`.
        was: The old limb's place.
        stays: That is the part's as well: only where it lies over what comes higher up does a sheet of it go there.
    """
    at = lambda i: pieces[i].index
    # what goes on under other pieces than those over piece i has to stay below it, if it goes on under one of those too or not
    any_of = lambda masks: np.any([hidden & False, *masks], axis=0)
    low = lambda i: hidden & (any_of(m for j, m in band.items() if at(j) <= at(i)) | ~any_of(m for j, m in band.items() if at(j) > at(i)))
    nowhere = np.full(part.shape, 1e6, np.float32)
    shows = {i: (own == i).sum() for i in order.over}      # none of a veil: it raises the part only where it lies on it
    most = {i: m for i, m in order.over.items() if shows[i] and m.sum() >= min(OVER_PIECE * shows[i], OVER_PART * part.sum())}
    roof = min([at(i) for i in order.under], default=1e6) - .5
    floor = max([at(i) for i in most], default=-1) + .5
    level = was if stays else min(max(was, floor), roof) if floor <= roof else floor
    under = {i: run for i, run in order.under.items() if at(i) < level}
    over = {i: far(m) for i, m in most.items()}
    rest = body.copy()
    out = []
    # under a piece it ends at only as far as that piece slides: what lies between the two in the rig still passes behind it
    for i, run in sorted(under.items(), key=lambda item: at(item[0])):
        away = far(run)
        rival = np.min([d for j, d in over.items() if at(j) > at(i)] or [nowhere], axis=0)
        place = away < rival
        if i in band:
            place = band[i] | (away <= TUCK) & place
        place &= ~_covers(part, own, i)     # paint drawn over the piece stays over it, however near the contact
        out.append((at(i) - .5, rest & place))
        rest &= ~place
    out.append((level, rest))
    for i, place in order.over.items():
        if at(i) > level:
            out.append((at(i) + .5, _round(place, i, pieces, order, body & ~low(i))))
    # and wherever else a piece would still lie on what the drawing shows of the part
    top = np.full(part.shape, -1, np.float32)
    for height, mask in out:
        top[mask] = np.maximum(top[mask], height)
    height = np.array([p.index for p in pieces] + [-2], np.float32)[own]
    sunk = part & (height > top)
    sunk = grow(opened(sunk, 1), 1) & sunk
    for i in np.unique(own[sunk]):
        place = sunk & (own == i)
        if i in order.under:    # along the line it ends at that line is the piece's, which brings it itself
            place &= ~(grow(order.under[i], LINE) & order.lines)
        if i in order.aside:
            place &= ~order.aside[i]
            place &= grow(opened(place, 1), 1)      # (nor what is left beside that)
        if i in order.under:    # (nor are a few loose pixels along that line, drawn a little into the piece, a thing that lies on it)
            (labels, stats), off = blobs(place), far(order.under[i])
            lies = lambda one: deep(one).max() >= THIN and off[one].max() ** 2 > min(LINE ** 2, one.sum() / LONG)
            place = among(labels, [j for j in range(1, len(stats)) if stats[j, 4] >= LOOSE or lies(labels == j)])
        if place.any():
            out.append((at(i) + .5, place if i in order.under else _round(place, i, pieces, order, body & ~low(i))))
    # (under what lies lowest of all nothing would show)
    return level, sorted([s for s in out if s[1].any() and s[0] >= 0], key=lambda s: s[0])


def _round(place: np.ndarray, i: int, pieces: list[Piece], order: Order, body: np.ndarray) -> np.ndarray:
    """What of the part goes over a piece with the place that does: a border, as wide as that slides under it, but nothing nearer to
    where it goes under one."""
    reach = far(place)
    stops = [far(run) for j, run in order.under.items() if pieces[j].index <= pieces[i].index]
    return body & (reach <= max(FOLD, order.slide(i, place))) & (reach < np.min(stops, axis=0) if stops else True)


def _over(layers: list[tuple[float, np.ndarray]], level: float) -> np.ndarray:
    """Where a sheet of the part lies higher than `level`."""
    out = np.zeros(layers[0][1].shape, bool)
    for height, mask in layers:
        if height > level:
            out |= mask
    return out


def _up_to(part: np.ndarray, places: list[tuple[int, np.ndarray]]) -> list[tuple[int, np.ndarray]]:
    """The patches going on to the new part. Its outline lies between the two in the drawing, and where that is by chance as
    dark as what the patch covers there, it would be taken for that."""
    border = grow(part, BESIDE) & ~part
    beyond = grow(part, 3 * BESIDE) & ~part & ~border
    return [(i, spot | border & (far(spot & beyond) < far(beyond & ~spot))) for i, spot in places]


def _run_on(places: list[tuple[int, np.ndarray]], runs: np.ndarray, own: np.ndarray, part: np.ndarray,
            right: np.ndarray) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Put where the paint beyond the new part runs on (`runs`) into the patches of the pieces it is of, and tell which got
    what, and where it stays as it was, for a higher piece shows. A patch takes a little of what it runs on from with it, to
    go on with its paint.

    Args:
        right: Where the still shows the drawing's paint already.
    """
    whose, out, stays = own.copy(), {}, np.zeros(part.shape, bool)
    for i, spot in places:
        whose[spot] = i
    labels, stats = blobs(runs)
    for n in range(1, len(stats)):
        mine = labels == n
        ring = grow(mine, 3 * BESIDE) & ~part & ~runs & (whose >= 0)
        if not ring.any():
            continue
        near = ring & right & grow(mine, 2)
        i = int(np.bincount(whose[near if near.any() else ring]).argmax())
        stays |= mine & (own > i)
        mine &= own <= i
        if mine.sum() < RUN:
            continue
        out[i] = out.get(i, np.zeros(part.shape, bool)) | mine
        patch = closed(mine | ring & (whose == i), 2) & ~part       # (a line a pixel off is no difference: a crack between)
        for k, (j, spot) in enumerate(places):
            if j == i and (spot & patch).any():
                places[k] = (i, spot | patch)
                break
        else:
            places.append((i, patch))
    return out, stays


def _edged(pieces: list[Piece], own: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Which piece shows, with every piece's soft edge and the hair-thin gaps between its triangles its own: a patch that stopped
    where the piece is half clear would leave the outer half of its outline beside the drawing's."""
    out = own.copy()
    for i in np.unique(own[grow(where, 2)]):
        if i >= 0:
            mine, has = own == i, np.zeros(own.shape, bool)
            has[pieces[i].at] = pieces[i].alpha > .05
            out[(out < i) & (has & grow(mine, 2) | closed(mine, 1))] = i
    return out


def _in_one(places: list[tuple[int, np.ndarray]]) -> list[tuple[int, np.ndarray]]:
    """The places of each piece together, and those of them that lie apart each by itself."""
    whole: dict[int, np.ndarray] = {}
    for i, spot in places:
        whole[i] = whole.get(i, False) | spot
    out = []
    for i, spot in whole.items():
        labels, stats = blobs(grow(spot, 5))
        out += [(i, (labels == n) & spot) for n in range(1, len(stats)) if ((labels == n) & spot).sum() >= SPECK]
    return out


def _without(pieces: list[Piece], away: dict[int, np.ndarray]) -> None:
    """Take from the pieces what the drawing took away, and see again what shows."""
    clear = np.ones(pieces[0].shape, np.float32)
    for i in reversed(range(len(pieces))):
        piece = pieces[i]
        if i in away:
            piece.sample = piece.sample * (1 - away[i][piece.at])[..., None]
        piece.seen = piece.alpha * clear[piece.at]
        clear[piece.at] *= 1 - piece.alpha


def _cleared(scene: Scene, index: int, away: np.ndarray) -> np.ndarray:
    """How much stays of each texel an attachment shows, 1 where the drawing took nothing of it away."""
    texels = scene.composite.inverse[index]
    x, y = (np.floor(texels['xy'][:, i] - scene.box[i]).astype(int) for i in (0, 1))
    inside = (x >= 0) & (x < away.shape[1]) & (y >= 0) & (y < away.shape[0])
    keep = np.ones(len(x), np.float32)
    keep[inside] = 1 - away[y[inside], x[inside]]
    return keep


def _also(scene: Scene, index: int, keep: np.ndarray) -> list[str]:
    """The slots that show the same texels at another place: a rig may use one picture for several bells. (A copy lying on
    the piece itself, as over an eye, is to lose them too.)"""
    texels, name = scene.composite.inverse[index], scene.attachments[index]['region']['page']
    size = scene.composite.pages[name].size[::-1]
    lies = np.full(size + (2,), np.nan, np.float32)
    lost = keep < .9
    lies[texels['y'][lost], texels['x'][lost]] = texels['xy'][lost]
    out = []
    for other, (attachment, theirs) in enumerate(zip(scene.attachments, scene.composite.inverse)):
        if other != index and attachment['region']['page'] == name:
            off = np.abs(lies[theirs['y'], theirs['x']] - theirs['xy']).max(1)
            if (off > ELSEWHERE).sum() > ALSO:
                out.append(attachment['slot'])
    return out


def _wipe(scene: Scene, pages: dict[str, Image.Image], index: int, keep: np.ndarray) -> tuple[str, Image.Image]:
    """The page of an attachment without what the drawing took away of it."""
    texels = scene.composite.inverse[index]
    name = scene.attachments[index]['region']['page']
    page = np.asarray((pages.get(name) or scene.composite.pages[name]).convert('RGBA')).copy()
    at = (texels['y'], texels['x'])
    pma = next(p for p in scene.composite.geometry['pages'] if p['name'] == name).get('pma', False)
    channels = slice(0 if pma else 3, 4)
    page[at[0], at[1], channels] = np.uint8(np.rint(page[at[0], at[1], channels] * keep[:, None]))
    return name, Image.fromarray(page)


def wiped(scene: Scene, pages: dict[str, Image.Image], index: int, spot: np.ndarray) -> list[str]:
    """Take what an attachment shows at `spot` (a share per pixel) from its page in `pages`. Where other slots show the same
    texels nothing is taken, and they are told: a hole in all of them would be worse than a strand too many."""
    keep = _cleared(scene, index, spot)
    also = _also(scene, index, keep)
    if not also:
        name, page = _wipe(scene, pages, index, keep)
        pages[name] = page
    return also


def make(scene: Scene, moments: Moments, limb: Limb, drawn: np.ndarray, words: dict[str, np.ndarray],
         people: dict[str, np.ndarray], stiff: list[str] = (), rests: bool = True) -> Plan:
    """What the rig needs to show the drawing's new limb.

    Args:
        drawn: The drawing at its place in the still, RGB from 0 to 255; it was made on `limb.gone(scene).picture(limb.slots)`.
        words: The segmenter's masks in the drawing for the new part's words.
        people: Its masks for ``girl``, ``face`` and ``hair``, and where it looked (``looked``).
        stiff: Those of `words` that keep their shape: a hand and what it holds.
        rests: Whether it may lie on a thing of the room (`binding.holds`).

    Raises:
        NothingNew: The drawing shows no new part.
    """
    place = scene.everything
    bare = limb.gone(scene)
    pieces = bare.pieces(limb.slots, place)
    ground = np.rint(bare.picture(limb.slots))
    was = float(np.median([n for n, a in enumerate(scene.attachments) if a['slot'] in limb.slots]))
    old_shown, old_bodies, highest = np.zeros(scene.size, bool), {}, np.full(scene.size, np.inf, np.float32)
    for piece in scene.pieces(limb.cast, place):
        if piece.slot in limb.slots:
            old_shown |= piece.whole(piece.seen > .5)
            old_bodies[piece.slot] = piece.body()
            at = grow(old_bodies[piece.slot], 7)
            highest[at] = np.where(np.isinf(highest[at]), piece.index, np.maximum(highest[at], piece.index))
    old_shown = grow(closed(old_shown, 2), 4)
    old = grow(old_shown, 3)

    # where the new part is
    same = nearest(drawn, ground) <= SAME
    if same.all():
        raise NothingNew
    under, _ = behind(pieces)
    at = around(~same, 8)
    gone = np.zeros(scene.size, bool)
    for picture in under:
        gone[at] |= ~same[at] & (nearest(drawn[at], picture[at]) <= SAME)
    others = np.zeros(scene.size, bool)
    for word in ('hair', 'face'):
        others |= people.get(word, others)
    part, shadow, _ = matte(drawn, ground, list(words.values()), others, gone, same, old, under)
    if part.sum() < LEAST:
        raise NothingNew
    own = owners(pieces)
    shadow = fallen(shadow, own, same, part, drawn)
    tint, cast = tinted(shadow, drawn, ground)
    shaded = lambda picture: picture * (1 - cast)[..., None] + tint * cast[..., None]
    who = People(pieces, own, part, people, moments, limb.figure)
    # (a sheet of hair that lies on a bed may never move, and is hers all the same)
    hers = who.hers | {i for i, p in enumerate(pieces) if p.slot in limb.figure or HAIR.search(p.slot)}
    left = rest(drawn, ground, pieces, own, part, shadow, old, people.get('hair'), who.hairy, hers)
    part = whole_of(part | left.more, drawn, ground)
    away, places = left.away, left.patches
    pages, shared = dict(limb.pages), {}
    for i in list(away):
        also = wiped(scene, pages, pieces[i].index, away[i])
        if also:
            shared[pieces[i].slot] = also
            del away[i]
    if away:
        _without(pieces, away)
        own = owners(pieces)
    # what the old limb hid of her is the drawing's as a whole, not where it differs alone, and so is what the drawing changed
    # beside it: a line of the rig's that goes on for three pixels into a patch would be another one than the drawing's
    base = flat(pieces)
    clear = np.clip((drawn - tint * cast[..., None]) / np.maximum(1 - cast, DARKEST)[..., None], 0, 255)     # (its shadow is a sheet)
    girl = np.any([people[word] for word in ('girl', 'hair', 'face') if word in people] or [part & False], axis=0)
    hid = np.any([old_shown] + [gone > .02 for gone in away.values()] + ([] if left.other is None else [left.other]), axis=0)
    has = np.isin(own, sorted(hers))
    # (nothing of what lay over it was hidden: that is whole, and the new part's outline beside it is none of its paint)
    apart = part | (np.array([p.index for p in pieces] + [-1], np.float32)[own] > highest)
    share = bared(clear, base, has, on_from(clear, base, hid & ~apart, has & ~apart), girl, apart)
    taken = share > 0
    # (a patch's soft edge reaches a little further than it, and is the rig's own paint there)
    near = grow(taken, 4) & ~part & ~np.any([spot & ~taken for _, spot in places] or [part & False], axis=0)
    clear = np.where(near[..., None], in_tone(clear, base, share) * share[..., None] + base * (1 - share[..., None]), clear)
    drawn = np.where(taken[..., None], shaded(clear), drawn)
    edged = _edged(pieces, own, taken)
    places = [(i, spot & ~taken) for i, spot in places if (spot & ~taken).any()] + _in_one(on_figure(
        [(int(i), taken & (edged == i)) for i in np.unique(edged[taken]) if i >= 0], own, sorted(hers)))
    seen, spots = shaded(base), np.zeros(scene.size, bool)
    if places:
        places = _up_to(part, places)
        spots = np.any([spot for _, spot in places], axis=0)
        seen[spots] = drawn[spots]
        mixed = spots & grow(part, BESIDE)      # (there the drawing mixed the part's outline in)
        at = around(mixed, 24)
        seen[at] = np.where(mixed[at][..., None], carried_on(drawn[at], (spots & ~mixed)[at]), seen[at])
    part, beyond, light = rim(part, drawn, seen, others, spots)
    places = [(i, spot & ~part) for i, spot in places if (spot & ~part).any()]
    runs, stays = _run_on(places, beyond, own, part, np.abs(drawn - seen).max(-1) <= SAME)
    for i, more in runs.items():
        own[more] = i
    told = np.any([stays, *runs.values()], axis=0)
    part |= beyond & ~told
    beside = grow(part, BESIDE) & ~part & ~light & ~told        # as above; what runs on there is the piece's own paint

    # what it lies over and under
    order = read(pieces, part, own, drawn, ground)
    order.lines &= grow(ink(seen), 1)           # (the line of a strand taken away went with it)
    band = bands(pieces, part, order)
    unseen = np.zeros(scene.size, bool)
    for i, more in band.items():
        more |= runs.get(i, more) & ~part
        unseen |= more
    body, hidden = extent(part, unseen)
    whole = part | hidden

    # what carries it
    carrier = Carrier(scene, moments, place)
    carried = holds(scene, moments, place, pieces, own, part, whole, shadow, order, who, limb, old_bodies, rests)
    if not carried:
        raise NothingNew
    shares = Shares(carried, whole, [words[w] & part for w in stiff if w in words and (words[w] & part).any()])
    weigh = lambda points: on_bones(shares.at(points), carried, len(moments.names))
    cut = whole & ~wear(whole, 3) & grow(hidden, 1)
    level, layers = sheets(pieces, own, part, body, hidden, order, band, was)

    # its shadow and what the old limb hid, each on the piece it lies on
    riders, beneath = [], shaded(flat(pieces))
    if (shadow > FAINT).sum() > SHADOW:
        on, count = np.unique(own[shadow > FAINT], return_counts=True)
        lies = [int(i) for i, n in zip(on, count) if i >= 0 and n > .05 * count.sum()]
        if lies:
            main = max(lies, key=lambda i: int(count[on == i][0]))
            level_here = max(pieces[i].index for i in lies) + .45       # (over what the drawing finished there)
            dark = shadow_sheet(cast, part & _over(layers, level_here), tint)
            riders.append((f'{limb.name}_shadow', level_here, dark, dark[..., 3] > 0, main,
                           (own == main) & (shadow > FAINT), ('shadow_of', pieces[main].slot)))
    for i, spot in sorted(places, key=lambda place: place[0]):
        level_here = pieces[i].index + .4
        over = np.zeros(scene.size, bool)
        for j, other in places:
            if j > i:
                over |= other
        picture, full = patch_sheet(clear, spot, over, _over(layers, level_here) & whole, part, beside)
        cover = picture[..., 3:] / 255. * full[..., None]
        beneath = beneath * (1 - cover) + shaded(picture[..., :3].astype(np.float32)) * cover
        # (the drawing may have taken all the piece shows)
        zone = next(z for z in ((own == i) & grow(spot, 10), pieces[i].body(), spot) if z.any())
        riders.append((f'Patch_{len(riders)}', level_here, picture, full, i, zone, ('finishes', pieces[i].slot)))
    covers = np.zeros(scene.size, bool)
    for i in order.under:
        covers |= _covers(part, own, i)
    covers |= part & grow(ink(drawn), 1) & ~grow(order.lines, LINE)     # a line between the two that no piece brings
    sheet = part_sheet(drawn, part, hidden, beneath, covers)
    # (a sheet goes on a pixel into the next one, but not into paint that is to stay under a piece)
    # (named as the rig names a limb's pieces, so that the new one is that limb when it is moved again)
    parts = [_part(f'{limb.name}_new_{n}', height, sheet, mask | grow(mask, 1) & body & ~hidden, weigh, cut=cut)
             for n, (height, mask) in enumerate(layers)]
    if riders:
        bound = moments.bound(pieces[r[4]].slot for r in riders)
        for name, height, picture, mask, i, zone, stands in riders:
            slot = pieces[i].slot
            if stands[0] == 'finishes':
                go = lambda points: moments.as_on(slot, points)
            else:
                hold = Hold('lies on', slot, mask, zone, {}, carrier.bones(slot, zone, bound[slot]))
                go = lambda points: on_bones(np.ones((len(points), 1)), [hold], len(moments.names))
            parts.append(_part(name, height, picture, mask, go, stands))
    parts.sort(key=lambda p: p.level)
    notes = {'level': level, 'was': was, 'over': [pieces[i].slot for i in order.over], 'under': [pieces[i].slot for i in order.under],
             'taken': [pieces[i].slot for i in away], 'shared': shared,
             'carried': [{'why': h.why, 'slot': h.slot, 'size': int(h.place.sum()),
                          'bones': {moments.names[b]: round(w, 3) for b, w in h.bones.items()}} for h in carried]}
    return Plan(parts, pages, list(limb.slots), moments.idle, limb, int(part.sum()), notes | {'holds': carried, 'part': part, 'old': old_shown})


def save(plan: Plan, scene: Scene, moments: Moments, folder: Path) -> dict:
    """Write the plan: ``parts.json``, a picture per part and the changed pages in ``pages``."""
    add(moments, plan.turns)
    folder = Path(folder)
    (folder / 'pages').mkdir(parents=True, exist_ok=True)
    for name, page in plan.pages.items():
        page.save(folder / 'pages' / name)
    rows = []
    for part in plan.parts:
        part.picture.save(folder / f'{part.name}.png')
        world = moments.world(part.points, scene.everything)
        axes = {int(b): local(world, moments.still, b) for b in np.flatnonzero(part.weights.any(0))}
        vertices = []
        for n, (u, v) in enumerate(part.uvs):
            tied = sorted(np.flatnonzero(part.weights[n]), key=lambda b: -part.weights[n, b])[:MOST_BONES]
            vertices.append({'u': round(float(u), 6), 'v': round(float(v), 6),
                             'bones': [{'bone': moments.names[b], 'x': round(float(axes[b][n, 0]), 4),
                                        'y': round(float(axes[b][n, 1]), 4), 'weight': round(float(part.weights[n, b]), 6)}
                                       for b in tied]})
        row = {'name': part.name, 'image': f'{part.name}.png', 'size': list(part.picture.size),
               'after': scene.attachments[max(int(part.level), scene.behind)]['slot'], 'vertices': vertices,
               'triangles': part.triangles.ravel().tolist(), 'bone': vertices[0]['bones'][0]['bone']}
        if part.stands and part.stands[1] != BEHIND:     # (the rig has no slot of that name)
            row[part.stands[0]] = part.stands[1]
        rows.append(row)
    report = {'skeleton': scene.skel.name, 'atlas': scene.atlas.name, 'idle': plan.idle, 'limb': plan.limb.name,
              'hidden': plan.hidden, 'pages': sorted(plan.pages), 'parts': rows, 'bones': added(moments, plan.turns),
              'read': {k: v for k, v in plan.notes.items() if k not in ('holds', 'part', 'old', 'drawn', 'scene')}}
    (folder / 'parts.json').write_text(json.dumps(report), encoding='utf-8')
    return report
