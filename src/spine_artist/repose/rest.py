"""What a drawing shows where the old limb lay, and beside the new one.

The rig has no whole paint there (a flat patch of hair, a strand that stops), and the drawing finishes it in its own way: a
strand ends lower, a strip of hair is gone. So that the still shows what the drawing shows, every pixel there is given to the
official piece whose paint it is: what lies over that piece goes, and where the piece has not that paint it gets a patch.

Whose paint it is, is asked of whole patches of level paint: the official paint that shows there when what lies over it is
away; else the paint it runs on from; else, when lines close it in on all sides, the new part's when it touches that (a flap,
the far corner of a sleeve), or the piece beside it."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .masks import among, around, blobs, closed, disc, edges, far, grow, ink, nearest_paint, opened, soft, wear
from .matte import FLAT, SAME, _filled, closed_round
from .scene import Piece, behind, owners, uncovered

LEAST = 60          # px: a smaller place that differs is the drawing's noise...
GLARING = 40        # ...unless it is off by this much (of 255): a black dot beside a hand
REACH = 4           # px round such a place that are looked at with it: the line the official piece ends in
DEEP = 4            # how many opaque pieces deep official paint is looked for
MATCH = 11          # a patch whose mean colour is this close (of 255) to official paint is that paint
JOINS = 20          # px of border two patches must share to be one thing
KEPT = 60           # px in one place that a patch must have in common with what the drawing left alone to be that paint
EXACT = 8           # official paint the drawing left alone is this close to it; a pale sleeve on a pale desk is not
TONE = 30           # a place without a new line whose colour is off by less than this is only the model's tone
FINE = 6            # what the old limb hid of the figure need not be finished paint, and half of it beside a patch is a quilt: there a
                    # place that differs reaches as far as the drawing is off by this much
LOST = 600          # px: a piece that lost this much goes under the new part too
PATCH = 60          # px: a smaller patch is none
HOLE = 120          # px: pieces that move on their own are not given a smaller hole; the still may differ there a little
END = .65           # a piece shows round less than this share of a place at its edge
SLIVER = 12         # px: a smaller one is none
OFF = 14            # of 255: what the drawing shows is another thing than what the rig has there
FADE = 5            # px over which what is taken from the drawing passes into the rig's own paint
ROUND = 24          # px round a place whose tone counts there
ASIDE = 2           # px a line of the drawing may lie beside the rig's and be the same one
NEARBY = 40         # px round a place in which her own paint is looked for
SPECK = 24          # px of a place that have to differ for the drawing to be taken there
GAP = 3000          # px: a smaller place of hers that such a place closes in is taken with it
CRACK = .15         # where the rig's pieces leave more than this of a pixel open, it has no paint for it
RIM = 100           # px of an outline that a piece has to have under what hid it, to be judged by it...
LINED = .75         # ...and the share of it that is drawn as a line where the artist finished the piece
BLUNT = 14          # px of its rim without a line: a shorter stretch nobody sees
BESIDE = 4          # px from a lock another one lies beside it
BEYOND = 14, 4      # px on from both ends of such a stretch, and in from it: a strand that goes on along it still is there
PART = -2
NONE = -1


@dataclass
class Rest:
    more: np.ndarray                                                    # more of the new part
    away: dict[int, np.ndarray] = field(default_factory=dict)           # per piece how much of it goes, 0 to 1
    patches: list[tuple[int, np.ndarray]] = field(default_factory=list) # the piece a patch belongs to, and where it is
    other: np.ndarray | None = None                                     # where the drawing is another one than the rig's paint


def rest(drawn: np.ndarray, ground: np.ndarray, pieces: list[Piece], own: np.ndarray, part: np.ndarray, shadow: np.ndarray,
         old: np.ndarray, hair: np.ndarray | None, hairy: set[int], hers: set[int]) -> Rest:
    """What has to go and to come so that the still shows the drawing where the old limb lay.

    Args:
        drawn: The drawing.
        ground: What it was made on: the scene without the old limb.
        own: Which piece shows at each pixel of that.
        part, shadow: The new part and its shadow, which are looked after elsewhere.
        hair: Where the segmenter sees hair in the drawing.
        hairy: The pieces that are hair.
        hers: The figure's pieces. Those of the room never go: the drawing was made to keep it.
    """
    out = Rest(np.zeros(part.shape, bool))
    off = np.abs(soft(drawn, .7) - soft(ground, .7)).max(-1)
    free = ~grow(part, 2) & (shadow < .02)
    labels, stats = blobs(opened((off > SAME) & free, 1))
    # (beside the new part as well: what stuck out from behind the old limb and would now show next to the new one)
    much = np.bincount(labels.ravel(), off.ravel()) / np.maximum(np.bincount(labels.ravel()), 1)
    found = among(labels, [i for i in set(np.unique(labels[grow(old, 3) | grow(part, REACH + 2)])) - {0}
                           if stats[i, 4] >= (SLIVER if much[i] > GLARING else LEAST)])
    if not found.any():
        return out
    hidden = old & np.isin(own, list(hers))
    labels, _ = blobs(found | opened((off > FINE) & free & hidden, 1))
    found |= among(labels, set(np.unique(labels[found])) - {0}) & hidden
    out.other = found
    zone = grow(found, REACH) & ~part
    at = around(zone, 24)
    zone, there, solid, d = zone[at], found[at], part[at], drawn[at]
    under, shows = behind(pieces, DEEP)
    shows = [s[at] for s in shows]
    hidden, close = hidden[at], np.where(hidden[at], FINE, SAME)
    offs = [np.abs(soft(d, .7) - soft(p[at], .7)).max(-1) for p in [ground] + under[:DEEP - 1]]
    means = [d - p[at] for p in [ground] + under[:DEEP - 1]]
    stays = (offs[0] <= EXACT) & ~grow(there, 1) & ~solid
    fresh = ink(d) & ~grow(ink(ground[at]), 2)

    whose = _whose(d, zone, stays, solid, shows, offs, means, None if hair is None else hair[at], hairy, hers)
    out.more[at] = closed(zone & (whose == PART), 2) & zone
    if out.more.any():
        none = np.zeros(part.shape, bool)
        out.more = closed_round(part | out.more, part, none, none, off <= SAME) & ~part
        zone &= ~out.more[at]
    lost: dict[int, np.ndarray] = {}
    rows = []
    for i in np.unique(whose[zone]):
        if i < 0:
            continue
        here = zone & (whose == i)
        has, right, deeper = (np.zeros(here.shape, bool) for _ in range(3))
        for k, (piece, o) in enumerate(zip(shows, offs)):
            has |= piece == i
            right |= (piece == i) & (o <= close)
            deeper |= (piece == i) & (k > 0)
        rows.append((i, here, has, deeper, closed(here & ~right, 2) & here))
    # (a strand's soft edge on the wall is a few pixels of the wall's: it is as large as the place it is part of)
    places, _ = blobs(np.any([lacks for *_, lacks in rows] or [zone & False], axis=0))
    whole_size = np.bincount(places[places > 0], minlength=places.max() + 1)[places]
    for i, here, has, deeper, lacks in rows:
        labels, stats = blobs(lacks)
        keep = []
        for j in range(1, len(stats)):
            place = labels == j
            unseen = i in hers and hidden[place].mean() > .5
            if stats[j, 4] < SLIVER or whole_size[place].max() < (SLIVER if unseen or offs[0][place].mean() > GLARING else PATCH):
                continue
            if not unseen and has[place].mean() > .95 and (place & fresh).sum() < JOINS:
                # (not the mean of the differences: a light band drawn over a dark one and a dark one over a light would make none)
                tone = np.min([o[place & (piece == i)].mean() for piece, o in zip(shows, offs)
                               if (place & (piece == i)).sum() > .9 * stats[j, 4]] or [1e6])
                if tone < TONE:
                    continue
            keep.append(j)
        patch = grow(among(labels, keep), 2) & here
        for j, piece in enumerate(pieces):
            if j <= i:
                continue
            over = np.zeros(part.shape, np.float32)
            over[piece.at] = piece.alpha
            over = over[at]
            goes = patch & (over > .05) | here & deeper & (over > .5)
            if goes.any() and j in hers:
                lost.setdefault(j, np.zeros(part.shape, bool))[at] |= goes
        labels, stats = blobs(grow(patch, 5))
        for j in range(1, len(stats)):
            whole = np.zeros(part.shape, bool)
            whole[at] = (labels == j) & patch
            out.patches.append((int(i), whole))
    # (what goes at one place goes there from every piece, or the next one down would show)
    every = np.zeros(part.shape, bool)
    for goes in lost.values():
        every |= goes
    labels, _ = blobs(grow(every, 2))
    counts = np.bincount(labels[every], minlength=labels.max() + 1)
    large = among(labels, [i for i in range(1, len(counts)) if counts[i] >= HOLE])
    for j, goes in lost.items():
        goes = goes & large | _ends(goes & ~large, (own == j) & ~part & ~goes)
        if not goes.any():
            continue
        if goes.sum() >= LOST:
            # under the new part too, where the place it went at is nearer than one where it stayed
            kept = ~grow(part, 2) & (own == j) & ~goes
            goes = closed(goes | part & (far(goes) < far(kept)), 2)     # no thin rest of it along the part's edge
        gone = soft(goes, .6)
        gone[goes] = 1
        out.away[j] = gone.astype(np.float32)
    return out


def finished(own: np.ndarray, whose: np.ndarray, has: np.ndarray, hid: np.ndarray, new: np.ndarray) -> list[int]:
    """Which of her pieces the rig has painted to the end under what hid them: those whose outline there is drawn as a line, the
    way an artist draws what may come to be seen as it moves. A patch of level paint that nobody was to see has none.

    Args:
        own: The scene without what hid her, as the rig paints it.
        whose: Which piece shows there at each pixel (`owners`).
        has, hid, new: As for `bared`.
    """
    there, line, out = hid & has & ~new, grow(ink(own), 2), []
    ends = there & grow(~has & ~new, 2) & ~grow(new, 3)
    beyond = cv2.dilate(np.where(has | new, -1, whose).astype(np.float32), disc(2))     # (where it goes in under something it has no end)
    for i in np.unique(whose[there]):
        rim = ends & (whose == i) & (beyond < i)
        if rim.sum() >= RIM and line[rim].mean() >= LINED and not cut_off(rim & ~line, whose == i):
            out.append(int(i))
    return out


def torn(pieces: list[Piece], hairs: set[int], hid: np.ndarray) -> list[int]:
    """Which locks are but the end of one that came out from under what hid the rest: cut off there without a line, and nowhere beside
    another lock. The rig has no more of them, and with what hid the cut gone they would lie on her like a scrap.

    Args:
        pieces: The scene without what hid them.
        hairs: Which of these are hair of hers.
        hid: Where that lay.
    """
    whose, out = owners(pieces), []
    hair = np.isin(whose, sorted(hairs))
    for i in sorted(hairs):
        body = pieces[i].whole(pieces[i].alpha > .5)
        if (body & hid).any() and (grow(body, BESIDE) & ~body & hair).sum() < BESIDE * BLUNT and breaks_off(pieces[i], hid):
            out.append(i)
    return out


def breaks_off(piece: Piece, there: np.ndarray) -> bool:
    """Whether a lock is cut off somewhere in a place, without a line across its end."""
    body = piece.whole(piece.alpha > .5)
    if not (body & there).any():
        return False
    at = around(body, BESIDE + 4)
    body, paint = body[at], piece.whole(piece.sample)[at]
    line = grow(ink((paint[..., :3] + 1 - paint[..., 3:]) * 255), 2)
    return cut_off(body & grow(~body, 2) & ~line & grow(there[at], 2), body)


def cut_off(open_: np.ndarray, body: np.ndarray) -> bool:
    """Whether a strand breaks off somewhere: a stretch of its rim without a line that goes across it from side to side, so that
    beyond both ends of the stretch there is none of it. (Along one of its sides a line may be faint for as long as it likes.)"""
    def has(points) -> np.ndarray:
        x, y = np.rint(points).astype(int).T
        inside = (x >= 0) & (y >= 0) & (x < body.shape[1]) & (y < body.shape[0])
        return inside & body[np.clip(y, 0, body.shape[0] - 1), np.clip(x, 0, body.shape[1] - 1)]
    labels, stats = blobs(closed(open_, 2))
    for n in range(1, len(stats)):
        left, top, wide, high = stats[n, :4]
        if np.hypot(wide, high) <= BLUNT:
            continue
        at = np.argwhere(labels[top:top + high, left:left + wide] == n)[:, ::-1] + (left, top)
        mid = at.mean(0)
        way = np.linalg.svd(at - mid, full_matrices=False)[2][0]
        run, side = (at - mid) @ way, np.array([-way[1], way[0]])
        inward = max((side, -side), key=lambda to: has(mid + to * np.arange(1, 13)[:, None]).sum())
        if not has(mid + inward * BEYOND[1] + way * np.array([[run.min() - BEYOND[0]], [run.max() + BEYOND[0]]])).any():
            return True
    return False


def bared(drawn: np.ndarray, own: np.ndarray, has: np.ndarray, hid: np.ndarray, girl: np.ndarray, new: np.ndarray,
          done: np.ndarray | None = None) -> np.ndarray:
    """How much of the drawing is taken where what hid her is gone, 0 to 1.

    What it hid of her is the drawing's as a whole: nobody was to see it, and the rig may have it half finished, a strand that
    stops, a flat patch, or no hair at all under a hat. So is what the drawing makes of the room next to that, where her hair
    goes on over it. The room itself is painted to its end and stays the rig's own.

    Args:
        own: The scene without what hid her, as the rig paints it.
        has: Where that shows her.
        hid: Where the old clothes or the old limb lay.
        girl: Where the drawing has her, with her hair.
        new: Where the new clothes or the new limb lies, of which nothing is taken here.
        done: Where the rig's own paint of her is finished (`finished`): that stays as it is.
    """
    hid = hid & ~new
    looks = soft(drawn, 1)
    apart = np.abs(looks - soft(own, 1)).max(-1)
    off = apart > OFF
    hers = has | opened(girl & hid & off, 2)
    # (a strand that the segmenter left out goes on from her in her colour; a wall that the model painted a little otherwise is
    # the wall)
    if hers.any():
        core = wear(hers, 2) if wear(hers, 2).any() else hers
        like = np.abs(looks - nearest_paint(looks, core)).max(-1) < apart
        labels, _ = blobs(opened(hid & off & (like | grow(girl, 1)), 1) & ~hers)
        hers |= among(labels, list(set(np.unique(labels[grow(hers, 1)]).tolist()) - {0}))
    hers &= has | ~_of_the_room(looks, hers & hid & ~has & off, wear(has & ~off | wear(girl, 3), 1) & ~new)
    if done is not None:
        hers, hid = hers & ~done, hid & ~done
    labels, _ = blobs(hid & hers)
    # (a line a pixel or two beside its place is no other one: there the rig's own strand is as good, and official)
    beside, was = disc(ASIDE), soft(own, 1)
    other = np.maximum(cv2.erode(looks, beside) - was, was - cv2.dilate(looks, beside)).max(-1) > OFF
    differs = np.bincount(labels[other], minlength=labels.max() + 1)
    whole = among(labels, [i for i in range(1, len(differs)) if differs[i] >= SPECK])
    if not whole.any():
        return np.zeros(hid.shape, np.float32)
    # (nor does a bit of the rig's own stay between two such places, but the room does that shows through her hair)
    near = closed(whole | new, 4)
    whole |= (near | _filled(closed(whole, 4), GAP) & hers) & hid
    return np.where(whole | has, np.clip(1 - far(whole) / FADE, 0, 1), 0) * ~new


def _of_the_room(looks: np.ndarray, places: np.ndarray, hers: np.ndarray) -> np.ndarray:
    """Which of the `places` that a drawing gives her, where the rig has the room, are none of hers: their paint is not like
    any of hers nearby. A model paints a wall behind her otherwise than it is, and a segmenter takes a bit of it with her.

    Args:
        looks: The drawing, a little soft.
        hers: Where it surely has her.
    """
    out = np.zeros(places.shape, bool)
    labels, stats = blobs(places)
    for i in range(1, len(stats)):
        if stats[i, 4] < SPECK:
            continue
        x, y, wide, high = stats[i, :4]
        window = slice(max(y - NEARBY, 0), y + high + NEARBY), slice(max(x - NEARBY, 0), x + wide + NEARBY)
        place = labels[window] == i
        like = np.abs(looks[window] - np.median(looks[window][place], axis=0)).max(-1)[hers[window] & grow(place, NEARBY)]
        if not len(like) or np.quantile(like, .1) > OFF:
            out[window] |= grow(place, 2)
    return out


def over_the_room(drawn: np.ndarray, own: np.ndarray, hid: np.ndarray, has: np.ndarray, hair: np.ndarray) -> np.ndarray:
    """`hid` with where the drawing takes her hair on from there over the room: cut off along its border a strand would end
    blunt. `has` is where the rig shows her."""
    looks = soft(drawn, 1)
    off = hair & (np.abs(looks - soft(own, 1)).max(-1) > OFF)
    on = grow(opened(off & ~has & ~hid, 3), 2) & off & ~has & ~hid
    on &= ~_of_the_room(looks, on, off & hid)
    labels, _ = blobs(on)
    out = hid | among(labels, set(np.unique(labels[grow(off & hid, 2)]).tolist()) - {0})
    return out | closed(out | has, 4) & hair & ~has     # (and no crack stays beside her)


def on_from(drawn: np.ndarray, own: np.ndarray, hid: np.ndarray, has: np.ndarray) -> np.ndarray:
    """`hid` with what the drawing made another one from there on, to where it is the rig's paint again: a cut across two
    versions of one strand shows as a break in its line. `has` is where the rig shows her."""
    off = soft(drawn, 1) - soft(own, 1)
    share = soft(has, ROUND)[..., None]
    tone = soft(off * has[..., None], ROUND) / np.maximum(share, 1e-3)     # (all of it a little lighter is the same strand)
    changed = (np.abs(off - tone).max(-1) > FINE) & has
    labels, _ = blobs(closed(hid | changed, 2))
    return hid | among(labels, set(np.unique(labels[hid]).tolist()) - {0}) & has


def in_tone(drawn: np.ndarray, own: np.ndarray, taken: np.ndarray) -> np.ndarray:
    """The drawing where it is `taken`, in the tone of what it ends at: the model may have made all of it a little pinker."""
    ring = (taken > 0) & (taken < 1) & (np.abs(soft(drawn, 1) - soft(own, 1)).max(-1) < 2 * OFF)
    if not ring.any():
        return drawn
    off = np.where(ring[..., None], own - drawn, 0).astype(np.float32)
    share = soft(ring, ROUND)[..., None]
    shift = nearest_paint(soft(off, ROUND) / np.maximum(share, 1e-3), share[..., 0] > 1e-3)
    return np.clip(drawn + shift, 0, 255)


def unpainted(pieces: list[Piece], own: np.ndarray, part: np.ndarray, drawn: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Where the rig has no paint and the drawing has some: each such place with the piece round it that it finishes. A crack
    between two pieces, as thin as a hair, is one too: nobody was to see it."""
    labels, stats = blobs((uncovered(pieces) > CRACK) & drawn & ~part)
    out = []
    for j in range(1, len(stats)):
        spot = labels == j
        beside = own[grow(spot, 3)]
        if stats[j, 4] >= SLIVER and (beside >= 0).any():
            out.append((int(np.bincount(beside[beside >= 0]).argmax()), grow(spot, 2) & ~part))
    return out


def on_figure(patches: list[tuple[int, np.ndarray]], own: np.ndarray, hers: list[int]) -> list[tuple[int, np.ndarray]]:
    """The patches with those on a piece of the room given to the piece of hers next to them: what a drawing shows of her where
    the rig shows the room is the end of a strand, and has to move with it."""
    theirs = np.isin(own, hers)
    if not theirs.any():
        return patches
    whole = [(i, spot) for i, spot in patches if i in hers]
    _, nearest = cv2.distanceTransformWithLabels(np.uint8(~theirs), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(nearest.max() + 1, np.int32)
    of[nearest[theirs]] = own[theirs]
    for i, spot in patches:
        if i not in hers:
            beside = of[nearest]
            for j in np.unique(beside[spot]):
                part = spot & (beside == j)
                if part.sum() >= SLIVER:
                    whole.append((int(j), part))
    return whole


def _ends(goes: np.ndarray, stays: np.ndarray) -> np.ndarray:
    """Those of the small places that lie at a piece's edge, the tip of a strand or the line along it: they are no holes."""
    labels, stats = blobs(goes)
    rings = {n: grow(labels == n, 3) & ~grow(labels == n, 1) for n in range(1, len(stats)) if stats[n, 4] >= SLIVER}
    return goes & among(labels, [n for n, ring in rings.items() if stays[ring].mean() < END])


def _whose(d: np.ndarray, zone: np.ndarray, stays: np.ndarray, part: np.ndarray, shows: list[np.ndarray],
           offs: list[np.ndarray], means: list[np.ndarray], hair: np.ndarray | None, hairy: set[int],
           hers: set[int]) -> np.ndarray:
    """The piece whose paint every pixel of `zone` shows, by its number; `PART` for the new part's."""
    lines = ink(d)
    nodes, stats = blobs((edges(d) < FLAT) & ~part, 4)
    count = len(stats)
    size = np.maximum(np.bincount(nodes[zone], minlength=count), 1)
    asked = [n for n in np.unique(nodes[zone]) if n > 0 and stats[n, 4] >= 12]
    label = np.full(count, NONE)
    pieces = max(0, *(int(s.max()) for s in shows)) + 2

    def votes(where: np.ndarray, by: np.ndarray) -> np.ndarray:
        """How many pixels of each node each piece has in a mask."""
        return np.bincount(nodes[where] * pieces + by[where] + 1, minlength=count * pieces).reshape(count, pieces)[:, 1:]

    boxes = {n: (slice(max(0, stats[n, 1] - 8), stats[n, 1] + stats[n, 3] + 8),
                 slice(max(0, stats[n, 0] - 8), stats[n, 0] + stats[n, 2] + 8)) for n in asked}
    # official paint, seen because what lay over it is away (or because nothing is)
    for k in reversed(range(len(shows))):
        mean = np.max([np.abs(np.bincount(nodes[zone], means[k][..., c][zone], minlength=count) / size) for c in range(3)], axis=0)
        close = np.bincount(nodes[zone & (offs[k] <= SAME + 4)], minlength=count) / size
        shown = votes(zone, shows[k])
        good = (mean <= MATCH) & (close > .7) & (shown.max(1) > .6 * size)
        for n in np.flatnonzero(good) if k else ():
            good[n] = n in boxes and _could_go(nodes[boxes[n]] == n, [s[boxes[n]] for s in shows[:k]], stays[boxes[n]],
                                               zone[boxes[n]], hers)
        label[good] = shown.argmax(1)[good]
    # else the paint it runs on from: a place of it is as it was (a few pixels are so by chance, where a wall's shades cross
    # the colour of a sleeve)
    kept, sizes = blobs(stays & (nodes > 0), 4)
    kept = among(kept, [i for i in range(1, len(sizes)) if sizes[i, 4] >= KEPT])
    beside = votes(kept, shows[0])
    runs = (label == NONE) & (beside.max(1) > 0)
    label[runs] = beside.argmax(1)[runs]

    known = np.where(stays, shows[0], NONE)

    def beyond(n: int, reach: int, through: np.ndarray | None) -> np.ndarray:
        """The pieces that show round a node, `through` which they are reached."""
        at = boxes[n]
        mine = nodes[at] == n
        ring = mine
        for _ in range(reach):
            ring = grow(ring, 1) if through is None else grow(ring, 1) & (~through[at] | mine)
        ring &= ~mine
        theirs = np.where(nodes[at] > 0, label[nodes[at]], known[at])
        theirs = np.where(part[at], PART, theirs)[ring]
        return np.bincount(theirs[theirs != NONE] + 2, minlength=pieces + 2)      # 0 counts the part

    # else what it borders on without a drawn line between: the lit and the shaded side of one thing
    for reach, through in ((3, lines), (5, None)):
        for _ in range(4):
            todo = sorted((n for n in asked if label[n] == NONE), key=lambda n: -stats[n, 4])
            if not todo:
                break
            before = label.copy()
            for n in todo:
                round_it = beyond(n, reach, through)
                of_hair = hair is not None and hair[boxes[n]][nodes[boxes[n]] == n].mean() > .5
                if of_hair:
                    round_it[0] = 0
                    if hairy and round_it[[i + 2 for i in hairy if i + 2 < len(round_it)]].any():
                        round_it[[i for i in range(len(round_it)) if i - 2 not in hairy]] = 0
                elif through is None and round_it[0] >= JOINS:
                    label[n] = PART         # closed in by lines and at the part: the part's own
                    continue
                if round_it.max() >= JOINS // 2:
                    label[n] = int(round_it.argmax()) - 2
            if (before == label).all():
                break
    out = np.where(nodes > 0, label[nodes], NONE)
    out[kept] = shows[0][kept]      # what was left alone is its own piece's: strands of one colour need no line between them
    # lines belong to the foremost thing they bound
    open_ = out == NONE
    for i in sorted(set(np.unique(out)) - {NONE, PART}) + [PART]:
        out[grow(out == i, REACH) & open_ & (out < i if i != PART else True)] = i
    return np.where(out == NONE, shows[0], out)


def _could_go(node: np.ndarray, above: list[np.ndarray], stays: np.ndarray, zone: np.ndarray, hers: set[int]) -> bool:
    """Whether what lies over a patch of deeper paint can have gone there: a piece of the figure that shrank from its own
    edge. A hole in the middle of a piece is something new lying on it, of the colour of what is behind by chance."""
    node = node & zone
    ring = grow(node, 6) & ~node & stays
    for shows in above:
        here = shows[node]
        here = here[here >= 0]
        if not len(here):
            continue
        top = int(np.bincount(here).argmax())
        if top not in hers or ring.any() and np.any([s[ring] == top for s in above], axis=0).mean() > .5:
            return False
    return True
