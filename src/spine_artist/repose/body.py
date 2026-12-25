"""Where a drawing has a figure below her head, when it was free to draw her in another pose: the segmenter's masks of her and of
her parts are made one, and what shows of the room between her fingers or in the crook of an arm is taken out of it."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import matte, outfit
from .masks import among, around, blobs, closed, disc, far, grow, ink, nearest_paint, opened, soft, wear
from .matte import _filled

LIMB = ('arm', 'hand', 'finger', 'leg', 'foot')
CLOTH = ('sleeve', 'shirt', 'shorts', 'shoe', 'sock')
GAP = 14                    # px: a smaller gap is none
ROOM = 9.                   # levels: so near to the bare room a place in the drawing is that
THIN = 2                    # px: the line round a finger
OF_CLOTH = 20.              # levels: so near to her clothes round the hand what shows between two fingers is those
FINGERS = 12                # px: half the gap between two fingers, at most
SHADED, NEAR_SKIN = 3, 32   # the darkest hundredths of a hand's skin that count as its shade, and how far skin may be from that
WITHIN = 8                  # px within her mask that what only one of the segmenter's answers has counts as hers
LIT = 14.                   # so much lighter than what lies on both sides of it: a lit line
RIMS = 10                   # px: no lit rim of cloth is wider
LINE_OFF, LINE_LONG = 7., 24        # levels that the thinnest outline is darker than what lies beside it; px that such a line goes on
CALM = 10.                  # levels: how much a plain ground varies
DEEPEST, SAME_TINT = .4, .08  # how much of its light her shade leaves a place of the room at least, and how evenly it takes it from the three colours
NIGHT = 64.                 # levels: a room so dark may be as dark as the line round a finger
ENDS = 40                   # px such a wedge goes on beyond where it is as wide as a finger's outline
LINE_WIDE = 4               # px beside the darkest of a line that are still of it
UNEVEN = .1                 # and how much of the room's light it may differ by from one spot of the place to the next
INKED, STEEP = 9., 18.      # levels that a line is darker than what lies on both sides of it, and from one pixel to the next at an edge
DIRECT = .3                 # so much of a gap's rim may have no line towards her
ECHO = .4                   # so much less dark than her outline near by is no outline of hers
BITE = 40                   # px: across a flaw in her outline that turns this wide
OUTLINED = .8               # so much of the edge of a hand on her head has a line of its own, and it is one
PARTED = .3                 # so much of the way between a place and her may have a line, and it is hers
GOES_ON = .5                # so much of what lies round a place, away from her, in its own paint, and it is but a bit of that
ON_ONE_SIDE = .55           # no more of what lies round a place is she when she only lies along it
GRIP = 6                    # px: what she holds lies no further from her hand: the line round a finger lies between
REACH = 120                 # px from her hand that the parts of what she holds are looked at
PATCH = 400                 # px: a smaller part of a thing, between two lines, tells nothing
STEP = 6.                   # levels from one pixel to the next where one thing ends and another begins, with no line
OPEN = .25                  # so much of the rim of a part may go on into the room as it was, at most
SHADED = .5                 # and so much of it may be the room in her shade
HANDY = 16                  # widths of her wrist, squared: a thing she holds in her hands is no larger
BORDERS = .25               # and when the drawing's own thing in her hands takes so much of its rim, the two are one


@dataclass
class Body:
    """Her below her head in a drawing."""

    hers: np.ndarray        # where it has her
    limb: np.ndarray        # what of that is an arm or a leg
    before: np.ndarray      # where one of them lies over her head as the rig has that
    sleeves: np.ndarray     # what of it is a sleeve or a shirt
    not_hers: np.ndarray    # what the mask of her has and is the room's
    holds: np.ndarray       # what of `hers` is a thing in her hands


def found(drawn: np.ndarray, masks: dict[str, np.ndarray], clothes, ahead: np.ndarray, trunk: np.ndarray,
          gone: tuple[np.ndarray, np.ndarray, float] | None = None) -> Body:
    """Where the drawing has her below her head.

    Args:
        ahead: What of the rig stays in front of her new body: her head, with the hair on her shoulders.
        trunk: Where the model was shown her trunk.
        gone: A thing in her hands that was the rig's and has gone from it: the room with it, where that paints it, and how far
            beside that the drawn one may lie (`of_the_thing`).
    """
    none = np.zeros(ahead.shape, bool)
    off = np.abs(soft(drawn, 1) - soft(clothes.bare, 1)).max(-1) > outfit.PAINTED
    girl = masks.get('girl', none)
    about = grow(girl, 8)

    def of_hers(mask):          # (a chair has legs too, and there are shoes on the floor)
        # (nor is a tree that a leg is seen to go on as: only this word has it for hers, and the drawing has it as it was)
        mask = mask & (about | ~grow(opened(mask & ~about & ~off, GAP // 2), GAP // 2))
        labels, stats = blobs(mask)
        on, new = (np.bincount(labels[at], minlength=len(stats)) / np.maximum(stats[:, 4], 1) for at in (about, off))
        return among(labels, [i for i in range(1, len(stats)) if on[i] > .5 or new[i] > .6])

    def get(*words):
        return np.any([none] + [of_hers(masks[w]) for w in words if w in masks], axis=0)

    limb, cloth, hair, face = get(*LIMB), get(*CLOTH), masks.get('hair', none), masks.get('face', none)
    sleeves = get('sleeve', 'shirt') & ~get('hand', 'finger')
    # a hand before her face or her hair is where the drawing has one and something else than the rig
    over = closed(limb & ahead & off & ~(hair & ~get('hand', 'arm', 'finger')), 3)
    before = opened(over, 3)
    before |= grow(before, ENDS) & over & get('hand', 'finger')      # (where the edge of her hair runs slantwise under a finger that is a thin wedge)
    labels, stats = blobs(before)
    before = among(labels, [i for i in range(1, len(stats)) if stats[i, 4] > outfit.SMALL])
    before |= _on_her_head(drawn, clothes.bare, get('hand', 'finger'), ahead)
    # (and of what the rig has in a thin strip across it, the rim of hair that lay under other hair, when it is not drawn)
    labels, stats = blobs(closed(limb & ~ahead, 3) & limb & ahead)
    new = np.bincount(labels[off], minlength=len(stats)) / np.maximum(stats[:, 4], 1)
    before |= among(labels, [i for i in range(1, len(stats)) if new[i] > .5])
    hers = (girl | limb | cloth) & ~((hair | face) & ~(limb | cloth)) & (~ahead | before)
    not_hers = doubtful(drawn, hers, girl & (limb | cloth))
    seen = hers & ~not_hers
    hers = _filled(closed(opened(seen, 1), 3), outfit.HOLE) & (~ahead | before)
    shut = opened(hers & ~grow(seen, 1), 2)       # (a gap no mask has, wider than any line: the space under a raised arm, or between two knees)
    labels, stats = blobs(hers)
    on = set(np.unique(labels[trunk]).tolist()) - {0}
    # (an ear of hers that shows behind her hair is neither, nor is anything apart from her that is no part of the girl)
    made, within = (np.bincount(labels[at], minlength=len(stats)) for at in (limb | cloth, girl))
    hers = among(labels, [i for i in range(1, len(stats))
                          if i in on or stats[i, 4] > 4 * outfit.LEAST and min(made[i], within[i]) > .5 * stats[i, 4]])
    # (the lit rim of her clothes may be as blue as the night behind it: up to the line round that, what the drawing has changed is hers)
    allowed = ~ahead | grow(before, 3)
    whole, hers = hers, outfit.to_the_lines(hers, drawn, allowed, off)
    # (nor is a finger the hair's that lies pale beside it, with a line of its own between: what is seen as her hand and is newly drawn)
    lost = whole & get('hand', 'finger') & off & ~hers
    hers |= grow(opened(lost, 2), 5) & lost
    # (nor is the lit rim of a knee the sky's that is as light behind it: no line parts it from her)
    bites = closed(hers, BITE) & grow(hers, RIMS) & grow(limb & ~get('hand', 'finger'), RIMS) & ~grow(get('hand', 'finger'), RIMS)
    hers |= _unparted(drawn, hers, opened((whole & limb | bites) & off & ~hers, 1), whole & limb)
    hers |= rims(hers, drawn, clothes.bare, allowed)
    hers |= lit_edge(hers, drawn, clothes.bare, off & allowed)
    # (a leg in trousers is no bare limb: their lit rim may well be as blue as the night behind it; nor is a foot in a white shoe)
    bare = limb & ~sleeves & ~get('shoe', 'sock') & grow(opened(limb & outfit._bare_skin(soft(drawn, 1), clothes.skin), 2), 8)
    hers = hers & ~between(drawn, clothes.bare, hers, bare, cloth | sleeves | limb & ~bare, girl | limb | cloth,
                           bare & get('hand', 'finger', 'foot'), shut)
    holds = held(drawn, clothes.bare, hers, get('hand', 'finger') & hers, hair | ahead & ~grow(before, 3))
    if gone is not None:
        holds |= of_the_thing(drawn, gone[0], clothes.bare, gone[1], hers | holds, hair | ahead & ~grow(before, 3), gone[2])
    fingers, slits = round_the_thing(off, holds, hers, get('hand', 'finger') & allowed)
    hers, holds = hers | fingers | grow(fingers, THIN + 1) & ink(drawn) & allowed, holds | slits & allowed
    return Body(hers | holds, limb & hers, before, sleeves, not_hers & ~(holds | fingers), holds)


def round_the_thing(off: np.ndarray, holds: np.ndarray, hers: np.ndarray, hands: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What belongs to a thing in her hands and was left out: the fingers that come round it from behind, which it cuts off from
    the rest of her, and the narrow slits between it and her hand where the drawing has not the room.

    Args:
        off: Where the drawing has something else than the room.
        holds: The thing.
        hers: What else is read as hers.
        hands: Her hands and fingers as the segmenter has them.
    """
    labels, stats = blobs(hands & off & ~(hers | holds))
    touches = set(np.unique(labels[grow(holds, GRIP)]).tolist())
    fingers = among(labels, [i for i in range(1, len(stats)) if i in touches and stats[i, 4] > outfit.SPECK])
    there = hers | holds | fingers
    labels, stats = blobs(closed(there, GAP // 2) & off & ~there)
    both = set(np.unique(labels[grow(holds, THIN)]).tolist()) & set(np.unique(labels[grow(hers & ~holds | fingers, THIN)]).tolist())
    return fingers, among(labels, [i for i in range(1, len(stats)) if i in both and stats[i, 4] <= outfit.LEAST])


def held(drawn: np.ndarray, bare: np.ndarray, hers: np.ndarray, hands: np.ndarray, head: np.ndarray) -> np.ndarray:
    """What a drawing has of its own in her hands: it is hers, though no mask of her has it.

    It is judged as a whole, between the drawing's lines and edges: a room that is only drawn a little aside goes on without a line
    into the room as the rig has it, and so does her shade.

    Args:
        hands: Her hands as the segmenter has them.
        head: What of her head and hair lies there.
    """
    off = np.abs(soft(drawn, 1) - soft(bare, 1)).max(-1) > outfit.PAINTED
    light = soft(drawn, .5).mean(-1).astype(np.float32)
    steep = np.hypot(cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3)) / 4
    line, taken, look = ink(drawn) | (steep > STEEP), hers | head, soft(drawn, 1)
    labels, stats = blobs(off & ~line & ~taken, 4)
    grip = grow(hands, GRIP)
    # (where a thing of its own ends, the drawing has a line or a step; a room drawn aside goes on into the room as it was)
    on, parts = ~off & ~line & ~taken & (steep < STEP), []
    for i in set(np.unique(labels[grow(hands, REACH)]).tolist()) - {0}:
        if stats[i, 4] >= PATCH:
            at = around(labels == i, 4)
            spot = labels[at] == i
            ring = grow(spot, 2) & ~spot
            if (ring & on[at]).sum() < OPEN * ring.sum() and not _runs_on(look[at], spot, taken[at]):
                parts.append(i)
    parts = among(labels, parts)
    shade = in_her_shade(drawn, bare, parts)
    # (what lies in it for the most part is the ground all over: deeper close to her, and without a line that the room had there)
    ground = np.bincount(labels[shade], minlength=len(stats)) > SHADED * stats[:, 4]
    parts &= ~shade & ~ground[labels]
    # (with the lines between them and round them)
    labels, stats = blobs(parts | grow(parts, THIN + 2) & line & off & ~taken)
    whole = among(labels, [i for i in range(1, len(stats)) if stats[i, 4] >= PATCH and (grip & (labels == i)).any()])
    # (whole, with the dull spots in it, and without the spurs that run off it along an edge of the room)
    return opened(closed(whole, THIN + 2) & (off | line) & ~taken, THIN)


def held_by_her(thing: np.ndarray, hands: np.ndarray, before: np.ndarray, holds: np.ndarray, thick: float) -> bool:
    """Whether a thing of the rig is part of one that she holds in a drawing: a small one that her old hands held, with her
    new hands on it, and they end at it on both sides or what the drawing has of its own in them lies round it. (A desk or a
    sofa that a hand rests on is large, or no hand held it before.)

    Args:
        thing: All that the rig paints of it.
        hands: Her hands in the drawing.
        before: Where the rig paints her old hands.
        holds: What the drawing has of its own in her hands (`held`).
        thick: How wide her wrist is.
    """
    if not 0 < thing.sum() <= HANDY * thick ** 2 or (grow(thing, GRIP) & before).sum() <= outfit.LEAST:
        return False
    on = grow(thing, GRIP) & hands
    if on.sum() <= outfit.LEAST:
        return False
    labels, stats = blobs(hands)
    sides = sum((on & (labels == i)).sum() > outfit.SPECK for i in range(1, len(stats)) if stats[i, 4] > outfit.LEAST)
    rim = grow(thing, GRIP) & ~thing
    return bool(sides > 1 or (rim & holds).sum() > BORDERS * rim.sum())


def of_the_thing(drawn: np.ndarray, rig: np.ndarray, room: np.ndarray, thing: np.ndarray, hers: np.ndarray, head: np.ndarray,
                 reach: float) -> np.ndarray:
    """What a drawing has of a thing in her hands that was the rig's, beside what is read as hers already: where it still shows
    that as the rig paints it, and each part of what it has in place of the room that lies for the most where the thing was.

    Args:
        rig: The room with the thing.
        room: The room without it.
        thing: All that the rig paints of it.
        head: What of her head and hair lies there.
        reach: How far beside the rig's thing the drawn one may lie.
    """
    off = np.abs(soft(drawn, 1) - soft(room, 1)).max(-1) > outfit.PAINTED
    kept = opened(thing & off & (np.abs(soft(drawn, .7) - soft(rig, .7)).max(-1) < ROOM), 1)
    labels, stats = blobs(opened(off & ~hers & ~head, THIN))
    there = np.bincount(labels[grow(thing, round(reach))], minlength=len(stats))
    with_it = set(np.unique(labels[grow(hers | kept, 2 * THIN + 1)]).tolist())
    out = kept | among(labels, [i for i in range(1, len(stats)) if i in with_it and there[i] > .5 * stats[i, 4]])
    return out | closed(out | hers, THIN + 1) & grow(out, THIN + 1) & off & ~hers & ~head      # (no pinhole left in it)


def _on_her_head(drawn: np.ndarray, bare: np.ndarray, hand: np.ndarray, head: np.ndarray) -> np.ndarray:
    """What lies on her head of a hand, by the new lines round it: a finger tip on her cheek may be as pale as that."""
    out, new = head & False, grow(ink(drawn) & ~grow(ink(bare), 2), 2)
    labels, stats = blobs(hand & head)
    for i in range(1, len(stats)):
        if stats[i, 4] > outfit.SMALL:
            at = around(labels == i, 4)
            spot, beside = labels[at] == i, (head & ~hand)[at]
            rim = grow(spot, 1) & ~wear(spot, 1) & grow(beside, 2)
            if rim.any() and new[at][rim].mean() > OUTLINED:
                out[at] |= spot | grow(spot, 3) & new[at] & beside      # (with the line itself)
    return out


def _unparted(drawn: np.ndarray, hers: np.ndarray, places: np.ndarray, masked: np.ndarray | None = None) -> np.ndarray:
    """Those of some places beside her that no line of the drawing parts from her. One that no mask of a limb has (`masked`) must have her
    round it, not only along one side, and end where the place does: no line shows where her dark clothes begin, and a strip of the
    room lies beside them, or a paint that goes on beyond it."""
    labels, stats = blobs(places)
    lines, look, out = ink(drawn), soft(drawn, 1), []
    for i in range(1, len(stats)):
        at = around(labels == i, 4)
        spot = labels[at] == i
        ring = grow(spot, 2) & hers[at]
        if not ring.any() or (ring & grow(lines[at], 1)).sum() >= PARTED * ring.sum():
            continue
        if masked is not None and masked[at][spot].mean() <= .5:
            round_it = grow(spot, 2) & ~spot
            if ring.sum() <= ON_ONE_SIDE * round_it.sum() or _runs_on(look[at], spot, hers[at]):
                continue
        out.append(i)
    return among(labels, out)


def _runs_on(look: np.ndarray, spot: np.ndarray, hers: np.ndarray) -> bool:
    """Whether a place is but a bit of what lies round it: its paint goes on beyond it, away from her."""
    beyond = grow(spot, 3) & ~grow(spot, 1) & ~grow(hers, 1)
    if not beyond.any():
        return False
    return bool((np.abs(look - nearest_paint(np.float32(look), spot)).max(-1) <= outfit.PAINTED)[beyond].mean() > GOES_ON)


def beside_fingers(drawn: np.ndarray, bare: np.ndarray, hers: np.ndarray, hands: np.ndarray, other: np.ndarray, cloth: np.ndarray) -> np.ndarray:
    """What shows of the room between her fingers: all but her fingers and the lines round them. (Her own shadow lies on the room
    there, so it need not look like the room.)

    Args:
        bare: The room as the rig has it.
        hands: Her bare hands as the segmenter has them: it has every finger, only `hers` closes the gaps.
        other: What else of her the drawing has, and beyond which nothing is asked.
        cloth: Her clothes: between two fingers may lie her own trousers and not the floor.
    """
    sure, out = wear(hands, 3), np.zeros(hands.shape, bool)
    labels, stats = blobs(closed(hands, 3))
    for i in range(1, len(stats)):
        at = around(labels == i, 2 * FINGERS)
        hand, inner = labels[at] == i, sure[at] & (labels[at] == i)
        if not inner.any():
            continue
        paint = drawn[at]
        now, skin = soft(paint, .5), np.median(paint[inner], axis=0)
        share = (now * skin).sum(-1) / max(float((skin ** 2).sum()), 1)
        # (beside its outline a finger is no darker than any of the hand is inside, nor lighter: what is darker, is the shadow under it)
        least = max(.62, min(.95, float(np.percentile(share[inner], SHADED))) - .05)
        most = max(1.1, float(np.percentile(share[inner], 100 - SHADED)) + .05)
        to_skin = np.abs(now - np.clip(share, least, most)[..., None] * skin).max(-1)
        rest = opened(other[at] & ~grow(hands[at], 3), 2)
        flesh = opened(hands[at] & hand & (to_skin < NEAR_SKIN), 2)
        pieces, sizes = blobs(flesh)
        flesh = among(pieces, [k for k in range(1, len(sizes)) if sizes[k, 4] > 8 * GAP])
        about = hers[at] & (closed(hand, FINGERS) | grow(hand, 5)) & ~grow(rest, 2)
        pieces, sizes = blobs(opened(about & ~grow(flesh, THIN), 1))
        its = grow(cloth[at] & ~grow(hands[at], 3), 4)
        limb = grow(rest & ~cloth[at], 4)

        def before_her(spot):       # (her own trousers, not the floor)
            beside = grow(spot, 8) & ~grow(flesh, THIN + 2)
            if (its & beside).sum() > .4 * beside.sum() or _in_her_clothes_paint(paint, bare[at], cloth[at] & ~grow(hands[at], 3), spot):
                return True
            # (nor is the shade between her hand and the thigh it lies on, unless the drawing has the room there)
            return ((limb | its) & beside).sum() > .4 * beside.sum() and not _shows_the_room(paint, bare[at], spot)

        out[at] |= among(pieces, [k for k in range(1, len(sizes)) if sizes[k, 4] >= GAP and not before_her(pieces == k)])
    return out


def _shows_the_room(drawn: np.ndarray, bare: np.ndarray, spot: np.ndarray) -> bool:
    """Whether a drawing has the room in a place, be it in her shade."""
    off = np.abs(soft(drawn, .7) - soft(bare, .7)).max(-1)
    return float(np.median(off[spot])) < 2 * ROOM or bool(in_her_shade(drawn, bare, spot).any())


def _in_her_clothes_paint(drawn: np.ndarray, bare: np.ndarray, cloth: np.ndarray, spot: np.ndarray) -> bool:
    """Whether what shows between two fingers has the paint of her clothes round the hand, and not the room's, be it in her shade."""
    if cloth.sum() < 8 * GAP:
        return False
    inside = cv2.distanceTransform(np.uint8(spot), cv2.DIST_L2, 5)
    inside = inside >= .6 * inside.max()        # (not the lines beside it)
    paint, room = (np.median(soft(a, .5)[inside], axis=0) for a in (drawn, bare))
    of_cloth = np.percentile(np.abs(soft(drawn, .5)[cloth] - paint).max(-1), 10)
    share = np.clip((paint * room).sum() / max(float((room ** 2).sum()), 1), DEEPEST, 1.1)
    return of_cloth < min(OF_CLOTH, .5 * np.abs(paint - share * room).max())


def between(drawn: np.ndarray, bare: np.ndarray, hers: np.ndarray, limb: np.ndarray, cloth: np.ndarray, said: np.ndarray,
            hands: np.ndarray, shut: np.ndarray | None = None) -> np.ndarray:
    """The room that shows between her fingers, or in the crook of an arm: a mask closes so narrow a gap, but the drawing has the
    room itself there. (Clothes may well be as light as the wall behind them, so only what lies on a limb is looked at.)

    Args:
        bare: The room as the rig has it.
        limb: Her bare arms and legs.
        said: What any mask has of her: what only their closing has is hers but where the room shows.
        hands: Her bare hands and feet.
        shut: Places round which she goes and that no mask has: hers, unless the drawing shows the room there, be it in her shade.
    """
    def large(mask):
        labels, stats = blobs(mask)
        return among(labels, [i for i in range(1, len(stats)) if stats[i, 4] >= GAP])

    may = hers & grow(limb, 6) & ~opened(cloth & ~grow(limb, 2), 2)
    same = np.abs(soft(drawn, .7) - soft(bare, .7)).max(-1) < ROOM
    gaps, open_ = large(opened(same & may, 1)), large(opened(same & hers & ~grow(said, 1), 1))
    free = beside_fingers(drawn, bare, hers, hands & hers, cloth | limb, cloth)
    if shut is not None:
        open_ |= in_her_shade(drawn, bare, shut & hers)
    gaps, may = gaps | open_, may | grow(open_, 6) & hers & ~said
    # and on into its corners, over what is nearer to the room there than to the skin beside it, never over the line round a finger
    inner = wear(limb & hers & ~gaps, 3)
    weight = soft(inner.astype(np.float32), 12)
    skin = soft((drawn * inner[..., None]).astype(np.float32), 12) / np.maximum(weight, 1e-3)[..., None]
    off, own = np.abs(drawn - bare).max(-1), np.where(weight > 1e-3, np.abs(drawn - skin).max(-1), 0)
    # (a drawing leaves the room a little lighter there; what is darker is a line)
    near = (off < 1.7 * ROOM) | (off < np.minimum(own, 5 * ROOM)) & ((bare - drawn).max(-1) < 1.7 * ROOM)
    loose = hers & near & closed(limb, 6) & ~limb & ~cloth       # (between two fingers, what no mask says is hers but only their closing)
    for _ in range(24):
        gaps |= grow(gaps, 1) & near & may | grow(gaps | ~hers, 1) & loose
    # and to its very end, up to the line round the fingers: a drawing's room is not quite the rig's there, but it is no skin
    first = gaps | ~hers & grow(gaps, 8)
    weight = soft(first.astype(np.float32), 5)
    air = soft((drawn * first[..., None]).astype(np.float32), 5) / np.maximum(weight, 1e-3)[..., None]
    way = air - skin
    like = ((drawn - skin) * way).sum(-1) / np.maximum((way ** 2).sum(-1), 1) > .3
    light = (np.minimum(air, skin).mean(-1) - drawn.mean(-1)) < 2 * ROOM
    onward = like & light & (weight > 1e-3) & ~inner & may & ~_from_the_line_on(~light & grow(gaps, 16), first)
    for _ in range(12):
        gaps |= grow(gaps, 1) & onward
    labels, stats = blobs(hers & ~gaps, 4)
    gaps |= among(labels, [i for i in range(1, len(stats)) if stats[i, 4] < GAP]) & grow(gaps, 2)      # (nor a speck of it left in there)
    gaps |= free                # (a hand has its fingers and the line round them, and nothing else)
    out = opened(gaps | ~hers, 1) & hers       # (no spur a pixel wide)
    out |= closed(out | ~hers, 2) & gaps       # (but a neck between two places of it is none)
    labels, stats = blobs(out)
    side = np.bincount(labels[grow(~hers, 1)], minlength=len(stats))

    def before_her(i):          # (what shows between two fingers before her own trousers is those, however like the floor)
        spot = labels == i
        ring = grow(spot, 3) & ~spot
        return (spot & said).sum() > .5 * stats[i, 4] and (ring & ~grow(limb, 2)).sum() > .15 * ring.sum()

    out = among(labels, [i for i in range(1, len(stats)) if side[i] or stats[i, 4] >= GAP and not before_her(i)])       # (nor a pinhole)
    # (before a room as dark as a line the line is the finger's all the same: it is darker than what of the room lies beside it)
    dim = soft(drawn, .5).mean(-1).astype(np.float32)
    beside = cv2.dilate(np.where(out, dim, 0).astype(np.float32), disc(3))
    line = (soft(bare, .5).mean(-1) < NIGHT) & (beside - dim > LINE_OFF) & grow(limb & hers & ~out, 3)
    return parted_by_a_line(drawn, hers, out & ~line)


def _from_the_line_on(line: np.ndarray, room: np.ndarray) -> np.ndarray:
    """What lies as far from the room between two fingers as the line round a finger does, or beyond it: the finger. (A line is thin and
    pale in places, and through such a place its far side would go with the room.)"""
    if not line.any() or not room.any():
        return line & False
    away = far(room)
    _, nearest = cv2.distanceTransformWithLabels((~line).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of_line = np.zeros(int(nearest.max()) + 1, np.float32)
    of_line[nearest[line]] = away[line]
    return grow(line, LINE_WIDE) & (away > of_line[nearest] - .5)


def in_her_shade(drawn: np.ndarray, bare: np.ndarray, places: np.ndarray) -> np.ndarray:
    """Those of some places where the drawing has the room, only darker by one share all over: it lies in her shade there. (The line
    round a place is hers.)"""
    now, was = soft(drawn, .7), np.maximum(soft(bare, .7), 1)
    labels, stats = blobs(places)
    out = places & False
    for i in range(1, len(stats)):
        if stats[i, 4] < GAP:
            continue
        at = around(labels == i, 1)
        spot = labels[at] == i
        shares = np.median(now[at][spot] / was[at][spot], axis=0)
        share = float(shares.mean())
        off = np.abs(now[at][spot] - share * was[at][spot]).max(-1) / np.maximum(was[at][spot].max(-1), ROOM / UNEVEN)
        if DEEPEST < share < 1.1 and np.abs(shares - share).max() < SAME_TINT and np.median(off) < UNEVEN:
            out[at] |= spot & ((share * was[at] - now[at]).mean(-1) < LINE_OFF)
    return out


def parted_by_a_line(drawn: np.ndarray, hers: np.ndarray, gaps: np.ndarray) -> np.ndarray:
    """What of supposed gaps in her is one: a line or an edge parts it from her. A palm before a grey stair may have the colour of that,
    but nothing parts it from the rest of the hand."""
    light = soft(drawn, .5).mean(-1).astype(np.float32)
    dark = cv2.morphologyEx(light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) - light
    steep = np.hypot(cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3)) / 4
    line = (dark > INKED) | (steep > STEEP)
    labels, stats = blobs(gaps & ~line, 4)
    rest, none = hers & ~gaps, []
    for i in range(1, len(stats)):
        at = around(labels == i, 6)
        spot, plain = labels[at] == i, rest[at] & ~line[at]
        ring = grow(spot, 1) & ~spot
        open_, lined = (ring & plain).sum(), (ring & line[at] & grow(plain, 4)).sum()
        if open_ > max(DIRECT * (open_ + lined), 3):
            none.append(i)
    lost = among(labels, none)
    kept = among(labels, [i for i in range(1, len(stats)) if i not in set(none)])
    # (a line goes with what lies beside it)
    return gaps & ~lost & ~(line & grow(lost, 3) & ~grow(kept, 3))


def doubtful(drawn: np.ndarray, hers: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """What only one of the segmenter's two answers (the girl, her parts by name) has, and that narrow or riddled with holes, and what
    no line in the drawing keeps from the room: a chair's back beside her, the shade she casts on a sofa."""
    sure = sure | wear(hers, WITHIN)
    doubt, out = hers & ~grow(sure, 4), np.zeros_like(hers)
    if doubt.any():
        area = grow(doubt, 6)
        at = around(area, 4)
        out[at] = matte.parted(drawn[at], area[at], [sure[at], ~closed(hers, 3)[at]]) == 1
    return out & hers


def lit_edge(hers: np.ndarray, drawn: np.ndarray, bare: np.ndarray, new: np.ndarray) -> np.ndarray:
    """What is left out of a lit line along her edge that she has for the rest, with the line outside it. A mask ends now outside such a
    line and now inside it, and where the room is as dark as her outline no line tells: her back would have steps.

    Args:
        new: Where the drawing has something else than the room, and may have her.
    """
    light, room = (soft(a, .6).mean(-1).astype(np.float32) for a in (drawn, bare))
    ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    lit = (light - cv2.morphologyEx(light, cv2.MORPH_OPEN, ball) > LIT) & new & grow(hers, RIMS // 2)
    labels, stats = blobs(lit)
    mine = np.bincount(labels[hers], minlength=len(stats))
    goes_on = [i for i in range(1, len(stats)) if mine[i] > .5 * stats[i, 4] and np.hypot(*stats[i, 2:4]) >= LINE_LONG]
    on = among(labels, goes_on) & ~hers
    return (on | grow(on, THIN) & (light < room - 2)) & ~hers


def rims(hers: np.ndarray, drawn: np.ndarray, bare: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """What lies between her and an outline that runs along her, with that line: the lit rim of her clothes may be as blue as the
    night behind it, and a mask then ends now at the line inside it and now at the one outside. The one she ends at is the stronger."""
    light, room = (soft(a, .6).mean(-1).astype(np.float32) for a in (drawn, bare))
    ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    line, had = (cv2.morphologyEx(a, cv2.MORPH_CLOSE, ball) - a for a in (light, room))       # (how dark, with something lighter on both sides)
    had = cv2.dilate(had, np.ones((7, 7), np.uint8))        # (a room has lines of its own)
    # (what she ends at: how much darker her rim is than what lies further in)
    here = cv2.dilate(np.where(wear(hers, 3), light, 0).astype(np.float32), np.ones((9, 9), np.uint8)) \
        - cv2.erode(np.where(hers, light, 255).astype(np.float32), np.ones((3, 3), np.uint8))
    away, nearest = cv2.distanceTransformWithLabels((~hers).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ends_at = np.zeros(int(nearest.max()) + 1, np.float32)
    ends_at[nearest[hers]] = here[hers]
    # (and how dark her outline is near by at most: beside that a faint arc over her knee is but an echo of it)
    rim = np.where(hers & ~wear(hers, 3), line, 0).astype(np.float32)
    near = cv2.dilate(rim, np.ones((4 * RIMS + 1, 4 * RIMS + 1), np.uint8))
    # it runs along her: across it is the way away from her
    gx, gy = (cv2.Sobel(light, cv2.CV_32F, *d, ksize=3) for d in ((1, 0), (0, 1)))
    xx, yy, xy = (soft(a, 1.5) for a in (gx * gx, gy * gy, gx * gy))
    turn = .5 * np.arctan2(2 * xy, xx - yy)
    out = soft(away.astype(np.float32), 2)
    ox, oy = (cv2.Sobel(out, cv2.CV_32F, *d, ksize=3) for d in ((1, 0), (0, 1)))
    along = np.abs(np.cos(turn) * ox + np.sin(turn) * oy) > .85 * np.hypot(ox, oy)
    lines = (line > np.maximum(np.maximum(LINE_OFF, .8 * ends_at[nearest]), ECHO * near)) & (line > 2 * had) & (room - light > LINE_OFF)
    lines &= along & (away < RIMS) & allowed & ~hers
    # (what of it her mask has already goes on in it)
    labels, stats = blobs(closed(lines | hers & ~wear(hers, 3) & (line > LINE_OFF), 3))
    lines &= among(labels, [i for i in range(1, len(stats)) if np.hypot(*stats[i, 2:4]) >= LINE_LONG])
    own = closed(hers | lines, RIMS // 2) & ~closed(hers, RIMS // 2) & grow(lines, RIMS // 2) & allowed
    out = opened(hers | own, 1) & ~hers
    labels, stats = blobs(out)
    # (before a room as busy as blossom any dark spot of that may pass for a line)
    whole, look = hers | out, soft(drawn, .6)

    def calm(i):
        beyond = grow(labels == i, 2 * RIMS) & ~grow(whole, 3) & allowed
        return beyond.sum() > 30 and look[beyond].std(axis=0).max() < CALM

    return among(labels, [i for i in range(1, len(stats)) if stats[i, 4] >= LINE_LONG / 2 and calm(i)])
