"""Another outfit on a posed figure, from one drawing.

She keeps her pose, so whatever is new moves as the old clothes did at the same place. The drawing is taken apart into what
the rig moves on its own (an arm, the trunk, a hat), and from the back to the front each of these is put on whole, going on
under what lies over it."""
from __future__ import annotations

import re
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .. import pose
from .binding import CELL, MOST_BONES, Moments, posed
from .edge import edge
from .limb import LIMBS, Limb
from .masks import among, around, blobs, closed, deep, disc, far, grow, ink, nearest_paint, opened, soft, step, wear
from .matte import _filled, parted, spread
from .order import ASIDE, SLIP, SOLID, Order, bands, joined, read, tucked
from .order import BAND as SLIDES
from .paint import BESIDE, SEAM, cloth_sheet, extent, met, off_mixtures, patch_sheet, straight_on, unmixed
from .place import FINISH, Large, by_cells
from .plan import LINE, TUCK, NothingNew, Part, Plan, _covers, _part, sheets, wiped
from .rest import CRACK, FADE, OFF, bared, breaks_off, cut_off, in_tone, on_figure, over_the_room, unpainted
from .scene import Piece, Place, Scene, as_image, flat, owners, solid, uncovered
from .show import cut, drawn_at, shown

INNER = 6           # px inside a mask that are surely what it names
EVEN_OF = 8         # px of a piece from its nearest on that say its paint
BAND = 12           # px beyond it that may be
PULL = .004         # how strongly the mask speaks against the lines
DOUBT = .2          # and by how much less so beyond its edge where the drawing is not the rig's own
GAP = 20            # px: half as wide a gap between two pieces of the old clothes goes with them
UNDER = 3           # px it goes on under it, whatever else it does
OVER = 1            # px a layer is taken wider for what goes on under it: its outline must not stay on that
EDGING = 2          # px round the new clothes in which the drawing mixed them with what lies behind
LEAST = 400         # px: a smaller piece of a layer is none
HANGS = .5          # so much of a strand lies on the old clothes or on what hangs over them, or it is hair of her head
STUMP = .25         # and so much of one lies under another of that thing, or it does without it
NEAR = .15          # of two old pieces at a place the one in sight counts when the other hangs this little more on the body
EVEN = 30           # px over which the weights of two old pieces that meet run into each other
OUTLINE = 3         # px round what the still shows of her where its own outline is
STRIDE = 8          # px between the points whose way through the animations is followed
MARGIN = .06        # room for the new clothes round the old ones, as a share of the longer side of those
HOLDS = 1           # px round what stays that the model never touches...
BRIM = 8            # px: ...but what lies beside a hat, whose edge is drawn anew
HIGH, WIDE = .8, .35    # how far over her hair and beside it a new hat may reach, by the size of her face...
CROWN = 1.6             # ...and how far from her eyes that hair lies
ABOVE = .4              # and the middle of her head from them, by the size of her face as well
PRESSED = .3            # hair this near to a hat, by its size, is as the drawing has it: it may lie flat there
REPLACES = .3           # new headwear that lies by this share on the old moves as that did, other moves with her face
START = .9          # the noise the large drawing takes the small one over at: clothes have no fingers to lose
HAND = .6           # and a hand that is drawn again with its arm: it keeps its fingers and its hold
DRAFT, PIXELS = 800_000, 1_500_000      # how large the small and the large drawing are
EDGE = 24           # px of what stays that they show round what is let go
PAINTED = 12        # a colour this far (of 255) from the still's is painted anew
PLAIN, ALIKE = 4, .8    # a place whose colours differ by less than this has nothing to know it by; two others are the same one
HEM = 10            # px: as wide a strip along her hair may the segmenter leave out of its mask
FADES = 12          # px: as softly may a wrist end in an old sleeve
FEW = .2            # of a hand: with less bare skin in sight it wears a glove
JOIN = 14           # px from a hand its skin and that of the arm drawn to it are compared
GAIN = 1.25         # as much lighter or darker may that make the arm there
REACHES = 2.5       # and as far up, by how wide it is
ALL = .85           # a piece with this share of skin in it is a bare limb
BARE = .5           # a hand, or a wrist, with this share of skin in it has nothing on
LOSES = .25         # by the width of her wrist: half as thin a strip of a bare limb may a drawing have a little aside
TAPER = 1.          # by the size of her face: how flat a curve a strand ends along where a veil hid its end
LIKE = .5           # a drawing this much nearer to one picture than to another shows that one
SMALL = 400         # px: a smaller piece of new clothes is the segmenter's noise
SEED = 7            # px round a limb's bones that are surely it
JOINS = 10          # px from a hand where only its own arm is
APART = 30          # px from the bones of the limb in front where another's bones tell nothing
HOLE = 3000         # px: a smaller hole in the trunk is a gap in the segmenter's mask
SPECK = 24          # px: a smaller piece that no layer has is left out
SLIDES_OUT = 60.    # px: no thing she lies on slides further under her than this
SHRUNK, LINELESS = 16., .3      # px deep and no more a thing before all of her is covered that is only drawn smaller; she has no line along so much of it
UNLIKE = 24         # a colour (of 255) this far from the drawing's is seen to be another
GLASS = .1          # what covers more than this of what lies behind it, within its own outline, is glass and no gap
VEIL = .2           # what has less that is firm than this share of what is thin is a veil
FRINGE = 12         # so much darker than the paint beside it a pixel at an outline is still that line's
LIGHTER = .35       # of its depth: where a line has become lighter by that it is over
BETWEEN = 50        # px: clothes go on under what is up to twice this wide with clothes on both sides
SWAY = 24           # px round what hung over the old clothes in which it may move and still has to lie on the new ones
NEVER = 16          # px: as deep under the old clothes nobody was ever to see the room
MEET = 6            # px: places that touch along less do not run on into each other
KIN = 10.           # levels by which one paint differs from itself on two sides of a place where nothing is drawn
CHIP = 500          # px: a smaller piece of what lies behind, seen there past the end of what stands before it, is a flaw of the room
ROUND = 6           # px round what the still shows of a piece that count as its own there (`show.shown`)
RIM = .15           # what the old clothes hid of a hand is its wrist when it is wider than this share of the hand
SKIN = 60           # how far (RGB) what is bare may be from the colour of her face
TINT = 23           # how far (RGB without its lightness) skin in the light or in the shade is from that: a pale glove is farther
SLIVER = 3          # px beside a hat in which a strand of hair that the drawing has not would stay as a line along it
STRAND = 6          # px: half as wide as a strand that is no more than a strand
HATS = ('hat', 'cap')
TIED = re.compile(r'strings?|straps?|laces?|tassels?|ribb?(?:on|orn)s?|bows?|frills?')     # on a sleeve
STRAPPED = re.compile(r'belts?|bands?')      # what goes round her and may hang loose as a strap does
WRAPS = re.compile(r'blankets?|towels?|quilts?')     # no garment, but she may wear it as one
FURNITURE = re.compile(rf'(?:{pose.FURNITURE.pattern}|cushion|pillow|curtain)s?')     # the room's, whatever is tied to it
# what is put on over the rest, by the names `pose.LABELS` does not have...
OUTER = re.compile(r'outer\w*|kimono|haori|yukata|hakama|robe|gown|overcoat|cardigan|blazer|windbreaker|poncho|shawl|jumper')
SCARF = re.compile('scarf|scarves|mufflers?|stole|neckerchief')
FOOTWEAR = re.compile('shoes?|boots?|heels?|sandals?|sneakers?|crocs?|slippers?|clogs?|loafers?|geta')
# ...and what else a piece says it is when it is a garment, and no thing of the room (`for_her`)
GARMENT = re.compile(rf'{OUTER.pattern}|{FOOTWEAR.pattern}|coat|jacket|cape|cloak|hoodie|sweater|sleeves?|cuffs?|gloves?|shirts?|'
                     r'blouse|apron|dress|vest|\w*skirts?|pants|shorts?|trousers?|socks?|stockings?|tights|swimsuit|bikini|cloth(?:es)?|'
                     r'armou?r')
GLOVES = re.compile('gloves?')     # what a hand of hers may still be in where the rig counts it to the room
# hers when they lie against what she takes off, though no mask knows them: a jacket round her on the chair, a skirt on the bed
HERS_BY_NAME = re.compile(r'jumper|armou?r|\w*skirts?')
TRIMMINGS = re.compile(r'leaf|leaves|leafs|beads?|berr(?:y|ies)|mesh|net|petals?')     # of what is worn on a head, never grown
HEADGEAR = re.compile(r'\w*(?:cap|hat|visor|helmet|hood)s?')     # the last word of what she wears on her head...
VEILS = re.compile('veils?')     # ...and any word of it
SHADOW = {'shadow', 'shadows'}      # the words that name a piece a shadow
# where the top of her skull is, by the size of her face: round a point so far above her eyes, from so far to so far out, within so
# many degrees of the way up...
SKULL, NEARER, FARTHER, TILTED = .2, .6, .85, 45
TOPPED = .85     # ...with her headwear on, so much of it is painted, or the way up on her is not what it was taken for
BARED = .22      # and when so much of that paint goes with the headwear, her head is not drawn under it
SHOULDERS, SURE = (5, 6), .38       # their places among her joints, and how sure those have to be
# as many of the pixels where a lock that stays ends under one that is lifted may show no line, against the root of the area of
# her face: more of them is a blunt cut end
BLUNT = .3
HOLLOW = .08        # half as wide a gap between two locks is still inside her hair, against that root
LINED = .12         # so much darker than the lock it ends (of 1) is its drawn line
HAIRDO = re.compile(r'strands?|locks?|dango|osage|wings?')      # hair by another name, and a wing: beside hair they may hang over her clothes
RINGS = re.compile(r'bangles?|bracelets?|wrist\w*|watch|choker|necklace')     # worn, though a head's bone may carry it
# what is hers wherever the rig hangs it: her sweat, what is worn and no other list names, also as rigs misspell it
ON_HER_ANYWHERE = re.compile(r'\w*sweat|whistle|headdress|emblem|earlings?|tai|colla|collors?|jersey|tanktop|sailor|'
                             r'(?:upper|lower)body|groin')
NOTHING = re.compile(r'layer|obj|object|image|img|sprite|part|copy|bg|back|front|f|b')      # words that are no thing's own name
LIFTS = .3          # so much of what shows of a piece lies over the old clothes before it is taken off them
THIN = .2           # a piece with less than this share wider than a strand is one, and is taken off by less
MOSTLY_HERS = .4    # so much of her face in sight says that a piece is the skin of it
INSIDE = .9         # so much of a piece in the mask of her headwear is headwear, whatever it is named...
SEEN_HAIR = .1      # ...unless it is named for hair and so much of it lies in the mask of her hair as well
EARS_IN = .5        # so much of a costume's ears in that mask is enough: it may hold their band and little more
IN_HAIR = re.compile(r'(?:hair)?(?:bands?|katyusha|ribb?(?:on|orn)s?|clips?|pins?|acc\w*|ties?|bows?|ornaments?|deco\w*|flowers?)')    # worn there
LIMB_WORDS = {'arm': ('arm', 'sleeve', 'hand', 'glove'), 'leg': ('leg', 'stocking', 'shoe', 'foot')}
PEOPLE = ('girl', 'face', 'hair')


@dataclass
class Hidden:
    """Pieces of her that go on under what she takes off, which hid how they end: hair in a headdress."""

    slots: set[str]
    reaches: np.ndarray             # where the still without the old clothes shows them
    under: np.ndarray               # where the clothes lay that hid them
    behind: np.ndarray              # the still without the old clothes and without them

    def ends(self, drawn: np.ndarray, stays: np.ndarray, hat: np.ndarray | None = None) -> np.ndarray:
        """Where they go on and a drawing that has her at `drawn`, and there a new `hat`, shows none of her."""
        by = self.under & False if hat is None or not hat.any() else far(hat) <= PRESSED * hat.sum() ** .5
        hers = grow(drawn, 1) | grow(stays, OUTLINE) & ~by
        may = self.under | by
        gone = grow(opened(self.reaches & may & ~hers, 1), 2) & may & ~hers      # (with their soft edge)
        if hat is None or not hat.any():
            return gone
        # (beside a hat no strand is too thin to be seen: it goes, and as much of it under the hat's own soft edge)
        beside = self.reaches & may & grow(hat, SLIVER) & ~drawn
        return self._rootless(gone | beside | grow(beside, SLIVER) & hat)

    def _rootless(self, gone: np.ndarray) -> np.ndarray:
        """And what is left of a thin strand that has lost its root goes with it, up to where it joins the rest of her hair: it would
        hang in the air, though a drawing shows it that was begun with it."""
        left = self.reaches & ~gone
        (thin, stats), lost = blobs(left & ~grow(opened(left, STRAND), 2)), blobs(gone & self.reaches)
        ends = [n for n in range(1, len(stats)) if stats[n, 4] >= SPECK]
        of = {n: np.unique(lost[0][grow(thin == n, 2) & (lost[0] > 0)]) for n in ends}
        strand = among(thin, [n for n in ends if lost[1][of[n], 4].sum() > (2 * STRAND) ** 2])
        return gone | grow(strand, OUTLINE) & ~(left & ~strand)     # (with its outline)


@dataclass
class Freer:
    """What a drawing changes besides her clothes when it was free to draw her in another pose."""

    head: np.ndarray            # her head with her hair is the rig's own to the last pixel: a patch there would hide the line of her chin
    room: np.ndarray            # where the rig has no finished room behind the old clothes, a map cut off below a coat: as it is drawn
    shades: np.ndarray          # where of that but a shadow of her old pose is gone, that lay on the piece beneath any veil
    limbs: np.ndarray           # the limbs that come over what of her hair hangs over her
    trunk: set[str]             # the old clothes of her trunk: all of her lies as high as those did
    level: float
    shaded: np.ndarray | None = None    # the drawing with the shadow she casts, when that is a sheet of its own...
    falls: int = -1                     # ...on this piece: what is drawn higher shows it as it is drawn
    kept: np.ndarray | None = None      # her hair behind her that the rig has finished: it stays the rig's own
    hands: np.ndarray | None = None     # what lies on a thing of the room with a hand lies on it
    light: Callable | None = None       # what brings a sheet of hers into the light of the scene (`tone.light`)
    mended: list[tuple[float, np.ndarray, bool]] | tuple = ()   # sheets that mend her hair: how high, where, and if without a line
    cloth: np.ndarray | None = None     # what of her is clothes and not her skin


@dataclass
class Wardrobe:
    """What the figure takes off, and what stays."""

    groups: dict[str, list[str]]    # the old clothes, by what moves on its own: the rig's limbs, the trunk, ``headwear``
    hands: set[str]                 # the pieces that are a hand or what it holds
    worn: np.ndarray                # where the still shows them
    head: np.ndarray                # where of those it shows headwear
    stays: np.ndarray               # where it shows what stays of her and what she holds
    bare: np.ndarray                # the still without the old clothes
    has: np.ndarray                 # where that shows her
    wrists: np.ndarray              # what goes of her hands with the old sleeves (`unsleeved`)...
    lost: dict[str, np.ndarray]     # ...and how much of each of their pieces
    hair: Hidden                    # what is on her head but the headwear
    skin: list[float] | None = None # the colour of her face, when it is known
    body: np.ndarray | None = None  # where she is under them, which the model was shown flat (`form`)
    hid: np.ndarray | None = None   # where of `worn` more than a shadow lay on the room, which need not be finished there

    @property
    def old(self) -> set[str]:
        return {slot for slots in self.groups.values() for slot in slots}

    def as_it_was(self, drawing: np.ndarray) -> np.ndarray:
        """Where a drawing shows what is on her head as the rig has it: a light bun before a light window is in no mask of her."""
        off, gone = (soft(np.abs(drawing - picture).mean(-1).astype(np.float32), 3) for picture in (self.bare, self.hair.behind))
        return self.hair.reaches & (gone > PLAIN) & (off < LIKE * gone)

    def without(self, drawn: np.ndarray, hat: np.ndarray | None = None) -> np.ndarray:
        """The still without the old clothes, and without the hair they hid, or a new `hat` lies on, that a drawing that has
        her at `drawn` has not."""
        return np.where(self.hair.ends(drawn, self.stays, hat)[..., None], self.hair.behind, self.bare)


def unsleeved(bare: np.ndarray, reaches: np.ndarray, under: np.ndarray, skin=None,
              still: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """What goes of her hands with the old clothes, for the new arms to be drawn there.

    Nobody has seen how a hand goes on in its sleeve, and it may be painted as wide as that: the arm that is drawn to it now
    goes on from what was in sight. A glove goes on to its own end though, the line across it; and the bare wrist that begins
    there goes whole, if a bit of it was in sight or not. So does a cuff painted onto a bare hand, and the line there too.

    Args:
        bare: The still without the old clothes.
        reaches: Where that shows her hands.
        under: Where the clothes lay.
        skin: The colour of her face, when it is known.
        still: The still with the old clothes, when it is known.

    Returns:
        What goes, and which of it is the line of such a cuff.
    """
    hidden = reaches & under
    # (not the edge of a hand that lies on them)
    hidden &= grow(opened(hidden, max(2, round(RIM * deep(reaches).max()))), 3)
    labels, stats = blobs(reaches & ~ink(bare), 4)     # (a line one pixel wide parts them where it runs aslant too)
    labels[stats[labels, 4] < SPECK] = 0    # (what lies within a line is the line's)
    painted = _painted_cuffs(bare, reaches, under, skin, still)
    arms = _beyond_gloves(bare, reaches & ~painted, under, skin)
    if len(stats) < 2 or not hidden.any():
        return hidden | painted | arms, painted
    unseen = np.bincount(labels[hidden], minlength=len(stats))
    seen = stats[:, 4] - unseen
    wide = np.zeros(len(stats))
    np.maximum.at(wide, labels, 2 * deep(labels > 0))
    wrists = []
    for i in range(1, len(stats)):
        if unseen[i] >= SPECK and seen[i] < max(unseen[i], wide[i] ** 2):       # little of it was in sight...
            beside = np.unique(labels[grow(labels == i, 2 * LINE)])
            if any(seen[k] > max(seen[i], SPECK) for k in beside if k not in (0, i)):       # ...beyond a line across the hand
                wrists.append(i)
    wrist = among(labels, wrists)
    ended = set(np.unique(labels[hidden & grow(wrist, 2 * LINE)])) - {0, *wrists}
    glove = among(labels, list(ended)) & hidden
    # (the line across is the glove's, and those along its sides are the wrist's)
    lines, rest = reaches & (labels == 0), (labels > 0) & ~wrist
    sides = lines & grow(wrist, 2 * LINE) & ~grow(rest, 2 * LINE)
    cuffs = _cuffs(bare, labels, wrists, skin)
    cut = hidden & ~glove & ~(lines & grow(glove, 2 * LINE))
    # (where the old sleeve ended on it the outline of the new one comes to lie, and that is on both sides of its end; what
    # stays goes on over that by the `EDGING` that `_gone` leaves)
    cut |= grow(cut & ~wrist, LINE + EDGING) & reaches & ~grow(among(labels, list(ended)) | wrist, 2 * LINE)
    return wrist | sides | cuffs | cut | painted | arms, cuffs | painted


def _beyond_gloves(bare: np.ndarray, reaches: np.ndarray, under: np.ndarray, skin) -> np.ndarray:
    """The bare arm of a hand in a glove, from the old clothes to where the glove ends. A new arm that is bare too would show
    where the old one, a little otherwise wide and lit, went on in it; at the end of the glove nothing shows."""
    out = np.zeros(reaches.shape, bool)
    if skin is None or not under.any():
        return out
    near, lines, even = grow(under, 2 * LINE), ink(bare), soft(bare, 1)
    hers = _bare_skin(even, skin)
    labels, stats = blobs(reaches)
    for i in range(1, len(stats)):
        hand = labels == i
        glove = opened(hand & ~hers & ~lines, 2)
        if glove.sum() < max(.35 * (hand & hers).sum(), SPECK):        # (a bare hand has other spots too)
            continue
        places, sizes = blobs(opened(hand & hers & _flesh(even, skin), 3))
        arm = among(places, [k for k in range(1, len(sizes)) if sizes[k, 4] >= 4 * SPECK and ((places == k) & near).any()])
        if not arm.any():
            continue
        # (the edge of a glove may have the glow of the skin beside it, and skin in it is the hand's)
        at = around(hand, 4)
        arm_ = parted(bare[at], hand[at], [(glove | (places > 0) & ~arm)[at], wear(arm, 1)[at]]) == 1
        # what is left of the line across is the glove's, but no notch of it
        cut = closed(arm_ & ~(lines[at] & grow(glove[at] & ~arm_, LINE)), LINE) & hand[at]
        out[at] |= opened(cut, LINE) | cut & ~grow(glove[at], 2 * LINE)
    return out


def _bare_skin(looks: np.ndarray, skin) -> np.ndarray:
    """Whether colours are her skin's, however light or dark. (The light on a pale glove is as bright, but not as warm.)"""
    warmth, skin = (lambda colour: colour[..., 0] - colour[..., 1:].mean(-1)), np.asarray(skin, float)
    least = float(warmth(skin))
    warm = warmth(looks) > least - max(.75 * abs(least), 4)
    out = warm & _tinted(looks, skin)
    rest = warm & ~out
    out[rest] = _shade(looks[rest][None], skin)[0]
    return out


def _flesh(looks: np.ndarray, skin) -> np.ndarray:
    """Whether colours are her skin's, in the light or in the shade."""
    return (np.linalg.norm(looks - np.asarray(skin, float), axis=-1) < 1.5 * SKIN) & _tinted(looks, skin)


def _tinted(looks: np.ndarray, skin) -> np.ndarray:
    """Whether colours have the tint of her skin, however light they are."""
    hue = lambda colour: colour - np.mean(colour, axis=-1, keepdims=True)
    return np.linalg.norm(hue(looks) - hue(np.asarray(skin, float)), axis=-1) < TINT


def _painted_cuffs(bare: np.ndarray, reaches: np.ndarray, under: np.ndarray, skin, still: np.ndarray | None = None) -> np.ndarray:
    """The end of an old sleeve that is painted onto a bare hand, however much of it was in sight: beside the old clothes, not in
    the hand's colour nor in a shade of that, and small beside it, or in the paint of the sleeve there. (A glove without
    fingers is large, and of another cloth.)"""
    out = np.zeros(reaches.shape, bool)
    if skin is None or not under.any():
        return out
    looks, near, away = soft(bare, 1), grow(under, 2 * LINE), far(under)
    labels, stats = blobs(reaches)
    for i in range(1, len(stats)):
        hand = labels == i
        flesh = hand & _flesh(looks, skin)
        if stats[i, 4] < SPECK or flesh.sum() < FEW * stats[i, 4]:
            continue
        other = hand & ~_shade(looks, np.median(looks[flesh], axis=0)) & ~_bare_skin(looks, skin)
        places, sizes = blobs(opened(other, 2))
        for k in range(1, len(sizes)):
            spot = places == k
            if sizes[k, 4] < 4 * SPECK or not (spot & near).any():
                continue
            small = flesh.sum() > max(.5 * stats[i, 4], 2 * sizes[k, 4])
            # (a glove in the colour of the sleeve is farther from that than the bare wrist between them)
            if small or still is not None and np.median(away[spot]) < np.median(away[flesh]) and _one_cloth(looks, spot, still, under):
                out |= grow(spot, 2 * LINE) & (other | hand & ink(bare))
    return out


def _one_cloth(looks: np.ndarray, spot: np.ndarray, still: np.ndarray, under: np.ndarray) -> bool:
    """Whether most of a spot on her hand has colours that the old clothes beside it have."""
    beside = under & (far(spot) < 2 * deep(spot).max())
    if beside.sum() < SPECK:
        return False
    theirs = np.unique((still[beside] // PAINTED).astype(int), axis=0)
    away = [np.abs(theirs - colour).max(-1).min() for colour in (looks[spot][::7] // PAINTED).astype(int)]
    return np.mean(np.array(away) <= 1) > .6


def _shade(looks: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """Where a picture has that skin, in the light or in the shade: that is darker, and redder the darker it is."""
    out = np.zeros(looks.shape[:2], bool)
    shades = np.array([skin * light * np.array([1, 1 - red, 1 - red]) for light in np.linspace(.55, 1, 10)
                       for red in np.linspace((1 - light) * .4, .35, 6)])
    low, high = shades.min(0) - SKIN / 3, shades.max(0) + SKIN / 3
    may = np.all([(looks[..., i] > low[i]) & (looks[..., i] < high[i]) for i in range(3)], axis=0)     # (none lies outside of these)
    colours = looks[may].astype(float)
    near = np.zeros(len(colours), bool)
    for shade in shades:
        near |= ((colours - shade) ** 2).sum(-1) < (SKIN / 3) ** 2
    out[may] = near
    return out


def _cuffs(bare: np.ndarray, labels: np.ndarray, goes: list[int], skin) -> np.ndarray:
    """The lines between bare skin and those of the areas `goes` that are none: a cuff's own, and no end of the skin."""
    out = np.zeros(labels.shape, bool)
    off = lambda there: float(np.linalg.norm(np.median(bare[there], axis=0) - skin))
    for i in goes if skin is not None else ():
        away = far(labels == i)
        for k in set(np.unique(labels[away <= 2 * LINE])) - {0, *goes}:
            # (the paint right there: a glove further up may be one area with the skin)
            if off((labels == k) & (away <= 4 * LINE)) < min(SKIN, off(labels == i)):
                out |= grow((labels == 0) & (away + far(labels == k) <= 2 * LINE), 1)
    return out


def grown(slot: str) -> bool:
    """Whether a piece has grown on her and is nothing she could take off: hair, but not what is worn in it, wings, a tail,
    horns, a halo, and her head itself, which a rig may hang on her neck."""
    words = pose._words(slot)
    return hairy(slot) or any(re.fullmatch('(?:back|base)?head', word) for word in words) and all(
        re.fullmatch('(?:back|base)?head', word) or pose.CONTROL.fullmatch(word) for word in words)


def hairy(slot: str) -> bool:
    """Whether it is one of those that grow on a head, and not that head: under it she is not bald."""
    words = pose._words(slot)
    return (any(pose.GROWN.fullmatch(word) for word in words)
            or pose._label(slot) == 'hair' and not any(IN_HAIR.fullmatch(word) for word in words))


def sewn(slot: str) -> bool:
    """Whether a piece on an arm is by its name one of her clothes, however far off her it hangs: a sleeve, what is tied to it."""
    return pose._label(slot) in ('sleeve', 'top', 'outer', 'bottom') or any(
        TIED.fullmatch(word) or OUTER.fullmatch(word) for word in pose._words(slot))


def garment(slot: str) -> str:
    """What garment a piece is a piece of, by its name but for its numbers and its side; none for the name of any other thing, a
    ribbon's too: those a room may have as well."""
    words = pose._words(slot)
    if any(pose.GROUND.fullmatch(word) for word in words) or not any(GARMENT.fullmatch(word) or SCARF.fullmatch(word) for word in words):
        return ''
    return ' '.join(word for word in thing(slot).split() if word not in pose.SIDE_WORDS)


def strapped(slot: str) -> bool:
    """Whether a piece is by its name a belt or a band and nothing else: the free end of one she wears, and no helmet's or lamp's."""
    words = set(thing(slot).split()) - set(pose.SIDE_WORDS)
    return bool(words) and all(map(STRAPPED.fullmatch, words))


def of_her_things(slot: str) -> str:
    """The `thing` a piece is a piece of, when that is by its name what she wears, has on her or carries, or a limb of hers; none
    for any other: a room has its tufts and boards by one name too, and no chair is hers for the ribbon on it."""
    words = pose._words(slot)
    if any(pose.GROUND.fullmatch(word) or FURNITURE.fullmatch(word) or word == 'shadow' for word in words):
        return ''
    kinds = (TIED, STRAPPED, OUTER, GARMENT, SCARF, WRAPS, RINGS, pose.CARRIED)
    return thing(slot) if limb_of_hers(slot) or any(kind.fullmatch(word) for kind in kinds for word in words) else ''


def lock(slot: str) -> bool:
    """Whether a piece is by its name a lock of her hair and nothing else that has grown on her: a halo hangs on nothing, a wing on her back."""
    return of_hair(slot) and not any(pose.GROWN.fullmatch(word) for word in pose._words(slot))


def limb_of_hers(slot: str) -> bool:
    """Whether a piece is by its name a limb of hers: a finger's word says so only with a side, for the middle of a thing and a
    ring are none."""
    words = pose._words(slot)
    return pose._limb_named(slot) and not any(pose.GROUND.fullmatch(word) for word in words) and (
        bool(pose._side(slot)) or not any(pose.FINGER.fullmatch(word) for word in words))


def for_her(slot: str) -> bool:
    """Whether a piece is by its name a limb of hers or a garment."""
    words = pose._words(slot)
    return limb_of_hers(slot) or any(GARMENT.fullmatch(word) for word in words) and not any(
        pose.NO_LIMB.fullmatch(word) or pose.GROUND.fullmatch(word) for word in words)


def of_hair(slot: str) -> bool:
    """Whether a piece is by its name hair or a wing, what may hang over her clothes and stay hers."""
    words = pose._words(slot)      # (not by `pose._label`, which takes a bangle for a bang)
    return not _of_her_face(slot) and 'halo' not in words and any(pose.LOCK.fullmatch(word) or HAIRDO.fullmatch(word) for word in words)


def thing(slot: str) -> str:
    """What a piece is a piece of, by its name: its words but its numbers and on which side of her it lies, front or back; none
    for a name that says nothing."""
    return ' '.join(word for word in pose._words(slot) if not NOTHING.fullmatch(word))


def touching(bodies: dict[str, np.ndarray]) -> list[set[str]]:
    """Those of the pieces that are of one thing: with one name (`thing`) and touching each other."""
    out: list[tuple[str, set[str], np.ndarray]] = []
    for slot, body in bodies.items():
        name, reach = thing(slot), grow(body, 2)
        near = [one for one in out if name and one[0] == name and (one[2] & reach).any()]
        out = [one for one in out if not any(one is other for other in near)]
        out.append((name, {slot}.union(*(one[1] for one in near)), np.logical_or.reduce([body] + [one[2] for one in near])))
    return [slots for _, slots, _ in out]


def of_face(scene: Scene, slots: set[str], headwear=()) -> set[str]:
    """Those of the head's `slots` that are her face: what is named for it, and what is drawn in the skin of her face before the
    last such piece, as the whites of her eyes, which a rig may call anything.

    Args:
        headwear: The words for what she wears on her head: what is named for that is none of her face.
    """
    pieces = [piece for piece in scene.pieces((), scene.everything) if piece.slot in slots]
    out = {piece.slot for piece in pieces if _of_her_face(piece.slot) and not worn_ears(piece.slot, headwear)}
    # (what says it is worn is no skin, though it lies within her head's outline: a band, a frill of a headdress)
    says = lambda slot: any(TIED.fullmatch(word) or IN_HAIR.fullmatch(word) for word in pose._words(slot))
    worn = {piece.slot for piece in pieces if says(piece.slot)}
    skins = [piece for piece in pieces if (pose._label(piece.slot) == 'face' or 'head' in pose._words(piece.slot))
             and not hairy(piece.slot) and not named(piece.slot, headwear) and piece.slot not in worn]
    features = [piece.index for piece in pieces if piece.slot in out and not {'ear', 'ears'} & set(pose._words(piece.slot))]
    if skins and features:
        skin = max(skins, key=lambda piece: piece.body().sum())
        rows, cols = np.nonzero(skin.body())
        within = np.zeros(scene.size, np.uint8)
        if len(rows):       # (a face may be painted with holes for the eyes under it)
            cv2.fillConvexPoly(within, cv2.convexHull(np.stack([cols, rows], 1).astype(np.int32)), 1)
        within = within > 0
        out.add(skin.slot)
        out |= {piece.slot for piece in pieces if piece.index <= max(features) and not hairy(piece.slot) and piece.slot not in worn
                and not named(piece.slot, headwear) and not named(piece.slot, ('hat', 'cap', 'mask', 'glasses', 'goggles'))
                and (body := piece.body()).any() and (body & within).sum() > INSIDE * body.sum()}
    return out


def mostly_in(scene: Scene, slots: set[str], mask: np.ndarray, share: float) -> set[str]:
    """Those of the `slots` of which more than a `share` of what shows lies in a `mask`, and enough shows to tell."""
    out = set()
    for piece in scene.pieces((), scene.everything):
        if piece.slot in slots:
            seen = piece.whole(piece.seen > .5)
            if seen.sum() >= max(LEAST, STUMP * piece.body().sum()) and (seen & mask).sum() > share * seen.sum():
                out.add(piece.slot)
    return out


def in_hand(arm: dict) -> set[str]:
    """The pieces the rig itself says an arm holds: those between the parts of its hand, and those it hangs outside of her that go
    with the arm all the same, unless they are named for a limb or for what is worn."""
    return set(arm.get('grips', ())) | {slot for slot in arm.get('held', ()) if pose._label(slot) == 'prop' and not sewn(slot)}


def wardrobe(scene: Scene, figure: dict, parts: dict, headwear, holds, props=(), skin=None, anew=(), limbs=False) -> Wardrobe:
    """What she takes off for another outfit: all of the trunk, the arms and the legs, but not her hands and what they hold,
    nor what has grown on her.

    Args:
        headwear: The slots of the head she takes off as well.
        holds: The slots that are a hand or what it holds, whatever their names say.
        props: Those of them that are no hand.
        skin: The colour of her face, when it is known.
        anew: The slots of a hand that is drawn again with its arm (`of_bare_arms`): it goes with the sleeve.
        limbs: Whether she takes a new pose too: then her hands and what they hold go with the rest.
    """
    props = set() if limbs else set(props).union(*(in_hand(parts[arm]) for arm in ('arm_L', 'arm_R')))
    held = set() if limbs else set(holds) | props
    if not limbs:
        held |= {slot for arm in ('arm_L', 'arm_R') for slot in parts[arm]['slots'] if pose._is_hand(slot)}
    held -= set(anew)
    groups = {name: sorted(slot for slot in set(parts[name]['slots']) - held - scene.lights
                           if not grown(slot) and pose._label(slot) != 'hair') for name in LIMBS + ('trunk',)}
    groups |= {'headwear': sorted(headwear)}
    groups['trunk'] = sorted({*groups['trunk'], *_cast_on(scene, figure['slots'], {slot for slots in groups.values() for slot in slots})})
    groups = {name: slots for name, slots in groups.items() if slots}
    old = {slot for slots in groups.values() for slot in slots}
    pieces = scene.pieces(old, scene.everything)
    own = owners(pieces)
    on = lambda slots: np.isin(own, [i for i, piece in enumerate(pieces) if piece.slot in slots])
    everything = {a['slot'] for a in scene.attachments}
    stays = shown(scene, (set(figure['slots']) | held) & everything - old)
    worn, head = shown(scene, old), shown(scene, headwear)
    gaps = _gaps(scene, old, worn) & stays & ~on(held)
    worn, stays = worn | gaps, stays & ~gaps
    # (a bare leg that her hand lies behind is no sleeve of it)
    legs = _with_nothing_on(scene, {name: slots for name, slots in groups.items() if name.startswith('leg')}, skin)
    sleeves = worn & ~grow(np.any([worn & False, *legs.values()], axis=0), LINE)
    wrists, cuffs = unsleeved(flat(pieces), on(held - props), sleeves, skin, scene.picture()[..., :3].astype(np.float32))
    has, hand = on(set(figure['slots']) | held) & ~wrists, on(held - props)
    stays &= ~wrists & (has | ~grow(wrists, ROUND))
    goes = _gone(wrists, hand, cuffs)
    lost = {piece.slot: _to_its_end(goes, wrists, hand, piece.whole(piece.alpha)) for piece in pieces
            if piece.slot in held - props and (piece.body() & wrists).any()}
    bared = Dressed(scene, old, [], lost)
    hair = {slot for slot in figure['head_slots'] - old if 'halo' not in pose._words(slot) and not _of_her_face(slot)}
    return Wardrobe(groups, held, worn, head, stays, bared.picture(), has, wrists, lost,
                    Hidden(hair, on(hair), head, bared.picture(hair)), skin)


def _cast_on(scene: Scene, slots, old: set[str]) -> set[str]:
    """The shadows of what stays, as of her hair, that fall on the old clothes: they were painted for that cloth and go with it."""
    hers = [piece for piece in scene.pieces((), scene.everything) if piece.slot in old | set(slots)]
    shadows, out = [piece for piece in hers if 'shadow' in piece.slot.lower() and piece.slot not in old], set()
    bodies = [(piece, piece.body()) for piece in reversed(hers) if 'shadow' not in piece.slot.lower()] if shadows else []
    for shadow in shadows:
        left, on = shadow.whole(shadow.alpha > .05), 0
        size = left.sum()
        for piece, body in bodies:          # (from the highest one down: the first below it is what it falls on)
            if piece.index < shadow.index:
                on += (left & body).sum() if piece.slot in old else 0
                left &= ~body
        if on > .5 * size:
            out.add(shadow.slot)
    return out


def _with_nothing_on(scene: Scene, groups: dict[str, list[str]], skin) -> dict[str, np.ndarray]:
    """Where the still shows each of some limbs with nothing on, up to its outlines."""
    if skin is None or not groups:
        return {}
    looks, out = scene.picture()[..., :3].astype(np.float32), {name: np.zeros(scene.size, bool) for name in groups}
    even, lines = soft(looks, 1), ink(looks)
    flesh = _flesh(even, skin) & _bare_skin(even, skin)
    for piece in scene.pieces((), scene.everything):
        for name in (name for name, slots in groups.items() if piece.slot in slots):
            seen = piece.whole(piece.seen > .5)
            inside = wear(seen, 1) & ~lines
            if (share := (flesh & inside).sum() / max(inside.sum(), 1)) > ALL:
                out[name] |= seen & ~grow(opened(inside & ~flesh, LINE), LINE)
            elif share > 1 - ALL:       # (a leg and its sock may be one piece)
                part = closed(opened(seen & flesh, LINE), LINE) & seen
                out[name] |= part | grow(part, 2 * LINE) & seen & lines
    return out


def bare_limbs(scene: Scene, clothes: Wardrobe, shapes: dict[str, np.ndarray], thick: float) -> np.ndarray:
    """Where the still shows her arms and her legs with nothing on, as far as that is where her body has them (`form`: its
    `shapes`, and how wide her wrist is)."""
    out = np.zeros(scene.size, bool)
    limbs = {name: slots for name, slots in clothes.groups.items() if name in LIMBS and name in shapes}
    for name, limb in _with_nothing_on(scene, limbs if thick else {}, clothes.skin).items():
        labels, stats = blobs(limb)
        for i in range(1, len(stats)):
            spot = labels == i
            if stats[i, 4] > thick ** 2 and (spot & grow(shapes[name], round(LOSES * thick))).sum() > ALL * stats[i, 4]:
                out |= spot
    return out


def of_bare_arms(scene: Scene, clothes: Wardrobe, props, parts: dict, shapes: dict[str, np.ndarray], thick: float,
                 drawing: np.ndarray) -> set[str]:
    """The slots of each bare hand that a drawing goes on from with a bare arm. No sleeve ends there any more: however well the arm
    is drawn to the hand of the rig, a step in the skin or a bend in its outline shows where the one ends. So they are drawn in one
    go. A glove ends at its own hem.

    Args:
        props: What she holds: it is no hand.
        shapes: Her limbs as the model was shown them (`form`), and with `thick`, how wide her wrist is.
        drawing: The small drawing, the size of the still.
    """
    out = set()
    if clothes.skin is None or not thick:
        return out
    skin = _bare_skin(soft(drawing[..., :3].astype(np.float32), 1), clothes.skin)
    for arm in ('arm_L', 'arm_R'):
        slots = clothes.hands & set(parts[arm]['slots']) - set(props)
        hand = shown(scene, slots, 0)
        wrist = grow(hand, round(thick)) & ~hand & shapes.get(arm, hand & False)
        if all(part.any() and skin[part].mean() > BARE for part in (hand, wrist)):
            out |= slots
    return out


def gone_from(clothes: Wardrobe, bare: np.ndarray, masks: dict[str, np.ndarray], thick: float) -> float:
    """How much of what was `bare` of her a drawing has not, the largest piece of it, against the square of her wrist: new
    clothes may cover a knee, but the room never does."""
    has = grow(np.any([clothes.stays, *masks.values()], axis=0), 2 * LINE)
    _, stats = blobs(opened(bare & ~has, max(1, round(LOSES * thick))))
    return max((int(n) for n in stats[1:, 4]), default=0) / thick ** 2


def _gone(wrists: np.ndarray, hand: np.ndarray, cuffs: np.ndarray) -> np.ndarray:
    """How much of the bare wrists goes with their sleeves, 0 to 1: up to where the hand begins, as what is drawn there now runs
    on under or over its end, and elsewhere with their whole soft outline, that no line of it stays beside the new arm. The line
    of a cuff on bare skin goes whole."""
    goes = wrists & ~grow(hand & ~wrists, EDGING) | cuffs
    return soft((goes | grow(goes, 3) & ~hand).astype(np.float32), .6)


def _to_its_end(goes: np.ndarray, wrists: np.ndarray, hand: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """How much of one piece of her hands goes, by how much that covers: a wrist that nobody was to see in its sleeve may end
    softly there, over as much as `FADES`, and nothing of that stays."""
    faint = grow(goes > .5, FADES) & (cover < .5) & ~hand & ~grow(hand & ~wrists, EDGING)
    return np.where(faint, 1, goes) * (cover > 0)


def shows_her_face(scene: Scene, slots: set[str], face: np.ndarray, headwear=()) -> set[str]:
    """The one of the head's `slots` that is the skin of her face by what is seen of it, whatever the rig calls it: a hairpin, a
    shadow with a slip in its name.

    Args:
        face: Where her face is in the still.
        headwear: The words for what she wears on her head.
    """
    pieces = scene.pieces((), scene.everything)
    worn = {*headwear, 'hat', 'cap', 'mask', 'glasses', 'goggles', 'helmet'}
    most = _face(pieces, {slot for slot in slots if not named(slot, worn)}, face)
    if most is None or (pieces[most].whole(pieces[most].seen > .5) & face).sum() < MOSTLY_HERS * face.sum():
        return set()
    return {pieces[most].slot}


def _of_her_face(slot: str) -> bool:
    """Whether the rig names a piece of her face: that is as it is, whatever she wears."""
    return 'hair' not in slot.lower() and (
        pose._label(slot) in ('eyes', 'face') or bool({'ear', 'ears', 'mouth', 'nose'} & set(pose._words(slot))))


def _gaps(scene: Scene, old: set[str], worn: np.ndarray) -> np.ndarray:
    """The narrow gaps between two pieces of the old clothes that show what lies behind both: a strip of hair that went on under
    them on both sides is none that stays when they go."""
    pieces = scene.pieces((), scene.everything)
    own = owners(pieces)
    height = np.float32([-1] + [piece.index for piece in pieces])[own + 1]
    clothes = np.isin(own, [i for i, piece in enumerate(pieces) if piece.slot in old])
    if not clothes.any():
        return clothes
    lowest = cv2.erode(np.where(clothes, height, np.float32(1e6)), disc(2 * GAP))
    hers = np.isin(own, [i for i, piece in enumerate(pieces) if _of_her_face(piece.slot)])
    return closed(worn, GAP) & ~worn & (height < lowest) & (lowest < 1e6) & ~hers


def features(scene: Scene, figure: dict, face: np.ndarray) -> np.ndarray:
    """What of her face no hat covers: her eyes, her nose, her mouth and what lies between them, as the rig names them. What a
    segmenter calls her `face` goes up under her hair to where a brim may lie; it is that for a rig without such names."""
    slots = {slot for slot in figure['head_slots'] if pose._label(slot) == 'eyes' or {'mouth', 'nose'} & set(pose._words(slot))}
    rows, cols = np.nonzero(shown(scene, slots) & grow(face, HOLDS))
    if not len(rows):
        return face
    out = np.zeros(scene.size, np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(np.stack([cols, rows], 1).astype(np.int32)), 1)
    return out > 0


def head(scene: Scene, moments: Moments, figure: dict, face: np.ndarray, joints: list | None = None) -> dict | None:
    """Where her head is in the still, px: its middle (``at``), how far from that her hair lies that does not hang (``far``), how large
    her face is (``size``), a point on the line at her mouth (``mouth``) and the way up on her head (``up``). Her face tells that way,
    for a rig may call bones her neck and her head that lie across it; or her hair round it, when her eyes or her mouth are not in
    sight, or else where her shoulders are, by the `joints` of the still."""
    eyes, low = (np.argwhere(shown(scene, slots) & grow(face, HOLDS))[:, ::-1] for slots in (
        {slot for slot in figure['head_slots'] if pose._label(slot) == 'eyes'},
        {slot for slot in figure['head_slots'] if {'mouth', 'nose', 'lip', 'lips'} & set(pose._words(slot))}))
    size = float(face.sum()) ** .5
    if not size:
        return None
    if not len(eyes) or not len(low) or np.hypot(*(eyes.mean(0) - low.mean(0))) < .1 * size:
        mid = np.argwhere(face)[:, ::-1].mean(0)
        hair = np.argwhere(shown(scene, {slot for slot in figure['head_slots'] if pose._label(slot) == 'hair'}))[:, ::-1]
        hair = (hair - mid)[np.hypot(*(hair - mid).T) < .8 * size]
        turns = np.unique(np.rint(np.degrees(np.arctan2(hair[:, 1], hair[:, 0])) / 10) % 36) * np.pi / 18
        up = np.array([np.cos(turns).sum(), np.sin(turns).sum()]) / max(len(turns), 1)
        if np.hypot(*up) < .1:
            sure = joints is not None and min(joints[i][2] for i in SHOULDERS) > SURE
            up = mid - np.mean([joints[i][:2] for i in SHOULDERS], axis=0) if sure else up * 0
        if not np.hypot(*up):
            return None
        up /= np.hypot(*up)
        eyes, low = mid[None] + up * .15 * size, mid[None] - up * .25 * size
    eyes, low = eyes.mean(0), low.mean(0)
    long = float(np.hypot(*(eyes - low)))
    up = (eyes - low) / long
    return {'at': (eyes + up * ABOVE * size).round(1).tolist(), 'far': round(CROWN * size, 1), 'size': round(size, 1),
            'mouth': low.round(1).tolist(), 'up': up.round(3).tolist()}


def on_head(size: tuple[int, int], head: dict) -> np.ndarray:
    """Where her hair may lie that does not hang down: round the middle of her `head`, above her mouth."""
    rows, cols = np.mgrid[:size[0], :size[1]].astype(np.float32)
    (x, y), (low_x, low_y), up = head['at'], head['mouth'], head['up']
    return (np.hypot(cols - x, rows - y) < head['far']) & ((cols - low_x) * up[0] + (rows - low_y) * up[1] > 0)


def crown(scene: Scene, moments: Moments, figure: dict, face: np.ndarray, keep: np.ndarray, worn: np.ndarray) -> np.ndarray:
    """Where a hat may come to lie, whatever she wore on her head before: on her hair above her eyes, and higher.

    Args:
        face: Where the segmenter sees her face.
        keep: What no hat covers (`features`).
        worn: Where she wears something on her head.
    """
    size, out = face.sum() ** .5, np.zeros(scene.size, np.uint8)
    if not size or not keep.any():
        return out > 0
    bones, head = moments.rig['bones'], figure['head']
    neck = {b['name']: i for i, b in enumerate(bones)}.get(bones[head].get('parent'), bones[head].get('parent'))
    up = np.array((0., -1.))
    if neck is not None:
        at = moments.pixels(np.array([moments.still['bones'][b][4:6] for b in (head, neck)], float), scene.everything)
        if np.hypot(*(at[0] - at[1])) > .1 * size:
            up = (at[0] - at[1]) / np.hypot(*(at[0] - at[1]))
    rows, cols = np.mgrid[:scene.size[0], :scene.size[1]].astype(np.float32)
    eyes = [float(v[keep].mean()) for v in (cols, rows)]
    right, down = cols - eyes[0], rows - eyes[1]
    hers = shown(scene, {slot for slot in figure['head_slots'] if 'halo' not in pose._words(slot)})
    above = right * up[0] + down * up[1] > 0
    hair = (hers & (np.hypot(right, down) < CROWN * size) | worn) & above
    if hair.sum() < LEAST:
        return out > 0
    hull = cv2.convexHull(np.stack([cols[hair], rows[hair]], 1).astype(np.float32))[:, 0]
    # (as far as a hat may stand up from it)
    cv2.fillConvexPoly(out, cv2.convexHull(np.rint(np.concatenate([hull, hull + up * HIGH * size])).astype(np.int32)), 1)
    return grow(out > 0, round(WIDE * size)) & above        # (her cheeks and her ears are hers)


def _face(pieces: list[Piece], slots, face: np.ndarray) -> int | None:
    """Which of the pieces in those slots has most of her face in sight."""
    seen = {i: int((piece.whole(piece.seen > .5) & face).sum()) for i, piece in enumerate(pieces) if piece.slot in slots}
    return max((i for i in seen if seen[i]), key=seen.get, default=None)


def loose(scene: Scene, slots: set[str], lifted: set[str]) -> set[str]:
    """Those of the hair among the head's `slots` that stays and hangs on nothing once the `lifted` pieces are off: the tip of
    a strand, which the rest of her hair no longer reaches."""
    bodies: dict[str, np.ndarray] = {}
    for piece in scene.pieces((), scene.everything):
        if piece.slot in slots | lifted:
            bodies[piece.slot] = bodies.get(piece.slot, False) | piece.body()
    stays = {slot for slot in bodies if slot not in lifted}
    if not stays or not lifted & set(bodies):
        return set()
    labels, stats = blobs(grow(np.logical_or.reduce([bodies[slot] for slot in stays]), 2))
    head = labels == 1 + int(np.argmax(stats[1:, 4]))
    whole, _ = blobs(grow(np.logical_or.reduce(list(bodies.values())), 2))
    hers = among(whole, sorted(set(np.unique(whole[head]).tolist()) - {0}))
    return {slot for slot in stays if of_hair(slot) and bodies[slot].any() and not (bodies[slot] & head).any()
            and (bodies[slot] & hers).sum() > .5 * bodies[slot].sum()}


def headgear(scene: Scene, slots: set[str]) -> set[str]:
    """Those of the head's `slots` that are by the last word of their name what she wears on her head, or a veil, with its strap, which has
    the same name before that, and with what sits on it, as a pin. What has grown on her shows through it or stands before it,
    and stays."""
    words = {slot: pose._words(slot) for slot in slots}
    hats = {slot for slot, said in words.items() if said and (HEADGEAR.fullmatch(said[-1]) or any(map(VEILS.fullmatch, said)))
            and not _of_her_face(slot)}
    if not hats:
        return hats
    out = hats | {slot for slot, said in words.items() if any(said[:len(words[hat])] == words[hat] for hat in hats)}
    pieces = scene.pieces((), scene.everything)
    on = closed(np.any([np.zeros(scene.size, bool)] + [piece.body() for piece in pieces if piece.slot in hats], axis=0), 4)
    under = min((piece.index for piece in pieces if piece.slot in hats), default=0)
    face = of_face(scene, slots)
    grew = {slot for slot, said in words.items() if any(pose.GROWN.fullmatch(word) for word in said)}
    return out | {piece.slot for piece in pieces if piece.slot in slots - face - grew and piece.index > under
                  and not of_hair(piece.slot) and (body := piece.body()).any() and (body & on).sum() > .8 * body.sum()}


def other_heads(scene: Scene, moments: Moments, figure: dict, hats: set[str]) -> list[dict]:
    """The heads the rig has of her besides the one of the still, as a side view for part of a take, and what goes from each.

    Each comes with its ``slots``, with those ``hats`` of them that go when the `hats` go from the still's head, and with the
    ``size`` of its face. Such a head has pieces named as hers are behind a word of its own, eyes among them, on bones apart
    from hers."""
    if not hats:
        return []
    rig, hers = moments.rig, figure['head_slots']
    under = pose._tree(rig)[1]
    bone = {slot['name']: slot['bone'] for slot in rig['slots']}
    own = set(under(figure['head']))
    said = {name: pose._words(name) for name in bone}
    twins: dict[str, dict[str, set]] = {}
    for name, words in said.items():
        if name not in hers and bone[name] not in own and len(words) > 1:
            if like := {other for other in hers if said[other] == words[1:]}:
                twins.setdefault(words[0], {})[name] = like
    out = []
    for first, pairs in sorted(twins.items()):
        if not any(pose._label(other) == 'eyes' for like in pairs.values() for other in like):
            continue        # (a second pair of something, not a head with a face of its own)
        below = [set(under(bone[name])) for name in pairs]
        bones = set().union(*(some for some in below if figure['head'] not in some))
        # (all that hangs there is that head's, a nose under a name of its own too)
        slots = {name for name in bone if bone[name] in bones and name not in hers and not pose._arm_side(name)}
        exact = {name.lower(): name for name in hers}
        kinds = [said[hat] for hat in hats]
        gone = set()
        twin = {name: exact.get(name[len(first):].lstrip('_ ').lower()) if said[name][:1] == [first] else None for name in slots}
        for name in slots:
            namesake = twin[name]
            if namesake:        # (what has the very name of one of hers does as that does)
                gone |= {name} & {name if namesake in hats else None}
            elif not grown(name) and (said[name][1:] in kinds or in_hair(name)):
                gone.add(name)
        stay = {name for name, namesake in twin.items() if namesake and namesake not in hats}
        gone |= of_one_thing(scene, {name for name in slots - stay if not grown(name)}, gone)
        gone |= headgear(scene, slots) - stay
        gone |= of_the_headwear(scene, rig, slots, gone, np.zeros(scene.size, bool)) - stay
        face = of_face(scene, slots)
        gone -= face
        skin = np.zeros(scene.size, bool)
        for piece in scene.pieces((), scene.everything):
            if piece.slot in face:
                skin |= piece.whole(piece.seen > .5)
        over = gone | {name for name in slots if of_hair(name) or pose._label(name) == 'hair'}
        there = head(scene.lifting(over), moments, {'head_slots': slots}, skin)
        gone -= kept_on(scene, slots, gone, there)
        if gone:
            out.append({'slots': sorted(slots), 'hats': sorted(gone), 'size': there['size'] if there else 0.})
    return out


def kept_on(scene: Scene, slots: set[str], headwear: set[str], head: dict | None) -> set[str]:
    """Those of the `headwear` that stay on, whatever she is to wear: all of it where the rig has not drawn her head whole under
    it, so that the top of her skull would be cut off or bare without it. Her old hat over new clothes is right then.

    Args:
        slots: Her pieces that may paint her head, the headwear among them or not: all of her but her arms. Her halo counts for none.
        head: Where her head is (`head`), best told with her headwear and her hair lifted off, which hide her eyes; with none,
            nothing stays.
    """
    if not head or not headwear:
        return set()
    up, size = np.array(head['up']), head['size']
    x, y = np.array(head['at']) - up * (ABOVE - SKULL) * size
    rows, cols = np.mgrid[:scene.size[0], :scene.size[1]].astype(np.float32)
    far = np.hypot(cols - x, rows - y)
    top = (far > NEARER * size) & (far < FARTHER * size) & ((cols - x) * up[0] + (rows - y) * up[1] > np.cos(np.radians(TILTED)) * far)
    pieces = [piece for piece in scene.pieces((), scene.everything)
              if piece.slot in slots | headwear and 'halo' not in pose._words(piece.slot)]
    painted = lambda of: np.any([top & False] + [piece.body() for piece in pieces if piece.slot in of], axis=0) & top
    worn = painted(slots | headwear)
    bared = worn & ~painted(slots - headwear)
    if worn.sum() <= TOPPED * top.sum() or bared.sum() <= BARED * worn.sum():
        return set()
    return set(headwear)


def of_the_headwear(scene: Scene, rig: dict, slots: set[str], hats: set[str], headwear: np.ndarray) -> set[str]:
    """What is of her headwear besides the `hats` found so far: the shadows named for those of the head's `slots`, and what the
    `rig` hangs on a bone of one of them and the mask of her headwear holds, as the far ends of a band that stick out past her.
    A hat's own ears or horns need no mask. A bone that carries her eyes or her face as well is her head's and says nothing."""
    below = pose._tree(rig)[1]
    bone = {slot['name']: slot['bone'] for slot in rig['slots']}
    faces = {bone[slot] for slot in bone if pose._label(slot) in ('eyes', 'face')}
    words = {slot: pose._words(slot) for slot in bone}
    grew = {slot for slot, said in words.items() if any(pose.GROWN.fullmatch(word) for word in said)}
    out, hung = set(), set()
    for hat in hats & set(bone):
        own = set(below(bone[hat]))
        if not own & faces:
            on = {slot for slot in bone if bone[slot] in own} - hats
            hung |= {slot for slot in on - grew if not of_hair(slot)}
            if any(HEADGEAR.fullmatch(word) for word in words[hat]):
                out |= {slot for slot in on & grew if 'halo' not in words[slot]}
    out |= mostly_in(scene, hung, headwear, INSIDE)
    name = lambda slot: ' '.join(word for word in thing(slot).split() if word not in SHADOW)
    named_ = {name(slot) for slot in hats} - {''}
    return out | {slot for slot in slots - hats if SHADOW & set(words.get(slot, ())) and not of_hair(slot) and name(slot) in named_}


def torn(scene: Scene, head: set[str], lifted: set[str], old: np.ndarray, face: np.ndarray) -> set[str]:
    """Those of the `lifted` locks that her hair cannot do without: without them a gap opens inside its outline, where the room
    or her skin shows through, or a lock that stays ends blunt, with no line, where the lifted one covered it.

    Args:
        head: The pieces on her head.
        old: Where her old clothes are: what is bared there is where the new ones come.
        face: Where the segmenter sees her face.
    """
    pieces = [piece for piece in scene.pieces((), scene.everything) if piece.slot in head]
    size = float(face.sum()) ** .5
    if not size or not lifted & head:
        return set()
    at = around(np.any([piece.body() for piece in pieces], axis=0), round(HOLLOW * size) + 4)
    bodies = [piece.body()[at] for piece in pieces]
    hair, none = [of_hair(piece.slot) for piece in pieces], np.zeros(bodies[0].shape, bool)
    bare: dict[int, np.ndarray] = {}        # (where each hair ends with no line, found once)

    def ends_bare(i):
        if i not in bare:
            shade = pieces[i].whole(pieces[i].sample[..., :3].max(-1))[at]
            line = bodies[i] & (shade < (np.median(shade[bodies[i]]) - LINED if bodies[i].any() else 0))
            bare[i] = bodies[i] & ~wear(bodies[i], 1) & ~grow(line, 3)
        return bare[i]

    out: set[str] = set()
    while True:
        goes = [piece.slot in lifted - out for piece in pieces]
        rest = np.any([none] + [b for b, gone, h in zip(bodies, goes, hair) if not gone and h], axis=0)
        kept = sum((b.astype(np.int16) for b, gone in zip(bodies, goes) if not gone), none.astype(np.int16))     # (how many stay)
        labels, _ = blobs(~closed(rest, max(1, round(HOLLOW * size))), 4)
        border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        inside = ~among(labels, border.tolist()) & (kept == 0) & ~old[at]
        more = set()
        for slot in lifted - out:
            lock = np.any([none] + [b for b, piece in zip(bodies, pieces) if piece.slot == slot], axis=0)
            if (inside & lock).sum() > LEAST:
                more.add(slot)
                continue
            ends = 0
            for i, body in enumerate(bodies):
                if not goes[i] and hair[i] and (body & lock).any():      # (where no other piece that stays covers its end)
                    ends += int((ends_bare(i) & lock & (kept <= body)).sum())
            if ends > BLUNT * size:
                more.add(slot)
        if not more:
            return out
        out |= more


def under_headwear(scene: Scene, slots: set[str], headwear: np.ndarray, hair: np.ndarray, said=()) -> set[str]:
    """Those of the head's `slots` that lie almost wholly in the mask of her headwear, and are that though a rig calls them hair;
    not what the segmenter sees as hair there too, as a lock that stands up among what she wears. What has grown on her, her halo, her
    ears, her horns, only when that is `said` to be what she wears; a costume's animal ears (`worn_ears`) need not lie so wholly in
    the mask, which may hold what they stand on alone."""
    own = {slot for slot in slots if any(pose.GROWN.fullmatch(word) for word in pose._words(slot)) and not named(slot, said)}
    worn = {slot for slot in slots if worn_ears(slot, said)}
    out = mostly_in(scene, slots - own - worn, headwear, INSIDE)
    out -= mostly_in(scene, {slot for slot in out if of_hair(slot)}, hair, SEEN_HAIR)
    ears = mostly_in(scene, worn, headwear, EARS_IN)
    return out | ears | of_one_thing(scene, worn, ears)


def worn_ears(slot: str, said) -> bool:
    """Whether a piece is by its name an animal's ears and one of the things `said` has ears in it (bunny ears, a cat ear
    headband): a costume's, worn. A plain ear may be her own."""
    words = pose._words(slot)
    animals = any(pose.ANIMAL_EARS.fullmatch(word) for word in words) or (
        any(re.fullmatch('ears?', word) for word in words) and any(pose.ANIMAL.fullmatch(word) for word in words))
    return animals and any(word in ('ear', 'ears') for thing in said for word in thing.lower().split())


def in_front(scene: Scene, figure: dict, clothes: Wardrobe, face: np.ndarray) -> set[str]:
    """What of her hangs over the old clothes in the still: her hair on her shoulder, a wing round it. The rig has the clothes
    whole beneath it, so without it the new ones are drawn whole too, and it lies over them again as it did over the old.
    Not what lies over a headdress alone: she would be bald without it.

    Only hair and wings come off them: never her halo, her ears, a piece of her face or what she wears on her head. Of a large
    piece a fair part has to lie there, not only its tip; and a lock her hair cannot do without stays (`torn`).

    Args:
        face: Where the segmenter sees her face; the piece that has most of it stays, and the features on it.
    """
    pieces = scene.pieces((), scene.everything)
    old = [piece for piece in pieces if piece.slot in clothes.old.difference(clothes.groups.get('headwear', ()))
           and 'shadow' not in piece.slot.lower()]
    mine = figure['slots'] - clothes.old - clothes.hands
    seen = {i: piece.whole(piece.seen > .5) for i, piece in enumerate(pieces) if piece.slot in mine}
    faces, out = _face(pieces, mine, face), set()
    hers = of_face(scene, figure.get('head_slots', set()))
    for i, spot in seen.items():
        slot = pieces[i].slot
        if i == faces or slot in hers or not of_hair(slot) or HEADGEAR.fullmatch((pose._words(slot) or [''])[-1]):
            continue
        over = (spot & np.any([spot & False] + [o.body() for o in old if o.index < pieces[i].index], axis=0)).sum()
        # (a single thin strand is little, but all of it lies there)
        least = min(LEAST, max(.5 * spot.sum(), SPECK))
        if opened(spot, STRAND).sum() > THIN * spot.sum():
            least = max(least, LIFTS * spot.sum())
        if (spot & face).sum() <= .5 * spot.sum() and over > least:
            out.add(slot)
    head = figure.get('head_slots', set()) - clothes.old - clothes.hands
    bared = np.any([face & False] + [piece.body() for piece in old], axis=0)
    out -= torn(scene, head, out & head, bared, face)
    # (what would be left of a strand in the air goes with it; if that is more than what parts it from her, that stays)
    tips = loose(scene, head - out, out & head)
    if tips:
        area = {piece.slot: int(piece.body().sum()) for piece in pieces if piece.slot in head}
        beside = grow(np.any([face & False] + [piece.body() for piece in pieces if piece.slot in tips], axis=0), 3)
        bridge = {piece.slot for piece in pieces if piece.slot in out & head and (piece.body() & beside).any()}
        if sum(area[slot] for slot in tips) <= sum(area[slot] for slot in bridge):
            return out | tips
        out -= bridge
        out |= loose(scene, head - out, out & head)
    return out


def lying_in(scene: Scene, slots, mask: np.ndarray) -> set[str]:
    """Those of the slots whose piece, where the still shows it, lies for the most part in a mask."""
    out = set()
    for piece in scene.pieces((), scene.everything):
        if piece.slot in slots:
            seen = piece.whole(piece.seen > .5)
            if seen.sum() >= SPECK and (seen & mask).sum() > .5 * seen.sum():
                out.add(piece.slot)
    return out


def named(slot: str, said) -> bool:
    """Whether a piece's name has one of the things said, in words: a hat's veil is the hat's."""
    things = {words[-1].rstrip('s') for words in (thing.lower().split() for thing in said) if words}
    return any(word.rstrip('s') in things for word in pose._words(slot))


def in_hair(slot: str) -> bool:
    """Whether a piece is by its name worn in her hair or on her head, a ribbon or a pin: that may be too small for anyone to
    mention, or too strange a thing for the segmenter to find."""
    words = pose._words(slot)
    return (pose._label(slot) == 'hair' or 'head' in words) and any(IN_HAIR.fullmatch(word) for word in words)


def trimming(slot: str) -> bool:
    """Whether a piece is by its name a trimming of what is worn on a head, a leaf of a wreath or the net of a veil."""
    words = pose._words(slot)
    # (the shadow of leaves on her hair is the light of the place)
    return any(map(TRIMMINGS.fullmatch, words)) and not of_hair(slot) and not grown(slot) and not SHADOW & set(words)


def only_arms(parts: dict, hands: set[str]) -> set[str]:
    """Those of the slots found in the mask of a hand that are no hand: the mask of one that lies on an arm, or wears a long
    glove, goes on over the arm. Told by their names, where the rig names a hand of that arm; without one they may be it."""
    out = set()
    for arm in ('arm_L', 'arm_R'):
        of = hands & set(parts[arm]['slots'])
        if any('hand' in word for slot in of for word in pose._words(slot)):
            out |= {slot for slot in of if not pose._is_hand(slot) and (pose._label(slot) == 'arm' or sewn(slot))}
    return out


def of_one_thing(scene: Scene, slots: set[str], taken: set[str]) -> set[str]:
    """Those of the slots that belong to a thing of which other pieces are `taken`: the same name with another number, beside
    it. A piece of a hairpin that hardly shows in the still is in no mask, and would be left alone there."""
    stem = lambda slot: re.sub(r'[\W_\d]+$', '', slot.lower())
    bodies = {piece.slot: piece.body() for piece in scene.pieces((), scene.everything) if piece.slot in slots | taken}
    out, last = set(), None
    while last != out:
        last, whole = set(out), taken | out
        out |= {slot for slot in slots - whole if slot in bodies and any(
            stem(other) == stem(slot) and (grow(bodies[slot], 2) & bodies[other]).any() for other in whole if other in bodies)}
    return out


def hanging_with(scene: Scene, slots: set[str], taken: set[str], old: set[str]) -> set[str]:
    """Those of the slots that are of one thing with what hangs over the `old` clothes (`taken`) and hang there themselves: the tip
    of the same strand, but not the hair on her head, though it may be numbered with that."""
    pieces = scene.pieces((), scene.everything)
    same, out = {slot for slot in of_one_thing(scene, slots, taken) if of_hair(slot)}, set()
    while True:
        goes, more = old | taken | out, set()
        for n, piece in enumerate(pieces):
            if piece.slot not in same - out or not (body := piece.body()).any():
                continue
            on, open_ = 0, body.copy()
            for under in reversed(pieces[:n]):      # (what lies right beneath it)
                if 'shadow' in under.slot.lower():
                    continue
                here = open_ & under.body()
                on += int(here.sum()) * (under.slot in goes)
                open_ &= ~here
                if not open_.any():
                    break
            if on > HANGS * body.sum():
                more.add(piece.slot)
        if not more:
            return out | loose(scene, slots - out, (taken | out) & (slots | taken))
        out |= more


def going_under(scene: Scene, slots: set[str], taken: set[str], head: dict | None = None, trunk=()) -> set[str]:
    """Those of the slots that are of one thing with the strands `taken` off her and go in under them. Without those the rig shows
    where they break off, which it never does, and a drawing keeps such a stump, over the hand that comes to lie there too. Not what
    covers her `head`, nor what lies behind her: that is the mass of her hair, whatever hangs over it.

    Args:
        trunk: The slots of what she wears on her trunk.
    """
    same, over, out = of_one_thing(scene, slots, taken), np.zeros(scene.size, bool), set()
    behind = float(np.median([n for n, a in enumerate(scene.attachments) if a['slot'] in trunk])) if trunk else -1.
    crown = on_head(scene.size, head) if head else over
    for piece in reversed(scene.pieces((), scene.everything)):
        body = piece.body()
        if piece.slot in same and piece.index > behind and (body & over).sum() > STUMP * body.sum() and of_hair(piece.slot):
            seen = piece.whole(piece.seen > .5)
            if (seen & crown).sum() <= .5 * seen.sum():
                out.add(piece.slot)
        if piece.slot in taken | out:
            over |= body
    return out


def room(scene: Scene, clothes: Wardrobe, keep: np.ndarray, crown: np.ndarray) -> tuple[Place, np.ndarray]:
    """What a small drawing of the new clothes shows, and how far it is let go: wholly where the old ones are and round them,
    and where a hat may come to lie.

    Args:
        keep: What of the head stays in sight whatever is worn on it (`features`).
        crown: Where on it a hat may lie (`crown`).
    """
    rows, cols = np.nonzero(clothes.worn | clothes.stays & grow(clothes.worn, 4))
    side = round(MARGIN * max(np.ptp(rows), np.ptp(cols)))
    free = grow(clothes.worn & ~clothes.head, side) & ~grow(clothes.stays, HOLDS)
    free |= crown & ~grow(keep, 6) & ~grow(shown(scene, clothes.hands), HOLDS) | clothes.worn
    rows, cols = np.nonzero(free | keep)
    left, top, right, bottom = scene.painted()
    place = (max(left, int(cols.min()) - EDGE), max(top, int(rows.min()) - EDGE),
             min(right, int(cols.max()) + EDGE), min(bottom, int(rows.max()) + EDGE))
    free = grow(closed(free, 2), 2)     # (the soft edge of the old clothes too)
    return place, np.maximum(soft(free, 3), free)


def _anew(clothes: Wardrobe, drawing: np.ndarray, masks: dict[str, np.ndarray], by: float) -> np.ndarray:
    """Where a drawing is another picture than the scene without the old clothes, looked at a little blurred (`by` px).

    What it made of her body is one, whatever its colour, for there it was shown a flat grey. And so is what it draws round: a
    white blouse before a white window is that window's colour, and still no part of the window. But the room that shows between
    her arm and her side is the room, when it has what the rig's own has there."""
    off = np.abs(soft(drawing, by) - soft(clothes.bare, by)).max(-1) > PAINTED
    hers = np.any([off & False] + [mask for word, mask in masks.items() if word not in ('hair', 'face')], axis=0)
    if clothes.body is not None:
        off |= clothes.body & hers
    labels, stats = blobs(~closed(off, 4), 4)
    border = np.ones(off.shape, bool)
    border[1:-1, 1:-1] = False
    # (clothes that the picture's edge cuts reach that edge themselves)
    ends = np.bincount(labels[border], minlength=len(stats))
    outside = set(np.flatnonzero(np.bincount(labels[border & ~hers], minlength=len(stats)) > .5 * ends).tolist())
    greys = [soft(picture.astype(np.float32).mean(-1), 1) for picture in (drawing, clothes.bare)]
    for i in set(np.unique(labels[hers & (labels > 0)]).tolist()) - outside:
        there, here = (grey[labels == i] for grey in greys)
        if min(there.std(), here.std()) > PLAIN and np.corrcoef(there, here)[0, 1] > ALIKE:
            outside.add(i)
    return off | ~among(labels, outside) & hers


def _whole_hat(clothes: Wardrobe, drawing: np.ndarray, hat: np.ndarray) -> np.ndarray:
    """All of a new hat, where the segmenter took the rest of it for her hair: what goes on from it nearby in its colours and
    not in those the rig has there. (The shade it throws on her hair is nearer to the hair.)"""
    core = wear(hat, 3) if wear(hat, 3).any() else hat
    looks = soft(drawing, 1)
    apart = np.abs(looks - soft(clothes.bare, 1)).max(-1)
    like = np.abs(looks - nearest_paint(looks, core)).max(-1)
    more = opened((apart > PAINTED) & (like < LIKE * apart) & grow(hat, int(PRESSED * hat.sum() ** .5)), 1)
    labels, _ = blobs(more | hat)
    return hat | among(labels, set(np.unique(labels[hat]).tolist()) - {0})


def _across(spots: np.ndarray, cloth: np.ndarray, share: float = .8) -> np.ndarray:
    """Those of some spots that lie over cloth, with that on all their sides; one in a corner of its outline lies beside it."""
    labels, stats = blobs(spots)
    out = np.zeros(spots.shape, bool)
    for i in range(1, len(stats)):
        spot = labels == i
        ring = grow(spot, LINE) & ~spot
        if (ring & cloth).sum() > share * ring.sum():
            out |= spot
    return out


def cleared(clothes: Wardrobe, drawing: np.ndarray, masks: dict[str, np.ndarray],
            hats=HATS) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """A drawing and the segmenter's masks in it, with a new hat whole and with nothing of the drawing's own hair over the new
    clothes: the rig has hers, and lays it over them itself, so a strand more would be a slit in them."""
    masks, none = dict(masks), np.zeros(clothes.worn.shape, bool)
    hat = np.any([none] + [masks.get(word, none) for word in hats], axis=0)
    hair, face = masks.get('hair', none), masks.get('face', none)
    if hat.any():
        word = max((word for word in hats if word in masks), key=lambda word: masks[word].sum())
        masks[word] = masks[word] | _whole_hat(clothes, drawing, hat) & ~face
        masks['hair'] = hair = hair & ~masks[word]
    # (a strip of her hair that is in no mask of it, up to the line where the clothes begin, would be a ragged edge on them)
    core = wear(hair, 2)
    if core.any():
        said = np.any([none] + [mask for word, mask in masks.items() if word not in PEOPLE], axis=0)
        like = np.abs(soft(drawing, 1) - nearest_paint(drawing, core)).max(-1) < PAINTED
        strip = grow(hair, HEM) & masks['girl'] & like & ~ink(drawing) & ~(hair | face | said | clothes.stays)
        labels, _ = blobs(strip)
        masks['hair'] = hair = hair | among(labels, set(np.unique(labels[grow(hair, 1)]).tolist()) - {0})
    cloth = masks.get('girl', none) & ~hair & ~face & ~clothes.stays
    limbs = [np.any([none] + [masks.get(word, none) for word in words], axis=0) & cloth for words in LIMB_WORDS.values()]
    # (what shows between an arm and her body lies behind both)
    on = np.any([closed(thing, BETWEEN) for thing in (*limbs, cloth & ~np.any(limbs, axis=0))], axis=0)
    strand = _across(opened(hair & ~face & ~grow(clothes.hair.reaches | clothes.stays, 2) & on, 1), cloth)
    # (hair on a poster behind her is there in the still too)
    labels, stats = blobs(strand)
    drawn = np.bincount(labels[np.abs(soft(drawing, 1) - soft(clothes.bare, 1)).max(-1) > PAINTED], minlength=len(stats))
    strand &= among(labels, [i for i in range(1, len(stats)) if drawn[i] > .5 * stats[i, 4]])
    if strand.any() and (known := cloth & ~grow(strand, 4)).any():
        around_ = grow(strand, 4) & (cloth | strand)         # (with its outline)
        drawing = np.where(around_[..., None], soft(nearest_paint(drawing, known), 1), drawing)
        masks |= {'hair': hair & ~strand, 'girl': masks['girl'] | strand}
        for word in set(masks) - set(PEOPLE) - set(hats):
            masks[word] = masks[word] | strand & closed(masks[word] & cloth, BETWEEN)
    return drawing, masks


def fitted(scene: Scene, clothes: Wardrobe, drawing: np.ndarray, place: Place, masks: dict[str, np.ndarray],
           keep: np.ndarray, hats=HATS, hands: np.ndarray | None = None) -> tuple[Large, np.ndarray]:
    """What the large drawing is made from: the room and what stays of her, painted by the rig, with the clothes of the small
    drawing on them. And where those are.

    Args:
        drawing: The small drawing, the size of the still.
        masks: The segmenter's masks in it: ``girl``, ``hair``, ``face`` and what may be worn.
        keep: What of her face no drawing may touch (`features`).
        hands: Where those are that are drawn again with their arms: they keep their pose.
    """
    none = np.zeros(scene.size, bool)
    anew = _anew(clothes, drawing, masks, 2)
    hat = np.any([masks.get(word, none) for word in hats], axis=0) & anew
    hers = np.any([mask for word, mask in masks.items() if word not in ('hair', 'face')], axis=0)
    # (her hair, her face and her hands are the rig's, where it has them: only a hat lies on them)
    said = np.any([none] + [mask for word, mask in masks.items() if word not in PEOPLE], axis=0)
    new = hers & anew & ~(masks.get('hair', none) & ~said) & ~(masks.get('face', none) & clothes.has) & ~clothes.stays
    new |= closed(hat, 4)
    new = opened(closed(new, 3), 3)
    labels, stats = blobs(new)
    new = among(labels, [i for i in range(1, len(stats)) if stats[i, 4] > SMALL])
    stays = clothes.stays & ~clothes.worn & ~grow(closed(hat, 4), BRIM)     # (the hair at a brim is let go for its line)
    away = far(new)
    paste = (step(1 - (away - 4) / 16) * (1 - soft(stays, 1)))[..., None]
    girl, hat = masks.get('girl', none) | clothes.as_it_was(drawing), hat & new
    own, has = clothes.without(new | girl, hat), clothes.has & ~clothes.hair.ends(new | girl, clothes.stays, hat)
    # (nor is what the old clothes hid of her: a rig may have a flat grey under a hat, and that would be drawn on from)
    hid = over_the_room(drawing, own, clothes.worn, has | shown(scene, clothes.hands) | new, masks.get('hair', none))
    taken = bared(drawing, own, has, hid, girl | masks.get('hair', none), new)
    own += (in_tone(drawing, own, taken) - own) * taken[..., None]
    away = np.minimum(away, far(taken > .5))
    picture = own * (1 - paste) + drawing * paste
    weights = np.maximum(START * step(1 - (away - 14) / 24), FINISH * step(1 - (far(clothes.worn) - 8) / 30))
    if hands is not None:
        weights = np.minimum(weights, 1 - (1 - HAND) * soft(hands, 1.5))
    weights *= 1 - soft(grow(stays, 1), 1.5)
    size = drawn_at(place, PIXELS)
    small, kept = (cv2.resize(cut(a, place).astype(np.float32), size, interpolation=cv2.INTER_AREA) for a in (weights, keep))
    return Large(place, size, as_image(cut(picture, place)).resize(size, 1), by_cells(np.clip(small, 0, 1), kept > .1)), new


@dataclass
class Layer:
    """What the rig moves on its own of the new outfit."""

    name: str                   # the rig's group, or 'headwear'
    slots: list[str]            # the old clothes it takes the place of; none for a hat where there was none
    level: float                # their place in the draw order
    mask: np.ndarray            # where it is in the drawing
    cloth: Cloth | None = None  # how it hangs on the bones; by default as the old clothes there did


class Dressed(Scene):
    """The scene without the old clothes `without`, with pieces of the new outfit in their places and without what the
    drawing took of the others (`lost`, a mask per slot)."""

    def __init__(self, scene: Scene, without, new: list[Piece], lost: dict[str, np.ndarray], gave_up: np.ndarray | None = None):
        self.__dict__.update(scene.__dict__)
        self.official, self.without, self.new, self.lost, self.gave_up = scene, set(without), new, lost, gave_up
        self.made = {p.slot for p in new}

    def pieces(self, away, place) -> list[Piece]:
        whole = place == self.everything
        rows, cols = slice(place[1], place[3]), slice(place[0], place[2])
        out = super().pieces(set(away) | self.without, place)
        for piece in out:
            if piece.slot in self.lost:
                piece.sample = piece.sample * (1 - self.lost[piece.slot][rows, cols][piece.at])[..., None]
        for piece in self.new:
            sample = piece.sample if whole and piece.at == (rows, cols) else piece.whole(piece.sample)[rows, cols]
            out.append(Piece(piece.index, piece.slot, (slice(0, sample.shape[0]), slice(0, sample.shape[1])), sample,
                             sample[..., 3].copy(), sample.shape[:2]))
        out.sort(key=lambda p: p.index)
        return seen_again(out)

    def picture(self, away=(), place=None) -> np.ndarray:
        return flat(self.pieces(away, place or self.everything))


def ends_lifted(scene: Scene, head: np.ndarray, hers: np.ndarray, wide: float) -> dict[int, np.ndarray]:
    """What goes of the pieces that were lifted off her for the drawing. The old headwear hid how they end, a strand blunt under
    a veil: where one would stick out of her there it goes, along a curve from her hair to where the strand was in sight.

    Args:
        head: Where the still shows the old headwear.
        hers: Where the drawing has her and the new clothes.
        wide: How flat that curve is, px.
    """
    whole, out = copy(scene), {}
    whole.lifted = set()
    for piece in whole.pieces((), scene.everything):
        body = piece.body() if piece.slot in scene.lifted else None
        if body is None or (body & head).sum() < SPECK:
            continue
        gone = opened(body & head & ~closed(hers | body & ~head, round(wide)), 1)
        if gone.sum() >= SPECK:
            out[piece.index] = grow(gone, 2) & head & ~hers
    return out


def seen_again(pieces: list[Piece]) -> list[Piece]:
    """The pieces with what of each is in sight told anew."""
    clear = np.ones(pieces[0].shape, np.float32)
    for piece in reversed(pieces):
        piece.seen = piece.alpha * clear[piece.at]
        clear[piece.at] *= 1 - piece.alpha
    return pieces


def _painted(name: str, level: float, mask: np.ndarray, picture: np.ndarray) -> Piece:
    """A piece that is the picture where the mask is."""
    sample = np.dstack([picture / 255., np.ones(mask.shape)]).astype(np.float32) * mask[..., None]
    return Piece(level, name, (slice(0, mask.shape[0]), slice(0, mask.shape[1])), sample, sample[..., 3].copy(), mask.shape)


def _laid(part: Part, shape: tuple[int, int]) -> Piece:
    """A finished part as a piece of the still."""
    left, top = (int(v) for v in part.points.min(0))
    sheet = np.asarray(part.picture).astype(np.float32) / 255
    height, width = min(sheet.shape[0], shape[0] - top), min(sheet.shape[1], shape[1] - left)
    sheet = sheet[:height, :width].copy()
    sheet[..., :3] *= sheet[..., 3:]
    return Piece(part.level, part.name, (slice(top, top + height), slice(left, left + width)), sheet, sheet[..., 3].copy(), shape)


def chains(moments: Moments, parts: dict, hands=()) -> dict[str, list[int]]:
    """The bones of each limb from the shoulder or the hip to where its hand or its foot begins; those beside them only swing
    a sleeve. Without a piece named as a hand, or known for one (`hands`), they go on to the farthest bone of the limb."""
    bones = moments.rig['bones']
    number = {b['name']: i for i, b in enumerate(bones)}
    at = np.array([row[4:6] for row in moments.still['bones']], float)
    above = [number.get(b.get('parent'), b.get('parent')) for b in bones]
    out = {}
    for name in LIMBS:
        own = parts[name]['bones']
        if not own:
            continue

        def up(bone):
            path = []
            while bone in own:
                path.append(bone)
                bone = above[bone]
            return path[::-1]

        # the wrist is the last bone that most of the hand hangs on, on itself or on those below it
        hangs = np.zeros(len(bones))
        ends = [s for s in parts[name]['slots'] if (s in hands or pose._is_hand(s)) and s in moments.still['slots']]
        for rows in moments.bound(ends).values():
            for row in rows:
                np.add.at(hangs, np.int32(row[::2]), row[1::2])
        for bone in range(len(bones) - 1, -1, -1):      # (a rig lists a bone after the one it hangs on)
            if above[bone] is not None:
                hangs[above[bone]] += hangs[bone]
        paths = [up(bone) for bone in own]
        ends = [path for path in paths if hangs[path[-1]] > .5 * hangs.max()]
        length = lambda path: float(np.linalg.norm(np.diff(at[path], axis=0), axis=1).sum()) if len(path) > 1 else 0.
        out[name] = max(ends, key=len) if ends else max(paths, key=length)
    return out


def bodily(moments: Moments, figure: dict, parts: dict, hands=()) -> set[int]:
    """The bones her body itself moves on: those between the root of the figure and her head, her hands and her feet. The
    others only swing cloth or hair."""
    bones = moments.rig['bones']
    number = {b['name']: i for i, b in enumerate(bones)}
    out: set[int] = set()
    for bone in [figure['head']] + [chain[-1] for chain in chains(moments, parts, hands).values()]:
        bone = number.get(bone, bone)
        while bone is not None and bone not in out:
            out.add(bone)
            parent = bones[bone].get('parent')
            bone = number.get(parent, parent) if parent is not None else None
    return out


def along(scene: Scene, moments: Moments, chain: list[int]) -> np.ndarray:
    """The line in the still along which a limb's bones run."""
    at = moments.pixels(np.array([moments.still['bones'][b][4:6] for b in chain], float), scene.everything)
    line = np.zeros(scene.size, np.uint8)
    cv2.polylines(line, [np.rint(at).astype(np.int32)], False, 1)
    return line > 0


class Cloth:
    """How new clothes hang on the bones: at every place as the old piece there did, and of two that lie there as the one that
    is more of her body: a sleeve and not its ruffle, the skirt and not a bow's tail that hangs over it."""

    def __init__(self, scene: Scene, moments: Moments, slots, body: set[int], on: int | None = None):
        """`on` is the bone all of it hangs on where no old piece tells: a new hat on her head."""
        self.moments, self.scene, self.on = moments, scene, on
        self.others: dict[str, Cloth] = {}      # how other new pieces hang, by their names
        self.tied: list[tuple] = []             # the pieces it moves with, and where
        # each old piece, how its corners hang on the bones, and how much of that is on those of the `body`
        hung = [(piece, moments.hung(piece.slot)) for piece in scene.pieces((), scene.everything) if piece.slot in slots]
        self.old = [(piece, rows, rows[:, sorted(body)].sum(1)) for piece, rows in hung]

    def tie(self, piece: Piece, spot: np.ndarray):
        """Have it move as a piece that stayed does at `spot`, and a little beyond."""
        self.tied.append((piece, self.moments.hung(piece.slot), spot))

    def __call__(self, whole: np.ndarray):
        """A function that gives the weights at points of the still that lie in a part that fills `whole`, or near it."""
        height, width = whole.shape
        top, bottom, left, right = (edge for run in around(whole, 4 * EVEN) for edge in (run.start // CELL, -(-run.stop // CELL)))
        rows, cols = np.mgrid[top:min(bottom, -(-height // CELL)), left:min(right, -(-width // CELL))]
        middle = np.stack([cols.ravel() * CELL + CELL / 2, rows.ravel() * CELL + CELL / 2], 1)
        at = np.clip(middle.astype(int), 0, (width - 1, height - 1))
        best, share = np.full(len(middle), -1e9, np.float32), np.zeros((len(middle), len(self.moments.names)), np.float32)
        if self.on is not None:
            share[:, self.on] = 1
        world = self.moments.world(middle, self.scene.everything)
        for piece, weights, body in self.old:
            covers = piece.body()
            away = far(covers)[at[:, 1], at[:, 0]]
            shows = piece.whole(piece.seen)[at[:, 1], at[:, 0]]
            corners, parts = self.moments.corners(piece.slot, world)
            hangs = (body[corners] * parts).sum(1)
            worth = hangs + NEAR * (shows > .5) - np.where(away > 0, 10 + away, 0)
            better = worth > best
            share[better] = (weights[corners[better]] * parts[better][..., None]).sum(1)
            best[better] = worth[better]
        for piece, weights, spot in self.tied:
            near = far(spot)[at[:, 1], at[:, 0]] <= EVEN
            corners, parts = self.moments.corners(piece.slot, world[near])
            share[near] = (weights[corners] * parts[..., None]).sum(1)
        field = share.reshape(rows.shape + (-1,))
        field = np.dstack([cv2.GaussianBlur(field[..., i], (0, 0), EVEN / CELL / 2) if field[..., i].any() else field[..., i]
                           for i in range(field.shape[2])])

        def weigh(points: np.ndarray) -> np.ndarray:
            x, y = (np.float32(points[:, i] / CELL - .5 - start)[None] for i, start in enumerate((left, top)))
            out = np.stack([cv2.remap(field[..., i], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
                            if field[..., i].any() else np.zeros(len(points)) for i in range(field.shape[2])], 1)
            np.put_along_axis(out, np.argsort(-out, axis=1)[:, MOST_BONES:], 0, axis=1)
            return out / np.maximum(out.sum(1, keepdims=True), 1e-9)

        return weigh

    def comes_out(self, pieces: list[Piece], covers: list[int], part: np.ndarray, unseen: np.ndarray) -> np.ndarray:
        """Where a part that goes on `unseen` under the pieces `covers` would at some moment look out on their other side."""
        out, whole = np.zeros(part.shape, bool), part | unseen
        if not unseen.any():
            return out
        at = around(whole, STRIDE)
        top, left = int(at[0].start), int(at[1].start)
        rows, cols = np.mgrid[top:at[0].stop + STRIDE:STRIDE, left:at[1].stop + STRIDE:STRIDE]
        points = np.stack([cols.ravel(), rows.ravel()], 1).astype(float)
        everything, still = self.scene.everything, self.moments.still
        world = self.moments.world(points, everything)
        rigs = [pieces[i].slot for i in covers if pieces[i].slot not in self.others and pieces[i].slot in still['slots']]
        rigs = Cloth(self.scene, self.moments, rigs, set())
        mine, theirs = self(whole)(points), []
        for i in covers:
            piece = pieces[i]
            cloth = self.others.get(piece.slot) or rigs.of(piece.slot)
            if (cloth.old or cloth.on is not None) and (piece.body()[at] & grow(whole[at], 2 * STRIDE)).any():
                theirs.append((piece.slot, cloth(whole)(points), piece.whole(piece.alpha).astype(np.float32)))
        y, x = np.indices(whole[at].shape, np.float32)
        end, needed = whole[at] & ~wear(whole, 1)[at], np.zeros(part.shape, bool)
        for name, frame in self.moments.frames.items():
            goes = self.moments.pixels(posed(mine, world, still, frame), everything)
            covered = np.zeros(x.shape, np.float32)
            for slot, weights, alpha in theirs:
                if slot not in self.others and frame['slots'].get(slot) is None:
                    continue
                off = goes - self.moments.pixels(posed(weights, world, still, frame), everything)
                dx, dy = (cv2.remap(off[:, n].reshape(rows.shape).astype(np.float32), x / STRIDE, y / STRIDE, cv2.INTER_LINEAR)
                          for n in (0, 1))
                covered = np.maximum(covered, cv2.remap(alpha, x + left + dx, y + top + dy, cv2.INTER_LINEAR))
            labels, stats = blobs(whole[at] & (covered < .5))
            seen = np.bincount(labels[part[at]], minlength=len(stats))
            looks = set(np.unique(labels[end])) - {0}
            alone = [i for i in looks if seen[i] < .5 * stats[i, 4]]
            out[at] |= among(labels, alone)
            needed[at] |= among(labels, list(set(range(1, len(stats))) - set(alone)))
        return out & unseen & ~needed

    def of(self, slot: str) -> Cloth:
        """How that one of the old pieces hangs."""
        one = copy(self)
        one.old = [old for old in self.old if old[0].slot == slot]
        return one


def to_the_lines(mask: np.ndarray, drawn: np.ndarray, allowed: np.ndarray, changed: np.ndarray | None = None) -> np.ndarray:
    """A segmenter's mask brought to the drawing's own lines, with the outline. It speaks the less against a place beyond it
    where the drawing has `changed` what the rig shows: a mask often ends a little inside a hem."""
    one = wear(mask, INNER)
    near = grow(mask, BAND) & allowed
    if not one.any():
        return mask & allowed
    at = around(near, 4)
    pull = np.where(mask, PULL, -PULL).astype(np.float32)
    if changed is not None:
        pull[changed & ~mask] *= DOUBT
    out = np.zeros(mask.shape, bool)
    out[at] = spread(drawn[at], (near & ~one)[at], one[at], pull[at]) > .5
    out |= grow(out, 3) & ink(drawn) & near
    labels, stats = blobs(opened(out, 1))
    out = closed(among(labels, [i for i in range(1, len(stats)) if stats[i, 4] >= LEAST]), 2)
    return (edge(out, drawn, allowed).within > 0) & allowed


def up_to_her_hand(limb: np.ndarray, hands: np.ndarray, drawn: np.ndarray, bare: np.ndarray | None = None) -> np.ndarray:
    """A drawn limb without what of it lies over a hand that stays: a glove has an end of its own, and a bare arm goes in there.
    Only a line that the drawing has further up on the hand is a cuff's, which lies over it; and a line that the hand has
    itself, as the still without the old clothes (`bare`) shows, is none of those."""
    if bare is not None:
        off = np.abs(soft(drawn, 1) - soft(bare, 1)).max(-1) > PAINTED
    lines, inside = grow(ink(drawn), 1), wear(hands, LINE)
    labels, stats = blobs(limb & hands)
    for i in range(1, len(stats)):
        spot = labels == i
        ends = spot & grow(hands & ~limb, 1) & inside
        if (ends & lines).sum() <= .5 * ends.sum() or bare is not None and off[spot].mean() < .5:
            limb = limb & ~spot
    return limb


def told_apart(scene: Scene, moments: Moments, clothes: Wardrobe, parts: dict, drawn: np.ndarray, whole: np.ndarray,
               names: list[str]) -> dict[str, np.ndarray]:
    """Drawn arms, or legs, that touch or cross told apart: each runs along the rig's own bones, up to the drawing's lines.

    Args:
        whole: Where the drawing has any of them.
        names: Them, the one in front first.
    """
    lines, seeds, front = chains(moments, parts, clothes.hands), {}, np.zeros(scene.size, bool)
    hands = {name: shown(scene, clothes.hands & set(parts[name]['slots'])) for name in names}
    for name in names:
        # each ends at its own hand, which stayed; the old clothes' bones need not run in the middle of a bare arm
        others = np.any([front] + [hand for other, hand in hands.items() if other != name], axis=0)
        seeds[name] = grow(hands[name], JOINS) & ~grow(others, JOINS) & whole
        if seeds[name].any():
            continue
        # (a limb's line runs on behind the one in front of it: only where it is in sight does it tell)
        seen = shown(scene, set(clothes.groups[name]) | set(parts[name]['slots']))
        line = along(scene, moments, lines[name]) & grow(seen, 2) if name in lines else front & False
        seeds[name] = grow(line, SEED) & whole & ~grow(front, APART)
        front |= line
    if not any(seed.any() for seed in seeds.values()):
        return {names[0]: whole}
    at = around(whole, 4)
    whose = np.full(scene.size, -1, np.int32)
    whose[at] = parted(drawn[at], whole[at], [seeds[name][at] for name in names])
    labels, _ = blobs(whole & (whose < 0))
    bodies = {name: np.any([p.body() for p in scene.pieces((), scene.everything) if p.slot in clothes.groups[name]], axis=0)
              for name in names} if labels.any() else {}
    out = {name: whose == n for n, name in enumerate(names)}
    for i in range(1, int(labels.max()) + 1):       # a piece that no bone runs through goes with the limb whose old clothes lay there
        spot = labels == i
        name = max(names, key=lambda name: (spot & bodies[name]).sum())
        if (spot & bodies[name]).sum() > .5 * spot.sum():       # (or with none of them)
            out[name] |= spot
    return out


def claimed(scene: Scene, clothes: Wardrobe, masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Where a drawing has arms and where legs, by the segmenter's words for them. A white stocking that goes on from under a hand
    is an arm to it as well as a leg: what has the words of both is the limb whose old clothes lay there."""
    out = {kind: np.any([masks.get(word, np.zeros(scene.size, bool)) for word in words], axis=0) for kind, words in LIMB_WORDS.items()}
    labels, stats = blobs(np.all(list(out.values()), axis=0))
    if len(stats) < 2:
        return out
    pieces = scene.pieces((), scene.everything)
    lay = {kind: np.any([labels < 0] + [piece.body() for piece in pieces if any(
        piece.slot in slots for name, slots in clothes.groups.items() if name.startswith(kind))], axis=0) for kind in out}
    for i in range(1, len(stats)):
        spot = labels == i
        share = {kind: int((lay[kind] & spot).sum()) for kind in out}
        for kind in out:
            if stats[i, 4] >= SPECK and share[kind] < max(share.values()):
                other = next(k for k in out if k != kind)
                out[other] = out[other] | grow(spot, 3) & out[kind]     # (with the rim that only the one word has)
                out[kind] = out[kind] & ~grow(spot, 3)
    return out


def taken_apart(scene: Scene, moments: Moments, clothes: Wardrobe, parts: dict, drawn: np.ndarray,
                masks: dict[str, np.ndarray], hats=HATS) -> list[Layer]:
    """The new clothes of the drawing, and what of her they leave bare, by what the rig moves on its own: what is on her head,
    each arm and each leg along its bones, and the trunk with all the rest.

    Args:
        drawn: The large drawing at its place in the still.
        masks: The segmenter's masks in it, the size of the still.
    """
    none = np.zeros(scene.size, bool)
    mask = lambda words: np.any([masks.get(word, none) for word in words], axis=0)
    # (a light on her arm may be as white as the window behind it: such a hole is hers too)
    off = _filled(closed(_anew(clothes, drawn, masks, 1), 4), HOLE)
    places = {name: [n for n, a in enumerate(scene.attachments) if a['slot'] in slots] for name, slots in clothes.groups.items()}
    level = {name: float(np.median(at)) for name, at in places.items() if at}       # (a rig may name legs that no picture has)
    groups, hat = dict(clothes.groups), mask(hats) & off
    if hat.any():
        old = groups.get('headwear', ())
        was = np.any([none] + [p.body() for p in scene.pieces((), scene.everything) if p.slot in old], axis=0)
        if (hat & was).sum() < REPLACES * hat.sum():        # it is not in the place of what she wore: over all of her hair
            groups['headwear'] = []
            level['headwear'] = max([n for n, a in enumerate(scene.attachments) if a['slot'] in parts['head']['slots']
                                     and 'halo' not in pose._words(a['slot'])], default=len(scene.attachments) - 1) + .5
    spots = {'headwear': hat} if 'headwear' in level else {}
    for kind, claim in claimed(scene, clothes, masks).items():
        names = sorted((n for n in LIMBS if n.startswith(kind) and n in level), key=lambda name: -level[name])
        whole = claim & grow(off, 1) & ~np.any([none, *spots.values()], axis=0) & ~(clothes.stays & ~clothes.worn)
        if names and whole.any():
            spots |= {name: closed(spot, 2) for name, spot in told_apart(scene, moments, clothes, parts, drawn, whole, names).items()}
    for name, more in _in_the_shade(clothes, drawn, masks, off, spots).items():
        spots[name] = closed(spots[name] | more, 2)
    # (her hair is none of them, nor her face, whatever a new hat's shade makes of it)
    head = (masks.get('hair', none) | masks.get('face', none) & clothes.has) & ~mask([w for w in masks if w not in PEOPLE])
    girl = mask([w for w in masks if w not in ('hair', 'face')])
    hers = girl & off & ~head
    # (what shows through a gap of her hair is the room, though the drawing has it a little otherwise)
    room = np.abs(soft(drawn, 1) - soft(clothes.bare, 1)).max(-1)
    cloth_ = wear(hers & ~grow(masks.get('hair', none), 2 * LINE), 2)
    if cloth_.any():
        like = room < np.abs(soft(drawn, 1) - nearest_paint(drawn, cloth_)).max(-1)
        seen = hers & like & ~clothes.has & ~mask([w for w in masks if w not in PEOPLE])
        hers &= ~grow(_across(opened(seen, 1), grow(masks.get('hair', none), 1), .6), 2)
    # (and what shows between her arm and her side may be her hair: the rig has some there, and none of the cloth is like it)
    pieces, tress = scene.pieces(clothes.old, scene.everything), none
    strands = np.isin(owners(pieces), [i for i, piece in enumerate(pieces) if grown(piece.slot)])
    if (hers & strands).any() and masks.get('hair', none).any():
        ours = _in_paint_of(drawn, hers & ~grow(strands, LINE), hers & strands)
        tress = grow(opened(_in_paint_of(drawn, masks['hair'], hers & strands) & ~ours, 1), 1)
        hers &= ~tress
    # (white clothes before a white wall: what the drawing did not change next to what it did is the clothes' too; and of what
    # her hands gave up only what lies in the trunk is that one's)
    rest = opened(hers & ~grow(np.any([none, *spots.values()], axis=0), 1) & ~clothes.wrists, 2)
    spots['trunk'] = _filled(closed(rest, 2), HOLE)
    # from the front to the back: the line between two of them is the outline of the one in front
    sheets, taken = {}, none.copy()
    hands, itself = (shown(scene, clothes.hands, line) & clothes.stays for line in (4, 0))
    for name in sorted(spots, key=lambda name: -level.get(name, -1)):
        sheets[name] = to_the_lines(spots[name], drawn, grow(off, BAND if name == 'trunk' else 2) & ~taken, off)
        over = sheets[name] & itself            # (as thin a strip on the edge of a hand is that one's outline, drawn a little aside)
        sheets[name] &= ~over | grow(opened(over, ASIDE // 2), ASIDE // 2 + 1)
        if name in LIMBS:
            sheets[name] = up_to_her_hand(sheets[name], itself, drawn, clothes.bare)
        taken |= sheets[name]
    # what is hers and in no layer goes with the one it lies against, and so does what the mask of her misses of its cloth: a
    # strip of a skirt between a belt and the edge of a table
    beyond = grow(hers, BAND) & off & ~hers & ~masks.get('hair', none) & ~masks.get('face', none)
    end = grow(~grow(hers, BAND - 1), 1)
    for loose, sure in ((hers, True), (beyond, False)):
        labels, stats = blobs(opened(loose & ~taken & ~hands, 1))
        for i in range(1, len(stats)):
            if stats[i, 4] < SPECK:
                continue
            spot = labels == i
            ring = grow(spot, 4) & ~spot
            name = max(sheets, key=lambda name: (ring & sheets[name]).sum())
            if (ring & sheets[name]).sum() <= .3 * ring.sum() or _is_hair(drawn, masks, spot, sheets[name]):
                continue
            if not sure:
                spot = opened(spot & _in_paint_of(drawn, sheets[name], spot), 1)
                if (spot & end).any():      # (it goes on: a wall in the colour of her clothes)
                    continue
            sheets[name] |= grow(spot, 1) & ~np.any([hands] + [m for other, m in sheets.items() if other != name], axis=0)
        taken = np.any([none, *sheets.values()], axis=0)
    # and no gap stays between two of them, or beside a hand where the old sleeve went, where the drawing shows no room
    whole = np.any([none, *sheets.values()], axis=0)
    glass = np.any([none] + [p.whole(p.seen > .02) for p in pieces if p.slot in clothes.hands], axis=0)
    # (nor her hair, which is the rig's own and shows through there)
    strand = grow(masks.get('hair', none) & ~mask([w for w in masks if w not in PEOPLE]), 1) & ~girl | tress
    labels, stats = blobs((_filled(whole, HOLE) | (closed(whole, LINE) | clothes.wrists & girl) & off) & ~whole & ~hands & ~strand)
    for i in range(1, len(stats)):
        spot = labels == i
        if stats[i, 4] < SPECK or (spot & off).sum() > .5 * stats[i, 4]:
            ring = grow(spot, 2) & ~spot
            name = max(sheets, key=lambda name: (ring & sheets[name]).sum())
            # (what lies behind shows through it, or what she holds before it, though that be glass)
            through = _shows_through(drawn, spot, sheets.values()) & ~glass
            if (ring & sheets[name]).any() and not _is_hair(drawn, masks, spot, sheets[name]) and through.sum() < max(8, .3 * spot.sum()):
                sheets[name] |= spot
    for name in sheets:
        others = np.any([none] + [m for other, m in sheets.items() if other != name], axis=0)
        sheets[name] = closed(sheets[name], 2) & ~others & ~(hands & ~sheets[name])
    front = sorted(sheets, key=lambda name: -level.get(name, -1))
    for n, name in enumerate(front):
        line = line_between(sheets[name], np.any([none] + [sheets[other] for other in front[n + 1:]], axis=0), drawn)
        sheets = {other: spot | line if other == name else spot & ~line for other, spot in sheets.items()}
    return [Layer(name, groups[name], level[name], spot) for name, spot in sheets.items()
            if name in level and spot.any()]


def _in_the_shade(clothes: Wardrobe, drawn: np.ndarray, masks: dict[str, np.ndarray], off: np.ndarray,
                  spots: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """What the segmenter leaves out of a bare arm or leg: its side in deep shade, which it takes for the clothes beside it. The
    paint of her skin that no mask names is the limb's that it lies against, up to the line between the two, but not where it
    reaches her face or her hair: that is her neck."""
    limbs, out = [name for name in spots if name in LIMBS], {}
    if clothes.skin is None or not limbs:
        return out
    none = np.zeros(drawn.shape[:2], bool)
    mask = lambda words: np.any([none] + [masks[word] for word in words if word in masks], axis=0)
    head = grow(mask(('hair', 'face')), 2)
    named = mask([word for word in masks if word not in PEOPLE and not any(word in words for words in LIMB_WORDS.values())])
    loose = mask([word for word in masks if word not in ('hair', 'face')]) & off & ~head & ~named & ~np.any([*spots.values()], axis=0)
    skin = _bare_skin(soft(drawn, 1), clothes.skin) & ~ink(drawn)
    limbs = [name for name in limbs if skin[spots[name]].mean() > BARE]
    labels, stats = blobs(opened(loose & skin, 1))
    for i in range(1, len(stats) if limbs else 0):
        spot = labels == i
        ring = grow(spot, 2) & ~spot
        name = max(limbs, key=lambda name: (ring & spots[name]).sum())
        if stats[i, 4] >= SPECK and (ring & spots[name]).sum() >= 2 * LINE and not (ring & head).any():
            out[name] = out.get(name, none) | grow(spot, 1) & loose
    return out


def line_between(upper: np.ndarray, lower: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    """What a lower layer has of the line that the one in front of it is drawn with. A line that is now the one's and now the
    other's breaks off where it changes hands."""
    near, out = lower & grow(upper, 2 * LINE), np.zeros(upper.shape, bool)
    if not near.any():
        return out
    at = around(near, 4 * LINE)
    near, body, darkest = near[at], upper[at], drawn[at].min(-1).astype(np.float32)
    line = cv2.morphologyEx(darkest, cv2.MORPH_CLOSE, disc(LINE)) - darkest
    most = cv2.dilate(line, np.uint8(disc(LINE)))
    # (with its soft sides: the mask of the upper one often ends just beside its core)
    strong, goes = near & (line > PAINTED) & grow((line > PAINTED) & (line > .5 * most), 1), body
    # (what neither has beside the upper one is on the way to it; but a gap between the two shows what lies behind it)
    way = strong | grow(body, 2) & ~body & ~lower[at]
    way &= ~_shows_through(drawn[at], way, [body, lower[at] & ~strong])
    # (and a line ends where it has become lighter: beyond that begins a fold of the lower one, or its own)
    light = drawn[at] @ np.float32([.3, .59, .11])
    deepest = cv2.dilate(cv2.morphologyEx(light, cv2.MORPH_CLOSE, disc(LINE)) - light, np.uint8(disc(LINE)))
    low = np.where(body, cv2.erode(np.where(body, light, 255), np.uint8(disc(LINE))), 255)
    for _ in range(LINE):
        least = cv2.erode(low, np.uint8(disc(1)))
        more = way & ~goes & grow(goes, 1) & (light < least + LIGHTER * deepest)
        goes, low = goes | more, np.where(more, np.minimum(light, least), low)
    out[at] = (opened(goes, 2) | body) & near       # (a fold that begins there is none of it)
    return out


def _is_hair(drawn: np.ndarray, masks: dict[str, np.ndarray], spot: np.ndarray, beside: np.ndarray) -> bool:
    """Whether a spot in no mask of hers is her hair, that shows through between an arm and her side: it has that paint, and not that
    of the layer it lies against."""
    hair, plain = masks.get('hair'), spot & ~grow(ink(drawn), 1)
    if hair is None or plain.sum() < SPECK // 2:
        return False
    alike = lambda with_: (_in_paint_of(drawn, with_, spot) & plain).sum() > .5 * plain.sum()
    return bool((hair & grow(spot, BETWEEN)).any()) and alike(hair) and not alike(beside & ~grow(spot, LINE))


def _shows_through(drawn: np.ndarray, spot: np.ndarray, sheets) -> np.ndarray:
    """Where in a slit between two layers what lies behind shows, the narrow end of the gap between an arm and her side: it has a
    paint there that is neither one's, nor a line's between them, nor a mixture of those."""
    out, labels, stats = np.zeros(spot.shape, bool), *blobs(spot)
    for n in range(1, len(stats)):
        at = around(labels == n, 12)
        mine, colours = (labels == n)[at], drawn[at].astype(np.float32)
        lines, near = ink(colours), grow(mine, 8)
        # (the paint of either near it, and right beside it, where its rim may have a shade of its own)
        paints = [np.median(colours[own], axis=0) for sheet in sheets for reach in (near, grow(mine, 3))
                  if (own := sheet[at] & reach & ~grow(lines | mine, 1)).sum() >= SPECK]
        if (lines & near).sum() < 8 or not paints:
            continue
        apart = off_mixtures(colours, [np.median(colours[lines & near], axis=0), *paints])
        out[at] |= mine & (apart > PAINTED)
    return out


def _in_paint_of(drawn: np.ndarray, cloth: np.ndarray, spot: np.ndarray) -> np.ndarray:
    """Where a spot has a paint that the cloth beside it has too."""
    at, out = around(spot, 2 * EVEN), np.zeros(spot.shape, bool)
    has = drawn[at][(cloth & ~grow(ink(drawn), 1))[at]]
    if len(has):
        has, looks = has[::len(has) // 1000 + 1], drawn[spot]
        out[spot] = np.concatenate([np.abs(some[:, None] - has[None]).max(-1).min(1) < PAINTED
                                    for some in np.array_split(looks, len(looks) // 2000 + 1)])
    return out


def to_the_edge(picture: np.ndarray, painted: Place) -> np.ndarray:
    """A picture of the still with its last rows and columns going on where the rig paints no room any more: the clothes end no
    more there than the old ones did."""
    left, top, right, bottom = painted
    height, width = picture.shape[:2]
    around_ = ((top, height - bottom), (left, width - right)) + ((0, 0),) * (picture.ndim - 2)
    return np.pad(picture[top:bottom, left:right], around_, mode='edge')


def only_new(scene: Scene, clothes: Wardrobe, figure: set[str], drawn: np.ndarray, new: np.ndarray, girl: np.ndarray,
             hat: np.ndarray, hair: np.ndarray | None = None, freer: Freer | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The drawing with nothing changed but the clothes `new` and what the old ones hid of her, and where that is. All else is
    the rig's own without the old clothes, whatever the drawing left there: official paint, that moves as it did.

    Args:
        figure: Her slots, without her hands.
        girl, hair: Where the drawing has her and her hair.
        hat: Which of the new clothes is on her head.
    """
    own, pieces = clothes.without(new | girl, hat), scene.pieces(clothes.old, scene.everything)
    whose = owners(pieces)
    has = np.isin(whose, [i for i, piece in enumerate(pieces) if piece.slot in figure])
    has &= ~clothes.hair.ends(new | girl, clothes.stays, hat)
    hid = clothes.worn if hair is None else over_the_room(drawn, own, clothes.worn, has | shown(scene, clothes.hands) | new, hair)
    if freer is not None:   # (all of her below her head is new: beside that lies the room, but where her hair is)
        hid = hid & ~(grow(new, LINE) & ~grow(hair | freer.head, LINE))
    done = None if freer is None else freer.kept
    taken = bared(drawn, own, has, hid, girl if hair is None else girl | hair, new, done)
    if freer is not None:   # (the room beside her hair, that is dark in its shade, is no strand of it)
        taken = np.where(freer.room & ~has & ~(girl if hair is None else girl | hair), 0, taken)
    empty = soft(grow(uncovered(pieces) > CRACK, 2), 1.5)
    share = np.maximum(taken, empty)[..., None]
    out = np.where(new[..., None], drawn, in_tone(drawn, own, taken) * share + own * (1 - share))
    # (the drawing mixed the edge of the clothes with the room as it drew that)
    edge = grow(new, EDGING) & ~new
    paint, cover, told = unmixed(drawn, nearest_paint(drawn, ~grow(new, EDGING + 1)), wear(new, 1), edge)
    out[edge] += (paint - out[edge]) * (cover * told)[:, None]
    if freer is None:
        return out, taken > 0
    # (in the tone of the room that is finished, where the two meet)
    sheet = np.dstack([np.uint8(np.clip(drawn, 0, 255)), np.full(new.shape, 255, np.uint8)])
    room = met(sheet, freer.room, out, ~grow(new | girl, 3) & ~freer.room)[..., :3].astype(np.float32)
    # (it runs over into the rig's room, not into the line round her: with the old room in it that would have a pale rim)
    ends = np.where(freer.room & grow(new | freer.head, 2 * LINE), 1, soft(freer.room.astype(np.float32), 1.5))
    out += (room - out) * (ends * ~new)[..., None]
    return np.where(freer.head[..., None], clothes.bare, out), (taken > 0) & ~freer.head


def at_bare_hands(clothes: Wardrobe, hands: np.ndarray) -> np.ndarray:
    """What her hands gave up where the old sleeves went (`Wardrobe.wrists`), without that beside a hand in a glove: the glove has
    its own hem, and a drawing's, a little aside, would be a second one.

    Args:
        hands: What the still shows of her hands beyond that.
    """
    out = clothes.wrists.copy()
    if clothes.skin is None or not out.any():
        return out
    skin = _bare_skin(soft(clothes.bare, 1), clothes.skin)
    labels, stats = blobs(closed(clothes.wrists, 2))
    for i in range(1, len(stats)):
        spot = labels == i
        beside = hands & (far(spot) < JOIN)
        if beside.any() and (skin & beside).sum() < FEW * beside.sum():
            out &= ~spot
    return out


def lit_alike(drawn: np.ndarray, bare: np.ndarray, limb: np.ndarray, hand: np.ndarray, skin) -> np.ndarray:
    """The drawing with a new bare arm in the light of the hand it goes on from, where it begins there: the rig may have her hand
    in the sun and the drawing her arm in the shade, and that would show as a line across her wrist."""
    if skin is None:
        return drawn
    hers = lambda picture, where: where & _bare_skin(soft(picture, 1), skin) & ~ink(picture)
    new, old = hers(drawn, limb), opened(hers(bare, hand & ~grow(limb, 1)), 3)
    labels, stats = blobs(new)
    away, out = far(old), drawn
    for i in range(1, len(stats)):
        spot = labels == i
        near = hand & (far(spot) < JOIN)
        here, there = spot & (away < JOIN), old & near
        if min(here.sum(), there.sum()) < 4 * SPECK or there.sum() < .4 * near.sum():       # (or it wears a glove)
            continue
        gain = np.clip(np.median(bare[there], axis=0) / np.maximum(np.median(drawn[here], axis=0), 1), 1 / GAIN, GAIN)
        wide = 2 * deep(spot)[away < 4 * JOIN].max()
        share = step(1 - away / (REACHES * wide)) * soft((grow(spot, 2) & limb).astype(np.float32), 1)
        out = out * (1 + (gain - 1) * share[..., None])
    return np.clip(out, 0, 255)


def joined_on(scene: Scene, clothes: Wardrobe, layers: list[Layer], cloths: dict[str, Cloth]):
    """Has what is drawn on from a hand move there as the hand does (told to the `cloths`): no seam may show at any moment."""
    pieces = [piece for piece in scene.pieces((), scene.everything) if piece.slot in clothes.lost]
    labels, stats = blobs(closed(clothes.wrists, 2))
    for i in range(1, len(stats)):
        spot = (labels == i) & clothes.wrists
        layer = max(layers, key=lambda layer: (layer.mask & spot).sum())
        if spot.sum() >= SPECK and (layer.mask & spot).sum() >= SPECK:
            cloths[layer.name].tie(max(pieces, key=lambda piece: (piece.body() & spot).sum()), spot)


def put_on(scene: Dressed, moments: Moments, figure: set[str], layer: Layer, drawn: np.ndarray, cloth: Cloth,
           log=lambda *a: None, freer: Freer | None = None) -> tuple[list[Part], np.ndarray]:
    """One layer as sheets of the rig, and where the drawing shows it.

    Its place is known, for she keeps her pose: over what the old clothes there lay over and under what lay over them. Only
    where the drawing has it over a piece from above, as a collar over the neck, a sheet of it goes up there."""
    pieces = scene.pieces(layer.slots, scene.everything)
    own, none = owners(pieces), np.zeros(scene.size, bool)
    above = [i for i, piece in enumerate(pieces) if piece.index > layer.level]
    new = {i for i, piece in enumerate(pieces) if piece.slot in scene.made}
    # (what is new and comes higher up lies on it to its very edge)
    lies_on = np.any([none] + [pieces[i].body() for i in above if i in new], axis=0)
    part = layer.mask & ~lies_on
    if part.sum() < LEAST:
        return [], none
    official = scene.official.pieces((), scene.everything)
    front = max((piece.index for piece in official if piece.slot in figure), default=-1)
    order = read(pieces, part, own, drawn, np.rint(flat(pieces)))
    order.over = {i: at for i, at in order.over.items() if i not in new or i not in above}
    order.under = {i: at for i, at in order.under.items() if i not in new or i in above}
    hidden_by = [i for i in order.over if freer is not None and freer.hands is not None and i in above and i not in new
                 and pieces[i].slot not in figure
                 and _behind(pieces[i].body(), part, drawn, freer.hands, pieces[i].index > front)]
    for i in hidden_by:
        del order.over[i]
    beneath = [] if freer is None else _only_a_limb_over(scene.official, order, pieces, [i for i in above if i not in new], freer.limbs)
    higher = [i for i in above if i not in order.over]
    order.ends_at([i for i in higher if i not in beneath], part, own, drawn)
    if freer is not None:       # (nor does her hair that she lies on come over her, though the line between them may be its own)
        order.under = {i: at for i, at in order.under.items() if i in above or not (pieces[i].slot in figure and of_hair(pieces[i].slot))}
    order.aside |= dict.fromkeys(hidden_by, ~none)
    old = grow(np.any([none] + [piece.body() for piece in official if piece.slot in layer.slots], axis=0), TUCK)
    under = {i: at for i, at in bands(pieces, part, order).items() if i not in beneath}
    band, lines, limb = tucked(pieces, part, own, under, [i for i in higher if i not in beneath and (i in new or pieces[i].slot in figure)], old,
                               layer.name in LIMBS, [i for i in higher if i in new], None if freer is None else freer.cloth)
    if beneath:         # (her neck goes on under her chin as if that finger tip were not there)
        limb_, rest = part & freer.limbs, part & ~freer.limbs
        tip = limb_ & grow(np.any([pieces[i].body() for i in beneath], axis=0), LINE)
        rest |= closed(rest, int(deep(limb_)[tip].max(initial=0)) + LINE) & limb_       # (whole where it comes up in the midst of her neck)
        under = {i: at for i, at in bands(pieces, rest, order).items() if i in beneath}
        under, more, _ = tucked(pieces, rest, own, under, beneath, old, False, cloth=freer.cloth)
        band, lines = band | {i: at & ~part for i, at in under.items()}, lines | more
    if not limb.any():
        things = {i: at for i, at in order.over.items() if pieces[i].slot not in figure and i not in new and at.sum() > LEAST}
        band = joined(pieces, part, order, band, BETWEEN, things)
    # (a wrist goes on under the hand or the glove that it was drawn to: her arm does not end where that begins)
    wrist = none if scene.gave_up is None else grow(part & scene.gave_up, SLIP) & ~part
    band |= {i: band.get(i, none) | wrist & pieces[i].body() for i in higher
             if pieces[i].slot in scene.lost and (wrist & pieces[i].body()).any()}
    # (nor does a slit stay open along the edge of what lies over it, where the drawing has that thing's outline, or a sliver alone)
    firm = opened(np.any([part, *band.values()], axis=0), 1)
    band = {i: at & firm for i, at in band.items()}
    whole = np.any([part, *band.values()], axis=0)
    slits = closed(whole, 2) & ~whole
    held = _at_things(pieces, [i for i in higher if i not in new], higher, drawn)
    slits &= ~grow(_shows_through(drawn, slits, [part, *(pieces[i].body() for i in higher if i in new)]) & ~held, 2)
    # (what of them nothing covers is seen: there it has what is drawn, not its paint carried on)
    seen = slits & ~held & ~np.any([none] + [pieces[i].body() for i in higher], axis=0)
    band |= {i: band.get(i, none) | slits & ~seen & near for i, near in ((i, grow(pieces[i].body(), LINE + 1)) for i in higher) if (slits & ~seen & near).any()}
    part = part | seen
    # (what goes on unseen ends a little inside what hides it: at the tip of a gap its edge would peep out)
    open_ = ~np.any([part, lies_on] + [_to_its_outline(pieces[i]) for i in higher], axis=0)
    band = {i: at & ~(grow(open_, UNDER) & ~grow(part, UNDER + 1)) for i, at in band.items()}
    goes_on = np.any([none, *band.values()], axis=0) & ~part
    # (an elbow too: alone, with its arm out of sight on both sides, it is a stump)
    out = cloth.comes_out(pieces, higher, part, goes_on)
    # (a little under them wherever they touch: the soft edge of the one above must not show the room, nor a sliver lie loose under it)
    rim = grow((part | slits & grow(part, 2)) & grow(lies_on, 1), UNDER) & ~part
    band |= {i: band.get(i, none) | rim & pieces[i].body() for i in higher if i in new and (rim & pieces[i].body()).any()}
    out &= ~(rim & lies_on)
    body, hidden = extent(part, goes_on & ~out | rim & lies_on)
    whole = part | hidden
    weigh = cloth(whole)
    slides, again = {}, []

    def slide(i, place):
        if i in above and i not in new:
            slides[pieces[i].slot] = max(slides.get(pieces[i].slot, 0), _slides(moments, pieces[i].slot, weigh, place))
        return slides.get(pieces[i].slot, 0)
    order.slide = slide
    level, sheets_ = sheets(pieces, own, part, body, hidden, order, {i: at & ~out for i, at in band.items()}, layer.level, True)
    if layer.name != 'headwear':
        there = {piece.slot for piece in pieces}
        sheets_ = under_lifted(scene.official, sheets_, *((layer.slots, -1.) if freer is None else (freer.trunk, freer.level)), there,
                               slides, again)
        if freer is not None:
            sheets_ = over_lifted(scene.official, sheets_, freer)
    log(layer.name, 'level', level, 'over', [pieces[i].slot for i in order.over], 'under', [pieces[i].slot for i in order.under],
        [round(height, 1) for height, _ in sheets_])
    hers = np.isin(own, [i for i, piece in enumerate(pieces) if piece.slot in figure])
    mates = np.isin(own, list(new))
    covers = np.any([none] + [_covers(part, own, i) for i in order.under], axis=0)
    others, news = (grow(np.any([none] + [pieces[i].body() for i in higher if (i in new) == new_], axis=0), 2 * LINE) for new_ in (False, True))
    if beneath:         # (and the outline of that tip is its own, however near her neck goes on beside it)
        there = np.any([none] + [band[i] for i in beneath if i in band], axis=0) & hidden
        seen = seen | part & freer.limbs & grow(there, 4 * LINE) & ~grow(hidden & ~there, 4 * LINE)
    sheet = cloth_sheet(drawn, part, hidden, covers, hers, mates, scene.gave_up, seen, news & ~others)
    if freer is not None and freer.light is not None:
        sheet = freer.light(sheet)
    cut = whole & ~wear(whole, 3) & grow(hidden, 1) & ~lines
    turns = [limb[2] for limb in getattr(cloth, 'turning', ())]
    return [_part(f'{layer.name}_new_{n}', height, sheet, mask | grow(mask, 1) & body & ~hidden, weigh, cut=cut, turns=turns)
            for n, (height, mask) in enumerate(sheets_)] + _again(moments, layer.name, again), part


def _slides(moments: Moments, slot: str, weigh, place: np.ndarray) -> float:
    """How far a piece of the room slides under what of her lies on it, at most, in px, and a little more: her cushion must not look
    out beside her."""
    points, at = np.argwhere(place)[::max(1, int(place.sum()) // 40), ::-1].astype(float), (0, 0)
    world, both = moments.world(points, at), (moments.as_on(slot, points), weigh(points))
    shown = [frame for frame in moments.frames.values() if moments.vertices(frame, slot) is not None]
    way = [np.subtract(*(moments.pixels(posed(weights, world, moments.still, frame), at) for weights in both)) for frame in shown]
    return min(max((float(np.linalg.norm(one, axis=1).max()) for one in way), default=0.) + LINE, SLIDES_OUT)


def _behind(thing: np.ndarray, part: np.ndarray, drawn: np.ndarray, hands: np.ndarray, foremost: bool = False) -> bool:
    """Whether she goes out of sight behind a thing that the rig has before her, though the drawing has that a little smaller: where
    she covers it she breaks off without an outline, and no hand of hers is there. What lies on it is drawn to its end. (One that
    the rig has before all of her needs less: she covers no more of it than a rim, and has no outline along much of that.)"""
    if (hands & part & wear(thing, LINE)).sum() > SPECK:
        return False
    at = around(part & thing, 4 * LINE)
    inside, body = wear(np.pad(thing[at], LINE, mode='edge'), LINE)[LINE:-LINE, LINE:-LINE], part[at]
    rim = body & grow(~body, 2) & inside
    open_ = rim & ~grow(ink(drawn[at]), 2)
    if foremost and open_.sum() > LINELESS * rim.sum() and deep(np.pad((part & thing)[at], 1)).max() < SHRUNK:
        return True
    return cut_off(open_, body)


def _at_things(pieces: list[Piece], things: list[int], higher: list[int], drawn: np.ndarray) -> np.ndarray:
    """Where no gap is open beside the things of the rig that lie over a layer, whatever the drawing has there: at their soft edge,
    and along their outline, drawn a little aside of it. (Where that has the colour of what lies behind, it is a gap.)"""
    held = np.any([np.zeros(drawn.shape[:2], bool)] + [pieces[i].whole(pieces[i].alpha > .02) for i in things], axis=0)
    behind = flat([piece for i, piece in enumerate(pieces) if i not in higher])
    return held | grow(held, LINE) & (np.abs(np.rint(behind) - drawn).max(-1) > UNLIKE)


def _to_its_outline(piece: Piece) -> np.ndarray:
    """Where a piece lies over what is behind it, the glass of a bottle too: that far does this go on. (A veil with hardly
    anything firm to it is none.)"""
    body, there = piece.body(), piece.whole(piece.alpha > GLASS)
    glass = there & ~body
    if not opened(glass, 1).any() or body.sum() < VEIL * glass.sum():
        return body
    return closed(there, LINE)


def _again(moments: Moments, name: str, strands: list[tuple[float, Piece, np.ndarray]]) -> list[Part]:
    """What hangs over her, once more over a sheet of her that lies there for a thing of the room to stay under it."""
    out = []
    for n, (height, piece, spot) in enumerate(strands):
        paint = piece.whole(piece.sample)
        sheet = np.dstack([paint[..., :3] / np.maximum(paint[..., 3:], 1e-3), paint[..., 3]]) * 255
        out.append(_part(f'{name}_again_{n}', height, np.uint8(np.clip(np.rint(sheet), 0, 255)), spot,
                         lambda points, slot=piece.slot: moments.as_on(slot, points), ('finishes', piece.slot)))
    return out


def under_lifted(scene: Scene, sheets_: list[tuple[float, np.ndarray]], slots, level: float = -1., kept=None, slides=None,
                 again: list | None = None) -> list[tuple[float, np.ndarray]]:
    """The sheets of a new piece, each of them split where it would cover what hung over the old clothes in the still and was
    lifted off for the drawing: hair on her shoulder lies on the bare one too, and does not end where the arm begins. But not
    a strand that ran on behind the old pieces of the same limb (`slots`) more than over them: it runs on behind the new one. (Nor one
    that lay lower than all of her now does, at `level`: with her old arm its root is gone from sight, and its end would lie on her alone.)

    Args:
        kept: The slots that are still there. What went hid a part of the strand, and that comes over the new piece as well.
        slides: How far a thing of the room that the new piece covers slides under it, by its slot: so far round it too the sheet stays
            over it, and `again` gets what of the strands lies there, to be painted once more over that.
    """
    whole = copy(scene)
    whole.lifted = set()
    pieces = whole.pieces((), scene.everything)
    own = owners(pieces)
    hides = np.max([np.full(scene.size, -1)] + [np.where(p.body(), i, -1) for i, p in enumerate(pieces) if kept is None or p.slot in kept], axis=0)
    for i in range(len(pieces) - 1, -1, -1):        # (from the highest one down)
        shows = own == i
        if pieces[i].slot not in scene.lifted or not shows.any():
            continue
        body, none = pieces[i].body(), np.zeros(scene.size, bool)
        if pieces[i].index < level:     # (nor over an edge of her that goes in under something lower still)
            under = grow(body, 1) & np.any([none] + [mask for at, mask in sheets_ if at < pieces[i].index], axis=0)
            if under.any():
                split = {at: mask & ~under for at, mask in sheets_}
                sheets_ = list((split | {level: split.get(level, none) | under}).items())
            continue
        behind, before = (np.any([none] + [p.body() for p in pieces if p.slot in slots and (p.index > pieces[i].index) == above],
                                 axis=0) & body & (~shows if above else shows) for above in (True, False))
        if behind.sum() > max(before.sum(), SPECK):
            continue
        # (of what went before it: but not a tip that comes out alone, beyond a thing it lies under)
        labels, _ = blobs(shows | body & (hides < i) & (kept is not None))
        strand = among(labels, set(np.unique(labels[shows]).tolist()))
        place, height, split = grow(strand, SWAY), pieces[i].index - .5, {}
        for at, mask in sheets_:            # (what comes to lie at one height is one sheet at once: there may be many strands)
            # (a pillow between the two heights, which the piece covers, stays under it)
            things = [p for p in pieces if kept is not None and p.slot in kept and i < p.index < at]
            under = np.any([none] + [p.body() for p in things], axis=0)
            beside = np.any([none] + [grow(p.body(), round(slides[p.slot])) for p in things if (slides or {}).get(p.slot)], axis=0)
            beside &= mask & place & ~under
            if again is not None and beside.any():
                again.append((at + .1 + pieces[i].index * 1e-5, pieces[i], grow(strand, 2) & grow(beside, SWAY)))
            lower = mask & place & ~under & ~beside
            for to, some in ((min(at, height), lower), (at, mask & ~lower)):
                if some.any():
                    split[to] = split.get(to, none) | some
        sheets_ = list(split.items())
    return sorted(((at, mask) for at, mask in sheets_ if mask.any()), key=lambda sheet: sheet[0])


def _over_all(scene: Scene) -> float | None:
    """How high a limb lies that comes before what hangs over her, when anything does."""
    lifted = [n for n, a in enumerate(scene.attachments) if a['slot'] in scene.lifted]
    return max(lifted) + .5 if lifted else None


def _only_a_limb_over(scene: Scene, order: Order, pieces: list[Piece], above: list[int], limbs_: np.ndarray) -> list[int]:
    """The pieces that nothing of her covers but a limb which gets a sheet over all of them: her finger tip on her cheek does not say that
    her neck lies over her chin. They are taken out of what the drawing has her over."""
    over = [i for i in above if i in order.over and opened(order.over[i] & ~limbs_, 4).sum() < SOLID]
    top = _over_all(scene) if over else None
    out = [i for i in over if top is not None and pieces[i].index < top]
    for i in out:
        del order.over[i]
    return out


def over_lifted(scene: Scene, sheets_: list[tuple[float, np.ndarray]], freer: Freer) -> list[tuple[float, np.ndarray]]:
    """The sheets of a new body with the limbs that come before what hangs over her in sheets of their own above that, each layer of
    her at its own height, one over the other as they are."""
    top = _over_all(scene)
    if top is None or not sheets_:
        return sheets_
    lowest = min(at for at, _ in sheets_)
    before = np.any([freer.limbs & False] + [mask & freer.limbs for at, mask in sheets_ if at <= top], axis=0)
    out = [(at, mask & ~freer.limbs | mask & (at > top)) for at, mask in sheets_]
    out += [(top + .01 * max(0, round((lowest - freer.level) / .1)), before)]
    return [(at, mask) for at, mask in out if mask.any()]


def finished(scene: Dressed, moments: Moments, figure: set[str], drawn: np.ndarray, part: np.ndarray, hid: np.ndarray,
             taken: np.ndarray, girl: np.ndarray, freer: Freer | None = None) -> list[Part]:
    """What the old clothes hid (`hid`) as the drawing shows it, where the rig has no paint for it or is not to show its own
    (`taken`): each with the piece of hers beside it, or with one of the room's when it is none of her (`girl`)."""
    pieces = scene.pieces((), scene.everything)
    own = owners(pieces)
    hers, rooms = ([i for i, piece in enumerate(pieces) if (piece.slot in figure) == her and piece.slot not in scene.made]
                   for her in (True, False))
    open_ = taken & ~part
    where = hid & ~(open_ & (own >= 0))
    lacks = unpainted(pieces, own, part, where if freer is None else where & ~freer.room)
    if freer is not None and (spot := freer.room & ~part).any():
        whose = np.where(freer.shades, solid(pieces, scene.size), own)      # (a veil over it is not what a shadow lay on)
        lacks += [(int(i), spot & (whose == i)) for i in np.unique(whose[spot]) if i >= 0 and pieces[i].slot not in figure]
        lacks += unpainted(pieces, own, part, where & freer.room)
    bare = _of_the_room(np.any([spot & girl for _, spot in lacks] + [open_], axis=0), drawn, own, hers, rooms)
    girl = girl & ~bare
    emptied = [(int(i), open_ & (own == i)) for i in np.unique(own[open_]) if i >= 0]
    of_her = [(i, spot & girl) for i, spot in lacks] + [(i, spot & ~bare) for i, spot in emptied]
    of_it = [(i, spot & ~girl) for i, spot in lacks] + [(i, spot & bare) for i, spot in emptied]
    spots: dict[int, np.ndarray] = {}
    for i, spot in on_figure(of_her, own, hers) + on_figure(of_it, own, rooms):
        if pieces[i].slot not in scene.made:
            spots[i] = spots.get(i, False) | spot
    spots = as_one(spots, drawn, np.where(open_ | part, -1, own), hers)
    empty = uncovered([piece for piece in pieces if piece.slot not in scene.made]) > CRACK
    rims, places = np.full(scene.size, -1), []
    for i, piece in enumerate(pieces if freer is not None else ()):
        if piece.slot not in scene.made:
            rims[piece.whole((piece.alpha > 0) & (piece.alpha <= .5))] = i
    for i, spot in spots.items():
        labels, stats = blobs(spot)             # (a few pixels of a strand's rim are no place)
        spot = among(labels, [n for n in range(1, len(stats)) if stats[n, 4] >= SPECK])
        if i in rooms:      # (its hole goes on under the clothes, that slide over it, and its paint is that round the hole)
            spot = spot | grow(spot, 3 * BESIDE) & (own == i) | grow(spot, SLIDES) & part & grow(empty, 2)
        if freer is not None:       # (where an outline goes, its soft rim goes too: that would stay in dots)
            spot = spot | grow(spot, BESIDE) & (rims >= 0) & (rims <= i) & ~part & ~grow(freer.head, BESIDE)
        if spot.any():
            places.append((i, spot))
    out, look, locks = [], flat(pieces) if any(i in rooms for i, _ in places) else None, _lifted_off(scene.official)
    for n, (i, spot) in enumerate(sorted(places, key=lambda place: place[0])):
        piece = pieces[i]
        over = np.any([other for j, other in places if j > i] or [spot & False], axis=0)
        # (no slit opens between it and a sheet that mends her hair beside it)
        for level, lies, plain in freer.mended if freer is not None else ():
            over = over | lies if plain or level > piece.index + .4 else over
        if i in rooms:      # (nor does the room end at the soft rim of a lock that hangs before it)
            over |= own > i
        above = np.any([p.body() for p in pieces if p.slot in scene.made and p.index > piece.index] or [spot & False], axis=0)
        # (nor is what lies in front of it its own, up to its outline: the desk her hair falls behind)
        shows = drawn if freer is None or freer.shaded is None or piece.index <= freer.falls else freer.shaded
        rim, mine = grow(part, BESIDE) & ~part | grow(own > i, 2 * BESIDE), part
        if freer is not None and i in rooms and piece.index > freer.level:      # (the line along a desk before her is the desk's)
            line = ink(shows) & (own == i)
            rim, mine = rim & ~line, part & ~line
        # (what the old clothes hid of it beside that place is of another paint than the drawing's, as a rule: it stays unseen)
        # (and beside her new shadow the room under her is still lit: that would show as a pale line where she moves off it)
        unlike = hid & above & (far(spot) < far((own == i) & ~spot)) if i in hers else above & (freer is not None)
        picture, full = patch_sheet(shows, spot, over, above, mine, rim, ~piece.body() | grow(taken & spot, FADE) | unlike)
        if i in rooms:
            clear = ~spot & ~grow(part, 2 * BESIDE)
            same = wear(own == i, BESIDE) & clear
            picture = met(picture, spot, look, same if (same & grow(spot, SEAM)).sum() >= SEAM else np.isin(own, rooms) & clear)
        # (what is drawn was drawn without the locks that were lifted off her: it lies on none of them)
        level = min([piece.index + .4] + [lock.index - .1 for lock in locks if (lock.body() & full).any()])
        out.append(_part(f'Patch_{n}', level, picture, full,
                         lambda points, slot=piece.slot: moments.as_on(slot, points), ('finishes', piece.slot)))
    return out


def _lifted_off(scene: Scene | None) -> list[Piece]:
    """The pieces of her that were lifted off for the drawing, as they lie in the still."""
    if scene is None or not scene.lifted:
        return []
    whole = copy(scene)
    whole.lifted = set()
    return [piece for piece in whole.pieces((), scene.everything) if piece.slot in scene.lifted]


def _of_the_room(spots: np.ndarray, drawn: np.ndarray, own: np.ndarray, hers: list[int], rooms: list[int]) -> np.ndarray:
    """Which of these places between her new limbs are the room's, though the mask of her goes on over them: nothing of hers
    touches them and a piece of the room does, or, where neither does, the nearest of the room is the nearer to them in paint."""
    out = spots & False
    who = [np.isin(own, some) for some in (hers, rooms)]
    labels, stats = blobs(spots)
    for n in range(1, len(stats)):
        spot = labels == n
        at = around(spot, 3 * BESIDE)
        ring = grow(spot[at], 2 * BESIDE)
        touch = [bool((ring & some[at]).any()) for some in who]
        if not any(touch) and all(some.any() for some in who):
            away, look = far(spot), np.median(drawn[spot], axis=0)
            step = [np.abs(np.median(drawn[some & (away < away[some].min() + EVEN_OF)], axis=0) - look).max() for some in who]
            touch = [step[0] <= step[1], True]
        if touch == [False, True]:
            out |= spot
    return out


def as_one(spots: dict[int, np.ndarray], drawn: np.ndarray, own: np.ndarray, hers: list[int]) -> dict[int, np.ndarray]:
    """What is one thing in the drawing goes with one piece of hers: a strand that runs on with no line and no step in its paint
    is the piece's it comes from, and not in its lower half that of the hair which hung there behind it. They move apart."""
    look, places = soft(drawn, 1), []
    for i, spot in spots.items():
        labels, stats = blobs(spot)
        places += [(i, labels == n) for n in range(1, len(stats)) if i in hers and stats[n, 4] >= SPECK]

    def step(a, b):         # how much their paint differs where they meet, if they do
        meet = grow(a, 1) & b
        if meet.sum() < MEET:
            return np.inf
        near = grow(meet, 4)
        return float(np.abs(np.median(look[near & a], axis=0) - np.median(look[near & b], axis=0)).max())

    whose = list(range(len(places)))
    for n, (_, a) in enumerate(places):
        for m, (_, b) in enumerate(places[:n]):
            if step(a, b) < KIN:
                whose = [whose[m] if w == whose[n] else w for w in whose]
    out = {i: spot for i, spot in spots.items() if i not in hers}
    for one in set(whose):
        mine = [place for w, place in zip(whose, places) if w == one]
        whole = np.any([spot for _, spot in mine], axis=0)
        steps = {i: step(whole, own == i) for i in {i for i, _ in mine}}
        goes = min(steps, key=lambda i: (steps[i], -sum(spot.sum() for k, spot in mine if k == i)))
        for i, spot in mine:
            i = goes if len(steps) > 1 and steps[goes] < KIN else i
            out[i] = out.get(i, False) | spot
    return out


def _chips(own: np.ndarray, rooms: list[int], worn: np.ndarray, new: np.ndarray) -> np.ndarray:
    """The small islands of a piece of the room that show only now, where the old clothes were, between a nearer piece of it and
    her new outline. (One that lies clear of her is the room's own, as the sky between blossoms.)"""
    out = np.zeros(own.shape, bool)
    for i in np.unique(own[worn]):
        if i in rooms:
            nearer = np.isin(own, [j for j in rooms if j > i])
            labels, stats = blobs(own == i)
            for n in (n for n in np.unique(labels[worn & (own == i)]) if stats[n, 4] < CHIP):
                spot = labels == n
                round_ = grow(spot, 1) & ~spot
                if ((spot & worn).sum() > .9 * stats[n, 4] and (round_ & nearer).sum() > .3 * round_.sum()
                        and (grow(spot, LINE) & new).any()):
                    out |= spot
    return out


def _broad(mask: np.ndarray) -> np.ndarray:
    """What of a mask of her is more than a few pixels beside her new outline: those are the room's."""
    return grow(opened(mask, 2), 3) & mask


def _outlined(piece: Piece, spot: np.ndarray) -> bool:
    """Whether what the rig has there ends at its own line, as a lock that is drawn whole does, and not anywhere under what hid it."""
    body = piece.body()
    rim = body & ~wear(body, 1) & spot
    return rim.sum() < SPECK or (rim & grow(ink(flat([piece])), 1)).sum() > .7 * rim.sum()


def peeping(scene: Dressed, figure: set[str]) -> dict[int, np.ndarray]:
    """What of a lock of her hair lies under the new clothes right behind a place where something farther back shows beside them,
    and ends there anyhow: the old ones hid it, and it would come out as she moves. As far as it is nearer to that than to where it
    shows, its soft edge with it. A lock that goes on from there is finished paint and stays whole, as does one that is drawn whole
    to its end: only what breaks off there goes."""
    pieces = scene.pieces((), scene.everything)
    own, out = owners(pieces), {}
    new = np.isin(own, [i for i, piece in enumerate(pieces) if piece.slot in scene.made and not piece.slot.startswith('Patch_')])
    beside = grow(new, 2) & ~new
    for i, piece in enumerate(pieces):
        if piece.slot not in figure or not grown(piece.slot):
            continue
        lies, farther = new & piece.body(), beside & (own < i) & ~piece.body()
        if lies.any() and farther.any():
            labels, stats = blobs(lies & (far(farther) <= SWAY) & (far(farther) < far((own == i) & ~new)))
            spot = among(labels, [n for n in range(1, len(stats))
                                  if stats[n, 4] >= SPECK and not _outlined(piece, labels == n) and breaks_off(piece, labels == n)])
            if spot.any():
                out[piece.index] = spot | grow(spot, 2) & ~piece.body()
    return out


def behind_her(scene: Dressed, moments: Moments, figure: set[str], drawn: np.ndarray, worn: np.ndarray) -> list[Part]:
    """What of the room ends just behind her new outline, so deep under the old clothes that nobody was ever to see it: a seat of
    which only the ends are painted. It goes on there as it is beside her, or what lies behind it flashes up when she moves. Nor
    does a chip of what lies behind show between her and that end.

    Args:
        worn: Where the old clothes were.
    """
    pieces = scene.pieces((), scene.everything)
    own = owners(pieces)
    rooms = [i for i, piece in enumerate(pieces) if piece.slot not in figure and piece.slot not in scene.made]
    if not rooms:       # (nothing of a room that could go on behind her)
        return []
    room = np.isin(own, rooms)
    beside = wear(room, LINE)       # (not in the soft edge of her outline)
    new = np.isin(own, [i for i, piece in enumerate(pieces) if piece.slot in scene.made])
    # (a patch that shows what lies there without it, as round a lock whose edge it finishes, is no new outline of hers)
    patched = np.isin(own, [i for i, piece in enumerate(pieces) if piece.slot.startswith('Patch_')])
    if patched.any():
        plain = flat([piece for piece in pieces if not piece.slot.startswith('Patch_')] or pieces)
        new &= ~patched | opened(np.abs(flat(pieces) - plain).max(-1) >= OFF, 1)      # (not for a line a pixel aside)
    band = new & (far(room) < SWAY) & (far(~worn) > NEVER)
    chips = _chips(own, rooms, worn, new)
    beside &= ~grow(chips, LINE)
    if not (band | chips).any() or not beside.any():
        return []
    names = np.repeat(own[..., None], 3, 2).astype(np.float32)
    mate = np.int32(nearest_paint(names, beside)[..., 0])
    # under each part of the new ones goes on what shows next to it: her hair or her dress as well, where no room is to come
    parts = {}
    for i, piece in enumerate(pieces):
        if piece.slot in scene.made:
            parts.setdefault(piece.slot.rsplit('_new_')[0], []).append(i)
    for mine in parts.values():
        under = np.isin(own, mine)
        known = wear(~under, LINE) & ~grow(chips, LINE)
        if (under & band).any() and known.any():
            at = around(grow(under & band, 2 * SWAY), 0)
            if known[at].any():
                mate[at] = np.where((under & ~chips)[at], np.int32(nearest_paint(names[at], known[at])[..., 0]), mate[at])
    alone = np.append(np.array(rooms), -1)[owners([pieces[i] for i in rooms])]
    top = np.array([piece.index for piece in pieces] + [-np.inf])[own]     # (never in front of her, as a desk's end would be)
    out, goes = [], None
    for i in set(np.unique(mate[band | chips]).tolist()) & set(rooms):
        beneath = new & (top > pieces[i].index + 1)         # (a table before her goes on up to her, and not over her)
        hidden = band & beneath | grow(chips, LINE) & beneath | chips
        spot = opened(hidden & (mate == i) & ~pieces[i].body() & (alone < i), 1)
        labels, stats = blobs(spot)
        spot = among(labels, [n for n in range(1, len(stats)) if stats[n, 4] >= SPECK])
        if spot.any():
            goes = np.where(beside[..., None], drawn, nearest_paint(drawn, beside)) if goes is None else goes
            open_ = beneath | chips | (own == i)       # (and over nothing else that shows)
            sheet = np.dstack([goes, soft((grow(spot, 3) & open_).astype(np.float32), 1) * open_ * 255])
            out.append(_part(f'Behind_{len(out)}', pieces[i].index + .42, np.uint8(np.clip(np.rint(sheet), 0, 255)), grow(spot, 5),
                             lambda points, slot=pieces[i].slot: moments.as_on(slot, points), ('finishes', pieces[i].slot)))
    return out


def as_drawn(pieces: list[Piece], parts: list[Part], drawn: np.ndarray):
    """The new parts (their pictures are changed) with the drawing's own paint wherever two of them meet and the still shows something
    else there: paint carried on past an outline, the end of a fold, a gap that closed too early. What is seen in the still is the
    drawing, and what comes out beside it in motion goes on from that."""
    named = lambda part: part.name.rsplit('_new_', 1)[0]
    size, names = drawn.shape[:2], {part.name for part in parts}

    def sheet_of(part):
        left, top = (int(v) for v in part.points.min(0))
        return np.s_[top:min(top + part.picture.height, size[0]), left:min(left + part.picture.width, size[1])]
    places, own, none = {piece.slot: i for i, piece in enumerate(pieces)}, owners(pieces), np.zeros(size, bool)
    bodies = {named(part): none.copy() for part in parts}
    for part in parts:
        bodies[named(part)] |= pieces[places[part.name]].body()
    meet = np.sum([grow(body, LINE) for body in bodies.values()], axis=0) > 1
    apart = lambda picture: np.abs(np.rint(picture) - drawn).max(-1)
    unlike = apart(flat(pieces))
    off = meet & (unlike > UNLIKE)
    # (what differs a little beside such a place is changed with it: a soft fold would else be half of the one, half of the other)
    labels, _ = blobs(meet & (unlike > UNLIKE / 2))
    round_ = among(labels, np.unique(labels[off]))
    behind, lines = flat([piece for piece in pieces if piece.slot not in names]), ink(drawn)
    bare = ~np.any([none, *bodies.values()], axis=0)

    def wide(area):
        # (a gap is wider than the soft side of a line, whose colour may be neither one's and by chance the room's, or it is the end of one)
        labels, _ = blobs(area)
        return among(labels, np.unique(labels[opened(area, 1) | area & grow(bare, 1)]))
    open_, through = wide(off & (apart(behind) <= UNLIKE)), wide(_shows_through(drawn, off, list(bodies.values())))
    gap = open_ | through | meet & bare
    # (a dark rim no wider than a line beside the edge of a part farther up is that one's outline: below it, it would stay behind as a
    # row of dots as soon as the two part)
    rims = {part.name: none.copy() for part in parts}
    for part in sorted(parts, key=lambda part: places[part.name]):
        lower = np.any([none] + [own == places[other.name] for other in parts if places[other.name] < places[part.name]], axis=0)
        thin = off & ~gap & lower & ~opened(off & ~gap, 1) & grow(pieces[places[part.name]].body(), 2)
        thin |= _fringe(drawn, lower & ~gap & ~thin, pieces[places[part.name]].body() | thin)
        room = none.copy()
        room[sheet_of(part)] = True
        thin &= room        # (its sheet has place for no more)
        for other in rims:
            rims[other] &= ~thin
        rims[part.name] |= thin
    lifted = np.any([none, *rims.values()], axis=0)
    for part in parts:
        piece, at = pieces[places[part.name]], sheet_of(part)
        sheet = np.asarray(part.picture).copy()
        inside = sheet[:at[0].stop - at[0].start, :at[1].stop - at[1].start]
        # (what lies on it was drawn a little aside: its outline is none of the part's)
        above = np.any([none] + [_to_its_outline(other) for other in pieces if other.index > piece.index and other.slot not in names], axis=0)
        mine = own == places[part.name]
        spot = (round_ & mine & ~lifted | rims[part.name]) & ~grow(above, 2 * LINE)
        mine = mine & ~lifted | rims[part.name]
        if not spot.any() and not (lifted & piece.body()).any():
            continue
        colour = drawn.copy()
        colour[at][~spot[at]] = inside[..., :3][~spot[at]]
        # (and what the other hides beside it goes on from what is drawn there, the gap between the two included)
        front = np.any([none] + [body for name, body in bodies.items() if name != named(part)], axis=0) & ~mine
        hides = piece.body() & ~mine & ~above & grow(spot | lifted & piece.body(), SLIP)
        onward = straight_on(np.dstack([drawn, 255. * gap]), (mine | gap) & ~grow(front, 2), hides)
        beyond = hides & ~opened(mine | hides & (onward[..., 3] < 128), 2)
        paint_ = nearest_paint(onward[..., :3], gap & ~lines | hides & ~beyond) if beyond.any() else onward[..., :3]
        paint_ = np.where((beyond & (onward[..., 3] < 128))[..., None], paint_, onward[..., :3])
        colour = np.where(hides[..., None], paint_, colour)
        see_through = spot & open_ | beyond & (np.abs(behind - colour).max(-1) <= UNLIKE)
        there = (spot | hides)[at]
        inside[there] = np.rint(np.clip(np.dstack([colour, np.where(see_through, 0, 255)])[at], 0, 255))[there]
        # (its outermost pixels are half the paint of the part below: only their own share is this one's, or its edge ends in steps)
        lower = np.isin(own, [places[other.name] for other in parts if places[other.name] < places[part.name]]) & ~gap & ~mine
        ends = spot & ~see_through & grow(lower, 1)
        if ends.any() and (farther := lower & ~grow(mine, 1)).any():
            paint_, cover, told = unmixed(drawn, nearest_paint(drawn, farther), wear(mine, 1), ends)
            ys, xs = (v[told] for v in np.nonzero(ends))
            inside[ys - at[0].start, xs - at[1].start] = np.rint(np.column_stack([paint_, cover * 255])[told])
        part.picture = Image.fromarray(sheet)


def _fringe(drawn: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """The soft side of an outline, which lies on the part below the one it is of: darker than that one's paint a step farther on."""
    if not (lower & grow(upper, 2)).any() or not (lower & ~grow(upper, 3)).any():
        return lower & False
    at = around(upper, 3 * LINE)
    lower, upper, light = lower[at], upper[at], drawn[at].astype(np.float32) @ (.3, .59, .11)
    beside, farther = lower & grow(upper, 2), lower & ~grow(upper, 3)
    out = np.zeros(drawn.shape[:2], bool)
    if farther.any():
        out[at] = beside & (nearest_paint(light[..., None], farther)[..., 0] - light > FRINGE)
    return out


def _hangs_on(scene: Scene, moments: Moments, figure: dict, face: np.ndarray) -> int:
    """The bone that moves her face: the one that most of the piece hangs on that shows it."""
    pieces = scene.pieces((), scene.everything)
    i, share = _face(pieces, figure['head_slots'], face), np.zeros(len(moments.names))
    for row in moments.bound([pieces[i].slot])[pieces[i].slot] if i is not None else ():
        np.add.at(share, np.int32(row[::2]), row[1::2])
    return int(share.argmax()) if share.any() else figure['head']


def dress(scene: Scene, moments: Moments, clothes: Wardrobe, drawn: np.ndarray, layers: list[Layer],
          people: dict[str, np.ndarray], figure: dict, parts: dict, log=lambda *a: None, freer: Freer | None = None) -> Plan:
    """The plan for the drawing's new outfit.

    Args:
        drawn: The drawing at its place in the still, made on the scene without the old clothes.
        layers: Its parts, in any order.
        people: The segmenter's masks for ``girl``, ``face`` and ``hair``.
        freer: What it changed besides her clothes, when it was free to.
    """
    if not layers:
        raise NothingNew
    old, hers = clothes.old, set(figure['slots'])
    layers = sorted(layers, key=lambda layer: layer.level)
    everywhere = np.ones(scene.size, bool)
    girl = to_the_lines(people['girl'], drawn, everywhere) if people['girl'].any() else people['girl']
    if freer is not None:   # (below her head she is read to her lines already, and the tip of a gap between two of them is no line)
        girl = girl & (people['girl'] | grow(people['hair'] | people['face'] | freer.head, 2 * LINE))
    girl = girl | clothes.as_it_was(drawn)
    new = np.any([layer.mask for layer in layers], axis=0)
    hat = np.any([layer.mask & (layer.name == 'headwear') for layer in layers], axis=0)
    ends = clothes.hair.ends(new | girl, clothes.stays, hat)
    girl, people = girl & ~ends, people | {'hair': people['hair'] & ~ends}
    drawn, taken = only_new(scene, clothes, hers - set(clothes.hands), drawn, new, girl, hat, people['hair'], freer)
    arms = np.any([layer.mask & layer.name.startswith('arm') for layer in layers], axis=0)
    drawn = lit_alike(drawn, clothes.bare, arms, shown(scene, clothes.hands) & ~clothes.wrists, clothes.skin)
    pages, lost, body = {}, {}, bodily(moments, figure, parts, clothes.hands)
    on = _hangs_on(scene, moments, figure, people['face'])
    cloths = {layer.name: layer.cloth or Cloth(scene, moments, set(layer.slots), body, None if layer.slots else on) for layer in layers}
    joined_on(scene, clothes, layers, cloths)
    gone = soft(ends.astype(np.float32), .6)
    for piece in scene.pieces((), scene.everything):
        spot = gone * grow(piece.body(), 3) if piece.slot in clothes.hair.slots else clothes.lost.get(piece.slot, gone * 0)
        if spot.any() and not wiped(scene, pages, piece.index, spot):
            lost[piece.slot] = spot
    for index, spot in ends_lifted(scene, clothes.head, new | girl | people['hair'], TAPER * people['face'].sum() ** .5).items():
        wiped(scene, pages, index, soft(spot.astype(np.float32), .6))
    meant = at_bare_hands(clothes, shown(scene, clothes.hands) & ~clothes.wrists)
    out, part = [], np.zeros(scene.size, bool)
    for n, layer in enumerate(layers):      # from the back to the front, each under those still to come as they are drawn
        higher = [_painted(f'{one.name}:drawn', one.level, grow(one.mask, OVER), drawn) for one in layers[n + 1:]]
        dressed = Dressed(scene, old, [_laid(p, scene.size) for p in out] + higher, lost, meant)
        cloth = cloths[layer.name]
        cloth.others = {f'{name}:drawn': other for name, other in cloths.items() if other is not cloth}
        sheets_, shown_ = put_on(dressed, moments, hers, layer, drawn, cloth, log, freer)
        out += sheets_
        part |= shown_
    if not out:
        raise NothingNew
    left, top, right, bottom = scene.painted()
    hid = np.zeros(scene.size, bool)        # (never where the room has ended: nothing is missing there)
    hid[top:bottom, left:right] = clothes.worn[top:bottom, left:right]
    out += finished(Dressed(scene, old, [_laid(p, scene.size) for p in out], lost), moments, hers, drawn, part, hid, taken,
                    people['hair'] | people['face'] | _broad(girl & ~part & ~(people['hair'] | people['face'])), freer)
    slots = {piece.index: piece.slot for piece in scene.pieces((), scene.everything)}
    for index, spot in peeping(Dressed(scene, old, [_laid(p, scene.size) for p in out], lost), hers).items():
        spot = soft(spot.astype(np.float32), .6)
        if not wiped(scene, pages, index, spot):
            lost[slots[index]] = np.maximum(lost.get(slots[index], 0), spot)
    out += behind_her(Dressed(scene, old, [_laid(p, scene.size) for p in out], lost), moments, hers, drawn, clothes.worn)
    # (in the light her sheets are brought into)
    meant = drawn if freer is None or freer.light is None else np.where(part[..., None], freer.light(np.float32(drawn)), drawn)
    dressed = Dressed(scene, old, [_laid(p, scene.size) for p in out], lost)
    as_drawn(dressed.pieces((), scene.everything), [p for p in out if '_new_' in p.name], meant)
    whole = Limb('outfit', sorted(old), sorted(old), [], (0., 0.), scene.everything, hers, set(), [], {})
    out.sort(key=lambda p: p.level)
    return Plan(out, pages, sorted(old), moments.idle, whole, int(part.sum()),
                {'holds': [], 'part': part, 'old': grow(closed(clothes.worn, 2), 4), 'drawn': drawn})
