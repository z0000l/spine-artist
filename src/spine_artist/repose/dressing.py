"""The steps of another outfit as files, for a driver that runs the drawing model, the segmenter and an eye between them.

``look``   the figure for the eye, which says what she wears on her head and holds, and for the segmenter
``show``   what the model is shown for a small drawing; the driver draws it and has the segmenter look at it
``room``   the room finished where her old clothes hid it, from a drawing of it without her that `show` asked for
``judge``  whether that drawing is worth drawing large, and what the large one is made from; the driver draws again
``put``    the large drawing taken apart, bound to the rig and checked at every moment"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from .. import pose
from . import build, form, ground, joins, outfit, tails, tone
from . import check as checks
from . import place as placing
from . import plan as planning
from . import show as showing
from .binding import Moments, is_take
from .limb import A_BODY, A_FACE, LIMBS, _figure, _of_her, of_the_room, on_her
from .masks import among, blobs, closed, grow
from .scene import EMPTY as GREY
from .scene import BEHIND, Scene, as_image, owners
from .steps import EMPTY, KEPT, PEOPLE, UNLIKE, _drawing, _grey, _masks, _write, kept
from ..pose import PoseError

HANDS = ('hand', 'glove')
FEET = ('leg', 'foot')
WORDS = ('arm', 'sleeve', 'hand', 'glove', 'leg', 'skirt', 'stocking', 'shoe')     # what the segmenter looks for in a drawing
HER_BODY = ('girl', 'face', 'hair', 'arm', 'hand', 'glove', 'leg', 'foot')      # words that name nothing she could take off
CAST = .6           # so much of a shadow, or of a thing that looks worn, lies round her when it is hers
ABOUT = 60          # px from her old clothes that are round her
SOME = .1           # so much of a piece has to lie on her for a name or a mask of a garment to make it hers
NEARBY = .25        # so much of a further piece of a thing of hers, or of a costume's tail, lies round her: less, and it lies apart
GRIPPED = 25        # against the square of her wrist: a larger thing between the pieces of her hand is one she leans on
COSTUME_TAILS = ('rabbit tail', 'bunny tail')     # said to be worn: cloth, and no tail that grew
HELD = .7           # so much of what shows of a piece lies in the mask of what she holds when it is that
SHEER = .02         # as thin a paint of what she holds still lies over what is seen through it: the glass of an umbrella
ON = .6             # so much of a piece covers old clothes beneath it when it lies on them...
LIES = .5           # ...and so much of it lies where they show
LARGE = .5          # ...and it is this large at least, against the square of her wrist: less is a crumb of the room
WIDE = 1.           # of her wrist: how far a limb's bones may lie beside the drawn limb
SHORT = 12          # px: a limb of which no more is in sight tells nothing
SPILL = 5           # px beside a place that stayed as it was over which a small drawing may hold what its decoder made of that
ALONG = .6          # and on or beside it they have to lie for at least this share of their length in sight
TRINKET = re.compile(r'deco\w*|acc\w*|ornaments?')     # a small thing worn for show, by its name
PANED = .9          # so much of a piece of the room lies behind a pane of it when it is seen through that
GONE = .5           # against the square of her wrist: a larger piece of a bare limb is not where the room is in a drawing
IN_ARMS = .5        # so much of a being beside her lies on her old clothes and limbs, with her hand on it, when she holds it
ELSEWHERE = .1      # less than this share of a piece lies on her when it shows that the room hangs on its bone
# what a bone is named for when it is one of her own: the girl herself, or a part of her (beside her limbs, hair and what has grown)
HER_BONE = re.compile('pc|cha|char|character|girl|face|head|neck|body|torso|troso|spine|chest|breasts?|waist|hips?')


def _figure_of(rig: Path, still: Path, keep: Path | None, hers: dict | None = None, every: bool = False, room: str | None = None,
               listed: dict | None = None):
    """The rig's scene with her in it.

    Args:
        room: A folder with what finishes the room where she hid it (`ground.taken`): the scene has it as its own paint.
        listed: The slots that are hers and are not by a caller's word, as `look` keeps them.
    """
    scene = Scene(rig, still, keep)
    scene = ground.laid(scene, Path(room)) if room else scene
    moments = _moments(scene, listed, every)
    return scene, moments, *_figure(scene, moments, hers)


def _moments(scene: Scene, listed: dict | None, every: bool = False) -> Moments:
    moments = Moments(scene) if every else Moments(scene, 1, 1)
    moments.listed = {key: set(slots) for key, slots in (listed or {}).items()}
    return moments


def _found(masks: dict[str, np.ndarray], words, size) -> np.ndarray:
    return np.any([np.zeros(size, bool)] + [masks[w] for w in words if w in masks], axis=0)


def clothed(masks: dict[str, np.ndarray], size) -> np.ndarray:
    """Where a drawing has her clothes and her limbs: an arm that became hair is none any more, though the girl has it still."""
    return _found(masks, set(masks) - set(PEOPLE), size) | _found(masks, ('girl',), size) & ~_found(masks, ('hair', 'face'), size)


def in_her_tone(drawn: np.ndarray, made: placing.Large, found: dict[str, np.ndarray], given: dict) -> np.ndarray:
    """The scene with a drawing in it, whose bare skin has the tone the rig has for hers, where it was drawn anew."""
    where = np.zeros(drawn.shape[:2], bool)
    left, top, right, bottom = made.place
    where[top:bottom, left:right] = placing.drawn_where(made.weights, (right - left, bottom - top))[..., 0] > 0
    return tone.corrected(drawn, found, where, given.get('tone'), given.get('skin'))


def _wardrobe(scene: Scene, moments: Moments, figure: dict, parts: dict,
              given: dict) -> tuple[Scene, outfit.Wardrobe, form.Form]:
    """The scene the new clothes are drawn in, without what hangs over the old ones, what she takes off there, and her body
    under that."""
    over = np.any([np.zeros(scene.size, bool)] + [
        piece.body() for piece in scene.pieces((), scene.everything) if piece.slot in given['front']], axis=0)
    scene = scene.lifting(given['front'])
    told = scene, figure, parts, given['headwear'], given['hands'], given['props'], given.get('skin')
    clothes = outfit.wardrobe(*told)
    waist, body = _waist(scene, moments, figure, parts, clothes, given['wrist'])
    # (her face may be out of sight)
    thick = given['wrist'] or (form.SLIM * waist.wide if waist else 0.)
    flat = form.form(scene, moments, figure, clothes, parts, outfit.chains(moments, parts, clothes.hands), waist, body, thick, over,
                     given.get('joints'))
    # (a limb that is bare now is a plain form too: her skin there would say that the new clothes leave it bare)
    flat.bare = outfit.bare_limbs(scene, clothes, flat.shapes, flat.thick)
    if given.get('anew'):
        clothes = outfit.wardrobe(*told, given['anew'])
    clothes.stays &= ~flat.body         # (hair that showed through a gap in the old clothes lies behind her)
    clothes.body = flat.body
    return scene, clothes, flat


def _named_for_her(scene: Scene, figure: dict) -> set[str]:
    """The pieces the rig counts to the room that are by their names a limb of hers or a garment and touch her, or another such:
    her leg or her skirt may hang on a bone of the room. Another body's are none of hers."""
    bodies: dict[str, np.ndarray] = {}
    for piece in scene.pieces((), scene.everything):
        bodies[piece.slot] = bodies.get(piece.slot, False) | piece.body()
    left = {slot for slot in bodies if slot not in figure['slots'] and slot not in figure['others']['slots'] and outfit.for_her(slot)}
    reach = grow(np.any([np.zeros(scene.size, bool)] + [body for slot, body in bodies.items() if slot in figure['slots']], axis=0), 8)
    out, more = set(), True
    while more:
        more = {slot for slot in left - out if (bodies[slot] & reach).any()}
        for slot in more:
            out.add(slot)
            reach |= grow(bodies[slot], 8)
    return out


def _lies_on_her(scene: Scene, moments: Moments, found: dict[str, np.ndarray], worn, place) -> dict[str, float] | None:
    """Which share of each piece lies on her in the picture (`limb.on_her`), by all a segmenter saw of her in the `place` it looked at.
    A mask of what she wears may take in the bedding as well: a piece no name tells of is not hers with hardly any of it on the
    girl herself. Beyond the picture her bones and the names decide."""
    if 'girl' not in found:
        return None
    known = np.zeros(scene.size, bool)
    known[place[1]:place[3], place[0]:place[2]] = True
    hers, girl = on_her(scene, _herself(found, worn), known), on_her(scene, found['girl'], known)
    hers = {slot: 0. if pose._label(slot) == 'prop' and not pose._limb_named(slot) and girl.get(slot, 1) < SOME else share
            for slot, share in hers.items()}
    by_bones, _ = _figure(scene, moments)
    return hers | {slot: 1. for slot in _named_for_her(scene, by_bones) if slot not in hers}


def look(rig: Path, still: Path, out: Path, keep: Path | None = None, hers=(), not_hers=()) -> dict:
    """Writes ``plain.png``, the figure in her scene, and ``look.json``: the place in the still, the size it is shown at and
    the words for the segmenter.

    For a still of a take (`binding.Moments`) the place is round what the camera shows of her while the take runs.

    Args:
        hers, not_hers: Slots that are hers and that are not, where the rig's bones and names do not tell; the later steps
            go by them as well.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    listed = {key: sorted(slots) for key, slots in (('hers', hers), ('not_hers', not_hers)) if slots}
    # (all through a take's moments: the camera's place in between tells what it shows of her)
    animation = json.loads((Path(still) / 'posed.json').read_text(encoding='utf-8'))['animation']
    scene, moments, figure, parts = _figure_of(rig, still, keep, every=is_take(animation), listed=listed)
    hers = figure['slots'].union(_named_for_her(scene, figure), *(parts[name]['slots'] for name in LIMBS))
    hers = hers - moments.away - set(not_hers) | moments.listed.get('hers', set())
    seen = showing.shown(scene, hers)
    if moments.spans:
        seen &= moments.in_view(hers)
    if not seen.any():
        raise PoseError(f'{scene.skel.name}: the camera shows nothing of her in this still')
    rows, cols = np.nonzero(seen)
    left, top, right, bottom = scene.painted()
    if moments.spans:       # (a take's camera moves off the room as the still has it: she is not cut where that ends)
        left, top = min(left, int(cols.min())), min(top, int(rows.min()))
        right, bottom = max(right, int(cols.max()) + 1), max(bottom, int(rows.max()) + 1)
    place = (max(left, int(cols.min()) - outfit.EDGE), max(top, int(rows.min()) - outfit.EDGE),
             min(right, int(cols.max()) + outfit.EDGE), min(bottom, int(rows.max()) + outfit.EDGE))
    if place[2] <= place[0] or place[3] <= place[1]:
        raise PoseError(f'{scene.skel.name}: she lies out of the room the camera shows in this still')
    size = showing.drawn_at(place, outfit.DRAFT)
    as_image(showing.cut(scene.picture(), place)).resize(size, Image.LANCZOS).save(out / 'plain.png')
    return _write(out, 'look.json', {'place': list(place), 'size': list(size), 'words': [*PEOPLE, *HANDS, *FEET]} | (
        {'listed': listed} if listed else {}))


def _herself(found: dict[str, np.ndarray], worn) -> np.ndarray:
    """Her with what she wears: a segmenter that is asked for the girl alone may leave out a leg or a skirt."""
    whole = found['girl'] | _found(found, (*HANDS, *FEET, *worn), found['girl'].shape)
    labels, _ = blobs(closed(whole, 3))
    return whole & among(labels, sorted(set(np.unique(labels[found['girl']])) - {0}))


def _with_her_hair(scene: Scene, found: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The masks, the hair with what the rig calls so: blond hair is as light and as yellow as skin."""
    pieces = scene.pieces((), scene.everything)
    named = np.isin(owners(pieces), [i for i, piece in enumerate(pieces) if pose._label(piece.slot) == 'hair'])
    return found | {'hair': named | _found(found, ('hair',), scene.size)}


def told(rig: Path, still: Path, looked: Path, masks: Path, headwear, held, worn, keep: Path | None, joints: Path | None,
         room: Path | None = None, tail_apart: bool = False):
    """The rig as the eye and the segmenter say it is, by `show`'s arguments: its scene, its moments, the figure with her parts, what
    a ``show.json`` keeps of all that, the masks, and where her face is.

    Args:
        tail_apart: Count her tail and her wings to none of her parts, whatever the segmenter says of them (`tails`).
    """
    given = json.loads((Path(looked) / 'look.json').read_text(encoding='utf-8'))
    scene = Scene(rig, still, keep)
    # (a mask of a word nobody says any more is of an earlier look)
    said, place = {*PEOPLE, *HANDS, *FEET, *headwear, *held, *worn}, tuple(given['place'])
    found = {word: mask for word, mask in _masks(masks, place, scene.size).items() if word in said}
    listed = given.get('listed')
    hers = _lies_on_her(scene, _moments(scene, listed), found, worn, place)
    scene, moments, figure, parts = _figure_of(rig, still, keep, hers, room=room, listed=listed)
    if tail_apart and hers and (apart := tails.with_all(moments, set(figure['slots']), outfit.bodily(moments, figure, parts), figure['head'])):
        hers |= dict.fromkeys(apart, 0.)
        figure, parts = _figure(scene, moments, hers)
    limbs = {slot for name in LIMBS + ('trunk',) for slot in parts[name]['slots']}
    arms = parts['arm_L']['slots'] | parts['arm_R']['slots']
    # (a mask of a ribbon may take in a strand, one of a hairpin a horn)
    head = {slot for slot in figure['slots'] if not outfit.grown(slot) and (slot not in limbs or pose._label(slot) == 'hair')}
    hats = outfit.lying_in(scene, head, _found(found, headwear, scene.size)) | {
        slot for slot in head if outfit.named(slot, headwear) or outfit.in_hair(slot)}
    hats |= outfit.of_one_thing(scene, head, hats)
    hats |= outfit.under_headwear(scene, figure['head_slots'], _found(found, headwear, scene.size), _found(found, ('hair',), scene.size), headwear)
    hats |= outfit.headgear(scene, figure['head_slots'])
    hats |= outfit.of_the_headwear(scene, moments.rig, figure['head_slots'], hats, _found(found, headwear, scene.size))
    hats -= outfit.of_face(scene, figure['head_slots'], headwear)
    if hats:        # (the leaves, the berries and the net round a flower that goes are of one wreath with it)
        hats |= set(filter(outfit.trimming, figure['head_slots']))
    hands = outfit.lying_in(scene, arms, _found(found, HANDS, scene.size))
    hands -= outfit.only_arms(parts, hands)
    props = outfit.lying_in(scene, arms, _found(found, held, scene.size)) - hands
    props |= outfit.of_one_thing(scene, {slot for slot in arms - hands if pose._label(slot) == 'prop'}, props)
    if hers:        # what moves with an arm and does not lie on her is held, though the rig may call it a piece of the arm
        props |= {slot for slot in arms if hers.get(slot, 1) < pose.HER_SHARE and not outfit.sewn(slot)}
        # (and so is what the rig itself hangs in her hand from outside, though a mask of her clothes may take it in)
        hung = _figure(scene, moments)[1]
        props |= outfit.in_hand(hung['arm_L']) | outfit.in_hand(hung['arm_R'])
    head_at = moments.pixels(np.array([moments.still['bones'][figure['head']][4:6]], float), scene.everything)[0]
    face = form.her_face(_found(found, ('face',), scene.size), head_at)
    at_joints = _joints(joints, tuple(given['size']), tuple(given['place'])) if joints else None
    # (where her head is not drawn under it, it stays on; her eyes are told with nothing over them)
    over = hats | {slot for slot in figure['slots'] if outfit.of_hair(slot) or pose._label(slot) == 'hair'}
    bare_head = (outfit.head(scene.lifting(over), moments, figure, face, at_joints)
                 or outfit.head(scene.lifting(hats), moments, figure, face, at_joints))     # (her hair alone may tell the way up)
    by_sight = outfit.shows_her_face(scene, figure['head_slots'], face, headwear)
    hats -= by_sight
    hats -= outfit.kept_on(scene, figure['slots'] - arms | figure['head_slots'], hats, bare_head)
    others = outfit.other_heads(scene, moments, figure, hats)
    clothes = outfit.wardrobe(scene, figure, parts, hats, hands, props)
    given = {'others': others, 'her_face': sorted(by_sight),
             'headwear': sorted(hats), 'hands': sorted(clothes.hands), 'props': sorted(props),
             'wrist': form.WRIST * float(face.sum()) ** .5,
             'skin': np.median(scene.picture()[face], axis=0)[:3].round().tolist() if face.any() else None,
             'tone': tone.of_hers(scene.picture(), _with_her_hair(scene, found)),
             'front': sorted(outfit.in_front(scene, figure, clothes, face)), 'hers': hers,
             'joints': at_joints,
             'room': str(room) if room else None, 'listed': listed}
    # (what she holds, by itself: it goes however far off her it lies)
    found['held'] = _found(found, held, scene.size)
    return scene, moments, figure, parts, given, found, face


def goes_too(scene: Scene, figure: dict, clothes: outfit.Wardrobe, found: dict[str, np.ndarray],
             bones: dict[str, tuple] | None = None) -> list[str]:
    """The pieces the rig counts to the room that go with her old pose and her old clothes: the shadow she casts, what she wears
    by its name or by its look, as a coat that has slipped down to the floor, what lies on her clothes, as a telephone, what she
    holds, and the other pieces of each of these things. And what of the head's pieces is worn and no hair, as a bracelet.

    A being the rig names beside her (`limb.creatures`) stays whole, or goes whole when she holds it.

    Args:
        clothes: All she wears, her limbs and what she holds.
        found: The masks of the still, ``held`` among them for all she holds (`told`).
        bones: The bones each slot hangs on, its own first and the root last (`lines`); with none, no bone tells anything.
    """
    near, none = grow(closed(clothes.worn, 8), 4), np.zeros(scene.size, bool)
    about, out = grow(closed(clothes.worn, 8), ABOUT), set()
    worn = _found(found, set(found) - set(HER_BODY), scene.size)
    hers, held = worn | _found(found, ('girl',), scene.size), found.get('held', none)
    hand = found.get('hand', none)
    unit = (form.WRIST * float(found.get('face', held).sum()) ** .5) ** 2
    pieces = scene.pieces((), scene.everything)
    own = owners(pieces)
    behind, held = _seen_through(pieces, figure, held), _in_reach(pieces, figure, found, held)
    garments = _found(found, set(found) - set(HER_BODY) - {'held'}, scene.size)
    beings = {name: slots - _dress_of(scene, slots, garments) for name, slots in figure.get('creatures', {}).items()}
    theirs = set().union(*beings.values())
    under = np.zeros(scene.size, bool)         # (where the old clothes are, so far from the back)
    carried = set()                            # (what she holds: it goes, and all of its thing with it)
    costume = any(word in found for word in COSTUME_TAILS)
    hands = [[(one.index, one.body()) for one in pieces if one.slot in clothes.old and pose._is_hand(one.slot)
              and pose._side(one.slot) == side] for side in 'LR']
    lying = set()                              # (what is drawn over her old clothes and lies on them)
    grips = set()                              # (of the `carried`, what only her hand closed round says so)

    def lies(mask, on, share):
        return mask.any() and (mask & on).sum() > share * mask.sum()

    def ground(slot):
        return any(pose.GROUND.fullmatch(word) for word in pose._words(slot))

    def stands(slot):       # (the wheel of a car, a joystick: what she steers stays where it stands, though her hand is round it)
        return any(map(pose.FURNITURE.fullmatch, pose._words(slot)))

    def gripped(piece, body):       # (her fingers before it and her palm behind: it is in that hand, though no mask knows it)
        for hand in hands:
            sides = {index > piece.index for index, part in hand if (part & body).sum() > outfit.SPECK}
            if len(sides) == 2:
                return True
        return False
    for i, piece in enumerate(pieces):
        slot, body = piece.slot, piece.body()
        if slot in clothes.old:
            under |= body if 'shadow' not in slot.lower() else False
            continue
        if slot in figure['slots'] or slot in theirs:
            continue
        shows = own == i
        through = piece.whole(behind[i])     # (there the mask of what she holds is not of this piece)
        if 'shadow' in slot.lower():
            goes = lies(piece.whole(piece.seen > .05), about, CAST)
        elif outfit.sewn(slot) or outfit.strapped(slot):
            goes = lies(body, about, .5) and lies(body, hers & ~through, SOME)
        elif stands(slot):
            continue
        elif costume and set(outfit.thing(slot).split()) - set(pose.SIDE_WORDS) - {'rabbit', 'bunny'} == {'tail'}:
            goes = lies(body, about, NEARBY)
        else:
            goes = shows.sum() > outfit.LEAST // 2 and lies(shows, worn & ~through, CAST) and lies(shows, about, CAST)
            # (her other hand in its glove, far off on the arm of a chair)
            goes |= any(map(outfit.GLOVES.fullmatch, pose._words(slot))) and shows.sum() > outfit.SPECK and lies(shows, hand, CAST)
        seen = piece.whole(piece.seen > .5)
        if (seen.sum() >= max(outfit.SPECK, outfit.STUMP * body.sum()) and lies(seen, held & ~through, HELD)
                and not (ground(slot) or stands(slot))):
            carried.add(slot)
            goes = True
        if (0 < body.sum() <= GRIPPED * unit and slot not in scene.lights and not ground(slot)
                and not outfit.grown(slot) and lies(body, about, .5) and gripped(piece, body)):
            grips |= {slot} - carried
            carried.add(slot)
            goes = True
        # (her hand closed round it, and much of it is what she holds: it goes, however far it sticks out, as a bat)
        if not goes and gripped(piece, body) and lies(seen, held & ~through, IN_ARMS) and not ground(slot):
            carried.add(slot)
            goes = True
        if goes:
            out.add(slot)
        elif (body.sum() > LARGE * unit and seen.any() and slot not in scene.lights and not ground(slot) and not outfit.grown(slot)
              and lies(body, under, ON) and lies(body, near, LIES)):
            lying.add(slot)
    out |= (far_side := _far_side(pieces, figure['slots'] | theirs, carried - grips | clothes.old, out, found.get('held', none)))
    carried |= far_side
    # (a piece of what the room has elsewhere too, a tuft of grass, is the room's, though it grows before her)
    stay = {outfit.thing(piece.slot) for piece in pieces} - {''}
    stay &= {outfit.thing(piece.slot) for piece in pieces if piece.slot not in figure['slots'] | clothes.old | out | lying}
    out |= {slot for slot in lying if outfit.thing(slot) not in stay}
    fingers = np.any([hand] + [part for one in hands for _, part in one], axis=0)
    for name, being in beings.items():
        seen = np.any([held & False] + [piece.whole(piece.seen > .5) for piece in pieces if piece.slot in being], axis=0)
        if lies(seen, held, .5):
            out |= being
        for one in _each(being, name):       # (the plush she hugs, the cat on her lap under her hand)
            body = np.any([held & False] + [piece.body() for piece in pieces if piece.slot in one], axis=0)
            if lies(body, under, IN_ARMS) and (body & fingers).sum() > outfit.SPECK:
                out |= one
    out |= _worn_yet(scene, figure, clothes, found, out)

    # a thing of several pieces goes or stays as one, as the most of it does
    bodies: dict[str, np.ndarray] = {}
    for piece in pieces:
        slot = piece.slot
        if (slot in clothes.old or slot not in figure['slots'] | theirs | scene.lights) and not ground(slot) \
                and 'shadow' not in slot.lower() and not outfit.grown(slot):
            bodies[slot] = bodies.get(slot, False) | piece.body()
    area = {slot: int(body.sum()) for slot, body in bodies.items()}
    for one in outfit.touching(bodies):
        taken = one & (clothes.old | out)
        if taken and one - clothes.old:
            # (what is hers by its name goes whole when any of it goes: the other half of what she wraps herself in, her bag)
            # (her hand round the knob of a lever does not take the desk it stands on)
            held_one = one & (carried - grips) or one & grips and sum(area[slot] for slot in one) <= GRIPPED * unit
            goes = (held_one or any(map(outfit.of_her_things, taken))
                    or sum(area[slot] for slot in taken) >= .5 * sum(area[slot] for slot in one))
            out = out | one - clothes.old if goes else out - one

    old = np.any([held & False] + [body for slot, body in bodies.items()
                                   if slot in clothes.old or slot in out and outfit.limb_of_hers(slot)], axis=0)
    named, garments = ({name(slot) for slot in clothes.old | out} - {''} for name in (outfit.thing, outfit.garment))
    # (of a thing of hers there are pieces that touch none of the others: the third lace of her skirt, the other fingers of a hand)
    sets = {outfit.of_her_things(slot) for slot in clothes.old | out} - {''}
    # (a bag goes with its straps, and all of her veil at once)
    strung = {word for one in clothes.old | out for word in pose._words(one)
              if outfit.VEILS.fullmatch(word) or outfit.sewn(one) and pose.CARRIED.fullmatch(word)}
    shod = {word for one in clothes.old for word in _footwear(one)}
    more = True
    while more:         # (a limb of hers on the room may go on from another one)
        more = False
        for piece in pieces:
            slot = piece.slot
            if slot in figure['slots'] or slot in clothes.old or slot in out or slot in theirs:
                continue
            body, goes = piece.body(), False
            if 'shadow' in slot.lower():       # (the shadow that is named for a thing goes with it)
                name = ' '.join(word for word in outfit.thing(slot).split() if word != 'shadow')
                goes = name in named and lies(body, about, .5)
            # (the end of her scarf that flies behind her, the other side of her coat)
            elif outfit.garment(slot) in garments:
                goes = True
            # (her jacket round her, her armour mounted on her, though no mask knows it for a garment)
            elif any(map(outfit.HERS_BY_NAME.fullmatch, pose._words(slot))) and (grow(body, 2) & old).any():
                goes, old, more = True, old | body, True
            # (her limb, though a bone of the room carries it)
            elif outfit.limb_of_hers(slot) and (grow(body, 2) & old).any() and lies(body, hers, SOME):
                goes, old, more = True, old | body, True
            # (her shoe lies apart from her: one of a side, or the other of a pair she wears)
            elif (kind := _footwear(slot)) and (pose._side(slot) or kind & shod):
                goes = True
            elif outfit.of_her_things(slot) in sets or strung & set(pose._words(slot)):
                goes = lies(body, about, NEARBY)
            if goes:
                out.add(slot)
    if bones:
        out |= _rides_her(pieces, figure, clothes.old, out, old, bones)
        out |= _cast_by(pieces, {slot: line[0] for slot, line in bones.items()}, out)
    out |= _under_her_hat(pieces, figure['slots'] | clothes.old, getattr(clothes, 'groups', {}).get('headwear', ()))
    figure['carried'] = carried
    return sorted(out - _under_a_pane(pieces, figure, scene.lights))


def _dress_of(scene: Scene, slots: set[str], garments: np.ndarray) -> set[str]:
    """Those of the `slots` of a being beside her (`limb.creatures`) that are her clothes: named for no part of a being, and for the
    most part in a mask of what she wears, as the folds of her apron that a rig hangs on the bones of the cats that lie in it."""
    other = {slot for slot in slots if not any(A_FACE.fullmatch(word) or A_BODY.fullmatch(word) for word in pose._words(slot))}
    return outfit.mostly_in(scene, other, garments, CAST)


def _each(slots: set[str], name: str) -> list[set[str]]:
    """The slots of the beings of one `name`, one by one: what comes before the name tells them apart, but for a side."""
    out: dict[tuple, set[str]] = {}
    for slot in slots:
        words = pose._words(slot)
        out.setdefault(tuple(word for word in words[:words.index(name) + 1] if word not in pose.SIDE_WORDS), set()).add(slot)
    return list(out.values())


def _far_side(pieces: list, hers: set[str], carried: set[str], out: set[str], held: np.ndarray) -> set[str]:
    """The pieces of what she holds that do not tell by themselves, the far wing of a plush toy of which little shows, the canopy
    of a parasol far above the hand on its stick: what does show of them lies in the mask of what she holds, they have the first
    word of the name of a piece of it that she has or loses, and they touch that, or another such.

    Args:
        hers: The slots that are told of elsewhere.
        carried: Those she holds or loses anyway; only such of them count as lie in the mask themselves.
    """
    named = lambda slot: next((word for word in outfit.thing(slot).split() if word not in pose.SIDE_WORDS), '')
    have, left = [], []
    for piece in pieces:
        slot = piece.slot
        if not named(slot) or 'shadow' in slot.lower():
            continue
        show = piece.whole(piece.seen > .5)
        if show.sum() <= outfit.LEAST // 2 or (show & held).sum() <= HELD * show.sum():
            continue
        if slot in carried:
            have.append((named(slot), grow(piece.body(), 2)))
        elif slot not in hers | out:
            left.append((slot, piece.body()))
    found, more = set(), True
    while more:
        more = False
        for slot, body in left:
            if slot not in found and any(name == named(slot) and (near & body).any() for name, near in have):
                found.add(slot)
                have.append((named(slot), grow(body, 2)))
                more = True
    return found


def lines(rig: dict) -> dict[str, tuple]:
    """The bones each slot of a `rig` hangs on, by their numbers: its own first and the root last."""
    number = {bone['name']: i for i, bone in enumerate(rig['bones'])}
    parents = [number.get(bone.get('parent'), bone.get('parent')) for bone in rig['bones']]

    def up(bone) -> tuple:
        out = [number.get(bone, bone)]
        while parents[out[-1]] is not None:
            out.append(parents[out[-1]])
        return tuple(out)
    # (the room's own skeletons are one picture behind the rig: of its bones that has the root alone)
    return {BEHIND: (0,)} | {slot['name']: up(slot['bone']) for slot in rig['slots']}


def of_the_room_by_bones(rig: dict, figure: set[str], hers: dict[str, float] | None) -> set[str]:
    """The pieces that are the room's by the bones they hang on, though the picture may lay them on her: a billboard behind her,
    dolls on a shelf, a mobile over the bed. Such a piece is by no name of its own hers, and no bone of hers leads from it to where
    its line meets that of her pieces, and none of an arm or a hand is anywhere on it. Below that meeting a bone carries what of
    the room stays or is named for the room, or else there the room hangs as well. A shadow is not told by this.

    Args:
        figure: The slots counted as hers, what goes with her old pose among them: all others are the room's.
        hers: Which share of each piece lies on her (`limb.on_her`); with none, the picture tells of no room and none is told.
    """
    if not hers:
        return set()
    names = [bone['name'] for bone in rig['bones']]
    hangs = lines(rig)
    cast = {slot for slot in hangs if _of_a_shadow(slot)}
    named = {slot for slot in hangs if _hers_by_name(slot)}
    mine = figure & named - cast
    there = {slot for slot in set(hangs) - figure - named - cast if hers.get(slot, 1) < ELSEWHERE}
    meets = {bone for slot in mine for bone in hangs.get(slot, ())}
    carries = {bone for slot in there for bone in hangs[slot]}
    only_hers = {hangs[slot][0] for slot in mine if slot in hangs} - {hangs[slot][0] for slot in there}
    own = [any(kind.fullmatch(word) for word in pose._words(name)
               for kind in (HER_BONE, pose.ARM_PART, pose.LEG_PART, pose.ARM_JOINT, pose.TRUNK_PART, pose.GROWN, pose.LOCK))
           for name in names]
    arms = [any(map(pose.ARM_PART.fullmatch, pose._words(name))) for name in names]
    rooms = [any(pose.GROUND.fullmatch(word) or outfit.FURNITURE.fullmatch(word) for word in pose._words(name)) for name in names]
    out = set()
    for slot in set(hangs) - named - cast - {BEHIND}:
        line = hangs[slot]
        meet = next((i for i, bone in enumerate(line) if bone in meets), len(line) - 1)
        below, shared = line[:meet], line[meet]
        # (what hangs on her arm or hand, however far down the line, she holds)
        if any(own[bone] for bone in below) or any(arms[bone] for bone in line):
            continue
        if any(bone in carries or rooms[bone] for bone in below) or not (own[shared] or shared in only_hers) and shared in carries:
            out.add(slot)
    return out


def leave_to_the_room(rig: dict, figure: dict, parts: dict, gone: list[str], given: dict) -> list[str]:
    """Takes from her figure, her parts and what goes with her (`gone`) what is the room's by its bones (`of_the_room_by_bones`), but
    what she holds or wears as the eye and the segmenter have it. Later steps are told of it in ``listed`` of what `given` keeps.

    Returns:
        `gone` without it.
    """
    taken = figure['slots'] | set(gone)
    listed = given['listed'] or {}
    held = figure.get('carried', set()) | parts['arm_L']['held'] | parts['arm_R']['held']
    kept = held.union(given['headwear'], given['hands'], given['props'], listed.get('hers', ()))
    room = of_the_room_by_bones(rig, taken, given['hers']) & taken - kept
    # (a cat on her lap goes as a whole: its eyes and paws are taken for hers by their names, and its head does not stay without them)
    beasts = {word for slot in taken - room if _hers_by_name(slot) for word in pose._words(slot) if pose.ANIMAL.fullmatch(word)}
    room -= {slot for slot in room if beasts & set(pose._words(slot))}
    if room:
        given['listed'] = listed | {'not_hers': sorted({*listed.get('not_hers', ()), *room})}
        given['front'] = sorted(set(given['front']) - room)
        figure['head_slots'] = figure['head_slots'] - room
        for one in (figure, *parts.values()):
            one['slots'] = one['slots'] - room
    return sorted(set(gone) - room)


def _hers_by_name(slot: str) -> bool:
    """Whether a name says that a piece is of her, of what she wears or of what she carries, wherever the rig hangs it."""
    kinds = (pose.TRUNK_PART, pose.CARRIED, TRINKET, outfit.RINGS, outfit.HEADGEAR, outfit.ON_HER_ANYWHERE)
    return (pose._label(slot) != 'prop' or _of_her(slot) or outfit.sewn(slot) or outfit.strapped(slot)
            or any(kind.fullmatch(word) for word in pose._words(slot) for kind in kinds))


def _of_a_shadow(slot: str) -> bool:
    """Whether a name is that of a shadow or a shade, also cut short."""
    return 'shadow' in slot.lower() or any(word.endswith('shade') or word == 'sha' for word in pose._words(slot))


def _rides_her(pieces: list, figure: dict, old: set[str], out: set[str], clothes: np.ndarray, bones: dict[str, tuple]) -> set[str]:
    """A weapon, a bag or a trinket that the rig counts to the room though it moves with her: it lies on her old clothes, and the
    nearest bone it has in common with them carries nothing of the room. The rifle she holds under her arm, the clasp at her neck.
    One that leans on a wall has no such bone."""
    worn_on = lambda slot: pose._label(slot) == 'weapon' or any(
        pose.CARRIED.fullmatch(word) or TRINKET.fullmatch(word) or outfit.RINGS.fullmatch(word) for word in pose._words(slot))
    hers = figure['slots'] | old | out
    slots = {piece.slot for piece in pieces}
    on = set().union(*(bones[slot] for slot in slots & old)) if old else set()
    may = {piece.slot for piece in pieces if piece.slot not in hers and worn_on(piece.slot)
           and (grow(piece.body(), 2) & clothes).any()}
    goes = set()
    for slot in may:
        shared = next((bone for bone in bones[slot] if bone in on), None)
        rest = {other for other in slots - hers if shared in bones[other] and 'shadow' not in other.lower() and not worn_on(other)}
        if shared is not None and not rest:
            goes.add(slot)
    return goes


def _under_her_hat(pieces: list, hers: set[str], headwear) -> set[str]:
    """What the rig counts to the room though it is named for headwear and lies under what she takes off her head: the inside of
    her cap. A hat that hangs on a wall lies under none."""
    worn = [piece.body() for piece in pieces if piece.slot in headwear]
    if not worn:
        return set()
    worn = np.any(worn, axis=0)
    return {piece.slot for piece in pieces
            if piece.slot not in hers and any(map(outfit.HEADGEAR.fullmatch, pose._words(piece.slot)))
            and (body := piece.body()).any() and (body & worn).sum() > .5 * body.sum()}


def _cast_by(pieces: list, bones: dict[str, object], out: set[str]) -> set[str]:
    """The shadows on a bone that carries nothing besides them but what goes: the one her shovel casts in the water, however far
    from her it lies.

    Args:
        bones: The bone of each slot.
    """
    on: dict = {}
    for piece in pieces:
        on.setdefault(bones[piece.slot], set()).add(piece.slot)
    shadows = lambda slots: {slot for slot in slots if 'shadow' in slot.lower()}
    return set().union(*(shadows(slots) for slots in on.values() if slots - shadows(slots) and slots - shadows(slots) <= out))


def _under_a_pane(pieces: list, figure: dict, lights: set[str]) -> set[str]:
    """The pieces of the room that lie behind a pane of it, a layer named for the room that is drawn over them: her reflection in
    a window. Seen faintly through that, it stays whole."""
    named = of_the_room({piece.slot for piece in pieces} - figure['slots'] - lights)
    over, under, all_of_it = np.zeros(pieces[0].shape if pieces else 0, bool), {}, {}
    for piece in reversed(pieces):
        body = piece.body()
        if piece.slot in named:
            over |= body
        else:
            under[piece.slot] = under.get(piece.slot, 0) + int((body & over).sum())
            all_of_it[piece.slot] = all_of_it.get(piece.slot, 0) + int(body.sum())
    return {slot for slot, size in all_of_it.items() if size and under[slot] > PANED * size
            and slot not in figure['slots'] and 'shadow' not in slot.lower()}


def _seen_through(pieces: list, figure: dict, held: np.ndarray) -> list[np.ndarray]:
    """For each piece, where in its own part a thing of hers that she holds is drawn over it: the mask of that thing takes in what
    shows through its glass or between its spokes, as the houses behind an umbrella."""
    over, out = np.zeros(held.shape, bool), [None] * len(pieces)
    for i in range(len(pieces) - 1, -1, -1):
        piece = pieces[i]
        out[i] = over[piece.at].copy()
        seen = piece.whole(piece.seen > .05) if piece.slot in figure['slots'] and not pose._is_hand(piece.slot) else None
        if seen is not None and (seen & held).sum() > .5 * seen.sum():
            over |= piece.whole(piece.alpha > SHEER)
    return out


def _in_reach(pieces: list, figure: dict, found: dict[str, np.ndarray], held: np.ndarray) -> np.ndarray:
    """Those parts of the mask of what she holds that her hands touch: a segmenter finds every thing of that kind, a second cup
    on the counter, the roll of paper on the wall. All of it where no hand of hers is in sight."""
    hands = np.any([_found(found, HANDS, held.shape)] + [
        piece.whole(piece.seen > .5) for piece in pieces if piece.slot in figure['slots'] and pose._is_hand(piece.slot)], axis=0)
    if not hands.any():
        return held
    labels, _ = blobs(closed(held, 8))
    return held & among(labels, sorted(set(np.unique(labels[grow(hands, 4)])) - {0}))


def _footwear(slot: str) -> set[str]:
    """The words of a piece's name that say footwear, one for one or two; none for a thing of the room's ground."""
    words = pose._words(slot)
    if any(pose.GROUND.fullmatch(word) or pose.NO_LIMB.fullmatch(word) for word in words):
        return set()
    return {word.rstrip('s') for word in words if outfit.FOOTWEAR.fullmatch(word)}


def _worn_yet(scene: Scene, figure: dict, clothes: outfit.Wardrobe, found: dict[str, np.ndarray],
              gone: set[str] = frozenset()) -> set[str]:
    """What of her figure her clothes left on her though she wears it and it is no hair, as a bracelet on the hand at her cheek
    or a strap that goes round her neck: the rig would lay it back over the new clothes."""
    garments = _found(found, set(found) - set(HER_BODY) - {'held'}, scene.size) | _found(found, ('glove',), scene.size)
    head = figure.get('head_slots', set())
    may = {slot for slot in figure['slots'] - clothes.old - outfit.of_face(scene, head)
           if slot not in head or any(outfit.RINGS.fullmatch(word) or outfit.GARMENT.fullmatch(word) for word in pose._words(slot))}
    may = {slot for slot in may if not outfit.of_hair(slot) and not outfit.in_hair(slot)
           and not any(pose.GROWN.fullmatch(word) or word == 'head' for word in pose._words(slot))}
    taken = outfit.mostly_in(scene, may, garments, .5)
    # (the rest of her cape on her head, of which too little shows to tell: all of it goes or all of it stays)
    return taken | outfit.of_one_thing(scene, may & head, taken | gone)


def in_view(scene: Scene, moments: Moments, view, margin: int = 0) -> tuple[int, int, int, int]:
    """What the camera shows of the painted scene and a `margin` round it, px: left, top, right, bottom.

    Args:
        view: Its left, its right, its lower and its upper edge in the rig's own units, or None: all there is.
    """
    left, top, right, bottom = scene.painted()
    if view:
        (x0, y0), (x1, y1) = moments.pixels(np.array([[view[0], view[3]], [view[1], view[2]]], float), scene.everything)
        left, top = max(left, int(x0) - margin), max(top, int(y0) - margin)
        right, bottom = min(right, int(x1) + margin), min(bottom, int(y1) + margin)
    return left, top, right, bottom


def without(scene: Scene, moments: Moments, figure: dict, parts: dict, old: set[str]) -> set[str]:
    """The pieces that are none of the room: she and what goes with her `old` clothes and her old pose."""
    slots = [piece.slot for piece in scene.pieces((), scene.everything)]
    tail = tails.of_her(moments, outfit.bodily(moments, figure, parts), figure['head'])
    tail |= tails.hung_with(moments, sorted(tail), [slot for slot in slots if slot not in figure['slots']]) if tail else set()
    return set(figure['slots']) | old | tail | {slot for slot in slots if outfit.grown(slot)}


def shadow(rig: Path, still: Path, shown: Path, mask: Path, keep: Path | None = None) -> dict:
    """Has her old shadow painted out where the room's own paint shows it: ``room/`` in the folder `show` wrote, and ``broken`` in its
    ``show.json``, ask for that as well then.

    Args:
        mask: Where a segmenter saw a shadow on the floor in ``start.png``.
    """
    shown = Path(shown)
    given = json.loads((shown / 'show.json').read_text(encoding='utf-8'))
    before = Path(given['room']) if given.get('room') else None
    scene = Scene(rig, still, keep)
    scene = ground.laid(scene, before) if before else scene
    left, top, right, bottom = given['place']
    shade = np.zeros(scene.size, bool)
    seen = Image.open(mask).convert('L').resize((right - left, bottom - top), Image.BILINEAR)
    shade[top:bottom, left:right] = np.asarray(seen) > 127
    places, asked = ground.broken(scene, given['away'], before, shade), given['broken'] or {}
    if places.spot.sum() > max(ground.SMALL, ground.broken(scene, given['away'], before).spot.sum()):
        asked = ground.asked(scene, given['away'], places, shown / 'room') | {'shade': 'shade.png'}
        Image.fromarray(np.uint8(shade) * 255).save(shown / 'room' / 'shade.png')
        given['broken'] = asked
        (shown / 'show.json').write_text(json.dumps(given), encoding='utf-8')
    return {'broken': given['broken']}


def breaks(scene: Scene, moments: Moments, figure: dict, parts: dict, old: set[str], out: Path, room: Path | None = None,
           seen: np.ndarray | None = None, view=None) -> dict | None:
    """Where the room breaks off behind her (`ground.asked`): ``room/start.png`` and ``room/free.png`` in `out` are for a drawing of it
    without her. None when it is whole.

    Args:
        old: What goes with her old clothes and her old pose.
        room: The folder `room` wrote before: the scene has what it holds.
        seen: Where the room can come in sight at all, when not wherever she is.
        view: What the camera shows (`in_view`): nobody sees a break beyond it.
    """
    away = without(scene, moments, figure, parts, old)
    places = ground.broken(scene, away, room)
    left, top, right, bottom = in_view(scene, moments, view)
    if (places.spot if seen is None else places.spot & seen)[top:bottom, left:right].sum() <= ground.SMALL:
        return None
    return ground.asked(scene, away, places, out / 'room')


def room(rig: Path, still: Path, shown: Path, drawing: Path, out: Path, keep: Path | None = None) -> dict:
    """Writes what a drawing of the room without her has where the rig's breaks off (`ground.taken`), for the ``room`` of `show`, and
    says what is wrong with it and along how much of the breaks it still ``jumps``. One drawing does for all edits of a scene; what
    was finished before stays."""
    given = json.loads((Path(shown) / 'show.json').read_text(encoding='utf-8'))
    asked, before = given['broken'], Path(given['room']) if given.get('room') else None
    scene = Scene(rig, still, keep)
    scene = ground.laid(scene, before) if before else scene
    shade = np.asarray(Image.open(Path(shown) / 'room' / asked['shade'])) > 127 if asked.get('shade') else None
    places = ground.broken(scene, asked['away'], before, shade)
    drawn, blank = ground.painted(places, asked, drawing)
    said = {'wrong': [], 'blank': round(blank, 2), 'jumps': round(places.jumps(drawn), 2)}
    if blank > ground.PAINTED:
        return said | {'wrong': ['a part of the room is not painted']}
    return said | ground.taken(scene, asked['away'], places, drawn, out, before)


def show(rig: Path, still: Path, looked: Path, masks: Path, out: Path, headwear=(), held=(), worn=(),
         keep: Path | None = None, joints: Path | None = None, view=None, room: Path | None = None) -> dict:
    """Writes ``start.png`` (the scene without the old clothes and what hangs over them, with her body as a plain form in their
    place, and her arms and legs as they are where they are bare and stay so), ``still.png`` (the scene as it is), ``free.png`` (how early each pixel of the first is let go, white from the
    first step, black never) and ``show.json``: which pieces are taken off, by what moves on its own,
    which are her hands and what they hold, which are left out of the picture (``front``), how much of each lies on her in
    the picture (``hers``), how her arms run (``pose``), the place in the still and the size to draw it at. Where the room breaks off
    behind the old clothes it says so in ``broken`` (`breaks`).

    Args:
        masks: The segmenter's masks of ``plain.png``: `look`'s words and the next three's.
        headwear, held, worn: What she wears on her head, what she holds and what she wears else, in words.
        joints: Her 17 joints in ``plain.png`` as a detector of people tells them, a JSON list of x, y and how sure each is.
        view: What the camera shows, in the rig's own units: its left, its right, its lower and its upper edge.
        room: The folder `room` wrote for this scene.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scene, moments, figure, parts, given, found, face = told(rig, still, looked, masks, headwear, held, worn, keep, joints, room)
    before, as_it_is = scene.picture(), scene
    scene, clothes, flat = _wardrobe(scene, moments, figure, parts, given)
    # (in the room without her there is nothing of her, though here only her clothes go: it is one drawing for both ways)
    every = outfit.wardrobe(as_it_is, figure, parts, given['headwear'], (), (), given['skin'], limbs=True)
    too = set(goes_too(as_it_is, figure, every, found, lines(moments.rig)))
    old = every.old | too - moments.listed.get('not_hers', set()) | set(given['front'])
    given['away'] = sorted(without(as_it_is, moments, figure, parts, old))
    given['broken'] = breaks(as_it_is, moments, figure, parts, old, out, room, clothes.worn & ~flat.body & ~clothes.stays, view)
    keep = outfit.features(scene, figure, face)
    place, free = outfit.room(scene, clothes, keep, outfit.crown(scene, moments, figure, face, keep, clothes.head))
    size, large = showing.drawn_at(place, outfit.DRAFT), showing.drawn_at(place, outfit.PIXELS)
    free = np.maximum(free, flat.body)
    as_image(showing.cut(flat.picture, place)).resize(large, Image.LANCZOS).save(out / 'start.png')
    as_image(showing.cut(before, place)).resize(size, Image.LANCZOS).save(out / 'still.png')
    let_go = np.asarray(Image.fromarray(showing.cut(free, place).astype(np.float32)).resize(size, Image.BILINEAR))
    kept = np.asarray(Image.fromarray(showing.cut(keep, place).astype(np.float32)).resize(size, Image.BILINEAR)) > .1
    _grey(placing.by_cells(let_go, kept)).resize(large, Image.NEAREST).save(out / 'free.png')
    return _write(out, 'show.json', given | {'groups': clothes.groups, 'pose': posture(scene, moments, parts, clothes),
                                             'place': list(place), 'size': list(size), 'words': list(WORDS), 'people': list(PEOPLE)})


def _joints(told: Path, picture: tuple[int, int], place: tuple[int, int, int, int]) -> list[list[float]]:
    """The joints a detector told in a picture of a place, in px of the still."""
    joints = np.array(json.loads(Path(told).read_text(encoding='utf-8')), float).reshape(-1, 3)
    joints[:, :2] = joints[:, :2] * [(place[2] - place[0]) / picture[0], (place[3] - place[1]) / picture[1]] + place[:2]
    return joints.round(2).tolist()


def posture(scene: Scene, moments: Moments, parts: dict, clothes: outfit.Wardrobe) -> list[dict]:
    """How each arm in sight runs, the one in front first: the way from her shoulder to the elbow and from there to the hand."""
    level = {name: np.median([n for n, a in enumerate(scene.attachments) if a['slot'] in parts[name]['slots']])
             for name in ('arm_L', 'arm_R') if showing.shown(scene, parts[name]['slots']).sum() > outfit.LEAST}
    lines, out = outfit.chains(moments, parts, clothes.hands), []
    for name in sorted(level, key=lambda name: -level[name]):
        if len(lines.get(name, ())) < 2:
            continue
        at = moments.pixels(np.array([moments.still['bones'][b][4:6] for b in lines[name]], float), scene.everything)
        # the elbow is where the bones between the shoulder and the wrist lie farthest off the line between the two
        chord = at[-1] - at[0]
        off = np.abs(chord[0] * (at[:, 1] - at[0, 1]) - chord[1] * (at[:, 0] - at[0, 0])) / max(np.hypot(*chord), 1e-6)
        bend = int(off.argmax()) if off.max() > .1 * np.hypot(*chord) else None
        runs = [chord] if bend is None else [at[bend] - at[0], at[-1] - at[bend]]
        out.append({'arm': name, 'runs': [_way(run) for run in runs]})
    return out


def _way(run: np.ndarray) -> str:
    across, down = float(run[0]), float(run[1])
    size = max(np.hypot(across, down), 1e-6)
    words = [('down' if down > 0 else 'up')] if abs(down) > .38 * size else []
    words += [('right' if across > 0 else 'left')] if abs(across) > .38 * size else []
    return ' and '.join(words)


def judge(rig: Path, still: Path, shown: Path, drawing: Path, masks: Path, out: Path, headwear=outfit.HATS,
          keep: Path | None = None, joints: Path | None = None) -> dict:
    """What a small drawing is worth. When nothing is wrong with it, writes ``start.png`` and ``free.png`` for the large
    one, ``new.png``, where that has to show the clothes, and ``judge.json``: its place and size.

    Args:
        headwear: The words for what she wears on her head now.
        joints: Her joints in the drawing, as `show` takes those of the still.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    given = json.loads((Path(shown) / 'show.json').read_text(encoding='utf-8'))
    scene, moments, figure, parts = _figure_of(rig, still, keep, given['hers'], room=given.get('room'), listed=given.get('listed'))
    rig_as_it_is = scene, moments, figure, parts
    (scene, clothes, flat), place = _wardrobe(*rig_as_it_is, given), tuple(given['place'])
    found = _masks(masks, place, scene.size)
    drawn = clothes.bare.copy()
    size = (place[2] - place[0], place[3] - place[1])
    let_go = Image.open(Path(shown) / 'free.png').resize(tuple(given['size']), Image.NEAREST)
    share = placing.drawn_where(np.asarray(let_go, np.float32) / 255, size, SPILL)
    drawn[place[1]:place[3], place[0]:place[2]] = showing.cut(flat.picture, place) * (1 - share) + np.asarray(
        _drawing(drawing, given).convert('RGB').resize(size, Image.LANCZOS), np.float32) * share
    said, wrong = {}, _astray(scene, moments, parts, clothes, flat, drawn, found)
    anew, hands = outfit.of_bare_arms(scene, clothes, given['props'], parts, flat.shapes, flat.thick, drawn), None
    if anew:
        hands = showing.shown(scene, anew)
        clothes = _wardrobe(*rig_as_it_is, given | {'anew': sorted(anew)})[1]
    drawn, found = outfit.cleared(clothes, drawn, found, headwear)
    waist, _ = _waist(scene, moments, figure, parts, clothes, given['wrist'])
    layers = outfit.taken_apart(scene, moments, clothes, parts, drawn, found, headwear)
    if (share := _share(scene, waist, layers, clothes)) is not None:
        said['waist'] = round(share, 2)
        if share < build.THIN:
            wrong.append('thinner than she is')
    if joints and given.get('joints'):
        said['build'] = build.shares(_joints(joints, tuple(given['size']), place), given['joints'], given['wrist'])
        if min(said['build'].get('shoulders', 1), said['build'].get('trunk', 1)) < build.SMALL:
            wrong.append('smaller than she is')
    face = found.get('face', clothes.stays & False)
    made, new = outfit.fitted(scene, clothes, drawn, place, found, outfit.features(scene, figure, face), headwear, hands)
    said['new'] = int(new.sum())
    if new.sum() < outfit.LEAST:
        wrong.append('nothing new')
    if (gone := outfit.gone_from(clothes, flat.bare, found, flat.thick)) > GONE:
        wrong.append('a part of her is gone')
    said['gone'] = round(gone, 2)
    arms = _found(found, outfit.LIMB_WORDS['arm'], scene.size)
    for name, line in _in_sight(scene, moments, parts, clothes).items():
        along = float((line & grow(arms, max(1, round(WIDE * flat.thick)))).sum() / line.sum())
        said[f'{name} on its bones'] = round(along, 2)
        if along < ALONG:
            wrong.append(f'{name} runs elsewhere')
    report = {'wrong': wrong, 'said': said, 'joints': given.get('joints'), 'anew': sorted(anew), 'room': given.get('room')} | {
        k: given[k] for k in ('headwear', 'hands', 'props', 'front', 'hers', 'wrist', 'skin', 'tone')} | {'listed': given.get('listed')}
    if not wrong:
        made.start.save(out / 'start.png')
        _grey(made.weights).save(out / 'free.png')
        _grey(showing.cut(new, made.place).astype(np.float32)).resize(made.size, Image.NEAREST).save(out / 'new.png')
        report |= {'place': list(made.place), 'size': list(made.size)}
    return _write(out, 'judge.json', report)


def _waist(scene: Scene, moments: Moments, figure: dict, parts: dict, clothes: outfit.Wardrobe,
           wrist: float) -> tuple[build.Waist | None, np.ndarray]:
    """Her waist, and where the old clothes of her trunk lie that hang on her own bones and show it."""
    slots, none = set(clothes.groups.get('trunk', ())), np.zeros(scene.size, bool)
    if not slots:
        return None, none
    old = outfit.Cloth(scene, moments, slots, outfit.bodily(moments, figure, parts, clothes.hands)).old
    body = np.any([none] + [piece.body() for piece, _, hang in old if hang.mean() >= build.HERS], axis=0)
    return build.waist(build.axis(moments, figure, slots, scene.everything), body, wrist), body


def _share(scene: Scene, waist: build.Waist | None, layers: list[outfit.Layer], clothes: outfit.Wardrobe) -> float | None:
    """How wide a drawing has her waist against what it is; none when that cannot be told."""
    trunk = next((layer for layer in layers if layer.name == 'trunk'), None)
    if waist is None or trunk is None:
        return None
    # what lies over it: an arm in front, her hands and what else stayed, but not her hair down her back
    pieces = scene.pieces(clothes.old, scene.everything)
    height = np.float32([-1] + [piece.index for piece in pieces])[owners(pieces) + 1]
    over = [layer.mask for layer in layers if layer.level > trunk.level]
    return waist.share(trunk.mask, np.any(over + [clothes.stays & (height > trunk.level)], axis=0))


def _astray(scene: Scene, moments: Moments, parts: dict, clothes: outfit.Wardrobe, flat: form.Form, drawn: np.ndarray,
            found: dict[str, np.ndarray]) -> list[str]:
    """What is wrong with the way a drawing joins her limbs to her hands and her feet."""
    lines, pieces, out = outfit.chains(moments, parts, clothes.hands), scene.pieces((), scene.everything), []
    for kind, words in outfit.LIMB_WORDS.items():
        limbs = {}
        for name, shape in flat.shapes.items():
            if name.startswith(kind) and len(lines.get(name, ())) > 1:
                joints = np.array([moments.still['bones'][b][4:6] for b in lines[name]], float)
                hand = np.any([shape & False] + [
                    piece.body() for piece in pieces if piece.slot in clothes.hands & parts[name]['slots']], axis=0)
                limbs[name] = joins.Limb(joins.finely(moments.pixels(joints, scene.everything)), shape & flat.body,
                                         flat.level[name], hand & ~clothes.wrists)
        out += [f"{name} runs into another one's hand"
                for name in joins.astray(drawn, limbs, _found(found, words, scene.size), flat.thick)]
    return out


def _in_sight(scene: Scene, moments: Moments, parts: dict, clothes: outfit.Wardrobe) -> dict[str, np.ndarray]:
    """The line of each arm's bones where the still shows that arm."""
    lines, out = outfit.chains(moments, parts, clothes.hands), {}
    for name in ('arm_L', 'arm_R'):
        if name in lines and name in clothes.groups:
            line = outfit.along(scene, moments, lines[name]) & grow(showing.shown(scene, parts[name]['slots']), 2)
            if line.sum() > SHORT:
                out[name] = line
    return out


def put(rig: Path, still: Path, judged: Path, drawing: Path, masks: Path, out: Path, headwear=outfit.HATS,
        keep: Path | None = None) -> dict:
    """Takes the large drawing apart and writes the plan (`plan.save`), ``still.png`` and ``put.json``: what is wrong with
    it (nothing when the list is empty) and the measures."""
    out, judged = Path(out), Path(judged)
    out.mkdir(parents=True, exist_ok=True)
    given = json.loads((judged / 'judge.json').read_text(encoding='utf-8'))
    if given['wrong']:
        raise PoseError(f"the small drawing was refused: {', '.join(given['wrong'])}")
    scene, moments, figure, parts = _figure_of(rig, still, keep, given['hers'], every=True, room=given.get('room'),
                                              listed=given.get('listed'))
    (bared, clothes, flat), place = _wardrobe(scene, moments, figure, parts, given), tuple(given['place'])
    found = _masks(masks, place, scene.size)
    whole = kept(placing.in_still(Image.open(judged / 'new.png'), place, scene.size), clothed(found, scene.size))
    if whole < KEPT:
        return _write(out, 'put.json', {'wrong': ['a piece of the clothes is gone'], 'kept': whole})
    made = placing.Large(place, tuple(given['size']), Image.open(judged / 'start.png'),
                         np.asarray(Image.open(judged / 'free.png'), np.float32) / 255)
    drawn = in_her_tone(placing.over(_drawing(drawing, given), made, clothes.bare), made, found, given)
    drawn, found = outfit.to_the_edge(drawn, scene.painted()), {w: outfit.to_the_edge(m, scene.painted()) for w, m in found.items()}
    if wrong := _astray(bared, moments, parts, clothes, flat, drawn, found):
        return _write(out, 'put.json', {'wrong': wrong, 'kept': whole})
    drawn, found = outfit.cleared(clothes, drawn, found, headwear)
    layers = outfit.taken_apart(bared, moments, clothes, parts, drawn, found, headwear)
    people = {w: found.get(w, np.zeros(scene.size, bool)) for w in PEOPLE}
    try:
        plan = outfit.dress(bared, moments, clothes, drawn, layers, people, figure, parts)
    except planning.NothingNew:
        return _write(out, 'put.json', {'wrong': ['nothing new']})
    if given.get('room'):
        plan.parts.extend(ground.sheets(scene, moments, Path(given['room'])))
    planning.save(plan, scene, moments, out)
    measures = checks.check(scene, moments, plan, plan.notes['drawn'], drawn_on=bared)
    wrong = []
    if measures['still']['share'] > UNLIKE:
        wrong.append('the still is not the drawing')
    if measures['empty']['pixels'] > EMPTY:
        wrong.append('a hole at ' + measures['empty']['at'])
    waist, _ = _waist(bared, moments, figure, parts, clothes, given['wrist'])
    share = _share(bared, waist, layers, clothes)
    if share is not None and share < build.THIN:
        wrong.append('thinner than she is')
    picture = checks.Player(scene, moments, plan, scene.everything).picture('still')
    behind = Image.new('RGBA', picture.size, (int(GREY),) * 3 + (255,))
    behind.alpha_composite(picture)
    behind.convert('RGB').save(out / 'still.png')
    return _write(out, 'put.json', {'layers': [layer.name for layer in layers], 'wrong': wrong, 'kept': whole, 'waist': share,
                                    'measures': measures})
