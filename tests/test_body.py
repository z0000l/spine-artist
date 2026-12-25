"""Where a drawing has her: the gaps in her that no mask has, and what only looks like one. Each on a picture made for it."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('cv2')
from spine_artist.repose import body, limbs  # noqa: E402
from spine_artist.repose.masks import closed, grow, soft, wear  # noqa: E402

SIZE = (130, 170)
NONE = np.zeros(SIZE, bool)
WALL, STEP, SKIN, CLOTH, INK = (176, 160, 168), (46, 43, 43), (206, 178, 170), (40, 44, 66), (14, 12, 16)


def box(left, top, right, bottom):
    mask = NONE.copy()
    mask[top:bottom, left:right] = True
    return mask


def level(colour):
    return np.full(SIZE + (3,), colour, np.float32)


def drawn_on(room, *shapes):
    """A room with things before it, one line round all that touch."""
    out, every = room.copy(), np.any([mask for mask, _ in shapes], axis=0)
    for mask, paint in shapes:
        out[mask] = paint
    out[every & ~wear(every, 2)] = INK
    return soft(out, .5)


PALM, FINGERS = box(40, 70, 104, 112), [box(x, 20, x + 14, 74) for x in (40, 65, 90)]
HAND = PALM | np.any(FINGERS, axis=0)
WHOLE = closed(HAND, 7)         # (a mask closes the gaps)
GAPS = WHOLE & ~HAND


def told_apart(drawn, room, hers=WHOLE, limb=HAND, cloth=NONE, shut=None):
    return hers & ~body.between(drawn, room, hers, limb, cloth, limb | cloth, limb & HAND, shut)


def test_where_the_line_round_a_finger_is_pale_the_room_beside_it_does_not_run_into_the_finger():
    dusk, broken = (160, 140, 160), box(48, 42, 58, 54)
    drawn = drawn_on(level(dusk), (HAND, (232, 190, 172)))
    drawn[broken & (drawn.mean(-1) < 145)] = (165, 130, 135)        # there the line is hardly darker than the dusk beside it
    hers = told_apart(drawn, level(dusk), hers=HAND | WHOLE & box(0, 44, 200, 200))
    assert (wear(HAND, 2) & ~hers).sum() < 5 and not hers[wear(GAPS, 1)].any()


def test_a_finger_that_lies_slantwise_over_the_edge_of_her_hair_is_whole_up_to_where_that_ends():
    rows, cols = np.mgrid[:HAND.shape[0], :HAND.shape[1]]
    finger, hair = box(90, 40, 110, 160), cols < 90 + (160 - rows) * .1
    room = np.where(hair[..., None], (232, 245, 195), (120, 140, 160)).astype(np.float32)
    told = body.found(drawn_on(room, (finger, SKIN)), {'hand': finger, 'finger': finger, 'girl': finger}, SimpleNamespace(bare=room, skin=SKIN), hair, NONE)
    assert told.hers[finger].mean() > .98


def test_a_finger_tip_on_her_cheek_is_her_hand_by_the_line_round_it_and_not_by_its_colour():
    finger, cheek, mouth = box(90, 40, 110, 160), box(0, 0, 170, 90), box(60, 50, 80, 53)
    room = level(WALL)
    room[cheek], room[mouth] = SKIN, INK
    masks = {'hand': finger, 'finger': finger, 'girl': finger, 'face': cheek}
    told = body.found(drawn_on(room, (finger, SKIN)), masks, SimpleNamespace(bare=room, skin=SKIN), cheek, NONE)
    assert told.hers[finger].mean() > .98 and not told.hers[grow(mouth, 4)].any()
    pale = drawn_on(room, (finger & ~cheek, SKIN))        # (what a mask alone has there is her face)
    assert not body.found(pale, masks, SimpleNamespace(bare=room, skin=SKIN), cheek, NONE).hers[box(90, 40, 110, 80)].any()


def test_a_finger_begins_as_far_from_the_room_as_the_line_round_it_does_also_where_that_is_broken():
    room, broken = box(20, 20, 50, 60), box(60, 38, 63, 42)
    out = body._from_the_line_on(box(60, 20, 63, 60) & ~broken, room)
    assert out[box(60, 20, 66, 60)].all() and not out[box(20, 20, 59, 60)].any()
    assert not body._from_the_line_on(NONE, room).any()


@pytest.mark.parametrize('light', [1, .6], ids=['in the light', 'in her shade'])
def test_what_shows_between_two_fingers_is_the_room(light):
    room, drawn = level(WALL), drawn_on(level(WALL), (HAND, SKIN))
    drawn[wear(GAPS, 1)] *= light
    hers = told_apart(drawn, room)
    assert not hers[wear(GAPS, 1)].any()
    assert hers[wear(HAND, 1)].all(), 'and her fingers are hers, with the line round them'


@pytest.mark.parametrize('paint, hers', [((44, 62, 104), True), (np.array(WALL) * .6, False)], ids=['her trousers', 'the wall in her shade'])
def test_between_two_fingers_of_a_hand_on_her_knee_her_trousers_show_and_stay_hers(paint, hers):
    knee = box(0, 112, 170, 130)        # what of them the hand does not hide
    drawn = drawn_on(level(WALL), (HAND, SKIN), (knee, (44, 62, 104)))
    drawn[wear(GAPS, 1)] = paint
    told = told_apart(drawn, level(WALL), WHOLE | knee, cloth=knee)
    assert told[wear(GAPS, 2)].all() if hers else not told[wear(GAPS, 2)].any()


def test_a_palm_that_looks_like_the_wall_behind_it_is_no_gap():
    room = level(WALL)
    room[box(0, 80, 170, 100)] = np.array(SKIN) - 3         # a stair as light as her skin
    hers = told_apart(drawn_on(room, (HAND, SKIN)), room)
    assert hers[wear(HAND, 1)].all()
    assert not hers[wear(GAPS, 1)].any()


def test_before_a_room_as_dark_as_ink_a_finger_keeps_its_line():
    room = level(STEP)
    hers = told_apart(drawn_on(room, (HAND, SKIN)), room)
    assert hers[HAND].mean() > .99, 'the line is as good as black, the stair behind it nearly so'
    assert not hers[wear(GAPS, 1)].any()


KNEES = box(20, 20, 150, 110)
SPACE = box(70, 40, 100, 90)


@pytest.mark.parametrize('paint, hers', [(np.array(WALL) * .5, False), ((170, 40, 40), True), (np.array(CLOTH) + 14, True)],
                         ids=['the wall in her shade', 'a red patch', 'a seat of the same cloth'])
def test_a_hole_no_mask_has_is_hers_unless_the_room_shows_there_be_it_in_her_shade(paint, hers):
    room, cloth = level(WALL), KNEES & ~SPACE
    drawn = drawn_on(room, (cloth, CLOTH))
    drawn[wear(SPACE, 1)] = paint
    left = told_apart(soft(drawn, .5), room, KNEES, NONE, cloth, SPACE)
    assert left[wear(SPACE, 3)].all() if hers else not left[wear(SPACE, 3)].any()
    assert left[wear(cloth, 1)].all() and left[cloth & grow(SPACE, 1)].mean() > .9, 'the line round it is hers'


def test_a_white_shoe_in_warm_light_is_no_bare_foot():
    room, shoe = level(STEP), box(40, 40, 110, 90)
    drawn = drawn_on(room, (shoe, (232, 214, 204)))
    drawn[wear(shoe, 2) & (np.arange(SIZE[1]) > 80)] = (190, 180, 186)       # its side in the shade
    lace = box(60, 55, 74, 75)      # (no skin, with a line round it: between two bare toes that would be the room or the floor)
    drawn[grow(lace, 2)], drawn[lace] = INK, (150, 150, 190)
    clothes = SimpleNamespace(bare=room, skin=np.array(SKIN, np.float32))
    hers = body.found(soft(drawn, .5), {'girl': shoe, 'foot': shoe, 'shoe': shoe}, clothes, NONE, shoe).hers
    assert hers[wear(shoe, 1)].all()


def test_a_finger_that_lies_pale_beside_her_dark_hair_is_hers_across_the_line_between_it_and_the_next(monkeypatch):
    hair, girl = box(0, 0, 70, 130), box(20, 30, 170, 130)
    hand = box(60, 40, 150, 120)
    room = level(WALL)
    room[hair] = (80, 75, 125)
    drawn = room.copy()
    drawn[girl & ~hair], drawn[hand], drawn[box(40, 40, 60, 100)] = CLOTH, SKIN, (150, 140, 170)       # (that finger is half hair, by its paint)
    drawn[box(60, 40, 63, 104)] = INK
    drawn = soft(drawn, .5)
    fingers = hand | box(40, 40, 60, 100)
    clothes, masks = SimpleNamespace(bare=room, skin=list(SKIN)), {'girl': girl, 'hand': fingers, 'finger': fingers, 'shirt': girl & ~hair & ~hand}
    # (brought to the drawing's lines her mask may end at the one between the two fingers, and give the pale one to her hair)
    lines = body.outfit.to_the_lines
    monkeypatch.setattr(body.outfit, 'to_the_lines', lambda *a: lines(*a) & ~box(40, 40, 60, 100))
    hers = body.found(drawn, masks, clothes, NONE, box(100, 60, 160, 130)).hers
    assert hers[box(44, 44, 58, 96)].mean() > .95 and not hers[box(0, 0, 18, 130)].any()


@pytest.mark.parametrize('shown', [False, True], ids=['not drawn', 'drawn'])
def test_a_thin_strip_of_the_rigs_hair_across_her_new_hand_lies_under_it_when_the_drawing_has_none_there(shown):
    """The rim of a lock that lay under other hair: it shows when that is gone, and would run across her hand as a line."""
    strip = box(40, 88, 104, 90)
    room, drawn = level(WALL), drawn_on(level(WALL), (HAND, SKIN))
    room[strip] = CLOTH
    if shown:
        drawn[strip] = CLOTH
    told = body.found(drawn, {'hand': HAND, 'girl': HAND}, SimpleNamespace(bare=room, skin=SKIN), strip, NONE)
    inside = wear(HAND, 3) & strip
    assert told.before[inside].all() != shown and told.hers[inside].all() != shown


@pytest.mark.parametrize('line', [False, True], ids=['its rim in the light', 'the sand beyond her outline'])
def test_what_no_line_parts_from_a_limb_is_hers_however_light(line):
    knee, rim = box(40, 50, 120, 110), box(60, 44, 100, 50)
    drawn = level((245, 214, 143))
    drawn[knee], drawn[rim] = SKIN, (252, 240, 222)
    if line:
        drawn[box(40, 50, 120, 53)] = INK
    assert body._unparted(drawn, knee, rim)[rim].all() != line


@pytest.mark.parametrize('paint, hers', [((150, 108, 108), True), ((232, 232, 232), False)], ids=['its shade', 'the sky'])
def test_the_crack_between_her_hand_and_the_thigh_it_lies_on_is_hers_unless_the_room_shows_there(paint, hers):
    sky, thigh, crack = level((250, 250, 250)), box(0, 120, 170, 130), box(46, 110, 98, 120)
    drawn = drawn_on(sky, (HAND, SKIN), (thigh, SKIN))
    drawn[crack] = INK
    drawn[wear(crack, 2)] = paint       # (with the outlines of the two on either side of it; the sky there lies in her shade)
    told = told_apart(drawn, sky, WHOLE | thigh | crack, HAND | thigh)
    assert told[wear(crack, 3)].all() if hers else not told[wear(crack, 3)].any()


def test_a_tree_that_a_leg_is_seen_to_go_on_as_is_none_of_hers():
    leg, tree = box(60, 60, 150, 90), box(30, 30, 62, 100)       # (the leg is the larger of the two)
    room = level(WALL)
    room[tree] = STEP
    drawn = drawn_on(room, (leg, SKIN))
    hers = body.found(drawn, {'girl': leg, 'leg': leg | tree}, SimpleNamespace(bare=room, skin=SKIN), NONE, box(100, 60, 150, 90)).hers
    assert hers[wear(leg, 2)].all() and not hers[box(30, 30, 50, 100)].any()


def test_the_rest_of_a_lit_line_along_her_edge_is_hers_with_the_line_outside_it_and_a_lit_stripe_of_the_room_near_her_is_not():
    room, rim, outline = level((90, 80, 110)), box(86, 10, 89, 120), box(89, 10, 91, 120)
    stripe = box(93, 10, 96, 120)       # (lit too, and as close to her, but she has nothing of it)
    drawn = room.copy()
    drawn[box(40, 10, 86, 120)], drawn[rim], drawn[outline], drawn[stripe] = CLOTH, (215, 215, 235), INK, (215, 215, 235)
    hers = box(40, 10, 86, 120) | box(40, 10, 91, 80)       # (her mask ends outside the line at her shoulder and inside it below)
    out = body.lit_edge(hers, drawn, room, ~NONE)
    assert out[box(86, 84, 91, 116)].all() and not (out & hers).any()
    assert not out[:, 92:].any()


ROOMY = (300, 340)      # (a thing in her hands has its size)


def wide(left, top, right, bottom):
    mask = np.zeros(ROOMY, bool)
    mask[top:bottom, left:right] = True
    return mask


def lined(room, *shapes):
    """A room with things before it, each with its own line round it."""
    out = room.copy()
    for mask, paint in shapes:
        out[mask], out[mask & ~wear(mask, 2)] = paint, INK
    return soft(out, .5)


def what_she_holds(drawn, room, *hands):
    every = np.any(hands, axis=0)
    return body.held(drawn, room, every, every, np.zeros(ROOMY, bool))


def test_a_stick_between_her_two_hands_is_hers():
    room, stick = np.full(ROOMY + (3,), WALL, np.float32), wide(80, 130, 260, 154)
    left, right = wide(60, 110, 100, 175), wide(240, 110, 280, 175)
    drawn = lined(room, (stick, CLOTH), (left, SKIN), (right, SKIN))
    out = what_she_holds(drawn, room, left, right)
    assert out[wear(stick & ~left & ~right, 2)].all()
    assert not out[~grow(stick, 3)].any()


def test_a_cloth_that_hangs_from_her_hand_is_hers():
    room, cloth = np.full(ROOMY + (3,), WALL, np.float32), wide(110, 100, 180, 220)
    hand = wide(100, 70, 160, 110)
    out = what_she_holds(lined(room, (cloth, (120, 140, 130)), (hand, SKIN)), room, hand)
    assert out[wear(cloth & ~hand, 3)].all()


def test_a_pillow_drawn_larger_behind_her_hand_is_the_rooms_and_the_stick_in_it_is_hers():
    room, pillow = np.full(ROOMY + (3,), WALL, np.float32), (90, 110, 70)
    room[wide(60, 60, 200, 200)] = pillow
    hand, stick = wide(225, 100, 265, 160), wide(245, 150, 269, 260)
    drawn = lined(np.full(ROOMY + (3,), WALL, np.float32), (wide(60, 60, 230, 200), pillow), (stick, CLOTH), (hand, SKIN))
    out = what_she_holds(drawn, room, hand)
    assert out[wear(stick & ~hand, 2)].all()
    assert not out[wide(60, 60, 222, 200)].any()


@pytest.mark.parametrize('two', [False, True], ids=['in one hand', 'in both'])
def test_a_thing_goes_with_the_arm_that_holds_it_and_is_stiff_between_two(two):
    hands = [wide(60, 110, 100, 175), wide(240, 110, 280, 175)]
    stick = wide(100, 130, 240 if two else 180, 154)
    every = hands[0] | hands[1]
    free = [(hand, np.zeros((4, 2)), ['a', 'b', 'c'], hand, wear(hand, 9)) for hand in hands]
    how = limbs.Resting([], list(free), [])
    limbs.holding(how, stick, every)
    if two:
        assert not how.free and len(how.hers) == 1 and how.hers[0][stick | every].all()
    else:
        assert len(how.free) == 2 and how.free[0][0][stick | hands[0]].all() and not how.hers
        assert (how.free[0][4] == (wear(hands[0], 9) | stick)).all(), 'it is stiff with her hand, which begins where it did'


def test_fingers_that_come_round_a_thing_she_holds_and_the_slit_beside_her_hand_belong_to_it():
    thing, palm, fingers, apart = box(60, 20, 90, 120), box(96, 50, 130, 90), box(48, 60, 60, 80), box(140, 100, 156, 116)
    off = thing | palm | fingers | apart | box(90, 56, 96, 80)
    got, slits = body.round_the_thing(off, thing, palm, palm | fingers | apart)
    assert got[fingers].all() and not got[grow(apart, 2)].any()
    assert slits[box(91, 62, 95, 74)].all() and not body.round_the_thing(off & ~box(90, 56, 96, 80), thing, palm, palm)[1].any()


@pytest.mark.parametrize('goes_on', [False, True], ids=['her lit rim', 'a bit of the room'])
def test_a_place_no_mask_has_whose_paint_goes_on_beyond_it_is_the_rooms(goes_on):
    """Between her legs in dark trousers, whose outline is too dark to be told as a line."""
    legs, place, gap = box(40, 40, 60, 110) | box(70, 40, 90, 110), box(60, 50, 70, 90), box(60, 20, 70, 130)
    drawn = level((245, 214, 143))
    drawn[legs], drawn[gap if goes_on else place] = (40, 60, 110), (200, 190, 240)
    assert body._unparted(drawn, legs, place, np.zeros_like(legs))[place].any() != goes_on
    assert body._unparted(drawn, legs, place, place)[place].all()


def test_a_strip_no_mask_has_that_she_only_lies_along_is_the_rooms():
    """The floor under her sleeve, which is as dark as its outline: that strip ends at the next line of the floor."""
    sleeve, strip = box(40, 40, 60, 110), box(60, 50, 70, 90)
    drawn = level((245, 214, 143))
    drawn[sleeve], drawn[strip] = (40, 60, 110), (200, 190, 240)
    assert not body._unparted(drawn, sleeve, strip, np.zeros_like(sleeve)).any() and body._unparted(drawn, sleeve, strip, strip)[strip].all()


@pytest.mark.parametrize('kind', ['her shade', 'the bare floor', 'a tray'])
def test_the_floor_beside_a_hand_that_leans_on_it_is_no_thing_she_holds(kind):
    """Her shade is deeper close to her; and the rig has the shadow of her old hair there, that the drawing has not."""
    floor, hand, place = np.full(ROOMY + (3,), (215, 215, 222), np.float32), wide(120, 100, 180, 200), wide(180, 100, 250, 200)
    hers = hand | wide(180, 70, 262, 100) | wide(180, 200, 262, 230) | wide(250, 100, 262, 170)     # (her arm, her side and her leg)
    room, drawn = floor.copy(), floor.copy()
    if kind == 'her shade':
        drawn[place] *= .44 + .12 * np.clip((np.mgrid[:300, :340][1] - 180) / 30, 0, 1)[place][:, None]
    elif kind == 'the bare floor':
        room[place] = (90, 86, 96)
    drawn = lined(drawn, *([(place, (150, 90, 60))] if kind == 'a tray' else []), (hers, SKIN))
    out = body.held(drawn, room, hers, hand, np.zeros(ROOMY, bool))
    assert out[wear(place, 4)].mean() > .9 if kind == 'a tray' else not out.any()
