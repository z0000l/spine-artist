"""The rules a drawing is taken apart by, each on a picture made for it. The way through all of them is in `test_repose`."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip('cv2')
from spine_artist.repose import binding, limb, matte, order, paint, plan, rest, scene  # noqa: E402
from spine_artist.repose.masks import grow, wear  # noqa: E402

INK, SKIN, SLEEVE, HAIR, WALL, DESK = (60, 40, 50), (250, 225, 210), (70, 90, 170), (235, 190, 90), (150, 175, 200), (170, 130, 100)
SIZE = (160, 200)


def box(x0, y0, x1, y1, size=SIZE):
    mask = np.zeros(size, bool)
    mask[y0:y1, x0:x1] = True
    return mask


def painted(picture, mask, colour, line=3):
    """The picture with a shape of level paint on it, outlined inside its edge."""
    out = picture.copy()
    out[mask] = colour
    if line:
        out[mask & ~wear(np.pad(mask, 4), line)[4:-4, 4:-4]] = INK
    return out


def stacked(*rows, size=SIZE):
    """Pieces from the back to the front: (draw index, mask, colour, width of the outline) each."""
    out, clear = [], np.ones(size, np.float32)
    for index, mask, colour, line in reversed(rows):
        cover = mask.astype(np.float32)
        paint_ = painted(np.zeros(size + (3,), np.float32), mask, colour, line) / 255
        out.append(scene.Piece(index, f'slot_{index}', (slice(0, size[0]), slice(0, size[1])),
                               np.dstack([paint_ * cover[..., None], cover]).astype(np.float32), cover * clear, size))
        clear *= 1 - cover
    return out[::-1]


def rested(drawn, pieces, old, part=None, hers=(), shadow=None):
    none = np.zeros(SIZE, bool)
    part = none if part is None else part
    return rest.rest(drawn, scene.flat(pieces), pieces, scene.owners(pieces), part,
                     np.zeros(SIZE, np.float32) if shadow is None else shadow, old, None, set(), set(hers))


# --- what is a shadow


def test_a_shadow_ends_on_the_ground_it_falls_on_and_a_flaps_shaded_side_is_none():
    part, dark = box(20, 20, 120, 60), box(20, 60, 120, 90)
    drawn = np.full(SIZE + (3,), 200., np.float32)
    drawn[part], drawn[dark] = SLEEVE, 140
    strength, own = dark * np.float32(.3), np.zeros(SIZE, int)
    cast = matte.fallen(strength, own, ~(part | dark), part, drawn)
    assert (cast[dark] > 0).all(), 'the desk goes on beside it'
    assert not matte.fallen(strength, own, np.zeros(SIZE, bool), part, drawn).any(), 'nothing of the desk beside it'
    lined = painted(drawn, box(20, 56, 120, 60), INK, 0)
    assert (matte.fallen(strength, own, np.zeros(SIZE, bool), part, lined)[dark] > 0).any(), 'a line between them'


# --- what the drawing shows where the old limb lay


def test_a_place_that_is_only_off_in_tone_gets_no_patch_and_one_with_a_new_line_does():
    pieces, old = stacked((0, box(0, 0, 200, 160), WALL, 0)), box(40, 40, 160, 120)
    drawn = scene.flat(pieces)
    drawn[old] += 24
    assert not rested(drawn, pieces, old).patches
    drawn[80:83, 60:140] = INK
    (piece, spot), = rested(drawn, pieces, old).patches
    assert piece == 0 and spot[78:85, 70:130].all()


def test_a_small_place_that_is_far_off_gets_a_patch_and_one_a_little_off_does_not():
    pieces, old, dot = stacked((0, box(0, 0, 200, 160), WALL, 0)), box(40, 40, 160, 120), box(100, 70, 106, 75)
    drawn = scene.flat(pieces)
    drawn[dot] += 34
    assert not rested(drawn, pieces, old).patches, 'the noise of the drawing'
    drawn[dot] = INK
    (_, spot), = rested(drawn, pieces, old).patches
    assert spot[dot].all() and spot.sum() < 200


def test_what_the_old_limb_hid_of_the_figure_is_the_drawings_as_a_whole():
    """Unfinished paint of which the drawing kept the half by chance: beside the other half that is a quilt."""
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (1, box(20, 20, 180, 140), HAIR, 0))
    old, left, right = box(50, 50, 150, 110), box(50, 50, 100, 110), box(100, 50, 150, 110)
    drawn = scene.flat(pieces)
    drawn[left] -= 45
    drawn[right] -= 10
    (piece, spot), = rested(drawn, pieces, old, hers=(1,)).patches
    assert piece == 1 and spot[left | right].all() and not spot[~grow(old, rest.REACH)].any()
    (_, spot), = rested(drawn, pieces, old).patches
    assert spot[left].all() and spot[right].mean() < .2, 'the room is finished paint'


def test_a_strands_tip_and_its_edge_go_and_a_small_hole_in_it_does_not():
    strand, tip, hole = box(90, 0, 110, 120), box(90, 105, 110, 120), box(93, 50, 107, 60)
    edge = box(90, 75, 92, 90)
    goes = tip | hole | edge
    assert (rest._ends(goes, strand & ~goes) == tip | edge).all()


def test_what_goes_at_one_place_goes_there_from_every_piece():
    """Three strands of which the drawing takes 50 px each: too little to take from one of them, and one place all the same."""
    strands = [box(60 + 10 * n, 20, 70 + 10 * n, 140) for n in range(3)]
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), *((n + 1, strand, HAIR, 0) for n, strand in enumerate(strands)))
    gap = box(60, 70, 90, 77)
    drawn = scene.flat(pieces)
    drawn[gap] = WALL
    left = rested(drawn, pieces, box(40, 50, 120, 100), hers=(1, 2, 3))
    assert set(left.away) == {1, 2, 3}
    for n, strand in enumerate(strands):
        assert (left.away[n + 1][gap & strand] == 1).mean() >= .6 and not left.away[n + 1][~box(56, 66, 94, 81)].any()
    assert not rested(drawn, pieces, box(40, 50, 120, 100)).away, 'the room keeps its things'


def test_a_shadow_on_white_cloth_has_the_tint_it_was_drawn_in():
    ground, dark = np.full(SIZE + (3,), 240., np.float32), box(40, 40, 120, 120)
    drawn = ground.copy()
    drawn[dark] *= np.float32((.8, .75, .95))
    strength = dark * np.float32(.17)
    tint, cover = paint.tinted(strength, drawn, ground)
    sheet = paint.shadow_sheet(cover, np.zeros(SIZE, bool), tint).astype(np.float32)
    there, alpha = box(50, 50, 110, 110), sheet[..., 3:] / 255
    assert np.abs((ground * (1 - alpha) + sheet[..., :3] * alpha - drawn)[there]).max() < 5


def test_a_patch_has_no_paint_but_its_own_and_leaves_no_edge_on_the_part():
    patch, part, none = box(40, 40, 100, 100), box(100, 30, 160, 110), np.zeros(SIZE, bool)
    drawn = painted(np.full(SIZE + (3,), DESK, np.float32), part, SLEEVE)
    drawn[30:110, 98:100] = (110, 85, 75)     # where the drawing mixed the part's outline into the desk
    beside = grow(part, 2) & ~part
    sheet, _ = paint.patch_sheet(drawn, patch, none, part, part, beside)
    shown = sheet[..., 3] > 0
    assert (shown & part).any() and np.abs(sheet[..., :3].astype(float) - DESK)[shown & (patch | part)].max() < 8
    alone, _ = paint.patch_sheet(drawn, patch, none, none, part, beside)
    assert not alone[..., 3][part].any(), 'a pale line on the sheet of the part that lies below it'
    assert not alone[..., 3][beside & ~patch].any(), 'nor on what else lies beside the part'


def test_a_hole_and_a_nick_in_a_part_are_filled_and_the_gap_between_two_fingers_is_not():
    hand, hole, gap = box(40, 40, 120, 120), box(60, 60, 66, 70), box(90, 60, 96, 70)
    part = hand & ~hole & ~gap
    part[80:82, 40:60] = False
    seen = np.full(SIZE + (3,), WALL, np.float32)
    drawn = seen + 10 * (hand & ~gap)[..., None]
    assert (matte.whole(part, drawn, seen) == (hand & ~gap)).all()


def test_a_patch_goes_on_along_a_line_the_drawing_moved_until_it_is_the_rigs_again():
    everywhere, own = np.ones(SIZE, bool), np.full(SIZE + (3,), HAIR, np.float32)
    own[:, 100:103] = INK
    drawn = np.full(SIZE + (3,), HAIR, np.float32) + 3          # (all of it a little lighter is no other strand)
    drawn[:50, 100:103] = drawn[110:, 100:103] = drawn[50:110, 108:111] = INK
    from_here = box(90, 55, 120, 75)
    taken = rest.on_from(drawn, own, from_here, everywhere)
    assert taken[from_here].all() and taken[80:105, 101].all() and taken[80:105, 109].all()
    assert not taken[125:].any() and not taken[:, :80].any()


def test_a_patch_reaches_over_the_soft_edge_of_the_piece_it_finishes():
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (1, box(40, 20, 100, 140), HAIR, 3))
    pieces[1].sample[..., 3] += .3 * box(100, 20, 102, 140)
    own = scene.owners(pieces)
    assert own[60, 100] == 0
    edged = plan._edged(pieces, own, box(90, 50, 110, 90))
    assert edged[60, 101] == 1 and edged[60, 104] == 0


def test_a_patch_goes_on_to_the_part_and_not_along_it():
    part, near = box(100, 30, 160, 130), box(60, 30, 98, 80)
    (piece, spot), = plan._up_to(part, [(3, near)])
    assert piece == 3 and spot[box(98, 32, 100, 78)].all()
    assert not spot[part].any() and not spot[box(98, 84, 100, 130)].any()


def test_the_parts_outline_is_its_own_by_its_whole_width_where_a_patch_lies_beside_it():
    """The line ends softly. Beside official paint that may be one drawn a pixel off, beside a patch it cannot."""
    part, outer, faint = box(60, 30, 120, 130), box(59, 30, 60, 130), box(58, 30, 59, 130)
    seen = np.full(SIZE + (3,), WALL, np.float32)
    seen[faint] -= 16
    drawn = painted(seen, part, SKIN)
    drawn[outer] -= 32
    none = np.zeros(SIZE, bool)
    assert (matte.rim(part, drawn, seen, none, grow(part, 2))[0] == part | outer).all()
    assert (matte.rim(part, drawn, seen, none, none)[0] == part).all()


def test_a_pale_outline_is_the_parts_too_with_what_is_mixed_between():
    part, none = box(60, 30, 120, 130), np.zeros(SIZE, bool)
    line, mixed = box(57, 30, 59, 130), box(59, 30, 60, 130)
    seen = np.full(SIZE + (3,), WALL, np.float32)
    drawn = painted(seen, part, SKIN, 0)
    drawn[line] -= 12
    drawn[mixed] += 5
    whole = matte.rim(part, drawn, seen, none, none)[0]
    assert (whole == part | line | mixed)[32:128].all() and not (whole & ~(part | line | mixed)).any()


def test_the_light_along_a_knees_edge_is_the_knees_in_the_colour_it_was_drawn_in():
    """Where a patch finishes the knee: a strand lay there before."""
    part, knee, light, none = box(100, 0, 160, 160), box(0, 0, 97, 160), box(97, 0, 100, 160), np.zeros(SIZE, bool)
    seen = painted(np.full(SIZE + (3,), WALL, np.float32), knee | light, SLEEVE, 0)
    drawn = painted(seen, part, HAIR, 0)
    drawn[light] = SKIN
    whole, beyond, lit = matte.rim(part, drawn, seen, none, box(80, 0, 100, 160))
    assert (whole == part).all() and beyond[box(97, 5, 100, 155)].all() and (lit == beyond).all()


def test_a_frill_drawn_wider_than_it_is_stays_the_frills_and_gets_a_patch_there():
    """The sleeve beside it is taken by a narrow border: what of that is the frill's paint is not the sleeve's."""
    pieces = stacked((0, box(0, 0, 200, 160), SLEEVE, 0), (3, box(40, 30, 80, 130), WALL, 0), (7, box(40, 100, 90, 130), HAIR, 0))
    seen, own, none = scene.flat(pieces), scene.owners(pieces), np.zeros(SIZE, bool)
    part = box(84, 20, 150, 140)
    drawn = painted(seen, part, INK, 0)
    drawn[box(80, 30, 84, 100)] = WALL
    whole, beyond, _ = matte.rim(part, drawn, seen, none, none)
    assert beyond[box(82, 34, 84, 96)].all() and not (whole & beyond).any()
    places = []
    runs, stays = plan._run_on(places, beyond, own, whole, np.abs(drawn - seen).max(-1) < 9)
    (piece, spot), = places
    assert piece == 1 and list(runs) == [1] and spot[box(76, 34, 84, 96)].all() and not (spot & whole).any()
    assert not stays.any()
    # the sleeve goes on under the frill, though its paint ends at that border and not at the frill's own edge
    own[runs[1]] = 1
    found = order.read(pieces, whole, own, drawn, seen)
    assert found.under[1][box(84, 40, 85, 96)].any() and order.bands(pieces, whole, found)[1][box(60, 45, 80, 90)].any()
    drawn[box(80, 30, 83, 100)], drawn[box(83, 30, 84, 100)] = INK, WALL
    assert not matte.rim(part, drawn, seen, none, none)[1].any(), 'a pixel is only a line drawn finer'


def test_what_runs_on_where_a_higher_piece_shows_gets_no_patch_below_it():
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (7, box(76, 60, 90, 90), HAIR, 0))
    own, part, strip, places = scene.owners(pieces), box(90, 20, 150, 140), box(86, 62, 90, 88), []
    own_ring = own.copy()
    own_ring[box(76, 60, 86, 90)] = 0
    runs, stays = plan._run_on(places, strip, own_ring, part, ~strip)
    assert runs == {} and places == [] and (stays == strip).all(), 'nor does the new part: the higher piece is there'


# --- what lies over what


def _at_a_strand(into):
    """An arm that ends at a strand's line; its lower half is drawn `into` px over it with its own outline."""
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, box(100, 0, 150, 160), HAIR, 3))
    part = box(30, 30, 100, 70) | box(30, 70, 100 + into, 120)
    drawn = scene.flat(pieces)
    drawn[part] = SLEEVE
    whole = box(30, 30, 160, 70) | box(30, 70, 100 + into, 120)
    drawn[part & ~wear(whole, 3)] = INK
    return order.read(pieces, part, scene.owners(pieces), drawn, scene.flat(pieces))


def test_a_limb_ends_at_a_pieces_own_line_under_it_unless_its_own_outline_is_drawn_into_it_there():
    assert 1 in _at_a_strand(0).under and 1 not in _at_a_strand(0).over
    assert 1 not in _at_a_strand(6).under


def test_a_limb_goes_on_under_a_piece_only_where_that_has_paint_to_hide_it():
    """A frill with a gap in it: the sleeve under it does not show through the gap, whatever the drawing shows there."""
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, box(60, 0, 100, 160) & ~box(90, 70, 98, 90), SKIN, 0))
    part = box(100, 20, 160, 140)
    found = order.Order(under={1: box(100, 20, 101, 140)}, lines=np.zeros(SIZE, bool))
    band = order.bands(pieces, part, found)[1]
    body, hidden = paint.extent(part, band)
    assert band[box(92, 30, 100, 60)].all() and not band[box(91, 71, 97, 89)].any() and not body[box(91, 73, 97, 87)].any()


def test_a_fingers_tip_drawn_over_a_cheeks_line_stays_whole_and_the_line_beside_it_is_the_cheeks():
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, box(100, 0, 200, 160), SKIN, 3))
    palm, tip = box(30, 10, 100, 150), box(100, 60, 104, 74)
    line = box(100, 10, 103, 150) & ~tip
    found = order.Order(under={1: box(99, 10, 100, 150)}, lines=line)
    part, own = palm | tip | line, scene.owners(pieces)
    band = order.bands(pieces, part, found)
    body, hidden = paint.extent(part, band[1])
    level, layers = plan.sheets(pieces, own, part, body, hidden, found, band, 5)
    above = plan._over(layers, 10)
    assert level < 10 and above[tip].all() and not above[line & ~grow(tip, 1)].any()


# --- pages two slots share


def test_a_texel_that_another_slot_shows_elsewhere_is_not_taken_away():
    rows, cols = (a.ravel() for a in np.mgrid[0:20, 0:20])
    texel = np.dtype([('x', int), ('y', int), ('xy', np.float32, 2)])
    def shows(dx):
        out = np.zeros(400, texel)
        out['x'], out['y'], out['xy'] = cols, rows, np.stack([cols + dx, rows], 1)
        return out
    def scene_of(dx):
        region = {'region': {'page': 'a.png'}}
        return SimpleNamespace(attachments=[region | {'slot': 'bell'}, region | {'slot': 'copy'}], composite=SimpleNamespace(
            inverse=[shows(0), shows(dx)], pages={'a.png': Image.new('RGBA', (20, 20))}))
    keep = np.where(rows < 10, 0., 1.)
    assert plan._also(scene_of(80), 0, keep) == ['copy'], 'the same bell at another place'
    assert plan._also(scene_of(1), 0, keep) == [], 'a copy lying on it goes with it'


# --- what carries the part


def _hold(place, bone, why='hangs on'):
    return binding.Hold(why, f'slot_{bone}', place, place, {}, {bone: 1.})


def test_an_edge_drawn_a_little_past_the_line_of_a_table_does_not_lie_on_the_table():
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, box(100, 0, 200, 160), SKIN, 3))
    dress, strip = box(30, 10, 100, 150), box(100, 50, 103, 90)
    found = order.Order(under={1: box(99, 10, 100, 150)}, lines=box(100, 10, 101, 150) & ~strip)
    part, own = dress | strip, scene.owners(pieces)
    band = order.bands(pieces, part, found)
    body, hidden = paint.extent(part, band[1])
    level, layers = plan.sheets(pieces, own, part, body, hidden, found, band, 5)
    assert level < 10 and not plan._over(layers, 10).any()


def test_a_patch_bends_as_the_piece_it_finishes_does():
    """A strand 100 long on two bones, the lower one swings out: the patch goes with it at every height, and beside it too."""
    lies = [1, 0, 0, 1, 0, 0]
    moments = binding.Moments.__new__(binding.Moments)
    moments.names, moments.scale, moments._origin = ['root', 'tip'], 1., (0., 0.)
    moments.still = {'bones': [lies, lies], 'slots': {'hair': {'vertices': [0, 0, 20, 0, 20, -100, 0, -100]}}}
    moments.rig = {'triangles': {'hair': [0, 1, 2, 0, 2, 3]}}
    moments.bound = lambda slots: {'hair': [[0, 1.], [0, 1.], [1, 1.], [1, 1.]]}
    swung = {'bones': [lies, [1, 0, 0, 1, 30, 0]]}
    points = np.array([[10, 0], [10, 50], [10, 100], [24, 50]], float)      # in pixels, the last one beside the strand
    goes = binding.posed(moments.as_on('hair', points), moments.world(points, (0, 0)), moments.still, swung)
    assert np.allclose(goes[:, 0] - points[:, 0], [0, 15, 30, 15], atol=1.5)


def test_a_piece_of_the_part_apart_from_every_hold_goes_with_the_nearest():
    near, off, other = box(10, 10, 60, 60), box(70, 10, 100, 60), box(140, 90, 190, 150)
    shares = binding.Shares([_hold(near, 0), _hold(other, 1)], near | off | other)
    assert np.allclose(shares.at(np.array([[85., 35.], [30., 30.], [170., 120.]])), [[1, 0], [1, 0], [0, 1]], atol=.01)


def test_a_thing_she_wears_is_carried_piece_by_piece_as_the_old_one_was():
    whole = box(20, 20, 180, 100)
    old = {'brim': box(20, 60, 180, 110), 'crown': box(40, 20, 160, 70), 'speck': box(0, 0, 10, 10)}
    found = {slot: where for _, slot, where, _ in binding._in_place_of(whole, old)}
    assert set(found) == {'brim', 'crown'} and not (found['brim'] & found['crown']).any()
    assert (found['brim'] == old['brim'] & whole).all()
    beside = binding._in_place_of(box(120, 0, 190, 40), {'pin': box(20, 100, 60, 140)})
    assert [slot for _, slot, _, _ in beside] == ['pin'] and beside[0][2].any(), 'it lies beside the old one'


# --- where the figure is


def test_the_figure_is_the_largest_body_of_paint_and_not_the_parts_a_rig_parks_elsewhere():
    def paint_at(x0, y0, x1, y1):
        rows, cols = np.mgrid[y0:y1, x0:x1]
        return cols.ravel(), rows.ravel()
    feet = {'Body': paint_at(400, 300, 700, 900), 'Head': paint_at(450, 100, 650, 310), 'Spare': paint_at(1500, 100, 1600, 200)}
    left, top, right, bottom = limb._around(feet, (1000, 1700))
    assert abs(left - (400 - limb.PAD)) <= 12 and abs(right - (700 + limb.PAD)) <= 12
    assert abs(top - (100 - limb.PAD)) <= 12 and bottom <= 1000


def test_a_part_under_two_pieces_does_not_come_up_over_the_lower_one_beside_what_it_covers():
    low, cloth, high = box(88, 40, 104, 100), box(20, 20, 90, 150), box(90, 60, 130, 100)
    pieces = stacked((1, low, SKIN, 0), (2, cloth, SLEEVE, 0), (3, high, HAIR, 0))
    part, both = box(120, 100, 190, 150) | box(85, 100, 120, 105), box(90, 92, 100, 100)
    meets = order.Order({1: part & cloth}, {0: box(88, 44, 104, 46), 2: box(100, 99, 120, 100)}, part & False)
    own = np.where(high, 2, np.where(cloth, 1, np.where(low, 0, -1)))
    _, sheets = plan.sheets(pieces, own, part, part | both, both, meets, {0: both, 2: both}, .5)
    raised = np.any([mask for height, mask in sheets if height > 2], axis=0)
    assert raised[part & cloth].all() and not (raised & both).any()


def test_a_sheet_goes_round_a_thing_as_far_as_that_slides_under_it_and_only_a_fold_round_one_that_stays():
    pieces = stacked((1, box(0, 0, 100, 160), SKIN, 0), (2, box(100, 0, 200, 160), SLEEVE, 0))
    place, body = box(90, 70, 110, 90), np.ones(SIZE, bool)
    meets = order.Order(slide=lambda i, _: 60. if i == 0 else 0.)
    sliding, still = (plan._round(place, i, pieces, meets, body) for i in (0, 1))
    assert sliding[80, 168] and not sliding[80, 172] and still[80, 109 + plan.FOLD] and not still[80, 111 + plan.FOLD]


def test_a_part_in_the_place_of_the_lowest_piece_of_all_is_a_sheet():
    part = box(40, 40, 80, 80)
    level, sheets = plan.sheets(stacked((1, box(100, 100, 120, 120), HAIR, 0)), np.full(SIZE, -1), part, part, part & False,
                                order.Order({}, {}, part & False), {}, 0.)
    assert level == 0 and len(sheets) == 1 and (sheets[0][1] == part).all()


def test_a_room_is_seen_as_far_as_the_camera_goes_and_its_paint_reaches():
    full = np.zeros(100, bool)
    full[5:20] = full[30:90] = True
    assert scene._run(full, 25, 80) == (30, 90) and scene._run(full, 92, 99) == (92, 99)
    lies = SimpleNamespace(composite=SimpleNamespace(density=.5, geometry={'textureDensity': 1.}, frame=(-3000., -900., 3000., 2700.)),
                           box=(0, 0, 3000, 1800), size=(1800, 3000), everything=(0, 0, 3000, 1800))
    assert scene.Scene.window.fget(lies) == (630, 220, 2370, 1516)
    lies.composite.frame = (9000., -900., 15000., 2700.)
    assert scene.Scene.window.fget(lies) == lies.everything, 'a rig that lies elsewhere'


# --- what of her the rig has finished


def test_a_piece_is_finished_under_what_hid_it_when_its_rim_there_is_drawn_as_a_line():
    lined, level = box(20, 30, 80, 130), box(120, 30, 180, 130)
    own = painted(painted(np.full(SIZE + (3,), WALL, np.float32), lined, SKIN), level, SKIN, 0)
    whose, none = np.where(lined, 0, np.where(level, 1, -1)), np.zeros(SIZE, bool)
    assert rest.finished(own, whose, lined | level, box(0, 50, 200, 160), none) == [0]
    assert not rest.finished(own, whose, lined | level, box(0, 120, 30, 160), none), 'too little of its rim to judge by'


def test_what_of_her_is_finished_is_not_asked_of_the_drawing():
    done, open_ = box(30, 40, 60, 120), box(130, 40, 160, 120)
    own = painted(painted(np.full(SIZE + (3,), WALL, np.float32), done, HAIR, 0), open_, HAIR, 0)
    drawn = painted(painted(own, done, SKIN, 0), open_, SKIN, 0)
    has, none = done | open_, np.zeros(SIZE, bool)
    taken = rest.bared(drawn, own, has, box(20, 30, 180, 130), has, none, done)
    assert not taken[done].any() and (taken[open_] == 1).all()


def test_a_strand_that_breaks_off_without_a_line_is_not_finished_though_both_its_sides_have_one():
    strand, hid, none = box(60, 10, 110, 120), box(40, 40, 140, 160), np.zeros(SIZE, bool)
    whole = painted(np.full(SIZE + (3,), WALL, np.float32), strand, HAIR)
    cut = painted(whole, box(63, 117, 107, 120), HAIR, 0)
    whose = np.where(strand, 1, 0)
    assert rest.finished(whole, whose, strand, hid, none) == [1] and not rest.finished(cut, whose, strand, hid, none)
    # (where it goes in under the desk before her it has no end)
    under = np.where(box(0, 120, 200, 160), 2, whose)
    assert rest.finished(painted(cut, box(0, 120, 200, 160), DESK, 0), under, strand, hid, none) == [1]


def _strand(lean=0, wide=50, open_=None):
    """Whether a strand that hangs down and ends aslant by `lean` is finished, with a line round it but where that is `open_`."""
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    strand = (cols >= 60) & (cols < 60 + wide) & (rows >= 10) & (rows < 110 + lean * (cols - 60))
    own = painted(np.full(SIZE + (3,), WALL, np.float32), strand, HAIR)
    if open_ is not None:
        own[strand & open_] = HAIR
    return rest.finished(own, np.where(strand, 1, 0), strand, box(0, 40, 200, 160), np.zeros(SIZE, bool)) == [1]


@pytest.mark.parametrize('lean', [0, .5])
@pytest.mark.parametrize('wide', [30, 50])
def test_a_strand_that_breaks_off_from_side_to_side_without_a_line_is_not_finished(lean, wide):
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    end = (rows >= 105 + lean * (cols - 60)) & (cols >= 63) & (cols < 57 + wide)
    assert _strand(lean, wide) and not _strand(lean, wide, end)


@pytest.mark.parametrize('open_', [box(60, 60, 64, 96), box(66, 100, 78, 110)], ids=['along its side', 'a little at its tip'])
def test_a_strand_whose_line_is_faint_for_a_while_is_finished_all_the_same(open_):
    assert _strand(open_=open_, wide=24 if open_[105, 70] else 50)


@pytest.mark.parametrize('beside, open_, goes', [(False, True, True), (True, True, False), (False, False, False)],
                         ids=['cut off, alone', 'cut off under another lock', 'drawn to its end'])
def test_the_end_of_a_lock_that_came_out_from_under_her_old_arm_goes_when_there_is_no_more_of_it(beside, open_, goes):
    lock, other = box(60, 20, 100, 100), box(60, 100, 140, 150)
    pieces = stacked((0, np.ones(SIZE, bool), WALL, 0), (1, other & beside, HAIR, 3), (2, lock, HAIR, 3))
    if open_:
        pieces[-1].sample[lock & box(63, 90, 97, 100), :3] = np.float32(HAIR) / 255
    assert rest.torn(pieces, {1, 2}, box(0, 80, 200, 160)) == ([2] if goes else [])


def test_a_being_beside_her_is_told_by_a_head_and_a_body_of_one_name_and_she_is_none():
    slots = ['Head_01', 'Body', 'L_Leg_01', 'L_Eye_Default', 'Close_Eye', 'Cat_01_Head_01', 'Cat_01_Body_01', 'L_Itachi_Eye',
             'L_Itachi_Leg_01', 'Cat_ear_01', 'YuzuShadow_Head', 'YuzuShadow_Leg'] + [f'F_Skirt_{n:02d}' for n in range(12)]
    rig = {'slots': [{'name': name} for name in slots]}
    assert limb.creatures(rig) == {'cat': {'Cat_01_Head_01', 'Cat_01_Body_01'}, 'itachi': {'L_Itachi_Eye', 'L_Itachi_Leg_01'}}
    # (a rig may call all of hers by her name)
    assert limb.creatures({'slots': [{'name': name} for name in ('Yuzu_Head', 'Yuzu_Body', 'Yuzu_Leg', 'Desk')]}) == {}


def test_what_shows_mostly_outside_of_what_the_segmenter_looked_at_has_no_share_on_her():
    pieces = stacked((0, box(20, 20, 80, 60), SKIN, 0), (1, box(100, 20, 180, 60), SKIN, 0))
    seen = SimpleNamespace(everything=(0, 0, SIZE[1], SIZE[0]), pieces=lambda away, place: pieces)
    assert limb.on_her(seen, box(20, 20, 80, 60), box(0, 0, 110, 160)) == {'slot_0': 1.}
    # (a net of which enough was looked at is known for the room's)
    pieces = stacked((0, box(20, 20, 80, 60), SKIN, 0), (1, box(50, 60, 200, 160), SKIN, 0))
    assert limb.on_her(seen, box(20, 20, 80, 60), box(0, 0, 90, 160)) == {'slot_0': 1., 'slot_1': 0.}


def test_ropes_that_end_at_her_outline_lie_behind_her_and_a_board_whose_edge_she_ends_at_before_her():
    ropes, her = np.any([box(0, y, 90, y + 6) for y in (30, 50, 70, 90)], axis=0), box(84, 20, 170, 130)
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (5, ropes, (235, 235, 240), 0))
    picture, own = scene.flat(pieces), scene.owners(pieces)
    drawn = painted(picture, her, (40, 44, 90), 0)
    assert 1 not in order.read(pieces, her, own, drawn, picture).under
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (5, box(0, 20, 84, 130), DESK, 2))
    picture, own = scene.flat(pieces), scene.owners(pieces)
    assert 1 in order.read(pieces, her, own, painted(picture, her, (40, 44, 90), 0), picture).under


@pytest.mark.parametrize('blurred', [True, False], ids=['a blurred leaf', 'a plate'])
def test_a_thing_out_of_focus_that_is_drawn_a_little_smaller_is_not_under_her(blurred):
    soft = np.clip((np.mgrid[:SIZE[0], :SIZE[1]][0] - 74) / 12, 0, 1).astype(np.float32) if blurred else box(0, 80, 200, 160).astype(np.float32)
    leaf = scene.Piece(9, 'leaf', (slice(0, SIZE[0]), slice(0, SIZE[1])), np.dstack([np.float32((30, 90, 100)) / 255 * soft[..., None], soft]), soft, SIZE)
    wall = stacked((0, box(0, 0, 200, 160), WALL, 0))[0]
    pieces = [scene.Piece(0, wall.slot, wall.at, wall.sample, 1 - soft, SIZE), leaf]
    picture, own, her = scene.flat(pieces), scene.owners(pieces), box(40, 20, 160, 90)
    drawn = painted(picture, her, SKIN, 0)      # she goes on for ten px over the leaf's rim, with no outline there
    assert (1 in order.read(pieces, her, own, drawn, picture).over) != blurred
    # (nor does the little that she has over its rim go up there)
    her = box(40, 20, 160, 84)
    drawn = painted(picture, her, SKIN, 0)
    got = order.read(pieces, her, own, drawn, picture)
    _, sheets = plan.sheets(pieces, own, her, her, her & False, got, {}, 5.)
    assert any(height > 9 and mask[82, 60:140].all() for height, mask in sheets) != blurred
    her = box(40, 20, 160, 80)      # (and its rim alone is no veil either)
    assert 1 not in order.read(pieces, her, own, painted(picture, her, SKIN, 0), picture).over


# --- where an animation cuts


def test_a_cut_is_a_jump_of_most_of_what_is_seen_and_a_pan_is_none_however_fast():
    boxes = {'Wall': (-900, 0, 900, 900), 'Body': (-100, 100, 100, 350), 'Face': (-80, 350, 80, 500)}

    def moment(x=0, **other):
        return {slot: [other.get(slot, slot), 0, a + x, b, c + x, d] for slot, (a, b, c, d) in boxes.items()}

    pan = [moment(x) for x in (0, 40, 240, 480, 720, 760)]
    assert binding.cuts(pan) == []
    assert binding.cuts([moment(), moment(), moment(500), moment(501)]) == [2], 'the camera is elsewhere at once'
    other = dict(Wall='Sea', Body='Side', Face='Side')
    assert binding.cuts([moment(), moment(**other), moment(**other)]) == [1]
    assert binding.cuts([moment(), moment(Face='Blink'), moment()]) == [], 'a few of them only'
    far = [moment(), moment(), moment(4000), moment(4000)]
    assert binding.cuts(far) == [2], 'what leaves the view has jumped as well'
