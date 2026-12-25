"""The room finished where she and her old things hid it."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('cv2')
from PIL import Image  # noqa: E402

from spine_artist.repose import ground  # noqa: E402
from spine_artist.repose.masks import grow  # noqa: E402
from spine_artist.repose.scene import Scene, as_image  # noqa: E402

SIZE = (300, 400)
FLOOR, RUG, COAT, CHAIR = (120, 110, 100), (200, 60, 60), (240, 240, 240), (60, 80, 160)


def box(x0, y0, x1, y1):
    out = np.zeros(SIZE, bool)
    out[y0:y1, x0:x1] = True
    return out


def mesh(mask):
    """Triangles that end where a mask ends."""
    rows, cols = np.nonzero(mask[::2, ::2])
    corners = np.stack([np.stack([cols + x, rows + y], 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], 1) * 2
    first = np.arange(len(rows))[:, None] * 4
    return corners.reshape(-1, 2), np.concatenate([first + [0, 1, 2], first + [0, 2, 3]]).ravel().tolist()


def scene(*rows, whole=()):
    """A scene of pieces from the back to the front: slot, where, colour, and how firm it is. Their meshes end where they do, but for
    those that are `whole`: these have an outline within theirs."""
    out = Scene.__new__(Scene)
    out.size, out.box, out.lights, out.lifted = SIZE, (0, 0, SIZE[1], SIZE[0]), set(), set()
    out.composite = SimpleNamespace(density=1, geometry={'textureDensity': 1}, frame=(0, 0, SIZE[1], SIZE[0]))
    out.attachments, out.layers = [], []
    for slot, mask, colour, *firm in rows:
        alpha = np.float32(mask) * (firm[0] if firm else 1)
        corners, triangles = mesh(mask | (slot in whole))
        out.attachments.append({'slot': slot, 'blend': 0, 'triangles': triangles})
        out.layers.append({'box': (0, SIZE[0], 0, SIZE[1]), 'sample': np.dstack([alpha[..., None] * np.float32(colour) / 255, alpha]),
                           'screen': corners})
    return out


HOLE, OVER = box(190, 100, 250, 190), box(170, 60, 270, 260)
WHOLE = box(60, 100, 340, 220)
ROOM = ('floor', box(0, 0, 400, 300), FLOOR), ('rug', WHOLE & ~HOLE, RUG), ('coat', OVER, COAT)


def drawn_for(places, given, tmp_path, paint, where=None, name='drawing.png'):
    """A drawing of the room as a model sends it: `paint` at the places, or `where` of what it may paint, and as it was shown elsewhere."""
    left, top, right, bottom = given['place']
    picture = np.where((places.spot if where is None else where & places.free)[..., None], paint, places.picture)
    as_image(picture[top:bottom, left:right]).resize(given['size'], Image.LANCZOS).save(tmp_path / name)
    return tmp_path / name


def test_a_rug_that_breaks_off_under_a_coat_is_found_and_the_model_is_shown_flat_grey_there(tmp_path):
    at = scene(*ROOM)
    places = ground.broken(at, {'coat'})
    assert places.slots == {1: 'rug'} and (places.spot & ~HOLE).sum() == 0 and places.spot.sum() > .95 * HOLE.sum()
    # it is let go a little round the place, and further only where nobody saw the room
    assert places.free[80, 220] and not places.free[60, 220] and not (places.free & ~OVER).any()
    given = ground.asked(at, {'coat'}, places, tmp_path)
    left, top, right, bottom = given['place']
    start = np.asarray(Image.open(tmp_path / 'start.png').resize((right - left, bottom - top), Image.LANCZOS), int)
    free = np.asarray(Image.open(tmp_path / 'free.png').resize((right - left, bottom - top), Image.BILINEAR), int)
    assert np.abs(start[150 - top, 220 - left] - ground.GREY).max() < 3 and np.abs(start[150 - top, 100 - left] - RUG).max() < 3
    assert free[150 - top, 220 - left] > 250 and free[150 - top, 100 - left] == 0 and given['slots'] == ['rug'] and given['away'] == ['coat']


def test_her_old_shadow_goes_with_its_soft_edge_and_the_shade_of_a_tree_stays():
    floor, she, core = np.full(SIZE + (3,), 200, np.float32), box(100, 40, 160, 160), box(80, 120, 180, 170)
    edge = np.clip(ground.far(core) / 20, 0, 1)[..., None]
    floor = floor * (.6 + .4 * edge)            # (dark below her, and soft over 20 px)
    tree = box(230, 20, 280, 60)
    floor[tree] = 120
    out = ground.fallen(floor, she, core | tree)
    assert out[core].all() and out[(edge[..., 0] > 0) & (edge[..., 0] < .8)].all()
    assert not out[tree].any() and not out[ground.far(core) > 32].any()


def test_a_hole_in_her_old_shadow_that_is_as_dark_goes_with_it_and_a_lit_one_stays():
    floor, she, shade = np.full(SIZE + (3,), 200, np.float32), box(100, 40, 300, 160), box(80, 100, 340, 260)
    dark, lit = box(120, 200, 160, 240), box(220, 180, 300, 240)
    floor[shade & ~lit] = 120
    out = ground.fallen(floor, she, shade & ~dark & ~lit)
    assert out[dark].all() and out[90, 200] == 0 and not out[box(240, 200, 280, 220)].any()


def test_the_floor_under_her_old_shadow_is_opened_and_a_thing_that_only_stands_in_it_is_not():
    shade = box(100, 150, 300, 230)
    at = scene(ROOM[0], ('lamp', box(280, 100, 295, 180), CHAIR), ('coat', box(130, 60, 270, 200), COAT))
    places = ground.broken(at, {'coat'}, shade=shade)
    assert places.slots == {0: 'floor'} and places.spot[170, 110] and places.spot[170, 200] and not places.spot[170, 287]


def test_an_end_that_was_in_sight_and_a_piece_that_is_whole_are_no_breaks():
    in_sight = ('floor', box(0, 0, 400, 300), FLOOR), ('rug', WHOLE & ~HOLE, RUG), ('coat', box(0, 230, 400, 300), COAT)
    assert not ground.broken(scene(*in_sight), {'coat'}).goes_on
    assert not ground.broken(scene(ROOM[0], ('rug', WHOLE, RUG), ROOM[2]), {'coat'}).goes_on
    # nor is one with a soft end, as a shadow has
    assert not ground.broken(scene(ROOM[0], ('shade', WHOLE & ~HOLE, (0, 0, 0), .5), ROOM[2]), {'coat'}).goes_on


def test_a_gap_that_was_painted_is_no_break():
    # (the same picture: here the rug has a gap with an outline of its own, as a chair has between its seat and its back)
    assert not ground.broken(scene(*ROOM, whole=('rug',)), {'coat'}).goes_on
    # nor is it one where the mesh follows that outline closely, as round the bars of a railing
    close = scene(*ROOM)
    corners, triangles = mesh(grow(WHOLE & ~HOLE, 2))
    close.layers[1]['screen'], close.attachments[1]['triangles'] = corners, triangles
    assert not ground.broken(close, {'coat'}).goes_on
    # one that is cut at another place is asked for there only
    rug = WHOLE & ~HOLE & ~box(100, 120, 140, 200)
    cut = scene(ROOM[0], ('rug', rug, RUG), ('coat', OVER | box(80, 110, 160, 210), COAT))
    corners, triangles = mesh(WHOLE & ~HOLE)
    cut.layers[1]['screen'], cut.attachments[1]['triangles'] = corners, triangles
    places = ground.broken(cut, {'coat'})
    assert places.spot[150, 220] and not places.spot[150, 120]


def test_a_hole_where_the_rig_has_nothing_belongs_to_what_lies_farthest_back_beside_it():
    gone = box(180, 120, 260, 240)
    at = scene(('floor', box(0, 0, 400, 300) & ~gone, FLOOR), ('chair', box(262, 60, 340, 260), CHAIR), ('coat', OVER, COAT))
    places = ground.broken(at, {'coat'})
    assert set(places.slots.values()) == {'floor'} and (places.spot & gone).sum() > .9 * gone.sum()


def test_a_shadow_over_the_place_is_not_in_the_picture_that_is_drawn_on():
    at = scene(*ROOM[:2], ('shade', box(150, 90, 300, 210), (0, 0, 0), .4), ROOM[2])
    places = ground.broken(at, {'coat'})
    assert places.slots == {1: 'rug'} and np.abs(places.picture[150, 160] - RUG).max() < 2


def test_what_the_drawing_has_there_becomes_paint_of_the_rug_and_is_asked_for_once(tmp_path):
    at = scene(*ROOM)
    places = ground.broken(at, {'coat'})
    given = ground.asked(at, {'coat'}, places, tmp_path / 'room')
    drawn, blank = ground.painted(places, given, drawn_for(places, given, tmp_path, RUG, WHOLE))
    assert blank < .02 and places.jumps(drawn) < .05
    found = ground.taken(at, {'coat'}, places, drawn, tmp_path / 'first')['finished']
    assert [one['slot'] for one in found] == ['rug']
    whole = ground.laid(at, tmp_path / 'first')
    seen = whole.picture({'coat'})
    assert np.abs(seen[ground.wear(WHOLE, 2)] - RUG).max() < 6 and np.abs(seen[ground.far(WHOLE) > 8] - FLOOR).max() < 2
    # the scene itself stays as it is
    assert np.abs(at.picture({'coat'})[150, 220] - FLOOR).max() < 1
    assert not ground.broken(whole, {'coat'}, tmp_path / 'first').goes_on


def test_a_place_the_drawing_left_as_it_was_is_not_asked_for_again(tmp_path):
    at = scene(*ROOM)
    places = ground.broken(at, {'coat'})
    assert ground.taken(at, {'coat'}, places, places.picture, tmp_path / 'first') == {'finished': []}
    whole = ground.laid(at, tmp_path / 'first')
    assert ground.broken(whole, {'coat'}).goes_on and not ground.broken(whole, {'coat'}, tmp_path / 'first').goes_on


def test_what_was_finished_stays_when_other_clothes_uncover_another_break(tmp_path):
    chair = box(20, 20, 140, 90)
    at = scene(ROOM[0], ROOM[1], ('chair', chair & ~box(60, 30, 110, 80), CHAIR), ('hat', box(50, 25, 120, 88), COAT), ROOM[2])
    first = ground.broken(at, {'coat'})
    given = ground.asked(at, {'coat'}, first, tmp_path / 'room')
    ground.taken(at, {'coat'}, first, ground.painted(first, given, drawn_for(first, given, tmp_path, RUG))[0], tmp_path / 'first')
    whole = ground.laid(at, tmp_path / 'first')
    second = ground.broken(whole, {'coat', 'hat'}, tmp_path / 'first')
    assert set(second.slots.values()) == {'chair'}
    given = ground.asked(whole, {'coat', 'hat'}, second, tmp_path / 'room')
    drawn, _ = ground.painted(second, given, drawn_for(second, given, tmp_path, CHAIR))
    found = ground.taken(whole, {'coat', 'hat'}, second, drawn, tmp_path / 'second', tmp_path / 'first')['finished']
    assert [one['slot'] for one in found] == ['rug', 'chair'] and len({one['picture'] for one in found}) == 2
    both = ground.laid(at, tmp_path / 'second')
    assert np.abs(both.picture({'coat', 'hat'})[150, 220] - RUG).max() < 6 and np.abs(both.picture({'coat', 'hat'})[55, 85] - CHAIR).max() < 6
    assert not ground.broken(both, {'coat', 'hat'}, tmp_path / 'second').goes_on


def test_grey_that_is_left_is_told_and_so_is_paint_that_does_not_go_on(tmp_path):
    at = scene(*ROOM)
    places = ground.broken(at, {'coat'})
    given = ground.asked(at, {'coat'}, places, tmp_path / 'room')
    assert ground.painted(places, given, drawn_for(places, given, tmp_path, (ground.GREY,) * 3))[1] > .9
    drawn, blank = ground.painted(places, given, drawn_for(places, given, tmp_path, FLOOR))
    assert blank == 0 and places.jumps(drawn) > .9


def test_two_pieces_that_break_off_at_one_place_get_a_sheet_each_and_the_nearer_one_lies_on_the_other(tmp_path):
    table, gap = box(150, 90, 300, 150), box(200, 90, 240, 140)
    at = scene(ROOM[0], ROOM[1], ('table', table & ~gap, CHAIR), ('coat', OVER, COAT))
    places = ground.broken(at, {'coat'})
    assert set(places.slots.values()) == {'rug', 'table'}
    paint = np.where((gap & places.spot)[..., None], CHAIR, RUG)
    found = ground.taken(at, {'coat'}, places, np.where(places.spot[..., None], paint, places.picture), tmp_path)['finished']
    assert sorted(one['slot'] for one in found) == ['rug', 'table']
    seen = ground.laid(at, tmp_path).picture({'coat'})
    assert np.abs(seen[110, 220] - CHAIR).max() < 8 and np.abs(seen[170, 220] - RUG).max() < 8


def test_a_rig_that_was_made_with_the_finished_room_gets_only_the_sheets_it_lacks(tmp_path):
    for name in ('room-0.png', 'room-1.png'):
        Image.new('RGBA', (20, 10), (1, 2, 3, 255)).save(tmp_path / name)
    told = [{'picture': f'room-{n}.png', 'at': [30, 40], 'slot': 'rug', 'pixels': 200} for n in range(2)]
    (tmp_path / 'room.json').write_text(json.dumps(told))
    # (its own pieces may be called Room_00 and Room_01)
    own = scene(('Room_00', box(0, 0, 400, 300), FLOOR), ('Room_01', box(0, 0, 9, 9), FLOOR), ('rug', WHOLE, RUG))
    moments = SimpleNamespace(as_on=lambda slot, points: np.ones((len(points), 1), np.float32))
    parts = ground.sheets(own, moments, tmp_path)
    assert [(part.name, part.level) for part in parts] == [('Room_drawn_0', 2 + ground.LEVEL), ('Room_drawn_1', 2 + ground.LEVEL)]
    made = scene(('floor', box(0, 0, 400, 300), FLOOR), ('rug', WHOLE, RUG), ('Room_drawn_0', box(30, 40, 50, 50), (1, 2, 3)))
    assert [part.name for part in ground.sheets(made, moments, tmp_path)] == ['Room_drawn_1']


def test_a_scene_without_a_room_is_not_cut_down_to_where_she_is_widest():
    """Empty corners are those of a turned room; round one who stands before nothing all is empty, and her head is narrower than her skirt."""
    alone = scene(('head', box(170, 20, 230, 100), COAT), ('skirt', box(60, 100, 340, 200), RUG))
    assert alone.painted() == alone.window
    room = scene(('room', box(0, 0, 400, 270), FLOOR), ('head', box(170, 20, 230, 100), COAT))
    assert room.painted() == (0, 0, 400, 270), 'the empty stretch below a room is cut off'
