"""The shadow she casts on the room, and what of the room nobody had finished behind her old clothes."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('cv2')
from spine_artist.repose import shades  # noqa: E402
from spine_artist.repose.masks import soft  # noqa: E402
from test_ground import SIZE, box, scene  # noqa: E402

WALL, HER, SHADE = (170, 160, 150), (240, 235, 230), .7
ALL, BODY = box(0, 0, 400, 300), box(150, 60, 250, 300)
NONE = ALL & False


def _worn(picture, worn=ALL, hid=None):
    return SimpleNamespace(bare=np.float32(picture), worn=worn, hid=hid, old={'coat'})


def _room(paint=WALL):
    return np.ones(SIZE + (3,), np.float32) * np.float32(paint)


def _drawn(room, *shaded, tone=SHADE):
    out = room.copy()
    for mask in shaded:
        out[mask] *= tone
    out[BODY] = HER
    return out


def test_the_shadow_beside_her_is_told_with_its_colour_and_goes_on_under_her():
    room, dark = _room(), box(90, 200, 330, 300)
    dense, colour = shades.cast(scene(('wall', ALL, WALL)), _worn(room), NONE, _drawn(room, dark), BODY, NONE)
    assert np.abs(room[250, 110] * (1 - dense[250, 110]) + colour * dense[250, 110] - room[250, 110] * SHADE).max() < 6
    assert dense[100, 50] == 0 and dense[250, 200] > .5 * dense[250, 110]


def test_a_shadow_that_only_her_hair_casts_is_hers_and_a_dark_place_far_from_her_is_none():
    room, hair = _room(), box(40, 20, 90, 180)
    beside, far_off = box(92, 20, 130, 180), box(330, 20, 390, 180)
    dense, _ = shades.cast(scene(('wall', ALL, WALL)), _worn(room), hair, _drawn(room, beside, far_off), BODY, NONE)
    assert dense[100, 115] > .2 and dense[100, 360] == 0


def test_a_sky_that_is_drawn_a_little_deeper_beside_her_is_no_shadow():
    room, beside = _room((180, 215, 245)), box(90, 40, 330, 300)
    assert shades.cast(scene(('wall', ALL, (180, 215, 245))), _worn(room), NONE, _drawn(room, beside, tone=.93), BODY, NONE)[0].max() == 0
    assert shades.cast(scene(('wall', ALL, (180, 215, 245))), _worn(room), NONE, _drawn(room, beside, tone=.8), BODY, NONE)[0].max() > .15


def test_blossoms_drawn_a_little_aside_are_no_shadow():
    rng = np.random.default_rng(3)
    leaves = soft((rng.random(SIZE) > .5).astype(np.float32), 5)
    leaves = np.where(leaves > np.median(leaves), 1., .45)[..., None] * np.float32(WALL)
    dense, _ = shades.cast(scene(('wall', ALL, WALL)), _worn(leaves), NONE, _drawn(np.roll(leaves, 6, 1)), BODY, NONE)
    assert not dense.any()
    # her shadow on them is one
    dense, _ = shades.cast(scene(('wall', ALL, WALL)), _worn(leaves), NONE, _drawn(leaves, box(90, 200, 330, 300), tone=.5), BODY, NONE)
    assert np.median(dense[210:290, 100:140]) > .3


def test_the_shaded_side_of_a_thing_that_only_the_drawing_has_is_no_shadow_of_hers():
    room = _room((250, 235, 215))
    pillow, side = box(250, 60, 380, 200), box(250, 60, 290, 200)
    drawn = _drawn(room)
    drawn[pillow], drawn[side] = (180, 205, 232), (165, 160, 180)
    dense, _ = shades.cast(scene(('wall', ALL, (250, 235, 215))), _worn(room), NONE, drawn, BODY, NONE)
    assert not dense.any()
    # and it is one where the wall beside it is as it was
    drawn[pillow & ~side] = room[pillow & ~side]
    dense, _ = shades.cast(scene(('wall', ALL, (250, 235, 215))), _worn(room), NONE, drawn, BODY, NONE)
    assert np.median(dense[80:180, 260:280]) > .2


def test_a_room_that_the_rig_has_whole_stays_as_it_is_whatever_is_drawn_there():
    room, gone = _room(), box(40, 100, 130, 220)
    drawn = _drawn(room)
    drawn[gone] = (90, 120, 60)
    assert not shades.unfinished(_worn(room), NONE, drawn, BODY, NONE)[gone].any()
    assert shades.unfinished(_worn(room), NONE, drawn, BODY, box(40, 100, 130, 110))[gone].mean() > .98, 'it breaks off there'


@pytest.mark.parametrize('lain', [True, False], ids=['a desk she leans on', 'the wall behind her'])
def test_her_shadow_on_a_desk_that_the_rig_has_whole_is_finished_where_she_leans_on_it(lain):
    room, dark = _room(), box(40, 200, 140, 280)
    drawn = _drawn(room, dark)
    out = shades.unfinished(_worn(room), NONE, drawn, BODY, NONE, box(0, 180, 400, 300) if lain else None)
    assert out[dark].mean() > .98 if lain else not out[dark].any()


def test_a_map_that_ends_under_the_coat_is_not_finished_there_and_a_leaf_that_differs_is_a_leaf():
    room, gone, leaf = _room(), box(40, 100, 130, 220), box(300, 100, 312, 112)
    drawn = _drawn(room)
    drawn[gone], drawn[leaf] = (90, 120, 60), (230, 190, 200)
    out = shades.unfinished(_worn(room), NONE, drawn, BODY)
    assert out[gone].mean() > .98 and not out[leaf].any() and not (out & BODY).any()
    # not where her old clothes hid nothing
    assert not shades.unfinished(_worn(room, box(200, 0, 400, 300)), NONE, drawn, BODY)[gone].any()
    # nor where only their shadow lay on it: the room was seen through that
    assert not shades.unfinished(_worn(room, hid=box(200, 0, 400, 300)), NONE, drawn, BODY)[gone].any()


def test_a_small_place_of_lit_room_in_her_shade_is_none_and_no_dot_of_it_is_left_between_that_and_her():
    room = _room((230, 225, 215))
    gap = box(190, 180, 204, 208) | box(196, 208, 198, 240)     # (with a slit that runs on from it)
    legs = box(150, 60, 250, 300) & ~gap
    drawn = room.copy()
    drawn[legs], drawn[gap] = HER, (90, 88, 84)
    out = shades.unfinished(_worn(room), NONE, drawn, legs)
    assert out[gap].all()


def test_of_a_line_of_the_rig_that_is_drawn_a_little_aside_no_dots_stay_beside_what_is_newly_drawn():
    room, line = _room(), box(120, 0, 123, 300)
    room[line] = (30, 30, 40)
    drawn = _drawn(_room(), box(50, 0, 112, 300))       # (its other side is darker now, up to a little before that line)
    out = shades.unfinished(_worn(room, box(50, 0, 111, 300)), NONE, drawn, BODY)       # (where her old clothes ended the patch does)
    # (the patch fades out beside that line, not on it: half of it would show through)
    assert out[line].all() and out[box(123, 0, 125, 300)].all() and not out[box(126, 0, 150, 300)].any()


@pytest.mark.parametrize('thin', [False, True], ids=['her old shadow on the wall', 'her hair against the light'])
def test_her_old_shadow_goes_from_the_wall_and_her_thin_hair_stays(thin):
    spot = box(258, 120, 290, 150)      # (beside her coat, in sight)
    wall = _room()
    if not thin:
        wall[spot] *= .5
    at = scene(('wall', ALL, WALL), ('hair', spot & thin, (40, 40, 40), .5), ('coat', BODY, HER))     # (as grey as a shadow)
    at.lights = set()
    room = at.picture({'coat'}) if thin else wall
    gone, filled = shades.left(at, _worn(room, BODY), {'slots': {'hair', 'coat'}}, 40.)
    assert gone[spot].mean() < .01 if thin else gone[spot].all() and np.abs(filled[spot] - WALL).max() < 6


@pytest.mark.parametrize('beside', [True, False], ids=['along her hair', 'away from it'])
def test_a_small_place_that_a_drawing_has_otherwise_right_along_her_hair_is_no_unfinished_room(beside):
    room, spot = _room((230, 225, 215)), box(153, 140, 163, 180)
    hair = box(100, 100, 152, 220) if beside else box(20, 100, 70, 220)
    legs = box(150, 120, 200, 200) & ~spot
    drawn = room.copy()
    drawn[legs], drawn[spot] = HER, (90, 88, 84)
    assert shades.unfinished(_worn(room), hair, drawn, legs)[spot].all() != beside
