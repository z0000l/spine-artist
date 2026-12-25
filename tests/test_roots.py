"""Her hair where what she wore in it was taken off, and behind her neck, each on a picture made for it."""

import numpy as np
import pytest

pytest.importorskip('cv2')
from spine_artist.repose import roots  # noqa: E402

SHAPE = (240, 300)
HAIR, INK, WALL = (150, 100, 90), (50, 25, 25), (90, 110, 130)
FACE = 100.         # px: how large the face is in these pictures


def box(left, top, right, bottom):
    out = np.zeros(SHAPE, bool)
    out[top:bottom, left:right] = True
    return out


def lock(body, unlined=None):
    """A lock of hair with its line all round, but where `unlined`; and the uppermost piece at each pixel."""
    inner = body.copy()
    for shift in ((3, 0), (-3, 0), (0, 3), (0, -3)):
        inner &= np.roll(body, shift, (0, 1))
    line = body & ~inner
    if unlined is not None:
        line &= ~unlined
    colour = np.full(SHAPE + (3,), WALL, np.float32)
    colour[body], colour[line] = HAIR, INK
    return colour, np.where(body, 5, -1).astype(np.int32)


def mended(colour, top, taken):
    out, large = roots.found(colour, top, np.where(taken, 9, -1).astype(np.int32), {5: 'hair'}, FACE)
    mask = np.any([np.zeros(SHAPE, bool), *(mend.mask(SHAPE) for mend in out)], axis=0)
    return out, mask, large


def test_a_straight_cut_is_led_round_and_lined():
    body = box(100, 80, 140, 200)
    colour, top = lock(body, box(103, 0, 137, 90))
    out, mask, large = mended(colour, top, box(90, 50, 150, 90))
    assert len(out) == 1 and not large and out[0].index == 5 and out[0].slot == 'hair'
    above = mask & ~body
    assert above[75, 120] and not above[:60].any() and not above[:, :98].any() and not above[:, 142:].any()
    x, y = out[0].at
    paint = np.zeros(SHAPE + (3,))
    paint[y:y + out[0].picture.shape[0], x:x + out[0].picture.shape[1]] = out[0].picture[..., :3]
    highest = np.flatnonzero(above[:, 120])[0]
    assert paint[highest + 1, 120].sum() < paint[78, 120].sum(), 'its edge is a line, its inside the paint of the lock'
    assert np.abs(paint[78, 120] - HAIR).max() < 12


def test_a_notch_between_two_locks_is_filled():
    body = box(80, 80, 180, 200)
    rows, cols = np.mgrid[:SHAPE[0], :SHAPE[1]]
    notch = (rows < 110 - np.abs(cols - 130) * 1.5) & (rows >= 80)
    colour, top = lock(body & ~notch, box(105, 0, 155, 115))
    out, mask, _ = mended(colour, top, box(95, 60, 165, 115))
    assert out and mask[90, 130] and not mask[40:70].any()


def test_an_end_with_its_own_line_stays():
    colour, top = lock(box(100, 80, 140, 200))
    assert not mended(colour, top, box(90, 50, 150, 84))[0]


def test_an_end_that_nothing_hid_stays():
    colour, top = lock(box(100, 80, 140, 200), box(103, 0, 137, 90))
    assert not mended(colour, top, box(0, 0, 0, 0))[0]


def test_a_gap_too_large_for_a_mend_is_left():
    colour, top = lock(box(60, 120, 240, 220), box(64, 0, 236, 130))
    out, _, large = mended(colour, top, box(50, 90, 250, 130))
    assert not out and large


def test_a_hole_in_her_hair_is_filled_without_a_line():
    body = box(80, 80, 180, 200) & ~box(120, 120, 136, 140)
    colour, top = lock(body)
    out, mask, _ = mended(colour, top, box(100, 100, 160, 160))
    assert out and mask[121:139, 121:135].all()


# --- her hair down her back


HEAD = {'at': [150., 60.], 'mouth': [150., 80.], 'up': [0., -1.], 'size': FACE}
SHOULDERS = np.array((150., 130.))


def neck(hair, hid, face=box(120, 0, 180, 95)):
    back = np.where(hair, 3, -1).astype(np.int32)
    colour = np.where(hair[..., None], HAIR, WALL).astype(np.float32)
    out = roots.joined(colour, back, hair | face, hid, HEAD, {3: 'back hair'}, SHOULDERS)
    return out, np.any([np.zeros(SHAPE, bool), *(mend.mask(SHAPE) for mend in out)], axis=0)


def test_hair_on_both_sides_of_her_neck_goes_on_behind_it():
    out, mask = neck(box(90, 50, 120, 170) | box(180, 50, 210, 170), box(100, 90, 200, 180))
    assert len(out) == 1 and out[0].behind and out[0].index == 3
    assert mask[95:125, 125:175].all() and not mask[140:].any() and not mask[:85].any()


def test_a_bar_across_the_open_between_two_locks_is_not_made():
    assert not neck(box(90, 50, 120, 170) | box(180, 50, 210, 170), box(100, 90, 200, 180), face=box(0, 0, 0, 0))[0]


def test_hair_on_one_side_only_does_not():
    assert not neck(box(90, 50, 120, 170), box(100, 90, 200, 180))[0]


def test_what_the_old_clothes_did_not_hide_is_left():
    assert not neck(box(90, 50, 120, 170) | box(180, 50, 210, 170), box(0, 0, 0, 0))[0]


def test_two_thin_strands_are_no_hair_down_her_back():
    assert not neck(box(108, 50, 116, 170) | box(184, 50, 192, 170), box(100, 90, 200, 180))[0]


def test_hair_that_ends_with_its_own_line_beside_her_neck_is_left():
    hair = box(90, 50, 120, 170) | box(180, 50, 210, 170)
    colour = np.where(hair[..., None], HAIR, WALL).astype(np.float32)
    colour[hair & ~(box(93, 53, 117, 167) | box(183, 53, 207, 167))] = INK
    back, hid = np.where(hair, 3, -1).astype(np.int32), box(100, 90, 200, 180)
    assert not roots.joined(colour, back, hair | box(120, 0, 180, 95), hid, HEAD, {3: 'hair'}, SHOULDERS)


def test_the_room_that_a_drawing_has_where_her_hair_was_mended_is_none_of_her():
    out, mask = neck(box(90, 50, 120, 170) | box(180, 50, 210, 170), box(100, 90, 200, 180))
    was = np.full(SHAPE + (3,), WALL, np.float32)
    drawn = np.where(box(125, 90, 150, 125)[..., None], WALL, HAIR).astype(np.float32)
    again = roots.room_again(drawn, was, out, 20)
    assert again[100, 135] and not again[100, 165] and not (again & ~mask).any()


def test_the_line_round_her_neck_stays_beside_the_room_that_a_drawing_has_there_in_her_shade():
    out, mask = neck(box(90, 50, 120, 170) | box(180, 50, 210, 170), box(100, 90, 200, 180))
    was = np.full(SHAPE + (3,), WALL, np.float32)
    line, body = box(148, 90, 151, 170), box(151, 90, 170, 170)
    drawn = np.where(box(125, 90, 148, 170)[..., None], np.multiply(WALL, .7), HAIR).astype(np.float32)
    drawn[line], drawn[body] = INK, (235, 200, 190)
    again = roots.room_again(drawn, was, out, 20, line | body)
    room = box(127, 96, 148, 125) & mask
    assert again[room].all() and not again[line | body].any()


def test_the_sheet_behind_her_neck_goes_on_under_her_head_where_it_is_not_seen():
    out, mask = neck(box(90, 50, 120, 170) | box(180, 50, 210, 170), box(100, 90, 200, 180))
    (x, y), picture = out[0].at, out[0].picture
    # (her face ends at row 95: so far under it as `NODS` of its size the sheet is painted, and no farther)
    assert picture[85 - y, 150 - x, 3] == 255 and picture[75 - y, 150 - x, 3] == 0
    assert mask[100, 150] and not mask[85, 150]
