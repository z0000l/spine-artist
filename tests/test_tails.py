"""Her tail while she is drawn anew: it goes on to her where the old clothes hid it, and lies over her limbs where it did."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip('cv2')
from spine_artist.repose import tails  # noqa: E402
from spine_artist.repose.scene import Piece  # noqa: E402

SIZE = (300, 400)


def bow(first, last, wide=30):
    """A tail that lies in a bow, light along its outer side, with a dark line round it: premultiplied RGBA."""
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]].astype(np.float32)
    far, turn = np.hypot(rows - 300, cols - 200), np.degrees(np.arctan2(300 - rows, 200 - cols))
    off = far - 200
    alpha = np.clip(wide / 2 + .5 - np.abs(off), 0, 1) * ((turn >= first) & (turn <= last))
    paint = np.where((off > 5)[..., None], (150, 140, 130), (80, 76, 74)).astype(np.float32)
    paint[np.abs(off) > wide / 2 - 2] = 20
    return np.dstack([paint / 255 * alpha[..., None], alpha]).astype(np.float32), off, turn


def box(x0, y0, x1, y1):
    out = np.zeros(SIZE, bool)
    out[y0:y1, x0:x1] = True
    return out


def piece(index, slot, mask, alpha=1.):
    cover = np.float32(mask) * np.float32(alpha)
    return Piece(index, slot, np.s_[0:SIZE[0], 0:SIZE[1]], np.dstack([cover] * 4), cover, SIZE)


def test_a_tail_that_ended_under_the_old_clothes_goes_on_to_her_in_its_bend_with_its_stripe_and_its_line():
    whole, off, turn = bow(20, 100)
    _, _, on = bow(20, 160)
    her, gone = (turn > 125) & (np.abs(off) < 60), (turn > 100) & (turn < 125) & (np.abs(off) < 60)
    root = tails.root(whole, gone, her)
    between = (turn > 101) & (turn < 122)
    alpha, paint = root.sheet[..., 3] / 255, root.sheet[..., :3]
    # it fills the way to her, where the tail would have been, as wide as that and with nothing beside it
    assert alpha[between & (np.abs(off) < 10)].min() > .95 and alpha[between & (np.abs(off) > 21)].max() < .05
    light, dark = between & (off > 8) & (off < 10), between & (off < 0) & (off > -10)
    assert np.abs(np.median(paint[light], axis=0) - (150, 140, 130)).max() < 6 and np.abs(np.median(paint[dark], axis=0) - (80, 76, 74)).max() < 6
    edge = between & (alpha > .9) & (cv2.erode(np.uint8(alpha > .9), np.ones((3, 3), np.uint8)) == 0)
    assert np.median(paint[edge]) < 45
    # it goes on under her, and begins under the end of the tail and not all along it
    assert (root.mask & her).sum() > 200 and not (root.mask & (turn < 94)).any() and (root.mask & (turn > 97) & (turn < 100)).any()
    assert root.on[between & root.mask].min() < .2 and root.on[root.mask & her].min() > .9


@pytest.mark.parametrize('much', (.4, .8))
def test_a_tail_that_was_cut_off_aslant_keeps_its_bend_as_far_as_there_is_anything_of_it(much):
    whole, off, turn = bow(20, 160)
    slant = turn > 100 + off * much
    whole[slant] = 0
    # she lies outside of its bow, so that what goes on turns away from it
    gone, her = slant & (turn < 135) & (np.abs(off) < 90), (turn > 120) & (off > 40) & (off < 90)
    root = tails.root(whole, gone, her)
    cover = 1 - (1 - whole[..., 3]) * (1 - root.sheet[..., 3] / 255)
    firm, near = cover > .5, (turn > 85) & (turn < 112) & (np.abs(off) < 40)
    shut = cv2.morphologyEx(np.uint8(firm), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)) > 0
    assert (root.mask & her).any() and int((shut & ~firm & near).sum()) < 25


def test_a_tail_that_reaches_her_or_ends_in_the_open_does_not_go_on():
    whole, off, turn = bow(20, 100)
    assert tails.root(whole, turn > 200, (turn > 125) & (np.abs(off) < 60)) is None
    assert tails.root(whole, (turn > 100) & (turn < 125), (turn > 100) & (np.abs(off) < 60)) is None


def test_what_goes_on_moves_as_the_tail_at_its_end_and_as_she_does_where_it_reaches_her():
    on = np.zeros(SIZE, np.float32)
    on[100:110, 100:200] = np.linspace(0, 1, 100)
    root = tails.Root(np.zeros(SIZE + (4,), np.float32), on, on > 0)
    row = lambda *share: lambda points: np.repeat(np.float32([share]), len(points), 0)
    got = tails.hung(root, row(1, 0), row(0, 1))(np.array([[101., 105.], [150., 105.], [199., 105.], [150., 180.]]))
    assert got[0, 0] > .99 and got[2, 1] > .99 and .4 < got[1, 0] < .6 and np.allclose(got[3], got[1], atol=.02) and np.allclose(got.sum(1), 1)


def test_which_is_nearer_is_told_along_a_tail_and_not_across_from_one_end_of_it_to_the_other():
    _, off, turn = bow(0, 180)
    ring = (np.abs(off) < 12) & (turn > 0) & (turn < 180) | box(0, 280, 400, 300)       # (closed to a ring at the bottom)
    ring &= ~box(150, 270, 160, 300)
    spot = tails.nearer(ring, box(120, 280, 150, 300), box(160, 280, 190, 300))
    assert spot[285, 40] and spot[int(300 - 200 * np.sin(np.radians(60))), int(200 - 200 * np.cos(np.radians(60)))] and not spot[285, 340]


def test_a_tail_lies_over_her_new_limbs_only_where_it_lay_over_her_old_ones():
    tail = box(20, 100, 380, 120)
    pieces = [piece(0, 'floor', box(0, 0, 400, 300)), piece(1, 'her_shadow', box(0, 90, 400, 130), .6), piece(2, 'foot', box(30, 90, 60, 130)),
              piece(3, 'coat_back', box(300, 90, 390, 130)), piece(4, 'tail', tail), piece(5, 'ribbon', box(120, 95, 150, 125)),
              piece(6, 'thigh', box(330, 90, 350, 130))]
    old, limbs = {'her_shadow', 'foot', 'coat_back', 'thigh'}, {'foot', 'thigh'}
    ((what, spot),) = tails.over_her(pieces, {'tail', 'ribbon'}, old, limbs, box(60, 80, 100, 140))
    # (as far as the ribbon that lies on it, and not beyond, where nothing new is near it)
    assert what.slot == 'tail' and spot[110, 25:118].all() and not spot[:, 120:].any()
    assert tails.over_her(pieces, {'tail', 'ribbon'}, old, limbs, box(330, 80, 380, 140)) == []
    assert tails.over_her([p for p in pieces if p.slot != 'foot'], {'tail'}, old, limbs, box(0, 80, 400, 140)) == []


def test_a_tail_does_not_end_on_her_and_keeps_its_side_from_one_of_her_outlines_to_the_next():
    tail = box(20, 100, 300, 120)
    pieces = [piece(0, 'floor', box(0, 0, 400, 300)), piece(1, 'foot', box(30, 90, 60, 130)), piece(2, 'tail', tail), piece(3, 'coat', box(300, 90, 390, 130))]
    old, limbs, goes_on = {'foot', 'coat'}, {'foot'}, box(292, 98, 390, 122)
    foot, thigh = box(40, 80, 80, 140), box(150, 80, 340, 140)
    # it went over her foot and out of sight under her coat: now her thigh lies there, and the tail comes out from under that
    ((_, spot),) = tails.over_her(pieces, {'tail'}, old, limbs, foot | thigh, goes_on)
    assert spot[110, 22:90].all() and not (spot & thigh).any()
    assert tails.over_her(pieces, {'tail'}, old, limbs, thigh, goes_on) == []
    # nor does it change its side in the middle of a leg that lies half way
    ((_, spot),) = tails.over_her(pieces, {'tail'}, old, limbs, box(120, 80, 185, 140), goes_on)
    assert spot[110, 120:185].all()


class Rig:
    """Bones as (name, the name of the one above) and slots as the bone each hangs on."""

    def __init__(self, bones, slots):
        self.rig = {'bones': [{'name': name, 'parent': up} for name, up in bones], 'slots': [{'name': name} for name in slots]}
        self.number, self.slots = {name: i for i, (name, _) in enumerate(bones)}, slots

    def bound(self, slots):
        return {slot: [[self.number[self.slots[slot]], 1.]] for slot in slots}


BONES = [('root', None), ('hip', 'root'), ('head', 'hip'), ('tail1', 'hip'), ('tail2', 'tail1'), ('wing1', 'root'), ('thigh', 'hip'), ('lap', 'thigh'),
         ('lap_tail', 'lap'), ('ik', 'thigh'), ('rail', 'root'), ('perch', 'rail'), ('skirt', 'hip'), ('strap', 'hip')]
HERS = {0, 1, 2, 6}


def test_a_tail_of_her_own_is_told_from_a_cats_and_a_birds():
    rig = Rig(BONES, {'face': 'head', 'tail': 'tail2', 'R_Wing_01': 'wing1', 'tail_2b': 'skirt', 'skirt_01': 'skirt', 'Cat_01_Body': 'lap', 'Cat_01_Tail_01': 'ik',
                      'tail_9': 'lap_tail', 'Bird_Body': 'perch', 'bird_tail': 'rail'})
    assert tails.of_her(rig, HERS) == {'tail', 'R_Wing_01', 'tail_2b'}


def test_what_hangs_on_her_tail_goes_with_it_and_what_hangs_on_her_does_not():
    rig = Rig(BONES, {'face': 'head', 'tail': 'tail1', 'bow_01': 'tail2', 'skirt_01': 'skirt', 'leg': 'thigh', 'coat': 'hip'})
    assert tails.with_all(rig, {'tail', 'bow_01', 'skirt_01', 'leg', 'coat'}, HERS) == {'tail', 'bow_01'}
    assert tails.with_all(rig, {'bow_01', 'leg', 'coat'}, HERS) == set()


def test_a_lock_a_ribbon_a_bag_and_a_shadow_are_no_tail():
    rig = Rig(BONES, {'face': 'head', 'hair_tail_01': 'head', 'L_Head_acc_Wing': 'head', 'R_Bag_Wing': 'strap', 'coat_tail': 'skirt', 'Tail_Shadow': 'tail2', 'tail': 'tail1'})
    assert tails.of_her(rig, HERS) == {'tail'}


def test_what_is_called_a_tail_or_a_wing_on_the_bone_of_her_head_is_a_pigtail_and_no_tail_of_hers():
    rig = Rig(BONES + [('pig1', 'head'), ('pig2', 'pig1')], {'face': 'head', 'tail': 'tail1', 'L_Tail': 'pig2', 'R_Wing': 'head'})
    assert tails.of_her(rig, HERS, 2) == {'tail'}
    assert tails.of_her(rig, HERS) == {'tail', 'L_Tail', 'R_Wing'}, 'without a head the names say it'


def test_what_hangs_on_a_pigtail_does_not_go_with_her_tail():
    rig = Rig(BONES + [('pig', 'head')], {'face': 'head', 'tail': 'tail1', 'bow_01': 'tail2', 'L_Tail': 'pig', 'bow_02': 'pig'})
    assert tails.with_all(rig, {'tail', 'bow_01', 'L_Tail', 'bow_02'}, HERS, 2) == {'tail', 'bow_01'}


def test_her_own_name_on_her_tail_and_on_her_chair_does_not_make_it_the_chairs():
    rig = Rig(BONES, {'Aru_Face': 'head', 'Aru_Tail': 'tail1', 'Aru_Chair': 'rail'})
    assert tails.of_her(rig, HERS, 2) == {'Aru_Tail'}


def test_a_tail_owns_its_main_bones_and_not_a_bone_of_the_room_it_is_bound_to_a_little():
    bones = [{'name': 'root'}, {'name': 'BG', 'parent': 'root'}, {'name': 'tail', 'parent': 'root'}, {'name': 'lamp', 'parent': 'BG'},
             {'name': 'bow', 'parent': 'tail'}]
    hang = {'Tail_01': [[2, .9, 1, .1]], 'Lamp': [[3, 1.]], 'Tail_bow': [[4, 1.]]}
    moments = SimpleNamespace(rig={'bones': bones}, bound=lambda slots: {slot: hang[slot] for slot in slots})
    assert tails.hung_with(moments, ['Tail_01'], ['Lamp', 'Tail_bow']) == {'Tail_bow'}
