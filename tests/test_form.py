"""The plain form that stands in for her body while new clothes are drawn: how wide it is, where each limb runs and what lies
in front of it."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('cv2')
from spine_artist.repose import build, form  # noqa: E402
from spine_artist.repose.masks import grow  # noqa: E402
from spine_artist.repose.scene import Piece  # noqa: E402

SIZE = (400, 300)
NONE = np.zeros(SIZE, bool)


def box(left, top, right, bottom):
    out = NONE.copy()
    out[top:bottom, left:right] = True
    return out


def waist(wide=60., head=(150., 40.), length=300., at=200):
    return build.Waist(build.Axis(np.array(head), np.array((0., 1.)), length), at, wide)


def wide(mask, row):
    return int(mask[row].sum())


# --- her trunk


def test_her_trunk_is_as_wide_as_she_is_under_a_wide_dress_and_goes_down_with_the_skirt():
    dress = box(60, 50, 240, 400)
    trunk, starts = form._trunk(waist(), dress, 20, ~dress, dress)
    assert abs(wide(trunk, 240) - 60) <= 3, 'the waist'
    assert 64 < wide(trunk, 150) < 80 and 64 < wide(trunk, 300) < 78, 'hardly wider above it and at the hips'
    assert wide(trunk, 44) <= 36, 'the neck'
    assert abs(np.nonzero(trunk[390])[0].mean() - 150) < 4, 'straight down where the skirt hangs down'
    left, right = sorted((starts['arm', side] for side in (-1, 1)), key=lambda spot: spot[0])
    assert 115 < left[0] < 135 and 165 < right[0] < 185 and trunk[int(left[1]), int(left[0])], 'where her arms begin'


def test_seated_she_goes_on_to_the_side_the_skirt_lies_on():
    dress, lap = box(100, 50, 200, 300), box(0, 280, 160, 400)
    trunk, _ = form._trunk(waist(), dress, 20, ~(dress | lap), dress | lap)
    assert np.nonzero(trunk[380])[0].mean() < 110


def test_she_is_no_wider_than_the_clothes_were_and_their_gaps_are_none_of_hers():
    dress = box(135, 50, 240, 400) & ~box(135, 150, 160, 158)
    trunk, _ = form._trunk(waist(), dress, 20, ~dress, NONE)
    assert not trunk[100:250, :133].any(), 'the room beside the old clothes was in sight'
    assert trunk[150:158, 156:160].all(), 'a gap between two straps'


def test_she_ends_before_the_hair_the_still_shows_behind_her_though_a_ribbon_lies_beyond_it():
    dress, hair, ribbon = box(125, 50, 240, 400), box(105, 50, 125, 400), box(85, 50, 105, 400)
    trunk, _ = form._trunk(waist(80.), dress | ribbon, 20, hair, NONE)
    free, _ = form._trunk(waist(80.), dress | ribbon, 20, NONE, NONE)
    assert free[100:350, 105:120].any(), 'she is built as wide as that'
    assert not (trunk & hair)[60:380].any()


def test_a_small_hole_of_her_skirt_cuts_no_notch_into_her():
    dress = box(60, 50, 240, 400)
    trunk, _ = form._trunk(waist(), dress, 20, ~dress | box(130, 300, 135, 305), dress)
    assert wide(trunk, 302) >= wide(trunk, 290) - 4


def joints(shoulders=((190., 80.), (110., 80.)), hips=((170., 230.), (130., 230.)), sure=.6):
    out = np.zeros((17, 3))
    out[[5, 6, 11, 12]] = [(*spot, sure) for spot in (*shoulders, *hips)]
    return out


def test_her_shoulders_and_hips_make_the_trunk_however_wide_a_coat_or_narrow_a_belt_is():
    ends = form.told(joints(), np.array((150., 45.)), 20)
    trunk, starts = form._by_joints(ends, np.array((150., 45.)), 20, 0, box(20, 50, 280, 400), NONE, NONE)
    thin, _ = form._by_joints(ends, np.array((150., 45.)), 20, 0, box(140, 50, 160, 400), NONE, NONE)
    for name, one in (('under a coat', trunk), ('under a belt', thin)):
        assert 76 <= wide(one, 88) <= 120, f'as broad as her shoulders {name}'
        assert 40 <= wide(one, 225) <= 90, f'and as her hips {name}'
    # (a model draws a loose shirt along this outline: no broader at her chest than her shoulders' joints are apart, hardly narrower below)
    chest, waist = wide(thin, 125), wide(thin, 162)
    assert chest <= 1.12 * 80 and waist > .78 * chest, 'a plain shape, nearly straight from her shoulders to her hips'
    left, right = sorted((starts['arm', side] for side in (-1, 1)), key=lambda spot: spot[0])
    assert abs(left[0] - 110) < 12 and abs(right[0] - 190) < 12, 'her arms begin at her shoulders'


def test_puffed_sleeves_make_no_broader_shoulders():
    ends = form.told(joints(((290., 80.), (10., 80.))), np.array((150., 45.)), 20)
    trunk, _ = form._by_joints(ends, np.array((150., 45.)), 20, 0, box(0, 50, 300, 400), NONE, NONE)
    assert wide(trunk, 88) < 180


@pytest.mark.parametrize('which', [joints(sure=.2), joints(hips=((170., 100.), (130., 100.))),
                                   joints(((190., 280.), (110., 280.)), ((170., 399.), (130., 399.))), None])
def test_joints_that_are_not_sure_or_cannot_be_hers_are_none(which):
    assert form.told(which, np.array((150., 45.)), 20) is None


def test_a_face_half_covered_tells_of_too_narrow_a_wrist_and_her_shoulders_measure_instead():
    assert form.told(joints(), np.array((150., 10.)), 14) is not None


def test_hips_that_are_not_sure_count_where_they_lie_on_her():
    faint, chin = joints(), np.array((150., 45.))
    faint[[11, 12], 2] = .22
    assert form.told(faint, chin, 20, box(50, 200, 250, 260)) is not None
    assert form.told(faint, chin, 20, NONE) is None


def test_one_hip_that_is_known_tells_the_other_by_her_other_side():
    one, chin = joints(), np.array((150., 45.))
    one[11], one[12] = (170, 230, .32), (30, 390, .1)
    _, hips = form.told(one, chin, 20, box(150, 200, 250, 260))
    assert np.allclose(hips, [(170, 230), (90, 230)]), 'as far from the first as her shoulders are apart'
    assert form.told(one, chin, 20, NONE) is None


def test_a_joint_on_a_hand_is_no_shoulder():
    assert form.told(joints(), np.array((150., 45.)), 20, hands=box(180, 70, 200, 90)) is None


def test_two_shoulders_that_each_have_a_hand_within_a_wrist_are_two_fists():
    chin = np.array((150., 45.))
    both = box(80, 70, 100, 90) | box(200, 70, 220, 90)
    assert form.told(joints(), chin, 20, hands=both) is None
    assert form.told(joints(), chin, 20, hands=box(200, 70, 220, 90)) is not None, 'one hand near one shoulder'


def test_her_face_is_the_one_at_her_head_however_many_a_segmenter_sees():
    hers, cat = box(100, 60, 160, 120), box(230, 300, 290, 380)
    assert (form.her_face(hers | cat, np.array((130., 130.))) == hers).all()
    parted = hers & ~box(128, 0, 132, 400)
    assert (form.her_face(parted | cat, np.array((130., 130.))) == parted).all(), 'a lock across it'
    halved = hers & ~box(0, 88, 300, 100)
    assert (form.her_face(halved | cat, np.array((130., 121.))) == halved).all(), 'a hand across it'
    ear, side = box(100, 50, 125, 95), box(150, 55, 230, 135)
    assert (form.her_face(ear | side | cat, np.array((108., 70.))) == (ear | side)).all(), 'her ear, seen from the side'


def test_a_waist_the_old_clothes_say_nothing_of_makes_no_trunk():
    trunk, starts = form._trunk(waist(), NONE, 20, NONE, NONE)
    assert not trunk.any() and not starts


def worn_by(worn):
    """A scene with those old pieces, all of her trunk, and what tells of her there."""
    pieces = [Piece(n, slot, np.s_[0:SIZE[0], 0:SIZE[1]], np.dstack([np.float32(mask)] * 4), np.float32(mask), SIZE)
              for n, (slot, mask) in enumerate(worn.items())]
    scene = SimpleNamespace(size=SIZE, everything=(0, 0, SIZE[1], SIZE[0]), painted=lambda: (0, 0, SIZE[1], SIZE[0]),
                            attachments=[{'slot': slot} for slot in worn],
                            pieces=lambda away, place: [piece for piece in pieces if piece.slot not in away])
    moments = SimpleNamespace(still={'bones': [[0, 0, 0, 0, 40., 100.]]}, pixels=lambda points, place: points)
    clothes = SimpleNamespace(groups={'trunk': list(worn)}, old=set(worn), hands=set(), wrists=NONE, bare=np.zeros(SIZE + (3,)))
    return scene, moments, {'head': 0, 'slots': set(worn)}, clothes


def lying(body=NONE, **more):
    """Her trunk when she lies with her head to the left and her dress to the right of it: no joint and no waist is known."""
    scene, moments, figure, clothes = worn_by({'dress': box(50, 60, 220, 140)} | more)
    return form.form(scene, moments, figure, clothes, {'trunk': {'slots': set()}}, {}, None, body, 20, NONE).shapes['trunk']


def test_one_who_lies_with_no_joint_or_waist_to_go_by_has_her_trunk_where_the_pieces_of_it_lie():
    trunk = lying()
    assert trunk[100, 70:190].all() and not (trunk & ~grow(box(50, 60, 220, 140), 4)).any()


def test_a_shadow_among_the_pieces_of_her_trunk_does_not_turn_it():
    trunk = lying(dress_shadow=box(50, 140, 110, 400))
    assert trunk[100, 70:190].all() and not trunk[220:].any()


def test_a_weapon_that_lies_across_her_is_none_of_her_trunk():
    trunk = lying(Rifle_01=box(50, 140, 110, 400))
    assert trunk[100, 70:190].all() and not trunk[220:].any()


def test_what_lies_apart_from_the_place_below_her_chin_is_none_of_her_trunk():
    trunk = lying(cover=box(200, 220, 300, 400))
    assert trunk[100, 70:190].all() and not trunk[220:].any()


@pytest.mark.parametrize('hanging', ['skirt', 'B_ribbon_01'])
def test_her_hips_are_where_her_bodice_ends_and_not_where_her_skirt_or_a_ribbon_has_gone(hanging):
    scene, moments, figure, clothes = worn_by({'dress': box(50, 60, 220, 140), hanging: box(180, 140, 260, 380)})
    trunk, _ = form._her_trunk(scene, moments, figure, clothes, None, NONE, 20, NONE, NONE)
    assert trunk[100, 70:190].all() and not trunk[250:].any()


def test_the_joints_her_clothes_tell_are_taken_before_the_clothes_as_they_are():
    dress = box(40, 20, 230, 200)
    trunk = lying(dress, dress=dress)
    assert trunk.any() and trunk.sum() < .8 * dress.sum(), 'a body is narrower than what hangs on it'


def test_a_skirt_to_one_side_does_not_bend_her_trunk_that_way():
    top, skirt = box(120, 50, 180, 290), box(180, 180, 290, 330)
    scene, moments, figure, clothes = worn_by({'top': top, 'skirt': skirt})
    moments.still['bones'][0][4:6] = 150., 40.
    trunk, _ = form._her_trunk(scene, moments, figure, clothes, waist(), top | skirt, 20, NONE, NONE)
    assert abs(np.nonzero(trunk[240])[0].mean() - 150) < 4


def test_a_hand_or_an_arm_the_rig_leaves_to_her_trunk_sets_neither_its_place_nor_its_shape():
    scene, moments, figure, clothes = worn_by(
        {'dress': box(50, 60, 220, 140), 'hand_01': box(60, 140, 130, 400), 'upperarm': box(130, 140, 200, 400)})
    trunk, level = form.trunk(scene, moments, figure, clothes, None, NONE, 20, NONE)
    assert level == 0, 'the place of her dress'
    assert trunk[100, 70:190].all() and not trunk[220:].any()


def test_a_close_up_that_ends_above_her_hips_has_her_trunk_go_on_from_her_shoulders():
    scene, moments, figure, clothes = worn_by({'Neck': box(140, 60, 160, 75), 'L_Sleeve': box(60, 75, 240, 300)})
    clothes.groups = {'trunk': ['Neck'], 'arm_L': ['L_Sleeve']}
    moments.still = {'bones': [[0, 0, 0, 0, 150., 60.]]}
    at = np.zeros((17, 3))
    at[5], at[6], at[11], at[12] = (190, 95, .6), (110, 95, .6), (170, 230, .1), (130, 230, .1)
    tall = {'neck': 25., 'trunk': 150., 'shoulders': 80., 'hips': 45.}
    trunk, _ = form.trunk(scene, moments, figure, clothes, None, NONE, 12, NONE, at.tolist(), tall=tall)
    rows = np.flatnonzero(trunk.any(1))
    assert rows[0] < 70 and rows[-1] > 200 and wide(trunk, 100) > 70, 'as broad as her shoulders are and on down'
    at[5, 2] = .2
    assert form.trunk(scene, moments, figure, clothes, None, NONE, 12, NONE, at.tolist(), tall=tall)[0].sum() < trunk.sum()


def test_a_waist_whose_bones_lie_outside_a_close_up_does_not_take_her_trunk_away():
    # (what she wears lies all round her chin there, so its pieces do not tell which way she goes either)
    scene, moments, figure, clothes = worn_by({'dress': box(50, 100, 250, 300)})
    moments.still, body = {'bones': [[0, 0, 0, 0, 149.5, 199.5]]}, box(90, 210, 210, 300)
    beside = build.Waist(build.Axis(np.array((900., 60.)), np.array((0., -1.)), 300.), 200, 60.)
    tall = {'neck': 25., 'trunk': 150., 'shoulders': 80., 'hips': 45.}
    assert not form._her_trunk(scene, moments, figure, clothes, beside, body, 12, NONE, NONE)[0].any()
    trunk, _ = form.trunk(scene, moments, figure, clothes, beside, body, 12, NONE, tall=tall)
    assert wide(trunk, 280) > 40


@pytest.mark.parametrize('beside', [{'R_Outerwear_01': box(40, 100, 220, 400)}, {'Socks': box(50, 140, 110, 400)}])
def test_neither_a_jacket_spread_out_under_her_nor_her_socks_say_which_way_she_lies(beside):
    scene, moments, figure, clothes = worn_by({'dress': box(50, 60, 220, 140)} | beside)
    trunk, _ = form.trunk(scene, moments, figure, clothes, None, NONE, 20, NONE)
    assert trunk[100, 70:190].all() and not trunk[200:].any()


def test_what_she_holds_is_none_of_her_trunk():
    scene, moments, figure, clothes = worn_by({'dress': box(50, 60, 220, 140), 'book': box(50, 140, 110, 400)})
    trunk, level = form.trunk(scene, moments, figure, clothes, None, NONE, 20, NONE, held=['book'])
    assert level == 0 and not trunk[220:].any()


def test_her_hips_are_no_farther_down_than_she_is_long_however_far_her_dress_goes_on():
    chin = np.array((40., 100.))
    for right, least in ((150, 70), (300, 79)):
        chest, hips = (ends.mean(0) for ends in form._by_pieces(box(50, 75, right, 125), chin, 10.))
        assert least <= hips[0] - chest[0] <= 80.5 and abs(hips[1] - 100) < 2, right


def test_a_coat_that_lies_spread_all_round_her_head_does_not_tell_her_trunk():
    assert form._by_pieces(box(50, 100, 250, 300), np.array((149.5, 199.5)), 10.) is None


# --- her limbs


def _limb(sleeve, hand, joints=(), begins=(60, 60), trunk=NONE, thick=20, wrist=NONE):
    begins = None if begins is None else np.array(begins, float)
    return form._limb('arm', sleeve, hand, wrist, np.array(joints, float).reshape(-1, 2), trunk, begins, thick)


def test_an_arm_in_a_wide_sleeve_is_as_wide_as_an_arm_and_ends_in_its_hand():
    sleeve, hand = box(20, 40, 100, 300), box(45, 296, 75, 330)
    arm = _limb(sleeve, hand)
    assert all(26 <= wide(arm, row) <= 36 for row in (80, 120, 160, 200)), [wide(arm, row) for row in (80, 120, 160, 200)]
    assert (grow(arm, 3) & hand).any() and not arm[330:].any()


def test_an_arm_goes_on_to_the_glove_through_the_bare_wrist_that_goes_with_the_sleeve():
    sleeve, wrist, glove = box(20, 40, 100, 200), box(46, 196, 74, 264), box(44, 260, 76, 300)
    arm = _limb(sleeve, glove, wrist=wrist)
    assert all(wide(arm, row) >= 16 for row in (190, 215, 240, 258)), [wide(arm, row) for row in (190, 215, 240, 258)]
    assert not (arm & ~grow(sleeve | wrist | glove, 10)).any()


def test_an_arm_goes_round_the_elbow_of_its_sleeve():
    sleeve, hand = box(20, 40, 90, 300) | box(20, 230, 220, 300), box(216, 250, 250, 280)
    arm = _limb(sleeve, hand)
    assert arm[262, 200] and arm[90, 55] and not arm[150, 130], 'down and then across, not the short way'


def test_the_rigs_own_bones_are_followed_when_the_sleeve_lies_along_them():
    sleeve, hand = box(20, 40, 90, 300) | box(20, 230, 220, 300), box(216, 250, 250, 280)
    arm = _limb(sleeve, hand, ((55, 90), (50, 262), (230, 266)))
    assert arm[262, 50] and arm[200, 50] and arm[60, 55], 'from where the sleeve begins, above the first bone'


def test_a_sleeve_that_lies_close_says_itself_how_wide_she_is():
    sleeve = box(40, 40, 72, 300)
    arm = _limb(sleeve, NONE)
    assert (arm & ~sleeve).sum() == 0 and arm.sum() > .95 * sleeve.sum()


def test_a_sleeve_without_a_hand_is_followed_to_its_far_end():
    arm = _limb(box(20, 40, 100, 300), NONE)
    assert arm[270].any() and wide(arm, 160) < 40


def test_an_arm_out_of_sight_is_no_longer_than_an_arm_however_far_its_sleeve_hangs_down():
    for joints in ((), ((60, 60), (60, 370))):
        arm = _limb(box(20, 40, 100, 380), NONE, joints, thick=16)
        assert arm[100:210, 60].all() and not arm[260:].any()


def test_the_way_through_a_sleeve_is_not_cut_short_across_her_trunk():
    trunk = box(60, 40, 200, 260)
    sleeve, hand = box(20, 40, 90, 300) | box(20, 230, 220, 300), box(196, 226, 226, 250)
    arm = _limb(sleeve, hand, trunk=trunk)
    assert arm[240, 150] and not arm[140, 130]


def test_an_arm_that_crosses_her_begins_at_its_own_shoulder():
    left, right = np.array((60., 60.)), np.array((200., 60.))
    across = box(50, 60, 90, 90) | box(80, 70, 260, 100)
    assert form._side([left, right], across, np.array([(66., 70.), (240., 85.)]), 20) is left
    assert form._side([left, right], across, np.array([(250., 85.)]), 20) is right, 'the bone of a hand says nothing of it'
    assert form._side([left, right], across, np.zeros((0, 2)), 20) is right


def test_a_hole_in_a_shape_is_filled_and_a_bay_or_the_ground_beyond_it_is_not():
    shape = box(100, 0, 200, 400) & ~box(140, 200, 150, 220) & ~box(180, 300, 200, 320)       # (from edge to edge of the picture)
    whole = form._whole(shape)
    assert whole[210, 145] and not whole[310, 190] and not whole[200, 50] and not whole[200, 250]
    assert whole.sum() == shape.sum() + 200


def test_a_trunk_the_old_pose_has_short_is_made_as_long_as_her_head_says():
    """One who lies away from the viewer shows little of her trunk; a new pose need not."""
    rows, cols = np.mgrid[:400, :600]
    chin, short = np.array([100., 200.]), (cols >= 100) & (cols < 170) & (abs(rows - 200) < 30)
    tall = {'neck': 25., 'trunk': 150., 'shoulders': 60., 'hips': 45.}
    out = form.as_long(short, chin, 12., tall, 0., short & False)
    reach = np.flatnonzero(out.any(0)).max()
    assert 240 < reach < 300 and out[200, 110:240].all() and not out[:, 320:].any()
    whole = (cols >= 100) & (cols < 280) & (abs(rows - 200) < 30)
    assert (form.as_long(whole, chin, 12., tall, 0., short & False) == whole).all(), 'one that is long enough stays as it is'
    # (nor is one short that the picture's edge cuts)
    cut = box(120, 330, 180, SIZE[0])
    assert (form.as_long(cut, np.array([150., 325.]), 12., tall, 0., short & False) == cut).all()
    cut[390:] = False
    assert (form.as_long(cut, np.array([150., 325.]), 12., tall, 0., short & False, (0, 0, 300, 390)) == cut).all()


# --- her trunk as the model is shown it


def test_her_neck_comes_out_under_her_jaw_wherever_the_rig_has_her_head_bone():
    face, worn = box(120, 40, 180, 100), box(80, 100, 220, 300)
    for bone in ((150., 60.), (150., 72.), (150., 99.)):
        assert form._jaw(face, np.array(bone), worn)[1] >= 97, 'between her eyes, at her nose or at her chin'
    assert (form._jaw(NONE, np.array((150., 60.)), worn) == (150., 60.)).all(), 'the bone when no face tells'
    assert form._face('face_01') and form._face('head_base') and not form._face('back head') and not form._face('head_hair')


def test_seen_from_her_side_her_shoulders_lie_one_behind_the_other_and_she_is_not_thin():
    ends = np.array([[[150., 80.], [150., 96.]], [[150., 228.], [150., 236.]]])
    tall = {'neck': 25., 'trunk': 150., 'shoulders': 100., 'hips': 70.}
    trunk, _ = form._by_joints(ends, np.array((140., 45.)), 20, 0, NONE, NONE, NONE, tall)
    assert wide(trunk, 130) >= 48 and all(wide(trunk, row) >= 30 for row in range(60, 220)), 'and her neck is not crossed'


def test_a_shoulder_she_has_up_by_her_chin_leaves_no_notch_beside_her_neck():
    ends = np.array([[[200., 92.], [100., 140.]], [[170., 300.], [130., 300.]]])
    trunk, _ = form._by_joints(ends, np.array((150., 90.)), 20, 0, NONE, NONE, NONE)
    top = np.array([np.flatnonzero(trunk[:, col])[0] for col in range(150, 200)])
    assert (np.maximum.accumulate(top) - top).max() <= 4, 'her shoulder only goes down from her neck'


def test_joints_that_agree_with_her_measures_are_no_fists_though_her_hands_lie_before_them():
    chin, hand = np.array((150., 45.)), box(180, 70, 200, 90)
    assert form.told(joints(), chin, 20, hands=hand, tall={'shoulders': 85., 'trunk': 160.}) is not None
    assert form.told(joints(), chin, 20, hands=hand, tall={'shoulders': 200., 'trunk': 160.}) is None


def test_a_trunk_is_made_no_longer_than_the_old_clothes_of_it_reach():
    rows, cols = np.mgrid[:400, :600]
    chin, short = np.array([100., 200.]), (cols >= 100) & (cols < 170) & (abs(rows - 200) < 30)
    tall = {'neck': 25., 'trunk': 150., 'shoulders': 60., 'hips': 45.}
    upon = (cols >= 100) & (cols < 225) & (abs(rows - 200) < 30)
    out = form.as_long(short, chin, 12., tall, 0., short & False, None, upon)
    assert 200 < np.flatnonzero(out.any(0)).max() < 250


def test_her_trunk_has_no_hook_and_no_hole_and_goes_up_to_her_chin():
    shape = (box(100, 120, 200, 320) | box(200, 300, 290, 312)) & ~box(140, 200, 150, 210)
    out = form._tidy(shape, np.array((150., 90.)), 20)
    assert not out[:, 230:].any(), 'no hook'
    assert out[205, 145] and out[88:125, 150].all(), 'no hole, and no gap under her chin'


def test_a_small_thing_lying_on_her_leaves_no_hole_and_a_large_one_does():
    shape = box(50, 50, 250, 350) & ~box(100, 100, 120, 120) & ~box(100, 200, 180, 280)
    out = form.no_small_holes(shape, 20.)
    assert out[110, 110] and not out[240, 140]


def test_what_shows_through_two_thin_layers_of_her_clothes_is_not_behind_her():
    scene, moments, figure, clothes = worn_by({'dress': box(50, 60, 220, 140), 'veil': box(50, 60, 220, 140)})
    for piece in scene.pieces((), scene.everything):
        piece.seen = piece.seen * .45
    trunk, _ = form.trunk(scene, moments, figure, clothes, None, NONE, 20, NONE)
    assert trunk[100, 70:190].all()


def test_nothing_of_her_neck_stands_up_beside_her_face():
    shape, face = box(100, 100, 200, 300) | box(180, 40, 200, 100), box(120, 60, 180, 110)
    out = form._under_her_face(shape, face, np.array((150., 108.)), 20)
    assert not out[40:80, 182:200].any() and out[100:300, 150].all()
    assert (form._under_her_face(shape, NONE, np.array((150., 108.)), 20) == shape).all(), 'as it is when no face tells'


def test_a_slit_that_comes_down_between_her_neck_and_a_shoulder_she_has_up_is_filled():
    out = form._tidy(box(100, 120, 200, 320) | box(70, 86, 126, 160), np.array((160., 80.)), 20)
    assert out[106:118, 120:150].all() and wide(out, 280) <= 104, 'and she is no broader for it'
