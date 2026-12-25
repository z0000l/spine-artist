"""How wide she is under other clothes, on made-up outlines: her head above, her hip below."""
import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')
from spine_artist.repose import build  # noqa: E402

SIZE = (420, 300)
LINE = build.Axis(np.array([150., 60.]), np.array([0., 1.]), 200.)
NONE = np.zeros(SIZE, bool)
ROWS, COLS = np.mgrid[:SIZE[0], :SIZE[1]]


def hourglass(middle, least, most, at=220, top=80, bottom=400):
    """A trunk that is `least` wide at the row `at` and widens to `most` 100 px above and below it."""
    half = least / 2 + (most - least) / 2 * np.clip(np.abs(ROWS - at) / 100, 0, 1)
    return (np.abs(COLS - middle) <= half) & (ROWS >= top) & (ROWS < bottom)


def leaning(mask, degrees):
    """The mask turned round her waist."""
    turn = cv2.getRotationMatrix2D((150, 220), degrees, 1)
    return cv2.warpAffine(np.uint8(mask) * 255, turn, SIZE[::-1]) > 127


def test_her_waist_is_where_the_old_clothes_lie_closest():
    hers = build.waist(LINE, hourglass(150, 90, 150))
    assert abs(hers.at - 160) < 6 and abs(hers.wide - 90) < 4


def test_clothes_that_hang_loose_say_no_more_than_a_waist_can_be_wide():
    bell = (np.abs(COLS - 150) <= 60 + (ROWS - 80) / 5) & (ROWS >= 80) & (ROWS < 400)
    hers = build.waist(LINE, bell)
    assert hers.at == int(build.LOOSE * LINE.length) and abs(hers.wide - build.WIDEST * LINE.length) < 1


def test_a_waist_is_not_wider_than_her_wrist_lets_it_be():
    shirt = hourglass(150, 90, 150)
    assert abs(build.waist(LINE, shirt, 22).wide - build.waist(LINE, shirt).wide) < 1, 'a slim one is as the clothes show it'
    assert abs(build.waist(LINE, shirt, 16).wide - 16 / build.THINNEST) < 1, 'under a loose one it is slimmer'


def test_where_the_clothes_end_is_no_waist():
    strip = hourglass(150, 90, 150, bottom=250) | (np.abs(COLS - 180) < 9) & (ROWS >= 250)
    assert build.waist(LINE, strip).wide > 80
    assert build.waist(LINE, NONE) is None and build.waist(None, strip) is None
    assert build.waist(LINE, (np.abs(COLS - 150) < 9) & (ROWS > 80)) is None


@pytest.mark.parametrize('degrees', [-20, 0, 20])
def test_a_waistband_that_slants_makes_her_no_wider(degrees):
    hers = build.waist(LINE, hourglass(150, 90, 150))
    assert abs(hers.share(leaning(hourglass(150, 90, 150), degrees), NONE) - 1) < .06
    assert hers.share(leaning(hourglass(150, 60, 140), degrees), NONE) < build.THIN


def test_a_new_top_may_have_its_waist_a_little_higher_or_lower():
    hers = build.waist(LINE, hourglass(150, 90, 150))
    for at in (190, 250):
        assert abs(hers.share(hourglass(150, 80, 150, at=at), NONE) - 80 / 90) < .06


def test_where_an_arm_hides_her_side_nothing_is_said():
    hers = build.waist(LINE, hourglass(150, 90, 150))
    arm = (COLS > 160) & (COLS < 260) & (ROWS > 90) & (ROWS < 390)
    assert hers.share(hourglass(150, 60, 140) & ~arm, arm) is None
    short = arm & (ROWS < 215)
    assert abs(hers.share(hourglass(150, 90, 150) & ~short, short) - 1) < .08, 'below the arm it shows'


# --- as big as she is


def body(shoulders=80., trunk=150., arm=60., sure=.6):
    out = np.zeros((17, 3))
    out[5], out[6] = (150 + shoulders / 2, 80, sure), (150 - shoulders / 2, 80, sure)
    out[11], out[12] = (170, 80 + trunk, sure), (130, 80 + trunk, sure)
    out[7], out[9] = (out[5, 0], 80 + arm, sure), (out[5, 0], 80 + 2 * arm, sure)
    return out


def test_a_drawing_that_has_her_years_younger_is_told_by_her_shoulders_and_her_trunk():
    told = build.shares(body(48, 100, 60), body(), 20)
    assert told['shoulders'] == .6 < build.SMALL and told['trunk'] < build.SMALL and told['arm'] == 1
    assert build.shares(body(), body(), 20) == {'shoulders': 1, 'trunk': 1, 'arm': 1}


def test_puffed_sleeves_in_the_still_do_not_ask_for_broader_shoulders():
    assert build.shares(body(115), body(240), 20)['shoulders'] >= build.SMALL


def test_a_joint_that_is_not_sure_says_nothing():
    assert build.measures(body(sure=.2), 20) == {}
    one = body()
    one[9, 2] = .1
    assert 'arm' not in build.measures(one, 20) and 'trunk' in build.measures(one, 20)


def test_of_two_arms_the_one_that_points_at_the_viewer_does_not_count():
    one = body()
    one[8], one[10] = (110, 85, .6), (110, 90, .6)
    assert build.measures(one, 20)['arm'] == 120


# --- by her portrait


PORTRAIT = {'head': 60., 'neck': 15., 'shoulders': 40., 'trunk': 75., 'hips': 25., 'upper': 45., 'fore': 40., 'thigh': 70., 'shin': 65.}


def whole(scale=1., sure=.8, **at):
    """All of her, standing, her limbs beside her: 17 joints at so many times the lengths of her `PORTRAIT`."""
    long, out = {name: value * scale for name, value in PORTRAIT.items()}, np.zeros((17, 3))
    for side, (shoulder, elbow, wrist, hip, knee, ankle) in ((1, (5, 7, 9, 11, 13, 15)), (-1, (6, 8, 10, 12, 14, 16))):
        x, y = 150 + side * long['shoulders'] / 2, 100.
        for joint, down in ((shoulder, 0), (elbow, long['upper']), (wrist, long['upper'] + long['fore'])):
            out[joint] = x, y + down, sure
        x, y = 150 + side * long['hips'] / 2, 100. + long['trunk']
        for joint, down in ((hip, 0), (knee, long['thigh']), (ankle, long['thigh'] + long['shin'])):
            out[joint] = x, y + down, sure
    return out


def test_her_portrait_tells_how_long_each_part_of_her_is():
    face, hair = (np.hypot(COLS - 150, ROWS - 65) < 18), (np.hypot(COLS - 150, ROWS - 55) < 30)
    face[400:404, :4] = True        # (and a speck elsewhere)
    hers = build.built(whole(), face & ~(ROWS < 55), hair)
    assert all(abs(hers[name] - PORTRAIT[name]) < 1 for name in ('trunk', 'upper', 'fore', 'thigh', 'shin', 'shoulders', 'hips'))
    assert abs(hers['neck'] - 17) < 3 and abs(hers['head'] - 57) < 4
    assert 'trunk' not in build.built(whole(sure=.2), face, hair) and build.built(whole(), NONE, hair) == {}


def test_her_head_tells_how_long_she_is_and_a_limb_that_looks_short_does_not():
    """By the size of her face; by her whole head where that is known; by her limbs only where they are longer than that."""
    tall = build.tall(PORTRAIT | {'face': 25.}, 50., 10.)
    assert tall['trunk'] == 150 and tall['head'] == 120
    assert build.share(whole(2.), tall) == 1 and build.share(whole(1.5), tall) == .75 < build.SMALL
    assert build.tall(PORTRAIT | {'face': 25.}, 50., 10., whole(1.4)) == tall
    assert abs(build.tall(PORTRAIT | {'face': 25.}, 50., 10., whole(2.6))['trunk'] - 195) < 1
    # half of her face lies under a lock: her head is a quarter larger than it says
    hidden = build.tall(PORTRAIT | {'face': 25., 'look': 31.25}, 50., 10., whole(1.4))
    assert hidden['trunk'] == 187.5 and hidden['head'] == 150 and hidden['shin'] == 162.5


def test_a_long_leg_makes_up_for_no_short_arm_and_a_limb_cut_off_by_the_edge_does_not_count():
    tall = build.tall(PORTRAIT | {'face': 25.}, 25., 10.)
    odd = whole()
    odd[[15, 16], 1] += 60
    odd[[9, 10], 1] -= 20
    assert build.share(odd, tall) == .9
    cut = whole()
    cut[[15, 16], 1] = 299          # her feet are below the edge of a picture 300 px high
    assert build.share(cut, tall, (300, 300)) == 1 and build.share(cut, tall) < 1
    assert build.share(whole(sure=.2), tall) is None


def test_a_limb_that_points_at_the_viewer_in_her_portrait_is_not_taken_for_a_short_one():
    tall = build.tall(PORTRAIT | {'face': 25., 'fore': 8.}, 25., 10.)
    assert tall['fore'] > 25


def test_a_face_half_hidden_in_her_portrait_makes_no_giant_of_her():
    tall = build.tall(PORTRAIT | {'face': 10.}, 10., 10.)
    assert tall['trunk'] == build.COMMON['trunk'] * 10 and tall['thigh'] == build.COMMON['thigh'] * 10


@pytest.mark.parametrize('sure, shoulders, kept', [(.35, 60, False), (.35, 300, True), (.8, 60, True)],
                         ids=['on her cap and not sure', 'under her chin', 'sure of them'])
def test_joints_that_have_her_shoulders_on_her_cap_are_a_guess_unless_they_are_sure(sure, shoulders, kept):
    joints = [[200., 200., .4] for _ in range(17)]
    joints[5], joints[6] = [260., shoulders, sure], [140., shoulders, sure]
    head = {'at': [200., 150.], 'far': 100., 'size': 100., 'mouth': [200., 230.], 'up': [0., -1.]}
    assert build.believed(joints, head) == (joints if kept else None)
    assert build.believed(None, head) is None and build.believed(joints, None) == joints
