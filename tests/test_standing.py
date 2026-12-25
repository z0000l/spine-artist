"""Her pose in a small drawing with every limb as long as she is built, and the plain shapes along it, on made-up joints."""
import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')
from PIL import Image  # noqa: E402

from spine_artist.repose import standing, steps  # noqa: E402

K = 3                   # px of the made-up scene for one of the numbers below: a wrist of 30 px, as in a whole scene
SIZE = (500 * K, 500 * K)
WRIST = 10. * K
TALL = {name: value * K for name, value in {'head': 90., 'neck': 30., 'shoulders': 80., 'trunk': 140., 'hips': 50., 'upper': 80.,
                                            'fore': 70., 'thigh': 120., 'shin': 120., 'wrist': 10.}.items()}
SHOULDERS, HIPS = np.array((250., 110.)) * K, np.array((250., 250.)) * K
SMALL = .65
BONES = {'upper': ((5, 7), (6, 8)), 'fore': ((7, 9), (8, 10)), 'thigh': ((11, 13), (12, 14)), 'shin': ((13, 15), (14, 16))}


def girl(arm=SMALL, leg=SMALL, apart=1., **moved):
    """Her 17 joints, arms and legs hanging a little aslant, each bone `arm` or `leg` of her length; `moved` as ``j9=(x, y)``."""
    out = np.zeros((17, 3))
    out[:, 2] = 1
    out[:5, :2] = 250 * K, 60 * K
    for side, (shoulder, hip) in ((1, (5, 11)), (-1, (6, 12))):
        out[shoulder, :2] = 250 * K + side * TALL['shoulders'] / 2 * arm * apart, 120 * K
        out[hip, :2] = 250 * K + side * TALL['hips'] / 2 * leg * apart, 120 * K + TALL['trunk'] * SMALL
        for start, parts, size, way in ((shoulder, ('upper', 'fore'), arm, (.34, .94)), (hip, ('thigh', 'shin'), leg, (.17, .985))):
            at = start
            for part in parts:
                way_ = np.array((side * way[0], way[1])) / np.hypot(*way)
                out[at + 2, :2] = out[at, :2] + way_ * TALL[part] * size
                at += 2
    for name, spot in moved.items():
        out[int(name[1:]), :2] = np.multiply(spot, K)
    return out


def masks(joints, arm=SMALL, leg=SMALL):
    """Where a drawing has her arms and her legs: each as wide as the tables say, times its share of her wrist, and no px wider."""
    spots = np.stack(np.mgrid[:SIZE[0], :SIZE[1]][::-1], -1).astype(np.float32)
    out = {}
    for kind, share in (('arm', arm), ('leg', leg)):
        out[kind] = np.zeros(SIZE, bool)
        for line in standing.LIMBS[kind]:
            for table, a, b in zip(standing.WIDE[kind], line, line[1:]):
                begin, way = joints[a, :2].astype(np.float32), (joints[b, :2] - joints[a, :2]).astype(np.float32)
                ends = np.stack([begin, begin + way])
                low, high = np.clip([ends.min(0) - 5 * WRIST, ends.max(0) + 5 * WRIST], 0, SIZE[0])
                part = slice(int(low[1]), int(high[1])), slice(int(low[0]), int(high[0]))
                from_ = spots[part] - begin
                at = np.clip(from_ @ way / (way @ way), 0, 1)
                off = np.hypot(*np.moveaxis(from_ - at[..., None] * way, -1, 0))
                out[kind][part] |= off <= np.interp(at, standing.STATIONS, table) * WRIST * share / 2
    return out


def length(joints, a, b):
    return float(np.hypot(*(joints[b, :2] - joints[a, :2])))


def heading(joints, a, b):
    way = joints[b, :2] - joints[a, :2]
    return float(np.degrees(np.arctan2(way[1], way[0])))


def beside(spot, begin, end):
    """How far a point lies from a line between two others."""
    way = end - begin
    at = np.clip((spot - begin) @ way / (way @ way), 0, 1)
    return float(np.hypot(*(spot - begin - way * at)))


def palm(joints, share):
    fore = joints[9, :2] - joints[7, :2]
    return joints[9, :2] + fore / np.hypot(*fore) * standing.PALM * WRIST * share


def longer(joints, found):
    return standing.longer(joints, found, TALL, SHOULDERS, HIPS)


def test_limbs_drawn_short_come_out_as_long_as_she_is_built_and_lie_as_they_did():
    old = girl()
    new = longer(old, masks(old))
    for part, bones in BONES.items():
        for a, b in bones:
            assert length(new, a, b) == pytest.approx(TALL[part], rel=.05), part
            assert abs(heading(new, a, b) - heading(old, a, b)) < 2, part


def test_a_thigh_that_points_at_the_viewer_stays_short_while_the_small_arms_grow():
    old = girl(leg=1 / 3)
    new = longer(old, masks(old, leg=1.))
    for part in ('thigh', 'shin'):
        for a, b in BONES[part]:
            assert length(new, a, b) == pytest.approx(length(old, a, b), rel=.03), part
    for part in ('upper', 'fore'):
        for a, b in BONES[part]:
            assert length(new, a, b) == pytest.approx(TALL[part], rel=.05), part


def test_a_hand_that_rested_on_her_knee_rests_there_again_once_her_legs_have_grown():
    old = girl()
    hip = old[11, :2].copy()
    old[13, :2] = hip + np.array((.6, -.8)) * TALL['thigh'] * SMALL           # (the knee drawn up)
    old[15, :2] = old[13, :2] + (0, TALL['shin'] * SMALL)
    way = old[13, :2] - old[5, :2]
    way /= np.hypot(*way)
    wrist = old[13, :2] - way * standing.PALM * WRIST * SMALL
    old[7, :2] = standing._bent(old[5, :2], wrist, TALL['upper'] * SMALL, TALL['fore'] * SMALL, 1.)[0]
    fore = wrist - old[7, :2]
    old[9, :2] = old[13, :2] - fore / np.hypot(*fore) * standing.PALM * WRIST * SMALL
    new = longer(old, masks(old))
    was = min(beside(palm(old, SMALL), old[11, :2], old[13, :2]), beside(palm(old, SMALL), old[13, :2], old[15, :2]))
    now = min(beside(palm(new, 1.), new[11, :2], new[13, :2]), beside(palm(new, 1.), new[13, :2], new[15, :2]))
    assert length(new, 13, 11) > 1.4 * length(old, 13, 11)
    assert now < was / SMALL + WRIST, (was, now)
    assert np.hypot(*(palm(new, 1.) - new[13, :2])) < 2 * WRIST, (np.hypot(*(palm(new, 1.) - new[13, :2])), was, now)


def test_a_hand_on_her_belly_stays_on_her_trunk():
    old = girl(j7=(292, 165))
    top, bottom = old[[5, 6], :2].mean(0), old[[11, 12], :2].mean(0)
    spot = top + (bottom - top) * .6 + (4 * K, 0)
    way = spot - old[7, :2]
    old[9, :2] = spot - way / np.hypot(*way) * standing.PALM * WRIST * SMALL
    new = longer(old, masks(old))
    assert beside(palm(new, 1.), SHOULDERS, HIPS) < beside(palm(old, SMALL), top, bottom) / SMALL + WRIST
    assert (palm(new, 1.)[1] - SHOULDERS[1]) / (HIPS[1] - SHOULDERS[1]) == pytest.approx(.6, abs=.1)


def test_a_drawing_without_arms_has_longer_legs_and_no_shape_for_an_arm():
    old = girl()
    old[5:11, 2] = 0
    found = masks(old)
    found['arm'] = np.zeros(SIZE, bool)
    new = longer(old, found)
    assert np.isfinite(new).all() and length(new, 11, 13) > 1.4 * length(old, 11, 13)
    out = standing.shapes(new, WRIST, SIZE)
    assert len(out) == 2
    for shape, hip in zip(out, (11, 12)):
        assert shape[int(new[hip, 1]) + 20 * K, int(new[hip, 0])] or shape[int(new[hip + 2, 1]), int(new[hip + 2, 0])]


@pytest.mark.parametrize('unsure', [5, 7])
def test_a_limb_whose_first_bone_is_not_sure_has_no_shape(unsure):
    joints = girl(1, 1)
    joints[unsure, 2] = standing.SURE / 2
    assert len(standing.shapes(joints, WRIST, SIZE)) == 3


def test_shoulders_and_hips_never_lie_farther_apart_than_she_is_built():
    old = girl(apart=3.)
    new = longer(old, masks(old))
    assert length(new, 5, 6) <= TALL['shoulders'] + 1e-6 and length(new, 11, 12) <= TALL['hips'] + 1e-6
    assert np.allclose(new[[5, 6], :2].mean(0), SHOULDERS) and np.allclose(new[[11, 12], :2].mean(0), HIPS)


def test_her_legs_come_first_and_a_shape_ends_round_and_is_as_wide_as_the_tables_say():
    wrist, size = 40., (600, 600)
    joints = np.zeros((17, 3))
    for x, lines in ((150, standing.LIMBS['leg']), (400, standing.LIMBS['arm'])):
        for n, line in enumerate(lines):
            joints[list(line)] = [(x + 100 * n, y, 1) for y in (100, 300, 500)]
    out = standing.shapes(joints, wrist, size)
    assert len(out) == 4 and [bool(s[200, x]) for s, x in zip(out, (150, 250, 400, 500))] == [True] * 4
    arm = out[2]
    top, end = (standing.WIDE['arm'][n][k] * wrist * standing.SLIM['arm'] for n, k in ((0, 0), (1, -1)))
    assert arm[101].sum() == pytest.approx(top, abs=3) and arm[499].sum() == pytest.approx(end, abs=3)
    for row, wide, way in ((100, top, -1), (500, end, 1)):
        half = int(wide / 2) - 2
        assert arm[row + way * half, 400] and not arm[row + way * half, 400 + half] and not arm[row + way * (half + 5), 400]


def test_joints_outside_the_picture_do_no_harm():
    joints = girl(1, 1, j9=(-300, 900), j15=(900, -200))
    joints[[6, 8, 10], :2] = -1000 * K
    out = standing.shapes(joints, WRIST, SIZE)
    assert len(out) == 3 and all(shape.shape == SIZE and shape.any() for shape in out)


@pytest.mark.parametrize('view', [(300, 300, 420, 480), (0, 0, 2700, 2100), (600, 150, 960, 1800)])
@pytest.mark.parametrize('hips', [(250, 250), (390, 110), (250, -30)])
def test_a_roomy_canvas_holds_the_view_and_is_so_many_heads_wide_and_high(view, hips):
    left, top, right, bottom = standing.roomy(view, np.array((SHOULDERS, np.multiply(hips, K))), TALL)
    assert left <= view[0] and top <= view[1] and right >= view[2] and bottom >= view[3]
    assert right - left >= standing.HEADS * TALL['head'] and bottom - top >= standing.HEADS * TALL['head']


def test_the_canvas_round_her_is_the_view_when_all_of_her_lies_in_it_and_holds_her_joints_when_not():
    view, axis = (0, 0, *SIZE[::-1]), np.array((SHOULDERS, HIPS))
    assert standing.around(view, girl(SMALL, SMALL), axis, TALL) == view
    joints = girl(1, 1, j15=(700, 650), j9=(-90, 200))
    left, top, right, bottom = box = standing.around(view, joints, axis, TALL)
    assert box != view and left <= 0 and top <= 0 and right >= SIZE[1] and bottom >= SIZE[0]
    far = standing.AROUND * WRIST
    for x, y in joints[5:, :2]:
        assert left <= x - far and x + far <= right and top <= y - far and y + far <= bottom


def test_the_canvas_of_one_who_stands_far_out_of_a_small_view_leaves_her_out_rather_than_draw_that_small():
    joints, axis = girl(1., 1.), np.array([SHOULDERS, HIPS])
    view = tuple(int(v * K) for v in (200, 20, 300, 170))
    left, top, right, bottom = box = standing.around(view, joints, axis, TALL)
    size = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    assert standing.FARTHER * .9 < size(box) / size(view) <= standing.FARTHER
    assert left <= view[0] and top <= view[1] and right >= view[2] and view[3] < bottom < joints[[15, 16], 1].min()


def test_the_view_is_laid_where_it_belongs_and_cut_out_again_of_a_drawing_at_half_the_resolution():
    picture = np.random.default_rng(1).integers(0, 255, (50, 60, 3)).repeat(2, 0).repeat(2, 1).astype(np.float32)
    view, box = (20, 10, 100, 90), (-20, -10, 140, 130)
    out = standing.lay(picture, view, box, 7.)
    assert out.shape == (140, 160, 3)
    assert np.array_equal(out[20:100, 40:120], picture[10:90, 20:100])
    rest = np.ones(out.shape[:2], bool)
    rest[20:100, 40:120] = False
    assert (out[rest] == 7).all()
    drawing = Image.fromarray(np.uint8(out[::2, ::2]))
    assert np.array_equal(np.asarray(steps._part(drawing, view, box)), np.uint8(picture[10:90:2, 20:100:2]))


def test_a_full_size_limb_is_drawn_at_one_and_a_small_one_at_its_share():
    for kind in standing.LIMBS:
        full, small = girl(1, 1), girl()
        assert standing.drawn_at(kind, full, masks(full, 1, 1)[kind], TALL) == pytest.approx(1, abs=.05), kind
        assert standing.drawn_at(kind, small, masks(small)[kind], TALL) == pytest.approx(SMALL, abs=.05), kind


@pytest.mark.parametrize('kind', ['arm', 'leg'])
def test_where_a_bone_is_short_the_width_of_a_limb_tells_how_large_it_is_drawn(kind):
    joints = girl(.3, .3)
    assert standing.drawn_at(kind, joints, masks(joints)[kind], TALL) == pytest.approx(SMALL, abs=.1)


def test_her_trunk_shape_is_as_wide_as_the_table_says():
    shape = standing.trunk(np.array(((250., 100.), (250., 300.))), 20., (400, 500))
    assert shape[101].sum() == pytest.approx(standing.TRUNK[0] * 20, abs=3)
    assert shape[200].sum() == pytest.approx(standing.TRUNK[2] * 20, abs=3)
