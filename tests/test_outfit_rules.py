"""The rules a drawing of another outfit is taken apart and put on by, each on a picture made for it. The way through all of
them is in `test_outfit`."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip('cv2')
from rigs import HEIGHT, WIDTH, build, capsules
from rigs import paint as rig_paint
from spine_artist import edit, pose  # noqa: E402
from spine_artist.repose import check, dressing, edge, limb, matte, order, outfit, paint, place, plan, rest, scene  # noqa: E402
from spine_artist.repose.masks import grow, soft, wear  # noqa: E402
from test_repose_rules import HAIR, INK, SIZE, SKIN, SLEEVE, WALL, box, painted, stacked  # noqa: E402

NONE = np.zeros(SIZE, bool)


def level(colour):
    return np.full(SIZE + (3,), colour, np.float32)


# --- the edge of new clothes


def _leaf(line=INK, inner=SLEEVE, beyond=WALL, wide=1.5):
    """A round thing drawn with a line that swells and thins, and how far each pixel lies inside it."""
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]].astype(np.float32)
    turn = np.arctan2(rows - 80, cols - 100)
    away = (44 + 6 * np.cos(3 * turn) - np.hypot(rows - 80, cols - 100)) / np.hypot(1, .35 * np.sin(3 * turn))
    inside, core = (np.clip(away - ends + .5, 0, 1)[..., None] for ends in (0, wide))
    ink = level(line) * (1 - core) + level(inner) * core
    return ink * inside + level(beyond) * (1 - inside), away


@pytest.mark.parametrize('beyond', [WALL, (60, 40, 38), (250, 250, 250)], ids=['a wall', 'a dark one', 'a white one'])
def test_the_edge_of_what_is_cut_out_runs_along_the_drawn_line_however_the_mask_shook(beyond):
    drawn, away = _leaf(inner=(250, 250, 250), beyond=beyond)
    shaken = away + soft(np.random.default_rng(3).normal(0, 12, SIZE), 3) > .5
    assert np.abs(away)[shaken != (away > 0)].max() > 1.5, 'the mask is a pixel or two off'
    found = edge.edge(shaken, drawn)
    near = np.abs(away) < 1
    assert np.abs(found.within - away)[near].mean() < .3 and np.abs(found.within - away)[near].max() < 1
    assert (found.lined[near] > .9).mean() > .95


def test_letters_beside_the_edge_are_not_the_edge():
    drawn, away = _leaf(line=(150, 70, 60), inner=(215, 95, 90), beyond=(190, 130, 100))
    drawn[(away > 3.5) & (away < 5)] = (90, 5, 5)       # white letters on it, with a darker line round them than its own
    drawn[(away > 5) & (away < 9)] = 255
    found = edge.edge(away > 0, drawn)
    near = np.abs(away) < 1
    assert np.abs(found.within - away)[near].max() < 1.2


def test_the_line_of_new_clothes_is_the_drawings_own():
    drawn, away = _leaf()
    sheet = paint.cloth_sheet(drawn, away > .8, NONE, NONE, NONE, NONE).astype(float)
    cover = sheet[..., 3:] / 255
    for ground in (WALL, (250, 250, 250)):
        there = sheet[..., :3] * cover + level(ground) * (1 - cover)
        assert np.abs(there - _leaf(beyond=ground)[0])[np.abs(away) < 4].mean() < 6
    assert not cover[away < -1.5].any() and (cover[away > 1.5] == 1).all()


@pytest.mark.parametrize('faint', [None, (150, 140, 90)], ids=['no line', 'a faint one'])
def test_clothes_end_where_their_paint_does_though_hardly_a_line_is_drawn_there(faint):
    cloth, behind = (184, 160, 96), (98, 104, 158)
    drawn, away = _leaf(line=faint or cloth, inner=cloth, beyond=behind)
    shaken = away + soft(np.random.default_rng(3).normal(0, 12, SIZE), 3) > .5
    near = np.abs(away) < 1
    off = np.abs(edge.edge(shaken, drawn).within - away)[near]
    assert off.mean() < .5 and off.max() < 1.5


def test_a_line_hardly_darker_than_the_clothes_becomes_as_dark_as_the_others():
    cloth, behind = (184, 160, 96), (98, 104, 158)
    drawn, away = _leaf(line=(60, 48, 40), inner=cloth, beyond=behind)
    faint, _ = _leaf(line=(150, 130, 78), inner=cloth, beyond=behind)
    drawn[:, 100:] = faint[:, 100:]
    sheet = paint.cloth_sheet(drawn, away > .3, NONE, NONE, NONE, NONE).astype(float)
    rim = (away > .5) & (away < 3)
    dark = 160 - sheet[..., :3] @ np.array([.3, .59, .11])           # (how much ink there is across it, wide or thin)
    assert dark[rim & (np.arange(SIZE[1]) > 115)].mean() > .8 * dark[rim & (np.arange(SIZE[1]) < 90)].mean() > 25
    assert np.abs(sheet[away > 6][:, :3] - cloth).max() < 8


def test_a_line_is_put_where_the_drawing_has_none_but_not_where_she_goes_on():
    part, white = box(40, 40, 160, 120), (250, 250, 250)
    drawn = painted(level(WALL), part, white, 2)
    drawn[60:100, 158:200] = white              # white before white, no line between
    beyond = box(162, 40, 200, 120)
    for hers, mates, lined in ((NONE, NONE, True), (beyond, NONE, False), (NONE, beyond, False)):
        sheet = paint.cloth_sheet(drawn, part, NONE, NONE, hers, mates).astype(float)
        line = sheet[70:90, 154:163, :3].min(-1)[:, :6].min(1)
        assert (line < 120).all() if lined else (line > 235).all(), (lined, line)
        assert np.abs(sheet[62:98, 40, :3] - INK).max() < 30


LIGHT = np.array([.3, .59, .11])


def test_a_new_line_has_the_ink_of_the_same_cloths_own_lines_and_dark_cloth_one_darker_than_itself():
    shirt, trousers = (184, 160, 96), (62, 62, 70)
    drawn, away = _leaf(line=(110, 84, 50), inner=shirt, beyond=(200, 205, 215))
    low = np.arange(SIZE[0])[:, None] > 80
    dark, _ = _leaf(line=(20, 18, 24), inner=trousers, beyond=(200, 205, 215))
    bare_shirt, bare_trousers = (_leaf(line=its, inner=its, beyond=(200, 205, 215))[0] for its in (shirt, trousers))
    right = np.arange(SIZE[1])[None] > 100
    drawn = np.where((low & ~right)[..., None], dark, np.where((low & right)[..., None], bare_trousers, np.where((~low & right)[..., None], bare_shirt, drawn)))
    sheet = paint.cloth_sheet(np.float32(drawn), away > .3, NONE, NONE, NONE, NONE).astype(float)
    tone = sheet[..., :3] @ LIGHT
    rim = (away > .5) & (away < 2)
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    of_shirt, of_trousers = (float(np.median(tone[rim & (cols > 115) & side])) for side in (rows < 65, rows > 95))
    assert 75 < of_shirt < 125, 'as the line on the other side of the shirt, not as the one round the trousers'
    assert of_trousers < 50


def test_a_line_that_is_faint_all_along_is_drawn_so_and_one_that_is_faint_for_a_bit_is_deepened():
    sky, ink_, light_ = (205, 215, 240), (90, 70, 80), (215, 182, 186)
    firm, away = _leaf(line=ink_, inner=SKIN, beyond=sky)
    faint, _ = _leaf(line=light_, inner=SKIN, beyond=sky)
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    rim, tone = (away > .5) & (away < 2), lambda picture, where: float(np.median((picture[..., :3] @ LIGHT)[where]))
    for right, lies in ((cols > 100, 'towards the light'), ((cols > 100) & (abs(rows - 80) < 9), 'for a bit')):
        drawn = np.where(right[..., None], faint, firm)
        sheet = paint.cloth_sheet(np.float32(drawn), away > .3, NONE, NONE, NONE, NONE).astype(float)
        spot = rim & (cols > 100) & (abs(rows - 80) < 6)
        assert (abs(tone(sheet, spot) - tone(drawn, spot)) < 12) == (lies == 'towards the light'), lies


def test_what_lies_dark_beside_a_hand_is_no_line_of_it():
    seat = (40, 44, 84)
    drawn, away = _leaf(line=(190, 130, 115), inner=SKIN, beyond=seat)
    open_, _ = _leaf(line=SKIN, inner=SKIN, beyond=seat)
    drawn[:, 100:] = open_[:, 100:]
    sheet = paint.cloth_sheet(drawn, away > .3, NONE, NONE, NONE, NONE).astype(float)
    rim = (away > 1) & (away < 2.5) & (np.arange(SIZE[1]) > 115)
    assert np.percentile(sheet[rim][:, :3] @ LIGHT, 5) > 110


def test_where_a_mask_bulges_over_what_lies_beside_it_the_clothes_do_not_and_a_light_on_their_edge_stays():
    drawn, away = _leaf()
    bulge = box(92, 126, 116, 134)
    assert (away[bulge] < 2).mean() > .7
    sheet = paint.cloth_sheet(drawn, away > .3, NONE, NONE, NONE, NONE)
    with_it = paint.cloth_sheet(drawn, (away > .3) | bulge, NONE, NONE, NONE, NONE)
    assert np.abs(sheet[..., 3].astype(int) - with_it[..., 3])[~grow(away > 0, 2)].max() < 20
    lit = drawn.copy()
    lit[(away > 2.5) & (away < 5)] = np.float32(WALL) - 6           # (behind their line, in nearly the paint of the wall)
    assert (paint.cloth_sheet(lit, away > .3, NONE, NONE, NONE, NONE)[..., 3][away > 1.5] == 255).all()


def test_no_line_runs_round_a_pinhole_of_the_mask():
    part = box(40, 40, 160, 120)
    drawn = painted(level(WALL), part, SLEEVE, 2)
    holed = part & ~box(90, 78, 94, 82)
    sheet = paint.cloth_sheet(drawn, holed, NONE, NONE, NONE, NONE).astype(float)
    assert (sheet[60:100, 70:120, 3] == 255).all() and np.abs(sheet[60:100, 70:120, :3] - SLEEVE).max() < 4


@pytest.mark.parametrize('gone', [True, False], ids=['drawn over it', 'left as it was'])
def test_a_strand_too_thin_for_a_patch_lies_under_a_hat_that_leaves_nothing_of_it(gone):
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, box(98, 10, 103, 150), SLEEVE, 0))
    hat, was = box(40, 40, 160, 110), scene.flat(pieces)
    drawn = painted(was, hat, SKIN, 0)
    if not gone:
        drawn[box(98, 10, 103, 150)] = was[box(98, 10, 103, 150)]
    assert (1 in order.read(pieces, hat, scene.owners(pieces), drawn, was).over) == gone


# --- what is drawn a little aside


def _neck_under_a_chin(aside):
    """New clothes that go up under a face, whose line the drawing has `aside` px lower than the rig, or higher when below 0."""
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, box(40, 10, 160, 60), SKIN, 2))
    was, part = scene.flat(pieces), box(60, min(60, 58 + aside), 140, 140)
    drawn = was.copy()
    drawn[box(60, 40, 140, 140)] = SLEEVE
    drawn[box(60, 40, 140, 60 + aside)] = SKIN
    drawn[box(60, 58 + aside, 140, 60 + aside)] = INK
    own = scene.owners(pieces)
    found = order.read(pieces, part, own, drawn, was)
    band = order.bands(pieces, part, found) or {1: box(60, 30, 140, 60) & ~part}
    return pieces, part, own, drawn, found, band


@pytest.mark.parametrize('aside', [3, 5])
def test_the_line_of_a_chin_drawn_into_the_neck_is_no_paint_of_the_neck(aside):
    pieces, part, own, drawn, found, band = _neck_under_a_chin(aside)
    body, hidden = paint.extent(part, np.any(list(band.values()), axis=0))
    assert hidden[45:58, 80:120].all()
    sheet = paint.cloth_sheet(drawn, part, hidden, NONE, NONE, NONE).astype(float)
    assert np.abs(sheet[45:80, 80:120, :3] - SLEEVE).max() < 16


def test_the_line_of_a_chin_drawn_into_the_face_is_not_laid_over_the_face():
    pieces, part, own, drawn, found, band = _neck_under_a_chin(-3)
    found.ends_at([1], part, own, drawn)
    body, hidden = paint.extent(part, np.any(list(band.values()), axis=0))
    level_, layers = plan.sheets(pieces, own, part, body, hidden, found, band, 5)
    assert level_ < 10 and not plan._over(layers, 10).any()


@pytest.mark.parametrize('stays', [True, False])
def test_a_strand_that_new_clothes_cover_does_not_lift_them_over_the_hand_before_them(stays):
    hand, strand = box(80, 60, 120, 100), box(140, 50, 150, 110)
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (20, hand, SKIN, 2), (30, strand, (90, 60, 40), 0))
    cloth = box(40, 40, 170, 140)
    drawn = painted(scene.flat(pieces), cloth & ~grow(hand, 2), SLEEVE, 2)
    part, own = cloth & ~hand, scene.owners(pieces)
    found = order.read(pieces, part, own, drawn, scene.flat(pieces))
    assert 2 in found.over and 1 in found.under
    band = {1: hand}
    body, hidden = paint.extent(part, hand)
    level_, sheets_ = plan.sheets(pieces, own, part, body, hidden, found, band, 5, stays)
    if not stays:
        return      # (a limb whose place nobody knows may go there)
    assert level_ == 5 and not (plan._over(sheets_, 20) & wear(hand, 3)).any()
    assert (plan._over(sheets_, 30) & strand)[52:108, 142:148].all(), 'but the strand is covered'


def test_hair_of_hers_that_lies_lower_does_not_come_over_her_new_figure_when_she_was_free_to_move():
    lock, mask = box(100, 20, 130, 140), box(40, 40, 100, 120)
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (3, lock, HAIR, 2))
    pieces[1].slot = 'Hair_01'
    drawn = painted(painted(level(WALL), mask, SLEEVE, 0), lock, HAIR, 2)      # (it ends at the lock's line)
    old = stacked((5, mask, SLEEVE, 0))
    old[0].slot, everything = 'Old', (0, 0, SIZE[1], SIZE[0])
    made = SimpleNamespace(size=SIZE, everything=everything, made=set(), gave_up=None, lost={}, pieces=lambda away, place: pieces,
                           official=SimpleNamespace(size=SIZE, everything=everything, pieces=lambda away, place: old))

    class Cloth:
        comes_out = staticmethod(lambda *a: NONE.copy())

        def __call__(self, whole):
            return lambda points: np.ones((len(points), 1))

    layer, freer = outfit.Layer('headwear', ['Old'], 5, mask), outfit.Freer(NONE, NONE, NONE, NONE, set(), 1.)
    under = [any(part.level < 3 for part in outfit.put_on(made, None, {'Hair_01'}, layer, drawn, Cloth(), freer=free)[0])
             for free in (None, freer)]
    assert under == [True, False]


def test_nobody_looks_for_faults_beyond_the_room():
    room = SimpleNamespace(painted=lambda: (0, 10, 150, 160), size=SIZE)
    assert check.window(room, SimpleNamespace(notes={'part': box(100, 20, 190, 100), 'old': NONE}), 30) == (70, 10, 150, 130)


def test_specks_here_and_there_are_no_hole():
    holes = np.zeros((40, 40), bool)
    assert check._largest(holes) == 0
    holes[::8, ::8] = True
    assert check._largest(holes) == 1
    holes[10:14, 10:15] = True
    assert check._largest(holes) == 20


# --- how a part goes on out of sight


def _arm_under(roof):
    """How an arm that comes up from below goes on under a cover that ends there."""
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, roof, SLEEVE, 3))
    part = box(80, 20, 120, 150) & ~roof & box(0, 90, 200, 160)
    own = scene.owners(pieces)
    return order.tucked(pieces, part, own, {}, [1], np.ones(SIZE, bool), True)


def test_an_arm_goes_on_under_a_cover_as_wide_as_it_went_in_and_ends_round():
    roof = box(40, 10, 160, 90)
    bands, lines, round_ = _arm_under(roof)
    goes = np.any(list(bands.values()), axis=0)
    assert round_.any() and not (goes & ~roof).any(), 'all of it is hidden'
    assert goes[50:88, 84:116].all() and not goes[:, :76].any() and not goes[:, 125:].any()
    top = np.nonzero(goes.any(1))[0].min()
    assert goes[top + 2].sum() < 30 < goes[top + 22].sum(), 'round where it ends'
    assert lines[60, 78:83].any() and lines[60, 118:123].any() and not lines[60, 95:105].any()


def test_an_arm_has_no_elbow_where_there_is_no_room_for_one():
    assert not _arm_under(box(40, 80, 160, 90))[2].any()


def test_no_slit_opens_between_her_side_and_an_arm_that_slides_on_it():
    arm = box(40, 0, 100, 160)
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, arm, SKIN, 3))
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    side = box(100, 60, 180, 160) & (cols > 120 - (rows - 60) / 2)      # (her outline runs down to the arm and on under it)
    own, near = scene.owners(pieces), {1: grow(side, 30) & arm}
    straight, kept = (order.tucked(pieces, side, own, near, [1], np.ones(SIZE, bool), False, touching)[0][1] for touching in ((), (1,)))
    assert not straight[92:100, 88:99].any() and kept[130:156, 92:100].all(), 'though her outline goes on further in'
    assert not kept[90:122, :84].any(), 'no further than it slides'
    assert not kept[80:104, :96].any(), 'and with no blunt end where the two part'


def test_her_neck_goes_on_under_her_chin_though_her_shoulders_line_runs_in_along_it():
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    head = (rows < 100 - .5 * (cols - 50)) & (rows < 100) & (cols > 30) & (cols < 170)
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, head, SKIN, 3))
    # (her shoulder comes up from the left and is out of sight at the tip of her chin; her neck stands to the right of that)
    her = ~head & np.where(cols < 50, rows > 100 + .3 * (50 - cols), (cols < 110) | (rows > 130))
    own, near = scene.owners(pieces), {1: grow(her, 30) & head}
    goes = order.tucked(pieces, her, own, near, [1], np.ones(SIZE, bool), False)[0][1]
    under = head & (rows > 80 - .5 * (cols - 50)) & (cols > 80) & (cols < 106)
    assert goes[under].mean() > .95, 'as far as her head slides over it'
    assert not goes[:, 122:].any(), 'and no further aside than her neck goes in'


def test_beside_her_collar_her_neck_goes_on_under_her_chin_and_that_does_not():
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    head = (rows < 100 - .5 * (cols - 50)) & (rows < 100) & (cols > 30) & (cols < 170)
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, head, SKIN, 3))
    her = ~head & np.where(cols < 50, rows > 100 + .3 * (50 - cols), (cols < 110) | (rows > 130))
    collar = her & (cols < 80) & (rows < 118)       # (behind her neck, with her bare chest below it)
    own, near = scene.owners(pieces), {1: grow(her, 30) & head}
    goes, plain = (order.tucked(pieces, her, own, near, [1], np.ones(SIZE, bool), False, cloth=cloth)[0][1] for cloth in (collar, None))
    under = head & (rows > 80 - .5 * (cols - 50))
    assert goes[under & (cols > 84) & (cols < 106)].mean() > .95
    beside = under & (cols > 56) & (cols < 76)
    assert not goes[beside].any() and plain[beside].mean() > .9


@pytest.mark.parametrize('inset', [1, 2])
def test_her_collar_does_not_go_on_under_her_chin_when_the_mask_of_her_clothes_ends_inside_its_outline(inset):
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    head = (rows < 100 - .5 * (cols - 50)) & (rows < 100) & (cols > 30) & (cols < 170)
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, head, SKIN, 3))
    her = ~head & np.where(cols < 50, rows > 100 + .3 * (50 - cols), (cols < 110) | (rows > 130))
    collar = her & (cols < 80) & (rows < 118)
    worn = collar & ~grow(~collar, inset)
    own, near = scene.owners(pieces), {1: grow(her, 30) & head}
    goes = order.tucked(pieces, her, own, near, [1], np.ones(SIZE, bool), False, cloth=worn)[0][1]
    under = head & (rows > 80 - .5 * (cols - 50))
    assert goes[under & (cols > 84) & (cols < 106)].mean() > .95
    assert goes[under & (cols > 56) & (cols < 76)].mean() < .3


def test_hair_goes_on_under_an_arm_and_her_side_where_the_gap_between_them_ends_in_a_point():
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    gap = (np.abs(cols - 100) < (rows - 50) / 12) & (rows < 140)
    wide, thin = box(20, 10, 180, 150) & ~gap, box(80, 10, 180, 150) & ~gap
    assert paint._between(gap, wide)[90:130, 84:116].all()
    assert not paint._between(gap, thin)[:, :90].any(), 'and never out at the other side of a thin one'


def test_hair_behind_an_arm_ends_there_along_its_own_outline():
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    arm = box(60, 0, 110, 160)
    hair = (rows < 40 + (cols - 60) * .6) & ~arm & (cols >= 110)       # (its outline runs up to the arm, down to the right)
    past = paint._past_its_outline(hair, arm, np.ones(SIZE, bool))
    assert past[80:120, 90:108].all() and not past[:55, 90:108].any()


def test_an_arm_goes_on_under_a_glove_without_the_line_the_drawing_has_there():
    glove, arm = box(40, 60, 100, 100), box(100, 60, 180, 100)
    drawn = painted(painted(level(WALL), arm, SKIN, 0), glove, SLEEVE, 0)
    drawn[60:100, 101:104] = INK                # (the edge of the glove, drawn a little aside of where the rig has it)
    sheet = paint.cloth_sheet(drawn, arm, box(86, 60, 100, 100), NONE, NONE, NONE, box(100, 60, 130, 100)).astype(float)
    assert np.abs(sheet[66:94, 90:112, :3] - SKIN).max() < 12


def test_the_line_between_an_arm_and_her_dress_is_all_of_it_the_arms():
    drawn, arm, dress = level(SLEEVE), box(100, 0, 200, 160), box(0, 0, 100, 160)
    drawn[arm] = SKIN
    drawn[:, 97:101] = INK
    drawn[80:83, 40:97] = INK                   # a fold of the dress that ends there
    upper = arm | box(97, 0, 100, 60)           # (its mask has the line down to there, and only half of it beyond)
    line = outfit.line_between(upper, dress & ~upper, drawn)
    assert line[62:78, 97:100].all() and line[90:158, 97:100].all() and not line[:, :94].any() and not line[arm].any()


def test_a_fold_that_runs_along_an_arm_is_the_dresss_and_comes_up_to_the_line():
    cloth, fold = (250, 238, 170), (184, 160, 96)
    drawn, arm, dress = level(cloth), box(100, 0, 200, 160), box(0, 0, 100, 160)
    drawn[arm] = SKIN
    drawn[:, 98:101] = INK
    drawn[:, 92:98] = fold
    upper = arm | box(98, 0, 100, 160)
    lower = dress & ~upper
    assert not outfit.line_between(upper, lower, drawn)[:, :97].any()
    sheet = paint.cloth_sheet(drawn, lower, box(98, 0, 112, 160), NONE, NONE, NONE, sure=box(80, 0, 120, 160)).astype(float)
    assert np.abs(sheet[20:140, 93:98, :3] - fold).max() < 12


def _sheet(name, height, mask, picture):
    return outfit._part(name, height, np.dstack([np.uint8(picture), np.where(mask, 255, 0).astype(np.uint8)]), mask, lambda points: np.ones((len(points), 1)))


def test_where_two_new_parts_meet_the_still_shows_what_is_drawn_and_what_comes_out_goes_on_from_it():
    cloth, fold, room = (250, 238, 170), (184, 160, 96), (98, 104, 158)
    drawn = level(cloth)
    drawn[:, 100:] = SKIN
    drawn[:, 98:100] = INK
    drawn[:, 92:98] = fold
    dress, arm = box(20, 0, 110, 160), box(98, 0, 180, 160)
    flat_, whole = level(cloth), level(SKIN)
    whole[:, 98:100] = INK
    parts = [_sheet('trunk_new_0', 10., dress, flat_), _sheet('arm_R_new_0', 20., arm, whole)]
    wall = lambda: outfit._painted('room', 0., np.ones(SIZE, bool), level(room))
    outfit.as_drawn(outfit.seen_again([wall(), *(outfit._laid(part, SIZE) for part in parts)]), parts, drawn)
    dress_, arm_ = (outfit._laid(part, SIZE) for part in parts)
    assert np.abs(outfit.flat([wall(), dress_, arm_]) - drawn)[10:150, 94:180].max() < 2
    under = outfit.flat([wall(), dress_])[10:150, 98:104]
    assert np.abs(under - fold).max() < 2          # (not the flat paint of the dress, nor the arm's line)


def test_a_dark_rim_beside_the_edge_of_the_part_above_goes_up_to_that_and_leaves_no_dots_below():
    leg, room = (120, 122, 135), (98, 104, 158)
    drawn = level(SKIN)
    drawn[80:] = leg
    drawn[79:81, ::2], drawn[80:82, 1::2] = INK, INK                # (its outline, a pixel up and down)
    arm, above = box(20, 20, 180, 120), box(0, 81, 200, 160)
    parts = [_sheet('arm_R_new_0', 10., arm, level(SKIN)), _sheet('leg_R_new_0', 20., above, level(leg))]
    wall = lambda: outfit._painted('room', 0., np.ones(SIZE, bool), level(room))
    outfit.as_drawn(outfit.seen_again([wall(), *(outfit._laid(part, SIZE) for part in parts)]), parts, drawn)
    arm_, leg_ = (outfit._laid(part, SIZE) for part in parts)
    assert np.abs(outfit.flat([wall(), arm_, leg_]) - drawn)[70:90, 24:176].max() < 2
    assert np.abs(outfit.flat([wall(), arm_])[70:90, 24:176] - SKIN).max() < 2


def test_a_rim_that_goes_on_past_the_sheet_of_the_part_above_stays_below_where_that_has_no_room_for_it():
    leg = (120, 122, 135)
    drawn = level(SKIN)
    drawn[80:, :100] = leg
    drawn[79:81, :100] = drawn[79:, 100:102] = INK              # (its outline at the right lies wholly beside its sheet)
    parts = [_sheet('arm_R_new_0', 10., box(20, 20, 180, 150), level(SKIN)), _sheet('leg_R_new_0', 20., box(0, 81, 100, 160), level(leg))]
    parts[1].picture = parts[1].picture.crop((0, 0, 100 - int(parts[1].points[:, 0].min()), parts[1].picture.height))
    room = outfit._painted('room', 0., np.ones(SIZE, bool), level((98, 104, 158)))
    seen = [room]
    for part in parts:      # (as the rig's own come: each as large as the scene)
        piece = outfit._laid(part, SIZE)
        seen.append(replace(piece, at=(slice(0, SIZE[0]), slice(0, SIZE[1])), sample=piece.whole(piece.sample), seen=piece.whole(piece.seen)))
    outfit.as_drawn(outfit.seen_again(seen), parts, drawn)
    arm_, leg_ = (outfit._laid(part, SIZE) for part in parts)
    assert (np.abs(outfit.flat([room, arm_, leg_]) - drawn)[60:140, 24:176].max(-1) > 2).sum() <= 1        # (the very corner)


def test_the_soft_side_of_that_rim_goes_up_with_it_though_its_colour_is_neither_ones():
    leg, brown = (120, 122, 135), (172, 122, 84)
    drawn = level(SKIN)
    drawn[80:] = leg
    drawn[79:81] = INK
    drawn[78, 30:170:6] = brown                # (single pixels: no gap that the room would show in)
    arm, above = box(20, 20, 180, 120), box(0, 81, 200, 160)
    parts = [_sheet('arm_R_new_0', 10., arm, level(SKIN)), _sheet('leg_R_new_0', 20., above, level(leg))]
    wall = lambda: outfit._painted('room', 0., np.ones(SIZE, bool), level((98, 104, 158)))
    outfit.as_drawn(outfit.seen_again([wall(), *(outfit._laid(part, SIZE) for part in parts)]), parts, drawn)
    arm_, leg_ = (outfit._laid(part, SIZE) for part in parts)
    assert np.abs(outfit.flat([wall(), arm_, leg_]) - drawn)[70:90, 24:176].max() < 2
    assert np.abs(outfit.flat([wall(), arm_])[70:90, 24:176] - SKIN).max() < 2


def _arm_and_leg(drawn, line=81):
    """Two sheets that overlap, as they are before the last step: the arm below, the leg above it from `line` on, without its outline."""
    leg = (120, 122, 135)
    parts = [_sheet('arm_R_new_0', 10., box(20, 20, 180, 120), level(SKIN)), _sheet('leg_R_new_0', 20., box(0, line, 200, 160), level(leg))]
    room = outfit._painted('room', 0., np.ones(SIZE, bool), level((98, 104, 158)))
    outfit.as_drawn(outfit.seen_again([room, *(outfit._laid(part, SIZE) for part in parts)]), parts, drawn)
    return room, *(outfit._laid(part, SIZE) for part in parts)


def test_only_its_own_share_of_a_lines_soft_side_goes_up_with_a_part():
    drawn, share = level(SKIN).astype(float), .5
    drawn[81:] = (120, 122, 135)
    drawn[80] = INK
    drawn[79] = (1 - share) * np.array(SKIN) + share * np.array(INK)
    room, arm, leg = _arm_and_leg(np.rint(drawn))
    assert np.abs(leg.whole(leg.alpha)[79, 30:170] - share).max() < .1 and leg.whole(leg.alpha)[80:90, 30:170].min() > .99
    assert np.abs(outfit.flat([room, arm, leg]) - np.rint(drawn))[70:90, 30:170].max() < 4


def test_a_soft_fold_is_changed_whole_and_not_pixel_by_pixel():
    drawn = level(SKIN)
    drawn[80:] = (120, 122, 135)
    drawn[79:81] = INK
    drawn[84:92] = np.array((120, 122, 135)) - np.where(np.add.outer(np.arange(8), np.arange(200)) % 2, 18, 30)[..., None]     # (half of it is much unlike)
    room, arm, leg = _arm_and_leg(drawn)
    assert np.abs(outfit.flat([room, arm, leg]) - drawn)[84:86, 30:170].max() < 2


def test_a_pixel_of_a_line_that_has_the_rooms_colour_by_chance_is_no_gap():
    drawn = level(SKIN)
    drawn[80:] = (120, 122, 135)
    drawn[79:81] = INK
    drawn[80, 60:160:20] = (98, 104, 158)
    room, arm, leg = _arm_and_leg(drawn)
    assert leg.whole(leg.alpha)[79:81, 30:170].min() > .99


def test_no_gap_opens_in_the_clothes_along_the_outline_of_a_thing_drawn_a_little_aside():
    drawn = level(WALL)
    drawn[40:120, 58:60] = INK                 # (the outline of the bottle, two pixels off it; below it the wall shows)
    pieces = [outfit._painted('Wall', 0., np.ones(SIZE, bool), level(WALL)), outfit._painted('bottle', 9., box(61, 20, 120, 140), level(SKIN))]
    held = outfit._at_things(pieces, [1], [1], drawn)
    assert held[42:118, 58:60].all() and held[42:118, 61:119].all() and not held[122:138, :60].any()


def test_a_lock_drawn_whole_comes_out_from_under_the_new_clothes_and_one_that_ends_anyhow_does_not():
    lock, line = box(100, 0, 130, 160), (30, 28, 44)
    whole, cut = painted(level(WALL), lock, (98, 104, 158), 0), level((98, 104, 158))
    whole[lock & ~wear(lock, 2)] = line
    for picture, goes in ((whole, False), (cut, True)):
        pieces = [outfit._painted('Wall', 0., np.ones(SIZE, bool), level(WALL)), outfit._painted('Hair_back', 1., lock, picture),
                  outfit._painted('arm_R_new_0', 2., box(80, 0, 140, 160), level(SKIN))]
        dressed = SimpleNamespace(pieces=lambda away, place, own=pieces: outfit.seen_again(own), everything=None, made={'arm_R_new_0'})
        gone = outfit.peeping(dressed, {'Hair_back'})
        assert bool(gone) == goes, goes


def test_a_lock_that_goes_in_behind_a_new_limb_and_comes_out_on_the_other_side_stays_whole():
    lock = box(100, 0, 130, 160)
    pieces = [outfit._painted('Wall', 0., np.ones(SIZE, bool), level(WALL)), outfit._painted('Hair_back', 1., lock, level((98, 104, 158))),
              outfit._painted('arm_R_new_0', 2., box(95, 40, 140, 120), level(SKIN))]
    dressed = SimpleNamespace(pieces=lambda away, place, own=pieces: outfit.seen_again(own), everything=None, made={'arm_R_new_0'})
    assert not outfit.peeping(dressed, {'Hair_back'}), 'flat paint without a line, but it does not end there'


@pytest.mark.parametrize('end, goes', [(160, False), (90, True)], ids=['it goes on behind the arm', 'it ends there without a line'])
def test_of_a_lock_behind_a_new_limb_only_one_that_breaks_off_without_a_line_is_taken(end, goes):
    lock = box(100, 0, 130, end)
    hair = level((98, 104, 158))
    pieces = [outfit._painted('Wall', 0., np.ones(SIZE, bool), level(WALL)), outfit._painted('Hair_back', 1., lock, hair),
              outfit._painted('arm_R_new_0', 2., box(95, 40, 140, 120), level(SKIN))]
    dressed = SimpleNamespace(pieces=lambda away, place, own=pieces: outfit.seen_again(own), everything=None, made={'arm_R_new_0'})
    gone = outfit.peeping(dressed, {'Hair_back'})
    assert bool(gone) == goes
    if goes:
        assert gone[1.][84:90, 100:130].any() and not gone[1.][:40].any(), 'what lies under the arm at that end'


def test_the_blue_of_a_gap_is_no_mixture_of_an_arm_a_dress_and_their_line():
    skin, cloth, line = np.array([200., 165, 165]), np.array([250., 238, 170]), np.array([70., 50, 45])
    mixed = np.array([.4 * line + .35 * skin + .25 * cloth, .5 * line + .5 * cloth, skin])
    assert (paint.off_mixtures(mixed, [line, skin, cloth]) < 1).all()
    assert paint.off_mixtures(np.array([[100., 110, 130]]), [line, skin, cloth])[0] > 20


def test_the_line_of_an_arm_is_the_arms_where_its_ink_is_lighter_than_elsewhere():
    drawn, arm, dress = level((250, 238, 170)), box(100, 0, 200, 160), box(0, 0, 100, 160)
    drawn[arm] = SKIN
    drawn[:, 97:100] = INK
    drawn[110:, 97:100] = (130, 101, 82)
    line = outfit.line_between(arm, dress, drawn)
    assert line[4:156, 97:100].all() and not line[:, :94].any()


@pytest.mark.parametrize('hair', [False, True], ids=['an arm', 'a neck'])
def test_skin_in_deep_shade_that_no_mask_names_is_the_arms_beside_it_but_not_where_it_reaches_her_hair(hair):
    arm, shade, dress = box(60, 40, 90, 140), box(90, 40, 104, 140), box(106, 30, 170, 150)
    drawn = level((250, 238, 170))
    drawn[arm], drawn[shade], drawn[box(104, 40, 106, 140)] = SKIN, (204, 168, 163), INK
    masks = {'girl': box(50, 20, 180, 155), 'arm': arm} | ({'hair': box(60, 20, 110, 41)} if hair else {})
    more = outfit._in_the_shade(SimpleNamespace(skin=SKIN), drawn, masks, box(50, 20, 180, 155), {'arm_L': arm, 'trunk': dress})
    assert ('arm_L' in more) != hair
    if not hair:
        assert more['arm_L'][44:136, 91:103].all() and not (more['arm_L'] & (dress | arm)).any()


def test_a_fold_that_begins_at_the_line_of_an_arm_is_none_of_that_line():
    arm, dress = box(40, 0, 98, 160), box(98, 0, 180, 160)
    drawn = level((250, 238, 170))
    drawn[arm], drawn[box(98, 0, 100, 160)] = SKIN, INK
    drawn[box(100, 76, 150, 79)] = (190, 172, 110)           # (a fold, from the arm's line across the dress)
    line = outfit.line_between(arm, dress, drawn)
    assert line[20:140, 98:100].all() and not line[:, 102:].any()


def test_a_few_pixels_beside_her_new_outline_are_no_hair():
    sliver, strand = box(60, 20, 63, 120), box(90, 20, 100, 120)
    assert (outfit._broad(sliver | strand) == strand).all()


def test_two_limbs_that_touch_part_at_the_strongest_line_between_them():
    whole = box(20, 20, 180, 140)
    drawn = level(SKIN)
    drawn[:, 60:62] = np.array(SKIN) - 25       # a fold of the one
    drawn[:, 110:113] = INK                     # where they meet
    whose = matte.parted(drawn, whole, [box(25, 60, 35, 90), box(165, 60, 175, 90)])
    assert (whose[30:130, 24:108] == 0).all() and (whose[30:130, 115:176] == 1).all() and (whose[~whole] == -1).all()


# --- what stays of her


def _hand(*parts, line=None):
    """A hand from the left on the wall, each part (where it ends, its paint) after the one before, with lines between them."""
    whole, drawn, left = box(30, 50, parts[-1][0], 90), level(WALL), 30
    for right, colour in parts:
        drawn[box(left, 50, right, 90)] = colour
        left = right
    drawn[whole & ~wear(whole, 2)] = INK
    for right, _ in parts[:-1]:
        drawn[box(right - 1, 50, right + 1, 90)] = INK
    return drawn, whole


GLOVE = (225, 215, 200)
PALE = (193, 213, 221)


def test_what_a_sleeve_hid_of_a_bare_hand_goes_with_the_sleeve():
    drawn, hand = _hand((130, SKIN))
    sleeve, line = box(90, 40, 200, 100), box(84, 40, 90, 100)
    assert (outfit.unsleeved(drawn, hand, sleeve)[0] == hand & (sleeve | line)).all(), 'and where the outline of its end was'
    along = box(30, 40, 90, 52)     # a cloth it lies on takes nothing of its edge
    assert not outfit.unsleeved(drawn, hand, sleeve | along)[0][:, :80].any()


def test_a_glove_keeps_its_own_end_and_the_bare_wrist_beyond_it_goes_whole():
    drawn, hand = _hand((90, GLOVE), (150, SKIN))
    for sleeve in (box(104, 40, 200, 100), box(70, 40, 200, 100)):      # a bit of the wrist in sight, and not even the glove's end
        gone, _ = outfit.unsleeved(drawn, hand, sleeve)
        assert gone[52:88, 96:148].all() and gone[50:52, 100:148].all(), 'the wrist, and the lines along it'
        assert not gone[:, :91].any(), 'the glove and the line across'


def test_a_slanting_line_one_pixel_thin_parts_a_glove_from_the_wrist():
    drawn, hand = _hand((90, GLOVE), (150, SKIN))
    drawn[52:88, 88:92] = GLOVE
    for row in range(52, 88):
        end = 86 + (row - 52) // 3
        drawn[row, end:], drawn[row, end] = SKIN, INK
    drawn[50:52], drawn[88:90], drawn[:, 148:150] = INK, INK, np.where(hand[:, 148:150, None], INK, WALL)
    gone, _ = outfit.unsleeved(drawn, hand, box(104, 40, 200, 100))
    assert gone[54:86, 100:148].all() and not gone[:, :86].any()


def test_a_dark_glove_with_the_glow_of_her_skin_at_its_end_keeps_that_end():
    dark = np.array((60, 50, 60.))
    drawn, hand = _hand((90, tuple(dark)), (150, SKIN))
    for column in range(70, 91):
        drawn[52:88, column] = dark + (np.array(SKIN) - dark) * .45 * (column - 69) / 21
    gone, _ = outfit.unsleeved(drawn, hand, box(130, 40, 200, 100), SKIN)
    assert gone[54:86, 94:148].all() and not gone[:, :88].any()


def test_the_soft_end_of_a_wrist_in_its_old_sleeve_goes_with_it():
    cover = np.zeros(NONE.shape, np.float32)
    cover[50:90, 30:90], cover[50:90, 90:100] = 1, np.linspace(1, .05, 10)
    hand, wrist = cover > .5, (cover > .5) & box(60, 0, 200, 160)
    goes = outfit._to_its_end(outfit._gone(wrist, hand, NONE), wrist, hand, cover)
    assert (goes[54:86, 66:100] > .99).all() and not goes[:, 100:].any() and not goes[:, :56].any()


def test_a_cuff_painted_onto_a_bare_hand_goes_whole_and_so_does_its_line():
    sleeve = box(104, 40, 200, 100)
    drawn, hand = _hand((90, SKIN), (150, (250, 250, 250)))
    gone, cuff = outfit.unsleeved(drawn, hand, sleeve, SKIN)
    assert gone[54:86, 89:148].all() and cuff[54:86, 89:91].all() and not gone[:, :84].any()
    assert outfit._gone(gone, hand, cuff)[54:86, 89:91].all()
    drawn, hand = _hand((90, (40, 40, 60)), (150, SKIN))
    assert not outfit.unsleeved(drawn, hand, sleeve, SKIN)[1].any(), "a glove's line is its own"


def test_a_cuff_on_a_bare_hand_goes_though_most_of_it_was_in_sight_and_a_glove_without_fingers_stays():
    sleeve, shade = box(150, 40, 200, 100), tuple(np.array(SKIN) * (.85, .7, .7))
    drawn, hand = _hand((126, SKIN), (150, (150, 146, 170)))
    drawn[52:88, 114:125] = shade
    gone, _ = outfit.unsleeved(drawn, hand, sleeve, SKIN)
    assert gone[54:86, 128:147].all() and not gone[:, :114].any()
    drawn, hand = _hand((70, SKIN), (150, (40, 40, 60)))
    assert not outfit.unsleeved(drawn, hand, sleeve, SKIN)[0][:, 74:130].any()
    drawn, hand = _hand((90, PALE), (150, SKIN))
    drawn[56:66, 40:88] = 239, 239, 240
    assert not outfit._painted_cuffs(drawn, hand, box(60, 40, 200, 100), SKIN).any(), 'the light on a glove is no cuff'


def test_a_large_cuff_goes_when_it_is_in_the_paint_of_the_sleeve_and_a_glove_in_that_paint_stays():
    navy, sleeve = (40, 40, 60), box(120, 40, 200, 100)
    drawn, hand = _hand((66, SKIN), (150, navy))
    still = painted(drawn.copy(), sleeve, navy)
    gone, _ = outfit.unsleeved(drawn, hand, sleeve, SKIN, still)
    assert gone[54:86, 70:118].all() and not gone[:, :56].any()
    assert not outfit._painted_cuffs(drawn, hand, sleeve, SKIN, painted(drawn.copy(), sleeve, (200, 60, 60))).any(), 'another cloth'
    night, lit = (216, 186, 223), (240, 226, 244)
    drawn, hand = _hand((90, night), (150, lit))
    assert not outfit._painted_cuffs(drawn, hand, sleeve, night, painted(drawn.copy(), sleeve, lit)).any(), 'her hand in the light'
    drawn, hand = _hand((90, navy), (150, SKIN))
    assert not outfit._painted_cuffs(drawn, hand, sleeve, SKIN, painted(drawn.copy(), sleeve, navy)).any(), 'a glove beyond her wrist'


def test_a_new_bare_arm_begins_in_the_light_of_the_hand_and_ends_as_it_was_drawn():
    hand, arm, shade = box(20, 60, 60, 84), box(60, 60, 190, 84), np.array(SKIN) * (.93, .85, .85)
    bare, drawn = painted(level(WALL), hand, SKIN), painted(painted(level(WALL), hand, SKIN), arm, shade)
    lit = outfit.lit_alike(drawn, bare, arm, hand, SKIN)
    assert np.abs(lit[72, 66] - SKIN).max() < 6 and np.abs(lit[72, 180] - shade).max() < 1
    assert (np.abs(np.diff(lit[72, 66:184], axis=0)).max(-1) < 2).all(), 'no step on the way'
    assert (lit[~grow(arm, 3)] == drawn[~grow(arm, 3)]).all()
    gloved = painted(painted(bare.copy(), hand, PALE), box(48, 60, 60, 66), tuple(np.array(SKIN) * .7), 0)
    assert (outfit.lit_alike(drawn, gloved, arm, hand, SKIN) == drawn).all(), 'a glove has a light of its own'
    sleeve = painted(drawn.copy(), arm, SLEEVE)
    assert (outfit.lit_alike(sleeve, bare, arm, hand, SKIN) == sleeve).all(), 'a sleeve is as it is'


def test_what_the_rig_hangs_in_her_hand_from_outside_is_held_unless_it_is_named_for_a_sleeve():
    arm = {'grips': {'F_Saucer'}, 'held': {'F_Saucer', 'R_Fan_01', 'Coat_Sleeve_L', 'L_Arm_String_01', 'R_Hand_02'}}
    assert outfit.in_hand(arm) == {'F_Saucer', 'R_Fan_01'} and outfit.in_hand({}) == set()


def test_what_is_tied_to_a_sleeve_is_worn_and_what_a_hand_holds_is_not():
    assert all(outfit.sewn(slot) for slot in ('L_Sleeve_02', 'B_L_Arm_String_01', 'R_Cuff', 'L_Ribbon_1'))
    assert not any(outfit.sewn(slot) for slot in ('R_Fan_01', 'pencil', 'R_Hand', 'Cup_1'))


@pytest.mark.parametrize('cuff', [False, True], ids=['a bare arm', 'a sleeve with a cuff'])
def test_a_drawn_arm_ends_where_a_glove_that_stays_does_and_a_cuff_lies_over_it(cuff):
    hand, limb, drawn = box(80, 20, 116, 80), box(80, 70, 116, 140), level(SKIN)
    if cuff:
        drawn[68:71, 80:116] = INK
    over = outfit.up_to_her_hand(limb, hand, drawn) & hand
    assert over.any() == cuff and not (limb & ~hand & ~outfit.up_to_her_hand(limb, hand, drawn)).any()
    assert not (outfit.up_to_her_hand(limb, hand, drawn, drawn) & hand).any(), "the hand's own line is no cuff's"


def test_a_bare_arm_that_was_in_sight_beyond_a_glove_stays_as_far_as_that():
    drawn, hand = _hand((60, GLOVE), (180, SKIN))
    sleeve, line = box(140, 40, 200, 100), box(134, 40, 140, 100)
    assert (outfit.unsleeved(drawn, hand, sleeve)[0] == hand & (sleeve | line)).all()
    drawn, hand = _hand((90, PALE), (150, SKIN))
    gone, cuff = outfit.unsleeved(drawn, hand, box(130, 40, 200, 100), SKIN)
    assert gone[54:86, 92:148].all() and not gone[:, :86].any() and not cuff.any(), 'her skin is known: the arm goes up to the glove'
    drawn, hand = _hand((90, SKIN), (150, SKIN))
    assert not outfit.unsleeved(drawn, hand, box(130, 40, 200, 100), SKIN)[0][:, :88].any(), 'on a bare hand it stays'


def test_what_has_grown_on_her_is_no_clothes_and_what_is_worn_in_the_hair_is():
    assert all(outfit.grown(n) for n in ('hair_04', 'Hair_Shadow2', 'Ponytail_01', 'backhair_01', 'R_Horn_01', 'L_ear_02', 'HALO_1', 'Wing_L',
                                             'tail', 'Head_01', 'B_head', 'backhead_02'))
    assert not any(outfit.grown(n) for n in ('Hairband_01', 'hairpin', 'HairClip_L', 'R_Hair_Ribborn_02', 'HairAcc_01', 'headband_01', 'Hat', 'Earring_L', 'Head_Frill_01',
                                                 'headset_left', 'Chest_01'))


def test_a_leg_and_a_skirt_the_segmenter_saw_apart_from_the_girl_are_hers_and_a_sock_on_the_floor_is_not():
    found = {'girl': box(20, 20, 60, 60), 'skirt': box(58, 20, 100, 60), 'leg': box(98, 20, 150, 50), 'sock': box(160, 100, 190, 120)}
    hers = dressing._herself(found, ['skirt', 'sock'])
    assert (hers == (found['girl'] | found['skirt'] | found['leg'])).all()
    assert (dressing._herself({'girl': found['girl']}, ['skirt']) == found['girl']).all()


def test_two_outlines_with_the_limb_on_the_same_side_are_not_its_two_sides():
    ends = [order.End((50., 50.), (.436, .9), 1.), order.End((50., 150.), (-.436, .9), 1.)]
    assert not order._sides(ends)
    assert order._sides([order.End((50., 50.), (0., 1.), -1.), order.End((90., 50.), (0., 1.), 1.)])


def test_hair_that_a_headdress_hid_ends_where_the_new_hat_does_and_hair_in_sight_stays():
    hair, headdress, cap = box(40, 20, 160, 140), box(30, 10, 170, 60), box(36, 30, 120, 64)
    sight = hair & ~headdress
    ends = outfit.Hidden({'hair'}, hair, headdress, level(WALL)).ends(cap | sight, sight)
    assert ends[24:54, 126:158].all() and ends[21:28, 44:118].all(), 'it sticks out beside the cap and over it'
    assert not ends[cap].any() and not ends[60:].any()


def test_no_line_of_hair_stays_beside_a_hat_however_thin():
    reaches, hat = box(60, 20, 142, 90), box(50, 10, 140, 60)      # it looks out from under the hat by two pixels
    hair = outfit.Hidden({'hair'}, reaches, reaches, level(WALL))
    gone = hair.ends(hat | box(60, 60, 120, 90), NONE, hat)
    assert gone[22:58, 140:142].all() and gone[22:58, 138:140].all() and not gone[62:88, 62:118].any()


def test_a_strand_that_loses_its_root_at_a_hat_goes_whole_and_one_the_drawing_shows_from_there_on_stays():
    head, hat = box(20, 60, 80, 150), box(4, 6, 104, 70)
    strand = box(76, 40, 130, 48) & ~box(76, 40, 122, 41) | box(122, 40, 130, 130) | box(76, 122, 130, 130)      # out of the hat, down, and back to her hair
    hair = outfit.Hidden({'hair'}, head | strand, NONE, level(WALL))
    begun = head | strand & box(0, 100, 200, 160)       # the drawing has its lower end only
    gone = hair.ends(hat | begun, NONE, hat)
    assert gone[strand & box(104, 40, 200, 118)].all() and not gone[head & ~hat].any()
    assert not hair.ends(hat | head | strand, NONE, hat)[strand & ~grow(hat, 3)].any()


class Shown:
    """A scene that is its pieces, each with a name."""
    everything, size = (0, 0, SIZE[1], SIZE[0]), SIZE

    def __init__(self, **rows):
        self.drawn = stacked(*((n, mask, SKIN, 0) for n, mask in enumerate(rows.values())))
        for piece, name in zip(self.drawn, rows):
            piece.slot = name

    def pieces(self, away, place):
        return [piece for piece in self.drawn if piece.slot not in away]


def test_the_piece_that_shows_her_painted_face_is_told_whatever_it_is_called_and_a_mask_or_a_small_thing_is_not():
    face, pin = box(40, 20, 140, 130), box(40, 20, 60, 40)
    assert outfit.shows_her_face(Shown(Hairpin_slip=face, Bun=pin), {'Hairpin_slip', 'Bun'}, face, ['headband']) == {'Hairpin_slip'}
    assert outfit.shows_her_face(Shown(Fox_mask=face), {'Fox_mask'}, face) == set()
    assert outfit.shows_her_face(Shown(Bun=pin), {'Bun'}, face) == set()


def test_a_brim_may_lie_on_her_brow_and_not_on_her_eyes():
    face, eyes = box(40, 20, 140, 130), {'L_Eye_01': box(60, 70, 75, 80), 'R_Eye_01': box(105, 70, 120, 80), 'Mouth': box(84, 110, 98, 114)}
    named = Shown(Face=face, **eyes)
    keep = outfit.features(named, {'head_slots': {'Face', *eyes}}, face)
    assert keep[72:78, 60:120].all() and keep[100, 90] and not keep[:60].any() and not keep[:, 130:].any()
    assert (outfit.features(Shown(Face=face), {'head_slots': {'Face'}}, face) == face).all(), 'a rig that names no eyes'


def test_nothing_of_the_drawing_but_the_clothes_is_kept_save_where_the_rig_has_no_paint():
    class Bare:
        everything, size = (0, 0, SIZE[1], SIZE[0]), SIZE

        def pieces(self, away, place):
            return stacked((0, box(0, 0, 200, 160) & ~box(150, 60, 170, 80), WALL, 0))

    new = box(40, 40, 100, 120)
    drawn = painted(level(np.array(WALL) + 15), new, SLEEVE, 2)
    clothes = outfit.Wardrobe({}, set(), box(40, 40, 180, 120), NONE, NONE, level(WALL), NONE, NONE, {},
                              outfit.Hidden(set(), NONE, NONE, level(WALL)))
    out, taken = outfit.only_new(Bare(), clothes, set(), drawn, new, new, NONE)
    assert (out[new] == drawn[new]).all() and not taken.any()
    assert np.abs(out[10:30] - WALL).max() < 1 and np.abs(out[66:74, 156:164] - drawn[70, 160]).max() < 1


def _behind(old):
    """The room with a lock of her hair before it that stops half way behind the old clothes."""
    hair = box(100, 0, 130, 90)
    named = Shown(Room=box(0, 0, 200, 160), Hair_back=hair)
    own = painted(level(WALL), hair, SLEEVE, 0)
    named.drawn = stacked((0, box(0, 0, 200, 160), WALL, 0), (1, hair, SLEEVE, 0))
    for piece, name in zip(named.drawn, ('Room', 'Hair_back')):
        piece.slot = name
    clothes = outfit.Wardrobe({}, set(), old, NONE, NONE, own, NONE, NONE, {},
                              outfit.Hidden({'Hair_back'}, hair, old, level(WALL)))
    return named, clothes, own


def test_a_light_bun_before_a_light_window_stays_beside_a_new_hat_though_no_mask_of_her_has_it():
    bun, hat = box(100, 40, 122, 80), box(8, 8, 98, 118)
    own = painted(level(WALL), bun, np.array(WALL) + 12, 0)
    clothes = outfit.Wardrobe({}, set(), NONE, NONE, bun, own, bun, NONE, {}, outfit.Hidden({'Bun'}, bun, NONE, level(WALL)))
    drawn = painted(own + 2, hat, SLEEVE, 2)
    assert clothes.hair.ends(hat, bun, hat)[wear(bun, 4)].all(), 'by the mask alone it is gone'
    kept = clothes.as_it_was(drawn)
    assert kept[wear(bun, 4)].all() and not kept[~bun].any()
    assert not clothes.hair.ends(hat | kept, bun, hat)[wear(bun, 4)].any()
    assert not clothes.as_it_was(painted(level(WALL) + 2, hat, SLEEVE, 2)).any(), 'a drawing without it takes it off'


def test_what_the_old_clothes_hid_of_her_is_the_drawings_as_a_whole_and_the_room_the_rigs():
    old, new = box(60, 40, 190, 140), box(60, 40, 96, 140)
    named, clothes, own = _behind(old)
    lock = (190, 150, 120)
    drawn = painted(own.copy(), box(104, 40, 126, 130), lock, 0)        # it goes on to its end, narrower, in another tone
    drawn[box(150, 60, 170, 80)] = 90                                   # and something stands in the room
    drawn[box(126, 60, 140, 120)] = np.array(WALL) - 30                 # whose wall is darker beside her hair
    drawn[new] = SLEEVE
    seen = new | box(104, 40, 126, 90)                                  # (the segmenter left out where it goes on)
    out, taken = outfit.only_new(named, clothes, {'Hair_back'}, drawn, new, seen, NONE)
    assert (np.abs(out - drawn).max(-1)[box(106, 60, 124, 128)] < 12).all() and taken[box(105, 48, 125, 129)].all()
    assert (np.abs(out - own).max(-1)[box(145, 45, 180, 100)] < 1).all() and not taken[:, 140:].any(), 'the room is finished'
    assert not taken[box(133, 62, 140, 118)].any(), 'no strip of the wall hangs on her hair'
    assert (np.abs(out - own).max(-1)[:30] < 1).all(), 'what was in sight stays'


def test_a_strand_drawn_a_pixel_aside_is_the_rigs_own():
    named, clothes, own = _behind(box(60, 40, 190, 80))
    drawn = np.roll(own, 1, axis=1)
    out, taken = outfit.only_new(named, clothes, {'Hair_back'}, drawn, NONE, box(100, 0, 131, 90), NONE)
    assert not taken.any() and (np.abs(out - own).max(-1)[:, 2:] < 1).all()


def test_a_wall_painted_otherwise_beside_a_strand_is_no_strand_though_the_segmenter_says_so():
    named, clothes, own = _behind(box(60, 40, 190, 140))
    drawn = painted(own.copy(), box(100, 40, 130, 130), SLEEVE, 0)
    drawn[box(134, 50, 150, 74)] = (240, 225, 190)
    _, taken = outfit.only_new(named, clothes, {'Hair_back'}, drawn, NONE, box(100, 0, 150, 130), NONE)
    assert taken[box(105, 95, 125, 125)].all() and not taken[box(136, 52, 148, 72)].any()


def test_the_outline_of_a_bare_wrist_goes_with_it_and_the_gloves_stays():
    wrist, glove = box(40, 60, 80, 90), box(80, 58, 120, 92)
    gone = outfit._gone(wrist, glove, glove & False)
    assert (gone[box(42, 62, 76, 88)] > .99).all() and (gone[box(42, 58, 74, 60)] > .5).all(), 'its line lies beyond its paint'
    assert not (gone[glove] > .2).any()


def test_hair_that_lay_over_the_old_sleeve_lies_over_the_bare_shoulder():
    named = Shown(Room=box(0, 0, 200, 160), Blouse=box(60, 40, 180, 150), Lock=box(40, 60, 90, 70), Clasp=box(150, 60, 160, 70))
    named.lifted = {'Lock'}
    arm = box(70, 40, 170, 100)
    sheets = outfit.under_lifted(named, [(9.5, arm)], {'Blouse'})
    assert [height for height, _ in sheets] == [1.5, 9.5]
    assert sheets[0][1][62:68, 72:88].all() and not sheets[1][1][62:68, 72:88].any()
    assert ((sheets[0][1] | sheets[1][1]) == arm).all() and sheets[1][1][40:100, 130:170].all(), 'the clasp was not lifted'


def test_a_strand_that_ran_on_behind_the_old_sleeve_runs_on_behind_the_new_arm():
    named = Shown(Room=box(0, 0, 200, 160), Cape=box(60, 0, 120, 60), Lock=box(70, 20, 100, 150), Sleeve=box(80, 60, 180, 150))
    named.lifted = {'Lock'}
    arm = box(74, 56, 180, 150)
    assert [height for height, _ in outfit.under_lifted(named, [(9.5, arm)], {'Sleeve'})] == [9.5]
    assert [height for height, _ in outfit.under_lifted(named, [(9.5, box(60, 0, 120, 60))], {'Cape'})] == [1.5, 9.5]


def test_what_her_old_arm_hid_of_a_strand_comes_over_the_new_clothes_too():
    named = Shown(Room=box(0, 0, 200, 160), Blouse=box(60, 10, 180, 150), Lock=box(100, 10, 110, 150) | box(130, 106, 140, 120), Pillow=box(116, 60, 180, 100), Sleeve=box(60, 50, 180, 125), Leaf=box(90, 135, 120, 160))
    named.lifted = {'Lock'}
    trunk, there = box(60, 10, 180, 150), frozenset({'Room', 'Pillow', 'Leaf'})
    split = {kept: dict(outfit.under_lifted(named, [(9.5, trunk)], {'Blouse'}, -1., kept)) for kept in (None, there)}
    # (the strand breaks off where the sleeve was, and what stays before it still hides it)
    assert split[None][9.5][84:92, 102:108].all() and not split[there][9.5][11:134, 100:110].any()
    assert split[there][9.5][62:98, 118:178].all(), 'a pillow lies over the strand and under her'
    assert split[there][9.5][106:120, 135:140].all(), 'a tip of it alone, beyond the pillow, stays under her'


def test_a_pillow_that_slides_does_not_look_out_beside_a_strand():
    named = Shown(Room=box(0, 0, 200, 160), Blouse=box(60, 10, 180, 150), Lock=box(100, 10, 106, 90), Pillow=box(60, 100, 180, 140))
    named.lifted = {'Lock'}
    trunk, again = box(60, 10, 180, 150), []
    still = dict(outfit.under_lifted(named, [(9.5, trunk)], {'Blouse'}, -1., {'Room', 'Pillow'}, {}, again))
    assert not still[9.5][84:98, 100:106].any() and not again
    sheet = dict(outfit.under_lifted(named, [(9.5, trunk)], {'Blouse'}, -1., {'Room', 'Pillow'}, {'Pillow': 20.}, again))[9.5]
    assert sheet[84:98, 100:106].all() and not sheet[20:70, 101:105].any(), 'her clothes stay over it as far as it slides'
    (height, piece, spot), = again
    assert height > 9.5 and piece.slot == 'Lock' and spot[80:89, 101:105].all() and not spot[:50].any() and not spot[:, 112:].any()


def test_hair_that_lay_lower_than_all_of_her_does_not_come_to_lie_on_her():
    named = Shown(Room=box(0, 0, 200, 160), Floor_Hair=box(0, 100, 200, 160), Lock=box(70, 60, 100, 130), Arm=box(80, 100, 180, 150))
    named.lifted = {'Lock'}
    trunk, edge = box(40, 40, 180, 90), box(40, 90, 180, 100)
    # (where the rig has the lock before her old leg and only her arm hid its root, and an edge of her goes in under the hair on the floor)
    sheets = outfit.under_lifted(named, [(.5, edge), (4.5, trunk)], {'Blouse'}, 4.5)
    assert [height for height, _ in sheets] == [.5, 4.5]
    assert sheets[1][1][62:88, 72:98].all() and sheets[1][1][92:98, 72:98].all() and sheets[0][1][92:98, 120:170].all()


def test_a_leg_with_nothing_on_is_shown_as_it_is_down_to_its_sock():
    leg, sleeve = box(60, 20, 90, 150), box(120, 20, 150, 150)
    seen = painted(painted(level(WALL), leg, SLEEVE), sleeve, SLEEVE)
    seen = painted(seen, box(60, 20, 90, 100), SKIN)
    named = Shown(Room=box(0, 0, 200, 160), Leg=leg, Sleeve=sleeve)
    named.picture = lambda: seen
    clothes = SimpleNamespace(skin=SKIN, groups={'leg_L': ['Leg'], 'arm_L': ['Sleeve']})
    bare = outfit.bare_limbs(named, clothes, {'leg_L': leg, 'arm_L': sleeve}, 20)
    assert bare[30:90, 66:84].all() and not bare[104:].any() and not bare[:, 100:].any()
    assert not outfit.bare_limbs(named, clothes, {'leg_L': box(20, 20, 50, 150)}, 20).any(), 'her body has it elsewhere'
    clothes.skin = None
    assert not outfit.bare_limbs(named, clothes, {'leg_L': leg}, 20).any(), 'nothing tells what her skin is like'


def test_a_bare_leg_before_her_hand_is_no_sleeve_of_it_and_a_stocking_may_be(monkeypatch):
    class Enough(Exception):
        """What the sleeves are is told by then."""

    def told(bare, reaches, under, *_):
        raise Enough(under)

    monkeypatch.setattr(outfit, 'unsleeved', told)
    leg, hand = box(80, 20, 120, 150), box(40, 60, 96, 90)
    named = Shown(Room=box(0, 0, 200, 160), R_Hand=hand, R_Leg=leg)
    named.lights, named.attachments = set(), [{'slot': piece.slot} for piece in named.drawn]
    parts = {name: {'slots': set()} for name in ('arm_L', 'arm_R', 'leg_L', 'leg_R', 'trunk')} | {
        'arm_R': {'slots': {'R_Hand'}}, 'leg_R': {'slots': {'R_Leg'}}}
    for look, sleeve in ((SKIN, False), (SLEEVE, True)):
        named.picture = lambda look=look: painted(level(WALL), leg, look)
        with pytest.raises(Enough) as under:
            outfit.wardrobe(named, {'slots': {'R_Hand', 'R_Leg'}, 'head_slots': set()}, parts, (), {'R_Hand'}, (), SKIN)
        assert under.value.args[0][30:140, 90:110].all() == sleeve and under.value.args[0].any() == sleeve


def _with_an_arm(hand, arm, hand_paint=SKIN, arm_paint=SKIN):
    """A small drawing with an arm that ends in her hand."""
    return painted(painted(level(WALL), arm, arm_paint), hand, hand_paint)


def test_a_bare_hand_is_drawn_again_with_its_bare_arm_and_not_one_in_a_glove_or_at_the_end_of_a_sleeve():
    hand, cup, arm = box(20, 30, 60, 74), box(10, 20, 20, 30), box(60, 40, 150, 66)
    named = Shown(Room=box(0, 0, 200, 160), L_Hand=hand, Cup=cup)
    clothes = SimpleNamespace(skin=SKIN, hands={'L_Hand', 'Cup'})
    parts = {'arm_L': {'slots': {'L_Hand', 'Cup', 'L_Sleeve'}}, 'arm_R': {'slots': set()}}
    told = lambda drawing, thick=16., near={'arm_L': arm}: outfit.of_bare_arms(named, clothes, {'Cup'}, parts, near, thick, drawing)
    assert told(_with_an_arm(hand, arm)) == {'L_Hand'}, 'and what it holds stays'
    assert not told(_with_an_arm(hand, arm, hand_paint=SLEEVE)), 'a glove ends at its own hem'
    assert not told(_with_an_arm(hand, arm, arm_paint=SLEEVE)), 'a sleeve reaches it'
    assert not told(_with_an_arm(hand, arm), near={}) and not told(_with_an_arm(hand, arm), 0)
    clothes.skin = None
    assert not told(_with_an_arm(hand, arm)), 'nothing tells what her skin is like'


def test_a_hand_that_is_drawn_again_goes_with_the_sleeve_whatever_its_name_says(monkeypatch):
    class Enough(Exception):
        """What goes and what stays is told by then."""

    monkeypatch.setattr(outfit, '_with_nothing_on', lambda scene_, groups, skin: (_ for _ in ()).throw(Enough(groups)))
    named = Shown(Room=box(0, 0, 200, 160), L_Sleeve=box(44, 40, 130, 64), L_Hand=box(20, 40, 44, 64), Cup=box(10, 30, 20, 40))
    named.lights, named.attachments = set(), [{'slot': piece.slot} for piece in named.drawn]
    parts = {name: {'slots': set()} for name in ('arm_R', 'leg_L', 'leg_R', 'trunk')}
    parts['arm_L'] = {'slots': {'L_Sleeve', 'L_Hand', 'Cup'}}
    figure = {'slots': {'L_Sleeve', 'L_Hand'}, 'head_slots': set()}
    seen = []
    monkeypatch.setattr(outfit, 'shown', lambda scene_, slots, *_: seen.append(set(slots)) or NONE)
    for anew, stays in ((set(), {'L_Hand', 'Cup'}), ({'L_Hand'}, {'Cup'})):
        seen.clear()
        with pytest.raises(Enough):
            outfit.wardrobe(named, figure, parts, (), {'L_Hand', 'Cup'}, {'Cup'}, SKIN, anew)
        assert stays <= seen[0] and seen[1] == {'L_Sleeve', 'L_Hand', 'Cup'} - stays


def test_a_hand_that_is_drawn_again_keeps_its_fingers():
    hand, sleeve = box(20, 40, 60, 80), box(60, 44, 130, 76)
    no_hair = outfit.Hidden(set(), NONE, NONE, level(WALL))
    clothes = outfit.Wardrobe({}, set(), hand | sleeve, NONE, NONE, level(WALL), NONE, NONE, {}, no_hair)
    drawn, everything = _with_an_arm(hand, sleeve), Shown(Wall=box(0, 0, 200, 160))
    masks, whole = {'girl': hand | sleeve, 'arm': hand | sleeve}, (0, 0, SIZE[1], SIZE[0])
    let_go = lambda hands: outfit.fitted(everything, clothes, drawn, whole, masks, NONE, hands=hands)[0].weights
    free = [np.asarray(let_go(hands)) for hands in (None, hand)]
    free = [np.asarray(Image.fromarray(a.astype(np.float32)).resize(SIZE[::-1], Image.NEAREST)) for a in free]
    inside, beyond = wear(hand, 10), wear(sleeve, 12)
    assert np.allclose(free[0][inside], outfit.START, atol=.02) and np.allclose(free[1][inside], outfit.HAND, atol=.02)
    assert np.allclose(free[1][beyond], outfit.START, atol=.02)


def test_a_knee_that_became_the_room_is_gone_and_one_that_a_skirt_covers_is_not():
    knee = box(60, 20, 90, 150)
    gone = lambda **masks: outfit.gone_from(SimpleNamespace(stays=NONE), knee, masks, 20)
    assert gone(leg=box(60, 60, 90, 150)) > dressing.GONE
    assert gone(leg=knee) == gone(skirt=box(40, 0, 120, 160)) == 0
    assert gone(leg=box(66, 20, 96, 150)) == 0, 'it is drawn a little aside'


def test_the_end_of_a_strand_that_a_veil_hid_goes_where_it_would_stand_off_her():
    veil, lock = box(20, 0, 80, 70), box(40, 10, 60, 130)
    named = Shown(Room=box(0, 0, 200, 160), Lock=lock, Veil=veil)
    named.lifted = {'Lock'}
    (gone,) = outfit.ends_lifted(named, veil, box(90, 0, 150, 120), 12).values()
    assert gone[14:50, 44:56].all() and not gone[~veil].any()
    assert not outfit.ends_lifted(named, veil, box(30, 0, 150, 66), 12), 'over her own hair it stays'


def test_drawn_hair_goes_on_over_the_room_from_where_the_old_clothes_were_and_the_hair_of_a_poster_does_not():
    own, strand, poster, hid = level(WALL), box(60, 20, 80, 140), box(150, 20, 170, 140), box(40, 0, 120, 80)
    drawn = painted(painted(own.copy(), strand, (90, 60, 50), 0), poster, (90, 60, 50), 0)
    there = rest.over_the_room(drawn, own, hid, NONE, strand | poster)
    assert there[hid].all() and there[84:136, 63:77].all() and not there[:, 140:].any() and not there[90:, 90:].any()


# --- what the model draws at all


def test_a_cell_beside_drawn_ones_is_let_go_late_save_where_it_holds_her_eyes():
    weights, keep = np.zeros((96, 160), np.float32), np.zeros((96, 160), bool)
    weights[32:64, 32:96], keep[40, 100] = .9, True
    cells = place.by_cells(weights, keep)
    assert (cells[32:64, 32:96] == np.float32(.9)).all() and (cells[16:32, 32:96] == np.float32(place.LATE)).all()
    assert not cells[32:48, 96:].any() and not cells[:16].any() and not cells[:, 112:].any()


def test_what_the_model_was_held_at_to_the_end_is_not_taken_from_its_drawing():
    weights = np.zeros((96, 160), np.float32)
    weights[32:64, 32:96], weights[32:64, 96:112] = .9, .3
    where, less = (place.drawn_where(weights, (160, 96), spill)[..., 0] for spill in (0, 5))
    assert where[42:54, 42:86].min() > .97 and where[:, 106:].max() < .05
    assert less[44:52, 46:82].min() > .97 and less[:, 95:].max() < .05


# --- what goes on out of sight


def test_the_end_of_a_thin_strand_goes_on_under_new_clothes_as_no_fan():
    above, thin, wide = box(100, 0, 200, 160), box(40, 20, 100, 26), box(40, 70, 100, 150)
    drawn = level(WALL)
    drawn[thin | wide], drawn[above] = SLEEVE, SKIN
    sheet, _ = paint.patch_sheet(drawn, thin | wide, NONE, above, above, NONE, ~NONE)
    there = sheet[..., 3] > 127
    assert there[box(101, 22, 104, 24)].all() and not there[box(110, 0, 200, 30)].any()
    assert there[box(101, 90, 130, 130)].all() and np.abs(sheet[box(101, 90, 130, 130), :3] - np.float32(SLEEVE)).max() < 8


def test_the_outline_of_a_slanting_arm_goes_on_unbroken_where_it_is_hidden():
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    on, aside = (cols - 50) * .55 + (rows - 10) * .835, (cols - 50) * .835 - (rows - 10) * .55
    arm = (np.abs(aside) <= 14) & (on > 0) & (on < 150)
    hidden = arm & (on > 60)
    drawn = painted(level(WALL), arm, SKIN, 2)
    drawn[on > 60] = SLEEVE
    sheet = paint.cloth_sheet(drawn, arm & ~hidden, hidden, NONE, NONE, NONE).astype(np.float32)
    rim = arm & ~wear(arm, 1) & (on > 70) & (on < 140)
    assert (sheet[rim, 3] > 60).all() and (sheet[rim, :3].max(-1) < 120).all(), 'no dashes'


def test_a_black_sleeve_over_another_arm_ends_at_its_own_edge_though_no_line_is_drawn():
    front, back = box(20, 70, 180, 94), box(90, 20, 114, 150)
    drawn = level(WALL)
    drawn[back], drawn[front] = SKIN, (30, 28, 34)
    whose = matte.parted(drawn, front | back, [box(22, 76, 30, 90), box(94, 22, 110, 30)])
    assert (whose[wear(front, 2)] == 0).all() and (whose[20:68, 92:112] == 1).all()


def test_hair_the_rig_never_had_under_the_old_hat_is_the_drawings():
    old = box(60, 40, 190, 140)
    named, clothes, own = _behind(old)
    hair = box(140, 40, 180, 70)                        # above the room, beside the lock the rig has
    drawn = painted(own.copy(), hair, SLEEVE, 2)
    out, taken = outfit.only_new(named, clothes, {'Hair_back'}, drawn, NONE, NONE, NONE, hair)
    assert taken[hair].all() and (np.abs(out - drawn).max(-1)[wear(hair, 6)] < 12).all()
    out, taken = outfit.only_new(named, clothes, {'Hair_back'}, drawn, NONE, NONE, NONE, NONE)
    assert not taken[hair].any(), 'a thing the model put in the room is not hers'


def test_the_piece_of_a_hairpin_that_hardly_shows_goes_with_the_others():
    named = Shown(R_Pin_1=box(40, 40, 60, 60), R_Pin_2=box(58, 40, 70, 60), R_Pin_3=box(68, 40, 80, 60), L_Pin_1=box(140, 40, 160, 60),
                  R_Pin_9=box(120, 100, 130, 110), Glasses=box(40, 60, 80, 70))
    head = {piece.slot for piece in named.drawn}
    assert outfit.of_one_thing(named, head - {'R_Pin_1'}, {'R_Pin_1'}) == {'R_Pin_2', 'R_Pin_3'}


def test_the_veil_of_a_hat_is_known_by_its_name_when_no_mask_has_it():
    said = ['hat', 'hair ornament', 'white feather']
    assert all(outfit.named(n, said) for n in ('Hat_shawl_01', 'Feathers_2', 'Ornament_R'))
    assert not any(outfit.named(n, said) for n in ('Hair_back', 'White_01', 'Hatch', 'Glasses'))


def test_a_forearm_and_a_sleeve_in_the_mask_of_a_hand_are_none_where_the_rig_names_the_hand():
    parts = {'arm_R': {'slots': {'R_Hand_01', 'R_Finger_01', 'R_Forearm_01', 'R_Ribbon_02', 'R_Glove', 'R_Bottle', 'R_UpperArm'}},
             'arm_L': {'slots': {'L_Finger_01', 'L_Wrist_01'}}}
    hands = {'R_Hand_01', 'R_Finger_01', 'R_Forearm_01', 'R_Ribbon_02', 'R_Glove', 'R_Bottle', 'L_Finger_01', 'L_Wrist_01'}
    assert outfit.only_arms(parts, hands) == {'R_Forearm_01', 'R_Ribbon_02'}, 'without a hand by name, her wrist may be it'


def test_white_clothes_before_a_white_window_are_new_all_the_same():
    window, blouse = (250, 250, 248), box(60, 40, 140, 140)
    own = level(window)
    drawn = painted(own.copy(), blouse, window, 2)
    clothes = outfit.Wardrobe({}, set(), blouse, NONE, NONE, own, NONE, NONE, {}, outfit.Hidden(set(), NONE, NONE, own))
    assert outfit._anew(clothes, drawn, {'girl': blouse}, 1)[blouse].all(), 'it is drawn round'
    assert not outfit._anew(clothes, drawn, {'girl': box(0, 0, 40, 160)}, 1)[60:120, 80:120].any(), 'a window with a frame'
    open_ = painted(own.copy(), blouse, window, 2)
    open_[:90, 100:] = window          # its line is broken
    assert not outfit._anew(clothes, open_, {'girl': blouse}, 1)[60:120, 80:120].all()
    clothes.body = box(80, 40, 120, 140)
    assert outfit._anew(clothes, open_, {'girl': blouse}, 1)[clothes.body].all(), 'the model was shown a grey shape there'


def test_the_room_between_her_arm_and_her_side_is_no_cloth_though_she_is_all_round_it():
    own = level(WALL)
    own[:, 80:120:8] = 90                       # a paling, that the drawing shows too
    girl, gap = box(40, 20, 160, 160), box(80, 60, 120, 110)
    drawn = own.copy()
    drawn[girl & ~gap] = SLEEVE
    clothes = outfit.Wardrobe({}, set(), girl, NONE, NONE, own, NONE, NONE, {}, outfit.Hidden(set(), NONE, NONE, own))
    anew = outfit._anew(clothes, drawn, {'girl': girl}, 1)
    assert anew[girl & ~gap].all() and not anew[wear(gap, 4) & (own[..., 0] > 100)].all()


def test_white_clothes_that_the_edge_of_the_picture_cuts_are_new_as_well():
    window, dress = (250, 250, 248), box(60, 40, 140, SIZE[0])
    own = level(window)
    drawn = painted(own.copy(), dress, window, 2)
    drawn[-6:, 64:136] = window                 # (the picture ends there, no line does)
    clothes = outfit.Wardrobe({}, set(), dress, NONE, NONE, own, NONE, NONE, {}, outfit.Hidden(set(), NONE, NONE, own))
    assert outfit._anew(clothes, drawn, {'girl': dress}, 1)[dress].all()


def test_her_brow_that_an_old_band_hid_is_no_cloth_of_the_new_ones():
    face, band, top = box(60, 20, 140, 90), box(60, 20, 140, 40), box(50, 100, 150, 150)
    named = Shown(Wall=box(0, 0, 200, 160), Face=face, Blouse=top, Headband=band)
    named.attachments = [{'slot': piece.slot} for piece in named.drawn]
    own = painted(level(WALL), face, SKIN, 0)
    clothes = outfit.Wardrobe({'trunk': ['Blouse'], 'headwear': ['Headband']}, set(), top | band, band, face & ~band, own, face,
                              NONE, {}, outfit.Hidden(set(), NONE, NONE, own))
    drawn = painted(painted(own.copy(), face, np.array(SKIN) - 40, 0), top, SLEEVE, 2)      # (a shade lies on it now)
    layers = outfit.taken_apart(named, None, clothes, {'head': {'slots': {'Face', 'Headband'}}}, drawn,
                                {'girl': face | top, 'face': face, 'skirt': top})
    assert [layer.name for layer in layers] == ['trunk'] and not (layers[0].mask & face).any()


def test_the_line_under_a_sleeve_that_no_mask_has_is_no_slit_in_her_clothes(monkeypatch):
    sleeve, skirt = box(40, 60, 120, 90), box(60, 93, 180, 150)
    named = Shown(Wall=box(0, 0, 200, 160), Skirt=skirt, L_Sleeve=sleeve)
    named.attachments = [{'slot': piece.slot} for piece in named.drawn]
    own, worn = level(WALL), box(40, 60, 180, 150)
    clothes = outfit.Wardrobe({'trunk': ['Skirt'], 'arm_L': ['L_Sleeve']}, set(), worn, worn, NONE, own, NONE, NONE, {},
                              outfit.Hidden(set(), NONE, NONE, own))
    drawn = painted(painted(own.copy(), skirt | box(60, 88, 120, 95), (40, 50, 90), 0), sleeve, (44, 54, 94), 0)
    drawn[89:93, 40:120] = (30, 40, 80)
    monkeypatch.setattr(outfit, 'told_apart', lambda scene, moments, clothes, parts, drawn, whole, names: {names[0]: whole})
    layers = outfit.taken_apart(named, None, clothes, {'head': {'slots': set()}}, drawn,
                                {'girl': sleeve | skirt, 'sleeve': sleeve, 'skirt': skirt})
    assert {layer.name for layer in layers} == {'arm_L', 'trunk'}
    assert np.any([layer.mask for layer in layers], axis=0)[89:93, 62:118].all()


def test_between_a_hand_and_the_sleeve_the_drawing_brings_to_it_no_room_shows_and_the_hands_own_line_stays(monkeypatch):
    hand, wrist, sleeve = box(40, 60, 80, 100), box(80, 60, 86, 100), box(86, 60, 180, 100)
    named = Shown(Wall=box(0, 0, 200, 160), L_Sleeve=box(80, 56, 180, 104), L_Hand=hand)
    named.attachments = [{'slot': piece.slot} for piece in named.drawn]
    own, worn = painted(level(WALL), hand, SKIN, 0), box(80, 56, 180, 104)
    clothes = outfit.Wardrobe({'arm_L': ['L_Sleeve']}, {'L_Hand'}, worn, NONE, hand, own, hand, wrist, {},
                              outfit.Hidden(set(), NONE, NONE, own))
    drawn = painted(painted(own.copy(), wrist, SKIN, 0), sleeve | box(46, 58, 180, 61), SLEEVE, 0)
    monkeypatch.setattr(outfit, 'told_apart', lambda scene, moments, clothes, parts, drawn, whole, names: {names[0]: whole})
    layer, = outfit.taken_apart(named, None, clothes, {'head': {'slots': set()}}, drawn,
                                {'girl': hand | wrist | sleeve, 'sleeve': sleeve | box(46, 58, 180, 61)})
    assert layer.name == 'arm_L' and layer.mask[64:96, 80:178].all() and not (layer.mask & hand).any()


def test_where_a_hand_gave_up_what_the_sleeve_hid_the_drawing_goes_on_with_it_up_to_the_new_sleeve():
    hand, strip, sleeve = box(40, 60, 100, 100), box(100, 60, 105, 100), box(105, 60, 180, 100)
    drawn = painted(painted(level(WALL), hand | strip, SKIN, 0), sleeve, SLEEVE, 0)
    sheet = paint.cloth_sheet(drawn, strip | sleeve, box(80, 60, 100, 100), NONE, NONE, NONE, strip).astype(float)
    assert np.abs(sheet[64:96, 100:104, :3] - SKIN).max() < 12 and np.abs(sheet[64:96, 112:176, :3] - SLEEVE).max() < 12
    assert np.abs(sheet[64:96, 84:98, :3] - SKIN).max() < 12, 'and under it as well'


def test_a_bare_arm_behind_a_gloved_hand_goes_on_to_the_edge_of_the_glove(monkeypatch):
    hand, arm = box(40, 40, 100, 80), box(60, 60, 140, 150)
    named = Shown(Wall=box(0, 0, 200, 160), L_Sleeve=box(56, 56, 144, 154), L_Glove=hand)
    named.attachments = [{'slot': piece.slot} for piece in named.drawn]
    own, worn = painted(level(WALL), hand, (30, 26, 36), 2), box(56, 56, 144, 154)
    clothes = outfit.Wardrobe({'arm_L': ['L_Sleeve']}, {'L_Glove'}, worn, NONE, grow(hand, 4), own, hand, NONE, {},
                              outfit.Hidden(set(), NONE, NONE, own))
    drawn = painted(painted(level(WALL), arm, SKIN, 2), hand, (30, 26, 36), 2)
    monkeypatch.setattr(outfit, 'told_apart', lambda scene, moments, clothes, parts, drawn, whole, names: {names[0]: whole})
    layer, = outfit.taken_apart(named, None, clothes, {'head': {'slots': set()}}, drawn, {'girl': arm | hand, 'arm': arm})
    assert layer.mask[(arm & ~grow(hand, 1)) & wear(arm, 2)].all() and not (layer.mask & wear(hand, 2)).any()


def test_a_large_drawing_goes_on_from_the_hair_drawn_where_a_hat_hid_a_flat_patch():
    hair, hat, patch = box(60, 30, 150, 110), box(40, 10, 100, 70), box(50, 30, 90, 60)
    own = painted(painted(level(WALL), hair, (200, 196, 190), 0), patch, (120, 118, 122), 0)
    clothes = outfit.Wardrobe({}, set(), hat, hat, hair & ~hat, own, hair | patch, NONE, {},
                              outfit.Hidden({'Hair'}, hair | patch, hat, level(WALL)))
    drawn = painted(level(WALL), hair, (200, 196, 190), 0)
    made, new = outfit.fitted(Shown(Wall=box(0, 0, 200, 160)), clothes, drawn, (0, 0, SIZE[1], SIZE[0]), {'girl': hair, 'hair': hair}, NONE)
    start = np.asarray(made.start.resize(SIZE[::-1])).astype(float)
    assert not new.any() and np.abs(start - drawn).max(-1)[wear(hair | patch | hat, 4) & ~grow(hair ^ grow(hair, 1), 3)].max() < 12


def test_a_black_sleeve_that_the_segmenter_calls_hair_as_well_is_a_sleeve():
    own, sleeve = level(WALL), box(60, 40, 140, 140)
    clothes = outfit.Wardrobe({}, set(), sleeve, NONE, NONE, own, NONE, NONE, {}, outfit.Hidden(set(), NONE, NONE, own))
    drawn = painted(own.copy(), sleeve, (30, 28, 34), 0)
    masks = {'girl': sleeve, 'sleeve': sleeve, 'hair': box(60, 40, 100, 140)}
    everything = Shown(Wall=box(0, 0, 200, 160))
    _, new = outfit.fitted(everything, clothes, drawn, (0, 0, SIZE[1], SIZE[0]), masks, NONE)
    assert new[wear(sleeve, 6)].all()
    less = {word: mask for word, mask in masks.items() if word != 'sleeve'}
    _, new = outfit.fitted(everything, clothes, drawn, (0, 0, SIZE[1], SIZE[0]), less, NONE)
    assert not new[box(64, 44, 94, 136)].any(), 'what nothing else is called is hair'


def test_a_crack_as_thin_as_a_hair_that_the_old_clothes_hid_is_a_hole_as_well():
    pieces = stacked((0, box(0, 0, 100, 160), WALL, 0), (1, box(100, 0, 200, 160), WALL, 0))
    for piece, col in zip(pieces, (99, 100)):       # both have a soft edge there
        piece.sample[:, col] *= .6
        piece.seen[:, col] *= .6
    lacks = rest.unpainted(pieces, scene.owners(pieces), NONE, box(40, 40, 160, 120))
    assert np.any([NONE] + [spot for _, spot in lacks], axis=0)[41:119, 98:102].all()


def test_a_hole_the_rig_never_painted_gets_its_paint_where_her_hair_shows_as_well():
    hole = box(90, 70, 110, 90)
    hair = box(60, 20, 140, 140)

    class Undressed(Shown):
        made, official = set(), None

    named = Undressed(Hair_back=hair & ~hole)
    named.drawn[0].index = 3
    moments = type('M', (), {'as_on': staticmethod(lambda slot, points: [[0, 1.]] * len(points))})
    drawn = painted(level(WALL), hair, SLEEVE, 0)
    patches = outfit.finished(named, moments, {'Hair_back'}, drawn, NONE, hair, hair, hair)
    laid = np.any([outfit._laid(patch, SIZE).body() for patch in patches], axis=0)
    assert laid[wear(hole, 1)].all()


def test_a_hole_in_the_room_that_her_skirt_hid_is_filled_with_what_moves_as_the_room_does():
    hole, hair = box(90, 60, 130, 100), box(60, 20, 100, 140)

    class Undressed(Shown):
        made, official = set(), None

    named = Undressed(Sofa=box(0, 0, 200, 160) & ~hole, Hair_back=hair & ~hole)
    for piece, index in zip(named.drawn, (1, 3)):
        piece.index = index
    moments = type('M', (), {'as_on': staticmethod(lambda slot, points: [[0, 1.]] * len(points))})
    drawn = painted(level(WALL), hair, SLEEVE, 0)
    patches = {patch.stands[1]: outfit._laid(patch, SIZE).body() for patch in
               outfit.finished(named, moments, {'Hair_back'}, drawn, NONE, hole, NONE, hair)}
    assert patches['Hair_back'][64:96, 92:98].all() and patches['Sofa'][64:96, 102:128].all()
    assert not patches['Hair_back'][:, 104:].any()


@pytest.mark.parametrize('lighter', (0, 24))
def test_a_hole_in_the_room_goes_on_in_its_colour_under_the_clothes_that_slide_over_it(lighter):
    hole, new = box(60, 60, 140, 100), box(63, 30, 160, 130)

    class Undressed(Shown):
        made, official = {'trunk_new_0'}, None

    named = Undressed(Sofa=box(0, 0, 200, 160) & ~hole, trunk_new_0=new)
    for piece, index in zip(named.drawn, (1, 3)):
        piece.index = index
    moments = type('M', (), {'as_on': staticmethod(lambda slot, points: [[0, 1.]] * len(points))})
    own = np.clip(np.float32(WALL) + lighter, 0, 255)       # (the drawing shows it in the shade of her new pose)
    named.drawn[0].sample[..., :3] = own / 255 * named.drawn[0].sample[..., 3:]
    patch, = outfit.finished(named, moments, set(), painted(level(WALL), new, SLEEVE, 0), new, hole, NONE, NONE)
    laid = outfit._laid(patch, SIZE)
    assert patch.stands[1] == 'Sofa' and laid.body()[64:96, 60:100].all()
    assert np.abs(laid.whole(laid.sample)[64:96, 60:100, :3] * 255 - own).max() < 12


@pytest.mark.parametrize('beside, emptied', ((True, False), (False, False), (True, True)))
def test_the_room_between_her_arms_is_not_her_heads_though_her_mask_goes_on_over_it(beside, emptied):
    head, arms, gap = box(70, 0, 130, 30), box(40, 60, 160, 140), box(80, 80, 120, 100)
    hole = box(80, 80, 100, 100) if beside else box(60, 70, 140, 120)     # (the sofa's paint begins in the gap, or behind an arm)

    class Undressed(Shown):
        made, official = {'held_new_0'}, None

    named = Undressed(Sofa=box(0, 0, 200, 160) & ~hole, held_new_0=arms & ~gap, Head=head)
    for piece, index in zip(named.drawn, (1, 3, 5)):
        piece.index = index
    moments = type('M', (), {'as_on': staticmethod(lambda slot, points: [[0, 1.]] * len(points))})
    drawn = painted(painted(level(WALL), arms & ~gap, SLEEVE, 0), head, SKIN, 0)
    if emptied:             # (the sofa has paint there, but the old shade of her)
        named.drawn[0].sample[hole], named.drawn[0].seen[hole] = np.append(np.float32(SKIN) / 255, 1), 1
    patches = outfit.finished(named, moments, {'Head'}, drawn, arms & ~gap, hole, hole if emptied else NONE, head | arms)
    assert [patch.stands[1] for patch in patches] == ['Sofa'] and patches[0].level < 3


def test_a_patch_of_the_room_meets_the_rigs_own_paint_with_no_step_and_leaves_light_and_shade_alone():
    patch = box(40, 40, 100, 100)
    drawn = level(WALL) - 24                                # (the room lies in the shade of her new pose)
    drawn[40:100, 40:70] -= 20                              # (and has a fold of its own there)
    mine = np.dstack([np.uint8(drawn), np.full(SIZE, 255, np.uint8)])
    out = paint.met(mine, patch, level(WALL), ~patch).astype(float)
    assert np.abs(out[60:80, 90:98, :3] - WALL).max() < 4 and np.abs(out[60:80, 74:80, :3] - out[60:80, 60:66, :3]).min() > 14
    sunlit = level(WALL) - 24.
    sunlit[:, 101:] = drawn[:, 101:] + 90
    assert np.abs(paint.met(mine, patch, sunlit, box(101, 40, 120, 100))[..., :3].astype(float) - drawn).max() < 1


def test_a_patch_takes_no_tone_where_an_outline_lies_a_little_aside():
    patch = box(40, 40, 100, 100)
    drawn, mine = level(WALL), level(WALL)
    drawn[60:80, :] = mine[62:82, :] = HAIR                 # (a strand that runs out of the patch, drawn two px higher)
    out = paint.met(np.dstack([np.uint8(drawn), np.full(SIZE, 255, np.uint8)]), patch, mine, box(100, 40, 130, 100))
    assert np.abs(out[40:100, 40:100, :3].astype(float) - drawn[40:100, 40:100]).max() < 6


def test_a_chip_of_what_lies_behind_is_covered_beside_her_only():
    own = np.zeros(SIZE, np.int32)              # 0 the sky, 1 the blossoms, 2 her new clothes
    own[box(20, 20, 180, 140)] = 1
    own[box(120, 20, 180, 140)] = 2
    own[box(110, 60, 120, 70)] = own[box(60, 60, 70, 70)] = 0
    worn, new = box(40, 20, 180, 140), own == 2
    chips = outfit._chips(own, [0, 1], worn, new)
    assert chips[62:68, 112:118].all() and not chips[:, :100].any()


def test_a_few_pixels_where_the_drawing_has_no_strand_make_no_patch():
    dots = np.zeros(SIZE, bool)
    dots[40:120:8, 100] = True

    class Undressed(Shown):
        made, official = set(), None

    named = Undressed(Room=box(0, 0, 200, 160), Hair_back=box(60, 20, 90, 140))
    for piece, index in zip(named.drawn, (1, 3)):
        piece.index = index
    assert not outfit.finished(named, None, {'Hair_back'}, level(WALL), NONE, NONE, dots | np.roll(dots, 1, 1), NONE)


def test_a_thin_strand_over_the_old_clothes_is_lifted_off_with_the_braid_beside_it():
    braid, strand, side = box(80, 20, 110, 140), box(112, 60, 115, 100), box(20, 0, 60, 60)
    named = Shown(Body=box(40, 40, 160, 160), Braid=braid, Strand=strand, Side=side, Tip=box(56, 36, 62, 44))
    clothes = type('W', (), {'old': {'Body'}, 'groups': {}, 'hands': set()})
    figure = {'slots': {'Body', 'Braid', 'Strand', 'Side', 'Tip'}}
    assert outfit.in_front(named, figure, clothes, NONE) == {'Braid', 'Strand'}


def test_a_piece_that_shows_none_of_her_face_does_not_carry_it():
    named = Shown(Hair_back=box(60, 20, 140, 140))
    assert outfit._face(named.drawn, {'Hair_back'}, NONE) is None


def test_what_goes_with_the_old_clothes_beside_a_strand_is_all_of_it_or_nothing_and_never_her_face():
    body, sleeve, lock = box(20, 20, 80, 140), box(92, 20, 160, 140), box(76, 0, 96, 160)
    named = Shown(Wall=box(0, 0, 200, 160), Body=body, Hair_side=lock, Sleeve=sleeve)
    worn = (body | sleeve) & ~(lock & ~sleeve)
    assert not outfit._gaps(named, {'Body', 'Sleeve'}, worn).any(), 'it lies between the two'
    chin = Shown(Face=box(60, 20, 140, 100), Collar_L=box(40, 60, 96, 140), Collar_R=box(104, 60, 160, 140))
    assert not outfit._gaps(chin, {'Collar_L', 'Collar_R'}, box(40, 60, 96, 140) | box(104, 60, 160, 140))[:96].any()


def test_a_stocking_that_the_segmenter_calls_an_arm_as_well_is_the_leg_that_was_there():
    arm, leg = box(20, 40, 90, 60), box(60, 70, 180, 100)
    named = Shown(Wall=box(0, 0, 200, 160), L_Sleeve=box(16, 36, 96, 74), R_Leg_01=box(70, 72, 176, 98))
    clothes = outfit.Wardrobe({'arm_L': ['L_Sleeve'], 'leg_R': ['R_Leg_01']}, set(), NONE, NONE, NONE, level(WALL), NONE, NONE, {},
                              outfit.Hidden(set(), NONE, NONE, level(WALL)))
    claims = outfit.claimed(named, clothes, {'arm': arm | grow(leg, 2), 'stocking': leg})
    assert not (claims['arm'] & leg).any() and claims['arm'][arm].mean() > .95 and claims['leg'][leg].all()
    assert not claims['arm'][~grow(arm, 1)].any(), 'nor is its rim'
    assert (outfit.claimed(named, clothes, {'arm': arm, 'stocking': leg})['arm'] == arm).all()


def _on_her(hair, stays=NONE):
    return outfit.Wardrobe({}, set(), NONE, NONE, stays, painted(level(WALL), hair, (230, 150, 120), 0), hair, NONE, {},
                           outfit.Hidden({'Hair'}, hair, NONE, level(WALL)))


def test_a_frill_of_a_new_headband_that_the_segmenter_calls_hair_is_the_headbands():
    hair, band, frill, shade = box(40, 20, 160, 100), box(50, 40, 150, 50), box(50, 32, 150, 40), box(50, 50, 150, 56)
    clothes = _on_her(hair, hair)
    drawn = painted(painted(clothes.bare.copy(), band | frill, (24, 22, 28), 0), shade, (190, 110, 90), 0)
    _, masks = outfit.cleared(clothes, drawn, {'girl': hair, 'hair': hair & ~band, 'headband': band}, ('headband',))
    assert masks['headband'][wear(band | frill, 1)].all() and not masks['headband'][wear(shade, 1)].any()
    assert not masks['headband'][60:].any() and not (masks['hair'] & masks['headband']).any()


def test_a_strand_that_the_drawing_adds_over_the_new_clothes_is_no_slit_in_them():
    hair, dress, strand = box(60, 10, 140, 50), box(40, 50, 170, 150), box(120, 40, 132, 140)
    clothes = _on_her(hair, hair)
    drawn = painted(painted(clothes.bare.copy(), dress, SLEEVE, 0), strand, (230, 150, 120), 1)
    drawn, masks = outfit.cleared(clothes, drawn, {'girl': hair | dress, 'hair': hair | strand, 'skirt': dress & ~strand})
    there = strand & box(0, 56, 200, 134)
    assert np.abs(drawn[there] - SLEEVE).max() < 12 and not masks['hair'][there].any() and masks['skirt'][there].all()
    assert (masks['hair'][hair] == (hair | strand)[hair]).all(), 'hers stays hers'


def test_her_hair_that_shows_between_an_arm_and_her_body_is_behind_them():
    hair, dress, arm, gap = box(60, 10, 140, 50), box(100, 50, 170, 150), box(40, 50, 86, 150), box(86, 60, 100, 150)
    clothes = _on_her(hair, hair)
    drawn = painted(painted(painted(clothes.bare.copy(), dress, SLEEVE, 0), arm, SKIN, 1), gap, (230, 150, 120), 0)
    said = {'girl': hair | dress | arm | gap, 'hair': hair | gap, 'arm': arm, 'skirt': dress}
    after, masks = outfit.cleared(clothes, drawn, said)
    assert (after == drawn).all() and masks['hair'][gap].all() and (masks['skirt'] == dress).all()


def test_the_hair_of_a_poster_behind_her_is_no_strand_the_drawing_added():
    hair, dress, poster = box(60, 10, 140, 50), box(40, 50, 170, 150), box(150, 60, 162, 140)
    clothes = _on_her(hair, hair)
    clothes.bare = painted(clothes.bare, poster, (230, 150, 120), 1)
    drawn = painted(clothes.bare.copy(), dress & ~poster, SLEEVE, 0)
    after, _ = outfit.cleared(clothes, drawn, {'girl': hair | dress, 'hair': hair | poster, 'skirt': dress & ~poster})
    assert (after == drawn).all()


def test_what_is_worn_in_her_hair_is_told_by_its_name():
    assert all(outfit.in_hair(slot) for slot in ('R_Hair_Acc_01', 'Hair_Ribbon', 'hair_band_02', 'L_HairRibborn', 'hair_tie'))
    assert not any(outfit.in_hair(slot) for slot in ('R_Hair_02', 'hairnet_01', 'Chest_Ribbon', 'Halo_01', 'Eye_L'))


def test_an_arm_that_became_hair_is_no_arm_any_more():
    arm, girl = box(40, 40, 60, 120), box(20, 20, 160, 140)
    masks = {'girl': girl, 'hair': arm, 'arm': NONE}
    assert not dressing.clothed(masks, SIZE)[arm].any() and dressing.clothed(masks, SIZE)[girl & ~arm].all()
    assert dressing.clothed(masks | {'arm': arm}, SIZE)[arm].all()


def test_a_narrow_gap_between_two_of_the_old_clothes_goes_with_them_and_a_strand_over_them_stays():
    strap, apron, lock = box(40, 20, 80, 140), box(88, 20, 150, 140), box(100, 0, 106, 160)
    named = Shown(Hair_back=box(20, 10, 180, 150), Strap=strap, Apron=apron, Hair_front=lock)
    worn = (strap | apron) & ~lock
    gaps = outfit._gaps(named, {'Strap', 'Apron'}, worn)
    assert gaps[30:130, 81:87].all() and not gaps[:, :80].any() and not gaps[:, 95:].any()


def test_what_ends_where_the_room_does_goes_on_to_the_edge_of_the_still():
    mask = box(50, 100, 90, 150)
    out = outfit.to_the_edge(mask, (0, 0, 200, 150))
    assert (out[150:, 50:90]).all() and not out[150:, :50].any() and (out[:150] == mask[:150]).all()
    picture = np.dstack([mask * 200.] * 3)
    assert (outfit.to_the_edge(picture, (0, 0, 200, 150))[155, 60] == 200).all()


def test_clothes_go_on_under_the_strand_that_parts_them():
    strand = box(95, 0, 110, 160)
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, strand, SLEEVE, 0))
    part = box(40, 40, 160, 120) & ~strand
    read = order.read(pieces, part, scene.owners(pieces), painted(scene.flat(pieces), part, SKIN, 0), scene.flat(pieces))
    bands = order.joined(pieces, part, read, order.bands(pieces, part, read), 50)
    assert (np.any(list(bands.values()), axis=0) | part)[44:116, 44:156].all()
    assert wear(part, 1).any()


def test_an_elbow_on_a_desk_ends_at_its_outline_there_and_goes_on_under_the_strand():
    strand, desk = box(95, 0, 110, 160), box(0, 100, 200, 160)
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, strand & ~desk, SLEEVE, 0), (20, desk, (235, 235, 240), 0))
    part = box(40, 40, 160, 100) & ~strand | box(40, 100, 80, 120) | box(120, 100, 160, 120)
    read = order.read(pieces, part, scene.owners(pieces), painted(scene.flat(pieces), part, SKIN, 0), scene.flat(pieces))
    read.under = {1: strand, 2: desk}
    free, ends = (np.any(list(order.joined(pieces, part, read, {1: NONE, 2: NONE}, 50, on).values()), axis=0) for on in (None, {2: part & desk}))
    assert free[102:118, 82:118].all() and not ends[102:118, 82:118].any() and ends[44:96, 97:108].all()


def _undressed(made=(), **rows):
    class Undressed(Shown):
        official = None

    named = Undressed(**rows)
    named.made = set(made)
    for n, piece in enumerate(named.drawn):
        piece.index = 2 * n
    return named, type('M', (), {'as_on': staticmethod(lambda slot, points: [[0, 1.]] * len(points))})


def _laid_of(patches, slot):
    laid = outfit._laid(next(patch for patch in patches if patch.stands[1] == slot), SIZE)
    return laid.body(), laid.whole(laid.sample)[..., :3] * 255


def test_her_shadow_stays_in_the_patch_of_what_lies_over_the_piece_that_it_is_laid_on():
    hole, new = box(60, 60, 140, 120), box(80, 20, 120, 140)
    named, moments = _undressed(['trunk_new_0'], Wall=box(0, 0, 200, 100), trunk_new_0=new, Desk=box(0, 90, 200, 160))
    clear, shaded = level(WALL), level(np.array(WALL) * .7)
    for picture in (clear, shaded):
        picture[new] = SLEEVE
    freer = outfit.Freer(NONE, hole, NONE, NONE, set(), 1., shaded, 0)
    patches = outfit.finished(named, moments, set(), clear, new & ~box(0, 90, 200, 160), hole, NONE, NONE, freer)
    (wall, on_wall), (desk, on_desk) = (_laid_of(patches, slot) for slot in ('Wall', 'Desk'))
    assert wall[65:85, 62:74].all() and np.abs(on_wall[65:85, 62:74] - WALL).max() < 4
    assert desk[95:115, 62:74].all() and np.abs(on_desk[95:115, 62:74] - np.array(WALL) * .7).max() < 4


def test_a_patch_lies_under_the_lock_that_was_lifted_off_her_for_the_drawing():
    gap, wall, sweat = box(90, 60, 100, 90), box(0, 0, 200, 160), box(100, 60, 130, 90)
    named, moments = _undressed(Wall=wall, Sweat=sweat)
    whole = _undressed(Wall=wall, Lock=box(80, 20, 120, 140), Sweat=sweat)[0]
    named.drawn[1].index = whole.drawn[2].index
    level_of = lambda: next(patch.level for patch in outfit.finished(named, moments, {'Sweat'}, level(SLEEVE), NONE, gap, gap, gap) if patch.stands[1] == 'Sweat')
    assert level_of() > 4
    whole.lifted, named.official = {'Lock'}, whole      # (it lies at 2, below the drop of sweat that is the nearest thing of hers)
    assert 0 < level_of() < 2


def test_the_line_along_a_desk_before_her_is_drawn_whole_on_the_desk():
    edge, lap = 100, box(60, 40, 140, 101)
    named, moments = _undressed(['trunk_new_0'], Wall=box(0, 0, 200, 160), trunk_new_0=lap, Desk=box(0, edge, 200, 160))
    drawn = painted(level(WALL), lap, SLEEVE, 0)
    drawn[edge:], drawn[edge:edge + 2] = (235, 235, 240), (40, 40, 50)
    freer = outfit.Freer(NONE, box(60, edge, 140, 120), NONE, NONE, set(), 3.)
    body, paint = _laid_of(outfit.finished(named, moments, set(), drawn, lap, NONE, NONE, NONE, freer), 'Desk')
    assert body[edge, 64:136].all() and paint[edge, 64:136].max() < 110


def test_where_a_patch_covers_an_outline_the_soft_rim_of_what_lay_under_it_goes_too():
    under, over = box(40, 20, 100, 140), box(60, 20, 97, 140)
    named, moments = _undressed(Wall=box(0, 0, 200, 160), Hair_1=under, Hair_2=over)
    named.drawn[1].alpha[20:140, 97:99] = .25
    freer = outfit.Freer(NONE, NONE, NONE, NONE, set(), 1.)
    gone = box(90, 40, 97, 120)
    patches = outfit.finished(named, moments, {'Hair_1', 'Hair_2'}, level(WALL), NONE, gone, gone, NONE, freer)
    laid = np.any([outfit._laid(patch, SIZE).body() for patch in patches], axis=0)
    assert laid[45:115, 92:99].all() and not laid[45:115, 110:].any()


def test_glass_covers_up_to_its_own_outline_and_a_veil_does_not():
    alpha = np.zeros((60, 60), np.float32)
    alpha[10:50, 10:50], alpha[13:47, 13:47], alpha[20:23, 13:50] = 1, .45, 0        # (a strip of it is not painted at all)
    piece = lambda alpha: scene.Piece(0, 'bottle', np.s_[0:60, 0:60], np.dstack([alpha] * 4), alpha, (60, 60))
    bottle = outfit._to_its_outline(piece(alpha))
    assert not piece(alpha).body()[30, 30] and bottle[12:48, 12:48].all() and not bottle[5, 5]
    faint = np.full((60, 60), np.float32(.3))
    faint[20:24, 20:24] = 1
    assert (outfit._to_its_outline(piece(faint)) == piece(faint).body()).all()


def test_the_soft_side_of_an_outline_is_the_lines_and_a_shade_beside_it_is_not():
    drawn = np.full((60, 60, 3), 230, np.float32)
    drawn[30:33], drawn[29], drawn[33:] = 40, 190, 90       # (a line three pixels wide, its soft side, and the cloth it is of)
    upper = np.zeros((60, 60), bool)
    upper[30:] = True
    fringe = outfit._fringe(drawn, ~upper, upper)
    assert fringe[29].all() and fringe.sum() == 60
    drawn[20:30] = 190
    assert not outfit._fringe(drawn, ~upper, upper)[:27].any() and outfit._fringe(drawn, ~upper, upper).sum() < 30


def test_paint_is_carried_on_with_how_much_it_covers_where_nothing_known_lies_ahead():
    picture = np.zeros((20, 30, 4), np.float32)
    picture[5:8, 5:8] = (10, 20, 30, 255)
    known, wanted = box_(20, 30, 5, 5, 8, 8), box_(20, 30, 20, 12, 24, 16)
    assert (paint.straight_on(picture, known, wanted)[wanted] == (10, 20, 30, 255)).all()


def box_(height, width, x0, y0, x1, y1):
    out = np.zeros((height, width), bool)
    out[y0:y1, x0:x1] = True
    return out


# --- her head, and what stays hers


def test_up_on_her_head_goes_from_her_mouth_to_her_eyes_however_her_head_lies():
    face = box(40, 20, 140, 130)
    named = Shown(Face=face, L_Eye=box(60, 50, 70, 65), R_Eye=box(60, 85, 70, 100), Mouth=box(110, 68, 114, 82))
    got = outfit.head(named, None, {'head_slots': {'Face', 'L_Eye', 'R_Eye', 'Mouth'}}, face)
    assert got['up'] == [-1, 0] and np.abs(np.subtract(got['mouth'], (111.5, 74.5))).max() < 1
    assert got['at'][0] < 60 and abs(got['at'][1] - 74.5) < 1, 'beyond her eyes, as seen from her mouth'


def test_her_hair_may_lie_round_the_middle_of_her_head_and_not_beyond_the_line_of_her_mouth():
    on = outfit.on_head(SIZE, {'at': [80, 80], 'far': 50, 'mouth': [110, 80], 'up': [-1, 0]})
    assert on[80, 35] and on[35, 80] and on[80, 107] and not on[80, 25] and not on[25, 80]
    assert not on[80, 115], 'near enough, but past her mouth'


def test_hair_that_hangs_over_nothing_but_a_shadow_of_the_old_clothes_is_not_lifted():
    named = Shown(Body=box(40, 40, 90, 160), Body_shadow=box(100, 40, 160, 160), Hair_1=box(60, 60, 66, 120),
                  Hair_2=box(120, 60, 126, 120))
    clothes = type('W', (), {'old': {'Body', 'Body_shadow'}, 'groups': {}, 'hands': set()})
    assert outfit.in_front(named, {'slots': {'Body', 'Body_shadow', 'Hair_1', 'Hair_2'}}, clothes, NONE) == {'Hair_1'}


def test_a_strand_that_ends_in_under_a_lifted_one_of_its_thing_goes_with_it_and_one_in_sight_stays():
    named = Shown(Hair_02=box(60, 70, 70, 110), Bow=box(62, 40, 72, 60), Hair_03=box(75, 40, 85, 100), Hair_01=box(60, 30, 75, 90))
    assert outfit.going_under(named, {'Hair_02', 'Hair_03', 'Bow'}, {'Hair_01'}) == {'Hair_02'}


def test_hair_behind_her_that_the_rig_has_finished_is_not_given_to_the_drawing():
    named, clothes, own = _behind(box(60, 40, 190, 140))
    drawn = painted(own.copy(), box(104, 40, 126, 130), (190, 150, 120), 0)
    freer = outfit.Freer(NONE, NONE, NONE, NONE, set(), 1., kept=box(95, 0, 135, 90))
    out, taken = outfit.only_new(named, clothes, {'Hair_back'}, drawn, NONE, box(104, 40, 126, 90), NONE, NONE, freer)
    kept = box(105, 45, 125, 80)
    assert not taken[kept].any() and np.abs(out - own)[kept].max() < 1
    assert taken[box(106, 100, 124, 125)].all(), 'what is not kept is the drawing\'s still'


def test_the_mass_of_her_hair_stays_on_her_head_and_behind_her_whatever_lock_hangs_over_it():
    named = Shown(Hair_03=box(60, 20, 140, 150), Coat=box(70, 80, 130, 160), Hair_02=box(70, 20, 130, 60),
                  Hair_04=box(88, 90, 100, 140), Hair_01=box(60, 15, 95, 145))
    named.attachments = [{'slot': piece.slot} for piece in named.drawn]
    head = {'at': [100, 50], 'far': 40, 'mouth': [100, 70], 'up': [0, -1]}
    assert outfit.going_under(named, {'Hair_02', 'Hair_03', 'Hair_04'}, {'Hair_01'}, head, ['Coat']) == {'Hair_04'}


def test_hair_that_lies_spread_on_her_shadow_does_not_go_with_the_lock_on_her_coat():
    named = Shown(Bed=box(0, 0, 200, 160), Body_shadow=box(10, 10, 190, 150), Hair_02=box(70, 30, 130, 70),
                  Coat=box(60, 80, 140, 150), Hair_03=box(76, 120, 90, 150), Hair_01=box(70, 40, 80, 140))
    assert outfit.hanging_with(named, {'Hair_02', 'Hair_03'}, {'Hair_01'}, {'Coat', 'Body_shadow'}) == {'Hair_03'}


def test_up_on_her_head_goes_to_her_hair_when_her_mouth_is_not_in_sight():
    face, hair, eye = box(60, 40, 110, 100), box(35, 40, 60, 100), box(80, 50, 86, 60)
    for named in (Shown(Hair=hair, Face=face), Shown(Hair=hair, Face=face, L_Eye=eye)):
        got = outfit.head(named, None, {'head_slots': {piece.slot for piece in named.drawn}}, face)
        assert got['up'][0] < -.99 and got['at'][0] < 75 and got['mouth'][0] > 90, 'she lies with her head to the left'
    assert outfit.head(Shown(Face=face), None, {'head_slots': {'Face'}}, face) is None
    # (nothing but where her shoulders are)
    lies = [[0, 0, .9]] * 5 + [[150, 40, .5], [150, 50, .5]]
    assert outfit.head(Shown(Face=face), None, {'head_slots': {'Face'}}, face, lies)['up'][0] < -.9
    assert outfit.head(Shown(Face=face), None, {'head_slots': {'Face'}}, face, [[*one[:2], .2] for one in lies]) is None


# (her head, upright, with a face 40 px across: the top of her skull is from y 58 to 85 above her)
TOPPED = {'at': [100, 80], 'size': 40, 'up': [0, -1]}


@pytest.mark.parametrize('hair, kept', [(50, set()), (76, {'cap_01', 'cap_02'})], ids=['her hair is whole under it', 'it is cut off flat'])
def test_a_hat_stays_on_when_her_head_is_not_drawn_under_it(hair, kept):
    named = Shown(Hair=box(60, hair, 140, 110), Face=box(75, 76, 125, 130), cap_01=box(60, 50, 140, 76), cap_02=box(60, 76, 140, 80))
    assert outfit.kept_on(named, {'Hair', 'Face'}, {'cap_01', 'cap_02'}, TOPPED) == kept


def test_a_halo_is_no_top_of_her_head_and_a_crown_that_nothing_paints_tells_nothing():
    halo = Shown(Halo=box(60, 50, 140, 90), Face=box(75, 76, 125, 130), cap=box(60, 50, 140, 76))
    assert outfit.kept_on(halo, {'Halo', 'Face'}, {'cap'}, TOPPED) == {'cap'}
    # (a frill beside her: what goes with it was never the top of her head)
    frill = Shown(Face=box(75, 76, 125, 130), Frill=box(60, 55, 85, 76))
    assert outfit.kept_on(frill, {'Face'}, {'Frill'}, TOPPED) == set()
    assert outfit.kept_on(halo, {'Halo', 'Face'}, {'cap'}, None) == set()


def test_her_mouth_may_be_named_for_her_lips():
    face = box(40, 20, 140, 130)
    named = Shown(Face=face, L_Eye=box(60, 50, 70, 60), R_Eye=box(110, 50, 120, 60), Lip=box(84, 100, 96, 104))
    assert outfit.head(named, None, {'head_slots': {piece.slot for piece in named.drawn}}, face)['up'] == [0, -1]


@pytest.mark.parametrize('end, hand, behind', [('open', False, True), ('drawn', False, False), ('open', True, False)],
                         ids=['her ankle breaks off at a hat', 'her foot lies on it', 'her hand lies on it'])
def test_a_limb_that_breaks_off_inside_a_thing_before_her_goes_on_behind_it(end, hand, behind):
    hat, leg = box(100, 20, 190, 110), box(20, 40, 150, 80)
    drawn = np.full(NONE.shape + (3,), (120, 60, 70), np.float32)
    drawn[leg], drawn[leg & ~box(0, 43, 147 if end == 'drawn' else 200, 77)] = (250, 220, 205), (50, 30, 40)
    assert outfit._behind(hat, leg, drawn, box(120, 40, 150, 80) & hand) == behind


# --- what of the rig is hers and goes with her old clothes


class Rig(Shown):
    """The same, as `dressing` asks a scene: none of its pieces is a light."""
    lights: set = set()


def _taken(named, her, old, worn, **masks):
    """What goes of the room with `old`, of a scene whose other pieces of hers are `her`, seen by a segmenter as `masks` say."""
    pieces = Rig(**named)
    clothes = SimpleNamespace(worn=worn, old=set(old))
    found = {'girl': worn, 'face': box(0, 0, 40, 40), 'dress': worn} | masks
    return set(dressing.goes_too(pieces, {'slots': set(her), 'head_slots': set(), 'creatures': {}}, clothes, found))


def test_what_lies_on_her_old_clothes_goes_and_what_they_lie_on_stays():
    # (a segmenter takes the telephone for nothing she wears)
    dress, phone = box(40, 30, 160, 130), box(70, 60, 110, 76)
    named = {'Bed': box(0, 0, 200, 160), 'Dress': dress, 'Phone': phone, 'Nail': box(130, 60, 136, 66)}
    assert _taken(named, ['Dress'], ['Dress'], dress & ~phone) == {'Phone'}
    # (a tuft of grass before her skirt is the room's: there is more of it elsewhere)
    grass = {'Grass_01': box(60, 100, 100, 116), 'Grass_02': box(0, 140, 40, 156)}
    assert _taken(named | grass, ['Dress'], ['Dress'], dress & ~phone & ~grass['Grass_01']) == {'Phone'}


def test_the_pieces_of_one_thing_go_or_stay_together():
    worn = box(20, 30, 100, 130)
    # (little of the other side of her quilt lies on her; of the box she has only the smaller piece)
    named = {'Quilt_01': worn, 'Quilt_02': box(98, 30, 170, 130), 'Box_01': box(20, 130, 40, 150), 'Box_02': box(40, 130, 190, 160)}
    assert _taken(named, ['Quilt_01', 'Box_01'], ['Quilt_01', 'Box_01'], worn) == {'Quilt_02'}


def test_what_she_holds_goes_however_far_off_her_it_lies():
    dress, cover, pages = box(20, 20, 60, 60), box(130, 90, 180, 130), box(150, 82, 160, 90)
    named = {'Desk': box(0, 0, 200, 160), 'Dress': dress, 'Book_01': pages, 'Book_cover': cover}
    assert _taken(named, ['Dress'], ['Dress'], dress, held=cover) == {'Book_cover'}
    assert _taken(named | {'Book_01': pages, 'Book_02': cover}, ['Dress'], ['Dress'], dress, held=cover) >= {'Book_01', 'Book_02'}


def test_what_shows_through_a_thing_she_holds_is_none_of_it():
    dress, dome, sign = box(20, 40, 90, 130), box(80, 10, 190, 110), box(100, 40, 140, 80)
    pieces = Rig(Sky=box(0, 0, 200, 160), Sign=sign, Dress=dress, Umbrella=dome)
    glass = pieces.drawn[-1]
    glass.sample *= .2
    glass.seen *= .2
    for under in pieces.drawn[:-1]:     # (seen through it)
        under.seen[:] = np.where(glass.body() | (glass.alpha > 0), under.sample[..., 3] * .8, under.seen)
    pieces.drawn[0].seen[sign | dress] = 0
    clothes = SimpleNamespace(worn=dress, old={'Dress'})
    found = {'girl': dress, 'face': box(0, 0, 40, 40), 'dress': dress, 'umbrella': dome, 'held': dome}
    figure = {'slots': {'Dress', 'Umbrella'}, 'head_slots': set(), 'creatures': {}}
    assert dressing.goes_too(pieces, figure, clothes, found) == []


def test_she_holds_what_her_hand_reaches_and_no_other_thing_of_that_kind():
    dress, hand, cup, far = box(20, 20, 60, 60), box(60, 30, 72, 44), box(74, 28, 90, 46), box(140, 100, 160, 120)
    named = {'Desk': box(0, 0, 200, 160), 'Dress': dress, 'L_Hand': hand, 'Mug': cup, 'Teapot': far}
    assert _taken(named, ['Dress', 'L_Hand'], ['Dress', 'L_Hand'], dress | hand, held=cup | far) == {'Mug'}


@pytest.mark.parametrize('thing, goes', [('Ball', True), ('Joystick_01', False), ('Car_handle_01', False),
                                         ('Helicopter_Gun_01', False)])
def test_what_she_steers_stays_though_her_hand_is_round_it(thing, goes):
    dress, palm, knob, finger = box(20, 20, 60, 60), box(60, 30, 80, 50), box(72, 30, 92, 50), box(78, 36, 96, 44)
    named = {'Desk': box(0, 0, 200, 160), 'Dress': dress, 'L_Hand_palm': palm, thing: knob, 'L_Hand_finger': finger}
    hers = ['Dress', 'L_Hand_palm', 'L_Hand_finger']
    assert (thing in _taken(named, hers, hers, dress | palm | finger)) == goes      # (her hand is closed round it)
    assert (thing in _taken(named, hers[:2], hers[:2], dress | palm, held=knob)) == goes     # (a segmenter saw her hold it)


def test_the_rest_of_a_thing_of_hers_goes_with_it_however_little_of_it_she_had():
    dress, quilt, lace = box(20, 20, 70, 100), box(30, 60, 60, 120), box(70, 30, 80, 40)
    named = {'Dress': dress, 'Quilt_01': quilt, 'Lace_01': lace, 'R_Sash_01': box(20, 100, 30, 110)}
    # (the larger half of her quilt, a lace that touches none of the others and one that lies far off her)
    rest = {'Quilt_02': box(58, 60, 190, 150), 'Lace_02': box(90, 30, 100, 40), 'Lace_03': box(185, 0, 200, 10)}
    old = ['Dress', 'Quilt_01', 'Lace_01', 'R_Sash_01']
    worn = dress | quilt | lace
    assert _taken(named | rest, old, old, worn) == {'Quilt_02', 'Lace_02'}
    # (no table is hers for the lace on it)
    table = {'Table_Lace_01': lace, 'Table_Lace_02': box(90, 30, 100, 40)}
    assert _taken({'Dress': dress} | table, ['Dress', 'Table_Lace_01'], ['Dress', 'Table_Lace_01'], worn) == set()


def test_the_fingers_of_a_hand_on_the_room_go_on_from_the_arm_that_goes():
    arm, wrist, palm = box(20, 20, 40, 80), box(20, 79, 40, 90), box(20, 89, 40, 110)
    named = {'L_Arm_01': arm, 'R_Arm_02': arm, 'R_hand_base': palm, 'R_wrist': wrist}
    # (no mask tells of them, but the girl's)
    assert _taken(named, ['L_Arm_01'], ['L_Arm_01'], arm, girl=arm | wrist | palm) == {'R_Arm_02', 'R_wrist', 'R_hand_base'}


def test_a_bag_goes_with_its_straps_and_a_belts_loose_end_with_her():
    dress, strap, bag, belt = box(40, 20, 80, 120), box(40, 30, 80, 36), box(100, 60, 150, 100), box(70, 100, 110, 106)
    # (the belt of a helmet that lies in the room is the helmet's)
    named = {'Dress': dress, 'Bag_Strap': strap, 'Bag': bag, 'Belt_01': belt, 'Helmet_Belt': box(70, 110, 110, 116)}
    assert _taken(named, ['Dress', 'Bag_Strap'], ['Dress', 'Bag_Strap'], dress) == {'Bag', 'Belt_01'}


def test_what_her_fingers_lie_round_from_before_and_behind_is_in_her_hand():
    dress, palm, thumb, console = box(100, 20, 160, 140), box(40, 40, 70, 80), box(60, 40, 90, 50), box(40, 40, 100, 90)
    named = {'R_Hand': palm, 'Console': console, 'R_Hand_Thumb': thumb, 'Dress': dress}
    old = ['R_Hand', 'R_Hand_Thumb', 'Dress']
    assert _taken(named, old, old, dress | palm | thumb) == {'Console'}
    # (what her hand only lies on is none she holds, nor what is large)
    under = {'Console': console, 'R_Hand': palm, 'R_Hand_Thumb': thumb, 'Dress': dress}
    assert _taken(under, old, old, dress | palm | thumb) == set()


def test_the_tail_of_her_costume_is_cloth_and_a_tail_that_grew_stays():
    dress, tail = box(40, 20, 100, 130), box(104, 90, 120, 106)
    named = {'Dress': dress, 'Tail_01': tail}
    worn = dress | box(98, 100, 104, 106)
    assert _taken(named, ['Dress'], ['Dress'], worn, **{'rabbit tail': NONE}) == {'Tail_01'}
    assert _taken(named, ['Dress'], ['Dress'], worn) == set()


def test_a_bangle_is_no_fringe():
    assert not outfit.hairy('bangle_01') and pose._label('bangle_01') == 'accessory'
    assert outfit.hairy('Front_bang_01') and pose._label('bangs') == 'hair'


def test_a_name_of_an_animation_is_no_beings():
    rows = [{'name': name, 'bone': 0} for name in ('Idle_Neck', 'Idle_Eye', 'Cat_Head', 'Cat_Body', 'Wall', 'Floor', 'Desk', 'Cup',
                                                   'Lamp', 'Book', 'Door', 'Rug', 'Vase', 'Clock', 'Plant', 'Frame')]
    assert set(limb.creatures({'slots': rows})) == {'cat'}


def test_a_name_alone_takes_nothing_of_the_room_that_lies_on_no_mask_of_her():
    dress = box(40, 30, 100, 130)
    named = {'Dress': dress, 'Lamp_body': box(110, 40, 150, 100), 'Stand_body': box(98, 110, 140, 130)}
    assert _taken(named, ['Dress'], ['Dress'], dress) == set()


def test_outerwear_is_a_garment_by_its_name():
    assert all(outfit.sewn(slot) for slot in ('R_Outerwear_01', 'Kimono_02', 'B_Haori'))
    assert not outfit.sewn('Flower_01')


def test_no_halo_ear_or_piece_of_her_face_is_lifted_off_her_nor_anything_she_wears_that_is_no_hair():
    old, lock = box(20, 60, 180, 150), box(40, 30, 52, 100)
    named = {'Body': old, 'Face': box(60, 20, 120, 70), 'Hair_01': lock, 'halo_01': box(130, 40, 150, 100),
             'R_Ear_01': box(154, 40, 172, 100), 'Bangle_01': box(122, 80, 128, 130), 'Hair_02': box(60, 20, 116, 64)}
    pieces = Rig(**named)
    figure = {'slots': set(named), 'head_slots': set(named) - {'Body'}}
    clothes = SimpleNamespace(old={'Body'}, groups={'trunk': ['Body']}, hands=set())
    # (of the large lock on her brow only the tip lies on her clothes)
    assert outfit.in_front(pieces, figure, clothes, named['Face']) == {'Hair_01'}


def test_the_whites_of_her_eyes_are_her_face_whatever_they_are_called_and_no_headwear():
    named = {'Face_01': box(40, 20, 160, 140), 'L_White': box(60, 60, 90, 80), 'Goggles_Mask': box(50, 50, 150, 90),
             'L_Eyebrow': box(60, 45, 90, 52), 'Hair_01': box(30, 0, 170, 40)}
    assert outfit.of_face(Rig(**named), set(named), ['diving mask']) == {'Face_01', 'L_White', 'L_Eyebrow'}


def test_what_lies_almost_wholly_in_the_mask_of_her_headwear_is_headwear_though_it_is_called_hair():
    named = {'Hair_01': box(20, 20, 180, 140), 'Hair_Ecc_01': box(60, 30, 100, 60), 'Ahoge': box(120, 20, 140, 60)}
    hats, hair = box(56, 16, 144, 64), box(116, 16, 144, 64)
    assert outfit.under_headwear(Rig(**named), set(named), hats, hair) == {'Hair_Ecc_01'}


def test_what_has_grown_on_her_is_headwear_only_when_that_is_what_she_is_said_to_wear():
    named = {'Hair_01': box(20, 20, 180, 140), 'L_horn': box(60, 30, 100, 60), 'Rabbit_ear_01': box(120, 20, 140, 60)}
    hats, hair = box(56, 16, 144, 64), box(0, 100, 10, 110)
    assert outfit.under_headwear(Rig(**named), set(named), hats, hair, ['straw hat']) == set()
    assert outfit.under_headwear(Rig(**named), set(named), hats, hair, ['headband', 'rabbit ears']) == {'Rabbit_ear_01'}


def test_a_halo_and_a_wing_are_no_locks():
    assert outfit.lock('B_Hair_05') and outfit.lock('L_Twin_tail_01')
    assert not any(outfit.lock(name) for name in ('Halo_02', 'R_B_Wing_01', 'L_horn', 'Rabbit ear_01', 'Tail_01'))


def test_the_tip_of_a_strand_does_not_stay_in_the_air_when_the_strand_is_lifted():
    named = {'Face': box(60, 20, 130, 80), 'Hair_tip': box(20, 120, 40, 140), 'Hair_01': box(20, 40, 40, 122), 'Hair_00': box(20, 40, 62, 56)}
    pieces = Rig(**named)
    assert outfit.loose(pieces, {'Face', 'Hair_tip', 'Hair_00'}, {'Hair_01'}) == {'Hair_tip'}
    assert outfit.loose(pieces, {'Face', 'Hair_00'}, {'Hair_01'}) == set()
    assert outfit.hanging_with(pieces, {'Face', 'Hair_tip', 'Hair_00'}, {'Hair_01'}, set()) == {'Hair_tip'}


def test_the_picture_to_segment_holds_a_leg_the_rig_hangs_on_the_room(tmp_path):
    leg = ('Leg_01', 'root', capsules((WIDTH, HEIGHT), [([(380, 470), (660, 470)], 22, SKIN)]))
    build(tmp_path, rig_paint() + [leg, ('Far_leg', 'root', capsules((WIDTH, HEIGHT), [([(40, 40), (70, 40)], 10, SKIN)]))])
    edit.posed_still(tmp_path / 'reference', tmp_path / 'official', 'Idle_01', 0., 'rig.json')
    told = dressing.look(tmp_path / 'reference', tmp_path / 'official', tmp_path / 'look')
    left, top, right, bottom = told['place']
    still = scene.Scene(tmp_path / 'reference', tmp_path / 'official')
    legs = {piece.slot: np.nonzero(piece.body()) for piece in still.pieces((), still.everything) if piece.slot.endswith('leg') or piece.slot == 'Leg_01'}
    assert right > legs['Leg_01'][1].max() and left > legs['Far_leg'][1].max()


def test_only_masks_of_the_words_now_said_are_read_and_bedding_in_the_mask_of_a_dress_is_not_hers(tmp_path):
    cushion = ('Cushion', 'hip', capsules((WIDTH, HEIGHT), [([(470, 480), (600, 480)], 34, (200, 200, 90))]))
    build(tmp_path, rig_paint() + [cushion])
    rig, still = tmp_path / 'reference', tmp_path / 'official'
    edit.posed_still(rig, still, 'Idle_01', 0., 'rig.json')
    look = dressing.look(rig, still, tmp_path / 'look')
    pieces = scene.Scene(rig, still)
    bodies = {piece.slot: piece.body() for piece in pieces.pieces((), pieces.everything)}
    left, top, right, bottom = look['place']
    (tmp_path / 'masks').mkdir()
    for word, slots in {'girl': ('Body', 'Neck', 'Face'), 'face': ('Face',), 'dress': ('Body', 'Cushion'), 'helmet': ('Face',)}.items():
        mask = np.any([bodies[slot] for slot in slots], axis=0)
        Image.fromarray(np.uint8(mask) * 255).crop((left, top, right, bottom)).save(tmp_path / 'masks' / f'{word}.png')
    *_, figure, _, given, found, _ = dressing.told(rig, still, tmp_path / 'look', tmp_path / 'masks', (), (), ('dress',), None, None)
    assert 'helmet' not in found and given['hers']['Cushion'] == 0 and 'Cushion' not in figure['slots']


def test_a_lock_stays_when_her_hair_has_a_gap_without_it():
    face, old = box(70, 50, 130, 100), box(20, 110, 180, 160)
    top, left, right, low = box(62, 20, 150, 50), box(50, 20, 62, 140), box(100, 20, 150, 140), box(62, 130, 150, 140)
    named = {'Face': face, 'Hair_00': top, 'Hair_01': low, 'Hair_left': left, 'Hair_right': right, 'Hair_mid': box(62, 40, 104, 134)}
    assert outfit.torn(Rig(**named), set(named), {'Hair_mid'}, old, face) == {'Hair_mid'}
    assert outfit.torn(Rig(**named), set(named), {'Hair_left'}, old, face) == set()


def test_the_skin_of_her_face_stays_though_the_mask_of_a_headband_takes_it_in_and_its_name_does_not_say_face(tmp_path):
    build(tmp_path, [('Slip_shadow' if slot == 'Face' else slot, bone, picture) for slot, bone, picture in rig_paint()])
    rig, still = tmp_path / 'reference', tmp_path / 'official'
    edit.posed_still(rig, still, 'Idle_01', 0., 'rig.json')
    left, top, right, bottom = dressing.look(rig, still, tmp_path / 'look')['place']
    at = scene.Scene(rig, still)
    bodies = {piece.slot: piece.body() for piece in at.pieces((), at.everything)}
    (tmp_path / 'masks').mkdir()
    for word, slots in {'girl': ('Body', 'Neck', 'Slip_shadow'), 'face': ('Slip_shadow',), 'headband': ('Slip_shadow',)}.items():
        mask = np.any([bodies[slot] for slot in slots], axis=0)
        Image.fromarray(np.uint8(mask) * 255).crop((left, top, right, bottom)).save(tmp_path / 'masks' / f'{word}.png')
    given = dressing.told(rig, still, tmp_path / 'look', tmp_path / 'masks', ('headband',), (), (), None, None)[4]
    assert given['her_face'] == ['Slip_shadow'] and 'Slip_shadow' not in given['headwear']


def test_what_she_wears_on_her_head_is_told_by_the_last_word_of_its_name_with_its_strap_and_pin():
    named = {'Face': box(60, 60, 140, 140), 'Hair_01': box(40, 10, 180, 60), 'Suncap': box(50, 20, 150, 56), 'Suncap_Band': box(40, 56, 60, 100),
             'Heartpin': box(80, 30, 90, 40), 'Earring': box(150, 100, 156, 110)}
    assert outfit.headgear(Rig(**named), set(named)) == {'Suncap', 'Suncap_Band', 'Heartpin'}


def test_her_shoe_that_lies_apart_from_her_goes_too():
    dress, shoe = box(20, 20, 60, 60), box(140, 100, 170, 120)
    named = {'Floor': box(0, 0, 200, 160), 'Dress': dress, 'R_crocs_01': shoe, 'Shoe_rack': box(60, 120, 100, 150)}
    assert _taken(named, ['Dress'], ['Dress'], dress) == {'R_crocs_01'}


def test_the_end_of_her_scarf_that_flies_behind_her_goes_with_it_and_a_ribbon_of_the_room_stays():
    dress, flies, bow = box(20, 20, 60, 60), box(120, 20, 190, 50), box(120, 100, 150, 130)
    named = {'Floor': box(0, 0, 200, 160), 'muffler_08': flies, 'ribbon_04': bow, 'muffler_01': dress, 'ribbon_01': box(30, 30, 40, 40)}
    assert _taken(named, ['muffler_01', 'ribbon_01'], ['muffler_01', 'ribbon_01'], dress) == {'muffler_08'}
    assert outfit.garment('L_coat fur_02') == outfit.garment('R_coat fur_01') == 'coat fur' and not outfit.garment('BG_cloth')


def test_a_finger_of_the_rooms_middle_is_no_limb_of_hers():
    assert outfit.limb_of_hers('L_Middle_01') and outfit.limb_of_hers('leg_01')
    assert not outfit.for_her('BG_Middle_Coral_01') and not outfit.limb_of_hers('Ring_01')


def test_a_garments_strap_among_the_heads_pieces_goes_with_it():
    dress, strap = box(40, 80, 160, 150), box(90, 40, 100, 100)
    named = {'Room': box(0, 0, 200, 160), 'Dress': dress, 'Swimsuit_strap_01': strap}
    clothes = SimpleNamespace(worn=dress | strap, old={'Dress'})
    figure = {'slots': {'Dress', 'Swimsuit_strap_01'}, 'head_slots': {'Swimsuit_strap_01'}, 'creatures': {}}
    found = {'girl': dress | strap, 'face': box(0, 0, 40, 40), 'swimsuit': dress | strap}
    assert set(dressing.goes_too(Rig(**named), figure, clothes, found)) == {'Swimsuit_strap_01'}


def test_a_hairband_called_katyusha_is_worn_in_her_hair():
    assert outfit.in_hair('R_Katyusha_01') and outfit.in_hair('HairKatyusha') and not outfit.hairy('Katyusha_02')


def test_what_lies_on_a_cushion_goes_round_as_far_as_that_slides():
    still = {'slots': {'Cushion': {}}, 'way': (0, 0)}
    frames = {'near': {'slots': {'Cushion': {}}, 'way': (3, 4)}, 'far': {'slots': {'Cushion': {}}, 'way': (30, 0)}, 'gone': {'slots': {}, 'way': (90, 0)}}
    moments = SimpleNamespace(still=still, frames=frames, world=lambda points, at: points, pixels=lambda points, at: points,
                              as_on=lambda slot, points: 'room', vertices=lambda frame, slot: frame['slots'].get(slot))
    here = box(20, 20, 60, 60)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(outfit, 'posed', lambda weights, world, still, frame: world + (frame['way'] if weights == 'room' else (0, 0)))
        assert outfit._slides(moments, 'Cushion', lambda points: 'her', here) == 30 + outfit.LINE


def test_a_leaf_before_all_of_her_stays_so_where_it_is_only_drawn_smaller():
    leaf, smaller = box(60, 100, 140, 180), box(70, 110, 130, 180)
    body = box(20, 20, 180, 180) & ~smaller
    hands, drawn = body & False, np.where(smaller[..., None], np.float32([20, 90, 110]), np.float32([230, 200, 90]))
    drawn = soft(drawn, 1.5)     # (a plant close to the camera: soft, and without a line)
    assert outfit._behind(leaf, body, drawn, hands, foremost=True)
    assert not outfit._behind(leaf, body, drawn, hands)     # (what the rig has before some of her only may lie under her now)
    assert not outfit._behind(leaf, body, drawn, box(60, 100, 90, 130) & body, foremost=True)       # (a hand of hers holds it)
    lined = np.where((body & ~wear(body, 2))[..., None], np.float32(0), drawn)
    assert not outfit._behind(leaf, body, lined, hands, foremost=True)      # (her outline goes over it: she lies on it)
    assert not outfit._behind(leaf, box(20, 20, 180, 180) & ~box(100, 150, 130, 180), drawn, hands, foremost=True)      # (so much of it is no rim)


def test_animal_ears_named_in_one_word_have_grown_on_her():
    named = {'Hair_01': box(20, 20, 180, 140), 'L_KemoMimi_02': box(60, 30, 100, 60), 'R_Nekoear_01': box(120, 30, 140, 60)}
    hats, hair = box(56, 16, 144, 64), box(0, 100, 10, 110)
    assert outfit.under_headwear(Rig(**named), set(named), hats, hair, ['flower', 'hair ornament']) == set()
    assert all(outfit.hairy(slot) for slot in ('L_KemoMimi_02', 'L_komomimi_01', 'Usamimi_01', 'L_ratear_01'))
    assert not outfit.hairy('Earring_01')


def test_the_horns_that_stand_before_her_hat_stay():
    named = {'Face': box(60, 60, 140, 140), 'hat': box(40, 10, 180, 60), 'L_horn': box(60, 30, 70, 50),
             'Heartpin': box(80, 30, 90, 40)}
    assert outfit.headgear(Rig(**named), set(named)) == {'hat', 'Heartpin'}


def test_a_costumes_animal_ears_go_when_ears_are_said_to_be_worn():
    named = {'Face_01': box(40, 70, 160, 140), 'R_RabbitEar_01': box(20, 10, 40, 60), 'Usamimi_01': box(150, 10, 170, 60),
             'Ear_01': box(30, 90, 38, 110)}
    hats = box(20, 10, 40, 40) | box(150, 10, 170, 40)      # (the mask holds only so much of them)
    assert outfit.under_headwear(Rig(**named), set(named), hats, NONE, ['bunny ears']) == {'R_RabbitEar_01', 'Usamimi_01'}
    assert outfit.under_headwear(Rig(**named), set(named), hats, NONE, ['beret']) == set()
    assert outfit.of_face(Rig(**named), set(named), ['cat ear headband']) == {'Face_01', 'Ear_01'}


def test_what_the_rig_hangs_on_her_headwear_goes_with_it_and_so_do_the_shadows_named_for_it():
    bones = [{'name': name, 'parent': parent} for name, parent in (('head', None), ('face', 0), ('hat', 0), ('tip', 2))]
    named = {'Face': box(60, 70, 140, 140), 'Hair_01': box(50, 40, 150, 70), 'Helmet_01': box(50, 20, 150, 56),
             'L_Usamimi_01': box(60, 0, 80, 20), 'Band_end': box(150, 40, 170, 60), 'Lamp': box(180, 40, 200, 60),
             'Helmet_shadow': box(60, 56, 100, 66), 'Ribbon_shadow': box(100, 56, 140, 66), 'L_horn': box(120, 0, 140, 20)}
    on = {'Face': 1, 'Helmet_01': 2, 'L_Usamimi_01': 3, 'Band_end': 3, 'Lamp': 3}
    rig = {'bones': bones, 'slots': [{'name': name, 'bone': on.get(name, 0)} for name in named]}
    mask = box(50, 20, 170, 60)
    out = outfit.of_the_headwear(Rig(**named), rig, set(named), {'Helmet_01'}, mask)
    assert out == {'L_Usamimi_01', 'Band_end', 'Helmet_shadow'}


@pytest.mark.parametrize('eyed', [True, False], ids=['a head with eyes of its own', 'a second pair of things'])
def test_a_second_head_of_hers_loses_its_own_hat_with_hers(monkeypatch, eyed):
    hers = {'Head': box(20, 20, 80, 90), 'L_Eye': box(35, 45, 45, 55), 'Hat': box(20, 5, 80, 25),
            'head_ribbon': box(60, 30, 70, 36)}
    side = {'Side_Head': box(120, 20, 180, 90), 'Side_Hat': box(120, 5, 180, 25), 'Side_head_ribbon': box(160, 30, 170, 36)}
    side |= {'Side_L_Eye': box(135, 45, 145, 55)} if eyed else {}
    scene_ = Rig(**hers, **side)
    scene_.lifting = lambda gone: scene_
    bones = [{'name': name, 'parent': parent} for name, parent in (('root', None), ('head', 0), ('side', 0))]
    slots = [{'name': name, 'bone': 1 if name in hers else 2} for name in (*hers, *side)]
    moments = SimpleNamespace(rig={'bones': bones, 'slots': slots})
    monkeypatch.setattr(outfit, 'head', lambda *a: {'size': 40.})
    monkeypatch.setattr(outfit, 'kept_on', lambda *a: set())
    figure = {'head': 1, 'head_slots': set(hers)}
    told = outfit.other_heads(scene_, moments, figure, {'Hat'})
    # (what has the name of one of hers does as that does: her ribbon stays on, and so does the one of the side view)
    assert told == ([{'slots': sorted(side), 'hats': ['Side_Hat'], 'size': 40.}] if eyed else [])
    assert outfit.other_heads(scene_, moments, figure, set()) == [], 'nothing to take from the head of the still'


def test_an_accessory_of_her_head_is_worn_though_no_mask_says_so():
    assert outfit.in_hair('head_acc_03') and outfit.in_hair('head_ribbon shadow_01')
    assert not outfit.in_hair('Head_01') and not outfit.in_hair('chest_acc_01')


def test_a_band_within_the_outline_of_her_head_is_no_piece_of_her_face():
    named = {'Head_01': box(20, 20, 180, 140), 'Hairband_01': box(60, 24, 140, 36), 'Head_Frill_09': box(70, 36, 90, 46),
             'L_White': box(60, 60, 90, 80), 'L_Eye': box(62, 62, 88, 78)}
    assert outfit.of_face(Rig(**named), set(named), ['headdress']) == {'Head_01', 'L_White', 'L_Eye'}


FACE, NECK_UP, TIP = box(30, 10, 170, 80), box(50, 80, 120, 150), box(124, 56, 136, 150)


def _finger_tip_on_her_chin(TIP=TIP):
    """The sheets of a new neck and a finger beside it, or before it, whose tip lies over her chin, under a lifted lock: the
    drawing, and each sheet's level, where it lies and its paint."""
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, FACE, SKIN, 3))
    drawn = painted(painted(scene.flat(pieces), NECK_UP, SKIN, 2), TIP, SKIN, 2)
    old = stacked((5, NECK_UP, SLEEVE, 0))
    old[0].slot, everything = 'Old', (0, 0, SIZE[1], SIZE[0])
    official = SimpleNamespace(size=SIZE, everything=everything, pieces=lambda away, place: old, lifted={'Hair_01'},
                               attachments=[{'slot': 'none'}] * 20 + [{'slot': 'Hair_01'}])
    made = SimpleNamespace(size=SIZE, everything=everything, made=set(), gave_up=None, lost={}, pieces=lambda away, place: pieces,
                           official=official)
    moments = SimpleNamespace(world=lambda *a: None, as_on=lambda *a: None, frames={})

    class Cloth:
        comes_out = staticmethod(lambda *a: NONE.copy())

        def __call__(self, whole):
            return lambda points: np.ones((len(points), 1))

    layer, freer = outfit.Layer('trunk', ['Old'], 5, NECK_UP | TIP), outfit.Freer(NONE, NONE, NONE, TIP, {'Old'}, 5)
    parts, _ = outfit.put_on(made, moments, {'slot_10'}, layer, drawn, Cloth(), freer=freer)
    laid = [outfit._laid(part, SIZE) for part in parts]
    return drawn, [(part.level, piece.whole(piece.alpha) > .5, piece.whole(piece.sample)) for part, piece in zip(parts, laid)]


def test_a_finger_tip_on_her_chin_does_not_lift_her_neck_over_it():
    _, sheets_ = _finger_tip_on_her_chin()
    assert not any((there & NECK_UP).any() for level_, there, _ in sheets_ if level_ > 10)


@pytest.mark.parametrize('tip, reached', [(TIP, [box(56, 62, 104, 78)]),
                                          (box(73, 56, 97, 150), [box(50, 78, 62, 80), box(108, 78, 120, 80)])],
                         ids=['beside it', 'before it, a third as wide as her neck'])
def test_her_neck_goes_on_under_her_chin_as_if_the_finger_tip_were_not_there(tip, reached):
    _, sheets_ = _finger_tip_on_her_chin(tip)
    under_chin = np.any([there for level_, there, _ in sheets_ if level_ < 10], axis=0)
    assert all(under_chin[at & ~grow(tip, 2)].all() for at in reached), 'from both its outlines'


def test_a_finger_tip_on_her_chin_keeps_its_outline_though_her_neck_goes_on_right_beside_it():
    drawn, sheets_ = _finger_tip_on_her_chin()
    line = TIP & ~wear(TIP, 2) & FACE
    for _, there, sample in sheets_:
        shown = sample[..., :3] * 255 / np.maximum(sample[..., 3:], 1e-3)
        assert np.abs(shown - drawn)[there & line].max(initial=0) < 30


def test_a_layer_named_for_the_room_is_none_of_hers_though_it_lies_over_her():
    named = {'BG_mask', 'Wall', 'R_hair_bg', 'bg_skirt', 'BG_shadow_2', 'L_leg', 'BG_Halo'}
    assert limb.of_the_room(named) == {'BG_mask', 'Wall'}


def test_what_lies_behind_a_pane_of_the_room_stays():
    # (her reflection in a window: by its name a garment of hers)
    dress, mirrored, pane = box(20, 20, 60, 60), box(120, 20, 160, 60), box(100, 0, 200, 160)
    named = {'Room': box(0, 0, 200, 160), 'muffler_02': mirrored, 'BG_mask': pane, 'muffler_01': dress}
    assert _taken(named, ['muffler_01'], ['muffler_01'], dress) == set()
    del named['BG_mask']
    assert _taken(named, ['muffler_01'], ['muffler_01'], dress) == {'muffler_02'}


def test_her_hand_round_the_knob_of_a_lever_does_not_take_the_desk_it_stands_on():
    palm, knob, desk = box(58, 58, 74, 74), box(60, 60, 70, 70), box(68, 62, 190, 150)
    named = {'L_hand_01': palm, 'Brake_02': knob, 'Brake_01': desk, 'L_finger_01': box(62, 62, 68, 68)}
    assert _taken(named, ['L_hand_01', 'L_finger_01'], ['L_hand_01', 'L_finger_01'], palm) == set()
    # (a thing no larger than a hand can hold goes whole)
    named['Brake_01'] = box(68, 62, 90, 70)
    assert _taken(named, ['L_hand_01', 'L_finger_01'], ['L_hand_01', 'L_finger_01'], palm) == {'Brake_01', 'Brake_02'}


def test_a_weapon_that_rides_her_body_goes_and_one_on_the_wall_stays():
    dress = box(40, 30, 100, 130)
    named = {'Room': box(0, 0, 200, 160), 'Dress': dress, 'gun_01': box(90, 40, 110, 150)}
    clothes = SimpleNamespace(worn=dress, old={'Dress'})
    figure = {'slots': {'Dress'}, 'head_slots': set(), 'creatures': {}}
    found = {'girl': dress, 'face': box(0, 0, 40, 40), 'dress': dress}
    taken = lambda bones: set(dressing.goes_too(Rig(**named), figure, clothes, found, bones))
    assert taken({'Room': (1, 0), 'Dress': (2, 3, 0), 'gun_01': (4, 3, 0)}) == {'gun_01'}
    assert taken({'Room': (1, 0), 'Dress': (2, 3, 0), 'gun_01': (4, 0)}) == set()


def test_the_picture_of_the_rooms_own_skeletons_hangs_on_the_root():
    rig = {'bones': [{'name': 'root'}, {'name': 'arm', 'parent': 'root'}], 'slots': [{'name': 'Sleeve', 'bone': 'arm'}]}
    assert dressing.lines(rig) == {'~': (0,), 'Sleeve': (1, 0)}


def test_the_shadow_on_the_bone_of_a_thing_that_goes_goes_with_it():
    named = {'Shovel': box(20, 20, 40, 40), 'Shovel_water_shadow': box(150, 140, 170, 150), 'Bucket_shadow': box(0, 140, 20, 150)}
    pieces = Rig(**named).pieces((), None)
    bones = {'Shovel': 1, 'Shovel_water_shadow': 1, 'Bucket_shadow': 2}
    assert dressing._cast_by(pieces, bones, {'Shovel'}) == {'Shovel_water_shadow'}
    assert dressing._cast_by(pieces, bones, set()) == set()


def test_the_inside_of_her_cap_that_the_rig_counts_to_the_room_goes_with_it():
    pieces = Rig(Hat_Top=box(60, 20, 120, 50), cap_01=box(50, 10, 130, 60), Hat_on_wall=box(150, 100, 190, 130)).pieces((), None)
    assert dressing._under_her_hat(pieces, {'cap_01'}, ['cap_01']) == {'Hat_Top'}
    assert dressing._under_her_hat(pieces, {'cap_01'}, []) == set()


@pytest.mark.parametrize('name', ['L_pelvis_armor_01', 'Bottomskirt', 'Jumper_05'])
def test_her_armour_and_what_is_hers_by_such_a_name_goes_though_no_mask_knows_it(name):
    dress, against, apart = box(20, 20, 60, 60), box(58, 40, 130, 130), box(150, 120, 190, 150)
    assert _taken({'Floor': box(0, 0, 200, 160), 'Dress': dress, name: against}, ['Dress'], ['Dress'], dress) == {name}
    assert _taken({'Floor': box(0, 0, 200, 160), 'Dress': dress, name: apart}, ['Dress'], ['Dress'], dress) == set()


def test_her_hand_in_its_glove_goes_from_the_chair_beside_her():
    dress, gloves = box(20, 20, 60, 60), box(150, 100, 180, 130)
    named = {'Chair': box(0, 0, 200, 160), 'Dress': dress, 'gloves': gloves}
    assert _taken(named, ['Dress'], ['Dress'], dress, hand=gloves) == {'gloves'}
    assert _taken(named, ['Dress'], ['Dress'], dress) == set()         # (a pair that lies there holds no hand)


def test_the_folds_a_rig_hangs_on_the_cats_go_and_the_cats_she_holds_go_with_them_only_under_her_hand():
    dress, fold, cat, hand = box(20, 20, 120, 120), box(40, 90, 80, 115), box(70, 40, 110, 70), box(100, 60, 130, 80)
    named = {'Bed': box(0, 0, 200, 160), 'Dress': dress, 'L_Hand': hand, 'Cat_Cape_01': fold, 'Cat_Head_01': cat}
    clothes = SimpleNamespace(worn=dress | hand, old={'Dress', 'L_Hand'})
    figure = {'slots': {'Dress', 'L_Hand'}, 'head_slots': set(), 'creatures': {'cat': {'Cat_Cape_01', 'Cat_Head_01'}}}
    found = {'girl': dress, 'face': box(0, 0, 40, 40), 'dress': fold}
    assert set(dressing.goes_too(Rig(**named), figure, clothes, found)) == {'Cat_Cape_01', 'Cat_Head_01'}
    clothes = SimpleNamespace(worn=dress, old={'Dress'})        # (no hand on it: it lies on her and stays)
    figure = figure | {'slots': {'Dress'}}
    assert set(dressing.goes_too(Rig(**{k: v for k, v in named.items() if k != 'L_Hand'}), figure, clothes, found)) == {'Cat_Cape_01'}


def test_the_far_wing_of_the_toy_she_holds_goes_with_it_though_little_of_it_shows():
    dress, body, wing = box(20, 20, 60, 60), box(120, 80, 160, 130), box(158, 80, 185, 100)
    named = {'Floor': box(0, 0, 200, 160), 'Dress': dress, 'F_toy_body': body, 'B_toy_wing': wing | box(100, 0, 199, 70)}
    named['Curtain'] = box(100, 0, 199, 70)
    assert _taken(named, ['Dress'], ['Dress'], dress, held=body | wing) == {'F_toy_body', 'B_toy_wing'}


def test_the_leaves_and_beads_of_a_wreath_are_its_trimmings():
    assert outfit.trimming('T_Leaf_01') and outfit.trimming('RedBead_02') and outfit.trimming('T_Mesh_01')
    assert not outfit.trimming('HairLeaf_01') and not outfit.trimming('Halo_01') and not outfit.trimming('R_Hair_01')
    assert not outfit.trimming('Leaf_shadow')


def test_the_rest_of_her_cape_on_her_head_comes_off_with_it():
    cape, rest, dress = box(40, 20, 80, 60), box(78, 20, 190, 150), box(20, 100, 60, 140)
    named = {'L_cape_01': cape, 'L_cape_02': rest, 'Dress': dress, 'Wall': box(100, 20, 190, 150)}
    clothes = SimpleNamespace(worn=dress, old={'Dress'})
    figure = {'slots': {'L_cape_01', 'L_cape_02', 'Dress'}, 'head_slots': {'L_cape_01', 'L_cape_02'}, 'creatures': {}}
    found = {'girl': dress, 'face': box(0, 0, 40, 40), 'dress': cape | dress}
    assert set(dressing.goes_too(Rig(**named), figure, clothes, found)) == {'L_cape_01', 'L_cape_02'}


def test_what_her_hand_is_closed_round_goes_however_far_it_sticks_out():
    dress, palm, bat, finger = box(20, 140, 50, 158), box(50, 135, 70, 150), box(55, 0, 65, 147), box(52, 140, 68, 145)
    named = {'Floor': box(0, 0, 200, 160), 'Dress': dress, 'L_Hand': palm, 'bat': bat, 'L_Finger_01': finger}
    old = ['Dress', 'L_Hand', 'L_Finger_01']
    assert _taken(named, old, old, dress | palm, held=box(55, 65, 65, 147)) == {'bat'}


@pytest.mark.parametrize('colour, goes_on', ((WALL, False), (SKIN, True)), ids=['shows the room', 'shows her'])
def test_the_room_goes_on_under_a_patch_only_where_that_shows_something_else_than_lies_there(colour, goes_on):
    sky, seat, patch = box(0, 0, 200, 160), box(0, 60, 90, 100), box(90, 40, 140, 120)

    class Patched:
        everything, size, made = (0, 0, SIZE[1], SIZE[0]), SIZE, {'Patch_0'}
        drawn = stacked((0, sky, WALL, 0), (1, seat, (170, 130, 100), 0), (3, patch, colour, 0))

        def pieces(self, away, place):
            return self.drawn

    for piece, name in zip(Patched.drawn, ('sky', 'seat', 'Patch_0')):
        piece.slot = name
    moments = SimpleNamespace(as_on=lambda slot, points: np.ones((len(points), 1)))
    out = outfit.behind_her(Patched(), moments, set(), level(WALL), box(40, 10, 190, 150))
    assert bool(out) == goes_on
def _hung(**slots):
    """A rig whose slots hang each on the bone given for it, the bones by their parents."""
    bones = {'root': None, 'All': 'root', 'Hip': 'All', 'Arm_R': 'Hip', 'menu_hold': 'Hip', 'menu_list': 'menu_hold',
             'Building_01': 'All', 'bed': 'All', 'mobile': 'bed', 'BG': 'All', 'water': 'Arm_R'}
    return {'bones': [{'name': name, 'parent': parent} for name, parent in bones.items()],
            'slots': [{'name': name, 'bone': bone} for name, bone in slots.items()]}


HERS_AND_THE_ROOMS = dict(Dress='Hip', R_hand_01='Arm_R', Display_01='Building_01', Star_01='mobile', menu_01='menu_list',
                          menu_02='menu_list', Cushion_01='All', Wall='All', Cup_01='Arm_R', Card_01='Hip', Tai_01='All',
                          Sweat_01='All', Emblem='All', Drawn_shadow='BG', undershade='BG', Grass_01='BG', Grass_02='BG',
                          Bottle_01='water', Bottle_02='water', L_finger_01='water')


def test_what_hangs_where_the_room_hangs_is_the_rooms_though_it_lies_on_her():
    rig = _hung(**HERS_AND_THE_ROOMS)
    # (a bottle in her hand: what else hangs on its bone does not make it the room's)
    there = {'Wall': 0., 'menu_02': 0., 'Grass_01': 0., 'Bottle_02': 0.}
    hers = dict.fromkeys(HERS_AND_THE_ROOMS, 1.) | there
    figure = set(HERS_AND_THE_ROOMS) - set(there)
    assert dressing.of_the_room_by_bones(rig, figure, hers) == {
        'Display_01', 'Star_01', 'menu_01', 'menu_02', 'Cushion_01', 'Wall', 'Grass_01', 'Grass_02'}


def test_where_the_picture_tells_of_no_room_the_bones_give_it_nothing():
    rig = _hung(**HERS_AND_THE_ROOMS)
    assert dressing.of_the_room_by_bones(rig, set(HERS_AND_THE_ROOMS), None) == set()


def _left_to_the_room(listed=None, **given):
    named = dict(Dress='Hip', Cushion_01='All', Cushion_02='All', Wall='All')
    figure = {'slots': {'Dress', 'Cushion_01'}, 'head_slots': set()}
    parts = {name: {'slots': set(), 'held': set()} for name in ('arm_L', 'arm_R')}
    parts['trunk'] = {'slots': {'Dress', 'Cushion_01'}}
    given = {'hers': {'Dress': 1., 'Cushion_01': 1., 'Cushion_02': 1., 'Wall': 0.}, 'listed': listed, 'front': [], 'headwear': [],
             'hands': [], 'props': []} | given
    gone = dressing.leave_to_the_room(_hung(**named), figure, parts, ['Cushion_02'], given)
    return figure, parts, gone, given['listed']


def test_what_is_the_rooms_by_its_bone_leaves_her_figure_her_parts_and_what_goes_with_her_and_later_steps_are_told():
    figure, parts, gone, listed = _left_to_the_room()
    assert figure['slots'] == parts['trunk']['slots'] == {'Dress'} and gone == []
    assert listed == {'not_hers': ['Cushion_01', 'Cushion_02']}


@pytest.mark.parametrize('kept', [{'props': ['Cushion_01']}, {'listed': {'hers': ['Cushion_01']}}], ids=['held', 'by the caller'])
def test_what_the_eye_or_the_caller_says_is_hers_stays_hers_wherever_it_hangs(kept):
    figure, _, _, listed = _left_to_the_room(**kept)
    assert 'Cushion_01' in figure['slots'] and listed['not_hers'] == ['Cushion_02']


@pytest.mark.parametrize('held, carried', [(False, set()), (True, {'Card_01'})], ids=['on the table', 'in her hand'])
def test_what_goes_with_her_old_clothes_is_told_apart_from_what_she_holds(held, carried):
    dress, card = box(40, 30, 100, 130), box(70, 60, 90, 90)
    named = {'Room': box(0, 0, 200, 160), 'Dress': dress, 'Card_01': card}
    clothes = SimpleNamespace(worn=dress, old={'Dress'})
    figure = {'slots': {'Dress'}, 'head_slots': set(), 'creatures': {}}
    found = {'girl': dress, 'face': box(0, 0, 40, 40), 'held': card if held else NONE}
    assert dressing.goes_too(Rig(**named), figure, clothes, found) == ['Card_01'] and figure['carried'] == carried


def test_a_piece_on_a_bone_of_its_own_under_her_body_is_hers():
    rig = {'bones': [{'name': 'root'}, {'name': 'Body', 'parent': 'root'}, {'name': 'button', 'parent': 'Body'}],
           'slots': [{'name': 'Dress', 'bone': 'Body'}, {'name': 'button_03', 'bone': 'button'}]}
    assert dressing.of_the_room_by_bones(rig, {'Dress', 'button_03'}, {'Dress': 1., 'button_03': 0.}) == set()


@pytest.mark.parametrize('body, stays', [('Cat_Body', False), ('Mug_Body', True)], ids=['a cat on her lap', 'something else'])
def test_an_animal_on_her_lap_goes_or_stays_as_a_whole(body, stays):
    """Its head hangs outside her, on the bone of the room, and the rest of it is taken for hers by its name."""
    named = dict(Dress='Hip', Cat_Face_01='All', Wall='All') | {body: 'Hip'}
    figure = {'slots': set(named) - {'Wall'}, 'head_slots': set()}
    parts = {name: {'slots': set(), 'held': set()} for name in ('arm_L', 'arm_R')} | {'trunk': {'slots': set(figure['slots'])}}
    given = {'hers': dict.fromkeys(named, 1.) | {'Wall': 0.}, 'listed': None, 'front': [], 'headwear': [], 'hands': [], 'props': []}
    room = {'Cat_Face_01'}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dressing, 'of_the_room_by_bones', lambda *_: set(room))
        patch.setattr(dressing, '_hers_by_name', lambda slot: slot in ('Dress', body))
        dressing.leave_to_the_room(_hung(**named), figure, parts, [], given)
    assert ('Cat_Face_01' not in figure['slots']) == stays
