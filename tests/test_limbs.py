"""Limbs of a new pose: which leg is laid over the other, how the drawing is taken apart where they lie on each other, and how the
sheets follow each other when she moves."""
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')
from spine_artist.repose import edge, limbs, outfit, swing  # noqa: E402
from spine_artist.repose.masks import grow  # noqa: E402
from test_repose_rules import INK, SKIN, SLEEVE, box  # noqa: E402

SHAPE = (240, 320)


def _carried() -> limbs.Carried:
    """How a sheet hangs, made without a rig: a test tells it all that it needs."""
    cloth = limbs.Carried.__new__(limbs.Carried)
    cloth.gives = True
    return cloth


def _seated(over='left'):
    """Joints of one who sits upright, seen a little from the side, with one leg laid over the other."""
    at = np.zeros((17, 2))
    at[[5, 6]] = (230, 40), (190, 40)
    at[[11, 12]] = (235, 130), (195, 125)
    high, low = ((100, 110), (60, 200)), ((108, 140), (110, 230))
    left, right = (high, low) if over == 'left' else (low, high)
    at[[13, 15]], at[[14, 16]] = left, right
    return at


@pytest.mark.parametrize('over', ['left', 'right'])
def test_the_leg_laid_over_the_other_has_the_higher_knee_and_comes_from_the_hip_further_away(over):
    at = _seated(over)
    front, back = limbs.crossed(at)
    assert front.tolist() == [[235, 130], [100, 110], [60, 200]]        # (whichever leg the pose model says the knee is of)
    assert back.tolist() == [[195, 125], [108, 140], [110, 230]]


def test_hands_on_a_leg_go_with_it_as_one_piece_and_the_arm_evenly_between():
    arm, hand = box(60, 100, 260, 130, SHAPE), box(60, 100, 90, 130, SHAPE)
    leg = box(20, 120, 100, 220, SHAPE)
    names = ['trunk', 'shin']

    def on_trunk(points):
        return np.repeat([[1., 0.]], len(points), 0)

    def on_leg(_):
        return lambda points: np.stack([1 - points[:, 0] / 100, points[:, 0] / 100], 1).clip(0, 1)

    rests = limbs.with_the_leg(on_leg, leg, hand)
    rows = rests(np.array([[60., 100.], [90., 130.]]))
    assert np.allclose(rows[0], rows[1]) and np.isclose(rows[0].sum(), 1)
    cloth = _carried()
    cloth.scene = None
    cloth.moments, cloth._field = SimpleNamespace(names=names, frames={}), None
    cloth.region, cloth.held, cloth.turning = arm, [(hand, rests), (box(240, 100, 260, 130, SHAPE), on_trunk)], ()
    along = cloth(arm)(np.array([[65., 115.], [120., 115.], [165., 115.], [210., 115.], [255., 115.]]))
    assert np.allclose(along[0], rows[0], atol=.02) and np.allclose(along[-1], [1, 0], atol=.02)
    assert (np.diff(along[:, 1]) < 0).all(), 'the further from the hand the less it goes with the leg'


def test_her_trunk_hangs_as_it_did_and_evenly_though_her_arms_hide_all_that_is_told_of_it():
    arm, hidden = box(60, 100, 260, 130, SHAPE), box(60, 150, 260, 200, SHAPE)
    cloth = _carried()
    cloth.scene, cloth.moments, cloth._field = None, SimpleNamespace(names=['chest', 'shin'], frames={}), None
    cloth.region, cloth.turning = arm, ()
    cloth.held = [(hidden, lambda points: np.repeat([[1., 0.]], len(points), 0)),
                  (hidden, lambda points: np.repeat([[0., 1.]], len(points), 0))]
    assert np.allclose(cloth(arm)(np.array([[65., 115.], [160., 115.], [255., 115.]])), [1., 0.])


def test_only_an_arm_with_its_hand_on_the_leg_goes_with_that():
    leg, on_it, at_her_chin = box(20, 120, 100, 220, SHAPE), box(60, 90, 260, 120, SHAPE), box(200, 10, 230, 80, SHAPE)
    held, hands = limbs.on_the_leg(on_it | at_her_chin, leg, box(60, 90, 90, 120, SHAPE) | box(200, 10, 230, 35, SHAPE))
    assert (held == on_it).all() and (hands == box(60, 90, 90, 120, SHAPE)).all()
    # (her forearm goes down behind the leg, and no hand is seen)
    held, hands = limbs.on_the_leg(on_it, leg, leg & False)
    assert not held.any() and not hands.any()


def test_a_leg_turns_at_its_hip_its_knee_and_its_ankle():
    leg = box(20, 100, 300, 130, SHAPE)
    cloth = _carried()
    cloth.scene = None
    cloth.moments, cloth._field = SimpleNamespace(names=['trunk', 'thigh', 'shin', 'foot'], frames={}), None
    cloth.region, cloth.held = leg, [(leg, lambda points: np.repeat([[1., 0, 0, 0]], len(points), 0))]
    cloth.turning = [(None, np.array([[290., 115], [180, 115], [60, 115], [30, 115]]), [1, 2, 3], None)]
    hip, thigh, shin, foot = cloth(leg)(np.array([[290., 115], [215, 115], [120, 115], [32, 115]]))
    assert hip[0] > .9 and thigh[1] > .9 and shin[2] > .9 and foot[3] > .5


def test_arms_come_out_of_their_sleeves_with_her_shoulders():
    arms = box(40, 60, 200, 80, SHAPE) | box(40, 140, 200, 160, SHAPE)
    lines = [np.array([[240., 70], [120, 70], [50, 70]]), np.array([[240., 150], [120, 150], [50, 150]])]
    roots = limbs.roots(arms, lines, 20)
    assert roots[70, 195] and roots[150, 195] and not roots[70, 160] and not roots[150, 60]


def test_arms_are_told_from_the_leg_they_lie_on_and_that_from_the_other_one():
    drawn = np.full(SHAPE + (3,), 250, np.float32)
    top, under, arm = box(20, 90, 260, 140, SHAPE), box(90, 130, 130, 230, SHAPE), box(100, 60, 130, 115, SHAPE)
    for spot, paint in ((under, SLEEVE), (top, SLEEVE), (arm, SKIN)):
        drawn[grow(spot, 2)], drawn[spot] = INK, paint
    hers = grow(top | under | arm, 2)
    front, back = np.array([[250., 115], [140, 115], [30, 115]]), np.array([[250., 125], [110, 135], [110, 225]])
    arms, leg = limbs.taken_apart(drawn, hers, arm, arm & False, front, back, arm & False, 20)
    assert (arms & arm).sum() > .97 * arm.sum() and not (arms & ~grow(arm, 4)).any()
    assert (leg & top & ~grow(arm, 3)).sum() > .97 * (top & ~grow(arm, 3)).sum()
    assert not (leg & under & ~grow(top, 4)).any() and not (leg & arms).any()


def test_a_leg_that_hangs_swings_from_the_knee_and_less_than_a_free_arm_does():
    moments = SimpleNamespace(names=['hip'])
    joints = np.array([[0., 0], [100, 0], [100, 100]])
    beat = np.sin(np.arange(swing.STEPS) * 2 * np.pi / swing.STEPS)
    leg = swing.limb(moments, 'leg_L', 'hip', joints, beat, 4., 0.)
    arm = swing.limb(moments, 'arm_L', 'hip', joints, beat, 4., 0.)
    assert [t.name for t in leg] == ['leg_L_new_thigh', 'leg_L_new_shin', 'leg_L_new_foot'] and leg[1].parent == leg[0].name
    thigh, shin, foot = (np.ptp(t.angles) for t in leg)
    assert thigh < foot < shin and swing.SWINGS[0] - .1 <= shin <= swing.SWINGS[1] < np.ptp(arm[1].angles) + 1
    assert all(abs(t.angles[0]) < 1e-6 for t in leg), 'the still is as drawn'


def test_an_edge_does_not_step_from_one_faint_line_to_the_next():
    drawn = np.full(SHAPE + (3,), 60, np.float32)
    rows = np.arange(SHAPE[0])[:, None] - (120 + .1 * np.arange(SHAPE[1])[None])
    drawn[np.broadcast_to(rows > 0, SHAPE)] = 64                    # a shade that goes over into the seat with no outline
    for shift, part in ((-3, slice(40, 150)), (3, slice(150, 280))):
        near = np.abs(rows - shift) < 1
        drawn[:, part][near[:, part]] = 46                         # and two faint lines, one here and one there
    within = edge.edge(np.broadcast_to(rows < 0, SHAPE), drawn).within
    ends = np.array([np.interp(0, -within[90:170, x], np.arange(90, 170)) for x in range(30, 290)])
    assert np.abs(ends[4:] - ends[:-4]).max() < 2.5, 'it goes over from the one to the other, with no step'


def test_a_strand_that_runs_on_goes_with_one_piece():
    drawn = np.full(SHAPE + (3,), 200, np.float32)
    strand = box(100, 40, 130, 200, SHAPE)
    drawn[strand] = (90, 80, 160)
    own = np.full(SHAPE, -1)
    own[box(100, 20, 130, 40, SHAPE)], own[box(100, 200, 130, 220, SHAPE)] = 2, 1
    drawn[own == 2], drawn[own == 1] = (90, 80, 160), (150, 120, 220)
    spots = {2: box(100, 40, 130, 110, SHAPE), 1: box(100, 110, 130, 200, SHAPE)}
    out = outfit.as_one(spots, drawn, own, [1, 2])
    assert (out[2] == strand).all() and not out.get(1, strand & False).any()
    drawn[110:112, 100:130] = INK           # a line between the two: another strand
    drawn[112:200, 100:130] = (150, 120, 220)
    out = outfit.as_one(spots, drawn, own, [1, 2])
    assert (out[2] == spots[2]).all() and (out[1] == spots[1]).all()


def test_a_scrap_between_two_hands_is_no_part_of_the_trousers():
    arms, leg, trunk = (np.zeros((200, 200), bool) for _ in range(3))
    arms[40:80, 20:180] = True
    arms[58:62, 90:110] = False
    leg[120:190, 20:100] = True
    trunk[120:190, 100:180] = trunk[58:62, 90:110] = True
    got = limbs.settled([arms, leg, trunk])
    assert got[0][40:80, 20:180].all() and not got[2][:100].any()
    assert (got[1] == leg).all() and got[2][120:190, 100:180].all()


def _raised(monkeypatch, thumb, shoulder=(100, 110), shirt=None, sleeve=None, bare=True):
    """What of her a raised arm takes along: she stands on the left, her hand is up beside her with the thumb towards her."""
    size = (300, 300)
    side, arm = box(20, 100, 118, 300, size), box(190, 120, 214, 270, size) | box(100, 240, 214, 270, size)
    hand = box(180, 60, 224, 125, size) | thumb
    shirt, sleeve = (thumb & False if worn is None else worn & ~(arm | hand) for worn in (shirt, sleeve))
    hers = grow(side | arm | hand | shirt | sleeve, 2)
    joints = np.zeros((17, 3))
    joints[:, 2] = 1
    joints[[5, 6, 11, 12], :2] = shoulder, (30, 110), (90, 290), (40, 290)
    joints[[7, 9], :2] = (202, 255), (202, 130)             # the raised arm
    joints[[8, 10], :2], joints[[13, 14, 15, 16], 2] = ((30, 200), (30, 290)), 0
    scene = SimpleNamespace(size=size, everything=(), pieces=lambda *_: [])
    monkeypatch.setattr(limbs, 'owners', lambda pieces: np.full(size, -1))
    monkeypatch.setattr(limbs, 'hers_at', lambda *_: 'Body')
    monkeypatch.setattr(limbs, 'turning', lambda *_: [])
    parts = {'arm_L': {'slots': ['L_Arm']}, 'arm_R': {'slots': ['R_Arm']}}
    masks = {'hand': hand, 'arm': arm & bare, 'girl': side | arm | hand | shirt | sleeve, 'shirt': shirt | sleeve,
             'sleeve': sleeve | arm & (not bare) & ~hand}
    out = limbs.resting(scene, None, {'slots': set()}, parts, set(), hers, masks, joints, 24., np.full(size + (3,), 200, np.float32))
    free, = out.free
    return hers, free[0], free


def test_a_thumb_that_ends_beside_her_goes_with_its_hand_and_its_outline_too(monkeypatch):
    thumb = box(130, 104, 184, 114, (300, 300))
    hers, whole, _ = _raised(monkeypatch, thumb)
    assert (whole & grow(thumb, 2) == grow(thumb, 2)).all()
    assert not whole[box(20, 100, 60, 290, (300, 300))].any(), 'and her side beyond the shoulder does not'


def test_her_shirt_beside_a_forearm_that_is_raised_before_her_does_not_turn_with_it(monkeypatch):
    size = (300, 300)
    _, whole, _ = _raised(monkeypatch, box(170, 104, 184, 114, size), shirt=box(20, 100, 188, 232, size))
    assert not whole[box(120, 140, 180, 220, size)].any()
    assert whole[box(192, 140, 212, 235, size)].all() and whole[box(182, 62, 222, 120, size)].all()


def test_the_short_sleeve_on_her_upper_arm_does_not_turn_with_the_bare_forearm_folded_up_before_it(monkeypatch):
    size = (300, 300)
    sleeve, beside = box(140, 128, 260, 230, size), box(218, 140, 232, 220, size)
    _, short, _ = _raised(monkeypatch, box(170, 104, 184, 114, size), shoulder=(205, 110), sleeve=sleeve)
    assert not short[beside].any() and short[box(192, 140, 212, 235, size)].all()
    _, long, _ = _raised(monkeypatch, box(170, 104, 184, 114, size), shoulder=(205, 110), sleeve=sleeve, bare=False)
    assert long[beside].all(), 'one that covers the forearm too does'


def test_a_raised_forearm_takes_its_whole_outline_along_from_beside_its_upper_arm():
    upper, fore = box(60, 60, 122, 200, SHAPE), box(122, 40, 200, 200, SHAPE)       # one sleeve beside the other: a line between them
    joints = np.array([[90., 60], [120, 190], [180, 60], [195, 20]])        # (halfway between the two lies right of that)
    drawn = np.full(SHAPE + (3,), 90, np.float32)
    drawn[upper | fore] = SLEEVE
    drawn[box(122, 40, 125, 180, SHAPE)] = INK
    arm = upper | fore
    rows, cols = np.nonzero(arm)
    at, nearer = np.stack([cols, rows], 1).astype(float), np.zeros(SHAPE, bool)
    nearer[rows, cols] = limbs.to_line(at, joints[1:]) < limbs.to_line(at, joints[:2])
    line = box(122, 60, 125, 140, SHAPE)
    assert not nearer[line].all(), 'by the joints alone some of the line would stay behind'
    found = limbs.up_to_its_line(nearer, drawn, arm, 24.)
    assert found[line].all() and not found[box(60, 60, 116, 140, SHAPE)].any()
    cloth = _carried()
    cloth.scene = None
    cloth.region, cloth.moments, cloth._field = arm, SimpleNamespace(names=['chest', 'upper', 'fore', 'hand'], frames={}), None
    cloth.held = [(box(60, 60, 122, 72, SHAPE), lambda points: np.eye(4)[np.zeros(len(points), int)])]
    cloth.turning = [(None, joints, [1, 2, 3], found)]
    rows, cols = np.nonzero(line)
    weights = cloth(arm)(np.stack([cols, rows], 1) + .5)
    assert (weights[:, 2:].sum(1) > .9).all(), 'all of the line goes with the forearm'
    assert cloth(arm)(np.array([[100., 100]]))[0, 2:].sum() < .05, 'and the upper sleeve beside it does not'
    assert cloth(arm)(np.array([[198., 60], [206, 100], [160, 34]]))[:, 2:].sum(1).min() > .99, 'nor does its other side stay behind'


def test_a_hand_moves_as_one_from_the_wrist_on_also_where_it_lies_beside_its_own_shoulder(monkeypatch):
    thumb = box(160, 104, 184, 114, (300, 300))
    hers, _, (whole, line, _, *where) = _raised(monkeypatch, thumb, shoulder=(232, 95))         # (a fist held up to the shoulder)
    cloth = _carried()
    cloth.scene = None
    cloth.region, cloth.moments, cloth._field = hers, SimpleNamespace(names=['chest', 'upper', 'fore', 'hand'], frames={}), None
    cloth.held = [(box(20, 250, 80, 300, hers.shape), lambda points: np.eye(4)[np.zeros(len(points), int)])]
    cloth.turning = [(whole, line, [1, 2, 3], *where)]
    rows, cols = np.nonzero(box(180, 60, 224, 125, hers.shape) | thumb)
    weights = cloth(hers)(np.stack([cols, rows], 1) + .5)
    assert weights[:, 3].min() > .99, 'fingers, fist and thumb go with the hand'
    assert cloth(hers)(np.array([[202., 200]]))[0, 2] > .9, 'and the forearm with its own bone'
    assert cloth(hers)(np.array([[212., 180]]))[0, 1] < .05, 'also where it lies on the line of the upper arm'


def _hand(at, fingers: int, size=(400, 600)) -> np.ndarray:
    """An open hand above a wrist: a palm with so many fingers in a fan."""
    out, (x, y) = np.zeros(size, np.uint8), at
    cv2.circle(out, (x, y - 30), 24, 1, -1)
    for n in range(fingers):
        turn = np.deg2rad(-90 + (n - (fingers - 1) / 2) * 32)
        cv2.line(out, (x, y - 30), (int(x + 66 * np.cos(turn)), int(y - 30 + 66 * np.sin(turn))), 1, 9)
    return out > 0


def _wrists(left, right, sure=(.9, .9)) -> np.ndarray:
    joints = np.zeros((17, 3))
    joints[9], joints[10] = (*left, sure[0]), (*right, sure[1])
    return joints


def test_the_fingers_at_each_wrist_are_counted():
    seen = _hand((150, 200), 5) | _hand((450, 200), 3)
    assert limbs.hands(seen, _wrists((150, 205), (450, 205)), 30.) == {'fingers': {'arm_L': 5, 'arm_R': 3}, 'odd': 0}


def test_a_finger_too_many_and_a_wrist_without_a_hand_are_odd():
    joints = _wrists((150, 205), (450, 205))
    assert limbs.hands(_hand((150, 200), 6) | _hand((450, 200), 4), joints, 30.)['odd'] == 1
    assert limbs.hands(_hand((150, 200), 5), joints, 30.) == {'fingers': {'arm_L': 5}, 'odd': 1}


def test_a_wrist_that_is_not_seen_or_beyond_the_picture_lacks_no_hand():
    seen = _hand((150, 200), 5)
    assert limbs.hands(seen, _wrists((150, 205), (450, 205), (.9, .1)), 30.)['odd'] == 0
    assert limbs.hands(seen, _wrists((150, 205), (700, 205)), 30.)['odd'] == 0


def test_two_hands_that_lie_together_are_there_and_not_counted():
    seen = _hand((150, 200), 5) | _hand((180, 210), 5)
    assert limbs.hands(seen, _wrists((150, 205), (180, 215)), 30.) == {'fingers': {'arm_L': None, 'arm_R': None}, 'odd': 0}


FAR_LEG, NEAR_LEG = box(150, 90, 215, 240, SHAPE), box(95, 90, 160, 240, SHAPE)
IN_STRIDE = {11: (165, 90), 12: (145, 90), 13: (185, 170), 14: (125, 170), 15: (205, 239), 16: (105, 239)}


def _strides(monkeypatch, turns=(0., 14.), moved=0, joints=None, unsure=()):
    """How her new legs go where the rig's own turn at their hip by so many degrees, the one behind and the one before it."""
    pieces = [SimpleNamespace(slot=slot, index=index, body=lambda leg=leg: leg)
              for slot, index, leg in (('L_Leg', 1, FAR_LEG), ('R_Leg', 5, NEAR_LEG))]
    scene = SimpleNamespace(size=SHAPE, everything=None, pieces=lambda away, place: pieces)

    def way(moments, slot, spot):
        angle, off = np.radians(turns[slot == 'R_Leg']), np.subtract(spot, (155, 90))
        return np.array([(0, 0), off @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]) - off])

    monkeypatch.setattr(limbs, '_way', way)
    at = np.full((17, 3), .9)
    for joint, place in (joints or IN_STRIDE).items():
        at[joint, :2] = np.add(place, (moved, 0))
    at[list(unsure), 2] = .1
    return limbs.steps(scene, None, {'leg_L': {'slots': {'L_Leg'}}, 'leg_R': {'slots': {'R_Leg'}}}, at, 10.)


def test_new_legs_step_where_the_rigs_own_do_each_as_the_one_in_its_place(monkeypatch):
    behind, before = _strides(monkeypatch)
    assert behind[1] == {'L_Leg'} and before[1] == {'R_Leg'}
    assert behind[0][1].tolist() == [185, 170] and before[0][1].tolist() == [125, 170]
    # (a pose model that sees her from the side takes one leg for the other)
    other = {joint + (1 if joint % 2 else -1): place for joint, place in IN_STRIDE.items()}
    behind, before = _strides(monkeypatch, joints=other)
    assert behind[1] == {'L_Leg'} and behind[0][1].tolist() == [185, 170] and before[1] == {'R_Leg'}


@pytest.mark.parametrize('told', [{'turns': (14., 14.)}, {'turns': (0., 3.)}, {'moved': 90}, {'unsure': (13,)}])
def test_new_legs_do_not_step_where_the_old_ones_stand_or_she_is_elsewhere(monkeypatch, told):
    assert _strides(monkeypatch, **told) == []


def test_legs_that_step_are_taken_apart_and_her_hem_stays_with_her_shorts():
    drawn = np.full(SHAPE + (3,), 250, np.float32)
    shorts = box(110, 20, 210, 100, SHAPE)
    behind, before = (np.zeros(SHAPE, np.uint8) for _ in range(2))
    cv2.fillPoly(behind, [np.array([(160, 90), (205, 90), (240, 239), (195, 239)])], 1)
    cv2.fillPoly(before, [np.array([(115, 90), (158, 90), (120, 239), (78, 239)])], 1)
    behind, before = behind > 0, before > 0
    for spot, paint in ((behind, SKIN), (before, SKIN), (shorts, SLEEVE)):
        drawn[grow(spot, 2)], drawn[spot] = INK, paint
    hers, legs = grow(shorts | behind | before, 2), (behind | before) & ~grow(shorts, 2)
    lines = [np.array([(182., 90), (212, 190), (240, 290)]), np.array([(136., 90), (106, 190), (76, 290)])]
    back, front = limbs.legs_apart(drawn, hers, legs, hers & False, hers & False, lines, 12.)
    low = box(0, 108, 320, 232, SHAPE)
    assert back[grow(behind, 1) & low].mean() > .97 and front[grow(before, 1) & low].mean() > .97 and not (back & front).any()
    assert not (back | front)[grow(shorts, 1)].any(), 'the line of the hem is her shorts\''


def test_legs_laid_over_each_other_end_no_further_apart_than_her_hips_are_wide():
    joints = np.zeros((17, 3))
    joints[[5, 6, 11, 12], :2] = (140, 40), (60, 40), (130, 200), (70, 200)
    joints[[15, 16], :2] = (90, 390), (120, 380)
    assert limbs.may_cross(joints, 20.)
    joints[[15, 16], :2] = (170, 390), (60, 380)        # (side by side, knees drawn up)
    assert not limbs.may_cross(joints, 20.)
    joints[[11, 12], :2] = (101, 200), (99, 200)        # from the side
    joints[[15, 16], :2] = (110, 390), (90, 380)
    assert limbs.may_cross(joints, 20.)


def _leaning(monkeypatch, moves=((0, 0), (0, 0)), hidden=False):
    """Her hand is at her face and her elbow before a thing that `moves` as far as told, against her lap; the drawing has the elbow
    on it, or behind it."""
    size, thick = (300, 300), 24.
    side, fore, upper = box(20, 100, 118, 300, size), box(120, 60, 144, 270, size), box(90, 240, 144, 270, size)
    hand, face = box(114, 40, 150, 90, size), box(30, 10, 112, 90, size)
    hers, desk = grow(side | fore | upper | hand, 1) & ~face, box(0, 250, 300, 300, size)
    joints = np.zeros((17, 3))
    joints[:, 2] = 1
    joints[[5, 6, 11, 12], :2] = (100, 110), (30, 110), (90, 290), (40, 290)
    joints[[7, 9], :2] = (132, 258), (132, 90)
    joints[[8, 10, 13, 14, 15, 16], 2] = 0
    piece = SimpleNamespace(slot='Desk', index=5, body=lambda: desk)
    scene = SimpleNamespace(size=size, everything=(), pieces=lambda *_: [piece])
    monkeypatch.setattr(limbs, 'owners', lambda pieces: np.where(desk, 0, -1))
    monkeypatch.setattr(limbs, 'hers_at', lambda *_: 'Body')
    monkeypatch.setattr(limbs, '_way', lambda moments, slot, spot: np.array([[0, 0], moves[slot == 'Body']], float))
    monkeypatch.setattr(limbs, 'flat', lambda pieces: np.full(size + (3,), 200 if hidden else 90, np.float32))
    parts, masks = {'arm_L': {'slots': ['L_Arm']}, 'arm_R': {'slots': ['R_Arm']}}, {'hand': hand, 'face': face, 'girl': hers | face}
    drawn = np.full(size + (3,), 200, np.float32)
    tell = lambda desks: limbs.resting(scene, None, {'slots': set()}, parts, set(), hers, masks, joints, thick, drawn, desks, 2.)
    return tell, hers, hand, desk


def test_new_arms_hang_on_her_trunk_and_not_on_the_old_arm_that_lay_before_it():
    def piece(slot, mask, over=None):
        return SimpleNamespace(slot=slot, alpha=mask.astype(np.float32), whole=lambda a: a, body=lambda: mask if over is None else mask & ~over)
    sleeve, chest, lock = box(100, 100, 260, 240), box(110, 90, 200, 260), box(120, 60, 190, 290)
    scene = SimpleNamespace(everything=(), pieces=lambda *_: [piece('Torso', chest, sleeve), piece('R2_sleeve', sleeve), piece('Side_hair', lock)])
    parts = {'arm_R': {'slots': ['R2_sleeve']}, 'head': {'slots': ['Side_hair']}}
    assert limbs.hers_at(scene, {'slots': {'Side_hair'}}, {'Torso', 'R2_sleeve'}, np.array([150., 170.]), parts) == 'Torso'


def _on_her_back(monkeypatch, wrist, hand):
    """What becomes of a hand of hers who lies on her back, her head to the left: her elbow lies below her."""
    size = (300, 300)
    hers, elbow = box(60, 100, 290, 200, size) | box(100, 190, 130, 280, size) | hand, (115, 270)
    joints = np.zeros((17, 3))
    joints[:, 2] = 1
    joints[[5, 6, 11, 12], :2] = (80, 190), (80, 110), (240, 190), (240, 110)
    joints[[7, 9], :2] = elbow, wrist
    joints[[8, 10, 13, 14, 15, 16], 2] = 0
    scene = SimpleNamespace(size=size, everything=(), pieces=lambda *_: [])
    monkeypatch.setattr(limbs, 'owners', lambda pieces: np.full(size, -1))
    monkeypatch.setattr(limbs, 'hers_at', lambda *_: 'Body')
    monkeypatch.setattr(limbs, 'turning', lambda *_: [])
    parts, masks = {'arm_L': {'slots': ['L_Arm']}, 'arm_R': {'slots': ['R_Arm']}}, {'hand': hand, 'girl': hers}
    return limbs.resting(scene, None, {'slots': set()}, parts, set(), hers, masks, joints, 24., np.full(size + (3,), 200, np.float32))


def test_a_hand_on_the_belly_of_one_who_lies_on_her_back_is_not_raised(monkeypatch):
    hand = box(150, 130, 200, 170, (300, 300))
    out = _on_her_back(monkeypatch, (160, 165), hand)
    (there,), none = out.hers, out.free
    assert (there & hand).sum() > .8 * hand.sum() and not none


@pytest.mark.parametrize('hand, wrist, lies', [(box(200, 75, 250, 125, (300, 300)), (205, 115), True), (box(150, 20, 200, 60, (300, 300)), (160, 60), False)])
def test_a_hand_on_the_edge_of_her_knee_lies_on_her_and_one_in_the_air_does_not(monkeypatch, hand, wrist, lies):
    out = _on_her_back(monkeypatch, wrist, hand)
    assert (len(out.hers), len(out.free)) == ((1, 0) if lies else (0, 1))


def test_a_finger_that_is_stretched_out_goes_with_its_hand_up_to_the_tip(monkeypatch):
    size = (300, 300)
    finger = box(200, 44, 290, 52, size)
    out = _on_her_back(monkeypatch, (160, 60), box(150, 30, 200, 66, size) | finger)
    (whole, *_), = out.free
    assert whole[finger].all()


def test_a_stiff_thing_goes_as_one_and_two_hands_that_touch_do_together():
    size, weigh = (100, 100), lambda points: np.stack([points[:, 0] / 100, 1 - points[:, 0] / 100], 1)
    one, other, third = box(10, 10, 30, 30, size), box(32, 10, 50, 30, size), box(70, 70, 90, 90, size)
    assert [int(place.sum()) for place in limbs.apart([one, other, third])] == [int((one | other).sum()), int(third.sum())]
    rows = limbs.as_one(weigh, one)(np.array([[0., 0.], [90., 5.]]))
    assert np.allclose(rows[0], rows[1]) and abs(rows[0, 0] - .195) < .01


def test_a_hand_at_her_face_goes_with_that_and_an_elbow_on_the_desk_stays_there(monkeypatch):
    tell, hers, hand, desk = _leaning(monkeypatch)
    out = tell({'Desk'})
    (at_her_face,), ((on, slot),) = out.face, out.on
    assert (at_her_face & hand).sum() > .8 * (hers & hand).sum() and not at_her_face[box(120, 200, 144, 270, hers.shape)].any()
    assert slot == 'Desk' and on[262, 132] and not (on & ~desk).any() and out.free == []
    # a room that has none before her
    assert tell(()).on == []


@pytest.mark.parametrize('moves, hidden, lies', [(((9, 0), (8, 1)), False, True), (((9, 0), (-3, 0)), False, False), (((0, 0), (0, 0)), True, False)],
                         ids=['a hammock that swings with her', 'a bush in the wind', 'a leaf that hides it'])
def test_she_lies_on_what_stays_or_goes_with_her_and_on_nothing_that_hides_her(monkeypatch, moves, hidden, lies):
    assert bool(_leaning(monkeypatch, moves, hidden)[0]({'Desk'}).on) == lies


def test_the_outline_of_an_arm_that_turns_before_her_goes_with_it_and_she_beside_it_less_and_less():
    trunk, arm, lap = box(20, 10, 330, 90, SHAPE), box(60, 90, 300, 120, SHAPE), box(20, 140, 330, 200, SHAPE)
    cloth = _carried()
    cloth.scene = None
    cloth.moments, cloth._field = SimpleNamespace(names=['trunk', 'upper', 'fore', 'hand'], frames={}), None
    cloth.region, cloth.held = trunk | arm | lap, [(trunk | lap, lambda points: np.repeat([[1., 0, 0, 0]], len(points), 0))]
    cloth.turning = [(arm, np.array([[290., 105], [200, 105], [100, 105], [60, 105]]), [1, 2, 3], None)]
    trunks = cloth(arm)(np.array([[130., y] for y in (105, 92, 88, 78, 68, 58, 40, 145)]))[:, 0]
    # (were it all at once at its edge, a hand that moves up before her would be pressed flat there)
    assert trunks[:3].max() < .05 and (np.diff(trunks[2:6]) > .05).all() and trunks[6] > .95
    assert trunks[7] > .95, 'beyond a gap nothing goes with it'


def test_beside_a_hand_that_swings_far_her_clothes_are_not_folded_over_each_other():
    trunk, arm, up = box(20, 10, 330, 90, SHAPE), box(60, 90, 300, 120, SHAPE), 35.
    rest, flip = [1., 0, 0, 1, 0, 0], np.array([1, -1])
    cloth = _carried()
    cloth.scene, cloth._field, cloth.region = SimpleNamespace(everything=None), None, trunk | arm
    cloth.moments = SimpleNamespace(names=['trunk', 'upper', 'fore', 'hand'], still={'bones': [rest] * 4}, scale=1.,
                                    frames={'a': {'bones': [rest, rest, rest, [1., 0, 0, 1, 0, up]]}},
                                    world=lambda points, place: points * flip, pixels=lambda points, place: points * flip)
    cloth.held = [(trunk, lambda points: np.repeat([[1., 0, 0, 0]], len(points), 0))]
    cloth.turning = [(arm, np.array([[290., 105], [200, 105], [100, 105], [60, 105]]), [1, 2, 3], None)]
    rows = np.arange(20., 90, 2)
    beside = cloth(arm)(np.stack([rows * 0 + 80, rows], 1))[:, 3]      # (above the hand, that goes up with its bone)
    assert np.diff(rows - up * beside).min() > .5
    assert cloth(arm)(np.array([[280., 50]]))[0, 0] > .95, 'and near her shoulder no more goes with the arm than before'


def test_a_frill_of_the_old_clothes_that_swings_by_itself_does_not_tear_the_new_ones_over_it():
    trunk, frill, hand = box(20, 10, 330, 200, SHAPE), box(150, 60, 200, 72, SHAPE), box(20, 180, 60, 200, SHAPE)
    rest = [1., 0, 0, 1, 0, 0]
    still = {'bones': [rest, rest, rest]}
    moments = SimpleNamespace(names=['trunk', 'frill', 'desk'], still=still, scale=1., frames={'a': {'bones': [rest, [1., 0, 0, 1, 25, 0], rest]}},
                              world=lambda points, place: points * [1, -1])
    cloth = _carried()
    cloth.scene, cloth.moments, cloth._field, cloth.region, cloth.turning = SimpleNamespace(everything=None), moments, None, trunk, ()

    def hung(points):
        over = frill[points[:, 1].astype(int), points[:, 0].astype(int)]
        return np.stack([~over, over, over & False], 1).astype(float)

    cloth.held = [(trunk & ~hand, hung), (hand, lambda points: np.repeat([[0., 0, 1]], len(points), 0))]
    weights, _, left, top = cloth._spread()
    assert not limbs.torn(cloth.scene, moments, weights, np.arange(3), np.ones(weights.shape[1:], bool), left, top).any()
    # (what holds on to something else does so as before, and the trunk away from the frill hangs as it did)
    at = cloth(trunk)(np.array([[30., 190], [320, 190], [175, 66]]))
    assert at[0, 2] > .95 and at[1, 0] > .95 and at[2, 0] > .5
