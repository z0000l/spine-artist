"""Whether a drawing leads each arm into its own hand: told by the lines where two of them cross."""
import cv2
import numpy as np
import pytest

from spine_artist.repose import joins

SIZE, SKIN, INK, WALL = (300, 400), (235, 205, 190), (90, 60, 60), (200, 215, 225)
# the arm in front: shoulder, elbow, wrist; the one behind comes from under it. Their lower arms cross
FRONT, BACK = ((40, 90), (220, 220), (180, 60)), ((130, 150), (250, 170), (300, 50))
SWAPPED = (FRONT[0], (225, 215), BACK[2]), (BACK[0], (195, 190), FRONT[2])
THICK = 34


def _limb(points):
    return np.array(points, float)


def _strip(points, width):
    out = np.zeros(SIZE, np.uint8)
    cv2.polylines(out, [np.int32(points)], False, 1, width, cv2.LINE_8)
    return out > 0


def _drawing(front, back, band=()):
    """Two arms as a drawing has them, the one in front last, `band` of each with a dark line across: a cuff."""
    picture = np.full(SIZE + (3,), WALL, np.float32)
    for name, points in (('back', back), ('front', front)):
        whole = _strip(points, THICK)
        picture[whole] = SKIN
        picture[whole & ~_strip(points, THICK - 5)] = INK
        if name in band:
            x, y = np.array(points[2]) * .8 + np.array(points[1]) * .2
            cv2.circle(picture, (round(x), round(y)), THICK // 2, INK, 4)
    return picture


def _limbs():
    none = np.zeros(SIZE, bool)
    shapes = {'arm_R': _strip(FRONT, THICK), 'arm_L': _strip(BACK, THICK)}
    return {'arm_R': joins.Limb(joins.finely(_limb(FRONT)), shapes['arm_R'], 9, none),
            'arm_L': joins.Limb(joins.finely(_limb(BACK)), shapes['arm_L'], 3, none)}


@pytest.mark.parametrize('band', [(), ('front',), ('back',), ('front', 'back')])
def test_arms_that_run_into_their_own_hands_are_right_whatever_they_wear(band):
    area = _strip(FRONT, THICK) | _strip(BACK, THICK)
    assert joins.astray(_drawing(FRONT, BACK, band), _limbs(), area, THICK) == []


def test_the_arm_in_front_that_runs_into_the_others_hand_is_told():
    front, back = SWAPPED
    area = _strip(front, THICK) | _strip(back, THICK)
    assert joins.astray(_drawing(front, back), _limbs(), area, THICK) == ['arm_R']


def test_one_arm_alone_and_an_empty_mask_are_no_reason():
    limbs, area = _limbs(), _strip(FRONT, THICK)
    assert joins.astray(_drawing(FRONT, BACK), {'arm_R': limbs['arm_R']}, area, THICK) == []
    assert joins.astray(_drawing(FRONT, BACK), limbs, area & False, THICK) == []


def test_arms_that_reach_the_edge_of_the_picture_are_looked_at_as_well():
    area = _strip(FRONT, THICK) | _strip(BACK, THICK)
    rows, cols = np.nonzero(area)
    ends = np.s_[:rows.max() + 2, :cols.max() + 2]      # it ends right beside them
    limbs = {name: joins.Limb(limb.line, limb.shape[ends], limb.level, limb.hand[ends]) for name, limb in _limbs().items()}
    assert joins.astray(_drawing(FRONT, BACK)[ends], limbs, area[ends], THICK) == []
