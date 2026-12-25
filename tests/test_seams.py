"""Where a drawing meets the rig's own paint, a line that both have is there once."""

import numpy as np
import pytest

pytest.importorskip('cv2')

from spine_artist.repose import seams  # noqa: E402
from spine_artist.repose.masks import ink  # noqa: E402

SIZE = (200, 300)
SKIN, NECK_SKIN, CLOTH, LINE = (240, 215, 205), (220, 180, 170), (90, 110, 170), (60, 40, 50)
CHIN = 100      # the lowest row of her head


def box(left, top, right, bottom):
    out = np.zeros(SIZE, bool)
    out[top:bottom, left:right] = True
    return out


HEAD = box(60, 20, 240, CHIN)


def picture(*lines, below=NECK_SKIN):
    """Her head with its outline over what is below it, and more lines on that: each a box."""
    out = np.ones(SIZE + (3,), np.float32) * np.float32(below)
    out[HEAD] = SKIN
    for line in lines:
        out[line] = LINE
    return out


RIG = picture(box(60, CHIN - 2, 240, CHIN))


def chin(aside, left=60, right=240):
    return box(left, CHIN - 2 + aside, right, CHIN + aside)


def drawing(*lines, aside=4, below=NECK_SKIN):
    """The same with her chin that much lower."""
    out = picture(*lines, below=below)
    out[box(60, CHIN, 240, CHIN - 2 + aside) & ~np.any([*lines, HEAD & False], axis=0)] = SKIN
    return out


@pytest.mark.parametrize('aside', [2, 4, 7])
def test_the_line_of_her_chin_that_is_drawn_a_little_lower_goes_whole(aside):
    drawn = drawing(chin(aside), aside=aside)
    out = seams.doubled(drawn, HEAD, RIG)
    assert out[box(66, CHIN, 234, CHIN + aside)].all()
    # nothing of it is left to be seen, and nothing is taken of what lies farther down
    assert not (ink(drawn) & ~out & ~HEAD)[:, 66:234].any() and not out[CHIN + aside + 4:].any() and not (out & HEAD).any()


def test_a_line_that_comes_in_dashes_goes_with_its_gaps():
    dashes = np.any([chin(4, left, left + 14) for left in range(60, 230, 20)], axis=0)
    out = seams.doubled(drawing(dashes), HEAD, RIG)
    assert out[box(66, CHIN, 224, CHIN + 4)].all()


def test_the_line_of_her_neck_that_ends_at_her_chin_stays_below_it():
    neck = box(110, CHIN, 113, 180)
    out = seams.doubled(drawing(chin(4), neck), HEAD, RIG)
    assert not (out & box(108, CHIN + 8, 116, 180)).any()
    # and right up to it when that is where the rig has it
    assert not seams.doubled(drawing(chin(0), neck, aside=0), HEAD, RIG)[CHIN + 4:, 100:125].any()


def test_a_collar_close_under_her_chin_is_no_chin():
    collar = box(60, CHIN + 6, 240, CHIN + 8)
    # her chin is where the rig has it: the next line is another one, though only skin lies between the two
    assert not seams.doubled(drawing(chin(0), collar, aside=0, below=SKIN), HEAD, RIG)[CHIN + 4:].any()
    # and it is when only that of the collar is there, with cloth above it
    assert not seams.doubled(drawing(collar, aside=0, below=CLOTH), HEAD, RIG)[CHIN + 4:].any()


def test_where_the_rig_lays_nothing_over_the_drawing_nothing_is_there_twice():
    assert not seams.doubled(drawing(chin(4)), HEAD & False, RIG).any()


def test_the_outline_of_a_finger_over_her_chin_is_not_her_chin_drawn_twice():
    finger = box(130, 60, 160, 130)
    sides = box(133, 70, 136, 130) | box(155, 70, 158, 130)
    drawn = drawing(chin(0), sides, aside=0)
    out = seams.doubled(drawn, HEAD & ~finger, RIG, HEAD)
    assert not (out & sides & box(0, 0, 300, 90)).any()


@pytest.mark.parametrize('another', [True, False], ids=['the outline of her finger', 'the lock drawn wider'])
def test_a_line_beside_a_thin_lock_is_its_own_only_with_its_paint_up_to_that(another):
    lock, light, dark = box(100, 20, 106, 180), (190, 212, 178), (150, 177, 163)
    rig = np.ones(SIZE + (3,), np.float32) * np.float32(dark)
    rig[lock] = light
    drawn = rig.copy()
    drawn[box(106, 20, 114, 180)], drawn[box(114, 20, 116, 180)] = dark if another else light, LINE
    assert seams.doubled(drawn, lock, rig)[box(106, 40, 116, 160)].any() != another
