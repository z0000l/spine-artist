"""Her outline under what hangs before her."""

import numpy as np

from spine_artist.repose import under, whole
from spine_artist.repose.masks import far, grow, ink, soft

SIZE = 160, 200
ROWS, COLS = np.mgrid[:SIZE[0], :SIZE[1]]
ROOM, SKIN, LINE, HAIR = (150, 215, 240), (245, 214, 210), (90, 60, 70), (190, 130, 150)


def painted(girl, room=ROOM):
    out = np.full((*SIZE, 3), room, np.float32)
    out[girl] = SKIN
    out[girl & (far(~girl) <= 3)] = LINE
    return soft(out, .6)


def under_a(lock, girl, mixed=4):
    """What comes of her where the drawing has the lock's own line and paint beside it, and nothing of hers under it."""
    drawn, room = painted(girl), np.full((*SIZE, 3), ROOM, np.float32)
    strip = grow(lock, mixed) & ~lock
    drawn[strip & girl] = SKIN
    drawn[lock] = HAIR
    speck = strip & ~girl & (ROWS % 9 < 3)
    hers = girl & ~lock | speck
    drawn[speck] = LINE
    hers &= ~under.scraps(hers, strip, ~lock)
    hers |= whole._under_strands(hers, lock, lock & False)
    return under.whole(drawn, hers, lock, strip, lock & False, room, ~hers & ~lock & ~strip, 120)


def lined(drawn, girl, where):
    """The share of her outline there that has its line."""
    rim = girl & grow(~girl, 1) & where
    return (grow(ink(drawn, 40), 1) & rim).sum() / rim.sum()


def test_the_tip_of_a_lock_that_touched_her_hand_leaves_its_outline_whole():
    girl, tip = COLS < 90 + (ROWS - 80) * .3, (np.abs(ROWS - 80) < (COLS - 88) * .35)
    drawn, hers = under_a(tip, girl)
    assert (hers ^ girl).sum() < .02 * girl.sum() and not (hers & ~grow(girl, 2)).any()
    assert lined(drawn, girl, np.abs(ROWS - 80) < 60) > .95


def test_an_arm_goes_on_under_a_lock_with_both_its_outlines():
    arm, lock = np.abs(ROWS - 70 - COLS * .1) < 22, np.abs(COLS - 100) < 25
    drawn, hers = under_a(lock, arm)
    assert (hers ^ arm).sum() < .03 * arm.sum()
    assert lined(drawn, arm, (COLS > 20) & (COLS < 180)) > .95
    assert np.abs(drawn[80, 100] - SKIN).max() < 12


def test_a_shoulder_goes_round_under_a_lock():
    shoulder, lock = np.hypot(ROWS - 130, COLS - 90) < 80, np.abs(COLS - 120) < 18
    drawn, hers = under_a(lock, shoulder)
    assert (hers ^ shoulder).sum() < .02 * shoulder.sum() and lined(drawn, shoulder, grow(lock, 10) & (ROWS < 110)) > .9


def test_an_outline_beside_what_nobody_can_see_goes_straight_on_up_to_it():
    neck, head = np.abs(COLS - 100) < 30, ROWS < 60
    drawn, room = painted(neck), np.full((*SIZE, 3), ROOM, np.float32)
    strip = grow(head, 5) & ~head
    drawn[strip] = SKIN
    hers = neck & ~head
    drawn, out = under.whole(drawn, hers, head & False, strip, head, room, ~neck & ~head & ~strip, 120)
    assert (out ^ hers).sum() < 12 and not (out & head).any()
    assert lined(drawn, neck, ~grow(head, 1) & (ROWS < 100)) > .95


def test_where_she_is_on_all_sides_of_a_lock_nothing_is_changed():
    lock = np.hypot(ROWS - 80, COLS - 100) < 20
    girl = np.ones(SIZE, bool)
    drawn = painted(girl)
    out, hers = under.whole(np.where(lock[..., None], HAIR, drawn), girl, lock, grow(lock, 4) & ~lock, lock & False, drawn, lock & False, 120)
    assert hers.all() and np.abs(out - drawn).max() < 1


def test_her_outline_that_runs_on_along_a_lock_goes_on_over_a_few_px_that_the_lock_misses():
    girl, lock = COLS < 90, (COLS >= 90) & (COLS < 110) & (ROWS > 30) & (np.abs(ROWS - 72) > 1)
    ended = under.ended(painted(girl), girl, ~girl, lock)
    assert ended[40:150, 89].all()


def told_under(lock, strip, hers, sure):
    return under.whole(painted(COLS < 90), hers, lock, strip, lock & False, painted(COLS < 0), sure, 120)[1]


def test_all_of_a_lock_that_her_outline_goes_under_is_told_also_far_from_that_outline():
    girl, lock = COLS < 90, np.abs(ROWS - 80) < 10
    strip = grow(lock, 4) & ~lock
    hers = told_under(lock, strip, girl & ~lock, ~girl & ~lock & ~strip)
    assert hers[lock & (COLS < 85)].all() and not hers[lock & (COLS > 95)].any()


def test_what_lies_far_from_where_her_outline_goes_in_does_not_decide_what_is_hers_there():
    girl, lock = COLS < 90, (np.abs(ROWS - 80) < 20) & (np.abs(COLS - 90) < 20)
    # (a comb of thin strips that runs from the lock far into her hand)
    strip = (COLS >= 110) & (np.abs(ROWS - 80) < 19) & ((ROWS % 4 == 0) | (COLS < 113))
    hand = (np.abs(ROWS - 80) < 20) & (COLS >= 113)
    hers = told_under(lock, strip, girl & ~lock | hand & ~strip, ~girl & ~lock & ~strip & ~grow(hand, 3))
    assert not hers[lock & (COLS > 95)].any()


def test_a_dash_that_is_left_of_the_outline_of_her_head_does_not_stay_on_her_neck():
    neck, head = np.abs(COLS - 100) < 30, ROWS < 60
    drawn, room = painted(neck), np.full((*SIZE, 3), ROOM, np.float32)
    strip = grow(head, 1) & ~head
    dash, fold = (np.abs(ROWS - 62) < 1) & (np.abs(COLS - 90) < 8), (np.abs(COLS - 115) < 1) & (ROWS > 60) & (ROWS < 100)
    drawn[dash | fold] = LINE
    out, _ = under.whole(drawn, neck & ~head, head & False, strip, head, room, ~neck & ~head & ~strip, 120)
    assert np.abs(out[dash] - SKIN).max() < 12
    assert np.abs(out[75:95, 115] - LINE).max() < 1        # (a fold of hers goes further, and stays)


def test_a_lone_way_that_comes_out_of_a_lock_into_the_middle_of_her_cuts_no_hole_there():
    # (her outline turns away under the lock: above it she is wider, up to her chin, and the room is beyond the lock)
    head, lock = ROWS < 40, (np.abs(COLS - 100 - (80 - ROWS) * .5) < 9) & (ROWS >= 40)
    girl = (COLS < 100) | (ROWS < 80) & (COLS < 100 + (80 - ROWS) * .5)
    drawn, strip = painted(girl), grow(lock | head, 8) & ~lock & ~head
    drawn[lock] = HAIR
    hers = girl & ~lock & ~head
    hers |= whole._under_strands(hers, lock, head)
    _, out = under.whole(drawn, hers, lock, strip, head, painted(girl & False), ~girl & ~lock & ~strip & ~head, 120)
    assert out[girl & ~lock & ~head].all()
