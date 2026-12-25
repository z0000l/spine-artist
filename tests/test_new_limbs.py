"""The bones of new limbs, how a drawing of them is told apart, how far a part is bent, and what a talk is played with."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip('cv2')
from spine_artist.repose import binding, check, limbs, swing  # noqa: E402
from spine_artist.repose.masks import grow  # noqa: E402
from test_repose_rules import INK, SKIN, SLEEVE, box  # noqa: E402

SHAPE = (240, 320)
BEAT = np.sin(np.arange(swing.STEPS) * 2 * np.pi / swing.STEPS)
JOINTS = np.array([[0., 0], [100, 0], [100, 100]])


def bone(x=0., y=0., degrees=0.):
    """A bone of a frame: its axes turned by `degrees`, at (x, y)."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return [c, -s, s, c, x, y]


# --- the rhythm of an added bone


def test_a_loop_loses_its_jerks_at_the_seam_as_well_and_keeps_its_mean():
    jerky = 3 + BEAT.copy()
    jerky[[0, 20]] += 2
    calmed = swing.calm(jerky)
    bend = lambda loop: np.abs(np.roll(loop, 1) - 2 * loop + np.roll(loop, -1)).max()
    assert bend(calmed) < .5 * bend(jerky) and np.isclose(calmed.mean(), jerky.mean())
    assert np.allclose(np.roll(swing.calm(np.roll(jerky, 7)), -7), calmed), 'its end runs on into its beginning'


@pytest.mark.parametrize('name, ends', [('arm_L', (swing.LEAST, swing.MOST)), ('leg_L', swing.SWINGS)])
def test_a_new_limb_turns_no_less_and_no_more_than_it_may(name, ends):
    moments = SimpleNamespace(names=['hip'])
    spans = [np.ptp(swing.limb(moments, name, 'hip', JOINTS, wide * BEAT, 4., 0.)[1].angles) for wide in (.5, 20.)]
    assert np.allclose(spans, ends, atol=.05)


def test_each_bone_of_a_new_limb_comes_a_little_after_the_one_it_hangs_on_and_none_is_turned_at_the_still():
    moments, at_still = SimpleNamespace(names=['hip']), .25
    turns = swing.limb(moments, 'arm_L', 'hip', JOINTS, 3 * BEAT, 4., at_still)
    upper, fore, hand = (t.angles for t in turns)
    step_of = int(at_still * swing.STEPS)
    assert all(abs(t.angles[step_of]) < 1e-9 for t in turns), 'the still is as drawn'
    for later, share, angles in ((0, swing.UPPER, upper), (2 * swing.LATE, swing.HAND, hand)):
        apart = np.roll(fore, later - swing.LATE) * share - angles
        assert np.ptp(apart) < 1e-9


def test_a_limb_that_is_moved_a_second_time_gets_names_of_its_own():
    assert swing._free('arm_new_upper', ['root']) == 'arm_new_upper'
    assert swing._free('arm_new_upper', ['arm_new_upper', 'arm_new_upper_2']) == 'arm_new_upper_3'


def test_an_added_bone_is_written_in_its_parents_axes_and_ends_the_idle_as_it_began():
    moments = SimpleNamespace(names=['hip'], still={'bones': [bone(10, 20, 90)]})
    angles = np.linspace(1, 2, swing.STEPS)
    out, = swing.added(moments, [swing.Turn('new', 'hip', (10., 30.), angles, 4.)])
    assert (out['name'], out['parent'], out['x'], out['y']) == ('new', 'hip', 10., 0.)
    assert out['turns'][0] == [0., 1.] and out['turns'][-1] == [4., 1.] and len(out['turns']) == swing.STEPS + 1


def test_how_far_the_idle_is_at_a_moment_is_told_by_its_name():
    moments = SimpleNamespace(idle='Idle_01')
    assert swing.when(moments, 'still') is None
    assert swing.when(moments, 'Idle_01 3/12') == .25
    assert swing.when(moments, 'Talk_01_M 3/8') == 0.


def _with_a_bone():
    still = {'bones': [bone()]}
    moments = SimpleNamespace(idle='Idle_01', names=['hip'], still=still, rig={'bones': [{'name': 'hip'}]},
                              frames={'still': still, 'Idle_01 1/4': {'bones': [bone(5, 0, 90)]}})
    angles = np.zeros(swing.STEPS)
    angles[swing.STEPS // 4] = 30
    return moments, [swing.Turn('new', 'hip', (10., 0.), angles, 4.)]


def test_an_added_bone_goes_with_its_parent_and_turns_on_it_and_is_added_but_once():
    moments, turns = _with_a_bone()
    swing.add(moments, turns)
    assert np.allclose(moments.frames['still']['bones'][1], bone(10, 0))
    assert np.allclose(moments.frames['Idle_01 1/4']['bones'][1], bone(5, 10, 120))
    assert moments.names == ['hip', 'new'] and moments.rig['bones'][1] == {'name': 'new', 'parent': 'hip'}
    swing.add(moments, turns)
    assert moments.names == ['hip', 'new'] and len(moments.frames['still']['bones']) == 2 and len(moments.rig['bones']) == 2


# --- what is her shirt


def _lap(rest, thick=30):
    """An arm on the leg in front, which lies over the other one; `rest` is what no word names."""
    drawn = np.full(SHAPE + (3,), 250, np.float32)
    top, under, arm = box(20, 90, 260, 140, SHAPE), box(90, 130, 130, 230, SHAPE), box(100, 60, 130, 115, SHAPE)
    for spot, paint in ((under, SLEEVE), (top, SLEEVE), (arm, SKIN)):
        drawn[grow(spot, 2)], drawn[spot] = INK, paint
    drawn[grow(rest, 2) & ~rest] = INK
    front, back = np.array([[250., 115], [140, 115], [30, 115]]), np.array([[250., 125], [110, 135], [110, 225]])
    return limbs.taken_apart(drawn, grow(top | under | arm, 2), arm, arm & False, front, back, rest, thick)


def test_a_bit_of_her_trousers_that_no_word_names_is_not_taken_for_her_shirt():
    bit, shirt = box(170, 103, 194, 127, SHAPE), box(200, 92, 256, 138, SHAPE)
    assert _lap(bit)[1][bit].all()
    assert not _lap(shirt)[1][box(212, 100, 244, 130, SHAPE)].any(), 'as large a place as her shirt is'


# --- how far a part is bent


def _bent(moved, turned=None):
    """One triangle of paint, the third corner of which hangs on a second bone that goes to `moved` (or all of it on `turned`)."""
    points = np.array([[0., 0], [40, 0], [0, 40]])
    weights = np.array([[1., 0], [1, 0], [0, 1]])
    part = SimpleNamespace(points=points, triangles=np.array([[0, 1, 2]]), uvs=points / 40, weights=weights,
                           picture=Image.new('RGBA', (40, 40), (0, 0, 0, 255)))
    still = {'bones': [bone(), bone()]}
    second = turned or bone(*moved)
    frame = {'bones': [turned or bone(), second]}
    moments = SimpleNamespace(frames={'still': still, 'later': frame}, still=still,
                              world=lambda p, place: p, pixels=lambda p, place: p)
    return check.bent(SimpleNamespace(everything=None), moments, SimpleNamespace(parts=[part]))


@pytest.mark.parametrize('moved, counts', [((0, 8), False), ((0, 24), True), ((0, -24), True)],
                         ids=['a little', 'pulled long', 'pressed flat'])
def test_paint_counts_as_bent_when_it_is_pulled_or_pressed_beyond_the_limit(moved, counts):
    got = _bent(moved)
    assert (got['pixels'] > 700 and got['at'] == 'later') if counts else got['pixels'] == 0


def test_paint_that_is_turned_over_is_bent_though_it_keeps_its_size():
    assert _bent((0, 0), turned=[-1., 0, 0, 1, 0, 0])['pixels'] == 800


# --- what a talk is played with


def _played(monkeypatch, animations):
    """The tracks of every moment asked of a rig with these animations, by the moment's name."""
    asked = {}

    def frames(skel, atlas, spec, weights=None, looks=False):
        if not looks:
            return {'animations': dict.fromkeys(animations, 2.)}
        asked.update({moment['name']: [(t['track'], t['animation'], t['time']) for t in moment['tracks']] for moment in spec})
        return {'frames': {'still': {'bones': []}}, 'bones': []}

    monkeypatch.setattr(binding.pose, 'frames', frames)
    composite = SimpleNamespace(frame=(0, 0, 1, 1), density=1, geometry={'textureDensity': 1})
    scene = SimpleNamespace(skel=None, atlas=None, info={'animation': None, 'time': 0}, composite=composite, box=(0, 0, 1, 1))
    binding.Moments(scene, idle_steps=1, over_steps=2)
    return asked


@pytest.mark.parametrize('partner', [True, False], ids=['with a partner', 'without one'])
def test_a_talk_is_played_over_the_idle_together_with_its_partner(monkeypatch, partner):
    asked = _played(monkeypatch, ['Idle_01', 'Talk_01_M'] + (['Talk_01_A'] if partner else []))
    assert asked['Talk_01_M 1/2'] == [(0, 'Idle_01', 0), (1, 'Talk_01_M', 1.)] + ([(2, 'Talk_01_A', 1.)] if partner else [])
    assert not any(name.startswith('Talk_01_A') for name in asked), 'the partner is not played by itself'
