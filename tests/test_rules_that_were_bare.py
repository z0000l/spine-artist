"""The rig's hair against a lock that is drawn past it, what the new sheets are told of her clothes, the lit edge of her, and how far
a piece of the room slides under her."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('cv2')
from spine_artist.repose import body, outfit, seams, whole  # noqa: E402
from test_body import CLOTH as SHIRT_DARK, NONE, level  # noqa: E402
from test_body import SKIN as BODY_SKIN, box as small_box  # noqa: E402
from test_ground import SIZE, box, scene  # noqa: E402
from test_new_limbs import bone  # noqa: E402
from test_whole import ALL, CLOTH, HAIR, SKIN, WALL  # noqa: E402

EDGE = (90, 60, 50)
ROWS = slice(60, 260)       # (clear of the two ends of the lock)


def _a_lock_past_the_rigs_hair(past, line):
    """The rig's hair from column 100 on, with a line of its own of 2 px there or none; the drawing has it anew, a shade darker and
    without that line, from `past` px farther out. What `_in_her_hair` makes of that."""
    back = box(100, 40, 200, 280)
    at = scene(('wall', ALL, WALL), ('Hair_back', back, HAIR), *([('Hair_edge', box(100, 40, 102, 280), EDGE)] if line else []))
    drawn, neck, there = at.picture(), box(200, 40, 240, 280), box(100 - past, 40, 100, 280)
    drawn[back | there], drawn[neck] = np.array(HAIR) * .95, SKIN
    clothes = SimpleNamespace(old=set(), bare=at.picture(), worn=ALL)
    her = SimpleNamespace(clothes=clothes, scene=at, ahead=ALL & False, mends=(), thick=40.)
    return whole._in_her_hair(her, {'slots': ['Hair_back', 'Hair_edge']}, neck, {'hair': back | there}, drawn)[0][ROWS]


@pytest.mark.parametrize('past, goes_on', [(seams.ASTRAY, False), (seams.ASTRAY + 4, True)],
                         ids=['no farther than a line may be astray', 'farther out than that'])
def test_the_rigs_hair_that_ends_with_a_line_goes_on_only_for_a_lock_that_is_drawn_farther_out_than_a_line_may_be_astray(past, goes_on):
    out = _a_lock_past_the_rigs_hair(past, line=True)
    if goes_on:     # (from the drawing's end of the lock into the rig's own hair, with nothing between)
        assert np.abs(out[:, 100 - past + 1:110] - np.array(HAIR)).max() < 20
    else:
        assert np.abs(out[:, 100:102] - np.array(EDGE)).max() < 1, 'its own line stays'
        assert np.abs(out[:, 100 - past:100] - np.array(WALL)).max() < 2, 'and the room beside it'


def test_the_rigs_hair_that_ends_with_no_line_of_its_own_goes_on_for_a_lock_that_is_drawn_a_little_past_it():
    out = _a_lock_past_the_rigs_hair(6, line=False)
    assert np.abs(out[:, 95:110] - np.array(HAIR)).max() < 20


def test_the_new_sheets_are_told_of_her_clothes_as_they_go_on_past_the_edge_of_their_mask(monkeypatch):
    """The steps that read the drawing and lay it in the rig are left out."""
    none, seen = ALL & False, []
    neck, shirt, end = box(150, 60, 250, 140), box(100, 140, 300, 280), box(150, 133, 250, 140)    # (the lit end of her collar)
    at = scene(('wall', ALL, WALL))
    drawn = at.picture()
    drawn[neck], drawn[shirt], drawn[end] = SKIN, CLOTH, (100, 90, 150)
    clothes = SimpleNamespace(old=set(), worn=none, bare=at.picture(), stays=none, groups={'trunk': []}, wrists=none)
    bare = SimpleNamespace(clothes=clothes, scene=at, room=at.picture(), ahead=none, trunk=none, ends=None, mends=(), unmended=None,
                           below=[], over=[], left=none, level=1, thick=40., hung=None)
    her = SimpleNamespace(hers=neck | shirt, before=none, not_hers=none, limb=none)
    stubs = {'_read': lambda *a: (her, none), '_as_in_the_rig': lambda *a: none, '_afloat': lambda *a: set(),
             '_over_her': lambda *a: set(), '_finished_hair': lambda *a: (none, none), '_before_her_hair': lambda *a: none,
             '_without_strands': lambda drawn, hers, *a: (drawn, hers), '_hung': lambda *a: ([], [], None),
             '_tailed': lambda *a: None, '_mended': lambda *a: []}
    for name, stub in stubs.items():
        monkeypatch.setattr(whole, name, stub)
    monkeypatch.setattr(whole.placing, 'over', lambda drawing, *a: drawing)
    monkeypatch.setattr(whole.dressing, 'in_her_tone', lambda drawn, *a: drawn)
    monkeypatch.setattr(whole.shades, 'cast', lambda *a: (np.zeros(SIZE, np.float32), np.zeros(3, np.float32)))

    def dress(*a):      # (the last that it is handed is the `Freer`)
        seen.append(a[-1])
        return SimpleNamespace(notes={}, hidden=[], parts=[])
    monkeypatch.setattr(whole.outfit, 'dress', dress)
    whole.planned(at, None, {'slots': []}, {}, bare, drawn, None, None, {'shirt': shirt}, {'posed': None, 'crossed': None})
    cloth = seen[0].cloth
    assert cloth is not None and cloth[end].all(), 'what is of their paint beside them is clothes'
    assert np.array_equal(cloth, shirt | end), 'and her skin is not'


@pytest.mark.parametrize('wide, hers', [(7, True), (14, False)], ids=['a lit line', 'twice as wide'])
def test_the_rest_of_a_narrow_strip_of_light_along_her_edge_is_hers_and_that_of_one_twice_as_wide_is_not(wide, hers):
    room = level((16, 14, 20))      # (as dark as the line round her)
    drawn, clothes = room.copy(), small_box(40, 10, 86, 120)
    drawn[clothes], drawn[small_box(86, 10, 86 + wide, 120)] = SHIRT_DARK, (215, 215, 235)
    mask = clothes | small_box(86, 10, 86 + wide, 80)       # (her mask has the strip at her shoulder and ends inside it below)
    out = body.found(drawn, {'girl': mask, 'shirt': mask}, SimpleNamespace(bare=room, skin=BODY_SKIN), NONE, small_box(50, 30, 70, 90))
    rest = out.hers[small_box(86, 90, 86 + wide, 116)]
    assert rest.mean() > .9 if hers else not rest.any(), f'{rest.mean():.2f} of it is hers'


@pytest.mark.parametrize('piece, her, slides', [(0, 0, False), (100, 100, False), (100, 0, True)],
                         ids=['both stand still', 'it moves with her', 'it moves away from under her'])
def test_a_piece_of_the_room_slides_under_her_only_when_it_moves_against_her(piece, her, slides):
    still, later = {'bones': [bone(), bone()]}, {'bones': [bone(piece, 0), bone(her, 0)]}
    moments = SimpleNamespace(frames={'still': still, 'Idle_01 1/2': later}, still=still, world=lambda p, at: p, pixels=lambda p, at: p,
                              vertices=lambda frame, slot: np.zeros((3, 2)), as_on=lambda slot, p: np.tile([1., 0], (len(p), 1)))
    far = outfit._slides(moments, 'wall', lambda p: np.tile([0., 1], (len(p), 1)), box(100, 100, 200, 200))
    # (it is told only up to `SLIDES_OUT`, from which on she casts no shadow there)
    assert far == outfit.SLIDES_OUT if slides else far < outfit.SLIDES_OUT, f'told to slide {far} px'
