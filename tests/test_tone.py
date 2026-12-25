"""Her bare skin in a drawing gets the tone the rig has for hers, shade by shade, and nothing else changes."""
import numpy as np
import pytest

pytest.importorskip('cv2')
from spine_artist.repose import tone  # noqa: E402
from test_repose_rules import box  # noqa: E402

SHAPE = (300, 400)
LIT, SHADE = (242, 216, 210), (206, 170, 168)           # her own skin,
YELLOW, OLIVE = (243, 219, 190), (205, 174, 140)        # and as it was drawn
BLOND, CLOTH = (236, 214, 160), (120, 140, 190)


def _painted(*spots):
    out = np.full(SHAPE + (3,), 90, np.float32)
    for where, colour in spots:
        out[where] = colour
    return out


def _hers():
    face, lap, hair = box(40, 40, 120, 120, SHAPE), box(200, 100, 300, 200, SHAPE), box(40, 10, 120, 60, SHAPE)
    picture = _painted((face, LIT), (lap, SHADE), (hair, BLOND))
    return tone.of_hers(picture, {'face': face, 'leg': lap, 'hair': hair, 'girl': face | lap | hair})


ARM, HAND, SLEEVE = box(100, 100, 260, 150, SHAPE), box(260, 90, 330, 160, SHAPE), box(40, 100, 100, 150, SHAPE)
FOUND = {'arm': ARM, 'hand': HAND, 'sleeve': SLEEVE, 'girl': ARM | HAND | SLEEVE}


def _drawn():
    under = box(100, 125, 260, 150, SHAPE)
    return _painted((ARM, YELLOW), (HAND, YELLOW), (SLEEVE, CLOTH), (under, OLIVE)), under


def test_drawn_skin_gets_her_own_tone_in_the_light_and_in_the_shade_and_keeps_its_lightness():
    drawn, under = _drawn()
    new = tone.corrected(drawn, FOUND, np.ones(SHAPE, bool), _hers(), LIT)
    core = lambda mask: np.median(new[mask], axis=0)
    assert np.abs(core(ARM & ~under) - LIT).max() < 5 and np.abs(core(HAND) - LIT).max() < 5
    assert np.abs(core(under) - SHADE).max() < 7
    light = lambda picture: tone._lab(picture)[..., 0][ARM]
    assert np.abs(light(new) - light(drawn)).max() < 1


def test_clothes_the_room_and_what_the_rig_painted_itself_keep_their_colours():
    drawn, _ = _drawn()
    where = np.ones(SHAPE, bool)
    where[:, 290:] = False
    new = tone.corrected(drawn, FOUND, where, _hers(), LIT)
    assert (new[box(40, 104, 94, 146, SHAPE)] == CLOTH).all() and (new[200:] == 90).all()
    assert (new[:, 290:] == drawn[:, 290:]).all() and (new[120, 280] != drawn[120, 280]).any()


def test_trousers_of_nearly_the_colour_of_skin_are_none():
    drawn, _ = _drawn()
    legs, beige = box(100, 180, 330, 280, SHAPE), (222, 196, 140)
    drawn[legs] = beige
    new = tone.corrected(drawn, FOUND | {'leg': legs}, np.ones(SHAPE, bool), _hers(), LIT)
    assert np.abs(new[230, 200] - beige).max() < 3 and np.abs(np.median(new[HAND], axis=0) - LIT).max() < 5


def test_a_drawing_stays_as_it_is_when_nothing_tells_her_tone_or_shows_her_skin():
    drawn, _ = _drawn()
    everywhere = np.ones(SHAPE, bool)
    assert tone.corrected(drawn, FOUND, everywhere, [], LIT) is drawn
    assert tone.corrected(drawn, FOUND, everywhere, None, None) is drawn
    assert (tone.corrected(drawn, {'girl': SLEEVE, 'sleeve': SLEEVE}, everywhere, _hers(), LIT) == drawn).all()


def test_a_few_pixels_that_tell_another_tone_make_no_patch_in_her_shade():
    """The rim of a cuff has the lightness of a half shade: it must not turn that grey between two shades that are well known."""
    lit, shade = (tone._lab(np.float32(colour)[None, None])[0, 0] for colour in (LIT, SHADE))
    on = lambda light: shade[1:] + (light - shade[0]) / (lit[0] - shade[0]) * (lit[1:] - shade[1:])
    odd = tone.SHADES[np.abs(tone.SHADES - (lit[0] + shade[0]) / 2).argmin()]
    hers = [[float(light), *((0., 0.) if light == odd else map(float, on(light))), 200 if light == odd else 5000]
            for light in tone.SHADES if shade[0] - 3 < light < lit[0] + 3]
    falls = np.linspace(0, 1, 160)[:, None]
    drawn = _drawn()[0]
    drawn[100:150, 100:260] = np.float32(YELLOW) * (1 - falls) + np.float32(OLIVE) * falls
    new = tone._lab(tone.corrected(drawn, FOUND, np.ones(SHAPE, bool), hers, LIT))[125, 110:250]
    assert np.abs(new[:, 1:] - np.array([on(light) for light in new[:, 0]])).max() < 3
    assert np.abs(np.diff(new[:, 1:], axis=0)).max() < 1


def _lit_drawing(light: float, shade: float):
    """A figure drawn with her skin and a shirt in another light, a dark line across the arm."""
    under, line = box(100, 125, 260, 150, SHAPE), box(100, 123, 260, 125, SHAPE)
    drawn = _drawn()[0]
    for where, colour, by in ((ARM, LIT, light), (HAND, LIT, light), (SLEEVE, CLOTH, light), (under, SHADE, shade)):
        drawn[where] = np.minimum(np.float32(colour) * by, 255)
    drawn[line] = 20
    return drawn, under, line


def _dim_hers():
    face = box(40, 40, 120, 120, SHAPE)
    dim = np.float32(LIT) * .65
    return tone.of_hers(_painted((face, dim)), {'face': face, 'girl': face}), dim


def test_a_figure_drawn_brighter_than_the_scene_is_lit_as_her_face_and_its_lines_stay():
    hers, dim = _dim_hers()
    drawn, under, line = _lit_drawing(1., 1.)
    figure = ARM | HAND | SLEEVE | under
    new = tone.light(drawn, figure, FOUND, hers, dim, 30.)(drawn)
    core = lambda mask: np.median(new[mask], axis=0)
    assert np.abs(core(ARM & ~under & ~line) - dim).max() < 6 and np.abs(core(HAND) - dim).max() < 6
    assert (core(under) < core(HAND) - 8).all() and (core(SLEEVE & box(44, 104, 96, 146, SHAPE)) < np.float32(CLOTH) - 20).all()
    assert np.abs(core(line & box(110, 123, 250, 125, SHAPE)) - 20).max() < 12
    assert (new[200:] == 90).all()


def test_a_figure_drawn_in_the_light_of_the_scene_is_untouched():
    drawn, _ = _drawn()
    assert tone.light(drawn, ARM | HAND | SLEEVE, FOUND, _hers(), LIT, 30.) is None


def test_with_the_tones_of_an_older_file_that_does_not_say_how_much_of_her_has_each_she_keeps_the_light_she_was_drawn_in():
    hers, dim = _dim_hers()
    drawn, under, _ = _lit_drawing(1., 1.)
    assert tone.light(drawn, ARM | HAND | SLEEVE | under, FOUND, [row[:3] for row in hers], dim, 30.) is None


def test_the_sun_on_her_outline_stays_and_a_white_shirt_does_not():
    hers, dim = _dim_hers()
    drawn, under, _ = _lit_drawing(.9, .9)
    figure, rim = ARM | HAND | SLEEVE | under, box(100, 100, 260, 104, SHAPE)
    drawn[rim], drawn[SLEEVE] = (255, 250, 215), (250, 250, 250)
    new = tone.light(drawn, figure, FOUND, hers, dim, 30.)(drawn)
    assert np.abs(np.median(new[rim & box(110, 100, 250, 103, SHAPE)], axis=0) - (255, 250, 215)).max() < 6
    assert (np.median(new[SLEEVE & box(44, 104, 96, 146, SHAPE)], axis=0) < 215).all()


def test_the_line_of_a_collar_is_as_much_darker_than_the_shirt_in_the_light_of_the_scene_as_it_was_drawn():
    hers, dim = _dim_hers()
    drawn, under, _ = _lit_drawing(1., 1.)
    collar = box(44, 120, 96, 123, SHAPE)
    drawn[collar] = np.float32(CLOTH) * .7
    new = tone.light(drawn, ARM | HAND | SLEEVE | under, FOUND, hers, dim, 30.)(drawn)
    line, shirt = (np.median(new[where], axis=0) for where in (collar & box(50, 121, 90, 122, SHAPE), box(50, 106, 90, 114, SHAPE)))
    assert np.abs(line / shirt - .7).max() < .03


def test_her_clothes_get_as_much_darker_as_her_skin_and_keep_their_colour_where_that_is_redder_in_the_shade():
    face, yellow = box(40, 40, 120, 120, SHAPE), np.float32((240, 215, 140))
    pink = np.float32(LIT) * (.82, .66, .74)
    hers = tone.of_hers(_painted((face, pink)), {'face': face, 'girl': face})
    drawn, under, _ = _lit_drawing(1., 1.)
    drawn[SLEEVE] = yellow
    new = tone.light(drawn, ARM | HAND | SLEEVE | under, FOUND, hers, pink, 30.)(drawn)
    share = np.median(new[SLEEVE & box(44, 104, 96, 146, SHAPE)], axis=0) / yellow
    assert share.max() < .85 and np.ptp(share) < .08
    assert np.ptp(np.median(new[HAND], axis=0) / np.float32(LIT)) > .06


def test_her_wrist_that_the_mask_of_a_sleeve_runs_over_is_skin_and_gets_her_tone():
    drawn, _ = _drawn()
    wrist = box(225, 100, 260, 125, SHAPE)
    new = tone.corrected(drawn, FOUND | {'sleeve': SLEEVE | wrist}, np.ones(SHAPE, bool), _hers(), LIT)
    assert np.abs(np.median(new[wrist], axis=0) - LIT).max() < 5 and (new[box(44, 104, 94, 146, SHAPE)] == CLOTH).all()


def test_the_lit_end_of_her_collar_that_no_mask_of_her_clothes_has_is_theirs_by_its_colour_and_her_skin_beside_it_is_not():
    neck, collar, end = box(100, 100, 200, 200, SHAPE), box(200, 100, 260, 200, SHAPE), box(190, 100, 200, 140, SHAPE)
    drawn = _painted((neck, LIT), (collar, CLOTH), (end, (205, 216, 245)))
    out = tone.clothed(drawn, neck | collar, collar)
    assert out[end].all() and out[collar].all()
    assert not out[neck & ~end].any()
