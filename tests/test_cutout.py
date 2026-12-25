import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from spine_artist import cutout, edit

H, W = 120, 160


def _base():
    """An official portrait: a body, and a prop beside it that the edit leaves alone."""
    base = np.zeros((H, W, 4), np.float32)
    base[20:110, 30:70] = (200, 170, 150, 255)    # the body
    base[30:100, 120:140] = (40, 40, 50, 255)     # the prop
    return base


def test_dust_is_a_detached_piece_lighter_than_a_few_px():
    alpha = np.zeros((40, 60), np.float32)
    alpha[5:30, 5:20] = 1                                      # the figure
    alpha[10, 30], alpha[11, 30] = 1, 0.6                      # a speck beside it
    alpha[20, 28:40] = 1                                       # a dash of 12 px
    alpha[34, 30:50:2] = 0.9                                   # a dotted line: one piece, 9 px in all
    alpha[2, 50] = 0.05                                        # nothing that shows
    dust = cutout.dust(alpha)
    assert dust[10, 30] and dust[11, 30]
    assert not dust[20, 30] and not dust[34, 30] and not dust[10, 10] and not dust[2, 50]


KEY = (0, 177, 64)


def _on_key(base, key=KEY):
    """The official picture laid on the key, as the still the edit is made on."""
    return edit._flat(base, key)


def _old_cloak():
    """An official portrait with a cloak beside the body, opaque: the edit takes it off."""
    base = _base()
    base[30:100, 85:112] = (90, 60, 120, 255)
    return base


def test_the_key_is_a_colour_the_official_picture_shows_none_of():
    base = _base()
    assert cutout.key_colour(base) == KEY
    base[20:110, 30:70, :3] = (60, 170, 90)                    # a green body
    key = cutout.key_colour(base)
    assert key != KEY and key in cutout.KEYS
    assert (cutout.excess(base[20:110, 30:70, :3], cutout.key_sides(key)) <= cutout.KEY_SHOWN).all()


def test_a_grey_is_no_key_and_the_keyer_takes_none():
    assert cutout.key_sides((128, 128, 128)) is None and cutout.key_sides((125, 128, 131)) is None
    assert all(cutout.key_sides(key) is not None for key in cutout.KEYS)
    base = _base()
    with pytest.raises(ValueError, match='no key colour'):
        cutout.cut_out(base, edit._flat(base), (128, 128, 128))


def test_an_unchanged_picture_on_the_key_keeps_the_official_alpha_and_colour():
    base = _base()
    out = cutout.cut_out(base, _on_key(base), KEY)
    assert (out[..., 3] == base[..., 3]).all() and (out[..., :3] == base[..., :3]).all()


def test_on_the_key_the_ground_is_transparent_and_greys_of_the_figure_opaque_wherever_the_cloak_was():
    base = _old_cloak()
    picture = _on_key(base)
    picture[30:100, 85:112] = KEY                              # the edit took the cloak off...
    picture[20:110, 25:80] = (240, 240, 240)                   # ...and drew the body wider and white,
    picture[40:100, 88:92] = (128, 128, 128)                   # a lock of hair of the old grey's very colour,
    picture[40:100, 96:100] = (112, 108, 116)                  # a lock shaded darker
    picture[40:100, 104:108] = (128, 128, 128)                 # and a third, the key between them
    out = cutout.cut_out(base, picture, KEY)
    alpha = out[..., 3] / 255
    assert (alpha[40:100, 88:92] == 1).all() and (alpha[40:100, 96:100] == 1).all()
    assert (alpha[40:100, 25:80] == 1).all()
    assert alpha[40:100, 93:95].max() == 0 and alpha[40:100, 101:103].max() == 0   # the key between the locks
    assert alpha[2:15, 2:15].max() == 0 and alpha[105:118, 85:118].max() == 0
    assert (out[30:100, 120:140, :3] == base[30:100, 120:140, :3]).all()            # the prop the edit kept


def test_skin_drawn_anew_in_nearly_the_old_colour_shows_no_patches_of_the_official():
    base = _base()
    picture = _on_key(base)
    picture[20:110, 30:70] += np.linspace(2.5, 12, 40)[None, :, None]   # a new shading, near the old one on the left
    out = cutout.cut_out(base, picture, KEY)
    assert (out[25:105, 35:65, 3] == 255).all()
    assert np.abs(out[25:105, 35:65, :3] - picture[25:105, 35:65]).max() < 0.5


def test_the_noise_of_a_picture_saved_again_leaves_the_official_pixels():
    base = _base()
    picture = _on_key(base) + np.random.default_rng(1).integers(-5, 6, (H, W, 3))
    picture[20:110, 30:70] = (120, 200, 230)                   # and the edit drew the body anew
    out = cutout.cut_out(base, picture, KEY)
    assert (out[30:100, 120:140] == base[30:100, 120:140]).all()


def test_a_soft_edge_on_the_key_is_the_share_of_the_ground_in_it_and_its_colour_the_figures():
    base = _base()
    picture = _on_key(base)
    picture[40:42, 80:118] = (50, 50, 50)                      # a strand of hair...
    picture[39, 80:118] = (np.asarray((50, 50, 50)) + KEY) / 2   # ...and its soft edge: half strand, half key
    out = cutout.cut_out(base, picture, KEY)
    assert (out[40:42, 82:116, 3] == 255).all()
    assert np.abs(out[39, 82:116, 3] / 255 - 0.5).max() < 0.02
    assert np.abs(out[39, 82:116, :3] - 50).max() < 2          # the edge's colour with the key taken out


def _soft(picture):
    """`picture` as a model gives a hard edge back: soft over a px or two."""
    kernel = np.asarray((0.05, 0.25, 0.4, 0.25, 0.05))
    for axis in (0, 1):
        spread = [(2, 2) if i == axis else (0, 0) for i in range(picture.ndim)]
        wide = np.moveaxis(np.pad(picture, spread, mode='edge'), axis, 0)
        size = picture.shape[axis]
        picture = np.moveaxis(sum(share * wide[i:i + size] for i, share in enumerate(kernel)), 0, axis)
    return picture.astype(np.float32)


@pytest.mark.parametrize('fill, line', [((250, 232, 224), (137, 104, 98)),    # skin
                                        ((150, 90, 190), (70, 45, 95)),       # purple
                                        ((60, 90, 190), (30, 40, 90)),        # blue
                                        ((225, 130, 60), (110, 60, 35))])     # orange
@pytest.mark.parametrize('key', [KEY, (62, 247, 23)])      # as it was laid, and as a model may give it back
def test_a_soft_outline_keeps_its_own_colour_and_hides_no_ground(fill, line, key):
    figure = np.zeros((H, W, 4), np.float32)
    figure[20:110, 40:100] = (*line, 1)
    figure[23:107, 43:97] = (*fill, 1)
    figure = _soft(figure * figure[..., 3:])
    truth = figure[..., 3]
    picture = np.round(figure[..., :3] + (1 - truth[..., None]) * np.asarray(key))
    alpha, colour = cutout.key_cut(picture, KEY)
    edge = (truth > 0.05) & (truth < 0.98)
    edge[:30] = edge[100:] = False                             # the sides, away from the corners
    assert np.abs(alpha - truth)[edge].mean() < 0.05
    drawn = (colour * alpha[..., None] - figure[..., :3])[edge].mean(0)
    assert np.abs(drawn).max() < 6                             # no yellow, green or pink line along it
    assert drawn[1] - (drawn[0] + drawn[2]) / 2 < 5


def test_a_tint_on_the_ground_beside_a_strand_is_no_figure():
    base = _base()
    picture = _on_key(base, (30, 251, 13))
    picture[30:100, 84] = (12, 170, 16)                        # a faint strand...
    picture[30:100, 85:92] = (45, 250, 15)                     # ...and beside it the ground, now warmer, now not
    picture[31:100:3, 87] = (36, 250, 12)
    alpha = cutout.key_cut(picture, KEY)[0]
    assert alpha[35:95, 84].min() > 0.1
    assert alpha[35:95, 86:91].max() < 0.02


def test_the_running_extremes_are_those_of_a_square_window():
    values = np.random.default_rng(3).integers(0, 255, (47, 61)).astype(np.uint8)
    image = Image.fromarray(values)
    for reach in (1, 2, 5, 12):
        most = np.asarray(image.filter(ImageFilter.MaxFilter(2 * reach + 1)))
        least = np.asarray(image.filter(ImageFilter.MinFilter(2 * reach + 1)))
        inside = np.s_[reach:-reach, reach:-reach]
        assert (cutout._extreme(values, reach, np.maximum)[inside] == most[inside]).all()
        assert (cutout._extreme(values, reach, np.minimum)[inside] == least[inside]).all()


def test_a_shade_of_the_key_away_from_the_figure_is_ground_and_a_dark_outlines_edge_is_not():
    base = _old_cloak()
    picture = _on_key(base)
    picture[30:100, 81:112] = np.asarray(KEY) * 0.75           # the model's shadow where the cloak was, by the body
    picture[20:110, 78:80] = (20, 20, 20)                      # the body's dark outline...
    picture[20:110, 80] = (np.asarray((20, 20, 20)) + np.asarray(KEY) * 0.75) / 2   # ...soft against the shadow
    out = cutout.cut_out(base, picture, KEY)
    alpha = out[..., 3] / 255
    assert alpha[30:100, 84:112].max() == 0
    assert (alpha[25:105, 78:80] == 1).all()
    assert np.abs(alpha[35:95, 80] - 0.5).max() < 0.05


def test_a_shade_of_the_key_tinted_a_little_is_ground_too():
    base = _old_cloak()
    picture = _on_key(base)
    cool = np.asarray((0, 164, 77), np.float32)                # the model's shadow: darker, a little bluer than the key
    picture[30:100, 81:112] = cool
    picture[20:110, 78:80] = (20, 20, 20)                      # the body's dark outline...
    picture[20:110, 80] = (np.asarray((20, 20, 20)) + cool) / 2  # ...soft against the shadow
    assert cutout.shades(picture, KEY)[30:100, 81:112].all() and not cutout.shades(picture, KEY)[20:110, 78:80].any()
    out = cutout.cut_out(base, picture, KEY)
    alpha = out[..., 3] / 255
    assert alpha[30:100, 84:112].max() == 0
    assert (alpha[25:105, 78:80] == 1).all()
    assert np.abs(alpha[35:95, 80] - 0.5).max() < 0.05


def test_a_soft_strand_that_is_a_shade_of_the_key_all_through_stays_a_strand():
    h, w = 900, 160
    base = np.zeros((h, w, 4), np.float32)
    base[200:700, 100:140] = (90, 90, 110, 255)                # hair
    picture = _on_key(base)
    across = np.exp(-((np.arange(w) - 60) / 2.5) ** 2)[:, None] * 0.35
    strand = picture * (1 - across) + np.asarray((0, 40, 20), np.float32) * across   # a thin soft strand beside it
    picture[200:700] = strand[200:700]
    assert cutout.shades(picture, KEY)[300:600, 60].all()
    alpha = cutout.cut_out(base, picture, KEY)[..., 3] / 255
    assert alpha[210:690, 60].min() > 0.15                     # unbroken from end to end
    assert alpha[210:690, 60].std() < 0.02
    assert alpha[300:600, 75:90].max() == 0
    # a broad shadow of the same depth is ground as before
    broad = _on_key(base)
    broad[200:700, 30:80] = broad[200:700, 30:80] * 0.65 + np.asarray((0, 40, 20), np.float32) * 0.35
    alpha = cutout.cut_out(base, broad, KEY)[..., 3] / 255
    assert alpha[240:660, 45:65].max() == 0


def test_a_glow_or_a_grey_on_the_key_is_no_shade_of_it():
    picture = np.zeros((1, 4, 3), np.float32)
    picture[0] = [(40, 190, 100), (30, 150, 60), (0, 120, 120), (0, 60, 22)]   # white glow, grey, teal, too dark
    assert not cutout.shades(picture, KEY).any()
    assert cutout.shades(np.asarray([[(0, 125, 45), (6, 205, 80)]], np.float32), KEY).all()


def test_a_soft_edge_at_the_keys_empty_channel_is_the_mix_and_no_speck_of_the_key():
    base = _old_cloak()
    picture = _on_key(base)
    off = np.asarray(KEY) + (1, 0, 0)                          # the model's key, a level off in its empty channel
    picture[30:100, 81:116] = off
    picture[20:110, 78:80] = 0                                 # the body's black outline...
    picture[20:110, 80] = np.floor(off / 2)                    # ...soft against it, in red a level below it
    out = cutout.cut_out(base, picture, KEY)
    alpha = out[..., 3] / 255
    assert (alpha[25:105, 78:80] == 1).all() and alpha[30:100, 84:116].max() == 0
    assert np.abs(alpha[35:95, 80] - 0.5).max() < 0.05
    assert out[35:95, 80, :3].max() < 4                        # black, not the key's blue left over


def test_a_faint_ghost_on_the_key_goes_and_the_keys_light_on_the_figure_stays_figure():
    base = _old_cloak()
    picture = _on_key(base)
    picture[30:100, 85:112] = KEY
    picture[30:100, 85] = np.asarray(KEY) + (6, -4, 6)          # the old cloak's ghost line
    picture[20:110, 30:70] = (236, 242, 236)                   # the body lit a little by the key
    out = cutout.cut_out(base, picture, KEY)
    assert out[30:100, 85, 3].max() == 0
    assert (out[25:105, 35:65, 3] == 255).all()
    assert (cutout.excess(out[25:105, 35:65, :3], cutout.key_sides(KEY)) <= 0).all()   # no green left on it


PINK = np.asarray((235, 170, 225), np.float32)


def test_a_glow_on_the_key_keeps_its_hue_where_the_official_picture_had_it():
    base = _base()
    base[40:80, 85:110] = (*PINK, 100)                         # an official glow beside the body
    picture = _on_key(base)
    picture[40:80, 85:110] = 0.3 * PINK + 0.7 * np.asarray(KEY)  # the edit drew it a little stronger
    picture[20:110, 25:80] = (240, 240, 240)
    out = cutout.cut_out(base, picture, KEY)
    assert np.abs(out[45:75, 88:107, 3] / 255 - 0.3).max() < 0.06
    assert np.abs(out[45:75, 88:107, :3] - PINK).max() < 12     # pink, not the grey a plain key makes of it


def test_a_soft_edge_of_a_coloured_garment_takes_the_garments_colour():
    base = _base()
    picture = _on_key(base)
    picture[20:110, 25:80] = PINK                              # a pink garment the edit drew...
    picture[20:110, 80] = 0.5 * PINK + 0.5 * np.asarray(KEY)   # ...with a soft edge
    out = cutout.cut_out(base, picture, KEY)
    assert (out[25:105, 30:78, 3] == 255).all()
    assert np.abs(out[25:105, 80, 3] / 255 - 0.5).max() < 0.06
    assert np.abs(out[25:105, 80, :3] - PINK).max() < 12


def test_a_soft_white_strand_beside_a_pink_garment_stays_white():
    base = _base()
    picture = _on_key(base)
    picture[20:110, 25:80] = PINK
    picture[20:110, 84] = 0.5 * np.asarray((250, 250, 250)) + 0.5 * np.asarray(KEY)   # a thin white strand nearby
    out = cutout.cut_out(base, picture, KEY)
    assert np.abs(out[25:105, 84, 3] / 255 - 0.5).max() < 0.06
    assert np.abs(out[25:105, 84, :3] - 250).max() < 12


def test_a_speck_of_the_key_lighter_than_the_shade_around_it_is_ground():
    base = _old_cloak()
    picture = _on_key(base)
    picture[30:100, 84:116] = np.asarray(KEY) * 0.8            # the model's shadow beside the body
    picture[60:62, 100:102] = KEY                              # a speck of the key itself in it
    out = cutout.cut_out(base, picture, KEY)
    assert out[30:100, 88:116, 3].max() == 0


def test_a_pixel_left_standing_alone_in_the_ground_is_dropped():
    base = _old_cloak()
    picture = _on_key(base)
    picture[30:100, 85:112] = KEY                              # the edit took the cloak off...
    picture[60, 95] = (90, 60, 120)                            # ...but for one pixel of it
    out = cutout.cut_out(base, picture, KEY)
    assert out[60, 95, 3] == 0 and out[60, 60, 3] == 255


def test_a_new_garment_of_the_keys_hue_is_whole_and_keeps_its_colour():
    base = np.zeros((300, 300, 4), np.float32)
    base[60:240, 60:240] = (200, 60, 60, 255)
    key = cutout.KEYS[0]
    for cloth in ((150, 220, 180), (40, 110, 60), (110, 120, 60), (70, 150, 90)):
        mask = Image.new("L", (300, 300), 0)
        mask.paste(255, (60, 60, 240, 240))
        share = np.asarray(mask.filter(ImageFilter.GaussianBlur(1.2)), np.float32)[..., None] / 255
        picture = np.asarray(cloth, np.float32) * share + np.asarray(key, np.float32) * (1 - share)
        out = cutout.cut_out(base, picture, key)
        assert out[70:230, 70:230, 3].min() >= 254
        assert np.abs(out[70:230, 70:230, :3] - cloth).max() < 2
        # its soft edge is as soft as it was, and of its own colour
        assert np.abs(out[150, 50:72, 3] / 255 - share[150, 50:72, 0]).max() < 0.35
        edge = out[..., 3] > 128
        assert np.abs(out[edge][:, :3] - cloth).max() < 40
        assert out[:50, :, 3].max() == 0


@pytest.mark.parametrize("key", cutout.KEYS)
def test_black_gauze_with_an_outline_is_kept_and_a_shadow_on_the_ground_is_not(key):
    def soft(size, blur):
        mask = Image.new("L", (400, 400), 0)
        ImageDraw.Draw(mask).polygon(GAUZE, fill=255) if not size else ImageDraw.Draw(mask).line(
            [*GAUZE, GAUZE[0]], fill=255, width=size)
        return np.asarray(mask.filter(ImageFilter.GaussianBlur(blur)), np.float32)[..., None] / 255

    base = np.zeros((400, 400, 4), np.float32)
    base[60:340, 150:250] = (200, 60, 60, 255)
    black = np.asarray((20, 20, 26), np.float32)
    for share in (0.35, 0.55, 0.8):
        picture = np.zeros((400, 400, 3), np.float32) + np.asarray(key, np.float32)
        shadow = picture.copy()
        shadow *= 1 - soft(0, 8) * share * 0.6      # no outline: it fades into the ground
        for mask, much in ((soft(0, 1), share), (soft(3, 0.8), 0.95)):
            picture = picture * (1 - mask * much) + black * mask * much
        for laid in (picture, shadow):
            laid[60:340, 150:250] = (240, 235, 235)
        out = cutout.cut_out(base, picture, key)[150:190, 280:310]
        if key == cutout.KEYS[0]:
            assert np.abs(out[..., 3] / 255 - share).max() < 0.12
            assert (out[..., :3].max(-1) - out[..., :3].min(-1)).max() < 40      # black, not the key
        else:      # a blue or a purple key through black is navy or purple cloth
            assert out[..., 3].min() == 255
        assert cutout.cut_out(base, shadow, key)[150:190, 280:310, 3].max() == 0


GAUZE = [(250, 120), (340, 130), (330, 220), (250, 210)]
