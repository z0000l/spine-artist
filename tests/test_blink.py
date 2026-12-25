"""The closed eyes of an expression drawn anew: the official ones, laid where the new face has its open ones."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from spine_artist import blink

SIZE = (360, 260)
SKIN, INK, IRIS = (255, 240, 228), (60, 30, 40), (70, 120, 220)
EYES = ((100, 120), (260, 120))                # their middles


def _face(eyes=('open', 'open'), *, iris=IRIS, skin=SKIN, hair=INK, larger=0, mouth=0, brows=(), folds=False,
          glasses=False, shadow=0) -> np.ndarray:
    """A face as portraits have it, RGBA 0..255 on a clear canvas: `eyes` open, shut (the official way) or smiling;
    `shadow`: how far down a shadow lies on it."""
    image = Image.new('RGBA', SIZE)
    d = ImageDraw.Draw(image)
    d.ellipse((10, -120, 350, 250), fill=(*skin, 255))
    if shadow:
        d.rectangle((40, 0, 320, shadow), fill=(*(v - 50 for v in skin), 255))
    for x in (45, 180):
        d.rectangle((x - 5, 0, x + 5, 150), fill=(*hair, 255))
    for (x, y), kind in zip(EYES, eyes):
        if kind == 'open':
            w, h = 34 + larger, 26 + larger
            d.ellipse((x - w, y - h, x + w, y + h), fill=(255, 255, 255, 255))
            d.ellipse((x - 16, y - h + 4, x + 16, y + h - 2), fill=(*iris, 255))
            d.ellipse((x - 6, y - 8, x + 6, y + 8), fill=(20, 20, 60, 255))
            d.arc((x - w, y - h, x + w, y + h), 190, 350, fill=(*INK, 255), width=6)
            if folds:
                d.arc((x - w, y - h - 7, x + w, y + h), 215, 325, fill=(*INK, 255), width=2)
        elif kind == 'shut':
            d.arc((x - 34, y - 22, x + 34, y + 14), 20, 160, fill=(*INK, 255), width=7)
            d.line((x + 28, y + 6, x + 52, y + 16), fill=(*INK, 255), width=4)          # a lash past the open eye
        else:
            d.arc((x - 34, y - 6, x + 34, y + 30), 200, 340, fill=(*INK, 255), width=6)
    d.line((180 - 10 - mouth, 212, 180 + 10 + mouth, 212), fill=(200, 80, 90, 255), width=3 + mouth)
    for line in brows:
        d.line(line, fill=(*INK, 255), width=3)
    if glasses:
        for x, y in EYES:
            d.ellipse((x - 52, y - 40, x + 52, y + 44), outline=(30, 32, 48, 255), width=4)
    return np.asarray(image, np.float32)


def _laid(face, lids):
    share = lids[..., 3:] / 255
    return face[..., :3] * (1 - share) + lids[..., :3] * share


def _around(n, reach=30):
    (x, y), where = EYES[n], np.zeros(SIZE[::-1], bool)
    where[y - 26 - reach:y + 26 + reach, x - 34 - reach:x + 34 + reach] = True
    return where


OPENED, CLOSED = _face(), _face(('shut', 'shut'))


@pytest.mark.parametrize('larger', [0, 5, 12])
def test_new_eyes_close_as_the_official_ones(larger):
    new = _face(iris=(200, 60, 40), larger=larger, mouth=9, folds=True)
    lids = blink.shut(new, OPENED, CLOSED)
    shown = _laid(new, lids)
    for n in (0, 1):
        assert np.abs(shown - CLOSED[..., :3]).max(-1)[_around(n)].max() <= 2
    eyes = _around(0) | _around(1)
    assert not lids[..., 3][~eyes].any()                       # the new mouth is the blink's too
    assert (shown[~eyes] == new[..., :3][~eyes]).all()


@pytest.mark.parametrize('eyes', [('shut', 'shut'), ('smile', 'smile')])
def test_eyes_that_are_shut_stay(eyes):
    assert blink.shut(_face(eyes, mouth=9), OPENED, CLOSED) is None


def test_a_wink_closes_its_open_eye_alone():
    new = _face(('open', 'smile'))
    lids = blink.shut(new, OPENED, CLOSED)
    assert np.abs(_laid(new, lids) - CLOSED[..., :3]).max(-1)[_around(0)].max() <= 2
    assert not lids[..., 3][_around(1)].any()


def test_the_lids_take_the_colour_of_the_new_skin():
    shade = tuple(v - 24 for v in SKIN)
    new = _face(skin=shade)
    shown = _laid(new, blink.shut(new, OPENED, CLOSED))
    x, y = EYES[0]
    assert np.abs(shown[y - 18:y - 4, x - 10:x + 10] - shade).max() <= 4       # where the eye was, above the closed line
    assert np.abs(shown[y + 8:y + 12, x - 4:x + 4] - INK).max() <= 40          # the line itself stays dark


def test_new_hair_beside_the_eyes_does_not_colour_the_lids():
    pink = _face(iris=(200, 60, 40), hair=(240, 140, 190))
    shown = _laid(pink, blink.shut(pink, OPENED, CLOSED))
    assert np.abs(shown - _face(('shut', 'shut'), hair=(240, 140, 190))[..., :3]).max() <= 2


def test_a_shadow_over_the_eyes_goes_no_further_than_them():
    new = _face(shadow=125)
    lids = blink.shut(new, OPENED, CLOSED)
    x, y = EYES[0]
    assert lids[y, x, 3] == 255 and not lids[:y - 70, :, 3].any()


def test_a_brow_that_comes_down_to_the_eye_stays():
    x, y = EYES[0]
    brow = (x - 48, y - 62, x + 20, y - 32)                    # from beyond the eye to just over its lash
    new = _face(brows=[brow])
    shown = _laid(new, blink.shut(new, OPENED, CLOSED))
    line = Image.new('L', SIZE)
    ImageDraw.Draw(line).line(brow, fill=255, width=3)
    assert np.abs(shown - new[..., :3]).max(-1)[np.asarray(line) > 0].max() <= 2
    assert np.abs(shown - CLOSED[..., :3]).max(-1)[y - 20:y + 20, x - 30:x + 30].max() <= 2


def test_glasses_before_the_eyes_keep_their_frame():
    shade = tuple(v - 24 for v in SKIN)
    new = _face(iris=(200, 60, 40), skin=shade, glasses=True)
    lids = blink.shut(new, _face(glasses=True), _face(('shut', 'shut'), glasses=True))
    frame = (new[..., :3] == (30, 32, 48)).all(-1) & (_face(('shut', 'shut'), glasses=True)[..., :3] == (30, 32, 48)).all(-1)
    assert frame.sum() > 500 and (_laid(new, lids)[frame] == (30, 32, 48)).all()


def test_a_portrait_that_never_closes_its_eyes_has_no_lids():
    assert blink.shut(_face(mouth=9), OPENED, OPENED) is None
