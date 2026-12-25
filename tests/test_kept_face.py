"""A face the edit redrew in place still goes to the official face group; a face elsewhere does not."""
import numpy as np
from PIL import Image, ImageFilter

from spine_artist import edit


def _picture():
    rng = np.random.default_rng(3)
    a = np.zeros((160, 160, 4), np.float32)
    a[..., :3] = 230
    a[..., 3] = 255
    for _ in range(30):
        x, y = rng.integers(10, 140, 2)
        a[y:y + rng.integers(4, 16), x:x + rng.integers(4, 16), :3] = rng.integers(0, 200, 3)
    return a


def _redrawn(a, shift=0):
    image = Image.fromarray(np.uint8(a[..., :3])).filter(ImageFilter.GaussianBlur(1.2))
    out = np.asarray(image, np.float32) * 0.94 + 8
    out = np.roll(out, shift, 1)
    return np.concatenate([out, a[..., 3:]], -1)


def test_a_face_redrawn_in_place_reads_as_the_official_face():
    base = _picture()
    where = np.zeros(base.shape[:2], bool)
    where[40:120, 40:120] = True
    assert edit._alike(base, _redrawn(base), where) >= edit.CARRY_FACE_ALIKE
    assert edit._alike(base, _redrawn(base, shift=25), where) < edit.CARRY_FACE_ALIKE


def test_the_official_picture_fades_in_only_where_the_edit_shows_the_same():
    base = _picture()
    full = _redrawn(base)
    full[100:150, 20:150, :3] = (200, 20, 20)             # something new below the face
    where = np.zeros(base.shape[:2], bool)
    where[40:90, 40:120] = True
    out = edit._eased(full, base, where)
    assert np.abs(out[92:96, 60:100, :3] - base[92:96, 60:100, :3]).mean() < np.abs(full[92:96, 60:100, :3] - base[92:96, 60:100, :3]).mean()
    assert np.allclose(out[120:140, 40:120], full[120:140, 40:120])
