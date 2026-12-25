"""Tests for bounded rasterization, caching, and alpha composition in composite.py."""
import numpy as np
import pytest
from PIL import Image

from spine_artist import composite
from spine_artist.composite import ComposeCache, compose, compose_alpha


def _quad(slot, page, x0, y0, x1, y1, *, blend=0, color=(1, 1, 1, 1)):
    return {
        'slot': slot,
        'attachment': slot,
        'region': {'page': page},
        'blend': blend,
        'vertices': [x0, y1, x1, y1, x1, y0, x0, y0],
        'uvs': [0, 0, 1, 0, 1, 1, 0, 1],
        'triangles': [0, 1, 2, 2, 3, 0],
        'slotColor': list(color),
    }


def _pages(pma=False):
    rng = np.random.default_rng(11)
    a = rng.integers(30, 230, (24, 24, 4), dtype=np.uint8)
    a[0:4, :, 3] = 0
    a[4:8, :, 3] = 120
    if pma:
        f = a.astype(np.float32)
        f[..., :3] *= f[..., 3:4] / 255
        a = np.uint8(np.rint(f))
    b = rng.integers(20, 240, (16, 16, 4), dtype=np.uint8)
    b[2:6, 2:6, 3] = 180
    if pma:
        f = b.astype(np.float32)
        f[..., :3] *= f[..., 3:4] / 255
        b = np.uint8(np.rint(f))
    return {'p0.png': Image.fromarray(a, 'RGBA'), 'p1.png': Image.fromarray(b, 'RGBA')}, pma


@pytest.mark.parametrize('pma', [False, True])
@pytest.mark.parametrize('blend', [0, 1, 2, 3])
def test_compose_inverse_false_matches_inverse_true_across_blends_and_clipping(pma, blend):
    pages, is_pma = _pages(pma=pma)
    geometry = {
        'textureDensity': 1.0,
        'pages': [
            {'name': 'p0.png', 'width': 24, 'height': 24, 'pma': is_pma},
            {'name': 'p1.png', 'width': 16, 'height': 16, 'pma': is_pma},
        ],
        'attachments': [
            _quad('bg', 'p0.png', -5, -5, 25, 25),
            _quad('mid', 'p1.png', 10, 8, 30, 28, blend=blend, color=(0.8, 0.9, 0.7, 0.65)),
            _quad('offscreen', 'p1.png', 100, 100, 120, 120, blend=blend),
        ],
    }
    frame = (0.25, 0.25, 36.25, 32.25)
    with_inv = compose(geometry, pages, density=1.0, frame=frame, inverse=True)
    no_inv = compose(geometry, pages, density=1.0, frame=frame, inverse=False)
    assert with_inv.image.tobytes() == no_inv.image.tobytes()
    assert with_inv.image.size == (36, 32)
    assert no_inv.layers == [] and no_inv.inverse == []


@pytest.mark.parametrize('pma', (False, True))
def test_compose_over_is_compose_and_names_the_box_outside_which_nothing_changed(monkeypatch, pma):
    pages, _ = _pages(pma=pma)
    page_specs = [
        {'name': 'p0.png', 'width': 24, 'height': 24, 'pma': pma},
        {'name': 'p1.png', 'width': 16, 'height': 16, 'pma': pma},
    ]
    body = _quad('body', 'p0.png', 4, 4, 28, 28, color=(1, 1, 1, 0.6))
    face = _quad('face', 'p1.png', 12, 14, 22, 24)
    over = _quad('over', 'p1.png', 2, 2, 30, 30, blend=2, color=(1, 0.9, 0.8, 0.3))
    light = _quad('light', 'p1.png', 8, 8, 26, 26, blend=1, color=(1, 1, 1, 0.4))
    screen = _quad('screen', 'p0.png', 6, 10, 24, 30, blend=3, color=(1, 1, 1, 0.5))
    other = _quad('face', 'p1.png', 13, 14, 23, 24, color=(0.9, 0.8, 1.0, 0.7))
    frame = (0.25, 0.25, 32.25, 32.25)
    base_atts = [body, face, over, light, screen]

    def picture(atts):
        g = {'textureDensity': 1.0, 'pages': page_specs, 'attachments': atts}
        return g, np.asarray(compose(g, pages, density=1.0, frame=frame, inverse=False).image)

    base = picture(base_atts)[1]
    cache = ComposeCache(frame, 1.0)
    cases = [[body, other, over, light, screen], [body, over, light, screen], [body, face, other, over, light, screen],
             [body, over, face, light, screen], [light, body, face, over, screen], [body]]
    for atts in cases:
        g, expected = picture(atts)
        got, box = composite.compose_over(g, pages, cache, base_atts, base)
        assert np.array_equal(got, expected)
        x0, y0, x1, y1 = box
        differs = (expected != base).any(-1)
        differs[y0:y1, x0:x1] = False
        assert not differs.any()
    # a face expression changes a face's box, however much is drawn over it
    _, box = composite.compose_over(picture(cases[0])[0], pages, cache, base_atts, base)
    assert (box[2] - box[0], box[3] - box[1]) == (12, 11)
    same, box = composite.compose_over(picture(base_atts)[0], pages, cache, base_atts, base)
    assert box is None and same is base


def test_compose_alpha_matches_compose_coverage_with_base_alpha():
    pages, _ = _pages(pma=False)
    page_specs = [
        {'name': 'p0.png', 'width': 24, 'height': 24, 'pma': False},
        {'name': 'p1.png', 'width': 16, 'height': 16, 'pma': False},
    ]
    atts = [
        _quad('a', 'p0.png', 2, 2, 20, 20, color=(1, 1, 1, 0.5)),
        _quad('b', 'p1.png', 10, 10, 26, 26, blend=1, color=(1, 1, 1, 0.4)),
    ]
    frame = (0.25, 0.25, 32.25, 32.25)
    g = {'textureDensity': 1.0, 'pages': page_specs, 'attachments': atts}
    full = np.asarray(compose(g, pages, density=1.0, frame=frame, inverse=False).image)[..., 3]
    part = compose_alpha(g, pages, frame=frame, density=1.0, attachments=[atts[0]])
    combined = compose_alpha(g, pages, frame=frame, density=1.0, attachments=[atts[1]], base_alpha=part)
    (bx0, by0, bx1, by1), alpha_box = combined
    out = np.zeros_like(full)
    out[by0:by1, bx0:bx1] = np.uint8(np.rint(alpha_box * 255))
    assert np.array_equal(out, full)


def test_the_first_of_two_triangles_on_a_pixel_keeps_it_however_many_are_worked_out_at_once(monkeypatch):
    rng = np.random.default_rng(5)
    vertices, targets = np.float32(rng.random((40, 2)) * 90 - 15), np.float32(rng.random((40, 2)) * 256)
    triangles = rng.integers(0, 40, 3 * 60)
    box = (3, 5, 70, 64)
    expected = np.full((59, 67, 2), np.nan, np.float32)
    for ids in triangles.reshape(-1, 3):
        one = composite._tri_map_box(vertices, targets, ids, box)
        free = np.isfinite(one[..., 0]) & ~np.isfinite(expected[..., 0])
        expected[free] = one[free]
    assert np.isfinite(expected).any()
    for at_once in (composite._AT_ONCE, 700, 1):
        monkeypatch.setattr(composite, '_AT_ONCE', at_once)
        np.testing.assert_array_equal(composite._tri_map_box(vertices, targets, triangles, box), expected)
