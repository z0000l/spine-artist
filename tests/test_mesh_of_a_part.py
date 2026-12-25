"""The mesh of a new part: finer where two things that go different ways lie in one cell of it, and whole everywhere."""
import numpy as np
import pytest

pytest.importorskip('cv2')
from spine_artist.repose import plan  # noqa: E402

SIZE = (200, 260)
PAINT = np.zeros(SIZE, bool)
PAINT[20:180, 20:100] = PAINT[90:102, 109:240] = PAINT[60:140, 180:240] = True      # her side; a thumb that ends 9 px beside it, its hand
THUMB = np.zeros(SIZE, bool)
THUMB[90:102, 109:240] = True


def ways(points):
    """Her side goes with one bone, the hand with the other."""
    hand = (points[:, 0] > 104.5).astype(float)
    return np.stack([1 - hand, hand], 1)


def turned(points, weights, still=(230., 100.), by=.15):
    way = points - still
    round_ = np.stack([way[:, 0] * np.cos(by) - way[:, 1] * np.sin(by), way[:, 0] * np.sin(by) + way[:, 1] * np.cos(by)], 1) + still
    return points * weights[:, :1] + round_ * weights[:, 1:]


def held(part, spot, goes):
    """Where the paint of a place goes with the mesh of a part."""
    rows, cols = np.nonzero(spot)
    at, out = np.stack([cols, rows], 1) + .5, np.full((len(rows), 2), np.nan)
    for corners in part.triangles:
        a, b, c = part.points[corners]
        share = np.linalg.solve(np.stack([b - a, c - a], 1), (at - a).T).T
        inside = (share >= -1e-9).all(1) & (share.sum(1) <= 1 + 1e-9)
        moved = goes[corners]
        out[inside] = moved[0] + share[inside] @ (moved[1:] - moved[0])
    return at, out


@pytest.mark.parametrize('finer', [False, True])
def test_a_thumb_beside_her_side_goes_whole_with_its_hand(finer):
    sheet = np.dstack([np.zeros(SIZE + (3,), np.uint8), np.uint8(PAINT) * 255])
    part = plan._part('arm', 1., sheet, PAINT, ways, turns=[[1]] if finer else [])
    at, goes = held(part, THUMB, turned(part.points, part.weights))
    assert np.isfinite(goes).all(), 'every pixel lies in the mesh'
    off = np.linalg.norm(goes - turned(at, ways(at)), axis=1).max()
    assert off < 1.5 if finer else off > 5


def test_a_mesh_with_finer_cells_covers_the_paint_once_and_has_no_corner_on_a_side():
    sheet = np.dstack([np.zeros(SIZE + (3,), np.uint8), np.uint8(PAINT) * 255])
    part, plain = (plan._part('arm', 1., sheet, PAINT, ways, turns=turns) for turns in ([[1]], []))
    assert len(plain.points) < len(part.points) < 3 * len(plain.points), 'only where it has to be'
    corners = part.points[part.triangles]
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    area = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    assert (area > 0).all()
    small = {tuple(p) for p in part.points.tolist()}
    for one, two in [(0, 1), (1, 2), (2, 0)]:
        for p, q in zip(corners[:, one], corners[:, two]):
            steps = int(np.gcd(*np.abs(q - p).astype(int)))
            between = {tuple((p + (q - p) * n / steps).tolist()) for n in range(1, steps)}
            assert not between & small, 'the paint would part there as soon as it moves'
    assert part.picture.size == tuple((part.points.max(0) - part.points.min(0)).astype(int))
