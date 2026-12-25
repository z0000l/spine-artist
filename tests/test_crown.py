"""Her hair finished by a drawing where her old things hid it."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('cv2')
from PIL import Image  # noqa: E402

from spine_artist.repose import crown, ground, roots, whole  # noqa: E402
from spine_artist.repose.masks import grow  # noqa: E402
from spine_artist.repose.scene import as_image  # noqa: E402
from test_ground import SIZE, box, scene  # noqa: E402
from test_whole import _undressed, given  # noqa: E402

WALL, SKIN, DARK, LIGHT, BLUE = (200, 200, 190), (240, 200, 170), (120, 80, 60), (165, 120, 90), (40, 60, 200)
STRAND = (138, 96, 74)      # a tone of the dark hair, though another than its own
ALL = box(0, 0, 400, 300)
TWO = ('wall', ALL, WALL), ('Hair_a', box(100, 50, 200, 200), DARK), ('Hair_b', box(200, 50, 300, 200), LIGHT)
PLACE = box(150, 80, 250, 120)


def told(tmp_path, at, places, *paint, shade=0, name='drawing.png'):
    """The folder `crown.ask` writes, with a finished picture: the scene, lighter by `shade`, with `paint` (where, colour) in it."""
    picture = at.picture() + shade
    for where, colour in paint:
        picture = np.where(where[..., None], np.float32(colour) + shade, picture)
    as_image(picture).save(tmp_path / name)
    for mask in ('places.png', 'free.png'):
        Image.fromarray(np.uint8(places) * 255).save(tmp_path / mask)
    (tmp_path / 'place.json').write_text(json.dumps({'place': [0, 0, SIZE[1], SIZE[0]], 'size': [SIZE[1], SIZE[0]]}))
    return tmp_path


def taken(tmp_path, at, places, *paint, level=1, **how):
    folder = told(tmp_path, at, places, *paint, **how)
    figure = {'slots': {a['slot'] for a in at.attachments} - {'wall'}}
    return crown.take(at, None, figure, folder, folder / 'drawing.png', set(), level)


def colour(mend, x, y):
    return mend.picture[y - mend.at[1], x - mend.at[0]]


def test_each_piece_of_her_hair_gets_the_paint_of_its_own_places_and_no_more(tmp_path):
    at = scene(*TWO)
    mends, left = taken(tmp_path, at, PLACE, (box(150, 80, 200, 120), LIGHT), (box(200, 80, 250, 120), DARK))
    assert [m.slot for m in mends] == ['Hair_a', 'Hair_b'] and left == 0 and all(m.over for m in mends)
    assert np.abs(colour(mends[0], 170, 100)[:3].astype(int) - LIGHT).max() <= 1
    for mend in mends:
        assert not (mend.mask(SIZE, 1) & ~grow(PLACE, crown.RIM + 1)).any()


def test_where_the_drawing_agrees_with_the_rig_nothing_is_laid(tmp_path):
    at = scene(*TWO)
    assert taken(tmp_path, at, PLACE) == ([], 0)


def test_a_drawing_that_comes_back_a_shade_off_is_brought_to_the_tone_of_the_rig(tmp_path):
    at = scene(*TWO)
    assert taken(tmp_path, at, PLACE, shade=14) == ([], 0)
    mends, _ = taken(tmp_path, at, box(130, 80, 170, 120), (box(130, 80, 170, 120), LIGHT), shade=14)
    assert np.abs(colour(mends[0], 150, 100)[:3].astype(int) - LIGHT).max() <= 1


def test_what_is_no_hair_of_hers_is_left_out_and_told(tmp_path):
    at = scene(*TWO)
    mends, left = taken(tmp_path, at, box(120, 80, 190, 120), (box(125, 85, 185, 115), BLUE))
    assert not mends and left > 1000


def test_a_gap_in_the_hair_behind_her_neck_is_finished_on_her_back_hair(tmp_path):
    at = scene(('wall', ALL, WALL), ('Hair_back', box(100, 50, 300, 130), DARK), ('Hair_left', box(100, 130, 190, 250), DARK),
               ('Hair_right', box(210, 130, 300, 250), DARK))
    gap = box(190, 130, 210, 200)
    mends, _ = taken(tmp_path, at, gap, (gap, DARK), level=1.5)
    assert [(m.slot, m.behind, m.over) for m in mends] == [('Hair_back', True, True)] and mends[0].mask(SIZE)[160, 200]


def test_a_finished_place_lies_over_its_piece_and_under_the_next_one():
    at = scene(*TWO)
    sheet = np.zeros((40, 100, 4), np.uint8)
    sheet[...] = (*BLUE, 255)
    over = roots.Mend('Hair_a', 1, (150, 80), sheet, over=True)
    under = roots.Mend('Hair_a', 1, (150, 80), sheet)
    lies = roots.laid(at.picture(), [over], at, set())
    assert np.abs(lies[100, 170] - BLUE).max() < 1 and np.abs(lies[100, 220] - LIGHT).max() < 1
    assert np.abs(roots.laid(at.picture(), [under], at, set())[100, 170] - DARK).max() < 1
    moments = SimpleNamespace(as_on=lambda slot, points: np.ones((len(points), 1)))
    parts = whole._mended(moments, SimpleNamespace(mends=(over, under), scene=at))
    assert [part.level for part in parts] == [1 + ground.LEVEL, .5]


def test_the_scene_without_her_old_clothes_has_her_hair_finished_and_no_mend_under_that(monkeypatch, tmp_path):
    trunk, hair = box(120, 150, 280, 290), box(130, 25, 270, 120)
    at = scene(('wall', ALL, WALL), ('coat', trunk, BLUE), ('Hair_front', hair, DARK), ('Hair_side', box(270, 25, 300, 120), LIGHT))
    place = box(150, 50, 200, 90)
    old = roots.Mend('Hair_front', 2, (160, 60), np.full((10, 10, 4), 255, np.uint8))
    monkeypatch.setattr(whole.roots, 'mends', lambda *a: ([old], []))
    folder = told(tmp_path, at, place, (place, STRAND))
    slots = ['coat', 'Hair_front', 'Hair_side']
    plain = _undressed(monkeypatch, at, trunk, slots)
    assert [m.over for m in plain.mends] == [False]
    her = _undressed(monkeypatch, at, trunk, slots, crown=str(folder))
    assert [m.over for m in her.mends] == [True]
    assert np.abs(her.picture[70, 175] - STRAND).max() < 2 and np.abs(her.room[70, 175] - STRAND).max() < 2


def test_what_judges_a_drawing_keeps_the_folder_of_the_finished_hair(monkeypatch, tmp_path):
    at, more = scene(('wall', ALL, WALL)), dict.fromkeys(('props', 'front', 'hers', 'wrist', 'tone', 'joints'))
    (tmp_path / 'show.json').write_text(json.dumps(given(place=[0, 0, 400, 300], size=[400, 300], crown='here', head=None, **more)))
    monkeypatch.setattr(whole.dressing, '_figure_of', lambda *a, **k: (at, None, {}, {}))
    monkeypatch.setattr(whole, '_bared', lambda *a: SimpleNamespace(room=at.picture(), thick=20.))
    monkeypatch.setattr(whole, '_masks', lambda *a: {})
    monkeypatch.setattr(whole, '_drawing', lambda *a: as_image(at.picture()))
    monkeypatch.setattr(whole, '_read', lambda *a: (SimpleNamespace(hers=ALL & False), ALL & False))
    monkeypatch.setattr(whole, '_ends', lambda *a: ALL & False)
    monkeypatch.setattr(whole, '_again', lambda *a: {})
    monkeypatch.setattr(whole, '_afloat', lambda *_: set())
    whole.judge(None, None, tmp_path, None, None, tmp_path)
    assert json.loads((tmp_path / 'judge.json').read_text())['crown'] == 'here'


def found(monkeypatch, at, hats):
    """What `crown.where` finds when nothing was ever in sight."""
    monkeypatch.setattr(crown, '_in_sight', lambda scene, moments, index, slot, mine: mine & False)
    monkeypatch.setattr(type(at), 'painted', lambda self: (0, 0, SIZE[1], SIZE[0]))
    none = ALL & False
    bare = SimpleNamespace(clothes=SimpleNamespace(old={'coat', *hats}), ahead=none, hung=None, trunk=none, mends=())
    figure = {'slots': [a['slot'] for a in at.attachments if a['slot'] != 'wall']}
    return crown.where(at, None, figure, bare, given(headwear=list(hats), front=[], head={'size': 80.})).places


def test_only_what_her_old_hat_hid_is_asked_for_and_not_what_her_old_coat_did(monkeypatch):
    under_hat, under_coat = box(130, 40, 200, 80), box(130, 200, 200, 250)
    at = scene(('wall', ALL, WALL), ('Hair_back', box(100, 30, 300, 280), DARK), ('hat', under_hat, BLUE), ('coat', under_coat, BLUE))
    places = found(monkeypatch, at, ['hat'])
    assert places[60, 160] and not places[225, 160]


@pytest.mark.parametrize('open_below', (False, True))
def test_room_is_a_gap_in_her_hair_only_when_the_hair_shuts_it_in_all_round(monkeypatch, open_below):
    gap = box(180, 80, 220, 140)
    hair = box(100, 30, 300, 200) & ~gap & ~(box(180, 80, 220, 200) if open_below else ALL & False)
    at = scene(('wall', ALL, WALL), ('Hair_back', hair, DARK), ('hat', box(150, 40, 250, 160), BLUE))
    assert found(monkeypatch, at, ['hat'])[110, 200] == (not open_below)


@pytest.mark.parametrize('side', (20, 60))
def test_a_place_is_laid_whole_or_not_at_all(tmp_path, side):
    at = scene(*TWO)
    place, odd = box(110, 80, 190, 160), box(120, 90, 120 + side, 90 + side)
    mends, left = taken(tmp_path, at, place, (place, STRAND), (odd, BLUE))
    if side == 20:      # (little of it is foreign: all of the place comes, that too)
        assert left == 0 and mends[0].mask(SIZE, 1)[place].all()
        assert np.abs(colour(mends[0], 130, 100)[:3].astype(int) - BLUE).max() <= 1
    else:       # (much of it: that shape is cut off, and the rest comes whole)
        assert left >= side ** 2 * .9 and not mends[0].mask(SIZE, 1)[100:140, 130:170].any()
        assert mends[0].mask(SIZE, 1)[155, 115]


def test_the_colours_of_a_sheet_go_on_beyond_its_edge(tmp_path):
    at = scene(*TWO)
    mends, _ = taken(tmp_path, at, PLACE, (box(150, 80, 200, 120), LIGHT), (box(200, 80, 250, 120), DARK))
    for mend in mends:
        sheet = mend.picture
        rim = grow(sheet[..., 3] > 0, 2) & (sheet[..., 3] == 0)
        assert rim.any() and sheet[rim][:, :3].max(-1).min() > 0
