"""A scene whose room is a skeleton of its own beside hers."""

import json

import numpy as np
import pytest

pytest.importorskip('cv2')
from PIL import Image  # noqa: E402

from rigs import HEIGHT, WIDTH, build, paint  # noqa: E402

from spine_artist import edit  # noqa: E402
from spine_artist.repose import check, ground  # noqa: E402
from spine_artist.repose.binding import Moments  # noqa: E402
from spine_artist.repose.plan import Plan  # noqa: E402
from spine_artist.repose.scene import BEHIND, Scene  # noqa: E402

WALL, CURTAIN = (20, 160, 80), (230, 20, 20)


def backdrop(folder, name, colour, animation):
    """A skeleton beside hers that paints all of the scene in one colour and has one animation."""
    Image.new('RGBA', (64, 64), colour + (255,)).save(folder / f'{name}.png')
    atlas = [f'{name}.png', 'size: 64,64', 'filter: Linear,Linear', 'pma: false', 'sheet', 'bounds: 0,0,64,64']
    (folder / f'{name}.atlas').write_text('\n'.join(atlas) + '\n')
    sheet = {'x': WIDTH / 2, 'y': HEIGHT / 2, 'width': WIDTH, 'height': HEIGHT}
    skeleton = {'skeleton': {'spine': '4.2.33', 'width': WIDTH, 'height': HEIGHT}, 'bones': [{'name': 'root'}],
                'slots': [{'name': 'sheet', 'bone': 'root', 'attachment': 'sheet'}],
                'skins': [{'name': 'default', 'attachments': {'sheet': {'sheet': sheet}}}],
                'animations': {animation: {}}}
    (folder / f'{name}.json').write_text(json.dumps(skeleton))


@pytest.fixture(scope='module')
def rigged(tmp_path_factory):
    """Her rig has no wall of its own: a second skeleton is the room. A third one only plays as the scene opens."""
    root = tmp_path_factory.mktemp('room')
    build(root, [row for row in paint() if row[0] != 'Wall'])
    backdrop(root / 'reference', 'room', WALL, 'Idle_01')
    backdrop(root / 'reference', 'opening', CURTAIN, 'Start_Idle_01')
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('SPINE_ARTIST_SPINE_LICENSE', 'confirmed')
        edit.posed_still(root / 'reference', root / 'official', 'Idle_01', 0., 'rig.json')
        yield root


def test_the_room_of_another_skeleton_lies_behind_hers_and_what_only_opens_the_scene_does_not_show(rigged):
    scene = Scene(rigged / 'reference', rigged / 'official')
    pieces = scene.pieces((), scene.everything)
    assert scene.behind == 1 and pieces[0].slot == BEHIND
    picture = np.rint(scene.picture()).astype(int)
    assert (np.abs(picture - WALL).max(-1) <= 1).mean() > .3, 'the wall shows round her'
    assert not (np.abs(picture - CURTAIN).max(-1) <= 30).any()
    desk = next(piece for piece in pieces if piece.slot == 'Desk').body()
    assert np.abs(picture[desk & (picture[..., 0] > 100)] - WALL).max(-1).min() > 30, 'her own pieces lie before it'


def test_the_room_stands_still_on_the_root_and_the_player_shows_it(rigged):
    scene = Scene(rigged / 'reference', rigged / 'official')
    moments = Moments(scene)
    assert moments.rests(BEHIND)
    weights = moments.as_on(BEHIND, np.array([[5., 5.], [200., 100.]]))
    assert np.allclose(weights[:, moments.names.index('root')], 1)
    empty = Plan.__new__(Plan)
    empty.parts, empty.pages, empty.hidden, empty.turns = [], {}, [], []
    player = check.Player(scene, moments, empty, scene.everything)
    for name in ('still', *[name for name in moments.frames if name != 'still'][:1]):
        corner = np.asarray(player.picture(name, lit=False))[3, 3]
        assert np.abs(corner[:3].astype(int) - WALL).max() <= 1 and corner[3] == 255


def test_where_nothing_of_a_room_is_left_nothing_breaks_off(rigged):
    scene = Scene(rigged / 'reference', rigged / 'official')
    places = ground.broken(scene, {piece.slot for piece in scene.pieces((), scene.everything)})
    assert not places.spot.any() and places.picture.shape == scene.size + (3,)


def test_a_wall_whose_name_says_light_is_paint_of_the_room_and_a_glow_over_something_is_not(tmp_path):
    rows = [('BG fx' if name == 'Wall' else name, bone, picture) for name, bone, picture in paint()]
    rows.append(('face_glow', 'head', next(picture for name, _, picture in rows if name == 'Face')))
    build(tmp_path, rows)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('SPINE_ARTIST_SPINE_LICENSE', 'confirmed')
        edit.posed_still(tmp_path / 'reference', tmp_path / 'official', 'Idle_01', 0., 'rig.json')
        scene = Scene(tmp_path / 'reference', tmp_path / 'official')
    assert scene.lights == {'face_glow'}
    assert scene.pieces((), scene.everything)[0].slot == 'BG fx'
