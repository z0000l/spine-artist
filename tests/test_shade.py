"""Soft colour on a rig's own pages, on the small made-up scene: where it lands, what stays, what takes none."""
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from rigs import build
from rigs import paint as paint_
from spine_artist import edit, shade
from spine_artist.__main__ import main

pytestmark = pytest.mark.skipif(shutil.which('node') is None, reason='node is required for posing')


@pytest.fixture(scope='module')
def rigged(tmp_path_factory):
    root = tmp_path_factory.mktemp('shade')
    build(root, paint_())
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('SPINE_ARTIST_SPINE_LICENSE', 'confirmed')
        edit.posed_still(root / 'reference', root / 'official', 'Idle_01', 0., 'rig.json')
        yield root


def _spot(rigged, slot):
    """A soft round spot on the middle of what a slot shows, and all that slot shows."""
    scene = shade.Scene(rigged / 'reference', rigged / 'official')
    piece = next(p for p in scene.pieces((), scene.everything) if p.slot == slot)
    shown = piece.whole(piece.seen) > .5
    y, x = np.nonzero(shown)
    down, right = np.mgrid[:shown.shape[0], :shown.shape[1]]
    return np.clip(1.2 - np.hypot(down - y.mean(), right - x.mean()) / 30, 0, 1), shown


def _plan(folder, weight, bare=None, add=(-5, 12, 2), **more):
    folder.mkdir()
    Image.fromarray(np.uint16(weight * 65535)).save(folder / 'weight.png')
    lay = {'name': 'spot', 'weight': 'weight.png', 'add': list(add), **more}
    if bare is not None:
        Image.fromarray(np.uint8(bare) * 255).save(folder / 'bare.png')
        lay['bare'] = 'bare.png'
    (folder / 'lays.json').write_text(json.dumps({'lays': [lay]}))
    return folder / 'lays.json'


def _pages(rigged, out):
    return (np.asarray(Image.open(f / 'rig.png').convert('RGBA')).astype(int) for f in (rigged / 'reference', out))


def test_a_spot_lands_on_its_own_part_and_leaves_lines_and_alpha(rigged, tmp_path):
    weight, shown = _spot(rigged, 'Face')
    report = shade.shade(rigged / 'reference', rigged / 'official', _plan(tmp_path / 'plan', weight, shown), tmp_path / 'out')
    assert report['lays'] == [{'name': 'spot', 'slots': ['Face'], 'twice': []}]
    old, new = _pages(rigged, tmp_path / 'out')
    changed = (old != new).any(-1)
    assert 1000 < changed.sum() <= report['texels']
    assert (old[..., 3] == new[..., 3]).all()
    assert (new[changed][:, 0] - new[changed][:, 1] >= old[changed][:, 0] - old[changed][:, 1]).all()     # redder
    assert np.abs(old - new).max() < 40
    for name in ('rig.json', 'rig.atlas'):
        assert (tmp_path / 'out' / name).read_bytes() == (rigged / 'reference' / name).read_bytes()


def test_what_the_still_shows_is_what_was_asked(rigged, tmp_path, monkeypatch):
    monkeypatch.setenv('SPINE_ARTIST_SPINE_LICENSE', 'confirmed')
    weight, shown = _spot(rigged, 'Face')
    plan = _plan(tmp_path / 'plan', weight, shown)
    shade.shade(rigged / 'reference', rigged / 'official', plan, tmp_path / 'out', tmp_path / 'shown')
    edit.posed_still(tmp_path / 'out', tmp_path / 'still', 'Idle_01', 0., 'rig.json')
    old, new = (np.asarray(Image.open(f / 'still.png').convert('RGB')).astype(int) for f in (rigged / 'official', tmp_path / 'still'))
    assert (np.asarray(Image.open(tmp_path / 'shown/still.png').convert('RGB')) == new).all()
    assert json.loads((tmp_path / 'shown/posed.json').read_text()) == json.loads((tmp_path / 'still/posed.json').read_text())
    off = np.abs(old - new).max(-1)
    assert off[weight == 0].max() <= 1
    assert off[(weight == 1) & shown].min() >= 5


def test_the_dark_takes_none_and_cloth_needs_no_surface(rigged, tmp_path):
    weight, _ = _spot(rigged, 'Face')
    dark = shade.shade(rigged / 'reference', rigged / 'official', _plan(tmp_path / 'a', weight, dark=[98, 99]), tmp_path / 'one')
    cloth = shade.shade(rigged / 'reference', rigged / 'official', _plan(tmp_path / 'b', weight, add=(-9, 0, 0)), tmp_path / 'two')
    assert dark['texels'] == 0 and cloth['texels'] > 1000
    assert (tmp_path / 'one/rig.png').read_bytes() == (rigged / 'reference/rig.png').read_bytes()


def test_a_picture_two_parts_share_takes_none(rigged, tmp_path, monkeypatch):
    weight, shown = _spot(rigged, 'Face')
    monkeypatch.setattr(shade, '_twice', lambda *_: ['Other'])
    report = shade.shade(rigged / 'reference', rigged / 'official', _plan(tmp_path / 'plan', weight, shown), tmp_path / 'out')
    assert report['texels'] == 0 and report['lays'][0]['twice'] == ['Other']


def test_the_commands(rigged, tmp_path, capsys):
    weight, shown = _spot(rigged, 'Face')
    folders = [str(rigged / 'reference'), str(rigged / 'official')]
    assert main(['unlit', *folders, str(tmp_path / 'plain.png')]) == 0
    assert Image.open(tmp_path / 'plain.png').size == Image.open(rigged / 'official/still.png').size
    assert main(['shade', *folders, str(_plan(tmp_path / 'plan', weight, shown)), str(tmp_path / 'out')]) == 0
    capsys.readouterr()
    bad = _plan(tmp_path / 'bad', weight, at=[9999, 0])
    assert main(['shade', *folders, str(bad), str(tmp_path / 'none')]) == 1
    assert 'does not lie on the still' in capsys.readouterr().out
