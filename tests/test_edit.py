import numpy as np
from PIL import Image, ImageFilter

from spine_artist import cutout, edit


def _figure(w=64, h=96):
    im = np.zeros((h, w, 4), np.uint8)
    im[10:90, 16:48] = (200, 180, 160, 255)  # the body
    return im


def _official(tmp_path):
    d = tmp_path / 'official'
    d.mkdir()
    base = _figure()
    Image.fromarray(base).save(d / 'base.png')
    smile = base.copy()
    smile[20:24, 28:36, :3] = (40, 20, 20)  # an expression changes the mouth only
    Image.fromarray(smile).save(d / '01.png')
    closed = base.copy()
    closed[14:16, 24:40, :3] = (10, 10, 10)
    Image.fromarray(closed).save(d / '99.png')
    (d / 'renders.json').write_text('{"ground": %s}' % list(_key(base)))   # as `official` records it
    return d, base


def _key(base):
    return cutout.key_colour(base.astype(np.float32))


def _still(base):
    """The official picture on the key the still was laid on."""
    return edit._flat(base.astype(np.float32), _key(base))


def test_adopt_keeps_official_alpha_and_lays_the_faces_in(tmp_path):
    d, base = _official(tmp_path)
    still = _still(base)
    still[60:80, 16:48] = (30, 40, 150)  # the edit recolours the skirt
    Image.fromarray(np.uint8(np.rint(still))).save(tmp_path / 'edited.png')
    report = edit.adopt(d, tmp_path / 'edited.png', tmp_path / 'p')
    full = np.asarray(Image.open(tmp_path / 'p/full.png'))
    assert (full[..., 3] == base[..., 3]).all()
    assert tuple(full[70, 30, :3]) == (30, 40, 150)
    smile = np.asarray(Image.open(tmp_path / 'p/expressions/01.png'))
    assert tuple(smile[22, 30, :3]) == (40, 20, 20) and tuple(smile[70, 30, :3]) == (30, 40, 150)
    closed = np.asarray(Image.open(tmp_path / 'p/eyeclose.png'))
    assert tuple(closed[15, 30, :3]) == (10, 10, 10)
    assert report['expressions']['01'] > 0 and 0 < report['changed_share'] < 0.2


def test_adopt_refuses_a_picture_of_another_size(tmp_path):
    d, _ = _official(tmp_path)
    Image.new('RGB', (10, 10)).save(tmp_path / 'edited.png')
    try:
        edit.adopt(d, tmp_path / 'edited.png', tmp_path / 'p')
    except edit.EditError as e:
        assert 'official one 64x96' in str(e)
    else:
        raise AssertionError('no error')


# -- rigged skeletons (for example a whole room scene): a built skeleton stands in for a rig (skeleton, atlas and pages in one folder) ---------------

import json
import shutil

import pytest

from test_spine_artist import make_project
from spine_artist.build import build

needs_node = pytest.mark.skipif(shutil.which('node') is None, reason='node is required for posing')


def _rig(tmp_path):
    folder = make_project(tmp_path / 'p')
    build(folder, render=False)
    return folder / 'build'


@needs_node
def test_posed_still_is_the_figure_on_grey_and_remembers_its_pose(tmp_path):
    rig = _rig(tmp_path)
    info = edit.posed_still(rig, tmp_path / 'still', 'Idle_01', 0.)
    still = Image.open(tmp_path / 'still/still.png')
    assert still.mode == 'RGB' and list(still.size) == info['still']
    x0, y0, x1, y1 = info['box']
    assert still.size == (x1 - x0, y1 - y0)
    assert tuple(np.asarray(still)[0, 0]) == edit.GREY            # the corner is the grey the edit sees as background
    assert json.loads((tmp_path / 'still/posed.json').read_text())['animation'] == 'Idle_01'
    assert info['skeleton'] == 'test_spr.json' and info['pages']


@needs_node
def test_paint_back_recolours_the_pages_and_keeps_alpha_skeleton_and_atlas(tmp_path):
    rig = _rig(tmp_path)
    info = edit.posed_still(rig, tmp_path / 'still')
    still = np.asarray(Image.open(tmp_path / 'still/still.png'), np.uint8).copy()
    drawn = np.abs(still.astype(int) - edit.GREY).max(-1) > 6
    still[drawn] = (30, 40, 150)                                  # recolour everything the figure draws
    Image.fromarray(still).save(tmp_path / 'edited.png')
    report = edit.paint_back(rig, tmp_path / 'still', tmp_path / 'edited.png', tmp_path / 'out', fill=True)
    assert report['painted_attachments'] > 0 and report['pages'] == info['pages']
    blue_texels = 0
    for name in info['pages']:
        old = np.asarray(Image.open(rig / name).convert('RGBA'))
        new = np.asarray(Image.open(tmp_path / 'out' / name).convert('RGBA'))
        assert (new[..., 3] == old[..., 3]).all()                 # the official alpha stays
        blue_texels += int((((new[..., 2].astype(int) - new[..., 0].astype(int)) > 40) & (old[..., 3] > 200)).sum())
    assert blue_texels >= 0.5 * report['painted_texels'] > 0       # the colours came across (a pose shows part of the pages)
    for name in (info['skeleton'], info['atlas']):
        assert (tmp_path / 'out' / name).read_bytes() == (rig / name).read_bytes()


@needs_node
def test_a_repainted_figure_shows_nothing_of_what_it_was_and_untouched_pages_stay_byte_for_byte(tmp_path):
    rig = _rig(tmp_path)
    info = edit.posed_still(rig, tmp_path / 'still')
    was = np.asarray(Image.open(tmp_path / 'still/still.png').convert('RGB'), np.int16)
    drawn = np.abs(was - edit.GREY).max(-1) > 6
    still = was.copy()
    still[drawn] = (30, 40, 150)                                  # another outfit: nothing of the old colours is left
    Image.fromarray(np.uint8(still)).save(tmp_path / 'edited.png')
    report = edit.paint_back(rig, tmp_path / 'still', tmp_path / 'edited.png', tmp_path / 'out', fill=True)
    edit.posed_still(tmp_path / 'out', tmp_path / 'again')
    now = np.asarray(Image.open(tmp_path / 'again/still.png').convert('RGB'), np.int16)
    # no pixel of the figure is nearer what it showed than what the picture shows: no old line under the new paint,
    # no fringe of the old outline beside it
    to_new, to_old = np.abs(now - still).max(-1), np.abs(now - was).max(-1)
    # (the rig's body counts as its room and is not painted: the parts of the figure are what changed)
    figure = np.asarray(Image.fromarray(np.uint8(to_old > 0) * 255).filter(ImageFilter.MinFilter(3))) > 0
    assert figure.sum() > 1000 and not (figure & (to_old < to_new)).any()
    assert to_new[figure].mean() < 3
    assert report['filled'] > 0
    # and a picture changed in one corner leaves every texel that does not show there as it was
    corner = was.copy()
    ys, xs = np.nonzero(drawn)
    box = (ys < np.percentile(ys, 25)) & (xs < np.percentile(xs, 50))
    corner[ys[box], xs[box]] = (30, 40, 150)
    Image.fromarray(np.uint8(corner)).save(tmp_path / 'corner.png')
    edit.paint_back(rig, tmp_path / 'still', tmp_path / 'corner.png', tmp_path / 'out2', fill=False)
    same = total = 0
    for name in info['pages']:
        old = np.asarray(Image.open(rig / name).convert('RGBA'))
        new = np.asarray(Image.open(tmp_path / 'out2' / name).convert('RGBA'))
        same += int((old == new).all(-1).sum())
        total += old.shape[0] * old.shape[1]
    assert .3 * total < same < total


@needs_node
def test_paint_back_of_the_unedited_still_changes_nothing(tmp_path):
    rig = _rig(tmp_path)
    info = edit.posed_still(rig, tmp_path / 'still')
    report = edit.paint_back(rig, tmp_path / 'still', tmp_path / 'still/still.png', tmp_path / 'out')
    assert report['painted_attachments'] == 0
    for name in info['pages']:
        assert (tmp_path / 'out' / name).read_bytes() and (np.asarray(Image.open(rig / name).convert('RGBA')) == np.asarray(Image.open(tmp_path / 'out' / name).convert('RGBA'))).all()
    for name in info['pages']:
        old = np.asarray(Image.open(rig / name).convert('RGBA')).astype(int)
        new = np.asarray(Image.open(tmp_path / 'out' / name).convert('RGBA')).astype(int)
        solid = old[..., 3] >= 250                                 # edges blend with the grey
        assert np.abs(old - new)[solid].mean() < 1                 # rounding, and the few texels under overlapping edges


def test_adopt_keeps_expression_alpha_for_protruding_and_cleared_pixels(tmp_path):
    d, base = _official(tmp_path)
    key = _key(base)
    expr = np.asarray(Image.open(d / '01.png')).copy()
    expr[20:24, 52:56] = (200, 100, 100, 255)   # protruding detail outside base alpha
    expr[30:33, 52:55] = (*key, 255)            # protruding detail of the still's own ground colour
    expr[25:29, 28:36] = (0, 0, 0, 0)           # area opaque in base, transparent in expression
    Image.fromarray(expr).save(d / '01.png')
    still = _still(base)
    still[60:80, 16:48] = (30, 40, 150)
    Image.fromarray(np.uint8(np.rint(still))).save(tmp_path / 'edited.png')
    edit.adopt(d, tmp_path / 'edited.png', tmp_path / 'p')
    out = np.asarray(Image.open(tmp_path / 'p/expressions/01.png'))
    assert tuple(out[22, 54]) == (200, 100, 100, 255)
    assert tuple(out[31, 53]) == (*key, 255)
    assert (out[26:28, 30:34, 3] == 0).all()
    assert tuple(out[70, 30]) == (30, 40, 150, 255)


def test_adopt_takes_00_from_the_edit_and_requires_expressions(tmp_path):
    d, base = _official(tmp_path)
    Image.new('RGBA', base.shape[1::-1], (255, 0, 0, 255)).save(d / '00.png')
    still = np.uint8(np.rint(_still(base)))
    Image.fromarray(still).save(tmp_path / 'edited.png')
    report = edit.adopt(d, tmp_path / 'edited.png', tmp_path / 'p1')
    assert '00' not in report['expressions']
    # the base pose does not show 01 here: it keeps its own face, that of the edited picture
    assert (tmp_path / 'p1/expressions/00.png').read_bytes() == (tmp_path / 'p1/full.png').read_bytes()

    edited_changed = still.copy()
    edited_changed[60:80, 16:48] = (30, 40, 150)
    Image.fromarray(edited_changed).save(tmp_path / 'edited_changed.png')

    (d / '01.png').unlink()
    with pytest.raises(edit.EditError, match='no numbered expressions'):
        edit.adopt(d, tmp_path / 'edited_changed.png', tmp_path / 'p2')
    assert not (tmp_path / 'p2/full.png').exists()

    (tmp_path / 'sub').mkdir()
    d2, _ = _official(tmp_path / 'sub')
    (d2 / '99.png').unlink()
    # a rig without a closed face keeps its eyes open in the blink
    edit.adopt(d2, tmp_path / 'edited_changed.png', tmp_path / 'p3')
    assert (tmp_path / 'p3/eyeclose.png').read_bytes() == (tmp_path / 'p3/full.png').read_bytes()


def _stopped(capsys, *argv):
    from spine_artist.__main__ import main

    assert main(list(argv)) == 1
    return ' '.join(json.loads(capsys.readouterr().out)['errors'])


def test_adopt_refuses_a_still_that_records_no_key(tmp_path, capsys):
    d, base = _official(tmp_path)
    edited = tmp_path / 'edited.png'
    Image.fromarray(np.uint8(np.rint(_still(base)))).save(edited)
    (d / 'renders.json').unlink()
    with pytest.raises(edit.EditError, match='records no key colour'):
        edit.adopt(d, edited, tmp_path / 'p1')
    assert 'records no key colour' in _stopped(capsys, 'adopt', str(d), str(edited), str(tmp_path / 'p2'))
    assert not (tmp_path / 'p1/full.png').exists()


@needs_node
def test_official_pose_without_kept_attachments_reports_json_error(tmp_path, capsys):
    rig = _rig(tmp_path)
    skel_path = rig / 'test_spr.json'
    skel = json.loads(skel_path.read_text())
    slots = skel['animations']['01'].setdefault('slots', {})
    for slot in ('body', 'face', 'bangs'):
        slots[slot] = {'attachment': [{'time': 0}]}
    skel_path.write_text(json.dumps(skel))
    assert 'shows nothing to render' in _stopped(capsys, 'official', str(rig), 'test_spr', str(tmp_path / 'out'))


@needs_node
def test_official_lays_the_still_on_a_key_the_portrait_shows_none_of(tmp_path):
    rig = _rig(tmp_path)
    info = edit.official(rig, 'test_spr', tmp_path / 'out')
    base = np.asarray(Image.open(tmp_path / 'out/base.png').convert('RGBA'), np.float32)
    still = np.asarray(Image.open(tmp_path / 'out/still.png'), np.float32)
    assert tuple(info['ground']) == cutout.key_colour(base) and tuple(still[0, 0]) == tuple(info['ground'])
    assert edit.still_ground(tmp_path / 'out') == cutout.key_colour(base)
    assert not cutout.changed_mask(base, still, info['ground']).any()


def test_the_ground_of_a_still_is_the_key_it_records_and_only_that(tmp_path):
    assert edit.still_ground(tmp_path) is None
    (tmp_path / 'renders.json').write_text(json.dumps({'still': [4, 4]}))
    assert edit.still_ground(tmp_path) is None
    (tmp_path / 'renders.json').write_text(json.dumps({'ground': [128, 128, 128]}))
    assert edit.still_ground(tmp_path) is None
    (tmp_path / 'renders.json').write_text(json.dumps({'ground': [0, 177, 64]}))
    assert edit.still_ground(tmp_path) == (0, 177, 64)
    (tmp_path / 'renders.json').write_text('not json')
    assert edit.still_ground(tmp_path) is None


def test_posed_folder_without_a_skeleton_is_refused(tmp_path):
    with pytest.raises(edit.EditError):
        edit.posed_still(tmp_path, tmp_path / 'out')


@needs_node
@pytest.mark.parametrize('bad_page', ['../escape.png', '/tmp/escape.png', r'..\escape.png', 'a\x00b.png', 'C:escape.png'])
def test_posed_rejects_unsafe_page_names(tmp_path, capsys, bad_page):
    rig = _rig(tmp_path)
    edit.posed_still(rig, tmp_path / 'still')
    sentinel = rig.parent / 'escape.png'
    Image.new('RGBA', (64, 64), (255, 0, 0, 255)).save(sentinel)
    before = sentinel.read_bytes()
    atlas_path = rig / 'test_spr.atlas'
    atlas_path.write_text(atlas_path.read_text().replace('test_spr.png', bad_page))
    with pytest.raises(edit.EditError):
        edit.posed_still(rig, tmp_path / 'still2')
    assert _stopped(capsys, 'posed-still', str(rig), str(tmp_path / 'still3'))
    assert _stopped(capsys, 'paint-back', str(rig), str(tmp_path / 'still'),
                    str(tmp_path / 'still/still.png'), str(rig / 'out'))
    assert sentinel.read_bytes() == before


@needs_node
def test_posed_supports_subdirectory_and_extensionless_page_names(tmp_path):
    rig = _rig(tmp_path)
    (rig / 'pages').mkdir()
    (rig / 'test_spr.png').rename(rig / 'pages/tex')
    atlas_path = rig / 'test_spr.atlas'
    atlas_path.write_text(atlas_path.read_text().replace('test_spr.png', 'pages/tex'))
    info = edit.posed_still(rig, tmp_path / 'still')
    assert info['pages'] == ['pages/tex']
    still = np.asarray(Image.open(tmp_path / 'still/still.png'), np.uint8).copy()
    drawn = np.abs(still.astype(int) - edit.GREY).max(-1) > 6
    still[drawn] = (30, 40, 150)
    Image.fromarray(still).save(tmp_path / 'edited.png')
    report = edit.paint_back(rig, tmp_path / 'still', tmp_path / 'edited.png', tmp_path / 'out')
    assert report['painted_attachments'] > 0 and (tmp_path / 'out/pages/tex').is_file()


@needs_node
def test_paint_back_allows_in_place_output(tmp_path):
    rig = _rig(tmp_path)
    edit.posed_still(rig, tmp_path / 'still')
    report = edit.paint_back(rig, tmp_path / 'still', tmp_path / 'still/still.png', rig)
    assert report['skeleton'] == 'test_spr.json'


@needs_node
def test_posed_cli_reports_errors_as_json(tmp_path, capsys):
    rig = _rig(tmp_path)
    not_a_dir = tmp_path / 'file.txt'
    not_a_dir.write_text('x')
    assert 'not a folder' in _stopped(capsys, 'posed-still', str(not_a_dir), str(tmp_path / 's1'))
    assert 'invalid pose time' in _stopped(capsys, 'posed-still', str(rig), str(tmp_path / 's2'), '--time', '-1')
    assert 'invalid skeleton name' in _stopped(capsys, 'posed-still', str(rig), str(tmp_path / 's3'),
                                              '--skeleton', '../bad.json')

    still_dir = tmp_path / 'still'
    edit.posed_still(rig, still_dir)
    assert 'posed.json' in _stopped(capsys, 'paint-back', str(rig), str(tmp_path / 'missing'),
                                    str(still_dir / 'still.png'), str(tmp_path / 'o1'))
    (still_dir / 'posed.json').write_text('{')
    assert 'posed.json' in _stopped(capsys, 'paint-back', str(rig), str(still_dir),
                                    str(still_dir / 'still.png'), str(tmp_path / 'o2'))
    (still_dir / 'posed.json').write_text(json.dumps({'skeleton': None, 'animation': None, 'time': 0,
                                                      'box': [0, 0, 1, 1], 'size': [1, 1]}))
    assert 'invalid posed metadata' in _stopped(capsys, 'paint-back', str(rig), str(still_dir),
                                              str(still_dir / 'still.png'), str(tmp_path / 'o3'))

    edit.posed_still(rig, still_dir)
    corrupt = tmp_path / 'corrupt.png'
    corrupt.write_text('not an image')
    assert 'cannot read' in _stopped(capsys, 'paint-back', str(rig), str(still_dir),
                                    str(corrupt), str(tmp_path / 'o4'))

    with Image.open(rig / 'test_spr.png') as im:
        im.resize((im.width, max(1, im.height // 2))).save(rig / 'test_spr.png')
    assert 'aspect ratio' in _stopped(capsys, 'posed-still', str(rig), str(tmp_path / 's4'))
    (rig / 'test_spr.png').write_text('not an image')
    assert 'cannot read' in _stopped(capsys, 'posed-still', str(rig), str(tmp_path / 's5'))


def test_adopt_makes_the_key_transparent_and_the_figure_opaque(tmp_path):
    d, base = _official(tmp_path)
    still = _still(base)
    still[10:90, 12:52] = (240, 240, 240)                     # a wider, white body on the key
    Image.fromarray(np.uint8(np.rint(still))).save(tmp_path / 'edited.png')
    report = edit.adopt(d, tmp_path / 'edited.png', tmp_path / 'p')
    full = np.asarray(Image.open(tmp_path / 'p/full.png'))
    assert (full[10:90, 12:52, 3] == 255).all() and tuple(full[50, 14, :3]) == (240, 240, 240)
    assert full[0:8, 0:8, 3].max() == 0 and full[50, 56:64, 3].max() == 0
    assert report['changed_share'] > 0
