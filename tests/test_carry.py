"""What an edit leaves to the official portrait: the face group (blink and expressions with the official keys), a
pulsing glow, and the exact frame of the official render."""
import copy
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from spine_artist import build as build_module, edit, instruments, official as official_parts, project as proj, runtime
from spine_artist.build import build
from spine_artist.composite import compose
from spine_artist.reference import load_reference
from test_spine_artist import W, H, _layer, make_project, needs_node

pytestmark = needs_node


BANGS = (170, 140, 225)


def _reference(folder, locks=()):
    """A synthetic official portrait: a glow below the body (its colour keyed in Idle_01), the face, the eye-close
    patch and bangs drawn over the face. `locks`: more hair, as (layer, box) each."""
    make_project(folder / 'src')
    for name, box in locks:
        with Image.open(folder / 'src' / 'layers' / f'{name}.png') as layer:
            layer = layer.convert('RGBA')
        ImageDraw.Draw(layer).rectangle(box, fill=(*BANGS, 255))
        layer.save(folder / 'src' / 'layers' / f'{name}.png')
    glow = _layer()
    ImageDraw.Draw(glow).rectangle((260, 300, 330, 420), fill=(255, 220, 120, 255))
    glow.save(folder / 'src' / 'layers' / 'glow.png')
    data = proj.load(folder / 'src')
    data['layers'].insert(1, {'id': 'glow', 'file': 'layers/glow.png', 'role': 'prop'})
    proj.save(folder / 'src', data)
    build(folder / 'src', render=False)
    out = folder / 'src' / 'build'
    skeleton = json.loads((out / 'test_spr.json').read_text())
    pulse = [{'color': 'ffffff6b'}, {'time': 1.67, 'color': 'ffffffff'}, {'time': 3.33, 'color': 'ffffff6b'}]
    skeleton['animations']['Idle_01'].setdefault('slots', {})['glow'] = {'rgba': pulse}
    (out / 'test_spr.json').write_text(json.dumps(skeleton), encoding='utf-8')
    return out


def _official(tmp_path, locks=()):
    reference = _reference(tmp_path / 'official', locks)
    official = tmp_path / 'render'
    info = edit.official(reference, 'test_spr', official)
    return reference, official, info


def _masks(official):
    """Where the figure's lower body, the face group and the glow are in the render."""
    base = np.asarray(Image.open(official / 'base.png'))
    glow = (base != np.asarray(Image.open(official / 'without-glow.png'))).any(-1)
    face = np.asarray(Image.open(official / 'face-cover.png')) > 0
    rows = np.arange(base.shape[0])[:, None] * np.ones((1, base.shape[1]), int)
    skirt = (base[..., 3] > 0) & ~glow & (rows > .8 * base.shape[0]) & (rows < .9 * base.shape[0])
    return base, skirt, face, glow


def _edited(official, tmp_path, *, face=False, glow=False):
    """The still with the skirt recoloured, and, on request, the face or the glow's pixels repainted."""
    _, skirt, cover, glow_at = _masks(official)
    still = np.asarray(Image.open(official / 'still.png').convert('RGB'), np.float32).copy()
    still[skirt] = (30, 40, 150)
    if face:
        still[cover] = (250, 10, 10)
    if glow:
        still[glow_at] = (10, 250, 250)
    Image.fromarray(np.uint8(np.rint(still))).save(tmp_path / 'edited.png')


def _build(official, tmp_path, reference, over=None, drawn=None, tint=None, one_face=None):
    project = tmp_path / 'p'
    edit.adopt(official, tmp_path / 'edited.png', project, over, drawn, tint, one_face)
    proj.save(project, {'format': proj.FORMAT, 'name': 'test_spr',
                        'target': {'core': 'test_spr', 'reference': str(reference), 'fit': 'face'}})
    build(project, render=False)
    return project, json.loads((project / 'build' / 'test_spr.json').read_text())


def _moved(attachment, x, y):
    """A copy of a mesh that hangs from its slot's bone, moved (y up)."""
    return {**copy.deepcopy(attachment), 'vertices': [v + (y if n % 2 else x) for n, v in enumerate(attachment['vertices'])]}


def _flat(image, ground):
    a = np.asarray(image.convert('RGBA'), np.float32)
    share = a[..., 3:] / 255
    return a[..., :3] * share + np.float32(ground) * (1 - share)


def _wrong(reference, official, tmp_path, project, name):
    """The share of the still where the built portrait shows neither what the official expression changes nor the edit."""
    info = json.loads((official / 'renders.json').read_text())
    made = [_drawn(load_reference(folder, 'test_spr'), info, name) for folder in (reference, project / 'build')]
    theirs, ours = (_flat(image, info['ground']) for image in made)
    base = _flat(Image.open(official / 'base.png'), info['ground'])
    edited = np.asarray(Image.open(tmp_path / 'edited.png').convert('RGB'), np.float32)
    wanted = np.where((np.abs(theirs - base).max(-1) > 4)[..., None], theirs, edited)
    return float((np.abs(wanted - ours).max(-1) > 48).mean())


def _drawn(ref, info, name):
    pose = ref.poses[name]
    return compose(pose, ref.pages, density=info['density'] / pose.get('textureDensity', 1.), frame=tuple(info['frame']),
                   inverse=False).image


def test_an_expression_that_shows_parts_of_another_density_is_as_large_as_the_base_pose(tmp_path):
    reference = _reference(tmp_path / 'official')
    path = reference / 'test_spr.json'
    skeleton = json.loads(path.read_text())
    slots, skin = skeleton['slots'], skeleton['skins'][0]['attachments']
    at = [s['name'] for s in slots].index('body')
    slots.insert(at + 1, {'name': 'coat', 'bone': slots[at]['bone']})
    (name, body), = skin['body'].items()
    skin['coat'] = {'coat': {**body, 'path': name, 'vertices': [.99 * v for v in body['vertices']]}}
    shown = skeleton['animations']['02'].setdefault('slots', {})
    shown |= {'body': {'attachment': [{'name': None}]}, 'coat': {'attachment': [{'name': 'coat'}]}}
    path.write_text(json.dumps(skeleton), encoding='utf-8')
    official = tmp_path / 'render'
    info = edit.official(reference, 'test_spr', official)
    assert info['poses']['02'] == info['poses']['base']
    _edited(official, tmp_path)
    _build(official, tmp_path, reference)


@pytest.mark.parametrize('scene', ('without a picture', 'beside the halo', 'behind the halo'))
def test_the_halo_lies_behind_the_head_whatever_is_drawn_before_it(tmp_path, scene):
    reference = _reference(tmp_path / 'official')
    path = reference / 'test_spr.json'
    skeleton = json.loads(path.read_text())
    slots, skin = skeleton['slots'], skeleton['skins'][0]['attachments']
    skin['halo'] = {name: _moved(halo, 0, -45) for name, halo in skin['halo'].items()}
    slots.insert(0, {'name': 'scene', 'bone': next(s['bone'] for s in slots if s['name'] == 'glow'), 'attachment': 'scene'})
    if scene != 'without a picture':
        (name, glow), = skin['glow'].items()
        place = (-45, 260) if scene == 'behind the halo' else (-150, -30)
        skin['scene'] = {'scene': {**_moved(glow, *place), 'path': name}}
    path.write_text(json.dumps(skeleton), encoding='utf-8')
    official = tmp_path / 'render'
    edit.official(reference, 'test_spr', official)
    _edited(official, tmp_path)
    project, built = _build(official, tmp_path, reference)
    order = [s['name'] for s in built['slots']]
    assert (order.index('halo') < order.index('body')) is (scene != 'behind the halo')
    for name in ('01', '02'):
        assert _wrong(reference, official, tmp_path, project, name) < .002, name


def test_official_works_out_the_face_group_and_the_glow(tmp_path):
    _, official, info = _official(tmp_path)
    carry = info['carry']
    assert carry['face']['slots'] == ['face', 'eyeclose', 'bangs']       # the expression slots, then what overlaps them
    assert carry['glow']['slots'] == ['glow']                           # keyed in Idle_01, below the face, no halo
    base = np.asarray(Image.open(official / 'base.png'))
    without = np.asarray(Image.open(official / 'without-face.png'))
    cover = np.asarray(Image.open(official / 'face-cover.png')) > 0
    assert cover.any() and (base != without).any(-1)[~cover].sum() == 0    # only the group's pixels differ
    glow_at = _masks(official)[3]
    assert glow_at.any() and not (glow_at & cover).any() and glow_at.sum() < .1 * glow_at.size


def test_the_eyes_the_blink_alone_closes_belong_to_the_face(tmp_path):
    reference = _reference(tmp_path / 'official')
    skeleton = json.loads((reference / 'test_spr.json').read_text())
    lids = {**next(s for s in skeleton['slots'] if s['name'] == 'eyeclose'), 'name': 'lids'}
    skeleton['slots'].insert([s['name'] for s in skeleton['slots']].index('face') + 1, lids)
    skeleton['skins'][0]['attachments']['lids'] = skeleton['skins'][0]['attachments']['eyeclose']
    keys = skeleton['animations']['Eye_Close_01']['slots']               # no expression shows the slot, 99 has its own
    keys['lids'] = keys.pop('eyeclose')
    (reference / 'test_spr.json').write_text(json.dumps(skeleton), encoding='utf-8')
    official = tmp_path / 'render'
    assert edit.official(reference, 'test_spr', official)['carry']['face']['slots'] == ['face', 'lids', 'eyeclose', 'bangs']
    _edited(official, tmp_path)
    built = _build(official, tmp_path, reference)[1]
    assert built['animations']['Eye_Close_01'] == skeleton['animations']['Eye_Close_01']
    assert built['skins'][0]['attachments']['lids'].keys() == {'eyeclose'}


def test_a_face_the_edit_left_is_carried_with_the_official_keys_and_the_exact_frame(tmp_path):
    reference, official, info = _official(tmp_path)
    _edited(official, tmp_path)
    project, skeleton = _build(official, tmp_path, reference)
    assert not (project / 'expressions').exists() and not (project / 'eyeclose.png').exists()
    plan = json.loads((project / 'official.json').read_text())
    left, _, _, top = info['frame']
    assert plan['face'] == ['face', 'eyeclose', 'bangs']
    assert np.allclose(plan['frame']['origin'], [-left, top]) and plan['frame']['scale'] == pytest.approx(1)
    data = json.loads((project / 'build' / 'manifest.json').read_text())['controls']
    assert np.allclose(data['frame']['origin'], [-left, top])             # not the fitted frame
    official_skeleton = json.loads((reference / 'test_spr.json').read_text())
    slots = [s['name'] for s in skeleton['slots']]
    assert slots[-3:] == ['face', 'eyeclose', 'bangs']                   # above the body, in the official order
    for name in ('00', '01', '02', '99', 'Eye_Close_01'):
        assert skeleton['animations'][name] == official_skeleton['animations'][name], name
    bone = next(b for b in skeleton['bones'] if b['name'] == next(s['bone'] for s in skeleton['slots'] if s['name'] == 'face'))
    assert bone['parent'] == 'body'                                     # rides the body's idle


def test_the_carried_face_goes_on_the_larger_page_too(tmp_path, monkeypatch):
    reference, official, _ = _official(tmp_path)
    _edited(official, tmp_path)
    _, plain = _build(official, tmp_path, reference)
    monkeypatch.setattr(build_module, '_page_sizes', lambda pack, raw: [(260, 260), (1024, 1024)])
    project, skeleton = _build(official, tmp_path, reference)
    atlas = (project / 'build' / 'test_spr.atlas').read_text()
    assert 'size: 1024, 1024' in atlas and Image.open(project / 'build' / 'test_spr.png').size == (1024, 1024)
    assert [s['name'] for s in skeleton['slots']] == [s['name'] for s in plain['slots']]      # cut for 260, whole again
    assert build(project)['instruments']['round_trip']['max'] <= 2


def test_the_carried_frame_follows_an_atlas_not_drawn_one_texel_per_world_unit(tmp_path):
    reference = _reference(tmp_path / 'official')
    skeleton = json.loads((reference / 'test_spr.json').read_text())
    root = next(b for b in skeleton['bones'] if 'parent' not in b)
    root['scaleX'] = root['scaleY'] = 1.25                             # 0.8 texels per world unit
    (reference / 'test_spr.json').write_text(json.dumps(skeleton), encoding='utf-8')
    official = tmp_path / 'render'
    info = edit.official(reference, 'test_spr', official)
    k = info['density']
    assert k == pytest.approx(.8, rel=1e-3)
    _edited(official, tmp_path)
    edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p')
    plan = json.loads((tmp_path / 'p' / 'official.json').read_text())
    left, _, _, top = info['frame']
    assert np.allclose(plan['frame']['origin'], [-left * k, top * k]) and plan['frame']['scale'] == pytest.approx(1 / k)
    # a record from before the density was kept still gets the render's scale, from its width
    del info['density']
    (official / 'renders.json').write_text(json.dumps(info), encoding='utf-8')
    edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'q')
    old = json.loads((tmp_path / 'q' / 'official.json').read_text())['frame']
    assert old['scale'] == pytest.approx(1 / k, rel=2e-3)


def test_a_face_the_edit_changed_keeps_the_builds_own_patches(tmp_path):
    reference, official, _ = _official(tmp_path)
    _edited(official, tmp_path, face=True)
    project, skeleton = _build(official, tmp_path, reference)
    plan = json.loads((project / 'official.json').read_text())
    assert 'face' not in plan and 'frame' in plan                       # the frame is exact all the same
    assert (project / 'expressions' / '01.png').is_file() and (project / 'eyeclose.png').is_file()
    assert 'Eye_Close_01' in skeleton['animations']
    assert skeleton['animations']['Eye_Close_01'] != json.loads(
        (reference / 'test_spr.json').read_text())['animations']['Eye_Close_01']


def test_adopt_lays_the_official_render_without_the_group_where_it_covers(tmp_path):
    _, official, _ = _official(tmp_path)
    _edited(official, tmp_path)
    edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p')
    full = np.asarray(Image.open(tmp_path / 'p' / 'full.png'))
    without = np.asarray(Image.open(official / 'without-face.png'))
    cover = np.asarray(Image.open(official / 'face-cover.png')) > 0
    assert (full[cover] == without[cover]).all()
    skirt = _masks(official)[1]
    assert (full[skirt][:, :3] == (30, 40, 150)).all()                  # the edit stays elsewhere


def test_the_glow_pulses_above_the_body_with_its_keys(tmp_path):
    reference, official, _ = _official(tmp_path)
    _edited(official, tmp_path)
    project, skeleton = _build(official, tmp_path, reference)
    official_skeleton = json.loads((reference / 'test_spr.json').read_text())
    assert skeleton['animations']['Idle_01']['slots']['glow'] == official_skeleton['animations']['Idle_01']['slots']['glow']
    slots = [s['name'] for s in skeleton['slots']]
    assert slots.index('glow') > max(i for i, n in enumerate(slots) if n.startswith('body'))
    glow_bone = next(s['bone'] for s in skeleton['slots'] if s['name'] == 'glow')
    assert next(b for b in skeleton['bones'] if b['name'] == glow_bone)['parent'] == 'body'
    show = np.asarray(Image.open(project / 'glow-show.png'))
    glow_at = _masks(official)[3]
    assert (show[glow_at] == 255).all()                                 # nothing above the glow, nothing changed there
    assert (show[_masks(official)[1]] == 0).all()                       # the edited skirt hides it
    full = np.asarray(Image.open(project / 'full.png'))
    assert (full[glow_at][:, 3] == 0).all()                            # the body no longer holds the glow


def test_a_glow_the_edit_repainted_is_not_carried(tmp_path):
    reference, official, _ = _official(tmp_path)
    _edited(official, tmp_path, glow=True)
    project, skeleton = _build(official, tmp_path, reference)
    plan = json.loads((project / 'official.json').read_text())
    assert 'glow' not in plan
    assert 'glow' not in [s['name'] for s in skeleton['slots']]
    assert 'glow' not in (skeleton['animations']['Idle_01'].get('slots') or {})


def test_official_draws_each_slot_alone_and_whole(tmp_path):
    _, official, info = _official(tmp_path)
    layers = [Image.open(official / name).convert('RGBA') for name in info['layers']]
    assert len(layers) > 2 and all(layer.size == tuple(info['still']) for layer in layers)
    laid = layers[0]
    for layer in layers[1:]:
        laid = Image.alpha_composite(laid, layer)
    base = np.asarray(Image.open(official / 'base.png').convert('RGBA'), int)
    assert np.abs(np.asarray(laid, int) - base).max() <= 2                 # together, in order, they are the picture
    whole = [np.asarray(layer)[..., 3] > 0 for layer in layers]
    assert sum(int(alpha.sum()) for alpha in whole) > int((base[..., 3] > 0).sum())   # also what a higher slot hides


def _laid_over(official, tmp_path):
    """The still with a red bar drawn from beside the face over its lower half (an arm), and the mask of the bar."""
    cover = _masks(official)[2]
    still = np.asarray(Image.open(official / 'still.png').convert('RGB')).copy()
    ys, xs = np.nonzero(cover)
    bar = np.zeros(cover.shape, bool)
    bar[(ys.min() + ys.max()) // 2:ys.max() + 9, max(0, xs.min() - 25):(xs.min() + xs.max()) // 2] = True
    still[bar] = (200, 30, 40)
    Image.fromarray(still).save(tmp_path / 'edited.png')
    Image.fromarray(np.uint8(bar) * 255).save(tmp_path / 'over.png')
    return bar, cover


def test_what_an_edit_laid_over_the_face_goes_above_the_official_face(tmp_path):
    _, official, _ = _official(tmp_path)
    bar, cover = _laid_over(official, tmp_path)
    report = edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p', tmp_path / 'over.png')
    assert report['carried']['face'] == 0                               # beside the bar the face is as it was
    full = np.asarray(Image.open(tmp_path / 'p' / 'full.png'))
    without = np.asarray(Image.open(official / 'without-face.png'))
    assert (full[cover & ~bar] == without[cover & ~bar]).all()
    assert (full[bar] == (200, 30, 40, 255)).all()
    front = np.asarray(Image.open(tmp_path / 'p' / 'front.png'))
    assert (front[bar & cover] == (200, 30, 40, 255)).all() and not front[~(bar & cover)].any()
    # without the mask the bar counts as a changed face, and nothing of the last run stays
    report = edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p')
    assert 'face' not in report['carried'] and not (tmp_path / 'p' / 'front.png').exists()


def test_every_expression_shows_what_was_laid_over_the_face(tmp_path):
    reference, official, info = _official(tmp_path)
    bar, cover = _laid_over(official, tmp_path)
    project, skeleton = _build(official, tmp_path, reference, over=tmp_path / 'over.png')
    slots = [s['name'] for s in skeleton['slots']]
    assert slots[-4:] == ['face', 'eyeclose', 'bangs', 'front']
    body = next(s['bone'] for s in skeleton['slots'] if s['name'] == 'body')
    assert next(s['bone'] for s in skeleton['slots'] if s['name'] == 'front') == body
    assert not any('front' in (a.get('slots') or {}) for a in skeleton['animations'].values())
    again = edit.official(project / 'build', 'test_spr', tmp_path / 'again')
    assert set(again['poses']) == set(info['poses'])
    dx, dy = (round(again['frame'][0] - info['frame'][0]), round(info['frame'][3] - again['frame'][3]))
    for pose in info['poses']:
        got = np.asarray(Image.open(tmp_path / 'again' / f'{pose}.png'), np.float32)
        was = np.asarray(Image.open(official / f'{pose}.png'), np.float32)
        inside = np.zeros(bar.shape, bool)
        inside[3:-3, 3:-3] = True
        for shift in range(1, 4):                                       # away from the bar's own soft edge
            for axis in (0, 1):
                inside &= np.roll(bar & cover, shift, axis) & np.roll(bar & cover, -shift, axis)
        ys, xs = np.nonzero(inside)
        assert np.abs(got[ys - dy, xs - dx, :3] - (200, 30, 40)).max() <= 3, pose
        kept = cover & ~bar
        for shift in range(1, 4):
            for axis in (0, 1):
                kept &= np.roll(cover & ~bar, shift, axis) & np.roll(cover & ~bar, -shift, axis)
        ys, xs = np.nonzero(kept)
        assert np.abs(got[ys - dy, xs - dx] - was[ys, xs]).mean() < 3, pose


def _recoloured(official, tmp_path):
    """The still with its bangs in another colour, which their mask and a table say; the mask."""
    base = np.asarray(Image.open(official / 'base.png'))
    bangs = (np.abs(base[..., :3].astype(int) - BANGS).max(-1) < 3) & (base[..., 3] > 250)
    table = [[i // 4, i // 2, i // 3] for i in range(256)]
    Image.fromarray(np.uint8(bangs) * 255).save(tmp_path / 'tint-mask.png')
    (tmp_path / 'table.json').write_text(json.dumps(table), encoding='utf-8')
    still = np.asarray(Image.open(official / 'still.png').convert('RGB')).copy()
    still[bangs] = table[round(float(np.dot(BANGS, official_parts.LUMA)))]
    Image.fromarray(still).save(tmp_path / 'edited.png')
    return bangs, [(tmp_path / 'tint-mask.png', tmp_path / 'table.json')]


def _inner(mask, r=2):
    for shift in range(1, r + 1):
        for axis in (0, 1):
            mask = mask & np.roll(mask, shift, axis) & np.roll(mask, -shift, axis)
    return mask


def test_hair_before_the_face_is_recoloured_in_every_expression(tmp_path, monkeypatch):
    # a lock before an eye, and one on the body that expression 02 draws a part of
    reference, official, info = _official(tmp_path, [('bangs', (176, 100, 188, 170)), ('body', (195, 100, 205, 168)),
                                                     ('face_02', (195, 145, 205, 165))])
    bangs, tint = _recoloured(official, tmp_path)
    cover = _masks(official)[2]
    without = np.asarray(Image.open(official / 'without-face.png'), int)
    under = cover & bangs & (np.abs(without[..., :3] - BANGS).max(-1) < 3)
    assert under.sum() > 100                                            # hair the group covers and leaves to the body
    seen, carry = [], official_parts.carry

    def carried(*args, **more):
        seen.append(carry(*args, **more))
        return seen[-1]

    monkeypatch.setattr(official_parts, 'carry', carried)
    Image.open(official / 'still.png').save(tmp_path / 'edited.png')
    project, _ = _build(official, tmp_path, reference)
    assert 'tint' not in json.loads((project / 'official.json').read_text())
    _recoloured(official, tmp_path)
    project, _ = _build(official, tmp_path, reference, tint=tint)
    assert json.loads((project / 'adopt_report.json').read_text())['carried']['face'] == 0   # recoloured, it is as it was
    light = round(float(np.dot(BANGS, official_parts.LUMA)))
    new = np.array([light // 4, light // 2, light // 3])
    again = edit.official(project / 'build', 'test_spr', tmp_path / 'again')
    assert set(again['poses']) == set(info['poses']) and '99' in info['poses']
    dx, dy = (round(again['frame'][0] - info['frame'][0]), round(info['frame'][3] - again['frame'][3]))
    for pose in info['poses']:
        got = np.asarray(Image.open(tmp_path / 'again' / f'{pose}.png'), np.float32)
        was = np.asarray(Image.open(official / f'{pose}.png'), np.float32)
        ys, xs = np.nonzero(_inner(bangs))
        assert len(ys) > 200 and np.abs(got[ys - dy, xs - dx, :3] - new).max() <= 3, pose
        ys, xs = np.nonzero(_inner(cover & ~bangs))
        assert np.abs(got[ys - dy, xs - dx] - was[ys, xs]).mean() < 3, pose

    # only the pictures that show hair changed: what the lock hides of the eye under it keeps its colours
    before, after = (c.crops for c in seen if c and 'bangs' in c.crops)
    assert before.keys() == after.keys() and len(before) > 3
    pictures = {n: [np.asarray(c[n][0], int) for c in (before, after)] for n in before}
    changed = [n for n, (a, b) in pictures.items() if np.abs(a - b)[a[..., 3] > 0].max() > 3]
    assert 'bangs' in changed and len(changed) == 2 and '02' in ''.join(changed)

    # adopted again without it, nothing of it stays
    edit.adopt(official, official / 'still.png', project)
    assert not list(project.glob('tint-*')) and 'tint' not in json.loads((project / 'official.json').read_text())


def test_hair_recoloured_twice_shows_the_second_colour(tmp_path):
    reference, official, info = _official(tmp_path)
    bangs, [first] = _recoloured(official, tmp_path)
    second = tmp_path / 'second.json'                                       # by the lightness the first left it with
    second.write_text(json.dumps([[255 - i, i, 200] for i in range(256)]), encoding='utf-8')
    still = np.asarray(Image.open(tmp_path / 'edited.png').convert('RGB')).copy()
    light = round(float(np.dot(still[bangs][0].astype(float), official_parts.LUMA)))
    still[bangs] = (255 - light, light, 200)
    Image.fromarray(still).save(tmp_path / 'edited.png')
    project, _ = _build(official, tmp_path, reference, tint=[first, (first[0], second)])
    assert json.loads((project / 'adopt_report.json').read_text())['carried']['face'] == 0
    again = edit.official(project / 'build', 'test_spr', tmp_path / 'again')
    dx, dy = (round(again['frame'][0] - info['frame'][0]), round(info['frame'][3] - again['frame'][3]))
    ys, xs = np.nonzero(_inner(bangs))
    for pose in info['poses']:
        got = np.asarray(Image.open(tmp_path / 'again' / f'{pose}.png'), np.float32)
        assert np.abs(got[ys - dy, xs - dx, :3] - (255 - light, light, 200)).max() <= 4, pose


def test_a_face_that_is_not_carried_shows_the_new_hair_in_its_own_pictures(tmp_path):
    _, official, _ = _official(tmp_path)
    bangs, tint = _recoloured(official, tmp_path)
    still = np.asarray(Image.open(tmp_path / 'edited.png')).copy()
    rows = np.arange(still.shape[0])[:, None] // 12 % 2 * np.ones(bangs.shape, int)
    cover = _masks(official)[2] & ~bangs
    still[cover & (rows == 0)], still[cover & (rows == 1)] = (250, 10, 10), (250, 250, 10)   # the face drawn anew
    Image.fromarray(still).save(tmp_path / 'edited.png')
    report = edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p', tint=tint)
    assert 'face' not in report['carried']
    colour = still[bangs][0].astype(int)
    for name in ('full.png', 'expressions/02.png', 'eyeclose.png'):
        shown = np.asarray(Image.open(tmp_path / 'p' / name), int)
        assert np.abs(shown[bangs][:, :3] - colour).max() <= 2, name


def test_adopt_refuses_new_hair_colours_it_cannot_use(tmp_path):
    _, official, _ = _official(tmp_path)
    _, [(mask, table)] = _recoloured(official, tmp_path)
    Image.new('L', (9, 9), 255).save(tmp_path / 'small.png')
    (tmp_path / 'short.json').write_text('[[1, 2, 3]]', encoding='utf-8')
    (tmp_path / 'dark.json').write_text(json.dumps([[0, 0, -1]] * 256), encoding='utf-8')
    for tint, said in (((tmp_path / 'small.png', table), '9x9'), ((mask, tmp_path / 'short.json'), '256'),
                       ((mask, tmp_path / 'dark.json'), '256'), ((tmp_path / 'none.png', table), 'recoloured hair')):
        with pytest.raises(edit.EditError, match=said):
            edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p', tint=[(mask, table), tint])


def _face_picture(official, tmp_path, name='new.png'):
    """A new face for an expression: a green block over the mouth, clear elsewhere; the picture and where it is."""
    cover = _masks(official)[2]
    ys, xs = np.nonzero(cover)
    where = np.zeros(cover.shape, bool)
    middle = int(xs.min() + xs.max()) // 2
    where[ys.max() - 14:ys.max() - 4, middle - 12:middle + 12] = True
    picture = np.zeros((*cover.shape, 4), np.uint8)
    picture[where] = (20, 160, 60, 255)
    Image.fromarray(picture, 'RGBA').save(tmp_path / name)
    return tmp_path / name, where


def test_a_drawn_expression_shows_in_its_own_animation_alone(tmp_path):
    reference, official, _ = _official(tmp_path)
    _edited(official, tmp_path)
    picture, where = _face_picture(official, tmp_path)
    project, skeleton = _build(official, tmp_path, reference, drawn={'02': (picture, '01')})
    assert json.loads((project / 'official.json').read_text())['drawn'] == {'02': '01'}
    was = json.loads((reference / 'test_spr.json').read_text())['animations']
    now = skeleton['animations']
    assert [s['name'] for s in skeleton['slots']][-4:] == ['face', 'eyeclose', 'bangs', 'drawn']
    assert next(s for s in skeleton['slots'] if s['name'] == 'drawn').get('attachment') is None
    # 02 stands as the official 01 starts, and holds the picture over it for the length of an expression
    assert now['02']['slots']['face'] == {'attachment': [{'name': '01'}]} and 'deform' not in now['02']
    keys = now['02']['slots']['drawn']['attachment']
    assert [k['name'] for k in keys] == ['02', '02'] and keys[1]['time'] == pytest.approx(3.3333)
    # every other expression and the blink keep the official keys, without the picture
    for name in ('00', '01', '99', 'Eye_Close_01'):
        slots = dict(now[name]['slots'])
        assert slots.pop('drawn') == {'attachment': [{'name': None}]}, name
        assert slots == was[name]['slots'], name
    # the official 02 is shown nowhere any more: it takes no room, and no key is left on it
    face = skeleton['skins'][0]['attachments']['face']
    assert '02' not in face and '01' in face
    used = {att.get('path', name) for own in skeleton['skins'][0]['attachments'].values() for name, att in own.items()}
    atlas = (project / 'build' / 'test_spr.atlas').read_text().splitlines()
    regions = {line for line, below in zip(atlas, atlas[1:]) if below.strip().startswith('bounds:')}
    assert regions == used
    assert not any('02' in (by.get('face') or {}) for a in now.values() for by in a.get('deform', {}).values())


def test_a_key_on_an_expression_that_left_goes_with_it():
    # an idle that moves the mesh of every expression: a key on one that is gone would stop the runtime
    show = lambda name: {'slots': {'face': {'attachment': [{'name': name}]}}}    # noqa: E731
    moves = {'deform': [{'time': 1, 'vertices': [1.0]}]}
    parts = official_parts.Carried(
        crops={}, masks={}, slots=['face'], bones=[], behind=[], front=[{'name': 'face', 'attachment': '01'}],
        attachments={'face': {'01': {'type': 'mesh'}, '02': {'type': 'mesh'}}},
        animations={'Idle_01': {'attachments': {'face': {'01': moves, '02': moves}}}, '01': show('01'), '02': show('02')})
    parts.redraw({'02': '01'})
    assert parts.attachments == {'face': {'01': {'type': 'mesh'}}}
    assert parts.animations == {'Idle_01': {'attachments': {'face': {'01': moves}}}, '01': show('01'), '02': show('01')}


@pytest.mark.parametrize('setup, stands', [('01', '00'), ('02', None)])
def test_the_portrait_stands_in_a_new_face_where_it_stood_in_the_official_one(setup, stands):
    show = lambda name: {'slots': {'face': {'attachment': [{'name': name}]}}}    # noqa: E731
    parts = official_parts.Carried(
        crops={}, masks={}, slots=['face'], bones=[], behind=[], front=[{'name': 'face', 'attachment': setup}],
        attachments={'face': {'01': {'type': 'mesh'}, '02': {'type': 'mesh'}}},
        animations={'00': show('01'), '01': show('01'), '02': show('02')})
    parts.redraw({'00': '01', '02': '01'})
    assert parts.stands == stands


def test_a_new_normal_face_covers_all_the_official_blink_moves():
    on = np.full((40, 40, 4), 255.0)
    opened, closed, picture = on.copy(), on.copy(), np.zeros_like(on)
    opened[5:8, 5:8, 0], closed[20:23, 20:23, 1], picture[30:33, 30:33] = 90, 90, (10, 20, 30, 255)
    drawn, _ = edit._blinking(picture, on, opened, closed)
    moved, solid = np.zeros((2, 40, 40), bool)
    moved[5:8, 5:8] = moved[20:23, 20:23] = True
    solid[30:33, 30:33] = True
    solid |= edit._grow(moved, 3)
    assert (drawn[..., 3] == np.where(solid, 255, 0)).all()
    assert (drawn[solid & (picture[..., 3] == 0)] == 255).all() and (drawn[31, 31] == (10, 20, 30, 255)).all()


def test_a_drawn_expression_leaves_a_second_figures_expressions_alone():
    skeleton = {'skeleton': {}, 'animations': {n: {} for n in ('Idle_01', '01', '02', 'S2_02', 'Eye_Close_01')}}
    shown = official_parts.show_drawn(skeleton, 'drawn', {'02': '00'})['animations']
    names = {n: [k['name'] for k in a['slots']['drawn']['attachment']] for n, a in shown.items() if a.get('slots')}
    assert names == {'01': [None], '02': ['02', '02'], 'S2_02': [None], 'Eye_Close_01': [None]}


def test_a_drawn_expression_is_what_its_pose_shows(tmp_path):
    reference, official, _ = _official(tmp_path)
    bar, _ = _laid_over(official, tmp_path)
    picture, where = _face_picture(official, tmp_path)
    project, _ = _build(official, tmp_path, reference, over=tmp_path / 'over.png', drawn={'02': (picture, '01')})
    report = build(project)
    assert report['instruments']['drawn'] == {'02': pytest.approx(0, abs=2)}
    assert not [w for w in report['warnings'] if 'does not show' in w]
    look = {n: np.asarray(Image.open(project / 'build' / 'renders' / f'preview-{n}.png').convert('RGB')).astype(int) for n in ('01', '02', '99')}
    free = np.asarray(Image.fromarray(where & ~bar).resize(look['01'].shape[1::-1], Image.Resampling.NEAREST))
    ys, xs = np.nonzero(free)
    y, x = int(np.median(ys)), int(np.median(xs))
    assert np.abs(look['02'][y, x] - (20, 160, 60)).max() < 12
    assert np.abs(look['01'][y, x] - (20, 160, 60)).max() > 60 and np.abs(look['99'][y, x] - (20, 160, 60)).max() > 60


def _posed(project, expression='', blink=None):
    """What the runtime shows of a built portrait (RGB over grey) in an expression, `blink` seconds into its blink."""
    out = project / 'build'
    tracks = [{'track': 0, 'animation': 'Idle_01', 'time': 0, 'loop': True}]
    if expression:
        tracks.append({'track': 1, 'animation': expression, 'time': 0, 'loop': True})
    if blink is not None:
        tracks.append({'track': len(tracks), 'animation': 'Eye_Close_01', 'time': blink, 'loop': False})
    (project / 'tracks.json').write_text(json.dumps({'tracks': tracks}), encoding='utf-8')
    posed = runtime.node(edit.POSED_POSE, out / 'test_spr.atlas', out / 'test_spr.json', project / 'tracks.json')
    assert not posed.returncode, posed.stderr
    pages = {p.name: Image.open(p).convert('RGBA') for p in out.glob('test_spr*.png')}
    controls = json.loads((out / 'manifest.json').read_text())['controls']
    image = instruments.render(json.loads(posed.stdout), pages, controls)
    return np.asarray(Image.alpha_composite(Image.new('RGBA', image.size, (128, 128, 128, 255)), image).convert('RGB')).astype(int)


def _apart(a, b):
    return np.abs(a - b).max(-1)


@pytest.mark.parametrize('number, other', [('00', '01'), ('01', '00')])
def test_the_blink_closes_the_eyes_of_a_normal_face_drawn_anew(tmp_path, number, other):
    reference, official, _ = _official(tmp_path)
    _edited(official, tmp_path)
    before, _ = _build(official, tmp_path, reference)
    opened, closed = _posed(before, other), _posed(before, other, .06)
    eyes = _apart(opened, closed) > 16
    picture, where = _face_picture(official, tmp_path)
    project, skeleton = _build(official, tmp_path, reference, drawn={number: (picture, '02')})
    face, shut = _posed(project, number), _posed(project, number, .06)
    green = lambda image: _apart(image, np.array((20, 160, 60)))[where].max() < 12    # noqa: E731
    assert green(face) and green(shut)                                 # the new mouth stays, the eyes close
    assert eyes.any() and _apart(shut, closed)[eyes].max() < 12
    assert _apart(shut, face)[~edit._grow(eyes, 6)].max() < 12
    for at in (.02, .12):                                              # nothing of the official face beside the blink
        assert _apart(_posed(project, number, at), face).max() < 4
    # the one that stays blinks as it did
    assert _apart(_posed(project, other), opened).max() < 4 and _apart(_posed(project, other, .06), closed).max() < 4
    # without an expression the portrait stands in the new face, in the blink too
    assert next(s for s in skeleton['slots'] if s['name'] == 'drawn')['attachment'] == number
    assert _apart(_posed(project), face).max() < 4 and _apart(_posed(project, blink=.06), shut).max() < 4


def test_both_normal_faces_drawn_anew_close_their_own_eyes(tmp_path):
    reference, official, _ = _official(tmp_path)
    _edited(official, tmp_path)
    picture, where = _face_picture(official, tmp_path)
    other = Image.open(picture)
    other = Image.merge('RGBA', (*other.split()[2::-1], other.getchannel('A')))
    other.save(tmp_path / 'other.png')
    project, skeleton = _build(official, tmp_path, reference,
                               drawn={'00': (picture, '01'), '01': (tmp_path / 'other.png', '01')})
    clear = {s['name'] for s in skeleton['slots'] if s.get('color') == 'ffffff00'}
    assert clear == {'closed_00'}                              # 01 is what the blink shows without an expression
    for number, colour in (('00', (20, 160, 60)), ('01', (60, 160, 20)), ('', (60, 160, 20))):
        assert _apart(_posed(project, number, .06), np.array(colour))[where].max() < 12, number


def test_an_expression_drawn_with_its_eyes_shut_stays_through_the_blink(tmp_path):
    reference, official, _ = _official(tmp_path)
    _edited(official, tmp_path)
    shut = np.asarray(Image.open(official / '99.png').convert('RGBA'))
    base = np.asarray(Image.open(official / 'base.png').convert('RGBA'))
    picture = np.where((shut != base).any(-1)[..., None], shut, 0).astype(np.uint8)
    Image.fromarray(picture, 'RGBA').save(tmp_path / 'shut.png')
    project, skeleton = _build(official, tmp_path, reference, drawn={'00': (tmp_path / 'shut.png', '00')})
    assert not [s for s in skeleton['slots'] if s['name'].startswith('closed')]
    assert _apart(_posed(project, '00', .06), _posed(project, '00')).max() < 4


def test_a_changed_face_drawn_anew_blinks_with_its_own_mouth(tmp_path):
    reference, official, _ = _official(tmp_path)
    _edited(official, tmp_path, face=True)
    before, _ = _build(official, tmp_path, reference)
    opened, closed = _posed(before, '01'), _posed(before, '01', .06)
    eyes = _apart(opened, closed) > 16
    picture, where = _face_picture(official, tmp_path)
    project, _ = _build(official, tmp_path, reference, drawn={'00': (picture, '01')})
    face, shut = _posed(project, '00'), _posed(project, '00', .06)
    assert _apart(shut, np.array((20, 160, 60)))[where].max() < 12
    assert eyes.any() and _apart(shut, closed)[eyes].max() < 12
    assert _apart(_posed(project, '00', .02), face).max() < 4
    assert _apart(_posed(project, '01', .06), closed).max() < 4 and _apart(_posed(project, '01', .02), opened).max() < 4


def test_a_drawn_expression_of_a_changed_face_goes_into_its_own_picture(tmp_path):
    _, official, _ = _official(tmp_path)
    _edited(official, tmp_path, face=True)
    picture, where = _face_picture(official, tmp_path)
    edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p', drawn={'02': (picture, '01')})
    assert not (tmp_path / 'p' / 'drawn').exists()
    faces = {n: np.asarray(Image.open(tmp_path / 'p' / 'expressions' / f'{n}.png')) for n in ('01', '02')}
    assert (faces['02'][where] == (20, 160, 60, 255)).all()
    assert (faces['02'][~where] == faces['01'][~where]).all()


def test_expression_00_of_a_changed_face_drawn_anew_has_its_own_picture(tmp_path):
    reference, official, _ = _official(tmp_path)
    _edited(official, tmp_path, face=True)
    picture, where = _face_picture(official, tmp_path)

    def pictures():
        return {f.relative_to(tmp_path / 'p').as_posix(): np.asarray(Image.open(f))
                for f in ((tmp_path / 'p' / 'full.png'), *(tmp_path / 'p' / 'expressions').iterdir())}

    def faces(skeleton):
        return {name: anim['slots']['face']['attachment'][0]['name'] for name, anim in skeleton['animations'].items()
                if name in ('00', '01', '02', 'Eye_Close_01') and 'face' in anim['slots']}

    project, skeleton = _build(official, tmp_path, reference)
    was = pictures()
    assert '00.png' not in {f.name for f in (project / 'expressions').iterdir()}       # the base pose shows 01 here
    assert faces(skeleton) == {'00': '01', '01': '01', '02': '02', 'Eye_Close_01': '01'}
    _, skeleton = _build(official, tmp_path, reference, drawn={'00': (picture, '01')})
    now = pictures()
    full = now.pop('full.png')
    assert (full[where] == (20, 160, 60, 255)).all() and (was['full.png'][where] != (20, 160, 60, 255)).any()
    assert (full[~where] == was['expressions/01.png'][~where]).all()    # around it the expression it was drawn on
    assert (now.pop('expressions/00.png') == full).all()
    assert all((was[name] == image).all() for name, image in now.items())
    assert faces(skeleton) == {'00': '00', '01': '01', '02': '02'}       # the blink leaves the face that is shown
    edit.adopt(official, tmp_path / 'edited.png', project)
    assert pictures().keys() == was.keys()


def test_a_project_adopted_again_keeps_no_drawn_expression_of_before(tmp_path):
    _, official, _ = _official(tmp_path)
    _edited(official, tmp_path)
    picture, _ = _face_picture(official, tmp_path)
    edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p', drawn={'00': (picture, '01')})
    assert (tmp_path / 'p' / 'drawn' / '00.png').is_file() and (tmp_path / 'p' / 'closed' / '00.png').is_file()
    edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p')
    assert not (tmp_path / 'p' / 'drawn').exists() and not (tmp_path / 'p' / 'closed').exists()
    assert 'drawn' not in json.loads((tmp_path / 'p' / 'official.json').read_text())


@pytest.mark.parametrize('drawn, said', [
    ({'77': 'new.png:01'}, '77'), ({'99': 'new.png:01'}, '99'), ({'02': 'new.png:77'}, '77'),
    ({'02': 'small.png:01'}, 'the official one'), ({'02': 'empty.png:01'}, 'is empty')])
def test_adopt_refuses_a_drawn_expression_it_cannot_place(tmp_path, drawn, said):
    _, official, _ = _official(tmp_path)
    _edited(official, tmp_path)
    picture, _ = _face_picture(official, tmp_path)
    size = Image.open(picture).size
    Image.new('RGBA', (20, 20), (1, 2, 3, 255)).save(tmp_path / 'small.png')
    Image.new('RGBA', size).save(tmp_path / 'empty.png')
    asked = {n: (tmp_path / v.split(':')[0], v.split(':')[1]) for n, v in drawn.items()}
    with pytest.raises(edit.EditError, match=said):
        edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p', drawn=asked)


def test_an_expression_without_keys_stays_an_animation(tmp_path):
    reference = _reference(tmp_path / 'official')
    skeleton = json.loads((reference / 'test_spr.json').read_text())
    skeleton['animations']['00'] = {}                                  # shows the setup pose, as some portraits have it
    (reference / 'test_spr.json').write_text(json.dumps(skeleton), encoding='utf-8')
    official = tmp_path / 'render'
    edit.official(reference, 'test_spr', official)
    _edited(official, tmp_path)
    _, built = _build(official, tmp_path, reference)
    assert built['animations']['00'] == {}


def _new_portrait(official, tmp_path):
    """A picture of another figure on the still's ground: a plain block, with nothing of the official one."""
    still = np.asarray(Image.open(official / 'still.png').convert('RGB'))
    image = Image.new('RGB', still.shape[1::-1], tuple(int(v) for v in still[0, 0]))
    ImageDraw.Draw(image).rectangle((60, 90, 200, 300), fill=(200, 60, 40))
    ImageDraw.Draw(image).rectangle((90, 120, 150, 170), fill=(250, 220, 200))
    image.save(tmp_path / 'edited.png')


def test_a_new_portrait_shows_its_one_face_in_every_expression(tmp_path):
    reference, official, info = _official(tmp_path)
    for face in (False, True):                                            # what a project adopted before left there
        _edited(official, tmp_path, face=face)
        edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p')
    assert (tmp_path / 'p' / 'eyeclose.png').is_file()
    _new_portrait(official, tmp_path)
    project, skeleton = _build(official, tmp_path, reference, one_face=(1.25, -20, 35))
    assert {p.name for p in project.glob('*.png')} == {'full.png'} and not (project / 'expressions').exists()
    plan = json.loads((project / 'official.json').read_text())
    assert plan['oneFace'] is True and 'face' not in plan and 'glow' not in plan
    # a pixel of the picture stands in the world where the official render has the pixel it is laid on
    left, _, _, top = info['frame']
    (ox, oy), unit = plan['frame']['origin'], plan['frame']['scale']
    for x, y in ((0, 0), (120, 145)):
        assert ((x - ox) * unit, (oy - y) * unit) == \
            pytest.approx((left + 1.25 * x - 20, top - (1.25 * y + 35)), abs=.01)
    was = json.loads((reference / 'test_spr.json').read_text())
    assert [s['name'] for s in skeleton['slots']] == ['halo', 'body']     # the official halo, where it was
    placed = [{b['name']: (b.get('x', 0), b.get('y', 0)) for b in one['bones']} for one in (was, skeleton)]
    assert placed[0] and [sum(p.get(n, (0, 0))[i] for n in ('root', 'body', 'halo')) for p in placed for i in (0, 1)] == \
        pytest.approx([sum(placed[0][n][i] for n in ('root', 'body', 'halo')) for i in (0, 1)] * 2, abs=.02)
    bone = next(b for b in skeleton['bones'] if b['name'] == official_parts.FACE_BONE)     # no slot tells where the face is
    left, bottom, right, top = load_reference(reference, 'test_spr').face
    root = placed[1]['root']
    assert (root[0] + bone['x'], root[1] + bone['y']) == pytest.approx(((left + right) / 2, (bottom + top) / 2), abs=.02)
    assert bone['length'] == pytest.approx(right - left, abs=.02) and not any(s['bone'] == bone['name'] for s in skeleton['slots'])
    names = {'00', '01', '02', '99', 'Eye_Close_01'}
    assert set(skeleton['animations']) == names | {'Idle_01'}
    for name in names:
        keys = skeleton['animations'][name]['slots']['body']['attachment']
        assert [k['name'] for k in keys] == ['body', 'body'] and set(skeleton['animations'][name]) == {'slots'}, name
        length = max(k.get('time', 0) for t in was['animations'][name]['slots'].values() for k in t['attachment'])
        assert keys[-1]['time'] == pytest.approx(length, abs=1e-3), name  # as long as the official one
    report = build(project)
    assert report['instruments']['round_trip']['max'] <= 2


def test_a_new_portrait_never_takes_the_official_face_back(tmp_path):
    reference, official, _ = _official(tmp_path)
    _edited(official, tmp_path)                                           # the official face is still in the picture
    project, skeleton = _build(official, tmp_path, reference, one_face=(1, 0, 0))
    assert [s['name'] for s in skeleton['slots']] == ['halo', 'body']
    was, now = (np.asarray(Image.open(p).convert('RGBA')).astype(int) for p in (official / 'base.png', project / 'full.png'))
    cover = _masks(official)[2]
    assert np.abs(was - now)[cover].max() <= 1


def _without(reference, *animations, still=False):
    """The rig without these animations, or with nothing left in them."""
    skeleton = json.loads((reference / 'test_spr.json').read_text())
    for name in animations:
        if still:
            skeleton['animations'][name] = {}
        else:
            skeleton['animations'].pop(name, None)
    (reference / 'test_spr.json').write_text(json.dumps(skeleton), encoding='utf-8')


@pytest.mark.parametrize('still', [False, True])
def test_a_rig_whose_expressions_show_nothing_is_adopted_with_its_one_face(tmp_path, still):
    reference = _reference(tmp_path / 'official')
    names = json.loads((reference / 'test_spr.json').read_text())['animations']
    _without(reference, *(n for n in names if n.isdigit() or n == 'Eye_Close_01'), still=still)
    official = tmp_path / 'render'
    assert edit.official(reference, 'test_spr', official)['oneFace'] is True
    Image.open(official / 'still.png').convert('RGB').save(tmp_path / 'edited.png')
    _, skeleton = _build(official, tmp_path, reference, one_face=(1, 0, 0))
    assert 'body' in [s['name'] for s in skeleton['slots']]


def test_a_rig_without_a_closed_face_keeps_its_expressions(tmp_path):
    reference = _reference(tmp_path / 'official')
    _without(reference, '99', 'Eye_Close_01')
    official = tmp_path / 'render'
    assert edit.official(reference, 'test_spr', official)['oneFace'] is False
    _edited(official, tmp_path)
    _, skeleton = _build(official, tmp_path, reference)
    assert {'01', '02'} <= set(skeleton['animations'])
    _edited(official, tmp_path, face=True)                                # a changed face: its open eyes stand for the closed ones
    edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'q')
    assert (tmp_path / 'q/eyeclose.png').read_bytes() == (tmp_path / 'q/full.png').read_bytes()


def test_the_expressions_of_a_second_figure_hold_the_picture_too():
    skeleton = {'skeleton': {}, 'bones': [{'name': 'root'}], 'slots': [{'name': 'body', 'bone': 'body', 'attachment': 'body'}],
                'animations': {'Idle_01': {}}}
    held = official_parts.hold_face(skeleton, ['Idle_01', '03', 'S2_00', 'Talk_01', '99', 'Eye_Close_01'])['animations']
    assert skeleton['bones'] == [{'name': 'root'}]                       # an official portrait without a face slot
    assert set(held) == {'Idle_01', '03', 'S2_00', '99', 'Eye_Close_01'} and held['Idle_01'] == {}
    assert held['Eye_Close_01']['slots']['body']['attachment'][-1]['time'] == proj.CONVENTIONS['blink']['duration']


@pytest.mark.parametrize('more, said', [
    ({'over': 'mask.png'}, 'nothing of the official one'), ({'tint': [('mask.png', 'table.json')]}, 'nothing of the official one'),
    ({'drawn': {'02': ('new.png', '00')}}, 'nothing of the official one'),
    ({'one_face': (0, 1, 1)}, 'positive scale'), ({'one_face': (1, float('nan'), 1)}, 'positive scale'),
])
def test_adopt_refuses_a_new_portrait_it_cannot_lay(tmp_path, more, said):
    _, official, _ = _official(tmp_path)
    _new_portrait(official, tmp_path)
    with pytest.raises(edit.EditError, match=said):
        edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p', **{'one_face': (1, 0, 0), **more})


def test_adopt_refuses_a_new_portrait_without_the_official_frame(tmp_path):
    _, official, _ = _official(tmp_path)
    _new_portrait(official, tmp_path)
    info = json.loads((official / 'renders.json').read_text())
    del info['frame']
    (official / 'renders.json').write_text(json.dumps(info))
    with pytest.raises(edit.EditError, match='records no frame'):
        edit.adopt(official, tmp_path / 'edited.png', tmp_path / 'p', one_face=(1, 0, 0))
