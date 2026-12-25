"""The second set of expressions some portraits have (`S2_01`...): it shows after an edit what the official one shows,
with the edit wherever the set looks like the base pose."""
import copy
import json

import numpy as np
import pytest
from PIL import Image

from spine_artist import edit, official as official_parts
from spine_artist.reference import load_reference
from test_carry import _build, _drawn, _flat, _moved, _reference, _wrong
from test_spine_artist import needs_node

pytestmark = needs_node


def _with_second(folder, hidden=(), still=False):
    """The synthetic portrait with a second set: a mask over the face, the bangs gone, an ornament on the body, the
    slots `hidden` gone too. `still`: its numbered expressions and its blink show nothing else than the base pose."""
    reference = _reference(folder)
    path = reference / 'test_spr.json'
    skeleton = json.loads(path.read_text())
    slots, skin = skeleton['slots'], skeleton['skins'][0]['attachments']
    names = [s['name'] for s in slots]
    glow, bangs = (next(iter(skin[s])) for s in ('glow', 'bangs'))
    slots.append({'name': 'mask', 'bone': slots[names.index('bangs')]['bone']})
    skin['mask'] = {'mask': {**copy.deepcopy(skin['bangs'][bangs]), 'path': bangs}}
    slots.insert(names.index('face'), {'name': 'ornament', 'bone': slots[names.index('glow')]['bone']})
    skin['ornament'] = {'ornament': {**_moved(skin['glow'][glow], -150, 60), 'path': glow}}
    animations = skeleton['animations']
    for name in ('01', '02', '99'):
        own = copy.deepcopy(animations[name])
        for slot, shown in (('mask', 'mask'), ('ornament', 'ornament'), ('bangs', None), *((s, None) for s in hidden)):
            own['slots'][slot] = {'attachment': [{'name': shown}]}
        animations[f'S2_{name}'] = own
    animations['Eye_Close_S2_01'] = copy.deepcopy(animations['Eye_Close_01'])
    if 'body' in hidden:
        animations['Idle_01'].pop('slots')                               # a light that does not pulse: no part of its own
    if still:
        for name in ('00', '01', '02', '99', 'Eye_Close_01'):
            if name in animations:
                animations[name] = {}
    path.write_text(json.dumps(skeleton), encoding='utf-8')
    return reference


def _edited(official, tmp_path, face=False):
    """The still with the lower skirt recoloured, and, on request, the face repainted."""
    ground = json.loads((official / 'renders.json').read_text())['ground']
    still = np.asarray(Image.open(official / 'still.png').convert('RGB')).copy()
    figure = np.abs(still.astype(int) - ground).max(-1) > 40
    figure[:int(.8 * len(still))] = False
    still[figure] = (30, 40, 150)
    if face:
        still[np.asarray(Image.open(official / 'face-cover.png')) > 0] = (250, 10, 10)
    Image.fromarray(still).save(tmp_path / 'edited.png')


@pytest.mark.parametrize('face', (False, True))
@pytest.mark.parametrize('hidden', ((), ('glow',), ('body',)))
def test_the_second_set_shows_what_it_showed_and_the_edit(tmp_path, hidden, face):
    reference = _with_second(tmp_path / 'official', hidden)
    official = tmp_path / 'render'
    info = edit.official(reference, 'test_spr', official)
    assert info['carry']['face']['slots'] == ['face', 'eyeclose', 'bangs']   # what an edit has to leave stays the same
    assert not [n for n in info['poses'] if n.startswith('S2')]
    assert info['second']['slots'] == ['mask'] and not info['oneFace']
    _edited(official, tmp_path, face=face)
    project, built = _build(official, tmp_path, reference)
    assert ('face' in json.loads((project / 'official.json').read_text())) is not face
    names = {'S2_01', 'S2_02', 'S2_99', 'Eye_Close_S2_01', '00', '01', '02', '99', 'Eye_Close_01'}
    assert names <= set(built['animations'])
    for name in ('S2_01', 'S2_02', 'S2_99'):                              # (a patch reaches a little over what differs)
        assert _wrong(reference, official, tmp_path, project, name) < (.014 if face else .004), name


def test_expressions_of_the_first_set_show_nothing_of_the_second(tmp_path):
    reference = _with_second(tmp_path / 'official', ('body',))
    official = tmp_path / 'render'
    edit.official(reference, 'test_spr', official)
    _edited(official, tmp_path)
    project, _ = _build(official, tmp_path, reference)
    for name in ('01', '02', '99'):
        assert _wrong(reference, official, tmp_path, project, name) < .004, name


def test_a_body_the_second_set_draws_again_a_hair_beside_keeps_the_whole_edit(tmp_path):
    reference = _with_second(tmp_path / 'official')
    path = reference / 'test_spr.json'
    skeleton = json.loads(path.read_text())
    slots, skin = skeleton['slots'], skeleton['skins'][0]['attachments']
    at = [s['name'] for s in slots].index('body')
    slots.insert(at + 1, {'name': 'again', 'bone': slots[at]['bone']})
    (name, body), = skin['body'].items()
    skin['again'] = {'again': {**_moved(body, .6, .4), 'path': name}}
    for expression, animation in skeleton['animations'].items():
        if expression.startswith('S2_'):
            animation['slots'] |= {'body': {'attachment': [{'name': None}]}, 'again': {'attachment': [{'name': 'again'}]}}
    path.write_text(json.dumps(skeleton), encoding='utf-8')
    official = tmp_path / 'render'
    info = edit.official(reference, 'test_spr', official)
    _edited(official, tmp_path)
    project, _ = _build(official, tmp_path, reference)
    built = load_reference(project / 'build', 'test_spr')
    first, second = (_flat(_drawn(built, info, name), info['ground']) for name in ('01', 'S2_01'))
    low = int(.8 * len(first)) + 4                                        # the part that was recoloured, its outline too
    assert (np.abs(first[low:] - second[low:]).max(-1) > 48).mean() < .0005


def test_the_halo_of_a_second_figure_stays_behind_it(tmp_path):
    reference = _with_second(tmp_path / 'official')
    path = reference / 'test_spr.json'
    skeleton = json.loads(path.read_text())
    slots, skin = skeleton['slots'], skeleton['skins'][0]['attachments']
    names = [s['name'] for s in slots]
    slots.insert(names.index('mask'), {'name': 'halo_2', 'bone': slots[names.index('halo')]['bone']})
    (name, halo), = skin['halo'].items()
    skin['halo_2'] = {'halo_2': {**_moved(halo, 0, -80), 'path': name}}
    for expression, animation in skeleton['animations'].items():
        if expression.startswith('S2_'):
            animation['slots'] |= {'halo': {'attachment': [{'name': None}]}, 'halo_2': {'attachment': [{'name': 'halo_2'}]}}
    path.write_text(json.dumps(skeleton), encoding='utf-8')
    official = tmp_path / 'render'
    assert edit.official(reference, 'test_spr', official)['second']['slots'] == ['halo_2', 'mask']
    _edited(official, tmp_path)
    project, built = _build(official, tmp_path, reference)
    order = [s['name'] for s in built['slots']]
    assert order[0] == 'halo' and order[-3:] == ['bangs', 'halo_2', 'mask']
    for name in ('01', 'S2_01'):
        assert _wrong(reference, official, tmp_path, project, name) < .004, name


def test_a_portrait_of_one_picture_keeps_its_second_set(tmp_path):
    reference = _with_second(tmp_path / 'official', still=True)
    official = tmp_path / 'render'
    assert not edit.official(reference, 'test_spr', official)['oneFace']
    _edited(official, tmp_path)
    project, built = _build(official, tmp_path, reference)
    for name in ('01', '99', 'S2_01', 'S2_02', 'S2_99'):
        assert _wrong(reference, official, tmp_path, project, name) < .004, name
    closed = built['animations']['Eye_Close_S2_01']['slots']
    assert [[k['name'] for k in t['attachment']] for t in closed.values()] == [[None, 'second_closed_S2', None]]


def test_a_project_adopted_as_a_new_portrait_keeps_nothing_of_the_second_set(tmp_path):
    reference = _with_second(tmp_path / 'official')
    official = tmp_path / 'render'
    edit.official(reference, 'test_spr', official)
    _edited(official, tmp_path)
    project, _ = _build(official, tmp_path, reference)
    assert (project / 'second').is_dir()
    project, built = _build(official, tmp_path, reference, one_face=(1., 0., 0.))
    assert not (project / 'second').exists()
    assert {'S2_01', 'Eye_Close_S2_01'} <= {n for n, a in built['animations'].items() if a.get('slots')}


def test_a_weighted_mesh_follows_its_own_bones_where_it_is_carried():
    mesh = {'type': 'mesh', 'uvs': [0, 0, 1, 1], 'vertices': [1, 0, 5., 6., 1., 2, 0, 1., 2., .5, 1, 3., 4., .5]}
    part = official_parts.Carried({}, {}, ['a'], [{'name': 'x'}, {'name': 'y'}], [], [{'name': 'a', 'bone': 'x'}],
                                  {'a': {'m': mesh}}, {})
    skeleton = {'skeleton': {}, 'bones': [{'name': 'root'}, {'name': 'body'}, {'name': 'more'}], 'slots': [],
                'skins': [{'name': 'default', 'attachments': {}}], 'animations': {}}
    moved = part.merge(skeleton)['skins'][0]['attachments']['a']['m']['vertices']
    assert moved == [1, 3, 5., 6., 1., 2, 3, 1., 2., .5, 4, 3., 4., .5]
    assert mesh['vertices'][1] == 0                                      # the part can be merged again
