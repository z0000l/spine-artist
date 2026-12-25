"""What `look` shows of a still of an opening's take, on a small made-up rig.

The rig keeps two figures, as a scene with an opening may: the take's, in the camera's view, and the idle's, parked out of it
beside the room. The opening cuts once: the camera jumps at one second, and pans from two to three. World units are texels
and y is up."""
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from spine_artist import edit, pose

pytest.importorskip('cv2')
from spine_artist.repose import binding, dressing, scene  # noqa: E402

needs_node = pytest.mark.skipif(shutil.which('node') is None, reason='node is required for posing')

BONES = [('root', None, 0, 0), ('cam', 'root', 0, 0), ('02_hip', 'cam', 0, 100), ('02_head', '02_hip', 0, 250),
         ('hip', 'cam', 2500, 100), ('head', 'hip', 0, 250)]
# slot, bone, its box in the world (left, lower, right, upper edge), colour
SLOTS = [('BG_Wall', 'cam', (-900, 0, 900, 900), (150, 175, 200)),
         ('02-Torso', '02_hip', (-100, 100, 100, 350), (240, 240, 250)),
         ('02-Skirt', '02_hip', (-120, 20, 120, 120), (70, 90, 170)),
         ('02-Lamp', '02_hip', (-500, 100, -400, 400), (200, 180, 90)),
         ('02-Face', '02_head', (-80, 350, 80, 500), (250, 225, 210)),
         ('02-Eye_01', '02_head', (-40, 420, 40, 440), (60, 40, 50)),
         ('Torso', 'hip', (2400, 100, 2600, 350), (240, 240, 250)),
         ('Face', 'head', (2420, 350, 2580, 500), (250, 225, 210)),
         ('Eye_01', 'head', (2460, 420, 2540, 440), (60, 40, 50))]


def build(folder, slots=SLOTS, bones=BONES):
    """Writes the rig: a region for every slot, and an opening with a cut at 1 s and a pan from 2 to 3 s."""
    folder.mkdir()
    at = {'root': (0, 0)}
    for name, parent, x, y in bones[1:]:
        at[name] = (at[parent][0] + x, at[parent][1] + y)
    page, atlas, skin = Image.new('RGBA', (2048, 2048)), ['rig.png', 'size: 2048,2048', 'filter: Linear,Linear', 'pma: false'], {}
    x = y = row = 0
    for name, bone, (left, low, right, high), colour in slots:
        wide, tall = right - left, high - low
        w, h = (64, 32) if wide > 512 else (wide, tall)     # (what is wide, as the room is, is painted coarser)
        if x + w + 4 > 2048:
            x, y, row = 0, y + row + 4, 0
        page.paste(colour if len(colour) > 3 else colour + (255,), (x + 2, y + 2, x + 2 + w, y + 2 + h))
        atlas += [name, f'bounds: {x + 2},{y + 2},{w},{h}']
        x, row = x + w + 4, max(row, h)
        skin[name] = {name: {'x': (left + right) / 2 - at[bone][0], 'y': (low + high) / 2 - at[bone][1],
                             'width': wide, 'height': tall}}
    page.save(folder / 'rig.png')
    (folder / 'rig.atlas').write_text('\n'.join(atlas) + '\n')
    key = lambda time, x, stepped=False: {'time': time, 'x': x} | ({'curve': 'stepped'} if stepped else {})
    skeleton = {
        'skeleton': {'spine': '4.2.33'}, 'skins': [{'name': 'default', 'attachments': skin}],
        'bones': [{'name': n} | ({'parent': p, 'x': x_, 'y': y_} if p else {}) for n, p, x_, y_ in bones],
        'slots': [{'name': name, 'bone': bone, 'attachment': name} for name, bone, _, _ in slots],
        'animations': {'Start_Idle_01': {'bones': {'cam': {'translate': [
            key(0, -150, True), key(1, 0, True), key(2, 0), key(3, 600, True), key(4, 600)]}}},
            'Idle_01': {'bones': {}}, 'Talk_01_M': {'bones': {}}}}
    (folder / 'rig.json').write_text(json.dumps(skeleton))


def posed(root, time=1.5, spans=None, **rig):
    build(root / 'reference', **rig)
    edit.posed_still(root / 'reference', root / 'official', 'Start_Idle_01', time, 'rig.json')
    if spans:
        record = root / 'official' / 'posed.json'
        record.write_text(json.dumps(json.loads(record.read_text()) | {'spans': spans}))
    return root / 'reference', root / 'official'


def looked(root, rig, still, **said):
    """The place `look` shows, as the world's left and right edge."""
    out = dressing.look(rig, still, root / 'look', **said)
    moments = binding.Moments(scene.Scene(rig, still), 1, 1)
    left, top, right, bottom = out['place']
    (x0, _), (x1, _) = moments.world(np.array([[left, top], [right, bottom]], float), (0, 0))
    return out, float(x0), float(x1)


@needs_node
def test_a_take_is_seen_from_its_first_frame_to_its_last_with_no_talks(tmp_path):
    rig, still = posed(tmp_path)
    moments = binding.Moments(scene.Scene(rig, still), idle_steps=4, over_steps=2)
    assert moments.spans == [(1.0, 4.0)], 'a pan is no cut'
    times = [int(name.split()[1].split('/')[0]) / 1000 for name in moments.frames if name != 'still']
    assert len(times) == 14 and times[0] == pytest.approx(1.002) and times[-1] == pytest.approx(3.998)
    assert all(name == 'still' or name.startswith('Start_Idle_01 ') for name in moments.frames)


@needs_node
def test_several_takes_that_share_a_figure_are_seen_together(tmp_path):
    rig, still = posed(tmp_path, spans=[[0, 1], [1, 2]])
    moments = binding.Moments(scene.Scene(rig, still), 1, 1)
    assert moments.spans == [(0, 1), (1, 2)]
    times = [int(name.split()[1].split('/')[0]) / 1000 for name in moments.frames if name != 'still']
    assert times == pytest.approx([.002, .5, .998, 1.002, 1.5, 1.998], abs=.001), 'each from its first frame to its last'


@needs_node
def test_a_figure_parked_out_of_the_camera_in_a_take_is_nobodys(tmp_path):
    rig, still = posed(tmp_path)
    _, left, right = looked(tmp_path, rig, still)
    assert left == pytest.approx(-500 - 24, abs=30), 'round the take figure and the lamp that moves with her'
    assert right < 1000, 'not as far as the parked one'


@needs_node
def test_what_no_moment_of_the_take_shows_of_her_is_left_out_of_the_place(tmp_path):
    long = [('02-Scarf', '02_hip', (-2900, 200, -100, 260), (200, 40, 40))]
    wall = [('BG_Wall', 'cam', (-3200, 0, 900, 900), (150, 175, 200))]
    rig, still = posed(tmp_path, slots=wall + SLOTS[1:] + long)
    _, left, _ = looked(tmp_path, rig, still)
    # (the camera reaches 1740 to the left, and the pan takes it 600 further)
    assert left == pytest.approx(-2340 - 24, abs=40)


@needs_node
def test_in_a_take_she_is_not_cut_where_the_room_of_the_still_ends(tmp_path):
    wall = [('BG_Wall', 'cam', (-300, 0, 900, 900), (150, 175, 200))]
    rig, still = posed(tmp_path, slots=wall + SLOTS[1:])
    _, left, _ = looked(tmp_path, rig, still)
    assert left == pytest.approx(-500 - 24, abs=30), 'the lamp lies beyond the wall as the still has it'


@needs_node
def test_of_two_heads_the_one_whose_body_the_camera_shows_is_hers_though_it_is_out_of_sight_itself(tmp_path):
    high = [(n, b, (box[0], box[1] + 2400, box[2], box[3] + 2400) if b == '02_head' else box, c) for n, b, box, c in SLOTS]
    rig, still = posed(tmp_path, slots=high)
    scene_ = scene.Scene(rig, still)
    moments = binding.Moments(scene_, 1, 1)
    figure = pose.figure(moments.rig, moments.still, {'02-Torso': 100.}, None, moments.away)
    assert moments.names[figure['head']] == '02_head' and '02-Torso' in figure['slots'] and 'Torso' not in figure['slots']


@needs_node
def test_slots_said_to_be_hers_or_not_are_so_and_the_later_steps_are_told(tmp_path):
    rig, still = posed(tmp_path)
    out, left, _ = looked(tmp_path, rig, still)
    assert left < -400 and 'listed' not in out, 'the lamp moves with her'
    out, left, _ = looked(tmp_path, rig, still, not_hers=['02-Lamp'])
    assert left > -200 and out['listed'] == {'not_hers': ['02-Lamp']}


@needs_node
def test_a_take_may_show_a_body_without_a_head_beside_the_room(tmp_path):
    bones = BONES + [('legs', 'cam', 0, 100)]
    body = [('02-Jacket', 'legs', (-100, 180, 100, 300), (70, 90, 170)),
            ('02-Skirt_front', 'legs', (-110, 40, 110, 180), (90, 90, 170)),
            ('02-Belt', 'cam', (-100, 150, 100, 170), (40, 40, 40))]
    rig, still = posed(tmp_path, slots=SLOTS[:1] + body + SLOTS[6:], bones=bones)
    moments = binding.Moments(scene.Scene(rig, still), 1, 1)
    _, _, figure, _ = dressing._figure_of(rig, still, None)
    assert {'02-Jacket', '02-Skirt_front', '02-Belt'} <= figure['slots'] and 'BG_Wall' not in figure['slots']
    assert not {'Torso', 'Face'} & figure['slots'] and {'Torso', 'Face'} <= moments.away


@needs_node
@pytest.mark.parametrize('on_her, taken', [(0., False), (.9, True)], ids=['seen round her', 'seen on her'])
def test_what_lies_behind_her_for_the_most_part_is_hers_only_when_what_shows_of_it_lies_on_her(tmp_path, on_her, taken):
    bones = BONES + [('legs', 'cam', 0, 100)]
    body = [('City', 'cam', (-110, 100, 110, 310), (60, 60, 60)), ('02-Jacket', 'legs', (-100, 110, 100, 300), (70, 90, 170))]
    rig, still = posed(tmp_path, slots=SLOTS[:1] + body + SLOTS[6:], bones=bones)
    hers = {'City': on_her, '02-Jacket': 1.}
    assert ('City' in dressing._figure_of(rig, still, None, hers)[2]['slots']) == taken


@needs_node
def test_a_table_the_rig_hung_on_her_and_what_lies_on_it_are_not_hers(tmp_path):
    set_out = [('02-Table', '02_hip', (-700, 0, -100, 150), (170, 130, 100)),
               ('02-Brush', '02_hip', (-500, 50, -420, 100), (40, 40, 40)),
               ('02-Bar', '02_hip', (-600, 110, -97, 140), (60, 60, 60)),
               ('02-Brush_bloom', '02_hip', (-600, 30, -300, 170), (255, 255, 255, 90))]
    rig, still = posed(tmp_path, slots=SLOTS + set_out)
    _, _, figure, _ = dressing._figure_of(rig, still, None)
    assert '02-Torso' in figure['slots']
    assert not {'02-Table', '02-Brush', '02-Bar', '02-Brush_bloom'} & figure['slots'], 'the bar meets her a little and lies there'
