"""Rules of a whole new figure that one short slip would break, each on a picture or a few values made for it."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('cv2')
from PIL import Image  # noqa: E402

from spine_artist import edit, pose, runtime  # noqa: E402
from spine_artist.repose import limb, limbs, scene as scenes, under, whole  # noqa: E402
from spine_artist.repose.masks import grow, wear  # noqa: E402
from spine_artist.repose.scene import as_image  # noqa: E402
from test_ground import SIZE, box, scene  # noqa: E402
from test_repose_rules import INK, SKIN, box as box_of  # noqa: E402
from test_whole import ALL, HAIR, HEAD, WALL, given  # noqa: E402


def _cloth() -> limbs.Carried:
    """How a sheet hangs, made without a rig: a test tells it all that it needs."""
    cloth = limbs.Carried.__new__(limbs.Carried)
    cloth.gives = True
    return cloth


def _put(monkeypatch, tmp_path, floats):
    """`put` where the plan finds the locks of `floats` adrift, one set at each try, and then none: what it answers, and what each
    try was given."""
    place = [0, 0, SIZE[1], SIZE[0]]
    told = given(wrong=[], hers=None, others=[], front=['Hair_1', 'Hair_2'], place=place, size=[SIZE[1], SIZE[0]], round=place)
    (tmp_path / 'judge.json').write_text(json.dumps(told))
    for name, mode in (('start.png', 'RGB'), ('free.png', 'L'), ('round.png', 'RGB')):
        Image.new(mode, (SIZE[1], SIZE[0])).save(tmp_path / name)
    at, tries, left = scene(('wall', ALL, WALL)), [], list(floats)

    def planned(*a):
        tries.append((a[-1], a[4].ends))
        if left:
            raise whole.Afloat(left.pop(0))
        return SimpleNamespace(turns=[], notes={'drawn': None, 'scene': None})

    monkeypatch.setattr(whole.dressing, '_figure_of', lambda *a, **k: (at, None, {}, {}))
    monkeypatch.setattr(whole, '_bared', lambda *a: SimpleNamespace(room=at.picture(), ends=None))
    monkeypatch.setattr(whole, '_masks', lambda *a: {})
    monkeypatch.setattr(whole, '_ends', lambda *a: 'where her old clothes ended')
    monkeypatch.setattr(whole, '_drawing', lambda *a: None)
    monkeypatch.setattr(whole, 'planned', planned)
    monkeypatch.setattr(whole.planning, 'save', lambda *a: None)
    monkeypatch.setattr(whole.checks, 'check', lambda *a, **k: {'still': {'share': 0}, 'empty': {'pixels': 0}})
    still = Image.new('RGBA', (SIZE[1], SIZE[0]))
    monkeypatch.setattr(whole.checks, 'Player', lambda *a: SimpleNamespace(picture=lambda *_: still))
    return whole.put(None, None, tmp_path, None, None, tmp_path / 'out'), tries


def test_every_lock_that_floats_once_another_is_gone_goes_too_until_nothing_new_is_told(monkeypatch, tmp_path):
    out, tries = _put(monkeypatch, tmp_path, [{'Hair_1'}, {'Hair_2'}])
    assert out['wrong'] == [] and len(tries) == 3
    last, ends = tries[-1]
    assert last['gone'] == ['Hair_1', 'Hair_2'] == last['loose'] and last['front'] == [] and ends == 'where her old clothes ended'
    # (the same lock again is nothing new: it would go on for ever)
    with pytest.raises(whole.Afloat, match='Hair_1'):
        _put(monkeypatch, tmp_path, [{'Hair_1'}, {'Hair_1'}])


def test_which_pieces_are_her_face_goes_on_from_the_small_drawing_to_the_large_one(monkeypatch, tmp_path):
    at = scene(('wall', ALL, WALL))
    told = given(place=[0, 0, 400, 300], size=[400, 300], head=HEAD, her_face=['Cheek_01'],
                 **dict.fromkeys(('props', 'front', 'hers', 'wrist', 'tone', 'joints')))
    (tmp_path / 'show.json').write_text(json.dumps(told))
    monkeypatch.setattr(whole.dressing, '_figure_of', lambda *a, **k: (at, None, {}, {}))
    monkeypatch.setattr(whole, '_bared', lambda *a: SimpleNamespace(room=at.picture(), thick=20.))
    monkeypatch.setattr(whole, '_masks', lambda *a: {})
    monkeypatch.setattr(whole, '_drawing', lambda *a: as_image(at.picture()))
    monkeypatch.setattr(whole, '_read', lambda *a: (SimpleNamespace(hers=ALL & False), ALL & False))
    monkeypatch.setattr(whole, '_ends', lambda *a: ALL & False)
    monkeypatch.setattr(whole, '_again', lambda *a: {})
    monkeypatch.setattr(whole, '_afloat', lambda *_: set())
    whole.judge(None, None, tmp_path, None, None, tmp_path)
    assert json.loads((tmp_path / 'judge.json').read_text()).get('her_face') == ['Cheek_01']


def test_the_hair_behind_her_is_put_right_without_painting_on_the_callers_drawing():
    hair, neck = box(40, 40, 150, 280), box(180, 40, 240, 280)
    at = scene(('wall', ALL, WALL), ('Hair_back', hair, HAIR))
    drawn = at.picture()
    drawn[box(40, 40, 360, 280)] = np.array(HAIR) * .95        # (drawn anew, a shade darker, up to her)
    drawn[grow(neck, 2)], drawn[neck] = INK, SKIN
    clothes = SimpleNamespace(old=set(), bare=at.picture(), worn=ALL)
    her = SimpleNamespace(clothes=clothes, scene=at, ahead=ALL & False, mends=(), thick=40.)
    was = drawn.copy()
    found = {'hair': box(40, 40, 360, 280) & ~grow(neck, 2)}
    again = whole._in_her_hair(her, {'slots': ['Hair_back']}, grow(neck, 2), found, drawn)[1]
    assert drawn.dtype == np.float32 and again.any()
    assert np.array_equal(drawn, was)


def test_she_goes_on_up_to_a_lock_without_painting_on_the_callers_drawing():
    hers, strip = box(100, 60, 300, 280), box(198, 60, 201, 280)
    drawn = np.full(SIZE + (3,), WALL, np.float32)
    drawn[hers & ~strip] = SKIN
    was = drawn.copy()
    out, more = whole._up_to_her_locks(drawn, hers & ~strip, strip)
    assert drawn.dtype == np.float32 and more[box(198, 80, 201, 260)].all() and np.abs(out[150, 199] - SKIN).max() < 3
    assert np.array_equal(drawn, was)


def test_specks_beside_her_fingers_on_the_lock_behind_them_do_not_make_the_space_between_two_hers():
    one, other = box(150, 60, 180, 260), box(190, 60, 220, 260)
    fingers, lock, specks = one | other | box(150, 240, 220, 290), box(110, 0, 280, 210), ALL & False
    for x in (183, 186):        # (just past the line round the one finger, and round the other)
        for y in range(70, 200, 14):
            specks |= box(x, y, x + 1, y + 10)
    drawn, room = np.full(SIZE + (3,), WALL, np.float32), np.full(SIZE + (3,), WALL, np.float32)
    drawn[lock], drawn[fingers], drawn[fingers & ~wear(fingers, 3)] = HAIR, SKIN, INK
    shown = SimpleNamespace(thick=40., hung=lock, clothes=SimpleNamespace(bare=room))
    _, body, _ = whole._under_her_locks(shown, drawn, fingers | specks, lock & ~fingers, fingers, limb=fingers)
    assert body[fingers].all()
    assert not body[box(181, 80, 189, 190)].any()


def test_an_outline_that_turns_away_as_soon_as_it_goes_under_a_lock_is_still_a_way_to_follow():
    size = 200, 200
    hers = box_of(20, 100, 90, 160, size) | box_of(90, 5, 150, 160, size)
    over, beside, head = box_of(88, 0, 92, 150, size), box_of(92, 0, 120, 150, size), np.zeros(size, bool)
    drawn = np.where(hers[..., None], 110, 210).astype(np.float32) * np.ones(3, np.float32)
    room, sure = np.full(size + (3,), 210, np.float32), ~hers & ~(over | beside)
    _, out = under.whole(drawn, hers.copy(), over, beside, head, room, sure, 100)
    assert out[box_of(20, 100, 80, 160, size)].all()


def test_the_foot_of_the_leg_behind_goes_with_that_leg():
    size = 500, 300
    skirt = box_of(60, 50, 240, 150, size)
    legs = box_of(85, 150, 115, 440, size) | box_of(165, 150, 195, 440, size)
    feet = [box_of(x - 20, 440, x + 20, 470, size) for x in (100, 180)]
    soles = feet[0] | feet[1]
    hers = skirt | legs | soles
    drawn = np.where(hers[..., None], 120, 220).astype(np.float32) * np.ones(3, np.float32)
    lines = [np.array([(x, 100.), (x, 280), (x, 445)]) for x in (100, 180)]
    behind, before = limbs.legs_apart(drawn, hers, legs | soles, soles, np.zeros(size, bool), lines, 30.)
    assert behind[feet[0]].mean() > .97 and not behind[feet[1]].any()
    assert before[feet[1]].mean() > .97 and not before[feet[0]].any()


def _resting_hands(held, gives=True) -> np.ndarray:
    """How much of the leg's bone the hand on it has when that leg swings. Each of the `held` is named: the hidden trunk, the hands
    on the leg, the roots of the arm."""
    turn = np.radians(8)
    matrix = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    swung = [*matrix.ravel().tolist(), *(np.array((100., 600.)) - matrix @ (100., 600.)).tolist()]
    rest = [1., 0, 0, 1, 0, 0]
    same = lambda points, place: np.asarray(points, float)
    moments = SimpleNamespace(names=['trunk', 'leg'], scale=1., still={'bones': [rest, rest]},
                              frames={'a': {'bones': [rest, swung]}},
                              world=same, pixels=same)
    size = 700, 400

    def on(bone):
        return lambda points: np.repeat(np.eye(2)[None, bone], len(points), 0)

    places = {'hidden trunk': (np.zeros(size, bool), on(0)), 'hands': (box_of(80, 270, 130, 330, size), on(1)),
              'roots': (box_of(80, 180, 130, 210, size), on(0))}
    cloth = _cloth()
    cloth.scene, cloth.moments, cloth._field, cloth.turning = SimpleNamespace(everything=None), moments, None, ()
    cloth.region, cloth.held, cloth.gives = box_of(80, 180, 130, 330, size), [places[name] for name in held], gives
    return cloth(cloth.region)(np.array([[105., y] for y in (275, 290, 305, 320)]))[:, 1]


def test_hands_that_rest_on_her_leg_stay_on_it_when_that_swings():
    assert _resting_hands(['hands', 'roots'], gives=False).min() > .99


def test_her_hands_do_not_give_way_in_place_of_a_trunk_that_her_arms_hide():
    assert _resting_hands(['hidden trunk', 'hands', 'roots']).min() > .99


def test_of_the_sheet_of_a_hand_on_her_crossed_leg_nothing_is_told_to_give_way(monkeypatch):
    """The steps that take her limbs apart are left out."""
    none, arm, leg = ALL & False, box(100, 60, 130, 200), box(100, 160, 300, 260)
    hands, asked = arm & leg, []

    def carried(*a, **k):
        asked.append((a[4], k.get('gives', True)))
        return lambda spot: None

    monkeypatch.setattr(whole.outfit, 'bodily', lambda *a: set())
    monkeypatch.setattr(whole.outfit, '_hangs_on', lambda *a: 0)
    monkeypatch.setattr(whole.outfit, 'Cloth', lambda *a: lambda spot: None)
    monkeypatch.setattr(whole.swing, 'add', lambda *a: None)
    stubs = {'resting': lambda *a: whole.limbs.Resting([], [], []), 'taken_apart': lambda *a: (arm, leg),
             'on_the_leg': lambda *a: (arm, hands), 'hers_at': lambda *a: 'Body', 'turning': lambda *a: [],
             'with_the_leg': lambda *a: None, 'Carried': carried}
    for name, stub in stubs.items():
        monkeypatch.setattr(whole.limbs, name, stub)
    her = SimpleNamespace(clothes=SimpleNamespace(old={'coat'}, groups={'trunk': ['coat']}, hands=set()), thick=20., trunk=arm,
                          level=3., over=[])
    read = SimpleNamespace(holds=none, limb=arm)
    at, moments, parts = SimpleNamespace(size=SIZE), SimpleNamespace(names=[]), {'trunk': {'slots': []}}
    whole._hung(at, moments, {}, parts, her, arm | leg, read, None, {}, np.zeros((17, 3)), True, lambda *a: None)
    of_the_hand = [gives for region, gives in asked if region is arm]
    assert of_the_hand == [False]


def test_a_long_thing_in_her_hand_turns_with_the_hand_and_does_not_bend_along_her_arm():
    size, rest = (400, 400), [1., 0, 0, 1, 0, 0]
    # (her forearm is raised from the elbow to the wrist, and the stick in her hand reaches down beside it)
    line = np.array([[100., 380], [100, 300], [100, 180], [100, 135]])
    arm, hand, stick = box_of(75, 130, 125, 380, size), box_of(75, 135, 125, 185, size), box_of(128, 120, 142, 300, size)
    how = limbs.Resting([], [(arm, line, ['upper', 'fore', 'hand'], box_of(75, 135, 125, 300, size), hand)], [])
    limbs.holding(how, stick, hand)
    (spot, joints, _, *where), = how.free
    moments = SimpleNamespace(names=['trunk', 'upper', 'fore', 'hand'], scale=1., still={'bones': [rest] * 4}, frames={},
                              world=lambda points, place: np.asarray(points, float))
    trunk = box_of(20, 250, 60, 380, size)
    cloth = _cloth()
    cloth.scene, cloth.moments, cloth._field = SimpleNamespace(everything=None), moments, None
    cloth.region = spot | box_of(20, 250, 70, 380, size)
    cloth.held = [(trunk, lambda points: np.repeat([[1., 0, 0, 0]], len(points), 0))]
    cloth.turning = [(spot, joints, [1, 2, 3], *where)]
    weigh = cloth(spot)
    assert weigh(np.array([[135., y] for y in (140, 180, 210, 240, 270, 295)]))[:, 3].min() > .99
    assert weigh(np.array([[90., 240]]))[0, 2] > .9, 'and her forearm goes with its own bone'


def test_a_hand_beyond_what_the_camera_shows_is_not_missed(monkeypatch, tmp_path):
    at, joints = scene(('wall', ALL, WALL)), [[0., 0., 0.] for _ in range(17)]
    # (her wrists: one in the view, and one right of it, still in the still)
    joints[9], joints[10] = [100., 150., .9], [300., 150., .9]
    told = given(place=[0, 0, 200, 300], size=[200, 300], head=HEAD, wrist=20.,
                 **dict.fromkeys(('props', 'front', 'hers', 'tone', 'joints')))
    (tmp_path / 'show.json').write_text(json.dumps(told))
    monkeypatch.setattr(whole.dressing, '_figure_of', lambda *a, **k: (at, None, {}, {}))
    monkeypatch.setattr(whole.dressing, '_joints', lambda *a: joints)
    monkeypatch.setattr(whole, '_bared', lambda *a: SimpleNamespace(room=at.picture(), thick=20.))
    monkeypatch.setattr(whole, '_masks', lambda *a: {})
    monkeypatch.setattr(whole, '_drawing', lambda *a: as_image(at.picture()))
    monkeypatch.setattr(whole, '_read', lambda *a: (SimpleNamespace(hers=ALL & False), ALL & False))
    monkeypatch.setattr(whole, '_ends', lambda *a: ALL & False)
    monkeypatch.setattr(whole, '_again', lambda *a: {})
    monkeypatch.setattr(whole, '_afloat', lambda *_: set())
    out = whole.judge(None, None, tmp_path, None, None, tmp_path, joints=tmp_path / 'joints.json')
    # (the one in the view, where no hand is drawn, is still missed)
    assert out['said']['hands'] == {'fingers': {}, 'odd': 1}


def test_what_is_told_to_be_none_of_hers_is_none_of_hers_though_her_figure_counted_it(monkeypatch):
    groups = ('arm_L', 'arm_R', 'leg_L', 'leg_R', 'trunk')
    monkeypatch.setattr(limb, '_in_sight', lambda scene_: {})
    monkeypatch.setattr(pose, 'figure', lambda *a, **k: {'slots': {'girl', 'doll'}, 'head_slots': set(), 'head': 0,
                                                         'others': {'slots': set(), 'bones': set()}})
    monkeypatch.setattr(pose, 'groups', lambda *a: {name: {'slots': set(), 'held': set()} for name in groups})
    moments = SimpleNamespace(away=frozenset(), spans=[], rig={'slots': [], 'bones': []}, still=None, listed={'not_hers': {'doll'}})
    assert limb._figure(None, moments)[0]['slots'] == {'girl'}


def test_an_effect_on_her_or_a_shot_of_her_is_no_being_beside_her_and_a_cat_is():
    names = [f'{word}_{part}' for word in ('Blur', 'Cut', 'OP', 'Glow', 'Cat') for part in ('Head', 'Body')]
    rig = {'slots': [{'name': name} for name in names + [f'Ribbon_{n}' for n in range(20)]]}
    assert limb.creatures(rig) == {'cat': {'Cat_Head', 'Cat_Body'}}


def test_a_skeleton_of_the_room_that_shows_nothing_at_the_moment_is_left_out(monkeypatch, tmp_path):
    for name in ('hers', 'mist', 'sky'):
        (tmp_path / f'{name}.skel').write_bytes(b'')
        (tmp_path / f'{name}.atlas').write_text('')
    shows, composed = {'hers': [], 'mist': [], 'sky': [{'slot': 'cloud'}]}, []

    def posed(script, atlas, skel, *_):
        return SimpleNamespace(returncode=0, stderr='', stdout=json.dumps({'attachments': shows[skel.stem], 'pages': []}))

    monkeypatch.setattr(runtime, 'node', posed)
    monkeypatch.setattr(pose, 'frames', lambda *a, **k: {'animations': {'Idle_01': 1.}})
    monkeypatch.setattr(pose, 'idle_name', lambda *a: 'Idle_01')
    monkeypatch.setattr(scenes, 'compose', lambda geometry, *a, **k: composed.append(geometry) or SimpleNamespace(image='the room'))
    seen = SimpleNamespace(density=1., geometry={'textureDensity': 1.}, frame=(0, 0, 4, 4))
    room = lambda: scenes._room_picture(tmp_path, tmp_path / 'hers.skel', {'animation': None, 'time': 0.}, seen)
    assert room() == 'the room' and composed[0]['attachments'] == [{'slot': 'cloud'}]
    shows['sky'] = []
    assert room() is None
    # (she herself has to show something)
    with pytest.raises(edit.EditError, match='shows nothing'):
        edit._posed_scene(tmp_path, 'hers.skel', None, 0.)
