import numpy as np

from spine_artist import pose


def test_the_figure_is_what_hangs_under_the_heads_highest_ancestor_that_is_not_the_scene():
    bones = [{'name': 'root', 'parent': None}, {'name': 'BG', 'parent': 0}, {'name': 'Hip', 'parent': 0},
             {'name': 'Head_01', 'parent': 2}, {'name': 'Hair_01', 'parent': 3}, {'name': 'Halo_01', 'parent': 2},
             {'name': 'Arm', 'parent': 2}]
    slots = [{'name': 'room', 'bone': 1}, {'name': 'body', 'bone': 2}, {'name': 'face', 'bone': 3},
             {'name': 'hair', 'bone': 4}, {'name': 'halo', 'bone': 5}, {'name': 'arm', 'bone': 6}]
    box = lambda x0, y0, x1, y1: {'attachment': 'a', 'vertices': [x0, y0, x1, y0, x1, y1, x0, y1]}
    frame = {'slots': {'room': box(0, 0, 1000, 600), 'body': box(400, 100, 600, 400), 'face': box(450, 400, 550, 500),
                       'hair': box(440, 420, 560, 520), 'halo': box(520, 500, 600, 560), 'arm': box(380, 200, 420, 380)}}
    fig = pose.figure({'bones': bones, 'slots': slots}, frame)
    assert fig['root'] == 2 and fig['head'] == 3
    assert fig['slots'] == {'body', 'face', 'hair', 'halo', 'arm'} and fig['head_slots'] == {'face', 'hair', 'halo'}
    assert pose.figure({'bones': bones[:3], 'slots': slots[:2]}, frame) is None


def test_the_figure_is_taken_apart_into_head_trunk_and_limbs():
    from spine_artist.pose import groups

    bones = ['root', 'Hip', 'Spine', 'Head', 'Hair_01', 'R_Shoulder', 'R_UpperArm', 'R_Hand', 'L_Thigh', 'L_Foot']
    parent = [None, 0, 1, 2, 3, 2, 5, 6, 1, 8]
    rig = {'bones': [{'name': n, 'parent': p} for n, p in zip(bones, parent)],
           'slots': [{'name': n, 'bone': bones.index(b)} for n, b in (
               ('Body', 'Spine'), ('Face', 'Head'), ('Hair', 'Hair_01'), ('R_Sleeve', 'R_UpperArm'),
               ('R_Cuff_Strap', 'R_Hand'), ('R_Hand_Lap', 'Hip'), ('L_Hand_Chin', 'Head'), ('L_Shoe', 'L_Foot'),
               ('Skirt', 'Hip'))]}
    fig = {'bones': set(range(1, 10)), 'head_bones': {3, 4},
           'slots': {s['name'] for s in rig['slots']}, 'head_slots': {'Face', 'Hair', 'L_Hand_Chin'}}
    parted = groups(rig, fig)
    assert parted['arm_R']['slots'] == {'R_Sleeve', 'R_Cuff_Strap', 'R_Hand_Lap'}, 'a hand on the lap is still the arm'
    assert parted['arm_L']['slots'] == {'L_Hand_Chin'}, 'a hand at the chin is still the arm'
    assert parted['leg_L']['slots'] == {'L_Shoe'}
    assert parted['head']['slots'] == {'Face', 'Hair'}
    assert parted['trunk']['slots'] == {'Body', 'Skirt'}
    assert parted['trunk']['bones'] == {1, 2}, 'the trunk never takes a limb\'s or the head\'s bones'
    assert parted['arm_R']['bones'] == {5, 6, 7}


def test_what_a_hand_holds_goes_with_its_arm():
    from spine_artist.pose import groups

    bones = ['root', 'Hip', 'Spine', 'Head', 'R_UpperArm', 'R_Hand', 'Pen', 'Desk']
    parent = [None, 0, 1, 2, 2, 4, 0, 0]
    slots = (('Desk', 'Desk'), ('Body', 'Spine'), ('R_Sleeve', 'R_UpperArm'), ('R_Hand_Back', 'R_Hand'),
             ('Pen', 'Pen'), ('R_Hand_Front', 'R_Hand'), ('Face', 'Head'))
    # the pen's bone follows the hand (a constraint); the desk's and the mirror's follow nothing of the arm
    rig = {'bones': [{'name': n, 'parent': p} for n, p in zip(bones, parent)],
           'slots': [{'name': n, 'bone': bones.index(b)} for n, b in slots], 'follows': [[6, 5]]}
    square = lambda x, y, r: [x - r, y - r, x + r, y - r, x + r, y + r, x - r, y + r]
    frame = {'order': [n for n, _ in slots],
             'slots': {'Desk': {'vertices': square(10, 10, 20)}, 'Body': {'vertices': square(0, 50, 20)},
                       'R_Sleeve': {'vertices': square(20, 40, 8)}, 'R_Hand_Back': {'vertices': square(12, 14, 4)},
                       'Pen': {'vertices': square(13, 15, 5)}, 'R_Hand_Front': {'vertices': square(12, 14, 4)},
                       'Face': {'vertices': square(0, 80, 10)}}}
    fig = {'bones': {1, 2, 3, 4, 5}, 'head_bones': {3}, 'slots': {'Body', 'R_Sleeve', 'R_Hand_Back', 'R_Hand_Front', 'Face'},
           'head_slots': {'Face'}}
    parted = groups(rig, fig, frame)
    assert parted['arm_R']['held'] == {'Pen'}, 'drawn between the hand\'s parts, lying on them and led by the hand'
    assert 'Pen' in parted['arm_R']['slots'] and 'Desk' not in parted['arm_R']['slots'], 'the desk lies under the hand'
    assert parted['arm_L']['held'] == set()
    assert groups(rig, fig)['arm_R']['held'] == set(), 'without the frame nothing is taken as held'
    # the room drawn between the hand's parts and over it (a mirror the fingers lie on, the room's own background) is
    # led by nothing of the arm: it stays the room's, and so does an item the rig lets follow nothing
    for follows in ([], [[6, 7]]):
        loose = rig | {'follows': follows}
        assert groups(loose, fig, frame)['arm_R']['held'] == set()
    mirror = rig | {'slots': rig['slots'][:4] + [{'name': 'BG_Mirror', 'bone': 7}] + rig['slots'][4:]}
    seen = frame | {'order': frame['order'][:4] + ['BG_Mirror'] + frame['order'][4:],
                    'slots': frame['slots'] | {'BG_Mirror': {'vertices': square(10, 10, 30)}}}
    assert groups(mirror, fig, seen)['arm_R']['held'] == {'Pen'}
    # nor a glow or a shadow the hand lets follow it
    for name, blend in (('Glow', 1), ('Pen_Shadow', 0)):
        lit = rig | {'slots': [s | ({'name': name, 'blend': blend} if s['name'] == 'Pen' else {}) for s in rig['slots']]}
        shown = frame | {'order': [name if n == 'Pen' else n for n in frame['order']],
                         'slots': {(name if n == 'Pen' else n): v for n, v in frame['slots'].items()}}
        assert groups(lit, fig, shown)['arm_R']['held'] == set(), name


def test_a_hand_clasped_under_the_other_is_still_its_own_arm_s():
    from spine_artist.pose import groups

    # the right hand's bones hang under the left hand's (the hands clasped), a ring on the right hand unnamed
    bones = ['root', 'Hip', 'Spine', 'Head', 'L_UpperArm', 'L_Hand_01', 'R_UpperArm', 'R_Hand_01', 'R_Finger', 'Ring']
    parent = [None, 0, 1, 2, 2, 4, 2, 5, 7, 8]
    slots = (('Body', 'Spine'), ('L_Sleeve', 'L_UpperArm'), ('L_Hand', 'L_Hand_01'), ('R_Sleeve', 'R_UpperArm'),
             ('R_Hand', 'R_Hand_01'), ('Ring', 'Ring'), ('Face', 'Head'))
    rig = {'bones': [{'name': n, 'parent': p} for n, p in zip(bones, parent)],
           'slots': [{'name': n, 'bone': bones.index(b)} for n, b in slots]}
    fig = {'bones': set(range(1, 10)), 'head_bones': {3}, 'slots': {n for n, _ in slots}, 'head_slots': {'Face'}}
    parted = groups(rig, fig)
    assert parted['arm_L']['bones'] == {4, 5}
    assert parted['arm_R']['bones'] == {6, 7, 8, 9}
    assert parted['arm_L']['slots'] == {'L_Sleeve', 'L_Hand'}
    assert parted['arm_R']['slots'] == {'R_Sleeve', 'R_Hand', 'Ring'}, 'what rides the right hand is the right arm\'s'


def test_an_arm_hangs_from_the_bone_deepest_in_the_rig_not_from_the_hip_its_hand_rides():
    # root > hip > chest > upper arm > forearm; the hand rides the hip (an IK target), a ribbon the root
    names = ['root', 'hip', 'chest', 'upper', 'fore', 'hand', 'finger', 'ribbon']
    parents = [None, 0, 1, 2, 3, 1, 5, 0]
    rig = {'bones': [{'name': n, 'parent': p} for n, p in zip(names, parents)]}
    assert pose._shoulder(rig, {3, 4, 5, 6, 7}) == 3, 'the upper arm, though the hand has as many bones under it'
    assert pose._shoulder(rig, {5, 6}) == 5
    assert pose._shoulder(rig, set()) is None


def _shouldered():
    bones = ['root', 'Hip', 'Spine', 'Head', 'L_Shoulder', 'L_UpperArm', 'L_Hand', 'L_Shoulder_Frill']
    parent = [None, 0, 1, 2, 2, 4, 5, 2]
    slots = (('Body', 'Spine'), ('L_Shoulder_Frill_01', 'L_Shoulder_Frill'), ('L_Shoulder_Strap', 'L_UpperArm'),
             ('L_Shoulder_Pad', 'Spine'), ('L_Sleeve', 'L_UpperArm'), ('Band', 'L_UpperArm'), ('Face', 'Head'))
    rig = {'bones': [{'name': n, 'parent': p} for n, p in zip(bones, parent)],
           'slots': [{'name': n, 'bone': bones.index(b)} for n, b in slots]}
    bound = lambda **shares: [[bones.index(b), w] for b, w in shares.items()]
    carried = {'Body': bound(Spine=1.), 'L_Shoulder_Frill_01': bound(Spine=.7, L_Shoulder_Frill=.3),
               'L_Shoulder_Strap': bound(Spine=.8, L_UpperArm=.2), 'L_Shoulder_Pad': bound(L_UpperArm=.6, Spine=.4),
               'L_Sleeve': bound(L_UpperArm=.7, Spine=.3), 'Band': bound(L_UpperArm=1.), 'Face': bound(Head=1.)}
    frame = {'order': [n for n, _ in slots],
             'slots': {n: {'vertices': [0, 0, 10, 0, 10, 10, 0, 10], 'bones': b} for n, b in carried.items()}}
    fig = {'bones': set(range(1, 8)), 'head_bones': {3}, 'slots': {n for n, _ in slots}, 'head_slots': {'Face'}}
    return rig, fig, frame


def test_a_shoulder_is_the_arms_only_where_the_arm_hangs_from_it_or_carries_the_part():
    rig, fig, frame = _shouldered()
    parted = pose.groups(rig, fig, frame)
    assert parted['arm_L']['bones'] == {4, 5, 6}, 'no arm hangs from the frill\'s bone, though it is named for the shoulder'
    assert parted['arm_L']['slots'] == {'L_Shoulder_Pad', 'L_Sleeve', 'Band'}, 'what the arm\'s bones carry most of'
    assert {'L_Shoulder_Frill_01', 'L_Shoulder_Strap', 'Body'} <= parted['trunk']['slots'], 'what the trunk carries stays its own'
    assert 7 in parted['trunk']['bones']
    # without the frame a part goes by the bone its slot rides
    assert pose.groups(rig, fig)['arm_L']['slots'] == {'L_Shoulder_Strap', 'L_Sleeve', 'Band'}


def test_an_arm_hangs_from_the_bone_that_carries_its_joint_with_the_trunk():
    bones = ['root', 'Hip', 'Chest', 'L_UpperArm', 'L_Elbow_IK', 'L_Elbow', 'L_ForeArm', 'L_Hand']
    parent = [None, 0, 1, 2, 2, 4, 5, 1]        # the hand rests on the lap and hangs from the hip
    rig = {'bones': [{'name': n, 'parent': p} for n, p in zip(bones, parent)], 'slots': []}
    arm = {3, 4, 5, 6, 7}
    frame = {'slots': {'L_Sleeve': {'bones': [[3, .6], [2, .4]]}, 'L_ForeArm_01': {'bones': [[6, 1.]]},
                       'L_Hand_01': {'bones': [[7, .5], [1, .5]]}}}
    assert pose._shoulder(rig, arm) == 4, 'by the tree alone, the root more of the arm hangs from'
    assert pose._shoulder(rig, arm, frame, ['L_Sleeve', 'L_ForeArm_01', 'L_Hand_01'], {1, 2}) == 3
    assert pose._shoulder(rig, arm, frame, ['L_ForeArm_01', 'L_Hand_01'], {1, 2}) == 4, 'a hand on the lap tells nothing'
    assert pose._bound(frame, 'L_Sleeve') == {3: .6, 2: .4} and pose._bound(frame, 'gone') is None
    assert pose._bound({'slots': {'L_Sleeve': {'vertices': []}}}, 'L_Sleeve') is None


def _desk_shadow(offset=(15, 70)):
    """An old limb, the desk (a shadow part's mesh), and the shadow the limb cast on it, moved by `offset`."""
    old = np.zeros((400, 400), bool)
    old[200:260, 100:220] = True
    desk = np.zeros((400, 400), bool)
    desk[250:350, 50:350] = True
    seen = (np.roll(np.roll(old, offset[1], 0), offset[0], 1) & desk).astype(np.float32)
    return old, desk, seen


def test_no_shadow_the_limb_owned_means_no_cast():
    old, desk, seen = _desk_shadow()
    assert pose.shadow_fit(old, np.zeros_like(seen), desk) is None
    # a shadow that is no copy of the limb (a bar far away across the desk) is not the limb's
    bar = np.zeros((400, 400), bool)
    bar[260:340, 50:70] = True
    assert (bar & desk).any()
    assert pose.shadow_fit(old, (bar & desk).astype(np.float32), desk) is None


def test_a_shadows_softness_is_the_ramp_of_its_own_edge():
    sharp = np.zeros((200, 200), np.float32)
    sharp[50:150, 50:150] = 1
    soft = pose._gauss(sharp, 4.)
    near = np.ones_like(sharp, bool)
    assert pose.shadow_softness(sharp, near) < .5
    assert 2.5 < pose.shadow_softness(soft, near) < 5.5


def test_how_much_of_a_shadow_a_limb_holds_is_measured_by_the_rigs_weights():
    quad = {'uvs': [0, 0, 1, 0, 1, 1, 0, 1], 'triangles': [0, 1, 2, 2, 3, 0]}
    hand, desk = 7, 1
    # the left edge sways with the hand, a little: the rest of its weight lies on the desk like the right edge's
    weights = [[desk, .8, hand, .2], [desk, 1.], [desk, .98, hand, .02], [desk, .6, hand, .4]]
    held = pose._held((20, 10), quad, weights, {hand})
    assert held.shape == (10, 20) and held[2, 0] > .9 and held[7, 0] > .9, 'held where the hand binds it at all'
    assert held[0, 19] < .1 and held[5, 10] > held[0, 19], 'not where only the desk does, less in between'
    assert pose._held((20, 10), quad, weights, {3}) is None, 'no vertex bound to those bones'
    assert pose._held((20, 10), quad, weights[:3], {hand}) is None, 'not this part\'s vertices'
    # what lies inside a shadow goes with the limb whose places it lies nearest to
    xs = (0, 10, 20, 30)
    uvs = [v for x in xs for v in (x / 30, 0, x / 30, 1)]
    quads = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 3, 2 * i + 2, 2 * i) for i in range(3)]
    shadow = {'uvs': uvs, 'triangles': [i for q in quads for i in q], 'vertices': [v for x in xs for v in (x, 0, x, 10)]}
    other = 8
    weights = [[desk, .9, hand, .1]] * 2 + [[desk, 1.]] * 4 + [[desk, .9, other, .1]] * 2
    held = pose._held((30, 10), shadow, weights, {hand}, others={other})
    assert held[5, 0] > .9 and held[5, 9] > .9, 'the hand\'s end, and what lies nearer it than the other arm'
    assert held[5, 20] < .1 and held[5, 29] < .1, 'what lies nearer the other arm is not the hand\'s'


def test_a_limbs_shadow_is_measured_as_the_limb_moved():
    old, desk, seen = _desk_shadow()
    fit = pose.shadow_fit(old, seen, desk)
    assert fit is not None and fit['fit'] > .9
    assert abs(fit['offset'][0] - 15) <= 4 and abs(fit['offset'][1] - 70) <= 4


def test_a_texel_is_laid_on_the_pixel_it_falls_in():
    # the map tells where a texel's middle falls, a pixel's middle half a pixel in: one texel a pixel, none shifted,
    # none left out
    xs = np.arange(6)
    mp = {'x': xs, 'y': np.zeros(6, int), 'xy': np.stack([xs + .5, np.full(6, 2.5)], -1)}
    px, py, rows = pose._drawn(np.full((1, 6), 255, np.uint8), mp, [0, 0, 6, 4])
    assert px.tolist() == [0, 1, 2, 3, 4, 5] and set(py.tolist()) == {2} and len(rows) == 6


def test_a_bow_on_a_dress_is_clothing():
    assert pose._label('Ribbon_Bow') == 'top' and pose._label('Bow_Tie') == 'top' and pose._label('R_Gun') == 'weapon'


# -- the principle: a pose edit takes from the drawing only the new limb and what the rig lacks where the old one lay --------


W, H = 200, 120


NEW_LIMB = (150, 4, 189, 26)


def test_a_sleeve_the_rig_hangs_beside_the_figure_is_the_arms_by_its_weights_but_not_its_shadow_or_glow():
    from spine_artist.pose import groups

    bones = ['root', 'PC', 'Hip', 'Spine', 'Head', 'L_UpperArm', 'L_Hand']
    parent = [None, 0, 0, 2, 3, 3, 5]
    slots = (('Body', 'Spine'), ('L_Arm', 'L_UpperArm'), ('L_Hand', 'L_Hand'), ('L_Outerwear', 'PC'),
             ('L_Arm_Shadow', 'PC'), ('L_Glow', 'PC'), ('Face', 'Head'))
    rig = {'bones': [{'name': n, 'parent': p} for n, p in zip(bones, parent)],
           'slots': [{'name': n, 'bone': bones.index(b), 'blend': 1 if n == 'L_Glow' else 0} for n, b in slots]}
    square = [0, 0, 1, 0, 1, 1, 0, 1]
    on_arm = {'vertices': square, 'bones': [[5, .8], [3, .2]]}
    frame = {'order': [n for n, _ in slots],
             'slots': {'Body': {'vertices': square, 'bones': [[3, 1.]]}, 'L_Arm': on_arm, 'L_Hand': on_arm,
                       'L_Outerwear': on_arm, 'L_Arm_Shadow': on_arm, 'L_Glow': on_arm,
                       'Face': {'vertices': square, 'bones': [[4, 1.]]}}}
    fig = {'bones': {2, 3, 4, 5, 6}, 'head_bones': {4}, 'slots': {'Body', 'L_Arm', 'L_Hand', 'Face'},
           'head_slots': {'Face'}}
    arm = groups(rig, fig, frame)['arm_L']
    assert 'L_Outerwear' in arm['slots'] and 'L_Outerwear' in arm['held'], 'it hangs beside the figure, so it is added'
    assert not {'L_Arm_Shadow', 'L_Glow'} & arm['slots'], 'a shadow is cast on the room, a glow is no paint of it'
    assert 'L_Outerwear' not in groups(rig, fig)['arm_L']['slots'], 'without the weights nothing beside is taken'


def test_effects_and_lights_are_told_by_blend_and_by_name():
    a = lambda slot, blend=0: {'slot': slot, 'blend': blend}
    got = pose.effects([a('B_Softlight', 1), a('Shade', 2), a('FX_BG_sofa_04_Bloom_02'), a('01-boke_01'), a('L_eye_highlight_01'),
                        a('Intro_snow_03'), a('Particle_01_A'), a('Body'), a('L_Arm_01'), a('Halo'), a('R_Hair_03'), a('Flower')])
    assert got == {'B_Softlight', 'Shade', 'FX_BG_sofa_04_Bloom_02', '01-boke_01', 'L_eye_highlight_01', 'Intro_snow_03', 'Particle_01_A'}




def _rig(bones, slots):
    """A rig from (bone, parent) and (slot, bone) by name."""
    names = [n for n, _ in bones]
    return {'bones': [{'name': n, 'parent': None if p is None else names.index(p)} for n, p in bones],
            'slots': [{'name': n, 'bone': names.index(b)} for n, b in slots]}


def _square(x, y, r):
    return [x - r, y - r, x + r, y - r, x + r, y + r, x - r, y + r]


def _sides(rig, words=pose.ARM_PART):
    return {rig['bones'][i]['name']: side for i, side in pose._bone_sides(rig, words).items()}


def test_a_limbs_bone_is_of_the_side_its_slots_are_named_for():
    bones = [('root', None), ('L_Arm', 'root'), ('L_Hand', 'L_Arm'), ('R_Arm', 'root'), ('R_Hand', 'R_Arm')]
    plain = _rig(bones, [('L_Hand_01', 'L_Hand'), ('R_Hand_01', 'R_Hand')])
    assert _sides(plain) == {'L_Arm': 'L', 'L_Hand': 'L', 'R_Arm': 'R', 'R_Hand': 'R'}
    crossed = _rig(bones, [('R_Hand_01', 'L_Hand'), ('R_Sleeve', 'L_Arm'), ('L_Hand_01', 'R_Hand')])
    assert _sides(crossed) == {'L_Arm': 'R', 'L_Hand': 'R', 'R_Arm': 'L', 'R_Hand': 'L'}, 'every bone named for the other side'
    # one bone in the middle of a limb named for the other side is of the bones above and under it
    odd = _rig([('root', None), ('L_Arm', 'root'), ('R_ForeArm', 'L_Arm'), ('L_Hand', 'R_ForeArm')], [('L_Hand_01', 'L_Hand')])
    assert _sides(odd) == {'L_Arm': 'L', 'R_ForeArm': 'L', 'L_Hand': 'L'}


def test_hair_and_a_bag_on_an_arm_are_not_the_arms_but_what_a_hand_holds_is():
    rig = _rig([('root', None), ('Hip', 'root'), ('Head', 'Hip'), ('L_Arm', 'Hip'), ('Hair_L', 'L_Arm'), ('Bag', 'L_Arm'),
                ('L_Hand', 'L_Arm'), ('Handbag', 'L_Hand')],
               [('Body', 'Hip'), ('Face', 'Head'), ('L_Sleeve', 'L_Arm'), ('Side_hair', 'Hair_L'), ('Bag_01', 'Bag'),
                ('L_Hand_01', 'L_Hand'), ('Handbag_01', 'Handbag')])
    fig = {'bones': set(range(1, 8)), 'head_bones': {2}, 'slots': {s['name'] for s in rig['slots']}, 'head_slots': {'Face'}}
    arm = pose.groups(rig, fig)['arm_L']
    assert arm['slots'] == {'L_Sleeve', 'L_Hand_01', 'Handbag_01'}


def test_the_words_of_a_name_tell_a_limb():
    said = {'L_Index_02': 'L', 'R_Index_Toe': None, 'L_Ear_Ring': None, 'Chair_L_Arm': None, 'Lshoulder': None, 'elbowR': 'R',
            'l_arM': 'L', 'Left_Glove': 'L', 'Desk_R_Hand': None}
    assert {name: pose._arm_side(name) for name in said} == said
    assert pose._part_side('R_Index_Toe', pose.LEG_PART) == 'R' and pose._part_side('Glasses_L_Leg', pose.LEG_PART) is None


def test_hers_is_the_head_the_still_shows_most_of_and_another_heads_limbs_are_not_hers():
    rig = _rig([('root', None), ('Cat', 'root'), ('Cat_Head', 'Cat'), ('Cat_R_Arm', 'Cat'), ('Girl', 'root'), ('Spine', 'Girl'),
                ('Head', 'Spine'), ('R_Arm', 'Spine')],
               [('Cat_Body', 'Cat'), ('Cat_Face', 'Cat_Head'), ('Cat_R_Hand', 'Cat_R_Arm'), ('Body', 'Spine'), ('Face', 'Head'),
                ('R_Hand', 'R_Arm')])
    frame = {'slots': {name: {'vertices': _square(x, y, r)} for name, (x, y, r) in {
        'Cat_Body': (-600, 200, 60), 'Cat_Face': (-600, 300, 40), 'Cat_R_Hand': (-560, 200, 20), 'Body': (0, 400, 200),
        'Face': (0, 800, 120), 'R_Hand': (-150, 500, 40)}.items()}}
    seen = {'Cat_Face': 900., 'Face': 9000.}
    hers = pose.figure(rig, frame, seen)
    assert rig['bones'][hers['head']]['name'] == 'Head'
    assert hers['others']['slots'] == {'Cat_Body', 'Cat_Face', 'Cat_R_Hand'} and not hers['slots'] & hers['others']['slots']
    assert pose.groups(rig, hers)['arm_R']['slots'] == {'R_Hand'}
    assert rig['bones'][pose.figure(rig, frame, {'Cat_Face': 9000., 'Face': 900.})['head']]['name'] == 'Cat_Head'


def test_a_picture_of_her_says_how_far_up_the_rig_she_goes_and_which_parts_are_hers():
    names = ['root', 'All', 'Room', 'Body', 'Hip', 'Neck', 'Head', 'Seat', 'Coat']
    bones = [{'name': n, 'parent': p} for n, p in zip(names, [None, 0, 1, 1, 3, 4, 5, 4, 2])]
    at = {'Floor': (2, 0, 0, 1000, 1000), 'Shirt': (4, 100, 100, 900, 600), 'Skirt': (3, 100, 100, 900, 400), 'Face': (6, 300, 600, 500, 800),
          'Halo': (6, 300, 850, 500, 900), 'Chair': (7, 100, 100, 300, 300), 'Coat': (8, 500, 200, 800, 500), 'Lamp': (2, 900, 900, 950, 950)}
    rig = {'bones': bones, 'slots': [{'name': n, 'bone': v[0]} for n, v in at.items()]}
    frame = {'slots': {n: {'vertices': [x0, y0, x1, y0, x1, y1, x0, y1]} for n, (_, x0, y0, x1, y1) in at.items()}}
    seen = {'Floor': 5e5, 'Shirt': 9e4, 'Skirt': 9e4, 'Face': 4e4, 'Halo': 1e4, 'Chair': 3e4, 'Coat': 5e4, 'Lamp': 2e3}
    on_her = {'Floor': .02, 'Shirt': 1., 'Skirt': .98, 'Face': 1., 'Halo': 0., 'Chair': .1, 'Coat': .9, 'Lamp': 0.}
    told = pose.figure(rig, frame, seen, on_her)
    assert names[told['root']] == 'Body', 'her skirt hangs beside her hip'
    assert told['slots'] == {'Shirt', 'Skirt', 'Face', 'Halo', 'Coat'}, 'the chair on her hip is not hers, the coat on the room is'
    # (a table on the bone above her)
    frame['slots']['Table'] = {'vertices': [0, 0, 400, 0, 400, 200, 0, 200]}
    rig['slots'].append({'name': 'Table', 'bone': 3})
    assert 'Table' not in pose.figure(rig, frame, seen | {'Table': 8e4}, on_her | {'Table': .05})['slots']
    # (a bow at her back, half of it mistaken for the wall, and a lamp that hangs there as well)
    for name in ('Body_B_Bow', 'Lamp_02'):
        frame['slots'][name] = {'vertices': [400, 300, 600, 300, 600, 500, 400, 500]}
        rig['slots'].append({'name': name, 'bone': 4})
    told = pose.figure(rig, frame, seen | {'Body_B_Bow': 9e3, 'Lamp_02': 9e3}, on_her | {'Body_B_Bow': .4, 'Lamp_02': .4})['slots']
    assert 'Body_B_Bow' in told and 'Lamp_02' not in told, 'its name says that it is worn'
    # (the end of her skirt, spread out where nobody would see that it is one, and a second lamp)
    for name in ('Skirt_02', 'Lamp_03'):
        frame['slots'][name] = {'vertices': [0, 100, 200, 100, 200, 200, 0, 200]}
        rig['slots'].append({'name': name, 'bone': 4})
    told = pose.figure(rig, frame, seen | {'Skirt_02': 2e4, 'Lamp_02': 9e3, 'Lamp_03': 9e3}, on_her | {'Skirt_02': .02, 'Lamp_02': .9, 'Lamp_03': .02})['slots']
    assert 'Skirt_02' in told and 'Lamp_03' not in told, 'no garment is half hers'
    # (hair on her own bones, which a segmenter leaves out, and on the bones of the room where it lies spread on the floor)
    hair = {'L_hair_01': (5, .02), 'Back_hair_02': (2, .2), 'Hair_03': (2, .1), 'Hair_Ribbon': (2, .2)}
    for name, (bone, _) in hair.items():
        frame['slots'][name] = {'vertices': [200, 500, 300, 500, 300, 700, 200, 700]}
        rig['slots'].append({'name': name, 'bone': bone})
    told = pose.figure(rig, frame, seen | dict.fromkeys(hair, 9e3), on_her | {name: share for name, (_, share) in hair.items()})['slots']
    assert told & set(hair) == {'L_hair_01', 'Back_hair_02'}
    # (a piece of her behind her chest, of which a hundredth of a pixel is in sight)
    frame['slots']['Torso_05'] = {'vertices': [450, 400, 480, 400, 480, 430, 450, 430]}
    rig['slots'].append({'name': 'Torso_05', 'bone': 4})
    assert 'Torso_05' in pose.figure(rig, frame, seen | {'Torso_05': .01}, on_her)['slots']


def test_what_hangs_above_the_bone_named_for_her_head_is_of_her_head_only_where_it_lies_on_her():
    tags = ['Tag_01', 'Tag_02', 'Tag_03']       # (lying on her, hanging in the air, and not to be seen at all)
    rig = _rig([('root', None), ('Girl', 'root'), ('Face_Con', 'Girl'), ('Head', 'Face_Con')],
               [('Body', 'Girl'), ('Face', 'Head'), ('Eye', 'Head'), *((tag, 'Face_Con') for tag in tags)])
    frame = {'slots': {slot['name']: {'vertices': _square(0, 400, 100)} for slot in rig['slots']}}
    seen = {'Body': 9e4, 'Face': 4e4, 'Eye': 1e3, 'Tag_01': 2e3, 'Tag_02': 2e3}
    told = pose.figure(rig, frame, seen, {'Body': 1., 'Face': 1., 'Eye': 1., 'Tag_01': .9, 'Tag_02': .02, 'Tag_03': 0.})
    assert told['head_slots'] == {'Face', 'Eye', 'Tag_01', 'Tag_03'}


def test_a_word_grown_together_with_where_it_is_tells_what_a_piece_is():
    of = {'backhair_01': 'hair', 'R_sidehair_02': 'hair', 'sidetail_01': 'hair', 'chair_cover': 'prop', 'Wheelchair_01': 'prop',
          'R_Forearm_01': 'arm', 'L_UpperArm_01': 'arm', 'Underskirt_03': 'bottom', 'L_lowerleg': 'leg', 'sunshine': 'prop'}
    assert {name: pose._label(name) for name in of} == of


def test_what_carries_the_ground_of_the_scene_is_not_the_figures_root():
    """A room that hangs with her on one bone, and a wall far larger than what the camera shows beside a small one."""
    bones = [('root', None), ('All', 'root'), ('Girl', 'All'), ('Head', 'Girl'), ('Far', 'root')]
    rig = _rig(bones, [('BG_01', 'All'), ('Body', 'Girl'), ('Face', 'Head'), ('Sky', 'Far')])
    frame = {'slots': {'BG_01': {'vertices': [-1700, -300, 1700, -300, 1700, 2200, -1700, 2200]}, 'Body': {'vertices': _square(0, 400, 200)},
                       'Face': {'vertices': _square(0, 800, 120)}, 'Sky': {'vertices': _square(0, 0, 9000)}}}
    hers = pose.figure(rig, frame, {'Face': 1.})
    assert rig['bones'][hers['root']]['name'] == 'Girl' and hers['slots'] == {'Body', 'Face'}


def test_a_twintail_that_a_rig_spells_twintale_is_hair():
    assert pose._label('R_Twintale_02') == pose._label('R_Twintail_02') == 'hair'
    assert pose._label('L_Twin_tail_01') == pose._label('side tail_02') == 'hair' and pose._label('L_Tail_01') == 'tail'


def test_a_piece_named_for_her_torso_is_a_top():
    assert pose._label('Torso_05') == 'top'


def test_what_names_a_part_of_her_trunk_is_none_of_the_heads_though_it_hangs_on_it_and_hair_named_for_one_stays():
    at = {'Body': 'Girl', 'Face': 'Head', 'Torso_05': 'Head', 'Breast_01': 'Head', 'B_hair_waist_01': 'Head'}
    rig = _rig([('root', None), ('Girl', 'root'), ('Head', 'Girl')], list(at.items()))
    hers = pose.figure(rig, {'slots': {name: {'vertices': _square(0, 400, 100)} for name in at}})
    assert hers['head_slots'] == {'Face', 'B_hair_waist_01'}


def test_the_skin_of_her_face_is_her_heads_though_it_hangs_beside_it_and_the_face_of_a_doll_is_not():
    at = {'Body': 'Girl', 'Face': 'Chest', 'Doll_Face': 'Chest', 'Eye_L': 'Head', 'Hair_01': 'Head'}
    rig = _rig([('root', None), ('Girl', 'root'), ('Chest', 'Girl'), ('Head', 'Girl')], [*at.items(), ('Room', 'root')])
    wide = dict.fromkeys(at, 100) | {'Room': 900}
    hers = pose.figure(rig, {'slots': {name: {'vertices': _square(0, 400, r)} for name, r in wide.items()}})
    assert hers['head_slots'] == {'Face', 'Eye_L', 'Hair_01'} and 'Doll_Face' in hers['slots']


def _plain_figure(rig, seen=None, shares=None):
    """`figure` on a rig whose every slot is shown as the same square, in a room far larger than it."""
    rig = rig | {'slots': [*rig['slots'], {'name': 'Far_wall', 'bone': 0}]}
    frame = {'slots': {s['name']: {'vertices': _square(0, 400, 900 if s['name'] == 'Far_wall' else 100)} for s in rig['slots']}}
    return pose.figure(rig, frame, seen, shares)


def _head_name(rig, fig):
    return rig['bones'][fig['head']]['name']


def test_a_head_bone_that_carries_no_eyes_is_passed_over_though_the_still_shows_more_of_it():
    rig = _rig([('root', None), ('Girl', 'root'), ('Head2', 'Girl'), ('Head', 'Girl')],
               [('Body', 'Girl'), ('Back_hair', 'Head2'), ('Eye_L', 'Head'), ('Face', 'Head')])
    fig = _plain_figure(rig, {'Back_hair': 9000., 'Eye_L': 100., 'Face': 400.})
    assert _head_name(rig, fig) == 'Head'


def test_where_no_head_bone_carries_eyes_her_head_is_the_face_bone_that_does():
    rig = _rig([('root', None), ('Girl', 'root'), ('face', 'Girl'), ('head_Back', 'face')],
               [('Body', 'Girl'), ('Eye_L', 'face'), ('Back_hair', 'head_Back')])
    fig = _plain_figure(rig, {'Eye_L': 100., 'Back_hair': 900.})
    assert _head_name(rig, fig) == 'face' and fig['head_slots'] == {'Eye_L', 'Back_hair'}


def test_her_head_stops_below_a_bone_that_carries_another_head_with_eyes():
    bones = [('root', None), ('Girl', 'root'), ('Face_Root', 'Girl'), ('Face', 'Face_Root'), ('Head_Rot', 'Face'),
             ('Intro_Head', 'Face_Root')]
    rig = _rig(bones, [('Body', 'Girl'), ('Hat', 'Face'), ('Eye_L', 'Head_Rot'), ('Intro_Eye_L', 'Intro_Head')])
    fig = _plain_figure(rig, {'Eye_L': 100.})
    assert _head_name(rig, fig) == 'Face' and fig['others']['slots'] == {'Intro_Eye_L'}


def test_her_head_reaches_up_to_the_bone_for_her_face_that_carries_her_hat():
    rig = _rig([('root', None), ('Girl', 'root'), ('Face', 'Girl'), ('Head_Rot', 'Face')],
               [('Body', 'Girl'), ('Hat', 'Face'), ('Eye_L', 'Head_Rot'), ('Mouth', 'Head_Rot')])
    fig = _plain_figure(rig, {'Eye_L': 100.})
    assert _head_name(rig, fig) == 'Face'
    assert fig['head_slots'] == {'Hat', 'Eye_L', 'Mouth'} and not fig['others']['slots']
    bare = rig | {'slots': [s for s in rig['slots'] if s['name'] != 'Hat']}
    assert _head_name(bare, _plain_figure(bare, {'Eye_L': 100.})) == 'Head_Rot', 'a bone that carries no more stays below'


def test_a_control_named_for_the_head_that_also_names_a_thing_is_not_her_head_and_what_hangs_on_it_stays_hers():
    hung = [('Hammock_Head_Pos', 'Girl'), ('Rope', 'Hammock_Head_Pos'), ('Head', 'Hammock_Head_Pos')]
    rig = _rig([('root', None), ('Girl', 'root'), *hung],
               [('Body', 'Girl'), ('Strap', 'Rope'), ('Eye_L', 'Head'), ('Face', 'Head')])
    fig = _plain_figure(rig, {'Eye_L': 100.})
    assert _head_name(rig, fig) == 'Head' and fig['head_slots'] == {'Eye_L', 'Face'}
    assert 'Strap' in fig['slots'] and not fig['others']['slots'], 'a head bone on her own line is no other body'


def test_her_head_stops_below_a_bone_that_adds_a_part_of_a_leg_or_of_her_trunk():
    for worn in ('L_Leg_01', 'Breast_01'):
        bones = [('root', None), ('Girl', 'root'), ('Head_Con', 'Girl'), ('Chest', 'Head_Con'), ('Head', 'Head_Con')]
        rig = _rig(bones, [('Body', 'Girl'), (worn, 'Chest'), ('Eye_L', 'Head'), ('B_hair_waist', 'Head_Con')])
        assert _head_name(rig, _plain_figure(rig, {'Eye_L': 100.})) == 'Head', worn


def test_a_hand_that_rides_her_head_bone_does_not_lower_it_but_above_it_an_arm_ends_the_line():
    bones = [('root', None), ('Girl', 'root'), ('Face', 'Girl'), ('Head', 'Face'), ('L_Hand', 'Head'), ('Head_Rot', 'Head'),
             ('R_Arm', 'Face')]
    worn = [('Body', 'Girl'), ('L_Hand_01', 'L_Hand'), ('Back_hair', 'Head'), ('Eye_L', 'Head_Rot')]
    rig = _rig(bones, [*worn, ('Hat', 'Face'), ('R_Arm_01', 'R_Arm')])
    fig = _plain_figure(rig, {'Eye_L': 100.})
    assert _head_name(rig, fig) == 'Head' and 'Back_hair' in fig['head_slots'] and 'Hat' not in fig['head_slots']
    bare = rig | {'slots': [s for s in rig['slots'] if s['name'] != 'R_Arm_01']}
    assert _head_name(bare, _plain_figure(bare, {'Eye_L': 100.})) == 'Face'


def test_her_head_is_not_reached_for_over_the_bone_of_her_neck():
    bones = [('root', None), ('Girl', 'root'), ('Head_Con', 'Girl'), ('Neck', 'Head_Con'), ('Head', 'Neck'), ('Head_2', 'Head_Con')]
    rig = _rig(bones, [('Body', 'Girl'), ('Neck_01', 'Neck'), ('Eye_L', 'Head'), ('Band_02', 'Head_2')])
    assert _head_name(rig, _plain_figure(rig, {'Eye_L': 100.})) == 'Head'


def test_a_piece_fastened_to_a_head_bone_itself_is_worn_on_the_head_though_its_name_tells_of_a_limb():
    rig = _rig([('root', None), ('Girl', 'root'), ('Face', 'Girl'), ('Head', 'Face'), ('Head_Rot', 'Head')],
               [('Body', 'Girl'), ('Hat', 'Face'), ('L_sleeve_5', 'Head'), ('R_sidehair_01', 'Head'), ('Eye_L', 'Head_Rot')])
    fig = _plain_figure(rig, {'Eye_L': 100.})
    assert _head_name(rig, fig) == 'Face' and 'R_sidehair_01' in fig['head_slots']


def test_a_rig_that_puts_her_name_on_every_head_bone_still_has_her_head_found():
    rig = _rig([('root', None), ('Girl', 'root'), ('Aru_Face', 'Girl'), ('Aru_Head', 'Aru_Face')],
               [('Body', 'Girl'), ('Hat', 'Aru_Face'), ('Eye_L', 'Aru_Head')])
    assert _head_name(rig, _plain_figure(rig, {'Eye_L': 100.})) == 'Aru_Face'


def test_a_head_bone_misspelt_haed_is_one():
    rig = _rig([('root', None), ('Girl', 'root'), ('Haed_rot', 'Girl'), ('OP_head_rot', 'root')],
               [('Body', 'Girl'), ('Eye_L', 'Haed_rot'), ('OP_cap', 'OP_head_rot')])
    assert _head_name(rig, _plain_figure(rig, {'Eye_L': 100., 'OP_cap': 900.})) == 'Haed_rot'


def _beside_her_head(*names):
    """A figure with the `names` on the room, all of them on her in the picture."""
    rig = _rig([('root', None), ('Room', 'root'), ('Girl', 'root'), ('Head', 'Girl')],
               [('BG', 'Room'), ('Body', 'Girl'), ('Eye_R', 'Head'), ('Hair_01', 'Head'), *((n, 'Room') for n in names)])
    every = [s['name'] for s in rig['slots']]
    return rig, dict.fromkeys(every, 100.) | {'BG': 9000.}, {name: float(name != 'BG') for name in every}


def test_the_skin_of_her_face_on_the_room_is_her_heads_once_the_picture_says_it_is_hers():
    rig, seen, shares = _beside_her_head('Face', 'Nose', 'Doll_Face')
    fig = _plain_figure(rig, seen, shares)
    assert rig['bones'][fig['root']]['name'] == 'Girl', 'the room is no part of her'
    assert {'Face', 'Nose'} <= fig['head_slots'] and 'Doll_Face' in fig['slots'] - fig['head_slots']


def test_a_piece_of_her_eyes_or_face_may_be_called_white_flush_line_or_default():
    names = ('Eye white_L', 'L_eye_white', 'R_flush_01', 'eyebrow_def', 'Blush_Line', 'Eye_defualt')
    rig, seen, shares = _beside_her_head(*names)
    assert set(names) <= _plain_figure(rig, seen, shares)['head_slots']
    assert pose._label('R_flush_01') == 'face'


def test_a_hairband_a_fringe_and_sideburns_are_her_heads_wherever_the_rig_hangs_them():
    names = ('Katyusha_01', 'Ahoge', 'F_bangs_02', 'L_Sideburns')
    rig, seen, shares = _beside_her_head(*names)
    assert set(names) <= _plain_figure(rig, seen, shares)['head_slots']
    assert {pose._label(n) for n in names} == {'hair'} and pose._is_lock('L_Sideburns') and pose._is_lock('R_Pigtails')


def test_a_misspelt_word_is_read_as_the_right_one_by_the_words_and_by_the_label_of_a_name():
    spelt = {'L_hiar': 'L_hair', 'Haed': 'Head', 'L_Tigh': 'L_Thigh', 'R_Finky': 'R_Pinky', 'Pigtaile': 'Pigtail',
             'Ahogae': 'Ahoge', 'Defualt': 'Default', 'Ribborn': 'Ribbon', 'Ribon': 'Ribbon', 'Twin_Tale': 'Twintail',
             'Pony_tale': 'Ponytail', 'R_Tale_01': 'R_Tail_01'}
    for wrong, right in spelt.items():
        assert pose._words(wrong) == pose._words(right) and pose._label(wrong) == pose._label(right), wrong
    assert pose._limb_named('L_Tigh') and pose._limb_named('R_Finky')
    assert pose._words('Tight_Tale_Book') == ['tight', 'tale', 'book']


def test_the_stool_under_her_is_never_hers_though_what_shows_of_it_lies_on_her():
    rig = _rig([('root', None), ('Girl', 'root'), ('Head', 'Girl')], [('Body', 'Girl'), ('Eye_L', 'Head'), ('chair', 'Girl'),
                                                                     ('Sofa_01', 'Girl'), ('table_cloth', 'Girl'), ('Tablet', 'Girl')])
    every = [s['name'] for s in rig['slots']]
    fig = _plain_figure(rig, dict.fromkeys(every, 100.), dict.fromkeys(every, 1.))
    assert not fig['slots'] & {'chair', 'Sofa_01', 'table_cloth'} and {'Body', 'Tablet'} <= fig['slots']


def test_the_water_of_the_room_is_no_limbs_and_never_hers_though_a_limbs_bones_move_it_and_a_drop_on_her_stays():
    names = ('L_leg_water_surface', 'L_thigh_wave', 'leg_ripple', 'L_foot_splash', 'leg_foam')
    assert not any(map(pose._limb_named, names)) and {pose._label(n) for n in names} == {'prop'}
    legs = [(name, 'L_Leg') for name in ('L_Leg_01', 'Water_drop', 'Bottle_Surface', *names)]
    bones = [('root', None), ('Girl', 'root'), ('L_Leg', 'Girl'), ('Head', 'Girl')]
    rig = _rig(bones, [('Body', 'Girl'), ('Eye_L', 'Head'), *legs])
    every = [s['name'] for s in rig['slots']]
    fig = _plain_figure(rig, dict.fromkeys(every, 100.), dict.fromkeys(every, 1.))
    assert not fig['slots'] & set(names) and {'L_Leg_01', 'Water_drop', 'Bottle_Surface'} <= fig['slots'], 'a bottle has a surface'
    fig['slots'] -= {'Far_wall'}
    frame = {'order': every, 'slots': {n: {'vertices': _square(0, 0, 10), 'bones': [[2, 1.]]} for n in every}}
    assert not pose.groups(rig, fig, frame)['leg_L']['slots'] & set(names)
