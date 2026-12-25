"""What a model is shown of her for a whole new figure, and what it may not bring back."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('cv2')
from PIL import Image  # noqa: E402

from spine_artist.repose import body, form, ground, standing, steps, whole  # noqa: E402
from spine_artist.repose.masks import grow, wear  # noqa: E402
from spine_artist.repose.scene import as_image  # noqa: E402
from test_ground import SIZE, box, scene  # noqa: E402

SKIN, WALL, CLOTH, HAIR, FLAT = (250, 220, 205), (90, 110, 130), (70, 60, 110), (220, 190, 120), (120, 118, 116)
ALL = box(0, 0, 400, 300)


def bare(at, old, trunk=None, ahead=None):
    clothes = SimpleNamespace(old=set(old), worn=np.zeros(SIZE, bool))
    return SimpleNamespace(clothes=clothes, before=at.picture(), trunk=ALL & False if trunk is None else trunk, ahead=ALL & False if ahead is None else ahead)


def given(**more):
    return {'headwear': [], 'gone': [], 'hands': [], 'skin': list(SKIN)} | more


def test_the_picture_of_her_as_she_was_has_her_old_clothes_but_neither_her_hat_nor_her_tail():
    tail = box(300, 200, 390, 230)
    at = scene(('wall', ALL, WALL), ('tail', tail, HAIR), ('face', box(150, 20, 250, 80), SKIN), ('hair', box(140, 10, 260, 40), HAIR),
               ('coat', box(100, 80, 300, 260), CLOTH), ('hat', box(140, 5, 260, 30), CLOTH))
    her = bare(at, ['coat', 'hat'])
    her.picture, her.room, her.tail = at.picture(('coat', 'hat', 'tail')), at.picture(('coat', 'hat', 'tail')), tail
    seen = whole._as_she_was(her, at, given(headwear=['hat']))
    # (a model fills a flat grey in the place of her clothes as it lies there, and her arms would stay where they were)
    assert np.abs(seen[150, 200] - CLOTH).max() < 1 and np.abs(seen[60, 200] - SKIN).max() < 1 and np.abs(seen[20, 200] - HAIR).max() < 1
    assert np.abs(seen[7, 200] - WALL).max() < 1 and np.abs(seen[215, 350] - WALL).max() < 1


def test_for_a_model_that_draws_her_old_clothes_again_they_are_grey_and_her_skin_and_the_room_are_not():
    hand, shirt = box(200, 200, 240, 240), box(160, 100, 240, 160)      # (red, as skin in the shade is)
    at = scene(('wall', ALL, WALL), ('face', box(150, 20, 250, 80), SKIN), ('coat', box(100, 80, 300, 260), CLOTH),
               ('glove', hand, SKIN), ('hat', box(140, 5, 260, 30), CLOTH), ('Coat_Shadow', box(300, 100, 330, 260), (0, 0, 0), .4),
               ('scarf', box(320, 250, 380, 290), CLOTH), ('shirt', shirt, (190, 80, 70)))
    was = at.picture()
    seen = whole._greyed(was, bare(at, ['coat', 'glove', 'shirt', 'hat']), at, given(headwear=['hat'], gone=['Coat_Shadow', 'scarf']), shirt)
    for spot in ((90, 150), (270, 350), (130, 180)):
        assert np.abs(seen[spot] - ground.GREY).max() == 0
    # her bare hand is one of the pieces that go, but how her skin is painted is to be seen; so is the wall under her shadow, and a grey
    # hat would be drawn as one
    assert np.abs(seen[220, 220] - SKIN).max() < 1 and np.abs(seen[60, 200] - SKIN).max() < 1
    assert np.abs(seen[200, 320] - was[200, 320]).max() == 0 and np.abs(seen[50, 50] - WALL).max() == 0 and np.abs(seen[12, 200] - was[12, 200]).max() == 0


def test_a_desk_she_sits_at_stays_before_her_and_a_light_or_the_wall_does_not():
    trunk = box(150, 80, 250, 260)
    at = scene(('wall', ALL, WALL), ('coat', trunk, CLOTH), ('desk', box(0, 200, 400, 300), (240, 240, 245)), ('sleeve', box(100, 190, 220, 240), CLOTH),
               ('beam', box(180, 60, 240, 300), (255, 255, 230), .5), ('crumb', box(200, 100, 206, 106), CLOTH), ('hair', box(140, 60, 170, 130), HAIR))
    figure, clothes = {'slots': ['coat', 'sleeve', 'hair']}, SimpleNamespace(old={'coat', 'sleeve'})
    shown, over = whole._behind_the_room(at, figure, clothes, trunk, 1, 40.)
    # the desk hides her lap, also where her old sleeve lay on it; her hair is hers
    assert over == ['desk'] and int((shown ^ trunk & ~box(0, 200, 400, 300)).sum()) < 40
    assert whole._behind_the_room(at, figure, clothes, trunk, 3, 40.)[1] == []


def test_a_strand_that_the_drawing_lays_over_her_new_clothes_is_taken_off_them():
    hers, strand, collar, beside = box(100, 80, 300, 280), box(190, 80, 206, 200), box(100, 80, 130, 90), box(310, 60, 330, 250)
    drawn = np.full(SIZE + (3,), WALL, np.float32)
    drawn[hers], drawn[box(100, 150, 300, 154)] = (235, 235, 230), (60, 60, 70)
    for spot in (strand, beside):
        drawn[spot] = HAIR
    drawn[collar] = (180, 170, 170)
    found = {'hair': strand | collar | beside, 'shirt': hers & ~strand}
    out, body = whole._without_strands(drawn, hers & ~strand, found, ALL & False, np.full(SIZE + (3,), WALL, np.float32), ALL & False)
    # the cloth goes on there, and so does the line across it; what hangs beside her stays, and so does the inner side of her collar
    assert body[strand & box(0, 84, 400, 300)].all() and not body[beside].any() and np.abs(out[120, 198] - (235, 235, 230)).max() < 3 and out[151:153, 198].max() < 130
    assert np.array_equal(out[beside | collar], drawn[beside | collar])


def test_her_hair_that_shows_through_the_crook_of_her_arm_stays_behind_her():
    ring, hole = box(100, 80, 300, 280), box(180, 160, 220, 200)
    drawn = np.full(SIZE + (3,), WALL, np.float32)
    drawn[ring], drawn[hole] = SKIN, HAIR
    found = {'hair': hole, 'girl': ring & ~hole}
    out, body = whole._without_strands(drawn, ring & ~hole, found, ALL & False, np.full(SIZE + (3,), WALL, np.float32), ALL & False)
    assert not body[hole].any() and np.array_equal(out, drawn)
    assert whole._without_strands(drawn, ring & ~hole, found | {'girl': ring}, ALL & False, drawn, ALL & False)[1][hole].all()      # (a strand on her)


def test_where_she_ends_under_a_strand_the_room_goes_on_as_well_as_she_does():
    neck, chest, strand = box(100, 40, 160, 100), box(60, 100, 300, 280), box(160, 40, 172, 260)
    drawn, room = np.full(SIZE + (3,), WALL, np.float32), np.full(SIZE + (3,), WALL, np.float32)
    drawn[neck], drawn[chest], drawn[strand] = SKIN, (235, 235, 230), HAIR
    out, body = whole._without_strands(drawn, (neck | chest) & ~strand, {'hair': strand, 'shirt': chest & ~strand}, ALL & False, room, ALL & False)
    assert body[70, 160:164].all() and np.abs(out[70, 162] - SKIN).max() < 3
    assert not body[70, 168:176].any() and np.abs(out[70, 168:176] - WALL).max() < 1
    assert body[104:260, 160:172].all()         # (and her shoulder has no notch there)


def test_what_the_model_was_held_to_and_the_rig_has_there_is_none_of_her():
    room = np.full((160, 160, 3), 200, np.float32)
    drawn, weights = room.copy(), np.zeros((160, 160), np.float32)
    weights[:, :80], drawn[60:100, :96] = 1., (240, 190, 180)         # (she is drawn up to where the model was let go, and a little on)
    made = SimpleNamespace(place=(0, 0, 160, 160), weights=weights)
    same = whole._as_in_the_rig(made, drawn, room, box(20, 40, 160, 120)[:160, :160])
    assert same[60:100, 104:].all() and not same[60:100, :96].any() and not same[45:55, 5:20].any()
    assert same[45:55, 26:76].all(), 'beyond her, and no line between'
    drawn[38:122, 18:22] = drawn[38:42, 18:] = drawn[118:122, 18:] = 60         # (and what is hers has its line, as white as it is)
    assert not whole._as_in_the_rig(made, drawn, room, box(20, 40, 160, 120)[:160, :160])[45:55, 26:76].any()


def test_she_goes_on_under_a_lock_that_the_model_was_shown_on_her_head():
    chest, face, lock = box(60, 100, 300, 280), box(140, 20, 220, 90), box(180, 20, 196, 200)
    drawn, room = np.full(SIZE + (3,), WALL, np.float32), np.full(SIZE + (3,), WALL, np.float32)
    drawn[chest], drawn[face], drawn[lock], room[face], room[lock] = (235, 235, 230), SKIN, HAIR, SKIN, HAIR
    shown = SimpleNamespace(thick=40., hung=lock & ~face, clothes=SimpleNamespace(bare=np.where((lock & ~face)[..., None], WALL, room).astype(np.float32)))
    out, body, head = whole._under_her_locks(shown, drawn, chest & ~lock, face | lock)
    assert body[lock & chest].all() and np.abs(out[150, 180:196] - (235, 235, 230)).max() < 3 and not head[lock & chest].any()
    assert not body[face].any() and head[face].all() and np.array_equal(out[face], drawn[face])        # (her face is the rig's own, and so is what lies on it)
    shown.hung = None
    assert whole._under_her_locks(shown, drawn, chest & ~lock, face | lock)[1][lock].sum() == 0


def test_of_the_hair_that_falls_from_her_head_only_what_has_her_on_both_sides_is_on_her():
    hers, head = box(100, 80, 300, 280), box(140, 10, 260, 90)
    lock, behind = box(160, 60, 200, 200), box(270, 20, 360, 280)       # (the one lies on her, the other falls behind her shoulder)
    hair = lock | behind | box(160, 90, 360, 104)
    drawn, room = np.full(SIZE + (3,), WALL, np.float32), np.full(SIZE + (3,), WALL, np.float32)
    drawn[hers], drawn[hair], drawn[head] = (235, 235, 230), HAIR, SKIN
    found, body = {'hair': hair, 'shirt': hers & ~hair}, hers & ~head & ~hair
    out, now = whole._without_strands(drawn, body, found, head, room, grow(lock, 6))
    assert now[lock & ~head].all() and np.abs(out[130, 180] - (235, 235, 230)).max() < 3
    assert not now[box(290, 20, 360, 280)].any() and np.array_equal(out[box(290, 20, 360, 280)], drawn[box(290, 20, 360, 280)])
    # where the rig has none before her, nothing of it goes on in front
    assert not whole._without_strands(drawn, body, found, head, room, ALL & False)[1][lock & ~head].any()


def _before(limb, posed, hangs, hands=ALL & False, legs=ALL & False, head=ALL & False, drawn=None):
    her, at = SimpleNamespace(limb=limb, sleeves=ALL & False, before=ALL & False), np.zeros((17, 3))
    for joint, (x, y) in posed.items():
        at[joint] = x, y, 1
    return whole._before_her_hair(SimpleNamespace(trunk=box(120, 100, 280, 300), thick=20.), her, head, hands, legs, at, hangs, drawn)


def test_a_folded_forearm_and_her_knee_come_before_her_hair_and_an_upper_arm_and_a_scrap_do_not():
    upper, fore, knee, scrap = box(230, 110, 262, 240), box(196, 90, 232, 250), box(130, 200, 250, 300), box(150, 130, 162, 142)
    joints = {5: (246, 116), 7: (240, 244), 9: (214, 100)}
    front = _before(upper | fore | knee | scrap, joints, ALL, legs=knee & ~fore)
    assert front[box(200, 110, 228, 236)].all() and front[box(134, 204, 190, 296)].all()
    assert not front[box(244, 120, 260, 180)].any() and not front[scrap].any()


@pytest.mark.parametrize('parted', [False, True], ids=['skin that goes on', 'a line between them'])
def test_a_lock_that_comes_over_the_bend_of_her_elbow_lies_over_her_forearm_too(parted):
    upper, fore = box(230, 110, 262, 250), box(150, 226, 262, 250)
    joints = {5: (246, 116), 7: (246, 238), 9: (156, 238)}
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    lock, other = box(196, 180, 250, 240) & (cols + rows < 480), box(152, 200, 160, 290)
    drawn = np.full(SIZE + (3,), SKIN, np.float32)
    if parted:
        front = _before(upper | fore, joints, lock | other)
        drawn[grow(front, 2) & (upper | fore) & ~wear(front, 1)] = (60, 40, 40)
    front = _before(upper | fore, joints, lock | other, drawn=drawn)
    assert (front & lock).any() == parted and front[box(153, 230, 168, 246)].all()


def test_a_hand_at_her_cheek_is_before_the_lock_there_up_to_the_line_of_her_face():
    face, hand, fore = box(140, 20, 236, 110), box(236, 60, 276, 120), box(240, 120, 268, 250)
    joints = {5: (262, 126), 7: (256, 248), 9: (254, 118)}
    front = _before(hand | fore, joints, ALL, hands=hand, head=face)
    assert front[box(240, 64, 272, 116)].all()


def _frills(colour, line, one=(1, 2, 17), other=(-1, 1, 29)):
    """Cloth with lines in it: so many rows and columns to a step across them, and how far apart they lie."""
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    return np.where(np.any([(a * rows + b * cols) % far < 2 for a, b, far in (one, other)], axis=0)[..., None], line, colour).astype(np.float32)


def test_old_clothes_that_a_drawing_has_once_more_are_told_by_their_lines():
    dress, hat = box(100, 80, 300, 260), box(140, 5, 260, 60)
    at = scene(('wall', ALL, WALL), ('dress', dress, CLOTH), ('hat', hat, CLOTH))
    for n, mask in ((1, dress), (2, hat)):
        at.layers[n]['sample'][mask, :3] = _frills(CLOTH, (20, 20, 30))[mask] / 255
    her, told, place = bare(at, ['dress']), given(headwear=['hat']), (0, 0, 400, 300)
    was = her.before
    plain = np.where((dress | hat)[..., None], _frills((230, 230, 235), (150, 150, 160), (5, 1, 97), (3, -1, 131)), was)
    size = (800, 608)
    look = lambda picture: whole._again(at, her, told, as_image(picture).resize(size, Image.LANCZOS), place)
    assert max(look(plain).values()) < .2
    # the hat is back in another colour, the dress is not
    back = look(np.where(hat[..., None], was * .8 + 40, plain))
    assert back['headwear'] > whole.AGAIN and back['clothes'] < .2
    # what lies under her own head is not looked at
    assert 'headwear' not in whole._again(at, bare(at, ['dress'], ahead=hat), told, as_image(was).resize(size), place)


def test_hair_under_an_old_hat_that_the_rig_has_only_as_one_flat_tone_goes_on_as_the_hair_beside_it():
    hat, back = box(140, 10, 260, 60), box(130, 10, 270, 70)
    at = scene(('wall', ALL, WALL), ('Hair_back', back, FLAT), ('Hair_front', box(120, 60, 280, 150), HAIR), ('hat', hat, CLOTH))
    clothes = SimpleNamespace(old={'hat'}, worn=hat)
    room = at.picture({'hat'})
    seen = whole._with_hair_there(at, clothes, given(headwear=['hat']), 20., room)
    assert np.abs(room[wear(hat, 3)] - FLAT).max() < 1 and np.abs(seen[wear(hat, 3)] - HAIR).max() < 25 and np.abs(seen[200:, :] - WALL).max() == 0
    # hair with lights and shades under the hat is a drawing, and stays
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    at.layers[1]['sample'][back, :3] = (np.float32(HAIR) - 50 * ((cols // 6) % 2)[..., None])[back] / 255
    room = at.picture({'hat'})
    assert np.array_equal(whole._with_hair_there(at, clothes, given(headwear=['hat']), 20., room), room)


@pytest.mark.parametrize('between, hers', [((205, 225, 240), False), ((206, 176, 170), True)], ids=['the window', 'her neck'])
def test_between_her_chin_and_her_collar_the_window_stays_open_and_her_neck_goes_on(between, hers):
    window = np.full((120, 160, 3), (205, 225, 240), np.float32)
    rows, cols = np.mgrid[:120, :160]
    head, collar = rows < 50, (rows >= 57) & (cols > 30) & (cols < 130)
    drawn = window.copy()
    drawn[collar], drawn[head] = (240, 240, 236), (246, 226, 220)
    drawn[~head & ~collar & (cols > 30) & (cols < 130) & (rows < 57)] = between
    _, told = whole._under_her_chin(drawn, collar, head, window, collar & False)
    crack = (rows >= 50) & (rows < 57) & (cols > 50) & (cols < 110)
    assert told[crack].all() if hers else told[crack].mean() < .35


@pytest.mark.parametrize('seen', [True, False], ids=['her', 'no part of her'])
def test_the_sky_between_her_thumb_and_her_hair_stays_open_though_the_drawing_has_it_lighter(seen):
    sky = np.full((120, 160, 3), (190, 222, 236), np.float32)
    rows, cols = np.mgrid[:120, :160]
    hair, thumb = rows < 50, (rows >= 56) & (cols > 30) & (cols < 130)
    drawn = np.where((rows < 56)[..., None], np.float32((206, 243, 249)), sky)
    drawn[thumb], drawn[hair] = SKIN, HAIR
    _, told = whole._under_her_chin(drawn, thumb, hair, sky, thumb | (seen & (rows >= 50) & (cols > 30) & (cols < 130)))
    gap = (rows >= 51) & (rows < 55) & (cols > 50) & (cols < 110)
    assert told[gap].all() if seen else not told[gap].any()


def test_an_arm_that_lies_on_her_hair_keeps_its_own_outline_there():
    rows, cols = np.mgrid[:120, :160]
    wall, hair, arm = np.full((120, 160, 3), (205, 225, 240), np.float32), rows < 50, (rows >= 50) & (rows < 90)
    drawn, line = wall.copy(), (rows >= 50) & (rows < 53)
    drawn[hair], drawn[arm], drawn[line] = HAIR, SKIN, (60, 40, 50)
    kept = lambda over: (np.abs(whole._under_her_chin(drawn, arm, hair, wall, arm, over)[0][line] - (60, 40, 50)).max(-1) < 30).mean()
    assert kept(None) == 0 and kept(hair & ~grow(arm, whole.NECK + 6)) == 1


@pytest.mark.parametrize('taken', [True, False], ids=['as her', 'as the room'])
def test_the_inside_of_a_wide_collar_is_hers_where_the_drawing_has_her_there(taken):
    window = np.full((120, 160, 3), (205, 225, 240), np.float32)
    rows, cols = np.mgrid[:120, :160]
    head, collar, across = rows < 50, (rows >= 66) & (cols > 30) & (cols < 130), (cols > 30) & (cols < 130)
    drawn = np.where((across & ~head)[..., None], np.float32((206, 176, 170)), window)
    _, told = whole._under_her_chin(drawn, collar, head, window, across & ~head & taken)
    crack = (rows >= 50) & (rows < 66) & (cols > 60) & (cols < 100)
    assert told[crack].all() if taken else not told[crack].any()


def test_her_shadow_is_laid_on_the_highest_piece_of_the_room_under_her_that_it_meets():
    at = scene(('wall', ALL, WALL), ('sofa', box(0, 150, 400, 300), CLOTH), ('lamp', box(0, 0, 40, 60), HAIR), ('coat', box(100, 80, 300, 260), CLOTH),
               ('desk', box(0, 200, 400, 300), (240, 240, 245)))
    her = bare(at, ['coat'])
    her.level, her.below = 3, []
    falls = lambda mask: whole._falls_on(at, {'slots': ['coat']}, her, np.float32(mask) * .4)
    assert falls(box(60, 100, 120, 200)).slot == 'sofa' and falls(box(60, 80, 120, 120)).slot == 'wall'
    # (on the desk before her it lies in that one's own patch, as it is drawn)
    assert falls(box(60, 220, 120, 260)) is None
    her.below = ['sofa']
    assert falls(box(60, 100, 120, 200)).slot == 'wall', 'a tail of hers that lies there wags: her shadow is on the ground below it'


@pytest.mark.parametrize('over, leant', [(box(60, 150, 340, 240), True), (box(60, 150, 340, 200), False)],
                         ids=['her elbows on it', 'a desk before her'])
def test_she_leans_on_a_desk_before_her_where_the_drawing_has_her_over_it(over, leant):
    at = scene(('wall', ALL, WALL), ('coat', box(100, 80, 300, 260), CLOTH), ('desk', box(0, 200, 400, 300), (240, 240, 245)))
    her = bare(at, ['coat'])
    her.scene, her.level, her.thick = at, 1, 40.
    assert (whole._leant_on(her, {'slots': ['coat']}, over) == (box(0, 200, 400, 300) if leant else ALL & False)).all()


@pytest.mark.parametrize('way, cast', [(10., True), (whole.outfit.SLIDES_OUT, False)], ids=['her cushion', 'the sea far off'])
def test_she_casts_no_shadow_on_what_slides_away_from_under_her(monkeypatch, way, cast):
    """The steps that read the drawing and put it on are left out."""
    none, laid = ALL & False, []
    at = scene(('wall', ALL, WALL))
    clothes = SimpleNamespace(old=set(), worn=none, bare=at.picture(), stays=none, groups={'trunk': []}, wrists=none)
    her_scene = SimpleNamespace(clothes=clothes, scene=at, room=at.picture(), ahead=none, trunk=none, ends=None, mends=(), unmended=None,
                                below=[], over=[], left=none, level=1, thick=40., hung=None)
    her = SimpleNamespace(hers=box(100, 60, 300, 280), before=none, not_hers=none, limb=none)
    plan = SimpleNamespace(notes={}, hidden=[], parts=[])
    stubs = {'_read': lambda *a: (her, none), '_as_in_the_rig': lambda *a: none, '_afloat': lambda *a: set(),
             '_over_her': lambda *a: set(), '_finished_hair': lambda *a: (none, none), '_before_her_hair': lambda *a: none,
             '_without_strands': lambda drawn, hers, *a: (drawn, hers), '_hung': lambda *a: ([], [], None),
             '_falls_on': lambda *a: SimpleNamespace(slot='wall', index=0), '_cast': lambda *a: laid.append(a),
             '_tailed': lambda *a: None, '_mended': lambda *a: []}
    for name, stub in stubs.items():
        monkeypatch.setattr(whole, name, stub)
    monkeypatch.setattr(whole.placing, 'over', lambda drawing, *a: drawing)
    monkeypatch.setattr(whole.dressing, 'in_her_tone', lambda drawn, *a: drawn)
    monkeypatch.setattr(whole.shades, 'cast', lambda *a: (np.full(SIZE, .5, np.float32), np.zeros(3, np.float32)))
    monkeypatch.setattr(whole.outfit, 'Freer', lambda *a, **k: SimpleNamespace(light=None))
    monkeypatch.setattr(whole.outfit, 'dress', lambda *a: plan)
    monkeypatch.setattr(whole.outfit, '_slides', lambda *a: way)
    whole.planned(at, None, {'slots': []}, {}, her_scene, at.picture(), None, None, {}, {'posed': None, 'crossed': None})
    assert bool(laid) == cast


HEAD = {'at': [200, 80], 'far': 100., 'size': 100., 'mouth': [200, 120], 'up': [0, -1]}


def _lifted(slot, mask):
    """A face with hair above it and one piece that hangs in front of her: the scene, that without the piece, and its picture."""
    at = scene(('wall', ALL, WALL), ('face', box(150, 40, 250, 140), SKIN),
               ('Hair_back', box(140, 20, 260, 50), HAIR), (slot, mask, CLOTH))
    lifted = at.lifting([slot])
    return at, lifted, lifted.picture()


def _with_head(at, lifted, picture, slot):
    return whole._with_her_head(at, lifted, SimpleNamespace(old=set()), given(front=[slot], head=HEAD), picture)


def test_lifted_hair_goes_back_on_her_head_whole_when_she_would_be_bald_without_it():
    strand = box(150, 30, 250, 90) | box(250, 60, 262, 200)     # (her fringe, and a lock that hangs on, all one piece)
    at, lifted, picture = _lifted('Hair_front', strand)
    out, head = _with_head(at, lifted, picture, 'Hair_front')
    assert np.array_equal(head, strand)         # (not cut at her mouth: a model draws on where a lock breaks off)
    assert np.abs(out - np.where(head[..., None], at.picture(), picture)).max() < 1


@pytest.mark.parametrize('slot, mask', [('Hair_front', box(252, 60, 264, 200)), ('Halo', box(150, 30, 250, 90))],
                         ids=['a lock beside her cheek', 'a halo'])
def test_what_leaves_no_bare_place_on_her_head_and_a_halo_stay_away_from_it(slot, mask):
    at, lifted, picture = _lifted(slot, mask)
    out, head = _with_head(at, lifted, picture, slot)
    assert not head.any() and np.array_equal(out, picture)


def test_a_lock_that_lies_on_her_face_comes_back_though_she_is_not_bald_without_it():
    at, lifted, picture = _lifted('Hair_front', box(225, 60, 240, 200))
    out, head = whole._with_her_head(at, lifted, SimpleNamespace(old=set()), given(front=['Hair_front'], head=HEAD), picture,
                                     box(150, 40, 250, 140))
    assert np.array_equal(head, box(225, 60, 240, 200)) and np.abs(out[150, 230] - CLOTH).max() < 1


def test_her_trunk_is_painted_neither_over_the_face_that_a_hand_hid_nor_over_her_chin_or_the_hair_of_her_head(monkeypatch):
    face, hand, trunk, back = box(150, 20, 250, 100), box(180, 50, 240, 110), box(120, 60, 280, 260), box(120, 50, 150, 200)
    # (her hair behind her and her face lie below the trunk in the draw order; the hand lies over both)
    at = scene(('wall', ALL, WALL), ('Hair_02', back, HAIR), ('face', face, SKIN), ('coat', trunk, CLOTH), ('hand', hand, CLOTH))
    clothes = SimpleNamespace(old={'coat', 'hand'}, worn=trunk, groups={}, bare=at.picture({'coat', 'hand'}))
    monkeypatch.setattr(whole.outfit, 'wardrobe', lambda *a, **k: clothes)
    monkeypatch.setattr(whole.outfit, 'bodily', lambda *a: set())
    monkeypatch.setattr(whole.tails, 'of_her', lambda *a: set())
    monkeypatch.setattr(whole.form, 'trunk', lambda *a: (trunk, 3))
    monkeypatch.setattr(whole.shades, 'left', lambda *a: (ALL & False, clothes.bare))
    figure = {'slots': ['Hair_02', 'face', 'coat', 'hand'], 'head_slots': ['Hair_02', 'face'], 'head': 0}
    her = whole._bared(at, None, figure, {}, given(front=[], wrist=20., head=HEAD))
    assert np.abs(her.picture[face & trunk] - SKIN).max() < 1 and np.abs(her.picture[90, 135] - HAIR).max() < 1
    # (below her mouth her hair is behind her)
    assert np.abs(her.picture[180, 135] - whole.form.GREYS['trunk']).max() < 1


def test_the_hair_down_her_back_is_painted_over_though_the_rig_calls_it_the_back_of_her_head(monkeypatch):
    face, trunk, back = box(150, 20, 250, 100), box(120, 60, 280, 260), box(120, 50, 150, 200)
    at = scene(('wall', ALL, WALL), ('Back_Head_02', back, HAIR), ('face', face, SKIN), ('coat', trunk, CLOTH))
    clothes = SimpleNamespace(old={'coat'}, worn=trunk, groups={}, bare=at.picture({'coat'}))
    monkeypatch.setattr(whole.outfit, 'wardrobe', lambda *a, **k: clothes)
    monkeypatch.setattr(whole.outfit, 'bodily', lambda *a: set())
    monkeypatch.setattr(whole.tails, 'of_her', lambda *a: set())
    monkeypatch.setattr(whole.form, 'trunk', lambda *a: (trunk, 2))
    monkeypatch.setattr(whole.shades, 'left', lambda *a: (ALL & False, clothes.bare))
    figure = {'slots': ['Back_Head_02', 'face', 'coat'], 'head_slots': ['Back_Head_02', 'face'], 'head': 0}
    her = whole._bared(at, None, figure, {}, given(front=[], wrist=20., head=HEAD))
    assert np.abs(her.picture[180, 135] - whole.form.GREYS['trunk']).max() < 1


def test_a_shade_of_her_own_hue_under_an_old_hat_is_painting_and_stays():
    hat, back = box(140, 10, 260, 60), box(130, 10, 270, 70)
    shade = tuple(int(v * .6) for v in HAIR)
    at = scene(('wall', ALL, WALL), ('Hair_back', back, shade), ('Hair_front', box(120, 60, 280, 150), HAIR), ('hat', hat, CLOTH))
    room = at.picture({'hat'})
    assert np.array_equal(whole._with_hair_there(at, SimpleNamespace(old={'hat'}, worn=hat), given(headwear=['hat']), 20., room), room)


def test_a_face_that_a_half_clear_blush_hides_half_of_is_together_with_it_before_her_trunk(monkeypatch):
    face, trunk = box(150, 20, 250, 100), box(130, 70, 270, 260)
    at = scene(('wall', ALL, WALL), ('coat', trunk, CLOTH), ('face', face, SKIN),
               ('blush', box(170, 60, 230, 90), (240, 120, 120), .5))
    clothes = SimpleNamespace(old={'coat'}, worn=trunk, groups={}, bare=at.picture({'coat'}))
    monkeypatch.setattr(whole.outfit, 'wardrobe', lambda *a, **k: clothes)
    monkeypatch.setattr(whole.outfit, 'bodily', lambda *a: set())
    monkeypatch.setattr(whole.tails, 'of_her', lambda *a: set())
    monkeypatch.setattr(whole.form, 'trunk', lambda *a: (trunk, 1))
    monkeypatch.setattr(whole.shades, 'left', lambda *a: (ALL & False, clothes.bare))
    her = whole._bared(at, None, {'slots': ['coat', 'face', 'blush'], 'head': 0}, {}, given(front=[], wrist=20.))
    assert her.ahead[face].all()


def test_of_one_who_wears_little_all_that_goes_is_grey_bare_skin_too_but_not_her_head():
    suit, arm, leg = box(160, 100, 240, 180), box(100, 100, 130, 220), box(170, 190, 230, 290)
    at = scene(('wall', ALL, WALL), ('face', box(150, 20, 250, 80), SKIN), ('arm', arm, SKIN), ('leg', leg, SKIN),
               ('suit', suit, CLOTH))
    seen = whole._greyed(at.picture(), bare(at, ['arm', 'leg', 'suit']), at, given(), suit)
    for spot in (suit, arm, leg):
        assert np.abs(seen[spot] - ground.GREY).max() == 0
    assert np.abs(seen[60, 200] - SKIN).max() < 1


@pytest.mark.parametrize('lined', [True, False], ids=['drawn to its end', 'a flat patch'])
def test_back_hair_that_the_rig_has_finished_under_old_clothes_is_not_drawn_anew(lined):
    back, coat, body = box(120, 40, 280, 250), box(100, 120, 300, 280), box(170, 90, 230, 300)
    at = scene(('wall', ALL, WALL), ('Hair_back', back, HAIR), ('coat', coat, CLOTH))
    if lined:
        at.layers[1]['sample'][back & ~wear(back, 3), :3] = np.float32((40, 30, 20)) / 255
    aside, apart = box(280, 130, 294, 200), box(340, 130, 360, 200)     # (her hair as the drawing has it)
    her = SimpleNamespace(clothes=SimpleNamespace(old={'coat'}, worn=coat, bare=at.picture({'coat'})), scene=at, thick=20., ahead=ALL & False)
    kept, beside = whole._finished_hair(her, {'slots': ['Hair_back']}, body, {'hair': back | aside | apart})
    if lined:
        assert np.array_equal(kept, back & ~body) and beside[aside].all() and not beside[apart].any()
    else:
        assert not kept.any() and not beside.any()


def test_the_hair_of_her_head_that_goes_on_past_the_round_of_it_stays_the_rigs():
    net, hat, body = box(120, 40, 280, 200), box(100, 30, 300, 220), box(170, 90, 230, 300)
    at = scene(('wall', ALL, WALL), ('Hair_net', net, HAIR), ('hat', hat, CLOTH))
    at.layers[1]['sample'][net & ~wear(net, 3), :3] = np.float32((40, 30, 20)) / 255
    ahead = net & box(0, 0, 400, 180)
    her = SimpleNamespace(clothes=SimpleNamespace(old={'hat'}, worn=hat, bare=at.picture({'hat'})), scene=at, thick=20., ahead=ahead)
    kept, beside = whole._finished_hair(her, {'slots': ['Hair_net']}, body, {'hair': ahead})
    assert np.array_equal(kept, net & ~ahead & ~body) and not beside.any()


def test_what_the_drawing_has_on_her_other_side_does_not_go_with_the_strands_beside_her_finished_hair():
    back, coat, body = box(120, 40, 200, 250), box(100, 120, 300, 280), box(170, 90, 230, 300)
    at = scene(('wall', ALL, WALL), ('Hair_back', back, HAIR), ('coat', coat, CLOTH))
    at.layers[1]['sample'][back & ~wear(back, 3), :3] = np.float32((40, 30, 20)) / 255
    aside, other = box(106, 130, 120, 200), box(230, 140, 290, 200)
    her = SimpleNamespace(clothes=SimpleNamespace(old={'coat'}, worn=coat, bare=at.picture({'coat'})), scene=at, thick=20., ahead=ALL & False)
    # (the mask of her is a little wider than she is, all round)
    found = {'hair': back | aside, 'girl': grow(body | back, 1) | other}
    kept, beside = whole._finished_hair(her, {'slots': ['Hair_back']}, body, found)
    assert kept[back & ~body].all() and beside[aside].all() and not beside[box(230, 0, 400, 300)].any()


def test_what_shows_between_her_chin_and_her_collar_does_not_go_with_the_strands_beside_her_finished_hair():
    back, coat, face, body = box(120, 40, 200, 250), box(100, 120, 300, 280), box(200, 40, 300, 150), box(200, 162, 300, 300)
    at = scene(('wall', ALL, WALL), ('Hair_back', back, HAIR), ('coat', coat, CLOTH))
    at.layers[1]['sample'][back & ~wear(back, 3), :3] = np.float32((40, 30, 20)) / 255
    her = SimpleNamespace(clothes=SimpleNamespace(old={'coat'}, worn=coat, bare=at.picture({'coat'})), scene=at, thick=20., ahead=face)
    neck = box(200, 150, 300, 162)
    kept, beside = whole._finished_hair(her, {'slots': ['Hair_back']}, body, {'hair': back, 'girl': back | neck | body})
    assert kept[back].all() and not beside[wear(neck, 2)].any()


def test_the_large_drawing_begins_with_the_hair_that_was_put_back_on_her_head_and_without_the_grey_of_her_trunk():
    face, fringe, trunk, hers = box(150, 40, 250, 140), box(150, 30, 250, 90), box(80, 140, 320, 290), box(180, 150, 220, 290)
    at = scene(('wall', ALL, WALL), ('face', face, SKIN), ('coat', trunk, CLOTH), ('Hair_front', fringe, HAIR))
    at = at.lifting(['Hair_front'])
    room = at.picture({'coat'})
    picture = np.where(fringe[..., None], HAIR, np.where(trunk[..., None], whole.form.GREYS['trunk'], room)).astype(np.float32)
    clothes = SimpleNamespace(old={'coat'}, worn=trunk, bare=room)
    her = SimpleNamespace(scene=at, clothes=clothes, ahead=face | fringe, trunk=trunk, room=room, picture=picture)
    drawn = np.where(hers[..., None], (200, 40, 40), picture).astype(np.float32)
    _, about = whole._large(her, {'slots': {'face'}, 'head_slots': {'face'}}, drawn, SimpleNamespace(hers=hers, before=ALL & False),
                            ALL & False, {'face': face}, (0, 0, 400, 300))
    assert np.abs(about[60, 200] - HAIR).max() < 1 and np.abs(about[110, 160] - SKIN).max() < 1
    assert np.abs(about[220, 100] - WALL).max() < 1 and np.abs(about[220, 200] - (200, 40, 40)).max() < 1


def test_her_face_is_no_finished_hair_beside_which_the_drawings_gives_way():
    back, coat, face, body = box(120, 40, 280, 190), box(100, 160, 300, 280), box(170, 60, 230, 200), box(170, 210, 330, 300)
    at = scene(('wall', ALL, WALL), ('Hair_back', back, HAIR), ('Face', face, SKIN), ('coat', coat, CLOTH))
    at.layers[2]['sample'][face & ~wear(face, 3), :3] = np.float32((40, 30, 20)) / 255
    her = SimpleNamespace(clothes=SimpleNamespace(old={'coat'}, worn=coat, bare=at.picture({'coat'})), scene=at, thick=20., ahead=face)
    kept, beside = whole._finished_hair(her, {'slots': ['Hair_back', 'Face']}, body, {'hair': (back | box(120, 190, 280, 210)) & ~face})
    assert not kept.any() and not beside.any(), 'her hair goes on down to her shoulder, where the rig has ended it under the coat'


def test_a_lock_that_only_the_drawing_has_leaves_no_hole_in_her():
    lock, head = box(180, 120, 220, 180), box(160, 40, 240, 122)
    body, none = box(100, 110, 300, 290) & ~head & ~lock, ALL & False
    assert whole._hair_in_her(body, head, lock, none)[lock & ~head].all()
    # what shows there is the room when no hair is drawn, and beside her it is none of her
    assert not whole._hair_in_her(body, head, none, none).any()
    # nor the hair down her back, which shows beside her neck
    assert not whole._hair_in_her(body, head, lock, lock).any()
    assert not whole._hair_in_her(body & ~box(180, 120, 400, 180), head, lock | box(180, 120, 400, 180), none).any()


def test_a_lock_between_her_shirt_and_an_arm_before_that_lies_on_her_where_her_trunk_is():
    lock, arm, none = box(200, 120, 214, 180), box(214, 110, 260, 290), ALL & False
    at = (box(100, 110, 260, 290) & ~lock, none, lock, none, 10., arm)
    assert not whole._hair_in_her(*at).any() and not whole._hair_in_her(*at, box(100, 110, 190, 290)).any()
    assert whole._hair_in_her(*at, box(100, 110, 240, 290))[lock].all()
    # (what shows between her chin and a lock is behind her neck, however broad her trunk was there: a model draws a neck slimmer)
    neck, head = box(150, 180, 200, 290), box(100, 20, 230, 120) | box(100, 100, 200, 180) | box(214, 100, 230, 200) | box(200, 180, 230, 200)
    assert not whole._hair_in_her(neck, head, lock, none, 10., none, box(100, 110, 240, 290)).any()


def test_the_rigs_own_hair_that_shows_between_her_hand_and_her_shoulder_is_behind_both():
    hand, back, shoulder, none = box(100, 60, 180, 160), box(180, 20, 210, 200), box(210, 100, 300, 290), ALL & False
    room = np.full(SIZE + (3,), WALL, np.float32)
    drawn = room.copy()
    drawn[back], drawn[hand], drawn[shoulder], drawn[box(177, 60, 180, 160)] = HAIR, SKIN, CLOTH, (60, 40, 40)
    at = (drawn, hand | shoulder, {'hair': back, 'arm': hand, 'shirt': shoulder}, none, room, grow(back, 2))
    assert whole._without_strands(*at)[1][back].any()
    out, hers = whole._without_strands(*at, back)
    assert not hers[back].any() and np.array_equal(out[hand], drawn[hand]), 'her hand keeps its outline'


def test_a_lock_on_her_goes_whole_where_the_rigs_hair_behind_her_shows_in_the_middle_of_it():
    body, lock, back = box(100, 60, 300, 280), box(190, 80, 204, 240), box(190, 105, 204, 215)
    drawn = np.full(SIZE + (3,), WALL, np.float32)
    drawn[body], drawn[lock] = SKIN, HAIR
    none, room = ALL & False, np.full(SIZE + (3,), WALL, np.float32)
    out, hers = whole._without_strands(drawn, body & ~lock, {'hair': lock}, none, room, none, back)
    ends = lock & ~back         # (each too small to be told for a lock by itself)
    assert hers[ends].all() and np.abs(out[ends] - SKIN).max() < 3 and not hers[back].any()


def test_the_hair_behind_her_goes_on_to_her_shoulder_where_the_rigs_ends():
    neck, shoulder, head = box(100, 110, 160, 290), box(100, 180, 300, 290) | box(300, 100, 330, 290), box(90, 20, 260, 112)
    behind, goes_on = box(160, 60, 300, 160) & ~head, box(160, 160, 300, 180)
    assert not whole._hair_in_her(neck | shoulder, head, behind | goes_on, behind, 100.).any()


def test_where_her_head_is_and_how_she_is_built_go_on_from_the_small_drawing_to_the_large_one(monkeypatch, tmp_path):
    at, more = scene(('wall', ALL, WALL)), dict.fromkeys(('props', 'front', 'hers', 'wrist', 'tone', 'joints'))
    told = given(place=[0, 0, 400, 300], size=[400, 300], head=HEAD, tall={'wrist': 20.}, **more)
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
    told = json.loads((tmp_path / 'judge.json').read_text())
    assert told['head'] == HEAD and told['tall'] == {'wrist': 20.}


def test_a_skull_that_a_rig_calls_her_head_is_bald_without_her_fringe():
    fringe = box(150, 30, 250, 90)
    at = scene(('wall', ALL, WALL), ('Head', box(150, 40, 250, 140), SKIN), ('Hair_front', fringe, HAIR))
    lifted = at.lifting(['Hair_front'])
    assert np.array_equal(_with_head(at, lifted, lifted.picture(), 'Hair_front')[1], fringe)


def _undressed(monkeypatch, at, trunk, slots, head_slots=(), level=1, **more):
    """What is left of her when her coat goes, whose trunk the model is shown at `trunk`."""
    clothes = SimpleNamespace(old={'coat'}, worn=trunk, groups={}, bare=at.picture({'coat', *more.get('front', ())}))
    monkeypatch.setattr(whole.outfit, 'wardrobe', lambda *a, **k: clothes)
    monkeypatch.setattr(whole.outfit, 'bodily', lambda *a: set())
    monkeypatch.setattr(whole.tails, 'of_her', lambda *a: set())
    monkeypatch.setattr(whole.form, 'trunk', lambda *a: (trunk, level))
    monkeypatch.setattr(whole.shades, 'left', lambda *a: (ALL & False, clothes.bare))
    figure = {'slots': slots, 'head_slots': set(head_slots), 'head': 0}
    return whole._bared(at, None, figure, {}, given(**{'front': [], 'wrist': 20.} | more))


def test_her_hair_lies_before_her_trunk_when_she_bends_to_the_camera(monkeypatch):
    trunk, fringe = box(100, 10, 300, 260), box(130, 25, 270, 90)
    at = scene(('wall', ALL, WALL), ('coat', trunk, CLOTH), ('face', box(150, 40, 250, 140), SKIN), ('Hair_front', fringe, HAIR))
    her = _undressed(monkeypatch, at, trunk, ['coat', 'face', 'Hair_front'], front=['Hair_front'], head=HEAD)
    assert her.ahead[fringe].all() and np.abs(her.picture[fringe] - HAIR).max() < 1
    assert np.abs(her.picture[200, 200] - whole.form.GREYS['trunk']).max() < 1


@pytest.mark.parametrize('apart, thick', [(6, 20.), (75.2, 16.), (140, 20.)], ids=['from her side', 'from above', 'from the front'])
def test_her_shoulders_tell_how_large_she_is_only_when_she_does_not_turn_her_side_to_the_camera(monkeypatch, apart, thick):
    joints = [[200, 100, .9] for _ in range(17)]
    joints[6] = [200 + apart, 100, .9]
    trunk = box(150, 80, 250, 260)
    her = _undressed(monkeypatch, scene(('wall', ALL, WALL), ('coat', trunk, CLOTH)), trunk, ['coat'], joints=joints)
    assert abs(her.thick - thick) < .01


def test_the_hair_of_her_other_heads_is_mended_where_what_goes_from_them_was(monkeypatch):
    asked = []
    record = lambda scene_, figure, old, gone, size: asked.append((figure['slots'], old, gone, size)) or ([], [])
    monkeypatch.setattr(whole.roots, 'mends', record)
    at = scene(('wall', ALL, WALL), ('coat', box(100, 80, 300, 260), CLOTH))
    side = {'slots': ['Side_hair', 'Side_Hat'], 'hats': ['Side_Hat'], 'size': 40.}
    _undressed(monkeypatch, at, box(100, 80, 300, 260), ['coat'], others=[side])
    assert asked[1:] == [({'Side_hair', 'Side_Hat'}, {'coat', 'Side_Hat'}, {'Side_Hat'}, 40.)]


def test_her_hair_above_her_mouth_is_held_for_the_first_steps_of_a_small_drawing(monkeypatch, tmp_path):
    monkeypatch.setattr(whole.outfit, 'features', lambda *a: ALL & False)
    monkeypatch.setattr(whole.dressing, 'in_view', lambda *a: (0, 0, 400, 300))
    monkeypatch.setattr(whole, '_stills', lambda *a: None)
    at = scene(('wall', ALL, WALL))
    trunk, hair = box(100, 40, 300, 260), box(100, 40, 200, 260)
    her = SimpleNamespace(scene=at, clothes=SimpleNamespace(worn=ALL & False), trunk=trunk, ahead=hair,
                          thick=20., longer=lambda: ALL & False, picture=at.picture(), below=[], over=[])
    told = whole._shown(tmp_path, at, None, {}, her, given(head=HEAD), ALL & False, ALL & False)
    free = np.asarray(Image.open(tmp_path / 'free.png'), float)
    left, top, right, bottom = told['wide']
    value = lambda x, y: free[(y - top) * free.shape[0] // (bottom - top), (x - left) * free.shape[1] // (right - left)]
    assert abs(value(150, 80) - 255 * .9) < 2, 'let go a little later'
    assert value(150, 200) == 255 == value(250, 80), 'not her hair below her mouth, nor what is no hair of hers'


def test_hair_that_lies_behind_her_trunk_does_not_hang_before_her():
    back, lock = box(100, 40, 300, 200), box(150, 40, 170, 240)
    at = scene(('wall', ALL, WALL), ('Hair_02', back, HAIR), ('coat', box(120, 100, 280, 280), CLOTH), ('Hair_01', lock, HAIR))
    assert np.array_equal(whole._hangs_before_her(at.lifting(['Hair_01', 'Hair_02']), 2.), lock)


def _taken_off(monkeypatch, tmp_path, at, front, old=(), worn=ALL & False, her=None):
    """What `show` lifts for the drawing and what it takes away of hair, by the slots of a scene."""
    hair, seen = {row['slot'] for row in at.attachments if 'Hair' in row['slot']}, []
    figure, told = {'slots': hair, 'head_slots': hair}, given(front=front, wrist=20.)
    monkeypatch.setattr(whole.dressing, 'told', lambda *a: (at, None, figure, {}, told, {}, ALL & False))
    monkeypatch.setattr(whole.outfit, 'wardrobe', lambda *a, **k: SimpleNamespace(old=set(old), groups={}, worn=worn))
    monkeypatch.setattr(whole.dressing, 'goes_too', lambda *a: [])
    her = her or SimpleNamespace(clothes=SimpleNamespace(old=set(old)))
    monkeypatch.setattr(whole, '_bared', lambda *a: seen.append((a[-1]['front'], a[-1]['gone'])) or her)
    monkeypatch.setattr(whole.dressing, 'without', lambda *a: set())
    monkeypatch.setattr(whole.dressing, 'breaks', lambda *a, **k: None)
    monkeypatch.setattr(whole, '_shown', lambda *a: {})
    whole.show(None, None, None, None, tmp_path)
    return seen[-1]


def test_a_strand_that_lies_on_one_that_goes_away_does_not_stay_in_the_air(monkeypatch, tmp_path):
    at = scene(('wall', ALL, WALL), ('Hair_04', box(100, 100, 200, 260), HAIR), ('Hair_05', box(110, 150, 150, 250), HAIR),
               ('Hair_01', box(160, 90, 200, 270), HAIR))
    assert _taken_off(monkeypatch, tmp_path, at, ['Hair_01']) == (['Hair_01', 'Hair_04', 'Hair_05'], [])


def test_the_end_of_a_lock_whose_root_her_old_arm_hid_goes_with_that(monkeypatch, tmp_path):
    lock, arm = box(100, 100, 150, 200), box(60, 160, 300, 220)
    at = scene(('wall', ALL, WALL), ('Hair_01', lock, HAIR), ('arm', arm, SKIN))
    at.layers[1]['sample'][lock & ~wear(lock, 3) & ~box(103, 190, 147, 200), :3] = np.float32((40, 30, 20)) / 255
    assert _taken_off(monkeypatch, tmp_path, at, ['Hair_01'], ['arm'], arm) == ([], ['Hair_01'])


@pytest.mark.parametrize('top, room, afloat', [(200, False, {'BS_hair_7'}), (110, False, set()), (110, True, {'BS_hair_7'})],
                         ids=['her new body lies lower', 'it lies as high', 'the drawing has the room between them'])
def test_hair_that_came_out_from_behind_her_old_body_goes_when_nothing_of_her_reaches_it(top, room, afloat):
    head = box(140, 10, 240, 70)
    at = scene(('wall', ALL, WALL), ('BS_hair_7', box(280, 60, 340, 140), HAIR), ('BS_hair_1', box(110, 30, 150, 160), HAIR),
               ('coat', box(150, 66, 290, 280), CLOTH), ('face', head, SKIN), ('Hair_Shadow', box(20, 240, 80, 280), (0, 0, 0), .4))
    undone, figure = bare(at, ['coat'], ahead=head), {'slots': {'BS_hair_7', 'BS_hair_1', 'coat', 'face', 'Hair_Shadow'}}
    undone.level, undone.below = 3.5, []
    assert whole._afloat(at, undone, figure, box(150, 66, 200, 280) | box(150, top, 330, 280), box(270, 90, 350, 140) & room) == afloat


@pytest.mark.parametrize('order, behind', [(('Hair_back', 'coat'), True), (('coat', 'Hair_back'), False)],
                         ids=['it runs on behind her coat', 'it lies on her coat'])
def test_hair_that_reaches_her_head_and_runs_on_behind_her_clothes_is_not_painted_over_her_trunk(monkeypatch, order, behind):
    trunk, mane = box(120, 100, 280, 260), box(110, 10, 290, 290)
    rows = {'Hair_back': ('Hair_back', mane, HAIR), 'coat': ('coat', trunk, CLOTH)}
    # (the back of her coat lies under all of it)
    at = scene(('wall', ALL, WALL), ('cape', box(110, 100, 290, 290), CLOTH), *(rows[name] for name in order),
               ('face', box(150, 40, 250, 140), SKIN))
    clothes = SimpleNamespace(old={'coat', 'cape'}, worn=trunk, groups={}, bare=at.picture({'coat', 'cape', 'Hair_back'}))
    monkeypatch.setattr(whole.outfit, 'wardrobe', lambda *a, **k: clothes)
    monkeypatch.setattr(whole.outfit, 'bodily', lambda *a: set())
    monkeypatch.setattr(whole.tails, 'of_her', lambda *a: set())
    monkeypatch.setattr(whole.form, 'trunk', lambda *a: (trunk, 2.5))
    monkeypatch.setattr(whole.shades, 'left', lambda *a: (ALL & False, clothes.bare))
    her = whole._bared(at, None, {'slots': ['Hair_back', 'cape', 'coat', 'face'], 'head': 0}, {},
                       given(front=['Hair_back'], wrist=20., head=HEAD))
    assert np.abs(her.picture[200, 200] - (whole.form.GREYS['trunk'] if behind else HAIR)).max() < 1
    assert her.ahead[200, 200] != behind and np.abs(her.picture[280, 200] - HAIR).max() < 1      # (below her trunk it is seen)


def test_the_end_of_her_braid_that_the_rig_does_not_count_to_her_goes_when_nothing_of_her_reaches_it():
    head = box(140, 10, 240, 70)
    at = scene(('wall', ALL, WALL), ('BS_hair_7', box(280, 60, 340, 140), HAIR), ('BS_hair_1', box(110, 30, 150, 160), HAIR),
               ('coat', box(150, 66, 290, 280), CLOTH), ('face', head, SKIN), ('Doll_hair', box(20, 240, 80, 280), HAIR))
    undone = bare(at, ['coat'], ahead=head)
    undone.level, undone.below = 3.5, []
    new = box(150, 66, 200, 280) | box(150, 200, 330, 280)
    assert whole._afloat(at, undone, {'slots': {'BS_hair_1', 'coat', 'face'}}, new, ALL & False) == {'BS_hair_7'}


@pytest.mark.parametrize('beside, lined, goes', [(False, False, True), (True, False, False), (False, True, False)],
                         ids=['a cut end all alone', 'other hair beside it', 'painted to its end'])
def test_the_cut_end_of_a_lock_that_lay_under_her_old_clothes_does_not_come_out_from_behind_her_new_arm(beside, lined, goes):
    head, lock = box(140, 10, 240, 70), box(200, 90, 340, 150)
    more = [('Hair_9', box(260, 0, 390, 92), HAIR)] if beside else []     # (on the lock and in sight, not on her head)
    at = scene(('wall', ALL, WALL), ('BS_hair_7', lock, HAIR), *more, ('coat', box(150, 66, 380, 280), CLOTH), ('face', head, SKIN))
    if lined:
        at.layers[1]['sample'][lock & ~wear(lock, 3), :3] = np.float32((40, 30, 20)) / 255
    undone = bare(at, ['coat'], ahead=head)
    undone.level, undone.below = 3.5, []
    figure = {'slots': {'BS_hair_7', 'Hair_9', 'coat', 'face'}}
    assert whole._afloat(at, undone, figure, box(150, 66, 280, 280), ALL & False) == ({'BS_hair_7'} if goes else set())


def test_on_a_canvas_that_holds_more_than_the_view_her_trunk_goes_on_in_grey_and_is_let_go_there(tmp_path):
    at = scene(('wall', ALL, WALL), ('face', box(150, 20, 250, 80), SKIN))
    her = bare(at, [], box(170, 90, 230, 160))
    her.picture = her.room = at.picture()
    her.tail = ALL & False
    told = given(axis=[[200, 100], [200, 250]], tall={'wrist': 20.})
    place, wide = (0, 0, 400, 160), (-80, -48, 496, 336)      # (sides of 32s)
    worn, free = ALL & False, box(100, 80, 300, 150)
    size = whole._on_a_canvas(tmp_path, at, her, told, worn, free, ALL & False, place, wide, 576 * 384, 576 * 384)
    start = np.asarray(Image.open(tmp_path / 'start.png'), int)
    free = np.asarray(Image.open(tmp_path / 'free.png'), int)
    assert start.shape[:2] == (384, 576) == free.shape and size == [576, 384]     # (one px of the drawing for one of the still)
    spot = lambda x, y: (y - wide[1], x - wide[0])
    for x, y in ((-40, 50), (50, 300), (440, 200)):
        assert np.abs(start[spot(x, y)] - ground.GREY).max() < 3, (x, y)
    assert np.abs(start[spot(200, 210)] - form.GREYS['trunk']).max() < 3      # (below the view's edge)
    assert np.abs(start[spot(50, 50)] - WALL).max() < 3
    for x, y in ((-40, 50), (200, 210), (440, 200)):
        assert free[spot(x, y)] == 255, (x, y)
    assert free[spot(50, 40)] == 0


def test_a_drawing_on_a_wider_canvas_is_read_as_its_part_that_shows_the_view(tmp_path):
    place, wide, size = (40, 20, 200, 180), (-24, -44, 264, 244), (240, 320)
    shown = np.random.default_rng(2).integers(0, 255, (10, 10, 3)).repeat(16, 0).repeat(16, 1).astype(np.uint8)
    mask = np.uint8(box(60, 40, 120, 100)[place[1]:place[3], place[0]:place[2]]) * 255
    large = np.uint8(standing.lay(np.pad(mask, ((20, 60), (40, 40))), place, wide, 0))
    for folder, picture in (('cut', mask), ('wide', large)):
        (tmp_path / folder).mkdir()
        Image.fromarray(picture).save(tmp_path / folder / 'arm.png')
    drawing = Image.fromarray(np.uint8(standing.lay(np.pad(shown, ((20, 60), (40, 40), (0, 0))), place, wide, 128)))
    assert np.array_equal(np.asarray(steps._part(drawing, place, wide)), shown)
    one, other = steps._masks(tmp_path / 'cut', place, size), steps._masks(tmp_path / 'wide', place, size, wide)
    assert one['arm'].any() and np.array_equal(one['arm'], other['arm'])


def test_a_limb_before_her_hair_takes_its_outline_along():
    arm, body = box(100, 100, 300, 140), box(100, 130, 160, 300)
    found = wear(arm, 4) & ~box(200, 118, 204, 122)
    limb = whole._with_its_outline(found, arm | body, arm & False)
    assert (arm & ~limb & box(166, 100, 300, 140)).sum() == 0
    assert not (limb & box(100, 150, 160, 300)).any()
    head = box(240, 60, 300, 98)
    assert not (whole._with_its_outline(found, arm | body, head) & grow(head, whole.NECK) & ~found).any()


def test_a_forearm_that_lies_before_her_chin_comes_before_her_hair_with_its_edge_over_her_head():
    face, arm = box(150, 20, 250, 110), box(190, 70, 214, 250)
    her = SimpleNamespace(limb=arm, sleeves=ALL & False, before=arm & face)
    front = whole._before_her_hair(SimpleNamespace(trunk=box(120, 100, 280, 300), thick=20.), her, face & ~grow(arm & face, 3),
                                   ALL & False, ALL & False, None, ALL)
    assert front[box(190, 80, 214, 110)].all()


def _chin(*marks):
    """Her head before the wall, the line of her chin at its end, and more on that: (where, colour) each."""
    out = np.full(SIZE + (3,), WALL, np.float32)
    head = box(100, 20, 300, 100)
    out[head], out[box(100, 97, 300, 100)] = SKIN, (60, 40, 50)
    for where, colour in marks:
        out[where] = colour
    return out, head


def test_a_second_line_of_her_head_beside_her_is_painted_over_with_the_room():
    room, head = _chin()
    twice = box(100, 104, 300, 107)
    drawn = _chin((box(100, 97, 300, 104), SKIN), (twice, (60, 40, 50)))[0]      # (her chin is drawn a little lower)
    out, _ = whole._under_her_chin(drawn, box(150, 200, 250, 280), head, room, ALL & False, raw=drawn)
    assert np.abs(out[box(120, 104, 280, 107)] - WALL).max() < 1


def test_no_strip_of_the_room_is_painted_between_a_finger_and_the_line_of_her_chin_under_it():
    room, head = _chin()
    finger = box(200, 80, 400, 94)
    drawn = _chin((finger, SKIN), (finger & ~wear(finger, 3), (60, 40, 50)))[0]
    head &= ~grow(finger, 3)
    out, _ = whole._under_her_chin(drawn, finger, head, room, finger, head, drawn, ahead=box(100, 20, 300, 100))
    assert np.abs(out[box(210, 95, 290, 97)] - SKIN).max() < 1


def test_the_room_stays_open_in_the_corner_under_a_finger_that_lies_before_her_chin():
    room, head = _chin()
    finger, body = box(150, 60, 170, 200), box(150, 105, 280, 200)
    drawn = np.where(finger[..., None] | body[..., None], np.float32(SKIN), room)
    drawn[box(170, 100, 280, 105)] = CLOTH      # (what the model has in the slit between her chin and her body is not the room)
    out, hers = whole._under_her_chin(drawn, finger | body,
                                      head & ~finger, room, finger | body, ahead=head)
    assert not hers[box(174, 101, 180, 104)].any() and hers[box(200, 101, 260, 104)].all()


def test_the_room_behind_her_neck_is_kept_as_it_was_before_her_hair_there_was_mended(monkeypatch):
    trunk, mended = box(100, 100, 300, 260), box(200, 60, 240, 100)
    mend = SimpleNamespace(behind=True, mask=lambda size: mended)
    monkeypatch.setattr(whole.roots, 'mends', lambda *a: ([], []))
    monkeypatch.setattr(whole.roots, 'backs', lambda *a: [mend])
    monkeypatch.setattr(whole.roots, 'laid', lambda picture, *a: np.where(mended[..., None], np.float32(HAIR), picture))
    at = scene(('wall', ALL, WALL), ('coat', trunk, CLOTH))
    her = _undressed(monkeypatch, at, trunk, ['coat'])
    assert her.unmended is not None and np.abs(her.unmended[mended] - WALL).max() < 1 and np.abs(her.room[mended] - HAIR).max() < 1


def _beside_her_neck(gap, tint=1., line=True, worn=ALL, mixed=None):
    """What comes of the hair behind her neck, that the rig has only up to column 150 and that the drawing goes on with, a shade
    darker, up to her; at `gap` it has the room, and a mask of her goes as far as the hair. Her old clothes were at `worn`."""
    back, neck, hair = box(40, 40, 360, 280), box(180, 40, 240, 280), box(40, 40, 150, 280)
    at = scene(('wall', ALL, WALL), ('Hair_back', hair, HAIR))
    drawn = at.picture()
    drawn[back] = np.array(HAIR) * .95
    drawn[grow(neck, 2) if line else neck], drawn[neck] = (60, 40, 50), SKIN
    drawn[gap & ~grow(neck, 2)] = np.array(WALL) * tint
    if mixed is not None:
        drawn[mixed] = (175, 155, 130)      # (the hair and the room run into each other there)
    hers = grow(neck, 2) | gap
    clothes = SimpleNamespace(old=set(), bare=at.picture(), worn=worn)
    her = SimpleNamespace(clothes=clothes, scene=at, ahead=ALL & False, mends=(), thick=40.)
    return (*whole._in_her_hair(her, {'slots': ['Hair_back']}, hers, {'hair': back & ~hers}, drawn), neck)


@pytest.mark.parametrize('tint', [1., .8], ids=['as the room is', 'darker beside her line'])
def test_the_room_that_a_drawing_has_between_her_neck_and_her_hair_becomes_hair(tint):
    gap = box(172, 100, 178, 140)
    out, again, hers, filled, neck = _beside_her_neck(gap, tint)
    bit = gap & ~grow(neck, 3)       # (beside that lies the line round her)
    assert again[box(100, 60, 140, 260)].any() and not hers[bit].any() and hers[neck].all()
    assert np.abs(out[bit] - np.array(HAIR)).max() < 20 and np.abs(out[neck] - SKIN).max() < 1
    assert filled[bit].all() and not filled[neck].any(), 'which the rig has not, so that it is painted'


def test_a_lock_that_a_drawing_has_a_little_aside_ends_at_the_line_the_rig_has_there():
    lock, line = box(100, 40, 160, 260), box(100, 40, 102, 260)
    at = scene(('wall', ALL, WALL), ('Hair_back', lock, HAIR))
    picture = at.picture()
    picture[line] = (60, 40, 50)
    drawn, aside = picture.copy(), box(94, 40, 100, 260)
    drawn[box(94, 40, 160, 260)] = np.float32(HAIR) * .95
    drawn[box(94, 40, 96, 260)] = (60, 40, 50)
    clothes = SimpleNamespace(old=set(), bare=picture, worn=ALL)
    her = SimpleNamespace(clothes=clothes, scene=at, ahead=ALL & False, mends=(), thick=40.)
    found = {'hair': box(94, 40, 160, 260)}
    out = whole._in_her_hair(her, {'slots': ['Hair_back']}, ALL & False, found, drawn)[0]
    inner = box(0, 50, 400, 250)
    assert np.abs(out[aside & inner] - np.array(WALL)).max() < 2 and np.abs(out[line & inner] - (60, 40, 50)).max() < 2


def test_a_gap_beside_her_that_no_old_clothes_hid_stays_as_the_rig_has_it():
    gap = box(172, 100, 178, 140)
    out, _, _, filled, neck = _beside_her_neck(gap, worn=ALL & False)
    bit = gap & ~grow(neck, 3)
    assert not filled.any() and np.abs(out[bit] - np.array(WALL)).max() < 20


def test_a_wide_opening_beside_her_neck_shows_the_room():
    gap = box(152, 100, 178, 140)
    out, *_ = _beside_her_neck(gap)
    assert np.abs(out[box(158, 106, 172, 134)] - WALL).max() < 1


def _new_hands_on(slot, thing, hands, old_hand):
    """What of the room is told to be in her new hands, with one thing in it that her old hand lay on or not."""
    at = scene(('wall', ALL, WALL), (slot, thing, CLOTH), ('R_hand', old_hand, SKIN))
    undone = SimpleNamespace(scene=at, clothes=SimpleNamespace(old={'R_hand'}), over=[], below=[], level=0, thick=20.)
    her = SimpleNamespace(hers=hands, holds=ALL & False)
    return whole._in_her_new_hands(at, undone, {'slots': {'R_hand'}}, {'hands': ['R_hand']}, {'hand': hands}, her)[0]


BAR, ENDS_OF_BAR, OLD_HAND = box(100, 150, 300, 162), box(95, 140, 125, 175) | box(275, 140, 305, 175), box(150, 140, 200, 175)


def test_a_thing_her_old_hand_held_that_her_new_hands_end_on_goes_whole():
    assert _new_hands_on('S_magazine_01', BAR, ENDS_OF_BAR, OLD_HAND) == {'S_magazine_01'}


@pytest.mark.parametrize('slot, thing, hands, old_hand', [
    ('Table_01', box(20, 150, 380, 290), ENDS_OF_BAR, OLD_HAND),
    ('S_magazine_01', BAR, box(95, 140, 125, 175), OLD_HAND),
    ('S_magazine_01', BAR, ENDS_OF_BAR, box(20, 20, 60, 60))], ids=['a table is large', 'a hand rests on its end', 'she did not hold it'])
def test_a_thing_of_the_room_that_a_hand_of_hers_only_lies_on_stays(slot, thing, hands, old_hand):
    assert _new_hands_on(slot, thing, hands, old_hand) == set()


def test_all_that_a_drawing_has_of_a_held_thing_is_hers_where_the_rig_had_it_and_nothing_apart_from_it():
    room = np.full(SIZE + (3,), WALL, np.float32)
    rig = np.where(BAR[..., None], np.float32(CLOTH), room)
    kept, end, patch = box(100, 150, 160, 162), box(250, 146, 300, 166), box(330, 40, 370, 90)
    drawn = np.where(kept[..., None], rig, room)
    drawn[box(180, 146, 250, 166) | end | patch] = 20      # (she holds it in the middle, its end drawn wider than the rig's)
    out = body.of_the_thing(drawn, rig, room, BAR, box(180, 146, 250, 166), ALL & False, 10.)
    assert out[wear(kept, 2)].all() and out[wear(end, 3)].all()
    assert not out[grow(patch, 2)].any() and not out[box(166, 150, 174, 162)].any()


def test_a_lock_that_would_hang_in_the_air_is_lifted_like_the_other_hair_before_her(monkeypatch, tmp_path):
    face, coat, cut, worn = box(150, 40, 250, 110), box(100, 100, 300, 280), box(320, 200, 330, 290), box(100, 190, 320, 280)
    at = scene(('wall', ALL, WALL), ('Hair_cut', cut, HAIR), ('coat', coat, CLOTH), ('face', face, SKIN))
    clothes = SimpleNamespace(old={'coat'}, worn=worn)
    her = SimpleNamespace(scene=at, clothes=clothes, trunk=box(160, 110, 240, 270), ahead=face, below=[])
    monkeypatch.setattr(whole.outfit, 'head', lambda *a: HEAD)
    monkeypatch.setattr(whole.build, 'tall', lambda *a: None)
    assert _taken_off(monkeypatch, tmp_path, at, [], ['coat'], worn, her)[0] == ['Hair_cut']


def test_a_mend_before_her_lies_over_her_new_trunk_only_where_it_goes_on_from_her_hair(monkeypatch):
    trunk, on, alone = box(100, 100, 300, 280), box(245, 120, 280, 160), box(180, 200, 230, 230)
    mends = [SimpleNamespace(behind=False, mask=lambda size, spot=spot: spot) for spot in (on, alone)]
    monkeypatch.setattr(whole.roots, 'mends', lambda *a: (mends, []))
    monkeypatch.setattr(whole.roots, 'laid', lambda picture, *a: picture)
    at = scene(('wall', ALL, WALL), ('coat', trunk, CLOTH), ('face', box(150, 40, 250, 140), SKIN))
    her = _undressed(monkeypatch, at, trunk, ['coat', 'face'])
    assert her.ahead[on].all() and not her.ahead[alone].any()


def test_the_back_of_her_head_that_her_old_clothes_hid_is_painted_over_by_her_new_trunk(monkeypatch):
    back, trunk = box(120, 60, 280, 260), box(100, 100, 300, 280)
    at = scene(('wall', ALL, WALL), ('B_head', back, HAIR), ('coat', trunk, CLOTH), ('face', box(150, 40, 250, 130), SKIN))
    her = _undressed(monkeypatch, at, trunk, ['B_head', 'coat', 'face'], head_slots=['B_head', 'face'], level=2)
    assert not her.ahead[200, 200] and np.abs(her.picture[200, 200] - whole.form.GREYS['trunk']).max() < 1
    assert her.ahead[80, 130], 'what was in sight stays before her'


def test_new_legs_that_step_go_each_with_its_old_one_and_the_hem_between_them_with_the_one_in_front(monkeypatch):
    shorts, behind, before = box(100, 40, 300, 100), box(120, 100, 180, 280), box(200, 100, 260, 280)
    walk = [(np.array([(x, 100.), (x, 190), (x, 280)]), {slot}) for x, slot in ((150, 'L_Leg'), (230, 'R_Leg'))]
    weighed = []
    monkeypatch.setattr(whole.outfit, 'bodily', lambda *a: set())
    monkeypatch.setattr(whole.outfit, '_hangs_on', lambda *a: 0)
    monkeypatch.setattr(whole.outfit, 'Cloth', lambda scene_, moments, slots, body: lambda spot: min(slots))
    monkeypatch.setattr(whole.limbs, 'resting', lambda *a: whole.limbs.Resting([], [], []))
    monkeypatch.setattr(whole.limbs, 'steps', lambda *a: walk)
    monkeypatch.setattr(whole.limbs, 'legs_apart', lambda *a: [behind, before])
    monkeypatch.setattr(whole.limbs, 'Carried', lambda *a: weighed.append(a) or (lambda spot: None))
    her = SimpleNamespace(clothes=SimpleNamespace(old={'coat'}, groups={'trunk': ['coat']}, hands=set()), thick=40., trunk=shorts,
                          level=3., over=[])
    read = SimpleNamespace(holds=ALL & False, limb=behind | before)
    at = SimpleNamespace(size=SIZE)
    layers = whole._hung(at, SimpleNamespace(names=[]), {}, {}, her, shorts | behind | before, read, None, {}, np.zeros((17, 3)),
                         False, lambda *a: None)[0]
    *legs, trunk = layers
    assert [(leg.cloth(leg.mask), leg.level < trunk.level) for leg in legs] == [('L_Leg', True), ('R_Leg', True)]
    assert np.array_equal(legs[0].mask, behind) and np.array_equal(legs[1].mask, before)
    assert not (trunk.mask & (behind | before)).any()
    # (her trunk's sheet is held by the hem as the leg that comes out of it goes)
    (first, goes), (second, other) = weighed[0][5][-2:]
    assert (goes, other) == ('L_Leg', 'R_Leg') and first[90, 120] and second[90, 250]
    assert second[90, 190] and not first[90, 190]


@pytest.mark.parametrize('longer', (False, True), ids=['ends there', 'goes on'])
def test_the_rigs_hair_keeps_its_line_and_its_edge_where_the_drawing_has_no_hair_past_it(longer):
    back, line = box(40, 40, 200, 280), box(40, 40, 43, 280)
    at = scene(('wall', ALL, WALL), ('Hair_back', back, HAIR), ('Hair_edge', line, (90, 60, 50)))
    drawn, neck = at.picture(), box(200, 40, 240, 280)
    drawn[back] = np.array(HAIR) * .95      # (drawn anew, without the line along it)
    drawn[neck] = SKIN
    past, shade = box(10 if longer else 36, 40, 40, 280), box(32, 40, 40, 280)
    drawn[past] = np.array(HAIR) * .95
    if not longer:
        drawn[shade & ~past] = np.array(HAIR) * .8     # (a shade in the gap beside it, which is none of her hair)
    clothes = SimpleNamespace(old=set(), bare=at.picture(), worn=ALL)
    her = SimpleNamespace(clothes=clothes, scene=at, ahead=ALL & False, mends=(), thick=40.)
    found = {'hair': (back | (past if longer else ALL & False))}
    out = whole._in_her_hair(her, {'slots': ['Hair_back', 'Hair_edge']}, neck, found, drawn)[0]
    at_line = box(41, 100, 42, 200)
    if longer:
        assert np.abs(out[at_line] - np.array(HAIR)).max() < 20, 'the hair goes on over the edge it had'
    else:
        assert np.abs(out[at_line] - np.array((90, 60, 50))).max() < 1, 'its own line stays'
        assert np.abs(out[box(33, 100, 35, 200)] - drawn[box(33, 100, 35, 200)]).max() < 1, 'no paint of hair round it in the gap'
