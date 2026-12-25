"""Locks before her new body, as `put` takes them: which of them are lifted off, and how she goes on under them and beside them."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('cv2')
from spine_artist.repose import roots, seams, under, whole  # noqa: E402
from spine_artist.repose.masks import grow, wear  # noqa: E402
from test_ground import SIZE, box, scene  # noqa: E402
from test_whole import ALL, CLOTH, HAIR, HEAD, SKIN, WALL, _beside_her_neck, _undressed, given  # noqa: E402

SHIRT, INK = (235, 235, 230), (60, 40, 50)


def test_a_lock_that_hangs_before_her_new_body_is_lifted_off_for_the_put_and_a_touch_or_a_shadow_is_not(monkeypatch):
    coat, face = box(100, 100, 300, 280), box(150, 40, 250, 110)
    lock, tip, shade, back = box(252, 60, 264, 200), box(120, 30, 124, 99), box(280, 60, 294, 200), box(100, 120, 110, 260)
    at = scene(('wall', ALL, WALL), ('Hair_back', back, HAIR), ('coat', coat, CLOTH), ('face', face, SKIN), ('Hair_01', lock, HAIR),
               ('Hair_02', tip, HAIR), ('Hair_Shadow', shade, (0, 0, 0)))
    slots = ['Hair_back', 'coat', 'face', 'Hair_01', 'Hair_02', 'Hair_Shadow']
    her = _undressed(monkeypatch, at, coat, slots, head=HEAD)
    assert whole._over_her(her, {'slots': slots}, coat & ~lock) == {'Hair_01'}
    out = whole._lifted_too(at, None, {'slots': slots, 'head': 0}, {}, her, given(front=[], wrist=20., head=HEAD), {'Hair_01'})
    # (the model had it on her head, so what is put in is told where it was)
    assert her.ahead[lock].all() and not out.ahead[lock].any() and out.hung[lock].all() and not out.hung[tip].any()
    assert np.abs(out.picture[180, 258] - CLOTH).max() > 1 and 'Hair_01' in out.scene.lifted


def test_a_lock_that_only_the_drawing_has_before_her_new_body_leaves_no_hole_and_her_neck_goes_on_up_to_the_collar():
    neck, shirt, lock = box(150, 60, 250, 137), box(100, 137, 300, 280), box(190, 90, 204, 136)
    drawn = np.full(SIZE + (3,), WALL, np.float32)
    drawn[neck], drawn[shirt], drawn[box(100, 137, 300, 141)], drawn[lock] = SKIN, SHIRT, INK, HAIR
    hers, none = (neck | shirt) & ~lock, ALL & False
    holes = whole._hair_in_her(hers, none, lock, none)
    out = whole._whole_there(drawn, hers, holes, none, shirt)
    assert holes[lock].all() and np.abs(out[lock] - SKIN).max() < 3 and np.abs(out[139, 197] - INK).max() < 1
    # the hair down her back stays a hole, and so does a slot that runs out of the picture: she is not on all sides of that
    assert not whole._hair_in_her(hers, none, lock, lock).any()
    slot = box(190, 150, 210, 300)
    assert not whole._hair_in_her(ALL & ~slot, none, slot, none).any()


def test_a_strand_goes_with_its_tip_and_its_lines_and_no_line_of_hers_that_goes_further():
    hers, strand = box(100, 60, 300, 280), box(190, 80, 206, 180)
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    point = (rows >= 180) & (rows < 204) & (np.abs(cols - 197.5) < (204 - rows) / 6)
    drawn = np.full(SIZE + (3,), SHIRT, np.float32)
    fold = box(206, 120, 290, 122)
    drawn[grow(strand | point, 1)], drawn[strand | point], drawn[fold & ~strand] = INK, HAIR, INK     # (a line round it)
    out = whole._to_its_tip(drawn, strand, hers)
    assert out[strand].all() and out[point].all()
    assert not out[fold & box(216, 0, 400, 300)].any() and not (out & ~(hers | strand)).any()


def test_where_her_hair_is_mended_nothing_counts_as_taken_off():
    worn = box(100, 40, 300, 200)
    picture = np.zeros((40, 60, 4), np.uint8)
    picture[:20, :, 3], picture[20:, :, 3] = 255, 60        # (the soft rim of a sheet mends nothing)
    mend = roots.Mend('Hair_01', 3, (120, 60), picture)
    bare = SimpleNamespace(mends=(mend,), clothes=SimpleNamespace(worn=worn))
    out = whole._but_for_mends(bare, SIZE)
    assert np.array_equal(out.worn, worn & ~box(120, 60, 180, 80)) and np.array_equal(bare.clothes.worn, worn)
    assert whole._but_for_mends(SimpleNamespace(mends=(), clothes=bare.clothes), SIZE) is bare.clothes


def test_what_shows_in_a_slit_of_a_lock_is_told_with_the_lock():
    chest, face, lock, slit = box(60, 100, 300, 280), box(140, 20, 220, 90), box(180, 60, 204, 200), box(190, 130, 194, 170)
    drawn, room = np.full(SIZE + (3,), WALL, np.float32), np.full(SIZE + (3,), WALL, np.float32)
    drawn[chest], drawn[face], drawn[lock] = SHIRT, SKIN, HAIR
    drawn[slit] = CLOTH             # (the model has her old clothes there)
    shown = SimpleNamespace(thick=40., hung=lock & ~face & ~slit, clothes=SimpleNamespace(bare=room))
    out, body, head = whole._under_her_locks(shown, drawn, chest & ~lock, (face | lock) & ~slit)
    assert body[slit].all() and np.abs(out[slit] - SHIRT).max() < 3 and not head[slit & chest].any()


def test_the_end_of_the_picture_is_no_outline_of_hers():
    hers, lock = box(0, 60, 400, 260), box(170, 200, 230, 260)
    drawn, room = np.full(SIZE + (3,), WALL, np.float32), np.full(SIZE + (3,), WALL, np.float32)
    drawn[hers], drawn[box(0, 257, 400, 260)], drawn[lock], drawn[260:] = SHIRT, INK, HAIR, whole.GREY
    shown = SimpleNamespace(thick=40., hung=lock, clothes=SimpleNamespace(bare=room))
    out, body, _ = whole._under_her_locks(shown, drawn, hers & ~lock, lock, painted=(0, 0, 400, 260))
    # (taken for her outline, the dark last rows would be led on under the lock as that: a band across her shirt)
    under_it = box(180, 210, 220, 250)
    assert body[under_it].all() and np.abs(out[under_it] - SHIRT).max() < 5


def test_her_outline_that_runs_on_along_a_lock_is_hers_still_and_nothing_of_her_lies_beyond_it():
    girl, lock = box(0, 0, 90, 300), box(90, 100, 110, 200)
    drawn, room = np.full(SIZE + (3,), WALL, np.float32), ~girl
    drawn[girl], drawn[box(87, 0, 90, 300)], drawn[lock] = SKIN, INK, HAIR
    ended = under.ended(drawn, girl, room, lock)
    assert ended[105:195, 89].all() and not ended[:, :80].any()
    assert not whole._under_strands(girl, lock, lock & False, ended)[lock].any()


@pytest.mark.parametrize('slope', [0, .5], ids=['square across it, with a line of its own', 'aslant, with no line'])
def test_her_outline_that_goes_in_beneath_a_lock_does_not_count_as_ended(slope):
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    girl = box(0, 0, 90, 300)
    lock = box(0, 100, 110, 220) & (cols >= (90 - slope * (rows - 100) if slope else 70))
    drawn = np.full(SIZE + (3,), WALL, np.float32)
    drawn[girl], drawn[box(87, 0, 90, 300)], drawn[lock] = SKIN, INK, HAIR
    if not slope:       # (the drawing has the lock's line there, on her: her edge turns all the same)
        drawn[girl & grow(lock, 3) & ~lock] = INK
    assert not under.ended(drawn, girl & ~lock, ~girl, lock).any()


@pytest.mark.parametrize('pointed', [True, False], ids=['past the tip of a lock', 'along the end of one'])
def test_a_line_that_only_passes_the_tip_of_what_lies_over_it_is_no_second_outline_of_that(pointed):
    rows, cols = np.mgrid[:200, :300]
    lock = (rows < 100) & (np.abs(cols - 150) <= ((100 - rows) * .5 if pointed else 30))
    rig = np.full((200, 300, 3), SKIN, np.float32)      # (one paint: what lies between tells nothing here)
    drawn = rig.copy()
    drawn[(rows >= 104) & (rows < 107) & (cols > 90) & (cols < 210)] = INK     # (the outline of her finger, a little below)
    out = seams.doubled(drawn, lock, rig)
    assert out[104:107, 130:170].all() if not pointed else not out.any()


class _Sheets(Exception):
    pass


def _put(monkeypatch, drawn, hers, found=None, **told):
    """What `planned` has of a drawing when it comes to the sheets: the drawing, where it has her, her head and the limbs before her
    hair. The room is bare wall. `told` is what the scene has besides; the steps that read the drawing are left out."""
    none, seen = ALL & False, {}
    at = scene(('wall', ALL, WALL))
    clothes = SimpleNamespace(old=set(), worn=none, bare=told.pop('room', at.picture()), stays=none, groups={'trunk': []})
    bare = SimpleNamespace(clothes=clothes, scene=at, room=at.picture(), ahead=none, trunk=none, ends=None, mends=(), unmended=None,
                           below=[], over=[], left=none, level=1, thick=40., hung=None)
    vars(bare).update({name: told[name] for name in told if name != 'before'})
    her = SimpleNamespace(hers=hers, before=told.get('before', none), not_hers=none, limb=none)
    stubs = {'_read': lambda *a: (her, none), '_as_in_the_rig': lambda *a: none, '_afloat': lambda *a: set(),
             '_over_her': lambda *a: set(), '_finished_hair': lambda *a: (none, none), '_before_her_hair': lambda bare, her, *a: her.before,
             '_without_strands': lambda drawn, hers, *a: (drawn, hers)}
    for name, stub in stubs.items():
        monkeypatch.setattr(whole, name, stub)
    monkeypatch.setattr(whole.placing, 'over', lambda drawing, *a: drawing)
    monkeypatch.setattr(whole.dressing, 'in_her_tone', lambda drawn, *a: drawn)
    monkeypatch.setattr(whole.shades, 'cast', lambda *a: (np.zeros(SIZE, np.float32), np.zeros(3, np.float32)))
    monkeypatch.setattr(whole.outfit, 'Freer', lambda head, room, shades, front, *a, **k: seen.update(head=head, front=front))

    def sheets(*a):
        seen.update(hers=a[5], drawn=a[7], found=a[8])
        raise _Sheets
    monkeypatch.setattr(whole, '_hung', sheets)
    with pytest.raises(_Sheets):
        whole.planned(at, None, {'slots': []}, {}, bare, drawn, None, None, found or {}, {'posed': None, 'crossed': None})
    return seen


def _with(*spots):
    """The wall with paint on it: (where, colour) each."""
    out = np.full(SIZE + (3,), WALL, np.float32)
    for where, colour in spots:
        out[where] = colour
    return out


def test_the_room_that_a_drawing_has_behind_her_neck_where_her_hair_was_mended_does_not_become_her(monkeypatch):
    body, mended = box(100, 100, 300, 280), box(200, 60, 240, 100)
    mend = SimpleNamespace(slot='Hair_back', index=1, over=False, behind=True, mask=lambda size: mended)
    # (the model has its own tint of the room there, further off than the bare room is)
    tinted = tuple(v + 2 * whole.reading.ROOM for v in WALL)
    out = _put(monkeypatch, _with((body, SHIRT), (mended, tinted)), body | mended, mends=(mend,), unmended=_with(),
               room=_with((mended, HAIR)))
    assert not out['hers'][box(205, 65, 235, 95)].any() and np.abs(out['drawn'][80, 220] - HAIR).max() < 1


def test_a_lock_that_only_the_drawing_has_out_in_the_room_does_not_stay_in_the_air(monkeypatch):
    body, lock = box(100, 100, 250, 280), box(320, 60, 334, 200)
    out = _put(monkeypatch, _with((body, SHIRT), (lock, HAIR)), body, {'hair': lock}, thick=10.)
    assert np.abs(out['drawn'][lock] - WALL).max() < 1 and not out['hers'][lock].any()


def test_hair_that_a_mend_goes_on_with_is_not_taken_for_a_lock_before_her(monkeypatch):
    body, spot = box(100, 60, 300, 280), box(190, 100, 204, 200)
    mend = SimpleNamespace(slot='Hair_back', index=1, over=False, behind=False, mask=lambda size: spot)
    out = _put(monkeypatch, _with((body, SHIRT), (spot, HAIR)), body & ~spot, {'hair': spot}, mends=(mend,))
    assert not out['hers'][spot].any()


def test_what_shows_of_her_between_two_lifted_locks_is_hers(monkeypatch):
    body, gap, locks = box(100, 60, 300, 280), box(190, 100, 204, 180), box(180, 100, 190, 180) | box(204, 100, 214, 180)
    out = _put(monkeypatch, _with((body, SKIN), (locks, HAIR), (gap, SKIN)), body & ~gap, hung=locks)
    assert out['hers'][gap].all()


@pytest.mark.parametrize('raised', [True, False], ids=['her hand', 'her body'])
def test_between_her_body_and_a_hand_she_raises_no_lock_of_the_drawings_own_is_filled_in(monkeypatch, raised):
    body, lock, hand = box(100, 60, 190, 280), box(190, 100, 204, 200), box(204, 60, 260, 280)
    ends = box(190, 60, 204, 100) | box(190, 200, 204, 280)
    hers = body | hand | ends
    found = {'hair': lock} | ({'hand': hand} if raised else {})
    out = _put(monkeypatch, _with((hers, SHIRT), (lock, HAIR)), hers, found, thick=10.)
    assert out['hers'][lock].all() != raised


def test_the_rim_that_the_mask_of_a_raised_hand_leaves_is_no_side_of_her():
    body, lock, hand = box(100, 60, 190, 280), box(190, 100, 204, 200), box(204, 60, 260, 280)
    hers = body | hand | box(190, 60, 204, 100) | box(190, 200, 204, 280)
    none = ALL & False
    assert not whole._hair_in_her(hers, none, lock, none, 10., wear(hand, 1)).any()


def test_a_place_that_runs_out_of_the_picture_is_hers_only_with_her_on_both_sides_of_it():
    slot, none = box(190, 150, 204, 300), ALL & False
    assert whole._hair_in_her(ALL & ~slot, none, slot, none, 20.)[slot & ~box(0, 0, 400, 160)].all()
    assert not whole._hair_in_her(box(0, 0, 190, 300), none, slot, none, 20.).any()


def test_hair_that_goes_on_from_a_mend_is_not_the_drawings_own():
    spot, on = box(200, 100, 214, 150), box(200, 150, 214, 200)
    mend = SimpleNamespace(mask=lambda size: spot)
    her = SimpleNamespace(scene=scene(('wall', ALL, WALL)), clothes=SimpleNamespace(old=set(), bare=_with()), mends=(mend,))
    assert not whole._of_its_own(her, {'slots': []}, ALL & False, ALL & False, spot | on).any()


def test_round_a_finger_on_her_cheek_her_cheek_is_the_rigs_own(monkeypatch):
    cheek, finger = box(150, 40, 250, 130), box(190, 90, 210, 180)
    ring = grow(finger, 2) & ~finger & cheek
    drawn = _with((cheek, SKIN), (ring, SHIRT), (finger, SKIN))
    out = _put(monkeypatch, drawn, finger, room=_with((cheek, SKIN)), ahead=cheek, before=finger)
    assert np.abs(out['drawn'][ring] - SKIN).max() < 1 and out['head'][ring].all() and not out['head'][finger].any()


def test_the_outline_of_a_finger_over_her_head_goes_before_her_hair_with_it(monkeypatch):
    cheek, finger = box(150, 40, 250, 130), box(190, 90, 210, 180)
    lined = grow(finger, 2)
    out = _put(monkeypatch, _with((cheek, SKIN), (lined, INK), (finger, SKIN)), lined, ahead=cheek, before=finger)
    assert out['front'][lined & cheek].all()


@pytest.mark.parametrize('across', [False, True], ids=['a lock that ends at her leg', 'a lock across her leg'])
def test_a_lock_that_ends_at_her_leg_leaves_her_clothes_there_and_not_her_skin(monkeypatch, across):
    shirt, leg = box(150, 60, 204, 180), box(204, 60, 260, 200) | box(170, 180, 260, 200)
    lock = box(190, 100, 204, 180)
    if across:
        shirt, leg, lock = box(150, 60, 260, 80), box(150, 80, 260, 200), box(190, 100, 204, 180)
    hers = (shirt | leg) & ~lock
    drawn = _with((shirt, CLOTH), (leg, SKIN), (lock, HAIR), (grow(lock, 1) & ~lock & shirt, INK))
    out = _put(monkeypatch, drawn, hers, {'hair': lock, 'shirt': shirt & ~lock, 'leg': leg & ~lock}, thick=10.)
    under_it = out['drawn'][box(193, 110, 201, 170)]
    assert np.abs(under_it - (SKIN if across else CLOTH)).max() < 3
    assert across or np.abs(out['drawn'][110:170, 189] - CLOTH).max() < 3       # (its outline goes too)


def _own_lock(lock, line=INK):
    """What comes of her and of the drawing where that has a lock of its own at her side, at column 200, which has its `line`."""
    girl, room = box(0, 0, 200, 300), np.full(SIZE + (3,), WALL, np.float32)
    drawn = room.copy()
    drawn[girl], drawn[box(197, 0, 200, 300)], drawn[lock] = SKIN, line, HAIR
    shown = SimpleNamespace(thick=40., hung=None, clothes=SimpleNamespace(bare=room))
    out, body, _ = whole._under_her_locks(shown, drawn, girl & ~lock, ALL & False, own=lock)
    return out, body


def test_her_outline_goes_on_beneath_a_lock_that_only_the_drawing_has_over_it():
    lock = box(185, 100, 215, 160)
    out, body = _own_lock(lock)
    assert body[box(186, 105, 196, 155)].all() and not body[box(202, 100, 215, 160)].any()
    assert np.abs(out[box(203, 105, 213, 155)] - WALL).max() < 1 and np.abs(out[130, 190] - SKIN).max() < 12


def test_she_does_not_widen_under_a_lock_of_the_drawings_own_that_lies_right_beside_her():
    lock = box(200, 100, 240, 200)
    out, body = _own_lock(lock, line=SKIN)      # (no line there to tell that she ends: her neck may go on into the hair)
    assert not body[box(204, 100, 240, 200)].any() and np.abs(out[box(204, 105, 236, 195)] - WALL).max() < 1


def test_a_finger_before_a_lock_is_all_there_is_of_it_and_none_of_her_goes_on_under_that_lock_from_it():
    finger, shirt, lock = box(150, 60, 180, 260), box(60, 220, 330, 300), box(90, 0, 162, 280)
    drawn, room = np.full(SIZE + (3,), WALL, np.float32), np.full(SIZE + (3,), WALL, np.float32)
    drawn[lock], drawn[shirt & ~lock], drawn[finger] = HAIR, SHIRT, SKIN
    shown = SimpleNamespace(thick=40., hung=lock, clothes=SimpleNamespace(bare=room))
    out, body, _ = whole._under_her_locks(shown, drawn, finger | shirt & ~lock, lock & ~finger, finger & lock, limb=wear(finger, 2))
    beside = box(95, 70, 148, 190)
    assert not body[beside].any() and np.abs(out[beside] - WALL).max() < 1
    # (her shirt does go on there, and with its own paint)
    below = box(92, 224, 148, 276)
    assert body[finger | below].all() and np.abs(out[below] - SHIRT).max() < 5 and np.abs(out[finger] - SKIN).max() < 1


@pytest.mark.parametrize('ear', [True, False], ids=['the tip of an ear over its edge', 'the gap to the next finger'])
def test_a_finger_goes_on_behind_what_takes_a_bite_out_of_its_edge(ear):
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    tips = [(cols - x) ** 2 + (rows - 80) ** 2 < 400 for x in (170, 230)]       # (a tip is round)
    finger, other = (box(x - 20, 80, x + 20, 220) | tip for x, tip in zip((170, 230), tips))
    palm = box(150, 200, 250, 280)
    lies = (np.abs(rows - 130) < (cols - 176) / 3) & (cols < 300) if ear else box(190, 60, 210, 200)
    drawn, room = np.full(SIZE + (3,), WALL, np.float32), np.full(SIZE + (3,), WALL, np.float32)
    her = finger | palm if ear else finger | palm | other
    drawn[her], drawn[her & ~wear(her, 3)] = SKIN, INK
    drawn[lies] = HAIR
    shown = SimpleNamespace(thick=40., hung=lies, clothes=SimpleNamespace(bare=room))
    out, body, _ = whole._under_her_locks(shown, drawn, her & ~lies, lies, her & ~lies, limb=her & ~lies)
    if ear:
        assert body[finger].all() and not body[lies & ~grow(finger, 1)].any()
        assert np.abs(out[box(156, 100, 184, 160)] - SKIN).max() < 3        # (and nothing of the ear's line is left in it)
        assert (np.abs(out[box(188, 112, 190, 148)] - INK).max(-1) < 40).all()
    else:
        assert not body[lies].any() and np.abs(out[lies] - WALL).max() < 1


@pytest.mark.parametrize('beyond', [True, False], ids=['with her on both sides', 'with the wall beyond it'])
def test_where_a_lock_before_her_is_drawn_a_little_aside_she_goes_on_up_to_it(monkeypatch, beyond):
    body, lock, theirs = box(100, 60, 300 if beyond else 206, 280), box(206, 40, 226, 220), box(198, 40, 218, 220)
    back = box(80, 0, 320, 180)     # (the hair down her back, which the rig has behind both)
    drawn = _with((back, SHIRT), (body, SKIN), (theirs, HAIR))
    if beyond:
        drawn[box(218, 60, 226, 220)] = SKIN
    hers = body & ~theirs & ~lock
    out = _put(monkeypatch, drawn, hers, {'hair': theirs | back & ~body}, room=_with((back, SHIRT)), hung=lock)
    strip = box(198, 70, 206, 170)
    assert out['hers'][strip].all() and np.abs(out['drawn'][strip] - SKIN).max() < 3 if beyond else not out['hers'][lock].any()


def test_the_room_stays_open_under_a_finger_that_lies_before_her_chin(monkeypatch):
    head, finger, body = box(100, 20, 300, 100), box(150, 60, 170, 200), box(150, 105, 280, 200)
    drawn = _with((head, SKIN), (box(100, 97, 300, 100), INK), (finger | body, SKIN), (box(170, 100, 280, 105), CLOTH))
    out = _put(monkeypatch, drawn, finger | body, room=_with((head, SKIN)), ahead=head, before=finger)
    assert not out['hers'][box(174, 101, 180, 104)].any() and out['hers'][box(200, 101, 260, 104)].all()


@pytest.mark.parametrize('line', [INK, SKIN], ids=['with its line', 'without one'])
def test_a_lock_that_the_model_drew_wider_and_longer_than_the_rigs_own_leaves_no_streak_on_her(monkeypatch, line):
    body, lock, theirs, fold = box(100, 60, 300, 280), box(192, 60, 206, 200), box(188, 60, 210, 208), box(100, 240, 300, 242)
    drawn = _with((body, SKIN), (grow(theirs, 2) & body, line), (theirs, HAIR), (fold, INK))
    out = _put(monkeypatch, drawn, body & ~lock, {'hair': theirs}, hung=lock, ahead=lock)
    assert out['hers'][lock].all() and np.abs(out['drawn'][grow(theirs, 4) & body] - SKIN).max() < 3
    assert np.abs(out['drawn'][fold] - INK).max() < 1       # (a line of hers that does not come from it stays)


def test_a_finger_beside_a_lock_keeps_its_line(monkeypatch):
    body, lock, finger = box(100, 60, 300, 280), box(192, 60, 206, 200), box(208, 120, 260, 134)
    drawn = _with((body, SHIRT), (lock, HAIR), (grow(finger, 2), INK), (finger, SKIN))
    out = _put(monkeypatch, drawn, body & ~lock, {'hair': lock, 'finger': finger}, hung=lock, ahead=lock)
    line = grow(finger, 2) & ~finger & box(212, 0, 400, 300)
    assert np.abs(out['drawn'][line] - INK).max() < 1 and np.abs(out['drawn'][finger & box(210, 0, 400, 300)] - SKIN).max() < 1


def test_a_lock_that_hangs_in_the_air_once_her_clothes_go_is_taken_for_adrift():
    face, coat, trunk = box(150, 40, 250, 110), box(100, 100, 300, 280), box(160, 110, 240, 270)
    # a lock whose top the coat hid, one that goes down from her head, one that ends under her trunk, one that was in the air before
    cut, hung, under_, apart = box(320, 200, 330, 290), box(250, 60, 262, 200), box(120, 150, 170, 170), box(350, 20, 360, 60)
    at = scene(('wall', ALL, WALL), ('Hair_cut', cut, HAIR), ('Hair_down', hung, HAIR), ('Hair_under', under_, HAIR),
               ('Hair_apart', apart, HAIR), ('coat', coat, CLOTH), ('face', face, SKIN))
    slots = {'Hair_cut', 'Hair_down', 'Hair_under', 'Hair_apart', 'face'}
    bare = SimpleNamespace(scene=at, clothes=SimpleNamespace(old={'coat'}, worn=box(100, 100, 130, 150)), trunk=trunk, ahead=face, below=[])
    assert whole._adrift(bare, {'slots': slots}, HEAD) == set()     # (nothing of what she takes off reaches it)
    bare.clothes.worn = box(100, 190, 320, 280)
    assert whole._adrift(bare, {'slots': slots}, HEAD) == {'Hair_cut'}


def test_a_mend_that_lies_by_itself_does_not_come_before_her_trunk_and_one_that_goes_on_from_her_hair_does():
    hair, on, alone = box(100, 40, 200, 100), box(195, 60, 240, 80), box(200, 200, 260, 220)
    out = whole._joined(on | alone, hair)
    assert out[on].all() and not out[alone].any()


def test_a_back_of_her_head_that_her_old_clothes_hid_is_hidden_by_her_trunk_as_well():
    back, coat, face = box(120, 60, 280, 260), box(100, 100, 300, 280), box(150, 40, 250, 130)
    at = scene(('wall', ALL, WALL), ('B_head', back, HAIR), ('face', face, SKIN), ('coat', coat, CLOTH))
    figure = {'head_slots': {'B_head', 'face'}}
    out = whole._hid_behind(at, at, figure, {'coat'}, 3.)
    assert out[200, 200] and not out[80, 130] and not out[120, 200]      # (what was in sight stays, and so does her face)
    assert not whole._hid_behind(at, at, figure, {'coat'}, 1.).any()    # before her trunk in the draw order
    lock = box(200, 180, 230, 240)
    before = scene(('wall', ALL, WALL), ('B_head', back, HAIR), ('face', face, SKIN), ('coat', coat, CLOTH), ('Hair_front', lock, HAIR))
    out = whole._hid_behind(before, before, figure, {'coat'}, 3.)
    assert not out[lock].any() and out[200, 180], 'what a lock before her had hidden there is none of what her clothes did'
    at = scene(('wall', ALL, WALL), ('Hair_back', back, HAIR), ('face', face, SKIN), ('coat', coat, CLOTH))
    assert not whole._hid_behind(at, at, {'head_slots': {'Hair_back'}}, {'coat'}, 3.).any()   # (a lock of her hair is left as it was)


@pytest.mark.parametrize('lock', [box(60, 100, 80, 180), None], ids=['beside other hair', 'with no other hair'])
def test_a_gap_that_became_hair_the_rig_has_not_is_hair_for_all_that_follows(monkeypatch, lock):
    body, gap = box(100, 60, 300, 280), box(88, 100, 98, 180)
    monkeypatch.setattr(whole, '_in_her_hair', lambda bare, figure, hers, found, drawn: (drawn, ALL & False, hers, gap))
    out = _put(monkeypatch, _with((body, SHIRT)), body, {} if lock is None else {'hair': lock}, thick=10.)
    assert np.array_equal(out['found']['hair'], gap if lock is None else gap | lock)


def test_the_rim_of_her_hair_beside_a_filled_gap_is_painted_anew():
    gap, rim = box(172, 100, 178, 140), box(169, 106, 172, 134)
    out, *_ = _beside_her_neck(gap, mixed=rim)
    assert np.abs(out[rim] - HAIR).max() < 5
