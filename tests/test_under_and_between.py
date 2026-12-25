"""What goes on under new clothes, what shows between them, and what goes along with the old ones, each on a picture made for it."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('cv2')
from spine_artist.repose import outfit, paint  # noqa: E402
from spine_artist.repose.masks import grow  # noqa: E402
from test_outfit_rules import NONE, Shown, level  # noqa: E402
from test_repose_rules import HAIR, INK, SIZE, SKIN, SLEEVE, WALL, box, painted, stacked  # noqa: E402

DESK = (170, 130, 100)
MOMENTS = SimpleNamespace(as_on=lambda slot, points: [[0, 1.]] * len(points))


def _named(*rows, made=()):
    """A scene of (draw index, slot, mask) each."""
    pieces = stacked(*((index, mask, SKIN, 0) for index, _, mask in rows))
    for piece, (_, slot, _) in zip(pieces, rows):
        piece.slot = slot
    return SimpleNamespace(size=SIZE, official=None, everything=(0, 0, SIZE[1], SIZE[0]), made=set(made), pieces=lambda away, place: pieces)


# --- what of the room goes on behind her


def _behind_her(scene, drawn, worn, figure=()):
    parts = outfit.behind_her(scene, MOMENTS, set(figure), drawn, worn)
    return parts, [outfit._laid(part, SIZE) for part in parts]


def test_a_seat_of_which_only_the_ends_are_painted_goes_on_behind_her_on_its_own_slot():
    seat, new, worn = box(0, 80, 200, 120) & ~box(60, 0, 140, 160), box(60, 30, 140, 150), box(40, 0, 160, 160)
    scene = _named((0, 'Wall', box(0, 0, 200, 160)), (1, 'Seat', seat), (3, 'trunk_new_0', new), made=['trunk_new_0'])
    drawn = painted(painted(level(WALL), seat, DESK, 0), new, SLEEVE, 0)
    (part,), (laid,) = _behind_her(scene, drawn, worn)
    assert part.stands == ('finishes', 'Seat') and 1 < part.level < 3
    there = box(62, 86, 70, 114)
    assert laid.body()[there].all() and np.abs(laid.whole(laid.sample)[there, :3] * 255 - DESK).max() < 2
    assert not laid.body()[:, 95:105].any(), 'only just behind her outline'


def _chip(*front):
    """Sky, blossoms before it with a chip of sky left beside her new outline, and her."""
    new, chip = box(100, 30, 160, 140), box(90, 70, 100, 90)
    blossoms = box(40, 50, 140, 120) & ~chip
    scene = _named((0, 'Sky', box(0, 0, 200, 160)), (1, 'Blossom', blossoms), (3, 'trunk_new_0', new), *front, made=['trunk_new_0'])
    drawn = painted(painted(painted(level(WALL), blossoms, DESK, 0), new, SLEEVE, 0), chip, WALL, 0)
    return scene, drawn, box(70, 40, 150, 130), chip, new


def test_a_chip_of_the_sky_between_her_new_outline_and_the_blossoms_is_covered_by_them():
    scene, drawn, worn, chip, _ = _chip()
    (part,), (laid,) = _behind_her(scene, drawn, worn)
    assert part.stands == ('finishes', 'Blossom') and laid.body()[chip].all()
    assert np.abs(laid.whole(laid.sample)[chip, :3] * 255 - DESK).max() < 2


def test_what_lies_in_front_of_her_covers_a_chip_up_to_her_outline_and_is_not_painted_over_her():
    table = box(40, 50, 180, 120) & ~box(90, 70, 160, 90)
    new, chip = box(100, 30, 160, 140), box(90, 70, 100, 90)
    scene = _named((0, 'Sky', box(0, 0, 200, 160)), (3, 'trunk_new_0', new), (5, 'Table', table), made=['trunk_new_0'])
    drawn = painted(painted(painted(level(WALL), new, SLEEVE, 0), table, DESK, 0), chip, WALL, 0)
    (part,), (laid,) = _behind_her(scene, drawn, box(70, 40, 170, 130))
    assert part.stands == ('finishes', 'Table') and laid.body()[chip].all()
    assert not laid.whole(laid.alpha)[new & ~table].any()


# --- what goes with the old clothes


def test_a_shadow_that_falls_on_the_old_clothes_goes_with_them_and_one_on_her_or_the_room_stays():
    coat, face = box(20, 60, 120, 140), box(60, 20, 120, 80)
    named = Shown(Wall=box(0, 0, 200, 160), Coat=coat, Face=face, Coat_shadow=box(30, 100, 80, 120),
                  Neck_shadow=box(70, 62, 110, 78), Floor_shadow=box(140, 130, 190, 150))
    slots = {'Face', 'Coat_shadow', 'Neck_shadow', 'Floor_shadow'}
    assert outfit._cast_on(named, slots, {'Coat'}) == {'Coat_shadow'}


def test_the_tip_of_a_strand_goes_along_with_it_and_hair_of_her_head_with_its_name_does_not():
    coat, strand, head = box(20, 80, 180, 150), box(60, 40, 75, 100), box(75, 0, 160, 50)
    named = Shown(Coat=coat, Head=head, Strand_03=box(75, 30, 90, 46), Strand_02=box(60, 100, 75, 125), Strand_01=strand,
                  Strand_04=box(62, 60, 74, 110))
    got = outfit.hanging_with(named, {'Strand_02', 'Strand_03', 'Strand_04'}, {'Strand_01'}, {'Coat'})
    assert got == {'Strand_02', 'Strand_04'}


# --- her hair in a gap


def _gap(hair=HAIR):
    """A narrow gap between an arm and her dress, painted this colour, and her hair further out."""
    gap, arm, dress = box(98, 0, 101, 160), box(70, 0, 98, 160), box(101, 0, 140, 160)
    locks = box(140, 40, 170, 90)
    drawn = painted(painted(painted(painted(level(WALL), arm, SKIN, 0), dress, SLEEVE, 0), locks, HAIR, 0), gap, hair, 0)
    return drawn, gap, arm, dress, locks


def test_a_spot_between_two_layers_is_her_hair_when_it_has_that_paint_and_not_the_layers():
    drawn, gap, _, dress, hair = _gap()
    assert outfit._is_hair(drawn, {'hair': hair}, gap, dress)
    assert not outfit._is_hair(drawn, {}, gap, dress), 'she has none'
    drawn, gap, _, dress, hair = _gap(SLEEVE)
    assert not outfit._is_hair(drawn, {'hair': hair}, gap, dress), 'it is the cloth beside it'


@pytest.mark.parametrize('said', [True, False], ids=['hair', 'none'])
def test_her_hair_between_an_arm_and_her_side_is_given_neither_to_the_arm_nor_to_the_dress(monkeypatch, said):
    drawn, gap, arm, dress, hair = _gap()
    monkeypatch.setattr(outfit, 'told_apart', lambda *a: {'arm_L': arm})
    monkeypatch.setattr(outfit, 'to_the_lines', lambda mask, *a: mask)      # (each mask is its layer as it stands)
    scene = _named((0, 'Wall', box(0, 0, 200, 160)))
    scene.attachments = [{'slot': 'Sleeve'}, {'slot': 'Dress'}]
    clothes = outfit.Wardrobe({'arm_L': ['Sleeve'], 'trunk': ['Dress']}, set(), NONE, NONE, NONE, level(WALL), NONE, NONE, {},
                              outfit.Hidden(set(), NONE, NONE, level(WALL)))
    masks = {'girl': arm | dress, 'arm': arm} | ({'hair': hair} if said else {})
    layers = outfit.taken_apart(scene, None, clothes, {}, drawn, masks)
    given = np.any([layer.mask for layer in layers], axis=0)
    assert {layer.name for layer in layers} == {'arm_L', 'trunk'}
    middle = box(99, 70, 100, 140)
    assert not given[middle].any() if said else given[middle].all()


# --- what shows through glass she holds


@pytest.mark.parametrize('glass', [True, False], ids=['glass', 'nothing'])
def test_what_shows_through_glass_she_holds_is_not_cut_out_of_her_clothes(glass):
    dress, spot = box(40, 40, 100, 140), box(100, 70, 116, 86)
    drawn = painted(painted(level(WALL), dress, SLEEVE, 0), spot, (60, 200, 90), 0)
    drawn[40:140, 99:101] = INK
    scene = _named((0, 'Bottle', spot if glass else box(180, 0, 190, 10)))
    scene.attachments = [{'slot': 'Dress'}]
    clothes = outfit.Wardrobe({'trunk': ['Dress']}, {'Bottle'}, NONE, NONE, NONE, level(WALL), NONE, spot, {},
                              outfit.Hidden(set(), NONE, NONE, level(WALL)))
    layer, = outfit.taken_apart(scene, None, clothes, {}, drawn, {'girl': dress | spot})
    inner = box(104, 73, 113, 83)
    assert layer.mask[inner].all() if glass else not layer.mask[inner].any()


# --- a sheet beside what lies over it


def _put_on(notch, fill, hole=None, lines=False):
    """A layer beside a lock over it, with a slit from `notch` to the lock painted `fill` (`hole`: a gap in the lock). Its sheet."""
    lock, mask = box(100, 20, 116, 140), box(40, 40, 100, 120) & ~box(notch, 77, 100, 83)
    if hole is not None:
        lock &= ~hole
    drawn = painted(painted(level(WALL), mask, SLEEVE, 0), lock, SKIN, 0)
    drawn[box(notch, 77, 100, 83)] = fill
    if lines:
        drawn[77:83, [notch - 1, 100]] = INK
    pieces = stacked((0, box(0, 0, 200, 160), WALL, 0), (10, lock, SKIN, 0))
    old = stacked((2, box(40, 40, 130, 120), SLEEVE, 0))
    old[0].slot = 'Old'
    everything = (0, 0, SIZE[1], SIZE[0])
    scene = SimpleNamespace(size=SIZE, official=None, everything=everything, made=set(), gave_up=None, lost={}, pieces=lambda away, place: pieces)
    scene.official = SimpleNamespace(size=SIZE, official=None, everything=everything, lifted=set(), pieces=lambda away, place: old)

    class Cloth:
        comes_out = staticmethod(lambda *a: NONE.copy())

        def __call__(self, whole):
            return lambda points: np.ones((len(points), 1))

    (part,), _ = outfit.put_on(scene, None, {'slot_10'}, outfit.Layer('headwear', ['Old'], 5, mask), drawn, Cloth())
    laid = outfit._laid(part, SIZE)
    return laid.body(), laid.whole(laid.sample) * 255


def test_no_slit_stays_open_in_a_sheet_along_the_edge_of_what_lies_over_it():
    body, _ = _put_on(98, (110, 130, 215))      # (the drawing has that thing's outline a little aside)
    assert body[77:83, 98:100].all()


def test_no_slit_of_three_pixels_stays_open_beside_what_lies_over_a_sheet():
    body, _ = _put_on(97, (110, 130, 215))
    assert body[77:83, 97:100].all()


def test_a_slit_that_nothing_covers_has_the_paint_that_is_drawn_there():
    shade = np.array(WALL) - 18
    body, sheet = _put_on(97, shade)
    assert body[77:83, 97:100].all() and np.abs(sheet[78:82, 97:100, :3] - shade).max() < 1


def test_a_slit_stays_open_where_the_drawing_shows_what_lies_behind_there():
    body, _ = _put_on(97, WALL, lines=True)
    assert not body[77:83, 98:100].any() and body[60:70, 98:100].all()


def test_what_goes_on_unseen_ends_a_little_inside_what_hides_it():
    body, _ = _put_on(100, WALL, hole=box(106, 70, 110, 90))
    reach = lambda row: np.nonzero(body[row])[0].max()
    assert 100 <= reach(80) <= 106 - outfit.UNDER, 'short of the gap in the lock'
    assert reach(50) > 106, 'where there is none it goes on further'


# --- what a patch covers


def test_a_patch_also_covers_the_paint_of_its_own_piece_beside_it_that_the_old_clothes_hid():
    hole, sheet, hair = box(80, 60, 100, 100), box(100, 30, 170, 130), box(20, 20, 140, 140)
    scene = _named((3, 'Hair_back', hair & ~hole), (10, 'trunk_new_0', sheet), made=['trunk_new_0'])
    drawn = painted(painted(level(WALL), hair, HAIR, 0), sheet, SLEEVE, 0)

    def patched(hid):
        patch, = outfit.finished(scene, MOMENTS, {'Hair_back'}, drawn, sheet, hid, NONE, hid)
        return outfit._laid(patch, SIZE).body()

    far_under = box(108, 70, 110, 90)
    assert patched(box(80, 50, 140, 110))[far_under].all()
    assert not patched(hole)[far_under].any(), 'what was in sight all along stays unseen'


def test_the_paint_of_a_patch_goes_on_from_inside_it_and_not_from_its_soft_edge():
    inner, edge_, patch, above = (200, 120, 60), (90, 160, 220), box(40, 40, 100, 100), box(100, 30, 160, 110)
    drawn = painted(level(WALL), patch, edge_, 0)
    drawn[box(42, 42, 98, 98)] = inner
    sheet, full = paint.patch_sheet(drawn, patch, NONE, above, NONE, NONE, np.ones(SIZE, bool))
    there = grow(patch, 5) & above & box(100, 50, 160, 90)
    assert full[there].all() and np.abs(sheet[there, :3].astype(float) - inner).max() < 8
