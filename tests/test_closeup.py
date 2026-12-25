"""Her hands in close-ups: what of a drawing is drawn once more, and what of that is laid back."""
import json

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')
from PIL import Image  # noqa: E402

from spine_artist.repose import closeup, whole  # noqa: E402

SIZE, THICK = (900, 1200), 30
SKIN, WALL, SHIRT, INK = (246, 222, 212), (120, 140, 160), (60, 70, 120), (40, 30, 30)
PINKER, DARKER = (255, 218, 204), (236, 204, 190)       # skin as a model draws it: as light, and in more shade


def hand(x, y, fingers=4, size=1.):
    """A palm at a place with fingers that point up, of a drawing's shape."""
    mask, rows, cols = np.zeros(SIZE, bool), *np.mgrid[:SIZE[0], :SIZE[1]]
    mask |= np.hypot(cols - x, rows - y) < 34 * size
    for n in range(fingers):
        left = x - 34 * size + n * 68 * size / fingers
        mask |= (cols >= left) & (cols < left + min(9, 38 / fingers) * size) & (rows > y - 85 * size) & (rows < y)
    return mask


def drawing(*hands, sleeve=None, paint=SKIN):
    picture = np.full(SIZE + (3,), WALL, np.uint8)
    if sleeve is not None:
        picture[sleeve] = SHIRT
    for mask in hands:
        picture[mask] = paint
    return Image.fromarray(picture)


def _outlined(mask, wall, paint):
    """What is drawn with a line round it, before a wall of any colour."""
    picture = np.full(SIZE + (3,), wall, np.uint8)
    picture[cv2.dilate(np.uint8(mask), np.ones((5, 5), np.uint8)) > 0] = INK
    picture[mask] = paint
    return Image.fromarray(picture)


def arm(x, y):
    """The sleeve that a hand at a place comes out of, from below."""
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    return (np.abs(cols - x) < THICK / 2) & (rows > y + 20)


def lab(colour):
    return cv2.cvtColor(np.float32(colour)[None, None] / 255, cv2.COLOR_RGB2LAB)[0, 0]


def joints(left, right):
    """Her two wrists, each a palm below its hand; None: not in the picture."""
    at = np.zeros((17, 3))
    for n, spot in ((9, left), (10, right)):
        if spot:
            at[n] = (*spot, .9)
    return at


def close(tmp_path, *hands, wrists, free=None, seen=None):
    seen = np.any(hands, axis=0) if seen is None else seen
    return closeup.asked(drawing(*hands), seen, joints(*wrists), THICK, np.ones(SIZE, np.float32) if free is None else free, tmp_path)


def test_each_hand_is_shown_large_with_what_is_round_it_and_only_the_hand_is_let_go(tmp_path):
    left, right = hand(300, 300), hand(900, 600)
    told = close(tmp_path, left, right, wrists=((300, 345), (900, 645)))
    assert [t['arms'] for t in told] == [['arm_L'], ['arm_R']]
    for n, (t, mask) in enumerate(zip(told, (left, right))):
        x0, y0, x1, y1 = t['box']
        assert x1 - x0 == y1 - y0 >= 2 * np.ptp(np.nonzero(mask)[0]) and mask[y0:y1, x0:x1].sum() == mask.sum() == pytest.approx(t['pixels'], rel=.01)
        start, free = (np.asarray(Image.open(tmp_path / str(n) / f'{name}.png')) for name in ('start', 'free'))
        assert start.shape[:2] == free.shape == tuple(t['size']) and t['size'][0] % 32 == 0 and t['size'][0] >= 3 * (x1 - x0)
        shown = np.asarray(Image.fromarray(mask[y0:y1, x0:x1]).resize(t['size']))
        assert free[shown].min() > .6 * closeup.AGAIN * 255 and free.max() <= closeup.AGAIN * 255 + 1
        assert not free[:8].any() and not free[:, -8:].any() and (free > 0).mean() < .4


def test_what_was_held_in_the_drawing_of_all_of_her_is_held_in_the_close_up(tmp_path):
    mask, free = hand(300, 300), np.ones(SIZE, np.float32)
    free[:260] = 0      # her chin, say
    told, = close(tmp_path, mask, wrists=((300, 345), None), free=free)
    let = np.asarray(Image.open(tmp_path / '0' / 'free.png'))
    row = round((255 - told['box'][1]) * told['size'][0] / (told['box'][3] - told['box'][1]))
    assert let[:row - 12].max() < 3 < let[row + 30:].max()


def test_two_hands_side_by_side_are_drawn_in_one_and_two_far_apart_are_not(tmp_path):
    beside = close(tmp_path, hand(300, 300), hand(375, 300), wrists=((375, 345), (300, 345)))
    assert [sorted(t['arms']) for t in beside] == [['arm_L', 'arm_R']]
    assert len(close(tmp_path, hand(300, 300), hand(700, 300), wrists=((700, 345), (300, 345)))) == 2


def test_a_strand_of_hair_over_a_hand_does_not_part_it(tmp_path):
    mask = hand(300, 300)
    seen = mask.copy()
    seen[262:272] = False
    told, = close(tmp_path, mask, wrists=((300, 345), None), seen=seen)
    assert told['pixels'] == pytest.approx(seen.sum(), rel=.01)


def test_a_hand_out_of_the_picture_has_no_close_up(tmp_path):
    assert close(tmp_path, hand(300, 300), wrists=(None, None)) == []


def _made(told, mask, paint=SKIN, sleeve=None):
    """A close-up as a model draws it, and where that has the hand."""
    (x0, y0, x1, y1), size = told['box'], tuple(told['size'])
    seen = np.asarray(Image.fromarray(mask[y0:y1, x0:x1]).resize(size)) > 0
    return drawing(mask, sleeve=sleeve, paint=paint).crop(told['box']).resize(size, Image.LANCZOS), {'hand': seen, 'finger': seen & False}


def test_a_hand_drawn_anew_takes_the_place_of_the_old_one_and_so_do_its_masks(tmp_path):
    old, new = hand(300, 300), hand(303, 304)
    told, = close(tmp_path, old, wrists=((300, 345), None))
    free = Image.open(tmp_path / '0' / 'free.png')
    shirt = np.zeros(SIZE, bool)
    shirt[340:] = True
    before = drawing(old, sleeve=arm(300, 300))
    masks = {'hand': old.copy(), 'arm': old.copy(), 'shirt': shirt & ~old, 'girl': old | shirt}
    after, given, why = closeup.laid(before, masks, told, free, *_made(told, new, PINKER, arm(300, 300)))
    assert why == ''
    out = np.asarray(after)
    # (a model draws skin pinker than it is shown: the new hand has the lightness and the tone of the old one)
    now, drawn, was = lab(out[300, 300]), lab(PINKER), lab(SKIN)
    assert abs(now[0] - was[0]) < 1.5 and np.abs(now[1:] - was[1:]).max() < 2 < np.abs(drawn[1:] - was[1:]).max()
    assert (out[SIZE[0] - 1 - 520, 310] == SHIRT).all()
    # (and so has one that is drawn darker throughout)
    after, *_ = closeup.laid(before, masks, told, free, *_made(told, new, DARKER, arm(300, 300)))
    now, drawn = lab(np.asarray(after)[300, 300]), lab(DARKER)
    assert abs(now[0] - was[0]) < 1.5 < abs(drawn[0] - was[0]) and np.abs(now[1:] - was[1:]).max() < 2
    x0, y0, x1, y1 = told['box']
    outside = np.ones(SIZE, bool)
    outside[y0:y1, x0:x1] = False
    assert (out[outside] == np.asarray(before)[outside]).all()
    inside = ~outside
    for word in ('hand', 'arm'):
        assert (given[word] ^ new)[inside].sum() < .02 * new.sum(), word
    assert not (given['shirt'] & new).any() and given['shirt'][360, 300]
    assert (masks['hand'] == old).all(), 'and what was given is left as it was'


CASES = {
    'smaller': (dict(mask=hand(300, 300, 4, .6)), 'another hand'),
    'elsewhere': (dict(mask=hand(326, 300)), 'a hand in another place'),
    'seven fingers': (dict(mask=hand(300, 300, 7)), 'a finger too many'),
    'green': (dict(mask=hand(300, 300), paint=(196, 232, 200)), 'skin of another tone'),
    'fingers longer than the old ones': (dict(mask=hand(300, 300) | hand(300, 282)), 'its lines do not meet those round it'),
}


@pytest.mark.parametrize('made, why', CASES.values(), ids=CASES)
def test_a_close_up_that_does_not_fit_is_not_laid_in(tmp_path, made, why):
    old = hand(300, 300)
    told, = close(tmp_path, old, wrists=((300, 345), None))
    masks, before = {'hand': old}, drawing(old, sleeve=arm(300, 300))
    made = {'sleeve': arm(300, 300)} | made
    after, given, told_why = closeup.laid(before, masks, told, Image.open(tmp_path / '0' / 'free.png'), *_made(told, made.pop('mask'), **made))
    assert told_why == why and after is before and given is masks


def test_only_the_new_hand_is_laid_in_and_what_the_old_one_hid_beyond_it_is_filled_from_beside(tmp_path):
    old, new = hand(300, 300), hand(306, 300)
    told, = close(tmp_path, old, wrists=((300, 345), None))
    # (round its hand the model guesses: cloth where the old hand was, and a sleeve beside it)
    picture, seen = _made(told, new, sleeve=(old & ~new) | arm(316, 300))
    after, _, why = closeup.laid(drawing(old), {'hand': old}, told, Image.open(tmp_path / '0' / 'free.png'), picture, seen)
    assert why == ''
    off_hand = cv2.distanceTransform(np.uint8(~new), cv2.DIST_L2, 5) > 4
    out = np.asarray(after)
    assert np.abs(out.astype(int)[off_hand] - WALL).max() <= 10 and np.abs(lab(out[300, 306]) - lab(SKIN)).max() < 2


@pytest.mark.parametrize('longer', ['the old one', 'the new one'])
def test_a_mask_that_takes_some_of_her_forearm_with_the_hand_counts_only_up_to_where_the_other_ends(tmp_path, longer):
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    bare, fore = hand(300, 300), (np.abs(cols - 300) < THICK / 2) & (rows > 320) & (rows < 700)
    more = bare | fore & (rows < 440)
    bare &= rows < 330 + .5 * (cols - 300)      # (which ends askew)
    old, new = (more, bare) if longer == 'the old one' else (bare, more)
    at = joints((300, 345), None)
    at[7] = (300, 700, .9)
    whole_arm = drawing(bare | fore)
    told, = closeup.asked(whole_arm, old, at, THICK, np.ones(SIZE, np.float32), tmp_path)
    picture, seen = _made(told, bare | fore, PINKER)
    seen['hand'] = _made(told, new)[1]['hand']
    after, given, why = closeup.laid(whole_arm, {'hand': old}, told, Image.open(tmp_path / '0' / 'free.png'), picture, seen)
    out = np.asarray(after)
    assert why == '' and np.abs(lab(out[300, 300]) - lab(SKIN)).max() < 2
    assert np.abs(out[325:600, 292:308].astype(int) - SKIN).max() <= 9, 'and her forearm is as it was'


@pytest.mark.parametrize('sky', [WALL, (236, 240, 238)])
def test_a_hand_that_lies_beside_the_old_wrist_is_cut_off_where_her_arm_is_the_same_in_both(tmp_path, monkeypatch, sky):
    monkeypatch.setitem(globals(), 'drawing', lambda *hands, sleeve=None, paint=SKIN: _outlined(np.any(hands, axis=0), sky, paint))
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    below = (rows > 320) & (rows < 700)
    # (the new one lies beside it at her wrist and comes back to it a little farther down)
    fore, aside = ((np.abs(cols - 300 - off) < THICK / 2) & below for off in (0, 6 * np.clip((385 - rows) / 12, 0, 1)))
    old, new = hand(300, 300) | fore & (rows < 375), hand(306, 300) | aside & (rows < 375)
    at = joints((300, 345), None)
    at[7] = (300, 700, .9)
    before = drawing(old | fore)
    told, = closeup.asked(before, old, at, THICK, np.ones(SIZE, np.float32), tmp_path)
    picture, seen = _made(told, new | aside)
    seen['hand'] = _made(told, new)[1]['hand']
    after, given, why = closeup.laid(before, {'hand': old, 'arm': old | fore}, told, Image.open(tmp_path / '0' / 'free.png'), picture, seen)
    line = np.abs(np.asarray(after).astype(int) - INK).max(-1) < 90
    edge, arm = line[345:600].argmax(1), given['arm'][345:600].argmax(1)
    assert why == '' and np.abs(np.diff(edge)).max() <= 1 and edge[0] >= edge[-1] + 5, 'no step in the outline of her arm'
    assert (np.abs(arm - edge) < 6).all(), 'and its mask holds none of a sky as pale as she is'


def test_a_mask_of_her_sleeve_that_took_her_wrist_does_not_stay_on_the_new_one(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), 'drawing', lambda *hands, sleeve=None, paint=SKIN: _outlined(np.any(hands, axis=0), WALL, paint))
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    below = (rows > 320) & (rows < 700)
    fore, aside = ((np.abs(cols - 300 - off) < THICK / 2) & below for off in (0, 6 * np.clip((385 - rows) / 12, 0, 1)))
    old, new = hand(300, 300) | fore & (rows < 375), hand(306, 300) | aside & (rows < 375)
    at = joints((300, 345), None)
    at[7] = (300, 700, .9)
    before = drawing(old | fore)
    told, = closeup.asked(before, old, at, THICK, np.ones(SIZE, np.float32), tmp_path)
    picture, seen = _made(told, new | aside)
    seen['hand'] = _made(told, new)[1]['hand']
    masks = {'hand': old, 'arm': old | fore, 'sleeve': fore & (rows > 340) & (rows < 420)}
    _, given, why = closeup.laid(before, masks, told, Image.open(tmp_path / '0' / 'free.png'), picture, seen)
    assert why == '' and given['arm'][350:372, 300:316].all() and given['sleeve'][400:420].any(), 'it stays farther up'
    assert not given['sleeve'][:391].any(), 'and none of it is left on the strip that was laid in'


def test_the_sleeve_behind_a_raised_forearm_stays_a_sleeve_though_the_mask_of_her_arm_has_it_too(tmp_path):
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    below = (rows > 320) & (rows < 700)
    fore, aside = ((np.abs(cols - 300 - off) < THICK / 2) & below for off in (0, 6 * np.clip((385 - rows) / 12, 0, 1)))
    behind = (cols > 280) & (cols < 420) & (rows > 335) & (rows < 640) & ~fore
    old, new = hand(300, 300) | fore & (rows < 375), hand(306, 300) | aside & (rows < 375)
    at = joints((300, 345), None)
    at[7] = (300, 700, .9)
    before = np.asarray(_outlined(old | fore, WALL, SKIN)).copy()
    before[behind & (before == WALL).all(-1)] = (244, 238, 236)
    before = Image.fromarray(before)
    told, = closeup.asked(before, old, at, THICK, np.ones(SIZE, np.float32), tmp_path)
    picture, seen = _made(told, new | aside)
    seen['hand'] = _made(told, new)[1]['hand']
    masks = {'hand': old, 'arm': old | fore | behind, 'sleeve': behind}
    _, given, why = closeup.laid(before, masks, told, Image.open(tmp_path / '0' / 'free.png'), picture, seen)
    assert why == '' and given['sleeve'][380:400, 324:344].all() and given['arm'][380:400, 290:310].all()


def test_the_line_of_a_thigh_that_the_hand_lies_behind_stays_beside_the_new_hand(tmp_path):
    cols = np.mgrid[:SIZE[0], :SIZE[1]][1]
    thigh, line = cols < 290, np.abs(cols - 290) < 2
    old = hand(300, 300) & ~thigh & ~line
    told, = close(tmp_path, old, wrists=((300, 345), None))
    def seen_as(mask):
        picture = np.array(drawing(mask, thigh))
        picture[line] = INK
        return Image.fromarray(picture)
    picture = seen_as(old).crop(told['box']).resize(tuple(told['size']), Image.LANCZOS)
    after, _, why = closeup.laid(seen_as(old), {'hand': old}, told, Image.open(tmp_path / '0' / 'free.png'), picture, _made(told, old)[1])
    assert why == '' and np.asarray(after)[230:330, 288:293].min(1).max() < 90


def test_a_hand_drawn_in_much_deeper_shade_is_still_hers_and_is_brought_to_the_old_one(tmp_path):
    old = hand(300, 300)
    told, = close(tmp_path, old, wrists=((300, 345), None))
    free = Image.open(tmp_path / '0' / 'free.png')
    after, _, why = closeup.laid(drawing(old), {'hand': old}, told, free, *_made(told, old, (165, 135, 124)))
    assert why == '' and np.abs(lab(np.asarray(after)[300, 300]) - lab(SKIN)).max() < 2


def test_of_two_hands_in_one_close_up_each_is_counted_by_itself(tmp_path):
    old = hand(300, 300), hand(375, 300)
    told, = close(tmp_path, *old, wrists=((375, 345), (300, 345)))
    free, masks = Image.open(tmp_path / '0' / 'free.png'), {'hand': old[0] | old[1]}
    for fingers, why in ((4, ''), (7, 'a finger too many')):
        new = old[0] | hand(375, 300, fingers)
        assert closeup.laid(drawing(*old), masks, told, free, *_made(told, new))[2] == why


def test_only_a_hand_with_a_finger_too_many_gets_a_close_up(tmp_path):
    assert closeup.wanted({'fingers': {'arm_L': 6, 'arm_R': 4}, 'odd': 1}) == ({'arm_L'}, 0)
    assert closeup.wanted({'fingers': {'arm_R': 7}, 'odd': 3}) == ({'arm_R'}, 1), 'and a wrist without a hand is left'
    assert closeup.wanted({'fingers': {'arm_L': None, 'arm_R': None}, 'odd': 0}) == (set(), 0)
    left, right = hand(300, 300), hand(900, 600)
    told = closeup.asked(drawing(left, right), left | right, joints((300, 345), (900, 645)), THICK, np.ones(SIZE, np.float32), tmp_path, {'arm_R'})
    assert [t['arms'] for t in told] == [['arm_R']] and told[0]['wrist'] == THICK and not (tmp_path / '1').exists()


def _judged(folder, wrists, *hands):
    """What the steps before leave of a large drawing: the record, how it was let go, the drawing and its masks."""
    (folder / 'masks').mkdir(parents=True)
    record = {'place': [0, 0, SIZE[1], SIZE[0]], 'size': [SIZE[1], SIZE[0]], 'posed': joints(*wrists).tolist(), 'thick': THICK}
    (folder / 'judge.json').write_text(json.dumps(record))
    Image.new('L', SIZE[::-1], 255).save(folder / 'free.png')
    drawing(*hands).save(folder / 'drawing.png')
    Image.fromarray(np.any(hands, axis=0)).save(folder / 'masks' / 'hand.png')
    return folder, folder / 'drawing.png', folder / 'masks'


def test_the_step_writes_a_close_up_of_every_hand_and_lays_one_in(tmp_path):
    odd, fine = hand(300, 400, 6, 1.6), hand(900, 600)
    given = _judged(tmp_path / 'judged', ((300, 470), (900, 645)), odd, fine)
    assert whole.count(*given)['fingers'] == {'arm_L': 6, 'arm_R': 4}
    said = whole.hands(*given, tmp_path / 'hands')
    assert [t['arms'] for t in said['hands']] == [['arm_L'], ['arm_R']] and said['beyond'] == 0
    assert json.loads((tmp_path / 'hands' / 'hands.json').read_text()) == said
    told, mended = said['hands'][0], hand(300, 400, 4, 1.6)
    picture, seen = _made(told, mended)
    (tmp_path / 'seen').mkdir()
    picture.save(tmp_path / 'made.png')
    Image.fromarray(seen['hand']).save(tmp_path / 'seen' / 'hand.png')
    out = tmp_path / 'laid'
    assert whole.laid(*given, tmp_path / 'hands', 0, tmp_path / 'made.png', tmp_path / 'seen', out) == {'wrong': []}
    again = whole.count(given[0], out / 'drawing.png', out / 'masks')
    assert again == {'fingers': {'arm_L': 4, 'arm_R': 4}, 'odd': 0}
    assert whole.hands(given[0], out / 'drawing.png', out / 'masks', tmp_path / 'next')['beyond'] == 0


def test_a_wrist_without_a_hand_is_beyond_a_close_up(tmp_path):
    given = _judged(tmp_path / 'judged', ((300, 345), (900, 645)), hand(300, 300))
    said = whole.hands(*given, tmp_path / 'hands')
    assert [t['arms'] for t in said['hands']] == [['arm_L']] and said['beyond'] == 1


def test_her_wrist_that_is_painted_as_before_is_not_given_to_the_sleeve_beside_it(tmp_path):
    rows, cols = np.mgrid[:SIZE[0], :SIZE[1]]
    wrist = (np.abs(cols - 300) < THICK / 2) & (rows > 320) & (rows < 370)
    fore = (np.abs(cols - 300) < THICK / 2) & (rows > 320) & (rows < 700)
    old, new = hand(300, 300) | wrist, hand(300, 300)     # (the old mask of her hand ran on over her wrist)
    sleeve = (np.abs(cols - 300) < 40) & (rows >= 340) & (rows < 440) & ~fore     # (a mask alone: it is painted nowhere)
    before = drawing(old | fore)
    told, = closeup.asked(before, old, joints((300, 345), None), THICK, np.ones(SIZE, np.float32), tmp_path)
    picture, seen = _made(told, old | fore)
    seen['hand'] = _made(told, new)[1]['hand']
    free = Image.open(tmp_path / '0' / 'free.png')
    _, given, why = closeup.laid(before, {'hand': old, 'sleeve': sleeve}, told, free, picture, seen)
    assert why == '' and not given['sleeve'][wrist].any()
