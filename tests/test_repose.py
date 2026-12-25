"""A new pose of an arm, from the drawing back into the rig, on a small made-up scene.

The rig: a wall and a desk, the shadow the old arm casts on the desk, a body, an old arm of two pieces that lies on the
desk, the other arm, a head with a lock of hair in front that a talk moves. The "model" is a painter that knows the
answer: a new arm raised past the face, outlined as the art is, under the lock or over it. World units are texels."""
import json
import math
import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw

from rigs import HAIR, HEIGHT, INK, SKIN, SLEEVE, WIDTH, build, capsules
from rigs import paint as paint_
from spine_artist import edit

pytest.importorskip('cv2')
from spine_artist.repose import binding, check, judge, matte, order, paint, place, plan, scene, show, steps  # noqa: E402

needs_node = pytest.mark.skipif(shutil.which('node') is None, reason='node is required for posing')


@pytest.fixture(scope='module')
def rigged(tmp_path_factory):
    root = tmp_path_factory.mktemp('rigged')
    build(root, paint_())
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('SPINE_ARTIST_SPINE_LICENSE', 'confirmed')
        edit.posed_still(root / 'reference', root / 'official', 'Idle_01', 0., 'rig.json')
        yield root


def _painted(place_, size, over_hair=False, fingers=5, shadow=True):
    """What the "model" draws at a place of the still, and the segmenter's masks of it: an arm raised beside the face."""
    whole = (WIDTH, HEIGHT)
    rows = {name: picture for name, _, picture in paint_()}
    arm = capsules(whole, [([(285, 262), (190, 300), (196, 190)], 25, SLEEVE)])
    palm = (198, 150)
    spread = [math.radians(a) for a in np.linspace(-165, -15, 5)][:fingers]
    hand = capsules(whole, [([(197, 175), palm], 20, SKIN)] +
                     [([palm, (palm[0] + 45 * math.cos(a), palm[1] + 45 * math.sin(a))], 6, SKIN) for a in spread])
    scene_ = Image.new('RGBA', whole)
    order = ['Wall', 'Desk', 'L_UpperArm', 'Body', 'Neck', 'Face']
    for name in order:
        scene_.alpha_composite(rows[name])
    if shadow:      # on the wall beside the arm
        dark = Image.new('RGBA', whole, (20, 20, 40, 0))
        dark.putalpha(arm.getchannel('A').point(lambda a: a * 90 // 255).transform(whole, Image.AFFINE, (1, 0, 26, 0, 1, -14)))
        body = Image.new('RGBA', whole)
        body.paste(dark, (0, 0), dark)
        for name in ('Body', 'Neck', 'Face'):       # it falls on the wall alone
            body.paste((0, 0, 0, 0), (0, 0), rows[name].getchannel('A'))
        scene_.alpha_composite(body)
    for picture in (hand, arm, rows['Hair_front']) if not over_hair else (rows['Hair_front'], hand, arm):
        scene_.alpha_composite(picture)
    seen = {name: np.asarray(picture)[..., 3] > 127 for name, picture in (('hand', hand), ('arm', arm), ('hair', rows['Hair_front']))}
    if over_hair:
        seen['hair'] &= ~(seen['hand'] | seen['arm'])
    else:
        seen = {k: m & ~seen['hair'] if k != 'hair' else m for k, m in seen.items()}
    seen['hand'] &= ~seen['arm']
    seen['sleeve'] = seen['arm']
    seen['face'] = (np.asarray(rows['Face'])[..., 3] > 127) & ~seen['hair']
    seen['girl'] = np.asarray(scene_)[..., 3] < 0
    for name in ('Body', 'Neck', 'Face', 'L_UpperArm'):
        seen['girl'] = seen['girl'] | (np.asarray(rows[name])[..., 3] > 127)
    seen['girl'] |= seen['hand'] | seen['arm'] | seen['hair']
    cut = lambda p: p.crop(place_).resize(size, Image.LANCZOS)
    return cut(scene_.convert('RGB')), {k: cut(Image.fromarray(np.uint8(m) * 255)) for k, m in seen.items()}


def _shift(rigged):
    """Where the painter's scene lies in the still, which is cut to the figure and what is round it."""
    moments = binding.Moments(scene.Scene(rigged / 'reference', rigged / 'official'), 1, 1)
    assert abs(moments.scale - 1) < 1e-6
    x, y = moments.pixels(np.array([[0., HEIGHT]]), (0, 0, 0, 0))[0]
    return round(x), round(y)


def _step(folder, drawing, masks):
    folder.mkdir(parents=True)
    drawing.save(folder / 'drawing.png')
    (folder / 'masks').mkdir()
    for name, mask in masks.items():
        mask.save(folder / 'masks' / f'{name}.png')
    return folder / 'drawing.png', folder / 'masks'


def _run(rigged, tmp_path, **how):
    rig, still = rigged / 'reference', rigged / 'official'
    dx, dy = _shift(rigged)
    shown = steps.show(rig, still, 'left', tmp_path / 'show')
    at = lambda p: (p[0] - dx, p[1] - dy, p[2] - dx, p[3] - dy)
    small = _step(tmp_path / 'small', *_painted(at(shown['place']), tuple(shown['size']), **how))
    judged = steps.judge(rig, still, tmp_path / 'show', *small, tmp_path / 'judge')
    if judged['wrong']:
        return shown, judged, None
    large = _step(tmp_path / 'large', *_painted(at(judged['place']), tuple(judged['size']), **how))
    return shown, judged, steps.put(rig, still, tmp_path / 'judge', *large, tmp_path / 'put')


@needs_node
def test_a_raised_arm_goes_back_whole_under_the_lock_that_lies_over_it(rigged, tmp_path):
    shown, judged, done = _run(rigged, tmp_path)
    assert shown['limb'] == 'arm_R' and judged['said']['fingers'] == 5
    assert done['wrong'] == [], done
    assert done['measures']['empty']['pixels'] == 0 and done['measures']['still']['share'] < .01
    data = json.loads((tmp_path / 'put' / 'parts.json').read_text())
    assert set(data['hidden']) == {'R_UpperArm', 'R_Hand'}
    names = [name for name, _, _ in paint_()]
    new = [p for p in data['parts'] if p['name'].startswith('arm_R_new')]
    assert new and max(names.index(p['after']) for p in new) < names.index('Hair_front')
    assert 'Hair_front' not in {p.get('finishes') for p in data['parts']}, 'nothing of what lay over the old arm was hidden'


def _plan(rigged, tmp_path, rests=True, **how):
    """The large drawing taken apart, for what the files do not say: the scene, its moments, the drawing and the plan."""
    given = _run(rigged, tmp_path, **how)[1]
    seen, moments, old = steps._scene(rigged / 'reference', rigged / 'official', 'arm_R', None)
    at = tuple(given['place'])
    masks = steps._masks(tmp_path / 'large' / 'masks', at, seen.size)
    made = place.Large(at, tuple(given['size']), Image.open(tmp_path / 'judge' / 'start.png'),
                       np.asarray(Image.open(tmp_path / 'judge' / 'free.png'), np.float32) / 255)
    drawn = place.back(Image.open(tmp_path / 'large' / 'drawing.png'), made, show.views(seen, old))
    words, people = ({w: masks[w] for w in some} for some in (('arm', 'hand', 'sleeve'), ('hair', 'face')))
    return seen, moments, drawn, plan.make(seen, moments, old, drawn, words, people, rests=rests)


@needs_node
@pytest.mark.parametrize('rests', [True, False])
def test_the_arm_goes_on_under_the_lock_and_lies_on_the_wall_only_when_told_so(rigged, tmp_path, rests):
    seen, moments, _, done = _plan(rigged, tmp_path, rests)
    assert ('rests on' in {hold.why for hold in done.notes['holds']}) == rests, 'its shadow meets it on the wall'
    done.hidden = [*done.hidden, 'Hair_front']
    bare = np.asarray(check.Player(seen, moments, done, seen.everything).picture('still', lit=False).convert('RGB'), float)
    rows = {name: picture for name, _, picture in paint_()}
    arm = capsules((WIDTH, HEIGHT), [([(285, 262), (190, 300), (196, 190)], 20, SLEEVE)], line=0)      # inside its outline
    covers = lambda picture: np.asarray(picture)[..., 3] > 250
    y, x = np.nonzero(covers(arm) & covers(rows['Hair_front']) & ~covers(rows['Body']))
    dx, dy = _shift(rigged)
    under = bare[y + dy, x + dx]
    assert len(under) > 300 and (np.abs(under - SLEEVE).max(-1) < 24).mean() > .9


@needs_node
def test_a_large_hand_with_other_fingers_is_told_and_still_taken(rigged, tmp_path):
    _, judged, _ = _run(rigged, tmp_path)
    large = tmp_path / 'large'
    assert steps.count(tmp_path / 'judge', large / 'drawing.png', large / 'masks') == {
        'wrong': [], 'kept': 1.0, 'fingers': 5, 'wanted': 5}
    dx, dy = _shift(rigged)
    left, top, right, bottom = judged['place']
    other = _step(tmp_path / 'other', *_painted((left - dx, top - dy, right - dx, bottom - dy), tuple(judged['size']), fingers=4))
    told = steps.count(tmp_path / 'judge', *other)
    assert (told['fingers'], told['wanted'], told['wrong']) == (4, 5, [])
    assert steps.put(rigged / 'reference', rigged / 'official', tmp_path / 'judge', *other, tmp_path / 'put-other')['wrong'] == []


def test_what_she_wears_on_the_arm_by_another_name_counts_as_arm_in_the_large_drawing_too(tmp_path):
    whole, cuff = np.zeros((80, 80), np.uint8), np.zeros((80, 80), np.uint8)
    whole[10:70, 30:50], cuff[45:70, 30:50] = 255, 255
    for name, picture in {'free': whole, 'limb': whole, 'masks/arm': whole - cuff, 'masks/cuff': cuff}.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        Image.fromarray(picture).save(tmp_path / f'{name}.png')
    given = {'limb': 'arm_R', 'said': {'fingers': 0}, 'words': ['arm', 'cuff']}
    (tmp_path / 'judge.json').write_text(json.dumps(given), encoding='utf-8')
    assert steps.count(tmp_path, tmp_path / 'free.png', tmp_path / 'masks')['wrong'] == []


@needs_node
def test_an_arm_drawn_over_the_lock_lies_over_it(rigged, tmp_path):
    _, _, done = _run(rigged, tmp_path, over_hair=True)
    assert done['wrong'] == [], done
    data = json.loads((tmp_path / 'put' / 'parts.json').read_text())
    assert any(p['after'] == 'Hair_front' for p in data['parts'] if p['name'].startswith('arm_R_new'))


@needs_node
def test_a_still_that_is_not_the_drawing_is_told_wherever_it_is(rigged, tmp_path):
    """The check sees the place the old arm lay at as well as the new one's: a part lost there is a hole or an old shadow."""
    old_scene, moments, drawn, done = _plan(rigged, tmp_path)
    assert check.unlike(old_scene, moments, done, drawn)['share'] < .01
    # the drawing's own colours are laid on exactly, the thin outline too
    still = np.asarray(check.Player(old_scene, moments, done, old_scene.everything).picture('still', lit=False).convert('RGB'), float)
    near = done.notes['part'] & (drawn.max(-1) > 0)
    assert np.abs(still - drawn).max(-1)[near].mean() < 3
    # between the fingers nothing of the wall is taken along
    hand = steps._masks(tmp_path / 'large' / 'masks', tuple(json.loads((tmp_path / 'judge/judge.json').read_text())['place']), old_scene.size)['hand']
    wall = (np.abs(drawn - drawn[5, 5]).max(-1) < 6) & (np.cumsum(hand, 1) > 0) & (np.cumsum(hand[:, ::-1], 1)[:, ::-1] > 0)
    assert wall.sum() > 100 and (done.notes['part'] & wall).sum() < .05 * wall.sum()
    # the old arm's shadow left on the desk: far from the new arm, and still told
    kept = done.pages
    done.pages = {}
    told = check.unlike(old_scene, moments, done, drawn)
    assert told['share'] > .02 and told['places'][0][1] > 350, told
    done.pages = kept
    done.parts = [p for p in done.parts if not p.name.endswith('_new_0')]
    assert check.unlike(old_scene, moments, done, drawn)['share'] > .1


def _hand(fingers, size=300, width=.3, touching=()):
    """A hand's mask; `touching`: the fingers whose tips are joined to the next one's."""
    middle, radius = size // 2, size * .16
    hand = Image.new('L', (size, size))
    draw = ImageDraw.Draw(hand)
    draw.ellipse((middle - radius, middle - radius, middle + radius, middle + radius), fill=255)
    draw.rectangle((middle - .8 * radius, middle, middle + .8 * radius, size), fill=255)
    tips = [(middle + 2.4 * radius * math.cos(math.radians(a)), middle + 2.4 * radius * math.sin(math.radians(a)))
            for a in np.linspace(-165, -15, 5)[:fingers]]
    for n in touching:
        draw.line((*tips[n], *tips[n + 1]), fill=255, width=max(1, round(.12 * radius)))
    for x, y in tips:
        draw.line((middle, middle, x, y), fill=255, width=round(2 * width * radius))
        draw.ellipse((x - width * radius, y - width * radius, x + width * radius, y + width * radius), fill=255)
    return np.asarray(hand) > 127


def test_fingers_are_counted_on_a_large_hand_and_on_a_small_one():
    for size in (300, 90):
        for n in (0, 2, 4, 5):
            assert judge.fingers(_hand(n, size)) == n, (size, n)
        assert judge.fingers(_hand(5, size, touching=(1,))) == 5
        assert judge.fingers(_hand(4, size, touching=(0, 2))) == 4
    assert judge.fingers(np.zeros((40, 40), bool)) == 0


def test_a_mixed_edge_is_taken_apart_into_the_parts_paint_and_its_cover():
    ground = np.full((40, 40, 3), (150., 175., 200.))
    cover = np.clip((np.arange(40) - 14.5) / 2, 0, 1)[None, :, None] * np.ones((40, 1, 1))    # a border two pixels soft
    paint_ = np.full((40, 40, 3), (60., 40., 50.))
    drawn = ground * (1 - cover) + paint_ * cover
    part = cover[..., 0] >= .5
    sheet = paint.part_sheet(drawn, part, np.zeros_like(part), ground).astype(float)
    alpha = sheet[..., 3:] / 255
    assert np.abs(sheet[..., :3] * alpha + ground * (1 - alpha) - drawn).max() < 4, 'over the same ground it is the drawing again'
    # over another ground nothing of the old one comes along
    other = np.array((240., 60., 60.))
    assert np.abs((sheet[..., :3] * alpha + other * (1 - alpha)) - (paint_ * cover + other * (1 - cover)))[5:-5].max() < 14


def test_a_gap_a_part_closes_round_is_its_own_unless_the_ground_shows_there():
    label = np.zeros((120, 120), bool)
    label[10:110, 10:110] = True
    label[55:62, 58:64] = False
    none = np.zeros_like(label)
    assert matte.closed_round(label, none, none, none, none)[58, 60], 'the dark between a wrist and a cuff'
    assert not matte.closed_round(label, none, none, none, ~label)[58, 60], 'the wall between two fingers'


def _pieces(*rows, size=(160, 200)):
    """Flat pieces from the back to the front: (draw index, mask, colour, alpha) each."""
    out, clear = [], np.ones(size, np.float32)
    for index, mask, colour, alpha in reversed(rows):
        cover = np.float32(mask) * alpha
        out.append(scene.Piece(index, f'slot_{index}', (slice(0, size[0]), slice(0, size[1])),
                               np.dstack([cover[..., None] * np.float32(colour) / 255, cover]), cover * clear, size))
        clear *= 1 - cover
    return out[::-1]


def _box(x0, y0, x1, y1, size=(160, 200)):
    mask = np.zeros(size, bool)
    mask[y0:y1, x0:x1] = True
    return mask


def _stack(pieces, part, drawn, was):
    """The order read from a drawing, and the height the part shows at in each of its pixels."""
    picture, own = scene.flat(pieces), scene.owners(pieces)
    read = order.read(pieces, part, own, drawn, picture)
    body, hidden = paint.extent(part, np.zeros_like(part))
    level, layers = plan.sheets(pieces, own, part, body, hidden, read, order.bands(pieces, part, read), was)
    top = np.full(part.shape, -1.)
    for height, mask in layers:
        top[mask] = np.maximum(top[mask], height)
    return read, own, top


def test_a_part_shows_wherever_the_drawing_shows_it():
    """Over a strand, over the see-through copy of it that shows nowhere as itself, and beside a strand it ends at."""
    wall, lock, veil = _box(0, 0, 200, 160), _box(80, 0, 110, 160), _box(80, 0, 110, 160)
    pieces = _pieces((0, wall, (150, 175, 200), 1.), (10, lock, HAIR, 1.), (20, veil, HAIR, .4))
    part = _box(30, 60, 160, 100)
    drawn = np.where(part[..., None], np.float32(SLEEVE), scene.flat(pieces))
    line = part & ~_box(33, 63, 157, 97)
    drawn[line] = INK
    read, own, top = _stack(pieces, part, drawn, 5.)
    assert set(read.over) == {0, 1, 2} and not read.under
    assert (top[part & lock] > 20).all(), 'the copy lies over the strand and would veil the part'
    assert (top[part] > np.float32([0, 10, 20])[own[part]]).all()


def test_a_limb_is_bare_or_dressed_or_the_masks_do_not_tell():
    limb = _box(20, 20, 60, 140)
    half, end = _box(20, 20, 60, 80), _box(20, 120, 60, 140)
    assert judge.bare('arm_L', limb, {'arm': limb, 'hand': end, 'sleeve': _box(70, 20, 90, 140)}) is True, 'the shirt beside it'
    assert judge.bare('arm_L', limb, {'arm': limb, 'sleeve': half}) is False
    assert judge.bare('leg_R', limb, {'leg': limb, 'stocking': half}) is False
    assert judge.bare('arm_L', limb, {'arm': end, 'sleeve': _box(20, 20, 60, 26)}) is None
    assert judge.bare('arm_L', limb, {}) is None


def test_the_other_limbs_are_held_and_the_old_one_has_a_side():
    left, right = _box(10, 40, 40, 140), _box(150, 50, 180, 150)
    free = show.free(right)
    assert free[right].max() < .05 and free[left].min() == 1
    assert (show.side(left, right), show.side(right, left)) == ('left', 'right')
    assert show.side(_box(80, 5, 120, 20), _box(90, 100, 130, 150)) == 'upper' and show.side(left, np.zeros_like(left)) == ''
