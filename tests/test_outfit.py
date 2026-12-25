"""Another outfit, from the drawing back into the rig, on the made-up scene of `rigs`: she wears a sleeve on each arm, a
white dress and a headband, and a lock of her hair hangs over her shoulder. The "model" is a painter that knows the answer:
bare arms, a red top with a blue skirt, and a cap."""
import json
import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw

from rigs import HAIR, HEIGHT, INK, SKIN, WIDTH, build, capsules, paint
from spine_artist import edit

pytest.importorskip('cv2')
from spine_artist.repose import binding, dressing, outfit, scene  # noqa: E402
from spine_artist.repose.masks import grow, wear  # noqa: E402

needs_node = pytest.mark.skipif(shutil.which('node') is None, reason='node is required for posing')
WHOLE = (WIDTH, HEIGHT)
RED, BLUE = (200, 50, 50), (50, 70, 150)


def _worn():
    """What she wears in the rig: the scene's own, and a headband under the lock."""
    rows = paint()
    lock = capsules(WHOLE, [([(282, 80), (275, 330)], 14, HAIR)])       # (long enough to lie well over her clothes)
    rows = [(slot, bone, lock if slot == 'Hair_front' else picture) for slot, bone, picture in rows]
    rows.insert(-1, ('Headband', 'head', capsules(WHOLE, [([(300, 98), (350, 80), (400, 98)], 9, (240, 240, 250))])))
    return rows


@pytest.fixture(scope='module')
def rigged(tmp_path_factory):
    root = tmp_path_factory.mktemp('outfit')
    build(root, _worn())
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('SPINE_ARTIST_SPINE_LICENSE', 'confirmed')
        edit.posed_still(root / 'reference', root / 'official', 'Idle_01', 0., 'rig.json')
        yield root


def _mask(picture):
    return np.asarray(picture)[..., 3] > 127


def _new():
    """The new outfit, each part whole, from the back to the front."""
    arm = [([(285, 260), (260, 410), (230, 420)], 20, SKIN), ([(190, 420), (230, 420)], 20, SKIN)]
    skirt = Image.new('RGBA', WHOLE)
    for line, colour in ((3, INK + (255,)), (0, BLUE + (255,))):
        ImageDraw.Draw(skirt).polygon([(300 - line, 400 - line), (400 + line, 400 - line), (430 + line, 520), (270 - line, 520)], fill=colour)
    return {'arm_L': capsules(WHOLE, [([(420, 270), (470, 400)], 20, SKIN)]),
            'top': capsules(WHOLE, [([(350, 270), (350, 400)], 58, RED)]), 'skirt': skirt,
            'arm_R': capsules(WHOLE, arm), 'cap': capsules(WHOLE, [([(320, 88), (350, 70), (392, 88)], 26, RED)])}


def _painted(place, size):
    """What the "model" draws at a place of the still without the lock, and the segmenter's masks of it."""
    old, new = {name: picture for name, _, picture in _worn()}, _new()
    order = [old['Wall'], old['Desk'], old['Desk_shadow'], new['arm_L'], new['top'], new['skirt'], old['Neck'], old['R_Hand'],
             new['arm_R'], old['Face'], new['cap']]
    picture = Image.new('RGBA', WHOLE)
    for one in order:
        picture.alpha_composite(one)
    seen = {name: _mask(one) for name, one in new.items()}
    face = _mask(old['Face']) & ~seen['cap']
    masks = {'arm': seen['arm_L'] & ~seen['top'] & ~seen['skirt'] | seen['arm_R'], 'hand': _mask(old['R_Hand']), 'cap': seen['cap'],
             'skirt': seen['skirt'] & ~seen['arm_R'], 'face': face, 'hair': face & False,
             'girl': np.any([*seen.values(), face, _mask(old['Neck'])], axis=0)}
    cut = lambda p: p.crop(place).resize(size, Image.LANCZOS)
    return cut(picture.convert('RGB')), {k: cut(Image.fromarray(np.uint8(m) * 255)) for k, m in masks.items()}


def _step(folder, drawing, masks):
    folder.mkdir(parents=True)
    drawing.save(folder / 'drawing.png')
    (folder / 'masks').mkdir()
    for name, mask in masks.items():
        mask.save(folder / 'masks' / f'{name}.png')
    return folder / 'drawing.png', folder / 'masks'


def _shift(rigged):
    """Where the painter's scene lies in the still, which is cut to the figure and what is round it."""
    moments = binding.Moments(scene.Scene(rigged / 'reference', rigged / 'official'), 1, 1)
    x, y = moments.pixels(np.array([[0., HEIGHT]]), (0, 0, 0, 0))[0]
    return round(x), round(y)


@pytest.fixture(scope='module')
def dressed(rigged, tmp_path_factory):
    """All four steps: the folder they wrote in, and what each told."""
    out, rig, still = tmp_path_factory.mktemp('steps'), rigged / 'reference', rigged / 'official'
    dx, dy = _shift(rigged)
    at = lambda p: (p[0] - dx, p[1] - dy, p[2] - dx, p[3] - dy)
    told = {'look': dressing.look(rig, still, out / 'look')}
    old = {name: _mask(picture) for name, _, picture in _worn()}
    lock = old['Hair_front']
    seen = {'face': old['Face'] & ~old['Headband'] & ~lock, 'hand': old['R_Hand'] & ~old['R_UpperArm'], 'headband': old['Headband'] & ~lock}
    place, size = at(told['look']['place']), tuple(told['look']['size'])
    masks = {k: Image.fromarray(np.uint8(m) * 255).crop(place).resize(size) for k, m in seen.items()}
    _, looked = _step(out / 'plain', Image.new('RGB', (1, 1)), masks)
    told['show'] = dressing.show(rig, still, out / 'look', looked, out / 'show', ['headband'])
    small = _step(out / 'small', *_painted(at(told['show']['place']), tuple(told['show']['size'])))
    told['judge'] = dressing.judge(rig, still, out / 'show', *small, out / 'judge')
    if not told['judge']['wrong']:
        large = _step(out / 'large', *_painted(at(told['judge']['place']), tuple(told['judge']['size'])))
        told['put'] = dressing.put(rig, still, out / 'judge', *large, out / 'put')
    return out, told


@needs_node
def test_she_takes_off_her_clothes_and_not_her_hand_and_the_lock_over_them_is_left_out(dressed):
    shown = dressed[1]['show']
    assert shown['headwear'] == ['Headband'] and shown['hands'] == ['R_Hand'] and shown['front'] == ['Hair_front']
    assert shown['groups'] == {'arm_L': ['L_UpperArm'], 'arm_R': ['R_UpperArm'], 'headwear': ['Headband'], 'trunk': ['Body', 'Neck']}


@needs_node
def test_a_new_outfit_goes_back_whole_and_the_lock_lies_over_it_again(dressed):
    out, told = dressed
    assert told['judge']['wrong'] == [], told['judge']
    assert told['put']['wrong'] == [], told['put']
    assert sorted(told['put']['layers']) == ['arm_L', 'arm_R', 'headwear', 'trunk']
    assert told['put']['measures']['still']['share'] < .01, told['put']['measures']
    data = json.loads((out / 'put' / 'parts.json').read_text())
    assert told['judge']['anew'] == ['R_Hand'], 'a bare hand is drawn in one go with the bare arm'
    assert set(data['hidden']) == {'L_UpperArm', 'R_UpperArm', 'R_Hand', 'Body', 'Neck', 'Headband'}


@needs_node
def test_an_arm_that_goes_on_out_of_sight_is_looked_at_as_well_where_it_would_come_out(rigged, dressed, monkeypatch):
    """An elbow that hides under her at rest and shows alone when she moves is a stump, though it is an elbow."""
    hidden, looked, real = [], [], outfit.Cloth.comes_out

    def comes_out(cloth, pieces, covers, part, unseen):
        looked.append(unseen)
        return real(cloth, pieces, covers, part, unseen)

    def tucked(pieces, part, own, band, covers, places, limb, touching, cloth):
        on = grow(part, 12) & ~part & limb & np.any([part & False] + [pieces[i].body() for i in covers], axis=0)
        hidden.append(on & wear(on | part, outfit.UNDER + 1))      # (it ends a little inside what hides it)
        return {**band, **{i: on & piece.body() for i, piece in enumerate(pieces) if on.any()}}, on & False, on

    monkeypatch.setattr(outfit.Cloth, 'comes_out', comes_out)
    monkeypatch.setattr(outfit, 'tucked', tucked)
    out = dressed[0]
    dressing.put(rigged / 'reference', rigged / 'official', out / 'judge', out / 'large' / 'drawing.png', out / 'large' / 'masks', out / 'again')
    assert max(on.sum() for on in hidden) > 400 and not any((on & ~seen).any() for seen, on in zip(looked, hidden, strict=True))


@needs_node
def test_a_bare_arm_moves_as_the_old_one_and_the_hand_drawn_with_it_as_the_hand_did(dressed):
    """The hand and the wrist hang on the hand's bone, and the rest of it on the arm's as the old sleeve did."""
    data = json.loads((dressed[0] / 'put' / 'parts.json').read_text())
    arm = max((p for p in data['parts'] if p['name'].startswith('arm_R_new')), key=lambda p: len(p['vertices']))
    tied = lambda v, bone: sum(b['weight'] for b in v['bones'] if b['bone'] == bone)
    wrist = [v for v in arm['vertices'] if .75 < v['v'] < .95 and v['u'] < .2]
    upper = [v for v in arm['vertices'] if v['v'] < .4]
    assert wrist and min(tied(v, 'R_Hand') for v in wrist) > .85, [tied(v, 'R_Hand') for v in wrist]
    assert upper and min(tied(v, 'R_UpperArm') for v in upper) > .99


class _Put(Exception):
    pass


@needs_node
def test_what_the_new_sheets_are_compared_with_has_the_light_they_have(rigged, dressed, monkeypatch):
    seen, real = {}, outfit.dress
    none = np.zeros(scene.Scene(rigged / 'reference', rigged / 'official').size, bool)

    def dim(picture):
        out = picture.copy()
        out[..., :3] = out[..., :3] / 2
        return out

    def dress(*args):
        plan = real(*args, freer=outfit.Freer(none, none, none, none, set(), -1., light=dim))
        seen.update(plan.notes)
        raise _Put

    monkeypatch.setattr(outfit, 'dress', dress)
    monkeypatch.setattr(outfit, 'as_drawn', lambda pieces, parts, drawn: seen.update(meant=drawn))
    out = dressed[0]
    with pytest.raises(_Put):
        dressing.put(rigged / 'reference', rigged / 'official', out / 'judge', out / 'large' / 'drawing.png', out / 'large' / 'masks',
                     out / 'lit')
    part, drawn, meant = seen['part'], seen['drawn'], seen['meant']
    assert part.any() and np.allclose(meant[part], dim(np.float32(drawn))[part]) and np.allclose(meant[~part], drawn[~part])
