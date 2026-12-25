"""A whole portrait redrawn in parts, on a made-up figure. The "model" moves things by a few pixels and shifts the colours."""
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from spine_artist.__main__ import main

cv2 = pytest.importorskip('cv2')
from spine_artist.edit import EditError  # noqa: E402
from spine_artist.redraw import colours, faces, join, split, steps  # noqa: E402
from spine_artist.redraw.pixels import as_image, cut, load  # noqa: E402

GROUND = np.array([0, 177, 64], np.float32)
SIZE = (1500, 2900)
FACE = (600, 250, 900, 560)
EYES = ((670, 400), (830, 400))


def _figure(eye=(60, 60, 160), mouth=(170, 60, 70), high=30) -> Image.Image:
    """A long figure in a patterned coat, with a head, two eyes and a mouth."""
    image = Image.new('RGBA', SIZE)
    draw = ImageDraw.Draw(image)
    draw.rectangle((150, 600, 1350, 2750), fill=(70, 80, 130, 255), outline=(20, 20, 40, 255), width=6)
    rng = np.random.default_rng(3)
    for x, y in rng.integers((180, 640), (1300, 2700), (1400, 2)):
        shade = tuple(int(v) for v in rng.integers((40, 40, 40), (220, 120, 220)))
        draw.rectangle((x, y, x + 22, y + 16), fill=(*shade, 255), outline=(20, 20, 40, 255), width=2)
    draw.ellipse((560, 180, 940, 640), fill=(250, 222, 205, 255), outline=(90, 50, 50, 255), width=5)
    for x, y in EYES:
        draw.ellipse((x - 30, y - high, x + 30, y + high), fill=(*eye, 255), outline=(30, 20, 30, 255), width=4)
    draw.rectangle((710, 520, 790, 532), fill=(*mouth, 255))
    return image


def _flat(image: Image.Image) -> np.ndarray:
    out = Image.new('RGBA', image.size, (*(int(v) for v in GROUND), 255))
    out.alpha_composite(image)
    return np.asarray(out.convert('RGB'), np.float32)


@pytest.fixture(scope='module')
def official(tmp_path_factory):
    folder = tmp_path_factory.mktemp('official')
    _figure().save(folder / 'base.png')
    as_image(_flat(_figure())).save(folder / 'still.png')
    cover = Image.new('L', SIZE)
    ImageDraw.Draw(cover).rectangle(FACE, fill=255)
    cover.save(folder / 'face-cover.png')
    (folder / 'renders.json').write_text(json.dumps({'ground': [0, 177, 64]}))
    return folder


def _drawn(picture: np.ndarray, by: float, shift=(0, 0, 0)) -> np.ndarray:
    """The picture as a model gives it back: moved smoothly by up to some pixels, its colours a little off."""
    height, width = picture.shape[:2]
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    u, v = x / width * 2 - 1, y / height * 2 - 1
    moved = cv2.remap(picture, x + by * (1.2 * v * v + .8 * u), y + by * (v + .5 * u * v), cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REPLICATE)
    return (moved + np.array(shift, np.float32)).clip(0, 255)


def test_the_parts_fit_a_drawing_overlap_and_leave_the_face_whole():
    picture = _flat(_figure())
    boxes = split.split(picture, GROUND, FACE)
    assert len(boxes) == 2
    for box in boxes:
        width, height = box[2] - box[0], box[3] - box[1]
        assert width % 32 == height % 32 == 0 and width * height <= split.MOST * split.SLACK
        assert box[0] >= 0 and box[1] >= 0 and box[2] <= SIZE[0] and box[3] <= SIZE[1]
        size = split.drawn_size(box)
        assert size[0] * size[1] <= split.MOST and size[0] % 32 == size[1] % 32 == 0
    assert boxes[0][1] <= FACE[1] and FACE[3] <= boxes[0][3] - split.LAP + split.SEAM[0]
    assert boxes[0][3] - boxes[1][1] >= split.LAP - 32
    assert split.split(np.broadcast_to(GROUND, (400, 300, 3)).copy(), GROUND) == []


def test_a_drawing_goes_back_where_everything_was():
    old = _flat(_figure())[1200:2300, 200:1300]
    drawn = _drawn(old, 5.)
    back = join.lay(old, drawn, GROUND)
    inside = np.s_[40:-40, 40:-40]
    assert np.abs(drawn - old)[inside].mean() > 9
    assert np.abs(back - old)[inside].mean() < 3


def test_a_picture_with_nothing_to_follow_stays():
    plain = np.full((200, 200, 3), 90, np.float32)
    assert np.array_equal(join.lay(plain, plain, GROUND), plain)


def test_the_parts_become_one_picture_in_its_own_colours(official, tmp_path):
    old = load(official / 'still.png')
    plan = steps.plan(official, official / 'still.png', tmp_path / 'work')
    assert [part['face'] for part in plan['parts']] == [True, False]
    with pytest.raises(EditError):
        steps.show(tmp_path / 'work', 1)            # the part above is not laid yet
    with pytest.raises(EditError):
        steps.show(tmp_path / 'work', 2)
    for part, (by, shift) in enumerate(((3., (8, 0, -8)), (-3., (-8, 4, 6)))):
        view = steps.show(tmp_path / 'work', part)
        picture = load(view['path'])
        assert picture.shape[1::-1] == (view['width'], view['height'])
        as_image(_drawn(picture, by, shift)).save(tmp_path / 'drawing.png')
        assert steps.lay(tmp_path / 'work', part, tmp_path / 'drawing.png')['left'] == 1 - part
    steps.finish(tmp_path / 'work', tmp_path / 'new.png')
    new = load(tmp_path / 'new.png')
    assert new.shape == old.shape
    figure = np.abs(old - GROUND).max(2) > 48
    assert np.abs(new - old)[figure].mean() < 5
    assert np.abs(new - GROUND).max(2)[~cv2.dilate(np.uint8(figure), np.ones((9, 9))).astype(bool)].max() <= 2
    # no step where the parts meet: what lies there is as near to the old picture as elsewhere
    top = plan['parts'][1]['box'][1]
    band = np.s_[top + split.SEAM[0]:top + split.SEAM[1], 400:1100]
    assert np.abs(new - old)[band].mean() < 5


def test_colours_go_back_and_new_lines_stay():
    old = np.full((300, 300, 3), (240, 214, 200), np.float32)
    old[:, 150:] = 60, 70, 120
    new = old + np.array([4, 0, -22], np.float32)
    old[99:103, 20:130] = 90, 50, 40            # a thick line, thinner in the drawing
    new[100:102, 20:130] = 120, 60, 40
    out = colours.own_colours(old, new, GROUND)
    assert np.abs(out[40:80, 40:110] - old[40:80, 40:110]).max() < 4
    assert np.abs(out[40:80, 190:260] - old[40:80, 190:260]).max() < 4
    assert out[100, 70].mean() < 100


def test_an_expression_is_carried_over_to_the_redrawn_head(official, tmp_path):
    old = load(official / 'still.png')
    new = old.copy()
    new[old.sum(2) < 120] += 40                      # finer, lighter lines
    as_image(new).save(tmp_path / 'new.png')
    closed = _figure(high=4, mouth=(40, 60, 190))
    look = Image.new('RGBA', SIZE)
    differs = np.abs(np.asarray(closed, np.int16) - np.asarray(_figure(), np.int16)).max(2) > 0
    look.paste(closed, (0, 0), Image.fromarray(np.uint8(differs) * 255))
    look.crop((560, 180, 940, 640)).save(tmp_path / 'look.png')
    report = steps.faces(official, official / 'still.png', tmp_path / 'new.png', {'01': tmp_path / 'look.png'},
                         (560, 180), tmp_path / 'faces')
    assert report == {'faces': ['00', '01']}
    own, shut = (np.asarray(Image.open(tmp_path / 'faces' / f'{n}.png'), np.float32) for n in ('00', '01'))
    assert own.shape == (*SIZE[::-1], 4)
    assert own[400, 750, 3] == 255 and own[1000, 750, 3] == 0
    assert np.abs(own[260:550, 610:890, :3] - new[260:550, 610:890]).max() <= 1
    assert np.abs(shut[526, 750, :3] - (40, 60, 190)).max() < 12
    assert np.abs(shut[415, 670, :3] - (250, 222, 205)).max() < 12     # the eye that shut is skin there
    assert np.abs(shut[480, 620:640, :3] - new[480, 620:640]).max() <= 1     # what the expression leaves is the new drawing


def test_what_lies_before_the_face_stays_in_every_expression(official, tmp_path):
    over = Image.new('L', SIZE)
    ImageDraw.Draw(over).rectangle((600, 500, 900, 560), fill=255)
    over.save(tmp_path / 'over.png')
    Image.new('RGBA', (80, 60), (0, 0, 0, 255)).save(tmp_path / 'look.png')
    still = official / 'still.png'
    steps.faces(official, still, still, {'01': tmp_path / 'look.png'}, (710, 480), tmp_path / 'faces', tmp_path / 'over.png')
    face = np.asarray(Image.open(tmp_path / 'faces/01.png'), np.float32)
    assert face[488, 750, :3].max() < 40
    assert np.abs(face[540, 750, :3] - load(still)[540, 750]).max() <= 1


def test_a_face_picture_is_clear_where_the_ground_shows(official):
    picture = cut(load(official / 'still.png'), (500, 150, 1000, 700))
    cover = np.zeros(picture.shape[:2], bool)
    cover[20:500, 20:480] = True
    alpha = np.asarray(faces.kept(picture, cover, GROUND))[..., 3]
    assert alpha[30, 30] == 0 and alpha[250, 250] == 255 and alpha[540, 250] == 0


def test_the_command_says_what_is_wrong(official, tmp_path, capsys):
    assert main(['redraw', 'plan', str(official), str(official / 'still.png'), '--out', str(tmp_path / 'work')]) == 0
    assert len(json.loads(capsys.readouterr().out)['parts']) == 2
    assert main(['redraw', 'show', str(tmp_path / 'work'), '7']) == 1
    assert 'no part 7' in json.loads(capsys.readouterr().out)['errors'][0]
    assert main(['redraw', 'show', str(tmp_path / 'nothing'), '0']) == 1
