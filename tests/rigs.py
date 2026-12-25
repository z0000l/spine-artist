"""A small made-up scene for the tests that pose one: what each slot paints on the whole scene, and the rig made of that.

World units are texels, and the scene is painted with y down."""
import json

import numpy as np
from PIL import Image, ImageDraw

INK, SKIN, SLEEVE, HAIR = (60, 40, 50), (250, 225, 210), (70, 90, 170), (235, 190, 90)
WIDTH, HEIGHT = 700, 520


def capsules(size, strokes, ink=INK, line=3):
    """Thick lines with round ends, one body with an outline round it: (points, radius, colour) each."""
    k = 3
    picture = Image.new('RGBA', (size[0] * k, size[1] * k), (0, 0, 0, 0))
    draw = ImageDraw.Draw(picture)
    for grow, only in ((line, ink), (0, None)):
        for points, radius, colour in strokes:
            r = (radius + grow) * k
            path = [(x * k, y * k) for x, y in points]
            draw.line(path, fill=(only or colour) + (255,), width=round(2 * r))
            for x, y in path:
                draw.ellipse((x - r, y - r, x + r, y + r), fill=(only or colour) + (255,))
    return picture.resize(size, Image.LANCZOS)


# what each slot paints on the whole scene (y down), and the bone it hangs on
def paint():
    whole = (WIDTH, HEIGHT)

    def boxes(*rows):
        picture = Image.new('RGBA', whole, (0, 0, 0, 0))
        for box, colour in rows:
            ImageDraw.Draw(picture).rectangle(box, fill=colour)
        return picture

    hand = capsules(whole, [([(190, 420), (230, 420)], 20, SKIN)])
    arm = capsules(whole, [([(285, 260), (260, 410), (235, 418)], 26, SLEEVE)])
    # what the old arm casts on the desk: its own shape, a little lower
    lies = np.maximum(np.asarray(hand)[..., 3], np.asarray(arm)[..., 3])
    lies = np.roll(lies, (16, 6), (0, 1))
    lies[:400] = 0
    shadow = Image.fromarray(np.dstack([np.full(lies.shape + (3,), (30, 20, 30), np.uint8), lies // 3]))
    return [
        ('Wall', 'root', boxes(((0, 0, WIDTH, HEIGHT), (150, 175, 200, 255)))),
        ('Desk', 'root', boxes(((0, 400, WIDTH, HEIGHT), (170, 130, 100, 255)))),
        ('Desk_shadow', 'root', shadow),
        ('L_UpperArm', 'L_UpperArm', capsules(whole, [([(420, 270), (470, 400)], 26, SLEEVE)])),
        ('Body', 'hip', capsules(whole, [([(350, 270), (350, 480)], 62, (245, 245, 250))])),
        ('Neck', 'hip', capsules(whole, [([(350, 180), (350, 220)], 18, SKIN)])),
        ('R_Hand', 'R_Hand', hand),
        ('R_UpperArm', 'R_UpperArm', arm),
        ('Face', 'head', capsules(whole, [([(350, 130), (350, 140)], 58, SKIN)])),
        ('Hair_front', 'hair', capsules(whole, [([(282, 80), (276, 285)], 14, HAIR)])),
    ]


JOINTS = {'root': (0, 0), 'hip': (350, 470), 'head': (350, 200), 'hair': (285, 80), 'L_UpperArm': (420, 270),
          'R_UpperArm': (285, 260), 'R_Hand': (250, 415)}
PARENTS = {'hip': 'root', 'head': 'hip', 'hair': 'head', 'L_UpperArm': 'hip', 'R_UpperArm': 'hip', 'R_Hand': 'R_UpperArm'}


def build(root, rows):
    """Writes the rig that shows `rows` (`paint`) as ``reference`` below `root`."""
    folder = root / 'reference'
    folder.mkdir()
    page, atlas = Image.new('RGBA', (2048, 2048)), ['rig.png', 'size: 2048,2048', 'filter: Linear,Linear', 'pma: false']
    x = y = row = 0
    slots, skin = [], {}
    up = {name: (jx, HEIGHT - jy) for name, (jx, jy) in JOINTS.items()} | {'root': (0, 0)}
    for name, bone, picture in rows:
        left, top, right, bottom = picture.getbbox()
        w, h = right - left, bottom - top
        if x + w + 4 > 2048:
            x, y, row = 0, y + row + 4, 0
        page.paste(picture.crop((left, top, right, bottom)), (x + 2, y + 2))
        atlas += [name, f'bounds: {x + 2},{y + 2},{w},{h}']
        x, row = x + w + 4, max(row, h)
        skin[name] = {name: {'x': (left + right) / 2 - up[bone][0], 'y': HEIGHT - (top + bottom) / 2 - up[bone][1],
                             'width': w, 'height': h}}
        slots.append({'name': name, 'bone': bone, 'attachment': name})
        if name == 'Desk_shadow':       # it lies on the desk and follows the hand a little
            corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
            tied = [(cx - up[b][0], HEIGHT - cy - up[b][1], w_) for cx, cy in corners for b, w_ in (('root', .6), ('R_Hand', .4))]
            ids = [list(JOINTS).index(b) for _ in corners for b in ('root', 'R_Hand')]
            flat = [v for n in range(4) for v in [2] + [x_ for k in (2 * n, 2 * n + 1) for x_ in (ids[k], *tied[k])]]
            skin[name] = {name: {'type': 'mesh', 'uvs': [0, 1, 1, 1, 1, 0, 0, 0], 'triangles': [0, 1, 2, 2, 3, 0],
                                 'vertices': flat, 'hull': 4, 'width': w, 'height': h}}
    page.save(folder / 'rig.png')
    (folder / 'rig.atlas').write_text('\n'.join(atlas) + '\n')
    bones = [{'name': 'root'}] + [{'name': n, 'parent': p, 'x': up[n][0] - up[p][0], 'y': up[n][1] - up[p][1]}
                                  for n, p in PARENTS.items()]
    turn = lambda *values: {'rotate': [{'time': t, 'value': v} for t, v in enumerate(values)]}
    skeleton = {
        'skeleton': {'spine': '4.2.33', 'width': WIDTH, 'height': HEIGHT}, 'bones': bones, 'slots': slots,
        'skins': [{'name': 'default', 'attachments': skin}],
        'animations': {'Idle_01': {'bones': {'hip': turn(0, 1, 0), 'R_Hand': turn(0, 3, 0)}},
                       'Talk_01_M': {'bones': {'head': turn(0, 4, 0), 'hair': turn(0, 12, 0)}}}}
    (folder / 'rig.json').write_text(json.dumps(skeleton))
