"""Command line for drivers: propose the default controls, then build and read the instruments.

  python -m spine_artist propose <project of layers> [--write]
  python -m spine_artist build <project> [--out DIR] [--no-render] [--idle-frames N]
  python -m spine_artist target <project> <character or core> [--game DIR | --search] [--region global|japan]
  python -m spine_artist mod <build dir> [--bundles <the core's game bundles...>] --out DIR
  python -m spine_artist license [--confirm]
  python -m spine_artist official <reference folder> <core> <out dir>
  python -m spine_artist adopt <official dir> <edited still.png> <project> [--over mask.png] [--drawn NN:MM=face.png ...]
  python -m spine_artist posed-still <rig folder> <out dir> [--skeleton FILE] [--animation NAME] [--time SECONDS] [--like <still dir>]
  python -m spine_artist paint-back <rig folder> <still dir> <edited still.png> <out dir> [--no-fill] [--matte <mask.png>]
  python -m spine_artist unlit <rig folder> <still dir> <out.png>
  python -m spine_artist shade <rig folder> <still dir> <lays.json> <out dir> [--shown DIR]
  python -m spine_artist repose arms <rig folder> <still dir> --out DIR [--keep DIR]
  python -m spine_artist repose show <rig folder> <still dir> <limb> --out DIR [--keep DIR]
  python -m spine_artist repose worn <show dir> <masks dir>
  python -m spine_artist repose judge <rig folder> <still dir> <show dir> <drawing> <masks dir> --out DIR [--worn WORDS]
  python -m spine_artist repose count <judge dir> <drawing> <masks dir>
  python -m spine_artist repose put <rig folder> <still dir> <judge dir> <drawing> <masks dir> --out DIR [--worn WORDS] [--stiff WORDS] [--lifted]
  python -m spine_artist clothes look <rig folder> <still dir> --out DIR [--keep DIR]
  python -m spine_artist clothes show <rig folder> <still dir> <look dir> <masks dir> --out DIR [--headwear WORDS] [--held WORDS] [--worn WORDS]
  python -m spine_artist clothes judge <rig folder> <still dir> <show dir> <drawing> <masks dir> --out DIR [--headwear WORDS]
  python -m spine_artist clothes put <rig folder> <still dir> <judge dir> <drawing> <masks dir> --out DIR [--headwear WORDS]
  python -m spine_artist figure look <rig folder> <still dir> --out DIR [--keep DIR] [--hers SLOTS] [--not-hers SLOTS]
  python -m spine_artist figure stand <rig folder> <still dir> <show dir> <quick drawing> <masks dir> <joints.json> --out DIR [--keep DIR]
  python -m spine_artist figure hands <judge dir> <drawing> <masks dir> --out DIR
  python -m spine_artist figure laid <judge dir> <drawing> <masks dir> <hands dir> <number> <close-up> <its masks dir> --out DIR
  python -m spine_artist redraw plan <official dir> <picture> --out DIR
  python -m spine_artist redraw show <plan dir> <part>
  python -m spine_artist redraw lay <plan dir> <part> <drawing>
  python -m spine_artist redraw finish <plan dir> <out.png>
  python -m spine_artist redraw faces <official dir> <picture> <redrawn picture> --out DIR [--look NN=PICTURE ...] [--at X Y] [--over mask.png]

A step that stops prints {"errors": [...]} and exits 1 (`target` with several matches: 2).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import project as proj, runtime
from .atlas import PackError
from .atlasfile import AtlasError
from .build import BuildError, build
from .derive import DeriveError
from .instruments import InstrumentError

# what stops a step with a message for the driver; anything else is a bug and keeps its traceback
STOPS = (proj.ProjectError, DeriveError, PackError, AtlasError, InstrumentError,
         runtime.RuntimeUnavailable, FileNotFoundError)


def _drawn_face(value: str) -> tuple[str, tuple[Path, str]]:
    """`NN:MM=PICTURE` as `edit.adopt` takes it: (NN, (picture, MM))."""
    numbers, _, picture = value.partition('=')
    number, _, of = numbers.partition(':')
    if not (number and of and picture):
        raise argparse.ArgumentTypeError(f'{value!r} is not NN:MM=PICTURE')
    return number, (Path(picture), of)


def _look(value: str) -> tuple[str, Path]:
    """`NN=PICTURE`: an expression's number and what it shows over the picture."""
    number, _, picture = value.partition('=')
    if not (len(number) == 2 and number.isdecimal() and number.isascii() and picture):
        raise argparse.ArgumentTypeError(f'{value!r} is not NN=PICTURE')
    return number, Path(picture)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='spine_artist')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('propose', help='fill missing decisions with defaults')
    p.add_argument('project', type=Path)
    p.add_argument('--write', action='store_true', help='save the proposals into project.json')
    b = sub.add_parser('build', help='build the skeleton, atlas, instruments and manifest')
    b.add_argument('project', type=Path)
    b.add_argument('--out', type=Path)
    b.add_argument('--no-render', action='store_true')
    b.add_argument('--idle-frames', type=int, default=8)
    b.add_argument('--blink-frames', type=int, default=3)
    lic = sub.add_parser('license', help='show the Spine license notice; --confirm that you hold a Spine license')
    lic.add_argument('--confirm', action='store_true')
    t = sub.add_parser('target', help="make a game portrait the target: find it, extract its files, set project.json")
    t.add_argument('project', type=Path)
    t.add_argument('query', help='a character name in any language, a skin included, or a core (example_spr)')
    t.add_argument('--game', type=Path, help='the game folder')
    t.add_argument('--search', action='store_true', help='search the usual install places (the user allows it)')
    t.add_argument('--region', default='global', choices=('global', 'japan'),
                   help='the edition of the game, handed to the reader')
    m = sub.add_parser('mod', help="pack a build into the target core's bundles")
    m.add_argument('build', type=Path)
    m.add_argument('--bundles', type=Path, nargs='+', help="default: the bundles `target` recorded")
    m.add_argument('--out', type=Path, required=True)
    o = sub.add_parser('official', help='render the official base pose, expressions and the still to edit')
    o.add_argument('reference', type=Path)
    o.add_argument('core')
    o.add_argument('out', type=Path)
    d = sub.add_parser('adopt', help='make full.png, expressions and eyeclose.png from an edited still')
    d.add_argument('official', type=Path)
    d.add_argument('edited', type=Path)
    d.add_argument('project', type=Path)
    d.add_argument('--over', type=Path, help='a mask of what the edit drew in front of the face or uncovered beside it: '
                                             'every expression shows it')
    d.add_argument('--drawn', type=_drawn_face, action='append', default=[], metavar='NN:MM=PICTURE',
                   help='expression NN drawn anew on expression MM (00: the base pose): a picture of the still\'s size, '
                        'transparent where MM shows')
    d.add_argument('--tint', type=Path, nargs=2, action='append', default=[], metavar=('MASK', 'TABLE'),
                   help='hair before the face that only changed its colour: how much of each pixel, and a JSON file of 256 '
                        'colours by the old lightness; every expression takes them. Again for each later change')
    d.add_argument('--one-face', type=float, nargs=3, metavar=('SCALE', 'X', 'Y'),
                   help='the edit is a new portrait with a face of its own: every expression shows it, without a blink. '
                        'The values lay it with that face where the official one is (1 0 0: as it is)')
    ls = sub.add_parser('posed-still', help="render one pose of a rigged skeleton (for example a whole room scene) as the still to edit")
    ls.add_argument('folder', type=Path, help='the rig folder: its skeleton, atlas and page images')
    ls.add_argument('out', type=Path)
    ls.add_argument('--skeleton', help='the skeleton file in the folder (default: the only one with an atlas)')
    ls.add_argument('--animation', help='the animation to pose (default: the idle)')
    ls.add_argument('--time', type=float, default=0., help='seconds into the animation')
    ls.add_argument('--like', type=Path, help='another posed-still output folder: the scene is seen as that still shows it')
    lp = sub.add_parser('paint-back', help="carry an edited posed still's colours back into the atlas pages")
    lp.add_argument('folder', type=Path)
    lp.add_argument('still', type=Path, help="the posed-still output folder")
    lp.add_argument('edited', type=Path)
    lp.add_argument('out', type=Path)
    lp.add_argument('--no-fill', action='store_true', help="do not grow colours over texels the pose did not show")
    lp.add_argument('--matte', type=Path, help="the figure in the edited picture (white, the still's size): parts are cleared outside it")
    ul = sub.add_parser('unlit', help="a posed still without what only lights the scene")
    sh = sub.add_parser('shade', help="soft colour on the rig's own pages, where pictures of the still say (see shade.py)")
    for command in (ul, sh):
        command.add_argument('folder', type=Path)
        command.add_argument('still', type=Path, help="the posed-still output folder")
    sh.add_argument('plan', type=Path, help='the lays, a JSON file with its pictures beside it')
    ul.add_argument('out', type=Path)
    sh.add_argument('out', type=Path)
    sh.add_argument('--shown', type=Path, help='where the still of the new rig is written, as posed-still does')
    pt = sub.add_parser('parts', help="the figure's parts as the rig splits them, with what the still shows of each")
    pt.add_argument('folder', type=Path)
    pt.add_argument('still', type=Path, help="the posed-still output folder")
    pt.add_argument('out', type=Path, help='where parts.json and the masks are written')
    rp = sub.add_parser('repose', help="a new pose of one arm or leg of a posed still, step by step (see repose/steps.py)")
    steps = rp.add_subparsers(dest='step', required=True)
    wo = steps.add_parser('worn', help='whether the old limb is bare skin, by the masks of the plain scene')
    wo.add_argument('shown', type=Path, help="the folder `show` wrote")
    wo.add_argument('masks', type=Path, help="a folder with the segmenter's masks of its plain.png, <word>.png each")
    co = steps.add_parser('count', help='whether a large drawing kept the limb of the small one, and how many fingers each shows')
    co.add_argument('judged', type=Path, help="the folder `judge` wrote")
    co.add_argument('drawing', type=Path)
    co.add_argument('masks', type=Path, help="a folder with the segmenter's masks of the drawing, <word>.png each")
    for name, text in (('arms', 'the arms the still shows, each with a line round it, to be told apart by'),
                       ('show', 'the pictures a model draws the new pose from'),
                       ('judge', 'whether a small drawing is worth drawing large, and what the large one is made from'),
                       ('put', 'take the large drawing apart, bind it to the rig and check every moment')):
        st = steps.add_parser(name, help=text)
        st.add_argument('folder', type=Path)
        st.add_argument('still', type=Path, help="the posed-still output folder")
        if name == 'show':
            st.add_argument('limb', help="left, right (the side of the picture an arm is on), arm_L, arm_R, leg_L or leg_R")
        elif name != 'arms':
            st.add_argument('before', type=Path, help="the folder the step before wrote")
            st.add_argument('drawing', type=Path, help='the picture the model drew')
            st.add_argument('masks', type=Path, help="a folder with the segmenter's masks of the drawing, <word>.png each")
            st.add_argument('--worn', default='', help='what the limb wears, comma separated: words the masks are named by')
        if name == 'put':
            st.add_argument('--stiff', default='', help='what the end of the limb holds, comma separated: it never bends')
            st.add_argument('--lifted', action='store_true', help='the new limb lies on nothing of the room, though its shadow meets it')
        st.add_argument('--out', type=Path, required=True)
        st.add_argument('--keep', type=Path, help="a folder to keep the rig's composed scene in")
    for cmd, text in (('clothes', "another outfit on a posed still, step by step (see repose/dressing.py)"),
                      ('figure', "a new pose in another outfit on a posed still, step by step (see repose/whole.py)")):
        steps = sub.add_parser(cmd, help=text).add_subparsers(dest='step', required=True)
        for name, text in (('look', 'the figure, for the eye and the segmenter that tell what she wears and holds'),
                           ('show', 'the pictures a model draws her from'),
                           ('judge', 'whether a small drawing is worth drawing large, and what the large one is made from'),
                           ('put', 'take the large drawing apart, bind it to the rig and check every moment')):
            st = steps.add_parser(name, help=text)
            st.add_argument('folder', type=Path)
            st.add_argument('still', type=Path, help="the posed-still output folder")
            if name != 'look':
                st.add_argument('before', type=Path, help="the folder the step before wrote")
                if name != 'show':
                    st.add_argument('drawing', type=Path, help='the picture the model drew')
                st.add_argument('masks', type=Path, help="a folder with the segmenter's masks of the picture, <word>.png each")
                if cmd == 'clothes' or name == 'show':
                    st.add_argument('--headwear', default='', help='what she wears on her head there, comma separated')
            if name == 'show':
                st.add_argument('--held', default='', help='what she holds, comma separated' + ': it stays' * (cmd == 'clothes'))
                st.add_argument('--worn', default='', help='what else she wears, comma separated')
            if name in ('show', 'judge'):
                st.add_argument('--joints', type=Path, help='her 17 joints in the picture, a JSON list of x, y and how sure each is')
            if name == 'show':
                st.add_argument('--room', type=Path, help='the folder `room` wrote: the room, whole where she hid it')
            if name == 'show':
                st.add_argument('--view', type=float, nargs=4, metavar=('LEFT', 'RIGHT', 'BOTTOM', 'TOP'),
                                help="what the camera shows, in the rig's own units: nothing is drawn for what lies beyond")
            if cmd == 'figure' and name == 'show':
                st.add_argument('--built', type=Path, help="her measures in a portrait, a JSON object")
            if cmd == 'figure' and name == 'look':
                st.add_argument('--hers', default='', help='slots that are hers, comma separated, where the rig does not tell')
                st.add_argument('--not-hers', default='', help='slots that are none of hers, comma separated')
            if cmd == 'figure' and name == 'judge':
                st.add_argument('--crossed', action='store_true', help='one of her legs is laid over the other')
            st.add_argument('--out', type=Path, required=True)
            st.add_argument('--keep', type=Path, help="a folder to keep the rig's composed scene in")
        if cmd == 'figure':
            st = steps.add_parser('stand', help='what `show` wrote with her limbs too, as a quick drawing has them and as long as she is built')
            st.add_argument('folder', type=Path)
            st.add_argument('still', type=Path, help="the posed-still output folder")
            st.add_argument('before', type=Path, help="the folder `show` wrote")
            st.add_argument('drawing', type=Path, help='the picture the model drew from pose/start.png there')
            st.add_argument('masks', type=Path, help="a folder with the segmenter's masks of it: arm.png and leg.png")
            st.add_argument('joints', type=Path, help='her 17 joints in it, a JSON list of x, y and how sure each is')
            st.add_argument('--out', type=Path, required=True)
            st.add_argument('--keep', type=Path, help="a folder to keep the rig's composed scene in")
        ro = steps.add_parser('room', help='the room finished where she and her old things hid it, from a drawing of it without her')
        ro.add_argument('folder', type=Path)
        ro.add_argument('still', type=Path, help="the posed-still output folder")
        ro.add_argument('before', type=Path, help="the folder `show` wrote")
        ro.add_argument('drawing', type=Path, help='the picture the model drew from room/start.png there')
        ro.add_argument('--out', type=Path, required=True)
        ro.add_argument('--keep', type=Path, help="a folder to keep the rig's composed scene in")
        fa = steps.add_parser('shadow', help='her old shadow, painted into the room: `room` finishes the room without it as well')
        fa.add_argument('folder', type=Path)
        fa.add_argument('still', type=Path, help="the posed-still output folder")
        fa.add_argument('before', type=Path, help="the folder `show` wrote")
        fa.add_argument('mask', type=Path, help="where the segmenter saw a shadow on the floor in start.png there")
        fa.add_argument('--keep', type=Path, help="a folder to keep the rig's composed scene in")
        if cmd == 'figure':
            co = steps.add_parser('count', help='what is odd about the hands of a large drawing')
            co.add_argument('judged', type=Path, help="the folder `judge` wrote")
            co.add_argument('drawing', type=Path)
            co.add_argument('masks', type=Path, help="a folder with the segmenter's masks of the drawing, <word>.png each")
            for name, text in (('hands', 'the close-ups in which the hands of a large drawing that have a finger too many are drawn once more'),
                               ('laid', 'a close-up of a hand laid into the large drawing, when it fits there')):
                st = steps.add_parser(name, help=text)
                st.add_argument('judged', type=Path, help="the folder `judge` wrote")
                st.add_argument('drawing', type=Path, help='the large drawing, or the drawing.png that `laid` wrote for another hand')
                st.add_argument('masks', type=Path, help="a folder with the segmenter's masks of the drawing, <word>.png each")
                if name == 'laid':
                    st.add_argument('asked', type=Path, help="the folder `hands` wrote")
                    st.add_argument('number', type=int, help='which of its hands')
                    st.add_argument('made', type=Path, help='the close-up the model drew of it')
                    st.add_argument('seen', type=Path, help="a folder with the segmenter's masks of the close-up: hand.png and finger.png")
                st.add_argument('--out', type=Path, required=True)
    rd = sub.add_parser('redraw', help='a finer drawing of the whole portrait, step by step (see redraw/steps.py)')
    steps = rd.add_subparsers(dest='step', required=True)
    st = steps.add_parser('plan', help='the parts of the picture, from the top down')
    st.add_argument('official', type=Path)
    st.add_argument('picture', type=Path)
    st.add_argument('--out', type=Path, required=True)
    for name, text in (('show', 'the picture a model draws a part from'), ('lay', 'the drawing back in place and joined')):
        st = steps.add_parser(name, help=text)
        st.add_argument('folder', type=Path, help='the folder `plan` wrote')
        st.add_argument('part', type=int)
        if name == 'lay':
            st.add_argument('drawing', type=Path)
    st = steps.add_parser('finish', help='the whole picture, in its old colours')
    st.add_argument('folder', type=Path, help='the folder `plan` wrote')
    st.add_argument('out', type=Path)
    st = steps.add_parser('faces', help='every expression on the redrawn head')
    st.add_argument('official', type=Path)
    st.add_argument('before', type=Path)
    st.add_argument('after', type=Path)
    st.add_argument('--look', type=_look, action='append', default=[], metavar='NN=PICTURE')
    st.add_argument('--at', type=int, nargs=2, default=(0, 0), metavar=('X', 'Y'), help="the looks' left top corner")
    st.add_argument('--over', type=Path, help='a mask of what the picture shows in front of the face (white: yes)')
    st.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'redraw':
        from .edit import EditError
        from .redraw import steps as redraw
        try:
            if a.step == 'plan':
                report = redraw.plan(a.official, a.picture, a.out)
            elif a.step == 'show':
                report = redraw.show(a.folder, a.part)
            elif a.step == 'lay':
                report = redraw.lay(a.folder, a.part, a.drawing)
            elif a.step == 'finish':
                report = redraw.finish(a.folder, a.out)
            else:
                report = redraw.faces(a.official, a.before, a.after, dict(a.look), tuple(a.at), a.out, a.over)
        except (EditError, OSError, ValueError, *STOPS) as e:
            print(json.dumps({'errors': [str(e)]}, indent=1))
            return 1
        print(json.dumps(report))
        return 0
    if a.cmd in ('unlit', 'shade'):
        from .edit import EditError
        from .pose import PoseError
        from .shade import shade, unlit
        try:
            print(json.dumps(unlit(a.folder, a.still, a.out) if a.cmd == 'unlit' else
                             shade(a.folder, a.still, a.plan, a.out, a.shown)))
        except (EditError, PoseError, OSError, ValueError) as e:
            print(json.dumps({'errors': [str(e)]}, indent=1))
            return 1
        return 0
    if a.cmd == 'parts':
        from .edit import EditError
        from .pose import PoseError, parts_table
        try:
            table = parts_table(a.folder, a.still, a.out)
            print(json.dumps({'parts': len(table['parts']), 'path': str(a.out / 'parts.json')}))
        except (EditError, PoseError, ValueError) as e:
            print(json.dumps({'errors': [str(e)]}, indent=1))
            return 1
        return 0
    if a.cmd == 'repose':
        from .edit import EditError
        from .pose import PoseError
        from .repose import steps as repose
        words = {k: [w for w in getattr(a, k, '').split(',') if w] for k in ('worn', 'stiff')}
        try:
            if a.step == 'arms':
                report = repose.arms(a.folder, a.still, a.out, a.keep)
            elif a.step == 'show':
                report = repose.show(a.folder, a.still, a.limb, a.out, a.keep)
            elif a.step == 'worn':
                report = repose.worn(a.shown, a.masks)
            elif a.step == 'count':
                report = repose.count(a.judged, a.drawing, a.masks)
            elif a.step == 'judge':
                report = repose.judge(a.folder, a.still, a.before, a.drawing, a.masks, a.out, words['worn'], a.keep)
            else:
                report = repose.put(a.folder, a.still, a.before, a.drawing, a.masks, a.out, words['worn'], words['stiff'],
                                    not a.lifted, a.keep)
        except (EditError, PoseError, ValueError, *STOPS) as e:
            print(json.dumps({'errors': [str(e)]}, indent=1))
            return 1
        print(json.dumps(report))
        return 0
    if a.cmd in ('clothes', 'figure'):
        from .edit import EditError
        from .pose import PoseError
        from .repose import dressing, whole
        told = [[w.strip() for w in getattr(a, k, '').split(',') if w.strip()] for k in ('headwear', 'held', 'worn')]
        way = dressing if a.cmd == 'clothes' else whole
        try:
            if a.step == 'look':
                said = [[w.strip() for w in getattr(a, k, '').split(',') if w.strip()] for k in ('hers', 'not_hers')]
                report = dressing.look(a.folder, a.still, a.out, a.keep, *said)
            elif a.step == 'room':
                report = dressing.room(a.folder, a.still, a.before, a.drawing, a.out, a.keep)
            elif a.step == 'stand':
                report = whole.stand(a.folder, a.still, a.before, a.drawing, a.masks, a.joints, a.out, a.keep)
            elif a.step == 'shadow':
                report = dressing.shadow(a.folder, a.still, a.before, a.mask, a.keep)
            elif a.step == 'count':
                report = whole.count(a.judged, a.drawing, a.masks)
            elif a.step == 'hands':
                report = whole.hands(a.judged, a.drawing, a.masks, a.out)
            elif a.step == 'laid':
                report = whole.laid(a.judged, a.drawing, a.masks, a.asked, a.number, a.made, a.seen, a.out)
            elif a.step == 'show':
                measures = getattr(a, 'built', None)  # (only `figure show` takes them)
                built = {'built': json.loads(measures.read_text(encoding='utf-8'))} if measures else {}
                report = way.show(a.folder, a.still, a.before, a.masks, a.out, *told, a.keep, a.joints, a.view, a.room,
                                  **built)
            else:
                given = a.folder, a.still, a.before, a.drawing, a.masks, a.out
                if way is whole:
                    report = whole.judge(*given, a.keep, a.joints, a.crossed) if a.step == 'judge' else whole.put(*given, a.keep)
                else:
                    given = *given, told[0] or dressing.outfit.HATS, a.keep
                    report = dressing.judge(*given, a.joints) if a.step == 'judge' else dressing.put(*given)
        except (EditError, PoseError, ValueError, *STOPS) as e:
            print(json.dumps({'errors': [str(e)]}, indent=1))
            return 1
        print(json.dumps(report))
        return 0
    if a.cmd in ('official', 'adopt', 'posed-still', 'paint-back'):
        from .edit import EditError, adopt, paint_back, posed_still, official
        try:
            if a.cmd == 'official':
                result = official(a.reference, a.core, a.out)
            elif a.cmd == 'posed-still':
                result = posed_still(a.folder, a.out, a.animation, a.time, a.skeleton, a.like)
            elif a.cmd == 'paint-back':
                result = paint_back(a.folder, a.still, a.edited, a.out, fill=not a.no_fill, matte=a.matte)
            else:
                result = adopt(a.official, a.edited, a.project, a.over, dict(a.drawn), a.tint, a.one_face)
        except (EditError, *STOPS) as e:
            print(json.dumps({'errors': [str(e)]}, indent=1))
            return 1
        print(json.dumps(result, indent=1))
        return 0
    if a.cmd == 'license':
        print(runtime.NOTICE)
        if a.confirm:
            print(f'Confirmed: {runtime.confirm()}')
        elif not runtime.confirmed():
            print('Not confirmed. Confirm that you hold a Spine license: python -m spine_artist license --confirm')
        return 0
    if a.cmd == 'target':
        from .target import Ambiguous, TargetError, resolve
        try:
            print(json.dumps(resolve(a.project, a.query, game=a.game, search=a.search, region=a.region),
                             indent=1, ensure_ascii=False))
        except Ambiguous as e:
            print(json.dumps({'errors': [str(e)], 'candidates': e.candidates}, indent=1, ensure_ascii=False))
            return 2
        except TargetError as e:
            print(json.dumps({'errors': [str(e)]}, indent=1, ensure_ascii=False))
            return 1
        return 0
    if a.cmd == 'mod':
        from .mod import ModError, pack_mod, target_bundles
        from .target import TargetError
        try:
            bundles = a.bundles or target_bundles(a.build)
            print(json.dumps(pack_mod(a.build, bundles, a.out), indent=1))
        except (ModError, TargetError, FileNotFoundError) as e:
            print(json.dumps({'errors': [str(e)]}, indent=1))
            return 1
        return 0
    if a.cmd == 'propose':
        try:
            data = proj.propose(a.project, proj.load(a.project))
        except STOPS as e:
            print(json.dumps({'errors': [str(e)]}, indent=1, ensure_ascii=False))
            return 1
        errors = proj.validate(a.project, data)
        if a.write:
            proj.save(a.project, data)
        print(json.dumps({'controls': data, 'errors': errors}, indent=1, ensure_ascii=False))
        return 1 if errors else 0
    try:
        report = build(a.project, a.out, render=not a.no_render, idle_frames=a.idle_frames,
                       blink_frames=a.blink_frames)
    except BuildError as e:
        print(json.dumps({'errors': e.errors}, indent=1, ensure_ascii=False))
        return 1
    except STOPS as e:
        print(json.dumps({'errors': [str(e)]}, indent=1, ensure_ascii=False))
        return 1
    summary ={'warnings': report['warnings'], 'pack': report['pack']}
    if 'instruments' in report:
        summary['round_trip'] = report['instruments']['round_trip']
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
