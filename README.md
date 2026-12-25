# Spine Artist

Turns images of a character into a working Spine 4.2 portrait with expression and blink animations. A full-body
image, one image per expression and an eye-close image, from any image model or artist, become a new skeleton,
atlas and texture page. With a target, the portrait is placed like a game's own portrait and packed into its
bundles; the built-in target is a game's dialogue portraits with the animations `Idle_01`, `00`…`NN`, `99` and
`Eye_Close_01`.

## What it does

- Finds the target portrait by a character's name in any language the game has, and extracts its files.
- Mattes a `full.png` drawn on a background with a character segmentation model.
- Derives the layers from the images: the body, one feature patch per expression (eyes, brows, mouth and blush,
  one shape for all) and the eye-close patch; the rest of the face stays the body's.
- Builds hull meshes, a polygon-packed atlas and a Spine 4.2 skeleton with the target's animation names
  (`Idle_01`, `00`…`NN`, `99`, `Eye_Close_01`), plus the binary `.skel`.
- Puts the face where the target portrait's face is, at its size, so dialogue framing and emoticons keep working,
  and carries the target's halo over unchanged.
- Enlarges small images with waifu2x and cuts layers taller than a page into seamless pieces.
- Writes renders, a report (round trip, geometry, texture resolution against the target portrait, pixels that
  change between expressions) and a manifest with every input hash and decision.
- Packs a build into the target core's bundles (`mod`).

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/), Node.js (posing with the Spine runtime).
- [SpineSkeletonDataConverter](https://github.com/wang606/SpineSkeletonDataConverter) for the binary skeleton
  (`SPINE_ARTIST_CONVERTER`): a separate program that you download from its own page and Spine Artist only starts. None
  of its code is included or linked here, and its licence allows non-commercial use only.
- Optional: [waifu2x-ncnn-vulkan](https://github.com/nihui/waifu2x-ncnn-vulkan) (`SPINE_ARTIST_WAIFU2X`, with its
  `models-*` folders beside it).
- Optional, for a `full.png` on a background: the `matte` extra (`uv sync --extra matte`, onnxruntime) and a character
  segmentation model, [anime-seg](https://huggingface.co/skytnt/anime-seg) `isnetis.onnx` (`SPINE_ARTIST_MATTE`).
- For `target` and `mod`: the game folder, and a Python module that reads and writes the game's files, which the
  package does not bring. `SPINE_ARTIST_GAME_READER` names it (its interface: `target.py` and `mod.py`).

## Usage

```bash
uv sync
uv run spine-artist license --confirm
uv run spine-artist target <project> "<character or core>" --game <game folder>     # with a target
uv run spine-artist build <project>
uv run spine-artist mod <project>/build --out <project>/mod
```

To edit an existing portrait as one picture: `official <reference folder> <core> <out>` renders the official base pose,
its expressions and `still.png` (the base on a key colour the portrait does not show, the picture to edit), and
`slot-<n>.png`, each slot of the base pose alone and whole in draw order (listed as `layers` in `renders.json`), for
an editor that wants to know what a slot hides;
`adopt <out> <edited still> <project>` turns the edited still into `full.png`, `expressions/` and `eyeclose.png` (the
official faces laid back in, the official alpha where the edit kept the official pixels, the key's where it changed
them) for `build`. Because the face patches keep the official expression pixels, an edited face does not carry into
expressions. `--tint <mask> <table>` carries a new hair colour into them: a mask of the still's size with the hair
before the face, and a JSON file with 256 colours, the new one for each old lightness; given again, a later change of
colour goes on top. `--over <mask>` names what the
edit drew in front of the face or uncovered beside it (a raised hand, a cheek a hand no longer covers): every
expression shows it.
`--drawn NN:MM=<picture>`, once per expression, puts an expression drawn anew in the place of the official `NN`: a
picture of the still's size, transparent where the official expression `MM` it was drawn on shows (`00` is the base
pose). Every other expression stays; a new one holds still instead of breathing. In the blink a new `00` or `01` keeps
its brows and mouth and closes its eyes as the official portrait does; eyes drawn shut stay as they are.
`--one-face <scale> <x> <y>` is for a new portrait, whose face no official expression fits: every expression shows the
picture, and it does not blink. The values lay it so that its face is where the official one is, under the halo and where
the game expects it (a pixel p goes to scale * p + (x, y); `1 0 0` leaves it as it is). An inert bone `face_box` stands at
the centre of the face, as long as it is wide, for programs that look for a face slot to frame it.
A rig whose expressions all show its base pose (`oneFace` in `official`'s `renders.json`) is adopted this way too, with
`1 0 0`. One without a closed face (`99`) keeps its eyes open in the blink.
A second set of expressions (`S2_01` … with a blink of its own, `Eye_Close_S2_01`), which shows the figure another way (a
mask off, other clothes, a second person), stays: the edit shows in it wherever the set looks as the base pose does, the
official picture where it does not. A new portrait (`--one-face`) shows its one picture in this set too.

A project folder holds `full.png`, `expressions/01.png` … `NN.png`, `eyeclose.png` and an optional
`project.json` with the decisions. The controls, the renders to check and the images to ask for are described in
[skills/spine-artist/SKILL.md](skills/spine-artist/SKILL.md), the manual for AI agents and people alike.

This repository contains no game files. The target portrait used as reference is read from the game files.

## License

Copyright (C) 2026 z0000l

Spine Artist is licensed under the GNU General Public License, version 3 (the "GPLv3").

Spine Artist poses skeletons with the Spine Runtimes of Esoteric Software LLC (the "Spine Runtimes"), which are
licensed under the [Spine Runtimes License Agreement](https://esotericsoftware.com/spine-runtimes-license) and not
under the GPLv3. Use of the Spine Runtimes requires that each user hold a valid Spine license. Spine Artist
obtains the user's confirmation that such a license is held (`spine-artist license --confirm`) before it loads the
Spine Runtimes; without it, every step that poses a skeleton stops.

The holders of the copyright in the code of Spine Artist grant the following additional permission with
respect to that code.

> **Additional permission under GNU GPL version 3 section 7**
>
> If you modify this Program, or any covered work, by linking or combining it with the Spine Runtimes (or a modified version of that library), containing parts covered by the terms of the Spine Runtimes License Agreement, the licensors of this Program grant you additional permission to convey the resulting work. Corresponding Source for a non-source form of such a combination shall include the source code for the parts of the Spine Runtimes used as well as that of the covered work.

## Credits

| Project | Used for | Licence | Copyright holder or author |
|---|---|---|---|
| [Spine Runtimes](https://github.com/EsotericSoftware/spine-runtimes) 4.2.120 | posing; the only one included here (`src/spine_artist/vendor/`) | [Spine Runtimes License Agreement](https://esotericsoftware.com/spine-runtimes-license) | Copyright (c) 2013-2025, Esoteric Software LLC |
| [SpineSkeletonDataConverter](https://github.com/wang606/SpineSkeletonDataConverter) | the binary skeleton; you install it | PolyForm Noncommercial 1.0.0 (**non-commercial**) | wang606 |
| [waifu2x-ncnn-vulkan](https://github.com/nihui/waifu2x-ncnn-vulkan) | enlarging; optional, you install it | MIT | Copyright (c) 2019 nihui |
| [anime-seg](https://huggingface.co/skytnt/anime-seg) | the matte; optional, you download it | Apache-2.0 | SkyTNT |

The Python packages it installs ([NumPy](https://numpy.org/), [Pillow](https://python-pillow.org/) and the optional ones in
`pyproject.toml`) carry their own licences.
