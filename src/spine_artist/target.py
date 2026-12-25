"""The built-in target, a game's dialogue portraits with the animations Idle_01, 00..NN, 99 and Eye_Close_01: find
the game, the character's portrait core and its files.

`spine-artist target <project> <character>` reads the game through a game reader, read only: the
install folder (given, or searched in the usual install places when the user allows it), the portrait cores
it holds and the character names in every language the game has. The query is a name in any of them, a skin
included ("Example", "Exemple (nuit)"), or a core (`example_spr`). One match writes the core's skeleton, atlas and pages
into the project's reference folder, with `target.json` (the game folder and the core's bundles, which `mod`
packs into), and sets `name` and `target` in project.json; several matches are listed for the driver to pick.

The package brings no reader: SPINE_ARTIST_GAME_READER names an importable module of yours, which provides:

- `find_game_dirs(region)`: the game folders found in the usual places, the likeliest first;
- `open_game(game_dir, region)`: None when the folder holds no game resources, else an object with
  - `portraits()`: every installed portrait core as {"core", "key", "names": {language: name}, "aliases": [name],
    "bundles": [path]}; `key` is None and `names` empty for a core without a character,
  - `files(core)`: {file name: bytes} of one core's skeleton, atlas and pages, in the game's own spelling.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from . import project as proj, reader

REGIONS = ('global', 'japan')
TARGET_FILE = 'target.json'


class TargetError(ValueError):
    pass


class Ambiguous(TargetError):
    def __init__(self, query: str, candidates: list[dict]):
        super().__init__(f'{len(candidates)} portraits match {query!r}: run again with one core')
        self.candidates = candidates


def load_reader():
    return reader.load(('find_game_dirs', 'open_game'), TargetError)


def find_game(source, game: Path | None, search: bool, region: str) -> Path:
    """The game folder: the one given, else the first install found when searching is allowed."""
    if game is not None:
        game = Path(game).expanduser()
        if not game.is_dir():
            raise TargetError(f'no game folder at {game}')
        return game
    if not search:
        raise TargetError('give the game folder (--game DIR), or allow a search of the usual install places '
                          '(--search)')
    found = source.find_game_dirs(region)
    if not found:
        raise TargetError(f'no {region} install found in the usual places: give the game folder (--game DIR)')
    return Path(found[0])


def _norm(text: str) -> str:
    """Case, spaces, bracket and separator forms folded, so names match however they are typed."""
    # full-width brackets and commas, the ideographic comma and the middle dots of Chinese and Japanese names
    text = text.casefold().replace('\uff08', '(').replace('\uff09', ')')
    return re.sub(r'[\s,\uff0c\u3001\u00b7\u30fb_\-]+', '', text)


def match(query: str, entries: list[dict]) -> list[dict]:
    """Entries named exactly by the query (core, key or any name), else those whose names contain it."""
    q = _norm(query)
    if not q:
        return []
    def words(e):
        return [e['core'], e['core'].removesuffix('_spr'), e['key'] or '', *e['names'].values(), *e['aliases']]
    exact = [e for e in entries if q in {_norm(w) for w in words(e) if w}]
    if exact:
        return exact
    return [e for e in entries if any(q in _norm(w) for w in words(e) if w)]


def resolve(folder: Path, query: str, *, game: Path | None = None, search: bool = False,
            region: str = 'global', source=None) -> dict:
    """Make the query's portrait the project's target; raises Ambiguous with the candidates when several match."""
    if region not in REGIONS:
        raise TargetError(f'region must be one of {REGIONS}')
    folder = Path(folder)
    source = source or load_reader()
    game_dir = find_game(source, game, search, region)
    opened = source.open_game(game_dir, region)
    if opened is None:
        raise TargetError(f'{game_dir} holds no game resources')
    entries = sorted(opened.portraits(), key=lambda e: e['core'])
    found = match(query, entries)
    if not found:
        raise TargetError(f'no portrait matches {query!r} in {game_dir}')
    if len(found) > 1:
        raise Ambiguous(query, [{k: e[k] for k in ('core', 'names')} for e in found])
    entry = found[0]
    files = opened.files(entry['core'])
    skel = next((n for n in files if n.lower() == f'{entry["core"].lower()}.skel'), None)
    if skel is None or not any(n.lower().endswith('.atlas') for n in files):
        raise TargetError(f'{entry["core"]}: the skeleton or the atlas is missing in the game files')
    core = skel[:-len('.skel')]                     # the game's own spelling, which the bundles use
    reference = folder / 'reference' / core
    reference.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (reference / Path(name).name).write_bytes(data)
    record = {'core': core, 'names': entry['names'], 'game': str(game_dir), 'region': region,
              'bundles': entry['bundles'],
              'files': {Path(n).name: hashlib.sha256(d).hexdigest() for n, d in sorted(files.items())}}
    (reference / TARGET_FILE).write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n', encoding='utf-8',
                                         newline='\n')
    path = folder / 'project.json'
    data = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {'format': proj.FORMAT}
    target = {**(data.get('target') or {}), 'core': core, 'reference': f'reference/{core}'}
    target.setdefault('fit', 'face')
    data.update(name=core, target=target)
    proj.save(folder, data)
    return {'core': core, 'names': entry['names'], 'reference': str(reference), 'bundles': len(entry['bundles'])}


def bundles_of(reference: Path) -> list[Path]:
    """The core's bundles recorded by `target`, for `mod`."""
    path = Path(reference) / TARGET_FILE
    if not path.is_file():
        raise TargetError(f'{path} is missing: run `spine-artist target`, or pass --bundles')
    return [Path(p) for p in json.loads(path.read_text(encoding='utf-8'))['bundles']]
