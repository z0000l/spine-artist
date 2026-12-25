"""The game reader behind `target` and `mod`: the module SPINE_ARTIST_GAME_READER names. None is part of the package."""
from __future__ import annotations

import importlib
import os

ENV = 'SPINE_ARTIST_GAME_READER'


def load(needed: tuple[str, ...], error: type[Exception]):
    """The reader module the variable names, checked for what the step needs."""
    name = os.environ.get(ENV)
    if not name:
        raise error(f'this step reads the game through a module you provide: name it in {ENV} (it must be importable)')
    try:
        module = importlib.import_module(name)
    except ImportError as e:
        raise error(f'{ENV}: cannot import {name!r} ({e})') from e
    missing = [n for n in needed if not hasattr(module, n)]
    if missing:
        raise error(f'{ENV}: the module {name!r} lacks {", ".join(missing)}')
    return module
