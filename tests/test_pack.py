"""The zip an application ships (tools/pack.py)."""
import importlib.util
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_zip_holds_what_runs_and_is_the_same_twice(tmp_path):
    spec = importlib.util.spec_from_file_location('pack', ROOT / 'tools' / 'pack.py')
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    first, second = pack.pack(ROOT, tmp_path / 'one'), pack.pack(ROOT, tmp_path / 'two')
    assert (first['sha256'], first['bytes']) == (second['sha256'], second['bytes'])
    with zipfile.ZipFile(first['path']) as archive:
        names = archive.namelist()
        assert re.fullmatch(r'\d+\.\d+\.\d+(-[a-z]+)?-\d+', first['version'])
        assert json.loads(archive.read('package.json')) == {'name': 'spine-artist', 'version': first['version']}
    assert {'LICENSE', 'README.md', 'src/spine_artist/__main__.py', 'src/spine_artist/posing.mjs',
            'src/spine_artist/vendor/spine-player-4.2.120/spine-player.min.js'} <= set(names)
    assert all(n in ('LICENSE', 'README.md', 'package.json') or n.startswith('src/') for n in names)
    assert names == sorted(names) and not any('\\' in n or '__pycache__' in n for n in names)
