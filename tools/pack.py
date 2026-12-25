"""Write the zip an application ships: the tracked files the package runs from, and a package.json.

    python tools/pack.py [--out DIR]

`src/` (Python, the Node scripts, the vendored runtime and its license), LICENSE and README.md, read from the working
tree, so the application puts `<folder>/src` on PYTHONPATH. The version is that of the project and the number of
commits, so that every package an application is given has a version of its own. The same files give the same bytes:
entries in name order, with one date and one mode (compressed by the same zlib). Prints JSON {path, version, bytes,
sha256}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEPT = ('src', 'LICENSE', 'README.md')
DATE = (1980, 1, 1, 0, 0, 0)        # the earliest a zip can say


def tracked(root: Path) -> list[str]:
    """The files git tracks under `KEPT`, with "/" between their parts."""
    listed = subprocess.run(['git', '-C', str(root), 'ls-files', '-z', '--', *KEPT], check=True,
                            capture_output=True).stdout
    return [name for name in listed.decode('utf-8').split('\0') if name]


def pack(root: Path, out: Path) -> dict:
    project = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    count = subprocess.run(['git', '-C', str(root), 'rev-list', '--count', 'HEAD'], check=True, capture_output=True,
                           text=True).stdout.strip()
    name, version = project['name'], f"{project['version']}-{count}"
    files = {entry: (root / entry).read_bytes() for entry in tracked(root)}
    files['package.json'] = (json.dumps({'name': name, 'version': version}, indent=1) + '\n').encode('utf-8')
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{name}-{version}.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        for entry in sorted(files):
            info = zipfile.ZipInfo(entry, date_time=DATE)
            info.create_system = 3                          # (the same on every system)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, files[entry], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    data = path.read_bytes()
    return {'path': str(path.resolve()), 'version': version, 'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, default=ROOT / 'dist', help='the folder of the zip (default: dist/)')
    print(json.dumps(pack(ROOT, ap.parse_args(argv).out)))


if __name__ == '__main__':
    main()
