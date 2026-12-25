"""The programs the package runs (Node, the skeleton converter, waifu2x), the same way on every system."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

NO_WINDOW = 0x08000000      # CREATE_NO_WINDOW, which `subprocess` names on Windows alone


def run(command: list, cwd: str | Path | None = None) -> subprocess.CompletedProcess:
    """Run a program and read what it writes, as UTF-8 whatever the system's code page. It reads nothing and,
    on Windows, opens no console window of its own when the caller has none."""
    return subprocess.run([str(part) for part in command], cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True,
                          encoding='utf-8', errors='replace', creationflags=NO_WINDOW if sys.platform == 'win32' else 0)


def convert(converter: Path, source: Path, target: Path, *options: str) -> subprocess.CompletedProcess:
    """SpineSkeletonDataConverter from the skeleton `source` to `target` (.json or .skel, told by their suffixes);
    `target` is there afterwards only when the conversion wrote it.

    On Windows the converter takes its arguments in the ANSI code page and opens no path over 260 characters, so it
    works on a copy under a plain name in a folder of its own.
    """
    source, target = Path(source), Path(target)
    target.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix='spine-artist-', ignore_cleanup_errors=True) as folder:
        given, made = f'in{source.suffix}', f'out{target.suffix}'
        shutil.copyfile(source, Path(folder) / given)
        result = run([Path(converter).absolute(), given, made, *options], cwd=folder)
        if not result.returncode and (Path(folder) / made).is_file():
            shutil.copyfile(Path(folder) / made, target)
    return result
