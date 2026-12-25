"""What differs on Windows: how the package's programs are run."""
import subprocess
import sys
from pathlib import Path

import pytest

from spine_artist import process


def _ran(monkeypatch, platform, made=b'', returncode=0):
    """Stand in for the program: keeps how it was run and, asked to convert, writes `made` where it was told."""
    calls = []

    def fake(command, **kwargs):
        cwd = Path(kwargs['cwd']) if kwargs.get('cwd') else None
        calls.append({'command': command, **kwargs,
                      'files': {p.name: p.read_bytes() for p in cwd.iterdir()} if cwd else {}})
        if cwd and made:
            (cwd / command[2]).write_bytes(made)
        return subprocess.CompletedProcess(command, returncode, '', '')

    monkeypatch.setattr(sys, 'platform', platform)
    monkeypatch.setattr(subprocess, 'run', fake)
    return calls


@pytest.mark.parametrize('platform, flags', [('win32', 0x08000000), ('darwin', 0)])
def test_a_program_is_read_as_utf8_and_opens_no_window(monkeypatch, platform, flags):
    calls = _ran(monkeypatch, platform)
    process.run([Path('node'), 'pose.mjs', 8])
    call, = calls
    assert call['command'] == ['node', 'pose.mjs', '8']
    assert call['encoding'] == 'utf-8' and call['creationflags'] == flags and call['stdin'] == subprocess.DEVNULL
    assert not call.get('shell')


def test_the_converter_is_given_plain_names_in_a_folder_of_its_own(tmp_path, monkeypatch):
    calls = _ran(monkeypatch, 'win32', made=b'binary')
    folder = tmp_path / '\u5de5\u7a0b one'
    folder.mkdir()
    (folder / '\u89d2\u8272.json').write_text('{}', encoding='utf-8')
    result = process.convert(Path('tools/converter.exe'), folder / '\u89d2\u8272.json', folder / '\u89d2\u8272.skel', '-v', '4.2.33')
    call, = calls
    assert result.returncode == 0 and (folder / '\u89d2\u8272.skel').read_bytes() == b'binary'
    assert call['command'][1:] == ['in.json', 'out.skel', '-v', '4.2.33']
    assert Path(call['command'][0]).is_absolute() and call['files'] == {'in.json': b'{}'}
    assert not Path(call['cwd']).exists()


@pytest.mark.parametrize('made, returncode', [(b'', 0), (b'half', 1)])
def test_a_failed_conversion_leaves_no_file_of_an_earlier_one(tmp_path, monkeypatch, made, returncode):
    _ran(monkeypatch, 'darwin', made=made, returncode=returncode)
    (tmp_path / 'a.json').write_text('{}', encoding='utf-8')
    (tmp_path / 'a.skel').write_bytes(b'earlier')
    process.convert(Path('converter'), tmp_path / 'a.json', tmp_path / 'a.skel')
    assert not (tmp_path / 'a.skel').exists()
