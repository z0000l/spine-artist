"""Tests for lazy Reference.features computation and single-parse posing.mjs."""
import json
import subprocess
from pathlib import Path

from spine_artist import edit, reference
from test_spine_artist import make_official, needs_node

pytestmark = needs_node


def test_load_reference_defers_features_until_used(tmp_path, monkeypatch):
    ref_dir = make_official(tmp_path / 'official')
    reference._load.cache_clear()
    calls = 0
    orig = reference._features

    def counted(ref):
        nonlocal calls
        calls += 1
        return orig(ref)

    monkeypatch.setattr(reference, '_features', counted)
    ref = reference.load_reference(ref_dir, 'test_spr')
    assert calls == 0

    edit.official(ref_dir, 'test_spr', tmp_path / 'out')
    assert calls == 0

    assert ref.face_share is not None and calls == 1
    _ = ref.features
    fake_project = {
        'layers': [
            {'id': 'body', 'role': 'body'},
            {'id': 'face_01', 'role': 'features'},
        ],
        'derive': {'feature_box': [160, 120, 240, 200]},
    }
    boxes = {'body': (145, 80, 255, 560), 'face_01': (160, 120, 240, 200)}
    frame = reference.propose_frame(fake_project, boxes, ref, 'face')
    assert frame['fit'] == 'features' and calls == 1


def test_posing_mjs_single_load_matches_individual_pose_tracks(tmp_path):
    ref_dir = make_official(tmp_path / 'official')
    atlas = ref_dir / 'test_spr.atlas'
    skel = ref_dir / 'test_spr.json'
    pose_mjs = Path(reference.__file__).with_name('pose.mjs')
    posing_mjs = Path(reference.__file__).with_name('posing.mjs')

    from spine_artist import instruments as ins
    all_poses = ins.pose_all(atlas, skel, idle_frames=2, blink_frames=2)

    script = (
        f"import {{readFileSync}} from 'node:fs';"
        f"import vm from 'node:vm';"
        f"import {{loadSkeleton, poseTracks, listPoses}} from {json.dumps(posing_mjs.as_uri())};"
        f"const ctx = vm.createContext({{console, TextDecoder, TextEncoder, Float32Array, Uint8Array, Uint16Array, Int16Array, Int32Array, ArrayBuffer, DataView}});"
        f"vm.runInContext(readFileSync({json.dumps(str(pose_mjs.with_name('vendor') / 'spine-player-4.2.120' / 'spine-player.min.js'))}, 'utf8'), ctx);"
        f"let parses = 0;"
        f"const origRead = ctx.spine.SkeletonJson.prototype.readSkeletonData;"
        f"ctx.spine.SkeletonJson.prototype.readSkeletonData = function(d) {{ parses++; return origRead.call(this, d); }};"
        f"const atlas = readFileSync({json.dumps(str(atlas))}, 'utf8');"
        f"const skel = readFileSync({json.dumps(str(skel))}, 'utf8');"
        f"const poses = listPoses(ctx.spine, atlas, skel, {{idleFrames: 2, blinkFrames: 2}});"
        f"const out = poses.map(p => ({{...p, geometry: poseTracks(ctx.spine, atlas, skel, p.tracks)}}));"
        f"if (parses !== 1) throw new Error('expected 1 parse, got ' + parses);"
        f"if (loadSkeleton(ctx.spine, atlas, skel) !== loadSkeleton(ctx.spine, atlas, skel)) throw new Error('cache miss');"
        f"process.stdout.write(JSON.stringify(out));"
    )
    res = subprocess.run(['node', '--input-type=module', '-e', script], capture_output=True, text=True, check=True)
    assert json.loads(res.stdout) == all_poses['poses']
