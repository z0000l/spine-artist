// Poses one skeleton at one moment with the vendored Spine runtime's public API (through posing.mjs) and prints
// the geometry as JSON. Used to render the still of a rigged skeleton (for example a whole room scene).
// Usage: node posed.mjs <atlas file> <skeleton .json or .skel> [spec.json]
// spec.json: {"animation": "Idle_01", "time": 0.5}, or {"tracks": [{"track": 0, "animation": "Idle_01", "time": 0.5,
// "loop": true}, ...]}; without a spec, or without either, the default idle pose.
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import {poseTracks} from './posing.mjs';
const context = vm.createContext({console, TextDecoder, TextEncoder, Float32Array, Uint8Array, Uint16Array, Int16Array,
  Int32Array, ArrayBuffer, DataView});
vm.runInContext(readFileSync(new URL('./vendor/spine-player-4.2.120/spine-player.min.js', import.meta.url), 'utf8'), context);
const [atlasFile, skeletonFile, specFile] = process.argv.slice(2);
const atlas = readFileSync(atlasFile, 'utf8');
const skeleton = skeletonFile.endsWith('.skel') ? new Uint8Array(readFileSync(skeletonFile)) : readFileSync(skeletonFile, 'utf8');
const spec = specFile ? JSON.parse(readFileSync(specFile, 'utf8')) : {};
const tracks = spec.tracks ?? (spec.animation ? [{track: 0, animation: spec.animation, time: spec.time ?? 0, loop: true}] : null);
process.stdout.write(JSON.stringify(poseTracks(context.spine, atlas, skeleton, tracks)));
