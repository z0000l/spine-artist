// Poses a built skeleton with the vendored Spine runtime's public API (through posing.mjs)
// and prints every pose's geometry as JSON: base, each expression, blink frames and idle frames; and what the blink
// shows in each slot it switches.
// Usage: node pose.mjs <atlas file> <skeleton .json or .skel> [idleFrames] [blinkFrames]
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import {blinkAttachments, loadSkeleton, poseTracksFrom, listPosesFrom} from './posing.mjs';
const context = vm.createContext({console, TextDecoder, TextEncoder, Float32Array, Uint8Array, Uint16Array, Int16Array,
  Int32Array, ArrayBuffer, DataView});
vm.runInContext(readFileSync(new URL('./vendor/spine-player-4.2.120/spine-player.min.js', import.meta.url), 'utf8'), context);
const [atlasFile, skeletonFile, idleFrames = '8', blinkFrames = '3'] = process.argv.slice(2);
const atlas = readFileSync(atlasFile, 'utf8');
const skeleton = skeletonFile.endsWith('.skel') ? new Uint8Array(readFileSync(skeletonFile)) : readFileSync(skeletonFile, 'utf8');
const loaded = loadSkeleton(context.spine, atlas, skeleton);
const poses = listPosesFrom(loaded.data, {idleFrames: +idleFrames, blinkFrames: +blinkFrames});
const animations = loaded.data.animations.map(a => a.name);
process.stdout.write(JSON.stringify({animations, blink: blinkAttachments(context.spine, loaded.data),
  poses: poses.map(p => ({...p, geometry: poseTracksFrom(context.spine, loaded, p.tracks)}))}));
