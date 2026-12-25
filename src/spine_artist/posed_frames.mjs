// Poses one skeleton at several moments with the vendored Spine runtime's public API and prints, per moment, every
// bone's world transform and the world vertices of what each slot shows (unclipped; nothing for a fully transparent slot)
// with the bones those vertices are bound to (each bone's share of all their weights), and the rig's bone tree, slot
// bones, draw order and animation lengths, and which slots an animation keys the attachment or the mesh of. Used to fit
// added parts to the official motion.
// Usage: node posed_frames.mjs <atlas file> <skeleton .skel or .json> <spec.json>
// spec.json: {"frames": [{"name": "idle-0", "tracks": [{"track": 0, "animation": "Idle_01", "time": 0.5}]}],
//             "weights": ["Shadow"]}   (optional: slots whose vertices' own bindings are printed too, as "weights":
//             per slot, per vertex of what it shows at the first moment it shows anything, [bone index, weight, ...])
// With "run": {"animation": "Start_Idle_01", "fps": 30} in the spec it prints instead, frame by frame of that animation,
// what each slot shows there: {"length": seconds, "moments": [{slot: [attachment, blend, x0, y0, x1, y1]}]}.
// "triangles" are, per slot, those of what it shows at that same moment. With "looks": true a moment also has, whole
// and clipped, every slot that looks otherwise than at the first moment: a closed eye, a blush that fades in.
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import {geometry} from './posing.mjs';
const context = vm.createContext({console, TextDecoder, TextEncoder, Float32Array, Uint8Array, Uint16Array, Int16Array,
  Int32Array, ArrayBuffer, DataView});
vm.runInContext(readFileSync(new URL('./vendor/spine-player-4.2.120/spine-player.min.js', import.meta.url), 'utf8'), context);
const S = context.spine;
const [atlasFile, skeletonFile, specFile] = process.argv.slice(2);
const atlas = new S.TextureAtlas(readFileSync(atlasFile, 'utf8'));
atlas.setTextures({get: () => ({getImage: () => ({width: 1, height: 1}), setFilters() {}, setWraps() {}})});
const loader = new S.AtlasAttachmentLoader(atlas);
const data = skeletonFile.endsWith('.skel')
  ? new S.SkeletonBinary(loader).readSkeletonData(new Uint8Array(readFileSync(skeletonFile)))
  : new S.SkeletonJson(loader).readSkeletonData(readFileSync(skeletonFile, 'utf8'));
const spec = JSON.parse(readFileSync(specFile, 'utf8'));
// what each slot shows at every frame of an animation, its box in the world
function run({animation, fps}) {
  const found = data.findAnimation(animation);
  if (!found) throw new Error(`Unknown animation: ${animation}`);
  const moments = [];
  for (let k = 0; k <= Math.round(found.duration * fps); k++) {
    const skeleton = new S.Skeleton(data);
    skeleton.setToSetupPose();
    const state = new S.AnimationState(new S.AnimationStateData(data));
    // (a hair later: a key at this very frame, stored as a float, has to count)
    state.setAnimation(0, animation, false).trackTime = k / fps + 1e-3;
    state.apply(skeleton);
    skeleton.updateWorldTransform(S.Physics.update);
    const slots = {};
    for (const slot of skeleton.drawOrder) {
      const a = slot.getAttachment();
      if (!slot.bone.active || !a || !(a instanceof S.RegionAttachment || a instanceof S.MeshAttachment)) continue;
      if (skeleton.color.a * slot.color.a * a.color.a <= .05) continue;
      const v = new Float32Array(a instanceof S.RegionAttachment ? 8 : a.worldVerticesLength);
      if (a instanceof S.RegionAttachment) a.computeWorldVertices(slot, v, 0, 2);
      else a.computeWorldVertices(slot, 0, v.length, v, 0, 2);
      const box = [Infinity, Infinity, -Infinity, -Infinity];
      for (let i = 0; i < v.length; i += 2) {
        box[0] = Math.min(box[0], v[i]); box[1] = Math.min(box[1], v[i + 1]);
        box[2] = Math.max(box[2], v[i]); box[3] = Math.max(box[3], v[i + 1]);
      }
      slots[slot.data.name] = [a.name, slot.data.blendMode, ...box.map(Math.round)];
    }
    moments.push(slots);
  }
  return {length: found.duration, moments};
}
const shares = new Map();
// the bones a slot's attachment is bound to, as [bone index, share of its weights], most first; its slot's bone for all
// of an attachment without weights
function bound(slot, a) {
  if (!(a instanceof S.MeshAttachment) || !a.bones) return [[slot.bone.data.index, 1]];
  if (!shares.has(a)) {
    const sum = new Map();
    let total = 0;
    for (let i = 0, v = 0; i < a.bones.length;) {
      for (let n = a.bones[i++]; n > 0; n--, v += 3) {
        const bone = a.bones[i++];
        sum.set(bone, (sum.get(bone) || 0) + a.vertices[v + 2]);
        total += a.vertices[v + 2];
      }
    }
    shares.set(a, [...sum].map(([bone, w]) => [bone, Math.round(w / (total || 1) * 1e4) / 1e4]).sort((x, y) => y[1] - x[1]));
  }
  return shares.get(a);
}
// per vertex of what a slot shows, the bones it is bound to: [bone index, weight, ...]
function perVertex(slot, a) {
  if (!(a instanceof S.MeshAttachment) || !a.bones) {
    return Array.from({length: a instanceof S.MeshAttachment ? a.worldVerticesLength / 2 : 4}, () => [slot.bone.data.index, 1]);
  }
  const rows = [];
  for (let i = 0, v = 0; i < a.bones.length;) {
    const row = [];
    for (let n = a.bones[i++]; n > 0; n--, v += 3) row.push(a.bones[i++], a.vertices[v + 2]);
    rows.push(row);
  }
  return rows;
}
const wanted = new Set(spec.weights || []), weights = {}, triangles = {};
const frames = {};
let first = null;
for (const frame of spec.frames || []) {
  const skeleton = new S.Skeleton(data);
  skeleton.setToSetupPose();
  const state = new S.AnimationState(new S.AnimationStateData(data));
  for (const {track, animation, time = 0, loop = true} of frame.tracks) {
    if (!data.findAnimation(animation)) throw new Error(`Unknown animation: ${animation}`);
    state.setAnimation(track, animation, loop).trackTime = time;
  }
  state.apply(skeleton);
  skeleton.updateWorldTransform(S.Physics.update);
  const slots = {};
  for (const slot of skeleton.drawOrder) {
    const a = slot.getAttachment();
    if (!slot.bone.active || !a || !(a instanceof S.RegionAttachment || a instanceof S.MeshAttachment)) continue;
    if (skeleton.color.a * slot.color.a * a.color.a <= 0) continue;
    const vertices = new Float32Array(a instanceof S.RegionAttachment ? 8 : a.worldVerticesLength);
    if (a instanceof S.RegionAttachment) a.computeWorldVertices(slot, vertices, 0, 2);
    else a.computeWorldVertices(slot, 0, vertices.length, vertices, 0, 2);
    slots[slot.data.name] = {attachment: a.name, vertices: Array.from(vertices), bones: bound(slot, a)};
    if (wanted.has(slot.data.name) && !(slot.data.name in weights)) weights[slot.data.name] = perVertex(slot, a);
    triangles[slot.data.name] ??= a instanceof S.MeshAttachment ? Array.from(a.triangles) : [0, 1, 2, 2, 3, 0];
  }
  const looks = {}, now = {};
  if (spec.looks) {
    for (const a of geometry(S, atlas, data, skeleton).attachments) {
      const {vertices, ...look} = a;
      now[a.slot] = JSON.stringify(look);
      if (first && first[a.slot] !== now[a.slot]) looks[a.slot] = a;
    }
    first ??= now;
  }
  frames[frame.name] = {slots, looks, order: skeleton.drawOrder.map(s => s.data.name),
    bones: skeleton.bones.map(b => [b.a, b.b, b.c, b.d, b.worldX, b.worldY])};
}
// the slots an animation keys what they show or how their mesh bends (a blink, a mouth's shapes)
const keyed = new Set();
for (const a of data.animations) for (const t of a.timelines)
  if (t instanceof S.AttachmentTimeline || t instanceof S.DeformTimeline) keyed.add(t.slotIndex);
// the bones a constraint moves after another: [moved bone, the bone it follows] (a cup made to follow a hand)
const follows = [];
for (const c of data.ikConstraints || []) for (const b of c.bones) follows.push([b.index, c.target.index]);
for (const c of data.transformConstraints || []) for (const b of c.bones) follows.push([b.index, c.target.index]);
for (const c of data.pathConstraints || []) for (const b of c.bones) follows.push([b.index, c.target.boneData.index]);
process.stdout.write(JSON.stringify(spec.run ? run(spec.run) : {frames, weights, triangles, follows,
  bones: data.bones.map(b => ({name: b.name, parent: b.parent ? b.parent.index : null})),
  slots: data.slots.map(s => ({name: s.name, bone: s.boneData.index, blend: s.blendMode, keyed: keyed.has(s.index)})),
  animations: Object.fromEntries(data.animations.map(a => [a.name, a.duration]))}));
