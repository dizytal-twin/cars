import path from 'node:path';
import assert from 'node:assert/strict';
import { read, validator } from '../../../../core/schema/asset.mjs';
import { readGlb } from '../../../../core/kit/binary.mjs';
import { looksOf } from '../runtime/wheels.js';

// node of the file -> role. A wheel by any other name (docs/values.md) is its own role
const wheelRoles = {wheel_FL:'frontLeftWheel',wheel_FR:'frontRightWheel',wheel_RL:'rearLeftWheel',wheel_RR:'rearRightWheel'};
export const roles = Object.values(wheelRoles), roleOf = name => wheelRoles[name] ?? name;
// node of the file -> role: what a viewer or a game binds when a door opens
export const doorRoles = {door_FL:'frontLeftDoor',door_FR:'frontRightDoor',door_RL:'rearLeftDoor',door_RR:'rearRightDoor',hood:'hood',trunk:'trunk'};
const driving = validator(new URL('./vehicle.schema.json', import.meta.url));
export function validate(a, dir, required = []) {
  if (a.kind === 'variation') return variation(a, dir);
  if (a.kind !== 'vehicle' || !a.files.model) throw Error('missing vehicle model ' + a.id);
  if (!/^(CC0-1\.0|CC-BY-[34]\.0)$/.test(a.source.license) || !a.source.licenseUrl)
    throw Error('unsupported vehicle license ' + a.id);
  const {json} = readGlb(path.join(dir, a.files.model.path));
  if (json.asset.version !== '2.0' || !json.asset.copyright) throw Error('glTF version or attribution missing');
  if (!a.capabilities.includes('driving') && !required.includes('driving')) return;
  driving(a);
  const measured = read(path.join(dir, a.files.measurements.path)), nodes = new Map(json.nodes.map(n => [n.name, n]));
  const baked = json.nodes[json.scenes[json.scene ?? 0].nodes[0]]?.extras?.vehicle;
  if (!baked || a.frame.forward !== '+z') throw Error('invalid vehicle frame or GLB extras');
  for (const key of ['mass','steer','size','wheels','wheelbase']) assert.deepEqual(measured[key], baked[key], a.id + ' mismatch ' + key);
  for (const key of ['length','width','height']) assert.equal(a.data[key], measured.size[key]);
  assert.equal(a.data.steerRad, measured.steer * Math.PI / 180);
  assert.equal(a.data.massKg, measured.mass);
  assert.equal(a.data.wheelbase, measured.wheelbase);
  assert.equal(a.source.license, json.asset.extras?.source?.licence);
  const body = nodes.get(a.bindings.body);
  const lod = body?.extensions?.MSFT_lod?.ids;
  if (lod?.length !== 3 || lod.some((i,k) => json.nodes[i]?.name !== 'body.LOD' + (k + 1)) ||
      a.data.lod.some((v,i,L) => i && v >= L[i-1])) throw Error('invalid vehicle LOD ' + a.id);
  assert.deepEqual(body.extras.MSFT_screencoverage, a.data.lod);
  if (a.capabilities.includes('doors') || required.includes('doors')) doors(a,measured,baked,nodes);
  if (a.files.near) near(a,dir,measured,nodes);
  const distinct = new Set();
  for (const raw of measured.wheels) {
    const {name} = raw, role = roleOf(name), w = a.data.wheels.find(w => w.role === role), node = nodes.get(name);
    if (!w || a.bindings[role] !== name || !node || distinct.has(name)) throw Error('missing wheel ' + role);
    distinct.add(name);
    if (node.translation.some((x,i) => Math.abs(x - w.at[i]) > 0.001) || ['radius','steer','drive','brake','hand','mass','look'].some(k => w[k] !== raw[k]) ||
        w.at[0] && (w.at[0] < 0) !== !!raw.right || roles.includes(role) && ((w.at[0] > 0) !== role.includes('Left') ||
        (w.at[2] > 0) !== role.startsWith('front'))) throw Error('invalid wheel ' + role);
  }
  if (distinct.size !== a.data.wheels.length) throw Error('missing wheel ' + a.id);
}

// The level right in front of the eye: a body in one level, whose wheels and doors stand where those of the model stand, and the left head and tail lamp with their baked light.
function near(a, dir, measured, nodes) {
  const open = role => { const {json} = readGlb(path.join(dir, a.files[role].path)); if (!json.asset.copyright) throw Error('attribution missing ' + a.id + ' ' + role); return json; };
  const own = new Map(open('near').nodes.map(n => [n.name, n]));
  for (const name of ['body', ...looksOf(measured.wheels), ...(measured.doors ?? []).map(d => d.name)]) {
    const n = own.get(name), at = nodes.get(name)?.translation ?? [0,0,0];
    if (n?.mesh == null) throw Error('near level without ' + name + ' ' + a.id);
    if ((n.translation ?? [0,0,0]).some((x,i) => Math.abs(x - at[i]) > 0.001)) throw Error('near level: ' + name + ' stands elsewhere ' + a.id);
  }
  for (const role of ['head','tail']) {
    const json = open(role), {lit, way, middle} = json.nodes[0].extras ?? {};
    if (lit?.length !== 4 || way?.length !== 3 || middle?.length !== 3 || json.meshes.some(m => m.primitives.some(p => p.attributes._LIT == null || p.indices == null))) throw Error('near level: no baked light in ' + role + ' ' + a.id);
  }
}

// Every door is a node on its hinge that opens outwards (lids: upwards) by a positive angle; every seat has its door, and what sits there fits into the car.
function doors(a, measured, baked, nodes) {
  for (const key of ['doors','steering','seats']) assert.deepEqual(measured[key], baked[key], a.id + ' mismatch ' + key);
  if (!measured.doors?.length || !measured.seats?.length) throw Error('missing doors or seats ' + a.id);
  const names = new Set(), half = measured.size.width / 2;
  for (const d of measured.doors) {
    const node = nodes.get(d.name), role = doorRoles[d.name];
    if (!role || names.has(d.name) || a.bindings[role] !== d.name || node?.mesh == null) throw Error('missing door ' + d.name);
    names.add(d.name);
    if (node.translation.some((x,i) => Math.abs(x - d.at[i]) > 0.001)) throw Error('door off its hinge ' + d.name);
    assert.deepEqual(node.extras.joint, {axis:d.axis, limits:d.limits});
    if (d.limits[0] !== 0 || !(d.limits[1] > .5 && d.limits[1] < 2)) throw Error('invalid door angle ' + d.name);
    // the handle at a small positive angle: axis x arm
    const [x,y,z] = d.grips.out.map((v,i) => v - d.at[i]), [ax,ay] = d.axis;
    const moved = d.side === 'centre' ? -ax * z : ay * z * Math.sign(d.at[0]);
    if (!(moved > 0) || !Number.isFinite(x + y)) throw Error('door opens the wrong way ' + d.name);
  }
  for (const s of measured.seats) {
    if (!names.has('door_' + s.door)) throw Error('seat without its door ' + s.name);
    if (Math.abs(s.hip[0]) > half || (s.hip[0] > 0) !== (s.side === 'left') || !(s.hip[1] > s.floor && s.hip[1] < measured.size.height - .6)) throw Error('invalid seat ' + s.name);
  }
}

// What a variation wears over its car (docs/variations.md): a body in four levels, of which any may be empty, and parts on the doors of that car.
function variation(a, dir) {
  if (!/^(CC0-1\.0|CC-BY-[34]\.0)$/.test(a.source.license) || !a.source.licenseUrl) throw Error('unsupported vehicle license ' + a.id);
  const {json} = readGlb(path.join(dir, a.files.model.path)), top = json.nodes[json.scenes[json.scene ?? 0].nodes[0]], body = json.nodes.find(n => n.name === 'body'), {of, name, class: use} = a.data.config ?? {};
  if (!json.asset.copyright || !top.extras?.variation?.shape || !of || !name || !use) throw Error('invalid variation ' + a.id);
  if (body?.extensions?.MSFT_lod?.ids?.length !== 3 || top.children.some(i => json.nodes[i] !== body && !Object.hasOwn(doorRoles, json.nodes[i].name))) throw Error('invalid variation parts ' + a.id);
}
