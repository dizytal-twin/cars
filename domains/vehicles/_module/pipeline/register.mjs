// Register a measured glTF without rewriting any original buffer, extras or LOD.
// A car we make may have a level right in front of the eye: three more files beside its model (<model>-near.glb, <model>-head.glb, <model>-tail.glb), all or none.
import fs from 'node:fs';
import path from 'node:path';
import { nextRevision, updateSelection } from '../../../../core/schema/update.mjs';
import { read, digest, jsonBytes, register, refOf, writeAtomic } from '../../../../core/schema/asset.mjs';
import { domains as own } from '../../../../core/site/paths.mjs';
import { plan, produce } from '../../../../core/schema/generator.mjs';
import { readGlb } from '../../../../core/kit/binary.mjs';
import { validate, roleOf, doorRoles } from '../schema/validate.mjs';
import { filesOf } from '../runtime/takes.js';

/** a recording it brings: role sound-<name>, beside its model as <model>-<file> (docs/values.md 26 to 29) */ const SOUND = 'sound-', sounds = (file, measured) => filesOf(read(measured)).map(f => [SOUND + f.replace(/\.ogg$/,''), file.replace(/\.glb$/,'-' + f)]);
const NEAR = ['near','head','tail'];
export function vehicleCandidate({ id, revision, inputs }, embedded) {
  const file = inputs.glb.file, measured = inputs.measurements?.file, raw = embedded ?? read(measured);
  const {source, ...config} = inputs.definition;
  const {licence: license, licenceUrl: licenseUrl, ...credit} = source;
  const { json } = readGlb(file);
  const bindings = { body:'body' };
  const wheels = raw.wheels.map(({name, right, at, radius, steer, drive, width, ...more}) => { // more: what docs/values.md lets it say besides
    const role = roleOf(name);
    if (bindings[role]) throw Error('missing wheel ' + role);
    bindings[role] = name;
    return { role, at, radius, steer, drive, width, ...more };
  });
  for (const door of raw.doors ?? []) bindings[doorRoles[door.name]] = door.name;
  if (raw.steering && json.nodes.some(n => n.name === 'steering')) bindings.steeringWheel = 'steering';
  const files = { model:{path:'model.glb', from:file}, measurements:{path:'measurements.json', ...(embedded ? {bytes:jsonBytes(embedded)} : {from:measured})} };
  for (const role of NEAR) if (inputs[role]) files[role] = {path:role + '.glb', from:inputs[role].file};
  for (const role in inputs) if (role.startsWith(SOUND)) files[role] = {path:'sounds/' + role.slice(SOUND.length) + '.ogg', from:inputs[role].file};
  const asset = {
    schemaVersion:1, id, revision, kind:'vehicle', source: { ...credit, license, licenseUrl, sha256:inputs.glb.sha256 },
    capabilities:['static','driving','lod',...(raw.doors?.length ? ['doors'] : [])], frame:{units:'m', up:'+y', forward:'+z', origin:'ground-center'},
    dependencies:[], bindings, data:{
      length:raw.size.length, width:raw.size.width, height:raw.size.height, massKg:raw.mass,
      wheelbase:raw.wheelbase, steerRad:raw.steer * Math.PI / 180, wheels,
      lod:json.nodes.find(n => n.name === 'body').extras.MSFT_screencoverage,
      config,
    },
  };
  return { asset, files };
}
export const measuredGlb = { name:'measured-glb', domain:'vehicles', version:'1', adapterVersion:'1',
  inputs:['glb','measurements','definition'], outputs:['model','measurements'], capabilities:['static','driving','lod','doors'], run:vehicleCandidate };

export function request(dir, name, definition, revision = '1') {
  const kind = structuredClone(definition);
  delete kind.share; delete kind.near;
  const file = path.join(dir, kind.model), measured = file.replace(/\.glb$/,'.json'), said = read(measured);
  for (const k of ['driving','clusters']) if (said[k]) delete kind[k]; // the car's own file says it: not a second time beside it
  const beside = NEAR.map(role => [role, file.replace(/\.glb$/,`-${role}.glb`)]).filter(([, f]) => fs.existsSync(f));
  if (beside.length % NEAR.length) throw Error(`${name}: 바로 앞 단계는 ${NEAR.join(', ')} 셋이 한 벌입니다. 있는 것: ${beside.map(([role]) => role)}`);
  return {id:'vehicles/' + name, revision, require:['driving','lod'], inputs:{
    glb:{ file, sha256:digest(file) }, measurements:{file:measured, sha256:digest(measured)}, definition:kind,
    ...Object.fromEntries([...beside, ...sounds(file, measured)].map(([role, f]) => [role, {file:f, sha256:digest(f)}])),
  }};
}

export async function importFleet(dir, domains, revision = '1') {
  const list = read(path.join(dir,'vehicles.json')), refs = {};
  const tasks = Object.entries(list.kinds).filter(([, kind]) => kind.model).map(([name,kind]) => request(dir,name,kind,revision));
  for (const step of plan(tasks,[measuredGlb],{defaults:{vehicles:measuredGlb.name}})) {
    const candidate = await produce(step);
    const doc = register(domains, candidate, {require:step.req.require, validate});
    refs[doc.id.split('/').at(-1)] = refOf(doc);
  }
  return refs;
}

/** the cars of all regions: what a region does not name itself comes from here (core/site/everywhere.mjs), so that the same cars stand and drive wherever a page began */ export const EVERYWHERE = path.resolve(import.meta.dirname,'../everywhere.json');
/** a new revision counts for all regions at once. A kind that is new comes with the share its site gives it; the share of one that is there is not touched. of: a variation, the kind it is made of (variations.mjs) */
export function everywhere(file,kinds) {
  const list = read(file); for (const [id,{of,asset,share}] of Object.entries(kinds)) list.kinds[id] = {...of && {of},...list.kinds[id],asset,share:list.kinds[id]?.share ?? share};
  if (!fs.readFileSync(file).equals(jsonBytes(list))) writeAtomic(file,jsonBytes(list));
}
/** what the book of cars says of a kind, and the kinds it was before its folder got another name (runtime/book.js): from about.json of the car, `was` naming the folders; and what it is (`tags`, runtime/tags.js). Words are not part of a revision: nothing is made anew for them. What about.json leaves out stays as it is -> whether something was written */
export function words(file,id,{says,was,tags}) {
  const list = read(file), kind = list.kinds[id]; if (!kind) throw Error(`${id}: 목록에 없는 차입니다. 차를 먼저 받으세요`);
  if (tags) kind.tags = tags; if (says) kind.says = says; if (was?.length) kind.was = was.map(w => 'car-' + w);
  const now = jsonBytes(list); if (fs.readFileSync(file).equals(now)) return false; writeAtomic(file,now); return true;
}
// Import only the requested kinds and keep every other site's selection fixed. A site without a list of its own stays without: only the list for all regions gets the new revision. common: the list for all regions; none for a store of its own (a test, a trial)
export async function storeFleet(dir,domains,site,ids,list,{common = path.resolve(domains) === path.resolve(own) ? EVERYWHERE : null} = {}) {
  const selection = structuredClone(site.site), jobs = [], kinds = selection.fleet?.kinds ?? (common ? read(common).kinds : null); if (!kinds) throw Error('이 현장에도 모두의 목록에도 차의 목록이 없습니다');
  for (const id of ids) {
    // A kind which this site has not selected yet starts from its next free revision.
    const slot = kinds[id] ??= {asset:null,share:list.kinds[id].share};
    const prior = slot.asset && site.catalog.get(slot.asset).asset;
    const ref = nextRevision(site.catalog,prior?.id ?? 'vehicles/' + id);
    const job = {...request(dir,id,list.kinds[id]),...ref};
    // a new shape without its near level would lose the one it had, or wear one that no longer fits
    if (prior?.files.near && !job.inputs.near && list.kinds[id].near !== false) throw Error(`${id}: 지금 판에는 바로 앞 단계가 있습니다. 새 모양의 -near.glb, -head.glb, -tail.glb를 함께 두거나, 빼려면 near: false를 주세요`);
    if (prior && NEAR.every(role => prior.files[role]?.sha256 === job.inputs[role]?.sha256) && prior.files.model.sha256 === job.inputs.glb.sha256 &&
        prior.files.measurements.sha256 === job.inputs.measurements.sha256 &&
        JSON.stringify(prior.data.config) === JSON.stringify((({source,...rest})=>rest)(job.inputs.definition))) continue;
    slot.asset = ref;
    jobs.push(job);
  }
  if (!jobs.length) return [];
  const made = await updateSelection({domains, site, selection, generate:async stage => {
    const result = [];
    for (const step of plan(jobs,[measuredGlb],{defaults:{vehicles:measuredGlb.name}}))
      result.push(register(stage,await produce(step),{require:step.req.require,validate}));
    return result;
  }});
  if (common) everywhere(common,Object.fromEntries(jobs.map(({id}) => id.split('/').at(-1)).map(id => [id,kinds[id]])));
  return made;
}

// Direct glTF intake for providers which include the physical measurements in
// the root node. Do not infer wheel radii or mass from arbitrary meshes.
export const embeddedGlb = {
  ...measuredGlb, name:'embedded-glb', inputs:['glb','definition'],
  run(req) {
    const {json} = readGlb(req.inputs.glb.file);
    const numbers = json.nodes[json.scenes[json.scene ?? 0].nodes[0]]?.extras?.vehicle;
    if (!numbers) throw Error('missing extras.vehicle');
    return vehicleCandidate(req, numbers);
  },
};
