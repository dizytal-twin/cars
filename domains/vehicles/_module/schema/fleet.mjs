import { read, relativeFile } from '../../../../core/schema/asset.mjs';
import { validate } from './validate.mjs';
import { pictureOf } from './pictures.mjs';
import { strangers } from '../../../../core/entity/tags.js';
import { TAGS, tagsOf } from '../runtime/tags.js';
import { apart } from '../runtime/names.js';

const ALL = new URL('../everywhere.json', import.meta.url);
/** which cars there are: the one list of all regions, unless a site says its own (Seoul: trucks, buses). A region that says nothing never lags behind a new revision, and no commit of its own is needed for one */
export const chosen = site => site.site.fleet ?? read(ALL);

// The fleet is a site policy. Model measurements and provenance belong to
// the selected revision. Keep the documented v1 vehicle JSON on the wire.
export function fleet(site, {verify=false}={}) {
  const config = chosen(site);
  const files = new Map();
  const {version, frame, classes, standing} = config;
  const notes = site.mounts.has('world/cars/sources.json') ? read(site.resource('world/cars/sources.json')) : {};
  const kinds = {};
  /** what the book of cars says of a kind (runtime/book.js): its words and the ids it had before, out of the list; how it is driven; its picture, made of just this revision */
  const told = (id, {says, was}, drive) => { const at = pictureOf(id, config.kinds), name = at && 'pictures/' + at.name; if (at) files.set(name, at.file); return {...drive && {drive}, ...says && {says}, ...was && {was}, ...at && {picture:name}}; };
  /** a kick scooter or a bicycle (domains/vehicles/rides): of the class 'board' under the name it has there. In a row it is drawn from the file that says how it stands (parked); whoever takes it gets the ride of that name. shared: it is nobody's, whoever comes may ride it: nobody is robbed */
  function small(id, a, ref, {share, colours, shared = false, ...own}) {
    if (a.id.split('/').at(-1) !== id || !a.files.parked || share !== 0) throw Error(id + ' is no ride that stands in rows');
    if (verify) site.catalog.verify(ref);
    const measured = site.catalog.resolve(ref,'measurements'), {name, size, empty, driving} = read(measured), {title,author,authorUrl,license:licence,licenseUrl:licenceUrl,url} = a.source, model = 'models/' + id + '.glb';
    kinds[id] = {class:'board', name, size, share, shared, mass:empty, model, source:{title,author,authorUrl,licence,licenceUrl,url}, ...colours && {colours}, watts:driving.power, top:driving.top, ...told(id, own)};
    files.set(model,site.catalog.resolve(ref,'parked')); files.set(model.replace(/\.glb$/,'.json'),measured);
  }
  for (const [id, own] of Object.entries(config.kinds)) { if (own.of) continue; const {asset:ref, share, colours, paint} = own; // colours: a kind's own, as those of a class are written; paint: [hex, metal], the one it stands in in the book
    if (paint && !(/^#[0-9a-f]{6}$/.test(paint[0]) && paint[1] >= 0 && paint[1] <= 1)) throw Error(id + ': paint is ["#rrggbb", metal 0..1]');
    if (!Number.isFinite(share) || share < 0 || !/^[a-z0-9_-]+$/.test(id)) throw Error('invalid fleet entry ' + id);
    const {asset:a} = site.catalog.get(ref);
    if (a.kind === 'ride') { small(id, a, ref, own); continue; }
    if (a.kind !== 'vehicle') throw Error(id + ' is not a vehicle');
    if (verify) site.catalog.verify(ref,{require:['driving','lod'],validate});
    const {class:category, maker, name:line, year, size, mass, placeholder, import:settings, driving:given} = a.data.config, name = [maker, line].filter(Boolean).join(' '), of = maker && {maker, line, year}; // who makes it, what it is called and its model year stand apart (about.json); name is what is shown
    const model = 'models/' + id + '.glb';
    const {title,author,by,authorUrl,license:licence,licenseUrl:licenceUrl,url,via,changes} = a.source;
    const source = {title,author,by,authorUrl,licence,licenceUrl,url,via,changes};
    kinds[id] = {class:category, tags:own.tags, name, ...of, size, share, mass, model, placeholder, source, import:settings, ...colours && {colours}, ...paint && {paint}};
    files.set(model,site.catalog.resolve(ref,'model'));
    const measured = site.catalog.resolve(ref,'measurements'), said = read(measured), driving = said.driving ?? given;
    Object.assign(kinds[id], told(id, own, said.drive));
    if (driving) kinds[id].driving = driving; kinds[id].tags = tagsOf(kinds[id]); // the engine and the gearbox, when the file says them, or who gave the car (tools/contribute: about.json). runtime/driving.js
    if (said.clusters) kinds[id].clusters = said.clusters; // the inside of its lamps, wanted before its shape is there: diodes or bulbs (runtime/lenses.js)
    files.set(model.replace(/\.glb$/,'.json'),measured);
    const takes = Object.keys(a.files).filter(r => r.startsWith('sound-')); if (takes.length) kinds[id].sounds = Object.fromEntries(takes.map(role => { const name = role.slice(6) + '.ogg', at = `models/${id}-${name}`; files.set(at,site.catalog.resolve(ref,role)); return [name,at]; })); // the recordings it brings, read when somebody sits down at its wheel (runtime/voices.js)
    if (a.files.near) { // the level right in front of the eye: read when one of them comes close (runtime/front.js)
      kinds[id].near = Object.fromEntries([['body','near'],['head','head'],['tail','tail']].map(([part,role]) => { const at = `models/${id}-${role}.glb`; files.set(at,site.catalog.resolve(ref,role)); return [part,at]; }));
    }
  }
  // a variation (docs/variations.md): the car it is made of, under a name, a class and colours of its own, and what it wears over it. Its model, its engine and its sounds are that car's: whoever has read the one has the other
  for (const [id, k] of Object.entries(config.kinds)) { if (!k.of) continue; const base = kinds[k.of]; if (!/^[a-z0-9_-]+$/.test(id) || !base || config.kinds[k.of].of || base.class === 'board') throw Error(`${id}: 바탕 차 ${k.of}가 없거나 바탕이 될 수 없습니다`); if (!Number.isFinite(k.share) || k.share < 0) throw Error('invalid fleet entry ' + id);
    const { asset: a } = site.catalog.get(k.asset); if (a.kind !== 'variation') throw Error(id + ' is no variation'); if (verify) { site.catalog.verify(k.asset, { validate }); if (a.data.config.of !== k.of) throw Error(`${id}: ${a.data.config.of}에 맞춘 것입니다`); }
    const { class: category, maker, name: line, year, colours } = a.data.config, name = [maker, line].filter(Boolean).join(' '), { title, author, by, authorUrl, license: licence, licenseUrl: licenceUrl, url, via, changes } = a.source, { colours: _, paint: _c, import: __, says: _s, was: _w, picture: _p, ...same } = base, own = k.colours ?? colours, worn = 'models/' + id + '.glb';
    kinds[id] = { ...same, class: category, tags: tagsOf({ class: category, tags: k.tags }, base), name, maker, line, year, share: k.share, of: k.of, worn, source: { title, author, by, authorUrl, licence, licenceUrl, url, via, changes }, ...own && { colours: own }, ...told(id, k) }; files.set(worn, site.catalog.resolve(k.asset, 'model')); }
  apart(Object.values(kinds)); // two generations of one name are told apart by their year
  for (const [id, k] of Object.entries(kinds)) if (k.tags) { const wrong = strangers(TAGS, k.tags); if (wrong.length) throw Error(`${id}: ${wrong.join(', ')} (domains/vehicles/_module/runtime/tags.js)`); }
  for (const c of standing ?? []) if (!c.id || ![...(c.at ?? []), c.dir].every(Number.isFinite) || c.at?.length !== 2 || (c.kind && !kinds[c.kind])) throw Error('invalid standing car ' + c.id);
  const list = {_설명:notes._설명,version,frame,classes,kinds,standing,_earlier:notes._earlier};
  function file(name) {
    const found = files.get(relativeFile(name));
    if (!found) throw Error('unknown vehicle resource ' + name);
    return found;
  }
  return {list,files,file};
}
