// A car as one line of the list the game reads (docs/format.md), from its two files. The same for the server on one's own computer (serve.mjs), the page of merged cars (site.mjs) and the look at a pull request (apps/contribute/view/pr.js): no Node in here.
//   entry({ id, name, info, about, has(file) })     id: the car as one word, <maker>-<car>; name: that of its files (domains/vehicles/_module/runtime/names.js); about: null when there is none
//   varied(base, { id, about })     the line of a car that is made of another one (domains/vehicles/_module/docs/variations.md), from the line of that car      ofKind(about): the kind that is, or null
import { FILE, filesOf } from '../../../domains/vehicles/_module/runtime/takes.js'; import { idOf, partsOf, titleOf, yearsSaid } from '../../../domains/vehicles/_module/runtime/names.js';
export const entry = ({ id, name, info, about, has }) => {
  const near = { body: name + '-near.glb', head: 'head.glb', tail: 'tail.glb' }; // right in front of the eye: only where a car has all three
  return { class: 'car', name: titleOf(about) || id, ...about?.maker && { maker: about.maker, line: about.name, year: about.year ?? null }, size: info.size, share: 1, mass: info.mass, model: `models/${id}.glb`, ...(Object.values(near).every(has) ? { near: Object.fromEntries(Object.entries(near).map(([k, f]) => [k, `made/${id}/${f === near.body ? id + f.slice(name.length) : f}`])) } : {}), ...sounds(id, info, has), placeholder: 'sedan', driving: info.driving ?? about?.car?.driving };
};
export const ofKind = about => { const m = typeof about?.car?.of === 'string' && /^([a-z0-9]+)\/([a-z0-9-]+)$/.exec(about.car.of), id = m && idOf(m[1], m[2]); return id && partsOf(id) ? 'car-' + id : null; };
export const varied = ({ colours: _, ...base }, { id, about }) => ({ ...base, class: about.car.use ?? 'car', name: titleOf(about) || id, maker: about.maker, line: about.name, year: about.year ?? null, of: ofKind(about), worn: `models/${id}.glb`, ...about.car.colours && { colours: about.car.colours } });
/** its own recordings, by their name */ const sounds = (id, info, has) => { const L = filesOf(info).filter(f => FILE.test(f) && has('sounds/' + f)); return L.length ? { sounds: Object.fromEntries(L.map(f => [f, `made/${id}/sounds/${f}`])) } : {}; };
/** what the list of things says of it */
export const facts = (info, about) => [about?.year && yearsSaid(about.year) + '식', about?.made?.by, about?.licence, ...(ofKind(about) ? [`${about.car.of}의 파생 차`] : info ? [`${info.size?.length} × ${info.size?.width} × ${info.size?.height} m`, `삼각형 ${['lod0', 'lod1', 'lod2', 'lod3'].map(k => info.triangles?.[k]).join(' / ')}`] : [])].filter(Boolean);
/** the pages it is looked at in, under the folder of its kind */
export const pages = id => [['몰아 보기', `/cars/drive?car=${id}`], ['살펴보기', `/cars/look?car=${id}`]];
