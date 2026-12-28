// What is seen of a car: the pages it is looked at in, a line of facts, what the pages ask for that is worked out from the folders, and the pictures of `npm run look`. The server (serve.mjs), the page of merged cars (site.mjs) and look.mjs read it.
import fs from 'node:fs'; import path from 'node:path'; import { of, read, root, thingAt, things } from '../check/folder.mjs'; import { KINDS } from '../check/kinds.mjs'; import { apart, fileOf } from '../../../domains/vehicles/_module/runtime/names.js'; import { creditOf } from '../check/about.mjs'; import { baseOf, isOf } from '../check/variation.mjs'; import { entry, facts, ofKind, pages, varied } from '../../../apps/contribute/view/entry.js';
export { facts, pages }; /** what the .json of a car says; one that is made of another has that car's */ export const info = t => { const c = isOf(t.about) ? baseOf(t) : t; return c ? read(path.join(c.dir, c.name + '.json')) : [null, `바탕 차가 없음: ${t.about.car.of}`]; };
/** the cars as the list the game reads (docs/format.md) */
export function fleet() {
  const kinds = {}, all = things('car'); for (const c of all) { if (isOf(c.about)) continue; const [i] = info(c); if (!i || !fs.existsSync(path.join(c.dir, c.name + '.glb'))) continue; kinds['car-' + c.id] = { ...entry({ id: c.id, name: c.name, info: i, about: c.about, has: f => fs.existsSync(path.join(c.dir, f)) }), source: c.about ? creditOf(c.about) : null }; }
  for (const c of all) { const base = isOf(c.about) && kinds[ofKind(c.about)]; if (base && fs.existsSync(path.join(c.dir, c.name + '.glb'))) kinds['car-' + c.id] = { ...varied(base, c), source: creditOf(c.about, baseOf(c).about) }; }
  apart(Object.values(kinds)); return { ...read(path.join(root, 'viewer/fleet.json'))[0], kinds };
}
export const answers = {
  '/world/cars/vehicles.json': fleet,
  '/api/viewer-groups': () => [[{ name: 'contribute/things', title: '차고', href: '/cars/' }, { name: 'vehicles/car', title: '살펴보기', href: '/cars/look' }, { name: 'contribute/drive', title: '몰아 보기', href: '/cars/drive' }]],
};
/** the files of a car under the addresses the game asks for: there it is one word, <maker>-<car> (domains/vehicles/_module/runtime/names.js) */
export function place(u) {
  let m; const at = (id, f) => { const c = of('car', id); return c && path.join(root, c.path, f(c)); }; if ((m = /^\/world\/cars\/models\/([a-z0-9-]+)\.(glb|json)$/.exec(u))) return at(m[1], c => `${c.name}.${m[2]}`);
  if ((m = /^\/(?:world\/cars|drafts\/vehicles)\/made\/([a-z0-9-]+)\/([\w-]+\.(?:glb|json)|sounds\/[a-z0-9-]+\.ogg)$/.exec(u))) return at(m[1], () => fileOf(m[1], m[2]));
  return null;
}
/** has the car lamps it says itself (docs/values.md 14) */ const at = id => thingAt(path.join(root, of('car', id).path), 'car'), own = id => info(at(id))[0]?.lights?.length > 0, SAMPLE = 'car-' + KINDS.car.ours[0].replace('/', '-');
/** beside: the sample stands 2.7 m to its left. at: a place of the page (V in the bench), or [from, to, angle]; the two of them are looked at from the right, so that the one that is judged stands before the sample and not behind it */
const pair = [[-5.4, 1.7, 14.5], [1.35, .62, 0], 24], back = [[-5.4, 1.7, -14.5], [1.35, .62, 0], 24];
/** of a car that is made of another one only that is looked at which it has of its own: what it wears, from every side, by day and by night, with the doors open, and from afar */
const worn = [['near', '앞 (8 m)', 0, ['paint', '0', false, ['day'], 0], '앞 비스듬히'], ['back', '뒤 (8 m)', 0, ['paint', '0', false, ['tail'], 0], '뒤 비스듬히'], ['doors', '문을 모두 염', 0, ['paint', '0', false, ['day'], 0], '앞 비스듬히', ['FL', 'FR', 'RL', 'RR', 'hood', 'trunk']], ['front', '정면', 0, ['paint', '0', false, ['day'], 0], '정면'], ['top', '위', 0, ['paint', '0', false, [], 0], '위'], ['night', '밤', 0, ['paint', '0', false, ['day', 'low', 'tail'], 1], '앞 비스듬히'],
  ['side', '옆 (LOD0)', 1, ['paint', '0', false, [], 0], '옆'], ['side-1', '옆 (LOD1, 16 m부터)', 1, ['paint', '1', false, [], 0], '옆'], ['side-2', '옆 (LOD2, 55 m부터)', 1, ['paint', '2', false, [], 0], '옆'], ['side-3', '옆 (LOD3, 180 m부터)', 1, ['paint', '3', false, [], 0], '옆']];
/** id: the car as one word */
export const shots = id => [{
  page: `/cars/look?car=${id}&beside=${SAMPLE}`, pictures: isOf(at(id).about) ? worn : [
    ['near', '가까이 (8 m)', 0, ['paint', '0', false, ['day'], 0], '앞 비스듬히'], ['back', '뒤 (8 m)', 0, ['paint', '0', false, ['tail'], 0], '뒤 비스듬히'], ['doors', '문을 모두 염', 0, ['paint', '0', false, ['day'], 0], '앞 비스듬히', ['FL', 'FR', 'RL', 'RR', 'hood', 'trunk']],
    ['close', '코앞 (4 m)', 0, ['paint', '0', false, ['day'], 0], [[2.3, 1.45, 5.0], [0, .62, 1.55], 34]], ['close-back', '뒤 코앞 (4 m)', 0, ['paint', '0', false, ['tail'], 0], [[2.3, 1.45, -5.0], [0, .66, -1.55], 34]], ['stripes', '면 (얼룩말 무늬)', 0, ['long', '0', false, [], 0], '앞 비스듬히'],
    ['pair', '본보기(오른쪽)와 나란히 (16 m)', 0, ['paint', '0', true, ['day'], 0], pair], ['pair-back', '본보기(왼쪽)와 나란히, 뒤 (16 m)', 0, ['paint', '0', true, ['tail'], 0], back], ['top', '위', 0, ['paint', '0', false, [], 0], '위'],
    ['night', '밤, 본보기(오른쪽)와 나란히', 0, ['paint', '0', true, ['day', 'low', 'tail'], 1], pair], ['night-back', '밤, 본보기(왼쪽)와 나란히, 뒤', 0, ['paint', '0', true, ['low', 'tail'], 1], back],
    ...own(id) ? [['lamps', '밤, 차가 적은 등: 모두 켜고 가장 많이 켜진 때', 0, ['paint', '0', false, ['tail'], 1], '앞 비스듬히', [], 'all'], ['lamps-back', '밤, 차가 적은 등, 뒤', 0, ['paint', '0', false, ['tail'], 1], '뒤 비스듬히', [], 'all']] : [],
    ['side', '옆 (LOD0)', 1, ['clay', '0', false, [], 0], '옆'], ['side-1', '옆 (LOD1, 16 m부터)', 1, ['clay', '1', false, [], 0], '옆'], ['side-2', '옆 (LOD2, 55 m부터)', 1, ['clay', '2', false, [], 0], '옆'], ['side-3', '옆 (LOD3, 180 m부터)', 1, ['clay', '3', false, [], 0], '옆']],
  run: (set, at, open = [], lamps = null) => `(async()=>{api.set(...${JSON.stringify(set)});api.open(...${JSON.stringify(open)});${lamps ? `api.lights(${JSON.stringify(lamps)},0,1);` : ''}api.aim(${JSON.stringify(at)},true);await api.settled();for(let i=0;i<4;i++)await new Promise(requestAnimationFrame);await api.settled()})()`,
}, {
  page: `/cars/drive?car=${id}`, pictures: [['drive', '4초 밟은 뒤', 0]],
  run: () => `(async()=>{const from=[...api.ride.body.state.p];api.deck.hold('KeyW',true);api.step(4);api.deck.hold('KeyW',false);const b=api.ride.body.state,v=b.speed*3.6,m=Math.hypot(b.p[0]-from[0],b.p[2]-from[2]);for(let i=0;i<4;i++)await new Promise(requestAnimationFrame);return '몰아 봄: 4초 밟아 '+m.toFixed(0)+' m를 가고 시속 '+v.toFixed(0)+' km'+(m<3?'. 거의 나아가지 않습니다. driving의 값과 바퀴의 자리를 보세요':'')})()`,
}];
