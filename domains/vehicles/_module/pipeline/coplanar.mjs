// Faces of different parts of a vehicle file that lie on top of each other (closer than gap metres, facing the same way and overlapping): the depth buffer cannot tell
// which is in front, so as the eye moves the two take turns (z-fighting, the flicker of decals and overlays). No browser: node domains/vehicles/_module/pipeline/coplanar.mjs [gap=0.003] [kind | file.glb ...]
// Prints per kind and level the area that fights, by pair of roles; of a file also the places of the largest (left x, up y, ahead z).
import { selected } from '../../../../core/site/assets.mjs'; import { fleet } from '../schema/fleet.mjs'; import * as THREE from 'three'; import { readGlb } from '../../../../core/kit/binary.mjs';
const a = process.argv.slice(2), gap = +(a.find(x => x.startsWith('gap='))?.slice(4) || 0.003), only = a.filter(x => !x.includes('=') && !x.endsWith('.glb')), files = a.filter(x => x.endsWith('.glb'));
/** the triangles of one level of a vehicle file: { p: [a, b, c] (Vector3), n, role, area } */
export function triangles(g, nodeName) {
  const J = g.json, out = [], node = J.nodes.findIndex(n => n.name === nodeName); if (node < 0) return out;
  const n = J.nodes[node], M = new THREE.Matrix4(); if (n.translation) M.makeTranslation(...n.translation);
  for (const p of J.meshes[n.mesh].primitives) { const P = g.read(p.attributes.POSITION), I = g.read(p.indices, true), role = J.materials[p.material].name, v = k => new THREE.Vector3().fromArray(P, k * 3).applyMatrix4(M);
    for (let t = 0; t < I.length; t += 3) { const A = v(I[t]), B = v(I[t + 1]), C = v(I[t + 2]), N = new THREE.Vector3().crossVectors(B.clone().sub(A), C.clone().sub(A)), area = N.length() / 2; if (area < 1e-7) continue; out.push({ p: [A, B, C], n: N.normalize(), role, area, c: A.clone().add(B).add(C).divideScalar(3) }); } }
  return out;
}
const inside = (q, T) => { const [A, B, C] = T.p, v0 = C.clone().sub(A), v1 = B.clone().sub(A), v2 = q.clone().sub(A), d00 = v0.dot(v0), d01 = v0.dot(v1), d02 = v0.dot(v2), d11 = v1.dot(v1), d12 = v1.dot(v2), k = 1 / (d00 * d11 - d01 * d01), u = (d11 * d02 - d01 * d12) * k, w = (d00 * d12 - d01 * d02) * k; return u >= -0.01 && w >= -0.01 && u + w <= 1.02; };
export function fights(T, gap) {
  const cell = 0.08, grid = new Map(), key = (x, y, z) => `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`; T.forEach((t, i) => { const k = key(t.c.x, t.c.y, t.c.z); if (!grid.has(k)) grid.set(k, []); grid.get(k).push(i); });
  const by = {}, pairs = []; let total = 0; const seen = new Set();
  T.forEach((t, i) => { const cx = Math.floor(t.c.x / cell), cy = Math.floor(t.c.y / cell), cz = Math.floor(t.c.z / cell); for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) for (const j of grid.get(`${cx + x},${cy + y},${cz + z}`) || []) { if (j <= i || seen.has(i) && seen.has(j)) continue; const u = T[j]; if (u.role === t.role || t.n.dot(u.n) < 0.97 /* back to back: only one of them is ever drawn (materials are one-sided) */) continue; const d = Math.abs(u.c.clone().sub(t.p[0]).dot(t.n)); if (d > gap) continue;
    const small = t.area < u.area ? t : u, big = small === t ? u : t, q = small.c.clone().addScaledVector(big.n, -small.c.clone().sub(big.p[0]).dot(big.n)); if (!inside(q, big)) continue; const k = [t.role, u.role].sort().join('+'); by[k] = (by[k] || 0) + small.area; total += small.area; seen.add(small === t ? i : j); pairs.push({ ...small, on: big, up: big.n, d: small.c.clone().sub(big.p[0]).dot(big.n) }); } });
  return { total, by, pairs }; // pairs: the smaller face of each pair, with up: the normal of the larger and d: how far in front of it the smaller lies (import.mjs lifts the smaller to 2 mm in front), and on: the larger
}
if (process.argv[1]?.endsWith('coplanar.mjs')) for (const f of files) { const g = readGlb(f);
  for (const name of ['body', 'body.LOD1', 'body.LOD2']) { const F = fights(triangles(g, name), gap), at = {}; for (const p of F.pairs) { const k = `${[p.role, p.on.role].sort().join(' + ')} (${[p.c.x, p.c.y, p.c.z].map(v => (Math.round(v * 5) / 5).toFixed(1)).join(', ')})`; at[k] = (at[k] ?? 0) + p.area; }
    console.log(`${name.replace('body.', '').replace('body', 'LOD0')} ${(F.total * 1e4).toFixed(0)} cm2`); for (const [k, v] of Object.entries(at).sort((x, y) => y[1] - x[1]).slice(0, 8)) console.log(`  ${(v * 1e4).toFixed(0).padStart(5)} cm2  ${k}`); } }
if (process.argv[1]?.endsWith('coplanar.mjs') && !files.length) { const {list:V,file} = fleet(selected());
  for (const [id, k] of Object.entries(V.kinds)) { if (!k.model || k.of || k.class === 'board' || only.length && !only.includes(id)) continue; const g = readGlb(file(k.model)), rows = [];
    for (const name of ['body', 'body.LOD1', 'body.LOD2', 'body.LOD3']) { const T = triangles(g, name), f = fights(T, gap); rows.push(`${name.replace('body', 'LOD0').replace('LOD0.', '')} ${(f.total * 1e4).toFixed(0)} cm2 (${Object.entries(f.by).sort((x, y) => y[1] - x[1]).slice(0, 4).map(([r, v]) => `${r} ${(v * 1e4).toFixed(0)}`).join(', ')})`); }
    console.log(id.padEnd(10), `틈 ${gap * 1000} mm 안에 겹친 면:`, rows.join(' | ')); } }
