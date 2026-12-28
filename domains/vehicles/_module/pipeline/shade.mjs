// node domains/vehicles/_module/pipeline/shade.mjs <file.glb> [<to.glb>]      writes into a vehicle file how much of the sky and of the ground each corner sees past the rest of the car (attribute _OPEN)
//   node domains/vehicles/_module/pipeline/shade.mjs all [kind ...]           the same for the cars of the selected fleet: new revisions, where a value changed
// Without it a wheel well, the gap round a door, the inside of a grille and the side below a mirror are as bright as the roof, and a car looks like a sticker. The light a point gets is worked out here, once, with the
// doors shut and the car on the ground, and twice more: with the side doors open, and with the hood and the boot lid open. The game reads three numbers a corner (runtime/forms.js puts them beside the colour) and goes from the first towards
// the others as far as something stands open (core/render/materials/instance.js). With the first alone an open door showed a pitch-black room and an open hood a pitch-black bay, whatever colour they had (2026-12-27).
//   1. The surface of the finest level is sampled (at least three places a triangle, one every 3 cm). From each, RAYS go out over its half space, more where the light falls straight (cosine). What meets nothing brings the
//      light of an overcast sky (the zenith three times the horizon, CIE) or of the ground, which is itself darker the nearer it lies under the car. What meets the car brings nothing, a pane lets through what its darkness says (_TINT, with the film on it: runtime/roles.js). With half for all of them the cabin was as light as if the windows were clear, and seen through them it lay like a mist behind the glass (2026-12-26).
//      _OPEN is that light, as a share of what the same place would get with the car away: [all shut, side doors open, hood and boot lid open].
//   2. The corners get those values with which the faces between them come nearest to the samples (least squares, "Least Squares Vertex Baking", Kavan 2011). Taken at the corners themselves, a large door would
//      be as dark as the gap its corners lie in. What nobody can see (it lies under another sheet) does not count.
//   3. The coarser levels take the mean of the finest one round about, so that nothing gets lighter or darker where the levels change. Paint takes it from both sides of a sheet: some cars have hoods and lids of two sheets,
//      and simplified, the inner one comes through the outer here and there. With its own value it showed as black islands on the hood (2026-12-26).
//   4. A car we make (made/glb.py), or one that was sent in without them, also gets what import.mjs gives the others: the colour of what is round a corner from afar, and how thick its piece is (_FAR, _SIZE; around.mjs). In all of them a thin strip gets the mean of what lies round it: that it is drawn as where a pixel is wider.
//   Wheels turn: theirs is what they see by themselves, all of one shape alike. What the arch takes from them depends on where a point of the wheel is at that moment: runtime, wheel.js.
import fs from 'node:fs'; import path from 'node:path'; import { createHash } from 'node:crypto'; import * as THREE from 'three';
import { readGlb } from '../../../../core/kit/binary.mjs'; import { isMain } from '../../../../core/site/site.mjs'; import { farColours, thickness, thinColours } from './around.mjs'; import { FILM, PANES } from '../runtime/roles.js';
const RAYS = 128, STEP = .03, START = .0012, GROUND = .22, REACH = [.004, .015, .045, .14], EVEN = .012, THROUGH = .02 /* as import.mjs */;
const sky = y => (1 + 2 * y) / 3;

/** the directions of one sample: cosine weighted, the Hammersley set, turned by a share of its own */
const SET = Array.from({ length: RAYS }, (_, i) => { let v = 0, f = .5; for (let k = i; k; k >>= 1, f /= 2) if (k & 1) v += f; const r = Math.sqrt((i + .5) / RAYS); return [r, v, Math.sqrt(1 - (i + .5) / RAYS)]; });
const chance = i => { const x = Math.sin(i * 12.9898 + 4.1) * 43758.5453; return x - Math.floor(x); };

/** what a node is a leaf of: 'door' (one gets in there), 'lid' (hood, boot), null */ export const leafOf = name => /^door_/.test(name) ? 'door' : /^(hood|trunk)$/.test(name) ? 'lid' : null;
/** the parts of a file in the frame of the car: { level, wheel (which one), pane, room (inside the car), P, N, I, prim, leaf, swing (of a leaf: from where it is shut to where it stands open) } */
export function parts(g) {
  const J = g.json, L = [], world = [], id = new Map(J.meshes.flatMap(m => m.primitives).map((p, i) => [p, i])), role = p => J.materials[p.material]?.extras?.role || J.materials[p.material]?.name, kind = p => J.materials[p.material]?.name;
  const local = n => new THREE.Matrix4().compose(new THREE.Vector3(...(n.translation || [0, 0, 0])), new THREE.Quaternion(...(n.rotation || [0, 0, 0, 1])), new THREE.Vector3(...(n.scale || [1, 1, 1])));
  const swing = (n, M) => { const j = n.extras?.joint; if (!j?.axis || !leafOf(n.name)) return null; return M.clone().multiply(new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(...j.axis).normalize(), j.limits[1])).multiply(M.clone().invert()); };
  const take = (n, M, level, S = swing(n, M)) => { if (n.mesh == null) return; const wheel = /^wheel_/.test(n.name) ? n.name.slice(6) : null, NM = new THREE.Matrix3().getNormalMatrix(M), v = new THREE.Vector3();
    for (const p of J.meshes[n.mesh].primitives) { const P = g.read(p.attributes.POSITION), N = g.read(p.attributes.NORMAL), I = p.indices == null ? Uint32Array.from({ length: P.length / 3 }, (_, i) => i) : g.read(p.indices, true); for (let i = 0; i < P.length; i += 3) { v.fromArray(P, i).applyMatrix4(M).toArray(P, i); v.fromArray(N, i).applyMatrix3(NM).normalize().toArray(N, i); }
      const r = role(p); L.push({ level, wheel, pane: r in PANES, clear: r === 'clear', room: r === 'interior' || n.name === 'cabin' || /^steering/.test(n.name), role: kind(p), P, N, I, prim: p, id: id.get(p), leaf: S && leafOf(n.name), swing: S, tint: p.attributes._TINT == null ? null : g.read(p.attributes._TINT) }); } };
  const walk = (i, M) => { const n = J.nodes[i], W = M.clone().multiply(local(n)); world[i] = W; take(n, W, 0); (n.extensions?.MSFT_lod?.ids ?? []).forEach((j, k) => { const f = J.nodes[j]; if (f.mesh != null) take({ ...f, name: n.name }, n.name === 'body' ? M.clone().multiply(local(f)) : W, k + 1); }); for (const c of n.children || []) walk(c, W); };
  for (const r of J.scenes[J.scene || 0].nodes) walk(r, new THREE.Matrix4()); return told(L);
}
/** many wheels are one shape: .own is the wheel each of its parts is worked out for, the front left one where that is among them */
export function told(L) {
  const own = new Map(), names = [...new Set(L.map(q => q.wheel).filter(Boolean))].sort((a, b) => (b === 'FL') - (a === 'FL')); for (const n of names) for (const q of L) if (q.wheel === n && !own.has(q.prim)) own.set(q.prim, n);
  for (const q of L) q.own = own.get(q.prim) ?? null; return L;
}
/** places spread evenly over the faces of a part: { p, n (as it is lit), g (straight out of the face), t (triangle), b (share of its corners), area } */
export function* places({ P, N, I }, step) {
  const at = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()], e = new THREE.Vector3(), f = new THREE.Vector3(), o = new THREE.Vector3();
  for (let t = 0; t < I.length; t += 3) {
    at.forEach((v, k) => v.fromArray(P, I[t + k] * 3)); o.crossVectors(e.subVectors(at[1], at[0]), f.subVectors(at[2], at[0])); const area = o.length() / 2; if (!(area > 1e-10)) continue; o.normalize();
    const n = Math.max(1, Math.min(24, Math.ceil(Math.max(Math.sqrt(2 * area) / step, Math.max(at[0].distanceTo(at[1]), at[1].distanceTo(at[2]), at[2].distanceTo(at[0])) / step / 4)))), B = n === 1 ? [[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]] : [];
    if (n > 1) for (let i = 0; i < n; i++) for (let j = 0; j < n - i; j++) { B.push([(i + 1 / 3) / n, (j + 1 / 3) / n]); if (j < n - i - 1) B.push([(i + 2 / 3) / n, (j + 2 / 3) / n]); }
    for (const [a, b] of B) { const c = 1 - a - b, p = [0, 0, 0], m = [0, 0, 0]; for (let k = 0; k < 3; k++) { p[k] = P[I[t] * 3 + k] * a + P[I[t + 1] * 3 + k] * b + P[I[t + 2] * 3 + k] * c; m[k] = N[I[t] * 3 + k] * a + N[I[t + 1] * 3 + k] * b + N[I[t + 2] * 3 + k] * c; }
      const l = Math.hypot(...m) || 1; for (let k = 0; k < 3; k++) m[k] /= l; const s = m[0] * o.x + m[1] * o.y + m[2] * o.z < 0 ? -1 : 1; yield { p, n: m, g: [o.x * s, o.y * s, o.z * s], t, b: [a, b, c], area: area / B.length }; }
  }
}
/** faces in boxes in boxes (split where the surfaces of the halves cost least), and the one question asked of them: does a ray meet anything at all */
export class Tree {
  constructor(L) {
    const n = L.reduce((s, q) => s + q.I.length / 3, 0), X = this.X = new Float64Array(n * 9), at = new Uint32Array(n), C = new Float64Array(n * 3), low = new Float64Array(n * 3), high = new Float64Array(n * 3); let k = 0; for (const { P, I } of L) for (const i of I) { X[k++] = P[i * 3]; X[k++] = P[i * 3 + 1]; X[k++] = P[i * 3 + 2]; }
    for (let i = 0; i < n; i++) { at[i] = i; for (let c = 0; c < 3; c++) { const a = X[i * 9 + c], b = X[i * 9 + 3 + c], d = X[i * 9 + 6 + c]; low[i * 3 + c] = Math.min(a, b, d); high[i * 3 + c] = Math.max(a, b, d); C[i * 3 + c] = (a + b + d) / 3; } }
    this.B = []; this.N = []; const BINS = 12, area = b => { const x = b[3] - b[0], y = b[4] - b[1], z = b[5] - b[2]; return x < 0 ? 0 : x * y + y * z + z * x; }, none = () => [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity], grow = (b, i) => { for (let c = 0; c < 3; c++) { if (low[i * 3 + c] < b[c]) b[c] = low[i * 3 + c]; if (high[i * 3 + c] > b[c + 3]) b[c + 3] = high[i * 3 + c]; } }, both = (a, b) => a.map((v, i) => i < 3 ? Math.min(v, b[i]) : Math.max(v, b[i]));
    const make = (from, to) => {
      const id = this.N.length / 2, b = none(), m = none(); this.N.push(0, 0); for (let i = from; i < to; i++) { grow(b, at[i]); for (let c = 0; c < 3; c++) { const v = C[at[i] * 3 + c]; if (v < m[c]) m[c] = v; if (v > m[c + 3]) m[c + 3] = v; } } this.B.push(...b); let best = to - from > 4 ? (to - from) * area(b) : 0, cut = null;
      if (best) for (let c = 0; c < 3; c++) { const w = m[c + 3] - m[c]; if (!(w > 1e-7)) continue; const N = new Uint32Array(BINS), Q = Array.from({ length: BINS }, none), bin = i => Math.min(BINS - 1, Math.floor((C[i * 3 + c] - m[c]) / w * BINS)); for (let i = from; i < to; i++) { const q = bin(at[i]); N[q]++; grow(Q[q], at[i]); }
        const right = [none()]; for (let q = BINS - 1; q > 0; q--) right.unshift(both(right[0], Q[q])); let l = none(), nl = 0; for (let q = 0; q < BINS - 1; q++) { l = both(l, Q[q]); nl += N[q]; const cost = area(b) * .5 + nl * area(l) + (to - from - nl) * area(right[q]); if (nl && nl < to - from && cost < best) { best = cost; cut = i => bin(i) <= q; } } }
      if (!cut) { this.N[id * 2] = from; this.N[id * 2 + 1] = -(to - from); return id; }
      let i = from, j = to - 1; while (i <= j) { if (cut(at[i])) i++; else { const t = at[i]; at[i] = at[j]; at[j--] = t; } } make(from, i); this.N[id * 2] = make(i, to); return id; // the first half follows its parent at once
    };
    if (n) make(0, n); this.B = Float64Array.from(this.B); this.N = Int32Array.from(this.N); const Y = new Float64Array(n * 9); for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) { const a = X[at[i] * 9 + c]; Y[i * 9 + c] = a; Y[i * 9 + 3 + c] = X[at[i] * 9 + 3 + c] - a; Y[i * 9 + 6 + c] = X[at[i] * 9 + 6 + c] - a; } this.X = Y; this.S = new Int32Array(128);
  }
  meets(ox, oy, oz, dx, dy, dz, near, far) {
    const { B, N, X, S } = this, ix = 1 / dx, iy = 1 / dy, iz = 1 / dz; if (!N.length) return false; let top = 0; S[top++] = 0;
    while (top) {
      const q = S[--top], b = q * 6; let a0 = (B[b] - ox) * ix, a1 = (B[b + 3] - ox) * ix, lo = a0 < a1 ? a0 : a1, hi = a0 < a1 ? a1 : a0; a0 = (B[b + 1] - oy) * iy; a1 = (B[b + 4] - oy) * iy; if (a0 > a1) { const t = a0; a0 = a1; a1 = t; } if (a0 > lo) lo = a0; if (a1 < hi) hi = a1; a0 = (B[b + 2] - oz) * iz; a1 = (B[b + 5] - oz) * iz; if (a0 > a1) { const t = a0; a0 = a1; a1 = t; } if (a0 > lo) lo = a0; if (a1 < hi) hi = a1;
      if (hi < near || lo > far || lo > hi + 1e-9) continue; const n = N[q * 2 + 1]; if (n >= 0) { S[top++] = N[q * 2]; S[top++] = q + 1; continue; }
      for (let i = N[q * 2], e = i - n; i < e; i++) { const t = i * 9, ex = X[t + 3], ey = X[t + 4], ez = X[t + 5], fx = X[t + 6], fy = X[t + 7], fz = X[t + 8], px = dy * fz - dz * fy, py = dz * fx - dx * fz, pz = dx * fy - dy * fx, det = ex * px + ey * py + ez * pz; if (det < 1e-14 && det > -1e-14) continue; const inv = 1 / det, tx = ox - X[t], ty = oy - X[t + 1], tz = oz - X[t + 2], u = (tx * px + ty * py + tz * pz) * inv; if (u < 0 || u > 1) continue; const qx = ty * ez - tz * ey, qy = tz * ex - tx * ez, qz = tx * ey - ty * ex, v = (dx * qx + dy * qy + dz * qz) * inv; if (v < 0 || u + v > 1) continue; const d = (fx * qx + fy * qy + fz * qz) * inv; if (d > near && d < far) return true; }
    }
    return false;
  }
}
/** the windows: how much of the light along a ray comes through those it meets */
export function windows(L) {
  const by = new Map(); for (const { P, I, tint, clear } of L) for (let t = 0; t < I.length; t += 3) { const dark = Math.round((tint?.[I[t]] ?? PANES[clear ? 'clear' : 'glass']) * 100) / 100, k = (1 - dark) ** (clear ? 1 : FILM); if (!by.has(k)) by.set(k, { P: [], I: [] }); const { P: p, I: i } = by.get(k); for (let c = 0; c < 3; c++) { i.push(p.length / 3); p.push(P[I[t + c] * 3], P[I[t + c] * 3 + 1], P[I[t + c] * 3 + 2]); } }
  const K = [...by].map(([through, q]) => [through, new Tree([q])]); return (ox, oy, oz, dx, dy, dz, far) => K.reduce((s, [through, tree]) => tree.meets(ox, oy, oz, dx, dy, dz, .002, far) ? s * through : s, 1);
}
/** the light that reaches a place, as a share of what would without the car. solid: a tree, panes: windows(); ground(x, z): the light on the ground there, null: no ground, the same from everywhere (a wheel by itself) */
export function light({ p, n, g }, solid, panes, ground, seed) {
  const x = Math.abs(n[0]) > .7 ? [0, 1, 0] : [1, 0, 0], a = [n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2], n[0] * x[1] - n[1] * x[0]], l = Math.hypot(...a); for (let k = 0; k < 3; k++) a[k] /= l; const b = [n[1] * a[2] - n[2] * a[1], n[2] * a[0] - n[0] * a[2], n[0] * a[1] - n[1] * a[0]], turn = chance(seed); let got = 0, most = 0;
  for (const [r, v, z] of SET) {
    const w = (v + turn) * Math.PI * 2, c = Math.cos(w) * r, s = Math.sin(w) * r, dx = a[0] * c + b[0] * s + n[0] * z, dy = a[1] * c + b[1] * s + n[1] * z, dz = a[2] * c + b[2] * s + n[2] * z, all = !ground ? 1 : dy > 0 ? sky(dy) : GROUND; most += all; if (dx * g[0] + dy * g[1] + dz * g[2] <= 0) continue; // into the face itself: the normal leans away from it
    const ox = p[0] + g[0] * START, oy = p[1] + g[1] * START, oz = p[2] + g[2] * START, far = ground && dy < 0 ? Math.max(0, oy / -dy) : 12; if (solid.meets(ox, oy, oz, dx, dy, dz, 0, far)) continue;
    got += all * (panes?.(ox, oy, oz, dx, dy, dz, far) ?? 1) * (ground && dy < 0 ? ground(ox + dx * far, oz + dz * far) : 1);
  }
  return got / most;
}
/** the same of a sheet that may be drawn from its back: some cars have them that way round, and the side one sees is the open one */
export function seen(s, ...how) { const v = light(s, ...how); if (v > .5) return v; const m = k => k.map(a => -a); return Math.max(v, light({ p: s.p, n: m(s.n), g: m(s.g) }, ...how)); }
/** what the ground round and under the car still gets, on a grid of 10 cm; a cell is worked out when it is asked for first */
export function groundOf(solid, L) {
  let x1 = 0, z0 = 0, z1 = 0; for (const { P } of L) for (let i = 0; i < P.length; i += 3) { x1 = Math.max(x1, Math.abs(P[i])); z0 = Math.min(z0, P[i + 2]); z1 = Math.max(z1, P[i + 2]); }
  const D = .1, E = 1.5, X = x1 + E, Z = z0 - E, w = Math.ceil(2 * X / D) + 1, h = Math.ceil((z1 + E - Z) / D) + 1, A = new Float32Array(w * h).fill(-1), of = q => A[q] >= 0 ? A[q] : (A[q] = light({ p: [q % w * D - X, 0, Math.floor(q / w) * D + Z], n: [0, 1, 0], g: [0, 1, 0] }, solid, null, () => 1, q), A[q]);
  return (x, z) => { const u = (x + X) / D, v = (z - Z) / D, i = Math.floor(u), j = Math.floor(v); if (i < 0 || j < 0 || i >= w - 1 || j >= h - 1) return 1; const a = u - i, b = v - j, q = j * w + i; return (of(q) * (1 - a) + of(q + 1) * a) * (1 - b) + (of(q + w) * (1 - a) + of(q + w + 1) * a) * b; };
}
/** the values of the corners with which the faces come nearest to the samples (conjugate gradients). S: [{ part, t, b, area, v }] */
function fit(L, S) {
  const id = new Map(), of = L.map(({ P, N }) => { const m = new Uint32Array(P.length / 3); for (let i = 0; i < m.length; i++) { const k = [0, 1, 2].map(c => Math.round(P[i * 3 + c] * 5e3)).join() + '/' + [0, 1, 2].map(c => Math.round(N[i * 3 + c] * 3)).join(); let j = id.get(k); if (j === undefined) id.set(k, j = id.size); m[i] = j; } return m; });
  const n = id.size, D = new Float64Array(n), B = new Float64Array(n), E = [], rows = S.map(s => { const { I } = L[s.part], m = of[s.part], c = [0, 1, 2].map(k => m[I[s.t + k]]), w = s.area * (.02 + Math.min(1, s.v / .06)); for (let k = 0; k < 3; k++) { D[c[k]] += w * s.b[k] ** 2; B[c[k]] += w * s.b[k] * s.v; } return [c, s.b, w]; });
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(); L.forEach(({ P, I }, q) => { for (let t = 0; t < I.length; t += 3) { a.fromArray(P, I[t] * 3); b.fromArray(P, I[t + 1] * 3); c.fromArray(P, I[t + 2] * 3); const X = [b.clone().sub(c), c.clone().sub(a), a.clone().sub(b)], area = X[0].clone().cross(X[1]).length() / 2; if (!(area > 1e-10)) continue;
    for (let k = 0; k < 3; k++) { const i = (k + 1) % 3, j = (k + 2) % 3, w = Math.max(1e-3 * area / (X[k].lengthSq() + 1e-9), -X[i].dot(X[j]) / (4 * area)) * EVEN * EVEN, u = of[q][I[t + i]], v = of[q][I[t + j]]; if (u === v) continue; E.push([u, v, w]); D[u] += w; D[v] += w; } } }); // how uneven a face may be over a centimetre
  const mul = x => { const y = new Float64Array(n); for (const [q, s, w] of rows) { const v = w * (x[q[0]] * s[0] + x[q[1]] * s[1] + x[q[2]] * s[2]); y[q[0]] += v * s[0]; y[q[1]] += v * s[1]; y[q[2]] += v * s[2]; } for (const [u, v, w] of E) { const d = w * (x[u] - x[v]); y[u] += d; y[v] -= d; } return y; };
  const x = new Float64Array(n).fill(.8), r = mul(x).map((v, i) => B[i] - v), z = r.map((v, i) => D[i] ? v / D[i] : 0), p = z.slice(); let rz = r.reduce((s, v, i) => s + v * z[i], 0); const first = rz;
  for (let k = 0; k < 400 && rz > first * 1e-8; k++) { const q = mul(p), s = rz / p.reduce((t, v, i) => t + v * q[i], 0); if (!Number.isFinite(s)) break; let m = 0; for (let i = 0; i < n; i++) { x[i] += s * p[i]; r[i] -= s * q[i]; z[i] = D[i] ? r[i] / D[i] : 0; m += r[i] * z[i]; } const f = m / rz; rz = m; for (let i = 0; i < n; i++) p[i] = z[i] + f * p[i]; }
  return of.map(m => Float32Array.from(m, i => Math.max(0, Math.min(1, x[i]))));
}
/** the mean of the finest level's samples round a place that look the same way */
function near(S) {
  const grids = new Map(), key = (i, j, k) => (i + 512) * 1048576 + (j + 512) * 1024 + k + 512, grid = cell => { let G = grids.get(cell); if (G) return G; grids.set(cell, G = new Map()); for (const s of S) { const k = key(...s.p.map(v => Math.floor(v / cell))); let a = G.get(k); if (!a) G.set(k, a = []); a.push(s); } return G; };
  return ({ p, n }, reach, both = false) => { for (const e of [reach, reach * 2, reach * 4]) { const cell = e * 2, G = grid(cell), c = p.map(v => Math.floor(v / cell)); let sum = 0, all = 0; for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++) for (const s of G.get(key(c[0] + i, c[1] + j, c[2] + k)) ?? []) { const turn = s.n[0] * n[0] + s.n[1] * n[1] + s.n[2] * n[2], f = both ? Math.abs(turn) : turn; if (f <= .2) continue; const d = ((s.p[0] - p[0]) ** 2 + (s.p[1] - p[1]) ** 2 + (s.p[2] - p[2]) ** 2) / (e * e); if (d > 4) continue; const w = s.area * f * f * Math.exp(-d) * (.02 + Math.min(1, s.v / .06)); sum += w * s.v; all += w; } if (all > 1e-9) return sum / all; } return null; };
}
/** the wheels that are worked out, one for each shape */ const looks = L => [...new Set(L.filter(q => q.own && q.wheel === q.own).map(q => q.wheel))].sort((a, b) => (b === 'FL') - (a === 'FL'));
/** a place, or a part, of a leaf that has swung open */
const swung = (s, M) => { const e = M.elements, way = ([x, y, z]) => [e[0] * x + e[4] * y + e[8] * z, e[1] * x + e[5] * y + e[9] * z, e[2] * x + e[6] * y + e[10] * z]; return { ...s, p: way(s.p).map((v, k) => v + e[12 + k]), n: way(s.n), g: way(s.g) }; };
const moved = q => { const P = new Float32Array(q.P.length), v = new THREE.Vector3(); for (let i = 0; i < P.length; i += 3) v.fromArray(q.P, i).applyMatrix4(q.swing).toArray(P, i); return { ...q, P }; };
/** values for every part of a file: parts with .open, and with .ajar, the same with the side doors and with the lids open, and what was found on the way */
export function work(L) {
  const fine = L.filter(q => q.level === 0), solid = fine.filter(q => !q.pane), tree = new Tree(solid), panes = windows(fine.filter(q => q.pane)), ground = groundOf(tree, fine), body = fine.filter(q => !q.wheel); let seed = 1;
  const sampled = (M, solid, panes, ground) => M.flatMap((q, part) => [...places(q, q.room ? STEP * 2 : STEP)].map(s => ({ ...s, part, v: seen(s, solid, q.pane ? null : panes, ground, seed++) })));
  const S = sampled(body, tree, panes, ground); fit(body, S).forEach((a, i) => { body[i].open = a; });
  const few = []; S.forEach((s, i) => { const last = S[i - 1], n = last?.part === s.part && last.t === s.t ? last.nth + 1 : 0; s.nth = n; if (n % 4) few.at(-1).area += s.area; else few.push({ ...s }); }); // of every face one place in four, each for its neighbours too: how light it gets in there need not be known as finely as where the shade ends
  const ajar = ['door', 'lid'].map(leaf => { // what is in the open anyway stays as it is
    if (!body.some(q => q.leaf === leaf)) return null; const now = fine.map(q => q.leaf === leaf ? moved(q) : q), tree = new Tree(now.filter(q => !q.pane)), panes = windows(now.filter(q => q.pane)); let seed = 1;
    const T = few.map(s => { const q = body[s.part]; seed++; return s.v > .7 || q.pane ? s : { ...s, v: Math.max(s.v, seen(q.leaf === leaf ? swung(s, q.swing) : s, tree, panes, ground, seed)) }; }); return { T, at: fit(body, T) }; });
  body.forEach((q, i) => { q.ajar = ajar.map(a => a?.at[i] ?? null); });
  // a wheel by itself, one of each shape, and all in their places (for the far levels of the body, which have them on)
  const by = new Map(looks(fine).map(n => { const one = fine.filter(q => q.wheel === n && q.own === n), S = sampled(one, new Tree(one.filter(q => !q.pane)), null, null); fit(one, S).forEach((a, i) => { for (const q of fine) if (q.prim === one[i].prim) q.open = a; }); return [n, S]; })), own = [...by.values()].flat(), alone = new Map([...by].map(([n, S]) => [n, near(S)]));
  const placed = sampled(fine.filter(q => q.wheel), tree, panes, ground), all = near([...S, ...placed]), wide = ajar.map(a => a && near([...a.T, ...placed]));
  for (const q of L.filter(q => q.level)) { const from = near => fit([q], [...places(q, STEP)].map(s => ({ ...s, part: 0, v: near(s, REACH[q.level], q.role === 'paint') ?? .8 })))[0]; q.open = q.wheel && q.wheel !== q.own ? null : from(q.wheel ? alone.get(q.wheel) ?? alone.values().next().value : all); if (q.level === 1 && !q.wheel) q.ajar = wide.map(a => a && from(a)); } // from the third level on nothing opens
  for (const q of L) q.open ??= L.find(o => o.wheel === q.own && o.prim === q.prim)?.open; return { samples: S.length, own, placed, S };
}
/** _FAR and _SIZE: of a car that has no pictures all of them (own), of the others what a thin strip becomes from afar */
function surroundings(J, L, own, read) {
  const M = p => J.materials[p.material], colour = shut => q => { const m = M(q.prim), [r, g, b] = m.pbrMetallicRoughness?.baseColorFactor ?? [1, 1, 1], paint = (m.extras?.role ?? m.name) === 'paint' /* what the contract says, and what the game goes by (runtime/forms.js). It asked for a mark only our own cars have, and three cars that were sent in had the white under their paint baked as their colour: they turned white from 30 m on (2026-12-27) */, more = shut && q.role === 'glass' ? THROUGH : 0; return paint ? [0, 0, 0, 1] : [r + more, g + more, b + more, 0]; };
  for (const [level, whole] of [[0, 1], [1, 1], [2, 0]]) for (const wheel of [null, ...looks(L)]) { const G = L.filter(q => q.level === level && q.wheel === wheel && (q.own ?? null) === wheel && q.role !== 'far').map(q => Object.assign(q, { pos: q.P, idx: q.I })); if (!G.length) continue; if (own) { farColours(G, colour(!whole)); for (const q of G) q.size = null; thickness(G); } else { if (G.some(q => q.prim.attributes._FAR == null || q.prim.attributes._SIZE == null)) continue; for (const q of G) { q.far = read(q.prim.attributes._FAR); q.size = read(q.prim.attributes._SIZE); } }
    thinColours(G); for (const q of G) q.rows = { _FAR: [q.far, 'VEC4'], _SIZE: [q.size, 'SCALAR'] }; }
}
/** the three numbers of every corner, a byte each: with what fills the four up as long as the one number that stood there before */
const three = q => { const a = new Uint8Array(q.open.length * 3); for (let i = 0; i < q.open.length; i++) for (let k = 0; k < 3; k++) a[i * 3 + k] = Math.round((k ? Math.max(q.open[i], q.ajar?.[k - 1]?.[i] ?? 0) : q.open[i]) * 255); return a; };
/** what each corner gets with all shut, out of a file that says one number a corner or three */ const shutOf = (g, i) => { if (i == null) return null; const a = g.read(i), n = a.length / g.json.accessors[i].count; return n === 1 ? a : a.filter((_, k) => k % n === 0); };
const BYTES = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 }, NUMBERS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };
/** the numbers of a file laid anew, given: accessor -> what stands there now ({ bytes, and what its entry says }). What nobody reads any more goes, what is there twice is there once, an index of fewer than 65535 corners takes two bytes a corner and a
 *  colour from afar two a channel: a car of 25,000 triangles came to 1.9 MB before and to 1.4 after, with the same picture. The same numbers always give the same file */
function laid(J, bin, given) {
  const rows = new Map() /* one row for all that is laid the same way, and an entry says where in it its own numbers begin: a row for each came to 96 KB of words in a car of 1,356 entries (2026-12-27) */, kept = new Map(), index = new Set(J.meshes.flatMap(m => m.primitives.map(p => p.indices))), corner = new Set(J.meshes.flatMap(m => m.primitives.flatMap(p => Object.values(p.attributes)))), far = new Set(J.meshes.flatMap(m => m.primitives.map(p => p.attributes._FAR)));
  const put = (bytes, more) => { const way = JSON.stringify(more), key = way + createHash('sha1').update(bytes).digest('hex'); if (!rows.has(way)) rows.set(way, { i: rows.size, more, parts: [], length: 0 }); const row = rows.get(way); if (!kept.has(key)) { kept.set(key, row.length); const pad = -bytes.length & 3; row.parts.push(bytes, Buffer.alloc(pad)); row.length += bytes.length + pad; } return { bufferView: row.i, ...(kept.get(key) ? { byteOffset: kept.get(key) } : {}) }; };
  J.accessors.forEach((A, i) => {
    if (A.sparse || A.bufferView == null && !given.has(i)) throw Error('a row of numbers that is not written out'); const g = given.get(i); let raw, el;
    if (g) { ({ bytes: raw } = g); Object.assign(A, g.says); el = BYTES[A.componentType] * NUMBERS[A.type]; } else { const V = J.bufferViews[A.bufferView], from = (V.byteOffset || 0) + (A.byteOffset || 0); el = BYTES[A.componentType] * NUMBERS[A.type]; const step = V.byteStride || el; if (step === el) raw = bin.subarray(from, from + A.count * el); else { raw = Buffer.alloc(A.count * el); for (let k = 0; k < A.count; k++) bin.copy(raw, k * el, from + k * step, from + k * step + el); } }
    delete A.byteOffset; const floats = () => new Float32Array(Uint8Array.from(raw).buffer), short = (a, says) => { raw = Buffer.from(a.buffer); Object.assign(A, says); el = 2 * NUMBERS[A.type]; };
    if (index.has(i) && A.componentType === 5125) { const a = new Uint32Array(Uint8Array.from(raw).buffer); if (a.every(v => v < 65535)) short(Uint16Array.from(a), { componentType: 5123 }); }
    else if (far.has(i) && A.componentType === 5126) { const a = floats(); if (a.every(v => v >= 0 && v <= 1)) short(Uint16Array.from(a, v => Math.round(v * 65535)), { componentType: 5123, normalized: true }); }
    if (corner.has(i)) { const wide = el + (-el & 3); if (wide !== el) { const b = Buffer.alloc(A.count * wide); for (let k = 0; k < A.count; k++) raw.copy(b, k * wide, k * el, k * el + el); raw = b; } Object.assign(A, put(raw, { byteStride: wide, target: 34962 })); } else Object.assign(A, put(raw, index.has(i) ? { target: 34963 } : {}));
    for (const k of ['min', 'max']) if (A[k] && A.componentType === 5126) A[k] = A[k].map(v => +v.toPrecision(9)) /* as many figures as such a number has */;
  });
  const pictures = (J.images ?? []).filter(m => m.bufferView != null).map(m => { const V = J.bufferViews[m.bufferView]; return [m, bin.subarray(V.byteOffset || 0, (V.byteOffset || 0) + V.byteLength)]; }), out = []; let off = 0; J.bufferViews = [];
  const lay = (parts, length, more) => { J.bufferViews.push({ buffer: 0, byteOffset: off, byteLength: length, ...more }); const pad = -length & 3; out.push(...parts, Buffer.alloc(pad)); off += length + pad; return J.bufferViews.length - 1; };
  for (const { parts, length, more } of rows.values()) lay(parts, length, more);
  const seen = new Map(); for (const [m, bytes] of pictures) { const key = createHash('sha1').update(bytes).digest('hex'); if (!seen.has(key)) seen.set(key, lay([bytes], bytes.length, {})); m.bufferView = seen.get(key); }
  J.buffers = [{ byteLength: off }]; return Buffer.concat(out);
}
/** the file with the values in it: { bytes, changed } */
export function written(file, L) {
  const b = fs.readFileSync(file), jl = b.readUInt32LE(12), J = JSON.parse(b.subarray(20, 20 + jl).toString('utf8')), bin = b.subarray(20 + jl + 8, 20 + jl + 8 + b.readUInt32LE(20 + jl)), given = new Map(), done = new Set();
  const prims = J.meshes.flatMap(m => m.primitives), own = J.asset.generator === 'goose made cars' || !J.images && prims.every(p => p.attributes._FAR == null || J.materials[p.material].name === 'far'); if (own || !prims.some(p => p.attributes._OPEN != null)) /* once: a mean of means runs on */ surroundings(J, L, own, readGlb(file).read);
  for (const q of L) { const i = q.id, p = prims[i]; if (done.has(i)) continue; done.add(i);
    for (const [key, [values, type]] of Object.entries({ ...q.rows, _OPEN: [three(q), 'VEC3'] })) { const a = type === 'VEC3' ? values : Float32Array.from(values), says = { count: q.P.length / 3, type, ...(type === 'VEC3' ? { componentType: 5121, normalized: true } : { componentType: 5126, normalized: false }) }; given.set(J.accessors.length, { bytes: Buffer.from(a.buffer, a.byteOffset, a.byteLength), says }); p.attributes[key] = J.accessors.length; J.accessors.push({}); } }
  if (done.size !== prims.length) throw Error(`${file}: ${prims.length - done.size} parts belong to no node`);
  // entries nobody points at any more
  const used = [...new Set([...prims.flatMap(p => [p.indices, ...Object.values(p.attributes)]), ...(J.skins ?? []).map(s => s.inverseBindMatrices), ...(J.animations ?? []).flatMap(a => a.samplers.flatMap(s => [s.input, s.output]))].filter(i => i != null))].sort((x, y) => x - y), to = new Map(used.map((i, k) => [i, k])), rows = new Map(used.filter(i => given.has(i)).map(i => [to.get(i), given.get(i)]));
  J.accessors = used.map(i => J.accessors[i]); for (const p of prims) { if (p.indices != null) p.indices = to.get(p.indices); for (const k in p.attributes) p.attributes[k] = to.get(p.attributes[k]); } for (const s of J.skins ?? []) if (s.inverseBindMatrices != null) s.inverseBindMatrices = to.get(s.inverseBindMatrices); for (const a of J.animations ?? []) for (const s of a.samplers) { s.input = to.get(s.input); s.output = to.get(s.output); }
  const body = laid(J, bin, rows); let js = Buffer.from(JSON.stringify(J)); js = Buffer.concat([js, Buffer.alloc(-js.length & 3, 32)]); const head = Buffer.alloc(20), mid = Buffer.alloc(8); head.writeUInt32LE(0x46546c67, 0); head.writeUInt32LE(2, 4); head.writeUInt32LE(28 + js.length + body.length, 8); head.writeUInt32LE(js.length, 12); head.writeUInt32LE(0x4e4f534a, 16); mid.writeUInt32LE(body.length, 0); mid.writeUInt32LE(0x004e4942, 4);
  const bytes = Buffer.concat([head, js, mid, body]); return { bytes, changed: !bytes.equals(b) };
}
export function shade(file, to = file) { const L = parts(readGlb(file)), found = work(L), out = written(file, L); if (out.changed || to !== file) { fs.mkdirSync(path.dirname(to), { recursive: true }); fs.writeFileSync(to, out.bytes); } return { L, found, changed: out.changed, bytes: out.bytes.length }; }

/** m2 of paint of each level that lies in the open and is baked nearly black all the same: where a sheet that nobody saw came through the outer one when the level was simplified. As long as both have one colour nobody notices, and in the finest level it never shows (2026-12-26: the hood of a sedan, .81 m2 at LOD2) */
export function black(file, dark = .12) { const g = readGlb(file), L = parts(g); return [0, 1, 2].map(level => { const M = L.filter(q => q.level === level && q.role !== 'far'); if (!M.length) return 0; let bad = 0, round = null; const about = () => { const tree = new Tree(M.filter(q => !q.pane)); return [tree, windows(M.filter(q => q.pane)) /* what lies behind a dark window is not in the open */, groundOf(tree, M)]; }; // most cars have no dark place, and need none of it
  for (const q of M) { if (q.role !== 'paint' && q.role !== 'body' || q.wheel || q.prim.attributes._OPEN == null) continue; const O = shutOf(g, q.prim.attributes._OPEN); let i = 0; for (const s of places(q, .06)) { const n = i++; if (s.b[0] * O[q.I[s.t]] + s.b[1] * O[q.I[s.t + 1]] + s.b[2] * O[q.I[s.t + 2]] < dark && seen(s, ...round ??= about(), n) >= .5) bad += s.area; } } return bad; }); }

/** the mean colour of the skin of each level as it is painted near by and as it is drawn from afar (_FAR; without it what runtime/forms.js puts there): { near, far: [r, g, b of what is not paint, share of paint] }, over what lies in the open and does not look down */
export function tones(file) {
  const g = readGlb(file), J = g.json, S = [0, 1, 2, 3].map(() => ({ near: [0, 0, 0, 0], far: [0, 0, 0, 0], area: 0, bare: 0 })), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  for (const q of parts(g)) { const m = J.materials[q.prim.material], role = m.extras?.role ?? m.name; if (q.room || q.wheel || /^(liner|under|interior|tyre|wheel|rim)$/.test(role)) continue;
    const { _FAR, _OPEN } = q.prim.attributes, F = _FAR == null ? null : g.read(_FAR), O = shutOf(g, _OPEN), [r, green, blue] = m.pbrMetallicRoughness?.baseColorFactor ?? [1, 1, 1], own = role === 'paint' ? [0, 0, 0, 1] : [r, green, blue, 0], s = S[q.level];
    for (let t = 0; t < q.I.length; t += 3) { const f = [q.I[t], q.I[t + 1], q.I[t + 2]]; a.fromArray(q.P, f[0] * 3); b.fromArray(q.P, f[1] * 3).sub(a); c.fromArray(q.P, f[2] * 3).sub(a); b.cross(c); const l = b.length(); if (b.y < -.7 * l) continue; const w = l / 2 * (O ? ((O[f[0]] + O[f[1]] + O[f[2]]) / 3) ** 2 : 1);
      s.area += w; if (!F && role !== 'paint' && m.pbrMetallicRoughness?.baseColorTexture) s.bare += w; for (let k = 0; k < 4; k++) { s.near[k] += own[k] * w; s.far[k] += (F ? (F[f[0] * 4 + k] + F[f[1] * 4 + k] + F[f[2] * 4 + k]) / 3 : own[k]) * w; } } }
  return S.map(({ near, far, area, bare }) => ({ near: near.map(v => v / (area || 1)), far: far.map(v => v / (area || 1)), bare: bare / (area || 1) }));
}
/** does a car keep its colour from afar? -> what is wrong, in words; nothing: []. All 17 kinds of 2026-12-27 keep at least .45 of their paint and get at most .05 lighter; the three that turned white kept 0 and got .5 lighter */
export function faded(file) {
  const T = tones(file), [{ near }] = T, light = c => (c[0] + c[1] + c[2]) / 3, bad = [];
  T.forEach(({ far, bare }, i) => { const kept = near[3] ? far[3] / near[3] : 1, more = light(far) - light(near); if (kept < .4 || more > .1) bad.push(`LOD${i}가 멀리서 제 색을 잃음 (칠의 몫 ${near[3].toFixed(2)} → ${far[3].toFixed(2)}, 칠이 아닌 색 ${light(near).toFixed(2)} → ${light(far).toFixed(2)})`); if (bare > .02) bad.push(`LOD${i}에서 그림을 입힌 면에 멀리서 본 색(_FAR)이 없음`); });
  return bad;
}

const [first, ...rest] = process.argv.slice(2);
if (isMain(import.meta.url) && first !== 'all') { const t = performance.now(), to = rest[0] ?? first; console.log(path.basename(to), '그늘을 굽는다. 끝날 때까지 말이 없고 몇 분 걸린다(붐비는 컴퓨터에서는 10분도 넘는다)'); const r = shade(first, to); console.log(path.basename(to), r.found.samples, 'samples', r.bytes, 'bytes', Math.round(performance.now() - t) / 1000, 's'); }
else if (isMain(import.meta.url)) { // each kind in a process of its own, as many at once as the laptop has to spare
  const { spawn } = await import('node:child_process'), { limits } = await import('../../../../core/site/limits.mjs'), { root } = await import('../../../../core/site/site.mjs'), { selected, domains } = await import('../../../../core/site/assets.mjs'), { fleet, chosen } = await import('../schema/fleet.mjs'), { storeFleet } = await import('./register.mjs');
  const site = selected(), { list } = fleet(site), dir = path.join(root, '.cache/vehicle-shade'), ids = Object.keys(list.kinds).filter(k => list.kinds[k].model && !list.kinds[k].of && list.kinds[k].class !== 'board' && (!rest.length || rest.includes(k))), jobs = ids.flatMap(id => { const { dir: from, asset } = site.catalog.get(chosen(site).kinds[id].asset), to = path.join(dir, list.kinds[id].model), beside = what => to.replace(/\.glb$/, what); fs.mkdirSync(path.dirname(to), { recursive: true }); fs.copyFileSync(path.join(from, 'measurements.json'), beside('.json'));
    for (const role of ['head', 'tail']) if (asset.files[role]) fs.copyFileSync(path.join(from, asset.files[role].path), beside(`-${role}.glb`)); // lamps give light themselves
    return [[path.join(from, 'model.glb'), to], ...(asset.files.near ? [[path.join(from, asset.files.near.path), beside('-near.glb')]] : [])]; }).sort((a, b) => fs.statSync(b[0]).size - fs.statSync(a[0]).size); // the longest first: else all wait for one at the end
  await Promise.all(Array.from({ length: limits().threads }, async () => { for (let j; (j = jobs.shift());) await new Promise((ok, no) => spawn(process.execPath, [import.meta.filename, ...j], { stdio: 'inherit' }).on('exit', c => c ? no(Error(j[0])) : ok())); }));
  await storeFleet(dir, domains, selected(), ids, list); await (await import('./variations.mjs')).renew(); fs.rmSync(dir, { recursive: true }); console.log(ids.length, 'kinds');
}
