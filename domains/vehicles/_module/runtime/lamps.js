// The lamps of a vehicle. Which of them are on is one whole number a car (LAMP, added up), carried in the values each instance is sent anyway; which part of a lamp cluster shines for it is worked out in the shader
// (core/render/materials/instance.js, signals). No mesh, no material and no light of their own.
//   bits(state) -> number     state: { tail, low, high, brake, left, right, reverse } true or false
//   beat(t, phase)            whether an indicator is in the bright half of its beat, t in s
//   clusters(meshes) -> { lamp, tail }, place(cluster, x, y) -> [a, v]     where in its cluster a point lies. a: MID - u on the left side, u - MID on the right, u 0..1 from the outer end inwards; v 0..1 upwards from
//                       the lower to the upper edge of the lamp THERE (a lamp that rises towards the side of the car has its zones rise with it). Across the middle of the car a runs through 0, that is through u larger than any
//                       lamp's: a bar from side to side is one long triangle, and with u itself carried across it the values of the outer end came up in the middle
// A model drawn with one piece of glass for the whole rear cluster has its zones shared out by ZONES. A model with lamps of their own gives those the roles turn and reverse (pipeline/trucks.mjs); a sign on the roof has the role sign (pipeline/taxi.mjs).
export const LAMP = { tail: 1, low: 2, high: 4, brake: 8, left: 16, right: 32, reverse: 64, day: 128, red: 262144, blue: 524288, leftWorks: 1048576, rightWorks: 2097152 }; // leftWorks: the left indicator is at work, though it may be dark at this moment (burn). red, blue: the light bar of a police car, above the two numbers below (TURN, BRAKE)
// day: the running lights in front, by day, when nothing else is on
export const bits = s => { let n = 0; for (const k in LAMP) if (s[k]) n |= LAMP[k]; return n; };
/** what a car on the road has on without anybody asking. dim (core/render/sky.js): it is night, or the sun is behind the clouds: headlamps and tail lamps; under a clear sky the day lamps */ export const running = dim => dim ? LAMP.tail | LAMP.low : LAMP.day;
// Over the bits stand two numbers of 0 to 31, how much is missing of the indicator (of diodes: how far it still has to run outwards) and of the brake lamps: 0 is all of it, so that the bits alone mean lamps fully on
const TURN = 256, BRAKE = 8192, FULL = 31;
export const levels = code => ({ turn: code & 48 ? 1 - (code / TURN | 0) % 32 / FULL : 0, brake: code & 8 ? 1 - (code / BRAKE | 0) % 32 / FULL : 0 });
/** lamps are not on or off at once: a bulb takes a tenth of a second to glow and to cool, an indicator of diodes runs outwards. q keeps where they stand; dt s since the last time. -> the number for the car */
/** s for which an indicator counts as at work after its last light: longer than the dark half of a beat. A day lamp that turns amber stays dark so long instead of flashing white in between */
export const HUSH = .5;
export function burn(q, code, dt, led) {
  const g = q.burning ??= { turn: 0, brake: 0, side: 0, hush: 0 }, turn = code & 48, brake = code & 8; if (turn) { g.side = turn; g.hush = HUSH; } else g.hush -= dt;
  const go = (x, on) => x + ((on ? 1 : 0) - x) * (1 - Math.exp(-dt / (on ? .045 : .075)));
  if (led) { g.turn = turn ? Math.min(1, g.turn + dt / .17) : 0; g.brake = brake ? 1 : 0; } else { g.turn = go(g.turn, turn); g.brake = go(g.brake, brake); }
  let out = code & ~56; if (g.hush > 0) out += (g.side & 16 ? LAMP.leftWorks : 0) + (g.side & 32 ? LAMP.rightWorks : 0); if (g.turn > .04) out += g.side + TURN * Math.round(FULL * (1 - g.turn)); if (g.brake > .04) out += 8 + BRAKE * Math.round(FULL * (1 - g.brake)); return out;
}
/** the bits of a light bar that is on: red and blue by turns, two flashes each */
export const flashing = (t, phase = 0) => { const k = (t * 1.6 + phase) % 1, half = k < .5, p = k % .5 * 2; return p < .3 || p > .4 && p < .7 ? half ? LAMP.red : LAMP.blue : 0; };
export const beat = (t, phase = 0) => (t * 1.5 + phase) % 1 < 0.5; // 90 a minute, within the 60 to 120 of the rules
const RED = [1, 0.05, 0.03], AMBER = [1, 0.36, 0.03], WHITE = [1, 0.93, 0.82], MID = 10, ALL = [-99, 99, -99, 99], LOW = 0.3; // LOW: the lower part of a rear cluster is the indicator and the reversing lamp
/** a zone in u (from the outer end inwards) and v as the shader reads it (|a| - 1) */
const zone = (u0, u1, v0, v1) => [MID - 1 - u1, MID - 1 - u0, v0, v1];
/** role (list.js ROLES), bit (any of them), unless (none of these), side (1 left, -1 right, 0 both), zone [u from, to, v from, to] (u counted from 0 at the outer end), colour, how bright by day and by night */
export const signals = [
  { role: 7, bit: LAMP.tail, side: 0, zone: zone(-1, 99, LOW, 2), colour: RED, day: 0.35, night: 2.2 }, // not the third brake lamp, high above the cluster: it burns for the brake alone
  { role: 7, bit: LAMP.brake, side: 0, zone: zone(-1, 99, LOW, 99), colour: RED, day: 2.6, night: 5 },
  { role: 7, bit: LAMP.reverse, side: 0, zone: zone(0.6, 1.02, -0.5, LOW), colour: WHITE, day: 2, night: 4 },
  { role: 6, bit: LAMP.tail, side: 0, zone: zone(0.2, 99, -9, 9), colour: WHITE, day: 0, night: 6 },
  { role: 6, bit: LAMP.low, side: 0, zone: zone(0.2, 0.65, -9, 9), colour: WHITE, day: 2.2, night: 3 },
  { role: 6, bit: LAMP.high, side: 0, zone: zone(0.65, 99, -9, 9), colour: WHITE, day: 4, night: 10 },
  { role: -3, bit: LAMP.tail, side: 0, zone: ALL, colour: WHITE, day: 0.25, night: 1.6 }, // a sign on the roof (a taxi's)
  { role: -4, bit: LAMP.red, side: 0, zone: ALL, colour: [1, .04, .03], day: 9, night: 12 }, { role: -5, bit: LAMP.blue, side: 0, zone: ALL, colour: [.05, .16, 1], day: 11, night: 14 },
  { role: -2, bit: LAMP.reverse, side: 0, zone: ALL, colour: WHITE, day: 2, night: 4 },
  ...[[LAMP.left, 1], [LAMP.right, -1]].flatMap(([bit, side]) => [
    { role: 7, bit, side, zone: zone(-1, 0.6, -0.5, LOW), colour: AMBER, day: 3, night: 4 },
    { role: 6, bit, side, zone: zone(-1, 0.2, -9, 9), colour: AMBER, day: 3, night: 4 },
    { role: -1, bit, side, zone: ALL, colour: AMBER, day: 3, night: 4 }]),
];
/** the lamps of the cars we make, from LOD0 on (../pipeline/made: lamps.py far): each piece a role of its own, no zones. Their light is that of the units right in front of the eye (made.js POWER), as it looks from where one changes into the other */
const DAY = LAMP.day | LAMP.tail | LAMP.low;
export const madeSignals = [
  ...[[LAMP.left, LAMP.leftWorks, 1], [LAMP.right, LAMP.rightWorks, -1]].flatMap(([bit, works, side]) => [
    { role: -6, bit: DAY, unless: bit | works, side, zone: ALL, colour: WHITE, day: 3, night: 1.8 }, { role: -6, bit, side, zone: ALL, colour: AMBER, day: 3, night: 2.4 }, { role: -10, bit, side, zone: ALL, colour: AMBER, day: 3.3, night: 2.5 }]),
  { role: -7, bit: LAMP.low, side: 0, zone: ALL, colour: WHITE, day: 4.6, night: 6 }, { role: -8, bit: LAMP.high, side: 0, zone: ALL, colour: WHITE, day: 6.6, night: 9 },
  { role: -9, bit: LAMP.tail, side: 0, zone: ALL, colour: RED, day: .45, night: .55 }, { role: -9, bit: LAMP.brake, side: 0, zone: ALL, colour: RED, day: 3.7, night: 4.2 },
  { role: -10, bit: LAMP.reverse, side: 0, zone: ALL, colour: WHITE, day: 3.5, night: 2.9 }, { role: -2, bit: LAMP.reverse, side: 0, zone: ALL, colour: WHITE, day: 3.5, night: 2.9 }, ...[[LAMP.left, 1], [LAMP.right, -1]].map(([bit, side]) => ({ role: -1, bit, side, zone: ALL, colour: AMBER, day: 3.3, night: 2.5 })), // the last three: of a car that is given to us, with lamps apart
  { role: -11, bit: LAMP.tail, side: 0, zone: ALL, colour: RED, day: .1, night: .1 },
  signals.find(s => s.role === -3), // a sign on the roof: what a variation wears is drawn with the skin of its car
];

const SIDE = { lamp: 'front', tail: 'rear' };
/** the box of the front and of the rear cluster of one side, from [x, y, weight, half the car's width] of what they are drawn with; a tenth of the area at each end (a reflector low in the bumper, a third brake lamp) does not count.
 *  own: what the car's file says of them (docs/values.md 14-10). above (m): reflectors in the bumper reach up to there and are no part of the lamps; edges 'straight': of lamps that are a few large faces, along which v would bend from corner to corner */
export function clusters(rows, own) {
  const out = {}; for (const role of ['lamp', 'tail']) { const L = (rows[role] || []).filter(q => Math.abs(q[0]) > q[3] * 0.35 && q[1] > (own?.[SIDE[role]]?.above ?? (role === 'tail' ? 0 : -Infinity))); if (!L.length) continue; if (role === 'lamp') main(L);
    const span = k => { const S = L.map(q => [k ? q[1] : Math.abs(q[0]), q[2]]).sort((a, b) => a[0] - b[0]), all = S.reduce((s, q) => s + q[1], 0), at = share => { let w = 0; for (const q of S) if ((w += q[1]) >= share * all) return q[0]; return S.at(-1)[0]; }; return [at(k ? 0.1 : 0.03), at(k ? 0.9 : 0.97)]; };
    const [x0, x1] = span(0), [y0, y1] = span(1), pad = (y1 - y0) * 0.12, c = out[role] = { inner: x0, outer: x1 + 0.01, low: y0 - pad, high: y1 + pad };
    const far = (y1 - y0) * 0.35; c.edge = edges(L.filter(q => q[1] >= y0 - far && q[1] <= y1 + far), c, own?.[SIDE[role]]?.edges === 'straight'); c.cover = shell(L.filter(q => q[1] >= y0 - far && q[1] <= y1 + far), c, role === 'lamp' ? 1 : -1); } // the ends of a lamp that rises lie outside its box; the third brake lamp and a reflector lie further off
  return out;
}
/** the smooth cover over a cluster, z = c0 + c1 u + c2 v + c3 u² + c4 v² + c5 uv in metres out of the car (core/render/materials/lens.js): through the points that stand out furthest, by least squares */
function shell(L, c, out) {
  const U = 9, V = 5, top = new Map(); for (const q of L) { if (q.length < 5) continue; const [a, v] = place(c, Math.abs(q[0]), q[1]), u = MID - a; if (u < 0 || u > 1 || v < 0 || v > 1) continue; const k = Math.min(U - 1, u * U | 0) + U * Math.min(V - 1, v * V | 0), z = q[4] * out; if (!(top.get(k)?.[2] >= z)) top.set(k, [u, v, z]); }
  if (top.size < 6) return [0, 0, 0, 0, 0, 0]; const n = 6, A = Array.from({ length: n }, (_, i) => Array.from({ length: n + 1 }, (_, j) => i === j ? (i > 2 ? .15 : 1e-4) : 0));
  const S = [...top.values()], mean = S.reduce((s, q) => s + q[2], 0) / S.length; for (const [u, v, z] of S) { const f = [1, u, v, u * u, v * v, u * v]; for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) A[i][j] += f[i] * f[j]; A[i][n] += f[i] * (z - mean); } }
  for (let i = 0; i < n; i++) { let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r; [A[i], A[p]] = [A[p], A[i]]; for (let r = 0; r < n; r++) if (r !== i) { const f = A[r][i] / A[i][i]; for (let j = i; j <= n; j++) A[r][j] -= f * A[i][j]; } }
  const x = A.map((r, i) => r[n] / r[i]); x[0] += mean; return x;
}
/** of lamps one above the other with 4 cm and more between them, only those of the largest area stay in the list */
function main(L) {
  const S = L.sort((a, b) => a[1] - b[1]), G = [[]]; for (const q of S) { const g = G.at(-1); if (g.length && q[1] - g.at(-1)[1] > .04) G.push([q]); else g.push(q); }
  const best = G.sort((a, b) => b.reduce((s, q) => s + q[2], 0) - a.reduce((s, q) => s + q[2], 0))[0].slice(); L.length = 0; L.push(...best);
}
/** the lower and the upper edge of a cluster in STEPS steps from its outer end to its inner one: of each step the span of what is drawn there (a twentieth of the area at each end left out), smoothed over the neighbours */
const STEPS = 10;
function edges(L, c, straight) {
  const B = Array.from({ length: STEPS }, () => []); for (const q of L) { const u = (c.outer - Math.abs(q[0])) / Math.max(0.05, c.outer - c.inner); if (u >= 0 && u <= 1) B[Math.min(STEPS - 1, Math.floor(u * STEPS))].push(q); }
  const E = B.map(b => { if (!b.length) return null; const S = b.sort((p, q) => p[1] - q[1]), all = S.reduce((s, q) => s + q[2], 0), at = share => { let w = 0; for (const q of S) if ((w += q[2]) >= share * all) return q[1]; return S.at(-1)[1]; }; return [at(0.05), at(0.95)]; });
  if (straight) { const I = E.flatMap((e, i) => e ? [i] : []), n = I.length, mi = I.reduce((s, i) => s + i, 0) / n, F = [0, 1].map(k => { const m = I.reduce((s, i) => s + E[i][k], 0) / n, b = I.reduce((s, i) => s + (i - mi) * (E[i][k] - m), 0) / Math.max(1e-6, I.reduce((s, i) => s + (i - mi) ** 2, 0)); return i => m + b * (i - mi); }); return E.map((_, i) => [F[0](i), Math.max(F[0](i) + .04, F[1](i))]); }
  const full = E.map((e, i) => { if (e) return e; for (let k = 1; k < STEPS; k++) for (const j of [i - k, i + k]) if (E[j]) return E[j]; return [c.low, c.high]; });
  return full.map((_, i) => [0, 1].map(k => { const v = j => full[Math.max(0, Math.min(STEPS - 1, j))][k]; return (v(i - 1) + 2 * v(i) + v(i + 1)) / 4; }));
}
const edge = (c, u) => { if (!c.edge) return [c.low, c.high]; const t = Math.max(0, Math.min(STEPS - 1, u * STEPS - 0.5)), i = Math.min(STEPS - 2, Math.floor(t)); return [0, 1].map(k => c.edge[i][k] + (c.edge[i + 1][k] - c.edge[i][k]) * (t - i)); };
/** m behind the smooth cover (shell()) */
export const behind = (c, x, y, z) => { const o = c.cover, u = Math.max(0, Math.min(1, (c.outer - x) / Math.max(.05, c.outer - c.inner))), v = Math.max(0, Math.min(1, place(c, x, y)[1])); return o ? o[0] + o[1] * u + o[2] * v + o[3] * u * u + o[4] * v * v + o[5] * u * v - z : Infinity; };
/** the point [x, y] of a cluster that lies u of the way inwards and v of the way up there */
export const spot = (c, u, v) => { const [low, high] = edge(c, u); return [c.outer - u * (c.outer - c.inner), low + v * (high - low)]; };
export const place = (c, x, y) => { const u = (c.outer - Math.abs(x)) / Math.max(0.05, c.outer - c.inner), [low, high] = edge(c, u); return [(x < 0 ? -1 : 1) * (MID - Math.min(MID - 1, u)), (y - low) / Math.max(0.03, high - low)]; };
