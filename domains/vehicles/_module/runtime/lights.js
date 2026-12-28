// The lamps a car says it has (docs/values.md 14): where they are and when they are lit. Numbers in, numbers out: which light is how bright, in which colour, and how far it has run. What draws them: the skin (materials light_<name>, forms.js and
// core/render/materials/instance.js), glare and light on the road (shine.js), the light ahead (drivable.js).
//   const O = lights(info, spots)       of a car that is driven: null when it has none. spots: where its lamps are (forms.js about.spots).        O.step(told, dt, stands) in every picture; told: told.js; stands: a wheel is on the ground
//   const O = street(info, spots)       of the cars of the street: they read their switches and the night, nothing that takes time (14-7).       O.at(night, dim)       dim: cars drive with their headlamps on (lamps.js, running)
//   O.tone, O.flow               a row of four for each of LIGHTS lamps, as the skin reads them. tone: colour x power, how far it is lit. flow: the head, how soft, how long, 1 while it runs; a car of the street: two packed numbers, 0, -1 (packed())
//   O.each[i]                    { colour, day: how brightly its faces shine by day, on: the joint it hangs on, serves: it follows a switch every car has, tells: the bits of those it follows that say what the car does (brake, indicator, reversing), true where it follows something else (a siren, a hand), glares: [{ at, to, cd, size, line, t }], bands: [{ a, b, wide, much, ta, tb }] }       t: how far along its flow it lies
//   O.start()                    as if nothing had ever been lit, for a bench
//   O.of(i, code)                how far lamp i is lit, 0..1. code: the car's lamps (lamps.js), only the street asks by it
//   O.reaches(i, t)              how much of it has got to t, 0..1;  O.span(i, ta, tb) -> [from, to] of a line between, 0..1, or null: what of it is lit
//   O.beams(code)                how far the light ahead is on, by its lamps with beam; O.low, O.high: each of the two, of a car that is driven
//   O.leads: it has such lamps.  O.ground: 1, less for a car in the air
import { LAMP, levels } from './lamps.js';
import { level, round, shade } from './follow.js';
/** a car may have so many of each (docs/values.md, 상한); GROUND: m2 of all its bands */ export const LIGHTS = 16, GLARES = 24, BANDS = 8, GROUND = 20;
/** the role of lamp i in the rows of the skin */ export const roleOf = i => -32 - i;
/** what a lamp follows that every car of the street says of itself, and its bit there */ export const SWITCHES = { day: LAMP.day, tail: LAMP.tail, low: LAMP.low, high: LAMP.high, brake: LAMP.brake, reverse: LAMP.reverse, turnL: LAMP.left, turnR: LAMP.right }; // in the order in which they are packed
const PLAIN = LAMP.day | LAMP.tail | LAMP.low | LAMP.high /* on for as long as one drives: they tell nobody anything */, NAMES = Object.keys(SWITCHES), POWER = [3, 2.4], SOFT = .04, WHITE = [1, .95, .88], SETTLES = .15; // by day and by night, as the indicators of our own cars; m; s in which the light on the road goes when no wheel is on it
const clamp = v => Math.min(1, Math.max(0, v)), smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); }, list = v => v === undefined || v === null ? [] : [v].flat();
/** how far along the flow a place lies, 0 at from, 1 at to. What starts in the middle of the car runs to both sides */
export function along(flow) {
  if (!flow) return () => 0; const { from: a, to: b } = flow, d = b.map((v, k) => v - a[k]), l = d.reduce((s, v) => s + v * v, 0) || 1, two = Math.abs(a[0]) < .01;
  return (x, y, z) => ((two ? Math.abs(x) * Math.sign(d[0] || 1) - a[0] : x - a[0]) * d[0] + (y - a[1]) * d[1] + (z - a[2]) * d[2]) / l;
}
/** what a lamp does not say, and its places along its flow. places: those of its glare, on its faces (glows.js ownOf) */
function parts(l, i, places) {
  const at = along(l.flow), bands = list(l.ground).flatMap(g => { const cut = l.flow && Math.abs(l.flow.from[0]) < .01 && g.from[0] * g.to[0] < 0, m = cut && g.from.map((v, k) => v + (g.to[k] - v) * g.from[0] / (g.from[0] - g.to[0])); return cut ? [{ ...g, to: m }, { ...g, from: m }] : [g]; });
  return { on: l.on && l.on !== 'body' ? l.on : null, colour: [1, 1, 1], day: (l.power ?? POWER)[0], serves: list(l.by).some(b => (b.of ?? '').replace(/^blink/, 'turn') in SWITCHES), tells: list(l.by).reduce((s, b) => { const bit = SWITCHES[(b.of ?? '').replace(/^blink/, 'turn')]; return bit === undefined && b.of !== 'night' ? true : s === true || bit & PLAIN ? s : s | bit; }, 0), glares: (places?.[i] ?? list(l.glare)).map(g => ({ at: g.at, size: g.size ?? .12, line: g.line ?? null, to: g.to ? g.to.map(v => v / Math.hypot(...g.to)) : null, cd: g.cd ?? 100, t: at(...(g.of === undefined ? g : list(l.glare)[g.of]).at) })), bands: bands.map(g => ({ a: g.from, b: g.to, wide: g.wide ?? .5, much: g.much ?? .5, ta: at(...g.from), tb: at(...g.to) })) };
}
/** a lamp that runs: how far it has come. Lit from its beginning whenever it comes on, and with every round of what goes round */
function runs({ flow: f, by, after, when, lasts, least, every }) {
  const l = Math.max(.01, Math.hypot(...f.to.map((v, k) => v - f.from[k]))), soft = Math.max(1 / 256, (f.soft ?? SOFT) / l) /* never 0: with both its ends the same, smoothstep answers differently on each card */, long = (f.trail ?? 0) / l, all = 1 + soft + long, steady = level({ by, after, when, lasts, least }), go = every ? round(every) : null; let t = Infinity, was = 0, p = 0;
  return { soft, long, step(told, dt, v) { const q = go?.(steady(told, dt) > 0, dt) ?? null; if (v > 0 && !(was > 0) || q !== null && q < p) t = dt; else t += dt; was = v; p = q ?? 0; return Math.min(1, t / f.seconds) * all; }, all };
}
const rows = () => new Float32Array(4 * LIGHTS);
/** the light of a flow at t: what the skin works out for each of its points (ownLamp) */ const gate = (F, i, t) => { if (!F[i + 3]) return 1; const h = F[i], s = F[i + 1], l = F[i + 2]; return (1 - smooth(h - s, h, t)) * (l > 0 ? smooth(h - l - s, h - l, t) : 1); };
const base = (info, spots) => ({ tone: rows(), flow: rows(), each: info.lights.map((l, i) => parts(l, i, spots?.own)), leads: info.lights.some(l => l.beam), low: 0, high: 0, ground: 1 });
/** by which of its lamps with roles a car says so itself: bits before and behind. What a lamp of the car's own does, it does with its own glare */
const ROLED = { lamp: [1 + 2 + 4 + 48, 0], day: [1 + 48, 0], low: [2, 0], high: [4, 0], tail: [0, 1 + 8 + 64 + 48], band: [0, 1 + 8], slat: [0, 64 + 48], turn: [48, 48], reverse: [0, 64] };
export const roled = roles => roles.reduce((s, r) => s.map((v, i) => v | (ROLED[r]?.[i] ?? 0)), [0, 0]);
export function lights(info, spots) {
  if (!info?.lights?.length) return null; const O = base(info, spots), { tone, flow, each } = O, on = new Float32Array(LIGHTS); let clock = 0;
  const fresh = () => info.lights.map(l => ({ l, on: level(l), colour: shade(l.colour ?? WHITE), power: l.power ?? POWER, run: l.flow ? runs(l) : null })); let L = fresh();
  return Object.assign(O, { start() { L = fresh(); clock = 0; on.fill(0); }, of: i => on[i], beams: () => Math.max(O.low, O.high), reaches: (i, t) => gate(flow, i * 4, t),
    span(i, a, b) { const k = i * 4; if (!flow[k + 3]) return [0, 1]; const h = flow[k] - flow[k + 1] / 2, low = flow[k + 2] > 0 ? h - flow[k + 2] : -Infinity; if (Math.abs(b - a) < 1e-4) { const g = gate(flow, k, a); return g > 0 ? [0, 1, g] : null; } const p = (h - a) / (b - a), q = (low - a) / (b - a), from = clamp(Math.min(p, q)), to = clamp(Math.max(p, q)); return to > from ? [from, to] : null; },
    step(told, dt, stands = true) {
      clock += dt; O.low = O.high = 0; const night = told.of.night ?? 0; O.ground = clamp(O.ground + (stands ? dt : -dt) / SETTLES);
      L.forEach(({ l, on: of, colour, power: [day, dark], run }, i) => {
        const v = on[i] = of(told, dt), c = colour(told, clock), p = day + (dark - day) * night, k = i * 4, e = each[i].colour; for (let j = 0; j < 3; j++) { e[j] = c[j]; tone[k + j] = c[j] * p; } tone[k + 3] = v; if (l.beam) O[l.beam] = Math.max(O[l.beam], v);
        if (run) { const h = run.step(told, dt, v); flow[k] = h; flow[k + 1] = run.soft; flow[k + 2] = run.long; flow[k + 3] = run.long || h < run.all ? 1 : 0; }
      });
    } });
}
/** eight numbers 0..1 in two, six bits each: how far a lamp is lit by each switch */ export const packed = g => [0, 4].map(o => [0, 1, 2, 3].reduce((s, i) => s + Math.round(clamp(g[o + i]) * 63) * 64 ** i, 0));
export function street(info, spots) {
  if (!info?.lights?.length) return null; const O = base(info, spots), { tone, flow, each } = O, gains = info.lights.map(() => new Float32Array(NAMES.length)); let was = null, lit = null;
  // what it asks of its driver, of its joints or of its speed says nothing here: it is dark by that
  const said = b => b.of !== undefined && (b.of === 'night' || (b.of.replace(/^blink/, 'turn')) in SWITCHES), L = info.lights.map(l => { const by = list(l.by).filter(said); return { l, by, colour: shade(l.colour ?? WHITE), power: l.power ?? POWER }; });
  const says = (s, night, dim) => { const of = { night, ...Object.fromEntries((s === 'day' || s === 'tail' || s === 'low' ? [] : dim ? ['tail', 'low'] : ['day']).map(k => [k, 1])), [s]: 1 }; if (s.startsWith('turn')) of['blink' + s.at(-1)] = 1; return { of, hands: {}, events: {} }; };
  return Object.assign(O, { reaches: () => 1, span: () => [0, 1], beams: code => L.reduce((v, { l }, i) => l.beam ? Math.max(v, O.of(i, code)) : v, 0),
    of(i, code) { let v = 0; const { turn, brake } = levels(code), g = gains[i]; NAMES.forEach((s, k) => { if (code & SWITCHES[s]) v = Math.max(v, g[k] * (s === 'brake' ? brake : s.startsWith('turn') ? turn : 1)); }); return v; },
    at(night, dim = night > 0) {
      if (night === was && dim === lit) return; was = night; lit = dim; L.forEach(({ l, by, colour, power: [day, dark] }, i) => {
        NAMES.forEach((s, k) => { gains[i][k] = by.length ? level({ by, when: l.when })(says(s, night, dim), 1) : 0; }); const c = colour({ of: { night } }, 0), p = day + (dark - day) * night, k = i * 4; for (let j = 0; j < 3; j++) { each[i].colour[j] = c[j]; tone[k + j] = c[j] * p; }
        const [a, b] = packed(gains[i]); flow[k] = a; flow[k + 1] = b; flow[k + 3] = -1;
      });
    } });
}
