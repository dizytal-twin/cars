// The sound of a car's own engine, made out of what its engine is, for who has no recordings of it:   npm run engine -- cars/<maker>/<car>
//   It reads driving.motor (docs/values.md 27-2) in <name>.json or in about.json (car.driving), works the gas out (domains/vehicles/_module/pipeline/engine) and writes sounds/engine-*.ogg, sounds/exhaust-*.ogg, `engine` in <name>.json and where they come from in about.json (car.sounds). Then it plays and measures them (sounds.mjs).
//   What it made before is made anew. Recordings that somebody took of a real engine are not touched: then it says so and stops. ffmpeg has to be there.
import fs from 'node:fs'; import path from 'node:path'; import { execFileSync } from 'node:child_process'; import { read, root, spot } from './check/folder.mjs'; import { sounds } from './sounds.mjs';
import { engineOf, HOW, tuned } from '../../domains/vehicles/_module/pipeline/engine/index.mjs'; import { faults } from '../../domains/vehicles/_module/schema/values.mjs';
const same = (a, b) => a?.from === b.from && a?.how === b.how, line = (f, v) => { const end = fs.readFileSync(f, 'utf8').endsWith('\n') ? '\n' : ''; fs.writeFileSync(f, JSON.stringify(v, null, 1) + end); };
/** dir: the folder of the car -> { files: how many, kb, was: how many of its own from before went } */
export async function give(dir) {
  const name = path.basename(dir), json = path.join(dir, name + '.json'), told = path.join(dir, 'about.json'), [info, a] = read(json), [about, b] = read(told); if (!info || !about) throw Error(a ?? b); const D = info.driving ?? about.car?.driving; if (!D) throw Error('driving이 없습니다. 엔진의 힘과 기어부터 적으세요(docs/values.md의 "힘")');
  if (!D.motor) throw Error(`driving.motor가 없습니다. ${D.electric ? '{ "poles": 8, "teeth": 23, "hum": [196, 294, 392] }' : '{ "cylinders": 4, "litres": 2.0, "turbo": true, "pipe": 2.1, "tail": 0.9, "intake": 0.45 }'}처럼 적으세요. 칸의 뜻은 domains/vehicles/_module/docs/values.md의 27-2입니다`); const wrong = faults(D); if (wrong.length) throw Error(wrong.join('\n'));
  const S = { ...about.car?.sounds }, old = (info.engine ?? []).map(e => e.file), own = old.filter(f => !same(S[f], HOW)); if (own.length) throw Error(`녹음해 넣은 엔진 소리가 있습니다: ${own.join(', ')}. 만든 소리로 바꾸려면 <이름>.json의 engine과 about.json의 car.sounds에서 그 줄을 먼저 빼세요`);
  try { execFileSync('ffmpeg', ['-version'], { stdio: 'ignore' }); } catch { throw Error('ffmpeg이 없습니다. Windows는 winget install Gyan.FFmpeg, macOS는 brew install ffmpeg, 리눅스는 apt install ffmpeg'); }
  const T = await tuned(D), into = path.join(dir, 'sounds'); fs.mkdirSync(into, { recursive: true }); for (const f of old) { delete S[f]; delete info.levels?.[f]; fs.rmSync(path.join(into, f), { force: true }); } for (const q of T) { fs.writeFileSync(path.join(into, q.file), q.bytes); S[q.file] = HOW; }
  info.engine = engineOf(T); line(json, info); about.car = { ...about.car, sounds: S }; line(told, about); return { files: T.length, kb: Math.round(T.reduce((s, q) => s + q.bytes.length, 0) / 1024), was: old.length };
}
if (process.argv[1] && import.meta.filename === fs.realpathSync(process.argv[1])) {
  const at = spot(process.argv[2]), dir = at && path.join(root, at.path); if (at?.kind !== 'car' || !fs.existsSync(dir)) { console.log('npm run engine -- cars/<제조사>/<차>'); process.exit(2); } const { name, id } = at;
  try { const r = await give(dir), rows = await sounds(dir), bad = rows.filter(q => q.error); console.log(`${at.path}: 엔진 소리 ${r.files}개, ${r.kb} KB${r.was ? ` (있던 ${r.was}개를 새로 만들었습니다)` : ''}. 크기까지 재서 ${name}.json에 적었습니다. npm start 뒤에 /cars/drive?car=${id}에서 듣습니다.`); for (const q of bad) console.log(`${q.file}: ${q.error}`); if (bad.length) process.exitCode = 1; } catch (e) { console.log(e.message); process.exitCode = 1; } setTimeout(() => process.exit(), 1000).unref();
}
