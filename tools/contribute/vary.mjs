// A variation made out of its about.json (domains/vehicles/_module/docs/variations.md):   npm run vary -- cars/<maker>/<car> [more of them]      npm run vary      all there are: after the car they are made of has changed its shape
//   writes <car>.glb beside it, what it wears over the car it is made of; nothing is baked, that takes a second or two
import fs from 'node:fs'; import path from 'node:path'; import { read, root, spot, thingAt, things } from './check/folder.mjs'; import { creditOf } from './check/about.mjs'; import { BUDGET, baseOf, isOf, parts } from './check/variation.mjs'; import { faults } from '../../domains/vehicles/_module/schema/variation.mjs'; import { vary } from '../../domains/vehicles/_module/pipeline/variation.mjs';
/** -> { bytes, triangles, lost: what of it found no painted face under it, words } */
export async function make(dir) {
  const t = thingAt(dir, 'car'); if (t.noAbout) throw Error('about.json: ' + t.noAbout); if (!isOf(t.about)) throw Error('about.json의 car.of(바탕 차)가 없습니다. 파생 차가 아니면 npm run vary가 할 일이 없습니다'); const wrong = faults(t.about.car); if (wrong.length) throw Error(wrong.map(f => `${f.what}\n      고치기: ${f.fix}`).join('\n')); const base = baseOf(t); if (!base || isOf(base.about)) throw Error(`바탕 차가 없거나 그것도 파생 차입니다: ${t.about.car.of}`);
  const files = parts(t), none = Object.keys(files).filter(f => !files[f]); if (none.length) throw Error('파일이 없습니다: ' + none.join(', ')); const V = await vary({ base: fs.readFileSync(base.model), name: t.id, of: t.about.car.of, wears: t.about.car.wears, files, credit: creditOf(t.about, base.about) }); fs.writeFileSync(path.join(dir, t.name + '.glb'), V.bytes); return V;
}
if (process.argv[1] && import.meta.filename === fs.realpathSync(process.argv[1])) {
  const asked = process.argv.slice(2), L = asked.length ? asked.map(spot) : things('car').filter(t => isOf(t.about)); if (L.some(t => t?.kind !== 'car')) { console.log('npm run vary -- cars/<제조사>/<차>'); process.exit(2); }
  for (const t of L) try { const V = await make(path.join(root, t.path)); console.log(`${t.path}/${t.name}.glb  ${Math.round(V.bytes.length / 1024)} KB, 삼각형 ${V.triangles.map((n, i) => n > BUDGET[i] ? `${n}(많음)` : n).join(' / ')}`);
    for (const q of V.lost) if (q.share > (q.text ? .03 : .25)) { console.log(`  wears[${q.i}] ${q.side}${q.text ? ` "${q.text}"` : ''}: ${Math.round(q.share * 100)}%가 칠한 면 밖입니다${q.text ? '. 글자가 잘렸으니 자리(at)를 옮기거나 줄이세요(high)' : '(유리나 틈이면 괜찮습니다)'}`); if (q.text) process.exitCode = 1; }
  } catch (e) { console.log(`${t.path}: ${e.message}`); process.exitCode = 1; }
  if (!L.length) console.log('파생 차가 없습니다'); else console.log('이제 npm run check -- <폴더>, 그리고 npm start 뒤에 /cars/look?car=<제조사>-<차>에서 봅니다');
}
