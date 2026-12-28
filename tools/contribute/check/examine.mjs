// One thing looked at from all sides: its folder, its about.json, and then the check of its kind (kinds.mjs).
//   await examine(dir, kind, { paper }) -> { path, kind, name, ok, findings: [{ rule, level: 'error' | 'warn', what, fix }], facts }      paper: only its folder and its about.json, not the thing itself
// Every finding says what is wrong and how to put it right, for an agent to read. Nothing of the thing is ever run here: its files are read as data.
import fs from 'node:fs'; import path from 'node:path'; import { files, places, read, spot, thingAt, things } from './folder.mjs'; import { KINDS } from './kinds.mjs'; import { namesakes, paper } from './about.mjs';
const PHOTO = /\.(?:jpe?g|png|webp|gif|heic|tiff?|psd|pdf|mp4|mov)$/i, COMMON = /^(?:about\.json|README\.md)$/, MAKE = /^make\/[\w./-]+\.(?:glb|py|json|md|txt|mjs)$/;
export async function examine(dir, kind, { paper: alone = false } = {}) {
  const K = KINDS[kind], thing = thingAt(dir, kind), findings = [], facts = {}, add = level => (rule, what, fix) => { findings.push({ rule, level, what, fix }); }, tell = { bad: add('error'), warn: add('warn'), facts, get fine() { return !findings.some(f => f.level === 'error'); }, /** is there a fault of one of these rules */ has: (...rules) => findings.some(f => f.level === 'error' && rules.includes(f.rule)) }, { bad, warn } = tell, M = await import(`./${kind}.mjs`) /* by its name: a package has the checks of its own kinds only */;
  const first = thing.maker ?? thing.name; if (K.pages.includes(first)) bad('folder', `"${first}"은 화면의 주소가 쓰는 이름입니다`, '다른 이름을 고르세요.');
  if (!spot(thing.path)) bad('folder', `폴더 이름 "${thing.in}"을 쓸 수 없습니다`, K.makers ? `${places().join(', ')}입니다. 제조사는 작은 영문자로 시작하고 영문자와 숫자만, 차 이름은 영문자, 숫자, -만 씁니다. 예: ${K.folder}/modern/andante` : `작은 영문자로 시작하고 영문자, 숫자, -만 씁니다. 예: ${K.folder}/river-one`);
  if (K.makers && thing.about?.maker) { const up = path.dirname(dir), other = fs.readdirSync(up, { withFileTypes: true }).filter(e => e.isDirectory() && e.name !== thing.name).map(e => [e.name, read(path.join(up, e.name, 'about.json'))[0]?.maker]).find(([, m]) => m && m !== thing.about.maker); if (other) bad('about.json', `같은 제조사 폴더의 ${other[0]}은 maker가 "${other[1]}"인데 여기는 "${thing.about.maker}"입니다`, '한 제조사의 차는 maker를 똑같이 적습니다. 다른 제조사면 폴더를 나누세요.'); }
  if (K.makers) { // the folder is the number the game knows a car by, and so is the one it had before: no two cars share one
    const old = a => Array.isArray(a?.was) ? a.was : [], mine = old(thing.about), others = things(kind, path.resolve(dir, '../../..')).filter(o => o.id !== thing.id); namesakes(thing, others, tell); for (const o of others) {
      const twice = mine.filter(w => w === o.id || old(o.about).includes(w)); if (twice.length) bad('about.json', `was의 ${twice.join(', ')}은 ${o.id}의 이름입니다`, '예전 폴더 이름은 한 차만 갖습니다. 이 차가 정말 거기 있었을 때만 적으세요.');
      if (old(o.about).includes(thing.id)) bad('folder', `${thing.id}은 ${o.id}의 예전 이름입니다`, '한 번 쓴 폴더 이름은 다른 차에 다시 쓰지 않습니다. 다른 이름을 고르세요.');
    }
  }
  thing.files = files(dir); const { mine, most, all, need } = M.shape(thing.name, thing.about); let total = 0;
  for (const { name: f, size, link } of thing.files) {
    if (link) { bad('folder', `${f}은 다른 곳을 가리키는 파일입니다`, '진짜 파일을 넣으세요.'); continue; } if (!f.startsWith('make/')) total += size;
    if (PHOTO.test(f)) bad('photo', `${f}: 사진이나 그림은 넣지 않습니다`, '참고한 사진, 도면, 화면은 저장소에 넣지 말고 주소만 about.json의 source에 적으세요.');
    else if (!mine(f) && !COMMON.test(f) && !MAKE.test(f)) warn('folder', `${f}: 쓰이지 않는 파일입니다`, `${K.word}의 파일은 ${need.join(', ')}과 있어도 되는 것들입니다. 만든 스크립트는 make/에 넣고 나머지는 지우세요.`);
    if (size > most(f)) bad('size', `${f}이 ${(size / 2 ** 20).toFixed(1)} MB입니다. ${(most(f) / 2 ** 20).toFixed(1)} MB까지입니다`, M.lighter);
  }
  facts.bytes = total; if (total > all) bad('size', `폴더가 모두 ${(total / 2 ** 20).toFixed(1)} MB입니다. ${(all / 2 ** 20).toFixed(0)} MB까지입니다`, '게임이 읽지 않는 것을 빼세요.');
  for (const f of need) if (!thing.files.some(q => q.name === f)) bad('folder', `${f}이 없습니다`, `파일 이름은 폴더 이름과 같아야 합니다: ${thing.path}/${f}`);
  if (thing.noAbout) bad('about.json', thing.noAbout === '없음' ? 'about.json이 없습니다. 누가 무엇을 보고 어떤 조건으로 만들었는지 적는 파일입니다' : 'about.json을 읽을 수 없습니다: ' + thing.noAbout, thing.noAbout === '없음' ? `${K.example}을 베껴 와 이것에 맞게 고치세요.` : 'JSON의 꼴을 고치세요(쉼표, 따옴표).'); else paper(thing, tell);
  if (!alone) await M.examine(thing, tell);
  return { path: thing.path, kind, name: thing.name, ok: tell.fine, findings, facts };
}
