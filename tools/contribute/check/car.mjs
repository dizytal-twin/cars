// What is asked of a car, beside the common things (examine.mjs) and the contract (domains/vehicles/_module/docs/contract.md; its own checker is called as it is).
//   shape(name, about)        the files of its folder: need, mine(file), most(file) bytes, all bytes
//   await examine(car, tell)  tell: { bad(rule, what, fix), warn(...), facts, fine, has(...rules) }
import fs from 'node:fs'; import os from 'node:os'; import path from 'node:path'; import { spawnSync } from 'node:child_process';
import { readGlb, imageSize } from '../../../core/kit/binary.mjs'; import { validate } from '../../../domains/vehicles/_module/schema/validate.mjs'; import { vehicleCandidate } from '../../../domains/vehicles/_module/pipeline/register.mjs';
import { faultsOf } from '../../../domains/vehicles/_module/schema/values.mjs'; import { looksOf } from '../../../domains/vehicles/_module/runtime/wheels.js'; import { takesOf } from '../../../domains/vehicles/_module/schema/sounds.mjs'; import { filesOf } from '../../../domains/vehicles/_module/runtime/takes.js';
import { KINDS } from './kinds.mjs'; import { read, root } from './folder.mjs'; import { stamped } from './stamp.mjs'; import { creditOf, words, LICENCES } from './about.mjs'; import { examine as worn, isOf, shape as variation } from './variation.mjs';
const CONTRACT = 'domains/vehicles/_module/docs/contract.md', VALUES = 'domains/vehicles/_module/docs/values.md', CHECKER = path.join(root, 'domains/vehicles/_module/test/contract/check.mjs'), MB = 2 ** 20, SAMPLE = `cars/${KINDS.car.ours[0]}/${KINDS.car.ours[0].split('/')[1]}.json`;
/** the triangles a level may have: the numbers of the contract's checker, read from it so that there is one of them */
export const BUDGET = (() => { const m = /BUDGET = \[([\d,\s]+)\]/.exec(fs.readFileSync(CHECKER, 'utf8')); if (!m) throw Error('약속의 검사기에서 삼각형 예산을 못 읽음'); return m[1].split(',').map(Number); })(), NEAR = 150000;
/** what the contract asks of a car that is made new (its table of levels); the checker lets cars that were brought in have more */
const ASKED = (() => { const T = fs.readFileSync(path.join(root, CONTRACT), 'utf8'), L = [0, 1, 2, 3].map(i => +(new RegExp(`^\\| LOD${i} \\|[^|]*\\| ([\\d,]+)`, 'm').exec(T)?.[1] ?? '').replaceAll(',', '')); if (L.some(n => !n)) throw Error('약속의 "단계와 예산" 표를 못 읽음'); return L; })();
/** bytes: about twice what our own sedan has. Who drives past it on a phone loads it all */ const SIZE = { car: 1.5 * MB, near: 4 * MB, lamp: 1.2 * MB, parts: 12 * MB, folder: 10 * MB /* without make/, which the game does not load */ };
const num = (v, a, b) => typeof v === 'number' && v >= a && v <= b, r3 = v => v.map(x => +x.toFixed(3));
const ENGINE = `about.json의 car.driving(엔진과 기어)에 적습니다. <차>.json에 driving이 있으면 그것을 봅니다. 칸마다의 뜻은 ${VALUES}의 "힘"에 있습니다. 같은 급의 실제 차 제원에서 가져오세요(마력 × 0.7355 = kW). 전기차의 본: { "electric": true, "powerKw": 160, "torqueNm": 350, "redline": 15000, "idle": 1, "gears": [1], "reverse": 1, "final": 10.65, "drag": 0.29, "frontShare": 0.5 }.`;
/** how a finding of the contract's checker is put right */
const ADVICE = [
  [/가장 낮은 점/, '모든 단계의 원점을 바퀴가 땅에 닿는 높이로 옮기세요. 타이어의 맨 아래가 y = 0이어야 합니다.'],
  [/가운데가 원점이 아님/, '원점은 앞뒤와 좌우의 가운데입니다. 메시 전체를 x와 z로 옮겨 앞끝과 뒤끝, 왼쪽 끝과 오른쪽 끝이 원점에서 같은 거리에 있게 하고, 바퀴·문·좌석의 자리도 같은 만큼 옮기세요.'],
  [/길이 .* 목록은/, '메시의 앞뒤 길이가 json의 size.length와 다릅니다. 단위가 미터인지, 앞이 +z인지(길이가 z 방향인지) 먼저 보세요. 폭과 바뀐 값이 나오면 축이 돌아간 것입니다.'],
  [/왼쪽\(\+x\)/, '왼쪽은 +x입니다. 앞을 +z로 보고 섰을 때 왼손 쪽이 +x가 되게 하세요. 전부 반대면 좌우를 뒤집은 것이 아니라 축을 잘못 옮긴 것입니다(위 +y, 앞 +z, 왼쪽 +x).'],
  [/앞\(\+z\)\/뒤/, '앞은 +z입니다. 앞바퀴의 z는 양수, 뒷바퀴의 z는 음수여야 합니다.'],
  [/앞등이 뒤쪽|뒷등이 앞쪽/, '차가 거꾸로 서 있습니다. 메시와 json의 자리를 모두 y축으로 반 바퀴(x와 z의 부호를 함께) 돌리세요.'],
  [/자리가 json과 다름/, '바퀴 노드의 translation과 json의 wheels[].at을 같은 값으로 쓰세요. 바퀴 메시는 바퀴 가운데를 원점으로 둡니다.'],
  [/_LOD|MSFT_lod/, `body 노드의 extensions.MSFT_lod.ids에 body.LOD1, body.LOD2, body.LOD3 노드 셋을 적으세요. ${CONTRACT}의 "단계와 예산".`],
  [/역할 .*모름/, `재질의 extras.role을 약속에 있는 역할로 적으세요. ${CONTRACT}의 "재질은 역할" 표.`],
  [/삼각형 \d+ >/, '그 단계를 같은 윤곽선에서 더 성기게 다시 뽑으세요. 완성한 메시를 줄이지 마세요. 작은 부품(볼트, 그릴의 살, 안쪽 면)부터 LOD1에서 뺍니다.'],
  [/의 빛이 .*에서 나오/, '빛은 그 등의 켜지는 면에서 나와야 합니다. 역할을 준 등(low, reverse 따위)은 게임이 면에서 스스로 찾고, light_<이름> 등은 json의 glare[].at과 ahead.at을 위의 자리로 고치세요. 등을 옮겼으면 이 값도 다시 잽니다: node domains/vehicles/_module/pipeline/shining.mjs cars/<제조사>/<차>/<차>.glb'],
  [/겹친 면/, '두 부품의 면이 1.5 mm 안에 나란히 있어 번쩍거립니다. 하나를 3 mm 띄우거나 아래 깔린 면을 지우세요.'],
  [/법선/, '넓이가 0인 삼각형이나 겹친 점에서 나온 0인 법선입니다. 넓이가 없는 삼각형을 지우고 법선을 다시 계산해 길이를 1로 맞추세요. 그대로 두면 그 자리가 새까맣게 그려집니다.'],
  [/부분의 번호|부분 번호/, `메시 조각의 extras.pieces [[번호, 삼각형 수], …]의 합이 삼각형 수와 같아야 합니다. ${CONTRACT}의 "떨어질 수 있는 부분".`],
  [/copyright/, 'GLB의 asset.copyright에 "만든 이, 이용 조건"을 적으세요.'],
  [/extras\.vehicle/, '뿌리 노드의 extras.vehicle에 json과 같은 값을 넣으세요. pipeline/made/glb.py의 save()가 그렇게 씁니다.'],
  [/검사기 오류/, 'glTF 파일의 꼴이 틀렸습니다. 직접 쓴 파일이면 accessor의 개수와 min/max, 인덱스의 범위를 보세요.'],
  [/멀리서 제 색을 잃음/, '_FAR의 앞 셋은 칠이 아닌 것의 색, 넷째는 칠의 몫입니다. 칠한 면의 흰 바탕을 앞 셋에 넣으면 멀리서 차가 하얗게 됩니다. 모르겠으면 _FAR를 빼세요. 받을 때 우리가 굽습니다(LOD3에는 있어야 합니다).'],
  [/그림을 입힌 면에 멀리서 본 색/, '멀리서는 그림을 읽지 않고 _FAR의 색으로 그립니다. 그 자리에서 본 그림의 평균 색(선형)을 _FAR에 적거나, 그림 대신 재질의 색(baseColorFactor)을 쓰세요.'],
  [/둘레의 색/, '_FAR 속성은 도색한 넓은 면에서 칠의 몫을 지켜야 합니다. 모르겠으면 _FAR를 빼도 됩니다(LOD3에는 있어야 합니다).'],
];
/** the English of the registration (validate.mjs), in our words */
const REHEARSAL = [
  [/door off its hinge (\S+)/, m => [`${m[1]}의 노드 자리와 json의 doors[].at이 다릅니다`, '문 노드의 translation과 doors[].at에 경첩의 자리를 같은 값으로 쓰세요.']],
  [/invalid door angle (\S+)/, m => [`${m[1]}의 여는 각이 이상합니다`, 'limits는 [0, 열린 각]이고 라디안입니다. 열린 각은 0.5와 2 사이(앞문 약 1.1)여야 합니다. 도로 적지 않았는지 보세요.']],
  [/door opens the wrong way (\S+)/, m => [`${m[1]}이 안쪽으로 열립니다`, '도는 축의 부호가 반대입니다. 왼쪽 문(+x)은 axis [0, -1, 0], 오른쪽 문(-x)은 [0, 1, 0], 보닛은 [-1, 0, 0], 트렁크는 [1, 0, 0]입니다. 손잡이(grips.out)가 바깥으로 움직여야 합니다.']],
  [/missing door (\S+)/, m => [`${m[1]}: json에는 있는데 GLB에 노드나 메시가 없습니다`, 'doors의 이름은 door_FL door_FR door_RL door_RR hood trunk이고, 같은 이름의 노드에 메시가 있어야 합니다. 없는 문은 json에서도 빼세요.']],
  [/seat without its door (\S+)/, m => [`좌석 ${m[1]}의 문이 없습니다`, 'seats[].door는 FL FR RL RR 중 하나이고 그 문이 doors에 있어야 합니다.']],
  [/invalid seat (\S+)/, m => [`좌석 ${m[1]}의 자리가 이상합니다`, 'hip은 앉은 사람의 엉덩이 자리입니다. 왼쪽 자리는 x가 양수, 높이는 floor보다 높고 지붕에서 0.6 m 아래여야 합니다.']],
  [/missing doors or seats/, () => ['문이 있는데 좌석이 없습니다', '문을 만들었으면 json에 seats도 적으세요. 앞의 두 자리만 있어도 됩니다.']],
  [/mismatch (\S+)/, m => [`json의 ${m[1]}과 GLB 속(extras.vehicle)의 값이 다릅니다`, '둘을 같은 값에서 한 번에 쓰세요.']],
  [/invalid vehicle LOD/, () => ['단계의 이름이나 값이 틀렸습니다', '노드 이름은 body.LOD1 body.LOD2 body.LOD3이고, body의 extras.MSFT_screencoverage는 큰 값에서 작은 값으로 넷입니다. 본보기: [0.25, 0.08, 0.02, 0.004]']],
  [/missing wheel|invalid wheel/, m => [`바퀴가 약속과 다릅니다 (${m.input})`, 'wheels의 자리는 노드의 translation과 같아야 합니다. 왼쪽(right가 없는) 바퀴는 x가 양수입니다. wheel_FL wheel_FR wheel_RL wheel_RR이라는 이름을 쓰면 앞의 둘은 z가 양수여야 합니다.']],
];
export const lighter = '삼각형을 줄이고, 한 점을 여러 삼각형이 나눠 쓰게(인덱스) 하고, 쓰지 않는 정점 속성과 그림을 빼세요. 그림이 있으면 그것이 대개 가장 큽니다.';
const TAKE = /^sounds\/[a-z0-9-]+\.ogg$/;
/** what the car is made from: its parts by their names, for whoever alters it by hand (make/parts.glb), and the skins it was cut from. The game never reads them */ const MADE = /^make\/[\w./-]+\.glb$/;
export function shape(name, about) { if (isOf(about)) return variation(name); const own = new Set([`${name}.glb`, `${name}.json`, `${name}-near.glb`, `${name}-near.json`, 'head.glb', 'tail.glb']); return { need: [name + '.glb', name + '.json'], mine: f => own.has(f) || TAKE.test(f), most: f => TAKE.test(f) ? Infinity /* takesOf says it, in the words of a recording */ : f === name + '-near.glb' ? SIZE.near : MADE.test(f) ? SIZE.parts : /^(head|tail)\.glb$/.test(f) ? SIZE.lamp : SIZE.car, all: SIZE.folder }; }
export async function examine({ name, id, in: called, dir, about, files: there = [], path: place }, tell) {
  if (isOf(about)) return worn({ name, id, in: called, dir, about, files: there, path: place }, tell); /* a car made of another one here */ const { bad, warn, facts } = tell, [info, noInfo] = read(path.join(dir, name + '.json'));
  if (noInfo && noInfo !== '없음') bad('values', `${name}.json을 읽을 수 없습니다: ${noInfo}`, 'JSON의 꼴을 고치세요.');
  const glb = path.join(dir, name + '.glb'); if (!info || !fs.existsSync(glb)) return;
  let g; try { g = readGlb(glb); } catch (e) { bad('glb', `${name}.glb을 읽을 수 없습니다: ${e.message.split(' ' + glb)[0]}`, 'glTF 2.0 바이너리(.glb) 하나로 내보내세요. 그림과 자료는 파일 안에 넣습니다.'); return; }
  const J = g.json; words({ in: called, about }, JSON.stringify({ ...J, asset: { ...J.asset, extras: undefined, copyright: undefined } }) + JSON.stringify(info), tell); pictures(g, bad, warn);
  for (const { name: f, link } of there) if (MADE.test(f) && !link) try { const P = readGlb(path.join(dir, f)); words({ in: called, about }, JSON.stringify({ ...P.json, asset: undefined }), tell); pictures(P, bad, warn); } catch (e) { bad('glb', `${f}을 읽을 수 없습니다: ${e.message.split(' ' + dir)[0]}`, 'glTF 2.0 바이너리(.glb) 하나로 내보내세요.'); }
  for (const m of J.materials ?? []) { if ((m.extras?.role ?? m.name) !== 'paint' || m.pbrMetallicRoughness?.baseColorTexture) continue; const f = m.pbrMetallicRoughness?.baseColorFactor?.slice(0, 3); if (f?.some(v => v < .9)) warn('paint', `칠(paint)의 바탕이 흰색이 아닙니다: ${f.map(v => +v.toFixed(2)).join(', ')}`, '게임은 이 바탕에 차의 색을 곱하므로 색이 그만큼 어둡거나 물듭니다. baseColorFactor를 1, 1, 1로 두고, 어떤 색으로 나올지는 게임에 맡기세요. 늘 같은 색이어야 하는 자리는 역할을 body로 합니다.'); }
  // the values, before anybody stumbles over them
  const s = info.size ?? {}, need = [['size.length', s.length, 1.5, 16], ['size.width', s.width, .8, 4], ['size.height', s.height, .8, 5], ['wheelbase', info.wheelbase, 1, 12], ['mass', info.mass, 300, 70000], ['steer', info.steer, 15, 60]]; let broken = false;
  for (const [k, v, a, b] of need) if (!num(v, a, b)) { broken = true; bad('values', `${name}.json의 ${k}이 ${v === undefined ? '없습니다' : `${v}입니다`}. ${a}와 ${b} 사이여야 합니다`, k.startsWith('size') || k === 'wheelbase' ? '미터입니다. mm나 cm로 적지 않았는지 보세요. 실제 차의 제원표에서 가져옵니다.' : k === 'mass' ? 'kg입니다. 실제 차의 공차중량을 적으세요.' : '앞바퀴가 꺾이는 가장 큰 각(도)입니다. 승용차는 33~40입니다.'); }
  if (!Array.isArray(info.wheels) || info.wheels.length < 3 || info.wheels.some(w => !Array.isArray(w?.at) || typeof w.name !== 'string' || typeof w.radius !== 'number')) { broken = true; bad('values', 'wheels가 바퀴 셋 이상의 목록이 아니거나 name, at, radius가 빠졌습니다', `본보기: { "name": "wheel_FL", "at": [0.81, 0.333, 1.509], "radius": 0.333, "width": 0.235, "steer": true, "drive": true, "right": false }. ${VALUES}의 "바퀴".`); }
  const node = n => J.nodes?.find(q => q.name === n), body = node('body'); if (!body || body.mesh == null) { broken = true; bad('glb', 'body라는 노드에 메시가 없습니다', `노드 이름은 약속으로 정해져 있습니다. ${CONTRACT}의 "부품의 이름".`); }
  for (const w of info.wheels ?? []) if (node(w.name)?.mesh == null || !node(w.name).translation) { broken = true; bad('glb', `${w.name} 노드에 메시나 자리(translation)가 없습니다`, '바퀴마다 노드 하나이고, 자리는 바퀴의 가운데입니다. 메시는 그 자리를 원점으로 만듭니다.'); }
  if (broken) return; // the contract's checker would stop on these with an error of its own
  const turned = axes(g, info); if (turned) return bad('axes', ...turned);
  const D = info.driving ?? about?.car?.driving, told0 = faultsOf(info, D); for (const { what, fix } of told0) bad(/^driving/.test(what) ? 'driving' : 'values', what, /^driving/.test(what) ? `${fix} ${ENGINE}` : fix);
  { const dense = info.mass / (s.length * s.width * s.height); if (dense < 60 || dense > (info.mass > 6000 ? 900 : 260)) warn('values', `무게 ${info.mass} kg이 크기에 비해 ${dense < 60 ? '가볍습니다' : '무겁습니다'}`, '실제 차는 1 m³에 90~150 kg입니다(세단 약 1,450 kg). 짐을 싣는 차와 궤도차는 더 무겁습니다. 무게는 몰 때의 느낌과 부딪힐 때를 정합니다.'); }
  if (D?.gears?.length === 1 && D.idle < 100 && !D.electric) warn('driving', '기어가 하나이고 공회전이 없으니 전기차로 보이는데 driving에 "electric": true가 없습니다', '전기차면 적으세요. 없으면 엔진 소리가 나고 흰 번호판이 달립니다.');
  counts(g, info, bad, warn, facts); hinges(g, info, bad, warn); near(dir, name, info, bad, warn, facts); recordings(dir, info, about, there, bad, warn);
  // the contract, by its own checker
  const p = spawnSync(process.execPath, [CHECKER, glb], { cwd: root, encoding: 'utf8', env: { ...process.env, GOOSE_SITE: fs.existsSync(path.join(root, 'site.json')) ? root : process.env.GOOSE_SITE ?? path.join(root, 'sites/kaist') } }), out = p.stdout + ''; let told = told0.length;
  for (const m of out.matchAll(/^ {2}틀림 [^:]*: (.*)$/gm)) { if (told0.some(f => m[1].startsWith(f.what))) continue; /* said above, in the same words */ told++; bad('contract', m[1], ADVICE.find(([re]) => re.test(m[1]))?.[1] ?? `${CONTRACT}에서 이 말을 찾아보세요.`); }
  for (const m of out.matchAll(/^ {2}경고 [^:]*: (.*)$/gm)) warn('contract', m[1], ADVICE.find(([re]) => re.test(m[1]))?.[1] ?? '고치는 편이 낫습니다. 그대로도 보낼 수 있습니다.');
  if (p.status && !told) bad('contract', '약속의 검사기가 끝까지 가지 못했습니다: ' + (p.stderr.match(/^\w*Error.*$/m)?.[0] ?? '까닭을 모름'), `파일의 꼴이 본보기와 크게 다릅니다. cars/dizytal/dotori/dotori.glb과 노드 이름, 메시, 재질을 견주어 보세요. ${CONTRACT}`); facts.contract = out.split('\n').find(l => l.startsWith(name + ':'))?.slice(name.length + 2);
  facts.line = `삼각형 ${facts.triangles.join('/')}${facts.near ? `, 바로 앞 ${facts.near}` : ''}, ${(facts.bytes / MB).toFixed(1)} MB`; if (about && LICENCES[about.licence] && !tell.has('values', 'glb', 'doors', 'contract', 'triangles')) rehearse(dir, name, id, about, info, bad);
}
function pictures(g, bad, warn) {
  const L = g.json.images ?? []; if (L.length > 2) bad('pictures', `그림이 ${L.length}장입니다. 색 한 장과 노멀 한 장까지입니다`, '한 장으로 합치거나, 색을 재질의 값(baseColorFactor)으로 옮기세요. 우리 세단에는 그림이 한 장도 없습니다.');
  L.forEach((im, i) => { if (im.bufferView == null) return bad('pictures', '밖에 있는 그림을 가리킵니다', '그림을 GLB 안에 넣으세요.'); const [w, h] = imageSize(g.image(i).bytes) ?? []; if (Math.max(w, h) > 2048) bad('pictures', `그림이 ${w} × ${h}입니다. 2048까지입니다`, '줄이세요.'); });
  if (L.length) warn('pictures', '그림이 들어 있습니다', '사람이 열어 봅니다. 실제 사진, 엠블럼, 다른 사이트의 표시, 번호판 글자가 있으면 받지 않습니다.');
}
const count = (g, n) => { const q = g.json.nodes.find(k => k.name === n); return q?.mesh == null ? 0 : g.json.meshes[q.mesh].primitives.reduce((s, p) => s + g.json.accessors[p.indices ?? p.attributes.POSITION].count / 3, 0); };
/** the triangles as they are in the file, not as the json says */
function counts(g, info, bad, warn, facts) {
  const moving = g.json.nodes.map(n => n.name).filter(n => n === 'cabin' || n === 'steering' || n === 'hood' || n === 'trunk' || /^door_[FR][LR]$/.test(n) || info.joints?.some(j => j?.at && j.name === n)), wheels = info.wheels.map(w => w.name), real = ['', '.LOD1', '.LOD2', '.LOD3'].map((l, i) => count(g, 'body' + l) + (i < 2 ? [...moving, ...wheels].reduce((s, n) => s + (count(g, n + l) || (/^wheel/.test(n) && i ? count(g, n) : 0)), 0) : 0)); facts.triangles = real;
  real.forEach((n, i) => { const said = info.triangles?.['lod' + i]; if (said !== n) bad('triangles', `LOD${i}의 삼각형은 ${n}개인데 json의 triangles.lod${i}은 ${said ?? '없습니다'}`, `json의 triangles를 파일에서 센 값으로 쓰세요: { "lod0": ${real[0]}, "lod1": ${real[1]}, "lod2": ${real[2]}, "lod3": ${real[3]} }`); if (n > BUDGET[i]) bad('triangles', `LOD${i}의 삼각형이 ${n}개입니다. ${BUDGET[i]}개까지입니다`, '그 단계를 같은 윤곽선에서 더 성기게 다시 뽑으세요.'); else if (n > ASKED[i] * 1.05) warn('triangles', `LOD${i}의 삼각형이 ${n}개로, 약속의 예산 ${ASKED[i]}개보다 많습니다`, `받을 수는 있지만 무겁습니다. 보이지 않는 면부터 줄여 보세요. ${CONTRACT}의 "단계와 예산".`); if (!n) bad('triangles', `LOD${i}이 비어 있습니다`, `네 단계가 다 있어야 합니다. ${CONTRACT}의 "단계와 예산".`); });
  for (let i = 1; i < 4; i++) if (real[i] && real[i] >= real[i - 1]) bad('triangles', `LOD${i}(${real[i]}개)이 LOD${i - 1}(${real[i - 1]}개)보다 가볍지 않습니다`, '멀수록 가벼워야 합니다. 같은 메시를 네 번 넣지 않았는지 보세요.');
}
/** which way the car lies: when that is wrong every place in it is wrong, so it is said alone and the rest is looked at when it is right */
function axes(g, info) {
  const { length, width, height } = info.size, { lo, hi } = boxOf(g, 'body'), body = g.json.nodes.find(n => n.name === 'body'), is = hi.map((v, i) => (v - lo[i]) * Math.abs(body.scale?.[i] ?? 1)), off = (a, b, c) => Math.abs(a - width) / width + Math.abs(b - height) / height + Math.abs(c - length) / length, say = is.map(v => v.toFixed(2)), rule = `좌표는 위 +y, 앞 +z, 왼쪽 +x이고 미터입니다. ${CONTRACT}의 첫 절.`, after = ' 메시의 점과 법선, 바퀴·문·좌석의 자리를 한꺼번에 옮기세요. 나머지 검사는 이것이 맞은 뒤에 합니다.';
  const now = off(is[0], is[1], is[2]), best = [['x', off(is[2], is[1], is[0]), '차의 길이가 z가 아니라 x 방향으로 놓여 있습니다', '(x, y, z)를 (-z, y, x)로 바꾸면 +x를 보던 차가 +z를 봅니다(-x를 보던 차는 (z, y, -x)).'], ['y', off(is[0], is[2], is[1]), '차의 길이가 z가 아니라 y 방향으로 놓여 있습니다. 위가 z인 도구(Blender)의 좌표 그대로인 것 같습니다', 'Blender의 (x, y, z)를 (x, z, -y)로 바꾸고(내보낼 때 +Y up), 그래서 앞이 +z가 되는지 봅니다.']].sort((a, b) => a[1] - b[1])[0];
  if (best[1] < now - .3) return [`${best[2]} (몸의 크기 x ${say[0]}, y ${say[1]}, z ${say[2]} m)`, rule + ' ' + best[3] + after];
  const mean = (of, i) => { const W = info.wheels.filter(of); return W.length ? W.reduce((s, w) => s + w.at[i], 0) / W.length : null; }, apart = (a, b, i) => { const p = mean(a, i), q = mean(b, i); return p === null || q === null ? 1 : p - q; }, named = c => w => new RegExp(`^wheel_${c}[LR]$`).test(w.name); /* a car whose wheels have names of their own says nothing about its front: its lamps do */
  const left = apart(w => !w.right, w => w.right, 0), ahead = apart(named('F'), named('R'), 2); if (left > 0 && ahead > 0) return null;
  return left < 0 && ahead < 0 ? ['차가 거꾸로 서 있습니다: 앞바퀴가 -z, 왼쪽 바퀴가 -x에 있습니다', rule + ' y축으로 반 바퀴, 곧 (x, y, z)를 (-x, y, -z)로 돌리세요.' + after] : left < 0 ? ['왼쪽과 오른쪽이 바뀌었습니다: 왼쪽 바퀴("right"가 없는 것)가 -x에 있습니다', rule + ' 앞(+z)을 보고 섰을 때 왼손 쪽이 +x입니다. 바퀴와 문의 이름만 바뀌었으면 이름을, 메시가 거울에 비친 것이면 x의 부호와 삼각형의 도는 차례를 바꾸세요.' + after] : ['앞과 뒤가 바뀌었습니다: 앞바퀴가 -z에 있습니다', rule + ' 이름만 바뀌었으면 이름을, 차가 -z를 보고 있으면 (x, y, z)를 (-x, y, -z)로 돌리고 왼쪽과 오른쪽의 이름을 다시 맞추세요.' + after];
}
const boxOf = (g, n) => { const q = g.json.nodes.find(k => k.name === n), lo = [9e9, 9e9, 9e9], hi = [-9e9, -9e9, -9e9]; for (const p of g.json.meshes[q.mesh].primitives) { const P = g.read(p.attributes.POSITION); for (let i = 0; i < P.length; i++) { lo[i % 3] = Math.min(lo[i % 3], P[i]); hi[i % 3] = Math.max(hi[i % 3], P[i]); } } return { lo, hi }; };
/** doors turn about their own node: is that where a hinge is? */
function hinges(g, info, bad, warn) {
  const names = new Set((info.doors ?? []).map(d => d.name)); for (const n of g.json.nodes) if (/^(door_[FR][LR]|hood|trunk)$/.test(n.name ?? '') && !names.has(n.name)) bad('doors', `${n.name} 노드가 있는데 json의 doors에 없습니다`, `경첩의 자리 at, 축 axis, 각 limits, 손잡이 grips를 적으세요. ${CONTRACT}의 ".json의 값". 본보기는 ${SAMPLE}.`);
  for (const d of info.doors ?? []) {
    const q = g.json.nodes.find(n => n.name === d.name); if (q?.mesh == null) { bad('doors', `${d.name}: json에는 있는데 GLB에 노드나 메시가 없습니다`, '같은 이름의 노드를 만들거나 json에서 빼세요.'); continue; }
    if (![d.at, d.axis, d.limits, d.grips?.out, d.grips?.in].every(v => Array.isArray(v) && v.every(Number.isFinite))) { bad('doors', `${d.name}에 at, axis, limits, grips.out, grips.in이 다 있지 않습니다`, `사람이 문을 여는 동작이 손잡이의 자리(grips)에 닿습니다. 본보기는 ${SAMPLE}.`); continue; }
    const { lo, hi } = boxOf(g, d.name), mid = lo.map((v, i) => (v + hi[i]) / 2), side = /^door/.test(d.name), long = side ? 2 : /* a lid runs from its hinge along the car */ 2, ahead = d.name === 'hood' ? 1 : -1, reach = ahead > 0 ? hi[2] : -lo[2], behind = ahead > 0 ? -lo[2] : hi[2];
    const wall = Math.abs(d.at[0]) > .4 && side && Math.abs(mid[0] - d.at[0]) < .25 && Math.abs(mid[0]) > .4; // the skin of a door lies about x = 0 of its own node
    if (wall || Math.abs(mid[0]) > (side ? .45 : .2) || Math.hypot(...mid) > 2) { bad('doors', `${d.name}의 메시가 경첩이 아니라 차의 원점을 기준으로 놓여 있습니다 (메시의 가운데 ${r3(mid).join(', ')})`, `문의 점마다 경첩의 자리 at ${JSON.stringify(d.at)}을 빼세요. 노드의 translation이 그만큼 옮겨 줍니다. 지금은 문이 두 번 옮겨집니다.`); continue; }
    if (behind > .35 * (hi[long] - lo[long])) bad('doors', `${d.name}의 경첩이 문의 ${reach < behind ? '반대쪽 끝' : '가운데 쪽'}에 있습니다 (경첩에서 ${ahead > 0 ? '앞' : '뒤'}로 ${reach.toFixed(2)} m, 반대쪽으로 ${behind.toFixed(2)} m)`, side ? '옆문의 경첩은 문의 앞쪽 끝입니다. at의 z를 문 메시의 가장 앞(z가 큰 쪽)으로 옮기고 메시도 그만큼 다시 빼세요. 뒷문의 경첩도 앞쪽입니다.' : d.name === 'hood' ? '보닛의 경첩은 앞유리 쪽 끝입니다.' : '트렁크의 경첩은 뒷유리 쪽 끝입니다.');
    const grip = d.grips.out.map((v, i) => v - d.at[i]), slack = .15; if (grip.some((v, i) => v < lo[i] - slack || v > hi[i] + slack)) bad('doors', `${d.name}의 바깥 손잡이(grips.out)가 문에서 떨어져 있습니다`, `grips는 차의 좌표입니다(경첩 기준이 아님). 문의 범위는 차의 좌표로 ${JSON.stringify(r3(lo.map((v, i) => v + d.at[i])))} ~ ${JSON.stringify(r3(hi.map((v, i) => v + d.at[i])))}입니다.`);
  }
  // shut, a door fills its own hole: not that of the next one, and as far along the car as the one across
  const shut = n => { const d = info.doors?.find(q => q.name === n); if (!d || !Array.isArray(d.at) || g.json.nodes.find(q => q.name === n)?.mesh == null) return null; const { lo, hi } = boxOf(g, n); return [lo[2] + d.at[2], hi[2] + d.at[2]]; }, spot = r => r.map(v => v.toFixed(2)).join(' ~ '), where = '문 메시를 만든 자리에서 경첩의 자리를 뺀 만큼을 노드의 translation과 json의 at에 그대로 적었는지 보세요. 닫힌 문은 만든 자리에 그대로 있어야 합니다.';
  for (const s of 'LR') { const F = shut('door_F' + s), R = shut('door_R' + s); if (F && R && Math.min(F[1], R[1]) - Math.max(F[0], R[0]) > .4 * Math.min(F[1] - F[0], R[1] - R[0])) bad('doors', `닫힌 door_F${s}(z ${spot(F)})과 door_R${s}(z ${spot(R)})이 서로 겹칩니다`, where); }
  for (const s of 'FR') { const L = shut(`door_${s}L`), R = shut(`door_${s}R`); if (L && R && Math.abs(L[0] + L[1] - R[0] - R[1]) > .2) warn('doors', `왼쪽과 오른쪽 문의 자리가 다릅니다: door_${s}L z ${spot(L)}, door_${s}R z ${spot(R)}`, where + ' 일부러 다르게 만들었으면 그대로 둡니다.'); }
}
/** the sounds it brings (docs/values.md 26 to 29) */
function recordings(dir, info, about, there, bad, warn) {
  const names = filesOf(info); if (names.length) takesOf(info, { read: f => { try { return fs.readFileSync(path.join(dir, 'sounds', f)); } catch { return null; } }, said: about?.car?.sounds }, (what, fix) => bad('sounds', what, fix));
  for (const { name: f } of there) if (TAKE.test(f) && !names.includes(f.slice(7))) warn('sounds', `${f}: 쓰지 않는 소리입니다`, '<차>.json의 sounds나 engine에 적거나 지우세요.');
}
/** the level right in front of the eye */
function near(dir, name, info, bad, warn, facts) {
  const has = f => fs.existsSync(path.join(dir, f)), body = has(name + '-near.glb'), lamps = has('head.glb') && has('tail.glb'); if (!body) { if (has('head.glb') || has('tail.glb')) warn('near', `head.glb과 tail.glb은 ${name}-near.glb과 함께 쓰입니다`, `${name}-near.glb을 만들거나 등 파일을 빼세요.`); return; }
  if (!lamps) bad('near', `${name}-near.glb은 있는데 head.glb과 tail.glb이 없습니다`, '바로 앞 단계는 몸과 등 두 개가 한 벌입니다. 등을 만들 수 없으면 -near.glb도 빼세요. 없어도 됩니다.');
  let all = 0; for (const f of [name + '-near.glb', 'head.glb', 'tail.glb']) if (has(f)) try { const J = readGlb(path.join(dir, f)).json, n = J.nodes.reduce((s, q) => s + (q.mesh == null || /\.LOD\d$/.test(q.name ?? '') ? 0 : J.meshes[q.mesh].primitives.reduce((s, p) => s + J.accessors[p.indices ?? p.attributes.POSITION].count / 3, 0)), 0); all += /near/.test(f) ? n : 2 * n; if (/near/.test(f)) for (const w of ['body', ...looksOf(info.wheels)]) if (!J.nodes.some(q => q.name === w)) bad('near', `${f}에 ${w} 노드가 없습니다`, '노드 이름은 먼 단계와 같습니다.'); } catch (e) { bad('near', `${f}을 읽을 수 없습니다: ${e.message.split(' ' + dir)[0]}`, 'glTF 2.0 바이너리로 다시 내보내세요.'); }
  facts.near = all; if (all > NEAR) bad('near', `바로 앞 단계의 삼각형이 ${all}개입니다. 등까지 ${NEAR}개까지입니다`, '틈 속의 띠, 안 보이는 안쪽 면, 촘촘한 등의 결부터 줄이세요.');
}
/** the registration in the game, played through here with the same code */
function rehearse(dir, name, id, about, info, bad) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'car-check-')); try {
    const bytes = stamped(fs.readFileSync(path.join(dir, name + '.glb')), about), file = path.join(tmp, 'model.glb'), json = path.join(tmp, 'measurements.json'); fs.writeFileSync(file, bytes); fs.writeFileSync(json, JSON.stringify(info));
    const { asset } = vehicleCandidate({ id: 'vehicles/car-' + id, revision: '1', inputs: { glb: { file, sha256: '0'.repeat(64) }, measurements: { file: json }, definition: { class: 'car', name: about.name, size: info.size, mass: info.mass, source: creditOf(about) } } });
    asset.files = { model: { path: 'model.glb' }, measurements: { path: 'measurements.json' } }; validate(asset, tmp, info.doors?.length ? ['driving', 'doors'] : ['driving']);
  } catch (e) { const said = String(e.message).split('\n')[0], hit = REHEARSAL.map(([re, f]) => { const m = re.exec(said); return m && f(m); }).find(Boolean); bad('register', hit?.[0] ?? '게임에 등록하는 검사에서 걸립니다: ' + said, hit?.[1] ?? `domains/vehicles/_module/schema/validate.mjs가 낸 말입니다. ${CONTRACT}의 값과 견주어 보세요.`); }
  finally { fs.rmSync(tmp, { recursive: true, force: true }); }
}
