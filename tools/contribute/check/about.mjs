// about.json: who made a thing, from what and under which terms. The same file, with the same fields, for every kind; what only its kind needs, and stands nowhere else, stands under the name of the kind ("car": { driving }; kinds.mjs `own`).
//   { kind, [maker, year, says, was, tags: of a kind that stands in the folders of its makers; the last three may be left out], name, made: { by, url, with: [] }, licence, source: [{ what, from | title, author, licence, url }], changed: [[part, how]], <kind>: { ... } }
//   paper(thing, tell)     looks at the common fields      words(thing, text, tell)  at names that are not ours, in `text`: whatever the thing carries inside
//   namesakes(thing, others, tell)  two of one name need a year each
//   asReal(about)         made like the real one and not altered yet (changed: []): it may stand in the garage, the game takes it once it is altered (../accept.mjs)
//   still(about, kind)    of what was made after something real: the parts that carry its looks and have not been altered
//   creditOf(about, base)  the source as the game's lists have it (domains/vehicles/_module/schema/fleet.mjs); base: about.json of the car a variation is made of, whose maker is named with it
import fs from 'node:fs'; import { KINDS } from './kinds.mjs'; import { titleOf, yearOf } from '../../../domains/vehicles/_module/runtime/names.js'; import { missing, TAGS, TOLD } from '../../../domains/vehicles/_module/runtime/tags.js'; import { strangers } from '../../../core/entity/tags.js';
export const LICENCES = { 'CC0-1.0': 'https://creativecommons.org/publicdomain/zero/1.0/', 'CC-BY-4.0': 'https://creativecommons.org/licenses/by/4.0/', MIT: 'https://opensource.org/license/mit' }, WHAT = ['치수', '모양', '모델', '도구', '규칙', '상상'], USUAL = ['CC0-1.0', 'CC-BY-4.0'], SAYS = [10, 160];
const WORDS = JSON.parse(fs.readFileSync(new URL('./words.json', import.meta.url), 'utf8')), text = v => typeof v === 'string' && v.trim().length > 0;
/** a car made of another one here (variation.mjs): its shape is that car's, so nothing is asked of its shape */ const varied = about => !!about?.car && Object.hasOwn(Object(about.car), 'of');
/** two cars of one maker may have one name when they are different generations of it: then their years tell them apart. others: [{ in, about }] */
export function namesakes(thing, others, { bad }) {
  const { about } = thing, Y = yearOf(about?.year); if (!text(about?.name)) return; for (const o of others) { if (o.about?.maker !== about.maker || o.about?.name !== about.name) continue; const T = yearOf(o.about.year);
    if (!Y) bad('about.json', `${o.in}도 이름이 "${titleOf(about)}"인데 여기에 year(연식)가 없습니다`, '이름이 같은 차는 연식으로 가릅니다. 처음 나온 해를 적으세요. 예: "year": 2010. 화면에는 "모던 안단테 (2010)"처럼 나옵니다.'); else if (!T) bad('about.json', `이름이 같은 ${o.in}에 year(연식)가 없습니다`, `${o.in}/about.json에 처음 나온 해를 적어 달라고 PR에 글로 적으세요.`);
    else if (T === Y) bad('about.json', `${o.in}과 이름("${titleOf(about)}")도 연식(${Y})도 같습니다`, '같은 차를 고치는 것이면 그 폴더에서 고치고, 다른 차면 이름을 다르게 지으세요.'); }
}
export const asReal = about => !varied(about) && Array.isArray(about?.changed) && !about.changed.length;
export const still = (about, kind) => varied(about) ? [] : asReal(about) || (about?.source ?? []).some(s => ['치수', '모양', '도구'].includes(s?.what)) ? (KINDS[kind]?.look ?? []).filter(p => !(Array.isArray(about?.changed) ? about.changed : []).some(c => Array.isArray(c) && String(c[0]).includes(p))) : [];
export function creditOf(about, base = null) {
  if (base) { const a = creditOf(about), b = creditOf(base); return { ...a, title: titleOf(about), author: [...new Set([...b.author.split(', '), ...a.author.split(', ')])].join(', '), url: a.url || b.url, changes: `${titleOf(base)}에 덧입힘` }; }
  const from = (about.source ?? []).find(s => s.what === '모델'); // made of somebody else's model: it carries his name and his terms
  return { title: from?.title ?? titleOf(about), author: [from?.author, about.made?.by].filter(Boolean).join(', '), by: about.made?.by, ...(about.made?.url ? { authorUrl: about.made.url } : {}), licence: about.licence, licenceUrl: LICENCES[about.licence], url: from?.url ?? about.made?.url ?? '', via: '기여 (PR)', changes: (about.changed ?? []).map(c => c.join(': ')).join('; ') };
}
export function paper({ kind, about }, { bad, warn }) {
  const K = KINDS[kind], say = (what, fix) => bad('about.json', what, fix), copy = `${K.example}이 본보기입니다.`;
  if (about.kind !== kind) say(`kind가 ${about.kind ? `"${about.kind}"입니다` : '없습니다'}`, `${K.folder}/ 안의 것은 "kind": "${kind}"입니다.`);
  if (!text(about.name) || about.name.length > 24) say('name(게임에 보이는 이름)이 없거나 너무 깁니다', '우리가 지은 이름을 24자 안으로 적으세요. 실제 상표나 제품의 이름은 쓰지 않습니다.');
  if (K.makers) {
    if (!text(about.maker) || about.maker.length > 16) say('maker(제조사)가 없거나 너무 깁니다', '우리가 지은 제조사의 이름을 16자 안으로 적으세요. 예: "maker": "모던", "name": "안단테". name에는 차 이름만 적습니다.'); else if (text(about.name) && about.name.startsWith(about.maker)) say(`name에 제조사의 이름이 들어 있습니다: ${about.name}`, 'name에는 차 이름만 적으세요. 화면에는 maker와 name을 이어서 적습니다.');
    const is = y => Number.isInteger(y) && y >= 1886 && y <= 2100, Y = about.year; if (Y !== null && !is(Y) && !(Array.isArray(Y) && Y.length === 2 && Y.every(is) && Y[0] <= Y[1])) say(`year(연식)가 ${Y === undefined ? '없습니다' : `${JSON.stringify(Y)}입니다`}`, '그 모양의 차가 처음 나온 해를 네 자리로 적으세요. 실제 차를 따랐으면 그 차의 해, 상상으로 지었으면 지은 해, 알 수 없으면 null입니다. 예: "year": 2020. 언제까지 나왔는지도 알면 둘을 적습니다: "year": [2010, 2013]');
    // for the book of cars (도감): a line or two, and the folders it stood in before, so that what somebody has collected still finds it
    if (about.says !== undefined && !(text(about.says) && about.says.length >= SAYS[0] && about.says.length <= SAYS[1] && !/[\n<>]/.test(about.says))) say(`says(도감의 글)가 ${text(about.says) ? `${about.says.length}자이거나 줄이 나뉘어 있습니다` : '비어 있습니다'}`, `어떤 차인지 사실만 적은 한두 문장을 ${SAYS[0]}자에서 ${SAYS[1]}자로, 줄을 나누지 않고 적으세요. 아직 없으면 그 칸을 뺍니다.`);
    if (about.was !== undefined && !(Array.isArray(about.was) && about.was.every(w => typeof w === 'string' && /^[a-z0-9][a-z0-9-]*$/.test(w)) && new Set(about.was).size === about.was.length)) say('was(예전 폴더 이름)의 꼴이 다릅니다', '예전 폴더를 <제조사>-<차>로 하나씩 적으세요. 예: "was": ["modern-old"]. 폴더를 옮긴 적이 없으면 그 칸을 뺍니다.');
    // what the car is, by the table of the game: what its values tell already is not written a second time
    if (about.tags !== undefined) { const T = Array.isArray(about.tags) ? about.tags : null, odd = strangers(TAGS, about.tags), told = (T ?? []).filter(id => TOLD.includes(id)); if (odd.length) say(`tags(태그): ${odd.join(', ')}`, `안내서의 태그 표에 있는 ID만 적으세요: ${Object.keys(TAGS).filter(id => !TOLD.includes(id)).join(', ')}. 맞는 것이 없으면 빼고 PR의 "게임에 바라는 것"에 글로 적으세요.`); if (told.length) say(`tags(태그)에 게임이 스스로 아는 것이 있습니다: ${told.map(id => `${id}(${TAGS[id].name})`).join(', ')}`, '빼세요. 택시와 경찰은 쓰임(use)에서, 동력은 car.driving에서 나옵니다.'); }
    if (!varied(about)) for (const [of, n] of missing(Array.isArray(about.tags) ? about.tags : [])) { const may = Object.entries(TAGS).filter(([, t]) => t.of === of).map(([id, t]) => `${id}(${t.name})`).join(', '); if (n) say(`tags(태그)에 ${of}: ${n}개가 적혀 있습니다`, `하나만 적으세요: ${may}`); else warn('about.json', `tags(태그)에 빠진 것: ${of}`, `하나를 고르세요: ${may}. 맞는 것이 없으면 그대로 두고 PR에 적으세요.`); }
  }
  if (!text(about.made?.by)) say('made.by(만든 사람)가 없습니다', '이름이나 별명, GitHub 아이디 가운데 공개해도 되는 것을 적으세요. 게임의 만든 이 목록에 이대로 나옵니다.');
  // these become links on the page of sources, for everybody who plays
  for (const [k, v] of [['made.url', about.made?.url], ...(Array.isArray(about.source) ? about.source : []).map((s, i) => [`source[${i}].url`, s?.url])]) if (v && !(typeof v === 'string' && /^https?:\/\/[^\s"'<>]+$/.test(v) && URL.canParse(v))) say(`${k}이 주소가 아닙니다: ${String(v).slice(0, 60)}`, 'https://로 시작하는 주소만 적으세요. 없으면 비워 둡니다.');
  if (!Array.isArray(about.made?.with) || !about.made.with.length) say('made.with(만든 도구)가 없습니다', '쓴 도구와 AI를 적으세요. 예: ["pipeline/made", "Blender 5.3", "Claude Code"]');
  const may = K.licences ?? USUAL; if (!may.includes(about.licence)) say(`licence가 ${about.licence ? `"${about.licence}"입니다` : '없습니다'}`, `${K.word}에 쓸 수 있는 것은 ${may.join(', ')}입니다.${K.licences ? '' : ' 남의 모델에서 가져왔고 그것이 CC-BY면 이것도 CC-BY-4.0입니다.'}`);
  const S = Array.isArray(about.source) ? about.source : [];
  if (!S.length) say('source(무엇을 보고 만들었나)가 없습니다', `하나 이상 적으세요. 상상으로만 만들었으면 [{ "what": "상상", "from": "본뜬 것이 없음" }]. ${K.look ? '치수를 제원표에서 가져왔으면 [{ "what": "치수", "from": "제조사 제원표", "url": "https://…" }]' : '이미 있는 놀이의 규칙을 따랐으면 [{ "what": "규칙", "from": "어느 놀이" }]'}. ${copy}`);
  for (const [i, s] of S.entries()) {
    if (!WHAT.includes(s?.what)) say(`source[${i}].what이 ${s?.what ? `"${s.what}"입니다` : '없습니다'}`, '치수(숫자만), 모양(사진이나 실물을 봄), 모델(남의 3D 모델에서 면을 가져옴), 도구(이 저장소의 도구나 본보기에서 시작함), 규칙(이미 있는 놀이의 규칙을 따름), 상상 중 하나입니다.');
    else if (s.what === '모델') { for (const k of ['title', 'author', 'licence', 'url']) if (!text(s[k])) say(`source[${i}]: 남의 모델에서 가져왔는데 ${k}이 없습니다`, 'title, author, licence, url을 모두 적으세요. 비워 두면 저작자를 밝히는 조건(CC BY)을 어깁니다.'); if (s.licence && !/^(CC0-1\.0|CC-BY-[34]\.0)$/.test(s.licence)) say(`source[${i}]: ${s.licence}인 모델은 쓸 수 없습니다`, 'CC0나 CC BY만 됩니다. SA, NC, ND가 붙은 것, "개인용", 게임에서 뽑은 것은 안 됩니다.'); if (/^CC-BY/.test(s.licence ?? '') && about.licence === 'CC0-1.0') say('CC BY인 모델에서 가져온 것을 CC0로 낼 수 없습니다', 'licence를 CC-BY-4.0으로 바꾸세요.'); }
    else if (!text(s.from)) say(`source[${i}].from이 없습니다`, '어디서 보았는지 한 줄로 적으세요. 주소가 있으면 url에.');
  }
  // made after something real, or after a sample: first like it, then with looks of its own. The first step alone is told by an empty list
  const table = Array.isArray(about.changed) && about.changed.every(c => Array.isArray(c) && c.length === 2 && c.every(text)) ? about.changed : null, copied = !varied(about) && S.some(s => ['치수', '모양', '도구'].includes(s?.what)), open = still(about, kind);
  if (about.changed && !table) say('changed의 꼴이 다릅니다', '[["그릴", "무엇을 어떻게 바꿨는지"], …]처럼 두 칸짜리 줄로 적으세요.');
  else if (K.look && asReal(about)) warn('about.json', '변형하기 전의 본모습입니다 (changed가 비어 있습니다)', `대기 차고까지는 이대로 갑니다. 게임에는 ${K.look.join(', ')}을 바꾸고 changed에 한 줄씩 적은 뒤에 들어갑니다.`);
  else if (copied && !about.changed) say(`changed(바꾼 모양의 표)가 없습니다`, `변형했으면 ${K.look.join(', ')}마다 한 줄씩 어떻게 바꿨는지 적으세요. 그 부품이 없으면 "없음"이라고 적습니다. 실제 차와 같게만 만들고 아직 변형하지 않았으면 "changed": []로 둡니다.`);
  else if (open.length) warn('about.json', `아직 실제 차와 같은 곳이 있습니다: ${open.join(', ')}`, `대기 차고까지는 이대로 갑니다. 게임에는 ${K.look.join(', ')}을 모두 바꾸고 changed에 한 줄씩 적은 뒤에 들어갑니다. 그 부품이 없으면 "없음"이라고 적습니다.`);
  if (K.own && (!about[kind] || typeof about[kind] !== 'object')) say(`"${kind}" 칸이 없습니다`, `${K.word}만의 값이 들어가는 칸입니다. ${copy}`);
}
const escape = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), anyOf = L => new RegExp(L.map(w => /^[\x20-\x7e]+$/.test(w) ? `(?<![a-z0-9])${escape(w)}(?![a-z0-9])` : escape(w)).join('|'), 'gi'), MARKS = anyOf([...WORDS.makers, ...WORDS.models]), NAMES = anyOf([...WORDS.makers, ...WORDS.models, ...WORDS.name]);
const PLATE = /(?<!\d)\d{2,3}\s?[가-힣]\s?\d{4}(?!\d)/g, HOME = /[A-Za-z]:[\\/]+Users[\\/]|\/(?:home|Users)\/\w|[\w.+-]+@[\w-]+\.[a-z]{2,}/i;
export function words({ in: name, about }, inside, { bad }) {
  const hits = [...new Set([...(`${inside.replace(/_/g, ' ')} ${text(about?.says) ? about.says : ''}`.match(MARKS) ?? []), ...(`${name.replace(/[-/]/g, ' ')} ${titleOf(about)}`.match(NAMES) ?? [])])];
  if (hits.length) bad('names', `실제 상표나 제품의 이름이 들어 있습니다: ${hits.join(', ')}`, 'about.json의 maker, name, says, 폴더 이름, 파일 속의 노드·메시·재질 이름에서 빼고 우리가 지은 이름으로 바꾸세요. 무엇의 치수를 따랐는지는 about.json의 source에 적어도 됩니다.');
  const plates = [...new Set((inside + titleOf(about)).match(PLATE) ?? [])]; if (plates.length) bad('plate', `번호판의 글자로 보이는 것이 있습니다: ${plates.join(', ')}`, '번호는 게임이 씁니다. plate 역할의 빈 판(520 × 110 mm)만 두세요.');
  if (HOME.test(inside + JSON.stringify(about ?? ''))) bad('private', '전자 우편이나 컴퓨터의 폴더 경로가 들어 있습니다', '파일의 extras, 노드 이름, json, about.json에서 그것을 빼세요. 공개 저장소에 올라가면 누구나 봅니다.');
}
