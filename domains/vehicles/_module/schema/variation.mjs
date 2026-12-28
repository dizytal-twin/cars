// What a variation says of itself (docs/variations.md): about.json "car" { of, use, colours, wears }. A variation is a car that is made of another one: its shape, its engine, its sounds and its doors are those of that car, and only what it wears is its own.
//   faults(car)   -> [{ what, fix }]      made: is there such a car and what is it (tools/contribute/check/variation.mjs asks that)
//   FROM          the sides it can be painted from, and what the two numbers of a place mean there
export const USES = { car: '보통 차', taxi: '택시 (노란 영업용 번호판)' };
/** flat: a place on the car -> the two numbers one writes; way: where the eye is; across: which way one reads there, up: which way letters stand, both as a change of the two numbers. side: both flanks, and what is written is read from left to right on both */
export const FROM = {
  left: { flat: q => [q[2], q[1]], way: [1, 0, 0], across: [-1, 0], up: [0, 1] }, right: { flat: q => [q[2], q[1]], way: [-1, 0, 0], across: [1, 0], up: [0, 1] },
  front: { flat: q => [q[0], q[1]], way: [0, 0, 1], across: [1, 0], up: [0, 1] }, back: { flat: q => [q[0], q[1]], way: [0, 0, -1], across: [-1, 0], up: [0, 1] },
  top: { flat: q => [q[0], q[2]], way: [0, 1, 0], across: [-1, 0], up: [0, 1] },
};
export const sidesOf = from => from === 'side' ? ['left', 'right'] : [from];
/** what may move, so that what sits on it moves with it */ export const ON = ['body', 'door_FL', 'door_FR', 'door_RL', 'door_RR', 'hood', 'trunk'];
export const SIGN = { z: -.1, size: [.52, .13, .15], colour: '#e6dcc4', ink: '#1b1c1e' };
const HEX = /^#[0-9a-f]{6}$/, num = (v, a, b) => typeof v === 'number' && v >= a && v <= b, pair = q => Array.isArray(q) && q.length === 2 && q.every(v => num(v, -9, 9)), KEYS = { sign: ['sign', 'z', 'size', 'colour', 'ink'], paint: ['paint', 'from', 'colour'], words: ['words', 'from', 'at', 'high', 'turn', 'colour'], model: ['model', 'at', 'z', 'on'] };
const PHONE = /\d{2,4}[)\-. ]{1,2}\d{3,4}[-. ]\d{4}|\b1\d{3}-\d{4}\b/;
export function faults(car) {
  const out = [], say = (what, fix) => out.push({ what, fix }), DOC = 'domains/vehicles/_module/docs/variations.md';
  if (typeof car.of !== 'string') say('car.of(바탕 차)가 글자가 아닙니다', '바탕으로 삼을 차의 폴더를 적으세요. <제조사>/<차>. 예: "of": "science/5".');
  if (!Object.hasOwn(USES, car.use ?? 'car')) say(`car.use가 "${car.use}"입니다`, `${Object.keys(USES).join(', ')} 가운데 하나입니다. 경찰차와 구급차처럼 놀이와 이어지는 쓰임은 게임이 정하므로 PR에 글로 적으세요.`);
  for (const k of Object.keys(car)) if (!['of', 'use', 'colours', 'wears'].includes(k)) say(`car.${k}: 파생 차에는 적지 않습니다`, `엔진, 크기, 무게, 소리, 등은 바탕 차의 것을 그대로 씁니다. 그것을 바꾸려면 새 차로 만드세요. 적을 수 있는 것은 ${DOC}의 표에 있습니다.`);
  if (car.colours !== undefined && !(Array.isArray(car.colours) && car.colours.length && car.colours.every(c => Array.isArray(c) && c.length === 3 && HEX.test(c[0]) && num(c[1], .001, 1000) && num(c[2], 0, 1)))) say('car.colours의 꼴이 다릅니다', '[["#e4e5e1", 0.6, 0.15], …]처럼 색(작은 글자 여섯 자리), 얼마나 자주(서로 견준 몫), 금속 칠의 정도(0 단색 ~ 1 메탈릭)를 적으세요. 빼면 쓰임의 색을 씁니다.');
  if (!Array.isArray(car.wears) || car.wears.length > 40) { say('car.wears(덧입히는 것)가 목록이 아니거나 40개가 넘습니다', '색만 다르면 빈 목록 []으로 두세요.'); return out; }
  car.wears.forEach((w, i) => {
    const at = `car.wears[${i}]`, kinds = Object.keys(KEYS).filter(k => w && Object.hasOwn(w, k)); if (kinds.length !== 1) { say(`${at}: 무엇인지 알 수 없습니다`, `한 줄에 하나입니다: ${Object.keys(KEYS).join(', ')} 가운데 하나를 적으세요. ${DOC}`); return; }
    const [kind] = kinds, bad = (what, fix) => say(`${at} (${kind}): ${what}`, fix); for (const k of Object.keys(w)) if (!KEYS[kind].includes(k)) bad(`${k}이라는 칸은 없습니다`, `쓸 수 있는 칸: ${KEYS[kind].join(', ')}.`);
    for (const k of ['colour', 'ink']) if (w[k] !== undefined ? !HEX.test(w[k]) : k === 'colour' && (kind === 'paint' || kind === 'words')) bad(`${k}가 색이 아닙니다`, '"#e0761b"처럼 # 뒤에 작은 글자 여섯 자리로 적으세요.');
    if (kind === 'paint' || kind === 'words') if (w.from !== 'side' && !Object.hasOwn(FROM, w.from ?? '')) bad('from(어느 쪽에서 보고 그리나)이 없습니다', `side(양쪽 옆), ${Object.keys(FROM).join(', ')} 가운데 하나입니다.`);
    if (kind === 'paint' && !(Array.isArray(w.paint) && w.paint.length >= 3 && w.paint.length <= 200 && w.paint.every(pair))) bad('paint가 윤곽이 아닙니다', '점 셋 이상을 차례로 적은 목록입니다(미터). 옆이면 [앞뒤 z, 높이 y], 앞뒤면 [좌우 x, 높이 y], 위면 [좌우 x, 앞뒤 z]. 마지막 점은 첫 점과 저절로 이어집니다.');
    if (kind === 'sign' || kind === 'words') { const t = w[kind], most = kind === 'sign' ? 8 : 24; if (typeof t !== 'string' || !t.trim() || t.length > most) bad('글자가 없거나 너무 깁니다', `${most}자까지입니다.`); else if (PHONE.test(t)) bad(`전화번호로 보이는 글자입니다: ${t}`, '실제로 걸리는 번호일 수 있으므로 넣지 않습니다. 빼거나 다른 말로 바꾸세요.'); }
    if (kind === 'words') { if (!pair(w.at)) bad('at(글자의 가운데)이 없습니다', '윤곽과 같은 두 숫자입니다. 옆이면 [앞뒤 z, 높이 y].'); if (!num(w.high, .03, .8)) bad('high(글자의 높이)가 0.03~0.8 m가 아닙니다', '문에 적는 글자는 보통 0.06~0.12입니다.'); if (w.turn !== undefined && !num(w.turn, -360, 360)) bad('turn이 각도가 아닙니다', '시계 반대쪽으로 도는 각도(도)입니다.'); }
    if (kind === 'sign' && w.size !== undefined && !(Array.isArray(w.size) && w.size.length === 3 && num(w.size[0], .1, 1.4) && num(w.size[1], .05, .5) && num(w.size[2], .05, .4))) bad('size가 이상합니다', '[폭, 앞뒤, 높이] (미터)입니다. 보통 택시는 [0.52, 0.13, 0.15].');
    if (kind === 'model') { if (!/^make\/[a-z0-9-]+\.glb$/.test(w.model)) bad('model이 make/ 안의 GLB가 아닙니다', '예: "model": "make/light-bar.glb".'); if (w.at !== undefined && !(Array.isArray(w.at) && w.at.length === 3 && w.at.every(v => num(v, -9, 9)))) bad('at이 자리가 아닙니다', '[왼쪽 x, 위 y, 앞 z]를 적거나, 지붕 위에 얹으려면 at을 빼고 z만 적으세요.'); if (w.on !== undefined && !ON.includes(w.on)) bad(`on이 "${w.on}"입니다`, `무엇에 붙어 함께 움직이나입니다: ${ON.join(', ')}.`); }
    if (w.z !== undefined && !num(w.z, -6, 6)) bad('z가 자리가 아닙니다', '지붕에서 앞뒤로 어디에 얹는지입니다(미터, 앞이 +).');
  });
  return out;
}
