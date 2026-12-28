// What a thing is, in words that others go by too: its class, its body, what it is used for. One table of them, with the domain whose things they are; a thing names those that are true of it (`tags: ['sedan', 'taxi']`). A book of things collected sorts by them (core/collect), and a play or the traffic asks for "any taxi". No tag is known in here.
//   table   { id: { name: '준대형', of: '급', rank? } }      of: the kind it belongs to     rank: where it stands among those of its kind, the low ones first; one without a rank stands in the order of the table, behind the one before it
//   flaws(table) -> what is wrong with it, in words, [] nothing      strangers(table, tags) -> what is wrong with those of one thing
//   has(thing, id) -> is it one      kinds(table) -> the kinds, in the order in which the table first names them      told(table, tags) -> their names, kind by kind
//   rankOf(table, id) -> number, undefined when it is not in the table      placed(table, tags, kind) -> the rank of its tag of that kind, the lowest when it has more; undefined: it has none
//   sorted(list, by) -> the list by several measures at once      by: [thing => number | undefined, …], the first weighs most. What has no number stays behind the one the list has before it; what is alike stays as it was
const ID=/^[a-z0-9][a-z0-9-]*$/, KNOWN=['name','of','rank'], text=v=>typeof v==='string' && v.trim().length>0, own=v=>v!==null && typeof v==='object' && !Array.isArray(v);
export function flaws(table) {
  if (!own(table)) return ['태그의 표가 { id: { name, of, rank } }가 아니다']; const F=[], said=new Set();
  for (const [id,t] of Object.entries(table)) { const says=m=>F.push(`태그 "${id}": ${m}`); if (!ID.test(id)) says('ID는 영문 소문자, 숫자, 붙임표로 쓴다'); if (!own(t)) { says('{ name, of, rank }가 아니다'); continue; }
    for (const k of Object.keys(t)) if (!KNOWN.includes(k)) says(`모르는 값 "${k}" (아는 것: ${KNOWN.join(', ')})`); if (!text(t.name)) says('name(이름)이 없다'); if (!text(t.of)) says('of(갈래)가 없다'); if (t.rank!==undefined && !Number.isFinite(t.rank)) says(`rank는 수다 (${JSON.stringify(t.rank)})`);
    const k=`${t.of}/${t.name}`; if (said.has(k)) says(`갈래 "${t.of}"에 이름 "${t.name}"이 둘이다`); said.add(k); }
  return F;
}
export const strangers=(table,tags)=>!Array.isArray(tags) ? ['tags가 목록이 아니다. 없으면 적지 않는다'] : [...tags.filter(id=>!Object.hasOwn(table ?? {},id)).map(id=>`표에 없는 태그 ${JSON.stringify(id)}`),...(new Set(tags).size<tags.length ? ['같은 태그가 두 번 있다'] : [])];
export const has=(thing,id)=>!!thing?.tags?.includes(id);
export const kinds=table=>[...new Set(Object.values(table).map(t=>t.of))];
export const told=(table,tags=[])=>kinds(table).flatMap(k=>tags.filter(id=>table[id]?.of===k).map(id=>table[id].name));
const ranks=new WeakMap(); function all(table) { let R=ranks.get(table); if (!R) { R=new Map(); const last=new Map(); for (const [id,t] of Object.entries(table)) { const r=t.rank ?? last.get(t.of) ?? 0; last.set(t.of,r); R.set(id,r); } ranks.set(table,R); } return R; }
export const rankOf=(table,id)=>all(table).get(id);
export const placed=(table,tags=[],kind)=>{ let r; for (const id of tags) if (table[id]?.of===kind) { const q=rankOf(table,id); if (r===undefined || q<r) r=q; } return r; };
export function sorted(list,by) {
  if (!by.length || list.length<2) return [...list]; const [first,...rest]=by; let last=-Infinity; const at=new Map(list.map(q=>[q,last=first(q) ?? last])), L=[...list].sort((a,b)=>at.get(a)===at.get(b) ? 0 : at.get(a)-at.get(b)), out=[];
  for (let i=0;i<L.length;) { let j=i; while (j<L.length && at.get(L[j])===at.get(L[i])) j++; out.push(...sorted(L.slice(i,j),rest)); i=j; } return out;
}
