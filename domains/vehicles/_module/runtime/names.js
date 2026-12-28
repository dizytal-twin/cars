// How the things somebody makes are called. A car stands in the folder of its maker, cars/<maker>/<car>/, and its files bear the name of the car (cars/modern/andante/andante.glb). In the lists of the game, in the addresses of the pages and wherever one word is wanted it is <maker>-<car>: a maker's name has no '-', so either can be told from the other.
// No Node in here: the pages read it too (apps/contribute/view/pr.js).
//   partsOf('modern-andante') -> ['modern', 'andante'] | null       idOf('modern', 'andante') -> 'modern-andante'       titleOf(about) -> '모던 안단테'
//   yearOf(2010 | [2010, 2013]) -> 2010, the year it came out | null       yearsSaid(the same) -> '2010년' | '2010~2013년' | ''       apart(list) of { name, year }: what bears the name of another one in the list, another generation of the same car, gets its year behind it: '모던 안단테 (2010)'. Here and nowhere else, so that a car is called the same in the book, in the notice, on getting in and in every list
//   fits(name), fitsMaker(name)      may a car, a maker be called that
export const MAKER = '[a-z][a-z0-9]{1,20}', CAR = '[a-z0-9][a-z0-9-]{0,30}', whole = p => new RegExp(`^(?:${p})$`), maker = whole(MAKER), car = whole(CAR);
export const fitsMaker = s => maker.test(s ?? ''), fits = s => car.test(s ?? ''), idOf = (of, name) => of ? of + '-' + name : name;
export const partsOf = id => { const i = String(id).indexOf('-'), P = i < 0 ? null : [id.slice(0, i), id.slice(i + 1)]; return P && fitsMaker(P[0]) && fits(P[1]) ? P : null; };
export const titleOf = about => [about?.maker, about?.name].filter(Boolean).join(' ');
export const yearOf = year => (Array.isArray(year) ? year[0] : year) ?? null, yearsSaid = year => !yearOf(year) ? '' : Array.isArray(year) && year[1] !== year[0] ? `${year[0]}~${year[1]}년` : `${yearOf(year)}년`;
export function apart(list) { const n = Map.groupBy(list, q => q.name); for (const q of list) if (n.get(q.name)?.length > 1 && yearOf(q.year)) q.said = `${q.name} (${yearOf(q.year)})`; for (const q of list) if (q.said) { q.name = q.said; delete q.said; } return list; }
/** a file of a car as the pages ask for it (modern-andante-near.glb) and as it lies in its folder (andante-near.glb) */
export const fileOf = (id, file) => { const P = partsOf(id); return P && (file.startsWith(id + '.') || file.startsWith(id + '-')) ? P[1] + file.slice(id.length) : file; };
