// What a car is, in words that others go by too (core/entity/tags.js): its class, its body, what it is used for, what drives it. The one table of them: the traffic, a play ("get into any taxi": has(kind, 'taxi')) and whoever puts cars in order read it here, by api.js. Every kind of the game's list carries its tags (../schema/fleet.mjs).
//   TAGS             { id: { name, of, rank } }, the classes from the smallest up, first the cars, then the SUVs, then what carries more
//   tagsOf(kind)     all that is true of a kind of the list { tags: those written for it, class, driving, watts }      of a variation: with those of the car it is made of
//   missing(tags)    the sorts of tags of which every car has just one, and this one has none, or more than one
// Only the class and the body are written down, in about.json of the car (and `hybrid`, which its values do not tell). The rest is worked out of what the car is driven by: whoever writes that too gets told (TOLD).
export const TAGS = {
  city: { name: '경차', of: '급', rank: 1 }, small: { name: '소형', of: '급', rank: 2 }, compact: { name: '준중형', of: '급', rank: 3 }, midsize: { name: '중형', of: '급', rank: 4 }, large: { name: '준대형', of: '급', rank: 5 }, full: { name: '대형', of: '급', rank: 6 }, racing: { name: '경주용', of: '급', rank: 7 },
  'small-suv': { name: '소형 SUV', of: '급', rank: 8 }, 'compact-suv': { name: '준중형 SUV', of: '급', rank: 9 }, 'midsize-suv': { name: '중형 SUV', of: '급', rank: 10 }, 'large-suv': { name: '대형 SUV', of: '급', rank: 11 }, people: { name: '승합', of: '급', rank: 12 }, goods: { name: '화물', of: '급', rank: 13 },
  sedan: { name: '세단', of: '차체' }, hatchback: { name: '해치백', of: '차체' }, wagon: { name: '왜건', of: '차체' }, coupe: { name: '쿠페', of: '차체' }, convertible: { name: '컨버터블', of: '차체' }, suv: { name: 'SUV', of: '차체' }, minivan: { name: '미니밴', of: '차체' }, van: { name: '밴', of: '차체' }, pickup: { name: '픽업', of: '차체' }, truck: { name: '트럭', of: '차체' }, 'open-wheel': { name: '오픈휠', of: '차체' },
  taxi: { name: '택시', of: '쓰임' }, 'call-taxi': { name: '콜택시', of: '쓰임' }, police: { name: '경찰', of: '쓰임' },
  petrol: { name: '휘발유', of: '동력' }, diesel: { name: '디젤', of: '동력' }, hybrid: { name: '하이브리드', of: '동력' }, electric: { name: '전기', of: '동력' },
};
export const TOLD = ['taxi', 'police', 'petrol', 'diesel', 'electric'], ONE = ['급', '차체'];
const fuel = ({ driving: D, watts }, own) => own.includes('hybrid') ? [] : D ? [D.electric ? 'electric' : D.motor?.diesel ? 'diesel' : 'petrol'] : watts ? ['electric'] : [];
export function tagsOf(kind, base = null) { const own = [...base?.tags ?? [], ...kind.tags ?? []], all = new Set([...own, ...TOLD.includes(kind.class) ? [kind.class] : [], ...base ? [] : fuel(kind, own)]); return Object.keys(TAGS).filter(id => all.delete(id)).concat(...all); /* in the order of the table; what is not in it stays, to be told of */ }
export const missing = tags => ONE.map(of => [of, tags.filter(id => TAGS[id]?.of === of).length]).filter(([, n]) => n !== 1);
