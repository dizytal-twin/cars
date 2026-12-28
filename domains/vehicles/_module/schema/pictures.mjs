// The pictures of the book of cars (runtime/book.js), made beforehand (pipeline/pictures.mjs): ../pictures/<kind>-<revision>.webp, of a variation <kind>-<revision>-<revision of its car>.webp. The revision in the name says of which shape it is: after a new one there is none until it is made again.
import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
export const PICTURES = fileURLToPath(new URL('../pictures', import.meta.url));
/** kinds: as in everywhere.json */ export const nameOf = (id, kinds) => { const k = kinds[id]; return `${id}-${[k, ...k.of ? [kinds[k.of]] : []].map(q => q.asset.revision).join('-')}.webp`; };
let there = null; /** the picture of a kind as it is now: { name, file }, null where none has been made */
export function pictureOf(id, kinds, anew = false) { if (anew || !there) there = new Set(fs.existsSync(PICTURES) ? fs.readdirSync(PICTURES) : []); const name = nameOf(id, kinds); return there.has(name) ? { name, file: path.join(PICTURES, name) } : null; }
