// The kinds of things somebody can make, one line each. The folder of a pull request, the list of the viewer and the check all read this table. A new kind is a line here, a check of its own (<kind>.mjs beside this file) and what is seen of it (../show/<kind>.mjs).
//   folder    where its things stand: <folder>/<name>/, each with an about.json (about.mjs)
//   makers    true: in the folder of its maker, <folder>/<maker>/<name>/ (domains/vehicles/_module/runtime/names.js); about.json then says maker, name and year
//   ours      the samples: nobody changes those in a pull request, and nobody takes their names. The first one is what others are set beside
//   word      what it is called in what we say       example: which about.json to copy
//   look      the parts of which about.json has to say how they were changed, when it was made after something real
//   licences  the terms it can be given under (about.mjs); left out: those for pictures and models
//   own       true: about.json must have a field with the name of the kind. A car may have one: its driving values stand there or in its .json, which the contract looks at (domains/vehicles/_module/docs/contract.md)
//   pages     the pages of its folder (/cars/look): a thing with that name could not be told from them
import fs from 'node:fs'; import path from 'node:path';
const ALL = {
  car: { folder: 'cars', makers: true, word: '차', ours: ['dizytal/dotori', 'dizytal/dump', 'old/sedan'], example: 'cars/dizytal/dotori/about.json', look: ['그릴', '앞등', '뒷등', '범퍼', '휠'], pages: ['index', 'look', 'drive'] },
  play: { folder: 'plays', word: '놀이', ours: ['freeze'], example: 'plays/freeze/about.json', licences: ['MIT', 'CC0-1.0'], pages: ['index', 'play', 'trial'] },
  // building (건물) comes here
};
/** Each kind has a repository of its own, which says in its site.json whose it is (../pipeline/<cars|plays>.json); here, where they all come from, there are all of them */
const here = (() => { try { return JSON.parse(fs.readFileSync(path.join(import.meta.dirname, '../../../site.json'), 'utf8')).kinds; } catch { return null; } })();
export const KINDS = here ? Object.fromEntries(here.map(k => [k, ALL[k]])) : ALL;
export const kindOf = folder => Object.keys(KINDS).find(k => KINDS[k].folder === folder) ?? null;
