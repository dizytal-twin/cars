// Pictures of a thing beside the sample, for who has no browser before him (an agent):   npm run look -- cars/<maker>/<car>      npm run look -- plays/<name>
//   -> .cache/look/<name>.png and <name>-levels.png, two sheets (the middle of each picture, as large as it is; of a play the whole picture, smaller), and each picture whole beside them.      npm run look -- cars/<maker>/<car> <picture> …   only those (their names stand on the sheet)      many=3: a play with so many people
// A play is photographed while it goes on and nobody steers it (its people have to be fetched: npm run people).      It opens the pages of the package in a browser without a window (browser.mjs).
import fs from 'node:fs'; import path from 'node:path'; import { places, root, spot } from './check/folder.mjs'; import { browser, served } from './browser.mjs';
/** kind -> the pages it is looked at in (show/<kind>.mjs, shots): { page, pictures: [[name, what it shows, sheet, ...how]], run: (how) -> what the page is told; what comes back is said in words, whole: the picture as it is and not its middle } */
const shots = async (kind, name, many) => (await import(`./show/${kind}.mjs`)).shots(name, many);
/** -> { files: the sheets first, sheets: how many of them, said: what the pages told } */
export async function look(kind, name, only = [], many = null) {
  const out = path.join(root, '.cache/look'), all = await shots(kind, name, many), sets = all.map(s => ({ ...s, pictures: only.length ? s.pictures.filter(p => only.includes(p[0])) : s.pictures })).filter(s => s.pictures.length); if (!sets.length) throw Error('그런 그림이 없습니다. 있는 것: ' + all.flatMap(s => s.pictures.map(p => p[0])).join(', '));
  fs.mkdirSync(out, { recursive: true });
  return served(async at => { const b = await browser(); try {
    const made = [], said = [];
    for (const { page, pictures, run, whole } of sets) { await b.go(at + page); for (const [id, title, sheet, ...how] of pictures) { const t = await b.run(run(...how)); if (t && !said.includes(t)) said.push(t); const f = path.join(out, `${name}-${id}.png`), png = await b.picture(); fs.writeFileSync(f, png); made.push({ id, title, sheet, png, f, whole }); } }
    const files = made.map(m => m.f); if (only.length) return { files, sheets: files.length, said };
    for (const n of [1, 0]) { const L = made.filter(m => m.sheet === n); if (!L.length) continue; const wide = L.length > 4 ? 3 : 2; await b.size(wide * 640, Math.ceil(L.length / wide) * 384);
      await b.run(`document.adoptedStyleSheets=[];document.head.replaceChildren();document.body.style='margin:0;background:#111;color:#fff;font:15px system-ui';document.body.innerHTML=${JSON.stringify(`<div style="display:grid;grid-template-columns:repeat(${wide},640px)">${L.map(({ id, title, png, whole }) => `<div style="height:384px"><img src="data:image/png;base64,${png.toString('base64')}" style="display:block;width:640px;height:360px;object-fit:${whole ? 'cover' : 'none'}"><b style="padding:2px 8px">${title} <span style="opacity:.6">${id}</span></b></div>`).join('')}</div>`)};Promise.all([...document.images].map(i=>i.decode())).then(()=>'')`);
      const f = path.join(out, name + (n ? '-levels' : '') + '.png'); fs.writeFileSync(f, await b.picture()); files.unshift(f); }
    return { files, sheets: files.length - made.length, said };
  } finally { await b.close(); } });
}
if (process.argv[1] && import.meta.filename === fs.realpathSync(process.argv[1])) {
  const [of = '', ...rest] = process.argv.slice(2), many = rest.find(a => /^many=\d+$/.test(a))?.slice(5), only = rest.filter(a => !a.startsWith('many=')), at = spot(of);
  if (!at || !fs.existsSync(path.join(root, at.path))) { console.log(places().map(p => `npm run look -- ${p}`).join('\n')); process.exit(2); } const { kind, id: name } = at;
  try { const { files, sheets, said } = await look(kind, name, only, many); for (const f of files.slice(0, sheets)) console.log(path.relative(root, f)); if (files.length > sheets) console.log(`따로 크게: ${files.slice(sheets).map(f => path.relative(root, f)).join(', ')}`); for (const t of said) console.log(t); } catch (e) { console.log(e.message); process.exitCode = 1; }
  setTimeout(() => process.exit(), 1000).unref(); // a browser that hangs keeps its line open
}
