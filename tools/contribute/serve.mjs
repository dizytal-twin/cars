// The viewer of the package:  npm start   (node tools/contribute/serve.mjs [port])   http://127.0.0.1:5850/
// It answers with the built pages (viewer/) under the folder of their kind (check/kinds.mjs), and with what those ask for: what was made, under the addresses the game asks for (show/<kind>.mjs). When a file of a thing changes, open pages load again. Only this computer can reach it.
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { spawn } from 'node:child_process'; import { fileURLToPath } from 'node:url';
import { flat, MOVE, root, spot, things } from './check/folder.mjs'; import { KINDS, kindOf } from './check/kinds.mjs'; import { apart, titleOf } from '../../domains/vehicles/_module/runtime/names.js';
export const V = path.join(root, 'viewer');
export const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.woff2': 'font/woff2', '.ogg': 'audio/ogg', '.wasm': 'application/wasm', '.glb': 'model/gltf-binary', '.txt': 'text/plain; charset=utf-8' };
/** what a page may do: everything comes from here, and the files of a pull request from GitHub. What somebody sends is looked at in these pages, and it cannot send anything anywhere */
export const POLICY = "default-src 'self' data: blob:; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' blob:; style-src 'self' 'unsafe-inline'; connect-src 'self' data: blob: https://api.github.com https://raw.githubusercontent.com; frame-src 'none'; form-action 'none'";
/** what each kind shows of itself (show/<kind>.mjs): by its name, for a package has its own kinds only */
export const SHOW = Object.fromEntries(await Promise.all(Object.keys(KINDS).map(async k => [k, await import(`./show/${k}.mjs`)]))), HOME = `/${Object.values(KINDS)[0].folder}/`;
export const all = () => [...Object.keys(KINDS).flatMap(k => flat(k).map(n => ({ path: `${KINDS[k].folder}/${n}`, kind: k, name: n, broken: MOVE(KINDS[k].folder, n).join('. '), pages: [], facts: [] }))), ...apart(Object.keys(KINDS).flatMap(k => things(k)).map(t => { const S = SHOW[t.kind], [info, not] = S.info(t); return { path: t.path, kind: t.kind, name: titleOf(t.about) || t.in, year: t.about?.year ?? null, broken: not && `${t.name}.json: ${not}`, pages: not ? [] : S.pages(t.id), facts: S.facts(not ? null : info, t.about) }; }))];
/** what a page asks for that is worked out from the folders, by its address under the base of its kind */
export const answers = kind => ({ '/site.json': () => ({ id: 'making', name: '만들기 꾸러미' }), '/api/things': all, ...SHOW[kind].answers });
/** /cars/_/world/x -> ['car', '/world/x']: a kind has its pages under its folder, and everything they read under that and _ (pipeline/cars.json, viewer.base) */
const under = u => { const m = /^\/([a-z]+)\/_(\/.*)$/.exec(u), kind = m && kindOf(m[1]); return kind ? [kind, m[2]] : null; };
/** the file behind an address */
export function place(u) {
  let m; const at = under(u); if (!at) return (m = /^\/([a-z]+)\/([a-z]*)$/.exec(u)) && KINDS[kindOf(m[1])]?.pages.includes(m[2] || 'index') ? path.join(V, (m[2] || 'index') + '.html') : Object.values(SHOW).map(S => S.open?.(u)).find(Boolean) ?? null;
  if ((m = /^\/js\/([\w-]+\.js)$/.exec(at[1]))) return path.join(V, 'js', m[1]); const own = SHOW[at[0]].place(at[1]); if (own) return own;
  const f = path.join(V, 'files', at[1]); return f.startsWith(path.join(V, 'files') + path.sep) ? f : null;
}
const open = new Set(), tell = name => { for (const r of open) r.write(`data: ${name}\n\n`); };
export const server = http.createServer((q, s) => {
  const json = (v, code = 200) => { s.writeHead(code, { 'content-type': TYPES['.json'], 'cache-control': 'no-store' }); s.end(JSON.stringify(v)); }; let u; try { u = decodeURIComponent(q.url.split('?')[0]); } catch { return json({ error: 'address' }, 400); }
  if (q.method !== 'GET' && q.method !== 'HEAD') return json({ error: 'GET' }, 405); if (!/^(127\.0\.0\.1|localhost)(:\d+)?$/.test(q.headers.host ?? '')) return json({ error: 'host' }, 403); // a page of the web cannot reach in by a name of its own
  const at = under(u), to = u === '/' ? HOME : /^\/[a-z]+$/.test(u) && kindOf(u.slice(1)) ? u + '/' : at?.[1] === '/core/viewer/' ? `/${KINDS[at[0]].folder}/` : null; if (to) { s.writeHead(302, { location: to }); return s.end(); }
  if (at?.[1] === '/events') { s.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-store' }); s.write(': open\n\n'); open.add(s); q.on('close', () => open.delete(s)); return; }
  const told = at && answers(at[0])[at[1]]; if (told) return json(told(q.headers.referer));
  if (at?.[1] === '/api/check') { const of = new URL(q.url, 'http://x').searchParams.get('of') ?? ''; if (!spot(of)) return json({ error: '이름' }, 400); const p = spawn(process.execPath, [path.join(import.meta.dirname, 'check.mjs'), of, '--json'], { cwd: root }); let out = '', err = ''; p.stdout.on('data', b => out += b); p.stderr.on('data', b => err += b); p.on('close', () => { try { json(JSON.parse(out)); } catch { json({ error: err || out }, 500); } }); return; }
  const f = place(u); let st; try { st = f && fs.statSync(f); } catch { st = null; } if (!st?.isFile()) { s.writeHead(404); return s.end(); }
  const tag = `"${st.size}-${Math.round(st.mtimeMs)}"`; if (q.headers['if-none-match'] === tag) { s.writeHead(304); return s.end(); }
  s.writeHead(200, { 'content-type': TYPES[path.extname(f)] ?? 'application/octet-stream', 'content-length': st.size, 'cache-control': 'no-cache', etag: tag, 'x-content-type-options': 'nosniff', ...(f.endsWith('.html') ? { 'content-security-policy': POLICY } : {}) }); if (q.method === 'HEAD') return s.end(); fs.createReadStream(f).pipe(s);
});
if (process.argv[1] && fs.realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  let timer; const waiting = new Set(); for (const { folder } of Object.values(KINDS)) { fs.mkdirSync(path.join(root, folder), { recursive: true }); fs.watch(path.join(root, folder), { recursive: true }, (_, f) => { if (!f || /(^|[\\/])[.]|~$|\.tmp$|__pycache__/.test(f)) return; waiting.add(folder + '/' + f.replaceAll('\\', '/')); clearTimeout(timer); timer = setTimeout(() => { for (const n of waiting) tell('world/' + n); waiting.clear(); }, 200); }); }
  const given = process.argv[2] ?? process.env.PORT, first = +(given ?? 5850); let port = first;
  server.on('error', e => { if (e.code === 'EADDRINUSE' && port < first + 20 && !given) server.listen(++port, '127.0.0.1'); else { console.error(e.code === 'EADDRINUSE' ? `${port}번 포트를 다른 프로그램이 씁니다. npm start -- <다른 번호>` : e.message); process.exit(1); } });
  server.listen(port, '127.0.0.1', () => console.log(`http://127.0.0.1:${port}${HOME}   (끝내려면 Ctrl+C)`));
}
