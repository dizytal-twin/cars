// Is it ready to be sent?   npm run check                   everything of every kind (check/kinds.mjs)
//                           npm run check -- cars/<maker>/<car>    one
// Without a name the samples (`ours` in kinds.mjs) are left out: nobody but us can put them right.
//   --json          the findings as data      --from <folder>   the things of another folder are looked at with the tools of this one (GitHub: the tools of the base, the files of who sends)
//   --since <ref>   also: what was changed since that commit is the folder of one thing and nothing else, and every commit is signed (DCO)
// Exit code 1 when something has to be put right. Files are read, never run.
import fs from 'node:fs'; import path from 'node:path'; import { execFileSync } from 'node:child_process';
import { examine } from './check/examine.mjs'; import { flat, MOVE, places, root, spot, things } from './check/folder.mjs'; import { KINDS } from './check/kinds.mjs'; import { commits, FORMAT, signed, touched } from './check/scope.mjs';
const A = process.argv.slice(2), after = f => { const i = A.indexOf(f); return i < 0 ? null : A.splice(i, 2)[1]; }, flag = f => { const i = A.indexOf(f); return i >= 0 && !!A.splice(i, 1); };
const json = flag('--json'), from = path.resolve(after('--from') ?? root), since = after('--since'), scope = [];
/** what stands in a log may not give orders to who reads it (workflow commands of GitHub start with ::) */
const plain = s => String(s).replaceAll('::', ': :').replace(/[\x00-\x08\x0b-\x1f\x7f]/g, ' ');
let names = A.map(a => a.replaceAll('\\', '/').replace(/^\.\//, '').replace(/\/+$/, ''));
if (since) { const git = (...a) => execFileSync('git', ['-C', from, '-c', 'core.quotepath=off', ...a], { encoding: 'utf8' }), changed = git('diff', '--name-status', '-z', '--no-renames', since, 'HEAD').split('\0').filter(Boolean), pairs = []; for (let i = 0; i + 1 < changed.length; i += 2) pairs.push([changed[i], changed[i + 1]]); const t = touched(pairs); scope.push(...t.findings, ...signed(commits(git('log', '--no-merges', `--format=${FORMAT}`, `${since}..HEAD`)))); names = t.things.filter(n => fs.existsSync(path.join(from, n))); }
else if (!names.length) names = Object.keys(KINDS).flatMap(k => [...flat(k, from).map(n => `${KINDS[k].folder}/${n}`), ...things(k, from).filter(t => !KINDS[k].ours.includes(t.in)).map(t => t.path)]);
const results = []; for (const n of names) { const [folder, name, ...deeper] = n.split('/'), k = Object.keys(KINDS).find(k => KINDS[k].folder === folder); if (k && !deeper.length && flat(k, from).includes(name)) { const [what, fix] = MOVE(folder, name); results.push({ path: n, ok: false, findings: [{ rule: 'folder', level: 'error', what, fix }], facts: {} }); continue; } const at = spot(n); if (!at || !fs.existsSync(path.join(from, n, '.'))) { results.push({ path: n, ok: false, findings: [{ rule: 'folder', level: 'error', what: `${n} 폴더가 없습니다`, fix: `만든 것은 ${places().join(', ')}에 둡니다. 제조사는 영문자와 숫자, 차 이름은 거기에 -까지 씁니다.` }], facts: {} }); continue; } results.push(await examine(path.join(from, n), at.kind)); }
const ok = !scope.some(f => f.level === 'error') && results.every(r => r.ok);
if (json) console.log(JSON.stringify({ ok, scope, things: results }, null, 1)); else {
  const show = L => { const S = [...L].sort((a, b) => (a.level > b.level) - (a.level < b.level)); S.forEach((f, i) => { console.log(plain(`  ${f.level === 'error' ? '틀림' : '살펴볼 것'} [${f.rule}] ${f.what}`)); if (S[i + 1]?.fix !== f.fix || S[i + 1].level !== f.level) console.log(plain(`      고치기: ${f.fix}`)); }); }; // the same advice for several in a row is given once, below them
  if (scope.length) { console.log('바꾼 자리'); show(scope); }
  for (const r of results) { const n = r.findings.filter(f => f.level === 'error').length; console.log(plain(`${r.path}: ${n ? `고칠 것 ${n}` : '모두 맞음'}${r.facts.line ? `  (${r.facts.line})` : ''}`)); show(r.findings); }
  if (!results.length && !scope.length) console.log(`아직 만든 것이 없습니다. 본보기를 보려면: npm run check -- ${Object.values(KINDS).map(k => k.folder + '/' + k.ours[0]).join(' ')}`); else console.log(ok ? '\n보내도 됩니다.' : '\n아직 보내지 마세요. 위의 "고치기"를 차례로 하고 다시 부르세요.');
}
process.exitCode = ok ? 0 : 1;
