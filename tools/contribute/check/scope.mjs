// What a pull request may touch: the folder of one thing of one kind (kinds.mjs). touched([[status, path]]) -> { things: ['cars/modern/van'], findings }
// Whether who sends it has said that he may (root/DCO.txt). signed([{ id, subject, mail, by: ['Name <mail>'] }]) -> findings. No address is ever printed: what stands in a log of GitHub is public.
import path from 'node:path/posix'; import { deep, MOVE, places, spot } from './folder.mjs'; import { KINDS, kindOf } from './kinds.mjs';
export function touched(pairs) {
  const found = new Set(), out = [], findings = [], tell = (level, what, fix) => findings.push({ rule: 'scope', level, what, fix }), where = places().join(', '), old = new Set(pairs.filter(([s, f]) => s !== 'D' && /^[^/]+\/[^/]+\/about\.json$/.test(f) && KINDS[kindOf(f.split('/')[0])]?.makers).map(([, f]) => path.dirname(f)));
  for (const f of old) tell('error', ...MOVE(...f.split('/')));
  for (const [, f] of pairs) { if (old.has(f.split('/').slice(0, 2).join('/'))) continue; const P = f.split('/'), kind = kindOf(P[0]), n = kind && deep(kind) + 1, at = kind && P.length > n && spot(P.slice(0, n).join('/')); if (at) found.add(at.path); else out.push(f); }
  if (out.length) tell('error', `만든 것의 폴더 밖을 고쳤습니다: ${out.slice(0, 8).join(', ')}${out.length > 8 ? ` 외 ${out.length - 8}개` : ''}`, `PR은 폴더 하나(${where})만 바꿉니다. 나머지는 되돌리세요: git checkout origin/main -- <파일>. 거기는 다른 저장소에서 뽑아낸 것이라 여기서 고쳐도 다음에 덮입니다. 게임이나 도구에 바라는 것은 PR의 "게임에 바라는 것"에 글로 적으세요 (AGENTS.md의 "여기서 되는 것과 안 되는 것").`);
  if (found.size > 1) tell('error', `여러 개를 함께 바꿨습니다: ${[...found].join(', ')}`, '한 PR에 하나입니다. 가지를 나누세요.');
  for (const t of found) { const at = spot(t); if (KINDS[at.kind].ours.includes(at.in)) tell('error', `본보기 ${t}을 고쳤습니다`, `새 이름의 폴더에 베껴 쓰세요: ${where}`); }
  if (!pairs.length) tell('warn', '바뀐 파일이 없습니다', '커밋했는지 보세요.');
  return { things: [...found], findings };
}
/** commits of the pull request, without those that only join branches: as git writes them with FORMAT, one after the other */
export const FORMAT = '%h%x1f%s%x1f%ae%x1f%(trailers:key=Signed-off-by,valueonly,separator=%x1e)%x00', commits = text => text.split('\0').map(s => s.replace(/^\n/, '')).filter(Boolean).map(s => { const [id, subject, mail, by = ''] = s.split('\x1f'); return { id, subject, mail, by: by.split('\x1e').filter(Boolean) }; });
export function signed(list) {
  const same = (c, s) => /^\S.*<([^<>\s]+)>$/.exec(s.trim())?.[1].toLowerCase() === c.mail.toLowerCase(), bad = list.filter(c => !c.by.some(s => same(c, s)));
  return bad.length ? [{ rule: 'sign', level: 'error', what: `서명 한 줄(Signed-off-by)이 없거나 커밋한 사람의 것이 아닌 커밋: ${bad.slice(0, 8).map(c => `${c.id} ${c.subject.slice(0, 40)}`).join(', ')}${bad.length > 8 ? ` 외 ${bad.length - 8}개` : ''}`, fix: '사람이 DCO.txt를 읽고 "내가 내놓을 권리가 있다"에 동의하면 넣습니다. 하나면 git commit --amend -s --no-edit, 여럿이면 git rebase --signoff origin/main. 그런 뒤 다시 올리세요.' }] : [];
}
