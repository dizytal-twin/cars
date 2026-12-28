// The sounds of a car, played one by one and measured, for who has no ears before him (an agent):   npm run sounds -- cars/<maker>/<car>
//   Every file its json names (sounds and engine) is unpacked by the Chrome or Edge that is installed, without a window and without a loudspeaker, as the game will unpack it. Said of each: seconds, loudness, the pitch in which it is strongest, whether it goes round without a seam.
//   The numbers the game sets the loudness by are written into <name>.json (levels). A file that is changed has to be measured again: npm run check says so.
import fs from 'node:fs'; import path from 'node:path'; import { read, root, spot } from './check/folder.mjs'; import { browser } from './browser.mjs';
import { filesOf, looping } from '../../domains/vehicles/_module/runtime/takes.js'; import { mark, SEAM } from '../../domains/vehicles/_module/schema/sounds.mjs'; import { measured, tone } from '../../domains/vehicles/_module/pipeline/takes.mjs';
/** dir: the folder of the car -> [{ file, ...measured, hz, round } or { file, error }], and the levels written */
export async function sounds(dir) {
  const json = path.join(dir, path.basename(dir) + '.json'), [info, not] = read(json); if (!info) throw Error(path.basename(json) + ': ' + not); const names = filesOf(info), round = looping(info), levels = {}, rows = []; if (!names.length) return rows;
  const b = await browser(); try {
    for (const file of names) { const f = path.join(dir, 'sounds', file); if (!fs.existsSync(f)) { rows.push({ file, error: 'sounds/에 없습니다' }); continue; } const bytes = fs.readFileSync(f); let q;
      try { q = JSON.parse(await b.run(`(async()=>{const c=new OfflineAudioContext(1,1,48000),a=await c.decodeAudioData(Uint8Array.from(atob('${bytes.toString('base64')}'),c=>c.charCodeAt(0)).buffer),d=new Uint8Array(a.getChannelData(0).buffer);let s='';for(let i=0;i<d.length;i+=32768)s+=String.fromCharCode(...d.subarray(i,i+32768));return JSON.stringify({rate:a.sampleRate,data:btoa(s)})})()`)); } catch (e) { rows.push({ file, error: '브라우저가 읽지 못합니다: ' + e.message.split('\n')[0] }); continue; }
      const raw = Buffer.from(q.data, 'base64'), d = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length)), m = measured(d, q.rate); rows.push({ file, ...m, hz: tone(d, q.rate), round: round.has(file) }); levels[file] = { ...m, of: mark(bytes) }; }
  } finally { await b.close(); }
  const was = fs.readFileSync(json, 'utf8'), text = JSON.stringify({ ...info, levels }, null, 1) + (was.endsWith('\n') ? '\n' : ''); if (text !== was) fs.writeFileSync(json, text); return rows;
}
if (process.argv[1] && import.meta.filename === fs.realpathSync(process.argv[1])) {
  const at = spot(process.argv[2]), dir = at && path.join(root, at.path); if (at?.kind !== 'car' || !fs.existsSync(dir)) { console.log('npm run sounds -- cars/<제조사>/<차>'); process.exit(2); } const { name } = at;
  try { const rows = await sounds(dir); if (!rows.length) console.log('sounds도 engine도 적혀 있지 않습니다. 우리 소리가 납니다.');
    for (const r of rows) console.log(r.error ? `${r.file}: ${r.error}` : `${r.file}: ${r.seconds}초, 크기 ${r.loud}, 가장 센 높이 ${r.hz} Hz${r.round ? r.jump > SEAM.jump || r.gap >= SEAM.gap ? `, 이음매가 들립니다 (뛰는 폭 ${r.jump}배, 빈 곳 ${r.gap} ms)` : ', 이음매 좋음' : ''}`); if (rows.some(r => r.error)) process.exitCode = 1; else if (rows.length) console.log(`levels를 ${name}.json에 적었습니다`);
  } catch (e) { console.log(e.message); process.exitCode = 1; } setTimeout(() => process.exit(), 1000).unref();
}
