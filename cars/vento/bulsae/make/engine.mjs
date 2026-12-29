// node cars/vento/bulsae/make/engine.mjs    (requires ffmpeg)
// Use the project's engine-sim and loop generator. Its 300 rpm starter
// stalls on this V6. Spin it up externally before sampling at 1500–12960 rpm.
import fs from 'node:fs'
import {execFileSync} from 'node:child_process'
import {engine} from '../../../../domains/vehicles/_module/pipeline/engine/sim.mjs'
import {loops} from '../../../../domains/vehicles/_module/pipeline/engine/loops.mjs'
import {encoded, engineOf, HOW} from '../../../../domains/vehicles/_module/pipeline/engine/index.mjs'
import {measured} from '../../../../domains/vehicles/_module/pipeline/takes.mjs'
import {mark, SEAM} from '../../../../domains/vehicles/_module/schema/sounds.mjs'

const at = name => new URL('../' + name, import.meta.url)
const read = name => JSON.parse(fs.readFileSync(at(name), 'utf8'))
const car = read('bulsae.json'), about = read('about.json')
const {motor, redline, idle} = car.driving
const source = {...HOW, how: HOW.how + '. 시동 모터만 4500 rpm으로 설정했다.'}
const sources = about.car.sounds ??= {}, levels = car.levels ??= {}
const make = text => {
  const spec = text.replace('starter_speed: 300 * units.rpm', 'starter_speed: 4500 * units.rpm')
  if (spec === text) throw Error('Check starter_speed in pipeline/engine/script.mjs')
  return engine(spec)
}
const clips = await loops({...motor, redline, idle}, {make})
const data = new Map()
for (const {file, samples} of clips) {
  if (fs.existsSync(at('sounds/' + file)) && sources[file]?.how !== source.how)
    throw Error('Unrecognised sound file: ' + file)
  if (!samples.every(Number.isFinite)) throw Error('Invalid samples: ' + file)
  const bytes = encoded(samples)
  const raw = execFileSync('ffmpeg', ['-v','error','-i','-','-ac','1','-ar','48000','-f','f32le','-'], {input:bytes})
  const m = measured(new Float32Array(raw.buffer, raw.byteOffset, raw.length/4), 48000)
  if (!(m.loud >= .003 && m.jump <= SEAM.jump && m.gap < SEAM.gap)) throw Error('Check loop: ' + file)
  levels[file] = {...m, of: mark(bytes)}
  sources[file] = source
  data.set(file, bytes)
}
fs.mkdirSync(at('sounds/'), {recursive:true})
for (const [file, bytes] of data) fs.writeFileSync(at('sounds/' + file), bytes)
car.engine = engineOf(clips)
fs.writeFileSync(at('bulsae.json'), JSON.stringify(car, null, 1))
fs.writeFileSync(at('about.json'), JSON.stringify(about, null, 1))
