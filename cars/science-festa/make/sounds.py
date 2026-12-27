"""Makes the engine's sound:   uv run --no-project --python 3.13 --with numpy python cars/science-festa/make/sounds.py [folder]     (needs ffmpeg; then npm run sounds -- cars/science-festa measures it)
A straight four diesel of 2.2 litres with a turbocharger, worked out from what happens in it: nothing here is a recording. Everything is laid out over the angle of the crank and goes round with it, so that a loop holds a whole number of cycles and has no seam.
engine: what the intake, the block, the injectors and the charger give off. exhaust: the four puffs of a cycle, smoothed by the turbine, the particle filter and the silencers.
The scheme is that of cars/daon (same author); what makes a diesel is new: the hard knock of the burning, loudest while it idles and under load, with a pilot shot before it, little breathing noise (no throttle), slow revolutions, a duller exhaust."""
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
import numpy as np

RATE = 48000
FIRE = [1.00, .94, .98, 1.05]                            # no two cylinders are quite alike: this gives the half orders a real engine has beside its even ones
LOOPS = dict(engine=[(750, 0), (750, 1), (1300, 0), (1300, 1), (1950, 0), (1950, 1), (2750, 0), (2750, 1), (3600, 0), (3600, 1), (4400, 0), (4400, 1)], exhaust=[(750, 1), (1500, 1), (2600, 1), (4100, 1)])
SECONDS = 2.6


def modes(n, peaks, floor=0.):
    """how much of each frequency gets through: [(Hz, Q, how strong)]"""
    f = np.fft.rfftfreq(n, 1 / RATE); H = np.full(len(f), complex(floor))
    for f0, q, a in peaks: x = f / f0; H += a * 1j * x / q / (1 - x ** 2 + 1j * x / q)
    return H


def low(n, f0, order=2): f = np.fft.rfftfreq(n, 1 / RATE); return 1 / (1 + 1j * f / f0) ** order
def high(n, f0, order=2): f = np.fft.rfftfreq(n, 1 / RATE); x = 1j * f / f0; return (x / (1 + x)) ** order
def through(x, H): return np.fft.irfft(np.fft.rfft(x) * H, len(x))


def loop(kind, rpm, load, seed=0):
    rng = np.random.default_rng(int(rpm * 10 + load + 1000 * (kind == 'exhaust')) + seed); cycles = max(4, round(SECONDS * rpm / 120)); n = round(cycles * 120 / rpm * RATE); deg = np.arange(n) * 720 * cycles / n; full = 720 * cycles; per = 6 * rpm / RATE  # degrees in a sample
    calm = np.clip((rpm - 700) / 1100, 0, 1); shake = .10 - .07 * calm; at = np.arange(4 * cycles) * 180. + rng.normal(0, 1.6 - 1.1 * calm, 4 * cycles); much = np.tile(FIRE, cycles) * (1 + rng.normal(0, shake, 4 * cycles)); high_ = rpm / 4600

    def pulses(shape, shift, width):
        """the same event for every cylinder in turn, laid on the circle of the loop"""
        out = np.zeros(n); m = int(np.ceil(width / per)); x = np.arange(m)
        for a, k in zip(at, much): s = (a + shift) / per; i = int(np.floor(s)); np.add.at(out, (i + x) % n, k * shape((x - (s - i)) * per))
        return out

    noise = lambda: rng.normal(0, 1, n)
    if kind == 'exhaust':
        blow = lambda w: (lambda d: np.where(d > 0, d / w * np.exp(1 - d / w), 0)); push = lambda d: np.where((d > 0) & (d < 190), np.sin(np.pi * np.clip(d, 0, 190) / 190) ** 2, 0)
        p = pulses(blow(16 + 14 * high_), 140, 260) * (.55 + .75 * load) + pulses(push, 175, 200) * (.40 + .15 * load); p -= p.mean(); gate = np.maximum(p - p.min(), 0) / np.ptp(p)
        pipe = 1 / (1 - .34 * np.exp(-2j * np.pi * np.fft.rfftfreq(n, 1 / RATE) * .0118) * low(n, 900, 1))     # what comes back from the end of three metres of pipe
        tone = through(p, high(n, 14) * low(n, 400, 1) * low(n, 620, 2) * pipe * modes(n, [(78, 1.3, .8 * calm), (165, 2.2, .9), (330, 3.0, .55), (610, 4.0, .30)], .85 - .50 * calm))
        hiss = through(noise() * gate ** .8, high(n, 350) * low(n, 2100, 2) * modes(n, [(520, 2., .8), (1250, 2.5, .5)], .4)); hiss *= tone.std() / hiss.std() * (.10 + .20 * high_ * (.4 + .6 * load)); return tone + hiss
    # ---- under the bonnet
    suck = pulses(lambda d: np.where((d > 0) & (d < 230), -np.sin(np.pi * np.clip(d, 0, 230) / 230) ** 1.6, 0), 380, 240); suck -= suck.mean()
    intake = through(suck, high(n, 45) * low(n, 900, 1) * modes(n, [(112, 2.0, .7), (238, 3.0, 1.), (415, 4.0, .75), (690, 5., .45), (1080, 6., .22)], .18)); intake /= intake.std()
    knock = pulses(lambda d: .45 * np.where(d > 0, d / 1.6 * np.exp(1 - d / 1.6), 0) + np.where(d > 9, (d - 9) / 1.8 * np.exp(1 - (d - 9) / 1.8), 0) + .35 * np.where(d > 11, (d - 11) / 10 * np.exp(1 - (d - 11) / 10), 0), 2, 100); block = through(knock - knock.mean(), high(n, 220, 1) * low(n, 5200, 2) * modes(n, [(430, 5., .7), (760, 7., .9), (1150, 8., 1.), (1680, 9., .95), (2350, 10., .75), (3300, 11., .45)], .05)); block /= block.std()
    ticks = np.zeros(n); where = np.concatenate([at + k for k in (-62, -34, 95, 212, 331)]) % full; np.add.at(ticks, (where / per).astype(int) % n, rng.uniform(.45, 1., len(where)) * np.tile(FIRE, 5 * cycles)); ticks = through(ticks, high(n, 1500) * low(n, 9500, 2) * modes(n, [(2300, 9., .7), (3900, 9., 1.), (6100, 8., .7)], .05)); ticks /= ticks.std()
    rush = through(noise() * (1 + .6 * intake / 3), high(n, 260, 1) * low(n, 2400, 1) * modes(n, [(700, 1.5, .7), (1500, 1.8, .6)], .4)); rush /= rush.std()
    spin = np.interp(rpm, [750, 1300, 1950, 2750, 3600, 4400], [380, 980, 1650, 2050, 2250, 2350]) * (1 if load else .72); turns = round(spin * n / RATE); wander = np.cumsum(through(noise(), low(n, 3, 2))); wander -= np.linspace(0, wander[-1], n); wander *= .9 / max(np.abs(wander).max(), 1e-9); whine = np.sin(2 * np.pi * turns * np.arange(n) / n + wander) + .30 * np.sin(4 * np.pi * turns * np.arange(n) / n + 2 * wander)
    chain = np.sin(2 * np.pi * round(cycles * 2 * 21) * np.arange(n) / n) + .4 * np.sin(2 * np.pi * round(cycles * 2 * 42) * np.arange(n) / n + 1)
    return intake * (.42 + .45 * load) * (.50 + .60 * high_) + block * (.62 + .50 * load) * (.80 + .30 * high_) + ticks * (.13 + .03 * high_) + rush * (.05 + .30 * high_ * (.35 + .65 * load)) + whine * (.012 + .050 * load * min(1, rpm / 2400)) + chain * .018 * (1 + high_)


def loud(kind, rpm, load): return (.16 if kind == 'exhaust' else .13) * (rpm / 1700) ** .50 * (1 if load else .60)  # what each loop is worth beside the others: louder with the revolutions and under load


def orders(x, rpm, top=12):
    """how strong each half order of the crank is, in dB beside the second (the firing of a four)"""
    X = np.abs(np.fft.rfft(x)); cycles = round(len(x) / RATE * rpm / 120); a = np.array([np.sqrt((X[max(1, k * cycles - 1):k * cycles + 2] ** 2).sum()) for k in range(1, 2 * top + 1)]); return 20 * np.log10(a / a[3])


def main(folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); told = []
    for kind, L in LOOPS.items():
        for rpm, load in L:
            x = loop(kind, rpm, load); x *= loud(kind, rpm, load) / x.std(); x = .92 * np.tanh(x / .92); name = f"{kind}-{rpm}{'' if kind == 'exhaust' else '-on' if load else '-off'}.ogg"; samples = (np.clip(x, -1, 1) * 32767).astype('<i2').tobytes()
            with tempfile.TemporaryDirectory() as d:
                with wave.open(str(Path(d) / 'x.wav'), 'wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(samples)
                subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(Path(d) / 'x.wav'), '-c:a', 'libopus', '-b:a', '80k', '-map_metadata', '-1', '-fflags', '+bitexact', '-flags:a', '+bitexact', str(folder / name)], check=True)
            o = orders(x, rpm); told.append((name, round(len(x) / RATE, 2), round(float(np.abs(x).max()), 2), dict(zip((1, 1.5, 4, 6, 8), o[[1, 2, 7, 11, 15]].round(1).tolist())))); print(*told[-1])
    print(round(sum(t[1] for t in told), 1), 's in all')


ENGINE = [dict(file=f"{kind}-{rpm}{'' if kind == 'exhaust' else '-on' if load else '-off'}.ogg", rpm=rpm, load=load, **{'from': kind}) for kind, L in LOOPS.items() for rpm, load in L]
if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'sounds')
