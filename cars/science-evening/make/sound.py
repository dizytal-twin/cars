"""Makes the engine's sound:   uv run --no-project --python 3.13 --with numpy python cars/science-evening/make/sound.py [folder]     (needs ffmpeg; then npm run sounds -- cars/science-evening measures it)
A straight three of one litre that breathes by itself, worked out from what happens in it: nothing here is a recording. Everything is laid out over the angle of the crank and goes round with it, so that a loop holds a whole number of cycles and has no seam. The way of doing it is that of cars/daon/make/sound.py; the engine is another one.
Three cylinders fire 240 degrees apart, one and a half times in a turn: that is the warble of the car. Each turn also rocks the block once (it has no balancer), which is felt in the idle.
engine: what the intake, the block and the injectors give off. exhaust: the three puffs of a cycle, smoothed by one long pipe and its silencer."""
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
import numpy as np

RATE = 48000
FIRE = [1.00, .93, 1.05]  # no two cylinders are quite alike: this gives the half orders a real engine has beside its firing
N, APART = 3, 240.
LOOPS = dict(engine=[(700, 0), (700, 1), (1500, 0), (1500, 1), (2500, 0), (2500, 1), (3700, 0), (3700, 1), (5000, 0), (5000, 1), (6300, 0), (6300, 1)], exhaust=[(700, 1), (1800, 1), (3500, 1), (5800, 1)])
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
    calm = np.clip((rpm - 650) / 1500, 0, 1); shake = .10 - .07 * calm; at = np.arange(N * cycles) * APART + rng.normal(0, 1.8 - 1.2 * calm, N * cycles); much = np.tile(FIRE, cycles) * (1 + rng.normal(0, shake, N * cycles)); high_ = rpm / 6500

    def pulses(shape, shift, width):
        """the same event for every cylinder in turn, laid on the circle of the loop"""
        out = np.zeros(n); m = int(np.ceil(width / per)); x = np.arange(m)
        for a, k in zip(at, much): s = (a + shift) / per; i = int(np.floor(s)); np.add.at(out, (i + x) % n, k * shape((x - (s - i)) * per))
        return out

    noise = lambda: rng.normal(0, 1, n)
    if kind == 'exhaust':
        blow = lambda w: (lambda d: np.where(d > 0, d / w * np.exp(1 - d / w), 0)); push = lambda d: np.where((d > 0) & (d < 190), np.sin(np.pi * np.clip(d, 0, 190) / 190) ** 2, 0)
        p = pulses(blow(16 + 14 * high_), 140, 260) * (.55 + .75 * load) + pulses(push, 175, 200) * (.40 + .15 * load); p -= p.mean(); gate = np.maximum(p - p.min(), 0) / np.ptp(p)
        pipe = 1 / (1 - .34 * np.exp(-2j * np.pi * np.fft.rfftfreq(n, 1 / RATE) * .0152) * low(n, 800, 1))     # what comes back from the end of the pipe
        tone = through(p, high(n, 14) * low(n, 520, 1) * low(n, 760, 2) * pipe * modes(n, [(66, 1.3, .8 * calm), (148, 2.4, .9), (290, 3.0, .60), (540, 4.0, .34)], .85 - .50 * calm))
        hiss = through(noise() * gate ** .8, high(n, 350) * low(n, 2100, 2) * modes(n, [(520, 2., .8), (1250, 2.5, .5)], .4)); hiss *= tone.std() / hiss.std() * (.10 + .20 * high_ * (.4 + .6 * load)); return tone + hiss
    # ---- under the bonnet
    suck = pulses(lambda d: np.where((d > 0) & (d < 230), -np.sin(np.pi * np.clip(d, 0, 230) / 230) ** 1.6, 0), 380, 240); suck -= suck.mean()
    intake = through(suck, high(n, 45) * low(n, 900, 1) * modes(n, [(98, 2.0, .7), (215, 3.0, 1.), (370, 4.0, .85), (620, 5., .55), (980, 6., .28)], .18)); intake /= intake.std()
    knock = pulses(lambda d: np.where(d > 0, d / 3 * np.exp(1 - d / 3), 0) + .28 * np.where(d > 5, (d - 5) / 9 * np.exp(1 - (d - 5) / 9), 0), 8, 90); block = through(knock - knock.mean(), high(n, 220, 1) * low(n, 5200, 2) * modes(n, [(620, 6., .8), (940, 8., 1.), (1380, 9., .85), (1960, 11., .6), (2750, 12., .42), (3900, 12., .24)], .03)); block /= block.std()
    ticks = np.zeros(n); where = np.concatenate([at + k for k in (-62, -34, 95, 212, 331)]) % full; np.add.at(ticks, (where / per).astype(int) % n, rng.uniform(.45, 1., len(where)) * np.tile(FIRE, 5 * cycles)); ticks = through(ticks, high(n, 1500) * low(n, 9500, 2) * modes(n, [(2300, 9., .7), (3900, 9., 1.), (6100, 8., .7)], .05)); ticks /= ticks.std()
    rush = through(noise() * (1 + .6 * intake / 3), high(n, 260, 1) * low(n, 2400, 1) * modes(n, [(700, 1.5, .7), (1500, 1.8, .6)], .4)); rush /= rush.std()
    rock = np.sin(2 * np.pi * cycles * 2 * np.arange(n) / n + .6)  # once a turn
    chain = np.sin(2 * np.pi * round(cycles * 2 * 19) * np.arange(n) / n) + .4 * np.sin(2 * np.pi * round(cycles * 2 * 38) * np.arange(n) / n + 1)
    return intake * (.55 + .75 * load) * (.55 + .75 * high_) + block * (.30 + .42 * load) * (.45 + .75 * high_) + ticks * (.075 + .035 * high_) + rush * (.05 + .30 * high_ * (.35 + .65 * load)) + rock * .10 * (1 - .8 * calm) + chain * .018 * (1 + high_)


def loud(kind, rpm, load): return (.16 if kind == 'exhaust' else .13) * (rpm / 2000) ** .55 * (1 if load else .60)  # what each loop is worth beside the others: louder with the revolutions and under load


def orders(x, rpm, top=12):
    """how strong each half order of the crank is, in dB beside one and a half (the firing of a three)"""
    X = np.abs(np.fft.rfft(x)); cycles = round(len(x) / RATE * rpm / 120); a = np.array([np.sqrt((X[max(1, k * cycles - 1):k * cycles + 2] ** 2).sum()) for k in range(1, 2 * top + 1)]); return 20 * np.log10(a / a[2])


def main(folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); told = []
    for kind, L in LOOPS.items():
        for rpm, load in L:
            x = loop(kind, rpm, load); x *= loud(kind, rpm, load) / x.std(); x = .92 * np.tanh(x / .92); name = f"{kind}-{rpm}{'' if kind == 'exhaust' else '-on' if load else '-off'}.ogg"; samples = (np.clip(x, -1, 1) * 32767).astype('<i2').tobytes()
            with tempfile.TemporaryDirectory() as d:
                with wave.open(str(Path(d) / 'x.wav'), 'wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(samples)
                subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(Path(d) / 'x.wav'), '-c:a', 'libopus', '-b:a', '80k', '-map_metadata', '-1', '-fflags', '+bitexact', '-flags:a', '+bitexact', str(folder / name)], check=True)
            o = orders(x, rpm); told.append((name, round(len(x) / RATE, 2), round(float(np.abs(x).max()), 2), dict(zip((1, 1.5, 3, 4.5, 6), o[[1, 2, 5, 8, 11]].round(1).tolist())))); print(*told[-1])
    print(round(sum(t[1] for t in told), 1), 's in all')


ENGINE = [dict(file=f"{kind}-{rpm}{'' if kind == 'exhaust' else '-on' if load else '-off'}.ogg", rpm=rpm, load=load, **{'from': kind}) for kind, L in LOOPS.items() for rpm, load in L]
if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'sounds')
