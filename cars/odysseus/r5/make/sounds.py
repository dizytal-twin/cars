"""Makes the sound of the engine:   uv run --no-project --with scipy python cars/odysseus/r5/make/sounds.py <folder with the recordings>      (ffmpeg has to be there)
then   npm run sounds -- cars/odysseus/r5   (make.py keeps what that measured; it is needed again only when a file is changed)
The recordings, all CC0 and all by Robo9418, are fetched by hand from freesound.org, the number first in the name of the file: 840317 (it idles), 840305 and 840333 (slowly revved up), 840306 (revved up and let fall). They are of a Porsche Cayenne of 2019: a V6 with its turbochargers, of the same house and time as the 2.9 litres of this car; exhaust and engine mixed by who recorded them.
How a loop is made: the speed of the engine is read through the whole recording from its orders (a V6 fires three times in a turn: rpm = 20 x the firing); a stretch in which it passes a speed is drawn until it runs at exactly the wanted one; whole cycles (two turns) of it are cut and its end is blended into its beginning at the same place of the cycle.
The recordings end at 4,100 turns, the car at 6,700: above 3,300 a stretch of the highest that is there is drawn up. Then each third of an octave is brought to what a recording of a stock car of this engine has there at the same speed (WANTED, measured; nothing of that recording is in the files). So the beat of the six is recorded, and the colour is that of the car."""
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft, welch

THIRDS = 1000 * 2 ** (np.arange(-15, 12) / 3)  # Hz
WANTED = {  # dB of each third of an octave, against the whole
    'pull-1500': [-15, -14, -20, -9, -2, -23, -19, -12, -27, -30, -29, -23, -24, -30, -34, -43, -43, -42, -45, -47, -46, -53, -53, -56, -63, -65, -67],
    'pull-2000': [-30, -11, -8, -13, -17, -2, -16, -25, -20, -25, -23, -22, -26, -32, -30, -38, -39, -39, -45, -46, -44, -48, -46, -50, -53, -56, -60],
    'pull-2800': [-21, -17, -21, -11, -6, -22, -6, -6, -21, -16, -13, -16, -20, -24, -26, -26, -29, -30, -32, -35, -30, -33, -32, -36, -40, -46, -49],
    'pull-3600': [-20, -18, -21, -18, -9, -8, -20, -10, -4, -18, -14, -12, -16, -21, -22, -21, -27, -26, -28, -29, -25, -27, -26, -30, -36, -40, -42],
    'pull-4400': [-18, -16, -22, -18, -15, -16, -16, -23, -4, -6, -19, -11, -12, -19, -21, -19, -23, -23, -25, -27, -26, -27, -26, -30, -36, -39, -41],
    'pull-5300': [-17, -15, -19, -17, -16, -19, -17, -21, -20, -2, -13, -17, -11, -17, -14, -16, -18, -20, -25, -27, -28, -29, -28, -31, -37, -40, -42],
    'pull-6300': [-17, -13, -17, -15, -16, -14, -19, -16, -17, -17, -3, -14, -16, -12, -15, -14, -16, -18, -23, -23, -23, -24, -24, -27, -34, -36, -38],
    'trail-2700': [-16, -14, -22, -11, -6, -21, -6, -9, -18, -18, -14, -10, -19, -19, -19, -22, -22, -26, -26, -29, -29, -30, -28, -31, -33, -38, -42],
    'trail-3400': [-20, -20, -25, -23, -2, -6, -20, -15, -17, -16, -20, -18, -19, -20, -22, -23, -20, -26, -25, -29, -32, -31, -30, -33, -37, -42, -47],
    'trail-4000': [-23, -22, -24, -20, -16, -4, -16, -21, -11, -15, -12, -8, -15, -13, -16, -18, -14, -19, -18, -21, -24, -25, -24, -25, -29, -34, -40],
    'trail-4600': [-22, -22, -31, -25, -16, -10, -8, -17, -17, -8, -12, -12, -10, -10, -12, -17, -13, -17, -19, -20, -24, -25, -25, -25, -27, -32, -40]}
WANTED['trail-2000'] = np.interp(np.log2(THIRDS), np.log2(THIRDS * 2000 / 2700), WANTED['trail-2700']).round().tolist()  # not to be had by itself: that of 2700, lower by as much as it turns slower
LOOPS = [  # file, 1/min, 1: pulling, 0: trailing, recording, 1/min there, from and to (s) in it, longest loop (s)
    ('pull-1500', 1500, 1, '840333', 1500, .3, 2.05, 2.), ('pull-2000', 2000, 1, '840333', 2000, .3, 2.05, 2.), ('pull-2800', 2800, 1, '840305', 2800, .6, 2.15, 2.), ('pull-3600', 3600, 1, '840305', 3250, .9, 2.2, 2.), ('pull-4400', 4400, 1, '840305', 3250, .9, 2.2, 2.), ('pull-5300', 5300, 1, '840305', 3250, .9, 2.2, 2.), ('pull-6300', 6300, 1, '840305', 3250, .9, 2.2, 2.),
    ('idle', 650, 0, '840317', 650, 3, 23, 4.), ('trail-2000', 2000, 0, '840306', 2000, 1., 3.2, 2.), ('trail-2700', 2700, 0, '840306', 2700, .9, 2.6, 2.), ('trail-3400', 3400, 0, '840306', 3250, .8, 2.2, 2.), ('trail-4000', 4000, 0, '840306', 3500, .75, 2.0, 2.), ('trail-4600', 4600, 0, '840306', 3500, .75, 2.0, 2.)]


def thirds(x, sr):
    """dB of each third of an octave against the whole"""
    f, p = welch(x, sr, nperseg=min(8192, len(x))); own = np.array([p[k].sum() if (k := (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))).any() else np.interp(c, f, p) * c * .23 / f[1] for c in THIRDS]); return 10 * np.log10(own / own.sum() + 1e-9)


def coloured(x, sr, wanted, rpm, most=18):
    """a loop (it goes round: the whole of it is one period) with the thirds of `wanted`"""
    f = np.fft.rfftfreq(len(x), 1 / sr); long = np.tile(x, 3)
    for _ in range(4):  # the bands lie in each other's edges: it closes in on them
        d = np.clip(np.array(wanted) - thirds(long, sr), -most, most); d[THIRDS < rpm / 45] = np.minimum(d[THIRDS < rpm / 45], 0); most = max(4, most / 2); long = np.tile(np.fft.irfft(np.fft.rfft(long[:len(x)]) * 10 ** (np.interp(np.log(np.maximum(f, 1)), np.log(THIRDS), d) / 20) * np.clip((f - 14) / 10, 0, 1) * np.clip((17500 - f) / 3000, 0, 1), len(x)), 3)
    return long[:len(x)]


def speed(x, sr, lo=550, hi=4400, win=6720, hop=576):
    """1/min through a recording: at each moment the speed whose orders stand out most, on the path that jumps least"""
    F, T, Z = stft(x, sr, nperseg=win, noverlap=win - hop, nfft=4 * win); A = np.log(np.abs(Z) + 1e-6)[:int(1600 * 4 * win / sr)]; A = A - uniform_filter1d(A, int(60 / F[1]), axis=0); f = np.exp(np.linspace(np.log(lo / 20), np.log(hi / 20), 420)); S = np.zeros((len(f), A.shape[1]))
    for order, w in ((1, 1.6), (2, 1.1), (3, .8), (.5, .8), (1.5, .5), (4, .5), (1 / 3, .3), (2 / 3, .3)): S += w * np.array([np.interp(f * order, F[:len(A)], a) for a in A.T]).T
    d = np.arange(-6, 7); C = S[:, 0].copy(); back = np.zeros(S.shape, int); a = np.arange(len(f))
    for j in range(1, S.shape[1]): M = np.stack([np.where((a + q >= 0) & (a + q < len(f)), C[np.clip(a + q, 0, len(f) - 1)] - .10 * q * q, -np.inf) for q in d]); b = M.argmax(0); back[:, j] = a + d[b]; C = M.max(0) + S[:, j]
    p = [int(C.argmax())]; [p.append(back[p[-1], j]) for j in range(S.shape[1] - 1, 0, -1)]; r = 20 * f[p[::-1]]
    return T, np.exp(uniform_filter1d(np.log(r), 9))


def loop(x, sr, T, r, rpm, there, t0, t1, most):
    """-> one loop at the steady speed `rpm`, out of a stretch about the speed `there`"""
    spread = .11 if there > 2600 else .22  # share of the speed by which the stretch may start below and end above: slowly turning, it is passed in no time
    t = np.arange(int(t0 * sr), int(t1 * sr)) / sr; v = np.interp(t, T, r); near = np.abs(v / there - 1) < spread; k = np.flatnonzero(near); a = b = k[np.abs(v[k] / there - 1).argmin()]
    while a > 0 and near[a - 1]: a -= 1
    while b < len(t) - 1 and near[b + 1]: b += 1
    turned = np.cumsum(v[a:b] / 120 / sr); turned -= turned[0]; own = x[a + int(t0 * sr):b + int(t0 * sr)]; per = 120 / rpm * sr  # samples of a cycle
    for wide in (.9, .5, .35):  # the speed as read is off by a little, and over a hundred turns that adds up: the firing itself (six in a cycle) says how far
        c = own * np.exp(-2j * np.pi * 6 * turned); w = int(wide * per * 2); c = uniform_filter1d(uniform_filter1d(c.real, w, mode='nearest'), w, mode='nearest') + 1j * uniform_filter1d(uniform_filter1d(c.imag, w, mode='nearest'), w, mode='nearest'); q = np.unwrap(np.angle(c)); turned = turned + (q - q[0]) / (2 * np.pi * 6); turned = np.maximum.accumulate(turned) + np.arange(len(turned)) * 1e-12
    env = np.sqrt(uniform_filter1d(own ** 2, int(.20 * sr), mode='nearest')); own = own / env; n = lambda cycles: round(cycles * per); whole = int(turned[-1]); y = np.interp(np.interp(np.arange(n(whole)) / per, turned, np.arange(len(own))), np.arange(len(own)), own)
    # several pieces of it, in another order than they were played: a second that comes again and again would be heard as a beat
    blend = max(1, round(rpm / 1500)); long = min(max(3, round(.26 * rpm / 120)), whole - blend - 1); many = max(3, round(most * rpm / 120 / long)) if whole < 1.5 * most * rpm / 120 else 1; long = long if many > 1 else min(whole - blend, round(most * rpm / 120)); starts = np.round(np.linspace(0, whole - long - blend, many)).astype(int) if many > 1 else [0]; order = np.argsort((np.arange(many) * .618034) % 1); m, L = n(blend), n(long); at = [min(n(starts[j]), len(y) - L - m) for j in order]; out = np.zeros(L * many + m); s = (np.arange(m) + .5) / m * np.pi / 2; like = []
    for i, p in enumerate(at):
        into, last = y[p:p + m], y[at[i - 1] + L:at[i - 1] + L + m]; rho = np.clip((into * last).sum() / np.sqrt((into ** 2).sum() * (last ** 2).sum() + 1e-12), 0, 1); like.append(rho); even = np.sqrt(1 + 2 * rho * np.sin(s) * np.cos(s)); out[L * i + m:L * (i + 1)] = y[p + m:p + L]; out[L * i:L * i + m] = (into * np.sin(s) + last * np.cos(s)) / even
    out = out[:L * many]
    return out * .5 / np.abs(out).max(), dict(cycles=long * many, pieces=many, of=whole, seconds=round(len(out) / sr, 2), speed=[round(float(v[a])), round(float(v[b]))], alike=round(float(np.mean(like)), 2))


def main(folder):
    out = Path(__file__).resolve().parents[1] / 'sounds'; out.mkdir(exist_ok=True); own = {}; sr = 48000
    for k in dict.fromkeys(q[3] for q in LOOPS):
        f = next(p for p in Path(folder).iterdir() if re.match(k, p.name)); raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(f), '-f', 'f32le', '-ar', str(sr), '-ac', '1', '-'], capture_output=True, check=True).stdout; x = np.frombuffer(raw, '<f4').astype(float); own[k] = x, *speed(x, sr, **(dict(hi=800) if k == '840317' else {}))
    for name, rpm, load, k, there, t0, t1, most in LOOPS:
        y, said = loop(own[k][0], sr, *own[k][1:], rpm, there, t0, t1, most)
        if name in WANTED: y = coloured(y, sr, WANTED[name], rpm); y *= .5 / np.abs(y).max(); d = thirds(np.tile(y, 3), sr) - WANTED[name]; d = d[THIRDS >= rpm / 45]; said['off'] = f'{np.abs(d).mean():.1f} dB, at most {np.abs(d).max():.1f}'
        print(name, said); subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(sr), '-ac', '1', '-i', '-', '-c:a', 'libopus', '-b:a', '96k', '-application', 'audio', '-map_metadata', '-1', str(out / (name + '.ogg'))], input=y.astype('<f4').tobytes(), check=True)


ENGINE = [dict(file=n + '.ogg', rpm=rpm, load=load, **{'from': 'exhaust'}) for n, rpm, load, *_ in LOOPS]  # what the car says of them in its json (make.py)
if __name__ == '__main__': main(sys.argv[1])
