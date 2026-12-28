"""Makes the sound of the engine:   uv run --no-project --with scipy python cars/bjorn/320/make/sounds.py <folder with the two recordings>      (ffmpeg has to be there)
then   npm run sounds -- cars/bjorn/320   (make.py keeps what that measured; it is needed again only when a file is changed)
The recordings, all CC0, are fetched by hand from freesound.org, the number first in the name of the file: 669623 (TheLittleCrow: contact microphones on the engine of a Mini Cooper S of 2019, the same family of engine, an inline four of two litres with a turbocharger), 874840 (loganzsound: the exhaust of a Hyundai Elantra Sport while it idles, an inline four with a turbocharger).
How a loop is made: the speed of the engine is read through the whole recording from its orders (rpm = 30 x the firing); a stretch in which it passes the wanted speed is drawn out until it runs at exactly that speed; whole cycles (two turns) of it are cut and its end is blended into its beginning at the same place of the cycle.
A contact microphone hears the block and not the car from outside, so each third of an octave is brought to what recordings of a stock car of this engine have there at the same speeds (COLOUR, measured; nothing of those recordings is in the files)."""
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt, stft

THIRDS = 1000 * 2 ** (np.arange(-15, 12) / 3)  # Hz
COLOUR = [1.0, 2.6, 5.1, 6.7, 6.3, 3.9, 2.5, 2.5, 3.8, 3.7, 2.6, 0, -3.2, -7.1, -11.1, -14.1, -14.5, -11.8, -8.5, -6.5, -5.8, -3.8, .2, 5.1, 9.9, 12, 12]  # dB for the contact recordings
RESTS = [7, 12, 15, 14, 12, 5, -1, -6, -9, -6, -1, 1, 1, 3, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # dB for the idling one
LOOPS = [  # file, 1/min, 1: pulling, 0: trailing, recording, from and to (s) in it, longest loop (s)
    ('pull-1500', 1500, 1, '669623', 1.35, 3.9, 2.), ('pull-2000', 2000, 1, '669623', 1.35, 3.9, 2.), ('pull-2800', 2800, 1, '669623', 4.25, 9.0, 2.), ('pull-3600', 3600, 1, '669623', 4.25, 9.0, 2.), ('pull-4400', 4400, 1, '669623', 4.25, 9.0, 2.), ('pull-5300', 5300, 1, '669623', 4.25, 9.0, 2.), ('pull-6100', 6100, 1, '669623', 4.25, 9.15, 2.),
    ('idle', 886, 0, '874840', 4, 12, 4.), ('trail-2000', 2000, 0, '669623', 52.2, 53.95, 2.), ('trail-2700', 2700, 0, '669623', 52.2, 53.95, 2.), ('trail-3400', 3400, 0, '669623', 45, 50.6, 2.), ('trail-4000', 4000, 0, '669623', 45, 50.6, 2.), ('trail-4600', 4600, 0, '669623', 45, 50.6, 2.)]


def coloured(x, sr, dB): n = len(x); f = np.fft.rfftfreq(n, 1 / sr); return np.fft.irfft(np.fft.rfft(x) * 10 ** (np.interp(np.log(np.maximum(f, 1)), np.log(THIRDS), dB) / 20) * np.clip((f - 14) / 10, 0, 1), n)


def speed(x, sr, lo=600, hi=6900, win=6144, hop=512):
    """1/min through a recording: at each moment the speed whose orders stand out most, on the path that jumps least"""
    F, T, Z = stft(x, sr, nperseg=win, noverlap=win - hop, nfft=4 * win); A = np.log(np.abs(Z) + 1e-6)[:int(1500 * 4 * win / sr)]; A = A - uniform_filter1d(A, int(60 / F[1]), axis=0); f = np.exp(np.linspace(np.log(lo / 30), np.log(hi / 30), 420)); S = np.zeros((len(f), A.shape[1]))
    for order, w in ((1, 1.6), (2, 1.2), (3, .9), (4, .8), (.5, .5), (.75, .3), (1.5, .6), (2.5, .5), (.25, .2), (1.25, .3)): S += w * np.array([np.interp(f * order, F[:len(A)], a) for a in A.T]).T
    d = np.arange(-6, 7); C = S[:, 0].copy(); back = np.zeros(S.shape, int); a = np.arange(len(f))
    for j in range(1, S.shape[1]): M = np.stack([np.where((a + q >= 0) & (a + q < len(f)), C[np.clip(a + q, 0, len(f) - 1)] - .10 * q * q, -np.inf) for q in d]); b = M.argmax(0); back[:, j] = a + d[b]; C = M.max(0) + S[:, j]
    p = [int(C.argmax())]; [p.append(back[p[-1], j]) for j in range(S.shape[1] - 1, 0, -1)]; r = 30 * f[p[::-1]]
    return T, np.exp(uniform_filter1d(np.log(r), 9))


def loop(x, sr, T, r, rpm, t0, t1, most):
    """-> one loop at a steady speed"""
    spread = .11 if rpm > 2800 else .22  # share of the speed by which the stretch may start below and end above: slowly turning, it is passed in no time
    t = np.arange(int(t0 * sr), int(t1 * sr)) / sr; v = np.interp(t, T, r); near = np.abs(v / rpm - 1) < spread; k = np.flatnonzero(near); a = b = k[np.abs(v[k] / rpm - 1).argmin()]
    while a > 0 and near[a - 1]: a -= 1
    while b < len(t) - 1 and near[b + 1]: b += 1
    turned = np.cumsum(v[a:b] / 120 / sr); turned -= turned[0]; own = x[a + int(t0 * sr):b + int(t0 * sr)]; per = 120 / rpm * sr  # samples of a cycle
    for wide in (.9, .5, .35):  # the speed as read is off by a little, and over a hundred turns that adds up: the firing itself (four in a cycle) says how far
        c = own * np.exp(-2j * np.pi * 4 * turned); w = int(wide * per * 2); c = uniform_filter1d(uniform_filter1d(c.real, w, mode='nearest'), w, mode='nearest') + 1j * uniform_filter1d(uniform_filter1d(c.imag, w, mode='nearest'), w, mode='nearest'); q = np.unwrap(np.angle(c)); turned = turned + (q - q[0]) / (2 * np.pi * 4); turned = np.maximum.accumulate(turned) + np.arange(len(turned)) * 1e-12
    env = np.sqrt(uniform_filter1d(own ** 2, int(.20 * sr), mode='nearest')); own = own / env; n = lambda cycles: round(cycles * per); whole = int(turned[-1]); y = np.interp(np.interp(np.arange(n(whole)) / per, turned, np.arange(len(own))), np.arange(len(own)), own)
    # several pieces of it, in another order than they were played: a second that comes again and again would be heard as a beat
    blend = max(1, round(rpm / 1500)); long = min(max(3, round(.26 * rpm / 120)), whole - blend - 1); many = max(3, round(most * rpm / 120 / long)) if whole < 1.5 * most * rpm / 120 else 1; long = long if many > 1 else min(whole - blend, round(most * rpm / 120)); starts = np.round(np.linspace(0, whole - long - blend, many)).astype(int) if many > 1 else [0]; order = np.argsort((np.arange(many) * .618034) % 1); m, L = n(blend), n(long); at = [min(n(starts[j]), len(y) - L - m) for j in order]; out = np.zeros(L * many + m); s = (np.arange(m) + .5) / m * np.pi / 2; like = []
    for i, p in enumerate(at):
        into, last = y[p:p + m], y[at[i - 1] + L:at[i - 1] + L + m]; rho = np.clip((into * last).sum() / np.sqrt((into ** 2).sum() * (last ** 2).sum() + 1e-12), 0, 1); like.append(rho); even = np.sqrt(1 + 2 * rho * np.sin(s) * np.cos(s)); out[L * i + m:L * (i + 1)] = y[p + m:p + L]; out[L * i:L * i + m] = (into * np.sin(s) + last * np.cos(s)) / even
    out = out[:L * many]
    return out * .5 / np.abs(out).max(), dict(cycles=long * many, pieces=many, of=whole, seconds=round(len(out) / sr, 2), speed=[round(float(v[a])), round(float(v[b]))], alike=round(float(np.mean(like)), 2))


def main(folder):
    out = Path(__file__).resolve().parents[1] / 'sounds'; out.mkdir(exist_ok=True); own = {}
    for k in dict.fromkeys(q[3] for q in LOOPS):
        f = next(p for p in Path(folder).iterdir() if re.match(k, p.name) and p.suffix != '.npy'); raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(f), '-f', 'f32le', '-ar', '48000', '-ac', '2', '-'], capture_output=True, check=True).stdout; x = np.frombuffer(raw, '<f4').reshape(-1, 2).astype(float); sr = 48000
        if k == '874840': T = np.arange(0, len(x) / sr, .1); own[k] = coloured(x.mean(1), sr, RESTS), T, np.full(len(T), 885.6)
        else: high = sosfilt(butter(2, 1800, 'high', fs=sr, output='sos'), x[:, 0]); own[k] = coloured(x[:, 1] + .5 * high, sr, COLOUR), *speed(x[:, 1], sr)  # right: the engine block; left: the chassis, which has the highest of it
    for name, rpm, load, k, t0, t1, most in LOOPS:
        y, said = loop(own[k][0], 48000, *own[k][1:], rpm, t0, t1, most); print(name, said); subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', '48000', '-ac', '1', '-i', '-', '-c:a', 'libopus', '-b:a', '96k', '-application', 'audio', '-map_metadata', '-1', str(out / (name + '.ogg'))], input=y.astype('<f4').tobytes(), check=True)


ENGINE = [dict(file=n + '.ogg', rpm=rpm, load=load, **{'from': 'exhaust'}) for n, rpm, load, *_ in LOOPS]  # what the car says of them in its json (make.py)
if __name__ == '__main__': main(sys.argv[1])
