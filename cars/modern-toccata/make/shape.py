"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The numbers were read from nine photographs whose cameras were solved for together (addresses in about.json): notes.md says how well.
points() asks the surface, not the cage, to go through them: the cage is solved for (least squares) and drawn as straight as that allows.
The way it is laid out and solved comes from cars/science-evening/make/shape.py (about.json)."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 2.755
RADIUS, TYRE = .364, dict(F=.235, R=.235)  # 235/55 R19: .3706 free, a little less under load
HALF = dict(F=.8075, R=.811)  # half the tracks
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 21, 8, 8
LAST, LIP = STATIONS - 1, 16  # the last station; the one along the lip of the spoiler

# ---- top: one row of eight points for each station, from the middle of the car out to the shoulder
TOP = [
    [(-.845, .897, 0), (-.842, .897, .16), (-.832, .898, .30), (-.798, .900, .46), (-.716, .906, .595), (-.625, .913, .700), (-.537, .919, .768), (-.411, .921, .849)],  # the edge of the hood over the dark band, on to the tip of the band
    [(-.765, .948, 0), (-.762, .948, .16), (-.750, .948, .30), (-.716, .948, .46), (-.635, .949, .600), (-.548, .952, .700), (-.462, .956, .778), (-.340, .965, .843)],
    [(-.620, .998, 0), (-.617, .997, .17), (-.607, .995, .32), (-.578, .994, .47), (-.510, .993, .610), (-.435, .991, .710), (-.365, .990, .785), (-.255, 1.000, .838)],
    [(-.420, 1.044, 0), (-.417, 1.043, .17), (-.408, 1.040, .33), (-.382, 1.037, .48), (-.320, 1.034, .620), (-.260, 1.027, .720), (-.210, 1.021, .787), (-.120, 1.030, .843)],
    [(-.200, 1.083, 0), (-.197, 1.082, .17), (-.190, 1.079, .34), (-.170, 1.076, .495), (-.120, 1.069, .640), (-.070, 1.055, .735), (-.030, 1.043, .793), (.030, 1.053, .858)],
    [(.020, 1.118, 0), (.023, 1.117, .18), (.030, 1.114, .35), (.045, 1.111, .51), (.080, 1.102, .655), (.120, 1.084, .745), (.150, 1.066, .803), (.190, 1.066, .878)],
    [(.163, 1.156, 0), (.166, 1.155, .19), (.178, 1.153, .38), (.250, 1.149, .668), (.320, 1.142, .745), (.390, 1.126, .800), (.400, 1.100, .848), (.410, 1.070, .898)],  # the foot of the windscreen
    [(.500, 1.348, 0), (.506, 1.346, .22), (.540, 1.340, .43), (.625, 1.322, .643), (.720, 1.210, .752), (.750, 1.113, .812), (.750, 1.055, .862), (.750, 1.008, .901)],
    [(.790, 1.488, 0), (.796, 1.486, .21), (.822, 1.479, .41), (.880, 1.458, .615), (.960, 1.280, .738), (.980, 1.123, .809), (.980, 1.040, .862), (.980, .974, .893)],
    [(1.020, 1.580, 0), (1.024, 1.578, .20), (1.040, 1.571, .40), (1.110, 1.545, .592), (1.170, 1.340, .728), (1.180, 1.134, .807), (1.180, 1.043, .860), (1.180, .974, .890)],
    [(1.300, 1.614, 0), (1.300, 1.612, .20), (1.305, 1.605, .40), (1.320, 1.584, .587), (1.350, 1.365, .720), (1.360, 1.148, .804), (1.360, 1.056, .856), (1.360, .990, .886)],
    [(1.620, 1.625, 0), (1.620, 1.623, .20), (1.620, 1.616, .40), (1.620, 1.596, .581), (1.620, 1.375, .713), (1.620, 1.170, .802), (1.620, 1.080, .850), (1.620, 1.023, .880)],
    [(1.950, 1.623, 0), (1.950, 1.621, .20), (1.950, 1.614, .40), (1.950, 1.594, .575), (1.950, 1.380, .706), (1.950, 1.192, .793), (1.950, 1.113, .844), (1.950, 1.056, .874)],
    [(2.280, 1.611, 0), (2.280, 1.609, .20), (2.280, 1.602, .40), (2.280, 1.582, .567), (2.280, 1.385, .697), (2.280, 1.213, .781), (2.280, 1.142, .835), (2.280, 1.084, .869)],
    [(2.620, 1.591, 0), (2.620, 1.589, .19), (2.620, 1.582, .38), (2.620, 1.561, .557), (2.600, 1.385, .683), (2.590, 1.238, .760), (2.580, 1.166, .822), (2.560, 1.109, .866)],
    [(2.980, 1.572, 0), (2.978, 1.570, .18), (2.970, 1.563, .37), (2.940, 1.541, .553), (2.890, 1.390, .670), (2.870, 1.266, .738), (2.850, 1.184, .806), (2.810, 1.128, .858)],
    [(3.370, 1.553, 0), (3.362, 1.552, .20), (3.325, 1.545, .40), (3.235, 1.519, .580), (3.150, 1.395, .650), (3.110, 1.288, .714), (3.050, 1.200, .787), (2.980, 1.139, .845)],  # the lip of the spoiler
    [(3.300, 1.492, 0), (3.293, 1.491, .20), (3.264, 1.484, .40), (3.215, 1.450, .598), (3.240, 1.366, .645), (3.225, 1.290, .690), (3.150, 1.203, .772), (3.070, 1.143, .835)],
    [(3.530, 1.320, 0), (3.523, 1.320, .20), (3.495, 1.318, .39), (3.420, 1.296, .604), (3.395, 1.265, .647), (3.355, 1.248, .684), (3.260, 1.191, .764), (3.140, 1.144, .825)],
    [(3.690, 1.188, 0), (3.682, 1.188, .20), (3.650, 1.192, .38), (3.562, 1.204, .575), (3.518, 1.205, .635), (3.465, 1.201, .685), (3.360, 1.169, .759), (3.200, 1.142, .815)],  # the foot of the rear window
    [(3.722, 1.154, 0), (3.717, 1.154, .20), (3.700, 1.155, .38), (3.665, 1.155, .560), (3.628, 1.154, .655), (3.565, 1.151, .718), (3.445, 1.146, .765), (3.247, 1.135, .802)]]  # the upper edge of the bar of light

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .810, .715, .620, .520, .430, .340, .255]
CORNER_Y = [0, .835, .735, .630, .520, .430, .340, .265]
NOSE = [[(0, -.890), (.20, -.886), (.40, -.858), (.50, -.815), (.60, -.752), (.69, -.660), (.77, -.560), (.85, -.47), (.90, -.36)],
        [(0, -.902), (.20, -.898), (.40, -.868), (.50, -.826), (.60, -.764), (.68, -.694), (.78, -.590), (.86, -.50), (.91, -.36)],
        [(0, -.907), (.20, -.904), (.40, -.874), (.50, -.826), (.62, -.732), (.72, -.665), (.81, -.600), (.875, -.51), (.92, -.36)],
        [(0, -.908), (.20, -.905), (.40, -.884), (.55, -.826), (.67, -.752), (.77, -.680), (.83, -.605), (.885, -.49), (.925, -.36)],
        [(0, -.906), (.20, -.903), (.42, -.880), (.575, -.824), (.67, -.757), (.77, -.683), (.84, -.605), (.89, -.49), (.930, -.36)],
        [(0, -.906), (.20, -.902), (.42, -.881), (.60, -.814), (.70, -.742), (.80, -.658), (.87, -.555), (.905, -.47), (.930, -.36)],
        [(0, -.864), (.20, -.861), (.42, -.842), (.60, -.779), (.70, -.710), (.80, -.625), (.865, -.530), (.895, -.45), (.915, -.36)]]
LOW = dict(F=[0, .18, .35, .51, .645, .755, .835, .893], R=[.88, .80, .70, .59, .47, .33, .17, 0])  # places across the car of the columns, low on the nose and on the tail
# the outermost columns on both corners run just beyond the lines where the bumpers end, so that the chart of the side holds those lines: across the car, row by row
OUT_F = {7: [.845, .872, .885, .888, .890, .900, .888], 6: [.775, .800, .820, .826, .832, .848, .838], 5: [.690, .705, .728, .740, .750, .762, .755]}
OUT_R = {0: [.797, .840, .868, .885, .876, .888, .876], 1: [.752, .765, .790, .805, .800, .805, .800], 2: [.690, .690, .698, .705, .702, .705, .702]}
SIDE_Y = [0, .860, .780, .720, .590, .475, .365, .265]
SIDE_IN = [0, .004, 0, 0, .004, .020, .012, .030]  # how far the side stands back from the plan below
SIDE = [[-.50, -.35, -.20, 0, .35, .60, .87, 1.20, 1.60, 2.00, 2.30, 2.60, 2.80, 3.00, 3.15, 3.32], [.878, .908, .920, .924, .920, .908, .899, .901, .904, .903, .913, .923, .925, .920, .908, .868]]
TAIL_Y = [0, 1.085, .990, .900, .780, .650, .520, .375]
TAIL_OUT_Y = [0, 1.060, .965, .880, .760, .640, .510, .330]
TAIL = [[(0, 3.714), (.20, 3.710), (.40, 3.693), (.56, 3.664), (.66, 3.628), (.72, 3.575), (.775, 3.465), (.81, 3.31)],
        [(0, 3.708), (.20, 3.705), (.40, 3.686), (.55, 3.655), (.64, 3.622), (.71, 3.565), (.78, 3.460), (.845, 3.32)],
        [(0, 3.706), (.20, 3.703), (.40, 3.686), (.55, 3.657), (.64, 3.628), (.72, 3.573), (.80, 3.470), (.87, 3.33)],
        [(0, 3.710), (.20, 3.707), (.40, 3.691), (.55, 3.664), (.64, 3.634), (.74, 3.575), (.83, 3.450), (.885, 3.33)],
        [(0, 3.708), (.20, 3.705), (.40, 3.692), (.55, 3.666), (.64, 3.632), (.74, 3.545), (.83, 3.415), (.885, 3.31)],
        [(0, 3.722), (.20, 3.719), (.40, 3.704), (.50, 3.690), (.62, 3.648), (.72, 3.580), (.82, 3.465), (.89, 3.32)],
        [(0, 3.665), (.20, 3.662), (.40, 3.648), (.50, 3.632), (.62, 3.585), (.72, 3.515), (.82, 3.405), (.885, 3.29)]]


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {**along(6, 8, .7), **along(8, 15, .9), 15: .8, 16: .7, **along(17, 19, .5)}, ('j', 5): {**along(6, 14, 1.), 14: .6},
            ('j', 7): {**along(0, 6, 1.1), 6: .9, 7: .5, 10: .4, 11: .9, **along(12, LAST, 1.4)},
            ('i', 0): {**along(0, 6, 1.6), 6: 1.2}, ('i', 6): {**along(0, 3, 1.3), 3: .8}, ('i', LIP): {0: 2., 1: 2., 2: 1.8, 3: .6}, ('i', LAST): {**along(0, 7, 1.5)},
            ('r', 5): {**along(K + 1, K + 7, .8)}, ('r', 6): {**along(0, 7, .6), **along(K, K + 7, .6)}}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


def line(q):
    q = np.array(q, float); f = [PchipInterpolator(q[:, 0], q[:, k]) for k in range(1, q.shape[1])]
    return lambda x: np.array([g(np.clip(x, q[0, 0], q[-1, 0])) for g in f])


def targets(c):
    """where the surface should lie at every point of the cage, left half"""
    P = np.full((c.n, 3), np.nan); P[c.top] = np.array(TOP, float); front, tail = ([line(q) for q in Q] for Q in (NOSE, TAIL)); side = line(list(zip(*SIDE))); corner = COLUMNS - 1
    for r in range(1, ROWS):
        t = min(1, (r / 3.2) ** .9)
        for k in range(COLUMNS):  # the nose: from the edge of the hood to the opening for the wheel
            e = P[c.ring[k, 0]]; z = OUT_F[k][r - 1] if k in OUT_F else e[2] * (1 - t) + LOW['F'][k] * t; w = max(0, (k - 4) / 3); y = NOSE_Y[r] * (1 - w) + CORNER_Y[r] * w
            P[c.ring[k, r]] = front[r - 1](z)[0], y, z
        for n in range(COLUMNS):  # the tail, from the tip of the shoulder to the middle
            e = P[c.ring[corner + LAST + n, 0]]; z = OUT_R[n][r - 1] if n in OUT_R else e[2] * (1 - t) + LOW['R'][n] * t; w = max(0, 1 - n / 3); y = TAIL_Y[r] * (1 - w) + TAIL_OUT_Y[r] * w
            P[c.ring[corner + LAST + n, r]] = tail[r - 1](z)[0], y, z
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b, e = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]], P[c.ring[k, 0]]; low = a[0] + (b[0] - a[0]) * u; x = e[0] * (1 - t) + low * t; s = u * u * (3 - 2 * u)
            y = SIDE_Y[r] if r > 2 else e[1] + (SIDE_Y[3] - e[1]) * r / 3; f = max(0, 1 - i / 3) ** 2; g = max(0, 1 - (LAST - i) / 4) ** 2; y = y * (1 - f - g) + a[1] * f + b[1] * g
            z = side(x)[0] - SIDE_IN[r]; w = [0, .35, .06][r] if r < 3 else 0; P[c.ring[k, r]] = x, y, z * (1 - w) + e[2] * w
    P[c.middle, 2] = 0
    return P


FAIR = .10  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c):
    """the cage whose surface goes through the targets"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    T = targets(c); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr()
    rows = [(c.top[:7, j], .6) for j in range(4)] + [(c.top[6:LIP, j], .6) for j in range(4)] + [(c.top[:LIP, j], .6) for j in range(4, COLUMNS)] + [(c.top[LIP:, j], .3) for j in range(COLUMNS)] + [(c.top[:, j], .4) for j in range(4, COLUMNS)] + [(c.top[i], .6) for i in range(6)] + [(c.top[i, :4], .6) for i in range(6, STATIONS)] + [(c.top[i, 2:], .1) for i in range(6, STATIONS)] + [(c.ring[:, r], 1.) for r in range(1, ROWS)] + [(c.ring[k], .4 if k < c.K - COLUMNS - 1 else .05) for k in range(c.K)]
    D = [(q[n:n + 4], w) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 6; keep[c.top[:, 0]] = 4; keep[c.top[6:, 3]] = 3; keep[c.top[1:, 5]] = 3; keep[c.top[1:, 7]] = 3
    W = sp.diags(keep); C = np.stack([spsolve((B.T @ W @ B + FAIR * M.T @ M).tocsc(), B.T @ (keep * T[:, k])) for k, B in ((0, A), (1, A))] + [np.zeros(c.n)], 1); free = np.setdiff1d(np.arange(c.n), c.middle); B = Z[:, free]; m = M[:, free]; C[free, 2] = spsolve((B.T @ W @ B + FAIR * m.T @ m).tocsc(), B.T @ (keep * T[:, 2])); return C


def surface(level=5, relief=()):
    from surface import Chart, Surface
    S = Surface(sys.modules[__name__], points(cage()), relief, level); b = S.body; k = LIP * S.h - 4; d = np.diff(b.P[k:], axis=0); U = b.U.copy()
    U[k + 1:, :, 0] = U[k, :, 0] + np.cumsum(np.maximum(d[..., 0], .55 * np.linalg.norm(d, axis=-1)), 0)  # under the lip of the spoiler the skin runs forwards again: on paper it goes on backwards, or the sheet would lie over itself there
    S.body = Chart('body', b.P, b.N, U, relief); return S


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.40; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1))
    views = [((-5.2, 1.6, 4.2), (1.0, .78, 0), 22), ((8.2, 1.7, 4.2), (1.9, .78, 0), 22), ((mid, 1.0, 13), (mid, .84, 0), 14), ((-10, 1.1, 0), (0, .84, 0), 12), ((14, 1.2, 0), (2.5, .84, 0), 12)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(900, 480))
    far = np.argsort(-off)[:12]; name = {int(q): f'ring {k} {r_}' for k, l in enumerate(c.ring) for r_, q in enumerate(l)}; name.update({int(q): f'top {i} {j}' for i, r_ in enumerate(c.top) for j, q in enumerate(r_)}); print([(name[int(q)], int(off[q] * 1000)) for q in far])
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
