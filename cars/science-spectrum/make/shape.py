"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The numbers were read from photographs on Wikimedia Commons (addresses in about.json) with their cameras solved for: notes.md says how well.
points() asks the surface, not the cage, to go through them: the cage is solved for (least squares) and drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 2.755
RADIUS, TYRE = .365, dict(F=.235, R=.235)  # 235/55 R19: .370 free, a little less under load
HALF = dict(F=.8075, R=.811)  # half the tracks with the 19 inch wheels
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 20, 8, 8
LAST = STATIONS - 1

# ---- top: one row of eight points for each station, from the middle of the car out to the shoulder
TOP = [
    [(-.770, .886, 0), (-.764, .886, .17), (-.746, .888, .35), (-.712, .897, .52), (-.655, .927, .632), (-.550, .960, .690), (-.385, .987, .742), (-.173, 1.006, .789)],  # the edge of the hood: over the grille, then along the lamp to its tip
    [(-.748, .925, 0), (-.742, .925, .17), (-.724, .927, .35), (-.688, .934, .52), (-.605, .962, .640), (-.480, .986, .700), (-.310, 1.003, .753), (-.100, 1.010, .802)],
    [(-.640, .985, 0), (-.632, .985, .18), (-.612, .985, .36), (-.572, .989, .530), (-.480, 1.010, .648), (-.340, 1.023, .712), (-.180, 1.019, .772), (.000, 1.012, .824)],
    [(-.420, 1.048, 0), (-.412, 1.048, .19), (-.390, 1.046, .38), (-.345, 1.046, .550), (-.260, 1.058, .658), (-.140, 1.058, .722), (.000, 1.035, .793), (.130, 1.015, .846)],
    [(-.150, 1.105, 0), (-.142, 1.105, .19), (-.120, 1.102, .38), (-.070, 1.099, .560), (.010, 1.100, .680), (.120, 1.088, .748), (.230, 1.046, .822), (.320, 1.017, .862)],
    [(.120, 1.148, 0), (.135, 1.148, .19), (.180, 1.146, .38), (.260, 1.143, .560), (.365, 1.138, .712), (.470, 1.133, .782), (.500, 1.080, .835), (.510, 1.020, .872)],
    [(.400, 1.310, 0), (.412, 1.309, .18), (.450, 1.307, .37), (.600, 1.302, .688), (.660, 1.215, .745), (.720, 1.123, .794), (.730, 1.075, .841), (.735, 1.020, .874)],
    [(.700, 1.437, 0), (.710, 1.436, .18), (.745, 1.436, .37), (.860, 1.444, .652), (.930, 1.300, .722), (.970, 1.126, .797), (.975, 1.076, .843), (.980, 1.020, .874)],
    [(1.000, 1.537, 0), (1.008, 1.537, .19), (1.040, 1.538, .39), (1.125, 1.540, .610), (1.170, 1.350, .712), (1.200, 1.135, .798), (1.205, 1.080, .843), (1.210, 1.020, .874)],
    [(1.220, 1.602, 0), (1.225, 1.601, .19), (1.245, 1.597, .39), (1.300, 1.583, .598), (1.330, 1.370, .708), (1.350, 1.142, .797), (1.355, 1.085, .843), (1.360, 1.020, .874)],
    [(1.500, 1.645, 0), (1.502, 1.644, .19), (1.508, 1.638, .39), (1.520, 1.603, .590), (1.530, 1.378, .704), (1.540, 1.151, .794), (1.545, 1.089, .842), (1.550, 1.021, .874)],
    [(1.850, 1.656, 0), (1.850, 1.655, .19), (1.850, 1.648, .39), (1.850, 1.603, .587), (1.850, 1.385, .697), (1.850, 1.170, .788), (1.850, 1.097, .841), (1.850, 1.023, .876)],
    [(2.260, 1.643, 0), (2.258, 1.642, .19), (2.254, 1.634, .39), (2.245, 1.584, .584), (2.240, 1.385, .688), (2.240, 1.205, .776), (2.240, 1.112, .840), (2.240, 1.028, .881)],
    [(2.750, 1.592, 0), (2.748, 1.591, .19), (2.742, 1.583, .39), (2.720, 1.534, .580), (2.690, 1.380, .670), (2.670, 1.250, .744), (2.650, 1.135, .826), (2.620, 1.034, .886)],
    [(3.280, 1.512, 0), (3.276, 1.511, .20), (3.255, 1.503, .40), (3.160, 1.467, .590), (3.050, 1.400, .660), (2.930, 1.285, .718), (2.850, 1.155, .815), (2.800, 1.035, .888)],
    [(3.335, 1.452, 0), (3.332, 1.451, .20), (3.318, 1.442, .42), (3.262, 1.388, .626), (3.222, 1.332, .672), (3.105, 1.238, .738), (2.985, 1.132, .822), (2.900, 1.032, .887)],
    [(3.460, 1.325, 0), (3.455, 1.324, .21), (3.437, 1.317, .43), (3.380, 1.280, .632), (3.340, 1.248, .678), (3.215, 1.185, .755), (3.090, 1.108, .826), (2.990, 1.028, .884)],
    [(3.585, 1.193, 0), (3.580, 1.193, .21), (3.560, 1.194, .43), (3.500, 1.200, .640), (3.455, 1.192, .690), (3.320, 1.152, .766), (3.185, 1.084, .829), (3.075, 1.020, .877)],
    [(3.632, 1.168, 0), (3.626, 1.168, .22), (3.604, 1.168, .44), (3.555, 1.171, .630), (3.500, 1.166, .703), (3.380, 1.136, .771), (3.250, 1.070, .829), (3.135, 1.012, .870)],
    [(3.648, 1.160, 0), (3.642, 1.160, .22), (3.618, 1.160, .44), (3.575, 1.160, .620), (3.515, 1.155, .710), (3.415, 1.124, .775), (3.300, 1.062, .828), (3.189, 1.004, .861)]]  # the upper edge of the band of the rear lamps, out to their tips

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .815, .720, .620, .520, .420, .330, .255]
NOSE = [[(0, -.778), (.20, -.776), (.40, -.765), (.563, -.742), (.68, -.675), (.76, -.590), (.82, -.505), (.86, -.425)],
        [(0, -.815), (.20, -.812), (.40, -.797), (.56, -.765), (.68, -.712), (.77, -.650), (.84, -.580), (.885, -.500), (.925, -.390)],
        [(0, -.855), (.20, -.850), (.427, -.813), (.56, -.773), (.68, -.706), (.77, -.630), (.85, -.547), (.90, -.464), (.926, -.385)],
        [(0, -.883), (.20, -.878), (.43, -.832), (.56, -.790), (.68, -.722), (.78, -.632), (.86, -.542), (.905, -.457), (.926, -.390)],
        [(0, -.896), (.20, -.891), (.438, -.842), (.56, -.800), (.68, -.734), (.78, -.644), (.86, -.547), (.905, -.457), (.924, -.390)],
        [(0, -.903), (.20, -.898), (.438, -.848), (.56, -.805), (.68, -.736), (.78, -.642), (.86, -.542), (.900, -.457), (.918, -.382)],
        [(0, -.868), (.20, -.863), (.43, -.816), (.56, -.774), (.68, -.705), (.77, -.621), (.84, -.529), (.880, -.439), (.900, -.383)]]
LOW = dict(F=[0, .165, .33, .48, .62, .73, .800, .860], R=[.90, .84, .75, .620, .480, .320, .160, 0])  # places across the car of the columns, low on the nose and on the tail
# the outermost columns on both corners run just beyond the lines where the bumpers end, so that the chart of the side holds those lines. Below the arm of the lamp the lines run down in even steps, or the surface swings: (line round the car, row) -> place
CORNER = {(4, 1): (-0.698, 0.862, 0.628), (4, 2): (-.722, .735, .660), (4, 3): (-.722, .630, .665), (5, 1): (-0.655, 0.886, 0.664), (5, 2): (-0.69, 0.785, 0.694), (5, 3): (-.688, .660, .712),
          (6, 1): (-0.603, 0.903, 0.692), (6, 2): (-0.655, 0.818, 0.72), (6, 3): (-.650, .698, .754), (7, 1): (-0.56, 0.914, 0.716), (7, 2): (-0.606, 0.85, 0.752), (7, 3): (-.602, .742, .812),
          (8, 1): (-.350, .935, .782), (8, 2): (-.440, .848, .852), (8, 3): (-.470, .742, .890), (8, 4): (-.470, .608, .886), (9, 1): (-.160, .938, .842), (9, 2): (-.250, .853, .890), (9, 3): (-.300, .742, .914)}
CORNER_Y = dict(F=[0, .928, .850, .742, .610, .485, .365, .262], R=[0, .930, .865, .795, .705, .605, .480, .340])
OUT_F = {7: [0, 0, 0, .815, .822, .820, .795], 6: [0, 0, 0, .770, .778, .776, .750], 5: [0, 0, 0, .712, .720, .718, .695]}
OUT_R = {0: [.862, .880, .899, .911, .917, .912, .895], 1: [.822, .845, .865, .874, .880, .875, .855], 2: [.765, .785, .808, .808, .822, .822, .792]}
SIDE_Y = [0, .945, .860, .740, .600, .470, .350, .225]
SIDE_IN = [0, .002, .000, .003, .009, .010, .008, .035]  # how far the side stands back from the plan below
SIDE = [[-.60, -.45, -.30, 0, .30, .60, 1.20, 1.80, 2.20, 2.50, 2.755, 3.00, 3.15, 3.25], [.80, .890, .915, .924, .920, .904, .895, .896, .906, .918, .924, .921, .912, .898]]
TAIL_Y = [0, 1.050, .940, .845, .740, .630, .500, .380]
TAIL = [[(0, 3.660), (.20, 3.655), (.42, 3.632), (.58, 3.595), (.69, 3.545), (.77, 3.450), (.83, 3.320), (.865, 3.190)],
        [(0, 3.680), (.20, 3.675), (.42, 3.655), (.58, 3.622), (.69, 3.572), (.78, 3.470), (.85, 3.320), (.890, 3.170)],
        [(0, 3.702), (.20, 3.698), (.42, 3.682), (.58, 3.654), (.69, 3.606), (.79, 3.500), (.87, 3.320), (.910, 3.160)],
        [(0, 3.690), (.20, 3.687), (.42, 3.672), (.60, 3.630), (.70, 3.575), (.80, 3.470), (.88, 3.310), (.922, 3.150)],
        [(0, 3.738), (.20, 3.732), (.42, 3.708), (.60, 3.660), (.70, 3.606), (.80, 3.500), (.88, 3.340), (.925, 3.160)],
        [(0, 3.756), (.20, 3.750), (.40, 3.724), (.60, 3.675), (.72, 3.605), (.80, 3.505), (.875, 3.340), (.920, 3.160)],
        [(0, 3.730), (.20, 3.724), (.40, 3.700), (.572, 3.655), (.70, 3.585), (.78, 3.480), (.86, 3.330), (.905, 3.160)]]


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {0: .3, 1: .4, 2: .4, 3: .3, 6: .3, 7: .7, **along(8, 13, .9), 13: .8, 14: .8, **along(15, 18, .5)}, ('j', 5): {5: .5, **along(6, 13, 1.1), 13: .7, 14: .3},
            ('j', 7): {**along(14, 19, .2)},
            ('i', 0): {**along(0, 3, 1.), 3: .7, 4: .4}, ('i', 5): along(0, 3, .8), ('i', 14): {0: 2., 1: 2., 2: 1.8, 3: .6}, ('i', 18): {**along(0, 4, .8), 4: .4}, ('i', LAST): {**along(0, 5, 1.6), 5: 1.},
            ('r', 3): along(K, K + 7, 1.1), ('r', 4): along(K, K + 7, 1.1), ('r', 6): {**along(0, 7, .5), **along(K, K + 7, .5)}}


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
            e = P[c.ring[k, 0]]; z = OUT_F[k][r - 1] if k in OUT_F else e[2] * (1 - t) + LOW['F'][k] * t; w = max(0, (k - 4) / 3); y = NOSE_Y[r] * (1 - w) + CORNER_Y['F'][r] * w
            P[c.ring[k, r]] = front[r - 1](z)[0], y, z
        for n in range(COLUMNS):  # the tail, from the tip of the shoulder to the middle
            e = P[c.ring[corner + LAST + n, 0]]; z = OUT_R[n][r - 1] if n in OUT_R else e[2] * (1 - t) + LOW['R'][n] * t; w = max(0, 1 - n / 3); y = TAIL_Y[r] * (1 - w) + CORNER_Y['R'][r] * w
            P[c.ring[corner + LAST + n, r]] = tail[r - 1](z)[0], y, z
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b, e = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]], P[c.ring[k, 0]]; low = a[0] + (b[0] - a[0]) * u; x = e[0] * (1 - t) + low * t; s = u * u * (3 - 2 * u)
            y = SIDE_Y[r] if r > 2 else e[1] + (SIDE_Y[3] - e[1]) * r / 3; f = max(0, 1 - i / 3) ** 2; g = max(0, 1 - (LAST - i) / 4) ** 2; y = y * (1 - f - g) + a[1] * f + b[1] * g
            z = side(x)[0] - SIDE_IN[r]; w = [0, .45, .15][r] if r < 3 else 0; P[c.ring[k, r]] = x, y, z * (1 - w) + e[2] * w
    for (k, r), at in CORNER.items(): P[c.ring[k, r]] = at
    P[c.middle, 2] = 0
    return P


FAIR = .10  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c):
    """the cage whose surface goes through the targets"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    T = targets(c); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr()
    rows = [(c.top[:14, j], .6) for j in range(COLUMNS)] + [(c.top[14:, j], .3) for j in range(COLUMNS)] + [(c.top[:, j], .4) for j in range(4, COLUMNS)] + [(c.top[i], .6) for i in range(5)] + [(c.top[i, :4], .6) for i in range(5, STATIONS)] + [(c.top[i, 2:], .1) for i in range(5, STATIONS)] + [(c.ring[:, r], 1.) for r in range(1, ROWS)] + [(c.ring[k], .4 if k < c.K - COLUMNS - 1 else .05) for k in range(c.K)]
    D = [(q[n:n + 4], w) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 6; keep[c.top[:, 0]] = 4; keep[c.top[6:, 3]] = 3; keep[c.top[1:, 5]] = 3
    W = sp.diags(keep); C = np.stack([spsolve((B.T @ W @ B + FAIR * M.T @ M).tocsc(), B.T @ (keep * T[:, k])) for k, B in ((0, A), (1, A))] + [np.zeros(c.n)], 1); free = np.setdiff1d(np.arange(c.n), c.middle); B = Z[:, free]; m = M[:, free]; C[free, 2] = spsolve((B.T @ W @ B + FAIR * m.T @ m).tocsc(), B.T @ (keep * T[:, 2])); return C


def surface(level=5, relief=()):
    from surface import Chart, Surface, gridnormals
    S = Surface(sys.modules[__name__], points(cage()), relief, level)
    if level == 5:  # the skin swings 2 mm below the lip over the tail lamps before it turns down: here the ledge under the rear glass runs level into the lip instead
        P = S.body.P.copy(); a, b = -56, -8; k = (S.row(0) - np.arange(P.shape[1])) / S.h; w = np.clip((6.4 - k) / 1.4, 0, 1); w = w * w * (3 - 2 * w); x, y = P[a:b + 1, :, 0], P[a:b + 1, :, 1]; wide = x[-1] - x[0]; t = (x - x[0]) / np.maximum(wide, 1e-6); m = (P[a + 1, :, 1] - P[a - 1, :, 1]) / np.maximum(P[a + 1, :, 0] - P[a - 1, :, 0], 1e-6) * wide
        even = (2 * t ** 3 - 3 * t ** 2 + 1) * y[0] + (t ** 3 - 2 * t ** 2 + t) * m + (3 * t ** 2 - 2 * t ** 3) * y[-1]; P[a:b + 1, :, 1] = y + np.maximum(even - y, 0) * w; N = gridnormals(P, ('j1',)); N *= np.sign((N * S.body.N).sum(-1).mean()); S.body = Chart('body', P, N, S.body.U, relief)
    return S


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.43; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1))
    views = [((-5.6, 1.6, 4.4), (1.0, .8, 0), 23), ((8.4, 1.8, 4.4), (1.8, .8, 0), 23), ((-3.2, 1.6, 2.6), (-.45, .8, .6), 22), ((-10, 1.0, 0), (0, .84, 0), 12), ((13.5, 1.1, 0), (2.5, .84, 0), 12)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(900, 480))
    far = np.argsort(-off)[:12]; name = {int(q): f'ring {k} {r_}' for k, l in enumerate(c.ring) for r_, q in enumerate(l)}; name.update({int(q): f'top {i} {j}' for i, r_ in enumerate(c.top) for j, q in enumerate(r_)}); print([(name[int(q)], int(off[q] * 1000)) for q in far])
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
