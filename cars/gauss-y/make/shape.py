"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The numbers are places ON the skin. They come from the lines of the car (edge of the hood, pillars, windows, shoulder, seams of the bumpers) read in ten photographs whose cameras were solved for; notes.md says how well, about.json where the photographs are.
points() asks the surface, not the cage, to go through them: the cage is solved for (least squares) and drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 2.890
RADIUS, TYRE = .3495, dict(F=.255, R=.255)  # 255/45 R19: .356 free, a little less under load
HALF = dict(F=.818, R=.818)  # half the tracks
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 20, 9, 8
LAST = STATIONS - 1

# ---- top: nine points for each station, from the middle of the car out to the shoulder:
# 0-2 the middle, 3 the edge of the glass (on the hood: its edge), 4 the lower edge of the roof's side over the windows, 5 half way down the window, 6 the sill of the windows, 7 the shoulder, 8 the side
TOP = [
    [(-.800, .752, 0), (-.795, .753, .19), (-.768, .757, .36), (-.708, .748, .485), (-.600, .796, .595), (-.500, .850, .678), (-.408, .882, .738), (-.320, .902, .789), (-.238, .910, .833)],  # the edge of the hood, along the lamp to its tip
    [(-.640, .858, 0), (-.635, .857, .19), (-.612, .852, .36), (-.560, .846, .505), (-.460, .884, .600), (-.365, .908, .688), (-.285, .917, .752), (-.205, .920, .804), (-.125, .914, .848)],
    [(-.420, .948, 0), (-.415, .947, .20), (-.400, .943, .37), (-.365, .937, .525), (-.290, .954, .625), (-.205, .963, .703), (-.135, .960, .760), (-.075, .948, .810), (-.015, .926, .854)],
    [(-.200, 1.010, 0), (-.195, 1.009, .20), (-.180, 1.005, .38), (-.150, .999, .545), (-.095, 1.007, .645), (-.025, 1.007, .717), (.035, .993, .772), (.085, .969, .818), (.130, .935, .860)],
    [(.020, 1.050, 0), (.026, 1.049, .20), (.045, 1.046, .39), (.075, 1.042, .565), (.120, 1.048, .665), (.180, 1.043, .733), (.230, 1.018, .786), (.265, .985, .828), (.300, .942, .868)],
    [(.125, 1.066, 0), (.140, 1.066, .24), (.195, 1.066, .48), (.318, 1.070, .715), (.430, 1.066, .785), (.460, 1.052, .813), (.482, 1.033, .833), (.486, .988, .860), (.488, .938, .880)],  # the foot of the windscreen
    [(.360, 1.200, 0), (.372, 1.198, .24), (.412, 1.192, .47), (.510, 1.190, .702), (.655, 1.143, .752), (.658, 1.095, .792), (.660, 1.040, .838), (.660, .988, .872), (.660, .935, .897)],
    [(.640, 1.352, 0), (.650, 1.349, .23), (.680, 1.340, .45), (.755, 1.350, .670), (.870, 1.305, .712), (.870, 1.180, .790), (.870, 1.047, .852), (.870, .990, .886), (.870, .935, .908)],
    [(.930, 1.488, 0), (.936, 1.485, .22), (.956, 1.476, .43), (1.000, 1.460, .636), (1.080, 1.412, .680), (1.080, 1.235, .782), (1.080, 1.062, .850), (1.080, .995, .886), (1.080, .935, .909)],
    [(1.210, 1.572, 0), (1.213, 1.569, .21), (1.225, 1.560, .41), (1.250, 1.534, .608), (1.300, 1.482, .652), (1.300, 1.278, .770), (1.300, 1.074, .841), (1.300, 1.002, .881), (1.300, .936, .908)],
    [(1.480, 1.612, 0), (1.480, 1.609, .21), (1.485, 1.599, .41), (1.500, 1.571, .596), (1.530, 1.527, .637), (1.530, 1.306, .757), (1.530, 1.087, .828), (1.530, 1.011, .873), (1.530, .938, .904)],
    [(1.760, 1.624, 0), (1.760, 1.621, .21), (1.760, 1.610, .41), (1.760, 1.581, .589), (1.760, 1.545, .625), (1.760, 1.322, .744), (1.760, 1.103, .814), (1.755, 1.020, .866), (1.750, .941, .902)],
    [(2.050, 1.613, 0), (2.050, 1.610, .21), (2.045, 1.599, .40), (2.035, 1.574, .584), (2.010, 1.547, .617), (2.000, 1.328, .730), (1.990, 1.119, .796), (1.985, 1.032, .855), (1.980, .945, .904)],
    [(2.340, 1.584, 0), (2.340, 1.581, .20), (2.330, 1.570, .39), (2.310, 1.548, .578), (2.270, 1.530, .615), (2.250, 1.330, .710), (2.230, 1.135, .772), (2.215, 1.048, .838), (2.200, .953, .908)],
    [(2.620, 1.541, 0), (2.620, 1.538, .20), (2.605, 1.527, .39), (2.580, 1.508, .564), (2.530, 1.495, .619), (2.495, 1.326, .690), (2.460, 1.153, .746), (2.435, 1.066, .818), (2.420, .965, .912)],
    [(2.900, 1.491, 0), (2.895, 1.487, .19), (2.875, 1.475, .375), (2.840, 1.457, .552), (2.780, 1.447, .620), (2.740, 1.322, .672), (2.700, 1.186, .720), (2.665, 1.092, .804), (2.635, .982, .915)],
    [(3.170, 1.417, 0), (3.160, 1.414, .19), (3.130, 1.405, .37), (3.080, 1.392, .550), (3.020, 1.382, .620), (2.985, 1.312, .665), (2.940, 1.236, .708), (2.895, 1.128, .796), (2.850, 1.005, .916)],
    [(3.430, 1.339, 0), (3.410, 1.338, .18), (3.370, 1.333, .35), (3.300, 1.332, .535), (3.250, 1.315, .636), (3.222, 1.268, .692), (3.190, 1.212, .738), (3.140, 1.135, .810), (3.065, 1.028, .902)],
    [(3.690, 1.262, 0), (3.665, 1.264, .17), (3.612, 1.267, .33), (3.530, 1.267, .470), (3.475, 1.243, .605), (3.430, 1.208, .690), (3.385, 1.168, .752), (3.312, 1.124, .812), (3.212, 1.054, .880)],  # the lower edge of the rear window
    [(3.850, 1.243, 0), (3.840, 1.244, .17), (3.803, 1.240, .32), (3.734, 1.219, .460), (3.668, 1.180, .575), (3.618, 1.146, .660), (3.553, 1.122, .736), (3.462, 1.106, .800), (3.340, 1.076, .848)]]  # the lip of the tail, then along the upper edge of the lamp to its tip

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .697, .610, .510, .400, .310, .245, .195]
NOSE_OUT = [0, .815, .725, .625, .515, .405, .300, .205]  # the same at the corner
NOSE = [[(0, -.856), (.20, -.847), (.35, -.823), (.50, -.782), (.60, -.727), (.69, -.657), (.77, -.590), (.835, -.503), (.875, -.413), (.910, -.300)],
        [(0, -.846), (.20, -.840), (.35, -.822), (.50, -.787), (.60, -.744), (.69, -.690), (.77, -.625), (.840, -.540), (.885, -.450), (.920, -.345)],
        [(0, -.843), (.20, -.839), (.35, -.827), (.50, -.797), (.60, -.761), (.70, -.710), (.80, -.636), (.865, -.558), (.905, -.470), (.930, -.375)],
        [(0, -.842), (.20, -.840), (.35, -.832), (.50, -.806), (.60, -.774), (.70, -.727), (.80, -.657), (.870, -.576), (.910, -.490), (.935, -.395)],
        [(0, -.852), (.20, -.850), (.35, -.842), (.50, -.818), (.60, -.786), (.70, -.739), (.80, -.668), (.872, -.583), (.912, -.498), (.936, -.405)],
        [(0, -.855), (.20, -.853), (.35, -.845), (.50, -.821), (.60, -.789), (.70, -.741), (.80, -.668), (.870, -.583), (.908, -.498), (.932, -.405)],
        [(0, -.815), (.20, -.813), (.35, -.805), (.50, -.781), (.60, -.748), (.70, -.700), (.80, -.630), (.860, -.557), (.895, -.483), (.918, -.405)]]
LOW = dict(F=[0, .17, .34, .49, .62, .735, .820, .880, .918], R=[.926, .885, .820, .735, .625, .490, .335, .165, 0])  # places across the car of the columns, low on the nose and on the tail
SIDE_Y = [0, .850, .745, .630, .510, .400, .300, .215]
SIDE_IN = dict(door=[0, .014, .003, 0, .001, .010, .030, .062], wheel=[0, .012, .001, 0, .002, .008, .022, .045])  # how far the side stands back from the plan below: between the wheels, and at them
SIDE = [[-.45, -.30, 0, .30, .50, 1.00, 1.65, 2.20, 2.60, 2.89, 3.20, 3.40, 3.55], [.905, .920, .931, .934, .932, .922, .918, .932, .948, .951, .946, .928, .890]]
TAIL_Y = [0, 1.105, 1.012, .870, .755, .650, .490, .290]
TAIL_OUT = [0, .990, .880, .775, .680, .575, .460, .335]
TAIL = [[(0, 3.838), (.20, 3.828), (.40, 3.788), (.57, 3.715), (.65, 3.664), (.725, 3.600), (.785, 3.530), (.825, 3.462), (.850, 3.400), (.865, 3.352)],
        [(0, 3.850), (.20, 3.842), (.40, 3.803), (.60, 3.722), (.70, 3.654), (.775, 3.576), (.838, 3.474), (.878, 3.350)],
        [(0, 3.864), (.20, 3.856), (.40, 3.822), (.60, 3.752), (.70, 3.686), (.785, 3.585), (.855, 3.450), (.905, 3.31)],
        [(0, 3.893), (.20, 3.884), (.40, 3.850), (.60, 3.780), (.70, 3.712), (.800, 3.585), (.870, 3.445), (.922, 3.31)],
        [(0, 3.903), (.20, 3.895), (.40, 3.862), (.60, 3.795), (.70, 3.730), (.800, 3.612), (.880, 3.465), (.935, 3.32)],
        [(0, 3.898), (.20, 3.890), (.40, 3.858), (.60, 3.790), (.70, 3.728), (.800, 3.620), (.885, 3.475), (.940, 3.34)],
        [(0, 3.835), (.20, 3.828), (.40, 3.800), (.60, 3.745), (.70, 3.692), (.800, 3.600), (.885, 3.475), (.935, 3.36)]]


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {4: .3, **along(5, 9, .5), **along(9, 15, .35), 15: .3}, ('j', 4): {5: .4, **along(6, 15, .8), 15: .6}, ('j', 6): {**along(6, 15, .5), 15: .3},
            ('i', 5): {**along(0, 3, .7), 3: .4}, ('i', LAST): {**along(0, 3, 2.), 3: 1.4, 4: .8, 5: .4},
            ('r', 1): {**along(0, 3, .8), 3: .5}, ('r', 2): {**along(K + 4, K + 8, .9), K + 3: .5}, ('r', 6): along(0, 7, .4)}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


def line(q):
    q = np.array(q, float); f = [PchipInterpolator(q[:, 0], q[:, k]) for k in range(1, q.shape[1])]
    return lambda x: np.array([g(np.clip(x, q[0, 0], q[-1, 0])) for g in f])


def targets(c):
    """where the surface should lie at every point of the cage, left half"""
    P = np.full((c.n, 3), np.nan); P[c.top] = np.array(TOP, float); front, tail = ([line(q) for q in Q] for Q in (NOSE, TAIL)); side = line(list(zip(*SIDE))); corner = COLUMNS - 1; ease = lambda t: t * t * (3 - 2 * t)
    for r in range(1, ROWS):
        t = min(1, (r / 4.5) ** .85)
        for k in range(COLUMNS):  # the nose: from the edge of the hood to the opening for the wheel
            e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['F'][k] * t; w = ease(max(0, (k - 3) / 5)); P[c.ring[k, r]] = front[r - 1](z)[0], NOSE_Y[r] * (1 - w) + NOSE_OUT[r] * w, z
        for n in range(COLUMNS):  # the tail, from the tip of the shoulder to the middle
            e = P[c.ring[corner + LAST + n, 0]]; z = e[2] * (1 - t) + LOW['R'][n] * t; w = ease(max(0, 1 - n / 5)); P[c.ring[corner + LAST + n, r]] = tail[r - 1](z)[0], TAIL_Y[r] * (1 - w) + TAIL_OUT[r] * w, z
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b, e = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]], P[c.ring[k, 0]]; low = a[0] + (b[0] - a[0]) * u; x = e[0] * (1 - t) + low * t
            y = SIDE_Y[r] if r > 2 else e[1] + (SIDE_Y[3] - e[1]) * r / 3; f = max(0, 1 - i / 4) ** 2; g = max(0, 1 - (LAST - i) / 4) ** 2; y = y * (1 - f - g) + a[1] * f + b[1] * g
            m = ease(np.clip((x - .30) / .45, 0, 1)) * ease(np.clip((2.55 - x) / .5, 0, 1)); z = side(x)[0] - (SIDE_IN['door'][r] * m + SIDE_IN['wheel'][r] * (1 - m)); w = [0, .28, .06][r] if r < 3 else 0; P[c.ring[k, r]] = x, y, z * (1 - w) + e[2] * w
    P[c.middle, 2] = 0
    return P


FAIR = .10  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c):
    """the cage whose surface goes through the targets"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    T = targets(c); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr()
    rows = [(c.top[:6, j], .6) for j in range(COLUMNS)] + [(c.top[5:, j], .6) for j in range(COLUMNS)] + [(c.top[:, j], .5) for j in range(6, COLUMNS)] + [(c.top[i], .5) for i in range(5)] + [(c.top[i, :4], .6) for i in range(5, STATIONS)] + [(c.top[i, 2:], .08) for i in range(5, STATIONS)] + [(c.ring[:, r], .9) for r in range(1, ROWS)] + [(c.ring[k], .4 if k < c.K - COLUMNS + 2 else .05) for k in range(c.K)]
    D = [(q[n:n + 4], w) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 4; keep[c.top[:, 0]] = 3; keep[c.top[5:, 4]] = 2; keep[c.top[5:, 6]] = 2
    W = sp.diags(keep); C = np.stack([spsolve((B.T @ W @ B + FAIR * M.T @ M).tocsc(), B.T @ (keep * T[:, k])) for k, B in ((0, A), (1, A))] + [np.zeros(c.n)], 1); free = np.setdiff1d(np.arange(c.n), c.middle); B = Z[:, free]; m = M[:, free]; C[free, 2] = spsolve((B.T @ W @ B + FAIR * m.T @ m).tocsc(), B.T @ (keep * T[:, 2])); return C


def surface(level=5, relief=()):
    from surface import Surface
    return Surface(sys.modules[__name__], points(cage()), relief, level)


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.45; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1))
    views = [((-5.2, 1.6, 4.4), (.9, .75, 0), 21), ((7.9, 1.7, 4.4), (1.9, .75, 0), 21), ((mid, 1.0, 12), (mid, .8, 0), 15), ((-10, 1.1, 0), (0, .8, 0), 12), ((13, 1.2, 0), (2.5, .8, 0), 12), ((1.5, 9, 3.), (1.5, .8, 0), 20)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(900, 480))
    far = np.argsort(-off)[:14]; name = {int(q): f'ring {k} {r_}' for k, l in enumerate(c.ring) for r_, q in enumerate(l)}; name.update({int(q): f'top {i} {j}' for i, r_ in enumerate(c.top) for j, q in enumerate(r_)}); print([(name[int(q)], int(off[q] * 1000)) for q in far])
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
