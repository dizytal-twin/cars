"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The numbers were read from the maker's own photographs of the body (addresses in about.json) with their cameras solved for: notes.md says how well.
points() asks the surface, not the cage, to go through them: the cage is solved for (least squares) and drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 2.400
RADIUS, TYRE = .287, dict(F=.195, R=.195)  # 195/45 R16: .291 free, a little less under load
HALF = dict(F=.697, R=.7015)  # half the tracks with the 16 inch wheels
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 20, 8, 8
LAST = STATIONS - 1

# ---- top: one row of eight points for each station, from the middle of the car out to the shoulder. A None is filled in between its neighbours
_ = None
TOP = [
    [(-.603, .752, 0), (-.600, .752, .12), (-.592, .750, .24), (-.577, .747, .365), (-.478, .795, .543), (-.330, .831, .612), (-.190, .858, .662), (-.078, .876, .692)],  # the edge of the hood: over the bar, then along the lamp to its tip
    [(-.545, .806, 0), (-.541, .804, .13), (-.528, .801, .26), (-.500, .797, .385), (-.380, .828, .548), (-.240, .855, .625), (-.115, .872, .676), (-.022, .876, .710)],
    [(-.425, .873, 0), (-.420, .871, .13), (-.407, .866, .26), (-.380, .857, .390), (-.270, .874, .548), (-.150, .884, .640), (-.040, .886, .693), (.045, .876, .723)],
    [(-.265, .928, 0), (-.260, .926, .13), (-.245, .922, .27), (-.220, .915, .400), (-.130, .927, .548), (-.038, .932, .648), (.038, .906, .703), (.120, .875, .735)],
    [(-.085, .966, 0), (-.080, .965, .14), (-.065, .963, .28), (-.045, .959, .412), (.000, .968, .548), (.052, .970, .638), (.125, .916, .707), (.215, .875, .743)],
    [(.120, .998, 0), (.132, .999, .16), (.165, .999, .33), (.215, .996, .490), (.280, .996, .618), (.325, .948, .686), (.350, .904, .725), (.380, .874, .744)],
    [(.360, 1.123, 0), (.370, 1.120, .19), (.385, 1.116, .40), (.408, 1.116, .612), (.455, 1.020, .662), (.530, .920, .698), (.575, .892, .724), (.590, .874, .741)],
    [(.630, 1.282, 0), (.640, 1.277, .18), (.648, 1.267, .38), (.672, 1.250, .556), (.745, 1.105, .642), (.800, .936, .696), (.810, .908, .722), (.820, .882, .739)],
    [(.893, 1.392, 0), (.900, 1.387, .17), (.915, 1.382, .345), (.940, 1.368, .505), (1.000, 1.190, .625), (1.020, .957, .694), (1.030, .926, .721), (1.040, .894, .738)],
    [(1.150, 1.447, 0), (1.155, 1.444, .17), (1.170, 1.437, .345), (1.200, 1.422, .500), (1.230, 1.215, .625), (1.250, .980, .690), (1.260, .946, .720), (1.270, .908, .739)],
    [(1.430, 1.467, 0), (1.432, 1.464, .17), (1.438, 1.456, .345), (1.450, 1.438, .500), (1.480, 1.235, .617), (1.500, 1.005, .681), (1.505, .967, .716), (1.510, .924, .740)],
    [(1.720, 1.470, 0), (1.720, 1.467, .17), (1.720, 1.457, .345), (1.720, 1.437, .500), (1.740, 1.245, .608), (1.750, 1.028, .672), (1.750, .986, .712), (1.750, .939, .742)],
    [(2.020, 1.454, 0), (2.018, 1.451, .17), (2.010, 1.441, .345), (2.000, 1.419, .500), (2.000, 1.245, .597), (2.000, 1.050, .662), (1.985, 1.006, .708), (1.970, .953, .744)],
    [(2.330, 1.424, 0), (2.328, 1.421, .17), (2.320, 1.412, .345), (2.300, 1.391, .500), (2.255, 1.245, .592), (2.225, 1.082, .652), (2.185, 1.022, .704), (2.150, .965, .748)],
    [(2.588, 1.383, 0), (2.588, 1.381, .17), (2.582, 1.374, .345), (2.542, 1.344, .505), (2.440, 1.235, .588), (2.400, 1.098, .643), (2.335, 1.036, .700), (2.285, .975, .752)],
    [(2.614, 1.322, 0), (2.612, 1.320, .18), (2.602, 1.310, .37), (2.566, 1.276, .550), (2.520, 1.200, .598), (2.500, 1.095, .640), (2.435, 1.040, .698), (2.380, .980, .755)],
    [(2.712, 1.195, 0), (2.706, 1.194, .19), (2.682, 1.190, .39), (2.615, 1.168, .578), (2.592, 1.120, .618), (2.580, 1.072, .650), (2.515, 1.035, .700), (2.450, .984, .756)],
    [(2.795, 1.080, 0), (2.788, 1.080, .20), (2.762, 1.080, .41), (2.690, 1.085, .592), (2.665, 1.066, .632), (2.650, 1.046, .660), (2.580, 1.024, .704), (2.510, .986, .755)],
    [(2.846, 1.013, 0), (2.840, 1.013, .20), (2.818, 1.013, .40), (2.765, 1.020, .570), (2.735, 1.022, .632), (2.710, 1.016, .672), (2.640, 1.006, .710), (2.558, .988, .753)],
    [(2.885, .977, 0), (2.880, .977, .20), (2.862, .977, .38), (2.835, .979, .530), (2.808, .981, .630), (2.775, .984, .688), (2.700, .987, .722), (2.595, .989, .749)]]  # the ledge of the bar between the rear lamps

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .695, .620, .540, .450, .360, .275, .205]
NOSE = [[(0, -.607), (.20, -.604), (.365, -.590), (.50, -.563), (.60, -.523), (.68, -.465), (.725, -.372), (.755, -.22)],
        [(0, -.650), (.20, -.645), (.365, -.618), (.50, -.588), (.60, -.550), (.68, -.488), (.735, -.405), (.765, -.27)],
        [(0, -.670), (.20, -.665), (.365, -.640), (.50, -.608), (.60, -.565), (.68, -.505), (.740, -.415), (.775, -.28)],
        [(0, -.675), (.20, -.670), (.365, -.652), (.50, -.622), (.60, -.580), (.68, -.530), (.745, -.430), (.785, -.30)],
        [(0, -.674), (.20, -.670), (.365, -.656), (.50, -.632), (.60, -.590), (.68, -.535), (.750, -.432), (.787, -.30)],
        [(0, -.673), (.20, -.670), (.365, -.660), (.50, -.640), (.60, -.602), (.68, -.540), (.750, -.440), (.787, -.32)],
        [(0, -.660), (.20, -.657), (.365, -.648), (.50, -.625), (.60, -.585), (.68, -.522), (.745, -.425), (.780, -.32)]]
LOW = dict(F=[0, .145, .285, .420, .535, .635, .712, .772], R=[.762, .710, .630, .520, .400, .265, .130, 0])  # places across the car of the columns, low on the nose and on the tail
# the outermost columns on both corners run just beyond the lines where the bumpers end, so that the chart of the side holds those lines: across the car, row by row
OUT_F = {7: [.706, .721, .734, .744, .750, .751, .745], 6: [.668, .679, .689, .697, .703, .705, .702], 5: [.603, .609, .615, .621, .626, .629, .630]}
OUT_R = {0: [.738, .737, .744, .753, .759, .760, .755], 1: [.690, .688, .693, .701, .706, .708, .705], 2: [.622, .620, .622, .626, .629, .630, .628]}
# below the outer end of the lamp the lines run down in even steps, or the surface swings out and in again under it: (line round the car, row) -> place
CORNER = {(4, 1): (-.532, .728, .540), (4, 2): (-.572, .640, .536), (5, 1): (-.440, .768, .610), (5, 2): (-.522, .680, .614), (5, 3): (-.553, .575, .618),
          (6, 1): (-.352, .800, .667), (6, 2): (-.468, .708, .676), (6, 3): (-.500, .594, .687), (7, 1): (-.258, .814, .703), (7, 2): (-.388, .738, .714), (7, 3): (-.427, .614, .732),
          (8, 1): (-.110, .812, .733), (8, 2): (-.215, .716, .756), (8, 3): (-.260, .606, .772), (9, 1): (.005, .798, .752), (9, 2): (-.050, .702, .775)}
SIDE_Y = [0, .800, .705, .605, .500, .400, .300, .205]
SIDE_IN = [0, .006, .003, 0, .001, -.003, -.013, -.006]  # how far the side stands back from the plan below
SIDE = [[-.42, -.30, -.20, 0, .30, .60, 1.20, 1.80, 2.10, 2.40, 2.55, 2.70, 2.80], [.748, .772, .782, .787, .770, .756, .751, .755, .768, .787, .782, .764, .735]]
TAIL_Y = [0, .900, .790, .690, .610, .480, .345, .262]
TAIL = [[(0, 2.879), (.20, 2.874), (.38, 2.857), (.50, 2.832), (.60, 2.798), (.68, 2.755), (.725, 2.690), (.750, 2.60)],
        [(0, 2.872), (.20, 2.867), (.38, 2.852), (.50, 2.830), (.60, 2.802), (.68, 2.768), (.735, 2.705), (.765, 2.61)],
        [(0, 2.866), (.20, 2.862), (.38, 2.850), (.50, 2.834), (.60, 2.812), (.68, 2.786), (.745, 2.725), (.778, 2.62)],
        [(0, 2.895), (.20, 2.892), (.38, 2.884), (.50, 2.872), (.60, 2.856), (.69, 2.832), (.755, 2.755), (.787, 2.64)],
        [(0, 2.900), (.20, 2.897), (.38, 2.890), (.50, 2.875), (.62, 2.847), (.70, 2.805), (.755, 2.745), (.790, 2.63)],
        [(0, 2.921), (.20, 2.918), (.38, 2.911), (.50, 2.896), (.60, 2.872), (.69, 2.832), (.755, 2.765), (.792, 2.65)],
        [(0, 2.892), (.20, 2.890), (.38, 2.884), (.50, 2.870), (.60, 2.848), (.69, 2.810), (.750, 2.750), (.785, 2.65)]]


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
            e = P[c.ring[k, 0]]; z = OUT_F[k][r - 1] if k in OUT_F else e[2] * (1 - t) + LOW['F'][k] * t; w = max(0, (k - 4) / 3); y = NOSE_Y[r] * (1 - w) + [0, .735, .665, .585, .485, .390, .295, .205][r] * w
            P[c.ring[k, r]] = front[r - 1](z)[0], y, z
        for n in range(COLUMNS):  # the tail, from the tip of the shoulder to the middle
            e = P[c.ring[corner + LAST + n, 0]]; z = OUT_R[n][r - 1] if n in OUT_R else e[2] * (1 - t) + LOW['R'][n] * t; w = max(0, 1 - n / 3); y = TAIL_Y[r] * (1 - w) + [0, .905, .805, .700, .600, .475, .345, .245][r] * w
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
    from surface import Surface
    return Surface(sys.modules[__name__], points(cage()), relief, level)


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.12; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1))
    views = [((-4.6, 1.45, 3.6), (.8, .68, 0), 20), ((6.8, 1.6, 3.6), (1.4, .68, 0), 20), ((mid, .9, 11), (mid, .74, 0), 13), ((-9, 1.0, 0), (0, .74, 0), 11), ((11.5, 1.1, 0), (2.5, .74, 0), 11)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(900, 480))
    far = np.argsort(-off)[:12]; name = {int(q): f'ring {k} {r_}' for k, l in enumerate(c.ring) for r_, q in enumerate(l)}; name.update({int(q): f'top {i} {j}' for i, r_ in enumerate(c.top) for j, q in enumerate(r_)}); print([(name[int(q)], int(off[q] * 1000)) for q in far])
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
