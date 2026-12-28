"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
A wedge with the engine behind the seats: hood and windscreen are one slope, the deck is one flat slope back to the lip, the sides are flat faces that meet in a few lines. So the lines of the cage lie on those lines and there are few of them; between two lines a face is left to be plain.
The numbers are places ON the skin, read in six photographs whose cameras were solved for (notes.md says how well, about.json where they are) and evened out to straight runs. points() solves for the cage whose surface goes through them, drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 2.620
RADIUS, TYRE = dict(F=.325, R=.342), dict(F=.245, R=.305)  # 245/30 R20 and 305/30 R20, a little less than free under load
HALF = dict(F=.834, R=.810)  # half the tracks
HUB = {'F': (0., RADIUS['F']), 'R': (WHEELBASE, RADIUS['R'])}
STATIONS, COLUMNS, ROWS = 16, 9, 8
LAST = STATIONS - 1

# ---- top: nine points for each station, from the middle of the car out to the side:
# 0-1 the middle, 2 the crease on the hood, 3 the edge of the glass (hood: its seam; deck: the edge of the black panel), 4 the upper edge of the side windows, 5 half way down, 6 their lower edge, 7 the shoulder, 8 the side
TOP = [
    [(-.893, .492, 0), (-.874, .498, .15), (-.835, .511, .31), (-.783, .530, .442), (-.700, .560, .585), (-.590, .595, .690), (-.463, .634, .785), (-.330, .650, .870), (-.200, .657, .930)],  # the lip of the hood to its corner, then the upper edge of the lamp to its tip
    [(-.700, .595, 0), (-.690, .597, .19), (-.655, .602, .384), (-.595, .606, .535), (-.500, .628, .645), (-.380, .664, .740), (-.250, .690, .825), (-.150, .703, .890), (-.040, .698, .935)],
    [(-.450, .679, 0), (-.442, .682, .176), (-.415, .688, .352), (-.370, .676, .615), (-.290, .703, .708), (-.185, .729, .780), (-.075, .743, .842), (.015, .744, .895), (.110, .722, .935)],
    [(-.230, .739, 0), (-.220, .743, .162), (-.190, .751, .325), (-.140, .741, .693), (-.060, .766, .752), (.020, .778, .802), (.115, .774, .855), (.190, .756, .900), (.270, .712, .930)],
    [(-.090, .775, 0), (-.078, .777, .155), (-.055, .782, .31), (.048, .797, .759), (.149, .804, .796), (.205, .790, .815), (.270, .767, .835), (.350, .733, .880), (.430, .682, .917)],  # the foot of the windscreen
    [(.330, .957, 0), (.335, .955, .20), (.360, .947, .43), (.420, .934, .690), (.500, .915, .738), (.550, .830, .780), (.580, .742, .813), (.600, .700, .880), (.630, .652, .907)],
    [(.655, 1.080, 0), (.660, 1.078, .20), (.690, 1.072, .42), (.767, 1.052, .611), (.830, 1.003, .685), (.870, .890, .742), (.890, .770, .788), (.900, .703, .873), (.910, .645, .899)],  # its upper edge
    [(1.030, 1.149, 0), (1.030, 1.145, .20), (1.040, 1.132, .40), (1.060, 1.103, .570), (1.110, 1.062, .630), (1.150, .930, .702), (1.170, .796, .760), (1.180, .713, .867), (1.180, .645, .896)],
    [(1.360, 1.165, 0), (1.360, 1.161, .20), (1.360, 1.147, .39), (1.380, 1.120, .545), (1.420, 1.084, .600), (1.440, .950, .670), (1.450, .822, .733), (1.460, .728, .862), (1.460, .650, .896)],
    [(1.680, 1.147, 0), (1.680, 1.143, .20), (1.680, 1.130, .38), (1.680, 1.106, .535), (1.690, 1.069, .600), (1.705, .957, .652), (1.710, .846, .702), (1.720, .748, .861), (1.730, .660, .902)],
    [(1.950, 1.102, 0), (1.950, 1.100, .20), (1.930, 1.094, .38), (1.910, 1.077, .512), (1.880, 1.040, .625), (1.910, .960, .670), (1.950, .880, .712), (1.970, .808, .845), (1.980, .695, .914)],  # the rear edge of the roof
    [(2.240, 1.043, 0), (2.240, 1.042, .20), (2.230, 1.037, .36), (2.210, 1.026, .472), (2.180, .973, .645), (2.190, .930, .735), (2.205, .896, .790), (2.215, .868, .833), (2.240, .755, .932)],
    [(2.530, .985, 0), (2.530, .984, .20), (2.520, .979, .34), (2.510, .971, .430), (2.490, .942, .600), (2.480, .921, .700), (2.470, .902, .770), (2.460, .876, .835), (2.470, .775, .944)],
    [(2.800, .932, 0), (2.800, .931, .20), (2.800, .927, .33), (2.790, .919, .402), (2.770, .902, .580), (2.750, .886, .685), (2.735, .868, .765), (2.720, .840, .840), (2.710, .762, .946)],
    [(3.070, .876, 0), (3.070, .875, .18), (3.070, .872, .31), (3.060, .867, .410), (3.030, .861, .595), (3.000, .845, .695), (2.970, .822, .775), (2.940, .785, .845), (2.900, .722, .928)],
    [(3.305, .888, 0), (3.305, .888, .16), (3.300, .886, .32), (3.290, .881, .460), (3.250, .857, .610), (3.215, .832, .705), (3.170, .789, .785), (3.125, .738, .848), (3.080, .690, .895)]]  # the lip of the tail, then over the lamp to its tip

# ---- the band round the car: heights of its rows and their plans, (across the car, x) for the nose and the tail, (x, across) for the side
LOW = [.950, .905, .845, .755, .660, .550, .370, .180, 0]  # places across the car of the columns, low on the tail
# The nose is folded, not rounded: every face of it is ruled between two lines, so it is told by the corners of those lines and nothing between them is measured. One face in the middle and one under each lamp, down to the upper edge of the openings (EDGE); a narrow face under that edge (RIM); beyond the corner the face that runs back to the wheel.
EDGE = [(-1.022, .352, 0), (-1.008, .358, .297), (-.818, .413, .687)]  # the middle, the corner under the hood's, the corner under the lamp
RIM = [(-1.010, .318, 0), (-.996, .324, .298), (-.816, .391, .681)]
MOUTH = dict(tip=(-.657, .242, .795), foot=(-.788, .146, .770))  # where the opening reaches furthest out, and the lowest corner of the bumper
FLOOR = [(-.930, .147, 0), (-.930, .147, .32), (-.788, .146, .770)]  # below the opening nothing is seen of the skin: it runs back under the blades
FLANK = [[(-.440, .578, .876), (-.310, .560, .940)], [(-.505, .494, .862), (-.320, .470, .940)], [(-.553, .410, .842), (-.330, .400, .936)], [(-.548, .366, .842), (-.330, .350, .932)], [(-.488, .247, .868), (-.332, .245, .921)], [(-.505, .192, .862), (-.332, .185, .911)], [(-.530, .143, .850), (-.332, .130, .905)]]  # rows 1 to 7 of the last two columns, up to the opening for the wheel
SIDE_Y = [0, .575, .490, .405, .320, .245, .188, .135]
SIDE_X = [-.33, -.08, .12, .30, .46, .66, .92, 1.19, 1.45, 1.72, 1.94, 2.22, 2.47, 2.70, 2.88, 2.97]  # low on the side, station by station
SIDE = [[.940, .952, .952, .942, .930, .913, .902, .897, .896, .905, .927, .948, .960, .962, .958, .948],
        [.940, .954, .954, .944, .932, .915, .903, .896, .893, .901, .930, .951, .962, .963, .959, .950],
        [.935, .950, .950, .942, .932, .917, .904, .891, .880, .882, .935, .953, .962, .963, .959, .951],
        [.930, .944, .945, .938, .930, .918, .903, .884, .864, .864, .938, .953, .961, .962, .957, .950],
        [.920, .934, .936, .930, .925, .915, .897, .872, .850, .850, .941, .951, .958, .958, .953, .946],
        [.910, .922, .925, .922, .919, .917, .917, .917, .917, .920, .936, .944, .950, .948, .944, .936],
        [.905, .915, .916, .914, .911, .908, .908, .909, .911, .914, .921, .930, .934, .932, .928, .920]]
TAIL_Y = [0, .782, .697, .600, .505, .478, .360, .225]  # 1 the lower edge of the lid, 2 the upper edge of the bumper, 4 its lower edge, 5 the edge of the black part below it
TAIL_OUT = [0, .635, .580, .480, .395, .372, .300, .205]
TAIL = [[(0, 3.300), (.20, 3.299), (.40, 3.289), (.55, 3.262), (.66, 3.222), (.755, 3.166), (.85, 3.085), (.905, 3.020), (.945, 2.965)],
        [(0, 3.318), (.20, 3.316), (.40, 3.306), (.55, 3.280), (.66, 3.242), (.755, 3.186), (.85, 3.098), (.910, 3.025), (.952, 2.965)],
        [(0, 3.328), (.20, 3.326), (.40, 3.316), (.55, 3.290), (.66, 3.252), (.755, 3.198), (.85, 3.110), (.910, 3.040), (.955, 2.970)],
        [(0, 3.305), (.20, 3.304), (.40, 3.297), (.55, 3.275), (.66, 3.242), (.755, 3.193), (.85, 3.108), (.905, 3.043), (.950, 2.970)],
        [(0, 3.435), (.20, 3.433), (.40, 3.420), (.55, 3.385), (.66, 3.335), (.755, 3.262), (.85, 3.150), (.905, 3.065), (.950, 2.980)],
        [(0, 3.385), (.20, 3.383), (.40, 3.370), (.55, 3.338), (.66, 3.292), (.755, 3.225), (.85, 3.125), (.900, 3.055), (.940, 2.980)],
        [(0, 3.290), (.20, 3.288), (.40, 3.278), (.55, 3.250), (.66, 3.212), (.755, 3.155), (.85, 3.075), (.890, 3.030), (.920, 2.980)]]


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST; END = K + COLUMNS - 1
    return {('j', 2): {0: .6, 1: 2.5, 2: 2.5, 3: 1.2}, ('j', 3): {**along(4, 10, .6), **along(10, 15, .9)}, ('j', 4): {4: 1., **along(5, 11, 1.4), 11: .7}, ('j', 6): {3: .5, 4: 1.2, **along(5, 10, 1.6), 10: 1.2, 11: .5}, ('j', 7): {**along(5, 8, .7), **along(8, 12, 1.4), 12: 1., 13: .7, 14: .4},
            ('i', 4): along(0, 3, .5), ('i', 10): along(0, 3, .8), ('i', 0): {**along(3, 7, .8)}, ('i', LAST): along(0, 8, 6),
            ('k', 3): along(0, 3, 1.), ('k', 6): {0: .3, 1: .8, **along(2, 7, 2.)}, ('r', 3): {**along(0, 6, 3.), 6: .5}, ('r', 4): {**along(0, 6, 3.), **along(K + 1, END, 1.6)}, ('r', 5): {6: 1., 7: .8, **along(COLUMNS + 4, COLUMNS + 8, 1.2), **along(K + 1, END, 2.4)}, ('r', 6): {**along(COLUMNS + 2, COLUMNS + 9, 1.8)},
            ('r', 1): along(K + 2, END, .8), ('r', 2): {**along(K + 1, END, 1.4)}}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


def line(q):
    q = np.array(q, float); f = [PchipInterpolator(q[:, 0], q[:, k]) for k in range(1, q.shape[1])]
    return lambda x: np.array([g(np.clip(x, q[0, 0], q[-1, 0])) for g in f])


def targets(c):
    """where the surface should lie at every point of the cage, left half"""
    P = np.full((c.n, 3), np.nan); P[c.top] = np.array(TOP, float); tail = [line(q) for q in TAIL]; corner = COLUMNS - 1; ease = lambda t: t * t * (3 - 2 * t); a, b, tip, foot = (np.array(q, float) for q in (EDGE, RIM, MOUTH['tip'], MOUTH['foot'])); under = np.array(FLOOR, float)
    on = lambda q, k: q[0] + (q[1] - q[0]) * np.array([(k / 3) ** 2, (k / 3) ** 2, k / 3]) if k <= 3 else q[1] + (q[2] - q[1]) * (k - 3) / 3
    for k in range(7):  # the ruled faces of the nose
        e = P[c.ring[k, 0]]; q = [e + (on(a, k) - e) * t for t in (1 / 3, 2 / 3, 1)]; low = [on(b, k) + (on(under, k) - on(b, k)) * t for t in (0, 1 / 3, 2 / 3, 1)] if k < 6 else [b[2], tip, (tip + foot) / 2, foot]; P[c.ring[k, 1:]] = q + low
    for r in range(1, ROWS): P[c.ring[7:9, r]] = FLANK[r - 1]
    for r in range(1, ROWS):
        t = min(1, (r / 4) ** .85)
        for n in range(COLUMNS):  # the tail, from the tip of the lamp to the middle
            e = P[c.ring[corner + LAST + n, 0]]; z = e[2] * (1 - t) + LOW[n] * t; w = ease(max(0, 1 - n / 5)); P[c.ring[corner + LAST + n, r]] = tail[r - 1](z)[0], TAIL_Y[r] * (1 - w) + TAIL_OUT[r] * w, z
        for i in range(1, LAST):
            k = corner + i; a, b, e = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]], P[c.ring[k, 0]]; f = max(0, 1 - i / 4) ** 2; g = max(0, 1 - (LAST - i) / 4) ** 2; P[c.ring[k, r]] = e[0] * (1 - t) + SIDE_X[i] * t, SIDE_Y[r] * (1 - f - g) + a[1] * f + b[1] * g, SIDE[r - 1][i]
    P[c.middle, 2] = 0
    return P


FAIR = .05  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c):
    """the cage whose surface goes through the targets"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    T = targets(c); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr(); D = []; I = c.I
    for q, w in [(c.top[:5, j], .6) for j in range(COLUMNS)] + [(c.top[4:, j], .6) for j in range(COLUMNS)] + [(c.top[:, j], .5) for j in range(6, COLUMNS)] + [(c.top[i], .4) for i in range(4)] + [(c.top[i, :4], .6) for i in range(4, I)] + [(c.top[i, 3:], .06) for i in range(4, I)] + [(c.ring[COLUMNS:, r], .5) for r in range(1, ROWS)] + [(c.ring[a:b, r], .6) for r in range(1, ROWS) for a, b in ((0, 4), (3, 7), (7, 11))] + [(c.ring[k], .04) for k in range(7, c.K)]: D += [(q[n:n + 4], w) for n in range(len(q) - 3)]
    i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 3; keep[c.top[:, [0, 4, 6, 7]].ravel()] = 2
    W = sp.diags(keep); C = np.stack([spsolve((A.T @ W @ A + FAIR * M.T @ M).tocsc(), A.T @ (keep * T[:, k])) for k in (0, 1)] + [np.zeros(c.n)], 1); free = np.setdiff1d(np.arange(c.n), c.middle); B = Z[:, free]; m = M[:, free]; C[free, 2] = spsolve((B.T @ W @ B + FAIR * m.T @ m).tocsc(), B.T @ (keep * T[:, 2])); return C


def surface(level=5, relief=()):
    from surface import Surface
    return Surface(sys.modules[__name__], points(cage()), relief, level)


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.2; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1))
    views = [((-5.6, 1.6, 4.4), (.6, .5, 0), 19), ((7.9, 1.7, 4.4), (1.8, .5, 0), 19), ((mid, 1.0, 12), (mid, .6, 0), 13), ((-10, 1.0, 0), (0, .55, 0), 12), ((13, 1.2, 0), (2.5, .55, 0), 12), ((1.2, 9, 3.), (1.2, .5, 0), 20)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(900, 480))
    far = np.argsort(-off)[:14]; name = {int(q): f'ring {k} {r_}' for k, l in enumerate(c.ring) for r_, q in enumerate(l)}; name.update({int(q): f'top {i} {j}' for i, r_ in enumerate(c.top) for j, q in enumerate(r_)}); print([(name[int(q)], int(off[q] * 1000)) for q in far])
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
