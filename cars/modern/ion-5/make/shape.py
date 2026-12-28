"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The numbers were read from photographs of the car (addresses in about.json) whose cameras were solved for: notes.md says how well.
The faces of this car are pressed plates between straight folds. So a row of the cage lies ON every fold (the hood's edge, the V under the lamps, the crease of the shoulder, the ledges of the tail) and is drawn sharp there; between the folds there is nothing but a slow crown.
points() asks the surface, not the cage, to go through the places: the cage is solved for (least squares) and drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator, RectBivariateSpline

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 3.000
RADIUS, TYRE = .3625, dict(F=.235, R=.235)  # 235/55 R19: .3706 free, a little less under load
HALF = dict(F=.819, R=.8235)  # half the tracks with the 19 inch wheels (1638, 1647)
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 26, 8, 8
LAST = STATIONS - 1
RIM = .512  # radius of the outer edge of the cladding round the wheels
ROUND = {'F': (.008, .374), 'R': (3.000, .374)}  # its middle: the openings are drawn round a point a little over the axle


def on_arch(h, y, side):
    """the place across the wheel (x) where the outer edge of the cladding is y high; side -1 before the wheel, 1 behind it"""
    x, y0 = ROUND[h]; return x + side * np.sqrt(max(RIM ** 2 - (y - y0) ** 2, 0))


# ---- the top: stations from the front edge of the hood to the edge of the lid; for each the places of four lines that mean something, the ones between are arched over them
MIDDLE = [(-.736, .769), (-.720, .815), (-.665, .860), (-.545, .903), (-.365, .950), (-.170, .993), (.020, 1.031), (.149, 1.059),
          (.420, 1.181), (.700, 1.300), (.970, 1.405), (1.215, 1.479), (1.450, 1.533), (1.750, 1.574), (2.050, 1.585), (2.350, 1.577), (2.620, 1.558), (2.860, 1.533), (3.050, 1.508), (3.200, 1.486),
          (3.232, 1.425), (3.340, 1.318), (3.465, 1.231), (3.600, 1.142), (3.700, 1.071), (3.758, 1.017)]
EDGE = [(-.703, .780, .553), (-.668, .797, .582), (-.600, .830, .612), (-.500, .872, .638), (-.345, .932, .668), (-.160, .983, .706), (.080, 1.026, .757), (.420, 1.056, .784),  # the ridge of the hood, from the lamp back to the foot of the pillar
        (.660, 1.196, .727), (.860, 1.316, .675), (1.050, 1.420, .626), (1.250, 1.484, .602), (1.460, 1.514, .593), (1.750, 1.531, .587), (2.050, 1.533, .583), (2.340, 1.520, .582), (2.590, 1.496, .587), (2.780, 1.462, .610), (2.880, 1.420, .646), (2.945, 1.370, .674),  # the pillar and the edge of the roof
        (3.030, 1.323, .684), (3.130, 1.270, .696), (3.250, 1.204, .710), (3.375, 1.134, .723), (3.480, 1.067, .732), (3.602, 1.013, .672)]  # the gap round the hatch
BELT = [(-.532, .796, .800), (-.462, .829, .806), (-.370, .860, .813), (-.270, .893, .822), (-.150, .926, .835), (-.010, .955, .850), (.170, .980, .858), (.440, 1.015, .840),  # half way down the flank of the hood
        (.620, 1.042, .830), (.800, 1.054, .834), (1.000, 1.062, .837), (1.220, 1.071, .838), (1.450, 1.081, .836), (1.720, 1.092, .833), (2.000, 1.102, .830), (2.280, 1.112, .826), (2.530, 1.121, .820), (2.730, 1.128, .812), (2.860, 1.132, .803), (2.970, 1.130, .794),  # the foot of the windows
        (3.070, 1.123, .787), (3.160, 1.111, .780), (3.260, 1.094, .772), (3.365, 1.073, .762), (3.465, 1.046, .752), (3.580, 1.011, .705)]
CREASE = [(-.238, None, .925), (-.200, None, .927), (-.150, None, .929), (-.090, None, .930), (-.010, None, .931), (.090, None, .932), (.200, .869, .930), (.330, .868, .920),  # along the cladding over the front wheel, then the crease of the shoulder
          (.480, .869, .904), (.660, .877, .901), (.880, .889, .903), (1.120, .904, .9045), (1.370, .921, .9045), (1.660, .942, .903), (1.950, .960, .899), (2.230, .976, .893), (2.480, .990, .884), (2.680, 1.000, .874), (2.820, 1.007, .864), (2.940, 1.011, .853),
          (3.040, 1.014, .843), (3.130, 1.016, .832), (3.230, 1.017, .818), (3.335, 1.017, .799), (3.440, 1.015, .774), (3.555, 1.008, .737)]
FRONT = [(-.736, .769, 0), (-.733, .769, .20), (-.722, .774, .40), EDGE[0], (-.638, .787, .70), BELT[0], (-.382, .810, .880), (-.264, .814, .917)]
REAR = [(3.758, 1.017, 0), (3.737, 1.017, .30), (3.667, 1.015, .55), EDGE[-1], (3.591, 1.012, .689), BELT[-1], (3.568, 1.0095, .7215), (3.555, 1.008, .737)]
OVER = [(3.200, 1.486, 0), (3.187, 1.482, .20), (3.125, 1.471, .40), EDGE[19]]  # the edge over the rear window
UNDER = [(3.232, 1.425, 0), (3.222, 1.424, .20), (3.172, 1.418, .41), EDGE[20]]

# ---- the band round the car, from its middle to the cladding of the wheel: (x, y, z), eight places in each row
NOSE = [[(-.782, .677, 0), (-.774, .678, .20), (-.747, .682, .40), (-.708, .687, .553), (-.662, .697, .70), (-.575, .711, .800), (-.445, .732, .864), (None, .740, .918)],  # 1 the foot of the lamps
        [(-.829, .599, 0), (-.818, .614, .20), (-.791, .630, .40), (-.758, .643, .553), (-.703, .660, .70), (-.612, .685, .808), (-.500, .701, .876), (None, .660, .920)],  # 2 the V: the bright piece under the lamps ends in a fold here
        [(-.819, .545, 0), (-.811, .549, .20), (-.791, .555, .40), (-.757, .561, .553), (-.697, .568, .69), (-.612, .574, .800), (-.525, .578, .872), (None, .570, .916)],  # 3 the face of the bumper
        [(-.811, .458, 0), (-.805, .460, .20), (-.788, .463, .40), (-.753, .466, .553), (-.693, .467, .69), (-.612, .467, .796), (-.545, .465, .862), (None, .460, .909)],  # 4 where the cladding begins
        [(-.803, .392, 0), (-.798, .392, .20), (-.780, .392, .40), (-.743, .392, .553), (-.680, .391, .69), (-.600, .389, .803), (-.546, .387, .860), (None, .380, .903)],  # 5 the black step
        [(-.830, .300, 0), (-.825, .300, .20), (-.806, .300, .40), (-.767, .300, .553), (-.700, .300, .68), (-.605, .300, .800), (-.525, .300, .872), (-.430, .300, .916)],  # 6 the lip
        [(-.826, .236, 0), (-.821, .234, .20), (-.797, .228, .39), (-.745, .220, .54), (-.660, .213, .665), (-.572, .209, .775), (-.495, .207, .850), (-.420, .205, .893)]]  # 7 its lower edge
TAIL = [[(3.514, .917, .780), (3.543, .917, .778), (3.573, .917, .769), (3.606, .916, .726), (3.647, .914, .620), (3.664, .914, .565), (3.735, .910, .30), (3.762, .906, 0)],  # 1 the foot of the lamps
        [(3.502, .892, .797), (3.537, .892, .794), (3.575, .8915, .786), (3.614, .889, .740), (3.672, .885, .620), (3.692, .884, .570), (3.766, .871, .30), (3.791, .859, 0)],  # 2 the bright piece under them ends in a fold
        [(3.446, .780, .850), (3.522, .778, .835), (3.582, .776, .808), (3.638, .780, .712), (3.674, .783, .622), (3.694, .785, .570), (3.771, .782, .30), (3.797, .780, 0)],  # 3 the plate of the hatch
        [(None, .693, .889), (3.490, .676, .861), (3.557, .664, .828), (3.622, .673, .730), (3.669, .681, .630), (3.693, .686, .568), (3.771, .690, .30), (3.799, .692, 0)],  # 4 the ledge: the plate ends here
        [(None, .620, .887), (3.500, .620, .866), (3.566, .639, .817), (3.615, .642, .730), (3.650, .645, .630), (3.673, .648, .565), (3.739, .650, .30), (3.766, .650, 0)],  # 5 under it the cladding lies deeper
        [(None, .520, .881), (3.545, .518, .852), (3.602, .517, .812), (3.664, .515, .758), (3.713, .516, .640), (3.738, .518, .510), (3.768, .524, .29), (3.781, .529, 0)],  # 6 and comes out again to its lower fold
        [(3.440, .255, .858), (3.505, .262, .843), (3.572, .275, .812), (3.628, .295, .755), (3.660, .308, .640), (3.680, .316, .510), (3.705, .330, .29), (3.715, .335, 0)]]  # 7 the lower edge
SIDE_Y = [0, .800, .720, .630, .530, .420, .320, .222]
SIDE_X = [-.50, -.24, 0, .30, .54, 1.10, 1.69, 2.30, 2.80, 3.10, 3.40, 3.56]
HIGH = [.98, .93, .88]  # and higher up, under the crease
SIDE = [[.870, .922, .928, .912, .895, .904, .902, .890, .874, .849, .797, .742],  # how far out the side is, at these heights and the places along the car of SIDE_X, with the fold of the doors filled in (panels.py cuts it)
        [.872, .923, .930, .917, .895, .904, .902, .900, .892, .874, .820, .755],
        [.876, .925, .933, .922, .897, .905, .908, .909, .910, .897, .841, .775],
        [.882, .927, .937, .927, .911, .911, .914, .919, .925, .913, .864, .802],
        [.890, .934, .941, .934, .922, .916, .918, .927, .936, .930, .888, .835],
        [.895, .934, .942, .938, .929, .920, .920, .931, .940, .936, .899, .860],
        [.900, .930, .942, .940, .932, .922, .922, .932, .942, .938, .898, .860],
        [.895, .925, .941, .940, .932, .924, .924, .933, .942, .938, .893, .856],
        [.885, .917, .934, .930, .912, .903, .903, .909, .926, .926, .887, .845],
        [.870, .895, .902, .892, .880, .878, .878, .878, .886, .888, .862, .815]]


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}; K = COLUMNS - 1 + LAST
    return {('j', 3): {**along(0, 6, 1.1), 6: .8, 7: .3, **along(8, 11, .6), **along(11, 17, .9), 17: .6, 18: .3, 20: 1.2, **along(21, 25, 2.5)}, ('j', 5): {8: .5, **along(9, 17, .9), 17: .6, 18: .3},
            ('j', 7): {7: .3, 8: 1., **along(9, 23, 2.6), 24: 2.6},
            ('i', 0): {**along(0, 5, 3.), 5: 1.6, 6: .5}, ('i', 7): along(0, 3, 1.), ('i', 19): {0: 3.5, 1: 3.5, 2: 3., 3: .4}, ('i', 20): {0: 1.2, 1: 1.2, 2: 1., 3: 0}, ('i', LAST): along(0, 7, 4.),
            ('r', 1): {**along(0, 6, 1.5), **along(K + 2, K + 7, 2.)}, ('r', 2): {**along(0, 5, 3.5), 5: 2.5, 6: 1., K: 2., **along(K + 1, K + 7, 3.5)}, ('r', 4): {K: 1., K + 1: 2.5, **along(K + 2, K + 7, 4.)}, ('r', 5): {**along(0, 5, 1.5), 5: 1., **along(K + 2, K + 7, 2.)}, ('r', 6): {**along(0, 6, 1.2), K + 1: 1., **along(K + 2, K + 7, 3.)},
            ('k', K): {0: 3.}, ('k', K + 2): {0: 0., 1: 2.5, 2: 3.5, 3: 3.5, 4: 2.}, ('k', K + 3): {4: 1., 5: 2.5, 6: 2.5}}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


SIDES = RectBivariateSpline(SIDE_X, [*SIDE_Y[:0:-1], *HIGH[::-1]], np.array(SIDE)[::-1].T, kx=3, ky=3, s=6e-4)
def side(x, y): return float(SIDES(np.clip(x, SIDE_X[0], SIDE_X[-1]), np.clip(y, SIDE_Y[-1], HIGH[0]))[0, 0])


def targets(c):
    """where the surface should lie at every point of the cage, left half"""
    P = np.full((c.n, 3), np.nan); corner = COLUMNS - 1
    for i in range(STATIONS):
        m, e, b, (xc, yc, zc) = np.array([*MIDDLE[i], 0]), np.array(EDGE[i]), np.array(BELT[i]), CREASE[i]; yc = yc or ROUND['F'][1] + np.sqrt(RIM ** 2 - (xc - ROUND['F'][0]) ** 2); k = np.array([xc, yc, zc]); row = np.zeros((8, 3)); row[[0, 3, 5, 7]] = m, e, b, k
        for j, t in ((1, .35), (2, .69)) if i < 21 else ((1, .45), (2, .86)):  # behind, the glass stays flat almost to its edge
            row[j] = m[0] + (e[0] - m[0]) * t ** 2.2, m[1] + (e[1] - m[1]) * t ** 2.3, e[2] * t  # an arch over the middle: flat there, falling faster towards its edge
        out = np.interp(i, [0, 3, 6, 8, 10, 16, 18, 21, 24, 25], [.004, .008, .010, .006, .012, .012, .008, .005, .002, 0]); d = b - e; n = np.array([0, -d[2], d[1]]) * -1; row[4] = (e + b) / 2 + n / (np.linalg.norm(n) + 1e-9) * out
        d = k - b; n = np.array([0, d[2], -d[1]]); row[6] = (b + k) / 2 + n / (np.linalg.norm(n) + 1e-9) * np.interp(i, [0, 3, 7, 9, 13, 18, 22, 25], [.004, .008, .008, .007, .0055, .006, .004, 0])
        P[c.top[i]] = {0: FRONT, LAST: REAR}.get(i, row)
        if i in (19, 20): P[c.top[i, :4]] = (OVER, UNDER)[i - 19]
    for r in range(1, ROWS):
        for k in range(COLUMNS): x, y, z = NOSE[r - 1][k]; P[c.ring[k, r]] = on_arch('F', y, -1) if x is None else x, y, z
        for n in range(COLUMNS): x, y, z = TAIL[r - 1][n]; P[c.ring[corner + LAST + n, r]] = on_arch('R', y, 1) if x is None else x, y, z
        for a, n, d in ((corner, corner - 1, (0, .026, .018, .020, .020, .028, .060, 0)), (corner + LAST, corner + LAST + 1, (0, .004, .010, .022, .024, .024, .012, 0))): p, q = P[c.ring[a, r]], P[c.ring[n, r]]; P[c.ring[a, r]] = p + (q - p) * min(.6, d[r] / abs(q[0] - p[0]))  # the skin of the side reaches a little past the line where the bumper begins, so that the line lies on both charts
        for i in range(1, LAST):
            a, b, e = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]], P[c.top[i, 7]]; u = i / LAST; t = min(1, (r / 3.2) ** .9); x = e[0] * (1 - t) + (a[0] + (b[0] - a[0]) * u) * t
            y = e[1] + (SIDE_Y[3] - e[1]) * r / 3 if r < 4 else SIDE_Y[r]; f, g = max(0, 1 - i / 7) ** 2, max(0, 1 - (LAST - i) / 9) ** 2; y = y * (1 - f - g) + a[1] * f + b[1] * g; P[c.ring[corner + i, r]] = x, y, side(x, y)
    P[c.middle, 2] = 0
    return P


FAIR = .03  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c):
    """the cage whose surface goes through the targets"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    T = targets(c); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr(); K = c.K - COLUMNS
    rows = [(c.top[a:b, j], .6) for j in range(COLUMNS) for a, b in ((0, 8), (7, 20), (20, STATIONS))] + [(c.top[i, a:b], w) for i in range(STATIONS) for a, b, w in ((0, 4, .6), (3, 8, .3 if i < 8 else .05))] + [(c.ring[a:b, r], w) for r in range(1, ROWS) for a, b, w in ((0, 8, .6), (7, K + 1, 1.), (K + 2, c.K, .4))] + [(c.ring[k, 1:], .3 if 8 < k < K else .02) for k in range(c.K)]
    D = [(q[n:n + 4], w) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 6; keep[c.top[:, 0]] = 4; keep[c.top[:, 3]] = 3; keep[c.top[1:, 5]] = 2; keep[c.top[1:, 7]] = 4; keep[c.ring[:8, 1:].ravel()] = 3; keep[c.ring[K:, 1:].ravel()] = 4
    W = sp.diags(keep); C = np.stack([spsolve((B.T @ W @ B + FAIR * M.T @ M).tocsc(), B.T @ (keep * T[:, k])) for k, B in ((0, A), (1, A))] + [np.zeros(c.n)], 1); free = np.setdiff1d(np.arange(c.n), c.middle); B = Z[:, free]; m = M[:, free]; C[free, 2] = spsolve((B.T @ W @ B + FAIR * m.T @ m).tocsc(), B.T @ (keep * T[:, 2])); return C


def surface(level=5, relief=()):
    from surface import Surface
    return Surface(sys.modules[__name__], points(cage()), relief, level)


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.48; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1))
    views = [((-5.2, 1.5, 4.2), (1.0, .68, 0), 22), ((8.4, 1.6, 4.2), (2.0, .68, 0), 22), ((mid, .9, 13), (mid, .76, 0), 13.5), ((-9, 1.0, 0), (0, .78, 0), 12.5), ((13, 1.1, 0), (3, .78, 0), 12.5), ((mid, 13, .01), (mid, 0, 0), 15)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(900, 480))
    far = np.argsort(-off)[:14]; name = {int(q): f'ring {k} {r_}' for k, l in enumerate(c.ring) for r_, q in enumerate(l)}; name.update({int(q): f'top {i} {j}' for i, r_ in enumerate(c.top) for j, q in enumerate(r_)}); print([(name[int(q)], int(off[q] * 1000)) for q in far])
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
