"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The lines below were read from the maker's own drawings of the body (addresses in about.json): each is a line one can see on the car.
points() asks the surface, not the cage, to go through them: the cage is solved for (least squares) and drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 2.851
RADIUS, TYRE = .327, dict(F=.225, R=.255)  # 225/45 R18 in front, 255/40 R18 behind: .3298 and .3306 free, a little less under load
HALF = dict(F=.7915, R=.7835)  # half the tracks with these wheels
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8
LAST = STATIONS - 1

# ---- lines along the car. MIDDLE (x, y); the others (x, y, z)
MIDDLE = [(-.757, .728), (-.699, .762), (-.652, .797), (-.597, .826), (-.515, .861), (-.438, .886), (-.344, .909), (-.241, .928), (-.130, .946), (-.019, .961), (.110, .973), (.238, .982), (.366, .988), (.495, .992), (.605, .995),
          (.638, 1.011), (.880, 1.158), (1.094, 1.277), (1.182, 1.321), (1.234, 1.344), (1.300, 1.368), (1.394, 1.393), (1.522, 1.415), (1.693, 1.430), (1.908, 1.4395), (2.036, 1.440), (2.207, 1.4345), (2.378, 1.421), (2.550, 1.399), (2.704, 1.368), (2.747, 1.357),
          (2.892, 1.309), (3.063, 1.241), (3.235, 1.162), (3.320, 1.121), (3.400, 1.086), (3.534, 1.070), (3.646, 1.054), (3.731, 1.044), (3.817, 1.043)]
RAIL = [(.745, .985, .712), (.95, 1.118, .672), (1.231, 1.293, .600), (1.295, 1.324, .588), (1.437, 1.364, .569), (1.522, 1.379, .559), (1.693, 1.397, .546), (1.908, 1.407, .542), (2.207, 1.405, .542), (2.336, 1.396, .543), (2.464, 1.379, .548),
        (2.635, 1.343, .562), (2.747, 1.311, .574), (2.892, 1.263, .594), (3.063, 1.193, .614), (3.235, 1.113, .624), (3.330, 1.078, .618), (3.500, 1.060, .590), (3.650, 1.046, .540), (3.772, 1.032, .480)]
SHUT = [(-.447, .753, .752), (-.37, .788, .771), (-.318, .809, .776), (-.19, .839, .783), (-.019, .874, .787), (.152, .898, .788), (.324, .914, .787), (.495, .928, .779), (.60, .930, .774)]  # between hood and fender
BELT = [(.60, .930, .774), (.80, .926, .780), (1.009, .933, .792), (1.351, .948, .802), (1.693, .965, .806), (2.036, .979, .804), (2.378, .992, .790), (2.638, .998, .777), (2.80, 1.003, .764), (2.95, 1.022, .735), (3.10, 1.034, .722), (3.30, 1.026, .716), (3.45, 1.018, .706), (3.60, 1.008, .690), (3.642, 1.003, .690)]
UPPER = [(1.6, .930, .846), (2.122, .942, .838), (2.55, .954, .818), (2.892, .964, .794), (3.149, .969, .775), (3.346, .972, .755), (3.50, .974, .745), (3.55, .974, .742)]  # the upper of the two lines over the rear wheel
CREASE = [(-.28, .735, .855), (-.20, .748, .868), (-.05, .768, .876), (.118, .787, .876), (.238, .798, .872), (.409, .815, .868), (.58, .834, .866), (.80, .851, .866), (.923, .860, .866), (1.094, .876, .866), (1.265, .886, .866), (1.437, .892, .866), (1.70, .893, .867), (1.993, .889, .867),
          (2.378, .891, .859), (2.635, .902, .846), (2.887, .908, .828), (3.136, .912, .808), (3.392, .916, .776)]
FRONT = [(-.757, .7385, 0), (-.748, .7440, .15), (-.727, .7570, .285), (-.697, .7010, .440), (-.612, .725, .600), (-.447, .751, .752), (-.372, .750, .815), (-.28, .735, .855)]  # where the hood ends: over the grille, then along the lamp to its tip
REAR = [(3.817, 1.043, 0), (3.813, 1.042, .17), (3.798, 1.039, .34), (3.766, 1.032, .48), (3.705, 1.019, .60), (3.632, 1.002, .690), (3.545, .976, .744), (3.392, .916, .776)]  # the edge of the lid, on to the tip of the lamp
AT = dict(middle=[None, -.62, -.44, -.24, 0, .25, .45, .605, .85, 1.12, 1.33, 1.64, 1.98, 2.30, 2.58, 2.79, 3.01, 3.22, 3.40, 3.57, 3.71, None],
          rail=[None] * 7 + [.745, .965, 1.225, 1.41, 1.67, 1.98, 2.28, 2.53, 2.75, 2.95, 3.14, 3.31, 3.49, 3.64, None],
          belt=[None, -.33, -.18, -.01, .19, .41, .60, .775, .99, 1.235, 1.45, 1.70, 1.97, 2.23, 2.47, 2.68, 2.87, 3.04, 3.20, 3.36, 3.50, None],
          crease=[None, -.17, -.05, .09, .25, .45, .63, .80, 1.01, 1.24, 1.46, 1.70, 1.96, 2.22, 2.45, 2.66, 2.85, 3.00, 3.12, 3.22, 3.31, None])
ACROSS = {1: (.2, .4, .6, .8), 2: (.2, .4, .6, .8), 3: (.2, .4, .6, .8), 4: (.21, .42, .625, .815), 5: (.235, .47, .69, .855), 6: (.27, .54, .80, .905)}  # where the lines between lie on the hood, as shares of its half width

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .672, .604, .540, .470, .385, .295, .212]
NOSE = [[(0, -.770), (.20, -.768), (.33, -.752), (.445, -.708), (.55, -.652), (.652, -.578), (.735, -.482), (.795, -.398), (.845, -.310), (.870, -.240)],
        [(0, -.781), (.20, -.778), (.33, -.762), (.445, -.720), (.55, -.672), (.652, -.603), (.735, -.532), (.80, -.462), (.850, -.385), (.880, -.290)],
        [(0, -.789), (.20, -.787), (.33, -.776), (.445, -.750), (.55, -.708), (.652, -.644), (.735, -.576), (.80, -.510), (.855, -.425), (.890, -.320)],
        [(0, -.800), (.20, -.798), (.33, -.791), (.445, -.776), (.55, -.740), (.652, -.682), (.735, -.614), (.80, -.548), (.862, -.450), (.898, -.340)],
        [(0, -.797), (.20, -.796), (.33, -.791), (.445, -.778), (.55, -.744), (.652, -.690), (.735, -.624), (.80, -.556), (.862, -.460), (.898, -.345)],
        [(0, -.789), (.20, -.789), (.33, -.786), (.445, -.775), (.55, -.742), (.652, -.688), (.735, -.620), (.80, -.552), (.858, -.460), (.890, -.345)],
        [(0, -.768), (.20, -.768), (.33, -.764), (.445, -.750), (.55, -.716), (.652, -.660), (.735, -.592), (.80, -.522), (.850, -.440), (.876, -.345)]]
LOW = dict(F=[0, .165, .325, .470, .600, .715, .806, .866], R=[.850, .700, .600, .485, .365, .240, .120, 0])  # places across the car of the columns, low on the nose and on the tail
SIDE_Y = [0, .828, .752, .655, .540, .415, .290, .172]
SIDE_IN = [0, .008, .001, 0, .003, .012, .026, .036]  # how far the side stands back from the plan below
SIDE = [[-.45, -.30, -.205, 0, .40, .90, 1.9, 2.4, 2.75, 2.97, 3.136, 3.22, 3.386, 3.50], [.870, .899, .9075, .9095, .904, .899, .899, .903, .9085, .9085, .904, .899, .875, .853]]
TAIL_Y = [0, .998, .900, .775, .648, .598, .420, .272]
TAIL = [[(0, 3.846), (.20, 3.842), (.36, 3.824), (.50, 3.785), (.61, 3.725), (.69, 3.652), (.750, 3.560), (.784, 3.475), (.80, 3.40)],
        [(0, 3.832), (.20, 3.828), (.36, 3.812), (.50, 3.778), (.61, 3.725), (.69, 3.665), (.765, 3.570), (.805, 3.44), (.825, 3.35)],
        [(0, 3.812), (.20, 3.809), (.36, 3.798), (.50, 3.774), (.61, 3.732), (.69, 3.678), (.785, 3.575), (.830, 3.450), (.850, 3.35)],
        [(0, 3.830), (.20, 3.828), (.36, 3.820), (.50, 3.798), (.61, 3.756), (.70, 3.694), (.780, 3.605), (.815, 3.540), (.848, 3.440), (.870, 3.35)],
        [(0, 3.890), (.20, 3.887), (.322, 3.880), (.448, 3.864), (.548, 3.836), (.624, 3.802), (.708, 3.742), (.775, 3.664), (.835, 3.520), (.868, 3.38)],
        [(0, 3.903), (.20, 3.900), (.322, 3.894), (.448, 3.882), (.548, 3.857), (.624, 3.825), (.708, 3.768), (.775, 3.695), (.830, 3.560), (.872, 3.39)],
        [(0, 3.835), (.20, 3.835), (.322, 3.832), (.448, 3.822), (.548, 3.800), (.624, 3.770), (.708, 3.715), (.775, 3.642), (.825, 3.520), (.862, 3.39)]]


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {**along(7, 10, .7), **along(10, 15, .55), **along(15, 18, .5)}, ('j', 5): {7: .8, **along(8, 15, 1.3), 15: .8, 16: .3},
            ('j', 6): {**along(13, 20, .7)}, ('j', 7): {4: .4, 5: .8, **along(6, 12, 1.1), **along(12, 20, .8), 20: .6},
            ('i', 0): along(0, 7, .8), ('i', 7): along(0, 3, 1.), ('i', LAST): along(0, 7, 1.4),
            ('r', 4): along(K - 1, K + 7, 1.), ('r', 5): along(K - 1, K + 7, .5)}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


def line(q):
    q = np.array(q, float); f = [PchipInterpolator(q[:, 0], q[:, k]) for k in range(1, q.shape[1])]
    return lambda x: np.array([g(np.clip(x, q[0, 0], q[-1, 0])) for g in f])


def targets(c):
    """where the surface should lie at every point of the cage, left half"""
    mid, rail, belt, upper, crease, shut = map(line, (MIDDLE, RAIL, BELT, UPPER, CREASE, SHUT)); P = np.full((c.n, 3), np.nan); put = lambda i, j, p: P.__setitem__(c.top[i, j], p)
    for j in range(COLUMNS): put(0, j, FRONT[j]); put(LAST, j, REAR[j])
    for i in range(1, LAST):
        xm, xb, xc = AT['middle'][i], AT['belt'][i], AT['crease'][i]; ym = mid(xm)[0]; put(i, 0, (xm, ym, 0)); yc, zc = crease(xc); put(i, 7, (xc, yc, zc))
        if i <= 6:  # the hood: a flat arch across, that falls faster towards the fender
            ys, zs = shut(xb); put(i, 5, (xb, ys, zs))
            for j, t in enumerate(ACROSS[i], 1): x = xm + (xb - xm) * t ** 2.2; yk, zk = shut(x) if x > -.447 else (mid(x)[0] - .131, .752); top = mid(x)[0]; put(i, j, (x, top - (top - yk) * (t * zs / zk) ** 2.4, t * zs))
            put(i, 6, ((xb + xc) / 2, (ys + yc) / 2 + .013, (zs + zc) / 2 + .010))
        else:
            xr = AT['rail'][i]; yr, zr = rail(xr); yb, zb = belt(xb); put(i, 3, (xr, yr, zr)); put(i, 5, (xb, yb, zb))
            for j, t in ((1, .34), (2, .68)): put(i, j, (xm + (xr - xm) * t ** 2.2, ym + (yr - ym) * t ** 2.3, zr * t))
            bow = np.interp(i, [7, 9, 12, 15, 17, 19], [.004, .014, .020, .018, .016, .012]); put(i, 4, ((xr + xb) / 2, (yr + yb) / 2 + bow * .55, (zr + zb) / 2 + bow))
            a = np.array([(xb + xc) / 2, (yb + yc) / 2 + .006, (zb + zc) / 2 + .008]); w = np.clip((i - 11) / 3, 0, 1); xu = (xb + xc) / 2; put(i, 6, a * (1 - w) + np.array([xu, *upper(xu)]) * w)
    front = [line([(z, x) for z, x in q]) for q in NOSE]; tail = [line([(z, x) for z, x in q]) for q in TAIL]; corner = COLUMNS - 1; side = line(list(zip(*SIDE)))
    for r in range(1, ROWS):
        t = min(1, (r / 3.2) ** .9)
        for k in range(COLUMNS):  # the nose: from the edge of the hood to the opening for the wheel
            e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['F'][k] * t; y = NOSE_Y[r]
            if k > 4: w = (k - 4) / 3; y = y * (1 - w) + (SIDE_Y[r] - (.735 + .02 - SIDE_Y[r]) * 0) * w if r > 2 else [None, .690, .640][r] * w + y * (1 - w)
            P[c.ring[k, r]] = front[r - 1](z)[0], y, z
        for n in range(COLUMNS):  # the tail, from the tip of the lamp to the middle
            k = corner + LAST + n; e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['R'][n] * t; w = max(0, 1 - n / 3); y = TAIL_Y[r]
            if r < 3: y = [None, .860, .800][r] * w ** 1.0 + y * (1 - w)
            elif r == 3: y = .735 * w + y * (1 - w)
            P[c.ring[k, r]] = (tail[r - 1](z)[0], y, z) if n else (*[(3.475, .862), (3.568, .795), (3.575, .725), (3.548, .648), (3.532, .598), (3.50, .42), (3.47, .272)][r - 1], [.784, .765, .785, .813, .835, .846, .845][r - 1])  # the first of them goes round the end of the lamp
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]]; low = a[0] + (b[0] - a[0]) * u; x = AT['crease'][i] * (1 - t) + low * t
            f = max(0, 1 - i / 2.5) ** 2; g = max(0, 1 - (LAST - i) / 3.5) ** 2; y0 = SIDE_Y[r]; y1 = crease(AT['crease'][i])[0]; y = min(y0, y1 - .055 * r) if r < 3 else y0; y = y * (1 - f - g) + a[1] * f + b[1] * g
            z = side(x)[0] - SIDE_IN[r]; P[c.ring[k, r]] = x, y, z
    P[c.middle, 2] = 0
    return P


FAIR = .045  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c):
    """the cage whose surface goes through the targets"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    T = targets(c); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr()
    rows = [(c.top[:, j], .6) for j in range(COLUMNS)] + [(c.top[i], .6) for i in range(7)] + [(c.top[i, :4], .6) for i in range(7, STATIONS)] + [(c.top[i, 2:], .12) for i in range(7, STATIONS)] + [(c.ring[:, r], 1.) for r in range(1, ROWS)] + [(c.ring[k], .4 if k < c.K - COLUMNS - 1 else .1) for k in range(c.K)]
    D = [(q[n:n + 4], w) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 6; keep[c.top[:, 0]] = 4; keep[c.top[7:, 3]] = 3; keep[c.top[1:, 5]] = 3; keep[c.top[1:, 7]] = 3
    W = sp.diags(keep); C = np.stack([spsolve((B.T @ W @ B + FAIR * M.T @ M).tocsc(), B.T @ (keep * T[:, k])) for k, B in ((0, A), (1, A))] + [np.zeros(c.n)], 1); free = np.setdiff1d(np.arange(c.n), c.middle); B = Z[:, free]; m = M[:, free]; C[free, 2] = spsolve((B.T @ W @ B + FAIR * m.T @ m).tocsc(), B.T @ (keep * T[:, 2])); return C


def surface(level=5, relief=()):
    from surface import Surface
    return Surface(sys.modules[__name__], points(cage()), relief, level)


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.55; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1))
    views = [((-4.6, 1.45, 3.6), (1.0, .66, 0), 23), ((7.9, 1.6, 3.6), (2.1, .66, 0), 23), ((mid, .9, 13), (mid, .72, 0), 13), ((-9, 1.0, 0), (0, .72, 0), 12), ((13, 1.1, 0), (3, .74, 0), 12), ((mid, 13, .01), (mid, 0, 0), 14)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(900, 480))
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
