"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The lines below were read from photographs whose cameras were solved for (addresses in about.json): each is a line one can see on the car.
points() asks the surface, not the cage, to go through them: the cage is solved for (least squares) and drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 2.850
RADIUS, TYRE = .329, dict(F=.215, R=.215)  # 215/55 R17, read on the side of the tyre in a photograph: .334 free, a little less under load
HALF = dict(F=.8115, R=.815)  # half the tracks with these wheels
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8
LAST = STATIONS - 1

# ---- lines along the car. MIDDLE (x, y); the others (x, y, z)
MIDDLE = [(-.912, .689), (-.893, .707), (-.861, .732), (-.80, .775), (-.70, .823), (-.55, .872), (-.35, .920), (-.15, .953), (.05, .975), (.22, .988), (.32, .996),
          (.36, 1.010), (.60, 1.143), (.85, 1.275), (1.00, 1.345), (1.08, 1.370), (1.20, 1.396), (1.41, 1.424), (1.69, 1.441), (1.90, 1.442), (2.10, 1.434), (2.30, 1.418), (2.52, 1.388), (2.62, 1.369),
          (2.80, 1.327), (3.07, 1.252), (3.343, 1.164), (3.50, 1.108), (3.60, 1.068), (3.72, 1.041), (3.80, 1.036), (3.866, 1.040)]
RAIL = [(.500, .995, .700), (.60, 1.022, .688), (.70, 1.065, .674), (.80, 1.115, .655), (.95, 1.195, .625), (1.09, 1.270, .598), (1.212, 1.343, .574), (1.35, 1.374, .571), (1.53, 1.394, .566), (1.80, 1.404, .559), (2.02, 1.400, .549), (2.33, 1.380, .536), (2.56, 1.350, .526),
        (2.762, 1.305, .522), (2.95, 1.215, .545), (3.10, 1.163, .562), (3.25, 1.120, .580), (3.426, 1.076, .597), (3.55, 1.051, .585), (3.68, 1.033, .545), (3.76, 1.024, .50)]
SHUT = [(-.50, .764, .757), (-.30, .819, .774), (-.199, .837, .803), (-.064, .859, .797), (.086, .876, .790), (.247, .889, .784), (.391, .899, .779)]  # between hood and fender
BELT = [(.391, .902, .779), (.576, .948, .785), (1.016, .974, .782), (1.501, .998, .778), (1.706, 1.010, .776), (2.219, 1.030, .757), (2.673, 1.036, .738), (2.94, 1.053, .714), (3.08, 1.062, .698), (3.20, 1.060, .690), (3.33, 1.048, .680), (3.45, 1.028, .672), (3.55, .995, .680), (3.645, .941, .700)]
UPPER = [(1.6, .940, .838), (2.122, .962, .830), (2.55, .972, .817), (2.90, .984, .792), (3.15, .986, .764), (3.35, .977, .744), (3.50, .958, .735), (3.60, .937, .729)]  # half way between the shoulder and the crease
CREASE = [(-.199, .837, .803), (-.10, .849, .824), (0., .848, .855), (.15, .845, .876), (.40, .848, .876), (.66, .855, .870), (1.0, .865, .866), (1.4, .872, .865), (1.8, .880, .864), (2.2, .888, .864), (2.6, .897, .866), (2.85, .902, .862), (3.10, .905, .845), (3.30, .906, .815), (3.47, .905, .785)]
FRONT = [(-.912, .689, 0), (-.910, .688, .15), (-.892, .692, .30), (-.841, .696, .475), (-.715, .716, .635), (-.50, .764, .757), (-.35, .806, .768), (-.199, .837, .803)]  # where the hood ends: over the grille, then along the lamp to its tip
REAR = [(3.866, 1.040, 0), (3.862, 1.040, .17), (3.845, 1.034, .34), (3.800, 1.012, .48), (3.728, .972, .60), (3.645, .941, .70), (3.575, .925, .748), (3.47, .905, .785)]  # the edge of the lid, on to the tip of the lamp
AT = dict(middle=[None, -.80, -.66, -.47, -.25, -.02, .18, .355, .60, .86, 1.07, 1.36, 1.72, 2.08, 2.38, 2.64, 2.90, 3.15, 3.38, 3.58, 3.74, None],
          rail=[None] * 7 + [.500, .72, .96, 1.19, 1.50, 1.84, 2.15, 2.42, 2.66, 2.88, 3.10, 3.30, 3.50, 3.68, None],
          belt=[None, -.32, -.15, 0., .14, .27, .391, .54, .75, .99, 1.22, 1.50, 1.80, 2.09, 2.36, 2.60, 2.80, 2.98, 3.15, 3.33, 3.50, None],
          crease=[None, -.10, .02, .14, .27, .40, .52, .66, .86, 1.09, 1.32, 1.58, 1.85, 2.11, 2.35, 2.57, 2.77, 2.94, 3.08, 3.21, 3.34, None])
ACROSS = {1: (.2, .4, .6, .8), 2: (.2, .4, .6, .8), 3: (.2, .4, .6, .8), 4: (.21, .42, .625, .815), 5: (.235, .47, .69, .855), 6: (.27, .54, .80, .905)}  # where the lines between lie on the hood, as shares of its half width

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .655, .600, .530, .450, .360, .260, .180]
NOSE = [[(0, -.915), (.20, -.908), (.35, -.885), (.475, -.828), (.55, -.765), (.65, -.685), (.74, -.598), (.81, -.508), (.855, -.440), (.885, -.34)],
        [(0, -.920), (.20, -.913), (.35, -.897), (.475, -.845), (.55, -.790), (.65, -.708), (.74, -.610), (.81, -.505), (.862, -.42), (.897, -.32)],
        [(0, -.945), (.20, -.938), (.35, -.913), (.475, -.862), (.55, -.812), (.65, -.738), (.74, -.640), (.81, -.535), (.868, -.42), (.905, -.32)],
        [(0, -.940), (.20, -.936), (.35, -.918), (.475, -.888), (.55, -.860), (.65, -.803), (.74, -.715), (.80, -.610), (.86, -.46), (.905, -.34)],
        [(0, -.935), (.20, -.933), (.35, -.922), (.475, -.898), (.55, -.870), (.65, -.808), (.74, -.695), (.80, -.560), (.86, -.42), (.900, -.32)],
        [(0, -.945), (.20, -.944), (.35, -.938), (.43, -.925), (.55, -.885), (.65, -.815), (.74, -.715), (.82, -.600), (.87, -.50), (.903, -.41)],
        [(0, -.925), (.20, -.925), (.35, -.915), (.43, -.900), (.55, -.855), (.65, -.785), (.74, -.690), (.815, -.57), (.86, -.46), (.885, -.37)]]
LOW = dict(F=[0, .165, .325, .470, .600, .715, .806, .872], R=[.862, .725, .630, .500, .365, .240, .120, 0])  # places across the car of the columns, low on the nose and on the tail
CORNER_Y = dict(F=[None, .745, .675], R=[None, .845, .780, .720])  # heights of the upper rows where nose and tail meet the side
SIDE_Y = [0, .800, .715, .620, .510, .400, .300, .205]
SIDE_IN = [0, .020, .009, .001, .001, .006, .041, .054]  # how far the side stands back from the plan below
SIDE = [[-.45, -.30, -.2, 0, .25, .5, .9, 1.6, 2.1, 2.4, 2.65, 2.85, 3.1, 3.3, 3.5], [.875, .902, .915, .927, .920, .908, .900, .896, .898, .910, .922, .927, .908, .885, .845]]
TAIL_Y = [0, .985, .895, .790, .680, .640, .440, .280]
TAIL = [[(0, 3.868), (.20, 3.862), (.36, 3.843), (.50, 3.800), (.61, 3.735), (.69, 3.655), (.74, 3.570), (.775, 3.470), (.79, 3.38)],
        [(0, 3.868), (.20, 3.862), (.36, 3.845), (.50, 3.805), (.59, 3.755), (.69, 3.675), (.75, 3.605), (.785, 3.51), (.815, 3.38)],
        [(0, 3.838), (.20, 3.835), (.36, 3.822), (.50, 3.808), (.566, 3.790), (.65, 3.745), (.728, 3.705), (.775, 3.635), (.82, 3.50), (.86, 3.36)],
        [(0, 3.872), (.20, 3.868), (.36, 3.858), (.47, 3.846), (.566, 3.815), (.65, 3.768), (.72, 3.715), (.764, 3.665), (.83, 3.54), (.875, 3.36)],
        [(0, 3.950), (.20, 3.942), (.325, 3.925), (.47, 3.885), (.566, 3.845), (.65, 3.790), (.72, 3.733), (.77, 3.672), (.835, 3.54), (.885, 3.36)],
        [(0, 3.950), (.20, 3.945), (.325, 3.930), (.47, 3.908), (.566, 3.898), (.65, 3.854), (.70, 3.812), (.769, 3.707), (.816, 3.520), (.875, 3.34)],
        [(0, 3.890), (.20, 3.888), (.325, 3.885), (.47, 3.885), (.566, 3.870), (.65, 3.825), (.72, 3.760), (.78, 3.665), (.83, 3.495), (.869, 3.30)]]
ROUND = [(3.545, .845, .790), (3.600, .795, .783), (3.620, .730, .785), (3.600, .660, .800), (3.575, .600, .815), (3.500, .420, .848), (3.420, .250, .858)]  # the first line of the tail goes round the end of the lamp

TURNS = {('F', 5, 1): (-.562, .697, .773), ('F', 6, 1): (-.430, .722, .832), ('F', 6, 2): (-.500, .653, .828), ('F', 7, 1): (-.300, .760, .866), ('F', 7, 2): (-.392, .660, .869), ('F', 8, 1): (-.140, .787, .888), ('F', 8, 2): (-.190, .712, .904),
         ('R', 2, 1): (3.664, .902, .691), ('R', 2, 2): (3.708, .845, .660), ('R', 3, 1): (3.742, .932, .590), ('R', 3, 2): (3.768, .862, .565), ('R', 4, 1): (3.816, .967, .462), ('R', 4, 2): (3.826, .885, .436), ('R', 5, 1): (3.850, .982, .318)}  # where the skin turns round the tips of the lamps the lines are led by hand, across the edge of the hood and of the lid and not along it: else it folds over (column, row)

HOOD = {(1, 5): (-.360, .828, .685), (1, 6): (-.225, .848, .745), (2, 5): (-.170, .861, .735), (2, 6): (-.065, .861, .790), (3, 5): (0., .874, .770), (3, 6): (.070, .866, .825)}  # the same on the hood: its edge runs back along the lamp, so the lines across it have to set out inwards from it (station, column)


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {**along(7, 10, .7), **along(10, 15, .55), **along(15, 18, .5)}, ('j', 5): {7: .5, **along(8, 15, .8), 15: .5, 16: .3},
            ('j', 6): {**along(13, 20, .7)}, ('j', 7): {**along(12, 20, .3), 20: .6},
            ('i', 0): along(0, 7, .8), ('i', 7): along(0, 3, 1.), ('i', LAST): along(0, 7, 1.4),
            ('r', 4): {K + 2: .4, K + 3: .8, **along(K + 4, K + 7, 1.)}, ('r', 5): {K + 2: .2, K + 3: .4, **along(K + 4, K + 7, .5)}}  # the shelf over the bumper is sharp in the middle and dies away towards the corner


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
            for j, t in enumerate(ACROSS[i], 1): x = xm + (xb - xm) * t ** 2.2; yk, zk = shut(x) if x > -.50 else (mid(x)[0] - .131, .775); top = mid(x)[0]; put(i, j, (x, top - (top - yk) * (t * zs / zk) ** 2.4, t * zs))
            put(i, 6, ((xb + xc) / 2, (ys + yc) / 2 + .013, (zs + zc) / 2 + .010))
        else:
            xr = AT['rail'][i]; yr, zr = rail(xr); yb, zb = belt(xb); put(i, 3, (xr, yr, zr)); put(i, 5, (xb, yb, zb))
            for j, t in ((1, .34), (2, .68)): put(i, j, (xm + (xr - xm) * t ** 2.2, ym + (yr - ym) * t ** 2.3, zr * t))
            bow = np.interp(i, [7, 9, 12, 15, 17, 19], [.004, .018, .032, .042, .034, .014]); put(i, 4, (.6 * xr + .4 * xb, .6 * yr + .4 * yb + bow * .1, .6 * zr + .4 * zb + bow))  # near the top the side turns quickly into the roof
            a = np.array([(xb + xc) / 2, (yb + yc) / 2 + .006, (zb + zc) / 2 + .008]); w = np.clip((i - 11) / 3, 0, 1); xu = (xb + xc) / 2; put(i, 6, a * (1 - w) + np.array([xu, *upper(xu)]) * w)
    front = [line([(z, x) for z, x in q]) for q in NOSE]; tail = [line([(z, x) for z, x in q]) for q in TAIL]; corner = COLUMNS - 1; side = line(list(zip(*SIDE)))
    for r in range(1, ROWS):
        t = min(1, (r / 3.2) ** .9)
        for k in range(COLUMNS):  # the nose: from the edge of the hood to the opening for the wheel
            e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['F'][k] * t; y = NOSE_Y[r]
            if k > 4: w = (k - 4) / 3; y = y * (1 - w) + (SIDE_Y[r] if r > 2 else CORNER_Y['F'][r]) * w
            P[c.ring[k, r]] = front[r - 1](z)[0], y, z
        for n in range(COLUMNS):  # the tail, from the tip of the lamp to the middle
            k = corner + LAST + n; e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['R'][n] * t; w = max(0, 1 - n / 3); y = TAIL_Y[r]
            if r <= 3: y = CORNER_Y['R'][r] * w + y * (1 - w)
            P[c.ring[k, r]] = (tail[r - 1](z)[0], y, z) if n else ROUND[r - 1]
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]]; low = a[0] + (b[0] - a[0]) * u; x = AT['crease'][i] * (1 - t) + low * t
            f = max(0, 1 - i / 2.5) ** 2; g = max(0, 1 - (LAST - i) / 3.5) ** 2; y0 = SIDE_Y[r]; y1 = crease(AT['crease'][i])[0]; y = min(y0, y1 - .055 * r) if r < 3 else y0; y = y * (1 - f - g) + a[1] * f + b[1] * g
            z = side(x)[0] - SIDE_IN[r]; P[c.ring[k, r]] = x, y, z
    for (e, k, r), p in TURNS.items(): P[c.ring[k + (corner + LAST if e == 'R' else 0), r]] = p
    for (i, j), p in HOOD.items(): P[c.top[i, j]] = p
    P[c.middle, 2] = 0
    return P


CALM = {COLUMNS + STATIONS - 2 + n: v for n, v in {-3: (1, .4), -2: (2, .2), -1: (3, .12), 0: (3, .12), 1: (3, .12), 2: (2, .2), 3: (.8, .4)}.items()}  # columns of the band where the skin turns a corner: (how much the lines of points up and down are drawn straight there, how much their places count). A corner turns the light most, so a line that wavers by a few mm shows there first
FAIR = .30  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c):
    """the cage whose surface goes through the targets"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    T = targets(c); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr()
    rows = [(c.top[:, j], .6) for j in range(COLUMNS)] + [(c.top[i], .6) for i in range(7)] + [(c.top[i, :4], .6) for i in range(7, STATIONS)] + [(c.top[i, 2:], .12) for i in range(7, STATIONS)] + [(c.ring[:, r], 1.) for r in range(1, ROWS)] + [(c.ring[k], CALM[k][0] if k in CALM else .4 if k < c.K - COLUMNS - 1 else .1) for k in range(c.K)]
    D = [(q[n:n + 4], w) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 6; keep[c.top[:, 0]] = 4; keep[c.top[7:, 3]] = 3; keep[c.top[1:, 5]] = 3; keep[c.top[1:, 7]] = 3
    for k, (_, w) in CALM.items(): keep[c.ring[k, 1:]] = w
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
