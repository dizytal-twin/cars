"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The places below were read from photographs of the car (addresses in about.json): seven of them were set up in space together, and what is seen in two or more was measured from both.
points() asks the surface, not the cage, to go through them: the cage is solved for (least squares) and drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_lsq_spline

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 3.090
RADIUS, TYRE = .360, .235  # 235/55 R19: .3706 free, about a centimetre less under load
HALF = .8705  # half the track with these wheels
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8
LAST = STATIONS - 1
HOOD = 5  # the last station on the hood; the next one is the foot of the windscreen


def far(x):
    """the photographs give the tail 3 cm shorter than the sheet of the maker says it is (5.155 m in all): what lies behind the rear axle is drawn out by that much. Every place here and in panels.py is written as it was read"""
    x = np.asarray(x, float); return x + np.maximum(x - 3.2, 0) * .053


# ---- lines along the car. MIDDLE (x, y); the others (x, y, z)
MIDDLE = [(-.902, .919), (-.880, .944), (-.840, .965), (-.780, .985), (-.60, 1.028), (-.40, 1.065), (-.20, 1.097), (-.06, 1.119), (.00, 1.136), (.28, 1.273), (.58, 1.414), (.80, 1.511), (1.00, 1.591), (1.12, 1.629), (1.28, 1.665), (1.45, 1.692), (1.70, 1.719), (1.95, 1.735), (2.20, 1.740),
          (2.50, 1.737), (2.85, 1.724), (3.25, 1.701), (3.58, 1.673), (3.76, 1.652), (3.86, 1.545), (3.95, 1.430), (4.045, 1.290), (4.103, 1.164)]
RAIL = [(.24, 1.146, .834), (.42, 1.232, .790), (.63, 1.350, .734), (.85, 1.473, .675), (1.03, 1.573, .628), (1.18, 1.627, .616), (1.38, 1.660, .612), (1.85, 1.677, .612), (2.35, 1.679, .611), (2.80, 1.671, .606), (3.18, 1.655, .598), (3.46, 1.632, .596), (3.62, 1.580, .622), (3.73, 1.478, .672), (3.84, 1.345, .716), (3.94, 1.225, .744)]
SHUT = [(-.55, .985, .66), (-.30, 1.030, .755), (-.10, 1.070, .806), (.17, 1.110, .848)]  # on the hood, where it turns down to the fender
BELT = [(.17, 1.128, .842), (.385, 1.112, .868), (.52, 1.110, .878), (.85, 1.116, .885), (1.10, 1.125, .882), (1.585, 1.146, .878), (2.20, 1.163, .875), (2.80, 1.176, .868), (3.20, 1.187, .850), (3.50, 1.194, .826), (3.848, 1.200, .796)]
CREASE = [(-.31, .978, .913), (-.15, 1.000, .934), (.04, 1.020, .943), (.28, 1.032, .946), (.50, 1.040, .943), (.88, 1.048, .943), (1.585, 1.062, .943), (2.27, 1.070, .940), (2.82, 1.076, .930), (3.22, 1.077, .916), (3.50, 1.077, .896), (3.727, 1.075, .871)]
FRONT = [(-.902, .919, 0), (-.897, .918, .13), (-.878, .917, .27), (-.812, .922, .45), (-.705, .934, .62), (-.565, .950, .77), (-.425, .966, .868), (-.31, .978, .913)]  # where the hood ends: over the grille, then along the bright line of the lamp to its tip
REAR = [(4.103, 1.164, 0), (4.098, 1.164, .23), (4.081, 1.163, .45), (4.030, 1.161, .680), (3.960, 1.160, .748), (3.880, 1.155, .803), (3.805, 1.120, .845), (3.727, 1.075, .871)]  # the upper edge of the tail lamps, to their tip on the side
AT = dict(middle=[None, -.78, -.60, -.42, -.24, -.08, .005, .28, .58, .88, 1.12, 1.45, 1.90, 2.40, 2.85, 3.25, 3.58, 3.76, 3.86, 3.95, 4.045, None],
          rail=[None] * 6 + [.24, .42, .63, .85, 1.05, 1.36, 1.85, 2.35, 2.80, 3.18, 3.46, 3.62, 3.73, 3.84, 3.94, None],
          belt=[None, -.46, -.32, -.18, -.05, .08, .21, .37, .58, .85, 1.10, 1.42, 1.85, 2.30, 2.72, 3.08, 3.33, 3.47, 3.57, 3.67, 3.77, None],
          crease=[None, -.21, -.10, .01, .13, .25, .36, .49, .66, .88, 1.12, 1.42, 1.84, 2.27, 2.66, 2.98, 3.21, 3.35, 3.45, 3.54, 3.63, None])
ACROSS = (.24, .48, .70, .87)  # where the lines between lie on the hood, as shares of its half width

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .860, .760, .660, .540, .420, .310, .212]
_z = (0, .20, .33, .46, .60, .70, .80, .88, .93, .97)
NOSE = [list(zip(_z, q)) for q in ((-.912, -.902, -.878, -.838, -.765, -.690, -.595, -.495, -.400, -.28), (-.926, -.922, -.908, -.882, -.815, -.745, -.655, -.545, -.445, -.30), (-.936, -.933, -.924, -.900, -.845, -.785, -.700, -.600, -.500, -.34),
        (-.936, -.932, -.920, -.892, -.845, -.790, -.715, -.625, -.530, -.38), (-.940, -.934, -.918, -.892, -.850, -.800, -.735, -.655, -.580, -.45), (-.950, -.942, -.920, -.885, -.845, -.800, -.740, -.665, -.595, -.50), (-.948, -.936, -.905, -.870, -.825, -.775, -.710, -.630, -.560, -.46))]
LOW = dict(F=[0, .17, .34, .50, .645, .775, .880, .950], R=[.93, .87, .80, .68, .53, .36, .18, 0])  # places across the car of the columns, low on the nose and on the tail
CORNER = dict(F=[0, .905, .820, .715, .585, .450, .320, .222], R=[0, .995, .905, .800, .680, .550, .420, .290])  # heights where nose and tail pass into the side
END = [(3.742, .893), (3.752, .908), (3.760, .918), (3.765, .930), (3.768, .936), (3.750, .930), (3.725, .912)]  # x and z there, behind
SIDE_Y = [0, .970, .870, .745, .605, .465, .335, .235]
SIDE_IN = [0, .005, .007, .007, .010, .021, .044, .072]  # how far the side stands back from the plan below
SIDE = [[-.50, -.40, -.30, -.15, 0, .50, 1.6, 2.7, 3.10, 3.30, 3.44, 3.60, 3.75, 3.90], [.905, .940, .962, .980, .985, .984, .981, .985, .987, .983, .974, .952, .925, .880]]
TAIL_Y = [0, 1.100, .980, .830, .680, .540, .420, .290]
_z = (0, .25, .45, .69, .80, .86, .91, .95)
TAIL = [list(zip(_z, q)) for q in ((4.108, 4.103, 4.086, 4.034, 3.935, 3.86, 3.76, 3.60), (4.122, 4.115, 4.096, 4.036, 3.960, 3.88, 3.78, 3.60), (4.148, 4.140, 4.118, 4.040, 3.970, 3.90, 3.80, 3.62), (4.138, 4.131, 4.112, 4.050, 3.985, 3.92, 3.83, 3.65),
        (4.158, 4.150, 4.133, 4.066, 4.000, 3.95, 3.86, 3.68), (4.162, 4.154, 4.133, 4.050, 3.985, 3.93, 3.84, 3.66), (4.120, 4.114, 4.094, 4.020, 3.960, 3.90, 3.81, 3.64))]


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {**along(6, 10, .6), 10: .4, 17: .4, 18: .6, 19: .6, 20: .5}, ('j', 5): {6: .15, 7: .35, 8: .6, 9: .9, **along(10, 16, 1.2), 16: 1., 17: .8, 18: .5, 19: .25}, ('j', 7): {1: .15, 2: .3, 3: .4, **along(4, 18, .3), 18: .3, 19: .2, 20: .1},
            ('i', 6): along(0, 4, .8), ('i', 0): along(0, 7, .8), ('i', 17): {**along(0, 2, 2.), 2: 1.}, ('i', LAST): along(0, 6, .8), ('r', 3): along(K, K + 7, .5)}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


def line(q, knots=(), breaks=()):
    """a long quiet curve near the places read, not through them: they are off by some millimetres each, and a line that visits them all is a wavy one. knots: where a cubic may change its bend (each gives one more control point); breaks: where the line really has a corner"""
    q = np.array(q, float); e = [q[0, 0], *breaks, q[-1, 0]]; F = []
    for a, b in zip(e, e[1:]):
        m = q[(q[:, 0] >= a - 1e-9) & (q[:, 0] <= b + 1e-9)]; k = [v for v in knots if a < v < b]; d = min(3, len(m) - 1 - len(k)); w = np.ones(len(m)); w[[0, -1]] = 6; F.append((a, b, make_lsq_spline(m[:, 0], m[:, 1:], np.r_[[a] * (d + 1), k, [b] * (d + 1)], d, w)))
    def at(x):
        x = np.asarray(x, float); y = np.clip(x, q[0, 0], q[-1, 0]); i = np.searchsorted(breaks, y, side='right') if len(breaks) else np.zeros(x.shape, int); return np.moveaxis(np.select([(i == j)[..., None] for j in range(len(F))], [f(np.clip(y, a, b)) for a, b, f in F]), -1, 0)
    return at


def bent(q, even=4):
    """a plan across the car, x over z: even powers of z only, as the car is the same on both sides"""
    z, x = np.array(q, float).T; w = np.where(z < .1, 3, 1.); A = np.stack([z ** (2 * k) for k in range(even)], 1); c = np.linalg.lstsq(A * w[:, None], x * w, rcond=None)[0]; return lambda v: (np.stack([np.minimum(np.asarray(v, float), z[-1]) ** (2 * k) for k in range(even)], -1) @ c)[None]


def upright(rows, y, d=3):
    """the plans one above the other belong to one sheet that bulges slowly from top to bottom: at each place across the car they are fitted together"""
    A = np.vander(np.array(y, float), d + 1); H = A @ np.linalg.pinv(A); return [(lambda v, r=r: np.tensordot(H[r], np.stack([f(v)[0] for f in rows]), 1)[None]) for r in range(len(rows))]


def quiet(q, d=4):
    """a line in space through a few control points, given by places along it"""
    q = np.array(q, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t /= t[-1]; w = np.ones(len(t)); w[[0, -1]] = 8; return np.stack([np.polyval(np.polyfit(t, c, d, w=w), t) for c in q.T], 1)


def targets(c):
    """where the surface should lie at every point of the cage, left half"""
    mid, rail, belt, crease, shut = line(MIDDLE, (-.72, .95, 1.35, 2.3), (0., 3.76)), line(RAIL, (.95, 1.30, 2.6), (3.46,)), line(SHUT + BELT[1:], (.05, .60, 1.8)), line(CREASE, (.5, 2.5)), None; shut = belt; head, end = quiet(FRONT), quiet(REAR); P = np.full((c.n, 3), np.nan); put = lambda i, j, p: P.__setitem__(c.top[i, j], p)
    for j in range(COLUMNS): put(0, j, head[j]); put(LAST, j, end[j])
    for i in range(1, LAST):
        xm, xb, xc = AT['middle'][i], AT['belt'][i], AT['crease'][i]; ym = mid(xm)[0]; put(i, 0, (xm, ym, 0)); yc, zc = crease(xc); put(i, 7, (xc, yc, zc))
        if i <= HOOD:  # a flat arch across, that falls faster towards the fender
            ys, zs = shut(xb); put(i, 5, (xb, ys, zs))
            for j, t in enumerate(ACROSS, 1): x = xm + (xb - xm) * t ** 2.2; yk, zk = shut(x) if x > -.55 else (mid(x)[0] - .052, .66); top = mid(x)[0]; put(i, j, (x, top - (top - yk) * (t * zs / zk) ** 2.4, t * zs))
            put(i, 6, ((xb + xc) / 2, (ys + yc) / 2 + .006, (zs + zc) / 2 + .012))
        else:
            xr = AT['rail'][i]; yr, zr = rail(xr); yb, zb = belt(xb); put(i, 3, (xr, yr, zr)); put(i, 5, (xb, yb, zb)); high = 2.3 if i < 11 or i > 17 else 2.6
            for j, t in ((1, .36), (2, .72)): put(i, j, (xm + (xr - xm) * t ** 2.2, ym + (yr - ym) * t ** high, zr * t))
            bow = np.interp(i, [6, 8, 10, 11, 12, 15, 17, 20], [.004, .012, .024, .032, .035, .034, .022, .010]); k = np.interp(i, [6, 9, 11, 16, 20], [.5, .5, .40, .40, .5]); put(i, 4, (xr + (xb - xr) * k, yr + (yb - yr) * k + bow * .4, zr + (zb - zr) * k + bow))
            put(i, 6, ((xb + xc) / 2, (yb + yc) / 2 + .006, (zb + zc) / 2 + .012))
    front, tail = (upright([bent(q) for q in Q], h[1:], d) for Q, h, d in ((NOSE, NOSE_Y, 3), (TAIL, TAIL_Y, 2))); corner = COLUMNS - 1; side = line(list(zip(*SIDE)), (.5, 2.6))
    for r in range(1, ROWS):
        t = min(1, (r / 3.2) ** .9)
        for k in range(COLUMNS):  # the nose: from the edge of the hood to the opening for the wheel
            e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['F'][k] * t; w = max(0, (k - 3) / 4); P[c.ring[k, r]] = front[r - 1](z)[0] - .008, NOSE_Y[r] * (1 - w) + CORNER['F'][r] * w, z
        for n in range(COLUMNS):  # the tail, from the tip of the lamp to the middle
            k = corner + LAST + n; e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['R'][n] * t; w = max(0, 1 - n / 3); y = TAIL_Y[r] * (1 - w) + CORNER['R'][r] * w
            P[c.ring[k, r]] = (tail[r - 1](z)[0], y, z) if n else (END[r - 1][0], CORNER['R'][r], END[r - 1][1])
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]]; low = a[0] + (b[0] - a[0]) * u; x = AT['crease'][i] * (1 - t) + low * t
            f = max(0, 1 - i / 2.5) ** 2; g = max(0, 1 - (LAST - i) / 3.) ** 2; y = SIDE_Y[r] * (1 - f - g) + a[1] * f + b[1] * g
            z = side(x)[0] - .004 - SIDE_IN[r]; P[c.ring[k, r]] = x, y, z * (1 - g) + b[2] * g
    P[c.middle, 2] = 0
    return P


FAIR = .8  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c, read=False):
    """the cage whose surface goes through the targets; read: as in the photographs, not drawn out behind"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    T = targets(c); T[:, 0] = T[:, 0] if read else far(T[:, 0]); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr()
    rows = [(c.top[:, j], .6 if j < 5 else 2.) for j in range(3, COLUMNS)] + [(q, .6) for j in range(3) for q in (c.top[:7, j], c.top[6:18, j], c.top[17:, j])] + [(c.top[i], .6) for i in range(HOOD + 1)] + [(c.top[i, :4], .6) for i in range(HOOD + 1, STATIONS)]  + [(c.top[i, 2:], .12) for i in range(HOOD + 1, STATIONS)] + [(c.ring[:, r], 2.) for r in range(1, ROWS)] + [(c.ring[k], .8 if k < c.K - COLUMNS - 1 else .1) for k in range(c.K)]
    D = [(q[n:n + 4], w) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 6; keep[c.top[:, 0]] = 4; keep[c.top[HOOD + 1:, 3]] = 3; keep[c.top[1:, 5]] = 3; keep[c.top[1:, 7]] = 3; keep[c.top[HOOD + 1:, 6]] = 2
    W = sp.diags(keep); C = np.stack([spsolve((A.T @ W @ A + FAIR * M.T @ M).tocsc(), A.T @ (keep * T[:, k])) for k in (0, 1)] + [np.zeros(c.n)], 1); free = np.setdiff1d(np.arange(c.n), c.middle); B = Z[:, free]; m = M[:, free]; C[free, 2] = spsolve((B.T @ W @ B + FAIR * m.T @ m).tocsc(), B.T @ (keep * T[:, 2])); return C


def surface(level=5, relief=(), read=False):
    from surface import Surface
    return Surface(sys.modules[__name__], points(cage(), read), relief, level)


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); T[:, 0] = far(T[:, 0]); r = refine(c, C, 4); P = r['P']; mid = 1.62; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1))
    views = [((-5.0, 1.55, 4.0), (1.1, .80, 0), 25), ((8.6, 1.7, 4.0), (2.2, .80, 0), 25), ((mid, 1.0, 14), (mid, .85, 0), 23.5), ((-10, 1.1, 0), (0, .85, 0), 13), ((14.5, 1.2, 0), (3, .85, 0), 13), ((mid, 14, .01), (mid, 0, 0), 24)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(900, 480))
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
