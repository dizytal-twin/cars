"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The places below were read from photographs of the car (addresses in about.json): two of the same car, one from in front and one from behind, were set up in space together, and what is seen in both was measured from both.
points() asks the surface, not the cage, to go through them: the cage is solved for (least squares) and drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_lsq_spline

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 3.200
RADIUS, TYRE = .345, .215  # 215/70 R16: .3537 free, about a centimetre less under load
HALF = .836  # half the track: 1.685 m in front, 1.660 behind, drawn alike
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8
LAST = STATIONS - 1
HOOD = 5  # the last station on the hood; the next one is the foot of the windscreen


# ---- lines along the car. MIDDLE (x, y); the others (x, y, z)
MIDDLE = [(-.758, .975), (-.70, 1.012), (-.60, 1.062), (-.45, 1.127), (-.30, 1.188), (-.16, 1.240), (-.10, 1.262), (.10, 1.402), (.30, 1.538), (.50, 1.668), (.64, 1.752), (.80, 1.815), (1.00, 1.862), (1.30, 1.897), (1.70, 1.916), (2.20, 1.922), (2.80, 1.916), (3.30, 1.902), (3.62, 1.887), (3.80, 1.868), (3.895, 1.826), (3.97, 1.650), (4.035, 1.465), (4.102, 1.262)]
RAIL = [(.06, 1.262, .800), (.20, 1.330, .776), (.40, 1.468, .746), (.59, 1.603, .716), (.78, 1.733, .688), (.96, 1.812, .688), (1.20, 1.846, .706), (1.60, 1.862, .720), (2.20, 1.870, .723), (2.80, 1.867, .722), (3.30, 1.857, .716), (3.60, 1.844, .703), (3.76, 1.826, .688), (3.84, 1.760, .698), (3.92, 1.585, .722), (4.00, 1.392, .742)]  # the edge of the windscreen, then of the roof, then of the tailgate
SHUT = [(-.62, .998, .62), (-.44, 1.050, .745), (-.26, 1.130, .815), (-.08, 1.215, .848)]  # on the hood, where it turns down to the fender
BELT = [(.04, 1.232, .866), (.30, 1.240, .888), (.70, 1.244, .895), (1.60, 1.248, .894), (2.70, 1.258, .884), (3.40, 1.275, .872), (3.68, 1.292, .860), (3.95, 1.338, .836)]
CREASE = [(-.300, 1.058, .902), (-.15, 1.092, .915), (.10, 1.120, .920), (.40, 1.118, .923), (.90, 1.116, .926), (1.60, 1.122, .926), (2.70, 1.136, .922), (3.30, 1.160, .914), (3.60, 1.195, .904), (3.885, 1.262, .886)]
FRONT = [(-.758, .973, 0), (-.750, .972, .16), (-.721, .970, .32), (-.663, .970, .470), (-.590, .974, .612), (-.508, .989, .728), (-.350, 1.070, .820), (-.300, 1.058, .902)]  # where the hood ends: over the grille, then a corner and up along the lamp to its tip
REAR = [(4.102, 1.262, 0), (4.097, 1.264, .23), (4.078, 1.276, .47), (4.036, 1.315, .705), (4.010, 1.331, .770), (3.980, 1.340, .820), (3.935, 1.318, .862), (3.885, 1.262, .886)]  # the lower edge of the rear glass, then over the tail lamp to its side
AT = dict(middle=[None, -.66, -.55, -.44, -.33, -.22, -.115, .08, .28, .48, .68, .98, 1.40, 1.95, 2.55, 3.10, 3.50, 3.74, 3.875, 3.95, 4.03, None],
          rail=[None] * 6 + [.06, .22, .41, .59, .78, .99, 1.40, 1.95, 2.55, 3.08, 3.46, 3.68, 3.80, 3.88, 3.95, None],
          belt=[None, -.49, -.38, -.28, -.18, -.08, .03, .19, .38, .58, .80, 1.06, 1.45, 1.97, 2.55, 3.02, 3.36, 3.56, 3.68, 3.77, 3.86, None],
          crease=[None, -.22, -.14, -.06, .02, .11, .21, .33, .48, .66, .86, 1.12, 1.50, 2.00, 2.55, 3.00, 3.30, 3.48, 3.60, 3.70, 3.80, None])
ACROSS = (.24, .48, .70, .87)  # where the lines between lie on the hood, as shares of its half width

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .880, .775, .665, .555, .450, .365, .290]
_z = (0, .20, .33, .46, .60, .70, .80, .88, .93, .97)
_o = (0, .016, .042, .083, .143, .192, .250, .310, .365, .46)  # how far the plan falls back from the middle
NOSE = [[(z, x + o * k) for z, o in zip(_z, _o)] for x, k in ((-.784, 1.), (-.812, 1.), (-.840, 1.), (-.858, .98), (-.870, .96), (-.866, .96), (-.838, .96))]
LOW = dict(F=[0, .17, .34, .50, .645, .765, .860, .925], R=[.93, .875, .81, .69, .53, .36, .18, 0])  # places across the car of the columns, low on the nose and on the tail
CORNER = dict(F=[0, .960, .850, .730, .605, .485, .375, .285], R=[0, 1.130, .960, .790, .620, .535, .450, .362])  # heights where nose and tail pass into the side
END = [(3.880, .905), (3.880, .918), (3.882, .925), (3.885, .926), (3.888, .926), (3.886, .918), (3.880, .895)]  # x and z there, behind
SIDE_Y = [0, 1.030, .940, .800, .660, .530, .390, .250]
SIDE_IN = [0, .020, .007, 0, 0, .006, .028, .074]  # how far the side stands back from the plan below
SIDE = [[-.55, -.45, -.33, -.18, 0, .50, 1.6, 2.7, 3.10, 3.35, 3.55, 3.72, 3.90], [.880, .908, .928, .944, .952, .957, .958, .957, .955, .952, .946, .938, .925]]
TAIL_Y = [0, 1.100, .920, .745, .552, .541, .462, .388]  # the last three: the front edge of the flat step on the bumper, its upright face, its lower edge
_z = (0, .25, .45, .60, .70, .77, .83, .88, .915, .95)
_o = (0, .006, .026, .052, .078, .104, .142, .190, .240, .34)
_s = (0, .006, .022, .041, .056, .080, .124, .200, .270, .36)  # the body just above the bumper
_e = (0, .007, .026, .063, .106, .143, .188, .258, .322, .42)  # the front edge of the step: broad behind, and at the corner only a finger before the body
_b = (0, .007, .026, .060, .099, .132, .173, .236, .298, .39)  # the bumper below it: nearly straight behind, then a tight corner
TAIL = [[(z, x - o) for z, o in zip(_z, q)] for x, q in ((4.146, _o), (4.154, _o), (4.158, _o), (4.156, _s), (4.240, _e), (4.246, _b), (4.226, _b))]


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {**along(6, 10, .7), 10: .4, 17: .5, 18: .8, 19: .8, 20: .6}, ('j', 5): {6: .15},
            ('i', 6): along(0, 4, .8), ('i', 0): along(0, 7, 1.), ('i', LAST): along(0, 3, .5), ('r', 4): along(K + 2, K + 7, 2.5), ('r', 5): along(K + 2, K + 7, 2.6)}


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


def quiet(q, d=4):
    """a line in space through a few control points, given by places along it"""
    q = np.array(q, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t /= t[-1]; w = np.ones(len(t)); w[[0, -1]] = 8; return np.stack([np.polyval(np.polyfit(t, c, d, w=w), t) for c in q.T], 1)


def targets(c):
    """where the surface should lie at every point of the cage, left half"""
    mid, rail, belt, crease, shut = line(MIDDLE, (-.45, .95, 1.35, 2.4), (-.10, 3.80)), line(RAIL, (.75, 1.05, 1.5, 2.6), (3.76,)), line(SHUT + BELT, (.0, .45, 1.8, 3.2)), line(CREASE, (.2, 2.6, 3.4)), None; shut = belt; head, end = np.array(FRONT, float), quiet(REAR); P = np.full((c.n, 3), np.nan); put = lambda i, j, p: P.__setitem__(c.top[i, j], p)
    for j in range(COLUMNS): put(0, j, head[j]); put(LAST, j, end[j])
    for i in range(1, LAST):
        xm, xb, xc = AT['middle'][i], AT['belt'][i], AT['crease'][i]; ym = mid(xm)[0]; put(i, 0, (xm, ym, 0)); yc, zc = crease(xc); put(i, 7, (xc, yc, zc))
        if i <= HOOD:  # a flat arch across, that falls faster towards the fender
            ys, zs = shut(xb); put(i, 5, (xb, ys, zs))
            for j, t in enumerate(ACROSS, 1): x = xm + (xb - xm) * t ** 2.2; yk, zk = shut(x) if x > -.62 else (mid(x)[0] - .050, .60); top = mid(x)[0]; put(i, j, (x, top - (top - yk) * (t * zs / zk) ** 2.4, t * zs))
            put(i, 6, ((xb + xc) / 2, (ys + yc) / 2 + .006, (zs + zc) / 2 + .012))
        else:
            xr = AT['rail'][i]; yr, zr = rail(xr); yb, zb = belt(xb); put(i, 3, (xr, yr, zr)); put(i, 5, (xb, yb, zb)); high = 2.3 if i < 11 or i > 17 else 2.6
            for j, t in ((1, .36), (2, .72)): put(i, j, (xm + (xr - xm) * t ** 2.2, ym + (yr - ym) * t ** high, zr * t))
            bow = np.interp(i, [6, 8, 10, 11, 12, 15, 17, 20], [.004, .010, .014, .016, .017, .017, .014, .008]); k = np.interp(i, [6, 9, 11, 16, 20], [.5, .5, .40, .40, .5]); put(i, 4, (xr + (xb - xr) * k, yr + (yb - yr) * k + bow * .4, zr + (zb - zr) * k + bow))
            put(i, 6, ((xb + xc) / 2, (yb + yc) / 2 + .003, (zb + zc) / 2 + .001))
    front, tail = ([bent(q, e) for q in Q] for Q, e in ((NOSE, 4), (TAIL, 5))); corner = COLUMNS - 1; side = line(list(zip(*SIDE)), (.3, 2.9))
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
            if r == ROWS - 1 and i > 15: h = min(1, (i - 15) / 3); y = SIDE_Y[r] * (1 - h) + b[1] * h  # behind the rear wheel the lower edge is that of the bumper
            z = side(x)[0] - .004 - SIDE_IN[r]; P[c.ring[k, r]] = x, y, z * (1 - g) + b[2] * g
    P[c.middle, 2] = 0
    return P


FAIR = .8  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c):
    """the cage whose surface goes through the targets"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    T = targets(c); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr()
    rows = [(c.top[:, j], .6 if j < 5 else 2.) for j in range(3, COLUMNS)] + [(q, .6) for j in range(3) for q in (c.top[:7, j], c.top[6:18, j], c.top[17:, j])] + [(c.top[i], .6) for i in range(HOOD + 1)] + [(c.top[i, :4], .6) for i in range(HOOD + 1, STATIONS)]  + [(c.top[i, 2:], .12) for i in range(HOOD + 1, STATIONS)] + [(c.ring[:, r], 2.) for r in range(1, ROWS)] + [(c.ring[k], .8 if k < c.K - COLUMNS - 1 else .02) for k in range(c.K)]
    rows += [(c.top[:11, j], 6.) for j in (5, 6, 7)] + [(np.r_[c.top[i, 4:], c.ring[COLUMNS - 1 + i, 1]], 1.2) for i in range(1, 10)]  # the shoulder over the front wheel is one quiet face, along and across
    D = [(q[n:n + 4], w) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 6; keep[c.top[:, 0]] = 4; keep[c.top[HOOD + 1:, 3]] = 3; keep[c.top[1:, 5]] = 3; keep[c.top[1:, 7]] = 3; keep[c.top[HOOD + 1:, 6]] = 4; keep[c.top[2:9, 5:]] = .6; keep[c.ring[-COLUMNS + 1:, 3:ROWS]] = 12  # the step of the rear bumper stays a step
    W = sp.diags(keep); C = np.stack([spsolve((A.T @ W @ A + FAIR * M.T @ M).tocsc(), A.T @ (keep * T[:, k])) for k in (0, 1)] + [np.zeros(c.n)], 1); free = np.setdiff1d(np.arange(c.n), c.middle); B = Z[:, free]; m = M[:, free]; C[free, 2] = spsolve((B.T @ W @ B + FAIR * m.T @ m).tocsc(), B.T @ (keep * T[:, 2])); return C


# ---- the edge of the step on the rear bumper. One line, and along it a rounded strip of one width, drawn by a formula: the cage has too few points for it
STRIP = (58, 64, 70)  # rows of the ring chart: where the strip ends on the upright face, its middle, where it ends on the step
FROM, FULL = 916, 968  # columns of the ring chart: up to the first (the joint of the side) the skin stays as it is, from the second on the strip is whole; between them it grows out of the skin
WIDE = [(FROM, .0106, .017), (950, .0106, .014), (1000, .0106, .0112), (1120, .0106, .0106)]  # how far the strip reaches from the line, up over the step and down the face: 15 mm across behind, slowly wider round the corner
WALL = 106  # round the corner the body stands up from the step at the joint (foot): from this row on that wall is the skin as it was


def foot(i):
    """the row of the joint at column i, where the step ends: it climbs to the foot of the tailgate"""
    x = np.clip((np.asarray(i, float) - 955) / 39, 0, 1); return 80 + 12 * x * x * (3 - 2 * x)



LEAN = .10  # how much the upright face leans in towards the line
HEIGHT = [(FROM, .559), (930, .556), (960, .552), (985, .5475), (1005, .5445)]  # how high the line lies round the corner
KNOTS = (962, 1000, 1055)  # columns where the line may change its bend


def edged(S):
    """the ring chart with that edge: step, strip and upright face of every column, and the slope of the strip straight from the slopes of the two faces"""
    from scipy.ndimage import gaussian_filter1d
    from surface import Chart, gridnormals, smooth, unit
    r = S.ring; P, N = r.P.copy(), r.N.copy(); I = np.arange(FROM, len(P)); C = r.P[I]; n = len(I); lo, mid, hi = STRIP; a, b = lo - 28, hi + 14
    def calm(v, by=7.):  # along the car, led on over the middle as its own picture
        w = np.concatenate([v, v[-2::-1] * [1, 1, -1]]); return gaussian_filter1d(w, by, axis=0, mode='nearest')[:n]
    up, down = unit(calm(unit(C[:, hi + 14] - C[:, hi + 4]))), unit(calm(unit(C[:, lo - 12] - C[:, lo - 4])))
    # where the two faces would meet, for each column; round the corner, where they hardly differ, the skin itself
    p, q = C[:, hi + 4], C[:, lo - 4]; w = p - q; c = (up * down).sum(1); k = ((down * w).sum(1) - c * (up * w).sum(1)) / np.maximum(1 - c * c, .05); meet = q + down * k[:, None]; sure = smooth((I - 975) / 20.)[:, None]; meet = C[:, mid] * (1 - sure) + meet * sure; low = smooth((I - 985) / 20.); meet[:, 1] = np.interp(I, *np.array(HEIGHT).T) * (1 - low) + meet[:, 1] * low
    flat = unit(calm(r.N[I, 30] * [1, 0, 1], 4)); out_ = ((C[:, a:lo] - meet[:, None]) * flat[:, None]).sum(-1); far = out_.argmax(1); meet = meet + flat * (out_.max(1) - LEAN * (meet[:, 1] - C[np.arange(n), a + far, 1]))[:, None]  # the face below stands nearly upright all the way round: the line lies that little further in than where the face stands out most
    t = I.astype(float); x = np.r_[t, 2 * t[-1] - t[-2::-1]]; y = np.concatenate([meet, meet[-2::-1] * [1, 1, -1]]); inner = [*KNOTS, *(2 * t[-1] - np.array(KNOTS[::-1]))]; line = make_lsq_spline(x, y, np.r_[[x[0]] * 4, inner, [x[-1]] * 4], 3)(t)
    wide = np.array(WIDE); wu, wd = (calm(np.repeat(np.interp(t, wide[:, 0], wide[:, k])[:, None], 3, 1) * [1, 1, 0], 10)[:, :1] for k in (1, 2))
    ta, tb = unit(C[:, a + 1] - C[:, a - 1]), unit(C[:, b + 1] - C[:, b - 1])
    for _ in range(12):  # each face bends one way only between the strip and the skin as it was: it leaves the strip at the slope that a plain arc would have there
        A, B = line + up * wu, line + down * wd; h0, h1 = unit(B - C[:, a]), unit(A - C[:, b]); f0 = -(2 * (h0 * ta).sum(1, keepdims=True) * h0 - ta); f1 = -(2 * (h1 * -tb).sum(1, keepdims=True) * h1 + tb); down, up = unit(calm(unit(down + f0), 4)), unit(calm(unit(up + f1), 4))
    down = unit(flat * LEAN * 1.3 - [0, 1, 0]); level = unit(-r.N[I, lo] * [1, 0, 1]) + [0, .05, 0]; up = unit(level * (1 - sure) + up * sure); W, Nw = C[:, WALL], r.N[I, WALL]; deep = ((W - line) * Nw).sum(1) / (up * Nw).sum(1); deep = calm(np.maximum(deep, .004)[:, None] * [1, 1, 0], 4)[:, :1]; wu = np.minimum(wu, deep * .5)  # the step round the corner: level, from the line in to the wall of the body, narrower towards the side until nothing is left of it
    A, B = line + up * wu, line + down * wd; at = line + up * deep; way = unit(calm(np.gradient(line, axis=0), 2)); out = lambda d: (lambda m: m * np.sign((m * C[:, mid] * [0, 1, 1] + m * [1, 1, 0]).sum(1))[:, None])(unit(np.cross(way, d))); Nu, Nf = out(up), out(down)
    Q = C.copy()
    for j in range(lo, hi + 1): s = (j - lo) / (hi - lo); Q[:, j] = B * (1 - s) ** 2 + line * 2 * s * (1 - s) + A * s * s
    def bridge(p0, t0, p1, t1, s): return p0 * (2 * s ** 3 - 3 * s * s + 1) + t0 * (s ** 3 - 2 * s * s + s) + p1 * (3 * s * s - 2 * s ** 3) + t1 * (s ** 3 - s * s)
    l0, l1 = (np.linalg.norm(p - q, axis=1)[:, None] for p, q in ((B, C[:, a]), (C[:, b], A)))
    for j in range(a, lo): Q[:, j] = bridge(C[:, a], unit(C[:, a + 1] - C[:, a - 1]) * l0, B, -down * l0, (j - a) / (lo - a))
    for j in range(hi + 1, b): Q[:, j] = bridge(A, up * l1, C[:, b], unit(C[:, b + 1] - C[:, b - 1]) * l1, (j - hi) / (b - hi))
    R = Q.copy(); l2 = np.linalg.norm(at - W, axis=1)[:, None]; tw = unit(C[:, WALL + 1] - C[:, WALL - 1])
    jf = foot(I)[:, None]
    for j in range(hi + 1, WALL): f = np.clip((j - jf) / (WALL - jf), 0, 1); R[:, j] = np.where(j <= jf, A + (at - A) * (j - hi) / (jf - hi), bridge(at, unit(W - at) * l2, W, tw * l2, f))
    h = smooth((I - 988) / 14.)[:, None, None]; Q = R * (1 - h) + Q * h
    g = smooth((t - FROM) / (FULL - FROM))[:, None, None]; Q = C * (1 - g) + Q * g; Q[-1, :, 2] = 0; P[I] = Q; M = gridnormals(P, ('i0', 'i1')); M *= np.sign((M * N).sum(-1, keepdims=True).mean()); M = M[I]
    s = np.clip((np.arange(P.shape[1]) - lo) / (hi - lo), 0, 1)[None, :, None]; strip = unit(Nf[:, None] * (1 - s) + Nu[:, None] * s); j = np.arange(P.shape[1]); on = smooth(np.minimum((j - a) / (lo - a), (b - j) / (b - hi)))[None, :, None] * g; N[I] = unit(M * (1 - on) + strip * on); N[-1, :, 2] = 0; N[-1] = unit(N[-1]); S.ring = Chart('ring', P, N, r.U, r.relief); return S


def surface(level=5, relief=()):
    from surface import Surface
    return edged(Surface(sys.modules[__name__], points(cage()), relief, level))


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.68; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1))
    views = [((-5.0, 1.55, 4.0), (1.1, .80, 0), 25), ((8.6, 1.7, 4.0), (2.2, .80, 0), 25), ((mid, 1.0, 14), (mid, .92, 0), 25), ((-10, 1.1, 0), (0, .85, 0), 13), ((14.5, 1.2, 0), (3, .85, 0), 13), ((mid, 14, .01), (mid, 0, 0), 24)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(900, 480))
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
