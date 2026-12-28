"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The lines below were read from nine photographs whose cameras were solved together (made/photo.py; notes.md says which): each is a line one can see on the car.
points() asks the surface, not the cage, to go through them: the cage is solved for (least squares) and drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from lines import bent, flow

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 2.840
RADIUS, TYRE = .318, dict(F=.225, R=.245)  # 225/45 and 245/40 R18: .330 free, less under load
HALF = dict(F=.771, R=.770)  # half the tracks of the wide wheels, a guess: as far out as the lips of the wheel openings let them stand (1588 and 1570 mm are those of the 16 inch wheels)
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8
LAST = STATIONS - 1

# ---- lines along the car. MIDDLE (x, y); the others (x, y, z)
MIDDLE = [(-.748, .784), (-.70, .800), (-.636, .820), (-.50, .866), (-.362, .908), (-.227, .938), (-.093, .961), (.041, .981), (.175, .997), (.309, 1.010), (.42, 1.018), (.50, 1.023), (.57, 1.030), (.646, 1.048), (.772, 1.096), (.842, 1.140), (.976, 1.212), (1.109, 1.286), (1.248, 1.358), (1.374, 1.400), (1.585, 1.433), (1.771, 1.443), (1.903, 1.446), (2.034, 1.445), (2.166, 1.441), (2.297, 1.433),
          (2.428, 1.421), (2.559, 1.404), (2.69, 1.378), (2.80, 1.345), (2.953, 1.287), (3.084, 1.221), (3.215, 1.150), (3.291, 1.115), (3.36, 1.096), (3.477, 1.077), (3.608, 1.062), (3.70, 1.050), (3.775, 1.036)]
RAIL = [(.56, .950, .735), (.666, .966, .722), (.774, 1.030, .705), (1.022, 1.180, .635), (1.149, 1.258, .595), (1.283, 1.315, .560), (1.403, 1.352, .540), (1.605, 1.392, .525), (1.77, 1.408, .522), (2.034, 1.414, .520), (2.298, 1.402, .520), (2.536, 1.374, .522), (2.74, 1.330, .526), (2.826, 1.300, .530), (3.0, 1.200, .565), (3.216, 1.074, .614), (3.36, 1.030, .612), (3.55, 1.000, .575), (3.69, .975, .505)]
SHUT = [(-.62, .752, .560), (-.50, .783, .615), (-.321, .806, .700), (-.205, .8175, .738), (.04, .840, .770), (.291, .866, .778), (.417, .884, .772), (.533, .900, .766)]  # a line of the cage along the hood, near its edge; no line of the car
BELT = [(.728, .912), (1.049, .947), (1.336, .966), (1.613, .985), (1.827, .998), (2.164, 1.002), (2.552, 1.003), (2.862, 1.003)]  # and on under the windows (x, y)
BEHIND = [(3.05, 1.000), (3.25, .982), (3.45, .950), (3.62, .905)]  # behind the windows the shoulder of the body goes on from it
ACROSS_BELT = [(.728, .762), (1.049, .772), (1.336, .776), (1.613, .778), (1.827, .777), (2.164, .772), (2.552, .762), (2.862, .748), (3.05, .738), (3.25, .718), (3.45, .682), (3.62, .610)]  # how far out it lies there (x, z)
UPPER = [(1.6, .930, .845), (2.1, .930, .842), (2.55, .933, .834), (2.9, .940, .826), (3.10, .941, .814), (3.30, .925, .800), (3.55, .890, .735)]  # half way between the windows and the shoulder, over the rear wheel
CREASE = [(-.285, .756, .800), (-.185, .775, .838), (-.06, .793, .862), (.10, .806, .878), (.306, .817, .880), (.678, .834, .877), (1.05, .845, .875), (1.616, .848, .874), (2.034, .841, .873), (2.292, .838, .874), (2.55, .842, .876), (2.80, .856, .877), (3.0, .871, .870), (3.18, .882, .849), (3.33, .889, .817)]  # the falling line of the side: out of the head lamp, under the handles, lower again behind them; from there the cage goes on to the tip of the tail lamp without an edge
FRONT = [(-.748, .784, 0), (-.743, .782, .18), (-.724, .774, .32), (-.673, .754, .472), (-.652, .692, .527), (-.575, .722, .620), (-.465, .7510, .709), (-.285, .757, .800)]  # the front edge of the hood over the painted frame of the grille, down to the inner corner of the lamp, then along its upper edge to its outer tip
REAR = [(3.775, 1.036, 0), (3.769, 1.034, .16), (3.750, 1.026, .31), (3.708, 1.006, .455), (3.665, .980, .545), (3.605, .947, .626), (3.480, .940, .694), (3.34, .908, .796)]  # the edge of the lid, which fades into the fender over the tail lamp
AT = dict(middle=[None, -.65, -.49, -.29, -.06, .17, .36, .51, .69, .91, 1.13, 1.40, 1.72, 2.02, 2.30, 2.54, 2.77, 2.99, 3.20, 3.40, 3.59, None],
          rail=[None] * 7 + [.60, .78, .99, 1.18, 1.40, 1.70, 1.98, 2.24, 2.47, 2.67, 2.86, 3.05, 3.25, 3.46, None],
          belt=[None, -.50, -.36, -.18, .01, .20, .37, .53, .71, .91, 1.15, 1.42, 1.71, 1.99, 2.25, 2.47, 2.66, 2.84, 3.01, 3.18, 3.38, None],
          crease=[None, -.20, -.11, 0, .13, .26, .39, .52, .70, .91, 1.15, 1.42, 1.70, 1.97, 2.22, 2.42, 2.60, 2.76, 2.91, 3.05, 3.19, None])
ACROSS = {1: (.265, .49, .68, .84), 2: (.25, .47, .66, .83), 3: (.235, .45, .645, .825), 4: (.225, .445, .655, .83), 5: (.24, .48, .735, .87), 6: (.27, .56, .855, .93)}  # where the lines between lie on the hood, as shares of its half width

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .700, .620, .540, .455, .365, .285, .200]
Z_ = [0, .20, .35, .45, .55, .65, .75, .80]
NOSE = [list(zip(Z_ + [.830, .858], [-.770, -.762, -.737, -.700, -.640, -.555, -.430, -.340, -.262, -.170])),
        list(zip(Z_ + [.842, .876], [-.784, -.776, -.753, -.720, -.663, -.580, -.458, -.368, -.262, -.170])),
        list(zip(Z_ + [.852, .885], [-.791, -.784, -.763, -.732, -.678, -.596, -.476, -.386, -.262, -.170])),
        list(zip(Z_ + [.858, .888], [-.795, -.790, -.772, -.745, -.695, -.616, -.498, -.408, -.262, -.170])),
        list(zip(Z_ + [.860, .888], [-.795, -.791, -.776, -.752, -.706, -.632, -.514, -.424, -.265, -.170])),
        list(zip(Z_ + [.856, .880], [-.792, -.789, -.777, -.757, -.714, -.644, -.528, -.438, -.280, -.180])),
        list(zip(Z_ + [.840, .866], [-.772, -.770, -.762, -.746, -.706, -.636, -.522, -.434, -.300, -.200]))]
LOW = dict(F=[0, .160, .315, .450, .575, .685, .775, .845], R=[.852, .795, .710, .590, .450, .300, .150, 0])  # places across the car of the columns, low on the nose and on the tail
SIDE_Y = [0, .770, .690, .610, .515, .400, .290, .200]
UNDER = [[-.1, .3, 2.0, 2.6, 2.9], [.004, .012, .012, .0005, .0005], [.002, .007, .007, .001, .0005]]  # the hollow just under the falling line: how far the first and second row stand back; it runs out with the line over the rear wheel
SIDE_IN = [0, 0, 0, 0, .001, .005, .024, .043]  # how far the side stands back from the plan below
SIDE = [[-.42, -.30, -.20, 0, .25, .50, .9, 1.9, 2.30, 2.60, 2.84, 3.0, 3.18, 3.32, 3.44], [.838, .862, .881, .896, .894, .883, .874, .873, .880, .895, .902, .900, .889, .872, .849]]
RISE = [(-.5, .345), (.42, .356), (.924, .379), (1.616, .406), (2.163, .437), (2.42, .463), (2.9, .505), (3.5, .575)]  # the line low on the doors that rises towards the rear bumper: a row of the cage lies on it
TAIL_Y = [0, .965, .890, .800, .690, .585, .480, .312]
TAIL = [[(0, 3.768), (.20, 3.762), (.36, 3.738), (.50, 3.697), (.60, 3.643), (.68, 3.585), (.75, 3.512), (.80, 3.430), (.832, 3.32)],
        [(0, 3.764), (.20, 3.759), (.365, 3.738), (.50, 3.702), (.60, 3.660), (.70, 3.597), (.775, 3.518), (.818, 3.430), (.846, 3.32)],
        [(0, 3.775), (.20, 3.771), (.36, 3.755), (.50, 3.727), (.615, 3.680), (.71, 3.636), (.79, 3.576), (.842, 3.482), (.868, 3.33)],
        [(0, 3.797), (.20, 3.793), (.36, 3.778), (.50, 3.752), (.615, 3.712), (.71, 3.672), (.80, 3.602), (.858, 3.498), (.883, 3.33)],
        [(0, 3.850), (.20, 3.846), (.36, 3.830), (.50, 3.802), (.63, 3.750), (.74, 3.694), (.825, 3.612), (.870, 3.508), (.892, 3.32)],
        [(0, 3.876), (.20, 3.871), (.36, 3.853), (.50, 3.822), (.64, 3.766), (.75, 3.690), (.826, 3.595), (.862, 3.490), (.884, 3.32)],
        [(0, 3.868), (.20, 3.863), (.36, 3.846), (.50, 3.816), (.62, 3.760), (.70, 3.704), (.77, 3.620), (.822, 3.50), (.858, 3.28)]]
CORNER = [(3.385, .835, .826), (3.420, .775, .845), (3.447, .705, .858), (3.465, .615, .868), (3.470, .530, .872), (3.460, .410, .858), (3.430, .260, .822)]  # down from the tip of the tail lamp


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {7: .25, 8: .5, 9: .7, **along(10, 15, .5), 15: .3, 16: .1}, ('j', 5): {8: .6, 9: 1., **along(10, 15, 1.2), 15: .8, 16: .3},
            ('j', 6): {}, ('j', 7): {2: .2, 3: .6, 4: 1., **along(5, 13, 1.4), 13: 1., 14: .6, 15: .2},
            ('i', 0): {**along(0, 3, .25), 3: .5, 4: .3}, ('i', 7): along(0, 3, .8), ('i', LAST): {**along(0, 3, 1.4), 3: 1.2, 4: .7, 5: .3},
            ('r', 5): along(K, K + 7, .5)}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


def line(q):
    q = np.array(q, float); f = [PchipInterpolator(q[:, 0], q[:, k]) for k in range(1, q.shape[1])]
    return lambda x: np.array([g(np.clip(x, q[0, 0], q[-1, 0])) for g in f])


def strokes():
    """the long lines of the body, each one stroke: which way it bends is fixed (made/lines.py bent), the places read only say where it lies"""
    xy = lambda q: [(v[0], v[1]) for v in q]; xz = lambda q: [(v[0], v[2]) for v in q]; two = lambda a, b: lambda x: np.array([a(x), b(x)])
    middle = bent(MIDDLE, (.47, .80, 3.18, 3.40), n=70, stiff=.00025)  # hood an arch, hollow at the foot of the windscreen, one arch from there over the roof to the lid
    return dict(middle=lambda x: np.array([middle(x)]), rail=two(bent(xy(RAIL), (.86, 3.02, 3.40), first=1, n=40, stiff=.002), bent(xz(RAIL), (1.05, 3.12))), bright=two(bent(xy(SHUT) + BELT + BEHIND), bent(xz(SHUT) + ACROSS_BELT)),
                upper=two(bent(xy(UPPER)), bent(xz(UPPER))), crease=two(bent(xy(CREASE), (2.05, 2.95)), bent(xz(CREASE), (.25, 2.35))), side=(lambda f: lambda x: np.array([f(x)]))(bent(list(zip(*SIDE)), (.25, 2.30))))


START = [(-.55, .30), (-.20, .33), (.05, .34), (.35, .38), (.70, .44), (1.0, .48)]  # how steeply the fender leaves the bright line across the car (fall for each metre out): as the hood arrives there


def fender():
    """the top of the fender: at every x one arch across the car, from the bright line to the upper edge of the lamp and behind that to the shoulder. It gets steeper all the way out and never flatter, so no hollow lies beside the line -> f(x, z): height, share of the way out"""
    G = strokes(); E = FRONT[5:] + CREASE[1:8]; y1, z1 = bent([(v[0], v[1]) for v in E]), bent([(v[0], v[2]) for v in E]); go = PchipInterpolator(*np.array(START).T)
    def at(x, z):
        a = G['bright'](x); h, w = a[0] - y1(x), z1(x) - a[1]; t = (z - a[1]) / w; s = np.minimum(go(np.clip(x, -.55, 1.)), h / w) * w; return a[0] - s * t - (h - s) * t * t, t
    return at


def targets(c):
    """where the surface should lie at every point of the cage, left half"""
    G = strokes(); mid, rail, belt, upper, crease = (G[k] for k in ('middle', 'rail', 'bright', 'upper', 'crease')); shut = belt; arch = fender(); P = np.full((c.n, 3), np.nan); put = lambda i, j, p: P.__setitem__(c.top[i, j], p)
    for j in range(COLUMNS): put(0, j, FRONT[j]); put(LAST, j, REAR[j])
    ease = lambda a, b: lambda i: a + (b - a) * (lambda t: t * t * (3 - 2 * t))(np.clip((i - 1) / 10, 0, 1)); lift, out = ease(.014, .006), ease(.012, .008)  # how full the shoulder is between the bright line and the crease
    for i in range(1, LAST):
        xm, xb, xc = AT['middle'][i], AT['belt'][i], AT['crease'][i]; ym = mid(xm)[0]; put(i, 0, (xm, ym, 0)); yc, zc = crease(xc); put(i, 7, (xc, yc, zc))
        if i <= 6:  # the hood: a flat arch across, that falls faster towards the fender
            ys, zs = shut(xb); put(i, 5, (xb, ys, zs))
            for j, t in enumerate(ACROSS[i], 1): x = xm + (xb - xm) * t ** 2.2; yk, zk = shut(x); top = mid(x)[0]; put(i, j, (x, top - (top - yk) * min(1, t * zs / zk) ** 2.4, t * zs))
            xm6, z6 = (xb + xc) / 2, (zs + zc) / 2 + out(i); put(i, 6, (xm6, arch(xm6, z6)[0], z6))
        else:
            xr = AT['rail'][i]; yr, zr = rail(xr); yb, zb = belt(xb); put(i, 3, (xr, yr, zr)); put(i, 5, (xb, yb, zb))
            for j, t in ((1, .34), (2, .68)): put(i, j, (xm + (xr - xm) * t ** 2.2, ym + (yr - ym) * t ** 2.1, zr * t))
            bow = np.interp(i, [7, 9, 12, 14, 16, 18, 20], [.005, .010, .013, .013, .008, .003, .002]); roll = np.interp(i, [16, 18, 20], [0, .15, .20]); put(i, 4, ((xr + xb) / 2, (yr + yb) / 2 + bow * .55 + roll * (yr - yb), (zr + zb) / 2 + bow))  # roll: behind the windows the foot of the pillar runs out into the fender in one arch, flat at the lid and steeper outwards
            a = np.array([(xb + xc) / 2, (yb + yc) / 2 + lift(i), (zb + zc) / 2 + out(i)]); w = np.clip((i - 11) / 3, 0, 1); xu = (xb + xc) / 2; put(i, 6, a * (1 - w) + np.array([xu, *upper(xu)]) * w)
    rising = lambda q: q[np.r_[True, q[1:, 0] > np.maximum.accumulate(q[:-1, 0]) + 1e-5]]; front, tail = ([line(rising(flow(q, 5, 40))) for q in L] for L in (NOSE, TAIL)); corner = COLUMNS - 1; side = G['side']; rise = line(RISE); turn = flow(CORNER, 4, len(CORNER))
    for r in range(1, ROWS):
        t = min(1, (r / 3.2) ** .9)
        for k in range(COLUMNS):  # the nose: from the edge of the hood to the opening for the wheel
            e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['F'][k] * t; w = max(0, (k - 4) / 3); y = NOSE_Y[r] * (1 - w) + ([None, .715, .650][r] if r < 3 else SIDE_Y[r]) * w; y = min(y, e[1] - .036) if r == 1 else y; P[c.ring[k, r]] = front[r - 1](z)[0], y, z
        for n in range(COLUMNS):  # the tail, from the tip of the lamp to the middle
            k = corner + LAST + n; e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['R'][n] * t; w = max(0, 1 - n / 4) ** 1.5; y = turn[r - 1][1] * w + TAIL_Y[r] * (1 - w)
            P[c.ring[k, r]] = (tail[r - 1](z)[0], y, z) if n else turn[r - 1]
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]]; low = a[0] + (b[0] - a[0]) * u; x = AT['crease'][i] * (1 - t) + low * t
            f = max(0, 1 - i / 2.5) ** 2; g = max(0, 1 - (LAST - i) / 6.5) ** 2; y0 = SIDE_Y[r]; y1 = crease(AT['crease'][i])[0]; y0 = rise(x)[0] if r == 5 else .5 * (rise(x)[0] + .600) if r == 4 else y0; y = min(y0, y1 - .052 * r) if r < 3 else y0; y = y * (1 - f - g) + a[1] * f + b[1] * g
            near, far = (max(0, 1 - q / 5) ** 2 for q in (i, LAST - i)); under = np.interp(x, UNDER[0], UNDER[r]) if r < 3 else SIDE_IN[r]; z = side(x)[0] - under; z += near * (a[2] - side(a[0])[0] + under) + far * (b[2] - side(b[0])[0] + under); P[c.ring[k, r]] = x, y, z
    P[c.middle, 2] = 0
    return P


ARCH_ = 3.  # how much every point of the top of the fender counts beside those of the lines
FAIR = .04  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c):
    """the cage whose surface goes through the targets"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    T = targets(c); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr()
    rows = [(c.top[:, j], .6) for j in range(COLUMNS)] + [(c.top[i], .6) for i in range(7)] + [(c.top[i, :4], .6) for i in range(7, STATIONS)] + [(c.top[i, 2:], .12) for i in range(7, STATIONS)] + [(c.ring[:, r], 1.) for r in range(1, ROWS)] + [(c.ring[k], .4 if k < c.K - COLUMNS - 1 else .1) for k in range(c.K)]
    D = [(q[n:n + 4], w) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 6; keep[c.top[:, 0]] = 4; keep[c.top[7:, 3]] = 3; keep[c.top[1:, 5]] = 3; keep[c.top[1:, 7]] = 3
    W = sp.diags(keep); C = np.stack([spsolve((B.T @ W @ B + FAIR * M.T @ M).tocsc(), B.T @ (keep * T[:, k])) for k, B in ((0, A), (1, A))] + [np.zeros(c.n)], 1); free = np.setdiff1d(np.arange(c.n), c.middle); B = Z[:, free]; m = M[:, free]; C[free, 2] = spsolve((B.T @ W @ B + FAIR * m.T @ m).tocsc(), B.T @ (keep * T[:, 2]))
    arch = fender(); every, out = f['A'].tocsr(), f['Z'].tocsr(); x, z = every @ C[:, 0], out @ C[:, 2]  # the heights once more, now with the whole top of the fender asked to lie on its arch and not only its middle line
    k = np.nonzero((x > -.50) & (x < .55) & (z > .45))[0]; Y, t = arch(x[k], z[k]); near = (t > .04) & (t < .88) & (np.abs(every[k] @ C[:, 1] - Y) < .035); k, Y = k[near], Y[near]; w = ARCH_ * np.clip((.55 - x[k]) / .35, 0, 1) * np.clip((x[k] + .50) / .1, 0, 1); keep[c.top[1:6, 6]] = .05
    W, E = sp.diags(keep), every[k]; C[:, 1] = spsolve((A.T @ W @ A + FAIR * M.T @ M + E.T @ sp.diags(w) @ E).tocsc(), A.T @ (keep * T[:, 1]) + E.T @ (w * Y)); return C


def surface(level=5, relief=()):
    from surface import Surface
    return Surface(sys.modules[__name__], points(cage()), relief, level)


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.6; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1))
    views = [((-4.6, 1.45, 3.6), (1.0, .66, 0), 23), ((8.1, 1.6, 3.6), (2.1, .66, 0), 23), ((mid, .9, 13), (mid, .72, 0), 13), ((-9, 1.0, 0), (0, .72, 0), 12), ((13, 1.1, 0), (3, .74, 0), 12), ((mid, 13, .01), (mid, 0, 0), 14)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(900, 480))
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
