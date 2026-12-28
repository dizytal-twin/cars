"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The lines below were read from eight photographs whose cameras were solved together (made/photo.py; notes.md says which): each is a line one can see on the car.
points() asks the surface, not the cage, to go through them: the cage is solved for (least squares) and drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from lines import bent, flow

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 2.975
RADIUS, TYRE = .334, dict(F=.245, R=.275)  # 245/45 R18 in front, 275/40 R18 behind: both .339 free, a little less under load
HALF = dict(F=.8025, R=.801)  # half the tracks: 1605 in front; behind 1630 with the narrow wheel, 1602 with this wider one (its middle lies 14 mm further in)
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8
LAST = STATIONS - 1

# ---- lines along the car. MIDDLE (x, y); the others (x, y, z)
MIDDLE = [(-.795, .757), (-.73, .794), (-.60, .843), (-.45, .882), (-.30, .912), (-.15, .936), (0, .956), (.20, .983), (.36, 1.001), (.46, 1.008), (.53, 1.012), (.60, 1.025), (.66, 1.049), (.75, 1.095), (.884, 1.168), (1.02, 1.242), (1.21, 1.341), (1.32, 1.385), (1.45, 1.416), (1.62, 1.442), (1.88, 1.462), (2.08, 1.467), (2.33, 1.462),
          (2.53, 1.448), (2.70, 1.424), (2.87, 1.383), (3.05, 1.313), (3.24, 1.225), (3.40, 1.153), (3.50, 1.115), (3.58, 1.092), (3.72, 1.067), (3.86, 1.044), (3.96, 1.027), (4.040, 1.010)]
RAIL = [(.66, .988, .738), (.85, 1.082, .714), (1.05, 1.193, .676), (1.25, 1.293, .631), (1.45, 1.360, .602), (1.65, 1.394, .588), (1.95, 1.416, .579), (2.25, 1.414, .573), (2.55, 1.391, .567), (2.82, 1.340, .564), (3.05, 1.260, .573), (3.25, 1.164, .600), (3.45, 1.080, .625), (3.67, 1.030, .620), (3.92, 1.002, .550)]
SHUT = [(-.60, .764, .672), (-.50, .784, .738), (-.40, .814, .770), (-.27, .850, .793), (-.135, .875, .806), (.02, .897, .812), (.18, .914, .817), (.33, .929, .820), (.49, .942, .821), (.62, .949, .823)]  # a line of the cage close outside the gap of the hood
BELT = [(.80, .954), (1.10, .965), (1.356, .974), (1.87, .994), (2.20, 1.006), (2.55, 1.014), (2.915, 1.019)]  # and on under the windows (x, y)
BEHIND = [(3.10, 1.015), (3.30, 1.000), (3.55, .970), (3.83, .940)]  # behind the windows the shoulder of the body goes on from it
ACROSS_BELT = [(.80, .826), (1.10, .832), (1.50, .835), (1.87, .834), (2.20, .826), (2.55, .811), (2.75, .797), (2.915, .782), (3.10, .770), (3.30, .754), (3.55, .724), (3.83, .680)]  # how far out it lies there (x, z)
UPPER = [(1.6, .945, .877), (2.1, .960, .874), (2.55, .970, .872), (2.9, .972, .868), (3.15, .970, .858), (3.35, .963, .840), (3.72, .935, .772)]  # half way between the windows and the shoulder, over the rear wheel
CREASE = [(-.308, .739, .872), (-.20, .770, .894), (-.05, .800, .910), (.15, .825, .920), (.40, .843, .923), (.75, .853, .922), (1.1, .862, .920), (1.6, .875, .918), (2.1, .889, .917), (2.5, .899, .920), (2.8, .903, .924), (3.05, .905, .920), (3.33, .904, .890), (3.605, .897, .802)]  # the shoulder: from the outer tip of the head lamp through the handles to the tip of the tail lamp
FRONT = [(-.795, .757, 0), (-.790, .757, .18), (-.772, .754, .33), (-.752, .742, .455), (-.700, .750, .558), (-.600, .764, .665), (-.460, .775, .775), (-.308, .737, .873)]  # over the two grilles, then along the upper edge of the lamp to its outer tip
REAR = [(4.040, 1.010, 0), (4.032, 1.009, .18), (4.006, 1.006, .345), (3.950, .999, .505), (3.890, .984, .607), (3.845, .958, .690), (3.750, .936, .752), (3.605, .900, .806)]  # the edge of the lid, which fades into the fender over the tail lamp
AT = dict(middle=[None, -0.7, -0.53, -0.32, -0.08, 0.16, 0.36, 0.51, 0.705, 0.931, 1.167, 1.464, 1.813, 2.141, 2.448, 2.715, 2.982, 3.228, 3.464, 3.679, 3.874, None],
          rail=[None, None, None, None, None, None, None, 0.603, 0.797, 1.033, 1.238, 1.484, 1.813, 2.12, 2.407, 2.654, 2.869, 3.084, 3.3, 3.515, 3.741, None],
          belt=[None, -0.53, -0.38, -0.2, 0, 0.2, 0.38, 0.541, 0.736, 0.951, 1.197, 1.484, 1.802, 2.11, 2.387, 2.623, 2.828, 3.023, 3.207, 3.402, 3.618, None],
          crease=[None, -0.21, -0.1, 0.02, 0.15, 0.28, 0.41, 0.541, 0.726, 0.951, 1.197, 1.484, 1.792, 2.09, 2.356, 2.582, 2.777, 2.951, 3.115, 3.289, 3.474, None])
ACROSS = {1: (.265, .49, .68, .84), 2: (.25, .47, .66, .83), 3: (.235, .45, .645, .825), 4: (.22, .43, .63, .82), 5: (.205, .41, .62, .82), 6: (.205, .41, .62, .82)}  # where the lines between lie on the hood, as shares of its half width

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .715, .640, .550, .450, .355, .280, .215]
Z_ = [0, .20, .35, .45, .55, .65, .75, .80]
NOSE = [list(zip(Z_ + [.845, .880], [-.800, -.793, -.775, -.750, -.708, -.645, -.550, -.480, -.390, -.270])),
        list(zip(Z_ + [.850, .897], [-.822, -.815, -.795, -.767, -.725, -.665, -.580, -.520, -.435, -.270])),
        list(zip(Z_ + [.855, .907], [-.838, -.831, -.811, -.785, -.747, -.695, -.622, -.575, -.495, -.270])),
        list(zip(Z_ + [.858, .912], [-.845, -.839, -.822, -.800, -.770, -.727, -.670, -.635, -.580, -.300])),
        list(zip(Z_ + [.862, .912], [-.846, -.840, -.825, -.805, -.778, -.738, -.682, -.646, -.588, -.310])),
        list(zip(Z_ + [.860, .905], [-.850, -.844, -.829, -.810, -.783, -.743, -.687, -.650, -.588, -.320])),
        list(zip(Z_ + [.850, .890], [-.830, -.824, -.810, -.790, -.763, -.723, -.665, -.628, -.565, -.330]))]
LOW = dict(F=[0, .165, .330, .470, .600, .715, .800, .862], R=[.858, .775, .690, .560, .425, .285, .140, 0])  # places across the car of the columns, low on the nose and on the tail
SIDE_Y = [0, .755, .680, .590, .490, .385, .275, .185]
SIDE_IN = [0, .0105, .004, 0, .004, .012, .028, .046]  # how far the side stands back from the plan below
SIDE = [[-.45, -.30, -.20, 0, .40, .90, 1.9, 2.4, 2.70, 2.975, 3.15, 3.33, 3.48, 3.62], [.875, .905, .918, .927, .925, .918, .918, .922, .930, .934, .932, .922, .905, .880]]
TAIL_Y = [0, .960, .885, .800, .690, .585, 0.430, .283]
TAIL = [[(0, 4.030), (.20, 4.023), (.36, 4.000), (.50, 3.958), (.60, 3.912), (.69, 3.850), (.76, 3.775), (.812, 3.685), (.846, 3.55)],
        [(0, 4.012), (.20, 4.007), (.365, 3.990), (.50, 3.964), (.60, 3.930), (.70, 3.872), (.78, 3.785), (.838, 3.670), (.872, 3.53)],
        [(0, 4.005), (.20, 4.000), (.36, 3.984), (.50, 3.960), (.615, 3.927), (.71, 3.882), (.80, 3.810), (.850, 3.720), (.892, 3.53)],
        [(0, 4.020), (.20, 4.015), (.36, 4.000), (.50, 3.978), (.615, 3.948), (.71, 3.908), (.80, 3.840), (.860, 3.755), (.904, 3.55)],
        [(0, 4.082), (.20, 4.078), (.36, 4.064), (.50, 4.040), (.63, 4.005), (.76, 3.945), (.83, 3.882), (.875, 3.795), (.910, 3.55)],
        [(0, 4.076), (.20, 4.071), (.36, 4.056), (.50, 4.029), (.647, 3.983), (.76, 3.923), (.83, 3.858), (.873, 3.765), (.908, 3.55)],
        [(0, 4.050), (.20, 4.045), (.36, 4.030), (.50, 4.000), (.647, 3.953), (.74, 3.897), (.81, 3.827), (.855, 3.735), (.892, 3.55)]]
CORNER = [(3.625, .862, .812), (3.645, .800, .838), (3.655, .720, .862), (3.655, .635, .878), (3.650, .575, .884), (3.625, .425, .882), (3.580, .255, .862)]  # down from the tip of the tail lamp


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {**along(7, 10, .7), **along(10, 15, .5), 15: .3, 16: .1}, ('j', 5): {7: .5, **along(8, 15, 1.2), 15: .8, 16: .3},
            ('j', 6): {}, ('j', 7): {5: .4, 6: 1., 7: 1.8, **along(8, 17, 2.3), 17: 1.4, 18: .5},
            ('i', 0): {**along(0, 3, .25), 3: .2, 4: .1}, ('i', 7): along(0, 3, .8), ('i', LAST): {**along(0, 3, 1.4), 3: 1.2, 4: .7, 5: .3},
            ('r', 5): along(K, K + 7, .5)}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


def line(q):
    q = np.array(q, float); f = [PchipInterpolator(q[:, 0], q[:, k]) for k in range(1, q.shape[1])]
    return lambda x: np.array([g(np.clip(x, q[0, 0], q[-1, 0])) for g in f])


def strokes():
    """the long lines of the body, each one stroke: which way it bends is fixed (made/lines.py bent), the places read only say where it lies"""
    xy = lambda q: [(v[0], v[1]) for v in q]; xz = lambda q: [(v[0], v[2]) for v in q]; two = lambda a, b: lambda x: np.array([a(x), b(x)])
    middle = bent(MIDDLE, (.46, .70, 3.44, 3.64), n=60, stiff=.0008)  # hood an arch, hollow at the foot of the windscreen, one arch from there over the roof to the lid
    return dict(middle=lambda x: np.array([middle(x)]), rail=two(bent(xy(RAIL), (.95, 3.23), first=1, n=40, stiff=.002), bent(xz(RAIL), (1.15, 3.33))), bright=two(bent(xy(SHUT) + BELT + BEHIND), bent(xz(SHUT) + ACROSS_BELT)),
                upper=two(bent(xy(UPPER)), bent(xz(UPPER))), crease=two(bent(xy(CREASE)), bent(xz(CREASE))), side=(lambda f: lambda x: np.array([f(x)]))(bent(list(zip(*SIDE)), (.30, 2.45))))


START = [(-.55, .20), (-.20, .25), (.05, .30), (.35, .38), (.70, .44), (1.0, .48)]  # how steeply the fender leaves the bright line across the car (fall for each metre out): as the hood arrives there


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
            for j, t in enumerate(ACROSS[i], 1): x = xm + (xb - xm) * t ** 2.2; yk, zk = shut(x); top = mid(x)[0]; put(i, j, (x, top - (top - yk) * min(1, t * zs / zk) ** 3.0, t * zs))
            xm6, z6 = (xb + xc) / 2, (zs + zc) / 2 + out(i); put(i, 6, (xm6, arch(xm6, z6)[0], z6))
        else:
            xr = AT['rail'][i]; yr, zr = rail(xr); yb, zb = belt(xb); put(i, 3, (xr, yr, zr)); put(i, 5, (xb, yb, zb))
            for j, t in ((1, .34), (2, .68)): put(i, j, (xm + (xr - xm) * t ** 2.2, ym + (yr - ym) * t ** 2.1, zr * t))
            bow = np.interp(i, [7, 9, 12, 14, 16, 18, 20], [.002, .007, .013, .013, .008, .003, .002]); roll = np.interp(i, [16, 18, 20], [0, .15, .20]); put(i, 4, ((xr + xb) / 2, (yr + yb) / 2 + bow * .55 + roll * (yr - yb), (zr + zb) / 2 + bow))  # roll: behind the windows the foot of the pillar runs out into the fender in one arch, flat at the lid and steeper outwards
            a = np.array([(xb + xc) / 2, (yb + yc) / 2 + lift(i), (zb + zc) / 2 + out(i)]); w = np.clip((i - 11) / 3, 0, 1); xu = (xb + xc) / 2; put(i, 6, a * (1 - w) + np.array([xu, *upper(xu)]) * w)
    rising = lambda q: q[np.r_[True, q[1:, 0] > np.maximum.accumulate(q[:-1, 0]) + 1e-5]]; front, tail = ([line(rising(flow(q, 5, 40))) for q in L] for L in (NOSE, TAIL)); corner = COLUMNS - 1; side = G['side']; turn = flow(CORNER, 4, len(CORNER))
    for r in range(1, ROWS):
        t = min(1, (r / 3.2) ** .9)
        for k in range(COLUMNS):  # the nose: from the edge of the hood to the opening for the wheel
            e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['F'][k] * t; w = max(0, (k - 4) / 3); y = NOSE_Y[r] * (1 - w) + ([None, .715, .650][r] if r < 3 else SIDE_Y[r]) * w; P[c.ring[k, r]] = front[r - 1](z)[0], y, z
        for n in range(COLUMNS):  # the tail, from the tip of the lamp to the middle
            k = corner + LAST + n; e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['R'][n] * t; w = max(0, 1 - n / 3); y = TAIL_Y[r]
            if r < 4: y = [None, turn[0][1], turn[1][1], turn[2][1]][r] * w + y * (1 - w)
            P[c.ring[k, r]] = (tail[r - 1](z)[0], y, z) if n else turn[r - 1]
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]]; low = a[0] + (b[0] - a[0]) * u; x = AT['crease'][i] * (1 - t) + low * t
            f = max(0, 1 - i / 2.5) ** 2; g = max(0, 1 - (LAST - i) / 3.5) ** 2; y0 = SIDE_Y[r]; y1 = crease(AT['crease'][i])[0]; y = min(y0, y1 - .055 * r) if r < 3 else y0; y = y * (1 - f - g) + a[1] * f + b[1] * g
            near, far = (max(0, 1 - q / 5) ** 2 for q in (i, LAST - i)); z = side(x)[0] - SIDE_IN[r]; z += near * (a[2] - side(a[0])[0] + SIDE_IN[r]) + far * (b[2] - side(b[0])[0] + SIDE_IN[r]); P[c.ring[k, r]] = x, y, z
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
