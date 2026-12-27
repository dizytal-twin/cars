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

WHEELBASE = 2.939
RADIUS, TYRE = .334, dict(F=.245, R=.245)  # 245/45 R18: .339 free, a little less under load
HALF = dict(F=.802, R=.804)  # half the tracks: 1604 and 1608 mm
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8
LAST = STATIONS - 1

# ---- lines along the car. MIDDLE (x, y); the others (x, y, z)
MIDDLE = [(-.800, .800), (-.74, .820), (-.60, .867), (-.45, .910), (-.30, .942), (-.15, .966), (0, .984), (.20, 1.003), (.36, 1.012), (.46, 1.012), (.52, 1.012), (.58, 1.020), (.65, 1.047), (.75, 1.102), (.884, 1.177), (1.02, 1.253), (1.21, 1.350), (1.30, 1.383), (1.43, 1.415), (1.60, 1.440), (1.85, 1.457), (2.05, 1.460), (2.30, 1.452),
          (2.50, 1.438), (2.663, 1.416), (2.83, 1.376), (3.011, 1.307), (3.193, 1.222), (3.333, 1.150), (3.42, 1.108), (3.50, 1.083), (3.62, 1.072), (3.754, 1.062), (3.87, 1.053), (3.952, 1.045)]
RAIL = [(.60, .990, .738), (.80, 1.078, .714), (1.0, 1.198, .674), (1.2, 1.303, .630), (1.4, 1.368, .604), (1.6, 1.401, .590), (1.9, 1.420, .582), (2.2, 1.417, .578), (2.5, 1.393, .574), (2.75, 1.345, .572), (3.0, 1.262, .580), (3.2, 1.158, .612), (3.40, 1.088, .636), (3.62, 1.043, .630), (3.848, 1.008, .560)]
SHUT = [(-.660, .745, .660), (-.50, .784, .722), (-.35, .815, .757), (-.20, .841, .779), (0, .870, .795), (.20, .894, .801), (.40, .915, .800), (.58, .932, .795)]  # a line of the cage along the hood, near its edge; no line of the car
BELT = [(.726, .945), (1.04, .971), (1.50, .997), (1.83, 1.012), (2.13, 1.021), (2.43, 1.027), (2.70, 1.030), (2.94, 1.031)]  # and on under the windows (x, y)
BEHIND = [(3.10, 1.031), (3.30, 1.026), (3.50, 1.008), (3.755, .970)]  # behind the windows the shoulder of the body goes on from it
ACROSS_BELT = [(.726, .789), (1.04, .793), (1.50, .797), (1.83, .797), (2.13, .795), (2.43, .790), (2.70, .784), (2.94, .778), (3.10, .775), (3.30, .770), (3.50, .757), (3.755, .708)]  # how far out it lies there (x, z)
UPPER = [(1.6, .960, .860), (2.1, .972, .857), (2.55, .977, .854), (2.9, .976, .852), (3.15, .973, .846), (3.35, .967, .834), (3.660, .938, .788)]  # half way between the windows and the shoulder, over the rear wheel
CREASE = [(-.365, .752, .828), (-.25, .781, .862), (-.10, .806, .882), (.10, .830, .892), (.35, .851, .895), (.70, .871, .895), (1.1, .887, .894), (1.6, .900, .893), (2.1, .906, .892), (2.5, .908, .893), (2.8, .908, .895), (3.05, .907, .893), (3.28, .903, .880), (3.50, .896, .848)]  # the shoulder: from the outer tip of the head lamp through the handles to the tip of the tail lamp
FRONT = [(-.800, .800, 0), (-.794, .798, .18), (-.777, .789, .33), (-.750, .769, .45), (-.746, .727, .545), (-.668, .742, .655), (-.535, .765, .758), (-.365, .752, .828)]  # over the grille, down to the inner tip of the lamp, then along its upper edge to its outer tip
REAR = [(3.952, 1.045, 0), (3.944, 1.043, .18), (3.920, 1.036, .345), (3.862, 1.018, .515), (3.815, .998, .620), (3.755, .970, .708), (3.655, .935, .786), (3.50, .896, .848)]  # the edge of the lid, which fades into the fender over the tail lamp
AT = dict(middle=[None, -.70, -.53, -.32, -.08, .16, .36, .51, .70, .92, 1.15, 1.44, 1.78, 2.10, 2.40, 2.66, 2.92, 3.16, 3.39, 3.60, 3.79, None],
          rail=[None] * 7 + [.60, .79, 1.02, 1.22, 1.46, 1.78, 2.08, 2.36, 2.60, 2.81, 3.02, 3.23, 3.44, 3.66, None],
          belt=[None, -.53, -.38, -.20, 0, .20, .38, .54, .73, .94, 1.18, 1.46, 1.77, 2.07, 2.34, 2.57, 2.77, 2.96, 3.14, 3.33, 3.54, None],
          crease=[None, -.27, -.16, -.03, .11, .25, .39, .53, .72, .94, 1.18, 1.46, 1.76, 2.05, 2.31, 2.53, 2.72, 2.89, 3.05, 3.20, 3.35, None])
ACROSS = {1: (.265, .49, .68, .84), 2: (.25, .47, .66, .83), 3: (.235, .45, .645, .825), 4: (.22, .43, .63, .82), 5: (.205, .41, .62, .82), 6: (.205, .41, .62, .82)}  # where the lines between lie on the hood, as shares of its half width

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .715, .640, .550, .450, .355, .280, .215]
Z_ = [0, .20, .35, .45, .55, .65, .75, .80]
NOSE = [list(zip(Z_ + [.840, .872], [-.845, -.838, -.818, -.790, -.745, -.675, -.565, -.480, -.392, -.270])),
        list(zip(Z_ + [.846, .890], [-.850, -.844, -.826, -.800, -.757, -.692, -.598, -.535, -.448, -.270])),
        list(zip(Z_ + [.850, .899], [-.852, -.847, -.830, -.807, -.769, -.710, -.622, -.562, -.475, -.270])),
        list(zip(Z_ + [.852, .902], [-.853, -.848, -.832, -.812, -.780, -.727, -.643, -.583, -.500, -.275])),
        list(zip(Z_ + [.853, .899], [-.856, -.851, -.836, -.818, -.789, -.740, -.659, -.602, -.522, -.285])),
        list(zip(Z_ + [.853, .892], [-.857, -.852, -.838, -.820, -.792, -.744, -.664, -.606, -.532, -.300])),
        list(zip(Z_ + [.843, .876], [-.837, -.832, -.818, -.800, -.772, -.724, -.645, -.586, -.512, -.310]))]
LOW = dict(F=[0, .165, .330, .470, .600, .715, .800, .862], R=[.858, .775, .690, .560, .425, .285, .140, 0])  # places across the car of the columns, low on the nose and on the tail
SIDE_Y = [0, .755, .680, .590, .490, .385, .275, .185]
SIDE_IN = [0, .006, .001, 0, .004, .012, .028, .046]  # how far the side stands back from the plan below
SIDE = [[-.45, -.30, -.20, 0, .40, .90, 1.9, 2.4, 2.70, 2.94, 3.12, 3.30, 3.45, 3.58], [.852, .884, .900, .908, .902, .897, .898, .908, .919, .924, .922, .911, .894, .872]]
TAIL_Y = [0, .960, .885, .800, .690, .585, 0.430, .300]
TAIL = [[(0, 3.966), (.20, 3.960), (.36, 3.934), (.50, 3.888), (.60, 3.838), (.69, 3.777), (.76, 3.705), (.812, 3.620), (.846, 3.50)],
        [(0, 3.984), (.20, 3.978), (.365, 3.947), (.50, 3.901), (.60, 3.848), (.70, 3.776), (.78, 3.688), (.838, 3.580), (.868, 3.46)],
        [(0, 3.988), (.20, 3.983), (.36, 3.959), (.50, 3.919), (.615, 3.873), (.71, 3.821), (.80, 3.747), (.850, 3.655), (.886, 3.46)],
        [(0, 4.006), (.20, 4.001), (.36, 3.985), (.50, 3.960), (.615, 3.927), (.71, 3.885), (.80, 3.820), (.860, 3.725), (.899, 3.48)],
        [(0, 4.070), (.20, 4.065), (.36, 4.050), (.50, 4.026), (.63, 3.992), (.76, 3.940), (.83, 3.872), (.875, 3.770), (.904, 3.48)],
        [(0, 4.080), (.20, 4.075), (.36, 4.060), (.50, 4.032), (.647, 3.985), (.76, 3.925), (.83, 3.855), (.873, 3.740), (.900, 3.48)],
        [(0, 4.060), (.20, 4.055), (.36, 4.040), (.50, 4.010), (.647, 3.960), (.74, 3.903), (.81, 3.828), (.855, 3.720), (.884, 3.48)]]
CORNER = [(3.535, .858, .857), (3.560, .795, .872), (3.575, .720, .884), (3.576, .635, .892), (3.572, .575, .894), (3.545, .425, .889), (3.500, .255, .866)]  # down from the tip of the tail lamp


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {**along(7, 10, .7), **along(10, 15, .5), 15: .3, 16: .1}, ('j', 5): {7: .5, **along(8, 15, 1.2), 15: .8, 16: .3},
            ('j', 6): {}, ('j', 7): {6: .1, 7: .2, 8: .3, **along(9, 17, .4), 17: .3, 18: .2},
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
    middle = bent(MIDDLE, (.46, .70, 3.36, 3.56), n=60, stiff=.0008)  # hood an arch, hollow at the foot of the windscreen, one arch from there over the roof to the lid
    return dict(middle=lambda x: np.array([middle(x)]), rail=two(bent(xy(RAIL), (.95, 3.15), first=1, n=40, stiff=.002), bent(xz(RAIL), (1.15, 3.25))), bright=two(bent(xy(SHUT) + BELT + BEHIND), bent(xz(SHUT) + ACROSS_BELT)),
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
            for j, t in enumerate(ACROSS[i], 1): x = xm + (xb - xm) * t ** 2.2; yk, zk = shut(x); top = mid(x)[0]; put(i, j, (x, top - (top - yk) * min(1, t * zs / zk) ** 2.4, t * zs))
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
