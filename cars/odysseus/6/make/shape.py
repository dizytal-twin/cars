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

WHEELBASE = 2.924
RADIUS, TYRE = .345, dict(F=.245, R=.245)  # 245/45 R19: .3515 free, a little less under load
HALF = dict(F=.815, R=.8085)  # half the tracks: 1630 and 1617 mm
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8
LAST = STATIONS - 1

# ---- lines along the car. MIDDLE (x, y); the others (x, y, z)
MIDDLE = [(-.885, .742), (-.845, .775), (-.784, .813), (-.72, .846), (-.636, .879), (-.524, .913), (-.30, .955), (-.02, .984), (.20, .998), (.36, 1.004), (.46, 1.007), (.52, 1.046), (.593, 1.096), (.816, 1.229), (.983, 1.318), (1.177, 1.393), (1.317, 1.425), (1.539, 1.452), (1.789, 1.463), (1.928, 1.464), (2.206, 1.455),
          (2.484, 1.428), (2.65, 1.400), (2.761, 1.367), (2.928, 1.312), (3.149, 1.224), (3.316, 1.155), (3.454, 1.104), (3.593, 1.079), (3.703, 1.067), (3.80, 1.055), (3.889, 1.043)]
RAIL = [(.62, 1.000, .735), (.80, 1.108, .700), (1.0, 1.236, .655), (1.2, 1.338, .620), (1.4, 1.390, .606), (1.6, 1.416, .602), (1.9, 1.427, .600), (2.2, 1.416, .600), (2.5, 1.383, .600), (2.75, 1.325, .604), (3.0, 1.234, .622), (3.2, 1.157, .640), (3.40, 1.090, .654), (3.62, 1.047, .638), (3.815, 1.022, .51)]
SHUT = [(-.640, .777, .698), (-.53, .818, .722), (-.42, .855, .743), (-.26, .893, .765), (0, .929, .786), (.28, .949, .799), (.55, .966, .806)]  # a line of the cage along the hood, near its edge; no line of the car
BELT = [(.70, .983), (1.10, 1.007), (1.50, 1.017), (1.83, 1.023), (2.19, 1.030), (2.50, 1.034), (2.70, 1.036), (2.94, 1.037)]  # and on under the windows (x, y)
BEHIND = [(3.10, 1.036), (3.30, 1.032), (3.50, 1.023), (3.715, 1.002)]  # behind the windows the shoulder of the body goes on from it
ACROSS_BELT = [(.70, .806), (1.10, .813), (1.50, .816), (1.83, .813), (2.19, .802), (2.50, .789), (2.70, .778), (2.94, .762), (3.10, .751), (3.30, .738), (3.50, .721), (3.715, .69)]  # how far out it lies there (x, z)
UPPER = [(1.6, .984, .843), (2.1, .990, .840), (2.55, .993, .828), (2.9, .990, .812), (3.15, .986, .801), (3.35, .982, .785), (3.60, .980, .748)]  # half way between the windows and the shoulder, over the rear wheel: a little hollow, so that the shoulder stands up as an edge
CREASE = [(-.403, .780, .846), (-.36, .816, .852), (-.306, .848, .855), (-.22, .880, .856), (-.143, .898, .855), (0, .911, .853), (.13, .917, .852), (.35, .922, .853), (.63, .926, .856), (1.1, .935, .859), (1.6, .947, .861), (2.1, .960, .862), (2.5, .970, .866), (2.75, .975, .871), (2.92, .976, .872), (3.14, .973, .864), (3.35, .967, .840), (3.55, .957, .800)]  # the shoulder: from the outer tip of the head lamp over the front wheel, calm along the doors, to the tip of the tail lamp
FRONT = [(-.885, .742, 0), (-.879, .741, .18), (-.858, .739, .33), (-.808, .736, .43), (-.752, .745, .56), (-.685, .757, .66), (-.575, .768, .757), (-.403, .780, .846)]  # over the grille to the inner tip of the lamp, then along its upper edge to its outer tip
REAR = [(3.889, 1.043, 0), (3.882, 1.041, .18), (3.862, 1.034, .34), (3.815, 1.022, .51), (3.775, 1.013, .605), (3.715, 1.002, .69), (3.640, .984, .752), (3.55, .957, .800)]  # the edge of the lid, which runs down over the fender to the tip of the tail lamp
AT = dict(middle=[None, -.78, -.60, -.38, -.13, .12, .32, .46, .66, .89, 1.13, 1.43, 1.78, 2.10, 2.40, 2.66, 2.92, 3.16, 3.39, 3.60, 3.77, None],
          rail=[None] * 7 + [.62, .80, 1.02, 1.22, 1.46, 1.78, 2.08, 2.36, 2.60, 2.81, 3.02, 3.23, 3.44, 3.65, None],
          belt=[None, -.55, -.42, -.24, -.03, .18, .37, .54, .73, .94, 1.18, 1.46, 1.77, 2.07, 2.34, 2.57, 2.77, 2.96, 3.14, 3.33, 3.53, None],
          crease=[None, -.31, -.21, -.08, .07, .22, .37, .53, .72, .94, 1.18, 1.46, 1.76, 2.05, 2.31, 2.53, 2.72, 2.89, 3.05, 3.21, 3.38, None])
ACROSS = {1: (.265, .49, .68, .84), 2: (.25, .47, .66, .83), 3: (.235, .45, .645, .825), 4: (.225, .445, .66, .835), 5: (.225, .455, .69, .85), 6: (.235, .48, .73, .87)}  # where the lines between lie on the hood, as shares of its half width

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .700, .635, .550, .450, .355, .280, .215]
Z_ = [0, .20, .35, .45, .55, .65, .75, .80]
NOSE = [list(zip(Z_ + [.845, .880], [-.897, -.890, -.866, -.835, -.788, -.722, -.622, -.560, -.452, -.350])),
        list(zip(Z_ + [.862, .905], [-.915, -.908, -.885, -.855, -.812, -.752, -.668, -.610, -.505, -.360])),
        list(zip(Z_ + [.875, .918], [-.925, -.918, -.896, -.868, -.828, -.774, -.697, -.645, -.532, -.360])),
        list(zip(Z_ + [.882, .920], [-.932, -.925, -.904, -.878, -.841, -.793, -.726, -.680, -.565, -.360])),
        list(zip(Z_ + [.884, .917], [-.935, -.928, -.907, -.882, -.846, -.800, -.737, -.694, -.580, -.365])),
        list(zip(Z_ + [.885, .914], [-.934, -.927, -.906, -.881, -.845, -.800, -.738, -.696, -.582, -.370])),
        list(zip(Z_ + [.872, .900], [-.912, -.905, -.884, -.859, -.823, -.778, -.716, -.674, -.560, -.380]))]
LOW = dict(F=[0, .165, .330, .470, .600, .715, .800, .862], R=[.858, .775, .690, .560, .425, .285, .140, 0])  # places across the car of the columns, low on the nose and on the tail
SIDE_DOWN = [0, .060, .165, .315, .480, .640, .815, 1]  # where the rows lie between the shoulder and the lower edge
BEHIND_DOWN = [0, .060, .165, .300, .430, .565, .760, 1]  # the same behind the rear wheel: there the edge of the bumper runs forwards to the opening for the wheel
FLOOR = [(-.55, .205), (-.40, .180), (.40, .172), (1.4, .174), (2.52, .192), (3.33, .226), (3.60, .262)]  # the lower edge (x, y)
SIDE_IN = dict(wheel=[0, .024, .004, 0, .003, .010, .016, .048], door=[0, .013, .001, 0, .008, .015, .006, .040])  # how far the side stands back from the plan below: over a wheel a blister, that leaves the shoulder flat and falls steep; along the doors a calm sheet, a little drawn in above the sill
SIDE = [[-.45, -.30, -.15, 0, .15, .30, .50, .75, 1.2, 1.7, 2.1, 2.35, 2.60, 2.78, 2.92, 3.08, 3.25, 3.42, 3.58], [.888, .914, .931, .938, .936, .926, .909, .900, .898, .899, .902, .910, .927, .938, .941, .939, .929, .911, .886]]
BLISTER = (.36, .78)  # so near the axle the section is that of the wheel, so far off that of the door
TAIL_Y = [0, .970, .885, .790, .665, .590, .430, .300]
TAIL = [[(0, 3.915), (.20, 3.909), (.36, 3.888), (.50, 3.852), (.60, 3.812), (.69, 3.752), (.75, 3.692), (.79, 3.630), (.82, 3.52)],
        [(0, 3.945), (.20, 3.940), (.365, 3.918), (.50, 3.884), (.615, 3.836), (.70, 3.782), (.76, 3.728), (.81, 3.655), (.858, 3.50)],
        [(0, 3.945), (.20, 3.940), (.36, 3.920), (.50, 3.888), (.615, 3.845), (.71, 3.787), (.78, 3.718), (.83, 3.643), (.885, 3.48)],
        [(0, 3.955), (.20, 3.950), (.36, 3.930), (.50, 3.900), (.615, 3.860), (.71, 3.807), (.80, 3.725), (.85, 3.645), (.905, 3.47)],
        [(0, 4.022), (.20, 4.017), (.36, 3.999), (.50, 3.970), (.63, 3.924), (.76, 3.846), (.83, 3.768), (.875, 3.675), (.915, 3.47)],
        [(0, 4.012), (.20, 4.007), (.36, 3.989), (.50, 3.960), (.647, 3.908), (.76, 3.830), (.83, 3.750), (.873, 3.655), (.912, 3.47)],
        [(0, 3.985), (.20, 3.980), (.36, 3.962), (.50, 3.933), (.647, 3.881), (.74, 3.820), (.81, 3.745), (.855, 3.645), (.892, 3.47)]]
CORNER = [(3.585, .905, .828), (3.605, .835, .853), (3.612, .755, .872), (3.608, .665, .886), (3.600, .578, .897), (3.570, .430, .894), (3.520, .280, .870)]  # down from the tip of the tail lamp


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {**along(7, 10, .7), **along(10, 14, .5), 14: .2}, ('j', 5): {7: .5, **along(8, 15, 1.2), 15: .9, 16: .6, 17: .5, 18: .4, 19: .3},
            ('j', 7): {2: .3, 3: .9, **along(4, 7, 1.6), 7: 1.3, 8: 1., **along(9, 13, .8), 13: 1.1, 14: 1.6, **along(15, 21, 2.3)},
            ('i', 0): {**along(0, 3, .5), 3: .4, 4: .2}, ('i', 7): along(0, 3, 1.6), ('i', LAST): {**along(0, 4, 1.6), 4: 1.3, 5: 1., 6: .8},
            ('r', 5): {K - 3: .4, K - 2: .8, K - 1: 1.2, **along(K, K + 7, 1.7)}}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


def line(q):
    q = np.array(q, float); f = [PchipInterpolator(q[:, 0], q[:, k]) for k in range(1, q.shape[1])]
    return lambda x: np.array([g(np.clip(x, q[0, 0], q[-1, 0])) for g in f])


def strokes():
    """the long lines of the body, each one stroke: which way it bends is fixed (made/lines.py bent), the places read only say where it lies"""
    xy = lambda q: [(v[0], v[1]) for v in q]; xz = lambda q: [(v[0], v[2]) for v in q]; two = lambda a, b: lambda x: np.array([a(x), b(x)])
    hood, over = bent([q for q in MIDDLE if q[0] < .47], n=16, stiff=.002), bent([q for q in MIDDLE if q[0] > .45], (3.33, 3.55), n=50, stiff=.0008); middle = lambda x: np.where(np.asarray(x) < .46, hood(x), over(x))  # two strokes that meet at the foot of the windscreen: the hood an arch; the glass and the roof one arch, hollow only where the rear window runs out into the lid
    return dict(middle=lambda x: np.array([middle(x)]), rail=two(bent(xy(RAIL), (.93, 3.10), first=1, n=40, stiff=.002), bent(xz(RAIL), (1.15, 3.35))), bright=two(bent(xy(SHUT) + BELT + BEHIND), bent(xz(SHUT) + ACROSS_BELT)),
                upper=two(bent(xy(UPPER)), bent(xz(UPPER))), crease=two(bent(xy(CREASE)), bent(xz(CREASE))), side=(lambda f: lambda x: np.array([f(x)]))(PchipInterpolator(*SIDE)))


START = [(-.55, .55), (-.40, .40), (-.20, .28), (.05, .30), (.35, .38), (.70, .44), (1.0, .48)]  # how steeply the fender leaves the bright line across the car (fall for each metre out): as the hood arrives there


def below(r, x, top):
    y = np.interp(x, *zip(*FLOOR)); k = np.clip((x - 2.75) / .60, 0, 1); return top + (y - top) * (SIDE_DOWN[r] * (1 - k) + BEHIND_DOWN[r] * k)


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
    rising = lambda q: q[np.r_[True, q[1:, 0] > np.maximum.accumulate(q[:-1, 0]) + 1e-5]]; front, tail = ([line(rising(flow(q, 5, 40))) for q in L] for L in (NOSE, TAIL)); corner = COLUMNS - 1; side = G['side']; turn = (lambda q: [(np.interp(v[1], q[::-1, 1], q[::-1, 0]), v[1], np.interp(v[1], q[::-1, 1], q[::-1, 2])) for v in CORNER])(flow(CORNER, 4))
    for r in range(1, ROWS):
        t = min(1, (r / 3.2) ** .9)
        for k in range(COLUMNS):  # the nose: from the edge of the hood to the opening for the wheel
            e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['F'][k] * t; w = max(0, (k - 4) / 3); y = NOSE_Y[r] * (1 - w) + below(r, -.40, FRONT[-1][1]) * w; P[c.ring[k, r]] = front[r - 1](z)[0], y, z
        for n in range(COLUMNS):  # the tail, from the tip of the lamp to the middle
            k = corner + LAST + n; e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['R'][n] * t; w = max(0, 1 - n / 3); y = TAIL_Y[r]
            if r < 4: y = [None, turn[0][1], turn[1][1], turn[2][1]][r] * w + y * (1 - w)
            P[c.ring[k, r]] = (tail[r - 1](z)[0], y, z) if n else turn[r - 1]
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]]; low = a[0] + (b[0] - a[0]) * u; x = AT['crease'][i] * (1 - t) + low * t
            f = max(0, 1 - i / 2.5) ** 2; g = max(0, 1 - (LAST - i) / 6) ** 1.5; y = below(r, x, crease(AT['crease'][i])[0]); y = y * (1 - f - g) + a[1] * f + b[1] * g
            off = min(abs(x), abs(x - WHEELBASE)); w = 1 - np.clip((off - BLISTER[0]) / (BLISTER[1] - BLISTER[0]), 0, 1); w = w * w * (3 - 2 * w); back = lambda n: SIDE_IN['wheel'][r] * n + SIDE_IN['door'][r] * (1 - n)
            near, far = (max(0, 1 - q / 5) ** 2 for q in (i, LAST - i)); z = side(x)[0] - back(w); z += near * (a[2] - side(a[0])[0] + back(1)) + far * (b[2] - side(b[0])[0] + back(1)); P[c.ring[k, r]] = x, y, z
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
    D = [(q[n:n + 4], w) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.ring[:, 1:].ravel()] = 2.5; keep[c.top[[0, LAST]].ravel()] = 20; keep[c.top[:, 0]] = 8; keep[c.top[7:, 3]] = 3; keep[c.top[1:, 5]] = 3; keep[c.top[1:, 7]] = 3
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
