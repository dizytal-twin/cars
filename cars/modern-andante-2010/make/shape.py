"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The lines below were read from photographs of the car (addresses in about.json): the place of each camera was solved from points that several pictures show, and a line seen in two or more of them lies where their rays meet.
points() asks the surface, not the cage, to go through them: the cage is solved for (least squares) and drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator, make_lsq_spline

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 2.700
RADIUS, TYRE = .309, dict(F=.205, R=.205)  # 205/55 R16: .3160 free, a little less under load
HALF = dict(F=.7745, R=.781)  # half the tracks
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8
LAST = STATIONS - 1

# ---- lines along the car. MIDDLE (x, y); the others (x, y, z)
MIDDLE = [(-.812, .660), (-.785, .700), (-.745, .738), (-.69, .775), (-.62, .810), (-.50, .853), (-.35, .891), (-.187, .922), (-.085, .938), (.02, .9485), (.125, .956),
          (.25, 1.025), (.45, 1.134), (.65, 1.222), (.85, 1.302), (.97, 1.349), (1.10, 1.386), (1.23, 1.407), (1.49, 1.430), (1.61, 1.435), (1.75, 1.432), (2.0, 1.411), (2.26, 1.384), (2.50, 1.334), (2.65, 1.290), (2.775, 1.241), (2.90, 1.194),
          (3.03, 1.150), (3.16, 1.108), (3.227, 1.0895), (3.30, 1.079), (3.46, 1.071), (3.585, 1.064)]  # hood, the foot of the windscreen 12 cm behind the front axle, one bow over the roof and down to the short high lid, and its lip
RAIL = [(.23, .972, .702), (.389, 1.057, .690), (.578, 1.148, .674), (.787, 1.2345, .655), (1.0, 1.318, .627), (1.2, 1.362, .602), (1.5, 1.387, .580), (1.8, 1.385, .570), (2.1, 1.356, .566), (2.3, 1.326, .570), (2.463, 1.293, .578),
        (2.628, 1.244, .602), (2.78, 1.196, .622), (2.91, 1.151, .630), (3.0, 1.116, .628), (3.12, 1.078, .618), (3.25, 1.056, .592), (3.38, 1.050, .53), (3.50, 1.050, .44)]
SHUT = [(-.42, .810, .660), (-.25, .853, .700), (-.05, .880, .742), (.166, .897, .771)]  # in front between the middle of the hood and its slope down to the lamp; its last places are the gap to the fender
BELT = [(.166, .897, .771), (.281, .923, .775), (.50, .940, .785), (.75, .954, .790), (1.0, .961, .791), (1.36, .977, .787), (1.605, .988, .781), (1.98, 1.012, .768), (2.223, 1.032, .757), (2.45, 1.052, .746), (2.7, 1.058, .738), (2.9, 1.050, .727), (3.1, 1.036, .706), (3.25, 1.026, .672), (3.38, 1.021, .615)]
UPPER = [(1.4, .905, .845), (1.7, .930, .840), (2.1, .962, .829), (2.5, .995, .812), (2.8, 1.004, .793), (3.0, .999, .774), (3.15, .995, .751)]  # over the rear wheel
CREASE = [(-.062, .853, .805), (.02, .846, .828), (.12, .834, .846), (.25, .815, .859), (.40, .794, .866), (.55, .778, .869), (.72, .770, .870), (.88, .774, .8695), (1.12, .799, .868), (1.28, .817, .8665), (1.55, .8445, .863), (1.73, .862, .860), (1.97, .885, .856), (2.34, .915, .850), (2.61, .932, .844), (2.75, .937, .838), (2.91, .934, .825)]
# the one bent line of the side: from the tip of the front lamp it sinks into the front door, turns sharp there and climbs through both handles to the tip of the tail lamp
FRONT = [(-.812, .660, 0), (-.801, .6625, .15), (-.764, .669, .30), (-.695, .688, .434), (-.598, .755, .574), (-.435, .808, .660), (-.23, .850, .742), (-.062, .853, .805)]  # the front edge of the hood over the grille, then along the lamp to its tip
REAR = [(3.552, .910, 0), (3.548, .911, .16), (3.537, .917, .31), (3.512, .933, .47), (3.462, .955, .59), (3.36, .984, .695), (3.15, .990, .772), (2.91, .934, .825)]  # the edge under the lid: over the plate, along the top of the tail lamp to its tip
AT = dict(middle=[None, -.70, -.56, -.40, -.24, -.10, .03, .135, .36, .62, .87, 1.13, 1.46, 1.80, 2.10, 2.38, 2.62, 2.85, 3.06, 3.25, 3.580, None],
          rail=[None] * 7 + [.25, .44, .68, .91, 1.14, 1.44, 1.75, 2.03, 2.28, 2.49, 2.69, 2.88, 3.06, 3.44, None],
          belt=[None, -.36, -.27, -.17, -.07, .03, .13, .25, .47, .72, .98, 1.27, 1.58, 1.89, 2.16, 2.38, 2.57, 2.75, 2.92, 3.08, 3.34, None],
          crease=[None, -.02, .03, .085, .15, .225, .31, .41, .56, .76, 1.00, 1.28, 1.58, 1.88, 2.13, 2.33, 2.48, 2.59, 2.68, 2.755, 2.835, None])
ACROSS = {1: (.23, .46, .68, .86), 2: (.23, .46, .68, .86), 3: (.24, .47, .68, .855), 4: (.24, .47, .675, .845), 5: (.245, .485, .695, .855), 6: (.255, .515, .735, .88)}  # where the lines between lie on the hood, as shares of its half width

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .600, .545, .475, .400, .335, .270, .200]
NOSE = [[(0, -0.845), (.20, -0.828), (.38, -0.765), (.50, -0.700), (.60, -0.628), (.70, -0.525), (.785, -0.420), (.845, -0.330)],
        [(0, -0.866), (.20, -0.850), (.38, -0.787), (.50, -0.721), (.60, -0.648), (.70, -0.548), (.79, -0.445), (.855, -0.345)],
        [(0, -0.890), (.20, -0.873), (.35, -0.828), (.456, -0.776), (.60, -0.673), (.70, -0.590), (.79, -0.500), (.845, -0.430), (.880, -0.360)],
        [(0, -0.898), (.20, -0.883), (.35, -0.837), (.46, -0.782), (.626, -0.667), (.72, -0.580), (.80, -0.495), (.850, -0.430), (.884, -0.360)],
        [(0, -0.900), (.20, -0.884), (.35, -0.841), (.46, -0.785), (.626, -0.670), (.72, -0.583), (.80, -0.497), (.850, -0.432), (.885, -0.362)],
        [(0, -0.894), (.20, -0.879), (.35, -0.838), (.46, -0.782), (.62, -0.676), (.72, -0.580), (.80, -0.492), (.850, -0.428), (.884, -0.360)],
        [(0, -0.862), (.20, -0.850), (.35, -0.811), (.46, -0.760), (.62, -0.655), (.72, -0.560), (.80, -0.470), (.845, -0.410), (.872, -0.355)]]
LOW = dict(F=[0, .165, .325, .470, .600, .710, .800, .866])  # places across the car of the columns, low on the nose
SIDE_Y = [0, .790, .700, .580, .490, .400, .325, .172]
FOLD = [(.30, .296), (.76, .310), (1.60, .334), (2.35, .366)]  # the low fold of the doors (x, y): over it the skin swells out to it, under it it turns in to the sill
SIDE = [[(-.42, .782), (-.36, .800), (-.20, .818), (0, .848), (.2, .867), (.4, .872), (.8, .864), (1.3, .857), (1.9, .855), (2.3, .858), (2.7, .862)],
        [(-.42, .815), (-.36, .850), (-.20, .866), (0, .878), (.3, .882), (.5, .876), (.9, .863), (1.4, .858), (1.9, .858), (2.3, .868), (2.7, .876)],
        [(-.42, .845), (-.36, .868), (-.20, .880), (0, .885), (.36, .885), (.6, .876), (1.0, .866), (1.5, .863), (2.0, .865), (2.35, .879), (2.7, .884)],
        [(-.42, .852), (-.36, .880), (-.20, .886), (0, .887), (.36, .885), (.6, .878), (1.0, .871), (1.5, .869), (2.0, .871), (2.35, .882), (2.7, .8865)],
        [(-.42, .855), (-.36, .882), (-.20, .887), (0, .887), (.36, .884), (.6, .881), (1.0, .878), (1.5, .877), (2.0, .878), (2.35, .883), (2.7, .8865)],
        [(-.42, .856), (-.36, .882), (-.20, .886), (0, .886), (.36, .881), (.6, .883), (1.0, .8845), (1.5, .8845), (2.1, .884), (2.35, .882), (2.7, .8855)],
        [(-.42, .838), (-.36, .860), (-.20, .866), (0, .858), (.36, .846), (.6, .843), (1.0, .843), (1.5, .843), (2.1, .844), (2.35, .848), (2.7, .858)]]  # half the width of the car at each row (x, z): hollow under the bent line of the doors, full round both wheels
# the back: rows that lie on its folds, each drawn from the middle (left) to the corner of the car, places (x, y, z). Row 0 is REAR
TAIL = [[(3.512, .892, 0), (3.510, .892, .15), (3.506, .893, .285), (3.500, .893, .40), (3.476, .897, .545), (3.392, .906, .688), (3.312, .906, .750)],  # 1 the foot of the step under that edge; at the side through the upper half of the lamp
        [(3.530, .800, 0), (3.529, .800, .15), (3.525, .800, .295), (3.506, .800, .42), (3.487, .803, .555), (3.416, .810, .694), (3.341, .813, .757)],  # 2 behind the plate; the foot of the lamp
        [(3.553, .700, 0), (3.552, .700, .15), (3.548, .703, .30), (3.536, .718, .43), (3.507, .748, .565), (3.429, .772, .6975), (3.351, .780, .7605)],  # 3 under the plate
        [(3.577, .632, 0), (3.576, .633, .15), (3.571, .638, .30), (3.560, .656, .43), (3.532, .694, .575), (3.444, .730, .701), (3.361, .748, .764)],  # 4 the foot of the lid
        [(3.626, .600, 0), (3.624, .602, .15), (3.613, .607, .31), (3.588, .620, .46), (3.543, .642, .600), (3.466, .670, .705), (3.378, .694, .770)],  # 5 fold A, a shelf: over it the bumper looks up, under it it stands upright; it dies away round the corner
        [(3.633, .490, 0), (3.630, .490, .16), (3.619, .490, .32), (3.594, .490, .48), (3.550, .490, .610), (3.486, .490, .709), (3.402, .490, .784)],  # 6 where the bumper stands out furthest
        [(3.572, .262, 0), (3.571, .262, .16), (3.562, .258, .32), (3.537, .245, .47), (3.488, .228, .596), (3.418, .213, .700), (3.328, .204, .780)]]
HIPS = [([2.60, 2.80, 2.95, 3.05, 3.12, 3.18, 3.235, 3.27], [.800, .850, .884, .899, .904, .905, .906, .906], [.862, .858, .843, .829, .817, .803, .786, .774]),  # the same rows on along the side to the wheel: x, y, z
        ([2.60, 2.80, 2.95, 3.10, 3.20, 3.275], [.725, .752, .782, .803, .811, .814], [.870, .871, .858, .834, .812, .788]),
        ([2.60, 2.80, 2.95, 3.10, 3.20, 3.28], [.640, .665, .702, .745, .766, .776], [.882, .881, .867, .842, .817, .792]),
        ([2.60, 2.80, 2.95, 3.10, 3.20, 3.30], [.530, .565, .618, .680, .718, .741], [.8865, .884, .875, .850, .824, .789]),
        ([2.60, 2.80, 2.95, 3.10, 3.20, 3.32], [.425, .468, .528, .605, .650, .685], [.8865, .885, .878, .856, .831, .792]),
        ([2.60, 2.80, 2.95, 3.10, 3.20, 3.34], [.335, .362, .402, .452, .475, .488], [.8855, .885, .878, .859, .837, .803]),
        ([2.60, 2.80, 2.95, 3.10, 3.20, 3.26], [.173, .180, .190, .198, .200, .203], [.856, .860, .856, .841, .824, .807])]
HIP_END = [3.258, 3.277, 3.277, 3.280, 3.290, 3.312, 3.232]  # where the last column of the side stands: behind the corner of the tail lamp, or the fender between the lamp and the bumper would lie on two charts; and about as far before the corner of the car as the next one behind it, or the skin runs past the corner and back

NOSE_END = [(-.373, .740, .789), (-.434, .670, .7925), (-.430, .578, .808), (-.425, .485, .846), (-.420, .395, .853), (-.415, .310, .855), (-.405, .197, .840)]  # where the nose ends and the side begins: before the corner of the lamp, for the same reason


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    C = COLUMNS - 1; K = C + LAST
    return {('j', 3): {**along(7, 11, .7), **along(11, 15, .35), **along(15, 19, .5)}, ('j', 5): {**along(7, 15, .6), 15: .3},
            ('j', 7): {**along(0, 2, .5), 7: .3, 8: .8, 9: 1.4, **along(10, 20, 2.0), 20: 1.6},
            ('i', 0): {**along(0, 3, 1.6), **along(3, 7, .9)}, ('i', 7): along(0, 3, 1.), ('i', 20): {**along(0, 3, 1.5), 3: 1.2, 4: .7}, ('i', LAST): {**along(0, 6, 3.5), 6: 2.},
            ('r', 1): {K + 4: 1., **along(K + 5, K + 7, 2.5)}, ('r', 5): {K + 1: .15, K + 2: .6, **along(K + 3, K + 7, 1.6)}, ('r', 6): {C + 7: .5, C + 8: 1., **along(C + 9, C + 15, 1.4), C + 15: .6}, ('r', 4): along(K + 4, K + 7, .8)}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


def fair(t, v, m):
    """a long smooth curve with m places to bend it, laid as close as it goes past points that were read a few millimetres wrong (t rises; v: one or more columns). Its ends stay where they are"""
    t, v = np.asarray(t, float), np.asarray(v, float); m = min(m, len(t)); k = min(3, m - 1); s = np.interp(np.linspace(0, 1, m - k + 1), np.linspace(0, 1, len(t)), t); w = np.ones(len(t)); w[[0, -1]] = 30
    while True:
        try: return make_lsq_spline(t, v, np.r_[[t[0]] * k, s, [t[-1]] * k], k, w)
        except (ValueError, np.linalg.LinAlgError): s = np.linspace(t[0], t[-1], m - k + 1) if m > k + 1 else s; m -= 1; s = np.interp(np.linspace(0, 1, m - k + 1), np.linspace(0, 1, len(t)), t)


def line(q, m=6, corner=None):
    """a line of the car as a function of its first coordinate. corner: where it is allowed to turn at once (the foot of the windscreen)"""
    q = np.array(q, float); parts = [q] if corner is None else [q[q[:, 0] <= corner], q[q[:, 0] > corner]]; m = m if isinstance(m, tuple) else (m,); f = [fair(p[:, 0], p[:, 1:], n) for p, n in zip(parts, m)]
    return lambda x: np.array(f[0](np.clip(x, q[0, 0], q[-1, 0])) if corner is None or x <= corner else f[1](np.clip(x, q[0, 0], q[-1, 0])))


MORE = -.006  # the fitted corner stands this much too far before the middle; taken off beforehand


WIDE = [PchipInterpolator(*zip(*q)) for q in SIDE]
def half(r, x): return float(WIDE[r - 1](np.clip(x, SIDE[r - 1][0][0], SIDE[r - 1][-1][0])))  # half the width of the car at row r


class Bow:
    """the plan of one end of the car, row by row: (z / W)^p + ((x - x0) / (X - x0))^q = 1, one curve from the middle round the corner on to the widest place of the side at x0. X, p, q (and W high up) are fitted to the places read, and change slowly from row to row, as one pressed panel does"""
    def __init__(s, rows, x0, sign, drawn_in=(0,) * 7):
        from scipy.optimize import least_squares
        s.x0, s.sign, s.drawn = x0, sign, drawn_in; n = len(rows); W = np.array([half(r + 1, x0) for r in range(n)]); rows = [np.array([(z / s.hip(i + 1, x), x) for z, x in q]) for i, q in enumerate(rows)]
        def res(v):
            A = v.reshape(n, 4); out = []
            for (X, p, q, w), P in zip(A, rows): z = np.clip(P[:, 0] / w, 1e-6, 2); u = np.clip((P[:, 1] - x0) / (X * sign - x0), 1e-6, 3); out.append((z ** p + u ** q - 1) / np.hypot(p * z ** (p - 1) / w, q * u ** (q - 1) / abs(X * sign - x0)))
            return np.r_[np.concatenate(out), (np.diff(A, 2, axis=0) * [.09, .006, .006, .15]).ravel(), (A[:, 3] - W) * 30]
        v = least_squares(res, np.stack([[abs(q[:, 1]).max() for q in rows], [3.5] * n, [2.6] * n, W], 1).ravel(), loss='soft_l1', f_scale=.01, bounds=(np.tile([.3, 1.5, 1.2, .7], n), np.tile([5, 8, 8, 1.], n))); s.A = v.x.reshape(n, 4) + [MORE, 0, 0, 0]; s.off = v.fun[:sum(map(len, rows))]

    def hip(s, r, x): t = np.clip((x - s.x0) * s.sign / .60, 0, 1); return 1 - s.drawn[r - 1] * t * t * (3 - 2 * t)  # high up the side comes in towards the end sooner than low down
    def z(s, r, x): X, p, q, w = s.A[r - 1]; return s.hip(r, x) * w * max(1 - max((x - s.x0) / (X * s.sign - s.x0), 0) ** q, 0) ** (1 / p)

    def x(s, r, z):
        X, p, q, w = s.A[r - 1]; x = s.x0
        for _ in range(30): x = .5 * x + .5 * (s.x0 + (X * s.sign - s.x0) * max(1 - min(z / w / s.hip(r, x), 1) ** p, 0) ** (1 / q))
        return x


def targets(c):
    """where the surface should lie at every point of the cage, left half"""
    mid, rail, belt, upper, crease, shut = line(MIDDLE, (6, 11), .125), line(RAIL, 8), line(BELT, 7), line(UPPER, 4), line(CREASE, 7), line(SHUT, 4); P = np.full((c.n, 3), np.nan); put = lambda i, j, p: P.__setitem__(c.top[i, j], p)
    for j in range(COLUMNS): put(0, j, FRONT[j]); put(LAST, j, REAR[j])
    for i in range(1, LAST):
        xm, xb, xc = AT['middle'][i], AT['belt'][i], AT['crease'][i]; ym = mid(xm)[0]; put(i, 0, (xm, ym, 0)); yc, zc = crease(xc); put(i, 7, (xc, yc, zc))
        if i <= 6:  # the hood: a flat arch across, that falls faster towards the fender
            ys, zs = shut(xb); put(i, 5, (xb, ys, zs))
            for j, t in enumerate(ACROSS[i], 1): x = xm + (xb - xm) * t ** 2.2; yk, zk = shut(x); top = mid(x)[0]; put(i, j, (x, top - (top - yk) * (t * zs / zk) ** 2.4, t * zs))
            g = np.interp(i, [1, 2, 3], [-.012, 0, .008]); put(i, 6, ((xb + xc) / 2 + .03 * (i == 1), (ys + yc) / 2 + .010, (zs + zc) / 2 + g))
        else:
            xr = AT['rail'][i]; yr, zr = rail(xr); yb, zb = belt(xb); put(i, 3, (xr, yr, zr)); put(i, 5, (xb, yb, zb))
            for j, t in ((1, .34), (2, .68)): put(i, j, (xm + (xr - xm) * t ** 2.2, ym + (yr - ym) * t ** 2.3, zr * t))
            bow = np.interp(i, [7, 9, 12, 15, 17, 19], [.004, .012, .018, .014, .006, 0]); put(i, 4, ((xr + xb) / 2, (yr + yb) / 2 + bow * .55, (zr + zb) / 2 + bow))
            a = np.array([(xb + xc) / 2, (yb + yc) / 2 + .006, (zb + zc) / 2 + .008]); w = np.clip((i - 10) / 3, 0, 1); xu = (xb + xc) / 2; put(i, 6, a * (1 - w) + np.array([xu, *upper(xu)]) * w)
    front = Bow(NOSE, -.20, -1); hips = [PchipInterpolator(x, np.stack([y, z], 1)) for x, y, z in HIPS]; corner = COLUMNS - 1
    for r in range(1, ROWS):
        t = min(1, (r / 3.2) ** .9)
        for k in range(COLUMNS):  # the nose: from the edge of the hood to the opening for the wheel
            e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['F'][k] * t; y = NOSE_Y[r]
            if k > 4: w = (k - 4) / 3; y = y * (1 - w) + NOSE_END[r - 1][1] * w
            P[c.ring[k, r]] = (front.x(r, z), y, z) if k < COLUMNS - 1 else NOSE_END[r - 1]
        for n in range(COLUMNS): P[c.ring[corner + LAST + n, r]] = TAIL[r - 1][COLUMNS - 1 - n] if n else (HIP_END[r - 1], *hips[r - 1](HIP_END[r - 1]))  # the tail, from the end of the side to the middle
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]]; low = a[0] + (b[0] - a[0]) * u; x = AT['crease'][i] * (1 - t) + low * t
            f = max(0, 1 - i / 2.5) ** 2; y0 = SIDE_Y[r] if r != 6 else np.interp(x, *np.array(FOLD).T); y1 = crease(AT['crease'][i])[0]; y = min(y0, y1 - .055 * r) if r < 3 else y0; y = y * (1 - f) + a[1] * f
            P[c.ring[k, r]] = (x, *hips[r - 1](x)) if x > HIPS[0][0][0] else (x, y, half(r, x))
    z = P[c.ring[:, 1:], 2]; P[c.ring[:, 1:], 2] = np.where(z > .86, .86 + (z - .86) * .62, z)  # the surface swells past its places where the side is fullest: taken off beforehand, so that the car is as wide as it should be
    P[c.middle, 2] = 0
    return P


ROUNDS = 1

KEEP, LOOSE = 2, .7  # the two columns where the side meets the ends of the car hold their places a little more than the rest: the outer edges of the lamps lie there
FAIR = .15  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c):
    """the cage whose surface goes through the targets"""
    import scipy.sparse as sp
    T = targets(c); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr()
    rows = [(c.top[:, j], .6) for j in range(COLUMNS)] + [(c.top[i], .6) for i in range(7)] + [(c.top[i, :4], .6) for i in range(7, STATIONS)] + [(c.top[i, 2:], .12) for i in range(7, STATIONS)] + [(c.ring[:, r], 1.) for r in range(1, ROWS)] + [(c.ring[k], .5 if k < c.K - COLUMNS - 1 else .45 if k < c.K - 4 else .2) for k in range(c.K)]
    folded = set(c.ring[c.K - COLUMNS + 1:, 1:].ravel().tolist()); firm = set(c.ring[COLUMNS - 1, 1:3].tolist()); D = [(q[n:n + 4], w * (.05 if len(folded & set(q[n:n + 4].tolist())) > 1 else LOOSE if firm & set(q[n:n + 4].tolist()) else 1)) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 6; keep[c.top[:, 0]] = 4; keep[c.top[7:, 3]] = 3; keep[c.top[1:, 5]] = 3; keep[c.top[1:, 7]] = 3; keep[c.ring[c.K - COLUMNS + 1:, 1:]] = 6; keep[c.ring[COLUMNS - 1, 1:4]], keep[c.ring[COLUMNS + LAST - 1, 1:4]] = KEEP, KEEP * .8  # the back goes through its places: they are folds, not a sweep
    W = sp.diags(keep); free = np.setdiff1d(np.arange(c.n), c.middle); B = Z[:, free]; m = M[:, free]; from scipy.sparse.linalg import splu
    along, over = splu((A.T @ W @ A + FAIR * M.T @ M).tocsc()), splu((B.T @ W @ B + FAIR * m.T @ m).tocsc())
    def solve(T): C = np.zeros((c.n, 3)); C[:, 0], C[:, 1] = along.solve(A.T @ (keep * T[:, 0])), along.solve(A.T @ (keep * T[:, 1])); C[free, 2] = over.solve(B.T @ (keep * T[:, 2])); return C
    k = COLUMNS - 1; ends = np.concatenate([c.ring[a:b, 1 if a > k else 4:].ravel() for a, b in ((k - 4, k + 2), (k + LAST - 3, c.K))]); ask, C = T.copy(), solve(T)
    for _ in range(ROUNDS): S = np.stack([A @ C[:, 0], A @ C[:, 1], Z @ C[:, 2]], 1); ask[ends] += (T - S)[ends]; C = solve(ask)  # drawn straight, the corners of the car come out too round: ask for more there, by what was missing
    return C


def surface(level=5, relief=()):
    """the skin with its charts. The paper of the body is read along x, and the upright face between the lip of the lid and the edge over the plate has no length there: from just before the lip on it is read along the metal instead"""
    from surface import Chart, Surface
    S = Surface(sys.modules[__name__], points(cage()), relief, level); b = S.body; i = (LAST - 1) * S.h - S.h // 4; U = b.U.copy(); d = np.diff(b.P[i:], axis=0); d = np.linalg.norm(d[..., :2], axis=-1); grow = np.clip((np.arange(len(d)) + .5) / (S.h // 4), 0, 1)[:, None]; d = d * grow + np.diff(b.P[i:, :, 0], axis=0) * (1 - grow)
    U[i + 1:, :, 0] = U[i:i + 1, :, 0] + np.cumsum(d, 0); S.body = Chart('body', b.P, b.N, U, relief); return S


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.55; [print(n, 'fit, mm:', np.abs(np.array([f(p[0]) for p in q]) - np.array(q)[:, 1:]).max(0).round(4) * 1000) for n, q, f in (('MIDDLE', MIDDLE, line(MIDDLE, (6, 11), .125)), ('RAIL', RAIL, line(RAIL, 8)), ('BELT', BELT, line(BELT, 7)), ('CREASE', CREASE, line(CREASE, 7)), ('SHUT', SHUT, line(SHUT, 4)))]; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1)); [print('  ', c.where(n) if hasattr(c, 'where') else [('top', *map(int, a[0])) if len(a := np.argwhere(c.top == n)) else ('ring', *map(int, np.argwhere(c.ring == n)[0]))], (off[n] * 1000).round(1), T[n].round(3), P[n].round(3)) for n in np.argsort(-off)[:14]]
    views = [((-4.6, 1.45, 3.6), (1.0, .66, 0), 23), ((7.9, 1.6, 3.6), (2.1, .66, 0), 23), ((mid, .9, 13), (mid, .72, 0), 13), ((-9, 1.0, 0), (0, .72, 0), 12), ((13, 1.1, 0), (3, .74, 0), 12), ((mid, 13, .01), (mid, 0, 0), 14)]
    look.sheet(r['F'], P, sys.argv[1], views=views[:2] if len(sys.argv) > 2 else views, size=(1300, 700) if len(sys.argv) > 2 else (900, 480))
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
