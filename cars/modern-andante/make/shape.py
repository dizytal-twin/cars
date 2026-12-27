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

WHEELBASE = 2.720
RADIUS, TYRE = .313, dict(F=.225, R=.225)  # 225/45 R17: .3172 free, a little less under load
HALF = dict(F=.7895, R=.795)  # half the tracks with these wheels
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8
LAST = STATIONS - 1

# ---- lines along the car. MIDDLE (x, y); the others (x, y, z)
MIDDLE = [(-.759, .736), (-.70, .757), (-.60, .789), (-.50, .818), (-.40, .845), (-.30, .869), (-.20, .891), (-.10, .911), (0, .929), (.10, .945), (.17, .955), (.215, .961),
          (.255, .972), (.392, 1.045), (.577, 1.145), (.761, 1.246), (.975, 1.346), (1.07, 1.376), (1.157, 1.391), (1.30, 1.407), (1.415, 1.414), (1.643, 1.420), (1.87, 1.418), (2.15, 1.405), (2.433, 1.369),
          (2.62, 1.333), (2.80, 1.283), (3.00, 1.218), (3.20, 1.146), (3.321, 1.102), (3.443, 1.061), (3.56, 1.021), (3.62, 1.004), (3.684, .991)]
RAIL = [(.42, .947, .758), (.60, 1.050, .728), (.80, 1.167, .692), (1.0, 1.272, .650), (1.08, 1.306, .630), (1.20, 1.336, .603), (1.35, 1.356, .578), (1.50, 1.370, .560), (1.70, 1.377, .543), (2.0, 1.372, .525), (2.3, 1.339, .508),
        (2.42, 1.318, .500), (2.556, 1.286, .492), (2.80, 1.204, .528), (3.0, 1.137, .558), (3.188, 1.079, .580), (3.32, 1.038, .575), (3.45, 1.008, .545), (3.575, .973, .47)]
SHUT = [(-.60, .727, .725), (-.48, .762, .748), (-.36, .789, .762), (-.241, .812, .780), (-.05, .839, .800), (.10, .859, .806), (.25, .876, .813), (.30, .880, .815)]  # between hood and fender; in front a little inside the lamp
BELT = [(.30, .880, .815), (.487, .898, .814), (.80, .925, .810), (1.2, .955, .800), (1.602, .978, .786), (2.10, .993, .762), (2.597, 1.001, .728), (2.832, 1.005, .706), (3.0, 1.003, .694), (3.15, .992, .690), (3.30, .974, .688), (3.42, .955, .670), (3.50, .945, .610)]
UPPER = [(1.2, .895, .858), (1.7, .915, .848), (2.3, .932, .828), (2.7, .945, .792), (3.0, .948, .762), (3.2, .938, .754), (3.364, .892, .775)]  # over the rear wheel: the hollow between the foot of the window and the shoulder
CREASE = [(-.241, .807, .811), (-.18, .800, .838), (-.05, .806, .866), (.12, .812, .880), (.35, .814, .884), (.70, .818, .884), (1.1, .825, .883), (1.6, .838, .879), (2.1, .850, .872), (2.4, .860, .868), (2.7, .872, .860), (2.95, .882, .833), (3.10, .887, .812), (3.195, .8895, .7985)]
FRONT = [(-.759, .736, 0), (-.742, .7335, .20), (-.705, .729, .38), (-.655, .7265, .55), (-.600, .725, .734), (-.48, .754, .775), (-.36, .782, .800), (-.241, .807, .811)]  # the front edge of the hood behind the badge, then along the lamp to its tip
REAR = [(3.684, .991, 0), (3.668, .989, .16), (3.630, .984, .32), (3.575, .973, .47), (3.500, .945, .610), (3.425, .914, .705), (3.364, .892, .775), (3.195, .8895, .7985)]  # the lip of the lid, its cut corner, on to the tip of the lamp
AT = dict(middle=[None, -.63, -.46, -.28, -.09, .07, .18, .255, .52, .80, 1.07, 1.38, 1.75, 2.10, 2.40, 2.62, 2.86, 3.10, 3.30, 3.45, 3.58, None],
          rail=[None] * 7 + [.42, .64, .88, 1.10, 1.38, 1.70, 2.02, 2.30, 2.53, 2.74, 2.94, 3.10, 3.25, 3.42, None],
          belt=[None, -.36, -.25, -.13, 0, .12, .22, .33, .56, .80, 1.05, 1.33, 1.65, 1.96, 2.23, 2.46, 2.67, 2.86, 3.03, 3.20, 3.36, None],
          crease=[None, -.16, -.08, .02, .13, .25, .37, .50, .68, .89, 1.12, 1.38, 1.66, 1.94, 2.20, 2.42, 2.61, 2.77, 2.90, 3.01, 3.11, None])
ACROSS = {1: (.255, .485, .70, .90), 2: (.25, .48, .69, .87), 3: (.24, .47, .68, .855), 4: (.24, .47, .675, .845), 5: (.245, .485, .695, .855), 6: (.255, .515, .735, .88)}  # where the lines between lie on the hood, as shares of its half width

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .645, .565, .475, .385, .315, .262, .205]
NOSE = [[(0, -.880), (.20, -.874), (.35, -.864), (.46, -.850), (.55, -.805), (.65, -.738), (.72, -.672), (.80, -.540), (.845, -.380), (.862, -.250)],
        [(0, -.888), (.20, -.885), (.35, -.875), (.50, -.845), (.60, -.793), (.65, -.758), (.72, -.690), (.80, -.570), (.850, -.410), (.876, -.270)],
        [(0, -.885), (.20, -.885), (.35, -.875), (.50, -.845), (.60, -.800), (.70, -.730), (.75, -.680), (.80, -.620), (.855, -.480), (.884, -.320)],
        [(0, -.878), (.20, -.878), (.35, -.872), (.50, -.845), (.60, -.800), (.70, -.725), (.76, -.660), (.82, -.560), (.862, -.450), (.889, -.330)],
        [(0, -.868), (.20, -.870), (.35, -.872), (.50, -.855), (.60, -.815), (.70, -.740), (.78, -.650), (.83, -.560), (.867, -.450), (.890, -.340)],
        [(0, -.945), (.20, -.925), (.40, -.900), (.50, -.885), (.60, -.852), (.70, -.770), (.78, -.670), (.83, -.570), (.868, -.460), (.889, -.340)],
        [(0, -.900), (.20, -.885), (.40, -.862), (.50, -.845), (.60, -.800), (.70, -.720), (.78, -.620), (.83, -.520), (.862, -.420), (.880, -.335)]]
LOW = dict(F=[0, .165, .325, .470, .600, .715, .806, .866], R=[.850, .720, .600, .485, .365, .240, .120, 0])  # places across the car of the columns, low on the nose and on the tail
SIDE_Y = [0, .755, .690, .610, .510, .400, .290, .185]
SIDE_IN = [0, .003, -.001, -.001, .002, .009, .022, .040]  # how far the side stands back from the plan below
SIDE = [[-.45, -.30, -.205, 0, .40, .90, 1.9, 2.4, 2.72, 2.95, 3.10, 3.20, 3.35, 3.45], [.860, .890, .8985, .9025, .896, .889, .888, .898, .907, .895, .876, .860, .826, .80]]
# the back is folded sheet metal, so its rows lie ON its folds, and each is drawn from the middle (left) to the corner of the car, places (x, y, z). Row 0 is REAR, the edge of the lid.
TAIL = [[(3.589, .866, 0), (3.586, .866, .125), (3.583, .867, .25), (3.573, .867, .386), (3.540, .867, .525), (3.452, .860, .665), (3.400, .836, .780)],  # 1 the foot of the face under that edge, where the light from side to side begins
        [(3.603, .800, 0), (3.602, .800, .12), (3.600, .800, .24), (3.592, .798, .37), (3.572, .793, .500), (3.523, .780, .630), (3.456, .780, .776)],  # 2 through the lamp
        [(3.645, .690, 0), (3.643, .690, .12), (3.640, .690, .24), (3.631, .690, .365), (3.614, .692, .475), (3.585, .700, .600), (3.515, .712, .759)],  # 3 to the lower end of the lamp
        [(3.684, .640, 0), (3.682, .640, .12), (3.677, .639, .23), (3.670, .638, .335), (3.658, .636, .465), (3.634, .632, .605), (3.588, .620, .743)],  # 4 fold A, level: over it the bumper looks up, under it down
        [(3.687, .600, 0), (3.686, .600, .10), (3.683, .599, .20), (3.677, .597, .300), (3.660, .539, .440), (3.632, .487, .568), (3.592, .478, .731)],  # 5 fold F: over the plate level, then straight down beside it, then level to the corner
        [(3.714, .445, 0), (3.712, .445, .10), (3.707, .445, .20), (3.699, .446, .300), (3.687, .451, .385), (3.675, .456, .470), (3.607, .466, .730)],  # 6 edge R: the lower edge of the metal stands out again
        [(3.674, .305, 0), (3.672, .305, .12), (3.668, .305, .24), (3.660, .305, .365), (3.645, .305, .485), (3.618, .305, .600), (3.562, .305, .715)]]
HIPS = [([2.60, 2.90, 3.10, 3.20, 3.30, 3.345], [.755, .765, .795, .815, .832, .838], [.894, .868, .840, .8205, .800, .791]),  # the same rows on along the side to the wheel: x, y, z
        ([2.60, 2.90, 3.10, 3.20, 3.30, 3.415], [.690, .700, .725, .742, .760, .775], [.899, .878, .856, .837, .815, .788]),
        ([2.60, 2.90, 3.10, 3.20, 3.30, 3.410], [.610, .615, .640, .660, .682, .700], [.901, .886, .869, .850, .828, .793]),
        ([2.60, 2.90, 3.10, 3.20, 3.35, 3.450], [.510, .478, .462, .466, .527, .569], [.900, .890, .878, .863, .834, .811]),
        ([2.60, 2.90, 3.10, 3.20, 3.35, 3.500], [.400, .418, .428, .435, .461, .482], [.892, .886, .877, .865, .847, .808]),
        ([2.60, 2.90, 3.10, 3.20, 3.35, 3.500], [.290, .320, .374, .400, .438, .463], [.884, .882, .875, .866, .853, .818]),
        ([2.60, 2.90, 3.10, 3.20, 3.30, 3.420], [.185, .190, .220, .240, .265, .290], [.866, .864, .855, .845, .830, .795])]
HIP_END = [3.318, 3.376, 3.405, 3.450, 3.490, 3.490, 3.420]  # where the last column of the side stands: about as far before the corner as the next one behind it, or the skin runs past the corner and back

NOSE_END = [(-.435, .730, .842), (-.490, .680, .838), (-.485, .610, .846), (-.470, .510, .858), (-.460, .400, .864), (-.460, .285, .868), (-.430, .200, .860)]  # where the nose ends and the side begins, round the outer end of the lamp



def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {**along(7, 10, .6), **along(10, 15, .5), 15: .3}, ('j', 5): {7: .6, **along(8, 15, 1.1), 15: .8, 16: .3},
            ('j', 7): {**along(0, 3, .4), 14: .4, 15: .8, 16: 1., 17: 1., 18: 1.2, 19: 1.5, 20: 1.8},
            ('i', 0): {**along(0, 4, .25), **along(4, 7, .7)}, ('i', 7): along(0, 3, 1.), ('i', LAST): {**along(0, 6, 4.5), 6: 3.},
            ('r', 1): along(K + 1, K + 7, 4.5), ('r', 4): {K - 4: .4, K - 3: .8, K - 2: 1.4, K - 1: 2., **along(K, K + 7, 4.5)}, ('r', 5): {**along(0, 5, .8), K - 4: .5, K - 3: 1.2, K - 2: 2.6, K - 1: 3.6, **along(K, K + 7, 4.5)}, ('r', 6): {**along(0, 6, 1.1), 6: .5, K - 3: 1.2, K - 2: 2.6, K - 1: 3.6, **along(K, K + 7, 4.5)},
            ('k', K + 1): {0: 4., 1: 4.5, 2: 4.5, 3: 4.5, 4: 1.2, 5: .8}, ('k', K + 2): {5: 4.5}, ('k', K + 4): {0: 2.}}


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


MORE = .0125  # the cage rounds the ends off by this much; put on beforehand


class Bow:
    """the plan of one end of the car, row by row: (z / W)^p + ((x - x0) / (X - x0))^q = 1, one curve from the middle round the corner on to the widest place of the side at x0. X, p, q (and W high up) are fitted to the places read, and change slowly from row to row, as one pressed panel does"""
    def __init__(s, rows, x0, sign, drawn_in=(0,) * 7):
        from scipy.optimize import least_squares
        s.x0, s.sign, s.drawn = x0, sign, drawn_in; n = len(rows); side = line(list(zip(*SIDE)), 7); W = np.array([side(x0)[0] - SIDE_IN[r + 1] for r in range(n)]); rows = [np.array([(z / s.hip(i + 1, x), x) for z, x in q]) for i, q in enumerate(rows)]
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
    mid, rail, belt, upper, crease, shut = line(MIDDLE, (4, 8), .235), line(RAIL, 8), line(BELT, 6), line(UPPER, 4), line(CREASE, 7), line(SHUT, 4); P = np.full((c.n, 3), np.nan); put = lambda i, j, p: P.__setitem__(c.top[i, j], p)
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
            a = np.array([(xb + xc) / 2, (yb + yc) / 2 + .006, (zb + zc) / 2 + .008]); w = np.clip((i - 11) / 3, 0, 1); xu = (xb + xc) / 2; put(i, 6, a * (1 - w) + np.array([xu, *upper(xu)]) * w)
    front = Bow(NOSE, -.02, -1); hips = [PchipInterpolator(x, np.stack([y, z], 1)) for x, y, z in HIPS]; corner = COLUMNS - 1; side = line(list(zip(*SIDE)), 7)
    for r in range(1, ROWS):
        t = min(1, (r / 3.2) ** .9)
        for k in range(COLUMNS):  # the nose: from the edge of the hood to the opening for the wheel
            e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['F'][k] * t; y = NOSE_Y[r]
            if k > 4: w = (k - 4) / 3; y = y * (1 - w) + SIDE_Y[r] * w if r > 2 else [None, .725, .665][r] * w + y * (1 - w)
            P[c.ring[k, r]] = (front.x(r, z), y, z) if k < COLUMNS - 1 else (*NOSE_END[r - 1][:2], front.z(r, NOSE_END[r - 1][0]))
        for n in range(COLUMNS): P[c.ring[corner + LAST + n, r]] = TAIL[r - 1][COLUMNS - 1 - n] if n else (HIP_END[r - 1], *hips[r - 1](HIP_END[r - 1]))  # the tail, from the end of the side to the middle
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]]; low = a[0] + (b[0] - a[0]) * u; x = AT['crease'][i] * (1 - t) + low * t
            f = max(0, 1 - i / 2.5) ** 2; y0 = SIDE_Y[r]; y1 = crease(AT['crease'][i])[0]; y = min(y0, y1 - .055 * r) if r < 3 else y0; y = y * (1 - f) + a[1] * f
            P[c.ring[k, r]] = (x, *hips[r - 1](x)) if x > HIPS[0][0][0] else (x, y, front.z(r, x) if x < front.x0 else side(x)[0] - SIDE_IN[r])
    P[c.middle, 2] = 0
    return P


ROUNDS = 1
FAIR = .06  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c):
    """the cage whose surface goes through the targets"""
    import scipy.sparse as sp
    T = targets(c); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr()
    rows = [(c.top[:, j], .6) for j in range(COLUMNS)] + [(c.top[i], .6) for i in range(7)] + [(c.top[i, :4], .6) for i in range(7, STATIONS)] + [(c.top[i, 2:], .12) for i in range(7, STATIONS)] + [(c.ring[:, r], 1.) for r in range(1, ROWS)] + [(c.ring[k], .5 if k < c.K - COLUMNS - 1 else .45 if k < c.K - 4 else .2) for k in range(c.K)]
    folded = set(c.ring[c.K - COLUMNS - 2:, 1:].ravel().tolist()); D = [(q[n:n + 4], w * (.05 if len(folded & set(q[n:n + 4].tolist())) > 1 else 1)) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 6; keep[c.top[:, 0]] = 4; keep[c.top[7:, 3]] = 3; keep[c.top[1:, 5]] = 3; keep[c.top[1:, 7]] = 3; keep[c.ring[c.K - COLUMNS - 2:, 1:]] = 6  # the back goes through its places: they are folds, not a sweep
    W = sp.diags(keep); free = np.setdiff1d(np.arange(c.n), c.middle); B = Z[:, free]; m = M[:, free]; from scipy.sparse.linalg import splu
    along, over = splu((A.T @ W @ A + FAIR * M.T @ M).tocsc()), splu((B.T @ W @ B + FAIR * m.T @ m).tocsc())
    def solve(T): C = np.zeros((c.n, 3)); C[:, 0], C[:, 1] = along.solve(A.T @ (keep * T[:, 0])), along.solve(A.T @ (keep * T[:, 1])); C[free, 2] = over.solve(B.T @ (keep * T[:, 2])); return C
    k = COLUMNS - 1; ends = np.concatenate([c.ring[a:b, 1 if a > k else 4:].ravel() for a, b in ((k - 4, k + 2), (k + LAST - 3, c.K))]); ask, C = T.copy(), solve(T)
    for _ in range(ROUNDS): S = np.stack([A @ C[:, 0], A @ C[:, 1], Z @ C[:, 2]], 1); ask[ends] += (T - S)[ends]; C = solve(ask)  # drawn straight, the corners of the car come out too round: ask for more there, by what was missing
    return C


def surface(level=5, relief=()):
    from surface import Surface
    return Surface(sys.modules[__name__], points(cage()), relief, level)


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.55; [print(n, 'fit, mm:', np.abs(np.array([f(p[0]) for p in q]) - np.array(q)[:, 1:]).max(0).round(4) * 1000) for n, q, f in (('MIDDLE', MIDDLE, line(MIDDLE, (4, 8), .235)), ('RAIL', RAIL, line(RAIL, 8)), ('BELT', BELT, line(BELT, 6)), ('CREASE', CREASE, line(CREASE, 7)), ('SHUT', SHUT, line(SHUT, 4)), ('SIDE', list(zip(*SIDE)), line(list(zip(*SIDE)), 7)))]; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1)); [print('  ', c.where(n) if hasattr(c, 'where') else [('top', *map(int, a[0])) if len(a := np.argwhere(c.top == n)) else ('ring', *map(int, np.argwhere(c.ring == n)[0]))], (off[n] * 1000).round(1), T[n].round(3), P[n].round(3)) for n in np.argsort(-off)[:14]]
    views = [((-4.6, 1.45, 3.6), (1.0, .66, 0), 23), ((7.9, 1.6, 3.6), (2.1, .66, 0), 23), ((mid, .9, 13), (mid, .72, 0), 13), ((-9, 1.0, 0), (0, .72, 0), 12), ((13, 1.1, 0), (3, .74, 0), 12), ((mid, 13, .01), (mid, 0, 0), 14)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(900, 480))
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
