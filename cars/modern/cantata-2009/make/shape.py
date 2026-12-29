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

WHEELBASE = 2.795
RADIUS, TYRE = .326, dict(F=.225, R=.225)  # 225/45 R18: .3299 free, a little less under load
HALF = dict(F=.7985, R=.7985)  # half the tracks
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8
LAST = STATIONS - 1
FOOT = .15  # where the windscreen stands on the middle of the car

# ---- lines along the car. MIDDLE (x, y); the others (x, y, z)
MIDDLE = [(-.836, .726), (-.808, .760), (-.741, .812), (-.676, .850), (-.611, .879), (-.479, .920), (-.348, .945), (-.216, .966), (-.084, .982), (.05, .995), (.15, 1.004),
          (.30, 1.062), (.444, 1.119), (.577, 1.177), (.709, 1.234), (.842, 1.288), (.974, 1.342), (1.107, 1.388), (1.24, 1.419), (1.374, 1.440), (1.515, 1.455), (1.649, 1.465), (1.783, 1.469), (1.916, 1.468), (2.05, 1.463), (2.184, 1.453), (2.319, 1.437), (2.453, 1.413), (2.587, 1.384), (2.721, 1.352), (2.855, 1.315),
          (2.99, 1.274), (3.124, 1.230), (3.258, 1.180), (3.393, 1.140), (3.453, 1.124), (3.528, 1.113), (3.662, 1.099), (3.797, 1.088), (3.835, 1.086)]  # hood, the foot of the windscreen, and one bow over the roof that runs on through the rear window to the lip of a short high lid
RAIL = [(.23, 1.000, .735), (.286, 1.025, .733), (.45, 1.100, .715), (.65, 1.187, .688), (.85, 1.270, .648), (1.02, 1.332, .610), (1.25, 1.388, .588), (1.5, 1.418, .575), (1.8, 1.432, .568), (2.1, 1.424, .570), (2.3, 1.398, .580), (2.476, 1.355, .600),
        (2.65, 1.310, .617), (2.85, 1.250, .636), (3.05, 1.188, .650), (3.2, 1.140, .658), (3.312, 1.106, .658), (3.45, 1.082, .640), (3.6, 1.069, .59), (3.75, 1.064, .50)]
SHUT = [(-.50, .829, .728), (-.30, .872, .776), (-.12, .888, .799), (0, .903, .807), (.12, .918, .810), (.25, .933, .811)]  # in front: the shoulder of the hood, that runs into the bright line under the windows
BELT = [(.20, .927, .810), (.38, .946, .812), (.62, .9635, .815), (.87, .980, .818), (1.115, .994, .816), (1.36, 1.0075, .811), (1.68, 1.021, .805), (1.985, 1.035, .797), (2.23, 1.046, .789), (2.48, 1.053, .781), (2.66, 1.057, .773), (2.85, 1.058, .760), (3.03, 1.053, .742), (3.2, 1.047, .722), (3.4, 1.042, .690), (3.6, 1.040, .648), (3.75, 1.043, .60)]  # the bright strip: from the tip of the front lamp under the windows to behind the last pane
UPPER = [(1.4, .926, .862), (1.7, .948, .858), (2.1, .977, .843), (2.5, .997, .828), (2.8, 1.006, .811), (3.0, 1.005, .794), (3.2, .997, .770)]  # over the rear wheel
CREASE = [(-.25, .863, .785), (-.15, .858, .829), (-.03, .847, .858), (.10, .837, .8695), (.25, .829, .8755), (.45, .825, .8775), (.74, .828, .8765), (1.0, .837, .8740), (1.30, .851, .8725), (1.62, .871, .870), (1.94, .895, .8655), (2.22, .915, .8605), (2.46, .930, .8555), (2.65, .9385, .8505), (2.79, .943, .8455), (2.98, .945, .836), (3.12, .941, .826), (3.246, .931, .812)]  # the shoulder of the side, soft: the column of the cage that runs from the tip of the lamp to the tail lamp. The sharp line of the doors is not this but panels.FLANK, laid on the finished skin: it is born in the middle of the door and may not climb over the fender
# the bent line of the side: it is born behind the front wheel, climbs through both handles in one long bow and lies down over the tail lamp. Before the door it is only the full shoulder of the fender
FRONT = [(-.836, .726, 0), (-.824, .729, .18), (-.789, .739, .36), (-.722, .753, .515), (-.655, .763, .640), (-.555, .800, .706), (-.41, .842, .751), (-.25, .863, .785)]  # the front edge of the hood under the bright bar, then along the lamp to its tip
REAR = [(3.800, .902, 0), (3.796, .901, .16), (3.783, .900, .32), (3.762, .907, .48), (3.720, .922, .60), (3.622, .934, .712), (3.44, .937, .784), (3.246, .931, .812)]  # the edge under the lid: over the plate, along the top of the tail lamp to its tip
AT = dict(middle=[None, -.76, -.62, -.45, -.28, -.12, .04, .16, .38, .64, .90, 1.17, 1.50, 1.84, 2.15, 2.45, 2.72, 2.99, 3.25, 3.51, 3.832, None],
          rail=[None] * 7 + [.25, .45, .70, .94, 1.18, 1.48, 1.80, 2.10, 2.37, 2.61, 2.85, 3.08, 3.33, 3.72, None],
          belt=[None, -.47, -.36, -.25, -.12, .0, .12, .25, .47, .73, 1.00, 1.30, 1.62, 1.94, 2.23, 2.47, 2.68, 2.89, 3.10, 3.33, 3.62, None],
          crease=[None, -.20, -.14, -.07, .01, .11, .22, .35, .52, .74, 1.00, 1.30, 1.62, 1.94, 2.22, 2.46, 2.65, 2.79, 2.91, 3.01, 3.12, None])
UNDER = {1: (-.335, .868, .766), 2: (-.25, .876, .778), 3: (-.16, .876, .802), 4: (-.055, .871, .829), 5: (.055, .862, .849)}  # just under the shoulder of the hood, where it rounds over into the fender
ACROSS = {1: (.23, .46, .68, .86), 2: (.23, .46, .68, .86), 3: (.24, .47, .68, .855), 4: (.24, .47, .675, .845), 5: (.245, .485, .695, .855), 6: (.255, .515, .735, .88)}  # where the lines between lie on the hood, as shares of its half width

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .640, .575, .500, .430, .350, .275, .215]
NOSE = [[(0, -.880), (.20, -.870), (.38, -.838), (.50, -.797), (.60, -.742), (.70, -.662), (.75, -.610), (.79, -.550), (.815, -.495)],
        [(0, -.902), (.20, -.890), (.38, -.855), (.50, -.815), (.60, -.765), (.70, -.692), (.76, -.632), (.80, -.575), (.84, -.500)],
        [(0, -.920), (.20, -.909), (.38, -.877), (.50, -.838), (.60, -.790), (.70, -.722), (.78, -.645), (.83, -.575), (.870, -.490)],
        [(0, -.929), (.20, -.918), (.38, -.888), (.50, -.850), (.60, -.805), (.70, -.743), (.796, -.660), (.85, -.585), (.888, -.490)],
        [(0, -.930), (.20, -.919), (.38, -.888), (.50, -.850), (.60, -.804), (.70, -.742), (.796, -.655), (.855, -.575), (.892, -.480)],
        [(0, -.920), (.20, -.910), (.38, -.880), (.50, -.843), (.60, -.798), (.70, -.735), (.79, -.650), (.85, -.565), (.888, -.475)],
        [(0, -.885), (.20, -.876), (.38, -.848), (.50, -.812), (.60, -.768), (.70, -.703), (.78, -.625), (.835, -.545), (.868, -.470)]]
LOW = dict(F=[0, .165, .325, .470, .597, .702, .782, .880])  # places across the car of the columns, low on the nose
SIDE_Y = [0, .790, .700, .580, .490, .400, .325, .168]
FOLD = [(.42, .277), (.55, .280), (1.47, .311), (1.86, .330), (2.22, .349), (2.45, .360)]  # the low fold of the doors (x, y): over it the skin swells out to it, under it it turns in to the sill
SIDE = [[(-.56, .770), (-.45, .800), (-.25, .846), (0, .878), (.2, .889), (.4, .887), (.8, .882), (1.3, .879), (1.9, .877), (2.4, .877), (2.8, .876)],
        [(-.56, .790), (-.45, .834), (-.25, .874), (0, .900), (.3, .905), (.5, .895), (.9, .882), (1.4, .878), (1.9, .878), (2.4, .888), (2.8, .897)],
        [(-.56, .815), (-.45, .862), (-.25, .900), (0, .913), (.36, .912), (.6, .895), (1.0, .883), (1.5, .880), (2.0, .882), (2.45, .902), (2.8, .911)],
        [(-.56, .840), (-.45, .883), (-.25, .912), (0, .917), (.36, .915), (.6, .897), (1.0, .888), (1.5, .886), (2.0, .888), (2.45, .908), (2.8, .916)],
        [(-.55, .862), (-.45, .892), (-.25, .915), (0, .9175), (.36, .915), (.6, .900), (1.0, .895), (1.5, .894), (2.0, .895), (2.45, .910), (2.8, .917)],
        [(-.545, .866), (-.45, .892), (-.25, .913), (0, .915), (.36, .908), (.6, .902), (1.0, .903), (1.5, .903), (2.1, .902), (2.45, .908), (2.8, .9155)],
        [(-.535, .845), (-.45, .868), (-.25, .888), (0, .885), (.36, .874), (.6, .868), (1.0, .866), (1.5, .866), (2.1, .867), (2.45, .873), (2.8, .887)]]  # half the width of the car at each row (x, z): hollow under the bent line of the doors, full round both wheels
# the back: rows that lie on its folds, each drawn from the middle (left) to the corner of the car, places (x, y, z). Row 0 is REAR
TAIL = [[(3.757, .885, 0), (3.756, .885, .155), (3.752, .885, .31), (3.752, .885, .46), (3.720, .895, .602), (3.645, .895, .712), (3.545, .890, .774)],  # 1 the foot of the step under that edge; at the side through the upper half of the lamp
        [(3.770, .800, 0), (3.769, .800, .155), (3.767, .800, .31), (3.760, .802, .47), (3.736, .800, .610), (3.665, .795, .720), (3.556, .795, .787)],  # 2 behind the plate; the foot of the lamp
        [(3.803, .720, 0), (3.802, .720, .155), (3.797, .723, .31), (3.783, .735, .46), (3.745, .752, .605), (3.672, .755, .725), (3.560, .757, .792)],  # 3 under the plate
        [(3.832, .655, 0), (3.831, .656, .155), (3.826, .659, .31), (3.810, .670, .45), (3.768, .698, .600), (3.689, .715, .724), (3.576, .720, .800)],  # 4 the foot of the lid
        [(3.870, .605, 0), (3.868, .606, .155), (3.857, .611, .31), (3.832, .622, .46), (3.787, .645, .600), (3.706, .662, .720), (3.586, .674, .806)],  # 5 fold A, a shelf: over it the bumper looks up, under it it stands upright; it dies away round the corner
        [(3.885, .455, 0), (3.882, .455, .16), (3.870, .455, .32), (3.844, .455, .48), (3.797, .455, .610), (3.715, .455, .724), (3.598, .455, .814)],  # 6 where the bumper stands out furthest
        [(3.850, .297, 0), (3.848, .297, .16), (3.838, .296, .32), (3.812, .295, .47), (3.765, .290, .600), (3.684, .280, .712), (3.574, .264, .790)]]
HIPS = [([2.70, 2.90, 3.06, 3.20, 3.32, 3.42, 3.50, 3.55], [.820, .860, .880, .888, .890, .890, .890, .890], [.873, .862, .851, .840, .826, .808, .790, .772]),  # the same rows on along the side to the wheel: x, y, z
        ([2.70, 2.90, 3.06, 3.22, 3.35, 3.46, 3.55], [.745, .765, .782, .793, .796, .796, .795], [.892, .884, .869, .850, .831, .809, .788]),
        ([2.70, 2.90, 3.06, 3.22, 3.35, 3.46, 3.55], [.655, .675, .703, .728, .742, .752, .757], [.908, .904, .889, .866, .844, .818, .794]),
        ([2.70, 2.90, 3.06, 3.22, 3.35, 3.46, 3.56], [.545, .575, .622, .668, .696, .713, .720], [.9155, .912, .900, .876, .852, .825, .799]),
        ([2.70, 2.90, 3.06, 3.22, 3.35, 3.46, 3.57], [.440, .480, .540, .594, .638, .663, .674], [.9165, .914, .905, .884, .860, .833, .804]),
        ([2.70, 2.90, 3.06, 3.22, 3.35, 3.46, 3.59], [.345, .370, .405, .435, .450, .455, .455], [.9155, .915, .908, .890, .868, .844, .815]),
        ([2.70, 2.90, 3.06, 3.22, 3.35, 3.46, 3.56], [.176, .184, .196, .211, .231, .247, .262], [.884, .889, .885, .870, .850, .825, .793])]
HIP_END = [3.49, 3.50, 3.50, 3.505, 3.515, 3.53, 3.505]  # where the last column of the side stands: behind the corner of the tail lamp, or the fender between the lamp and the bumper would lie on two charts

NOSE_END = [(-.475, .755, .803), (-.565, .690, .790), (-.562, .590, .813), (-.557, .500, .840), (-.550, .420, .866), (-.545, .325, .870), (-.535, .200, .848)]  # where the nose ends and the side begins: before the corner of the lamp, for the same reason


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    C = COLUMNS - 1; K = C + LAST
    return {('j', 3): {**along(7, 11, .7), **along(11, 15, .35), **along(15, 19, .5)}, ('j', 5): {4: .2, 5: .4, **along(6, 15, .6), 15: .3},
            ('j', 7): {**along(0, 2, .4), 15: .3, 16: .6, 17: .9, 18: .9, 19: .7, 20: .8},
            ('i', 0): {**along(0, 3, 1.6), **along(3, 7, .9)}, ('i', 7): along(0, 3, 1.), ('i', 20): {**along(0, 3, 1.5), 3: 1.2, 4: .7}, ('i', LAST): {**along(0, 6, 3.5), 6: 2.},
            ('r', 1): {K + 4: 1., **along(K + 5, K + 7, 2.5)}, ('r', 5): {K + 2: .3, K + 3: .9, **along(K + 4, K + 7, 1.6)}, ('r', 6): {C + 7: .5, C + 8: 1., **along(C + 9, C + 15, 1.4), C + 15: .6}, ('r', 4): along(K + 4, K + 7, .8)}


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
    mid, rail, belt, upper, crease, shut = line(MIDDLE, (6, 11), FOOT), line(RAIL, 8), line(BELT, 7), line(UPPER, 4), line(CREASE, 7), line(SHUT, 4); P = np.full((c.n, 3), np.nan); put = lambda i, j, p: P.__setitem__(c.top[i, j], p)
    for j in range(COLUMNS): put(0, j, FRONT[j]); put(LAST, j, REAR[j])
    for i in range(1, LAST):
        xm, xb, xc = AT['middle'][i], AT['belt'][i], AT['crease'][i]; ym = mid(xm)[0]; put(i, 0, (xm, ym, 0)); yc, zc = crease(xc); put(i, 7, (xc, yc, zc))
        if i <= 6:  # the hood: a flat arch across, that falls faster towards the fender
            ys, zs = shut(xb); put(i, 5, (xb, ys, zs))
            for j, t in enumerate(ACROSS[i], 1): x = xm + (xb - xm) * t ** 2.2; yk, zk = shut(x); top = mid(x)[0]; put(i, j, (x, top - (top - yk) * (t * zs / zk) ** 2.4, t * zs))
            put(i, 6, UNDER[i] if i in UNDER else ((xb + xc) / 2, (ys + yc) / 2 + .006, (zs + zc) / 2 + .0048))
        else:
            xr = AT['rail'][i]; yr, zr = rail(xr); yb, zb = belt(xb); put(i, 3, (xr, yr, zr)); put(i, 5, (xb, yb, zb))
            for j, t in ((1, .34), (2, .68)): put(i, j, (xm + (xr - xm) * t ** 2.2, ym + (yr - ym) * t ** 2.3, zr * t))
            bow = np.interp(i, [7, 9, 12, 15, 17, 19], [.004, .012, .018, .014, .006, 0]); put(i, 4, ((xr + xb) / 2, (yr + yb) / 2 + bow * .55, (zr + zb) / 2 + bow))
            a = np.array([(xb + xc) / 2, (yb + yc) / 2 + .006, (zb + zc) / 2 + .008]); w = np.clip((i - 10) / 3, 0, 1); xu = (xb + xc) / 2; put(i, 6, a * (1 - w) + np.array([xu, *upper(xu)]) * w)
    front = Bow(NOSE, -.25, -1); hips = [PchipInterpolator(x, np.stack([y, z], 1)) for x, y, z in HIPS]; corner = COLUMNS - 1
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
    z = P[c.ring[:, 1:], 2]; P[c.ring[:, 1:], 2] = np.where(z > .89, .89 + (z - .89) * .62, z)  # the surface swells past its places where the side is fullest: taken off beforehand, so that the car is as wide as it should be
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
    folded = set(c.ring[c.K - COLUMNS + 1:, 1:].ravel().tolist()); firm = set(c.ring[COLUMNS - 1, 1:3].tolist()); D = [(q[n:n + 4], w * (.05 if len(folded & set(q[n:n + 4].tolist())) > 1 else LOOSE if firm & set(q[n:n + 4].tolist()) else 1)) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 6; keep[c.top[:, 0]] = 4; keep[c.top[7:, 3]] = 3; keep[c.top[1:, 5]] = 3; keep[c.top[1:, 7]] = 3; keep[c.top[1:9, 6]] = [8, 8, 8, 5, 4, 3, 3, 3]; keep[c.ring[c.K - COLUMNS + 1:, 1:]] = 6; keep[c.ring[COLUMNS - 2, 1:4]] = 2; keep[c.ring[COLUMNS - 1, 1:4]], keep[c.ring[COLUMNS + LAST - 1, 1:4]] = KEEP, KEEP * .8  # the back goes through its places: they are folds, not a sweep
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
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.47; [print(n, 'fit, mm:', np.abs(np.array([f(p[0]) for p in q]) - np.array(q)[:, 1:]).max(0).round(4) * 1000) for n, q, f in (('MIDDLE', MIDDLE, line(MIDDLE, (6, 11), FOOT)), ('RAIL', RAIL, line(RAIL, 8)), ('BELT', BELT, line(BELT, 7)), ('CREASE', CREASE, line(CREASE, 7)), ('SHUT', SHUT, line(SHUT, 4)))]; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1)); [print('  ', c.where(n) if hasattr(c, 'where') else [('top', *map(int, a[0])) if len(a := np.argwhere(c.top == n)) else ('ring', *map(int, np.argwhere(c.ring == n)[0]))], (off[n] * 1000).round(1), T[n].round(3), P[n].round(3)) for n in np.argsort(-off)[:14]]
    views = [((-4.6, 1.45, 3.6), (1.0, .66, 0), 23), ((7.9, 1.6, 3.6), (2.1, .66, 0), 23), ((mid, .9, 13), (mid, .72, 0), 13), ((-9, 1.0, 0), (0, .72, 0), 12), ((13, 1.1, 0), (3, .74, 0), 12), ((mid, 13, .01), (mid, 0, 0), 14)]
    look.sheet(r['F'], P, sys.argv[1], views=views[:2] if len(sys.argv) > 2 else views, size=(1300, 700) if len(sys.argv) > 2 else (900, 480))
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
