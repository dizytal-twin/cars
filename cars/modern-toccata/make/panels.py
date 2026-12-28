"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/cut.py, made/sheet.py).

Every outline is drawn once and laid on the two charts of the skin. All levels are cut along these same outlines; a coarser one only takes fewer points on them.
The places were read from photographs: a line of a photograph is laid on the skin through the camera that took it, and where several show the same line the middle of them was taken.
bent, fair, Crease and the order in which build() works come from cars/science-evening/make/panels.py, the faces of the doors are done as in cars/modern-andante/make/panels.py (about.json)."""
import numpy as np
from shape import COLUMNS, HUB, LIP, STATIONS  # first: it knows where made/ is
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from cut import GRID, X, Y, Z, Cut, Kept, View, agreed, along, biggest, cells, chains, curve, mirrored, picked, ring, side_of, straight  # noqa: F401
from sheet import Sheets, soft
from surface import smooth, unit

ARCH = .432  # radius of the openings for the wheels
GRIP = {'F': (1.402, .933, .075), 'R': (2.470, 1.010, .075)}  # the grips of the doors: x, y, how they lean
SEAL = .006  # the rubber round a pane
ARCHES = {'F': [(-.505, .30), (-.478, .42), (-.450, .55), (-.408, .665), (-.360, .742), (-.305, .795), (-.200, .838), (-.050, .863), (.130, .884), (.262, .884), (.325, .845), (.385, .765), (.460, .665), (.512, .575), (.506, .490), (.485, .400)],
          'R': [(2.296, .40), (2.308, .55), (2.350, .690), (2.420, .785), (2.530, .843), (2.650, .868), (2.860, .886), (2.985, .884), (3.070, .857), (3.150, .775), (3.238, .682), (3.195, .548), (3.16, .40)]}  # the outer edge of the dark border round the wheels (x, y): straight sides, not a circle


def apart(P, q):
    """how far places (u, v) lie from a line of straight pieces"""
    q = np.asarray(q, float); a, d = q[:-1], np.diff(q, axis=0); shape = P.shape[:-1]; P = P.reshape(-1, 2); out = np.full(len(P), 9.)
    for a_, d_ in zip(a, d): t = np.clip(((P - a_) @ d_) / (d_ @ d_), 0, 1); out = np.minimum(out, np.hypot(*(P - a_ - t[:, None] * d_).T))
    return out.reshape(shape)


def within(P, q): return shapely.contains_xy(Polygon(q), P[..., 0], P[..., 1])


# ---- small forms the cage is too coarse for: how far the skin stands out
def flare(P, N):
    """the metal rises to the dark border round each wheel in one flat facet that follows its straight sides"""
    out = np.zeros(P.shape[:-1]); on = P[..., 2] > .62
    for h in 'FR':
        near = on & (np.abs(P[..., 0] - HUB[h][0]) < .75) & (P[..., 1] < 1.0)
        if near.any(): p = P[near][:, :2]; d = apart(p, ARCHES[h]) * np.where(within(p, ARCHES[h]), -1, 1); out[near] += .0080 * np.clip(lower(higher((.054 - d) / .046, 0 * d, .20), 0 * d + 1, .20), 0, 1) * smooth((p[:, 1] - .36) / .10)
    return out * smooth((P[..., 2] - .70) / .10)


def bowls(P, N):
    """what the hand goes into behind each grip"""
    out = np.zeros(P.shape[:-1])
    for x, y, lean in GRIP.values(): u, v = P[..., 0] - x, P[..., 1] - y - (P[..., 0] - x) * lean; out -= .017 * smooth((1 - np.sqrt((u / .088) ** 2 + (v / .044) ** 2)) / .60)
    return out * smooth((P[..., 2] - .7) / .1)


def eased(line, n=80):
    """one smooth curve through the few places that say where a fold runs"""
    from scipy.interpolate import CubicSpline
    q = np.array(line, float); u = np.linspace(q[0, 0], q[-1, 0], n); return np.stack([u, CubicSpline(q[:, 0], q[:, 1], bc_type='natural')(u)], 1)


class Crease:
    """a fold of the metal along a line. Across the line the slope is given at a few distances (knots) and runs straight from one to the next, so a sheet with a row of points at every knot shows it without a dent (rows). line: places (u, v); axes: which coordinate of a place is u and which is v; the distance is v less the line; fade: how strong it is at a place"""
    def __init__(s, line, axes, knots, fade, turn=1):
        s.line, s.axes, s.turn, s.fade = eased(line), axes, turn, fade; s.d, s.slope = np.array(knots, float).T; s.high = np.r_[0, np.cumsum((s.slope[1:] + s.slope[:-1]) / 2 * np.diff(s.d))]

    def __call__(s, P, N=None):
        u, v = (P[..., k] for k in s.axes); d = (v - np.interp(u, *s.line.T)) * s.turn; k = np.clip(np.searchsorted(s.d, d) - 1, 0, len(s.d) - 2); t = np.clip(d, s.d[0], s.d[-1]); g = np.interp(t, s.d, s.slope); return (s.high[k] + (s.slope[k] + g) / 2 * (t - s.d[k])) * s.fade(*(P[..., i] for i in range(3)))

    def rows(s, u0, u1, few=False, n=60):
        """the lines (u, v) on which a sheet needs points"""
        u = np.linspace(u0, u1, n); v = np.interp(u, *s.line.T); D = s.d if not few else [s.d[0], s.d[[1, -2]].mean(), s.d[-1]]; return [np.stack([u, v + d * s.turn], 1) for d in D]


def step(high, wide, r): return [(-r, 0), (r, high / wide), (wide - r, high / wide), (wide + r, 0)]  # up by `high` within `wide`, round over r at both ends


def lower(a, b, k):
    """the lower of two faces, the edge where they meet rounded over: k is how far under it the rounding reaches there, times four"""
    h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k / 4


def higher(a, b, k): return -lower(-a, -b, k)


class Flank:
    """the side of this car: flat faces that meet in straight folds, nothing else. Each face is a plane over the calm skin of the cage and what one sees is the lowest of them, so every edge between two is as straight as they are flat.
    Door: the skin itself, one flat face from the foot of the front door to the handle of the rear one.
    REAR, FRONT: a straight fold that slants from the foot up to the handle or the mirror; past it the metal rises evenly (RISE) towards the wheel, over the wheel it rolls into a face that goes back again (AWAY) to the end of the car.
    Over them that face ends under the shoulder (UNDER, FRONT_TOP), at the foot it is cut off by a face that turns in (CUT): hence the long triangle over the dark foot of the doors.
    SHOULDER: under this line a narrow face turns in, broadest at the tail lamp. FOOT, EDGE: the dark foot stands out as a wedge, broadest between the doors."""
    SHOULDER, FOOT, EDGE = eased([(1.00, .966), (1.90, 1.050), (2.60, 1.107), (3.24, 1.146)]), [(.40, .396), (1.61, .478), (2.32, .424)], [(.40, .374), (1.57, .413), (2.32, .421)]
    REAR, FRONT, RISE, AWAY = [(.44, 1.585), (1.05, 2.212)], [(.44, .625), (.97, .945)], .078, ((3.06, .038), (.29, .075))  # (y, x) of the folds; the slope past them; where the far face starts from the skin and its slope (rear, front)
    CUT, TOP, FRONT_TOP, r = .34, .17, .995, .0045

    def __init__(s, turned=1., soft=.016): s.turned, s.soft = turned, soft  # turned: how much of the narrow face under the shoulder there is; soft: how gently the swells end under it

    def broad(s, x): return np.interp(x, [1.0, 2.10, 2.72, 3.24], [.075, .072, .027, .024])  # how broad the face under the shoulder is

    def faces(s, x, y):
        """how far each face of the two swells stands out: {R, F: (rising, cut off at the foot, ending under the shoulder, going back)}"""
        on = lambda q: np.interp(x, *np.array(q).T); foot = s.CUT * (y - on(s.FOOT)); out = {}
        for h, line, sign, top, (x9, away) in (('R', s.REAR, 1, on(s.SHOULDER) - s.broad(x), s.AWAY[0]), ('F', s.FRONT, -1, s.FRONT_TOP + 0 * x, s.AWAY[1])):
            (y0, x0), (y1, x1) = line; t = (x1 - x0) / (y1 - y0); d = (x - x0 - t * (y - y0)) * sign / np.hypot(1, t); out[h] = s.RISE * d, foot, s.TOP * (top - y), away * (x9 - x) * sign
        return out

    def __call__(s, P, N=None):
        shape = P.shape[:-1]; P = P.reshape(-1, 3); x, y, z = P.T; on = (z > .74) & (x > .30) & (x < 3.38) & (y < 1.16); out = np.zeros(len(P))
        if on.any(): out[on] = s.raw(x[on], y[on])
        return out.reshape(shape)

    def raw(s, x, y):
        on = lambda q: np.interp(x, *np.array(q).T); k = s.RISE * s.r; out = 0
        for rise, foot, top, away in s.faces(x, y).values(): out = out + higher(lower(lower(lower(rise, away, .018), top, s.soft), foot, 4 * k), 0 * x, 2 * k)
        y1 = on(s.SHOULDER); w = s.broad(x); deep = s.turned * .0125 * smooth((x - 1.95) / .70) * smooth((3.40 - x) / .45); d = y1 - y; t = np.clip((d - w) / .26, 0, 1); out = out - deep * np.where(d < w, higher(lower(d / w, 0 * x + 1, .16), 0 * x, .16), lower((1 - t) ** 2, 0 * x + 1, .16))
        y4, y5 = on(s.FOOT) - .008, on(s.EDGE); far = np.maximum(y4 - y5, 1e-4); ends = np.clip((x - .40) / .10, 0, 1) * np.clip((2.34 - x) / .08, 0, 1); d = y4 - y
        return out + ends * (.36 * np.clip(lower(higher(d, 0 * x, .004), far, .004), 0, None) - .10 * np.clip(higher(d - far, 0 * x, .004), 0, .12))

    def edges(s):
        """where the faces meet, as lines (x, y): {name: line}"""
        out = {}; y = np.linspace(.40, 1.12, 1441)
        for h, line in (('R', s.REAR), ('F', s.FRONT)):
            fold, cut = [], []; xs = np.linspace(1.62, 2.34, 73) if h == 'R' else np.linspace(.47, .90, 44)
            for x in xs:
                rise, foot, top, away = s.faces(np.full(len(y), x), y)[h]; body = lower(rise, away, .018); k = np.nonzero((body[:-1] - foot[:-1]) * (body[1:] - foot[1:]) <= 0)[0]
                if len(k) and foot[k[0]] > .0008: cut.append((x, y[k[0]]))
            (y0, x0), (y1, x1) = line; Y = np.linspace(y0, y1, 200); X = x0 + (Y - y0) * (x1 - x0) / (y1 - y0); q = [f for f in s.faces(X, Y)[h]]; keep = (q[1] > .0010) & (q[2] > .0010); out['fold' + h], out['cut' + h] = np.stack([X, Y], 1)[keep], np.array(cut)
        return out

    def rows(s, few=False):
        """the lines the sheets need points on: one on either side of every edge"""
        L, r, E = [], s.r * 1.2, s.edges(); beside = lambda q, d: q + d * unit(np.stack([-np.gradient(q[:, 1]), np.gradient(q[:, 0])], 1))
        for h in 'RF': L += [beside(E['fold' + h], k * r) for k in (-1, 1)] + [beside(E['cut' + h], k * r) for k in ((0,) if few else (-1, 1))]
        for q, a, b in (*(((s.SHOULDER, 1.05, 3.22), (s.SHOULDER, 2.20, 3.22)) if not few else ()), (s.FOOT, .53, 2.29), (s.EDGE, .53, 2.29)):
            x = np.linspace(a, b, 70); y = np.interp(x, *np.array(q).T) - (.008 if q is s.FOOT else s.broad(x) if a == 2.20 else 0); L += [np.stack([x, y + k * r], 1) for k in ((0,) if few else (-1, 1))]
        return L


FLANK, FLANK_FAR = Flank(), Flank(0., .045)  # from afar there are not the points to show the narrow face, and half shown it is a stain


class Calm:
    """the doors and the metal round the rear wheel are one pressed face: under the shoulder the skin of the cage, which a hundred places read from photographs pull about by a few millimetres, gives way to one face of the second degree (six numbers, laid as close as it goes to the cage). Its slope changes evenly, so whatever it mirrors runs through it in one line"""
    def __init__(s): s.c = None
    form = staticmethod(lambda x, y: np.stack([1 + 0 * x, x / 1.7 - 1, (x / 1.7 - 1) ** 2, (y - .7) / .3, ((y - .7) / .3) ** 2, (x / 1.7 - 1) * (y - .7) / .3], -1))

    def fit(s, S):
        P = np.vstack([c.P.reshape(-1, 3)[::7] for c in (S.body, S.ring)]); x, y, z = P.T; g = (z > .74) & (x > .50) & (x < 3.02) & (y > .42) & (y < np.interp(x, *FLANK.SHOULDER.T) - .07)
        a, n = np.unique(np.stack([x[g] // .04, y[g] // .04], 1), axis=0, return_index=True); A = s.form(x[g][n], y[g][n]); s.c = np.linalg.lstsq(A, z[g][n], rcond=None)[0]; e = (A @ s.c - z[g][n]) * 1000; print('the calm face of the side against the cage, mm: half', round(float(np.median(np.abs(e))), 1), '90 %', round(float(np.percentile(np.abs(e), 90)), 1), 'most', round(float(np.abs(e).max()), 1))

    def __call__(s, P, N):
        shape = P.shape[:-1]; P, N = P.reshape(-1, 3), N.reshape(-1, 3); x, y, z = P.T; on = (z > .74) & (x > .30) & (x < 3.38) & (y < 1.16) & (N[:, 2] > .5); out = np.zeros(len(P))
        if on.any(): x, y, z = P[on].T; w = np.clip((np.minimum(np.interp(x, *FLANK.SHOULDER.T), .905 + .15 * np.maximum(x - .5, 0)) - y) / np.interp(x, [.6, 1.4], [.13, .072]), 0, 1) * smooth((x - .30) / .34) * smooth((3.08 - x) / .50) * smooth((y - .28) / .13); out[on] = w * (s.form(x, y) @ s.c - z) * N[on, 2]
        return out.reshape(shape)


CALM = Calm()


class Cheek:
    """the corner of the front bumper: from the lower corner of the mask one fold runs out over the lamp, and at the corner of the car it turns down beside it to the foot of the painted part. The lamp and the face inside it lie further back"""
    HIGH, OUT = [(.40, .792), (.555, .776), (.680, .751), (.770, .728), (.90, .69)], [(.36, .872), (.483, .851), (.60, .832), (.66, .824), (.75, .800)]  # (z, y) and (y, z)
    DEEP, QUICK, r = .020, 26., .005

    def __call__(s, P, N=None):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]; soft_ = lambda d: np.where(d > s.r, d, np.where(d < -s.r, 0, (d + s.r) ** 2 / (4 * s.r))); on = (x < -.30) & (y < .80) & (z > .3)
        over, out = soft_(np.interp(z, *np.array(s.HIGH).T) - y), soft_(np.interp(np.clip(y, .36, .75), *np.array(s.OUT).T) - z); return -s.DEEP * (1 - np.exp(-s.QUICK * over)) * (1 - np.exp(-s.QUICK * out)) * smooth((y - .385) / .06) * smooth((z - .46) / .20) * on

    def rows(s, few=False):
        z, y = np.linspace(.575, .795, 40), np.linspace(.42, .715, 40); a, c = np.stack([z, np.interp(z, *np.array(s.HIGH).T)], 1), np.stack([np.interp(y, *np.array(s.OUT).T), y], 1); return [q + n * k * s.r * 1.1 for q, n in ((a, np.array([.22, .975])), (c, np.array([.98, .17]))) for k in ((0,) if few else (-1, 1))]


CHEEK = Cheek()
FIELD = [(-.47, 1.072), (.47, 1.072), (.485, 1.050), (.285, .872), (.200, .852), (-.200, .852), (-.285, .872), (-.485, 1.050), (-.47, 1.072)]  # the hollow of the hatch in which the plate lies (z, y)


def field(P, N):
    out = np.zeros(P.shape[:-1]); on = (P[..., 0] > 3.5) & (np.abs(P[..., 2]) < .56) & (P[..., 1] > .80) & (P[..., 1] < 1.12)
    if on.any(): p = P[on][:, [2, 1]]; d = apart(p, FIELD) * np.where(within(p, FIELD), 1, -1); out[on] = -.009 * smooth((d + .002) / .046)
    return out


hood_ = lambda x, y, z: smooth((y - .74) / .05) * smooth((.16 - x) / .22) * smooth((x + .83) / .10)
BONNET = Crease([(-.80, .395), (-.55, .452), (-.25, .505), (.10, .548)], (0, 2), step(.0060, .045, .010), hood_, -1), Crease([(-.83, .165), (-.55, .205), (-.25, .245), (.10, .285)], (0, 2), step(.0040, .040, .010), hood_, -1)  # two lines on each half of the hood
TURN_IN = Crease([(0, .722), (.30, .727), (.46, .736), (.62, .744)], (2, 1), step(-.022, .058, .007), lambda x, y, z: (x > 3.4) * smooth((.70 - z) / .08) * smooth((y - .56) / .05), -1)  # the lower fold of the hatch: under it the metal turns in
CREASES = [(BONNET[0], 'top', -.76, .10, .12), (BONNET[1], 'top', -.80, .10, .12), (TURN_IN, 'back', .002, .70, .07)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (CALM, flare, bowls, FLANK, CHEEK, field, *(c[0] for c in CREASES))


# ---- the outlines: places in space (x, y, z), or seen from one side
def bent(q, r, n=9):
    """straight sides through the corners q, each corner rounded: r one radius or one for each inner corner"""
    q = np.asarray(q, float); r = np.broadcast_to(r, len(q) - 2); out = [q[:1]]
    for a, p, c, by in zip(q, q[1:], q[2:], r):
        u, v = (a - p) / np.linalg.norm(a - p), (c - p) / np.linalg.norm(c - p); half = np.arccos(np.clip(u @ v, -1, 1)) / 2; d = min(by / np.tan(half), .49 * np.linalg.norm(a - p), .49 * np.linalg.norm(c - p)) if half < 1.55 else 0
        t = np.linspace(0, 1, n)[:, None]; w = np.sin(half); A, C = p + u * d, p + v * d; out.append(((1 - t) ** 2 * A + 2 * w * t * (1 - t) * p + t ** 2 * C) / ((1 - t) ** 2 + 2 * w * t * (1 - t) + t ** 2) if d else p[None])
    return np.vstack([*out, q[-1:]])


def fair(q, n=40, k=5):
    """one curve of k controls near the places q, from the first to the last of them"""
    from scipy.interpolate import BSpline
    q = np.asarray(q, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t /= t[-1]; k = min(k, len(q)); p = min(3, k - 1); knots = np.r_[[0.] * p, np.linspace(0, 1, k - p + 1), [1.] * p]; B = lambda x: BSpline.design_matrix(np.clip(x, 0, 1 - 1e-12), knots, p).toarray()
    w = np.ones(len(q)); w[[0, -1]] = 1e3; c = np.linalg.lstsq(B(t) * w[:, None], q * w[:, None], rcond=None)[0]; return B(np.linspace(0, 1, n)) @ c


def flow(q, n=70):
    """a line that runs across the car through the places q, without swinging beyond them"""
    from scipy.interpolate import PchipInterpolator
    q = np.asarray(q, float); u = np.linspace(q[0, 0], q[-1, 0], n); return np.stack([u, PchipInterpolator(*q.T)(u)], 1)


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


SEAM = {'F': ([(-.424, .902), (-.458, .871)], [(-.458, .871), (-.414, .836), (-.340, .784), (-.240, .700)]), 'R': ([(3.262, 1.112), (3.310, 1.084), (3.362, 1.053)], [(3.362, 1.053), (3.252, .958), (3.102, .842), (2.955, .728)])}  # down the end of the lamp, then where the bumpers end (x, y)
MASK = [(0, .602), (.404, .602), (.552, .769), (.836, .871)]  # the lower edge of the black band in front, which holds the grille and the hidden lamps (z, y): level, up along the grille, out along the lamps
MASK_ROUND = (.055, .11)
EDGE_IN = [(.900, .470), (.824, .455), (.746, .435), (.671, .413), (.600, .398)]  # where the grille ends and the lamps begin (y, z)
ROWS_Y = [.886, .815, .742, .672, .610]  # the four rows of the grille
DRL = [[(.782, .905), (.646, .897), (.634, .838), (.708, .856), (.769, .882)], [(.634, .889), (.478, .885), (.466, .834), (.535, .838), (.622, .861)], [(.601, .821), (.460, .813), (.446, .768), (.516, .776), (.590, .797)], [(.528, .752), (.440, .744), (.424, .704), (.478, .713)], [(.470, .690), (.419, .684), (.405, .645), (.434, .655)]]  # the five lit cells, outer to lower (z, y)
TIP = [(.832, .914), (.794, .908), (.720, .858), (.662, .834), (.640, .822), (.700, .832), (.770, .860), (.822, .880)]  # the outer end of the band, beyond and under them: the indicator
HEAD = [(.672, .738), (.772, .711), (.808, .655), (.838, .483), (.748, .546), (.655, .600), (.628, .620), (.650, .682)]  # the pocket of the real head lamp, low in the bumper
EYES = [[(.690, .712), (.772, .698), (.780, .652), (.688, .650)], [(.688, .640), (.782, .640), (.788, .583), (.700, .586)]]  # the two lamps in it
PAINT_LOW = [(0, .510), (.28, .507), (.42, .503), (.567, .487), (.685, .455), (.752, .430), (.80, .414), (.845, .405), (.884, .398)]  # the lower edge of the painted bumper
STRIP = [(0, .500), (.30, .495), (.47, .482), (.60, .450), (.69, .417), (.75, .399), (.80, .391), (.84, .390), (.884, .391)]  # the upper edge of the thin bright strip under it
MOUTH = [(0, .486), (.30, .482), (.47, .468), (.60, .436), (.70, .402), (.735, .388), (.66, .386), (0, .386)]
RADAR = [(0, .482), (.118, .482), (.108, .390), (0, .390)]
SKID = [(0, .346), (.30, .345), (.585, .332), (.700, .294), (.66, .297), (0, .297)]
DOOR = [(.548, 1.139), (.532, 1.100), (.500, 1.045), (.497, .963), (.512, .860), (.516, .750), (.516, .620), (.520, .460), (.524, .305)], [(.524, .305), (2.36, .305)], [(2.36, .305), (2.44, .56), (2.572, .766), (2.606, .846), (2.648, .930), (2.678, 1.046), (2.684, 1.121), (2.664, 1.180), (2.622, 1.243), (2.510, 1.420), (2.430, 1.563)]  # both doors together: front, foot, rear, up to the bright line (x, y)
CHROME = [(.548, 1.139), (.605, 1.186), (.711, 1.251), (.880, 1.347), (1.000, 1.411), (1.160, 1.488), (1.340, 1.545), (1.520, 1.570), (1.720, 1.578), (2.000, 1.579), (2.250, 1.575), (2.550, 1.562), (2.830, 1.537), (2.960, 1.514), (3.045, 1.486)]  # upper edge of the bright line over the windows, from the mirror to the rear pillar
GLASS = [(.572, 1.140), (.632, 1.180), (.755, 1.248), (.915, 1.342), (1.085, 1.434), (1.220, 1.493), (1.360, 1.532), (1.500, 1.550), (1.750, 1.558), (2.150, 1.555), (2.420, 1.544), (2.550, 1.530), (2.650, 1.512), (2.780, 1.480), (2.920, 1.431), (3.056, 1.369)]  # its lower edge, over the panes
BELT = [(.572, 1.140), (.70, 1.124), (.90, 1.119), (1.14, 1.127), (1.28, 1.138), (1.612, 1.169), (2.15, 1.200), (2.37, 1.215), (2.62, 1.239), (2.83, 1.300), (3.056, 1.369)]  # under them; behind the rear door it kicks up
GARNISH = [(3.045, 1.486), (3.18, 1.408), (3.31, 1.326), (3.437, 1.236)], [(3.437, 1.236), (3.365, 1.243), (3.25, 1.284), (3.14, 1.334), (3.056, 1.369)]  # on the rear pillar the line widens to a bright blade
CLOSE = [(1.725, 1.62), (1.712, 1.575), (1.670, 1.430), (1.612, 1.169), (1.590, 1.055), (1.582, 1.020), (1.566, .850), (1.566, .660), (1.560, .520), (1.550, .300), (1.549, .26)]  # the gap between the doors
FLAP = [(2.850, 1.076), (3.105, 1.090), (3.062, .940), (2.905, .934)]  # the flap of the tank, on the left
GATE_SIDE = [(2.93, 1.560, .50), (2.975, 1.530, .567), (3.045, 1.487, .606), (3.10, 1.468, .618), (3.19, 1.415, .637), (3.31, 1.334, .642), (3.45, 1.232, .651), (3.545, 1.190, .649), (3.612, 1.157, .664), (3.65, 1.138, .672)]  # the gap round the hatch, from the roof down
LID = [(3.605, 1.154, .667), (3.609, 1.085, .667), (3.625, .953, .635), (3.643, .850, .619), (3.645, .680, .605), (3.677, .630, .520), (3.703, .628, .327), (3.712, .624, .002)]  # down through the lamp, a slanting corner, level below
TAIL_LOW = [(3.362, 1.053, .808), (3.425, 1.023, .796), (3.495, .994, .762), (3.575, .961, .700), (3.627, .953, .634)]  # the lower edge of the tail lamp on the corner of the car
BAR_LOW = [(0, 1.090), (.50, 1.090), (.680, 1.088)]  # of the band across the hatch (z, y)
RED_BAR = [(.0, 1.102), (.35, 1.102), (.680, 1.107), (.797, 1.101), (.790, 1.120), (.680, 1.128), (.35, 1.124), (0, 1.124)]
TOOTH_G = [(.665, 1.095), (.655, 1.075), (.525, .955), (.475, .940), (.412, .940), (.492, 1.095)]  # the dark tooth on the hatch, hanging from the band
RED_Q, RED_G = [(.750, 1.086), (.722, 1.086), (.655, .979), (.684, .979)], [(.588, 1.084), (.548, 1.084), (.452, .965), (.493, .965)]  # the slanting light in each tooth
GATE_DARK = [(0, .676), (.40, .680), (.61, .681)]  # under it the hatch is black
REAR_LOW = [(3.12, .530, .910), (3.195, .548, .894), (3.41, .611, .836), (3.52, .645, .765), (3.645, .680, .605)]  # the lower edge of the painted corner behind
REAR_LAMP = [(.823, .516), (.804, .562), (.626, .587), (.484, .590), (.565, .535), (.705, .524)]
RED_MARK = [(.632, .533), (.590, .586), (.488, .590), (.562, .534)]
DIMPLE = [(.828, .504), (.840, .452), (.820, .425), (.747, .418), (.625, .412), (.565, .465), (.492, .548), (.565, .527), (.705, .513)]
SKID_R = [(0, .549), (.40, .541), (.49, .533), (.580, .455), (.66, .386), (.705, .366), (.69, .30), (0, .30)]


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    CALM.fit(S)
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .85) & (np.arange(P.shape[1]) > S.row(6.6))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .58)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.12)); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.05); hold = lambda q: b.uv(dense(q, .02))
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, hatch
    hood_side = np.vstack([top(np.array([(-.538, .768)])) + [[-.7, -.5], [0, 0]], top(fair([(-.538, .768), (-.46, .777), (-.36, .780), (-.24, .783), (-.12, .793), (.02, .815), (.13, .829), (.19, .838)], 50, 6)), top(bent([(.19, .838), (.262, .822), (.305, .785), (.370, .745), (.42, .72)], (.03, .05, .05)))[1:]])
    low = top(curve([(.155, .002), (.163, .15), (.188, .375), (.242, .560), (.340, .738), (.40, .80)])); hood_rear = top(curve([(.128, .002), (.136, .15), (.160, .375), (.212, .560), (.312, .750), (.36, .80)]))
    edge = np.vstack([top(np.array([(.10, .715)])), top(bent([(.20, .728), (.375, .735), (1.05, .592), (1.15, .580)], (.06, .20)))]); high = top(curve([(.952, .002), (.956, .22), (.978, .45), (1.08, .62)]))
    rail = top(curve([(1.02, .605), (1.12, .590), (1.32, .584), (1.8, .574), (2.4, .562), (2.75, .552), (2.98, .552)])); gate_top = top(curve([(2.925, .002), (2.927, .25), (2.93, .42), (2.94, .52), (2.96, .57), (2.98, .62)])); g_side = b.uv(np.vstack([fair(GATE_SIDE[:3], 14, 3), fair(GATE_SIDE[2:], 60, 6)[1:]])); g_side = np.vstack([g_side, g_side[-1:] + [.6, -.03]])
    B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead)); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .022)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(gate_top, ahead) & side_of(rail, up)); B['gate'] = biggest(DB & side_of(gate_top, behind) & side_of(g_side, up, .05))
    glass_top = np.vstack([b.U[LIP * S.h, S.row(0):int(S.row(3.3)):-2] + [.006, 0], hold([(3.085, 1.468, .616)])]); foot_top = hold([(3.698, 1.183, .002), (3.692, 1.184, .15), (3.678, 1.187, .293), (3.61, 1.201, .49), (3.503, 1.222, .622), (3.44, 1.233, .70)])
    B['back'] = biggest(B['gate'] & side_of(glass_top, behind) & side_of(foot_top, ahead)); B['foot'] = biggest(B['gate'] & side_of(foot_top, behind))
    # ---- the side: doors, windows and the bright line, sill, borders of the wheels
    line = lambda q, k=9: flank(fair(q, 60, k)); poly = lambda *q: Polygon(np.vstack(q)).buffer(0); chrome, glass, belt = line(CHROME, 10), line(GLASS, 10), np.vstack([line(BELT[:9], 6), line(BELT[8:], 3)[1:]]); close = flank(fair(CLOSE, 90, 8))
    front_ = np.vstack([flank(fair(DOOR[0][:3], 14, 3)), flank(fair(DOOR[0][2:], 40, 5))[1:]]); rear_ = np.vstack([flank(fair(DOOR[2][:8], 60, 6)), flank(fair(DOOR[2][7:], 30, 4))[1:]]); foot = flank(dense(DOOR[1], .05))
    cut_top = chrome[chrome[:, 0] < rear_[-1, 0]]; doors = biggest(poly(front_, foot, rear_, cut_top[::-1])); dark = biggest(poly(glass, belt[::-1])); blade = biggest(poly(line(GARNISH[0], 4), line(GARNISH[1], 4)) | (poly(chrome, glass[::-1]) & side_of(rear_, behind))); B['dark'] = dark
    B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind)); B['dlo_F'], B['dlo_R'], B['dlo_Q'] = biggest(dark & B['doorF']), biggest(dark & B['doorR']), biggest(dark & side_of(rear_, behind) - B['doorR'])
    over = side_of(belt[belt[:, 0] < flank(np.array([(3.0, 1.35)]))[0, 0]], up, .02); B['chrome_F'], B['chrome_R'] = (biggest((B['door' + h] & over) - B['dlo_' + h]) for h in 'FR'); B['chrome_Q'] = biggest(blade - doors - dark - B['gate'])
    inner = lambda g, by: g.buffer(-by); bar = lambda *q: flank(np.array(q)); sail, post0, post1, bar0 = bar((.735, 1.08), (.80, 1.30)), bar((1.492, 1.10), (1.590, 1.60)), bar((1.662, 1.10), (1.755, 1.60)), flank(fair([(2.452, 1.15), (2.440, 1.24), (2.415, 1.36), (2.345, 1.47), (2.235, 1.58)], 24, 4))
    B['pane_F'] = biggest(inner(B['dlo_F'], .010) & side_of(sail, behind) & side_of(post0, ahead)); B['pane_R'] = biggest(inner(B['dlo_R'], .010) & side_of(post1, behind) & side_of(bar0, ahead)); B['pane_Q'] = biggest(soft(inner(B['dlo_Q'], .016), .006)); B['strips'] = {h: biggest((B['dlo_' + h].buffer(.002) - B['dlo_' + h].buffer(-.011)) & LineString(belt).buffer(.016)) for h in 'FRQ'}
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    border = lambda view, h: Polygon(view(bent(ARCHES[h], [.012 if i in (8, 9, 11) else .05 for i in range(1, len(ARCHES[h]) - 1)]))).buffer(0); below_foot = np.vstack([flank(np.array([(.30, .380)])), flank(dense(np.array(FLANK.FOOT), .04)), flank(np.array([(2.40, .418)]))]); clad = unary_union([border(flank, 'F'), border(flank, 'R'), side_of(below_foot, down) & side_of(bar((.30, .2), (.30, .5)), behind) & side_of(bar((2.40, .2), (2.40, .5)), ahead)]).buffer(1e-6)
    # where the bumpers end. The same line on both charts
    row = S.row(7); P0, P1 = b.at(b.U[[0, -1], row])[0][:, :2]; seam = {h: np.vstack([fair([P, *SEAM[h][0]], 40, 3), fair(SEAM[h][1], 40, 3)[1:]]) for h, P in (('F', P0), ('R', P1))}; ends = {}
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; B['body'], B['wheels'] = body, wheels; tops = ('hood', 'cowl', 'shield', 'roof', 'gate'); rest = lambda names: body - unary_union([B[k] for k in names]); B['sill'] = biggest(body & side_of(foot, down) & side_of(bar((.42, .2), (.42, .5)), behind) & side_of(bar((2.38, .2), (2.38, .5)), ahead))
    fend = np.vstack([front_[::-1], flank(np.array([(.548, 1.139)])), hold([(.455, 1.146, .735), (.36, 1.140, .72)])]); fender = biggest(side_of(fend, ahead, .05) & rest((*tops, 'doorF')) - B['sill']); side = biggest(rest((*tops, 'doorF', 'doorR', 'sill', 'chrome_Q', 'dlo_Q')) - fender)
    for h in 'FR': B['clad_d' + h] = biggest(B['door' + h] & clad)
    B['clad_f'], B['clad_s'] = biggest(fender & clad), biggest(side & clad); B['fender'], B['side'] = biggest(fender - clad), biggest(side - clad)
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); nose_, tail_ = R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); on = lambda u, by: np.vstack([u[:1] + [by, 0], u]); below = lambda u: Polygon(np.vstack([u, u[-1:] + [0, -.8], u[:1] + [0, -.8]])).buffer(0); above = lambda u: Polygon(np.vstack([u, u[-1:] + [0, .5], u[:1] + [0, .5]])).buffer(0)
    face = lambda view, q, by=0.: soft(Polygon(view(np.maximum(dense([*q, q[0]])[:-1], [-9, -9]))).buffer(0), by); half = lambda view, q: Polygon(mirrored(view, r, np.maximum(dense(q), [.002, -9]))).buffer(0)  # from the middle of the car and back to it
    keep = lambda q: np.maximum(q, [.002, -9]); u = front(keep(dense(bent(MASK, MASK_ROUND)))); R['mask'] = biggest(nose_ & above(np.vstack([on(u, -.01), u[-1:] + [.05, .02]])))
    paint, strip = (front(keep(flow(q))) for q in (PAINT_LOW, STRIP)); far = lambda u: np.vstack([on(u, -.01), u[-1:] + [.6, .004]])
    low_ = front(keep(flow(np.array(STRIP) - [0, .0095]))); arch_ = {h: border(flank_r, h) for h in 'FR'}; R['strip'] = biggest(nose_ & below(strip) & above(low_)); R['groove'] = biggest(nose_ & below(on(paint, -.01)) & above(on(strip, -.01)))
    R['clad_n'] = biggest(nose_ & (below(far(low_)) | arch_['F'])); R['mouth'] = biggest(half(front, bent(MOUTH, (.3, .3, .3, .05, .006, .02))) & R['clad_n']); R['skid'] = biggest(half(front, bent(SKID, (.3, .1, .004, .03))) & R['clad_n']); R['head'] = biggest(face(front, HEAD, .007) & nose_)
    R['radar'] = biggest(half(front, RADAR) & R['mouth']); shell = R['mask'].buffer(-.004)
    for i, q in enumerate(DRL): R[f'drl{i}'] = biggest(face(front, q, .0015) & shell)
    R['turn_F'] = biggest(face(front, TIP) & shell - unary_union([R[f'drl{i}'] for i in range(5)]).buffer(.004))
    for i, q in enumerate(EYES): R[f'eye{i}'] = biggest(face(front, q, .004) & R['head'].buffer(-.004))
    g = dense(bent(r.uv(np.array(LID)), (.02, .02, .05, .02, .02, .10))); lid = tail_ & Polygon(np.vstack([g[:1] + [0, .4], g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0); R['lidpart'] = lid
    u = dense(fair(r.uv(np.array(TAIL_LOW)), 40, 4)); R['tail'] = biggest(tail_ & Polygon(np.vstack([u[:1] + [-.12, .06], u, u[-1:] + [.3, 0], u[-1:] + [.3, .5], u[:1] + [-.12, .5]])).buffer(0) - lid)
    u = on(back(keep(dense(BAR_LOW))), .01); bar_ = above(np.vstack([u[-1:] + [-.06, 0], u[-1:], u[::-1][1:]])); R['bar_R'] = biggest(lid & (bar_ | face(back, TOOTH_G, .006))); u = on(back(keep(flow(GATE_DARK))), .01); R['lid_dark'] = biggest(lid & below(np.vstack([u[-1:] + [-.05, 0], u[::-1]]))); R['lid'] = biggest(lid - R['bar_R'] - R['lid_dark'])
    u = r.uv(np.array(REAR_LOW)); u = dense(u); R['clad_r'] = biggest((tail_ - lid) & (below(np.vstack([u, u[-1:] + [.9, 0]])) | arch_['R'])); R['skid_R'] = biggest(half(back, bent(SKID_R, (.2, .04, .2, .03, .02, .01))) & R['clad_r']); R['dimple'] = biggest(face(back, DIMPLE, .006) & R['clad_r'] - R['skid_R'].buffer(.004)); R['mark'] = biggest(face(back, REAR_LAMP, .003) & R['clad_r'] - R['skid_R'].buffer(.003)); R['dimple'] = biggest(R['dimple'] - R['mark'].buffer(.005))
    red = half(back, RED_BAR); R['red_bar'] = biggest(red & R['bar_R'].buffer(-.0005)); R['red_side'] = biggest(red & R['tail'].buffer(-.002)); R['red_q'], R['red_g'] = biggest(face(back, RED_Q) & R['tail'].buffer(-.003)), biggest(face(back, RED_G) & R['bar_R'].buffer(-.003)); R['red_mark'] = biggest(face(back, RED_MARK) & R['mark'].buffer(-.002))
    wide = lambda a, c: Polygon(back(dense([(a, .48), (c, .48), (c, .62), (a, .62)]))).buffer(0); white = R['mark'].buffer(-.003) - R['red_mark'].buffer(.003); R['turn_R'], R['white_mark'] = biggest(white & wide(.722, .86)), biggest(white & wide(.60, .718))
    for n, q, k in (('q', RED_Q, .062), ('g', RED_G, .056)):  # fine red lines beside each slanting light, shorter from one to the next
        a, d = np.array(q[0]), np.array(q[3]); L = []
        for i, t in enumerate((.10, .28, .46, .64, .82)): p = a + (d - a) * t + [.006, 0]; w = k * (1 - .09 * i); L.append(biggest(face(back, [p, p + [w, .004], p + [w * .8, -.0065], p + [.003, -.0085]]) & R['tail' if n == 'q' else 'bar_R'].buffer(-.004)))
        R['lines_' + n] = [g for g in L if g.area > 1e-5]
    R['front'] = biggest(nose_ - unary_union([R[k] for k in ('mask', 'head', 'groove', 'strip', 'clad_n')])); R['rear'] = biggest(tail_ - lid - unary_union([R[k] for k in ('tail', 'clad_r')]))
    return B, R, edges


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0011, sag=.0030, bend=.085, turn=.11, rows='all', cells=(.040, .032)), dict(step=.95, fine=.013, sag=.019, bend=.28, turn=.40, rows='few'), dict(step=1.25, fine=.016, sag=.029, bend=np.inf, rows='far')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .58); top = View(K, b, X, Z, lambda P: (P[..., 1] > .85) & (np.arange(P.shape[1]) > S.row(6))); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.05); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.12); many = rows == 'all'; body, band = [], []
    for col, gap in ((5, (.45, .30)), (7, (.45, .35))) if not many else (): line = b.U[int(5.5 * S.h):int(19.5 * S.h):4, int(round(S.row(col)))]; body.append((line, gap[rows == 'few']))  # from afar the points lie where the skin turns: under the windows and on the shoulder
    if not many: x = np.linspace(.60, 2.25, 60); body.append((flank(np.stack([x, 0 * x + .70], 1)), .40))
    if rows == 'far':
        for h in 'FR': q = np.array(ARCHES[h]); body.append((flank(dense(q[3:-3], .05)), .30))
        return dict(body=body, ring=band)
    for h in 'FR':
        q = np.array(ARCHES[h][1:-1] if h == 'F' else ARCHES[h][1:-1]); g = Polygon(q).buffer(0)
        for k in ((.005, .049, .059) if many else (.005, .054)): l = np.array(g.buffer(k, join_style='mitre').exterior.coords); l = l[(l[:, 1] > .45)]; i = int(np.argmax(np.linalg.norm(np.diff(l, axis=0, append=l[:1]), axis=1))); l = dense(np.roll(l, -i - 1, 0), .03); gap = .07 if many else .30; body.append((flank(l), gap)); band.append((flank_r(l), gap))
    see = dict(flank=(flank, body), top=(top, body), back=(back, band), front=(front, band))
    for c, view, u0, u1, gap in CREASES: see_, into = see[view]; into += [(see_(q), gap if many else max(gap * 2, .20)) for q in c.rows(u0, u1, not many)]
    body += [(flank(q), .10 if many else .26) for q in FLANK.rows(not many)]; band += [(front(q), .05 if many else .20) for q in CHEEK.rows(not many)]
    for d in (-.004, .010, .021, .032, .046) if many else (.021,):  # beside the folds of the hollow for the plate, square to its edge
        q = np.roll(np.array(Polygon(FIELD).buffer(-d, join_style='mitre').exterior.coords)[:-1], 1, 0); q = dense(np.vstack([q, q[:1]]), .02); q = q[(q[:, 0] > .001) & (q[:, 1] < 1.055)]; q = q[np.argsort(-q[:, 1], kind='stable')]; low = q[:, 1].min(); q = np.vstack([q[q[:, 1] > low + 1e-6], q[q[:, 1] <= low + 1e-6][np.argsort(-q[q[:, 1] <= low + 1e-6][:, 0])]]); band.append((back(q), .06 if many else .25))
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1.02, .70, .40): t = np.linspace(0, 2 * np.pi, 41); u, v = .088 * k * np.cos(t), .044 * k * np.sin(t); body.append((flank(np.stack([gx + u, gy + v + u * lean], 1)), .034 if k > .5 else .045))
    i = np.nonzero((r.P[:, 0, 0] > 3.3) & (r.P[:, 0, 2] < .70))[0]; at_ = lambda y: int(np.abs(r.P[-1, :, 1] - y).argmin()); band += [(r.U[i, at_(y)], .14 if many else .40) for y in ((.552, .567, .583, .598, .611) if many else (.556, .604))]  # the step of the rear bumper under the hatch: one level bevel right across the car, a line of points on both sides of each of its edges
    body += [(b.U[int(s_ * S.h), S.row(0):int(S.row(3.4)):-2], .10 if many else .20) for s_ in ((LIP - .4, LIP - .15, LIP - .05, LIP, LIP + .06, LIP + .3, LIP + .8) if many else (LIP - .05, LIP + .06, LIP + .8))]  # the lip of the spoiler
    return dict(body=body, ring=band)


def tiled(whole, regions):
    """made/cut.py tiled(), but where a region only touches the edge of the skin the lines left by the intersection are thrown away: the next step cannot take areas and lines together"""
    area = lambda g: unary_union([p for p in getattr(g, 'geoms', [g]) if isinstance(p, Polygon) and p.area > 0]); fit = lambda g: shapely.set_precision(g, GRID); whole = fit(whole); out, used = {}, Polygon()
    for n, g in regions.items():
        g = fit(area(shapely.intersection(biggest(fit(g)), whole, grid_size=GRID))); h = area(shapely.difference(g, used, grid_size=GRID)); out[n] = fit(biggest(h)); used = fit(area(shapely.union(used, out[n], grid_size=GRID)))
        for p in sorted((p for p in getattr(h, 'geoms', [h]) if p.area > 2e-4), key=lambda p: -p.area)[1:]: print(f'tiled: {n} is cut in two; {p.area * 1e4:.0f} cm2 round ({p.centroid.x:.2f}, {p.centroid.y:.2f}) go to a neighbour')
    for _ in range(3):
        rest = area(shapely.difference(whole, used, grid_size=GRID)); left = [p for p in getattr(rest, 'geoms', [rest]) if p.area > 0]
        if not left: break
        for p in left: n = max(out, key=lambda k: p.boundary.intersection(out[k].boundary.buffer(GRID)).length); out[n] = fit(biggest(area(shapely.union(out[n], fit(p), grid_size=GRID))))
        used = fit(area(shapely.union_all(list(out.values()), grid_size=GRID)))
    return out


def wider(g, by):
    """a little larger all round, without new points: what lies behind an opening reaches past its edge"""
    return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def across(K, g, by):
    """the strip along the middle of the car as long as the opening g there: the frame round it and the glass in it have other points on that line, and slivers would be left between them"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < 1e-6]; return substring(m, min(at), max(at)).buffer(by, cap_style='flat') if at else Polygon()


NOSE = ('mask', 'head', 'groove', 'strip', 'mouth', 'skid', 'clad_n', 'front')
TAIL = ('bar_R', 'lid_dark', 'lid', 'tail', 'mark', 'skid_R', 'clad_r', 'rear')
CLAD = dict(clad_dF='doorF', clad_dR='doorR', clad_f='fender', clad_s='side', sill='side', clad_n='front', clad_r='rear', lid_dark='lid')  # the dark plastic, and what it belongs to


def calm(c):
    """the chart with only the calm face of the side on it: where the even rows of points are laid out"""
    from surface import Chart
    was, c.relief = c.relief, (CALM,); P, N = c.at(c.U); c.relief = was; return Chart(c.name, P, N, c.U)


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (CALM, flare, FLANK_FAR, CHEEK, field, *BONNET, TURN_IN), (CALM, flare))[level]
    K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, V['rows']); whole, near = level == 2, level == 0; b_ = S.body; i_ = int(np.nonzero((b_.P[:, -1, 0] > 3.6) & (b_.P[:, -1, 1] < 1.172))[0][0]); z_ = b_.P[i_, :, 2]; bend_ = b_.U[i_, (z_ < .60) & (b_.P[i_, :, 0] > 3.4)]
    if near: K.features['body'] = [*K.features['body'], (bend_, .055)]  # the metal rolls over tightly just above the band of light: a row of points along it, or the light on it is torn into teeth
    rough = dict(void=8, dark=8, marker=2, glass=1.0, trim=2.5, gloss=1.6 if near else 2.5); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

    def cut(role, chart, g, name, depth=0., seam=None, size=None, piece=None, own=0.):
        """own: this outline belongs to the part alone: it is thinned here"""
        if g.is_empty: return
        old, n = (K.sag, K.bend), len(K.parts); K.sag, K.bend = old[0] * rough.get(role, 1), V['bend'] * (1 if role == 'paint' else 1.6) if role in ('paint', 'clad') else np.inf; g = g.simplify(own) if own else g
        K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name=name, follow=role in ('paint', 'clad'), **(dict(seam=seam) if seam is not None else {}), **(dict(size=size) if size else {})); K.sag, K.bend = old
        if piece: K.parts[n:] = [dict(p, piece=piece) for p in K.parts[n:]]

    def wall(role, chart, g, floor, name, piece=None, top=0., stands=False):
        """the sides of a hollow, seen from inside it; stands: the sides of something that stands in a hollow, seen from outside it"""
        n = len(K.parts); K.wall(role, chart, g, top, floor, name); K.parts[n:] = [dict(p, **(dict(N=-p['N'], F=p['F'][:, ::-1]) if stands else {}), **(dict(piece=piece) if piece else {})) for p in K.parts[n:]]

    # ---- the regions that lie in the skin itself, with points they agree on
    names_b = dict(dloF='dlo_F', dloR='dlo_R', dloQ='dlo_Q', chF='chrome_F', chR='chrome_R', chQ='chrome_Q', back='back', shield='shield', foot='foot', clad_dF='clad_dF', clad_dR='clad_dR', doorF='doorF', doorR='doorR', sill='sill', hood='hood', cowl='cowl', roof='roof', lid='gate', clad_f='clad_f', clad_s='clad_s', fender='fender', side='side')
    flat = dict(body=tiled(B['body'], {k: B[v] for k, v in names_b.items()}), ring=tiled(R['nose'], {k: R[k] for k in NOSE}) | tiled(R['tail_whole'], {k: R[k] for k in TAIL})); lines = {}
    metal = dict(body=['hood', 'fender', 'roof', 'lid', 'foot', 'doorF', 'doorR', 'side'], ring=['front', 'lid', 'rear']); clad = dict(body=['clad_dF', 'clad_dR', 'clad_f', 'clad_s', 'sill'], ring=['clad_n', 'clad_r', 'lid_dark']); grid = {}
    if V.get('cells'):
        for c in (S.body, S.ring): grid[c.name] = cells(calm(c), [flat[c.name][n] for n in metal[c.name]], V['cells'][c is S.ring], V['sag']); K.features[c.name] += [(q, 'cells') for q in grid[c.name]]
    charts, borders = (S.body, S.ring), {}; ends = [np.array([p for q in chains(flat[c.name], [LineString(pair[i]) for pair in edges.values()]) for p in (q[0], q[-1])]) for i, c in enumerate(charts)]
    for n, pair in edges.items():  # what both charts keep of a line between them: its own bends and every point where another line ends on it, on either side
        P = S.body.at(pair[0])[0]; far = np.arange(len(P)); at = np.unique(np.concatenate([along(pair[i], ends[i]) for i in (0, 1)]).round(4)); at = at[np.r_[True, np.diff(at) > .02]] if len(at) else at
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; where = lambda t: np.interp(t, far, length); bends = [k for k in picked(P, V['fine']) if not len(at) or np.abs(where(at) - where(k)).min() > .004]; t = np.sort(np.r_[at, bends])
        put = lambda t: [np.stack([np.interp(t, far, q[:, k]) for k in (0, 1)], 1) for q in pair]; K.sag, inner = K.edge_sag, K.sag
        for _ in range(4):  # divided here for both, as finely as the more curved of the two charts asks, so that neither divides it alone later
            Q = put(t); many = np.max([K.divide(c, q[:-1], q[1:]) for c, q in zip(charts, Q)], 0); L = where(t)
            if many.max() < 2: break
            t = np.unique(np.concatenate([np.interp(np.linspace(a, b, m + 1), length, far) for a, b, m in zip(L[:-1], L[1:], many)]).round(6))
        K.sag = inner; borders[n] = put(t)
    for i, c in enumerate(charts): lines[c.name] = [(n, LineString(pair[i]), list(borders[n][i])) for n, pair in edges.items()]; flat[c.name] = agreed(c, flat[c.name], [Kept(e, k) for _, e, k in lines[c.name]], middle[c.name], V['fine'])
    b, r = flat['body'], flat['ring']; called = dict(foot='lid'); thin = V['fine']
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (NOSE, TAIL))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', group(r, ['lid', 'rear']), 'rear')
        cut('clad', 'body', group(b, clad['body']), 'side'); cut('clad', 'ring', r['clad_n'], 'front'); cut('clad', 'ring', group(r, ['clad_r', 'lid_dark']), 'rear')
    else:
        for chart, A in flat.items():
            names = metal[chart] + clad[chart]; own_ = lambda n: CLAD.get(n, n); seams = [A[m].boundary & A[n].boundary for i, m in enumerate(names) for n in names[i + 1:] if own_(m) != own_(n)]
            for n, e, k in lines[chart]:  # the lines between the charts: a gap along both bumpers
                if n.startswith('seam'): seams.append(LineString(k))
            if chart == 'body': seams += [A[m].boundary & A[n].boundary for m, n in (('hood', 'cowl'), ('chF', 'roof'), ('chF', 'side'), ('chR', 'side'), ('chF', 'chR'), ('chF', 'fender'), ('chR', 'chQ'))]
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            for n in names: cut('clad' if n in CLAD else 'paint', chart, A[n], called.get(n, own_(n)), seam=seams)
            if chart == 'body': [cut('chrome' if near else 'satin', chart, A[n], o, seam=seams) for n, o in (('chF', 'doorF'), ('chR', 'doorR'), ('chQ', 'side'))]
    # ---- glass and what frames it
    y = S.body.P[:, -1, 1]; x = S.body.P[:, -1, 0]; middle_glass = LineString(S.body.U[(x > 3.29) & (y < 1.488) & (y > 1.232), -1]).buffer(.024, cap_style='flat')  # drawn in from its edge the glass would leave the middle of the car where that runs askew on paper, under the spoiler
    if whole: [cut('glass', 'body', b[k], 'side') for k in ('dloF', 'dloR', 'dloQ')]; cut('glass', 'body', b['shield'], 'shield'); cut('glass', 'body', b['back'], 'back'); [cut('satin', 'body', b[k], 'side') for k in ('chF', 'chR', 'chQ')]
    else:
        for n, h in (('doorF', 'F'), ('doorR', 'R'), ('side', 'Q')): g, pane = b['dlo' + h], B['pane_' + h].simplify(thin * 2); rubber = (pane.buffer(SEAL, join_style='mitre') & g).simplify(thin * 2); cut('gloss', 'body', g - rubber, n); cut('seal', 'body', rubber - pane, n); cut('glass', 'body', pane, n, .005 * near); [wall('seal', 'body', p, .040, n) for p in (pane,) if near]
        for n, by, name in (('shield', .030, 'shield'), ('back', .050, 'back')): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest((K.narrowed('body', B[n], by) | (middle_glass & B[n] if n == 'back' else Polygon())).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, min(thin * 4, .006))), snap), name); cut('glass', 'body', clear, name); [wall('gloss', 'body', clear, .042, name) for _ in '.' if near or n == 'shield']  # the lip of the spoiler is thinner than that: from afar the wall would come out on top of it
        for h, n in (('F', 'doorF'), ('R', 'doorR'), ('Q', 'side')): cut('trim', 'body', B['strips'][h], n, -.0025 if near else -.004, size=.011, own=thin * .8)
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near)
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    # ---- in front: the band with the grille and the hidden lamps, the lower opening, the strips
    out = (0, .003, .006)[level]
    if near: cut('void', 'ring', wider(r['mask'], .003) & nose_, 'front', .046, own=.003); wall('gloss', 'ring', r['mask'], .046, 'front')
    if near:  # and its upper side, along the edge of the hood, where the chart ends: else one looks over the grille under the hood
        e = S.ring.P[0:(COLUMNS - 1) * S.h + 1:8, -1]; e = e[e[:, 2] < .835]; back_ = e + np.array([.060, -.012, 0]); back_[0, 2] = 0; n = len(e); i = np.arange(n - 1); f = np.concatenate([np.stack([i, i + 1, i + 1 + n], 1), np.stack([i, i + 1 + n, i + n], 1)]); X_ = np.concatenate([e - [0, .001, 0], back_]); t = np.cross(X_[f[:, 1]] - X_[f[:, 0]], X_[f[:, 2]] - X_[f[:, 0]])[:, 1] > 0; f[t] = f[t][:, ::-1]; K.add('gloss', X_, np.tile(unit(np.array([-.3, -1., 0])), (2 * n, 1)), f, 'front'); K.add('gloss', X_, np.tile(unit(np.array([.1, 1., 0])), (2 * n, 1)), f[:, ::-1], 'front')  # and seen from above when the hood is open
    if near: cut('void', 'ring', wider(r['mouth'], .006) & nose_, 'front', .060, own=.003); wall('gloss', 'ring', r['mouth'], .060, 'front')
    else: cut('void', 'ring', r['mask'], 'front'); cut('void', 'ring', r['mouth'], 'front')
    cut('gloss', 'ring', r['groove'], 'front', .010 * near); cut('satin', 'ring', r['strip'], 'front', -.003 * near, size=.010); cut('skid', 'ring', r['skid'], 'front')
    if near: wall('gloss', 'ring', r['groove'], .010, 'front'); cut('gloss', 'ring', R['radar'], 'front', .012, own=thin); wall('gloss', 'ring', R['radar'].simplify(thin), .050, 'front', top=.012, stands=True)
    if near: cut('housing', 'ring', wider(r['head'], .004) & nose_, 'front', .034, piece='lamp', own=.003); wall('dark', 'ring', r['head'], .034, 'front', 'lamp'); K.cover('ring', r['head'].simplify(thin), 'front', .0010, .0045)
    else: cut('housing', 'ring', r['head'], 'front', piece='lamp')
    shine = [('light_drl', f'drl{i}', .006) for i in range(5)] + [('light_low', 'eye0', .014), ('light_high', 'eye1', .014)] + [('light_front_L', 'turn_F', .012)]
    for role, k, at in shine:
        cut(role, 'ring', R[k], 'front', at if near else -out, piece='lamp', own=thin * (.5 if near else .6), size=.040 if role == 'light_drl' else None)
        if near: wall('silver' if k[0] == 'e' else 'dark', 'ring', R[k].simplify(thin * .5), at + (.010 if k[0] == 'e' else .030), 'front', 'lamp', top=at, stands=True)
    if near:  # each hidden lamp is a row of small slanting blades: thin dark lines between them, one step apart in every cell
        front = View(K, S.ring, Z, Y, lambda P: (P[..., 0] < -.12))
        for i, q in enumerate(DRL):
            q = np.array(q); z0, z1, y0, y1 = q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()
            for z in np.arange(z0 + .022, z1 + .02, .0235):
                g = Polygon(front(dense([(z - .010, y0 - .004), (z - .0072, y0 - .004), (z + .0128, y1 + .004), (z + .010, y1 + .004)], .02))).buffer(0) & R[f'drl{i}'].buffer(-.0008)
                if g.area > 3e-5: cut('dark', 'ring', biggest(g), 'front', .0045, piece='lamp', size=.008)
    # ---- behind: dark glass in the skin itself, with the lights let into it
    lit = {'tail': ('red_side', 'red_q'), 'bar_R': ('red_bar', 'red_g')}; more = {'tail': R['lines_q'], 'bar_R': R['lines_g']}
    for h, name in (('tail', 'side'), ('bar_R', 'lid')):
        if near: cut('lens', 'ring', r[h] - unary_union([R[k].simplify(thin) for k in lit[h]]), name, piece='lamp')
        else: cut('lens', 'ring', r[h], name, piece='lamp')
        for k in lit[h]: cut('light_bar' if k in ('red_side', 'red_bar') else 'light_tail', 'ring', R[k].simplify(thin if near else .004), name, 0 if near else -out, piece='lamp', size=.022)
        if near: [cut('redline', 'ring', g, name, -.0012, piece='lamp', own=thin * .5, size=.008) for g in more[h]]
    # ---- the corners of the rear bumper
    if near: cut('housing', 'ring', wider(r['mark'], .003) & tail_, 'rear', .012, own=thin); wall('gloss', 'ring', r['mark'], .012, 'rear')
    else: cut('housing', 'ring', r['mark'], 'rear')
    for role, k in (('marker', 'red_mark'), ('light_reverse', 'white_mark'), ('light_rear_L', 'turn_R')): cut(role, 'ring', R[k], 'rear', .003 if near else -out - .002, piece='lamp', own=thin, size=.035)
    cut('skid', 'ring', r['skid_R'], 'rear')
    if not whole: cut('gloss', 'ring', R['dimple'], 'rear', -.0040 if near else -.007, own=thin * .6)
    for p in K.parts:  # what reaches the middle of the car ends there exactly, square to it: a hair more or less shows as a line down the glass and the paint
        on = np.abs(p['P'][:, 2]) < 4e-4
        if on.any(): p['P'], p['N'] = p['P'].copy(), p['N'].copy(); p['P'][on, 2] = 0; p['N'][on, 2] = 0; p['N'][on] = unit(p['N'][on] + 1e-12)
    return K


if __name__ == '__main__':  # python panels.py <picture.png>: the regions as a drawing, to see that they fit together
    import sys
    import shape
    from PIL import Image, ImageDraw
    S = shape.surface(); S.body.relief = S.ring.relief = RELIEF; print(S.look()); B, R, _ = outlines(S); im = Image.new('RGB', (2700, 2100), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4)
    for A, oy, ox, k in ((B, 1000, 560, 520), (R, 1850, 60, 600)):
        items = [(n, h) for n, g in A.items() if n not in ('body', 'wheels', 'nose', 'tail_whole', 'lidpart', 'dark') for h in (g if isinstance(g, list) else g.values() if isinstance(g, dict) else [g])]; off = 1500 if A is R else 0
        for n, g in items:
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: far = off * (g.centroid.x > 2.5); d.polygon([(ox + x * k - far, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k - far, oy - q.y * k), n, fill='black')
        for n, g in items: print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
