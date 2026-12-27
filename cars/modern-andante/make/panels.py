"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places seen from above (x, z), from the side (x, y), from in front (z, y) or in space (x, y, z), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them. To alter the car by hand move these places: each line says what it is."""
import numpy as np
from shape import COLUMNS, HUB, ROWS, STATIONS, SIDE, fair  # noqa: F401  first: it knows where made/ is
import shapely
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from sheet import Sheets, even, soft
from surface import smooth, unit
from cut import GRID, Cut, Kept, View, X, Y, Z, agreed, along, biggest, cells, chains, mirrored, picked, ring, side_of, straight, tiled

CORNER, NEAR = 24, .0042  # a line turns at once only where the places read turn by more than this (degrees); between corners it is a straight line if that passes them within NEAR, else a curve with as few places to bend as do


def drawn(q):
    """places read from photographs -> the line that was meant: [(length along it, curve)] from corner to corner. The places are a few millimetres off, and a line that ran through every one of them would shiver. A place written twice is a corner too"""
    q = np.asarray(q, float); far = np.linalg.norm(np.diff(q, axis=0), axis=1); new = np.r_[True, far > 1e-9]; twice = np.cumsum(new)[~new] - 1; q = q[new]; d = unit(np.diff(q, axis=0)); turn = np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1))); at = sorted({0, *(np.nonzero(turn > CORNER)[0] + 1).tolist(), *twice.tolist(), len(q) - 1}); out = []
    for a, b in zip(at[:-1], at[1:]):
        p = q[a:b + 1]; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        for m in range(2, len(p) + 1):
            f = fair(t, p, m)
            if np.linalg.norm(f(t) - p, axis=1).max() < NEAR: break
        out.append((t[-1], lambda s, f=f, p=p, L=t[-1]: np.where((s <= 0)[:, None], p[0], np.where((s >= L)[:, None], p[-1], f(np.clip(s, 0, L))))))
    return out


def curve(q, n=80):
    """n places on it"""
    L = drawn(q); total = sum(l for l, _ in L); return np.vstack([f(np.linspace(0, l, max(2, int(round(n * l / total)) + 1)))[:None if i == len(L) - 1 else -1] for i, (l, f) in enumerate(L)])


def dense(q, by=.006):
    """places on it no further apart than `by`"""
    L = drawn(q); return np.vstack([f(np.linspace(0, l, max(2, int(l / by) + 1)))[:None if i == len(L) - 1 else -1] for i, (l, f) in enumerate(L)])


ARCH = .362  # radius of the openings for the wheels
SEAL = .012  # how broad the dull black rubber is between the glass of a side window and the black frame round it
GRIP = {'F': (1.400, .852, .10), 'R': (2.440, .910, .10)}  # the handles: x, y, how they lean


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """a lip round each wheel opening"""
    out = np.zeros(P.shape[:-1])
    for h in 'FR': d = P[..., :2] - HUB[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH; out += .0045 * smooth((.052 - far) / .016) * smooth((far + .08) / .02) * smooth((P[..., 1] - .235) / .10)
    return out * smooth((P[..., 2] - .60) / .12)


def bowls(P, N):
    """what the hand goes into behind the handles"""
    out = np.zeros(P.shape[:-1])
    for x, y, lean in GRIP.values(): u, v = P[..., 0] - x, P[..., 1] - y - (P[..., 0] - x) * lean; out -= .017 * smooth((1 - np.sqrt((u / .092) ** 2 + (v / .046) ** 2)) / .60)
    return out


class Crease:
    """a fold of the metal along a line. Across the line the slope is given at a few distances (knots) and runs straight from one to the next, so a sheet with a row of points at every knot shows it without a dent (rows). line: places (u, v); axes: which coordinate of a place is u and which is v; the distance is v less the line; fade: how strong it is at a place"""
    def __init__(s, line, axes, knots, fade, turn=1):
        s.line, s.axes, s.turn, s.fade = np.array(line, float), axes, turn, fade; s.d, s.slope = np.array(knots, float).T; s.high = np.r_[0, np.cumsum((s.slope[1:] + s.slope[:-1]) / 2 * np.diff(s.d))]

    def __call__(s, P, N=None):
        u, v = (P[..., k] for k in s.axes); d = (v - np.interp(u, *s.line.T)) * s.turn; k = np.clip(np.searchsorted(s.d, d) - 1, 0, len(s.d) - 2); t = np.clip(d, s.d[0], s.d[-1]); g = np.interp(t, s.d, s.slope); return (s.high[k] + (s.slope[k] + g) / 2 * (t - s.d[k])) * s.fade(*(P[..., i] for i in range(3)))

    def rows(s, u0, u1, few=False, n=60):
        """the lines (u, v) on which a sheet needs points"""
        u = np.linspace(u0, u1, n); v = np.interp(u, *s.line.T); D = s.d if not few else [s.d[0], s.d[[1, -2]].mean(), s.d[-1]]; return [np.stack([u, v + d * s.turn], 1) for d in D]


def step(high, wide, r): return [(-r, 0), (r, high / wide), (wide - r, high / wide), (wide + r, 0)]  # up by `high` within `wide`, round over r at both ends
def crest(high, a, b, r): return [(-a - r, 0), (-a + r, high / a), (-r, high / a), (r, -high / b), (b - r, -high / b), (b + r, 0)]  # up within a, an edge, down within b


class Flank:
    """the face of this car: a long shaded triangle from the rear handle to the fender, with its lower corner on the front door; from that corner a second fold back and down to the foot of the rear door; and low down a strip that turns in. The four lines (x, y) were read from four pictures. Going down the door the side sinks in by SINK between the first and the second, comes back quickly to the third, slowly to the fourth and falls away under it"""
    TOP, TIP, FOLD_, FOOT = [(.345, .692), (2.52, .874)], [(.345, .692), (1.064, .673), (2.52, .874)], [(1.064, .673), (2.063, .377)], [(.45, .296), (2.063, .380)]
    SINK, OUT, IN = (PchipInterpolator(*q) for q in (([.345, .70, 1.064, 1.60, 2.10, 2.52], [0, .019, .0315, .0225, .0105, 0]), ([1.064, 1.30, 1.60, 1.85, 2.063, 2.35, 2.52], [-.0315, -.0095, .009, .011, .006, 0, 0]), ([.345, .70, 1.064, 1.60, 2.063, 2.35, 2.52], [0, -.012, -.022, -.013, .006, 0, 0])))  # how far in at TIP, out at FOLD_, and at FOOT
    GAP = [(.35, .2637), (2.35, .3157)]
    r = .005

    def raw(s, x, y):
        y1, y2, y4, y5 = (np.interp(x, *np.array(q).T) for q in (s.TOP, s.TIP, s.FOOT, s.GAP)); y3 = np.where(x < 1.064, y2, np.interp(x, *np.array(s.FOLD_).T)); u = np.clip(x, .345, 2.52); D, out3, out4 = s.SINK(u), s.OUT(np.maximum(u, 1.064)), s.IN(u); out3 = np.where(x < 1.064, -D, out3); on = lambda a, b: np.clip((a - y) / np.maximum(a - b, 1e-6), 0, 1)
        out = np.where(y > y2, -D * on(y1, y2), np.where(y > y3, -D + (out3 + D) * on(y2, y3), out3 + (out4 - out3) * on(y3, y4)))
        turn = smooth((x - .50) / .35) * smooth((2.12 - x) / .22); return out - turn * (.42 * np.clip(y4 - y, 0, np.maximum(y4 - y5, 0)) + .16 * np.maximum(np.minimum(y4, y5) - y, 0))  # the foot of the door turns in to its gap, the sill is one flat face under it

    def __call__(s, P, N=None):
        shape = P.shape[:-1]; P = P.reshape(-1, 3); x, y, z = P.T; on = (z > .6) & (x > .34) & (x < 2.53) & (y < .885); out = np.zeros(len(P))
        if on.any(): a = np.arange(12) * np.pi / 6 + .2; k = s.r * np.tile([1, .55], 6); out[on] = np.mean([s.raw(x[on] + u, y[on] + v) for u, v in [(0, 0), *zip(k * np.cos(a), k * np.sin(a))]], 0)
        return out.reshape(shape)

    def rows(s, few=False):
        L = []
        for q, a, b in ((s.TOP, .37, 2.48), (s.TIP, .37, 1.055), (s.TIP, 1.073, 2.48), (s.FOLD_, 1.075, 2.05), (s.FOOT, .52, 2.08)): x = np.linspace(a, b, 60); y = np.interp(x, *np.array(q).T); L += [np.stack([x, y + k * s.r * 1.15], 1) for k in ((0,) if few and q is s.FOLD_ else (-1, 1))]
        if not few: x = np.linspace(.52, 2.10, 60); y = np.interp(x, *np.array(s.GAP).T); L += [np.stack([x, y - d], 1) for d in (-.006, .006, .06)]
        return L


FLANK = Flank()


class Cheek:
    """the corner of the front bumper: from a tip under the end of the lamp two folds run apart, one inwards under the lamp to the grille, one down to the top of the upright opening and on inside it. Between them lies one face, set back; nothing else is folded there. How far back grows from both folds at once and then levels out"""
    HIGH, OUT = [(.10, .3843), (.56, .528), (.880, .628)], PchipInterpolator([.215, .37, .45, .500, .56, .628], [.840, .815, .797, .797, .8345, .880])  # (z, y) and (y, z)
    DEEP, QUICK, r = .017, 20., .005

    def __call__(s, P, N=None):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]; soft_ = lambda d: np.where(d > s.r, d, np.where(d < -s.r, 0, (d + s.r) ** 2 / (4 * s.r))); on = (x < -.30) & (y < .66) & (z > .2)
        over, out = soft_(np.interp(z, *np.array(s.HIGH).T) - y), soft_(s.OUT(np.clip(y, .215, .66)) - z); return -s.DEEP * (1 - np.exp(-s.QUICK * over)) * (1 - np.exp(-s.QUICK * out)) * smooth((y - .20) / .13) * smooth((z - .28) / .24) * on

    def rows(s, few=False):
        z = np.linspace(.50, .862, 40); y = np.linspace(.505, .612, 24); a, c = np.stack([z, np.interp(z, *np.array(s.HIGH).T)], 1), np.stack([s.OUT(y), y], 1); return [q + n * k * s.r * 1.1 for q, n in ((a, np.array([-.3, .954])), (c, np.array([.83, -.557]))) for k in ((0,) if few else (-1, 1))]


CHEEK = Cheek()
hood_ = lambda x, y, z: smooth((y - .60) / .05) * smooth((.20 - x) / .16) * (y > .55)
BONNET = Crease([(-.871, .118), (-.751, .165), (-.496, .255), (-.10, .37), (.227, .470)], (0, 2), step(.0060, .022, .005), hood_, -1), Crease([(-.840, .455), (-.72, .535), (-.621, .578), (-.172, .682), (.208, .745)], (0, 2), step(.0050, .030, .007), hood_, -1)  # the two lines on each half of the hood; they run on over the piece with the badge to the grille
CREASES = [(BONNET[0], 'top', -.72, .14, .12), (BONNET[1], 'top', -.56, .14, .12)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (flare, bowls, FLANK, CHEEK, *(c[0] for c in CREASES))

# ---- the outlines. Every place was read from two photographs or more
GRILLE = [(.001, .642), (.53, .643), (.53, .643), (.60, .620), (.712, .5815), (.690, .576), (.633, .562), (.574, .537), (.522, .511), (.475, .479), (.436, .442), (.397, .405), (.345, .345), (.333, .343), (.20, .3395), (.001, .337)]  # one half (z, y)
LAMP_LOW = [(-.832, .645, .452), (-.790, .622, .575), (-.753, .605, .655), (-.706, .583, .714), (-.660, .600, .756), (-.625, .620, .778), (-.527, .662, .820), (-.445, .690, .843), (-.416, .700, .848)]
LAMP_TOP = [(-.832, .645, .452), (-.762, .673, .538), (-.722, .686, .600), (-.650, .706, .689), (-.597, .7235, .7365)]  # between the lamp and the piece with the badge; from there on the lamp ends at the hood
DAY_IN = [(-.810, .6505, .505), (-.735, .672, .620), (-.674, .691, .684), (-.618, .713, .728), (-.554, .715, .774), (-.500, .708, .811), (-.565, .692, .786), (-.688, .669, .694), (-.789, .6445, .555)]  # the day light: a long wedge along the piece with the badge
DAY_OUT = [(-.585, .7215, .750), (-.501, .732, .787), (-.386, .736, .833), (-.427, .712, .838), (-.510, .7155, .800)]  # and a second one over its outer end
WINK = [(-.545, .7315, .770), (-.415, .762, .796), (-.300, .787, .813), (-.366, .742, .835), (-.480, .737, .795)]  # the indicator, over both
LOW_ = [(-.571, .685, .789), (-.665, .668, .724), (-.676, .630, .737), (-.595, .633, .795)]
HIGH = [(-.672, .6665, .718), (-.745, .650, .632), (-.745, .620, .663), (-.700, .607, .720)]
HORN = [(-.632, .492, .795), (-.652, .386, .779), (-.500, .272, .851), (-.561, .383, .829), (-.600, .455, .808)]  # the upright opening at the corner of the bumper
BLADE = [(.779, .3815), (.726, .367), (.620, .352), (.450, .333), (.335, .3185), (.001, .3125), (.001, .2915), (.30, .295), (.496, .2945), (.660, .272), (.741, .2625), (.800, .260), (.8505, .270)]  # the broad bright black strip from it to the middle (z, y)
CHIN = [(.001, .260), (.25, .260), (.42, .257), (.50, .240), (.588, .2235), (.70, .210), (.79, .2045), (.88, .197)]  # below this line the front is black
TAIL_OUT = [(3.10, .895, .80), (3.18, .800, .81), (3.340, .7935, .773), (3.340, .7935, .773), (3.412, .750, .763), (3.486, .706, .737), (3.494, .712, .727), (3.468, .7555, .725), (3.468, .7555, .725), (3.559, .779, .567), (3.572, .779, .540), (3.572, .779, .540), (3.592, .8145, .325), (3.592, .8145, .325), (3.598, .8145, .195), (3.600, .8145, .001), (3.588, .876, .001), (3.585, .8765, .176), (3.567, .877, .368), (3.498, .878, .577), (3.498, .878, .577), (3.440, .888, .680), (3.355, .899, .766)]  # its first places lie outside, on the fender: there the seam of the bumper is its edge
SEAM = {'F': [(-.300, .7685), (-.345, .7365), (-.385, .7135), (-.416, .700), (-.370, .690), (-.316, .675), (-.240, .656), (-.185, .643), (-.10, .620)], 'R': [(3.270, .844), (3.340, .793), (3.255, .7375), (3.163, .682), (3.060, .612), (2.961, .545), (2.86, .470)]}  # where the bumpers end on the side (x, y): from the tip of the lamp along its outer edge, then to the wheel
LID = [(3.355, .899, .766), (3.440, .888, .680), (3.498, .878, .577), (3.498, .878, .577), (3.538, .819, .565), (3.567, .777, .550), (3.603, .723, .514), (3.628, .681, .480), (3.638, .675, .45), (3.647, .6735, .36), (3.656, .672, .2), (3.659, .671, .001)]  # the gap round the lid of the boot: along the top of the lamp, through it, down and across
BAR = [(3.590, .848, .001), (3.588, .8465, .19), (3.574, .851, .36), (3.548, .867, .46), (3.518, .868, .555), (3.535, .8235, .562), (3.575, .8215, .39), (3.595, .8215, .19), (3.599, .8215, .001)]  # the light from side to side
BLOCKS = [(3.488, .867, .602), (3.420, .874, .695), (3.426, .820, .722), (3.526, .8225, .588)]
HOOK = [(3.392, .873, .735), (3.340, .858, .770), (3.468, .716, .747), (3.482, .715, .734), (3.424, .800, .737)]
TURN = [(3.437, .8045, .720), (3.538, .8075, .578), (3.560, .785, .563), (3.474, .765, .717)]
BACKING = [(3.545, .8075, .554), (3.584, .811, .345), (3.583, .791, .45), (3.572, .7815, .54)]
REFLECTOR = [(3.697, .4415, .456), (3.690, .4468, .539), (3.655, .4476, .640), (3.600, .4420, .700), (3.538, .4285, .7395), (3.600, .4325, .690), (3.659, .4385, .633)]
APRON = [(3.15, .27, .849), (3.206, .299, .846), (3.290, .333, .828), (3.383, .368, .804), (3.470, .400, .772), (3.538, .427, .740), (3.600, .4315, .690), (3.659, .4365, .633), (3.697, .4385, .456), (3.708, .436, .25), (3.709, .435, .001)]  # upper edge of the dark lower part
MESH = [(3.693, .421, .47), (3.640, .418, .640), (3.560, .410, .722), (3.525, .362, .738), (3.590, .350, .66), (3.662, .352, .52)]  # the dark hollow at each end of it
FANG = [(3.692, .402, .372), (3.662, .322, .480), (3.640, .338, .590)]  # and the bright black wedge beside it
BELT = [(.47, .894), (.60, .912), (.80, .930), (1.2, .959), (1.602, .984), (2.10, 1.000), (2.593, 1.007), (2.88, 1.010)]  # the bright line at the foot of the windows


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.9))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.30)); lay = lambda q: r.uv(np.array(q, float)); fine = lambda q, by=.006: lay(even3(q, by))
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, rear window, lid
    hood_side = top(np.vstack([[(-.32, .828)], curve([(-.241, .809), (-.15, .805), (-.05, .804), (.10, .805), (.20, .809), (.278, .815), (.40, .825)])])); hood_rear = top(curve([(.185, .001), (.195, .2), (.225, .42), (.255, .60), (.275, .72), (.285, .84)]))
    low = top(curve([(.262, .001), (.275, .2), (.312, .42), (.360, .60), (.415, .735), (.46, .82)])); edge = top(curve([(.27, .80), (.35, .776), (.44, .752), (.60, .724), (.80, .686), (1.0, .644), (1.10, .619), (1.22, .588)]))
    high = top(curve([(.965, .001), (.975, .20), (1.02, .42), (1.085, .60), (1.12, .68)])); rail = top(curve([(1.02, .642), (1.10, .619), (1.22, .588), (1.40, .563), (1.70, .540), (2.0, .523), (2.3, .506), (2.55, .492), (2.70, .50)]))
    roof_end = top(curve([(2.625, .001), (2.620, .14), (2.598, .30), (2.555, .45), (2.515, .56)])); glass_side = top(curve([(2.45, .455), (2.55, .505), (2.65, .560), (2.85, .580), (3.05, .583), (3.20, .580), (3.40, .565)])); glass_end = top(curve([(3.322, .001), (3.312, .16), (3.265, .38), (3.19, .565), (3.15, .64)])); lid_side = top(dense([(3.02, .50), (3.183, .5755), (3.246, .625), (3.296, .700), (3.350, .7665), (3.40, .82)]))
    B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead)); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .018)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(roof_end, ahead) & side_of(rail, up)); B['back'] = rounded(b, biggest(DB & side_of(roof_end, behind) & side_of(glass_side, up) & side_of(glass_end, ahead)), .009); B['lid'] = biggest(DB & side_of(glass_end, behind) & side_of(lid_side, up, 1.5)); strip = top(curve([(3.443, .001), (3.425, .18), (3.375, .40), (3.305, .548), (3.28, .60)])); B['strip'] = biggest(B['lid'] & side_of(strip, ahead) & side_of(top(dense([(3.10, .584), (3.19, .572), (3.34, .545), (3.60, .50)])), up))
    # ---- the side: windows, doors, sill, wheels
    window = np.vstack([dense([(.500, .899)] + [q for q in BELT if q[0] > .55][:-1] + [(2.836, 1.0095), (2.838, 1.020)]), curve([(2.75, 1.057), (2.60, 1.143), (2.50, 1.196), (2.40, 1.238), (2.30, 1.265), (2.10, 1.294), (1.90, 1.313), (1.70, 1.3245), (1.50, 1.322), (1.30, 1.300), (1.10, 1.247), (.90, 1.152), (.75, 1.063), (.60, .972), (.500, .899)], 160)])
    B['dlo'] = soft(Polygon(flank(window)).buffer(0), .005); B['clear'] = B['dlo'].buffer(-.026); line = lambda *q: flank(curve(q, 24))
    sail, post0, post1, bar0 = line((.690, .90), (.80, 1.10)), line((1.500, .96), (1.608, 1.34)), line((1.700, .96), (1.746, 1.34)), line((2.412, .96), (2.418, 1.05), (2.433, 1.117), (2.36, 1.20), (2.26, 1.30))
    B['pane_F'], B['pane_R'] = (biggest(B['clear'] & side_of(p, behind) & side_of(q, ahead, .2)) for p, q in ((sail, post0), (post1, bar0)))
    gap = flank(curve([(.474, .24), (.466, .275), (.444, .409), (.434, .56), (.431, .684), (.441, .745), (.466, .827), (.486, .893), (.515, .95)])); close = flank(curve([(1.577, .26), (1.576, .30), (1.571, .542), (1.577, .713), (1.588, .859), (1.602, .984), (1.636, 1.162), (1.668, 1.319), (1.69, 1.41)])); last = flank(curve([(2.06, .285), (2.136, .310), (2.208, .335), (2.261, .382), (2.368, .506), (2.480, .650), (2.569, .764), (2.632, .855), (2.651, .901), (2.638, .945), (2.592, 1.009)])); foot = flank(dense([(.35, .2637), (2.35, .3157)])); quarter = flank(curve([(2.60, .985), (2.590, 1.009), (2.470, 1.165), (2.392, 1.254), (2.33, 1.33)]))
    sill_line = flank(dense(BELT)); below = lambda q: np.vstack([q[:1] - [0, .5], q]); lower = biggest(side_of(below(gap), behind) & side_of(below(last), ahead) & side_of(foot, up) - side_of(sill_line, up)); B['quarter'] = biggest(B['dlo'] & side_of(quarter, behind)); front_ = biggest(B['dlo'] - B['quarter']); doors = soft(biggest((soft(lower, .018) | (front_.buffer(.0095) & side_of(quarter, ahead))) & DB), .004); B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind)); B['belt'] = B['dlo'] & LineString(flank(curve(BELT))).buffer(.0090)
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the bumpers end. The same line on both charts
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {'F': np.vstack([P0, dense(SEAM['F'])]), 'R': np.vstack([P1, dense(SEAM['R'])])}; ends = {}; row = S.row(7)
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; rest = lambda names: body - unary_union([B[k] for k in names]); bonnets = ('hood', 'cowl', 'shield', 'roof', 'back', 'lid')
    fend = np.vstack([gap[b.at(gap)[0][:, 1] < .885], top(curve([(.478, .806), (.462, .785), (.440, .762), (.41, .735)], 16))]); B['sill'] = biggest(rest(()) & side_of(foot, down)); B['fender'] = biggest(side_of(fend, ahead, .3) & rest(bonnets) - B['sill'])
    B['side'] = biggest(rest((*bonnets, 'doorF', 'doorR', 'fender', 'sill'))); B['body'] = body; B['wheels'] = wheels
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); nose_, tail_ = R['nose'], R['tail_whole']; poly = lambda q, by=0.: soft(Polygon(fine([*q, q[0]])[:-1]).buffer(0), by); flat_ = lambda q: Polygon(mirrored(front, r, dense(q))).buffer(0)
    u, t = fine(LAMP_LOW), fine(LAMP_TOP); R['head'] = biggest(Polygon(np.vstack([u, u[-1:] + [.15, 0], u[-1:] + [.15, .4], t[-1:] + unit(t[-1:] - t[-6:-5]) * .4 + [0, .2], t[-1:] + unit(t[-1:] - t[-6:-5]) * .4, t[::-1][:-1]])).buffer(0) & nose_); R['grille'] = biggest(flat_(GRILLE) & nose_ - R['head'])
    R['horn'] = biggest(poly(HORN, .002) & nose_); R['blade'] = biggest(flat_(BLADE) & nose_ - R['horn'])
    u = front(dense(CHIN)); R['chin'] = biggest(nose_ & Polygon(np.vstack([u[:1] - [.1, 0], u, u[-1:] + [.3, 0], u[-1:] + [.3, -1], u[:1] + [-.1, -1]])).buffer(0)); left = sorted((p for p in getattr(nose_ - unary_union([R[k] for k in ('grille', 'head', 'horn', 'blade', 'chin')]), 'geoms', [])), key=lambda p: -p.area); R['front'] = left[0]; R['brow'] = left[1]
    for k, q in (('day_in', DAY_IN), ('day_out', DAY_OUT), ('turn_F', WINK), ('low', LOW_), ('high', HIGH)): R[k] = biggest(poly(q) & R['head'].buffer(-.004))
    R['day_out'] = biggest(R['day_out'] - R['day_in'].buffer(.004)); R['turn_F'] = biggest(R['turn_F'] - R['day_out'].buffer(.004)); R['bowl'] = biggest((R['low'] | R['high']).convex_hull.buffer(.012) & R['head'].buffer(-.006) - R['day_in'].buffer(.004))
    R['mesh'], R['fang'] = (poly(q, .003) for q in (MESH, FANG)); g = fine(LID); lid = tail_ & Polygon(np.vstack([g[:1] + [0, .4], g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0); R['lidpart'] = lid; q = fine(TAIL_OUT); n = int(np.argmin(np.abs(np.array(dense(TAIL_OUT))[:, 2] - .0015) + (np.array(dense(TAIL_OUT))[:, 1] > .85))); q = np.vstack([q[:n + 1], q[n:n + 1] + [.1, 0], q[n + 1:n + 2] + [.1, 0], q[n + 1:]]); lamp = biggest(Polygon(np.vstack([q, q[-1:] + [0, .1], q[:1] + [-.1, .1]])).buffer(0) & tail_ & (Polygon(np.vstack([q, q[-1:] + [0, .1], q[:1] + [-.1, .1]])).buffer(0)))
    R['tail'], R['tail_lid'] = biggest(lamp - lid), biggest(lamp & lid); u = fine(APRON); R['apron'] = biggest(tail_ & Polygon(np.vstack([u, u[-1:] + [.1, 0], [[u[-1][0] + .1, -2]], [[u[0][0], -2]]])).buffer(0)); R['mark'] = biggest(poly(REFLECTOR, .001) - lid - R['apron'])
    R['lid'] = biggest(lid - lamp.buffer(1e-5)); R['under'] = biggest(lid - lamp - R['lid'].buffer(1e-4)); R['lid'], R['under'] = sorted((R['lid'], R['under']), key=lambda p: -p.centroid.y); R['rear'] = biggest(tail_ - lid - lamp - R['apron'] - R['mark'])
    R['tail_clear'], R['tail_lid_clear'] = (biggest(poly(q).buffer(.006, join_style='mitre') & R[k]) for q, k in ((TURN, 'tail'), (BACKING, 'tail_lid')))
    for k, q, on in (('red_out', BLOCKS, 'tail'), ('hook', HOOK, 'tail'), ('turn_out', TURN, 'tail')): R[k] = biggest(poly(q) & R[on].buffer(-.003))
    R['red_out'] = biggest(R['red_out'] - R['hook'].buffer(.003)); R['backing'] = biggest(poly(BACKING) & R['tail_lid'].buffer(-.003)); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.0); w = fine(BAR); w = np.vstack([w, w[-1:] + [.05, 0], w[:1] + [.05, 0]]); R['red_in'] = biggest(Polygon(w).buffer(0) & R['tail_lid'].buffer(-.003).union(R['tail_lid'] & LineString(r.U[-1]).buffer(.05)))
    return B, R, edges


even3 = dense


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0031, bend=.09, turn=.10, rows='all', cells=(.040, .025)), dict(step=.8, fine=.008, sag=.013, bend=.34, turn=.38, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def beside(S, row, way, by=.004):
    """a row of points along a fold of the back, `by` metres from it at least: where two folds run close together a step of the grid is half a millimetre, and a row that near lies now on one side of the fold, now on the other. Before the corner of the car, where the folds die away, they are round: further off, and with a row on the fold itself. -> its place in the grid at every column"""
    P = S.ring.P; n = np.arange(2, 13); at = (ROWS - 1 - row) * S.h; far = np.linalg.norm(P[:, at + way * n] - P[:, [at]], axis=-1); ok = far >= np.where(np.arange(len(P)) < (COLUMNS + STATIONS - 3) * S.h, by * 1.8, by)[:, None]; return at + way * np.where(ok.any(1), n[ok.argmax(1)], n[-1])


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    K = Sheets(S); b, r = S.body, S.ring; back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.1)
    if not rows: return dict(ring=[(back(np.stack([np.linspace(0, .56, 41), np.full(41, y)], 1)), .28) for y in (.985, .74, .64, .56)])  # the back of the car stays upright under the edge of the lid
    flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(5.2))); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.30); many = rows == 'all'; body, band = [], []
    for h in 'FR':
        for k in ((.034, .046, .056) if many else (.045,)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .075 if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    body += [(flank(q), .11 if many else .55) for q in FLANK.rows(not many)]; far = (COLUMNS - 1 + STATIONS - 1) * S.h; corner = [far + k * S.h for k in range(-3, 6)] + [r.U.shape[0] - 1]
    if many:  # each stretch between two bends of a fold by itself, or a triangle would cut the corner
        even_ = lambda p, q: np.arange(p, q + 1, S.h // 4)  # the same columns on every row, or the triangles between two rows go to and fro and the edge has teeth
        run = lambda row, way, a: [(r.U[i, beside(S, row, way)[i]], None) for p, q in zip(corner[a + 3:], corner[a + 4:]) for i in [even_(p, q)]]
        folds = [l for row, a in ((1, 1), (4, -3), (5, -3), (6, -3)) for way in (-1, 1) for l in run(row, way, a)] + [(r.U[even_(p, q), (ROWS - 1 - row) * S.h], None) for row in (4, 5, 6) for p, q in zip(corner[:3], corner[1:4])] + [(r.U[far + S.h + d, 2 * S.h - 4::4], .06) for d in (-2, 2)] + [(r.U[far + 2 * S.h + d, S.h - 4:2 * S.h + 5:4], .06) for d in (-2, 2)] + [(r.U[far + S.h::4, (ROWS - 1) * S.h - 2], .06)]
        pairs = [(r.U[i, beside(S, row, -1)[i]], r.U[i, beside(S, row, 1)[i]]) for row, a in ((1, 1), (4, -3), (5, -3), (6, -3)) for i in [np.r_[np.arange(far + a * S.h, len(r.U) - 1, 2), len(r.U) - 1]]] + [(r.U[far + S.h - 2, 2 * S.h - 4:], r.U[far + S.h + 2, 2 * S.h - 4:]), (r.U[far + 2 * S.h - 2, S.h - 4:2 * S.h + 5], r.U[far + 2 * S.h + 2, S.h - 4:2 * S.h + 5])]; K.strips = unary_union([Polygon(np.vstack([p, q[::-1]])).buffer(0).buffer(.0008) for p, q in pairs])
    else: folds = [(r.U[far - 3 * S.h::4, (ROWS - 1 - k) * S.h], .24) for k in (4, 5)] + [(r.U[far + S.h::4, (ROWS - 1 - k) * S.h], .24) for k in (1, 6)] + [(r.U[far + S.h, 2 * S.h::4], .24)]
    band += folds; body += [(b.U[-3, S.row(ROWS):][::4], .06)] if many else []; band += [(front(q), .07 if many else .25) for q in CHEEK.rows(not many)]
    see = dict(top=(top, body), back=(back, band))
    for c, view, u0, u1, gap in CREASES:
        see_, into = see[view]; swap = c.axes == (1, 2); into += [(see_(q[:, ::-1] if swap else q), gap if many else gap * 3) for q in c.rows(u0, u1, not many)]
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1.02, .72, .40): t = np.linspace(0, 2 * np.pi, 41); u, v = .092 * k * np.cos(t), .046 * k * np.sin(t); body.append((flank(np.stack([gx + u, gy + v + u * lean], 1)), .036 if k > .5 else .05))
        z = np.linspace(.03, .70, 40); band += [(back(np.stack([z, 0 * z + y], 1)), .13) for y in (.90,)]
    if not many: body.append((b.U[S.h * 8:S.h * 17, S.row(5)], .6))
    return dict(body=body, ring=band, strips=getattr(K, 'strips', None))


def wider(g, by):
    """a little larger all round, without new points: what lies behind an opening reaches past its edge"""
    return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def across(K, g, by):
    """the strip along the middle of the car as long as the opening g there: the frame round it and the glass in it have other points on that line, and slivers would be left between them"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < 1e-6]; return substring(m, min(at), max(at)).buffer(by, cap_style='flat') if at else Polygon()


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (flare, FLANK, CHEEK, *BONNET), (flare,))[level]; FLANK.r = (.005, .011, .011)[level]
    K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, V['rows']); K.strips = dict(ring=K.features.pop('strips', None)); e = (ROWS - 1) * S.h; K.marks = dict(ring=S.ring.U[-1, ([beside(S, k, w)[-1] for k in (1, 4, 5, 6) for w in (-1, 1)] if level == 0 else [e - k * S.h for k in (1, 4, 5, 6)]) + ([e - 2] if level == 0 else [])], body=S.body.U[[-3], -1]) if level < 2 else {}; whole, near = level == 2, level == 0; rough = dict(void=8, dark=8, marker=2, glass=1.6, trim=2.5, gloss=2.5); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

    def cut(role, chart, g, name, depth=0., seam=None, size=None, piece=None, own=0.):
        """own: this outline belongs to the part alone: it is thinned here"""
        if g.is_empty: return
        old, n = (K.sag, K.bend), len(K.parts); K.sag, K.bend = old[0] * rough.get(role, 1), V['bend'] if role == 'paint' else np.inf; g = g.simplify(own) if own else g
        K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name=name, follow=role == 'paint', **(dict(seam=seam) if seam is not None else {}), **(dict(size=size) if size else {})); K.sag, K.bend = old
        if piece: K.parts[n:] = [dict(p, piece=piece) for p in K.parts[n:]]

    def wall(role, chart, g, floor, name, piece=None, top=0., stands=False):
        """the sides of a hollow, seen from inside it; stands: the sides of something that stands in a hollow, seen from outside it"""
        n = len(K.parts); K.wall(role, chart, g, top, floor, name); K.parts[n:] = [dict(p, **(dict(N=-p['N'], F=p['F'][:, ::-1]) if stands else {}), **(dict(piece=piece) if piece else {})) for p in K.parts[n:]]

    # ---- the regions that lie in the skin itself, with points they agree on
    ring_nose, ring_tail = ('head', 'grille', 'horn', 'blade', 'chin', 'brow', 'front'), ('tail', 'tail_lid', 'mark', 'apron', 'lid', 'under', 'rear')
    flat = dict(body=tiled(B['body'], dict(quarter=B['quarter'], dloF=(B['dlo'] - B['quarter']) & B['doorF'], dloR=(B['dlo'] - B['quarter']) & B['doorR'], back=B['back'], shield=B['shield'], doorF=B['doorF'] - B['dlo'], doorR=B['doorR'] - B['dlo'], sill=B['sill'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], strip=B['strip'], lid=B['lid'] - B['strip'], fender=B['fender'], side=B['side'])), ring=tiled(R['nose'], {k: R[k] for k in ring_nose}) | tiled(R['tail_whole'], {k: R[k] for k in ring_tail if not (whole and k == 'mark')})); lines = {}
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k not in ('dloF', 'dloR', 'quarter')} | dict(dlo=biggest(shapely.union_all([flat['body'][k] for k in ('dloF', 'dloR', 'quarter')], grid_size=GRID)))
    metal = dict(body=['hood', 'fender', 'roof', 'lid', 'doorF', 'doorR', 'side', 'sill'], ring=['front', 'brow', 'lid', 'under', 'rear']); grid = {}
    if V.get('cells'):
        for c in (S.body, S.ring): grid[c.name] = cells(c, [flat[c.name][n] for n in metal[c.name]], V['cells'][c is S.ring], V['sag']); K.features[c.name] += [(q, 'cells') for q in grid[c.name]]
    charts, borders = (S.body, S.ring), {}; ends = [np.array([p for q in chains(flat[c.name], [LineString(pair[i]) for pair in edges.values()]) for p in (q[0], q[-1])]) for i, c in enumerate(charts)]
    for n, pair in edges.items():  # what both charts keep of a line between them: its own bends and every point where another line ends on it, on either side
        P = S.body.at(pair[0])[0]; far = np.arange(len(P)); at = np.unique(np.concatenate([along(pair[i], ends[i]) for i in (0, 1)]).round(4)); at = at[np.r_[True, np.diff(at) > .02]] if len(at) else at
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; where = lambda t: np.interp(t, far, length); bends = [k for k in picked(P, V['fine']) if not len(at) or np.abs(where(at) - where(k)).min() > .004]; t = np.sort(np.r_[at, bends])
        put = lambda t: [np.stack([np.interp(t, far, q[:, k]) for k in (0, 1)], 1) for q in pair]; K.sag, inner = K.edge_sag, K.sag
        for _ in range(8):  # divided here for both, as finely as the more curved of the two charts asks, so that neither divides it alone later
            Q = put(t); many = np.max([K.divide(c, q[:-1], q[1:]) for c, q in zip(charts, Q)], 0); L = where(t)
            if many.max() < 2: break
            t = np.unique(np.concatenate([np.interp(np.linspace(a, b, m + 1), length, far) for a, b, m in zip(L[:-1], L[1:], many)]).round(6))
        K.sag = inner; borders[n] = put(t)
    for i, c in enumerate(charts): lines[c.name] = [(n, LineString(pair[i]), list(borders[n][i])) for n, pair in edges.items()]; flat[c.name] = agreed(c, flat[c.name], [Kept(e, k) for _, e, k in lines[c.name]], middle[c.name], V['fine'])
    K.shared_ = {c.name: unary_union([e for _, e, _ in lines[c.name]]) for c in charts}
    if level == 0: K.crossing = {c.name: (unary_union([LineString(q) for q, gap in K.features[c.name] if not isinstance(gap, str)]), unary_union([e for _, e, _ in lines[c.name]])) for c in charts}
    b, r = flat['body'], flat['ring']; called = dict(sill='side', brow='front', under='lid')
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (ring_nose, ring_tail))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', r['brow'], 'front'); cut('paint', 'ring', r['lid'], 'rear'); cut('paint', 'ring', group(r, ['under', 'rear']), 'rear')
    else:
        for chart, A in flat.items():
            names = metal[chart]; seams = [A[m].boundary & A[n].boundary for i, m in enumerate(names) for n in names[i + 1:]]
            for n, e, k in lines[chart]:  # the lines between the charts: a gap at the hood and at both bumpers, none over the edge of the boot
                if n != 'top R': seams.append(LineString(k))
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            for n in names: cut('paint', chart, A[n], called.get(n, n), seam=seams)
    # ---- glass and what frames it
    thin = V['fine']
    if whole: cut('glass', 'body', b['dlo'], 'side'); cut('glass', 'body', b['shield'], 'shield'); cut('glass', 'body', b['back'], 'back')
    else:
        for n, g, p in (('doorF', b['dloF'], B['pane_F']), ('doorR', b['dloR'], B['pane_R'])):
            pane = p.simplify(thin * 2); bright = B['belt'].simplify(thin * 2) & g; rubber = (pane.buffer(SEAL, join_style='mitre') & g).simplify(thin * 2) - bright; cut('gloss', 'body', biggest(g - rubber - bright), n); cut('chrome', 'body', biggest(bright), n); cut('seal', 'body', biggest(rubber) - pane, n); cut('glass', 'body', pane, n, .006 * near)
            if near: wall('seal', 'body', pane, .042, n)
        bright = biggest(B['belt'].simplify(thin * 2) & b['quarter']); tip = b['quarter'] - bright; tip = [g for g in getattr(tip - tip.buffer(-.003, join_style='mitre').buffer(.0032, join_style='mitre'), 'geoms', []) if g.centroid.x > 2.825]; bright = biggest(unary_union([bright, *tip])); cut('gloss', 'body', biggest(b['quarter'] - bright), 'side'); cut('chrome', 'body', bright, 'side')
        for n, by in (('shield', .036), ('back', .036)): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B[n], by).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), n); cut('glass', 'body', clear, n); wall('gloss', 'body', clear, .042, n)
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near); cut('gloss', 'body', b['strip'], 'lid'); mesh = Polygon() if whole else R['mesh'].simplify(thin) & r['apron'].buffer(-.004); cut('shadow', 'ring', r['apron'] - mesh, 'rear')
    if not whole: cut('marker', 'ring', r['mark'], 'rear', size=.018); cut('void', 'ring', wider(mesh, .004) if near else mesh, 'rear', .040 * near); cut('gloss', 'ring', R['fang'] & r['apron'], 'rear', -.006, own=.002)
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl'); wall('gloss', 'ring', mesh, .040, 'rear')
    # ---- the openings in front and the lamps. Near by they are hollow; from afar their floors lie in the skin itself, on the same outlines, so that no gap is left round them, and what is in them lies `out` metres before it
    over, rim = (.0012, .0045) if near else (-.006, 0)  # the clear cover of a lamp: with the skin; from afar before all that lies in it
    out = (0, .003, .006)[level]; cut('gloss', 'ring', r['blade'], 'front'); cut('trim', 'ring', r['chin'], 'front')
    if near:
        cut('void', 'ring', wider(r['grille'], .010) & nose_, 'front', .060, own=.004); wall('void', 'ring', r['grille'].simplify(.0008), .060, 'front'); cut('void', 'ring', wider(r['horn'], .006) & nose_, 'front', .050, own=.003); wall('gloss', 'ring', r['horn'], .050, 'front')
        cut('housing', 'ring', wider(r['head'], .004) & nose_, 'front', .042, piece='lamp', own=.004); wall('dark', 'ring', r['head'], .042, 'front', 'lamp'); cut('silver', 'ring', R['bowl'], 'front', .032, piece='lamp', own=.001)
    else: cut('void', 'ring', r['grille'], 'front'); cut('void', 'ring', r['horn'], 'front'); cut('housing', 'ring', r['head'], 'front', piece='lamp')
    if not whole: K.cover('ring', r['head'].simplify(thin), 'front', over, rim)
    for h, name in (('tail', 'side'), ('tail_lid', 'lid')):  # behind there is red glass in the skin itself, with the light let into it, and a hollow only where the lamp is clear
        L = dict(tail=(('light_brake', 'red_out'), ('light_tail', 'hook')), tail_lid=(('light_tail', 'red_in'),))[h]; clear = R[h + '_clear'].simplify(thin) & r[h]; lit = [(k, biggest(R[n].simplify(thin) & r[h] - clear)) for k, n in L]
        if whole: cut('marker', 'ring', r[h], name, piece='lamp'); [cut(k, 'ring', g, name, -out, piece='lamp', own=.004) for k, g in lit]; cut(*(('light_rear_L', 'ring', R['turn_out']) if h == 'tail' else ('light_reverse', 'ring', R['backing'])), name, -out, piece='lamp', own=.004); continue
        cut('marker', 'ring', r[h] - clear - unary_union([g for _, g in lit]), name, piece='lamp'); [cut(k, 'ring', g, name, piece='lamp') for k, g in lit]; cut('dark', 'ring', wider(clear, .003) & tail_ if near else clear, name, .021 * near, piece='lamp')
        if near: wall('gloss', 'ring', clear, .021, name, 'lamp')
        K.cover('ring', clear, name, over, 0)
    for role, k, name, at in [('light_drl', 'day_in', 'front', .010), ('light_drl', 'day_out', 'front', .010), ('light_front_L', 'turn_F', 'front', .012), ('light_low', 'low', 'front', .026), ('light_high', 'high', 'front', .026)] + ([] if whole else [('light_rear_L', 'turn_out', 'side', .010), ('light_reverse', 'backing', 'lid', .010)]):
        cut(role, 'ring', R[k], name, at if near else -out, piece='lamp', own=thin * (.6 if near else 1), size=.010 if role == 'light_drl' else None)
        if near: wall('silver' if name == 'front' else 'dark', 'ring', R[k].simplify(thin * .6), at + .010, name, 'lamp', top=at, stands=True)
    twin = [S.ring.at(np.array(q[1], float))[0] for q in borders.values()], [S.body.at(np.array(q[0], float))[0] for q in borders.values()]; twin = [np.concatenate(q) for q in twin]; near_ = cKDTree(twin[0])
    for p in K.parts:  # and what lies on a line between the charts is the same place on both: where the paper of one is stretched its places are up to 2 mm off between two of its lines, and that is a hole
        off, k = near_.query(p['P']); on = off < 1e-6
        if on.any(): p['P'] = p['P'].copy(); p['P'][on] = twin[1][k[on]]
    for p in K.parts:  # what reaches the middle of the car ends there exactly, square to it: a hair more or less shows as a line down the glass and the paint
        on = np.abs(p['P'][:, 2]) < 4e-4
        if on.any(): p['P'], p['N'] = p['P'].copy(), p['N'].copy(); p['P'][on, 2] = 0; p['N'][on, 2] = 0; p['N'][on] = unit(p['N'][on] + 1e-12)
    return K


if __name__ == '__main__':  # python panels.py <picture.png>: the regions as a drawing, to see that they fit together
    import sys
    import shape
    from PIL import Image, ImageDraw
    S = shape.surface(); S.body.relief = S.ring.relief = RELIEF; print(S.look()); B, R, _ = outlines(S); im = Image.new('RGB', (2300, 1900), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4)
    for A, oy, ox, k in ((B, 900, 420, 440), (R, 1560, 60, 600)):
        for n, g in A.items():
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'clear', 'lidpart', 'dlo'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k, oy - q.y * k), n, fill='black')
        for n, g in A.items(): print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
