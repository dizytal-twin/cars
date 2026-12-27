"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/cut.py, made/sheet.py). How the regions are tiled, agreed and cut follows cars/science-evening/make/panels.py; the lines are this car's.

Every outline is drawn once and laid on the two charts of the skin. All levels are cut along these same outlines; a coarser one only takes fewer points on them.
The places were read from photographs: a line of a photograph is laid on the skin through the camera that took it, and what came out is drawn here with straight sides and arcs only, as the car is."""
import numpy as np
from shape import COLUMNS, CREASE, HUB, RIM, ROUND, STATIONS  # first: it knows where made/ is
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from cut import GRID, X, Y, Z, Cut, Kept, View, agreed, along, biggest, cells, chains, curve, picked, side_of, straight
from sheet import Sheets, soft
from surface import smooth, unit

ARCH = .426  # radius of the openings for the wheels, round the same middle as the outer edge of the cladding (RIM)
SEAL = .010  # the dull rubber round a pane

# ---- the lines of the side (x, y). The fold from the front edge of the front door down to the corner of the cladding, and on along the edge of the cladding to the rear wheel: with the crease of the shoulder a Z
FOLD_ = [(.570, .866), (2.035, .533), (2.500, .433)]
CLAD = [(.548, .357), (.827, .466), (1.690, .515), (2.035, .533), (2.500, .433)]  # the upper edge of the grey panel low on the doors
STEP = [(.300, .343), (.548, .355), (1.670, .397), (2.500, .4335), (2.700, .441)]  # the black step under it: its upper and its lower edge
STEP_LOW = [(.300, .306), (.548, .316), (1.670, .358), (2.500, .398), (2.700, .406)]
FOOT = [(.30, .243), (.548, .246), (1.70, .256), (2.70, .260)]  # where the doors end; a strip of the sill shows below
SHOULDER = [(x, y) for x, y, z in CREASE[7:]]
pl = lambda q, x: np.interp(x, *np.array(q).T)


class Flank:
    """the faces between the lines of the side, how far they lie behind the full side the cage is drawn with. From the crease of the shoulder down to the fold the side sinks, first slowly; from the fold it comes out again to the cladding and with the cladding to the black step, which turns under. Every face is flat across; each edge is round over r"""
    r = .0045
    DEEP, LOW = [(.57, 0), (1.10, .012), (1.69, .0225), (2.035, .0250), (2.30, .012), (2.50, 0)], [(.548, 0), (.827, .009), (1.69, .0180), (2.035, .0250), (2.30, .012), (2.50, 0)]  # at the fold and at the upper edge of the cladding

    def raw(s, x, y):
        a, b, c, d, e = pl(SHOULDER, x) - .012, pl(FOLD_, x), pl(CLAD, x), pl(STEP, x) - .006, pl(STEP_LOW, x) + .0165;  # both sides of the step lie in the black: the grey faces over and under it stay flat to their edges
        D, C = pl(s.DEEP, x), pl(s.LOW, x); on = lambda p, q: np.clip((p - y) / np.maximum(p - q, 1e-6), 0, 1)
        out = np.where(y > b, -D * on(a, b) ** 1.35, np.where(y > c, -D + (D - C) * on(b, c), -C * (1 - on(c, d))))
        side = smooth((x - .30) / .04) * smooth((2.70 - x) / .04); return out - side * np.where(y < d, .011 * np.clip((d - y) / .006, 0, 1) * np.where(y > e, 1, np.clip(1 - (e - y) / .010, 0, 1)), 0)

    def __call__(s, P, N=None):
        shape = P.shape[:-1]; P = P.reshape(-1, 3); x, y, z = P.T; on = (z > .6) & (x > .30) & (x < 2.70) & (y < 1.0) & (y > .24); out = np.zeros(len(P))
        if on.any(): a = np.arange(8) * np.pi / 4 + .2; k = s.r * np.tile([1, .55], 4); out[on] = np.mean([s.raw(x[on] + u, y[on] + v) for u, v in [(0, 0), *zip(k * np.cos(a), k * np.sin(a))]], 0)
        return out.reshape(shape)

    def rows(s, few=False):
        L = []
        for q, a, b in ((FOLD_, .66, 2.00), (CLAD, .62, 2.42)): x = np.unique(np.r_[np.linspace(a, b, 40), [p[0] for p in q if a < p[0] < b]]); y = pl(q, x); L += [np.stack([x, y + k * s.r * 1.1], 1) for k in ((0,) if few and few != 'near' else (-1, 1))]
        if not few:
            for q, D in ((STEP, (-.0125,)), (STEP_LOW, (.0165,))): x = np.linspace(.56, 2.52, 40); L += [np.stack([x, pl(q, x) + d], 1) for d in D]
        return L


FLANK = Flank()


def arches(P, N):
    """the cladding round the wheels: a bevel that rises from the side, bright in every photograph, then a flat face that turns in to the opening"""
    out = np.zeros(P.shape[:-1])
    for h in 'FR':
        d = P[..., :2] - ROUND[h]; r = np.hypot(d[..., 0], d[..., 1]); t = RIM - r; up = np.interp(t, [0, .003, .022, .030, .086], [0, .001, .0085, .0085, .0005]); out += up * (r > .30) * smooth((P[..., 1] - .30) / .12)
    return out * smooth((P[..., 2] - .60) / .10)


class Crease:
    """a fold of the metal along a line. Across the line the slope is given at a few distances (knots) and runs straight from one to the next, so a sheet with a row of points at every knot shows it without a dent (rows). line: places (u, v); axes: which coordinate of a place is u and which is v; the distance is v less the line; fade: how strong it is at a place"""
    def __init__(s, line, axes, knots, fade, turn=1):
        s.line, s.axes, s.turn, s.fade = np.array(line, float), axes, turn, fade; s.d, s.slope = np.array(knots, float).T; s.high = np.r_[0, np.cumsum((s.slope[1:] + s.slope[:-1]) / 2 * np.diff(s.d))]

    def __call__(s, P, N=None):
        u, v = (P[..., k] for k in s.axes); d = (v - np.interp(u, *s.line.T)) * s.turn; k = np.clip(np.searchsorted(s.d, d) - 1, 0, len(s.d) - 2); t = np.clip(d, s.d[0], s.d[-1]); g = np.interp(t, s.d, s.slope); return (s.high[k] + (s.slope[k] + g) / 2 * (t - s.d[k])) * s.fade(*(P[..., i] for i in range(3)))

    def rows(s, u0, u1, few=False, n=60):
        """the lines (u, v) on which a sheet needs points"""
        u = np.linspace(u0, u1, n); v = np.interp(u, *s.line.T); D = s.d if not few else [s.d[0], s.d[-1]]; return [np.stack([u, v + d * s.turn], 1) for d in D]


UNDERCUT = Crease(SHOULDER, (0, 1), [(0, 0), (.002, -.34), (.010, -.34), (.013, .010), (.21, .010), (.24, 0)], lambda x, y, z: smooth((x - .56) / .30) * smooth((3.52 - x) / .10) * (z > .6) * smooth((y - .55) / .20), -1)  # right under the crease a strip a centimetre high turns in: the dark line along the shoulder
CHEEK = Crease([(.60, .702), (.637, .657), (.795, .466), (.896, .329)], (2, 1), [(-.006, 0), (.006, -.13), (.09, -.10), (.16, 0)], lambda x, y, z: smooth((-.42 - x) / .06) * smooth((z - .60) / .06) * smooth((.72 - y) / .07) * smooth((y - .34) / .08))  # the corner of the front bumper: outside a line from the lamp to the foot of the arch it falls back
CREASES = [(UNDERCUT, 'flank', .62, 3.46, .20), (CHEEK, 'front', .650, .840, .06)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (FLANK, arches, UNDERCUT, CHEEK)


# ---- the outlines: places in space (x, y, z), or seen from one side
def bent(q, r, n=7):
    """straight sides through the corners q, each corner rounded: r one radius or one for each inner corner"""
    q = np.asarray(q, float); r = np.broadcast_to(r, len(q) - 2); out = [q[:1]]
    for a, p, c, by in zip(q, q[1:], q[2:], r):
        u, v = (a - p) / np.linalg.norm(a - p), (c - p) / np.linalg.norm(c - p); half = np.arccos(np.clip(u @ v, -1, 1)) / 2; d = min(by / np.tan(half), .49 * np.linalg.norm(a - p), .49 * np.linalg.norm(c - p)) if by and half < 1.55 else 0
        t = np.linspace(0, 1, n)[:, None]; w = np.sin(half); A, C = p + u * d, p + v * d; out.append(((1 - t) ** 2 * A + 2 * w * t * (1 - t) * p + t ** 2 * C) / ((1 - t) ** 2 + 2 * w * t * (1 - t) + t ** 2) if d else p[None])
    return np.vstack([*out, q[-1:]])


def fair(q, n=40, k=5):
    """one curve of k controls near the places q, from the first to the last of them"""
    from scipy.interpolate import BSpline
    q = np.asarray(q, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t /= t[-1]; k = min(k, len(q)); p = min(3, k - 1); knots = np.r_[[0.] * p, np.linspace(0, 1, k - p + 1), [1.] * p]; B = lambda x: BSpline.design_matrix(np.clip(x, 0, 1 - 1e-12), knots, p).toarray()
    w = np.ones(len(q)); w[[0, -1]] = 1e3; c = np.linalg.lstsq(B(t) * w[:, None], q * w[:, None], rcond=None)[0]; return B(np.linspace(0, 1, n)) @ c


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def on_rim(h, a, b, r=RIM, n=24): t = np.radians(np.linspace(a, b, n)); return np.stack([ROUND[h][0] + r * np.cos(t), ROUND[h][1] + r * np.sin(t)], 1)  # an arc round a wheel (x, y), degrees from straight back over the top


FA, FB, RA, RB = 118.7, 184.6, 38.55, 16.6  # where on the edge of the cladding the bumpers touch it (degrees)
SEAM = {'F': [on_rim('F', FA, FB), [(-.502, .333), (-.408, .331)]], 'R': [[(3.555, 1.008), (3.514, .917), (3.400, .693)], on_rim('R', RA, RB), [(3.4907, .5203), (3.395, .515)]]}  # the front bumper ends at the cladding; the rear one in one straight line from the hatch down to it
GAP_A = [(.5690, 1.010), (.553, .970), (.545, .890), (.5385, .800), (.537, .700), (.537, .600), (.541, .480), (.548, .355), (.548, .26)]  # the front edge of the front door, the gap between the doors, the rear edge
GAP_B = [(1.7825, 1.508), (1.768, 1.410), (1.755, 1.320), (1.741, 1.220), (1.727, 1.120), (1.712, 1.040), (1.703, .960), (1.697, .880), (1.691, .800), (1.6865, .700), (1.686, .600), (1.685, .505), (1.664, .398), (1.676, .356), (1.698, .262)]
GAP_C = [(2.889, 1.150), (2.892, 1.128), (2.922, 1.085), (2.923, 1.050), (2.901, 1.000), (2.873, .940), (2.835, .860), (2.785, .760), (2.70, .60), (2.66, .40), (2.66, .28)]
WINDOW = [(.585, 1.036), (.592, 1.045), (.815, 1.233), (.906, 1.290), (1.022, 1.352), (1.138, 1.406), (1.257, 1.449), (1.378, 1.476), (1.504, 1.489), (1.78, 1.496), (2.207, 1.489), (2.470, 1.477)], [(2.470, 1.477), (2.520, 1.462), (2.892, 1.127)]  # what is dark round the windows of the side, from the mirror up over them, and down behind
BELT = [(.40, 1.026), (.585, 1.037), (.823, 1.054), (1.211, 1.072), (1.718, 1.093), (2.131, 1.107), (2.535, 1.121), (2.95, 1.133)]  # their lower edge
PANE_F = [(.838, 1.074), (.838, 1.214), (.922, 1.279), (1.038, 1.341), (1.154, 1.395), (1.273, 1.434), (1.394, 1.459), (1.554, 1.472), (1.714, 1.477), (1.690, 1.381), (1.665, 1.239), (1.645, 1.110)]
PANE_R = [(1.830, 1.113), (1.830, 1.302), (1.844, 1.476), (2.200, 1.471), (2.435, 1.458), (2.528, 1.381), (2.640, 1.272), (2.656, 1.243), (2.661, 1.141)]
GRIP = {'F': ((1.4365, .8935), .200, .031, .050), 'R': ((2.540, .9545), .163, .031, .044)}  # the handles lie flush in the doors: the middle of their front end, how long, how high, how they rise
GATE_TOP = [(2.722, 1.548, 0), (2.718, 1.545, .15), (2.705, 1.537, .30), (2.688, 1.519, .43), (2.690, 1.503, .530), (2.722, 1.480, .592), (2.765, 1.445, .632), (2.829, 1.419, .651), (2.922, 1.381, .672)]  # the gap round the hatch: over the roof, round the corner; then down the pillar to the end of the crease
GATE_SIDE = [(2.922, 1.381, .672), (3.030, 1.325, .686), (3.130, 1.270, .698), (3.250, 1.204, .711), (3.371, 1.135, .723), (3.480, 1.060, .733), (3.555, 1.008, .737)]
WING = [(3.200, 1.486, 0), (3.187, 1.482, .20), (3.107, 1.468, .400), (3.020, 1.435, .535), (2.922, 1.381, .672)]  # the edge of the spoiler; under it all is dark
GLASS_SIDE = [(2.95, 1.470, .520), (3.030, 1.395, .590), (3.060, 1.370, .603), (3.145, 1.299, .630), (3.358, 1.143, .704), (3.40, 1.11, .72)]
GLASS_LOW = [(3.602, 1.140, 0), (3.585, 1.139, .20), (3.530, 1.138, .42), (3.450, 1.136, .60), (3.371, 1.135, .723), (3.33, 1.135, .74)]
# in front
BAND = [(-.782, .677, 0), (-.778, .677, .166), (-.763, .679, .298), (-.740, .684, .424), (-.711, .691, .548), (-.672, .702, .668), (-.593, .717, .775), (-.505, .732, .832), (-.470, .741, .850)]  # the foot of the dark band the lamps lie in, from the middle out
BAND_END = [(-.470, .741, .850), (-.420, .772, .870), (-.352, .8145, .887)]  # and up its outer end to the edge of the hood
STRIP = [(-.829, .600, 0), (-.817, .615, .183), (-.801, .627, .312), (-.775, .641, .437), (-.743, .655, .559), (-.698, .669, .677), (-.621, .686, .785), (-.564, .696, .838)]  # the foot of the bright strip under it: a flat V
LIP = [(-.811, .364, 0), (-.778, .369, .440), (-.772, .369, .470), (-.735, .278, .596), (-.604, .268, .784), (-.437, .262, .905), (-.40, .262, .92)]  # the lower bumper, line under line: below the bright bow, over it, over the black step, and the grey field with its slanting end
BOW = [(-.803, .394, 0), (-.781, .399, .393), (-.755, .399, .516), (-.703, .303, .675), (-.498, .294, .886), (-.40, .300, .925)]
SHADE = [(-.804, .417, 0), (-.784, .419, .387), (-.756, .419, .523), (-.702, .328, .674), (-.502, .333, .892), (-.40, .334, .925)]
FIELD = [(-.809, .471, 0), (-.803, .471, .255), (-.751, .470, .563), (-.612, .466, .795), (-.502, .333, .896)]
MOUTH = [(.028, .351), (.462, .357), (.533, .293), (.028, .297)]  # an opening on each side of a bar in the middle (z, y)
RIBS_F = [(.563, .404), (.648, .350), (.799, .347), (.821, .401)], 5
RIBS_R = [(.480, .650), (.475, .585), (.769, .571), (.800, .638)], 5
RIBS_S = {'F': ([(.866, .450), (.991, .399), (1.654, .4275), (1.670, .4995)], 5), 'R': ([(1.692, .5005), (1.677, .4285), (2.300, .4545), (2.045, .5180)], 5)}  # the ribs pressed into the cladding: the corners of their field, five in each
EYES = {'in': ([(-.714, .780, .460), (-.724, .721, .462), (-.679, .724, .640), (-.670, .783, .640)], .022), 'out': ([(-.629, .789, .705), (-.641, .742, .707), (-.483, .742, .843), (-.468, .799, .841)], .017)}  # the two squares: the corners of each, how broad its light is. The light runs down, across and up again
MESH = [(-.717, .795, .428), (-.734, .660, .431)]  # from here inwards the band is a plain dark cover
SENSORS = [('front', .341, .451), ('front', .657, .450), ('back', .313, .490)]
# behind
LAMP_R = [(3.762, .911, 0), (3.719, .913, .368), (3.663, .915, .572), (3.565, .917, .773), (3.514, .917, .780)]
STRIP_R = [(3.790, .861, 0), (3.745, .876, .380), (3.691, .885, .571), (3.585, .891, .782), (3.501, .8915, .797)]
GATE_R = [(3.656, 1.03, .569), (3.658, 1.009, .569), (3.663, .915, .569), (3.691, .885, .570), (3.694, .790, .569), (3.694, .690, .567)]
LEDGE = [(3.799, .694, 0), (3.751, .692, .380), (3.694, .689, .567), (3.658, .682, .654), (3.557, .661, .829), (3.488, .528, .878)]
FIELD_R = [(3.780, .531, 0), (3.731, .526, .526), (3.661, .516, .757), (3.4907, .5203, .878), (3.40, .514, .89)]
SHADE_R = [(3.780, .5305, 0), (3.733, .5265, .528), (3.721, .490, .580), (3.570, .471, .833), (3.436, .456, .888), (3.38, .455, .89)]
BOW_R = [(3.780, .530, 0), (3.742, .526, .472), (3.721, .474, .548), (3.570, .459, .832), (3.436, .441, .885), (3.38, .440, .89)]
SPLIT_R = [(3.742, .529, .470), (3.704, .430, .575), (3.630, .262, .745)]  # the slanting gap between the outer corner and the dark middle
SLOT = [(.020, .475), (.445, .469), (.470, .441), (.020, .446)]
# the lights behind are drawn with one square cell, repeated: PITCH from one to the next, CELL of it lit, four rows
PITCH, CELL, ROWS_, TOP_ = .0160, .0128, 4, .9945


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}; col = np.arange(b.P.shape[1])
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (col > S.row(6.5))); flank = View(K, b, X, Y, lambda P: col[None] < S.row(3.2) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.05); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.2)
    fine = lambda q, by=.006: r.uv(dense(np.maximum(q, [-9, -9, .0015]), by)); hold = lambda q, by=.012: b.uv(dense(np.maximum(q, [-9, -9, .0015]), by)); up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, hatch
    hood_rear = top(curve([(.112, .002), (.120, .15), (.146, .32), (.195, .48), (.268, .62), (.345, .715), (.43, .80)])); low = top(curve([(.150, .002), (.158, .15), (.184, .32), (.232, .48), (.302, .62), (.375, .71), (.44, .775)])); post = np.array([(-.10, .800), (.38, .800), (.420, .769), (1.120, .601), (1.24, .572)])
    edge = top(dense(post, .02)); high = top(curve([(1.222, .002), (1.216, .20), (1.196, .40), (1.150, .56), (1.12, .62)])); rail = top(fair([(1.10, .570), (1.246, .543), (1.45, .536), (1.75, .531), (2.05, .527), (2.40, .524), (2.75, .520)], 40, 5))
    gate_top, gate_side = hold(fair(GATE_TOP, 50, 7)), hold(fair(GATE_SIDE, 50, 4)); gate_side[-1] = b.U[-1, S.row(7)]; gate = np.vstack([gate_top, gate_side[1:]]); B['gate'] = biggest(DB & Polygon(np.vstack([gate, [gate[-1] + [1, 0], [gate[-1][0] + 1, gate[0][1] + .5], gate[0] + [0, .5]]])).buffer(0))
    side_line = np.vstack([hold([(-.238, .822, .925)])[:1], flank(on_rim('F', 117, 71.0, RIM + .0002)), hold([(.181, .863, .930), (.300, .955, .872), (.437, 1.056, .800)])[1:], top(np.array([(.47, .800)]))]); side_line[0] = b.U[0, S.row(7)]
    ab = lambda q, by=.6: Polygon(np.vstack([q, q[-1:] + [0, by], q[:1] + [0, by]])).buffer(0)  # what lies over a line on the paper
    B['hood'] = biggest(DB & ab(np.vstack([side_line[:1] - [1.2, 0], side_line]), 2.) & side_of(hood_rear, ahead) - B['gate']); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .020)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(rail, up) - B['gate'])
    wing, glass_low = hold(bent(WING, (.25, .25, .35))), hold(fair(GLASS_LOW, 40, 4)); under = biggest(B['gate'] & side_of(wing, behind, .4)); B['lid_low'] = biggest(B['gate'] & side_of(glass_low, behind)); under = biggest(under - B['lid_low'].buffer(1e-5)); B['lid_top'] = biggest(B['gate'] - under - B['lid_low']); B['back'] = biggest(under & side_of(hold(bent(GLASS_SIDE, (.05, .06, .2, 0))), up)); B['wing'] = biggest(under - B['back'])
    # ---- the side
    line = lambda q, n=60, k=6: flank(fair(q, n, k)); poly = lambda *q: Polygon(flank(np.vstack([dense(a, .02) for a in q]))).buffer(0); belt = line(BELT, 60, 4); window = biggest(poly(fair(WINDOW[0], 80, 7), bent(WINDOW[1], .10), [(2.892, 1.127), (2.900, 1.00), (.585, 1.00), (.585, 1.036)])); dark = biggest(window & side_of(belt, up)); a, c, e = line(GAP_A, 60, 7), line(GAP_B, 80, 9), line(GAP_C, 60, 7); foot, step, step_low, clad = (flank(dense(q, .03)) for q in (FOOT, STEP, STEP_LOW, CLAD))
    turn = np.linspace(-.62, np.pi + .62, 110); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([ROUND[h][0] + ARCH * np.cos(turn), ROUND[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    disc = {h: Polygon(np.vstack([(q := flank(on_rim(h, -12, 192, RIM, 90))), q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0) for h in 'FR'}
    # where the bumpers end. The same line on both charts
    row = S.row(7); P0, P1 = b.at(b.U[[0, -1], row])[0][:, :2]; seam = {'F': np.vstack([P0, dense(SEAM['F'][0])[2:], dense(SEAM['F'][1])[1:]]), 'R': np.vstack([P1, dense(SEAM['R'][0])[2:], dense(SEAM['R'][1])[1:], dense(SEAM['R'][2])[1:]])}; ends = {}
    for h, s in (('F', -1), ('R', 1)): c0 = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c0, q, [q[-1] + [.3 * (s < 0), -.8], [c0[0] + s * 2, -2], [c0[0] + s * 2, c0[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c_.U[i if c_ is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c_ is b else -1], v(seam[h][1:])]) for c_, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; B['body'], B['wheels'] = body, wheels; tops = unary_union([B[k] for k in ('hood', 'cowl', 'shield', 'roof', 'gate')])
    doors = biggest(((side_of(a, behind) & side_of(e, ahead) - side_of(belt, up)) | (dark & side_of(e, ahead))) & side_of(foot, up) & body - tops); doors = biggest(doors.buffer(-.003).buffer(.003)); D = dict(F=biggest(doors & side_of(c, ahead)), R=biggest(doors & side_of(c, behind)))
    for h in 'FR':
        g = D[h]; B['door' + h] = g; B['dlo_' + h] = biggest(g & dark); rest = g - dark
        if h == 'R': B['archR_door'] = biggest(rest & disc['R'] & side_of(step, up)); rest = rest - B['archR_door']
        B['skin_' + h] = biggest(rest & side_of(clad, up)); B['clad_' + h] = biggest(rest & side_of(step, up) - side_of(clad, up)); B['step_' + h] = biggest(rest & side_of(step_low, up) - side_of(step, up)); B['foot_' + h] = biggest(rest - side_of(step_low, up))
        (x, y), long, high_, rise = GRIP[h]; q = np.array([(0, -.5), (0, .5), (1, .5), (.965, -.5)]); B['grip_' + h] = biggest(Polygon(flank(bent(np.vstack([(lambda p: p[[3, 0, 1, 2, 3, 0]])(np.stack([x + q[:, 0] * long, y + q[:, 0] * long * rise + q[:, 1] * high_], 1))]), .006)[4:-3])).buffer(0) & B['skin_' + h])
    B['pane_F'], B['pane_R'] = (biggest(soft(Polygon(flank(dense([*q, q[0]], .02))).buffer(0), .006) & B['dlo_' + h].buffer(-.008)) for h, q in (('F', PANE_F), ('R', PANE_R)))
    left = body - tops - doors; B['sill'] = biggest(left & Polygon(np.vstack([foot, foot[-1:] + [0, -.4], foot[:1] + [0, -.4]])).buffer(0)); left = left - B['sill']; legs = left & (disc['F'] | side_of(a, ahead, .2)) & side_of(flank(np.array([(0., .356), (.52, .356), (.60, .356)])), down) & side_of(flank(np.array([(.2, .1), (.2, 1.)])), behind); ringF = biggest((left & disc['F']) | legs.buffer(1e-5)) & left; ringF = biggest(ringF); B['step_leg'] = biggest(ringF & side_of(step, down) & side_of(step_low, up) & side_of(flank(np.array([(.2, .1), (.2, 1.)])), behind)); B['foot_leg'] = biggest(ringF & side_of(step_low, down) & side_of(flank(np.array([(.2, .1), (.2, 1.)])), behind)); B['archF'] = biggest(ringF - B['step_leg'] - B['foot_leg']); left = left - ringF
    B['archR'] = biggest(left & disc['R']); left = left - B['archR']; B['fender'] = biggest(left & side_of(np.vstack([flank(np.array([(.548, .2)])), a[::-1], flank(np.array([(.569, 1.022)])), hold([(.500, 1.045, .815), (.437, 1.056, .800), (.40, 1.062, .79)])]), ahead, .05)); B['side'] = biggest(left - B['fender'])
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c0 = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c0, q, [q[-1] + [.45 * (s > 0), -1.2], [c0[0] - s * 3, -1.8], [c0[0] - s * 3, 1.5], [c0[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); nose_, tail_ = R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes)
    def under_(q, s, by=.7):
        """what lies below a line from the middle of the car outwards (s 1 in front, -1 behind)"""
        u = q if np.shape(q)[1] == 2 else fine(q); u = np.vstack([u[:1] - [.05 * s, 0], u, u[-1:] + [.3 * s, 0]]); return Polygon(np.vstack([u, u[-1:] + [0, -by], u[:1] + [0, -by]])).buffer(0)
    foot_ = r.U[0:int(5.3 * S.h) + 1:4, 5 * S.h], r.U[-1:-int(7.2 * S.h):-4, 5 * S.h], r.U[-1:-5 * S.h - 2:-4, 3 * S.h]  # the bright strips and the ledge end where the skin is folded: on that row of its grid
    face = lambda view, q, by=0.: soft(Polygon(view(np.maximum(dense([*q, q[0]])[:-1], [.0015, -9]))).buffer(0), by); solid = lambda q, by=0.: soft(Polygon(fine([*q, q[0]])[:-1]).buffer(0), by)
    u = np.vstack([fine(fair(BAND, 40, 5)), fine(BAND_END)[1:]]); lamp = biggest(nose_ & Polygon(np.vstack([u[:1] - [.05, 0], u, u[-1:] + [.005, .3], [u[0][0] - .05, u[-1][1] + .3]])).buffer(0)); u = np.vstack([foot_[0], fine([S.ring.at(foot_[0][-1:])[0][0], BAND[-1]])[1:]]); strip = biggest(nose_ & Polygon(np.vstack([u[:1] - [.05, 0], u, u[-1:] + [0, .02], [u[0][0] - .05, u[-1][1] + .02]])).buffer(0) - lamp)
    split = fine(MESH); R['lampF'] = lamp; R['bar'] = biggest(lamp & side_of(split, ahead)); R['head'] = biggest(lamp - R['bar']); R['stripF'] = strip
    lip, bow, shade_, field = (under_(q, 1) for q in (LIP, BOW, SHADE, np.vstack([fine(FIELD[:4]), front(dense([(.795, .466), (.902, .318)], .01))[1:]]))); R['lip'] = biggest(nose_ & lip); R['bow'] = biggest(nose_ & bow - lip); R['shade'] = biggest(nose_ & shade_ - bow - lip); R['field'] = biggest(nose_ & field - shade_ - bow - lip); R['front'] = biggest(nose_ - unary_union([lamp, strip, lip, bow, shade_, field])); R['mouth'] = biggest(face(front, MOUTH, .006) & R['lip'].buffer(-.002))
    for k, (q, wide) in EYES.items():
        q = np.array(q); i = lambda s_, t_: (q[0] * (1 - s_) + q[3] * s_) * (1 - t_) + (q[1] * (1 - s_) + q[2] * s_) * t_; L, H = np.linalg.norm(q[2] - q[1]), np.linalg.norm(q[1] - q[0]); w, h_ = wide / L, wide / H
        R['drl_' + k] = biggest(solid([i(0, 0), i(0, 1), i(1, 1), i(1, 0), i(1 - w, 0), i(1 - w, 1 - h_), i(w, 1 - h_), i(w, 0)]) & R['head'].buffer(-.002)); w, h_ = (wide + .008) / L, (wide + .007) / H; R['eye_' + k] = biggest(solid([i(w, .02), i(w, 1 - h_), i(1 - w, 1 - h_), i(1 - w, .02)]) & R['head'].buffer(-.004)); w, h_ = .0045 / L, .0045 / H
        if k == 'out': R['wink'] = biggest(solid([i(-w, .4), i(-w, 1 + 2.4 * h_), i(1 + w, 1 + 2.4 * h_), i(1 + w, .2), i(1 + .2 * w, .2), i(1 + .2 * w, 1 + .4 * h_), i(-.2 * w, 1 + .4 * h_), i(-.2 * w, .4)]) & R['head'].buffer(-.002))
    def ribs(view, corners, n, wide=.0052):
        a_, d_, c_, b_ = (np.array(p) for p in (corners[0], corners[1], corners[2], corners[3])); return [Polygon(view(np.vstack([dense([p, q], .05) + [0, wide / 2], dense([q, p], .05) - [0, wide / 2]]))).buffer(0) for t in np.linspace(0, 1, n) for p, q in [(a_ + (d_ - a_) * t, b_ + (c_ - b_) * t)]]
    R['ribs_F'], R['ribs_R'] = ribs(front, *RIBS_F), ribs(back, *RIBS_R); B['ribs'] = {h: ribs(flank, *RIBS_S[h]) for h in 'FR'}
    lamp_, strip_, ledge_, field_, shade_r, bow_ = (under_(q, -1) for q in (LAMP_R, foot_[1], np.vstack([foot_[2], fine(LEDGE[-1:])]), FIELD_R, SHADE_R, BOW_R)); gap = fine(GATE_R); inner = side_of(gap, behind, .02) & side_of(np.array([gap[-1] - [.02, 0], gap[-1] + [.9, 0]]), up); lid = biggest(tail_ & inner - ledge_); R['lidpart'] = lid
    R['tail_lid'], R['tail'] = biggest(lid - lamp_), biggest(tail_ - lid - lamp_); R['strip_lid'], R['strip_R'] = biggest(lid & lamp_ - strip_), biggest(tail_ - lid & lamp_ - strip_); R['lid'] = biggest(lid & strip_); R['rear'] = biggest(tail_ - lid & strip_ - ledge_)
    split = fine(SPLIT_R); R['field_R'] = biggest(tail_ & ledge_ - field_ - lid); R['shade_R'] = biggest(tail_ & field_ - shade_r); mid = side_of(split, behind, .2); R['middle'] = biggest(tail_ & field_ & mid); low_ = tail_ & shade_r - mid - R['shade_R']; R['bow_R'] = biggest(low_ - bow_); R['skirt'] = biggest(low_ & bow_); R['slot'] = biggest(face(back, SLOT, .003) & R['middle'].buffer(-.002))
    # ---- the cells of the lights behind: counted from the middle of the car to the gap of the hatch, and from there to the outer end
    n = 36; gate_u = gap[len(gap) // 3][0]
    def course(y):
        """the line round the tail at one height: how far along it (metres, from the middle of the car) -> the place on the paper"""
        u = np.linspace(r.U[-1, 0, 0], gate_u - .25, 160); v0 = back(np.array([(.30, y)]))[0][1]; q = np.stack([u, 0 * u + v0], 1)
        for _ in range(8): e_ = r.at(q)[0][:, 1] - y; q[:, 1] -= e_ / np.maximum((r.at(q + [0, 1e-3])[0][:, 1] - e_ - y) / 1e-3, .3)
        P = r.at(q)[0]; return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))], q
    courses = [course(TOP_ - PITCH * (k + .5)) for k in range(ROWS_)]; to_gate = [np.interp(gate_u, q[::-1, 0], l[::-1]) for l, q in courses]; half = CELL / 2; red, grey, wink, white = [], [], [], []
    def sq(k, m):
        """a cell, true squares on the skin: k its row, m how far its middle is from the middle of the car"""
        l, q = courses[k]; p = lambda m, d: np.array([np.interp(m, l, q[:, 0]), np.interp(m, l, q[:, 1])]) + [0, d / np.interp(m, l, tall[k])]; return Polygon([p(m + half, -half), p(m - half, -half), p(m - half, half), p(m + half, half)])
    tall = [np.linalg.norm(r.at(q + [0, 1e-3])[0] - r.at(q)[0], axis=1) / 1e-3 for _, q in courses]
    lit = lambda i, k: k in (0, 2) or k == 1 and i in (0, 10)
    for k in range(ROWS_):
        pitch = (to_gate[k] - .013) / n
        for i in range(n): (red if i < 11 and lit(i, k) else white if i < 11 and k == 3 else grey).append((sq(k, to_gate[k] - .013 - pitch * (i + .5)), 'tail_lid'))
        for i in range(11): (red if lit(i, k) else wink if k == 3 else grey).append((sq(k, to_gate[k] + .012 + PITCH * (i + .5)), 'tail'))
    R['cells'] = dict(red=red, grey=grey, wink=wink, white=white); R['blocks'] = {(c_, h): biggest(unary_union([g for g, w in L if w == h]).buffer((PITCH - CELL) * .56, join_style='mitre').buffer(-(PITCH - CELL) * .5, join_style='mitre')) for c_, L in R['cells'].items() for h in ('tail', 'tail_lid') if any(w == h for _, w in L)}
    thread = lambda a_, z_: Polygon(np.vstack([a_ + [0, z_], a_[::-1] - [0, z_]])).buffer(0); q = fine([(x, y + .0125, z) for x, y, z in LAMP_R[:4]]); R['thread'] = {h: biggest(thread(q, .0016) & R[h].buffer(-.006)) for h in ('tail_lid', 'tail')}
    q = back(dense([(.002, .912), (.008, .912), (.0105, .855), (.002, .855)])); R['notch_R'] = biggest(Polygon(np.vstack([q, q[-1:] + [.02, 0], q[:1] + [.02, 0]])).buffer(0) & R['strip_lid']); q = front(dense([(.002, .680), (.006, .680), (.0105, .595), (.002, .595)])); R['notch_F'] = biggest(Polygon(np.vstack([q, q[-1:] - [.02, 0], q[:1] - [.02, 0]])).buffer(0) & R['stripF'])
    a_, c_ = fine(fair(BAND, 40, 5)), foot_[0]; us = np.arange(a_[0][0] + .022, c_[-1][0] - .012, .0165); lo = lambda u: np.interp(u, *c_.T); hi = lambda u: np.interp(u, *a_.T); R['lines'] = [Polygon([(u - .0013, lo(u) + .007), (u + .0013, lo(u) + .007), (u + .0013 + .010, hi(u + .01) - .007), (u - .0013 + .010, hi(u + .01) - .007)]) for u in us]  # the fine slanting lines in the bright strip, one pitch
    return B, R, edges


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0053, bend=.130, turn=.10, rows='all', cells=(.105, .080)), dict(step=1.05, fine=.011, sag=.016, bend=.30, turn=.32, rows='few'), dict(step=1.2, fine=.019, sag=.032, bend=np.inf, rows='far')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    K = Sheets(S); b, r = S.body, S.ring; col = np.arange(b.P.shape[1]); flank = View(K, b, X, Y, lambda P: col[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.05); many = rows == 'all'; body, band = [], []
    for c, a, e, gap in ((5, 8, 17, (.45, .30)), (7, 8, 24, (.35, .30)))[:1 if rows == 'few' else 2] if not many else (): body.append((b.U[int(a * S.h):int(e * S.h):4, int(round(S.row(c)))], gap[rows == 'few']))  # from afar the points lie where the skin turns: under the windows and on the shoulder
    if not many: body.append((b.U[int(1 * S.h):int(6 * S.h):4, int(round(S.row(3)))], .35))
    body.append((b.U[19 * S.h, S.row(0):int(S.row(3)):-2], .10 if many else .35))  # the edge over the rear window
    if rows == 'far':
        body += [(flank(q), .45) for q in FLANK.rows(True)]; return dict(body=body, ring=band)
    for h in 'FR':
        for t in ((-.004, .004, .021, .030) if many else (.024,)): q = on_rim(h, 0, 180, RIM - t, 60); gap = .075 if many else .25; body.append((flank(q), gap))
    body += [(flank(q), .16 if many else .28) for q in FLANK.rows(False if many else 'near')]; see = dict(flank=(flank, body), front=(front, band))
    for c, view, u0, u1, gap in CREASES if many else CREASES[1:]: see_, into = see[view]; into += [(see_(q), gap if many else max(gap * 2, .30)) for q in c.rows(u0, u1, not many)]
    if not many:  # the same for the fold under the lamps in front and the crease of the shoulder, with few points
        x = np.linspace(.62, 3.40, 60); band += [(r.U[2:int(6.2 * S.h):3, k], .18) for k in (99, 155, 165)]; body += [(flank(np.stack([x, pl(SHOULDER, x) + d], 1)), .36) for d in (-.014, .008)]
    if many:  # on both sides of the sharp edges in front and behind
        band += [(r.U[2:int(6.2 * S.h):3, k], .06) for k in (155, 165)] + [(r.U[-2:-int(6.2 * S.h):-3, k], .06) for k in (91, 99, 155, 165)] + [(r.U[(COLUMNS - 2 + STATIONS + n) * S.h + d, a:b:4], .05) for n in (2, 3) for d in (-6, 6) for a, b in ((99, 156), (165, 222))]; body += [(b.U[k, 2:int(S.row(4.6)):3], .08) for k in (4, b.P.shape[0] - 5)] + [(b.U[int(20.1 * S.h):int(24.9 * S.h):3, int(S.row(3)) + k], .05) for k in (-6, 6)]
    if many: band += [(r.U[k, a:e:4], .045) for k in [(COLUMNS - 1 + STATIONS) * S.h + d for d in (-20, -8, 4, 18)] + [6 * S.h + d for d in (0, 16)] for a, e in ((3, 93), (100, 156), (165, 222))]  # the corners, where the side turns into the ends within a hand's width
    if many: body += [(b.U[k, S.row(0):int(S.row(3.2)):-4], .13) for k in (29, 40, 54)]  # where the hood rolls over to its front edge
    if many: body += [(b.U[int(s_ * S.h), S.row(0):int(S.row(3)):-2], .12) for s_ in (18.8, 19.1, 19.4, 19.75)]
    return dict(body=body, ring=band)


def wider(g, by):
    """a little larger all round, without new points: what lies behind an opening reaches past its edge"""
    return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def across(K, g, by):
    """the strip along the middle of the car as long as the opening g there: the frame round it and the glass in it have other points on that line, and slivers would be left between them"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < 1e-6]; return substring(m, min(at), max(at)).buffer(by, cap_style='flat') if at else Polygon()


def crisp(S, p, by=.0045, far=.004):
    """many panels end on a fold. There the slope is half that of the one face and half that of the other, and a panel would carry a dull smear along its edge: every point of the edge gets the slope the panel has a few millimetres inside"""
    P, F = p['P'], p['F']; e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); e, n = np.unique(e, axis=0, return_counts=True); k = np.unique(e[n == 1]); k = k[P[k, 2] > .002]
    if not len(k): return
    c = P[F].mean(1); to, many = np.zeros(P.shape), np.zeros(len(P)); [(np.add.at(to, F[:, i], unit(c - P[F[:, i]])), np.add.at(many, F[:, i], 1)) for i in range(3)]; q = P[k] + unit(to[k]) * by; best = np.full(len(k), np.inf); N = p['N'].copy()
    for chart in (S.body, S.ring): A, M = chart.at(chart.uv(q)); d = np.linalg.norm(A - q, axis=1); on = (d < best) & (d < far) & ((M * N[k]).sum(1) > .2); N[k[on]] = M[on]; best = np.where(on, d, best)
    p['N'] = N


def tiled(whole, regions):
    """made/cut.py tiled, but where a region only touches the edge of the whole along a line, that line is left out: the tool stops there"""
    from shapely import set_precision
    solid = lambda g: shapely.union_all([p for p in getattr(g, 'geoms', [g]) if isinstance(p, Polygon) and p.area > 0], grid_size=GRID); whole = set_precision(whole, GRID); out, used = {}, Polygon()
    for n, g in regions.items(): g = solid(shapely.intersection(biggest(set_precision(g, GRID)), whole, grid_size=GRID)); out[n] = biggest(solid(shapely.difference(g, used, grid_size=GRID))); used = solid(shapely.union(used, out[n], grid_size=GRID))
    for _ in range(4):
        rest = shapely.difference(whole, used, grid_size=GRID); left = [p for p in getattr(rest, 'geoms', [rest]) if isinstance(p, Polygon) and p.area > 0]
        if not left: break
        for p in left:
            n = max(out, key=lambda k: p.boundary.intersection(out[k].boundary.buffer(GRID)).length); out[n] = biggest(solid(shapely.union(out[n], p, grid_size=GRID)))
            if p.area > 2e-4: print(f'tiled: {p.area * 1e4:.1f} cm2 round ({p.centroid.x:.2f}, {p.centroid.y:.2f}) go to {n}')
        used = solid(shapely.union_all(list(out.values()), grid_size=GRID))
    return out


# every region that lies in the skin itself: { name: (its finish, what it moves with) }
BODY = dict(dloF=('', 'doorF'), dloR=('', 'doorR'), back=('', 'back'), shield=('', 'shield'), cowl=('trim', 'cowl'), gripF=('paint', 'doorF'), gripR=('paint', 'doorR'), hood=('paint', 'hood'), roof=('paint', 'roof'), wing=('trim', 'lid'), lid_top=('paint', 'lid'), lid_low=('paint', 'lid'),
            cladF=('clad', 'doorF'), cladR=('clad', 'doorR'), archRd=('clad', 'doorR'), stepF=('step', 'doorF'), stepR=('step', 'doorR'), footF=('clad', 'doorF'), footR=('clad', 'doorR'), skinF=('paint', 'doorF'), skinR=('paint', 'doorR'), archF=('clad', 'side'), stepL=('step', 'side'), footL=('clad', 'side'), archR=('clad', 'side'), sill=('clad', 'side'), fender=('paint', 'fender'), side=('paint', 'side'))
NOSE = dict(mouth=('', 'front'), head=('', 'front'), bar=('gloss', 'front'), stripF=('satin', 'front'), lip=('clad', 'front'), bow=('satin', 'front'), shade=('step', 'front'), field=('clad', 'front'), front=('paint', 'front'))
TAIL = dict(slot=('', 'rear'), tail_lid=('', 'lid'), tail=('', 'side'), strip_lid=('satin', 'lid'), strip_R=('satin', 'rear'), lid=('paint', 'lid'), field_R=('clad', 'rear'), shade_R=('step', 'rear'), bow_R=('satin', 'rear'), skirt=('clad', 'rear'), middle=('shadow', 'rear'), rear=('paint', 'rear'))
METAL = ('paint', 'clad')  # sheets that carry the drawn gaps and follow the slope of the skin


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (FLANK, arches, CHEEK), (FLANK, CHEEK))[level]  # the strip under the crease is a centimetre high: with the few points of the second level it only leaves blots
    K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, V['rows']); whole, near = level == 2, level == 0; rough = dict(void=8, dark=8, marker=2, glass=1.0, trim=2.0, gloss=1.6 if near else 2.5, step=2, satin=1.3, shadow=2); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

    def cut(role, chart, g, name, depth=0., seam=None, size=None, piece=None, own=0.):
        """own: this outline belongs to the part alone: it is thinned here"""
        if g.is_empty: return
        old, n = (K.sag, K.bend), len(K.parts); K.sag, K.bend = old[0] * rough.get(role, 1), V['bend'] if role in METAL else np.inf; g = g.simplify(own) if own else g
        K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name=name, follow=role in METAL, **(dict(seam=seam) if seam is not None else {}), **(dict(size=size) if size else {})); K.sag, K.bend = old
        if piece: K.parts[n:] = [dict(p, piece=piece) for p in K.parts[n:]]

    def wall(role, chart, g, floor, name, piece=None, top=0., stands=False):
        """the sides of a hollow, seen from inside it; stands: the sides of something that stands in a hollow, seen from outside it"""
        n, old = len(K.parts), (K.sag, K.edge_sag, K.turn); K.sag, K.edge_sag, K.turn = old[0] * 4, old[1] * 4, None; K.wall(role, chart, g, top, floor, name); K.sag, K.edge_sag, K.turn = old; K.parts[n:] = [dict(p, **(dict(N=-p['N'], F=p['F'][:, ::-1]) if stands else {}), **(dict(piece=piece) if piece else {})) for p in K.parts[n:]]

    def tile(role, chart, polys, name, depth, piece='lamp', size=None):
        """many small pieces of four corners each, laid flat: two triangles"""
        c = getattr(S, chart); Q = np.array([np.array(g.exterior.coords)[:4] for g in polys])
        if len(Q): P, N = c.at(Q.reshape(-1, 2)); P = P - N * depth; k = np.arange(len(Q))[:, None] * 4; F = np.concatenate([k + [0, 1, 2], k + [0, 2, 3]]); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); F = np.where(((f * N[F[:, 0]]).sum(1) < 0)[:, None], F[:, ::-1], F); K.parts.append(dict(role=role, P=P, N=N, F=F, name=name, **(dict(piece=piece) if piece else {}), **(dict(size=np.full(len(P), size)) if size else {})))

    # ---- the regions that lie in the skin itself, with points they agree on
    named = dict(dloF='dlo_F', dloR='dlo_R', gripF='grip_F', gripR='grip_R', cladF='clad_F', cladR='clad_R', archRd='archR_door', stepF='step_F', stepR='step_R', footF='foot_F', footR='foot_R', skinF='skin_F', skinR='skin_R', stepL='step_leg', footL='foot_leg')
    flat = dict(body=tiled(B['body'], {k: B[named.get(k, k)] for k in BODY if not (whole and k.startswith('grip'))}), ring=tiled(R['nose'], {k: R[k] for k in NOSE}) | tiled(R['tail_whole'], {k: R[k] for k in TAIL})); of = dict(body=BODY, ring=NOSE | TAIL); lines = {}; charts = (S.body, S.ring)
    if V.get('cells'):
        for c in charts: K.features[c.name] += [(q, 'cells') for q in cells(c, [g for n, g in flat[c.name].items() if of[c.name][n][0] in METAL], V['cells'][c is S.ring], V['sag'])]
    borders = {}; ends = [np.array([p for q in chains(flat[c.name], [LineString(pair[i]) for pair in edges.values()]) for p in (q[0], q[-1])]) for i, c in enumerate(charts)]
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
    b, r = flat['body'], flat['ring']; thin = V['fine']; nose_, tail_ = (unary_union([r[k] for k in names]) for names in (NOSE, TAIL))
    for chart, A in flat.items():
        if whole:
            for role in ('paint', 'clad', 'satin', 'step', 'trim', 'gloss', 'shadow'):  # (what has no finish here is laid on below)
                by = {}; [by.setdefault('rear' if name == 'lid' and chart == 'ring' else name if chart == 'ring' or role == 'trim' else 'side', []).append(A[n]) for n, (what, name) in of[chart].items() if what == role and n in A]; [cut('step' if role == 'shadow' else role, chart, unary_union(L), name) for name, L in by.items()]
            continue
        T = {n: v for n, v in of[chart].items() if n in A}; one = {('archF', 'footL'), ('fender', 'hood')}; metal = [n for n, v in T.items() if v[0] in METAL]; seams = [A[m].boundary & A[n].boundary for i, m in enumerate(metal) for n in metal[i + 1:] if (T[m][1] != T[n][1] or T[m][0] != T[n][0] or 'grip' in m) and (m, n) != ('lid_top', 'lid_low')]
        for n, e, k in lines[chart]: seams.append(LineString(k)) if n.startswith('seam') else None
        seams += [A[m].boundary & A[n].boundary for m, n in (('hood', 'cowl'), ('lid', 'tail'), ('rear', 'strip_lid')) if m in A]
        seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
        for n, (role, name) in T.items():
            if role in METAL: cut(role, chart, A[n], name, seam=seams)
            elif role and n not in ('cowl',): cut(role, chart, A[n], name)
    # ---- glass and what frames it
    if whole: cut('glass', 'body', b['dloF'] | b['dloR'], 'side'); cut('glass', 'body', b['shield'], 'shield'); cut('glass', 'body', b['back'], 'back')
    else:
        for n, g, p in (('doorF', b['dloF'], B['pane_F']), ('doorR', b['dloR'], B['pane_R'])): p = p.simplify(thin * 1.5); rubber = (p.buffer(SEAL, join_style='mitre') & g.buffer(-.001)).simplify(thin); cut('gloss', 'body', g - rubber, n); cut('seal', 'body', rubber - p, n); cut('glass', 'body', p, n, .005 * near); wall('seal', 'body', p, .040, n) if near else None
        for n, by, name in (('shield', .026, 'shield'), ('back', .040, 'back')): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B[n], by).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), name); cut('glass', 'body', clear, name); wall('gloss', 'body', clear, .042, name)
        cut('trim', 'body', b['cowl'], 'cowl', .010 * near)
        if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    out = (0, .008, .006)[level]
    # ---- ribs, openings, sensors
    if not whole:
        for h in 'FR': tile('void', 'body', B['ribs'][h], 'door' + h, -.0025 if near else -.004, None, .0052)
        tile('void', 'ring', R['ribs_F'], 'front', -.0025 if near else -.004, None, .0052); tile('marker', 'ring', R['ribs_R'][:3], 'rear', -.0025 if near else -.004, 'lamp', .0052); tile('void', 'ring', R['ribs_R'][3:], 'rear', -.0025 if near else -.004, None, .0052)
    if near:
        for n, name in (('mouth', 'front'), ('slot', 'rear')): cut('void', 'ring', wider(r[n], .003), name, .030); wall('trim', 'ring', r[n], .030, name)
    else: cut('void', 'ring', r['mouth'], 'front'); cut('void', 'ring', r['slot'], 'rear')
    # ---- the lamps in front: a hollow behind one clear cover, two squares of light in it
    over, rim = (.0010, .0045) if near else (-.006, 0)
    if near: cut('housing', 'ring', wider(r['head'], .004) & nose_, 'front', .034, piece='lamp', own=.003); wall('dark', 'ring', r['head'].simplify(.002), .034, 'front', 'lamp'); cut('slate', 'ring', wider(r['head'], .001) & nose_ & side_of(np.array([S.ring.uv(np.array([p])) [0] for p in ((-.640, .735, .690), (-.470, .735, .850))]), [0, -1]), 'front', .026, piece='lamp', own=.002)
    else: cut('housing', 'ring', r['head'], 'front', piece='lamp')
    if near: K.cover('ring', r['head'].simplify(thin), 'front', over, rim)
    for role, k, at in (('light_drl', 'drl_in', .008), ('light_drl', 'drl_out', .008), ('light_front_L', 'wink', .009), ('light_high', 'eye_in', .024), ('light_low', 'eye_out', .024)):
        cut(role, 'ring', R[k], 'front', at if near else -out, piece='lamp', own=thin * (.6 if near else 1))
        if near and k[0] == 'd': wall('silver', 'ring', R[k].simplify(thin * .6), at + .014, 'front', 'lamp', top=at, stands=True)
    if near: tile('light_drl', 'ring', R['lines'], 'front', -.0020, 'lamp', .0026)
    cut('step', 'ring', R['notch_F'], 'front', -.0014 if near else -out - .002, own=thin * .5); cut('step', 'ring', R['notch_R'], 'lid' if not whole else 'rear', -.0014 if near else -out - .002, own=thin * .5)
    # ---- behind: cells of light on a black band
    for h, name in (('tail', 'side'), ('tail_lid', 'lid')):
        cut('gloss', 'ring', r[h], name, piece='lamp')
        for c, role in (('red', 'light_tail'), ('grey', 'pixel'), ('wink', 'light_rear_L'), ('white', 'light_reverse')):
            if near: tile(role, 'ring', [g for g, w in R['cells'][c] if w == h], name, -.0025)
            elif (c, h) in R['blocks']: cut(role, 'ring', R['blocks'][c, h], name, -out if whole else -.004, piece='lamp', own=.002)
        if not whole: cut('light_stop', 'ring', R['thread'][h], name, -.0025 if near else -.004, piece='lamp', own=thin, size=.0032)
    twin = [S.ring.at(np.array(q[1], float))[0] for q in borders.values()], [S.body.at(np.array(q[0], float))[0] for q in borders.values()]; twin = [np.concatenate(q) for q in twin]; near_ = cKDTree(twin[0])
    for p in K.parts:  # what lies on a line between the charts is the same place on both: where the paper of one is stretched its places are up to 2 mm off between two of its lines, and that is a hole
        off, k = near_.query(p['P']); on = off < 1e-6
        if on.any(): p['P'] = p['P'].copy(); p['P'][on] = twin[1][k[on]]
    for p in K.parts:
        if p['role'] in ('paint', 'clad', 'satin', 'step'): crisp(S, p, *((.0045, .004) if near else (.012, .020)))
    for p in K.parts:  # what reaches the middle of the car ends there exactly, square to it: a hair more or less shows as a line down the glass and the paint
        on = np.abs(p['P'][:, 2]) < 4e-4
        if on.any(): p['P'], p['N'] = p['P'].copy(), p['N'].copy(); p['P'][on, 2] = 0; p['N'][on, 2] = 0; p['N'][on] = unit(p['N'][on] + 1e-12)
    return K


if __name__ == '__main__':  # python panels.py <picture.png>: the regions as a drawing, to see that they fit together
    import sys
    import shape
    from PIL import Image, ImageDraw
    S = shape.surface(); S.body.relief = S.ring.relief = RELIEF; print(S.look()); B, R, _ = outlines(S); im = Image.new('RGB', (2700, 1900), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4); skip = ('body', 'wheels', 'nose', 'tail_whole', 'lidpart', 'ribs', 'ribs_F', 'ribs_R', 'cells', 'blocks', 'thread', 'lines', 'gate', 'doorF', 'doorR', 'lampF')
    for A, oy, ox, k in ((B, 900, 460, 520), (R, 1560, 60, 760)):
        put = lambda g, col=None: d.polygon([(ox + x * k - 2600 * (A is R and g.centroid.x > 2.5), oy - y * k) for x, y in g.exterior.coords], fill=col, outline='black')
        for n, g in A.items():
            if n in skip: continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: put(p, col); q = p.representative_point(); d.text((ox + q.x * k - 2600 * (A is R and g.centroid.x > 2.5), oy - q.y * k), n, fill='black')
            print(n, g.geom_type, round(g.area, 4), g.is_valid, end=' | ')
        if A is R: [put(g, dict(red='red', grey='gray', wink='orange', white='white')[c]) for c, L in A['cells'].items() for g, _ in L]; [put(g) for q in ('ribs_F', 'ribs_R', 'lines') for g in A[q]]; [put(g) for g in A['thread'].values()]
        else: [put(g) for L in A['ribs'].values() for g in L]
    im.save(sys.argv[1])
