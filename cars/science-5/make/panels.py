"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places seen from above (x, z), from the side (x, y), from in front (z, y) or in space (x, y, z), and laid on the two charts of the skin.
The places in space were read from photographs: a line through each point of the photograph, to where it meets this skin (notes.md). To alter the car by hand move them: each line says what it is."""
import numpy as np
from shape import COLUMNS, HUB, STATIONS, SIDE  # noqa: F401  first: it knows where made/ is
import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from sheet import Sheets, even, parts_of, soft
from scipy.special import comb
from surface import smooth, unit
from cut import GRID, Cut, Kept, View, X, Y, Z, agreed, along, biggest, cells, chains, curve, mirrored, picked, ring, side_of, straight, tiled

ARCH = .385  # radius of the openings for the wheels
SEAL = .010  # how broad the dull black rubber is between the glass of a side window and the black frame round it
GRIP = {'F': (1.490, .871, .040), 'R': (2.512, .903, .045)}  # the handles: x, y, how they lean


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """the metal rises softly to the edge of each wheel opening, over 8 cm"""
    out = np.zeros(P.shape[:-1])
    for h in 'FR':
        d = P[..., :2] - HUB[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH
        out += .0040 * smooth((.112 - far) / .084) * smooth((far + .08) / .02) * smooth((P[..., 1] - .235) / .10)
    return out * smooth((P[..., 2] - .60) / .12)


def bowls(P, N):
    """what the hand goes into behind the handles"""
    out = np.zeros(P.shape[:-1])
    for x, y, lean in GRIP.values(): u, v = P[..., 0] - x, P[..., 1] - y - (P[..., 0] - x) * lean; out -= .017 * smooth((1 - np.sqrt((u / .096) ** 2 + (v / .050) ** 2)) / .60)
    return out * smooth((P[..., 2] - .6) / .1)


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


FOLD = Crease([(.46, .352), (.90, .371), (1.65, .390), (2.12, .408), (2.42, .428)], (0, 1), crest(.0085, .050, .130, .006), lambda x, y, z: smooth((x - .50) / .45) * smooth((2.46 - x) / .30) * smooth((z - .6) / .1))  # the edge low on the doors: over it the side runs out to it, under it the side turns in
hood_ = lambda x, y, z: smooth((y - .70) / .04) * smooth((x + .905) / .05) * smooth((.32 - x) / .16)
BONNET = Crease([(-.90, .125), (-.81, .168), (-.70, .205), (-.50, .240), (-.20, .272), (.10, .292), (.32, .300)], (0, 2), step(.0060, .026, .006), hood_, -1), Crease([(-.80, .500), (-.60, .580), (-.35, .640), (0., .675), (.32, .680)], (0, 2), step(.0040, .034, .009), lambda x, y, z: hood_(x, y, z) * smooth((x + .80) / .25), -1)  # the two lines on each half of the hood, from the notch over the grille and from the lamp to the windscreen: its middle lies higher
SHELF = Crease([(.25, .619), (.45, .617), (.58, .615), (.72, .606), (.80, .590)], (2, 1), [(-.004, 0), (.004, -.60), (.012, -.60), (.022, -.075), (.115, 0)], lambda x, y, z: (x > 3.3) * smooth((.805 - z) / .02) * smooth((y - .24) / .36), -1)  # the ledge across the rear bumper that runs out between the two gills: under it the bumper lies deeper and falls away for a hand's breadth, so that the light runs on over it without turning back
BLADE = Crease([(.44, .300), (.50, .385), (.54, .400), (.642, .412), (.70, .415)], (2, 1), step(.0060, .018, .005), lambda x, y, z: (x < -.36) * smooth((z - .43) / .05) * smooth((.70 - z) / .04) * smooth((y - .20) / .06), -1)  # the lower corner of the front bumper stands out under the black line that joins the openings
CREASES = [(FOLD, 'flank', .56, 2.42, .20), (BONNET[0], 'top', -.84, .26, .12), (BONNET[1], 'top', -.74, .26, .12), (SHELF, 'back', .003, .78, .08), (BLADE, 'front', .47, .68, .05)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (flare, bowls, *(c[0] for c in CREASES))

# ---- the outlines
GRILLE = [(-.922, .613, .002), (-.921, .613, .100), (-.920, .613, .205), (-.921, .596, .223), (-.918, .579, .243), (-.905, .569, .337), (-.884, .560, .406), (-.861, .555, .458), (-.832, .558, .507), (-.797, .566, .554), (-.729, .585, .629), (-.659, .606, .700), (-.627, .618, .734), (-.662, .652, .688)]  # the foot of the grille from the middle to its tip; its top is the edge of the hood and the foot of the lamp
LAMP = [(-.845, .697, .469), (-.835, .673, .477), (-.819, .647, .485), (-.807, .630, .500), (-.796, .621, .521), (-.772, .621, .553), (-.716, .632, .621), (-.666, .643, .678), (-.613, .654, .738), (-.562, .661, .791), (-.533, .659, .811), (-.507, .652, .826), (-.474, .643, .841), (-.455, .641, .850), (-.390, .654, .871), (-.442, .692, .852), (-.476, .725, .823), (-.474, .734, .809), (-.457, .745, .806), (-.403, .766, .810), (-.311, .792, .813), (-.246, .808, .817), (-.216, .820, .815), (-.199, .8345, .8055)]  # the lamp: down its inner end, along its foot, round the V in the fender up to its tip; its top is the edge of the hood
DAY = [(-.790, .628, .527), (-.736, .637, .595), (-.666, .650, .678), (-.613, .660, .737), (-.558, .668, .794), (-.516, .662, .821), (-.469, .652, .844), (-.425, .661, .860), (-.476, .697, .838), (-.505, .726, .803), (-.503, .737, .791), (-.490, .747, .789), (-.460, .760, .792), (-.367, .786, .799), (-.271, .810, .807), (-.228, .826, .813), (-.244, .827, .800), (-.386, .793, .781), (-.482, .765, .771), (-.522, .740, .777), (-.528, .725, .784), (-.516, .706, .810), (-.468, .674, .844), (-.518, .673, .820), (-.558, .678, .794), (-.612, .670, .737), (-.665, .661, .678), (-.736, .648, .595), (-.792, .637, .521)]  # the day light: one band along the foot of the lamp, round its outer end and up into the fender
CUPS = dict(cup0=[(.566, .664), (.596, .664), (.641, .709)], cup1=[(.626, .670), (.656, .671), (.689, .711)], cup2=[(.687, .677), (.715, .678), (.739, .712)], cup3=[(.746, .686), (.779, .686), (.794, .705)])  # the bright hook under each of the four lights (z, y of its middle)
FOG = [(-.778, .420, .675), (-.683, .494, .743), (-.581, .553, .797), (-.565, .497, .814), (-.534, .423, .827), (-.520, .381, .835), (-.525, .354, .838), (-.555, .335, .829), (-.623, .315, .799), (-.690, .321, .755), (-.731, .335, .722), (-.760, .369, .695), (-.781, .398, .674)]  # the opening at the corner of the bumper
UNIT_UP = [(-.751, .427, .700), (-.679, .467, .751), (-.585, .492, .804), (-.562, .485, .816), (-.560, .454, .816), (-.666, .430, .760), (-.733, .416, .715)]  # in it two clear lights, one over the other
UNIT_LOW = [(-.755, .392, .698), (-.666, .424, .760), (-.575, .437, .809), (-.577, .416, .808), (-.660, .402, .765), (-.745, .385, .707)]
NET = [(.002, .441), (.242, .436), (.438, .428), (.539, .403), (.487, .366), (.440, .305), (.400, .254), (.353, .246), (.203, .243), (.002, .243)]  # the lower opening of the front bumper (z, y)
STRIP = [(-.876, .405, .530), (-.840, .413, .600), (-.762, .424, .690), (-.762, .404, .692), (-.853, .392, .584), (-.888, .375, .505)]  # the black line from it to the corner
CHIN = [(-.939, .244, .002), (-.942, .244, .203), (-.933, .247, .353), (-.927, .251, .400), (-.922, .245, .423), (-.910, .224, .450), (-.865, .214, .554), (-.780, .207, .660), (-.688, .202, .750), (-.580, .199, .830), (-.420, .196, .885)]  # upper edge of the black lip
GAP_F = [(-.440, .686, .850), (-.392, .654, .871), (-.348, .624, .885), (-.303, .591, .897), (-.262, .562, .905)]  # the gap between fender and bumper, from the end of the lamp to the wheel
SEAM = {'F': [(-.207, .800), (-.225, .730), (-.262, .650), (-.303, .591), (-.292, .560), (-.270, .530)], 'R': [(3.440, .870), (3.370, .795), (3.260, .715), (3.170, .665), (3.100, .632), (3.060, .610), (3.000, .580)]}  # where the two charts of the skin meet (x, y): no line of the real car, the paint runs on over it
TAIL = [(3.868, .958, .002), (3.862, .959, .253), (3.826, .957, .437), (3.744, .950, .592), (3.660, .950, .684), (3.609, .965, .730), (3.575, .950, .755), (3.571, .908, .756), (3.563, .888, .761), (3.561, .866, .769), (3.571, .848, .769), (3.607, .825, .759), (3.648, .805, .741), (3.683, .791, .719), (3.697, .790, .705), (3.729, .809, .651), (3.768, .833, .565), (3.788, .849, .513), (3.820, .870, .428), (3.847, .885, .329), (3.855, .889, .281), (3.864, .890, .103), (3.864, .890, .002)]  # the lamp behind, from the middle along its top, round its outer end and along its foot back to the middle
LID = [(3.640, .950, .706), (3.660, .950, .684), (3.744, .950, .592), (3.767, .930, .560), (3.764, .897, .570), (3.764, .860, .570), (3.769, .833, .564), (3.783, .796, .532), (3.800, .758, .499), (3.838, .690, .466), (3.852, .675, .440), (3.871, .672, .360), (3.885, .671, .220), (3.900, .670, .002)]  # the gap round the lid of the boot: over the lamp, down through it, and across
RED = [(3.590, .911, .742), (3.642, .909, .704), (3.649, .900, .701), (3.632, .837, .738), (3.619, .836, .746), (3.581, .863, .759), (3.580, .874, .757)]  # the red block at the outer end
VEE = [(3.654, .902, .696), (3.672, .902, .680), (3.655, .846, .716), (3.664, .841, .711), (3.703, .905, .648), (3.756, .920, .578), (3.755, .910, .579), (3.714, .899, .637), (3.671, .820, .714), (3.641, .824, .736)]  # the bent band inside of it
BAR = [(3.764, .924, .565), (3.829, .933, .431), (3.863, .937, .254), (3.870, .935, .002), (3.870, .923, .002), (3.863, .925, .254), (3.829, .921, .430), (3.764, .911, .565)]  # the thin line across the lid
TURN = [(3.701, .812, .689), (3.704, .843, .668), (3.718, .868, .641), (3.732, .876, .619), (3.751, .877, .591), (3.756, .847, .587)]  # the clear windows: the indicator on the body, the reversing light on the lid
BACK = [(3.786, .887, .526), (3.795, .892, .508), (3.832, .900, .410), (3.834, .895, .402), (3.821, .882, .433), (3.788, .866, .518)]
GILL_UP = [(3.592, .591, .803), (3.623, .652, .785), (3.645, .681, .772), (3.666, .687, .758), (3.667, .671, .758), (3.657, .633, .769), (3.643, .614, .778)]  # the two black openings at the corner of the rear bumper
GILL_LOW = [(3.511, .430, .825), (3.576, .563, .809), (3.586, .572, .805), (3.626, .571, .786), (3.639, .561, .780), (3.636, .530, .781), (3.615, .494, .790), (3.577, .464, .805)]
MARK = [(3.796, .506, .675), (3.825, .506, .643), (3.876, .518, .553), (3.928, .531, .355), (3.931, .548, .338), (3.917, .553, .403), (3.873, .550, .551), (3.832, .527, .631)]  # the reflector
APRON = [(3.255, .215, .858), (3.315, .256, .852), (3.477, .343, .828), (3.653, .441, .771), (3.741, .440, .721), (3.809, .436, .663), (3.841, .436, .624), (3.890, .446, .526), (3.922, .448, .373), (3.925, .425, .310), (3.935, .428, .257), (3.948, .431, .002)]  # upper edge of the black lower part
PIPE = [(3.735, .334, .710), (3.811, .391, .655), (3.854, .400, .600), (3.903, .407, .460), (3.901, .396, .462), (3.877, .344, .514), (3.866, .339, .547), (3.775, .333, .677)]  # the bright frame that looks like the end of an exhaust, and the dark within it
PIPE_IN = [(3.786, .342, .672), (3.824, .380, .640), (3.857, .388, .591), (3.894, .394, .484), (3.875, .354, .528), (3.866, .349, .553)]
LINE = [(3.701, .317, .730), (3.739, .306, .701), (3.874, .322, .502), (3.888, .330, .420), (3.922, .383, .302), (3.937, .388, .002)]  # the bright line below it that runs on across the middle
GAP_R = [(3.060, .612, .900), (3.100, .632, .898), (3.200, .658, .890), (3.283, .680, .884), (3.450, .730, .844), (3.546, .755, .810), (3.580, .781, .789), (3.602, .825, .761)]  # the gap between the rear bumper and the side, from the wheel to the lamp


def bend(q, n=60, most=4):
    """one long curve (a Bezier with at most `most` + 1 handles) that comes closest to places read from a photograph, from the first to the last: it does not go through each, for they shake by some millimetres and the edge of a pressed sheet does not"""
    q = np.asarray(q, float); d = min(most, len(q) - 1); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = t / t[-1]; B = lambda t: np.stack([comb(d, k) * t ** k * (1 - t) ** (d - k) for k in range(d + 1)], 1); fine = np.linspace(0, 1, 400)
    for _ in range(12):
        A = B(t); C = np.vstack([q[:1], np.zeros((d - 1, q.shape[1])), q[-1:]]); stiff = np.diff(np.eye(d + 1), 3, axis=0) * .02 if d > 2 else np.zeros((0, d + 1)); M = np.vstack([A, stiff]); C[1:-1] = np.linalg.lstsq(M[:, 1:-1], np.vstack([q, np.zeros((len(stiff), q.shape[1]))]) - M[:, [0, -1]] @ C[[0, -1]], rcond=None)[0] if d > 1 else C[1:-1]
        P = B(fine) @ C; t = np.r_[0, np.sort(fine[np.linalg.norm(P[None] - q[:, None], axis=2).argmin(1)][1:-1]), 1]
    return B(np.linspace(0, 1, n)) @ C


def sides(q, corners, closed=False):
    """an outline of few sides: between two corners it is one curve. corners: which of the places are corners"""
    q = np.asarray(q, float); corners = list(corners); q, corners = (np.vstack([q, q[:1]]), corners + [len(q)]) if closed else (q, corners); out = [bend(q[a:b + 1], max(2, int(np.linalg.norm(np.diff(q[a:b + 1], axis=0), axis=1).sum() / .012) + 2), 4 if b - a > 5 else 3) if b - a > 1 else q[a:b + 1] for a, b in zip(corners, corners[1:])]; return np.vstack([o[:-1] for o in out] + ([] if closed else [out[-1][-1:]]))


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.30)); lay = lambda q: r.uv(np.array(q, float)); fine = lambda q, by=.006: lay(even3(q, by))
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, rear window, lid
    hood_side = top(bend([(-.198, .8045), (-.13, .8015), (-.067, .799), (.08, .797), (.24, .791), (.33, .787), (.42, .780)])); hood_rear = top(curve([(.315, .002), (.325, .2), (.352, .389), (.390, .53), (.432, .63), (.455, .685), (.449, .722), (.410, .756), (.352, .790), (.31, .83)]))
    low = top(bend([(.375, .002), (.385, .2), (.412, .389), (.447, .53), (.482, .64), (.51, .72)])); edge = top(bend([(.38, .715), (.500, .698), (.60, .687), (.70, .673), (.80, .655), (.95, .625), (1.09, .598), (1.212, .574), (1.32, .552)]))
    high = top(bend([(1.030, .002), (1.045, .2), (1.095, .37), (1.155, .48), (1.215, .574), (1.25, .64)])); rail = top(bend([(1.12, .588), (1.212, .574), (1.41, .569), (1.66, .563), (1.98, .551), (2.33, .536), (2.56, .526), (2.76, .517), (2.86, .512)]))
    roof_end = top(bend([(2.605, .002), (2.625, .2), (2.680, .40), (2.760, .517), (2.80, .58)])); glass_side = top(bend([(2.70, .502), (2.762, .517), (2.88, .549), (2.993, .573), (3.17, .577), (3.30, .577), (3.42, .583), (3.52, .588)])); glass_end = top(bend([(3.642, .002), (3.635, .15), (3.614, .303), (3.553, .475), (3.485, .55), (3.415, .588), (3.35, .615)])); lid_side = top(bend([(3.38, .555), (3.431, .606), (3.459, .640), (3.526, .673), (3.589, .698), (3.623, .720), (3.66, .75)]))
    tip = b.U[0, S.row(7)]; hood_side = np.vstack([tip - [1, 0], tip, hood_side[hood_side[:, 0] > tip[0] + .02]]); lid_side = np.vstack([lid_side, lid_side[-1:] + [1.0, -1.6]])  # the side of the hood starts at the tip of the lamp, that of the lid ends on the rear lamp: beyond them the edge of the chart is the edge of the panel
    B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .028); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1) - B['hood'])
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(roof_end, ahead) & side_of(rail, up)); B['back'] = rounded(b, biggest(DB & side_of(roof_end, behind) & side_of(glass_side, up) & side_of(glass_end, ahead)), .020); B['lid'] = biggest(DB & side_of(glass_end, behind) & side_of(lid_side, up))
    # ---- the side: windows, doors, sill, wheels
    over = [(2.837, 1.160), (2.770, 1.196), (2.704, 1.224), (2.570, 1.279), (2.459, 1.315), (2.340, 1.338), (2.226, 1.351), (2.0, 1.363), (1.774, 1.366), (1.587, 1.359), (1.460, 1.349), (1.330, 1.329), (1.180, 1.279), (1.080, 1.226), (.970, 1.158), (.820, 1.064), (.690, .990)]  # upper edge of the windows, from the rear to the front
    window = np.vstack([bend([(.590, .951), (.80, .963), (1.016, .975), (1.501, .998), (1.706, 1.010), (2.219, 1.030), (2.673, 1.036), (2.870, 1.041)]), [(2.922, 1.052), (2.915, 1.092)], bend(over, 160, 5)])
    B['dlo'] = soft(Polygon(flank(window)).buffer(0), .006); B['clear'] = B['dlo'].buffer(-.0165); line = lambda *q: flank(bend(q, 24))
    bright = np.vstack([bend([(.572, .955), (.700, 1.016), (.820, 1.088), (.964, 1.179), (1.070, 1.246), (1.170, 1.299), (1.316, 1.349), (1.450, 1.370), (1.584, 1.380), (1.773, 1.386), (2.0, 1.383), (2.228, 1.371), (2.463, 1.336), (2.598, 1.299), (2.822, 1.241), (2.993, 1.194), (3.171, 1.144), (3.303, 1.111), (3.445, 1.080)], 120, 6), bend([(3.450, 1.064), (3.335, 1.081), (3.221, 1.099), (3.047, 1.131), (2.903, 1.156), (2.837, 1.171), (2.770, 1.193), (2.704, 1.219)], 60)[:-1], bend(over, 100, 5)[14:] - [0, .012], [(.60, .957)]]); B['bright'] = biggest(biggest(Polygon(flank(bright)).buffer(0)) & DB - B['dlo'] - unary_union([B[k] for k in ('shield', 'cowl', 'roof', 'back', 'lid')]))  # the bright strip over the windows that runs on beside the rear glass to the lid
    sail, post0, post1, bar0, bar1 = line((.800, .92), (.905, 1.23)), line((1.618, .95), (1.655, 1.12), (1.735, 1.40)), line((1.795, .95), (1.808, 1.12), (1.832, 1.40)), line((2.500, .98), (2.515, 1.12), (2.440, 1.36)), line((2.712, .98), (2.625, 1.17), (2.500, 1.35))
    B['pane_F'], B['pane_R'], B['pane_Q'] = (biggest(B['clear'] & side_of(p, behind) & side_of(q, ahead)) if q is not None else biggest(B['clear'] & side_of(p, behind)) for p, q in ((sail, post0), (post1, bar0), (bar1, None)))
    gap = flank(bend([(.566, .215), (.545, .308), (.524, .418), (.505, .588), (.503, .690), (.508, .782), (.530, .876), (.553, .920), (.580, .960), (.60, 1.0)])); close = flank(bend([(1.663, .22), (1.665, .313), (1.655, .397), (1.648, .589), (1.656, .827), (1.677, .945), (1.713, 1.020), (1.751, 1.226), (1.785, 1.376), (1.80, 1.43)], 60, 6)); last = flank(bend([(2.10, .235), (2.215, .320), (2.304, .392), (2.445, .535), (2.630, .748), (2.708, .860), (2.725, .925), (2.708, .980), (2.655, 1.060), (2.570, 1.190), (2.480, 1.322), (2.430, 1.395)], 60, 7)); foot = flank(even3([(.25, .276), (.57, .284), (1.26, .299), (1.90, .312), (2.215, .320), (2.60, .332)], .04))
    sill_line = flank(bend([(.40, .955), (.60, .968), (1.0, .985), (1.7, 1.020), (2.2, 1.040), (2.9, 1.050)])); glazed = unary_union([B['dlo'], B['bright']]).buffer(.0015); lower = biggest(side_of(gap, behind) & side_of(last, ahead) & side_of(foot, up) - side_of(sill_line, up)); doors = biggest((soft(lower, .010) | (glazed & side_of(last, ahead))) & DB); B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind))
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the two charts part. The same line on both
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {'F': np.vstack([P0, bend(SEAM['F'])]), 'R': np.vstack([P1, bend(SEAM['R'])])}; ends = {}; row = S.row(7)
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; rest = lambda names: body - unary_union([B[k] for k in names]); bonnets = ('hood', 'cowl', 'shield', 'roof', 'back', 'lid', 'bright')
    wedge = Polygon(flank(even3([(2.18, .25), (2.215, .322), (2.29, .368), (2.345, .418), (2.46, .428), (2.62, .432), (2.62, .25)], .03))).buffer(0); B['sill'] = biggest(rest(('doorF', 'doorR')) & (side_of(foot, down) | wedge))
    fend = np.vstack([gap[b.at(gap)[0][:, 1] < .925], top(bend([(.550, .792), (.505, .784), (.450, .772), (.400, .762), (.36, .755)], 16))]); B['fender'] = biggest(side_of(fend, ahead, .3) & rest(bonnets) - B['sill'])
    B['side'] = biggest(rest((*bonnets, 'dlo', 'doorF', 'doorR', 'fender', 'sill'))); B['body'] = body; B['wheels'] = wheels; B['rail'] = biggest(body - unary_union([B[k] for k in (*bonnets, 'dlo', 'doorF', 'doorR', 'fender', 'sill', 'side')]).buffer(2e-5))  # the pillar beside the windscreen and the edge of the roof over the doors, one with the side
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); nose_, tail_ = R['nose'], R['tail_whole']; poly = lambda q, by=0.: soft(Polygon(fine([*q, q[0]])[:-1]).buffer(0), by); below = lambda u, by=.1: Polygon(np.vstack([u[:1] - [by, 0], u, u[-1:] + [by, 0], u[-1:] + [by, -2], u[:1] - [by, 2]])).buffer(0)
    u = fine(sides(LAMP, (0, 4, 12, 14, 17, 22, 23))); R['head'] = biggest(Polygon(np.vstack([u, u[-1:] + [.06, .4], u[:1] + [0, .4]])).buffer(0) & nose_); u = fine(sides(GRILLE, (0, 2, 4, 12, 13))); R['grille'] = biggest(soft(Polygon(np.vstack([u[:1] - [.1, 0], u, u[-1:] + [-.02, .4], u[:1] + [-.1, .4]])).buffer(0), .003) & nose_ - R['head'])
    R['corner_F'] = poly(sides(FOG, (0, 2, 6, 8), True), .012); R['net'] = biggest(soft(Polygon(mirrored(front, r, dense(sides(NET, (0, 3, 4, 6, 9))))).buffer(0), .005) & nose_); R['strip'] = biggest(poly(STRIP) - R['net'] - R['corner_F']); R['chin'] = biggest(below(fine(sides(CHIN, (0, 3, 10)))) & nose_ - R['net']); held = unary_union([R[k] for k in ('grille', 'head', 'corner_F', 'net', 'strip', 'chin')])
    R['cheek'] = biggest(side_of(fine(sides(GAP_F, (0, 4))), up, .12) & nose_ - held); R['front'] = biggest(nose_ - held - R['cheek'])  # cheek: the fore part of the fender, round the end of the lamp
    R['day'] = biggest(poly(sides(DAY, (0, 6, 7, 9, 11, 15, 16, 18, 20, 22), True)) & R['head'].buffer(-.002)); R['unit_up'], R['unit_low'] = poly(UNIT_UP, .002), poly(UNIT_LOW, .002)
    for k, q in CUPS.items(): R[k] = biggest(LineString(front(np.array(q))).buffer(.0020, cap_style='flat', join_style='mitre') & R['head'].buffer(-.004) - R['day'].buffer(.002))
    g = fine(sides(LID, (0, 1, 2, 3, 7, 10, 11, 14))); lid = tail_ & Polygon(np.vstack([g[:1] + [0, .4], g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0); R['lidpart'] = lid; u = fine(sides(TAIL, (0, 3, 4, 6, 9, 14, 22))); lamp = biggest(soft(Polygon(np.vstack([u, u[-1:] + [.1, 0], u[:1] + [.1, 0]])).buffer(0), .004) & tail_); R['tail'], R['tail_lid'] = biggest(lamp - lid), biggest(lamp & lid)
    u = fine(sides(APRON, (0, 3, 8, 9, 11))); R['apron'] = biggest(tail_ & Polygon(np.vstack([u, u[-1:] + [.1, 0], [[u[-1][0] + .1, -2]], [[u[0][0], -2]]])).buffer(0)); R['gill_up'], R['gill_low'], R['mark'] = poly(GILL_UP, .004), poly(GILL_LOW, .004), poly(sides(MARK, (0, 3, 4), True), .002)
    u = fine(sides(LINE, (0, 3, 4, 5))); R['pipe'] = biggest(poly(PIPE, .002) & R['apron']); R['pipe_in'] = biggest(poly(PIPE_IN, .002) & R['pipe'].buffer(-.002)); R['line'] = biggest(LineString(np.vstack([u, u[-1:] + [.05, 0]])).buffer(.0050, cap_style='flat', join_style='mitre') & R['apron'] - R['pipe'].buffer(.003))
    both = sorted(parts_of(lid - lamp), key=lambda g: -g.area); R['lid'], R['lip'] = both[0], both[1]  # under the lamp, and over it the edge of the lid
    R['shoulder'] = biggest(side_of(fine(sides(GAP_R, (0, 8))), up, .01) & tail_ - lid - lamp); R['rear'] = biggest(tail_ - lid - lamp - R['shoulder'] - unary_union([R[k] for k in ('apron', 'gill_up', 'gill_low', 'mark')]))
    for k, q, on in (('red', RED, 'tail'), ('vee', VEE, 'tail'), ('turn', TURN, 'tail'), ('backing', BACK, 'tail_lid')): R[k] = biggest(poly(q, .0015) & R[on].buffer(-.003))
    u = fine(BAR); R['bar'] = biggest(poly(BAR) & R['tail_lid'].buffer(-.002)); R['bar'] = biggest((R['bar'] | Polygon(np.vstack([fine(BAR[3:5]), fine(BAR[3:5])[::-1] + [.05, 0]])).buffer(1e-4)) & R['tail_lid'])
    R['vee'] = biggest(R['vee'] - R['red'].buffer(.003)); R['turn'] = biggest(R['turn'] - R['vee'].buffer(.003)); return B, R, edges


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


even3 = dense


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0031, bend=.062, turn=.10, rows='all', cells=(.043, .031)), dict(step=.8, fine=.006, sag=.012, bend=.22, turn=.26, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    if not rows: back = View(Sheets(S), S.ring, Z, Y, lambda P: P[..., 0] > 3.45); return dict(ring=[(back(np.stack([np.linspace(0, .56, 41), np.full(41, y)], 1)), .28) for y in (1.03, .79, .69, .64)])  # the back of the car stays upright under the edge of the lid
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(5.2))); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.30); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.45); many = rows == 'all'; body, band = [], []
    for h in 'FR':
        for k in ((.028, .056, .084, .112) if many else (.070,)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .075 if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    see = dict(flank=(flank, body), top=(top, body), front=(front, band), back=(back, band))
    for c, view, u0, u1, gap in CREASES:
        if not many and c not in (FOLD, BONNET[0], SHELF): continue
        see_, into = see[view]; swap = c.axes in ((1, 2),)  # the view of the front and the back wants (z, y)
        into += [(see_(q[:, ::-1] if swap else q), gap if many else gap * 3) for q in c.rows(u0, u1, not many)]
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1.02, .72, .40): t = np.linspace(0, 2 * np.pi, 41); u, v = .096 * k * np.cos(t), .050 * k * np.sin(t); body.append((flank(np.stack([gx + u, gy + v + u * lean], 1)), .036 if k > .5 else .05))
        z = np.linspace(.03, .74, 40); band += [(back(np.stack([z, 0 * z + y], 1)), .13) for y in (.80, .76, .72, .70, .680, .665, .650, .640, .628, 1.02)]
    if many:
        for c, into in ((b, body), (r, band)):  # the metal turns within two centimetres over the edge of the lid: rows of points along it on both sides
            for o in (3, 8): into.append((b.U[-1 - o, S.row(7) + 12:].copy() if c is b else r.U[(COLUMNS + STATIONS - 2) * S.h + 12:, -1 - o].copy(), .07))
    if not many: body.append((b.U[S.h * 8:S.h * 17, S.row(5)], .6))
    return dict(body=body, ring=band)


def wider(g, by):
    """a little larger all round, without new points: what lies behind an opening reaches past its edge"""
    return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def across(K, g, by):
    """the strip along the middle of the car as long as the opening g there: the frame round it and the glass in it have other points on that line, and slivers would be left between them"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < 1e-6]; return substring(m, min(at), max(at)).buffer(by, cap_style='flat') if at else Polygon()


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (flare, FOLD, BONNET[0], SHELF), (flare,))[level]
    K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, V['rows']); whole, near = level == 2, level == 0; rough = dict(void=8, dark=8, marker=2, glass=1., trim=2.5, gloss=2.5); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

    def cut(role, chart, g, name, depth=0., seam=None, size=None, piece=None, own=0.):
        """own: this outline belongs to the part alone: it is thinned here"""
        if g.is_empty: return
        old, n = (K.sag, K.bend), len(K.parts); K.sag, K.bend = old[0] * rough.get(role, 1), V['bend'] * (1 if role == 'paint' else 1.4) if role in ('paint', 'glass') else np.inf; g = g.simplify(own) if own else g
        K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name=name, follow=role == 'paint', **(dict(seam=seam) if seam is not None else {}), **(dict(size=size) if size else {})); K.sag, K.bend = old
        if piece: K.parts[n:] = [dict(p, piece=piece) for p in K.parts[n:]]

    def wall(role, chart, g, floor, name, piece=None, top=0., stands=False):
        """the sides of a hollow, seen from inside it; stands: the sides of something that stands in a hollow, seen from outside it"""
        n = len(K.parts); K.wall(role, chart, g, top, floor, name); K.parts[n:] = [dict(p, **(dict(N=-p['N'], F=p['F'][:, ::-1]) if stands else {}), **(dict(piece=piece) if piece else {})) for p in K.parts[n:]]

    # ---- the regions that lie in the skin itself, with points they agree on
    ring_nose, ring_tail = ('head', 'grille', 'net', 'corner_F', 'strip', 'chin', 'cheek', 'front'), ('tail', 'tail_lid', 'gill_up', 'gill_low', 'mark', 'apron', 'lid', 'lip', 'shoulder', 'rear'); small = ('gill_up', 'gill_low', 'mark', 'strip'); glazed = B['dlo'] | B['bright']; on_side = lambda g: biggest(g - B['doorF'] - B['doorR'])
    flat = dict(body=tiled(B['body'], dict(dloF=B['dlo'] & B['doorF'], dloR=B['dlo'] & B['doorR'], dloQ=on_side(B['dlo']), brightF=B['bright'] & B['doorF'], brightR=B['bright'] & B['doorR'], brightQ=on_side(B['bright']), back=B['back'], shield=B['shield'], doorF=B['doorF'] - glazed, doorR=B['doorR'] - glazed, sill=B['sill'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], side=B['side'], rail=B['rail'])), ring=tiled(R['nose'], {k: R[k] for k in ring_nose if not (whole and k in small)}) | tiled(R['tail_whole'], {k: R[k] for k in ring_tail if not (whole and k in small)})); lines = {}
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k[:3] != 'dlo'} | dict(dlo=biggest(shapely.union_all([flat['body'][k] for k in ('dloF', 'dloR', 'dloQ')], grid_size=GRID)))
    metal = dict(body=['hood', 'fender', 'roof', 'lid', 'doorF', 'doorR', 'side', 'sill', 'rail'], ring=['front', 'cheek', 'lid', 'lip', 'shoulder', 'rear']); grid = {}
    if V.get('cells'):
        for c in (S.body, S.ring): grid[c.name] = cells(c, [flat[c.name][n] for n in metal[c.name]], V['cells'][c is S.ring], V['sag']); K.features[c.name] += [(q, 'cells') for q in grid[c.name]]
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
    b, r = flat['body'], flat['ring']; called = dict(sill='side', shoulder='side', cheek='fender', lip='lid', rail='side')
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (ring_nose, ring_tail))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', group(r, ['front', 'cheek']), 'front'); cut('bright', 'body', group(b, ['brightF', 'brightR', 'brightQ']), 'side'); cut('paint', 'ring', group(r, ['lid', 'lip', 'shoulder', 'rear']), 'rear')
    else:
        for chart, A in flat.items():
            names = metal[chart]; seams = [A[m].boundary & A[n].boundary for i, m in enumerate(names) for n in names[i + 1:]] + [A[n].boundary & A[k].boundary for n in names for k in ('brightF', 'brightR', 'brightQ') if k in A]  # the bright strip is a part of its own, set into the metal with a fine dark line round it
            for n, e, k in lines[chart]:  # the lines between the charts: a gap at the hood, none over the edge of the boot nor where the charts part on the side
                if n == 'top F': seams.append(LineString(k))
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            for n in names: cut('paint', chart, A[n], called.get(n, n), seam=seams)
    # ---- glass and what frames it
    thin = V['fine']
    if whole: cut('glass', 'body', b['dlo'], 'side'); cut('glass', 'body', b['shield'], 'shield'); cut('glass', 'body', b['back'], 'back')
    else:
        for n, g, P in (('doorF', b['dloF'], ('pane_F',)), ('doorR', b['dloR'], ('pane_R',)), ('side', b['dloQ'], ('pane_Q',))): panes = [B[p].simplify(thin * 2) for p in P]; rubber = (unary_union([p.buffer(SEAL, join_style='mitre') for p in panes]) & g).simplify(thin * 2); cut('gloss', 'body', g - rubber, n); cut('seal', 'body', rubber - unary_union(panes), n); [cut('glass', 'body', p, n, .006 * near) for p in panes]; [wall('seal', 'body', p, .042, n) for p in panes if near]; cut('bright', 'body', b['bright' + dict(doorF='F', doorR='R', side='Q')[n]], n)
        for n, by in (('shield', .036), ('back', .040)): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B[n], by).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), n); cut('glass', 'body', clear, n); wall('gloss', 'body', clear, .042, n)
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near)
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    # ---- the black lower part behind with its bright line and frame, the gills, the reflector
    out = (0, .003, .006)[level]; frame, dark, line = (R[k].simplify(thin) for k in ('pipe', 'pipe_in', 'line'))
    if whole: cut('shadow', 'ring', r['apron'], 'rear'); cut('silver', 'ring', frame, 'rear', -out, own=thin)
    else:
        plain = r['apron'] - frame - line; cut('shadow', 'ring', plain, 'rear'); cut('silver', 'ring', frame - dark, 'rear'); cut('silver', 'ring', line, 'rear'); cut('void', 'ring', dark, 'rear', .030 * near); cut('marker', 'ring', r['mark'], 'rear', size=.018)
        for k in ('gill_up', 'gill_low'): cut('void', 'ring', r[k], 'rear', .022 * near)
        if near: [wall('shadow', 'ring', g, d, 'rear') for g, d in ((dark, .030), (r['gill_up'], .022), (r['gill_low'], .022))]
    # ---- the openings in front and the lamps. Near by they are hollow; from afar their floors lie in the skin itself, on the same outlines, so that no gap is left round them, and what is in them lies `out` metres before it
    over, rim = (.0012, .0040) if near else (-.006, 0)  # the clear cover of a lamp: with the skin; from afar before all that lies in it
    cut('shadow', 'ring', r['chin'], 'front')
    if not whole: cut('gloss', 'ring', r['strip'], 'front')
    if near:
        for k, d in (('grille', .060), ('net', .070)): cut('void', 'ring', wider(r[k], .008) & nose_, 'front', d, own=.004); wall('void', 'ring', r[k].simplify(.002), d, 'front')
        cut('gloss', 'ring', wider(r['corner_F'], .003), 'front', .030, own=.002); wall('gloss', 'ring', r['corner_F'], .030, 'front')
        cut('housing', 'ring', wider(r['head'], .004) & nose_, 'front', .042, piece='lamp', own=.003); wall('dark', 'ring', r['head'], .042, 'front', 'lamp')
        n = len(K.parts); wall('void', 'ring', r['head'], .060, 'front', 'lamp', stands=True); inner = S.ring.at(np.array(r['grille'].exterior.coords))[0]  # the lamp seen from beside it, through the grille: only where the two meet
        for p in K.parts[n:]: p['F'] = p['F'][(np.linalg.norm(p['P'][p['F']].mean(1)[:, None] - inner[None], axis=2).min(1) < .05)]
    else: cut('void', 'ring', r['grille'], 'front'); cut('void', 'ring', r['net'], 'front'); cut('gloss', 'ring', r['corner_F'], 'front'); cut('housing', 'ring', r['head'], 'front', piece='lamp')
    if not whole: K.cover('ring', r['head'].simplify(thin), 'front', over, rim)
    if not whole: K.cover('ring', (R['unit_up'] | R['unit_low'] | (R['unit_up'].buffer(.006) & R['unit_low'].buffer(.006))).buffer(.003).simplify(thin), 'front', .004 if near else -.006, 0)
    for h, name, lit in (('tail', 'side', (('light_brake', 'red'), ('light_tail', 'vee'), ('light_rear_L', 'turn'))), ('tail_lid', 'lid', (('light_tail', 'bar'), ('light_reverse', 'backing')))):  # behind there is red glass in the skin itself, with the lights let into it
        if whole: cut('marker', 'ring', r[h], name, piece='lamp'); [cut(role, 'ring', R[k], name, -out, piece='lamp', own=thin) for role, k in lit]; continue
        mine = {k: R[k].simplify(thin) & r[h] for _, k in lit}; cut('marker', 'ring', r[h] - unary_union(list(mine.values())), name, piece='lamp')
        for role, k in lit: cut(role, 'ring', mine[k], name, piece='lamp')
    for role, k, at in [('light_drl', 'day', .012), ('light_front_L', 'unit_up', .012)] + ([] if whole else [('silver', 'unit_low', .012)]) + ([('silver', k, .020) for k in CUPS] if not whole else []):
        cut(role, 'ring', R[k], 'front', at if near else -out, piece='lamp', own=thin * (1.2 if near else 1), size=.012 if role == 'light_drl' else None)
        if near and k not in CUPS: wall('dark', 'ring', R[k].simplify(thin * 1.2), at + .014, 'front', 'lamp', top=at, stands=True)
    for p in K.parts:  # what reaches the middle of the car ends there exactly, square to it: a hair more or less shows as a line down the glass and the paint
        on = np.abs(p['P'][:, 2]) < 4e-4
        if on.any(): p['P'], p['N'] = p['P'].copy(), p['N'].copy(); p['P'][on, 2] = 0; p['N'][on, 2] = 0; p['N'][on] = unit(p['N'][on] + 1e-12)
    return K


if __name__ == '__main__':  # python panels.py <picture.png>: the regions as a drawing, to see that they fit together
    import sys
    import shape
    from PIL import Image, ImageDraw
    S = shape.surface(); S.body.relief = S.ring.relief = RELIEF; print(S.look()); B, R, _ = outlines(S); im = Image.new('RGB', (2400, 1900), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4)
    for A, oy, ox, k in ((B, 900, 420, 440), (R, 1560, 60, 600)):
        for n, g in A.items():
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'clear', 'lidpart'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k, oy - q.y * k), n, fill='black')
        for n, g in A.items(): print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
