"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places seen from above (x, z), from the side (x, y), from in front (z, y) or in space (x, y, z), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them. To alter the car by hand move these places: each line says what it is."""
import numpy as np
from shape import COLUMNS, HUB, LAST, ROWS, STATIONS, SIDE, fair  # noqa: F401  first: it knows where made/ is
import shapely
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon, box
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


ARCH = .372  # radius of the openings for the wheels
SEAL = .012  # how broad the dull black rubber is between the glass of a side window and the black frame round it
GRIP = {'F': (1.471, .8535, .0725), 'R': (2.497, .938, .038)}  # the handles, bright bars that ride on the bent line of the side: x, y, how they lean
LONG = .270  # and how long they are


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """a lip round each wheel opening, a hand broad, as wide as the car; beyond it the metal lies 6 mm further in and comes back slowly"""
    out = np.zeros(P.shape[:-1])
    for h in 'FR': d = P[..., :2] - HUB[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH; out += (.010 * smooth((.24 - far) / .22) - .003 * smooth((far - .022) / .060)) * smooth((.32 - far) / .24) * smooth((P[..., 1] - .22) / .14) * smooth((.82 - P[..., 1]) / .20)
    return out * smooth((P[..., 2] - .60) / .12)


def bowls(P, N):
    """what the hand goes into behind the handles"""
    out = np.zeros(P.shape[:-1])
    for x, y, lean in GRIP.values(): u, v = P[..., 0] - x, P[..., 1] - y + .004 - (P[..., 0] - x) * lean; out -= .018 * smooth((1 - np.sqrt((u / .090) ** 2 + (v / .046) ** 2)) / .60) * (np.abs(u) < .12)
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


def stroke(q, n=160): t = np.linspace(0, 1, n)[:, None]; q = np.array(q, float); return (1 - t) ** 3 * q[0] + 3 * t * (1 - t) ** 2 * q[1] + 3 * t * t * (1 - t) * q[2] + t ** 3 * q[3]
FLANK = [(.36, .7215), (1.40, .838), (2.42, .943), (3.246, .931)]  # the line of the side (x, y): one stroke of the pen, four points to bend it. Born on the front door, nearly straight through both handles, it lies down towards the tail lamp
FLANK_HIGH = PchipInterpolator([.36, .50, .75, 1.05, 1.5, 2.0, 2.3, 2.6, 2.9, 3.2], [0, .0055, .0125, .0175, .0190, .0180, .0160, .0118, .0058, 0])  # how far the edge stands out: it fades at its ends only
SWORD = Crease(stroke(FLANK), (0, 1), [(-.17, 0), (-.075, 4.4), (-.040, 12.6), (-.003, 14.2), (.003, -11.7), (.045, -10.5), (.145, 0)], lambda x, y, z: np.where((x > .36) & (x < 3.2) & (z > .5), FLANK_HIGH(np.clip(x, .36, 3.2)), 0))  # sheet metal over an edge: the face above looks at the sky, the one below at the ground

FOOT_LINE = [(.38, .252), (.935, .2525), (1.318, .262), (1.632, .273), (1.958, .291), (2.188, .308), (2.45, .33)]  # the lower edge of the doors (x, y)
TREAD = Crease(FOOT_LINE, (0, 1), [(0, 0), (.006, .32), (.024, .32), (.030, 0), (.045, -.10), (.090, -.10), (.100, 0)], lambda x, y, z: smooth((x - .42) / .12) * smooth((2.42 - x) / .16) * (z > .5), -1)  # the sill stands out under the doors: a narrow tread that looks up, then its face goes back down


class Pocket:
    """the hollow the fog lamp lies in: a clear step under its upper line, and a shelf that comes out slowly to its lower one. The two run together at the outer end; inwards it opens into the mouth"""
    HIGH, LOW = [(.440, .381), (.501, .388), (.580, .400), (.717, .424), (.753, .428), (.782, .418), (.809, .389), (.825, .350), (.836, .308)], [(.440, .360), (.462, .353), (.502, .329), (.542, .303), (.583, .289), (.651, .285), (.722, .289), (.782, .299), (.836, .308)]  # (z, y)
    DEEP, STEP, SHELF = .015, .017, .052

    def __init__(s): s.high, s.low = LineString(curve(s.HIGH, 60)), LineString(curve(s.LOW, 60)); s.area = Polygon(np.vstack([np.array(s.high.coords), np.array(s.low.coords)[::-1]])).buffer(0); [shapely.prepare(g) for g in (s.area, s.high, s.low)]

    def __call__(s, P, N=None):
        shape = P.shape[:-1]; P = P.reshape(-1, 3); out = np.zeros(len(P)); on = np.nonzero((P[:, 0] < -.30) & (P[:, 1] > .27) & (P[:, 1] < .44) & (P[:, 2] > .43))[0]
        if len(on): q = shapely.points(P[on][:, [2, 1]]); out[on] = -s.DEEP * smooth(shapely.distance(s.high, q) / s.STEP) * smooth(shapely.distance(s.low, q) / s.SHELF) * shapely.contains(s.area, q) * smooth((P[on, 2] - .45) / .06)
        return out.reshape(shape)

    def rows(s, few=False):
        out = []
        for l, way, D in ((s.high, -1, (.009,) if few else (.001, .009, .017)), (s.low, 1, (.026,) if few else (.002, .020, .042))):
            for d in D: g = l.offset_curve(way * d) & s.area.buffer(-.0005); g = max(getattr(g, 'geoms', [g]), key=lambda k: k.length); out += [np.array(g.coords)] if g.length > .05 else []
        return out


class Hollow:
    """the field round the number plate: set back from the lid, with an edge that is one line from lamp to lamp"""
    LINE, DEEP, RUN = [(-.001, .96), (.350, .96), (.352, .893), (.383, .849), (.396, .822), (.386, .785), (.362, .744), (.338, .717), (.300, .702), (.23, .696), (-.001, .692)], .010, .026  # (z, y)

    def __init__(s): q = np.array(s.LINE); s.area = Polygon(np.vstack([q, q[::-1] * [-1, 1]])).buffer(-.03).buffer(.03); shapely.prepare(s.area); s.edge = s.area.exterior

    def __call__(s, P, N=None):
        shape = P.shape[:-1]; P = P.reshape(-1, 3); out = np.zeros(len(P)); on = np.nonzero((P[:, 0] > 3.55) & (P[:, 1] > .68) & (P[:, 1] < .900) & (P[:, 0] < 3.95) & (P[:, 2] < .42))[0]
        if len(on): q = shapely.points(P[on][:, [2, 1]]); d = shapely.distance(s.edge, q) * shapely.contains(s.area, q); out[on] = -s.DEEP * smooth(d / s.RUN) * smooth((.900 - P[on, 1]) / .03)
        return out.reshape(shape)

    def rows(s, few=False): return [np.array([p for p in shapely.segmentize(s.area.buffer(-d).exterior, .012).coords if p[0] > .012 and p[1] < .872]) for d in ((.013,) if few else (.001, .013, .026))]  # they end a little before the middle, where the points of `centre` take over


POCKET, HOLLOW = Pocket(), Hollow()
FOLD = Crease([(-.76, .318), (-.72, .347), (-.65, .378), (-.51, .401), (-.34, .421), (-.17, .440), (0, .450), (.10, .456)], (0, 2), [(-.11, 0), (-.035, .05), (-.010, .10), (.010, -.15), (.035, -.10), (.08, 0)], lambda x, y, z: smooth((y - .775) / .05) * smooth((.12 - x) / .22) * (y > .60))  # the one fold on each half of the hood, from the end of the bright bar to the windscreen: the middle rises to it, outside it falls away to the lamp
CHEEK = Crease([(.30, .372), (.322, .399), (.347, .435), (.398, .475), (.475, .511), (.581, .543), (.663, .564), (.748, .586), (.82, .608)], (2, 1), [(-.010, 0), (.010, -.17), (.030, -.17), (.055, 0)], lambda x, y, z: smooth((y - .30) / .09) * smooth((z - .30) / .07) * smooth((.82 - z) / .12) * (x < -.40), -1)  # the bumper turns in under one long line that comes from below the lamp and drops beside the plate
GROOVE = Crease([(0, .444), (.23, .4425), (.367, .440), (.498, .435), (.553, .430), (.599, .420), (.635, .406), (.67, .384)], (2, 1), [(-.005, 0), (.005, -.36), (.021, -.36), (.029, 0), (.074, 0), (.084, .30), (.100, .30), (.110, 0)], lambda x, y, z: smooth((.69 - z) / .10) * (x > 3.4), -1)  # low on the rear bumper: a band set in between two ledges that catch the light, with the reflectors in its ends
SHELF = Crease([(3.10, .438), (3.17, .440), (3.30, .446), (3.42, .458), (3.56, .472)], (0, 1), [(-.13, 0), (-.10, .09), (-.035, .09), (-.022, -.30), (-.008, -.30), (.005, 0)], lambda x, y, z: smooth((x - 3.15) / .09) * smooth((3.58 - x) / .14) * (z > .70))  # behind the rear wheel: the bumper steps out under a line that runs from the wheel round to the reflector
CREASES = [(FOLD, 'top', -.75, .06, .10), (CHEEK, 'front', .33, .78, .07), (GROOVE, 'back', .001, .64, .10), (SHELF, 'flank', 3.18, 3.54, .09)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (flare, SWORD, TREAD, bowls, POCKET, HOLLOW, *(c[0] for c in CREASES))

# ---- the outlines. Every place was read from two photographs or more
GRILLE = [(.001, .547), (.111, .548), (.198, .555), (.273, .577), (.317, .610), (.349, .639), (.401, .680), (.455, .725), (.475, .741), (.505, .765)]  # its lower edge from the middle to its corner (z, y); over it lies the edge of the hood
FRAME = [(.001, .5315), (.075, .532), (.173, .5355), (.247, .549), (.298, .572), (.336, .602), (.401, .659), (.454, .705), (.502, .748), (.522, .767)]  # the bright frame round it: its outer edge
MOUTH = [(.001, .350), (.136, .351), (.322, .364), (.437, .366), (.462, .355), (.502, .329), (.542, .3025), (.542, .3025), (.477, .3025), (.387, .299), (.198, .296), (.001, .2955)]  # the flat opening below
LAMP_LOW = [(-.829, .590, .424), (-.828, .580, .444), (-.815, .578, .476), (-.789, .591, .529), (-.761, .603, .583), (-.723, .616, .651), (-.685, .624, .720), (-.654, .633, .757), (-.604, .650, .786), (-.557, .669, .801), (-.506, .697, .811), (-.44, .700, .84), (-.33, .72, .87), (-.24, .74, .88)]  # its last places lie outside, on the fender: there the seam of the bumper is its edge
LAMP_TOP = [(-.829, .590, .424), (-.788, .638, .491), (-.735, .694, .559), (-.690, .735, .609), (-.668, .755, .634), (-.645, .780, .660)]  # from its inner tip up to the hood; from there the edge of the hood is its edge
LOW_ = [(-.609, .748, .704), (-.639, .743, .676), (-.662, .724, .662), (-.673, .703, .664), (-.670, .689, .680), (-.660, .684, .704), (-.641, .691, .726), (-.611, .713, .739), (-.595, .731, .736), (-.595, .744, .721)]  # the round main lamp
HIGH = [(-.692, .721, .618), (-.720, .697, .586), (-.765, .653, .531), (-.801, .618, .477), (-.795, .604, .503), (-.768, .617, .557), (-.740, .638, .598), (-.712, .670, .626), (-.694, .693, .638)]  # the high beam in the inner corner
SWOOSH = [(-.607, .774, .685), (-.643, .750, .665), (-.675, .716, .650), (-.700, .681, .638), (-.721, .652, .625), (-.739, .630, .608), (-.758, .614, .583), (-.781, .602, .543), (-.805, .592, .490)]  # the bright line between the two, from the hood down and along the foot to the inner corner
WINK = [(-.418, .801, .778), (-.466, .818, .743), (-.533, .808, .716), (-.560, .793, .706), (-.531, .780, .738), (-.528, .759, .761), (-.492, .754, .787), (-.437, .770, .798)]  # the indicator, over and outside the round lamp
FOG = [(-.699, .358, .759), (-.719, .386, .739), (-.736, .402, .717), (-.755, .408, .688), (-.799, .397, .606), (-.832, .385, .532), (-.831, .376, .534), (-.804, .344, .594), (-.790, .338, .621), (-.752, .345, .690), (-.715, .351, .740)]
TAIL_OUT = [(3.15, .826, .87), (3.36, .816, .84), (3.474, .8078, .8065), (3.530, .794, .797), (3.604, .772, .767), (3.657, .757, .737), (3.700, .765, .690), (3.738, .781, .612), (3.757, .790, .528), (3.763, .794, .459), (3.763, .804, .418), (3.757, .835, .380), (3.752, .872, .349), (3.757, .915, .318)]  # the lower edge of the tail lamp to its point at the plate; over it lies the edge of the lid. Its first places lie outside, on the fender: there the seam of the bumper is its edge
SEAM = {'F': [(-.275, .853), (-.303, .838), (-.351, .808), (-.440, .748), (-.506, .697), (-.506, .697), (-.422, .660), (-.350, .634), (-.310, .627), (-.251, .624), (-.15, .622)], 'R': [(3.258, .922), (3.310, .882), (3.395, .843), (3.474, .8078), (3.474, .8078), (3.424, .718), (3.390, .680), (3.350, .664), (3.118, .660), (2.948, .655), (2.86, .652)]}  # where the bumpers end on the side (x, y): from the tip of the lamp along its outer edge, then to the wheel
LID = [(3.726, .923, .592), (3.735, .874, .569), (3.747, .832, .547), (3.757, .790, .530), (3.757, .790, .530), (3.774, .742, .501), (3.793, .707, .467), (3.804, .689, .434), (3.810, .682, .391), (3.822, .672, .230), (3.824, .6705, .110), (3.825, .670, .045), (3.825, .670, .001)]  # the gap round the lid of the boot: through the lamp, down and across
ROUND = [(3.649, .915, .704), (3.680, .880, .675), (3.700, .849, .661), (3.698, .813, .676), (3.672, .793, .712), (3.620, .800, .753), (3.578, .835, .770), (3.562, .880, .768), (3.575, .913, .755), (3.615, .921, .728)]  # the round brake lamp in the outer part
RED = [(3.42, .910, .790), (3.60, .911, .735), (3.712, .905, .607), (3.742, .838, .566), (3.748, .799, .545), (3.725, .787, .635), (3.655, .767, .737), (3.60, .782, .768), (3.51, .810, .797), (3.42, .848, .808)]  # and what shines round it
BLOCKS = [(3.749, .831, .536), (3.757, .831, .437), (3.758, .828, .418), (3.760, .813, .436), (3.760, .803, .470), (3.755, .800, .522)]  # the part on the lid
TURN = [(3.615, .919, .726), (3.708, .909, .618), (3.722, .901, .600), (3.742, .838, .568), (3.722, .838, .625), (3.703, .855, .650), (3.682, .884, .674), (3.655, .906, .695)]  # the clear windows: the indicator outside, the reversing lamp inside
BACKING = [(3.733, .904, .567), (3.753, .888, .448), (3.753, .875, .378), (3.755, .854, .394), (3.757, .840, .418), (3.757, .838, .448), (3.747, .838, .538), (3.742, .864, .551)]
REFLECTOR = [(3.770, .383, .641), (3.789, .399, .612), (3.808, .411, .577), (3.830, .420, .520), (3.847, .425, .454), (3.855, .426, .411), (3.850, .409, .427), (3.843, .397, .449), (3.837, .393, .477), (3.808, .387, .566)]
BELT = [(-.246, .866), (-.12, .8845), (.013, .9015), (.135, .918), (.25, .932), (.38, .9445), (.62, .9615), (.87, .9785), (1.115, .9925), (1.36, 1.006), (1.676, 1.018), (1.985, 1.033), (2.233, 1.0445), (2.48, 1.0515), (2.66, 1.056), (2.853, 1.0565), (3.030, 1.0515)]  # the bright line: born at the tip of the front lamp, along the edge of the hood, under the windows to behind the last pane, one bow
EDGE = [(-.225, .8685, .797), (-.12, .8845, .807), (.013, .9015, .811), (.135, .918, .8155), (.25, .932, .819), (.42, .9475, .819)]  # the same line before the windows, in space: there the metal lies almost flat
THICK = .0068  # half as broad as it is
BAR = [(-.804, .001), (-.795, .201), (-.784, .264), (-.767, .328), (-.747, .393), (-.722, .485), (-.713, .508), (-.7145, .519), (-.730, .531)]  # the upper edge of the bright bar on the nose of the hood (x, z); its lower edge is that of the hood
BOOT = [(.001, .945), (.230, .941), (.392, .935), (.472, .929), (.489, .922), (.495, .912), (.495, .85)]  # the upper edge of the bright bar over the number plate (z, y)


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.9))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.30)); lay = lambda q: r.uv(np.array(q, float)); fine = lambda q, by=.006: lay(even3(q, by))
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, rear window, lid
    corner = b.U[0, S.row(7)]; at_ = np.array([-.16, -.10, -.03, .05, .14, .25, .42]); q = b.uv(PchipInterpolator(np.array(EDGE)[:, 0], np.array(EDGE))(at_)); x = np.linspace(corner[0] + .004, .42, 60); mid_ = np.stack([x, PchipInterpolator(np.r_[corner[0], at_], np.r_[corner[1], q[:, 1]])(x)], 1)
    long = lambda q: np.linalg.norm(b.at(q + [0, .012])[0] - b.at(q - [0, .012])[0], axis=1) / .024; wide = THICK * np.clip((x - corner[0]) / .06, .25, 1) / np.maximum(PchipInterpolator(at_, long(np.stack([at_, np.interp(at_, *mid_.T)], 1)))(np.maximum(x, -.16)), .1); wide *= np.interp(x, [-.25, -.16], [1.4, 1]); strip = np.vstack([corner, mid_]); band = Polygon(np.vstack([corner, mid_ + np.c_[0 * x, wide], (mid_ - np.c_[0 * x, wide])[::-1]])).buffer(0)
    foot_b = np.array(curve(BELT, 200)) - [0, THICK]; foot_b = foot_b[foot_b[:, 0] > .36]; line_b = np.vstack([strip[:1] - [.3, .02], strip[:-1], flank(foot_b[foot_b[:, 0] > .43])]); line_b = np.vstack([line_b, line_b[-1:] + [.6, 0]])
    hood_rear = np.vstack([top(curve([(.055, .001), (.074, .242), (.114, .392), (.161, .544), (.205, .664), (.255, .719), (.297, .744)])), top([(.284, .772), (.247, .806)]), top([(.243, .809)]) + [0, -.05]])
    low = top(curve([(.100, .001), (.118, .242), (.153, .392), (.194, .544), (.232, .664), (.275, .712), (.318, .742)])); edge = top(curve([(.20, .738), (.318, .736), (.419, .730), (.590, .700), (.798, .650), (.934, .611), (1.02, .588), (1.12, .570)]))
    high = top(curve([(.985, .001), (.988, .234), (1.0, .438), (1.02, .588), (1.035, .66)])); rail = top(curve([(.92, .612), (1.02, .588), (1.25, .566), (1.5, .554), (1.8, .548), (2.1, .550), (2.3, .555), (2.505, .566), (2.62, .575)]))
    roof_end = top(curve([(2.588, .001), (2.580, .20), (2.562, .36), (2.535, .49), (2.505, .566), (2.47, .63)])); glass_side = top(curve([(2.44, .560), (2.505, .566), (2.761, .597), (2.971, .622), (3.138, .641), (3.25, .650), (3.34, .653), (3.46, .650)])); glass_end = top(curve([(3.487, .001), (3.482, .242), (3.458, .415), (3.418, .545), (3.366, .640), (3.32, .70)])); lid_side = top(dense([(3.27, .652), (3.345, .664), (3.42, .670), (3.506, .667), (3.60, .652), (3.66, .632), (3.70, .612), (3.722, .597)])); lid_side = np.vstack([lid_side, lid_side[-1:] + [.6, 0]])
    bar = top(curve(BAR)); tail_b = View(K, b, Z, Y, lambda P: (P[..., 0] > 3.60) & (P[..., 1] < 1.02) & (np.arange(P.shape[1]) > S.row(6.98))); boot = tail_b(dense(BOOT)); boot = Polygon(np.vstack([boot[:1] + [0, .05], boot, boot[-1:] + [.5, 0], boot[:1] + [.5, .05]])).buffer(0)
    B['strip'] = band & DB; over = side_of(line_b, up) - B['strip']
    B['hood'] = biggest(DB & over & side_of(hood_rear, ahead)); B['bar'] = biggest(B['hood'] & side_of(bar, ahead)); B['hood'] = biggest(B['hood'] - B['bar']); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .5)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .012)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(roof_end, ahead) & side_of(rail, up)); B['back'] = rounded(b, biggest(DB & side_of(roof_end, behind) & side_of(glass_side, up) & side_of(glass_end, ahead)), .020); B['lid'] = biggest(DB & side_of(glass_end, behind) & side_of(lid_side, up, 1.5)); B['boot'] = biggest(B['lid'] & boot); B['lid'] = biggest(B['lid'] - B['boot'])
    # ---- the side: windows, doors, sill, wheels
    window = np.vstack([foot_b[foot_b[:, 0] > .384], curve([(3.030, 1.045), (3.030, 1.0535), (2.889, 1.108), (2.709, 1.187), (2.555, 1.259), (2.399, 1.304), (2.189, 1.347), (1.979, 1.376), (1.741, 1.389), (1.476, 1.380), (1.318, 1.357), (1.055, 1.284), (.822, 1.181), (.591, 1.063), (.465, .991), (.384, .944)], 200)])
    B['dlo'] = soft(Polygon(flank(window)).buffer(0), .003); B['clear'] = B['dlo'].buffer(-.026); line = lambda *q: flank(curve(q, 24))
    sail, post0, post1, bar0 = line((.636, .940), (.735, 1.175)), line((1.575, .99), (1.700, 1.405)), line((1.758, 1.0), (1.800, 1.41)), line((2.520, 1.0), (2.522, 1.10), (2.527, 1.19), (2.489, 1.264), (2.44, 1.34))
    B['pane_F'], B['pane_R'] = (biggest(B['clear'] & side_of(p, behind) & side_of(q, ahead, .2)) for p, q in ((sail, post0), (post1, bar0)))
    gap = flank(curve([(.527, .22), (.526, .275), (.520, .328), (.504, .455), (.490, .582), (.484, .710), (.485, .786), (.496, .851), (.516, .922), (.536, .968), (.554, 1.028), (.590, 1.10)])); close = flank(curve([(1.632, .22), (1.632, .273), (1.632, .432), (1.634, .636), (1.639, .790), (1.650, .893), (1.674, 1.019), (1.709, 1.211), (1.744, 1.386), (1.750, 1.43)])); last = flank(curve([(2.12, .297), (2.188, .308), (2.234, .323), (2.280, .362), (2.342, .438), (2.445, .561), (2.550, .705), (2.656, .832), (2.697, .886), (2.716, .941), (2.708, .988), (2.666, 1.055), (2.614, 1.162)])); foot = flank(dense(FOOT_LINE)); quarter = flank(curve([(2.680, 1.030), (2.666, 1.055), (2.614, 1.162), (2.555, 1.262), (2.50, 1.36)]))
    sill_line = np.vstack([flank(foot_b[:1]) - [.6, 0], flank(foot_b), line_b[-1:]]); below = lambda q: np.vstack([q[:1] - [0, .5], q]); lower = biggest(side_of(below(gap), behind) & side_of(below(last), ahead) & side_of(foot, up) - side_of(sill_line, up)); B['quarter'] = biggest(B['dlo'] & side_of(quarter, behind)); B['prow'] = biggest(B['dlo'] & side_of(gap, ahead)); front_ = biggest(B['dlo'] - B['quarter'] - B['prow']); doors = soft(biggest((soft(lower, .018) | (front_.buffer(.0095) & side_of(quarter, ahead) & side_of(gap, behind, 3.))) & DB), .004); B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind)); B['belt'] = LineString(flank(foot_b)).buffer(THICK * 2)
    B['strip'] = biggest(B['strip'] & side_of(np.vstack([flank([(.41, .90), (.41, 1.0)])]), ahead) - B['dlo'])  # what of the bright line lies before the windows
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the bumpers end. The same line on both charts
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {'F': np.vstack([P0, dense(SEAM['F'])]), 'R': np.vstack([P1, dense(SEAM['R'])])}; ends = {}; row = S.row(7)
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = biggest(DB - ends['F'] - ends['R'] - wheels); rest = lambda names: body - unary_union([B[k] for k in names]); bonnets = ('hood', 'bar', 'cowl', 'shield', 'roof', 'back', 'lid', 'boot', 'strip')
    B['sill'] = biggest(rest(()) & side_of(foot, down)); B['fender'] = biggest((side_of(gap, ahead, 1.2) & rest((*bonnets, 'doorF', 'dlo'))) - side_of(line_b, up) - B['sill'])
    B['side'] = biggest(rest((*bonnets, 'doorF', 'doorR', 'fender', 'sill', 'dlo'))); B['body'] = body; B['wheels'] = wheels
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); nose_, tail_ = R['nose'], R['tail_whole']; poly = lambda q, by=0.: soft(Polygon(fine([*q, q[0]])[:-1]).buffer(0), by); flat_ = lambda q: Polygon(mirrored(front, r, dense(q))).buffer(0)
    top_of = lambda w, by: Polygon(np.vstack([w, w[-1:] + [by, 0], w[-1:] + [by, 1.], w[:1] + [0, 1.]])).buffer(0)  # what lies between a line and the edge of the chart over it
    between = lambda w, t: Polygon(np.vstack([w, w[-1:] + [0, 1.], t[-1:] + [0, 1.], t[::-1]])).buffer(0)
    R['head'] = biggest(biggest(between(fine(LAMP_LOW), fine(LAMP_TOP)) & nose_).buffer(-.001, join_style='mitre').buffer(.001, join_style='mitre') & nose_.buffer(-3e-4, join_style='mitre')); under_hood = lambda q: (lambda w: Polygon(np.vstack([w[:1] - [.1, 0], w, w[-1:] + [0, 1.], w[:1] + [-.1, 1.]])).buffer(0))(front(dense(q))); R['grille'] = biggest(under_hood(GRILLE) & nose_); R['frame'] = biggest(under_hood(FRAME) & nose_ - R['grille'])
    R['mouth'] = biggest(flat_(MOUTH) & nose_); R['fog'] = biggest(poly(FOG, .003) & nose_); R['front'] = biggest(nose_ - unary_union([R[k] for k in ('grille', 'frame', 'head', 'mouth', 'fog')]).buffer(4e-4, join_style='mitre'))
    for k, q in (('turn_F', WINK), ('low', LOW_), ('high', HIGH)): R[k] = biggest(poly(q, .002) & R['head'].buffer(-.004))
    R['swoosh'] = biggest(LineString(fine(SWOOSH)).buffer(.0055) & R['head'].buffer(-.004)); R['low'], R['high'], R['turn_F'] = (biggest(R[k] - R['swoosh'].buffer(.003)) for k in ('low', 'high', 'turn_F')); R['bowl'] = biggest((R['low'] | R['high'] | R['swoosh']).buffer(.02).buffer(-.012) & R['head'].buffer(-.005))
    g = fine(LID); lid = tail_ & Polygon(np.vstack([g[:1] + [0, .4], g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0); R['lidpart'] = lid; lamp = biggest(top_of(fine(TAIL_OUT), 0.) & tail_)
    R['tail'], R['tail_lid'] = biggest(lamp - lid), biggest(lamp & lid); R['mark'] = biggest(poly(REFLECTOR, .001) - lid); R['lid'] = biggest(lid - lamp); R['rear'] = biggest(tail_ - lid - lamp - R['mark'])
    R['tail_clear'], R['tail_lid_clear'] = (biggest(poly(q).buffer(.006, join_style='mitre') & R[k]) for q, k in ((TURN, 'tail'), (BACKING, 'tail_lid')))
    R['turn_out'] = biggest(poly(TURN) & R['tail'].buffer(-.003)); R['backing'] = biggest(poly(BACKING) & R['tail_lid'].buffer(-.003)); R['round'] = biggest(poly(ROUND, .004) & R['tail'].buffer(-.004) - R['tail_clear'].buffer(.002)); R['red_out'] = biggest(poly(RED) & R['tail'].buffer(-.004) - R['round'].buffer(.003) - R['tail_clear'].buffer(.002)); R['red_in'] = biggest(poly(BLOCKS) & R['tail_lid'].buffer(-.003) - R['tail_lid_clear'].buffer(.002))
    return B, R, edges


even3 = dense


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0033, bend=.10, turn=.10, rows='all', cells=(.047, .029)), dict(step=.8, fine=.009, sag=.0147, bend=.36, turn=.40, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def beside(S, row, way, by=None):
    """a row of points along a fold of the back, `by` metres from it at least: where two folds run close together a step of the grid is half a millimetre, and a row that near lies now on one side of the fold, now on the other. Before the corner of the car, where the folds die away, they are round: further off, and with a row on the fold itself. -> its place in the grid at every column"""
    by = by or {5: .013}.get(row, .004)  # the shelf of the bumper is a round fold: two rows near its middle would each catch another part of the bend
    P = S.ring.P; n = np.arange(2, 13); at = (ROWS - 1 - row) * S.h; far = np.linalg.norm(P[:, at + way * n] - P[:, [at]], axis=-1); ok = far >= np.where(np.arange(len(P)) < (COLUMNS + STATIONS - 3) * S.h, by * 1.8, by)[:, None]; return at + way * np.where(ok.any(1), n[ok.argmax(1)], n[-1])


SWORD_ROWS = {'all': [(-.260, .18), (-.165, .16), (-.075, .14), (-.040, .12), (-.003, .11), (.003, .11), (.045, .20)], 'few': [(-.060, .45), (-.004, .30), (.004, .30)], '': [(-.007, .70), (.007, .70)]}  # how far over the edge a row of points runs, and how far apart they stand


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    K = Sheets(S); b, r = S.body, S.ring; back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.35)
    flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0])
    sword = [(flank(np.stack([x, np.interp(x, *SWORD.line.T) + d], 1)), gap) for d, gap in SWORD_ROWS[rows] for x in [np.linspace(.40, 3.12, 90)]]  # the edge of the side lies on points of the sheets, near and far
    if not rows: return dict(body=sword, ring=[(back(np.stack([np.linspace(0, .56, 41), np.full(41, y)], 1)), .28) for y in (.88, .76, .62, .47)])  # the back of the car stays upright under the edge of the lid
    flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(5.2))); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.30); many = rows == 'all'; body, band = sword, []
    for h in 'FR':
        for k in ((.035, .077, .120) if many else (.075,)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .075 if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    body += [(b.U[S.h * p:S.h * q + 1:S.h // 4, S.row(row) + d], .11 if many else .5) for row, p, q in ((13, 8, 15),) for d in ((-4, 4) if many else (0,))]; far = (COLUMNS - 1 + STATIONS - 1) * S.h; corner = [far + k * S.h for k in range(-3, 6)] + [r.U.shape[0] - 1]
    if many:  # each stretch between two bends of a fold by itself, or a triangle would cut the corner
        even_ = lambda p, q: np.arange(p, q + 1, S.h // 4)  # the same columns on every row, or the triangles between two rows go to and fro and the edge has teeth
        run = lambda row, way, a: [(r.U[i, beside(S, row, way)[i]], None) for p, q in zip(corner[a + 3:], corner[a + 4:]) for i in [even_(p, q)]]
        folds = [l for row, a in ((1, 4), (5, 1)) for way in (-1, 1) for l in run(row, way, a)]
        pairs = [(r.U[i, beside(S, row, -1)[i]], r.U[i, beside(S, row, 1)[i]]) for row, a in ((1, 4), (5, 1)) for i in [np.r_[np.arange(far + a * S.h, len(r.U) - 1, 2), len(r.U) - 1]]]; K.strips = unary_union([Polygon(np.vstack([p, q[::-1]])).buffer(0).buffer(.0008) for p, q in pairs])
    else: folds = [(r.U[far + S.h * a::4, (ROWS - 1 - k) * S.h], .24) for k, a in ((1, 4), (5, 1))]
    band += folds; body += [(b.U[i, S.row(ROWS):][::4], g) for i, g in ((-3, .06), *(((LAST - 1) * S.h + k, .07) for k in (-9, 0, 9)))] if many else []; band += [(front(q), .035 if many else .2) for q in POCKET.rows(not many)] + [(back(q), .045 if many else .2) for q in HOLLOW.rows(not many)]
    see = dict(top=(top, body), back=(back, band), front=(front, band), flank=(flank_r, band))
    for c, view, u0, u1, gap in CREASES if many else CREASES[:-1]:
        see_, into = see[view]; swap = c.axes == (1, 2); into += [(see_(q[:, ::-1] if swap else q), gap if many else gap * 3) for q in c.rows(u0, u1, not many)]
    if many: x = np.linspace(.44, 2.40, 60); body += [(flank(np.stack([x, np.interp(x, *TREAD.line.T) - d], 1)), .13) for d in (.0065, .0235, .031, .066)]
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1.02, .72, .40): t = np.linspace(0, 2 * np.pi, 41); u, v = .090 * k * np.cos(t), .046 * k * np.sin(t); body.append((flank(np.stack([gx + u, gy - .004 + v + u * lean], 1)), .045 if k > .5 else .06))
    return dict(body=body, ring=band, strips=getattr(K, 'strips', None))


def wider(g, by):
    """a little larger all round, without new points: what lies behind an opening reaches past its edge"""
    return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def across(K, g, by):
    """the strip along the middle of the car as long as the opening g there: the frame round it and the glass in it have other points on that line, and slivers would be left between them"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < 1e-6]; return substring(m, min(at), max(at)).buffer(by, cap_style='flat') if at else Polygon()


def fit(whole, A):
    """regions that touch the edge of `whole` in one single point only would trip the cutting (cut.py tiled): those are drawn back a hair, and the hair goes to the neighbour"""
    only = lambda g: unary_union([p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon']); w = shapely.set_precision(whole, GRID); inner = whole.buffer(-3e-4, join_style='mitre'); out = {}
    for n, g in A.items(): g = only(g); mixed = shapely.intersection(biggest(shapely.set_precision(g, GRID)), w, grid_size=GRID).geom_type == 'GeometryCollection'; out[n] = only(g & inner) if mixed else g
    return tiled(whole, out)


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (flare, SWORD, POCKET, HOLLOW, FOLD, CHEEK), (flare, SWORD))[level]
    K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, V['rows']); K.features.pop('strips', None); whole, near = level == 2, level == 0; rough = dict(void=8, dark=8, silver=4 if near else 1, housing=6 if near else 1, marker=2, glass=1.6, trim=2.5, gloss=2.5); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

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
    ring_nose, ring_tail = ('head', 'grille', 'frame', 'mouth', 'fog', 'front'), ('tail', 'tail_lid', 'mark', 'lid', 'rear')
    B, R = ({k: unary_union([p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon']) for k, g in A.items()} for A in (B, R)); only = lambda g: unary_union([p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon'])
    flat = dict(body=fit(B['body'], dict(quarter=B['quarter'], prow=B['prow'], dloF=only((B['dlo'] - B['quarter'] - B['prow']) & B['doorF']), dloR=only((B['dlo'] - B['quarter'] - B['prow']) & B['doorR']), back=B['back'], shield=B['shield'], doorF=only(B['doorF'] - B['dlo']), doorR=only(B['doorR'] - B['dlo']), sill=B['sill'], hood=B['hood'], bar=B['bar'], strip=B['strip'], boot=B['boot'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], side=B['side'])), ring=fit(R['nose'], {k: R[k] for k in ring_nose}) | fit(R['tail_whole'], {k: R[k] for k in ring_tail if not (whole and k == 'mark')})); lines = {}
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k not in ('dloF', 'dloR', 'quarter', 'prow')} | dict(dlo=biggest(shapely.union_all([flat['body'][k] for k in ('dloF', 'dloR', 'quarter', 'prow')], grid_size=GRID)))
    if whole: flat['body']['fender'] = biggest(shapely.union_all([flat['body'].pop('strip'), flat['body']['fender']], grid_size=GRID))
    metal = dict(body=['hood', 'fender', 'roof', 'lid', 'doorF', 'doorR', 'side', 'sill'], ring=['front', 'lid', 'rear']); grid = {}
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
    if near:  # the middle of the car behind, with a point wherever one of its small folds crosses it: without them each fold ends a finger's breadth before the middle, and a nick stands there
        y = [GROOVE.line[0][1] - d for d in GROOVE.d] + [HOLLOW.LINE[-1][1] + d for d in (.001, .013, .026)]; high = S.ring.P[-1, :, 1]
        def exact(v): i = int(np.abs((high[1:] + high[:-1]) / 2 - v).argmin()); t = np.clip((v - high[i]) / (high[i + 1] - high[i]), 0, 1); return i + t
        at = sorted({*map(exact, y), *(float(beside(S, k, w)[-1]) for k in (1, 5) for w in (-1, 1))}); m = np.arange(len(high)); own_ = np.stack([np.interp(sorted({*m.tolist(), *at}), m, S.ring.U[-1][:, k]) for k in (0, 1)], 1); centre = Kept(LineString(own_), [np.array([np.interp(a, m, S.ring.U[-1][:, k]) for k in (0, 1)]) for a in at])  # exactly where the rows of points of those folds meet it
    for i, c in enumerate(charts): lines[c.name] = [(n, LineString(pair[i]), list(borders[n][i])) for n, pair in edges.items()]; flat[c.name] = agreed(c, flat[c.name], [Kept(e, k) for _, e, k in lines[c.name]] + ([centre] if near and c is S.ring else []), middle[c.name], V['fine'])
    K.shared_ = {c.name: unary_union([e for _, e, _ in lines[c.name]]) for c in charts}
    b, r = flat['body'], flat['ring']; called = dict(sill='side')
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (ring_nose, ring_tail))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', r['lid'], 'rear'); cut('paint', 'ring', r['rear'], 'rear')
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
        bright = biggest(B['belt'].simplify(thin * 2) & b['quarter']); tip = b['quarter'] - bright; tip = [g for g in getattr(tip - tip.buffer(-.003, join_style='mitre').buffer(.0032, join_style='mitre'), 'geoms', []) if g.centroid.x > 9]; bright = biggest(unary_union([bright, *tip])); cut('gloss', 'body', biggest(b['quarter'] - bright), 'side'); cut('chrome', 'body', bright, 'side'); cut('gloss', 'body', b['prow'], 'side')
        for n, by in (('shield', .036), ('back', .036)): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B[n], by).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), n); cut('glass', 'body', clear, n); wall('gloss', 'body', clear, .042, n)
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near);
    if not whole: cut('marker', 'ring', r['mark'], 'rear', size=.018)
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    # ---- the openings in front and the lamps. Near by they are hollow; from afar their floors lie in the skin itself, on the same outlines, so that no gap is left round them, and what is in them lies `out` metres before it
    over, rim = (.0012, .0045) if near else (-.013, 0)  # the clear cover of a lamp: with the skin; from afar before all that lies in it
    out = (0, .006, .006)[level]; cut('chrome', 'ring', r['frame'], 'front', size=.012); cut('chrome', 'body', b['bar'], 'side' if whole else 'hood', size=.02); cut('chrome', 'body', b['boot'], 'side' if whole else 'lid', size=.02)
    if not whole: cut('chrome', 'body', b['strip'], 'fender', size=.012)
    if near:
        cut('void', 'ring', wider(r['grille'], .010) & nose_, 'front', .060, own=.004); wall('void', 'ring', r['grille'].simplify(.0006), .060, 'front');
        cut('void', 'ring', wider(r['mouth'], .006) & nose_, 'front', .060, own=.003); wall('void', 'ring', r['mouth'].simplify(.0012), .060, 'front')
        first = len(K.parts); g = wider(r['fog'], .003) & nose_; u0, v0, u1, v1 = g.bounds; slices = [g & box(u0 + (u1 - u0) * k / 5, v0 - 1, u0 + (u1 - u0) * (k + 1) / 5, v1 + 1) for k in range(5)] if level == 0 else [g]
        for k, q in enumerate(slices):  # the reflector: polished steps side by side, that look up at the sky by turns to the left and to the right
            cut('bright', 'ring', q, 'front', .018, piece='lamp', own=.002)
            for p in K.parts[first:]: p['N'] = unit(p['N'] + np.array([0, .55, 0]) + np.stack([0 * p['P'][:, 0], 0 * p['P'][:, 0], np.sign(p['P'][:, 2]) * (.22 if k % 2 else -.22) * (level == 0)], 1))
            first = len(K.parts)
        wall('silver', 'ring', r['fog'].simplify(.0012), .018, 'front', 'lamp')
        cut('housing', 'ring', wider(r['head'], .004) & nose_, 'front', .042, piece='lamp', own=.004); wall('dark', 'ring', r['head'].simplify(.0016), .042, 'front', 'lamp'); cut('silver', 'ring', R['bowl'], 'front', .032, piece='lamp', own=.001)
    else: cut('void', 'ring', r['grille'], 'front'); cut('void', 'ring', r['mouth'], 'front'); cut('silver', 'ring', r['fog'], 'front', piece='lamp'); cut('housing', 'ring', r['head'], 'front', piece='lamp')
    if not whole: K.cover('ring', r['head'].simplify(thin), 'front', over, rim); K.cover('ring', r['fog'].simplify(thin), 'front', over, rim * .6)
    for h, name in (('tail', 'side'), ('tail_lid', 'lid')):  # behind there is red glass in the skin itself, with the light let into it, and a hollow only where the lamp is clear
        L = dict(tail=(('light_brake', 'round'), ('light_tail', 'red_out')), tail_lid=(('light_tail', 'red_in'),))[h]; clear = R[h + '_clear'].simplify(thin) & r[h]; lit = [(k, biggest(R[n].simplify(thin) & r[h] - clear)) for k, n in L]
        if whole: cut('marker', 'ring', r[h], name, piece='lamp'); [cut(k, 'ring', g, name, -out, piece='lamp', own=.004) for k, g in lit]; cut(*(('light_rear_L', 'ring', R['turn_out']) if h == 'tail' else ('light_reverse', 'ring', R['backing'])), name, -out, piece='lamp', own=.004); continue
        cut('marker', 'ring', r[h] - clear - unary_union([g for _, g in lit]), name, piece='lamp'); [cut(k, 'ring', g, name, piece='lamp') for k, g in lit]; cut('dark', 'ring', wider(clear, .003) & tail_ if near else clear, name, .021 * near, piece='lamp')
        if near: wall('gloss', 'ring', clear, .021, name, 'lamp')
        K.cover('ring', clear, name, over, 0)
    for role, k, name, at in [('swoosh', 'swoosh', 'front', .010), ('light_front_L', 'turn_F', 'front', .014), ('light_low', 'low', 'front', .024), ('light_high', 'high', 'front', .024)] + ([] if whole else [('light_rear_L', 'turn_out', 'side', .010), ('light_reverse', 'backing', 'lid', .010)]):
        cut(role, 'ring', R[k], name, at if near else -out, piece='lamp', own=thin * (1.2 if near else 1), size=.014 if role == 'swoosh' else None)
        if near: wall('silver' if name == 'front' else 'dark', 'ring', R[k].simplify(thin * 1.2), at + .010, name, 'lamp', top=at, stands=True)
    for p in K.parts:  # a triangle that lies in the middle plane of the car is a stitch between the two halves: its middle point goes to the neighbour instead, or it shows as a hair
        F, P_ = p['F'], p['P']; flat_mid = (np.abs(P_[F][..., 2]) < 1e-6).all(1)
        for t in np.nonzero(flat_mid)[0]:
            q = F[t]; long_ = max(range(3), key=lambda i: np.linalg.norm(P_[q[i]] - P_[q[(i + 1) % 3]])); a, b_, m = q[long_], q[(long_ + 1) % 3], q[(long_ + 2) % 3]
            hit = [n for n in range(len(F)) if n != t and not flat_mid[n] and {a, b_} <= set(F[n].tolist())]; print('stitch', p['role'], P_[q].round(3).tolist(), len(hit))
            if len(hit) == 1: f = F[hit[0]].copy(); F = np.concatenate([F, np.where(f == b_, m, f)[None]]); F[hit[0]] = np.where(f == a, m, f)
        if flat_mid.any(): keep = np.ones(len(F), bool); keep[np.nonzero(flat_mid)[0]] = False; p['F'] = F[keep]
    if not near:  # few triangles, and a fold between two of them would show as stains: from afar the metal shines as its neighbourhood does on the whole
        skin_ = [np.concatenate([getattr(c, k)[::3, ::3].reshape(-1, 3) for c in charts]) for k in 'PN']; tree = cKDTree(skin_[0]); over_ = lambda P: np.where((P[:, 0] > .45) & (P[:, 0] < 3.0) & (np.abs(P[:, 2]) > .6), P[:, 1] - np.interp(P[:, 0], *SWORD.line.T), 0); above = over_(skin_[0])
        for p in K.parts:
            if p['role'] == 'paint':
                N = p['N'].copy(); own_ = over_(p['P'])
                for i, near_by in enumerate(tree.query_ball_point(p['P'], np.where(over_(p['P']) < -.06, .12, (.05, .10)[level - 1]))):
                    near_by = np.array(near_by, int); near_by = near_by[above[near_by] * own_[i] >= 0] if abs(own_[i]) < .06 else near_by; M = skin_[1][near_by]; M = M[M @ p['N'][i] > .62] if len(near_by) else M
                    if len(M) > 3: m = M.sum(0); N[i] = m / np.linalg.norm(m)
                p['N'] = N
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
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'clear', 'lidpart', 'dlo', 'belt'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k, oy - q.y * k), n, fill='black')
        for n, g in A.items(): print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
