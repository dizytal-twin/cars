"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places seen from above (x, z), from the side (x, y), from in front (z, y) or in space (x, y, z), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them. To alter the car by hand move these places: each line says what it is."""
import numpy as np
from shape import COLUMNS, HUB, LAST, ROWS, STATIONS, SIDE, fair  # noqa: F401  first: it knows where made/ is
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


ARCH = .363  # radius of the openings for the wheels
SEAL = .012  # how broad the dull black rubber is between the glass of a side window and the black frame round it
GRIP = {'F': (1.413, .832, .108), 'R': (2.480, .924, .062)}  # the handles, bright bars that ride on the bent line of the side: x, y, how they lean
LONG = .285  # and how long they are


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """a broad swelling round each wheel opening, as wide as the car; beyond it the metal lies 7 mm further in and comes back slowly"""
    out = np.zeros(P.shape[:-1])
    for h in 'FR': d = P[..., :2] - HUB[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH; out -= .007 * smooth((far - .035) / .085) * smooth((.38 - far) / .24) * smooth((P[..., 1] - .22) / .14) * smooth((.86 - P[..., 1]) / .16)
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


class Pocket:
    """the hollow the fog lamp lies in: between an upper and a lower fold that run together inwards, deep at the lamp, gone where they meet"""
    HIGH, LOW = [(.44, .428), (.555, .458), (.657, .485), (.720, .505), (.800, .500), (.90, .49)], [(.44, .303), (.545, .329), (.619, .352), (.656, .345), (.735, .350), (.90, .39)]  # (z, y)
    DEEP, WIDE = .012, .034

    def __call__(s, P, N=None):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]; over, under = np.interp(z, *np.array(s.HIGH).T) - y, y - np.interp(z, *np.array(s.LOW).T)
        return -s.DEEP * smooth((over + .004) / s.WIDE) * smooth((under + .004) / s.WIDE) * smooth((z - .46) / .16) * smooth((.855 - z) / .07) * (x < -.30)

    def rows(s, few=False):
        z = np.linspace(.50, .82, 40); return [np.stack([z, np.interp(z, *np.array(q).T) + k * d], 1) for q, k in ((s.HIGH, -1), (s.LOW, 1)) for d in ((.012,) if few else (-.004, .007, .018, .030))]


class Hollow:
    """the field round the number plate: set back from the lid, with an edge that is one line from lamp to lamp"""
    LINE, DEEP, RUN = [(-.001, .94), (.300, .94), (.292, .900), (.337, .867), (.398, .827), (.396, .806), (.375, .772), (.330, .716), (.277, .689), (.18, .673), (-.001, .669)], .011, .020  # (z, y)

    def __init__(s): q = np.array(s.LINE); s.area = Polygon(np.vstack([q, q[::-1] * [-1, 1]])).buffer(-.02).buffer(.02); shapely.prepare(s.area); s.edge = s.area.exterior

    def __call__(s, P, N=None):
        shape = P.shape[:-1]; P = P.reshape(-1, 3); out = np.zeros(len(P)); on = np.nonzero((P[:, 0] > 3.3) & (P[:, 1] > .66) & (P[:, 1] < .905) & (P[:, 0] < 3.60) & (P[:, 2] < .42))[0]
        if len(on): q = shapely.points(P[on][:, [2, 1]]); d = shapely.distance(s.edge, q) * shapely.contains(s.area, q); out[on] = -s.DEEP * smooth(d / s.RUN) * smooth((.905 - P[on, 1]) / .03)
        return out.reshape(shape)

    def rows(s, few=False): return [np.array([p for p in s.area.buffer(-d).exterior.coords if p[0] > 0 and p[1] < .872]) for d in ((.010,) if few else (.001, .010, .020))]


POCKET, HOLLOW = Pocket(), Hollow()
hood_ = lambda x, y, z: smooth((y - .60) / .05) * smooth((.16 - x) / .20) * (y > .55)
FOLD = Crease([(-.72, .398), (-.655, .420), (-.55, .468), (-.40, .525), (-.15, .585), (.10, .645), (.24, .700)], (0, 2), [(-.10, 0), (-.03, .09), (-.008, .16), (.008, -.22), (.03, -.16), (.06, 0)], hood_)  # the one fold on each half of the hood, from the corner of the grille to the foot of the pillar: the middle rises to it, outside it falls away to the lamp
CHEEK = Crease([(.295, .345), (.345, .397), (.392, .440), (.452, .482), (.468, .496), (.504, .507), (.534, .502), (.574, .477), (.613, .443), (.644, .418), (.672, .400)], (1, 2), [(-.006, 0), (.006, -.42), (.024, -.42), (.036, .083), (.176, .083), (.188, 0)], lambda x, y, z: smooth((y - .29) / .06) * smooth((.70 - y) / .03) * (x < -.40))  # the middle of the bumper stands before its corners: a bent fold from the corner of the grille, out and back, and on along the opening below
GROOVE = Crease([(0, .460), (.32, .456), (.44, .451), (.513, .440), (.565, .410), (.62, .365)], (2, 1), [(-.030, 0), (-.020, -.34), (-.007, -.34), (.004, .48), (.016, .48), (.026, 0)], lambda x, y, z: smooth((.62 - z) / .10) * (x > 3.2), -1)  # low on the rear bumper: it turns in, and a small ledge catches the light
CREASES = [(FOLD, 'top', -.70, .10, .10), (CHEEK, 'front', .31, .665, .06), (GROOVE, 'back', .001, .60, .10)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (flare, bowls, POCKET, HOLLOW, *(c[0] for c in CREASES))

# ---- the outlines. Every place was read from two photographs or more
GRILLE = [(.001, .567), (.044, .5685), (.153, .575), (.239, .584), (.306, .599), (.352, .618), (.376, .637), (.386, .660)]  # its lower edge from the middle to its corner (z, y); over it lies the edge of the hood
MOUTH = [(.001, .430), (.266, .434), (.324, .440), (.369, .448), (.423, .455), (.461, .458), (.461, .458), (.414, .392), (.369, .345), (.325, .312), (.281, .294), (.195, .2885), (.10, .2878), (.001, .2875)]  # the large opening below
LIP = [(.001, .3045), (.10, .3048), (.195, .3055), (.285, .311), (.324, .329), (.364, .362), (.404, .401), (.452, .454), (.452, .454), (.4605, .455), (.4605, .455), (.414, .392), (.369, .345), (.325, .312), (.281, .294), (.195, .2885), (.10, .2878), (.001, .2875)]  # the bright strip along its foot: broad in the middle, a point at its corners
LAMP_LOW = [(-.703, .686, .433), (-.704, .656, .469), (-.695, .633, .506), (-.677, .621, .546), (-.649, .617, .593), (-.612, .622, .643), (-.555, .638, .706), (-.485, .664, .755), (-.422, .688, .787), (-.381, .691, .809), (-.33, .699, .835), (-.24, .71, .86)]  # its last places lie outside, on the fender: there the seam of the bumper is its edge
LOW_ = [(-.439, .723, .738), (-.399, .754, .736), (-.433, .770, .696), (-.506, .763, .645), (-.566, .738, .611), (-.598, .707, .599), (-.600, .676, .619), (-.576, .660, .660), (-.530, .674, .701), (-.482, .698, .727)]  # the round main lamp
HIGH = [(-.635, .665, .582), (-.642, .697, .549), (-.656, .701, .520), (-.685, .685, .476), (-.695, .676, .455), (-.692, .658, .488), (-.683, .637, .525), (-.658, .632, .570)]  # the high beam in the inner corner
SWOOSH = [(-.697, .683, .447), (-.670, .704, .487), (-.649, .714, .526), (-.637, .708, .550), (-.630, .685, .573), (-.622, .664, .597), (-.606, .649, .627), (-.575, .647, .669), (-.535, .661, .704), (-.487, .685, .732), (-.419, .722, .756), (-.375, .752, .755), (-.380, .776, .722), (-.440, .781, .685)]  # the bright line that swings over the high beam, under the round lamp and round it
WINK = [(-.352, .790, .722), (-.262, .826, .745), (-.215, .812, .786), (-.285, .765, .790), (-.375, .718, .778), (-.348, .757, .760)]  # the indicator, outside it
FOG = [(-.518, .476, .791), (-.561, .480, .754), (-.606, .468, .711), (-.655, .421, .661), (-.688, .359, .620), (-.688, .359, .620), (-.660, .353, .657), (-.600, .355, .726), (-.556, .383, .767), (-.530, .434, .785)]
TAIL_OUT = [(2.95, .860, .838), (3.15, .845, .820), (3.233, .8555, .803), (3.300, .824, .778), (3.360, .8145, .745), (3.415, .8105, .698), (3.456, .809, .625), (3.481, .808, .548), (3.494, .810, .480), (3.500, .820, .430), (3.503, .842, .385), (3.510, .876, .335), (3.532, .914, .300)]  # the lower edge of the tail lamp to its point at the plate; over it lies the edge of the lid. Its first places lie outside, on the fender: there the seam of the bumper is its edge
SEAM = {'F': [(-.147, .8125), (-.215, .787), (-.285, .757), (-.381, .690), (-.381, .690), (-.288, .658), (-.190, .619), (-.10, .580)], 'R': [(2.922, .923), (3.033, .909), (3.150, .880), (3.233, .856), (3.233, .856), (3.223, .813), (3.198, .752), (3.122, .659), (3.054, .574), (2.998, .488), (2.93, .400)]}  # where the bumpers end on the side (x, y): from the tip of the lamp along its outer edge, then to the wheel
LID = [(3.473, .952, .572), (3.474, .885, .560), (3.481, .808, .548), (3.481, .808, .548), (3.508, .755, .534), (3.535, .706, .497), (3.553, .669, .443), (3.565, .646, .36), (3.576, .634, .23), (3.578, .631, .001)]  # the gap round the lid of the boot: through the lamp, down and across
ROUND = [(3.229, .891, .796), (3.170, .926, .800), (3.249, .953, .760), (3.344, .954, .714), (3.396, .933, .681), (3.411, .900, .674), (3.395, .878, .697), (3.344, .865, .741), (3.282, .869, .776)]  # the round brake lamp in the outer part
RED = [(3.040, .950, .802), (3.200, .981, .757), (3.400, .966, .668), (3.464, .943, .583), (3.469, .878, .575), (3.447, .882, .625), (3.405, .868, .690), (3.360, .830, .745), (3.262, .850, .794), (3.120, .905, .814)]  # and what shines round it
BLOCKS = [(3.476, .942, .560), (3.500, .926, .472), (3.513, .912, .345), (3.503, .862, .385), (3.491, .877, .475), (3.476, .880, .554)]  # the part on the lid
TURN = [(3.380, .8225, .724), (3.401, .852, .696), (3.428, .867, .660), (3.468, .8685, .580), (3.473, .820, .564)]  # the clear windows at its foot: the indicator outside, the reversing lamp inside
BACKING = [(3.476, .867, .546), (3.498, .852, .405), (3.497, .832, .438), (3.490, .8205, .485), (3.481, .820, .542)]
REFLECTOR = [(3.560, .356, .574), (3.589, .383, .516), (3.611, .397, .436), (3.624, .401, .354), (3.624, .397, .341), (3.617, .379, .358), (3.607, .364, .395), (3.588, .357, .480)]
BELT = [(.287, .922), (.45, .932), (.70, .945), (1.0, .960), (1.365, .977), (1.605, .987), (1.788, .999), (1.976, 1.012), (2.22, 1.028), (2.352, 1.047), (2.468, 1.077), (2.554, 1.114), (2.604, 1.138), (2.654, 1.166)]  # the bright line at the foot of the windows: it climbs to the rear point of the glass


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.9))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.30)); lay = lambda q: r.uv(np.array(q, float)); fine = lambda q, by=.006: lay(even3(q, by))
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, rear window, lid
    hood_side = top(curve([(-.24, .763), (-.14, .768), (0, .773), (.10, .774), (.170, .773)])); hood_side = np.vstack([hood_side, top([(.30, .74)])]); foot_ = top(curve([(.166, .773), (.205, .739), (.232, .705), (.236, .66)], 20)); hood_rear = np.vstack([top(curve([(-.085, .001), (-.078, .20), (-.045, .38), (.030, .53), (.110, .615), (.175, .660), (.232, .692)])), top([(.166, .773), (.14, .82)])])
    low = top(curve([(.125, .001), (.133, .20), (.155, .40), (.190, .56), (.228, .665), (.25, .72)])); edge = top(curve([(.10, .72), (.232, .700), (.389, .688), (.578, .673), (.787, .656), (1.0, .627), (1.10, .612)]))
    high = top(curve([(.905, .001), (.906, .234), (.922, .438), (.965, .63), (.98, .68)])); rail = top(curve([(.90, .641), (1.0, .627), (1.2, .601), (1.5, .580), (1.8, .570), (2.1, .566), (2.3, .570), (2.463, .578), (2.62, .60)]))
    roof_end = top(curve([(2.540, .001), (2.535, .18), (2.518, .36), (2.490, .50), (2.463, .578), (2.44, .63)])); glass_side = top(curve([(2.40, .572), (2.463, .577), (2.628, .601), (2.783, .622), (2.908, .629), (3.02, .626), (3.20, .60)])); glass_end = top(curve([(3.227, .001), (3.217, .21), (3.195, .38), (3.150, .50), (3.080, .59), (3.02, .64)])); lid_side = top(dense([(2.95, .59), (3.030, .620), (3.095, .666), (3.150, .708), (3.205, .750), (3.26, .80)]))
    B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead)); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .5)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .012)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(roof_end, ahead) & side_of(rail, up)); B['back'] = rounded(b, biggest(DB & side_of(roof_end, behind) & side_of(glass_side, up) & side_of(glass_end, ahead)), .030); B['lid'] = biggest(DB & side_of(glass_end, behind) & side_of(lid_side, up, 1.5))
    # ---- the side: windows, doors, sill, wheels
    window = np.vstack([curve(BELT, 120), curve([(2.654, 1.166), (2.582, 1.202), (2.487, 1.231), (2.356, 1.268), (2.233, 1.296), (1.986, 1.330), (1.737, 1.350), (1.608, 1.353), (1.489, 1.349), (1.241, 1.325), (1.117, 1.300), (.994, 1.266), (.875, 1.221), (.689, 1.139), (.502, 1.050), (.386, .984), (.287, .922)], 160)])
    B['dlo'] = soft(Polygon(flank(window)).buffer(0), .005); B['clear'] = B['dlo'].buffer(-.026); line = lambda *q: flank(curve(q, 24))
    sail, post0, post1, bar0 = line((.640, .90), (.77, 1.21)), line((1.504, .95), (1.610, 1.37)), line((1.686, .95), (1.719, 1.37)), line((2.452, 1.0), (2.455, 1.10), (2.456, 1.17), (2.432, 1.225), (2.36, 1.31))
    B['pane_F'], B['pane_R'] = (biggest(B['clear'] & side_of(p, behind) & side_of(q, ahead, .2)) for p, q in ((sail, post0), (post1, bar0)))
    gap = flank(curve([(.480, .24), (.463, .275), (.447, .350), (.433, .442), (.422, .572), (.423, .720), (.433, .850), (.443, .930), (.462, 1.000), (.500, 1.045), (.56, 1.085)])); close = flank(curve([(1.578, .24), (1.576, .275), (1.568, .410), (1.565, .530), (1.568, .660), (1.578, .827), (1.590, .930), (1.605, .995), (1.638, 1.232), (1.660, 1.347), (1.672, 1.41)])); last = flank(curve([(2.04, .262), (2.120, .275), (2.165, .295), (2.207, .332), (2.336, .491), (2.511, .709), (2.626, .850), (2.655, .915), (2.645, .962), (2.597, 1.045), (2.548, 1.125)])); foot = flank(dense([(.35, .2490), (.76, .257), (1.577, .270), (2.35, .2835)])); quarter = flank(curve([(2.602, 1.040), (2.554, 1.117), (2.486, 1.229), (2.43, 1.32)]))
    sill_line = flank(dense(BELT)); below = lambda q: np.vstack([q[:1] - [0, .5], q]); lower = biggest(side_of(below(gap), behind) & side_of(below(last), ahead) & side_of(foot, up) - side_of(sill_line, up)); B['quarter'] = biggest(B['dlo'] & side_of(quarter, behind)); B['prow'] = biggest(B['dlo'] & side_of(gap, ahead)); front_ = biggest(B['dlo'] - B['quarter'] - B['prow']); doors = soft(biggest((soft(lower, .018) | (front_.buffer(.0095) & side_of(quarter, ahead) & side_of(gap, behind, 3.))) & DB), .004); B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind)); B['belt'] = LineString(flank(curve(BELT))).buffer(.0090)  # it reaches past the foot of the glass and is cut there with it
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the bumpers end. The same line on both charts
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {'F': np.vstack([P0, dense(SEAM['F'])]), 'R': np.vstack([P1, dense(SEAM['R'])])}; ends = {}; row = S.row(7)
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = biggest(DB - ends['F'] - ends['R'] - wheels); rest = lambda names: body - unary_union([B[k] for k in names]); bonnets = ('hood', 'cowl', 'shield', 'roof', 'back', 'lid')
    pillar = Polygon(np.vstack([foot_, top(dense([(.236, .66), (.60, .60), (1.0, .55), (1.0, .70), (.62, .73), (.30, .772), (.24, .776), (.166, .773)]))])).buffer(0); B['sill'] = biggest(rest(()) & side_of(foot, down)); B['fender'] = biggest((side_of(gap, ahead, 1.2) & rest((*bonnets, 'doorF', 'dlo'))) - pillar - B['sill'])
    B['side'] = biggest(rest((*bonnets, 'doorF', 'doorR', 'fender', 'sill', 'dlo'))); B['body'] = body; B['wheels'] = wheels
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); nose_, tail_ = R['nose'], R['tail_whole']; poly = lambda q, by=0.: soft(Polygon(fine([*q, q[0]])[:-1]).buffer(0), by); flat_ = lambda q: Polygon(mirrored(front, r, dense(q))).buffer(0)
    top_of = lambda w, by: Polygon(np.vstack([w, w[-1:] + [by, 0], w[-1:] + [by, 1.], w[:1] + [0, 1.]])).buffer(0)  # what lies between a line and the edge of the chart over it
    R['head'] = biggest(biggest(top_of(fine(LAMP_LOW), .6) & nose_).buffer(-.001, join_style='mitre').buffer(.001, join_style='mitre') & nose_.buffer(-3e-4, join_style='mitre')); w = front(dense(GRILLE)); R['grille'] = biggest(Polygon(np.vstack([w[:1] - [.1, 0], w, w[-1:] + [0, 1.], w[:1] + [-.1, 1.]])).buffer(0) & nose_ - R['head'])
    R['lip'] = biggest(flat_(LIP) & nose_); R['mouth'] = biggest(flat_(MOUTH) & nose_ - R['lip']); R['fog'] = biggest(poly(FOG, .003) & nose_); R['front'] = biggest(nose_ - unary_union([R[k] for k in ('grille', 'head', 'mouth', 'lip', 'fog')]).buffer(4e-4, join_style='mitre'))
    for k, q in (('turn_F', WINK), ('low', LOW_), ('high', HIGH)): R[k] = biggest(poly(q, .002) & R['head'].buffer(-.004))
    R['swoosh'] = biggest(LineString(fine(SWOOSH)).buffer(.0055) & R['head'].buffer(-.004)); R['low'], R['high'], R['turn_F'] = (biggest(R[k] - R['swoosh'].buffer(.003)) for k in ('low', 'high', 'turn_F')); R['bowl'] = biggest((R['low'] | R['high'] | R['swoosh']).buffer(.02).buffer(-.012) & R['head'].buffer(-.005))
    g = fine(LID); lid = tail_ & Polygon(np.vstack([g[:1] + [0, .4], g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0); R['lidpart'] = lid; lamp = biggest(top_of(fine(TAIL_OUT), 0.) & tail_)
    R['tail'], R['tail_lid'] = biggest(lamp - lid), biggest(lamp & lid); R['mark'] = biggest(poly(REFLECTOR, .001) - lid); R['lid'] = biggest(lid - lamp); R['rear'] = biggest(tail_ - lid - lamp - R['mark'])
    R['tail_clear'], R['tail_lid_clear'] = (biggest(poly(q).buffer(.006, join_style='mitre') & R[k]) for q, k in ((TURN, 'tail'), (BACKING, 'tail_lid')))
    R['turn_out'] = biggest(poly(TURN) & R['tail'].buffer(-.003)); R['backing'] = biggest(poly(BACKING) & R['tail_lid'].buffer(-.003)); R['round'] = biggest(poly(ROUND, .004) & R['tail'].buffer(-.004)); R['red_out'] = biggest(poly(RED) & R['tail'].buffer(-.004) - R['round'].buffer(.003) - R['tail_clear'].buffer(.002)); R['red_in'] = biggest(poly(BLOCKS) & R['tail_lid'].buffer(-.003) - R['tail_lid_clear'].buffer(.002))
    return B, R, edges


even3 = dense


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0033, bend=.10, turn=.10, rows='all', cells=(.047, .029)), dict(step=.8, fine=.009, sag=.014, bend=.36, turn=.40, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def beside(S, row, way, by=.004):
    """a row of points along a fold of the back, `by` metres from it at least: where two folds run close together a step of the grid is half a millimetre, and a row that near lies now on one side of the fold, now on the other. Before the corner of the car, where the folds die away, they are round: further off, and with a row on the fold itself. -> its place in the grid at every column"""
    P = S.ring.P; n = np.arange(2, 13); at = (ROWS - 1 - row) * S.h; far = np.linalg.norm(P[:, at + way * n] - P[:, [at]], axis=-1); ok = far >= np.where(np.arange(len(P)) < (COLUMNS + STATIONS - 3) * S.h, by * 1.8, by)[:, None]; return at + way * np.where(ok.any(1), n[ok.argmax(1)], n[-1])


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    K = Sheets(S); b, r = S.body, S.ring; back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.1)
    if not rows: return dict(ring=[(back(np.stack([np.linspace(0, .56, 41), np.full(41, y)], 1)), .28) for y in (.86, .72, .60, .49)])  # the back of the car stays upright under the edge of the lid
    flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(5.2))); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.30); many = rows == 'all'; body, band = [], []
    for h in 'FR':
        for k in ((.035, .077, .120) if many else (.075,)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .075 if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    body += [(b.U[S.h * p:S.h * q + 1:S.h // 4, S.row(row) + d], .11 if many else .5) for row, p, q in ((7, 8, 20), (13, 8, 15)) for d in ((-4, 4) if many else (0,))]; far = (COLUMNS - 1 + STATIONS - 1) * S.h; corner = [far + k * S.h for k in range(-3, 6)] + [r.U.shape[0] - 1]
    if many:  # each stretch between two bends of a fold by itself, or a triangle would cut the corner
        even_ = lambda p, q: np.arange(p, q + 1, S.h // 4)  # the same columns on every row, or the triangles between two rows go to and fro and the edge has teeth
        run = lambda row, way, a: [(r.U[i, beside(S, row, way)[i]], None) for p, q in zip(corner[a + 3:], corner[a + 4:]) for i in [even_(p, q)]]
        folds = [l for row, a in ((1, 4), (5, 1)) for way in (-1, 1) for l in run(row, way, a)]
        pairs = [(r.U[i, beside(S, row, -1)[i]], r.U[i, beside(S, row, 1)[i]]) for row, a in ((1, 4), (5, 1)) for i in [np.r_[np.arange(far + a * S.h, len(r.U) - 1, 2), len(r.U) - 1]]]; K.strips = unary_union([Polygon(np.vstack([p, q[::-1]])).buffer(0).buffer(.0008) for p, q in pairs])
    else: folds = [(r.U[far + S.h * a::4, (ROWS - 1 - k) * S.h], .24) for k, a in ((1, 4), (5, 1))]
    band += folds; body += [(b.U[i, S.row(ROWS):][::4], g) for i, g in ((-3, .06), *(((LAST - 1) * S.h + k, .07) for k in (-9, 0, 9)))] if many else []; band += [(front(q), .035 if many else .2) for q in POCKET.rows(not many)] + [(back(q), .045 if many else .2) for q in HOLLOW.rows(not many)]
    see = dict(top=(top, body), back=(back, band), front=(front, band))
    for c, view, u0, u1, gap in CREASES:
        see_, into = see[view]; swap = c.axes == (1, 2); into += [(see_(q[:, ::-1] if swap else q), gap if many else gap * 3) for q in c.rows(u0, u1, not many)]
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1.02, .72, .40): t = np.linspace(0, 2 * np.pi, 41); u, v = .090 * k * np.cos(t), .046 * k * np.sin(t); body.append((flank(np.stack([gx + u, gy - .004 + v + u * lean], 1)), .045 if k > .5 else .06))
    if not many: body.append((b.U[S.h * 8:S.h * 17, S.row(5)], .6))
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
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (flare, POCKET, HOLLOW, FOLD, CHEEK), (flare,))[level]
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
    ring_nose, ring_tail = ('head', 'grille', 'mouth', 'lip', 'fog', 'front'), ('tail', 'tail_lid', 'mark', 'lid', 'rear')
    B, R = ({k: unary_union([p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon']) for k, g in A.items()} for A in (B, R)); only = lambda g: unary_union([p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon'])
    flat = dict(body=fit(B['body'], dict(quarter=B['quarter'], prow=B['prow'], dloF=only((B['dlo'] - B['quarter'] - B['prow']) & B['doorF']), dloR=only((B['dlo'] - B['quarter'] - B['prow']) & B['doorR']), back=B['back'], shield=B['shield'], doorF=only(B['doorF'] - B['dlo']), doorR=only(B['doorR'] - B['dlo']), sill=B['sill'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], side=B['side'])), ring=fit(R['nose'], {k: R[k] for k in ring_nose}) | fit(R['tail_whole'], {k: R[k] for k in ring_tail if not (whole and k == 'mark')})); lines = {}
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k not in ('dloF', 'dloR', 'quarter', 'prow')} | dict(dlo=biggest(shapely.union_all([flat['body'][k] for k in ('dloF', 'dloR', 'quarter', 'prow')], grid_size=GRID)))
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
        y = [.460 - d for d in GROOVE.d] + [HOLLOW.LINE[-1][1] + d for d in (.001, .010, .020)]; at = sorted({*(int(np.abs(S.ring.P[-1, :, 1] - v).argmin()) for v in y), *(int(beside(S, k, w)[-1]) for k in (1, 5) for w in (-1, 1))}); centre = Kept(LineString(S.ring.U[-1]), list(S.ring.U[-1][at]))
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
    out = (0, .006, .006)[level]; cut('chrome', 'ring', r['lip'], 'front', size=.012)
    if near:
        cut('void', 'ring', wider(r['grille'], .010) & nose_, 'front', .060, own=.004); wall('void', 'ring', r['grille'].simplify(.0006), .060, 'front');
        cut('void', 'ring', wider(r['mouth'], .006) & nose_, 'front', .060, own=.003); wall('void', 'ring', r['mouth'].simplify(.0012), .060, 'front')
        cut('silver', 'ring', wider(r['fog'], .003) & nose_, 'front', .030, piece='lamp', own=.002); wall('dark', 'ring', r['fog'].simplify(.0012), .030, 'front', 'lamp')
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
    if not near:  # few triangles, and a fold between two of them would show as stains: from afar the metal shines as its neighbourhood does on the whole
        skin_ = [np.concatenate([getattr(c, k)[::3, ::3].reshape(-1, 3) for c in charts]) for k in 'PN']; tree = cKDTree(skin_[0])
        for p in K.parts:
            if p['role'] == 'paint':
                N = p['N'].copy()
                for i, near_by in enumerate(tree.query_ball_point(p['P'], (.05, .10)[level - 1])):
                    M = skin_[1][near_by]; M = M[M @ p['N'][i] > .62] if len(near_by) else M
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
