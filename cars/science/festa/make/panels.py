"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places seen from above (x, z), from the side (x, y), from in front or behind (z, y) or in space (x, y, z), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them. To alter the car by hand move these places: each line says what it is.
The places were read from photographs, laid on the skin through the camera of each; behind x = 3.2 they are drawn out with it (shape.far)."""
import numpy as np
from shape import COLUMNS, HUB, STATIONS, far  # first: it knows where made/ is
import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from sheet import Sheets, soft
from surface import smooth, unit
from cut import GRID, Cut, Kept, View, X, Y, Z, agreed, along, biggest, cells, chains, curve, mirrored, picked, side_of, straight, tiled

ARCH = .418  # radius of the openings for the wheels
SEAL = .010  # how broad the dull black rubber is between the glass of a side window and the bright black frame round it
GRIP = {'F': (1.378, 1.024, .015), 'R': (1.776, 1.031, .015)}  # the handles: x, y, how they lean


def calm(q, n=60, d=3):
    """a long quiet line near a few places, not through each: they were read from pictures and are off by some millimetres, and no sheet is pressed or cut along a line that wavers so"""
    q = np.asarray(q, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t /= t[-1]; w = np.ones(len(t)); w[[0, -1]] = 5; return np.stack([np.polyval(np.polyfit(t, c, min(d, len(t) - 1), w=w), np.linspace(0, 1, n)) for c in q.T], 1)


def arch(q, n=60):
    """a line across the car (x, z), the same on both sides: even powers of z"""
    x, z = np.asarray(q, float).T; A = np.stack([1 + 0 * z, z ** 2, z ** 4], 1); c = np.linalg.lstsq(A, x, rcond=None)[0]; v = np.linspace(z[0], z[-1], n); return np.stack([np.stack([1 + 0 * v, v ** 2, v ** 4], 1) @ c, v], 1)


def out_(q):
    """places as read -> as they lie on the car: the tail is drawn out"""
    q = np.array(q, float); q[:, 0] = far(q[:, 0]); return q


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """a broad flat lip round each wheel opening, with an edge where it ends"""
    out = np.zeros(P.shape[:-1])
    for h in 'FR': d = P[..., :2] - HUB[h]; off = np.hypot(d[..., 0], d[..., 1]) - ARCH; out += .0095 * smooth((.088 - off) / .030) * smooth((off + .08) / .02) * smooth((P[..., 1] - .30) / .10)
    return out * smooth((P[..., 2] - .60) / .12)


def bowls(P, N):
    """what the hand goes into behind the handles"""
    out = np.zeros(P.shape[:-1])
    for x, y, lean in GRIP.values(): u, v = P[..., 0] - x, P[..., 1] - y + .012 - (P[..., 0] - x) * lean; out -= .019 * smooth((1 - np.sqrt((u / .115) ** 2 + (v / .055) ** 2)) / .60)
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


BONNET = Crease([(-.80, .30), (-.50, .365), (-.20, .425), (-.02, .455)], (0, 2), step(.0065, .026, .006), lambda x, y, z: smooth((y - .88) / .05) * smooth((x + .84) / .10) * smooth((.02 - x) / .14), -1)  # the line on each half of the hood
SHELF = Crease([(0, .829), (.45, .829), (.693, .823), (.788, .819), (.86, .800)], (2, 1), step(.0055, .038, .015), lambda x, y, z: (x > 3.3) * smooth((.87 - z) / .30) * smooth((y - .58) / .18), -1)  # the edge across the tailgate that runs on into the bumper: below it the metal stands out
NICHE = Crease([(.84, .225), (.872, .262), (.889, .343), (.967, .425), (1.067, .512)], (1, 2), step(-.0055, .072, .030), lambda x, y, z: (x > 3.3) * smooth((y - .845) / .14) * smooth((1.085 - y) / .025), -1)  # the field round the number plate (y, z)
CREASES = [(BONNET, 'top', -.76, -.06, .12), (SHELF, 'back', .003, .84, .09), (NICHE, 'back', .876, 1.062, .05)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (flare, bowls, *(c[0] for c in CREASES))

# ---- the outlines. Side view (x, y)
GAP_F = [(.575, .235), (.559, .32), (.541, .424), (.525, .528), (.515, .628), (.507, .727), (.502, .823), (.502, .918), (.506, 1.011), (.512, 1.098), (.507, 1.20), (.507, 1.28)]  # fender and front door
GAP_B = [(1.592, .235), (1.591, .407), (1.589, .504), (1.585, .601), (1.582, .695), (1.579, .789), (1.578, .884), (1.579, .977), (1.583, 1.066), (1.588, 1.146), (1.606, 1.26), (1.637, 1.44), (1.660, 1.577), (1.672, 1.65), (1.677, 1.69)]  # front door and sliding door
GAP_C = [(2.555, .235), (2.560, .30), (2.566, .36), (2.582, .436), (2.623, .556), (2.693, .664), (2.756, .768), (2.789, .874), (2.808, .976), (2.814, 1.076), (2.797, 1.175), (2.752, 1.31), (2.703, 1.45), (2.654, 1.587), (2.632, 1.65), (2.62, 1.69)]  # sliding door and side
GAP_T = dict(top=[(3.530, .002), (3.533, .25), (3.545, .45), (3.560, .59)], side=[(3.572, 1.615), (3.588, 1.578), (3.632, 1.515), (3.676, 1.455), (3.719, 1.396), (3.762, 1.338), (3.800, 1.279), (3.836, 1.221), (3.874, 1.165), (3.905, 1.11)])  # round the tailgate: across the roof (x, z), down the corner (x, y)
DLO_LOW = [(.400, 1.090), (.509, 1.098), (.639, 1.106), (1.022, 1.117), (1.584, 1.147), (2.036, 1.158), (2.603, 1.163), (2.73, 1.166), (2.82, 1.178)]
DLO_UP = [(2.62, 1.592), (2.10, 1.600), (1.62, 1.6005), (1.345, 1.5955), (1.258, 1.585), (1.180, 1.558), (.969, 1.441), (.689, 1.287), (.420, 1.139), (.392, 1.123)]
PANE = dict(S=[(.500, 1.128), (.765, 1.133), (.700, 1.356), (.516, 1.238)], F=[(.812, 1.136), (1.512, 1.160), (1.560, 1.566), (1.262, 1.566), (1.110, 1.497), (.752, 1.378)], R=[(1.690, 1.168), (2.606, 1.182), (2.612, 1.300), (2.603, 1.440), (2.574, 1.560), (1.736, 1.570)])  # the glass: the fixed corner by the mirror, front door, sliding door
WING = [(2.62, 1.588), (2.752, 1.584), (2.799, 1.568), (2.836, 1.534), (2.883, 1.463), (2.928, 1.391), (2.972, 1.325), (3.014, 1.262), (3.055, 1.214), (3.104, 1.1965), (3.382, 1.198), (3.80, 1.2035), (3.90, 1.205)], [(2.76, 1.174), (3.142, 1.177), (3.444, 1.182), (3.76, 1.1865), (3.90, 1.189)]  # the bright field behind the sliding door, that runs on as a line under the last window: its upper edge, its lower edge
LAST_TOP = [(2.80, 1.534), (3.180, 1.532), (3.424, 1.529), (3.70, 1.524)]
CLAD = [(.40, .300), (.500, .303), (.579, .312), (.631, .331), (.693, .369), (.762, .386), (1.00, .393), (1.59, .408), (2.00, .418), (2.324, .425), (2.420, .409), (2.500, .365), (2.548, .340), (2.72, .343)]  # where the dark lower part of the doors begins
BAR = [(.617, .304), (.721, .341), (1.062, .350), (1.59, .358), (2.018, .370), (2.340, .367), (2.382, .352), (2.350, .338), (2.008, .331), (1.579, .325), (1.046, .311), (.68, .303)]  # the bright bar in it
FOOT = [(.40, .258), (.565, .260), (1.024, .260), (1.558, .270), (2.0, .280), (2.445, .280), (2.72, .284)]  # below the doors
SLOT = [(2.822, 1.080), (3.176, 1.084), (3.473, 1.086), (3.735, 1.083)]  # the rail of the sliding door
FLAP = [(2.926, 1.031), (3.087, 1.035), (3.127, 1.013), (3.138, .942), (3.095, .887), (2.937, .884), (2.897, .904), (2.892, .957), (2.896, 1.015)]  # over the tank, on the left
SEAM = {'F': ([(-.3115, .9755), (-.328, .950), (-.350, .919), (-.367, .890), (-.384, .855)], [(-.384, .855), (-.352, .825), (-.310, .787), (-.263, .746), (-.220, .705), (-.170, .655)]), 'R': ([(3.7197, 1.050), (3.724, .98), (3.715, .90), (3.700, .82), (3.671, .714)], [(3.671, .714), (3.585, .665), (3.50, .616), (3.43, .578), (3.35, .535)])}
CHEEK = [(-.316, .972), (-.345, .938), (-.378, .908), (-.424, .874), (-.384, .855)]  # in front the fender reaches a hand past the end of the chart of the body, up to the slanting end of the lamp
FLANK = [(3.735, 1.0705), (3.757, 1.0685), (3.82, 1.068), (3.887, 1.068), (3.889, 1.030), (3.8895, .990), (3.889, .931), (3.884, .869), (3.868, .838), (3.827, .805), (3.755, .763), (3.671, .714)]  # behind, the side goes on past the end of its chart: up to this line it belongs to the side though it is cut from the band  # where the bumpers end on the side: round the end of the lamp, then down to the wheel
# in front, in space or (z, y)
MASK = [(-.318, .967, .915), (-.345, .938, .924), (-.378, .908, .932), (-.424, .874, .926), (-.450, .851, .921), (-.488, .840, .907), (-.566, .834, .860), (-.706, .822, .725), (-.814, .808, .564), (-.858, .738, .518), (-.895, .661, .479), (-.905, .641, .452), (-.918, .634, .386), (-.934, .630, .235), (-.936, .650, .180), (-.936, .657, .100), (-.936, .657, .002)]  # below grille and lamps: the outer edge of the bright frame
STRIP = [(.215, .930), (.226, .9135), (.285, .9035), (.45, .9065), (.608, .917), (.761, .931), (.867, .9455), (.935, .957)]  # lower edge of the bright line under the hood
FRAME = [(.002, .683), (.130, .6825), (.215, .664), (.386, .6675), (.425, .677), (.462, .702), (.50, .745)]  # inner edge of the bright frame under the grille
DIVIDE = [(.38, .55), (.436, .655), (.470, .715), (.512, .792), (.545, .862), (.573, .892), (.585, .98)]  # between grille and lamp
DAY = [(-.8885, .690, .474), (-.842, .790, .527), (-.800, .860, .558), (-.768, .882, .595), (-.733, .8875, .631), (-.684, .8905, .698), (-.707, .8465, .700), (-.518, .849, .890)]  # the day light: up beside the grille, over the box, down a step and out along the foot of the lamp
BOX = [(-.783, .860, .585), (-.742, .864, .650), (-.757, .832, .657), (-.815, .829, .566)]  # the indicator, inside the step
HIGH = [(.458, .899), (.545, .901), (.549, .861), (.466, .855)]
LOW_ = [(-.632, .914, .736), (-.522, .919, .840), (-.534, .878, .860), (-.655, .873, .745)]
SIDE_ = [(-.440, .937, .884), (-.362, .943, .916), (-.423, .884, .924), (-.478, .878, .902)]  # the dark field at the outer end
WHITE = [(-.33, .296, .935), (-.417, .297, .927), (-.537, .304, .928), (-.615, .372, .912), (-.706, .364, .850), (-.790, .356, .720), (-.841, .348, .612), (-.856, .376, .573), (-.876, .430, .516), (-.893, .462, .457), (-.928, .471, .252), (-.938, .472, .002)]  # where the painted part of the front bumper ends below
NET = [(.002, .463), (.07, .463), (.25, .462), (.452, .454), (.505, .426), (.560, .373), (.594, .341), (.588, .326), (.300, .306), (.250, .332), (.077, .345), (.002, .345)]  # the lower opening (z, y)
SKID = [(.002, .338), (.075, .338), (.246, .325), (.293, .297), (.588, .292), (.636, .237), (.382, .246), (.077, .256), (.002, .256)]
TRIM = [(-.881, .443, .512), (-.806, .444, .691), (-.782, .397, .740), (-.619, .395, .909), (-.614, .376, .912), (-.706, .367, .850), (-.790, .359, .720), (-.841, .351, .612), (-.856, .379, .573)]  # the bright wedge beside it and its line out to the wheel
BAND = [(.002, .482), (.25, .481), (.458, .473), (.522, .441), (.590, .384), (.50, .375), (.002, .385)]  # upper edge of the bright band round the lower opening, closed inside the opening (z, y)
CORNER = [(-.674, .551, .847), (-.619, .395, .909), (-.782, .397, .740), (-.806, .444, .691), (-.695, .464, .846)]
FOG = [(-.785, .434, .728), (-.694, .441, .851), (-.690, .415, .859), (-.780, .407, .744)]
# behind
LID = [(4.032, 1.161, .685), (4.030, 1.073, .693), (4.036, .939, .692), (4.039, .838, .691), (4.045, .748, .687), (4.051, .681, .682), (4.063, .626, .667), (4.082, .586, .628), (4.106, .571, .551), (4.13, .569, .40), (4.152, .569, .049), (4.153, .569, .002)]  # the gap round the lower half of the tailgate
LAMP_LOW = [(3.735, 1.0705, .872), (3.757, 1.0685, .869), (3.82, 1.068, .855), (3.887, 1.068, .834), (3.95, 1.070, .775), (4.030, 1.073, .693), (4.085, 1.072, .45), (4.110, 1.071, .047), (4.110, 1.071, .002)]
RED_OUT = [(4.021, 1.142, .699), (3.875, 1.137, .817), (3.832, 1.082, .851), (4.023, 1.086, .706)]
RED_IN = [(4.108, 1.0975, .002), (4.108, 1.0975, .047), (4.080, 1.0960, .492), (4.072, 1.133, .530), (4.034, 1.137, .676), (4.036, 1.086, .678), (4.068, 1.084, .565), (4.108, 1.083, .047), (4.108, 1.083, .002)]
BRAKE_OUT = [(4.017, 1.131, .705), (3.900, 1.125, .797), (3.876, 1.094, .826), (4.019, 1.098, .709)]
BRAKE_IN = [(4.068, 1.122, .545), (4.038, 1.126, .668), (4.040, 1.098, .670), (4.074, 1.096, .530)]
APRON = [(3.40, .394, .938), (3.487, .398, .937), (3.689, .431, .928), (3.807, .445, .912), (3.840, .461, .905), (3.895, .499, .888), (3.955, .530, .851), (4.026, .537, .774), (4.087, .535, .633), (4.149, .533, .305), (4.155, .533, .002)]  # upper edge of the dark lower part
LOW_LAMP = dict(backing=[(4.136, .525, .426), (4.100, .521, .555), (4.103, .4875, .560), (4.133, .489, .455)], turn_R=[(4.100, .521, .558), (4.066, .518, .672), (4.068, .4865, .680), (4.103, .4875, .563)], mark=[(4.066, .518, .675), (4.007, .511, .801), (3.966, .482, .843), (3.970, .477, .838), (4.068, .4865, .683)])  # in it: reversing lamp, indicator, reflector
SILVER = [(.002, .449), (.342, .451), (.393, .428), (.663, .413), (.735, .329), (.40, .323), (.002, .323)]


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}; row_ = np.arange(b.P.shape[1])
    top_ = View(K, b, X, Z, lambda P: (P[..., 1] > .90) & (row_ > S.row(6.5))); flank_ = View(K, b, X, Y, lambda P: row_[None] < S.row(2.9) + 0 * P[..., 0]); top, flank = (lambda q: top_(out_(q))), (lambda q: flank_(out_(q))); behind_ = View(K, b, Z, Y, lambda P: (P[..., 0] > 3.80) & (row_ > S.row(6.8)))
    flank_r_ = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); flank_r = lambda q: flank_r_(out_(q)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.30)); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.6); lay = lambda q: r.uv(out_(q)); fine = lambda q, by=.006: r.uv(dense(out_(q), by))
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof
    hood_side = curve(np.vstack([flank([(-.31, .9775), (-.21, .985), (-.12, .996)]), top([(.050, .868), (.125, .815), (.24, .72)])]), 80); hood_rear = top(arch([(-.050, .002), (-.036, .2), (-.004, .324), (.050, .50), (.108, .666), (.153, .78), (.20, .87)]))
    low = top(arch([(.010, .002), (.028, .2), (.060, .324), (.113, .50), (.172, .666), (.228, .79), (.28, .88)])); edge = top(calm([(.19, .848), (.27, .828), (.358, .804), (.445, .782), (.627, .735), (.823, .683), (.926, .655), (1.03, .627), (1.12, .603)]))
    high = top(arch([(1.000, .002), (1.006, .25), (1.024, .45), (1.046, .625), (1.056, .69)])); rail = top(curve([(.985, .640), (1.12, .612), (1.38, .604), (1.85, .603), (2.35, .603), (2.80, .598), (3.18, .590), (3.46, .582), (3.62, .578)]))
    gap_t = np.vstack([top(arch(GAP_T['top'], 30)), flank(calm(GAP_T['side'], 60))])
    B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead)); meet = lambda p, q: np.array(LineString(p).intersection(LineString(q)).representative_point().coords[0]); far_out = np.vstack([edge[:1] - (edge[1:2] - edge[:1]) * 12, edge]); foot_ = meet(low, far_out); c0 = meet(hood_rear, hood_side); go = (foot_ - c0) / np.linalg.norm(foot_ - c0)  # one corner where the pillar, the windscreen, the cowl and the fender meet, and the corner of the hood across from it
    B['cowl'] = biggest(biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead)) - Polygon([c0 - go * .02, foot_ + go * .001, foot_ + go * .5, foot_ + [3, -1], c0 + [0, -1]]).buffer(0)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .012)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(gap_t, ahead) & side_of(rail, up))
    # ---- the tailgate over the lamps: painted edge with the spoiler, black glass from corner to corner, a bright line under it
    B['gate'] = biggest(DB & side_of(gap_t, behind)); sp = top(arch([(3.768, .002), (3.766, .20), (3.758, .38), (3.735, .50), (3.695, .585), (3.640, .650), (3.585, .70)])); z = np.linspace(.002, .86, 40); line_ = lambda y: behind_(np.stack([z, 0 * z + y], 1)); B['strip'] = biggest(B['gate'] & side_of(line_(1.2035), behind) & side_of(line_(1.1865), ahead)); B['back'] = biggest(B['gate'] & side_of(sp, behind) & side_of(line_(1.2035), ahead)); B['foot'] = biggest(B['gate'] & side_of(line_(1.1865), behind)); B['lid'] = biggest(B['gate'] & side_of(sp, ahead))
    # ---- the side: windows, doors, sill, wheels
    line = lambda q, n=24: flank(curve(q, n)); B['dlo'] = biggest(soft(Polygon(np.vstack([flank(calm(DLO_LOW, 90)), line(DLO_UP, 160)])).buffer(0), .008))
    gap, close, last, foot, clad = flank(calm(GAP_F, 70)), flank(calm(GAP_B, 70, 4)), flank(calm(GAP_C, 80, 5)), line(FOOT, 40), line(CLAD, 90)
    cap = line([(1.55, 1.636), (1.9, 1.640), (2.3, 1.640), (2.72, 1.634)]); sill_line = line([(.40, 1.112), (1.0, 1.125), (1.6, 1.155), (2.2, 1.165), (2.9, 1.18)], 40)
    doorF = biggest(DB & side_of(gap, behind) & side_of(close, ahead) & side_of(foot, up) - (side_of(sill_line, up) - B['dlo'])); doorR = biggest(DB & side_of(close, behind) & side_of(last, ahead) & side_of(foot, up) & side_of(cap, down)); B['doorF'], B['doorR'] = soft(doorF, .006), soft(doorR, .016)
    for n, q in PANE.items(): B['pane_' + n] = biggest(soft(Polygon(flank(dense(q, .03))).buffer(0), .012) & B['dlo'].buffer(-.010))
    B['pane_S'] = biggest(B['pane_S'] - B['pane_F'].buffer(.012)); B['clad'] = side_of(clad, down); cap = B['doorR'] - B['dlo']; B['capR'] = min((p for p in cap.geoms if p.area > 1e-3), key=lambda p: -p.centroid.y)
    side_reg = DB - B['gate'] - B['doorR']; wing = Polygon(np.vstack([line(WING[0], 160), line(WING[1], 60)[::-1]])).buffer(0); B['wing'] = biggest(wing & side_reg); u = np.vstack([flank(calm(LAST_TOP, 30, 2)), line([(3.90, 1.205), (3.60, 1.2005), (3.104, 1.1965), (3.055, 1.214), (3.014, 1.262), (2.928, 1.391), (2.883, 1.463), (2.836, 1.534)][:3] , 20), line(WING[0][3:10][::-1], 60)]); B['quarter'] = biggest(Polygon(u).buffer(0) & side_reg - wing); B['pane_Q'] = biggest(soft(B['quarter'].buffer(-.016), .022))
    post = np.vstack([foot_, line(DLO_LOW, 40)]); B['post'] = biggest(side_reg & side_of(post, up) & side_of(np.vstack([edge[edge[:, 0] < rail[0, 0] - .02], rail]), down) & Polygon([(-5, -9), (1.275, -9), (1.275, 9), (-5, 9)]) - (side_of(line([(1.09, 1.596), (1.16, 1.599), (1.24, 1.601), (1.36, 1.600)], 40), up, .3) & Polygon([(u, v) for u, v in ((flank([(1.09, 1.592)])[0][0], -9), (9, -9), (9, 9), (flank([(1.09, 1.592)])[0][0], 9))])) - B['dlo'] - B['shield'] - B['hood'] - B['cowl'] - B['roof'])
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank_, h) for h in 'FR'])
    # where the bumpers end. The same line on both charts
    seam = {h: np.vstack([curve(SEAM[h][0], 24), curve(SEAM[h][1], 50)[1:]]) for h in 'FR'}; ends = {}; row = S.row(7); corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[corner['F']::-1, -1]), 'top R': (b.U[-1, row:], r.U[corner['R']:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else corner[h], row if c is b else -1], v(seam[h])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; taken = lambda *n: unary_union([B[k] for k in n]); B['sill'] = biggest(body & side_of(foot, down)); B['fender'] = biggest(body & side_of(gap, ahead, .1) - taken('hood', 'cowl', 'shield', 'post', 'dlo', 'sill', 'roof')); B['side'] = biggest(body - taken('hood', 'cowl', 'shield', 'roof', 'gate', 'doorF', 'doorR', 'fender', 'sill', 'wing', 'quarter', 'post', 'dlo')); rest = body - taken('hood', 'cowl', 'shield', 'roof', 'gate', 'doorF', 'doorR', 'fender', 'sill', 'wing', 'quarter', 'post', 'dlo', 'side'); B['cant'] = biggest(rest & side_of(rail, down).buffer(1e-4)); B['ditch'] = biggest(LineString(top(curve([(1.10, .614), (1.38, .602), (1.85, .603), (2.35, .603), (2.80, .598), (3.18, .590), (3.46, .582), (3.52, .581)]))).buffer(.0050, cap_style='flat') & (B['roof'] | B['cant'])); B['body'] = body; B['wheels'] = wheels
    # ---- the band round the car
    cut = {}
    edges['join R'] = tuple(np.vstack([c.U[-1 if c is b else corner['R'], row if c is b else -1], v(curve(SEAM['R'][0], 24))]) for c, v in ((b, flank), (r, flank_r))); edges['seam R'] = tuple(v(curve(SEAM['R'][1], 50)) for v in (flank, flank_r)); edges['join F'] = tuple(np.vstack([c.U[0 if c is b else corner['F'], row if c is b else -1], v(curve(SEAM['F'][0], 24))]) for c, v in ((b, flank), (r, flank_r))); edges['seam F'] = tuple(v(curve(SEAM['F'][1], 50)) for v in (flank, flank_r))
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r_, h) for h in 'FR']); R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); nose_, tail_ = R['nose'], R['tail_whole']; poly = lambda q, by=0.: soft(Polygon(fine([*q, q[0]])[:-1]).buffer(0), by); above = lambda u: Polygon(np.vstack([u, u[-1:] + [0, .6], u[:1] + [0, .6]])).buffer(0); under_ = lambda u: Polygon(np.vstack([u, u[-1:] + [0, -.8], u[:1] + [0, -.8]])).buffer(0)
    to = lambda u, x: np.vstack([u, [[u[-1][0] + x, u[-1][1]]]])  # a line that ends in the middle of the car, led on over it
    m0, m1 = r.U[0, 0, 0], r.U[-1, 0, 0]; s0, s1 = np.sign(m0 - r.U[4, 0, 0]) * .05, np.sign(m1 - r.U[-5, 0, 0]) * .05; zy = lambda q, by=.006: front(dense(q, by))
    mask = biggest(above(to(np.vstack([fine(MASK)]), s0)) & nose_); u = zy(STRIP); R['strip'] = biggest(mask & above(u)); u = zy(FRAME); u = np.vstack([[[u[0][0] + s0, u[0][1]]], u]); frame = mask & under_(u) & under_(zy([(.0, .75), (.49, .75)]) + 0) if False else mask & under_(u)
    d = zy(DIVIDE); left = Polygon(np.vstack([d, [[m0 + s0 * 4, d[-1][1] + .3], [m0 + s0 * 4, d[0][1] - .3]]])).buffer(0); R['frame'] = biggest(frame & left); R['grille'] = biggest(mask & left - R['strip'] - R['frame']); R['head'] = biggest(mask - left - R['strip'] - R['frame'])
    lower = under_(to(fine(WHITE), s0)) & nose_; ring_ = lambda q: Polygon(np.vstack([zy(q), [zy(q)[-1] + [s0, 0], zy(q)[0] + [s0, 0]]])).buffer(0); R['net'] = biggest(ring_(NET) & nose_); R['skid'] = biggest(ring_(SKID) & nose_ - R['net']); R['corner_F'] = biggest(biggest(poly(CORNER) & nose_).buffer(-.0055).buffer(.0055, join_style='mitre', mitre_limit=1.6)); R['trim'] = biggest((poly(TRIM) | ring_(BAND).buffer(.0004)) & nose_ - R['net'] - R['corner_F']); R['low'] = biggest(lower - R['net'] - R['skid'] - R['trim'] - R['corner_F']); u = flank_r(dense(CHEEK)); v = flank_r(curve(SEAM['F'][0], 24)[::-1]); R['cheek'] = biggest(Polygon(np.vstack([u, v, [r.U[corner['F'], -1]]])).buffer(.0004) & nose_ - mask); R['front'] = biggest(nose_ - mask - lower - R['corner_F'] - R['trim'] - R['net'] - R['cheek'])
    R['fog'] = poly(FOG, .004); inside = R['head'].buffer(-.004); R['day'] = biggest(LineString(fine(DAY)).buffer(.0072, cap_style='flat', join_style='mitre') & (mask - R['strip'] - R['frame']).buffer(-.0035)); R['turn_F'] = biggest(poly(BOX) & inside - R['day'].buffer(.003)); R['high'] = biggest(soft(Polygon(zy(HIGH)).buffer(0), .008) & R['grille']); R['low_lamp'] = biggest(poly(LOW_, .008) & inside); R['far_end'] = biggest(poly(SIDE_) & inside - R['day'].buffer(.003))
    g = fine(LID); g_ = to(g, s1); lid = tail_ & Polygon(np.vstack([g_[:1] + [0, .4], g_, g_[-1:] + [0, .9]])).buffer(0); R['lidpart'] = lid; lamp = biggest(above(to(fine(LAMP_LOW), s1)) & tail_); R['tail'], R['tail_lid'] = biggest(lamp - lid), biggest(lamp & lid)
    R['apron_all'] = biggest(under_(to(fine(APRON), s1)) & tail_); low_ = {k: poly(q, .002) & R['apron_all'] for k, q in LOW_LAMP.items()}; u = back(dense(SILVER)); R['skid_R'] = biggest(Polygon(np.vstack([u, [u[-1] + [s1, 0], u[0] + [s1, 0]]])).buffer(0) & R['apron_all'])
    for k, g in low_.items(): R[k] = biggest(g)
    R['apron'] = biggest(R['apron_all'] - R['skid_R'] - unary_union(list(low_.values()))); R['lid'] = biggest(lid - lamp); u = flank_r(dense(FLANK)); v = flank_r(curve(SEAM['R'][0], 24)[::-1]); R['flank'] = biggest(Polygon(np.vstack([u, v, [r.U[corner['R'], -1]]])).buffer(.0004) & tail_ - lamp); R['rear'] = biggest(tail_ - lid - lamp - R['apron_all'] - R['flank'])
    ring2 = lambda q: (lambda u: Polygon(np.vstack([u, [u[-1] + [s1, 0], u[0] + [s1, 0]]])).buffer(0))(fine(q))
    R['red_in'] = biggest(ring2(RED_IN) & R['tail_lid']); R['red_out'] = biggest(poly(RED_OUT) & R['tail'].buffer(-.003)); R['brake_in'] = biggest(poly(BRAKE_IN, .003) & R['red_in'].buffer(-.004)); R['brake_out'] = biggest(poly(BRAKE_OUT, .003) & R['red_out'].buffer(-.004))
    B['bar'] = soft(Polygon(flank(dense([*BAR, BAR[0]], .03))).buffer(0), .004); B['slot'] = biggest(LineString(flank(calm(SLOT, 40, 2))).buffer(.0065, cap_style='flat') & B['side'].buffer(-.0005)); return B, R, edges


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.40, fine=.0012, sag=.0034, bend=.115, turn=.125, rows='all', cells=(.047, .034)), dict(step=.9, fine=.0085, sag=.013, bend=.25, turn=.33, rows='few'), dict(step=1.3, fine=.017, sag=.028, bend=np.inf, rows='')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    if not rows: return {}
    K = Sheets(S); b, r = S.body, S.ring; row_ = np.arange(b.P.shape[1]); flank = View(K, b, X, Y, lambda P: row_[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); top = View(K, b, X, Z, lambda P: (P[..., 1] > .90) & (row_ > S.row(5.2))); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.30); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.6); many = rows == 'all'; body, band = [], []
    for h in 'FR':
        for k in ((.056, .074, .090) if many else (.054, .092)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .085 if many else .24; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    see = dict(flank=(flank, body), top=(top, body), front=(front, band), back=(back, band))
    for c, view, u0, u1, gap in CREASES:
        if not many and c not in (SHELF,): continue
        see_, into = see[view]; swap = c.axes in ((1, 2),)
        into += [(see_(q[:, ::-1] if swap else q), gap if many else gap * 3) for q in c.rows(u0, u1, not many)]
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1.02, .72, .40): t = np.linspace(0, 2 * np.pi, 41); u, v = .115 * k * np.cos(t), .055 * k * np.sin(t); body.append((flank(np.stack([gx + u, gy - .012 + v + u * lean], 1)), .042 if k > .5 else .06))
    return dict(body=body, ring=band)


def wider(g, by):
    """a little larger all round, without new points: what lies behind an opening reaches past its edge"""
    return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def filled(K, g, region, tol=.0012, by=.030):
    """the clear part of a window, up to the middle of the car: behind, that edge of the chart is curved and a narrow wedge would be left there"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < by]; return biggest((g | (substring(m, min(at), max(at)).simplify(.0012).buffer(by, cap_style='flat', join_style='mitre') & region)).buffer(.0004, join_style='mitre').buffer(-.0004, join_style='mitre').simplify(tol) & region) if at else g


def across(K, g, by):
    """the strip along the middle of the car as long as the opening g there: the frame round it and the glass in it have other points on that line, and slivers would be left between them"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < 1e-6]; return substring(m, min(at), max(at)).buffer(by, cap_style='flat') if at else Polygon()


NOSE = ('strip', 'head', 'grille', 'frame', 'net', 'corner_F', 'skid', 'trim', 'low', 'cheek', 'front'); TAIL = ('tail', 'tail_lid', 'lid', 'skid_R', 'backing', 'turn_R', 'mark', 'apron', 'rear', 'flank')


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (flare, SHELF), (flare,))[level]
    K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, V['rows']); whole, near = level == 2, level == 0; rough = dict(void=8, dark=8, marker=2, glass=1.6, trim=2.5, gloss=2.5, shadow=2, silver=1.5); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

    def cut(role, chart, g, name, depth=0., seam=None, size=None, piece=None, own=0.):
        """own: this outline belongs to the part alone: it is thinned here"""
        if g.is_empty: return
        old, n = (K.sag, K.bend), len(K.parts); K.sag, K.bend = old[0] * rough.get(role, 1), V['bend'] if role == 'paint' else .07 if near and role == 'glass' else np.inf; g = g.simplify(own) if own else g
        K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name=name, follow=role == 'paint' or (near and role == 'glass' and name in ('doorF', 'doorR', 'side')), **(dict(seam=seam) if seam is not None else {}), **(dict(size=size) if size else {})); K.sag, K.bend = old
        if piece: K.parts[n:] = [dict(p, piece=piece) for p in K.parts[n:]]

    def wall(role, chart, g, floor, name, piece=None, top=0., stands=False):
        """the sides of a hollow, seen from inside it; stands: the sides of something that stands in a hollow, seen from outside it"""
        n = len(K.parts); K.wall(role, chart, g, top, floor, name); K.parts[n:] = [dict(p, **(dict(N=-p['N'], F=p['F'][:, ::-1]) if stands else {}), **(dict(piece=piece) if piece else {})) for p in K.parts[n:]]

    # ---- the regions that lie in the skin itself, with points they agree on
    D = B['dlo']; body = dict(dloF=D & B['doorF'], dloR=D & B['doorR'], dloS=D - B['doorF'] - B['doorR'], back=B['back'], strip=B['strip'], shield=B['shield'], cladF=B['doorF'] & B['clad'], cladR=B['doorR'] & B['clad'], doorF=B['doorF'] - D, doorR=B['doorR'] - D - B['capR'], capR=B['capR'], wing=B['wing'], quarter=B['quarter'], post=B['post'], sill=B['sill'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], foot=B['foot'], fender=B['fender'], side=B['side'], cant=B['cant'])
    lamps_low = ('skid_R', 'backing', 'turn_R', 'mark'); flat = dict(body=tiled(B['body'], body), ring=tiled(R['nose'], {k: R[k] for k in NOSE}) | tiled(R['tail_whole'], {k: R[k] for k in TAIL if not (whole and k in lamps_low[1:])})); lines = {}
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k not in ('dloF', 'dloR', 'dloS', 'cladF', 'cladR', 'sill')} | dict(dlo=biggest(shapely.union_all([flat['body'][k] for k in ('dloF', 'dloR', 'dloS')], grid_size=GRID)), sill=biggest(shapely.union_all([flat['body'][k] for k in ('cladF', 'cladR', 'sill')], grid_size=GRID)))
    metal = dict(body=['hood', 'fender', 'roof', 'lid', 'foot', 'doorF', 'doorR', 'capR', 'side', 'cant'], ring=['front', 'cheek', 'lid', 'rear', 'flank']); grid = {}
    if V.get('cells'):
        for c in (S.body, S.ring): grid[c.name] = cells(c, [flat[c.name][n] for n in metal[c.name]], V['cells'][c is S.ring], V['sag']) + (cells(c, [flat['body'][n].buffer(-.012) for n in ('dloF', 'dloR', 'quarter')], .022, V['sag']) if c is S.body else []); K.features[c.name] += [(q, 'cells') for q in grid[c.name]]
    charts, borders = (S.body, S.ring), {}; ends = [np.array([p for q in chains(flat[c.name], [LineString(pair[i]) for pair in edges.values()]) for p in (q[0], q[-1])]) for i, c in enumerate(charts)]
    for n, pair in edges.items():  # what both charts keep of a line between them: its own bends and every point where another line ends on it, on either side
        P = S.body.at(pair[0])[0]; far_ = np.arange(len(P)); at = np.unique(np.concatenate([along(pair[i], ends[i]) for i in (0, 1)]).round(4)); at = at[np.r_[True, np.diff(at) > .02]] if len(at) else at
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; where = lambda t: np.interp(t, far_, length); bends = [k for k in picked(P, V['fine']) if not len(at) or np.abs(where(at) - where(k)).min() > .004]; t = np.sort(np.r_[at, bends])
        put = lambda t: [np.stack([np.interp(t, far_, q[:, k]) for k in (0, 1)], 1) for q in pair]; K.sag, inner = K.edge_sag, K.sag
        for _ in range(4):  # divided here for both, as finely as the more curved of the two charts asks, so that neither divides it alone later
            Q = put(t); many = np.max([K.divide(c, q[:-1], q[1:]) for c, q in zip(charts, Q)], 0); L = where(t)
            if many.max() < 2: break
            t = np.unique(np.concatenate([np.interp(np.linspace(a, b, m + 1), length, far_) for a, b, m in zip(L[:-1], L[1:], many)]).round(6))
        K.sag = inner; borders[n] = put(t)
    for i, c in enumerate(charts): lines[c.name] = [(n, LineString(pair[i]), list(borders[n][i])) for n, pair in edges.items()]; flat[c.name] = agreed(c, flat[c.name], [Kept(e, k) for _, e, k in lines[c.name]], middle[c.name], V['fine'])
    b, r = flat['body'], flat['ring']; called = dict(foot='lid', cant='side', flank='side', cheek='fender', capR='doorR'); thin = V['fine']
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (NOSE, TAIL))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', group(r, ['front', 'cheek']), 'front'); cut('paint', 'ring', group(r, ['lid', 'rear', 'flank']), 'rear')
    else:
        for chart, A in flat.items():
            names = metal[chart]; seams = [A[m].boundary & A[n].boundary for i, m in enumerate(names) for n in names[i + 1:]] + ([A['doorF'].boundary & A['doorR'].boundary] if chart == 'body' else [])
            for n, e, k in lines[chart]:  # the lines between the charts: a gap at the hood and at both bumpers, none over the edge of the lamps
                if n not in ('top R', 'join R', 'join F'): seams.append(LineString(k))
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            for n in names: cut('paint', chart, A[n], called.get(n, n), seam=seams)
    # ---- glass and what frames it
    if whole: cut('glass', 'body', b['dlo'], 'side'); cut('glass', 'body', b['quarter'], 'side'); cut('glass', 'body', b['shield'], 'shield'); cut('glass', 'body', b['back'], 'back')
    else:
        for n, g, P in (('doorF', b['dloF'], ('pane_S', 'pane_F')), ('doorR', b['dloR'], ('pane_R',)), ('side', b['quarter'], ('pane_Q',))): panes = [B[p].simplify(thin * 2) & g.buffer(-.004) for p in P]; rubber = (unary_union([p.buffer(SEAL, join_style='mitre') for p in panes]) & g).simplify(thin * 2) & g; cut('gloss', 'body', g - rubber, n); cut('seal', 'body', rubber - unary_union(panes), n); [cut('glass', 'body', p, n, .005 * near) for p in panes]; [wall('seal', 'body', p, .042, n) for p in panes if near]
        cut('gloss', 'body', b['dloS'], 'side')
        for n, by in (('shield', .030), ('back', .055)): snap = max(.004, thin * 1.5); clear = straight(K, 'body', (lambda g: filled(K, g, b[n], thin) if n == 'back' else g)(biggest(K.narrowed('body', B[n], by).simplify(thin) & b[n])), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), n); cut('glass', 'body', clear, n); wall('gloss', 'body', clear, .042, n)
    cut('gloss', 'body', b['post'], 'side'); cut('bright', 'body', b['wing'], 'side'); cut('bright', 'body', b['strip'], 'lid'); cut('trim', 'body', b['cowl'], 'cowl', .010 * near); cut('shadow', 'ring', r['apron'], 'rear'); cut('bright', 'ring', r['skid_R'], 'rear'); cut('shadow', 'ring', r['low'], 'front'); cut('bright', 'ring', r['skid'], 'front'); cut('bright', 'ring', r['trim'], 'front'); cut('bright', 'ring', r['strip'], 'front'); cut('bright', 'ring', r['frame'], 'front'); cut('shadow', 'body', b['sill'], 'side')
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    if not whole:
        for h in 'FR': cut('shadow', 'body', b['clad' + h], 'door' + h); cut('bright', 'body', B['bar'] & b['clad' + h].buffer(-.0035), 'door' + h, -.004, own=thin)
        cut('void', 'body', B['slot'], 'side', -.0042 if near else -.012, own=thin); cut('void', 'body', B['ditch'], 'roof', -.0030 if near else -.006, own=thin); cut('marker', 'ring', r['mark'], 'rear', size=.030); cut('light_reverse', 'ring', r['backing'], 'rear', piece='lamp'); cut('light_rear_L', 'ring', r['turn_R'], 'rear', piece='lamp')
    else: cut('light_reverse', 'ring', R['backing'], 'rear', -.006, own=thin, piece='lamp'); cut('light_rear_L', 'ring', R['turn_R'], 'rear', -.006, own=thin, piece='lamp')
    # ---- the openings in front and the lamps. Near by they are hollow; from afar their floors lie in the skin itself, on the same outlines, so that no gap is left round them, and what is in them lies `out` metres before it
    over, rim = (.0012, .0045) if near else (-.0135, 0)  # the clear cover of a lamp: with the skin; from afar before all that lies in it
    out = (0, .0065, .006)[level]
    if near:
        cut('void', 'ring', wider(r['grille'], .008) & nose_, 'front', .070, own=.004); wall('void', 'ring', r['grille'].simplify(.004), .070, 'front'); cut('void', 'ring', wider(r['net'], .008) & nose_, 'front', .060, own=.004); wall('void', 'ring', r['net'].simplify(.004), .060, 'front')
        cut('void', 'ring', wider(r['corner_F'], .004), 'front', .040, own=.003); wall('gloss', 'ring', r['corner_F'], .040, 'front')
        cut('housing', 'ring', wider(r['head'], .004) & nose_, 'front', .040, piece='lamp', own=.004); wall('dark', 'ring', r['head'], .040, 'front', 'lamp')
    else: cut('void', 'ring', r['grille'], 'front'); cut('void', 'ring', r['net'], 'front'); cut('void', 'ring', r['corner_F'], 'front'); cut('housing', 'ring', r['head'], 'front', piece='lamp')
    if not whole: K.cover('ring', r['head'].simplify(thin), 'front', over, rim); cut('silver', 'ring', R['fog'], 'front', .012 if near else -out, piece='lamp', own=thin); cut('gloss', 'ring', R['far_end'], 'front', .010 if near else -out, piece='lamp', own=thin)
    for h, name, red, brake in (('tail', 'side', 'red_out', 'brake_out'), ('tail_lid', 'lid', 'red_in', 'brake_in')):  # red glass in the skin itself, with the light let into it
        if whole: cut('marker', 'ring', r[h], name, piece='lamp'); cut('light_tail', 'ring', R[red], name, -out, piece='lamp', own=thin * .3); cut('light_brake', 'ring', R[brake], name, -out * 1.5, piece='lamp', own=thin * .3); continue
        bright, strip = (biggest(R[brake].simplify(thin) & r[h]), biggest(R[red].simplify(thin) & r[h])); cut('marker', 'ring', r[h] - strip, name, piece='lamp'); cut('light_tail', 'ring', strip - bright, name, piece='lamp'); cut('light_brake', 'ring', bright, name, piece='lamp')
    for role, k, at in (('light_drl', 'day', .0075), ('light_front_L', 'turn_F', .012), ('light_low', 'low_lamp', .016), ('light_high', 'high', .014)):
        cut(role, 'ring', R[k], 'front', at if near else -out, piece='lamp', own=thin * (.6 if near else 1 if level == 1 else .3), size=.0144 if role == 'light_drl' else None)
        if near: wall('silver' if role != 'light_drl' else 'dark', 'ring', R[k].simplify(thin * .6), at + .012, 'front', 'lamp', top=at, stands=True)
    for p in K.parts:  # what reaches the middle of the car ends there exactly, square to it: a hair more or less shows as a line down the glass and the paint
        on = np.abs(p['P'][:, 2]) < 4e-4
        if on.any(): p['P'], p['N'] = p['P'].copy(), p['N'].copy(); p['P'][on, 2] = 0; p['N'][on, 2] = 0; p['N'][on] = unit(p['N'][on] + 1e-12)
    return K


if __name__ == '__main__':  # python panels.py <picture.png>: the regions as a drawing, to see that they fit together
    import sys
    import shape
    from PIL import Image, ImageDraw
    S = shape.surface(); S.body.relief = S.ring.relief = RELIEF; print(S.look()); B, R, _ = outlines(S); im = Image.new('RGB', (2500, 1900), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4)
    for A, oy, ox, k in ((B, 900, 420, 430), (R, 1560, 60, 560)):
        for n, g in A.items():
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'lidpart', 'clad', 'gate', 'apron_all'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k, oy - q.y * k), n, fill='black')
        for n, g in A.items(): print(n, g.geom_type, round(g.area, 4), g.is_valid, [round(v, 2) for v in g.bounds] if not g.is_empty else 'EMPTY')
    im.save(sys.argv[1])
