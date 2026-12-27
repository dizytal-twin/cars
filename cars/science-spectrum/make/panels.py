"""Which line on the skin bounds which panel, and the sheets cut along them for each level (cut.py, made/sheet.py).

Every outline is drawn once and laid on the two charts of the skin. All levels are cut along these same outlines; a coarser one only takes fewer points on them.
The places were read from photographs: a line of a photograph is laid on the skin through the camera that took it."""
import numpy as np
from shape import COLUMNS, HUB, STATIONS  # first: it knows where made/ is
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from cut import GRID, X, Y, Z, Cut, Kept, View, agreed, along, biggest, cells, chains, curve, mirrored, picked, ring, side_of, straight
from sheet import Sheets, soft
from surface import smooth, unit

ARCH = .408  # radius of the openings for the wheels
MOULD = .477  # outer radius of the black moulding round them
GRIP = {'F': (1.398, 1.016, .022), 'R': (2.448, 1.039, .022)}  # the grips of the doors: x, y, how they lean
SEAL = .006  # the rubber round a pane


# ---- small forms the cage is too coarse for: how far the skin stands out
def flare(P, N, top=.077, over=.014):
    """round each wheel opening the black moulding stands out from the metal: over which way it comes down to it, and where it has"""
    out = np.zeros(P.shape[:-1])
    for h in 'FR':
        d = P[..., :2] - HUB[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH
        out += .0085 * smooth((top - far) / over) * smooth((far + .08) / .02) * smooth((P[..., 1] - .30) / .16)
    return out * smooth((P[..., 2] - .72) / .10)


def swell(P, N):
    """the same from 16 m on. The edge of the moulding lies on the step itself, and with the few points of that level some of them came to lie on top of it and some below: teeth all round. Here the metal comes down over a hand's breadth"""
    return flare(P, N, .200, .120)


def bowls(P, N):
    """what the hand goes into behind each grip"""
    out = np.zeros(P.shape[:-1])
    for x, y, lean in GRIP.values(): u, v = P[..., 0] - x, P[..., 1] - y - (P[..., 0] - x) * lean; out -= .016 * smooth((1 - np.sqrt((u / .078) ** 2 + (v / .040) ** 2)) / .60)
    return out * smooth((P[..., 2] - .6) / .1)


def eased(line, n=80):
    """one smooth curve through the few places that say where a fold runs: straight pieces would show in the stripes"""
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


FOLD = Crease([(.50, .908), (1.06, .945), (1.60, .960), (2.11, .958), (2.45, .955)], (0, 1), step(-.011, .046, .010), lambda x, y, z: smooth((y - .56) / .34) * smooth((x - .50) / .40) * smooth((2.46 - x) / .36) * smooth((z - .6) / .1), -1)  # the shoulder: under it the side falls in
BONNET = Crease([(-.55, .470), (-.30, .500), (-.05, .545), (.20, .610)], (0, 2), step(.0035, .080, .026), lambda x, y, z: smooth((y - .90) / .04) * smooth((x + .62) / .20) * smooth((.20 - x) / .42), -1)  # the line on each side of the hood, from the grille to the windscreen: its middle lies higher
CREASES = [(FOLD, 'flank', .52, 2.42, .27), (BONNET, 'top', -.55, .15, .06)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (flare, bowls, *(c[0] for c in CREASES))

# ---- the outlines: places in space (x, y, z), or seen from one side
# What was read shakes by some millimetres. So a line here is one of two things: straight sides with a round corner between them (bent), or one long curve of few controls that passes near what was read (fair).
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


# places seen from the side are (x, y), from in front or behind (z, y), from above (x, z); with three numbers they are places in space
SEAM = {'F': [(-.525, .907), (-.448, .845), (-.529, .762), (-.374, .700), (-.27, .640), (-.10, .56)], 'R': [(3.172, .930), (3.139, .756), (3.04, .66), (2.95, .56)]}  # where the ends of the car are parted from its sides: along the lamps, then where the bumpers end, into the wheel openings. The front one follows the lamp: along the lower edge of its arm to the notch, out to its corner, down along the lens
CAP = [(.138, 0), (.185, .021), (.45, .018), (.60, .006), (.642, 0)]  # outside the middle the hood ends a little behind the edge of the black face: how far across the car, how wide the strip is
HOOD_SIDE = [(-.125, .800), (0, .807), (.134, .808), (.194, .797), (.269, .771), (.346, .738)]
HOOD_REAR = [(.055, .002), (.066, .19), (.105, .38), (.190, .56), (.290, .68), (.42, .78)]
COWL = [(.118, .002), (.130, .19), (.174, .38), (.255, .56), (.355, .70), (.45, .79)]
SHIELD_SIDE = [(.20, .725), (.360, .706), (1.10, .600), (1.24, .592)]
HEADER = [(1.000, .002), (1.008, .19), (1.040, .39), (1.100, .58), (1.115, .66)]
RAIL = [(1.08, .601), (1.30, .600), (1.52, .592), (1.85, .589), (2.25, .586), (2.72, .583), (3.12, .592)]
GATE_TOP = [(3.115, .002), (3.112, .2), (3.098, .4), (3.078, .55), (3.055, .68)]
GATE_SIDE = [(3.035, 1.500, .600), (3.062, 1.451, .634), (3.262, 1.317, .667), (3.405, 1.225, .680), (3.538, 1.160, .691), (3.56, 1.11, .690)]  # the gap round the tailgate, from the roof down
LID = [(3.538, 1.162, .691), (3.584, .960, .672), (3.608, .780, .628), (3.640, .690, .580), (3.702, .655, .420), (3.721, .653, .200), (3.728, .653, .002)]  # and on, beside the lamp, a round corner, level under the plate
BACK_LOW = [(3.594, 1.188, .002), (3.589, 1.188, .279), (3.542, 1.197, .503), (3.405, 1.226, .684), (3.37, 1.235, .70)]
BACK_SIDE = [(.535, 1.52), (.553, 1.43), (.632, 1.21), (.640, 1.15)]  # beside the glass a black panel reaches to the gap (z, y)
DLO_TOP = [(.497, 1.144), (.602, 1.210), (.781, 1.317), (1.010, 1.426), (1.201, 1.497), (1.394, 1.538), (1.66, 1.551), (1.886, 1.550), (2.155, 1.540), (2.396, 1.522), (2.72, 1.490), (3.062, 1.452)]  # everything dark or bright between the pillars: its upper edge
BELT = [(.497, 1.144), (.553, 1.124), (.67, 1.114), (.968, 1.119), (1.31, 1.136), (1.60, 1.151), (2.00, 1.177), (2.37, 1.209), (2.70, 1.245), (3.06, 1.288), (3.262, 1.318)]  # its lower edge, where the bright strip lies
STRIP = .019  # how high the strip is
GARNISH = [(2.884, 1.472), (3.024, 1.302)]  # behind this line the strip opens into a bright triangle
DOOR = [(.594, 1.2), (.569, 1.134), (.536, 1.034), (.507, .944), (.505, .842), (.510, .705), (.515, .567), (.523, .45), (.536, .35), (.555, .262)], [(2.418, 1.537), (2.617, 1.224), (2.643, 1.127), (2.650, .915), (2.612, .775)]  # the front edge of the front door, the rear edge of the rear one down to the wheel; then it runs round the wheel
DOOR_ARC = .432
CLOSE = [(1.69, 1.62), (1.67, 1.545), (1.603, 1.152), (1.58, .951), (1.576, .669), (1.574, .281), (1.574, .18)]  # the gap between the doors
CLAD = [(.40, .345), (.555, .370), (.76, .440), (.95, .462), (1.20, .465), (1.60, .467), (2.20, .470), (2.36, .470)]  # below it the side is black
SILL_BAND = [(.565, .371), (.80, .404), (1.20, .436), (1.60, .460), (2.00, .474), (2.27, .479)], [(.565, .368), (1.06, .397), (1.60, .427), (2.00, .446), (2.27, .455)]  # the bright band in the black: its upper and its lower edge
FLAP = (2.892, 3.085, .935, 1.105, .034)  # the flap of the tank, on the left: x, y, how round
FACE_LOW = [(0, .638), (.285, .638), (.352, .622), (.410, .591), (.470, .589), (.640, .604), (.748, .628), (.784, .645), (.814, .698)]  # under the one black face that holds the grille and the lamps the bumper is painted (z, y)
FACE_ROUND = (.10, .02, .06, .06, .3, .02, .02, .1)
FRAME = [(-.639, .940, .642), (-.729, .822, .566), (-.700, .625, .741)]  # where the lamp meets the surround of the grille
DRL = [(-.250, .990, .774), (-.592, .936, .684), (-.722, .820, .596), (-.690, .650, .748)], [(-.676, .652, .768), (-.704, .820, .642), (-.580, .910, .714), (-.236, .975, .790)]  # the day light, a boomerang as broad all along: outer edge, inner edge
RIBS = [[(.672 + .019 * k, .834 + .024 * k), (.838 - .024 * k, .839 + .0125 * k), (.838 - .024 * k, .846 + .0125 * k), (.678 + .019 * k, .844 + .024 * k)] for k in range(3)]  # three bars over the lamps: the indicator
EYES = [[(.692, .818), (.826, .822), (.822, .765), (.733, .757)], [(.742, .744), (.819, .752), (.800, .690), (.772, .668)]]  # low beam over high beam
WING = [(0, .873), (.139, .873), (.171, .851), (.533, .860), (.558, .874), (.595, .895), (.601, .890), (.562, .845), (.533, .824), (.493, .819), (.246, .815), (0, .813)]  # the bright moulding over the grille, broader in the middle
NET = [(0, .806), (.549, .804), (.563, .796), (.703, .632), (.640, .615), (.470, .600), (.415, .602), (.357, .632), (.290, .649), (0, .649)]
MOUTH = [(0, .484), (.497, .480), (.424, .396), (.400, .372), (.363, .363), (0, .364)]
PAINT_LOW = [(0, .489), (.510, .486), (.640, .492), (.735, .487), (.795, .462), (.853, .405), (.885, .366)], [(-.47, .356), (-.36, .350)]
HOOK = [(.522, .484), (.434, .372), (.523, .334), (.780, .331), (.850, .362), (.812, .371), (.556, .373), (.517, .397), (.568, .486)]  # the silver L at the corner of the bumper
PIT = [(.578, .484), (.532, .402), (.566, .383), (.800, .381), (.800, .400), (.738, .472), (.700, .484)]  # and the opening it holds
BAR_LOW = [(0, 1.134), (.350, 1.133), (.462, 1.098), (.565, 1.053), (.625, 1.026), (.648, .996), (.664, .950)]  # under the band of the rear lamps the tailgate is painted (z, y)
TAIL_LOW = [(3.592, .955, .660), (3.514, .951, .731), (3.444, .957, .782), (3.396, .972, .803), (3.324, .994, .830), (3.189, 1.004, .861)]
BLACK_REAR = [(0, .820), (.40, .818), (.628, .770), (.746, .706), (.816, .612)], [(3.40, .590), (3.10, .570)]  # below it everything behind is black
RED_LID = [(.385, 1.151), (.684, 1.149), (.682, 1.138), (.560, 1.140), (.671, 1.078), (.668, 1.050), (.585, 1.094), (.480, 1.128)]  # the red of the lamp on the tailgate: along its upper and its lower edge, they meet in a point (z, y)
RED_SIDE = [[(.702, 1.140), (.744, 1.126), (.764, 1.104), (.702, 1.112)], [(.700, 1.102), (.770, 1.093), (.783, 1.068), (.698, 1.074)], [(.697, 1.064), (.788, 1.058), (.806, 1.030), (.838, 1.014), (.780, 1.014), (.694, 1.026)]]  # on the fender three bars, the lowest runs forward to the tip
WHITE = [(.690, 1.016), (.806, 1.006), (.800, .985), (.766, .967), (.684, .965)]
TURN_REAR = [(3.420, 1.112, .774), (3.385, 1.108, .793), (3.335, 1.050, .820), (3.362, 1.040, .812)]
TAIL_TOP = [(3.345, 1.095), (3.300, 1.060), (3.282, 1.051), (3.222, 1.048), (3.206, 1.040), (3.189, 1.004)]  # over its long tip the lamp steps down and runs level: the part above the edge of the band (x, y)
BELOW = [(0, .530), (.408, .523), (.441, .509), (.601, .438), (.743, .433), (.759, .451), (.733, .514), (.696, .560), (.427, .561), (.447, .577), (.513, .590), (.720, .593), (.751, .574), (.804, .448), (.735, .388), (.577, .388), (.409, .405), (0, .401)]  # the silver under the rear bumper: one ribbon, level in the middle, down, round the corner and back
RED_MARK = [(.445, .557), (.700, .557), (.729, .516), (.671, .518), (.617, .534), (.461, .543)]
NET_REAR = [(0, .550), (.420, .550), (.470, .539), (.617, .530), (.671, .514), (.730, .512), (.754, .452), (.740, .438), (.603, .443), (.443, .514), (.410, .529), (0, .536)]
APRON = [(0, .396), (.40, .399), (.577, .383), (.735, .383), (.80, .400), (.90, .37)]


def offset(q, by):
    """the curve q moved up by `by`"""
    q = np.asarray(q, float); return np.c_[q[:, 0], q[:, 1] + by]


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .80) & (np.arange(P.shape[1]) > S.row(6.8))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0]); behind_ = View(K, b, Z, Y, lambda P: (P[..., 0] > 3.24) & (np.arange(P.shape[1]) > S.row(5)))
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .55)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.10)); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.0); hold = lambda q: b.uv(dense(q, .02)); lay = lambda q: r.uv(dense(q, .01))
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, tailgate
    corner_ = b.U[0, S.row(7)]; q = b.U[0, S.row(7):]; z = b.at(q)[0][:, 2]; k = (z > CAP[0][0]) & (z < CAP[-1][0]); q, z = q[k][::3], z[k][::3]; B['cap'] = biggest(Polygon(np.vstack([q - [.2, 0], (q + np.c_[np.interp(z, *np.array(CAP).T) / .75, 0 * z])[::-1]])).buffer(0) & DB)
    hood_side = np.vstack([corner_ - [.5, 0], corner_, top(fair(HOOD_SIDE, 40, 5))]); hood_rear = top(curve(HOOD_REAR)); B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead) - B['cap'])
    low = top(curve(COWL)); edge = top(dense(bent(SHIELD_SIDE, (.08, .08)), .04)); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)); high = top(curve(HEADER)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .022)
    rail = top(curve(RAIL)); gate_top = top(curve(GATE_TOP)); g_side = b.uv(fair(GATE_SIDE, 60, 5)); B['roof'] = biggest(DB & side_of(high, behind) & side_of(gate_top, ahead) & side_of(rail, up)); B['gate'] = biggest(DB & side_of(gate_top, behind) & side_of(g_side, up, .2))
    glass_top = b.U[int(14.25 * S.h), ::-2] + [0, 0]; B['back'] = biggest(B['gate'] & side_of(glass_top, behind) & side_of(hold(fair(BACK_LOW, 40, 5)), ahead)); B['pane_B'] = biggest(B['back'] & side_of(behind_(fair(BACK_SIDE, 30, 4)), up, .1))
    # ---- the side: windows, doors, black foot, wheels
    q = flank(dense(bent(TAIL_TOP, (.03, .015, .012, .004)), .004)); B['tailtop'] = biggest(Polygon(np.vstack([q, [b.U[-1, S.row(7)] + [.1, -.02], q[0] + [.1, 0]]])).buffer(0) & DB - B['gate'])
    poly = lambda *q: Polygon(flank(np.vstack(q))).buffer(0); arc = lambda h, by, a, c, n=40: np.stack([HUB[h][0] + by * np.cos(np.linspace(a, c, n)), HUB[h][1] + by * np.sin(np.linspace(a, c, n))], 1)
    dlo_top, belt = fair(DLO_TOP[1:], 60, 7), fair(BELT[1:], 60, 7); dlo = biggest(poly(DLO_TOP[:1], dlo_top, [(3.25, 1.36), (3.30, 1.335)], belt[::-1]) - B['gate'].buffer(1e-6)); foot = np.array([(.555, .262), (1.0, .262), (1.6, .262), (2.32, .262)])
    a1 = np.arctan2(.262 - HUB['R'][1], -np.sqrt(DOOR_ARC ** 2 - (.262 - HUB['R'][1]) ** 2)) % (2 * np.pi); a0 = np.arctan2(.755 - HUB['R'][1], -np.sqrt(DOOR_ARC ** 2 - (.755 - HUB['R'][1]) ** 2)); rear = np.vstack([dense(bent(DOOR[1][:2] + DOOR[1][2:3], .06), .03), fair(DOOR[1][2:], 14, 4)[1:-1]])
    t = dlo_top[(dlo_top[:, 0] > .60) & (dlo_top[:, 0] < 2.41)]; doors = biggest(soft(poly(offset(t, .018), rear, arc('R', DOOR_ARC, a0, a1), dense(foot[::-1], .05), fair(DOOR[0], 40, 6)[::-1]), .008)); close = flank(fair(CLOSE, 90, 6)); B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind))
    dlo = biggest(dlo); B['dlo_F'], B['dlo_R'] = biggest(dlo & B['doorF']), biggest(dlo & B['doorR']); left = lambda q: side_of(flank(np.array(q, float)), ahead); right = lambda q: side_of(flank(np.array(q, float)), behind); rest_ = dlo - doors.buffer(2e-4); B['sail'] = biggest(rest_ & left([(1.0, 1.0), (1.0, 1.6)])); B['dlo_Q'] = biggest(rest_ & right([(2.2, 1.0), (2.2, 1.6)]))
    over = flank(offset(fair(BELT, 80, 8), STRIP)); clear = biggest((dlo & side_of(over, up)).buffer(-.011)); cut_ = lambda g, a, c: soft(biggest(clear & g & right(a) & left(c)), .012)
    B['pane_S'] = cut_(B['dlo_F'], [(.5, 1.0), (.5, 1.6)], [(.785, 1.1), (.795, 1.45)]); B['pane_F'] = cut_(B['dlo_F'], [(.812, 1.1), (.822, 1.45)], [(1.495, 1.10), (1.606, 1.60)]); B['pane_R'] = cut_(B['dlo_R'], [(1.668, 1.10), (1.768, 1.60)], [(2.462, 1.17), (2.322, 1.54)]); B['pane_Q'] = cut_(B['dlo_Q'], [(2.672, 1.17), (2.425, 1.52)], [(2.858, 1.488), (3.036, 1.272)])
    B['garnish'] = biggest(B['dlo_Q'] & right([(2.86, 1.502), GARNISH[0], GARNISH[1], (3.05, 1.27)])); turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h, by=ARCH: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + by * np.cos(turn), HUB[h][1] + by * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the ends of the car are parted from its sides. The same line on both charts
    row = S.row(7); seam = {h: dense(np.vstack([b.at(b.U[[0 if h == 'F' else -1], row])[0][:, :2], bent(np.vstack([b.at(b.U[[0 if h == 'F' else -1], row])[0][:, :2], SEAM[h]]), (.006, .012, .0015, .03, .05) if h == 'F' else (.3, .10, .05))[1:]]), .012) for h in 'FR'}; ends = {}
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; tops = ('cap', 'hood', 'cowl', 'shield', 'roof', 'gate', 'tailtop'); rest = lambda names: body - unary_union([B[k] for k in names]); under_ = lambda v, q: (lambda u: Polygon(np.vstack([u, u[-1:] + [0, -.8], u[:1] + [0, -.8]])).buffer(0))(v(q)); black = unary_union([under_(flank, fair(CLAD, 50, 6)), *(hole(flank, h, MOULD) for h in 'FR')])
    fend = np.vstack([flank(np.vstack([[(.555, .15)], fair(DOOR[0], 40, 6)[::-1]])), flank(np.array([DLO_TOP[1]])) + [0, .004], hold([(.497, 1.144, .756), (.42, 1.139, .742), (.355, 1.133, .738), (.30, 1.13, .72)])]); ahead_ = side_of(np.vstack([flank(np.vstack([[(.555, .15)], fair(DOOR[0], 40, 6)[:0:-1]])), hold([(.497, 1.146, .757), (.42, 1.139, .742), (.352, 1.133, .738), (.30, 1.13, .72)])]), ahead, .05)
    outer = rest((*tops, 'doorF', 'doorR', 'sail', 'dlo_Q')); B['fender'] = biggest(outer & ahead_ - black); B['side'] = biggest(outer - ahead_ - black); mid_ = [(1.5, .1), (1.5, 1.0)]; B['foot_F'], B['foot_R'] = biggest(outer & black & left(mid_)), biggest(outer & black & right(mid_)); B['clad_F'], B['clad_R'] = biggest(B['doorF'] & black), biggest(B['doorR'] & black); B['body'], B['wheels'] = body, wheels
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); nose_, tail_ = R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); on = lambda u, by: np.vstack([u[:1] + [by, 0], u]); below = lambda u: Polygon(np.vstack([u, u[-1:] + [0, -.8], u[:1] + [0, -.8]])).buffer(0); above = lambda u: Polygon(np.vstack([u, u[-1:] + [0, .8], u[:1] + [0, .8]])).buffer(0)
    face = lambda view, q, by=0.: soft(Polygon(view(np.maximum(dense([*q, q[0]])[:-1], [-9, -9]))).buffer(0), by); solid = lambda q, by=0.: soft(Polygon(lay([*q, q[0]])[:-1]).buffer(0), by)
    half = lambda view, q: Polygon(mirrored(view, r, np.maximum(dense(q), [.002, -9]))).buffer(0)  # from the middle of the car and back to it
    last = flank_r(np.array(SEAM['F'][2:3])); u = on(np.vstack([front(np.maximum(dense(bent(FACE_LOW, FACE_ROUND[:7])), [.002, 0])), last, last + [.3, 0]]), -.01); R['whole'] = biggest(nose_ & above(u)); f = lay(bent(FRAME, .012)); f = np.vstack([f[:1] + [0, .3], f, f[-1:] + [0, -.3]]); R['head'] = biggest(R['whole'] & side_of(f, behind)); R['face'] = biggest(R['whole'] - R['head'])
    dark = nose_ & unary_union([below(on(np.vstack([front(np.maximum(dense(bent(PAINT_LOW[0], (.5, .3, .08, .10, .05))), [.002, 0])), flank_r(np.array(PAINT_LOW[1]))]), -.01)), hole(flank_r, 'F', MOULD)]); R['mouth'] = biggest(half(front, bent(MOUTH, (.012, .05, .03, .04))) & dark); R['low'] = biggest(dark - R['mouth']); R['front'] = biggest(nose_ - unary_union([R[k] for k in ('whole', 'mouth', 'low')]))
    R['wing'] = biggest(half(front, bent(WING, (.012, .02, .03, .02, .002, .002, .05, .05, .2, .4))) & R['face']); R['net'] = biggest(half(front, bent(NET, (.008, .012, .012, .2, .06, .02, .06, .10))) & R['face'] - R['wing'].buffer(.004)); R['hook'] = biggest(face(front, HOOK, .003) & R['low']); R['pit'] = biggest(face(front, PIT, .006) & R['low'] - R['hook'].buffer(.002))
    shell = R['head'].buffer(-.0045); R['drl'] = biggest(solid(np.vstack([bent(DRL[0], .010), bent(DRL[1], .008)]), .002) & shell); R['ribs'] = [biggest(face(front, q) & shell) for q in RIBS]
    for i, q in enumerate(EYES): R[f'eye{i}'] = biggest(face(front, q, .006) & shell)
    g = lay(np.vstack([bent(LID[:2] + LID[2:3], .2), fair(LID[2:], 40, 6)[1:]])); lid = biggest(tail_ & Polygon(np.vstack([g[:1] + [0, .4], g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0)); R['lidpart'] = lid
    u = np.vstack([back(np.maximum(dense(bent(BAR_LOW, (.25, .4, .06, .05, .05))), [.002, 0])), [r.uv(np.array([[3.575, .950, .662]]))[0] + [-.3, 0]]]); R['bar_R'] = biggest(lid & above(on(u, .01))); u = lay(fair(TAIL_LOW, 40, 5)); R['tail'] = biggest(tail_ & above(np.vstack([r.U[corner['R'], -1][None] + [-.05, 0], u[::-1], u[:1] + [.05, 0]])) - lid); u = on(np.vstack([back(np.maximum(dense(bent(BLACK_REAR[0], (.5, .5, .4))), [.002, 0])), flank_r(np.array(BLACK_REAR[1]))]), .01); dark = tail_ & unary_union([below(u), hole(flank_r, 'R', MOULD)])
    R['lid_low'] = biggest(lid & dark); R['lid'] = biggest(lid - R['bar_R'] - dark); R['apron'] = biggest((tail_ - lid) & below(on(back(np.maximum(dense(bent(APRON, .05)), [.002, 0])), .01))); R['rear_low'] = biggest(dark - lid - R['apron']); R['rear'] = biggest(tail_ - lid - dark - R['tail'])
    R['below'] = biggest(half(back, bent(BELOW, (.03, .03, .04, .03, .03, .02, .02, .002, .01, .02, .04, .03, .04, .04, .06, .06))) & R['rear_low']); R['net_R'] = biggest(half(back, NET_REAR) & R['rear_low'] - R['below'].buffer(.002)); R['red_mark'] = biggest(face(back, RED_MARK, .002) & R['rear_low'] - R['below'].buffer(.001))
    R['red_lid'] = biggest(face(back, RED_LID, .0015) & R['bar_R'].buffer(-.002)); shell = R['tail'].buffer(-.003); R['white'] = biggest(face(back, WHITE, .004) & shell); R['turn_R'] = biggest(solid(TURN_REAR, .002) & shell)
    for i, q in enumerate(RED_SIDE): R[f'red{i}'] = biggest(face(back, q, .002) & shell - R['turn_R'].buffer(.004) - R['white'].buffer(.003))
    return B, R, edges


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.36, fine=.0012, sag=.0036, bend=.120, turn=.13, rows='all', cells=(.055, .038)), dict(step=.95, fine=.013, sag=.016, bend=.26, turn=.36, rows='few'), dict(step=1.2, fine=.019, sag=.030, bend=np.inf, rows='far')]


HATCH = (1.02, .86)  # heights at which the hatch has points of its own from afar


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .55); top = View(K, b, X, Z, lambda P: (P[..., 1] > .80) & (np.arange(P.shape[1]) > S.row(5.2))); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.0); many = rows == 'all'; body, band = [], []
    for col, gap in ((5, (.45, .30)), (6.4, (.50, .40))) if not many else (): line = b.U[int(4.5 * S.h):int(17.5 * S.h):4, int(round(S.row(col)))]; body.append((line, gap[rows == 'few']))  # from afar the points lie where the skin turns: under the windows and on the shoulder
    if not many: x = np.linspace(.55, 2.25, 60); body.append((flank(np.stack([x, 0 * x + .72], 1)), .38))
    if rows == 'far':
        for h in 'FR': t = np.linspace(.35, np.pi - .35, 40); body.append((flank(np.stack([HUB[h][0] + (ARCH + .11) * np.cos(t), HUB[h][1] + (ARCH + .11) * np.sin(t)], 1)), .30))
        return dict(body=body, ring=band)
    for h in 'FR':
        for k in ((.056, .084, .120) if many else (.090,)): t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .085 if many else .33; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    if many: body += [(b.U[i, S.row(5):S.row(0) + 1][::4], .09) for i in (-10, -6)]  # the lip above the tail lamps, where the skin turns down within a few millimetres
    if not many: z = np.linspace(.20, .62, 30); band += [(back(np.stack([z, 0 * z + y], 1)), .30) for y in HATCH]  # over the hatch, or one long triangle darkens its middle
    see = dict(flank=(flank, body), top=(top, body))
    for c, view, u0, u1, gap in CREASES: see_, into = see[view]; into += [(see_(q), gap if many else max(gap * 2, .20)) for q in c.rows(u0, u1, not many)]
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1.02, .70, .40): t = np.linspace(0, 2 * np.pi, 41); u, v = .078 * k * np.cos(t), .040 * k * np.sin(t); body.append((flank(np.stack([gx + u, gy + v + u * lean], 1)), .036 if k > .5 else .05))
        z = np.linspace(.03, .62, 30); band += [(back(np.stack([z, 0 * z + y], 1)), .13) for y in (1.06, .98, .90, .87, .845, .82)]; z = np.linspace(.03, .74, 30); band += [(back(np.stack([z, 0 * z + y], 1)), .10) for y in (.63, .58)]
    body += [(b.U[int(s_ * S.h), S.row(0):int(S.row(3.4)):-2], .09 if many else .35) for s_ in ((13.55, 13.8, 13.94, 14, 14.06, 14.2) if many else (14,))]  # the edge over the rear window
    return dict(body=body, ring=band)


def tiled(whole, regions):
    """tiled of made/cut.py; but where a region runs along the edge of the one it lies in, the grid leaves lines without area beside it, at which that one stops: here they are dropped"""
    from shapely import set_precision
    flat = lambda g: unary_union([p for p in getattr(g, 'geoms', [g]) if isinstance(p, Polygon)]); whole = set_precision(whole, GRID); out, used = {}, Polygon()
    for n, g in regions.items():
        g = flat(shapely.intersection(biggest(set_precision(g, GRID)), whole, grid_size=GRID)); h = flat(shapely.difference(g, used, grid_size=GRID)); out[n] = biggest(h); lost = [p for p in getattr(h, 'geoms', [h]) if p.area > 4e-4 and p.area < out[n].area]; used = flat(shapely.union(used, out[n], grid_size=GRID))
        for p in lost[:3]: print(f'tiled: {n} loses {p.area * 1e4:.0f} cm2 round ({p.centroid.x:.2f}, {p.centroid.y:.2f}) to a neighbour')
    for _ in range(3):
        left = [p for p in getattr(flat(shapely.difference(whole, flat(shapely.union_all(list(out.values()), grid_size=GRID)), grid_size=GRID)), 'geoms', [])] or [p for p in [flat(shapely.difference(whole, flat(shapely.union_all(list(out.values()), grid_size=GRID)), grid_size=GRID))] if p.area > 0]
        if not left: break
        for p in left: n = max(out, key=lambda k: p.boundary.intersection(out[k].boundary.buffer(GRID)).length); out[n] = biggest(flat(shapely.union(out[n], p, grid_size=GRID)))
    return out


def wider(g, by):
    """a little larger all round, without new points: what lies behind an opening reaches past its edge"""
    return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def across(K, g, by):
    """the strip along the middle of the car as long as the opening g there: the frame round it and the glass in it have other points on that line, and slivers would be left between them"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < 1e-6]; return substring(m, min(at), max(at)).buffer(by, cap_style='flat') if at else Polygon()


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (swell, FOLD, BONNET), (swell,))[level]
    K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, V['rows']); whole, near = level == 2, level == 0; rough = dict(void=8 if near else 2.5, dark=8, marker=2, glass=1.0, trim=2.5, gloss=1.6 if near else 2.5); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

    def cut(role, chart, g, name, depth=0., seam=None, size=None, piece=None, own=0., n_=None):
        """own: this outline belongs to the part alone: it is thinned here"""
        if g.is_empty: return
        old, n = (K.sag, K.bend), len(K.parts); K.sag, K.bend = (0, .010 if role != 'satin' else .005, .022)[level] if not near and chart == 'ring' and role != 'paint' else old[0] * rough.get(role, 1), V['bend'] * (1 if near or n_ != 'strip' else 2.5) if role == 'paint' else np.inf; g = g.simplify(own) if own else g
        K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name=name, follow=role == 'paint', **(dict(seam=seam) if seam is not None else {}), **(dict(size=size) if size else {})); K.sag, K.bend = old
        if piece: K.parts[n:] = [dict(p, piece=piece) for p in K.parts[n:]]
        if n_ == 'strip':  # along its lower edge, where the skin turns down, a few slivers between points of the edge come out the wrong way round
            for p in K.parts[n:]: P, F = p['P'], p['F'].copy(); off = (np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) * p['N'][F].mean(1)).sum(1) < 0; F[off] = F[off][:, ::-1]; p['F'] = F

    def wall(role, chart, g, floor, name, piece=None, top=0., stands=False):
        """the sides of a hollow, seen from inside it; stands: the sides of something that stands in a hollow, seen from outside it"""
        n = len(K.parts); K.wall(role, chart, g, top, floor, name); K.parts[n:] = [dict(p, **(dict(N=-p['N'], F=p['F'][:, ::-1]) if stands else {}), **(dict(piece=piece) if piece else {})) for p in K.parts[n:]]

    # ---- the regions that lie in the skin itself, with points they agree on
    ring_nose, ring_tail = ('head', 'face', 'mouth', 'low', 'front'), ('tail', 'bar_R', 'lid_low', 'rear_low', 'apron', 'lid', 'rear'); lids = [p for p in (B['gate'] - B['back']).geoms if p.area > .01]; own_body = dict(dloF=B['dlo_F'], dloR=B['dlo_R'], dloQ=B['dlo_Q'], sail=B['sail'], back=B['back'], shield=B['shield'], clad_F=B['clad_F'], clad_R=B['clad_R'], foot_F=B['foot_F'], foot_R=B['foot_R'], doorF=B['doorF'] - B['dlo_F'] - B['clad_F'], doorR=B['doorR'] - B['dlo_R'] - B['clad_R'], tailtop=B['tailtop'], cap=B['cap'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=max(lids, key=lambda p: -p.centroid.x), strip=max(lids, key=lambda p: p.centroid.x), fender=B['fender'], side=B['side'])
    flat = dict(body=tiled(B['body'], own_body), ring=tiled(R['nose'], {k: R[k] for k in ring_nose}) | tiled(R['tail_whole'], {k: R[k] for k in ring_tail})); lines = {}
    metal = dict(body=['hood', 'fender', 'roof', 'lid', 'strip', 'doorF', 'doorR', 'side'], ring=['front', 'lid', 'rear']); dark_ = dict(body=dict(clad_F='doorF', clad_R='doorR', foot_F='side', foot_R='side', cap='front'), ring=dict(low='front', lid_low='lid', rear_low='rear')); grid = {}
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
    if level == 1:  # on the middle of the car the hatch has points at the same heights: with none there, or some beside it, one narrow triangle runs down it as a dark line
        m = S.ring.U[-1]; P = S.ring.at(m)[0]; m, P = (A[P[:, 0] > 3.0] for A in (m, P)); q = np.array(flat['ring']['lid'].exterior.coords); on = LineString(m).distance(shapely.points(q)) < 1e-4; k = next(i for i in range(len(q) - 1) if on[i] and on[i + 1]); lo, hi = (S.ring.at(q[[i]])[0][0, 1] for i in (k, k + 1)); new = [m[np.abs(P[:, 1] - y).argmin()] for y in sorted(HATCH, reverse=lo > hi) if min(lo, hi) + .02 < y < max(lo, hi) - .02]
        flat['ring']['lid'] = Polygon(np.vstack([q[:k + 1], *[n[None] for n in new], q[k + 1:]]))
    b, r = flat['body'], flat['ring']; thin = V['fine']; near_ = lambda g, by: straight(K, 'ring', g, by)
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (ring_nose, ring_tail))  # the two halves of the band with the few points of this level
    # overlays: regions that lie in one of the flat ones; what is under them is cut away near by and lies under them from afar
    lies = dict(face=('wing', 'net'), low=('hook', 'pit'), rear_low=('below', 'net_R', 'red_mark'), bar_R=('red_lid',), tail=('red0', 'red1', 'red2', 'white', 'turn_R')); cutout = {k: biggest(R[k].simplify(thin * .5) & r[h]) for h, names in lies.items() for k in names} if near else {}
    without = lambda h: r[h] - unary_union([cutout[k] for k in lies[h]]) if near else r[h]
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', group(r, ['lid', 'rear']), 'rear'); cut('gloss', 'body', group(b, ['clad_F', 'clad_R', 'foot_F', 'foot_R']), 'side'); cut('gloss', 'body', b['cap'], 'front'); cut('gloss', 'ring', r['low'], 'front'); cut('gloss', 'ring', group(r, ['lid_low', 'rear_low']), 'rear')
    else:
        for chart, A in flat.items():
            names = metal[chart] + list(dark_[chart]); seams = [A[m].boundary & A[n].boundary for i, m in enumerate(names) for n in names[i + 1:] if {m, n} not in ({'front', 'low'}, {'fender', 'foot_F'}, {'side', 'foot_R'}, {'doorF', 'clad_F'}, {'doorR', 'clad_R'}, {'rear', 'rear_low'}, {'lid', 'lid_low'}, {'foot_F', 'foot_R'})]
            for n, e, k in lines[chart]:  # the lines between the charts: a gap along both bumpers
                if n.startswith('seam'): seams.append(LineString(k))
            if chart == 'body': seams += [A[m].boundary & A[n].boundary for m, n in (('sail', 'doorF'), ('dloQ', 'doorR'), ('dloQ', 'dloR'), ('sail', 'dloF'), ('hood', 'cowl'), ('dloF', 'dloR'), ('side', 'tailtop'))]
            else: seams += [r['tail'].boundary & r['bar_R'].boundary, r['head'].boundary & r['face'].boundary]
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            for n in metal[chart]: cut('paint', chart, A[n], 'lid' if n == 'strip' else n, seam=seams, n_=n)
            for n, name in dark_[chart].items(): cut('gloss', chart, without(n) if chart == 'ring' and n in lies else A[n], name, seam=seams)
    # ---- glass and what frames it
    if whole: [cut('glass', 'body', b[n], name) for n, name in (('dloF', 'side'), ('dloR', 'side'), ('dloQ', 'side'), ('shield', 'shield'), ('back', 'back'))]; cut('gloss', 'body', b['sail'], 'side')
    else:
        for n, g, P in (('doorF', b['dloF'], ('pane_S', 'pane_F')), ('doorR', b['dloR'], ('pane_R',)), ('side', b['dloQ'], ('pane_Q',))): panes = [B[p].simplify(thin * 2) for p in P]; rubber = (unary_union([p.buffer(SEAL, join_style='mitre') for p in panes]) & g).simplify(thin * 2); cut('gloss', 'body', g - rubber, n); cut('seal', 'body', rubber - unary_union(panes), n); [cut('glass', 'body', p, n, .005 * near) for p in panes]; [wall('seal', 'body', p, .040, n) for p in panes if near]
        for n, by, name in (('shield', .028, 'shield'), ('back', .030, 'back')): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B['pane_B'] if n == 'back' else B[n], by).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), name); cut('glass', 'body', clear, name); wall('gloss', 'body', clear, .042, name)
        cut('gloss', 'body', b['sail'], 'side')
    cut('satin', 'body', B['garnish'], 'side', (-.0022, -.004, -.008)[level], own=thin)
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near); cut('shadow', 'ring', r['apron'], 'rear')
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    # ---- the black face, the mouth, the openings at the corners of the bumper
    over, rim = (.0010, .0045) if near else (-.006, 0); out = (0, .008, .012)[level]
    cut('gloss', 'ring', without('face') if near or whole else r['face'] - R['net'].simplify(thin).buffer(-.020, join_style='mitre').simplify(thin), 'front')  # under the net of the grille there is nothing: the two would lie too close to tell apart
    if near:
        for k, deep in (('net', .055), ('mouth', .060), ('pit', .035)): g = cutout.get(k, r.get(k)); cut('void', 'ring', near_(wider(g, .006) & nose_, .004), 'front', deep, own=.003); wall('void', 'ring', g, deep, 'front')
        cut('chrome', 'ring', cutout['wing'], 'front', size=.03); cut('satin', 'ring', cutout['hook'], 'front', size=.03)
        g = cutout['net_R']; cut('void', 'ring', near_(wider(g, .004) & tail_, .004), 'rear', .018, own=.003); wall('void', 'ring', g, .018, 'rear'); cut('satin', 'ring', cutout['below'], 'rear', size=.03); cut('marker', 'ring', cutout['red_mark'], 'rear', piece='lamp')
    else:
        cut('void', 'ring', r['mouth'], 'front')
        for role, k, name in (('void', 'net', 'front'), ('chrome', 'wing', 'front'), ('satin', 'hook', 'front'), ('satin', 'below', 'rear'), ('marker', 'red_mark', 'rear')): cut(role, 'ring', near_(R[k].simplify(thin), .02) if k in ('net', 'wing', 'below') else R[k], name, -out * dict(wing=1.6, net=1.2).get(k, 1), own=thin)
    # ---- the head lamps
    if near: cut('housing', 'ring', wider(r['head'], .004) & nose_, 'front', .030, piece='lamp', own=.003); wall('dark', 'ring', r['head'], .030, 'front', 'lamp'); K.cover('ring', r['head'].simplify(thin), 'front', over, rim)
    else: cut('housing', 'ring', r['head'], 'front', piece='lamp')
    for role, k, at in (('light_drl', 'drl', .006), ('light_low', 'eye0', .016), ('light_high', 'eye1', .016)):
        cut(role, 'ring', R[k], 'front', at if near else -out, piece='lamp', own=thin * (.6 if near else 1), size=.030 if k == 'drl' else None)
        if near: wall('silver' if k != 'drl' else 'dark', 'ring', R[k].simplify(thin * .6), at + (.010 if k != 'drl' else .015), 'front', 'lamp', top=at, stands=True)
    for g in R['ribs'] if level < 2 else R['ribs'][1:2]: cut('light_front_L', 'ring', g, 'front', .012 if near else -out, piece='lamp', own=thin, size=.012)
    # ---- behind: black glass in the skin itself, with the lights let into it
    cut('gloss', 'body', b['tailtop'], 'side', piece='lamp')
    for h, name in (('tail', 'side'), ('bar_R', 'lid')):
        cut('gloss', 'ring', without(h), name, piece='lamp')
        for k in lies[h]: cut(dict(white='light_reverse', turn_R='light_rear_L').get(k, 'light_tail'), 'ring', cutout[k] if near else R[k], name, 0 if near else -out, piece='lamp', own=0 if near else thin * .7, size=.020)
    for p in K.parts:  # what reaches the middle of the car ends there exactly, square to it: a hair more or less shows as a line down the glass and the paint
        on = np.abs(p['P'][:, 2]) < 4e-4
        if on.any(): p['P'], p['N'] = p['P'].copy(), p['N'].copy(); p['P'][on, 2] = 0; p['N'][on, 2] = 0; p['N'][on] = unit(p['N'][on] + 1e-12)
    return K


if __name__ == '__main__':  # python panels.py <picture.png>: the regions as a drawing, to see that they fit together
    import sys
    import shape
    from PIL import Image, ImageDraw
    S = shape.surface(); S.body.relief = S.ring.relief = RELIEF; print(S.look()); B, R, _ = outlines(S); im = Image.new('RGB', (2300, 1900), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4)
    c = S.body.at(S.body.U[0, S.row(12):S.row(7)][::12])[0]; print('front edge of the chart of the side', c.round(3).tolist())
    for A, oy, ox, k in ((B, 760, 420, 400), (R, 1500, 60, 520)):
        for n, g in A.items():
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'lidpart', 'strips', 'ribs'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k - 1150 * (A is R and g.centroid.x > 2.6), oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k - 1150 * (A is R and g.centroid.x > 2.6), oy - q.y * k), n, fill='black')
        for n, g in A.items():
            if n not in ('strips', 'ribs'): print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
