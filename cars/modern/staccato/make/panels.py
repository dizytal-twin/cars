"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places seen from above (x, z), from the side (x, y), from in front or behind (z, y) or in space (x, y, z), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them. To alter the car by hand move these places: each line says what it is.
The places were read from photographs, laid on the skin through the camera of each, and written as straight lines, arcs and curves of few points."""
import numpy as np
from scipy.spatial import cKDTree
from shape import COLUMNS, HUB, STATIONS  # first: it knows where made/ is
import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from sheet import Sheets, soft
from surface import smooth, unit
from cut import GRID, Cut, Kept, View, X, Y, Z, agreed, along, biggest, cells, chains, curve, mirrored, picked, side_of, straight, tiled

ARCH = .408  # radius of the openings for the wheels
SEAL = .010  # how broad the dull black rubber is between the glass of a side window and the bright black frame round it
GRIP = {'F': (1.285, 1.074, .0), 'R': (1.618, 1.078, .0)}  # the handles: x, y, how they lean; the front one lies across, the one of the sliding door stands upright
BOWL = {'F': (.076, .070), 'R': (.040, .078)}  # half as long and half as high as the hollow behind each


def calm(q, n=60, d=3):
    """a long quiet line near a few places, not through each: they were read from pictures and are off by some millimetres, and no sheet is pressed or cut along a line that wavers so"""
    q = np.asarray(q, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t /= t[-1]; w = np.ones(len(t)); w[[0, -1]] = 5; return np.stack([np.polyval(np.polyfit(t, c, min(d, len(t) - 1), w=w), np.linspace(0, 1, n)) for c in q.T], 1)


def arch(q, n=60):
    """a line across the car (x, z), the same on both sides: even powers of z"""
    x, z = np.asarray(q, float).T; A = np.stack([1 + 0 * z, z ** 2, z ** 4], 1); c = np.linalg.lstsq(A, x, rcond=None)[0]; v = np.linspace(z[0], z[-1], n); return np.stack([np.stack([1 + 0 * v, v ** 2, v ** 4], 1) @ c, v], 1)


def out_(q): return np.array(q, float)


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def swell(P, N):
    """the doors lie a little further in than the lines of the skin say, and the fender stands out round each wheel, up to a soft edge a hand's breadth and more over it. Behind the rear wheel that edge runs on as a line to the tail lamp"""
    x, y = P[..., 0], P[..., 1]; f = .668 - np.hypot(x - HUB['F'][0], y - HUB['F'][1]); r = np.where(x < HUB['R'][0], .672 - np.hypot(x - HUB['R'][0], y - HUB['R'][1]), HUB['R'][1] + .672 + (x - HUB['R'][0]) * .088 - y)
    edge = 1 - (1 - smooth((f + .055) / .11)) * smooth((x + .28) / .46)  # towards the lamp there is no edge: the fender runs up to its shoulder as one face, and the line grows out of it over the wheel
    return (.0085 * (edge + smooth((r + .035) / .07)) - .0070) * smooth((y - .30) / .25) * smooth((P[..., 2] - .70) / .15)


def flare(P, N):
    """a narrow flat lip round the rear wheel opening; in front the fender runs on to the opening as one face, with the edge of `swell` as its only line"""
    out = np.zeros(P.shape[:-1])
    for h in 'R': d = P[..., :2] - HUB[h]; off = np.hypot(d[..., 0], d[..., 1]) - ARCH; out += .0035 * smooth((.060 - off) / .024) * smooth((off + .08) / .02) * smooth((P[..., 1] - .30) / .10)
    return out * smooth((P[..., 2] - .60) / .12)


def bowls(P, N):
    """what the hand goes into behind the handles"""
    out = np.zeros(P.shape[:-1])
    for h, (x, y, _) in GRIP.items(): a, b = BOWL[h]; out -= .017 * smooth((1 - np.sqrt(((P[..., 0] - x) / a) ** 2 + ((P[..., 1] - y) / b) ** 2)) / .60)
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


BONNET = Crease([(-.72, .335), (-.45, .385), (-.13, .445)], (0, 2), step(.0055, .040, .012), lambda x, y, z: smooth((y - .96) / .06) * smooth((-.02 - x) / .14), -1)  # the line on each half of the hood
WAIST = Crease([(0, 1.063), (.45, 1.071), (.80, 1.084)], (2, 1), step(.0045, .040, .015), lambda x, y, z: (x > 3.6) * smooth((.93 - z) / .10) * smooth((y - .62) / .30), -1)  # the line of the side runs on over the tailgate: below it the metal stands out
NICHE = Crease([(.68, .318), (.72, .372), (.80, .398), (.93, .400), (1.00, .392)], (1, 2), step(-.0085, .060, .020), lambda x, y, z: (x > 3.6) * smooth((y - .650) / .110) * smooth((.962 - y) / .040), -1)  # the hollow round the number plate (y, z)
SKIRT = Crease([(.40, .524), (1.5, .538), (2.90, .556)], (0, 1), step(.0040, .030, .010), lambda x, y, z: smooth((z - .75) / .1) * smooth((x - .30) / .05) * smooth((2.95 - x) / .05) * smooth((y - .36) / .08), -1)  # the lower part of the doors stands out a little
LIP = Crease([(0, .492), (.45, .490), (.93, .492)], (2, 1), step(.0065, .010, .003), lambda x, y, z: (x < -.2) * smooth((y - .36) / .08), -1)  # the narrow step across the front bumper, from one wheel to the other
CREASES = [(BONNET, 'top', -.72, -.14, .12), (WAIST, 'back', .003, .80, .09), (NICHE, 'back', .70, .975, .05), (SKIRT, 'flank', .43, 2.80, .17), (LIP, 'front', .003, .80, .09)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (swell, flare, bowls, *(c[0] for c in CREASES))

# ---- the outlines. Side view (x, y)
GAP_F = [(.458, .20), (.457, .33), (.447, .42), (.420, .53), (.378, .66), (.342, .80), (.327, .95), (.327, 1.08), (.327, 1.215)]  # fender and front door, up to the small window
DOOR_TOP = [(.327, 1.215), (.395, 1.330), (.470, 1.440), (.570, 1.545), (.712, 1.655), (.886, 1.745), (1.10, 1.808), (1.30, 1.834), (1.474, 1.840)]  # its front edge along the small window and up beside the windscreen
GAP_B = [(1.556, .20), (1.550, .33), (1.540, .50), (1.525, .65), (1.500, .80), (1.475, .95), (1.462, 1.10), (1.455, 1.25), (1.452, 1.43), (1.460, 1.65), (1.476, 1.90)]  # front door and sliding door
GAP_C = [(2.650, .20), (2.659, .35), (2.671, .50), (2.684, .65), (2.692, .80), (2.692, .95), (2.687, 1.10), (2.680, 1.25), (2.660, 1.54), (2.640, 1.80), (2.634, 1.90)]  # sliding door and side
CAP = [(1.40, 1.841), (1.90, 1.847), (2.30, 1.848), (2.75, 1.845)]  # above the sliding door
GAP_T = dict(top=[(3.715, .002), (3.718, .25), (3.728, .5), (3.740, .64)], side=[(3.757, 1.842), (3.785, 1.826), (3.820, 1.790), (3.862, 1.710), (3.905, 1.610), (3.965, 1.470), (4.020, 1.325), (4.060, 1.220)])  # round the tailgate: across the roof (x, z), down the corner (x, y)
WIN_F = dict(low=[(.352, 1.222), (.60, 1.238), (.90, 1.262), (1.10, 1.287)], corner=[(1.10, 1.287), (1.22, 1.318), (1.312, 1.385), (1.345, 1.490)], back=[(1.345, 1.490), (1.386, 1.772)], top=[(1.386, 1.772), (1.20, 1.764), (1.02, 1.730), (.84, 1.672), (.68, 1.592), (.55, 1.500)], front=[(.55, 1.500), (.47, 1.405), (.352, 1.222)])  # round the glass of the front door
WIN_R = dict(front=[(1.572, 1.815), (1.572, 1.236)], low=[(1.572, 1.236), (2.55, 1.250), (3.62, 1.281)], corner=[(3.62, 1.281), (3.705, 1.310), (3.752, 1.395), (3.762, 1.500)], back=[(3.762, 1.500), (3.742, 1.620), (3.700, 1.740), (3.655, 1.793), (3.590, 1.806)], top=[(3.590, 1.806), (2.60, 1.820), (1.572, 1.815)])  # round the glass behind, one long field from the middle post to the tail
SAIL = [(.30, 1.10), (.655, 1.10), (.655, 1.22), (.700, 1.70), (.30, 1.70)]  # the black corner the mirror stands on
TRI = [(.170, 1.250), (.152, 1.222), (.180, 1.198), (.290, 1.192), (.327, 1.215), (.395, 1.330), (.445, 1.405), (.425, 1.412)]  # the small window before the door
FOOT = [(.40, .302), (1.5, .324), (2.90, .345)]  # below the doors
SLOT = .0050  # the rail of the sliding door is only a shadow this high under the lower edge of the rear side glass: it lies against the frame of the glass along its whole length
REPEATER = [(.214, 1.060), (.224, 1.075), (.303, 1.079), (.311, 1.071), (.311, 1.037), (.302, 1.031), (.246, 1.041)]  # the small lamp on the fender, before the door
FLAP = [(2.885, 1.055), (3.035, 1.060), (3.062, 1.000), (3.052, .915), (2.915, .912), (2.893, .985)]  # over the tank, on the left
SEAM = {'F': ([(-.292, 1.045), (-.322, .98), (-.350, .90), (-.368, .82), (-.376, .74), (-.376, .672)], [(-.376, .672), (-.30, .670), (-.17, .666)]), 'R': ([(3.857, 1.235), (3.850, 1.10), (3.838, .95), (3.828, .80), (3.828, .562)], [(3.828, .562), (3.72, .557), (3.60, .553), (3.45, .548)])}  # where the bumpers end on the side; the first part of each lies in one piece of metal, just inside the end of the chart of the body
CHEEK = [(-.300, 1.056), (-.349, .964), (-.416, .863), (-.476, .775), (-.519, .728), (-.502, .699), (-.465, .678), (-.376, .672)]  # in front the fender reaches on to the slanting end of the lamp
# in front, in space or (z, y)
CHROME = dict(top=[(.002, .985), (.30, .985), (.556, .985)], side=[(.556, .985), (.553, .960), (.500, .822), (.470, .775)], corner=[(.470, .775), (.450, .752), (.400, .7395)], low=[(.400, .7395), (.002, .737)])  # round the grille
MESH = dict(top=[(.002, .950), (.30, .951), (.535, .953)], side=[(.535, .953), (.480, .818), (.452, .783)], corner=[(.452, .783), (.433, .764), (.385, .7555)], low=[(.385, .7555), (.002, .753)])  # what it frames
BAR = [(.055, .869), (.30, .867), (.505, .876), (.481, .833), (.30, .831), (.055, .829)]  # the bright bar across it
BROW = [(.002, .706), (.25, .704), (.425, .698), (.510, .703), (.590, .714)]  # where the piece between the lamps ends over the bumper
INTAKE = dict(end=[(.425, .698), (.402, .660), (.350, .641)], low=[(.350, .641), (.20, .637), (.002, .637)])  # the slot under it
HEAD = dict(inner=[(-.725, .712, .579), (-.679, .806, .632), (-.609, .897, .681), (-.508, .989, .728)], top=[(-.508, .989, .728), (-.350, 1.070, .820), (-.300, 1.058, .902)], outer=[(-.300, 1.056, .902), (-.349, .964, .905), (-.416, .863, .898), (-.476, .775, .887), (-.519, .728, .872)], low=[(-.519, .728, .872), (-.587, .704, .828), (-.665, .691, .734), (-.725, .682, .625)], tip=[(-.725, .682, .625), (-.725, .712, .579)])  # the lamp
ROUND = dict(at=(.768, .868), r=.076, bowl=.104)  # its large round reflector (z, y)
HIGH = dict(at=(.694, .752), r=.040)  # the small one below
BLINK = [(.770, .762), (.868, .795), (.876, .752), (.820, .722), (.768, .712)]
NET = dict(top=[(.002, .462), (.40, .457), (.800, .446)], end=[(.800, .446), (.826, .440), (.832, .420), (.822, .376), (.795, .353)], low=[(.795, .353), (.70, .356), (.45, .374), (.002, .392)])  # the lower opening
FOG = [(.608, .377), (.640, .420), (.690, .436), (.812, .432), (.806, .395), (.782, .370)]
FOGLAMP = [(.694, .398), (.735, .429), (.806, .427), (.800, .396), (.776, .376), (.735, .379)]
# behind
LID = [(4.020, 1.326, .751), (4.040, 1.24, .757), (4.052, 1.088, .766), (4.055, .94, .769), (4.057, .79, .768), (4.062, .700, .752), (4.082, .636, .722), (4.096, .592, .692)]  # the gap round the lower half of the tailgate, down to its lower corner; its foot lies on the fold where the step of the bumper begins
LAMP = dict(outer=[(3.932, 1.337, .828), (3.910, 1.190, .880), (3.884, 1.075, .902), (3.905, .960, .898), (3.940, .872, .884)], low=[(3.940, .872, .884), (3.968, .832, .868), (4.012, .806, .835), (4.057, .795, .768)])  # the tail lamp: its edge on the side, with a corner where the line of the side meets it; its lower edge
FLANK = [(3.932, 1.337, .828), (3.910, 1.190, .880), (3.884, 1.075, .902), (3.905, .960, .898), (3.932, .888, .890), (3.932, .70, .893), (3.932, .562, .898), (3.828, .562, .926)]  # behind, the side goes on past the end of its chart up to the lamp and the joint below it: this much is cut from the band
# the joint of the rear bumper, the strip along the edge of its step and the black tread on it all run along rows of the ring chart (shape.py edged), with points in the same columns: so every light along the edge stays straight
def joint(r, I, up=0):
    """the joint round the corner (shape.py foot) on the paper, at the columns I; up: so many rows above it"""
    from shape import foot
    I = np.asarray(I); j = foot(I) + up; k = j.astype(int); return r.U[I, k] + (r.U[I, k + 1] - r.U[I, k]) * (j - k)[:, None]


FIRST, TREAD = 919, (994, 1008)  # the column where that joint begins, at the joint of the side; columns between which the end of the tread slants out to the strip


def posts(r, first=FIRST, by=.056, turn=.115):
    """columns with points: evenly spaced along the edge, closer where it turns round the corner"""
    from shape import STRIP
    P, N = r.P[:, STRIP[1]], (r.N[:, STRIP[0]] + r.N[:, STRIP[1]]) / 2; d = np.linalg.norm(np.diff(P[first:], axis=0), axis=1) / by + np.linalg.norm(np.diff(N[first:], axis=0), axis=1) / turn; l = np.r_[0, np.cumsum(d)]; fix = [first, *TREAD, len(P) - 1]; out = []
    for a, b in zip(fix, fix[1:]): m = l[[a - first, b - first]]; out += np.interp(np.linspace(*m, max(1, int(np.ceil(m[1] - m[0] - .3))) + 1)[:-1], l, np.arange(first, len(P))).round().astype(int).tolist()
    return np.array([*out, len(P) - 1])


def treaded(r, I):
    """the outline of the tread towards the strip, at the columns I"""
    from shape import STRIP
    (a, b), hi = TREAD, STRIP[2]; I = np.asarray(I); return np.vstack([joint(r, [a]), r.U[I[I >= b], hi]])
RED = dict(top=[(3.950, 1.300, .838), (4.008, 1.288, .770), (4.030, 1.160, .775), (3.925, 1.160, .872)], low=[(3.920, 1.008, .884), (4.036, 1.008, .782), (4.040, .835, .784), (3.995, .845, .840), (3.950, .895, .874)])  # what shines red: above and below the clear band
CLEARS = dict(turn=[(3.900, 1.078, .888), (4.036, 1.076, .784), (4.038, 1.027, .784), (3.912, 1.027, .885)], back=[(3.975, 1.143, .845), (4.032, 1.143, .784), (4.033, 1.119, .784), (3.975, 1.120, .846)])  # indicator, reversing lamp


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def round_(Q, by=.02):
    """a closed outline of a few curves that meet in corners: { name: places }"""
    return np.vstack([(calm(q, 40, 3) if len(q) > 2 else dense(q, by))[:-1] for q in Q.values()])


def trimmed(g, whole):
    """a region as the tiling wants it: within `whole` on its grid, without the loose lines that are left where two edges run along each other"""
    for by in (0, 1e-4, 2e-4, 4e-4):
        h = shapely.intersection(biggest(shapely.set_precision(g.buffer(-by, join_style='mitre') if by else g, GRID)), shapely.set_precision(whole, GRID), grid_size=GRID)
        if isinstance(h, Polygon): return h
    return biggest(h)


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}; row_ = np.arange(b.P.shape[1])
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .90) & (row_ > S.row(6.5))); flank = View(K, b, X, Y, lambda P: row_[None] < S.row(2.3) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.30)); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.6); fine = lambda q, by=.006: r.uv(dense(out_(q), by))
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof
    hood_side = flank(curve([(-.362, 1.020), (-.338, 1.066), (-.300, 1.087), (-.245, 1.107), (-.180, 1.130), (-.130, 1.165), (-.085, 1.210), (-.030, 1.258), (.03, 1.300)], 80)); hood_rear = top(arch([(-.135, .002), (-.128, .2), (-.112, .40), (-.076, .58), (-.040, .70), (-.005, .79), (.03, .86)]))
    low = top(arch([(-.085, .002), (-.076, .25), (-.045, .50), (.005, .66), (.055, .75), (.115, .82)])); edge = top(calm([(.09, .782), (.20, .764), (.40, .734), (.59, .703), (.78, .672), (.90, .655)]))
    high = top(arch([(.655, .002), (.668, .25), (.700, .45), (.745, .62), (.770, .69)])); rail = top(curve([(.72, .682), (.90, .660), (1.20, .672), (1.60, .682), (2.20, .685), (2.80, .684), (3.30, .678), (3.60, .666), (3.80, .650)]))
    gap_t = np.vstack([top(arch(GAP_T['top'], 30)), flank(calm(GAP_T['side'], 60, 4))])
    B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead)); meet = lambda p, q: np.array(LineString(p).intersection(LineString(q)).representative_point().coords[0]); far_out = np.vstack([edge[:1] - (edge[1:2] - edge[:1]) * 12, edge]); foot_ = meet(low, far_out); c0 = meet(hood_rear, hood_side); go = (foot_ - c0) / np.linalg.norm(foot_ - c0)  # one corner where the pillar, the windscreen, the cowl and the fender meet, and the corner of the hood across from it
    B['cowl'] = biggest(biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead)) - Polygon([c0 - go * .02, foot_ + go * .001, foot_ + go * .5, foot_ + [3, -1], c0 + [0, -1]]).buffer(0)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .35)), .012)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(gap_t, ahead) & side_of(rail, up))
    # ---- the tailgate over the lamps: the painted end of the roof and the glass, down to the end of the chart
    B['gate'] = biggest(DB & side_of(gap_t, behind)); sp = top(arch([(3.872, .002), (3.869, .20), (3.855, .42), (3.836, .58), (3.812, .70)])); B['back'] = biggest(B['gate'] & side_of(sp, behind)); B['lid'] = biggest(B['gate'] & side_of(sp, ahead))
    # ---- the side: windows, doors, sill, wheels
    line = lambda q, n=24: flank(curve(q, n)); shut = lambda q: Polygon(flank(q)).buffer(0); gap, close, last, foot = flank(calm(GAP_F, 70, 4)), flank(calm(GAP_B, 80, 4)), flank(calm(GAP_C, 80, 4)), flank(calm(FOOT, 40, 2))
    rim = flank(np.vstack([calm(GAP_F, 70, 4)[-1:], calm(DOOR_TOP, 80, 5)[1:]])); rim = np.vstack([rim, rim[-1:] + [.6, 0]]); mouth = np.vstack([gap, rim[1:]])  # the front door: up its front edge and on over the window
    B['doorF'] = soft(biggest(DB & Polygon(np.vstack([gap, rim[1:], rim[-1:] + [0, -9], gap[:1] + [0, -9]])).buffer(0) & side_of(close, ahead) & side_of(foot, up)), .006); B['doorR'] = soft(biggest(DB & side_of(close, behind) & side_of(last, ahead) & side_of(foot, up) & side_of(flank(calm(CAP, 40, 2)), down)), .014); B['doorF'] = biggest(B['doorF'] - B['doorR'])
    B['dloF'] = biggest(soft(shut(round_(WIN_F)), .020) & B['doorF'].buffer(-.012)); win = soft(shut(round_(WIN_R)), .030); B['dloR'] = biggest(win & B['doorR']); B['quarter'] = biggest(win - side_of(last, ahead)); B['dlo'] = B['dloF'] | B['dloR']; sail = shut(dense(SAIL, .03))
    B['pane_F'] = biggest(soft(B['dloF'].buffer(-.014) - sail, .014)); B['pane_R'] = biggest(soft(B['dloR'].buffer(-.018), .022)); B['pane_Q'] = biggest(soft(B['quarter'].buffer(-.018), .022))
    B['tri'] = biggest(soft(shut(dense(TRI, .02)), .008) - B['doorF']); B['pane_S'] = biggest(soft(B['tri'].buffer(-.015), .006))
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the bumpers end. The same line on both charts
    seam = {h: np.vstack([curve(SEAM[h][0], 24), curve(SEAM[h][1], 50)[1:]]) for h in 'FR'}; ends = {}; row = S.row(7); corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[corner['F']::-1, -1]), 'top R': (b.U[-1, row:], r.U[corner['R']:, -1])}
    for h, i in (('F', 0), ('R', -1)):
        for n, k, m in (('join ', 0, 24), ('seam ', 1, 50)): q = curve(SEAM[h][k], m); edges[n + h] = tuple(np.vstack([c.U[i if c is b else corner[h], row if c is b else -1], v(q)]) if k == 0 else v(q) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; taken = lambda *n: unary_union([B[k] for k in n]); known = ('hood', 'cowl', 'shield', 'roof', 'gate', 'doorF', 'doorR', 'quarter', 'tri'); B['sill'] = biggest(body & side_of(foot, down) & Polygon([(-9, -9), (last[0][0] + .75, -9), (last[0][0] + .75, 9), (-9, 9)]))
    brow = np.vstack([c0, foot_, flank([(.160, 1.262), (.175, 1.238), (.27, 1.300)])]); B['fender'] = biggest(body & Polygon(np.vstack([gap, brow[::-1], [[-9, c0[1]], [-9, -9], [gap[0][0], -9]]])).buffer(0) - taken(*known, 'sill')); B['side'] = biggest(body - taken(*known, 'sill', 'fender'))
    B['ditch'] = biggest(LineString(rail[8:-14]).buffer(.0050, cap_style='flat') & (B['roof'] | B['side'])); B['body'] = body; B['wheels'] = wheels
    # ---- the band round the car
    cut = {}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); nose_, tail_ = R['nose'], R['tail_whole']; poly = lambda q, by=0.: soft(Polygon(fine([*q, q[0]])[:-1]).buffer(0), by); above = lambda u: Polygon(np.vstack([u, u[-1:] + [0, .9], u[:1] + [0, .9]])).buffer(0); under_ = lambda u: Polygon(np.vstack([u, u[-1:] + [0, -.8], u[:1] + [0, -.8]])).buffer(0)
    m0, m1 = r.U[0, 0, 0], r.U[-1, 0, 0]; s0, s1 = np.sign(m0 - r.U[4, 0, 0]) * .05, np.sign(m1 - r.U[-5, 0, 0]) * .05; from_ = lambda u: np.vstack([[[u[0][0] + s0, u[0][1]]], u]); to = lambda u: np.vstack([u, [[u[-1][0] + s1, u[-1][1]]]])  # a line that begins or ends in the middle of the car, led on over it
    zy = lambda q, by=.006: front(dense(q, by)); field = lambda Q: Polygon(from_((lambda u: np.vstack([u, [[u[0][0] + s0, u[-1][1]]]]))(front(np.vstack([round_(Q), list(Q.values())[-1][-1:]]))))).buffer(0)  # a field that ends in the middle: { its edges from the middle outwards and back }
    lipped = field(CHROME) | Polygon(np.vstack([front(dense(CHROME['top'][:1] + CHROME['side'][:2], .02)), [[r.U[corner['F'], 0, 0], r.U[0, -1, 1] + .3], [m0 + s0, r.U[0, -1, 1] + .3]]])).buffer(0) & above(from_(zy([(.002, .93), (.545, .94)]))) & Polygon(np.vstack([zy([(.545, .93), (.556, .985)]) + [0, 0], [[(front([[.556, .985]])[0][0]), 9], [m0 + s0, 9], [m0 + s0, -9], [front([[.545, .93]])[0][0], -9]]])).buffer(0)
    R['grille'] = biggest(field(MESH) & nose_); R['frame'] = biggest(lipped & nose_ - R['grille'])
    H = HEAD; u = fine(np.vstack([calm(H[k], 40, 3)[:-1] if len(H[k]) > 2 else dense(H[k])[:-1] for k in ('outer', 'low', 'tip', 'inner')] + [H['inner'][-1:]])); lamp = Polygon(np.vstack([u, u[-1:] + [0, .25], u[:1] + [0, .25]])).buffer(0); R['head'] = biggest(lamp & nose_)
    u = flank_r(np.vstack([calm(CHEEK[:5], 40, 3), dense(CHEEK[4:])[1:]])); v = flank_r(curve(SEAM['F'][0], 24)[::-1]); R['cheek'] = biggest(Polygon(np.vstack([u, v, [r.U[corner['F'], -1]]])).buffer(.0004) & nose_ - R['head'])
    seam_ = from_(front(np.vstack([calm(BROW, 60, 4), [(.66, .72)]]))); seam_ = np.vstack([seam_, seam_[-1:] + [.6, .06]]); slot = np.vstack([front(calm(INTAKE['end'], 24, 2)), front(calm(INTAKE['low'], 30, 2))]); slot = Polygon(np.vstack([slot, [[slot[-1][0] + s0, slot[-1][1]], [slot[-1][0] + s0, slot[-1][1] + .3], [slot[0][0], slot[-1][1] + .3]]])).buffer(0); R['intake'] = biggest(slot & under_(seam_) & nose_)
    R['net'] = biggest(field(NET) & nose_); R['brow'] = biggest(nose_ & above(seam_) - lipped - lamp - R['cheek']); R['front'] = biggest(nose_ - R['brow'] - lipped - R['head'] - R['cheek'] - R['intake'] - R['net'])
    disc_ = lambda at, k: Polygon(front(np.stack([at[0] + k * np.cos(turn_), at[1] + k * np.sin(turn_)], 1))).buffer(0); turn_ = np.linspace(0, 2 * np.pi, 25)[:-1]; inside = R['head'].buffer(-.005); R['bowl'] = biggest(disc_(ROUND['at'], ROUND['bowl']) & inside); R['low_lamp'] = biggest(disc_(ROUND['at'], ROUND['r']) & inside); R['high'] = biggest(disc_(HIGH['at'], HIGH['r']) & inside); R['turn_F'] = biggest(soft(Polygon(zy([*BLINK, BLINK[0]])[:-1]).buffer(0), .006) & inside)
    bar = Polygon(zy([*BAR, BAR[0]])[:-1]).buffer(0); R['bar'] = biggest(bar & R['grille'].buffer(-.002)); R['fog'] = biggest(soft(Polygon(zy([*FOG, FOG[0]])[:-1]).buffer(0), .008) & R['net'].buffer(-.004)); R['foglamp'] = biggest(soft(Polygon(zy([*FOGLAMP, FOGLAMP[0]])[:-1]).buffer(0), .008) & R['fog'].buffer(-.002))
    # along the foot of the tailgate the line follows a row of the chart, just over the fold where the step begins
    n_ = np.arange(len(r.P)); foot_ = lambda z, j: [np.interp(-z, -r.P[n_ > 900, j, 2], n_[n_ > 900]), j]; put_ = lambda z, j: np.array([np.interp(foot_(z, j)[0], n_, r.U[:, j, k]) for k in (0, 1)]); g = np.vstack([fine(calm(LID, 90, 4)), [put_(z, 99) for z in np.linspace(.668, .001, 80)]]); g_ = to(g); lid = tail_ & Polygon(np.vstack([g_[:1] + [0, .4], g_, g_[-1:] + [0, .9]])).buffer(0); R['lid'] = biggest(lid)
    u = fine(np.vstack([calm(LAMP['outer'][:3], 24, 2), calm(LAMP['outer'][2:], 24, 2)[1:], calm(LAMP['low'], 30, 3)[1:]])); R['tail'] = biggest(Polygon(np.vstack([u, u[-1:] + [s1 * 6, 0], [[u[-1][0] + s1 * 6, u[0][1] + .4]], u[:1] + [0, .4]])).buffer(0) & tail_ - lid)
    u = flank_r(np.vstack([calm(np.array(FLANK)[:3, :2], 24, 2), calm(np.array(FLANK)[2:5, :2], 20, 2)[1:], dense(np.array(FLANK)[4:6, :2])[1:]])); u = np.vstack([u, joint(r, [FIRST]), flank_r([FLANK[-1][:2]])]); v = flank_r(curve(SEAM['R'][0], 24)[::-1]); R['flank'] = biggest(Polygon(np.vstack([u, v, [r.U[corner['R'], -1]]])).buffer(0) & tail_ - R['tail'] - lid)
    u = np.vstack([flank_r([FLANK[-1][:2]]), joint(r, range(FIRST, TREAD[0] + 1))]); at_lid = put_(.664, 100); R['corner'] = biggest(above(np.vstack([u, at_lid, at_lid + [s1 * 4, 0]])) & tail_ - R['tail'] - lid - R['flank']); u = to(treaded(r, range(len(r.P)))); R['pad'] = biggest(above(u) & tail_ - lid - R['corner'] - R['tail']); R['rear'] = biggest(tail_ - lid - R['tail'] - R['corner'] - R['flank'] - R['pad'])
    in_ = R['tail'].buffer(-.006); R['red_top'], R['red_low'] = (biggest(poly(RED[k], .008) & in_) for k in ('top', 'low')); R['turn_R'], R['backing'] = (biggest(poly(CLEARS[k], .003) & in_) for k in ('turn', 'back'))
    q_ = flank(np.array([(2.700, 1.10), (3.600, 1.10), (3.600, 1.34), (2.700, 1.34)])); B['slot'] = biggest((B['quarter'].buffer(SLOT) - B['quarter']) & B['side'] & Polygon(q_).buffer(0)); B['repeater'] = biggest(soft(shut(dense(REPEATER, .01)), .006) & B['fender'])
    for names, whole_ in ((NOSE, nose_), (TAIL, tail_)): R.update({n: trimmed(R[n], whole_) for n in names})
    return B, R, edges


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.40, fine=.0014, sag=.0040, bend=.150, turn=.145, rows='all', cells=(.084, .050)), dict(step=.9, fine=.0095, sag=.016, bend=.32, turn=.33, rows='few'), dict(step=1.3, fine=.017, sag=.028, bend=np.inf, rows='')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    if not rows: return {}
    K = Sheets(S); b, r = S.body, S.ring; row_ = np.arange(b.P.shape[1]); flank = View(K, b, X, Y, lambda P: row_[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); top = View(K, b, X, Z, lambda P: (P[..., 1] > .90) & (row_ > S.row(5.2))); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.30); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.6); many = rows == 'all'; body, band = [], []
    for h in 'R':
        for k in ((.056, .074, .090) if many else (.054, .092)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .085 if many else .24; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    see = dict(flank=(flank, body), top=(top, body), front=(front, band), back=(back, band))
    for c, view, u0, u1, gap in CREASES:
        if not many and c not in (WAIST, SKIRT): continue
        see_, into = see[view]; swap = c.axes in ((1, 2),)
        into += [(see_(q[:, ::-1] if swap else q), gap if many else gap * 3) for q in c.rows(u0, u1, not many)]
    if many:
        for h, (gx, gy, _) in GRIP.items():
            for k in (1.05, .74, .42): t = np.linspace(0, 2 * np.pi, 41); body.append((flank(np.stack([gx + BOWL[h][0] * k * np.cos(t), gy + BOWL[h][1] * k * np.sin(t)], 1)), .036 if k > .5 else .05))
    for h, r_ in (('R', .672),):  # the soft edge over the rear wheel
        t = np.linspace(.15, 2.95, 60) if h == 'F' else np.linspace(np.pi / 2, np.pi, 40)
        for k in ((-.035, .035) if many else (.035,)): q = np.stack([HUB[h][0] + (r_ - k) * np.cos(t), HUB[h][1] + (r_ - k) * np.sin(t)], 1); q = q if h == 'F' else np.vstack([[(3.86, HUB[h][1] + r_ - k + .66 * .088)], q]); body.append((flank(dense(q, .03)), .14 if many else .50))
    from shape import STRIP
    I = posts(r) if many else posts(r, by=.16, turn=.26)  # the strip along the edge of the step on the rear bumper: the points of its rows stand opposite each other, and those of the tread and the joint too (build)
    for j in (STRIP if many else STRIP[::2]): k = I if j < STRIP[2] else I[I <= TREAD[1]]; band.append((r.U[k, j], None))
    if many: band.append((r.U[I[::2], STRIP[0] - 14], None)); band.append((joint(r, I[I <= TREAD[0]][::2], 9), None))
    if many: u = np.linspace(-.68, -.33, 24); band.extend((flank_r(np.stack([u, np.full(24, .492 - d)], 1)), .10) for d in LIP.d)  # the step of the front bumper goes on round the corner
    for k in ((-.055, 0, .055) if many else (.035,)): t = np.linspace(.10, 2.95, 80); body.append((flank(np.stack([HUB['F'][0] + (.668 - k) * np.cos(t), HUB['F'][1] + (.668 - k) * np.sin(t)], 1)), .080 if many else .50))  # the one soft edge over the front fender
    if many:  # closer together where that edge runs over the flat doors, or it catches the light in blocks
        for h, r_, a, b_ in (('R', .672, 2.20, 3.05),):
            for k in (-.035, 0, .035): t = np.linspace(a, b_, 40); body.append((flank(np.stack([HUB[h][0] + (r_ - k) * np.cos(t), HUB[h][1] + (r_ - k) * np.sin(t)], 1)), .065))
    if many: body.append((flank(dense([(2.605, .37), (2.615, .52)], .03)), .07))  # beside the lower corner of the sliding door, or a long thin triangle is left there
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


NOSE = ('head', 'grille', 'frame', 'intake', 'net', 'cheek', 'brow', 'front'); TAIL = ('tail', 'lid', 'corner', 'pad', 'flank', 'rear')


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (swell, flare, WAIST, SKIRT), (swell,))[level]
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
    body = dict(dloF=B['dloF'], dloR=B['dloR'], tri=B['tri'], back=B['back'], shield=B['shield'], doorF=B['doorF'] - B['dloF'], doorR=B['doorR'] - B['dloR'], quarter=B['quarter'], sill=B['sill'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], side=B['side'])
    flat = dict(body=tiled(B['body'], {k: trimmed(g, B['body']) for k, g in body.items()}), ring=tiled(R['nose'], {k: R[k] for k in NOSE}) | tiled(R['tail_whole'], {k: R[k] for k in TAIL})); lines = {}
    metal = dict(body=['hood', 'fender', 'roof', 'lid', 'doorF', 'doorR', 'side', 'sill'], ring=['brow', 'front', 'cheek', 'lid', 'rear', 'flank', 'corner']); grid = {}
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
    q_ = S.ring; I = posts(q_) if near else posts(q_, by=.16, turn=.26); rear_ = [] if whole else [Kept(LineString(joint(q_, range(FIRST, TREAD[0] + 1))), list(joint(q_, I[I <= TREAD[0]]))), Kept(LineString(treaded(q_, range(len(q_.P)))), list(treaded(q_, I)))]
    for i, c in enumerate(charts): lines[c.name] = [(n, LineString(pair[i]), list(borders[n][i])) for n, pair in edges.items()]; flat[c.name] = agreed(c, flat[c.name], [Kept(e, k) for _, e, k in lines[c.name]] + (rear_ if c is S.ring else []), middle[c.name], V['fine'])
    b, r = flat['body'], flat['ring']; called = dict(flank='side', cheek='fender', corner='side', brow='front', sill='side'); thin = V['fine']
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (NOSE, TAIL))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', group(r, ['front', 'cheek', 'brow']), 'front'); cut('paint', 'ring', group(r, ['lid', 'rear', 'flank', 'corner']), 'rear')
    else:
        for chart, A in flat.items():
            names = metal[chart]; seams = [A[m].boundary & A[n].boundary.buffer(4e-4) for i, m in enumerate(names) for n in names[i + 1:]] + ([A['doorF'].boundary & A['doorR'].boundary] if chart == 'body' else [])
            for n, e, k in lines[chart]:  # the lines between the charts: a gap at the hood and at both bumpers, none over the edge of the lamps
                if n not in ('top R', 'join R', 'join F'): seams.append(LineString(k))
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            for n in names:
                k0 = len(K.parts); cut('paint', chart, A[n], called.get(n, n), seam=seams)
                if n in ('corner', 'flank', 'rear'):  # the body stands up from the step at the joint: there each of the two has the slope of its own side
                    from shape import foot
                    I = np.arange(FIRST, TREAD[0] + 1)
                    for p in K.parts[k0:]: d_, i_ = cKDTree(S.ring.at(joint(S.ring, I))[0]).query(p['P']); on = d_ < 2e-3; k_ = I[i_[on]]; p['N'] = p['N'].copy(); p['N'][on] = S.ring.N[k_, foot(k_).astype(int) + (-2 if n == 'rear' else 6)]
    # ---- glass and what frames it
    if whole: cut('glass', 'body', b['dloF'], 'side'); cut('glass', 'body', b['dloR'], 'side'); cut('gloss', 'body', b['tri'], 'side'); cut('glass', 'body', b['quarter'], 'side'); cut('glass', 'body', b['shield'], 'shield'); cut('glass', 'body', b['back'], 'back')
    else:
        for n, g, P in (('doorF', b['dloF'], ('pane_F',)), ('doorR', b['dloR'], ('pane_R',)), ('side', b['quarter'], ('pane_Q',)), ('side', b['tri'], ('pane_S',))): panes = [B[p].simplify(thin * 2) & g.buffer(-.004) for p in P]; rubber = (unary_union([p.buffer(SEAL, join_style='mitre') for p in panes]) & g).simplify(thin * 2) & g; cut('gloss', 'body', g - rubber, n); cut('seal', 'body', rubber - unary_union(panes), n); [cut('glass', 'body', p, n, .005 * near) for p in panes]; [wall('seal', 'body', p, .042, n) for p in panes if near]
        for n, by in (('shield', .030), ('back', .055)): snap = max(.004, thin * 1.5); clear = straight(K, 'body', (lambda g: filled(K, g, b[n], thin) if n == 'back' else g)(biggest(K.narrowed('body', B[n], by).simplify(thin) & b[n])), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), n); cut('glass', 'body', clear, n); wall('gloss', 'body', clear, .042, n)
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near); cut('chrome' if near else 'bright', 'ring', r['frame'], 'front'); cut('trim', 'ring', r['pad'], 'rear')
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    if not whole: cut('chrome' if near else 'bright', 'body', B['repeater'], 'side', -.0012 if near else -.004, piece='lamp', own=thin * .5); cut('light_front_L', 'body', B['repeater'].buffer(-.0055), 'side', -.0030 if near else -.008, piece='lamp', own=thin * .5)
    if near: [cut('seal', 'ring', g - g.buffer(-.0032, join_style='mitre'), n, -.0016, own=.001) for g, n in ((r['head'], 'front'), (r['tail'], 'side'))]  # the dark joint round the lamps
    if not whole: cut('void', 'body', B['slot'], 'side', -.0042 if near else -.012, own=thin); cut('void', 'body', B['ditch'], 'roof', -.0030 if near else -.006, own=thin)
    # ---- the openings in front and the lamps. Near by they are hollow; from afar their floors lie in the skin itself, on the same outlines, so that no gap is left round them, and what is in them lies `out` metres before it
    over, rim = (.0012, .0045) if near else (-.0135, 0)  # the clear cover of a lamp: with the skin; from afar before all that lies in it
    out = (0, .0065, .006)[level]
    if near:
        for n, deep in (('grille', .050), ('intake', .055), ('net', .055)): cut('void', 'ring', wider(r[n], .008) & nose_, 'front', deep, own=.004); wall('void', 'ring', r[n].simplify(.004), deep, 'front')
        cut('silver', 'ring', wider(r['head'], .004) & nose_, 'front', .046, piece='lamp', own=.004); wall('silver', 'ring', r['head'], .046, 'front', 'lamp')
    else: [cut('void', 'ring', r[n], 'front') for n in ('grille', 'intake', 'net')]; cut('silver', 'ring', r['head'], 'front', piece='lamp')
    if not whole: K.cover('ring', r['head'].simplify(thin), 'front', over, rim); cut('silver', 'ring', R['fog'], 'front', .010 if near else -out, piece='lamp', own=thin); cut('bright', 'ring', R['foglamp'], 'front', .004 if near else -out * 1.4, piece='lamp', own=thin); near and cut('bright', 'ring', R['bowl'] - R['low_lamp'].buffer(.004), 'front', .034, piece='lamp', own=thin)
    cut('marker', 'ring', r['tail'], 'side', piece='lamp')  # red glass in the skin itself; what shines lies a hair before it
    for role, k in (('light_tail', 'red_top'), ('light_brake', 'red_low'), ('light_rear_L', 'turn_R'), ('light_reverse', 'backing')): cut(role, 'ring', R[k], 'side', -.0050 if near else -out, piece='lamp', own=thin * .5)
    for role, k, at in (('light_front_L', 'turn_F', .020), ('light_low', 'low_lamp', .016), ('light_high', 'high', .020)):
        cut(role, 'ring', R[k], 'front', at if near else -out, piece='lamp', own=thin * (.6 if near else 1 if level == 1 else .3))
        if near: wall('bright', 'ring', R[k].simplify(thin * .6), at + .024, 'front', 'lamp', top=at, stands=True)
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
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'gate', 'dlo'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k, oy - q.y * k), n, fill='black')
        for n, g in A.items(): print(n, g.geom_type, round(g.area, 4), g.is_valid, [round(v, 2) for v in g.bounds] if not g.is_empty else 'EMPTY')
    im.save(sys.argv[1])
