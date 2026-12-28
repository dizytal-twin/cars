"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places seen from above (x, z), from the side (x, y), from in front (z, y) or in space (x, y, z), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them. To alter the car by hand move these places: each line says what it is."""
import numpy as np
from shape import COLUMNS, HUB, STATIONS, strokes  # noqa: F401  first: it knows where made/ is
import shapely
from shapely import set_precision
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from sheet import Sheets, soft
from surface import smooth, unit
from lines import flow, sides
from cut import GRID, Cut, Kept, View, X, Y, Z, agreed, along, biggest, cells, chains, mirrored, picked, side_of, straight, tiled

ARCH = .372  # radius of the openings for the wheels
EDGE, SEAL = .015, .009  # how broad the bright line round the side windows is, and the dull black rubber within it
BOWL = (.128, .052)  # the hollow behind a handle, half its length and half its height: a lens with a point at both ends, a little longer than the handle
GRIP = {'F': (1.612, .905, .012), 'R': (2.578, .909, .006)}  # the handles: x, y, how they lean


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """a lip round each wheel opening"""
    out = np.zeros(P.shape[:-1])
    for h, much in (('F', .0045), ('R', .0030)):
        d = P[..., :2] - HUB[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH
        out += much * smooth((.046 - far) / .020) * smooth((far + .08) / .02) * smooth((P[..., 1] - .235) / .10)
    return out * smooth((P[..., 2] - .60) / .12)


def bowls(P, N):
    """what the hand goes into behind the handles"""
    out = np.zeros(P.shape[:-1])
    for x, y, lean in GRIP.values(): u, v = P[..., 0] - x, P[..., 1] - y - (P[..., 0] - x) * lean; out -= .018 * smooth((1 - (u / BOWL[0]) ** 2 - np.abs(v) / BOWL[1]) / .62)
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


class Hollow:
    """a shallow hollow with a clear edge: inside the outline q (places u, v of the car) the skin lies `deep` further in, and gets there within `wide` metres inside the edge (out: how much of that lies outside it)"""
    def __init__(s, q, axes, deep, wide, out, gate, rounds=0):
        q = np.array(q, float)
        for _ in range(rounds): n = np.roll(q, -1, 0); q = np.stack([q * .75 + n * .25, q * .25 + n * .75], 1).reshape(-1, 2)  # the corners cut off again and again: one round line inside the places given
        s.q, s.axes, s.deep, s.wide, s.out, s.gate = Polygon(q).buffer(0), axes, deep, wide, out, gate

    def __call__(s, P, N=None):
        g = s.gate(P); r = np.zeros(P.shape[:-1]); k = g > 0
        if k.any(): u, v = (f(P[k]) for f in s.axes); X = shapely.points(u, v); d = shapely.distance(shapely.get_exterior_ring(s.q), X); r[k] = -s.deep * smooth((np.where(shapely.contains(s.q, X), d, -d) + s.out) / s.wide) * g[k]
        return r

    def line_(s): p = np.array(s.q.exterior.coords); p = p[(p[:, 1] < .70) & (np.abs(p[:, 0]) < .6)]; return p[np.argsort(p[:, 0])]

    def rows(s, n, a=0., b=1., at=(0, .33, .67, 1)):
        """lines round the slope at its foot, on it and at its head, with n points each that stand square across from one another, so that the light runs along it without teeth; a, b: from where to where along the outline"""
        line = shapely.get_exterior_ring(s.q); t = np.linspace(a, b, n) * line.length; p, q, r = (np.array([line.interpolate(v % line.length).coords[0] for v in t + d]) for d in (0, -.012, .012)); w = unit(r - q); w = np.stack([-w[:, 1], w[:, 0]], 1); w *= 1 if s.q.contains(Point(p[n // 2] + w[n // 2] * .002)) else -1; return [p + w * (s.wide * k - s.out) for k in at]


side_ = lambda z: smooth((z - .6) / .1)
FOLD = Crease([(.42, .354), (1.02, .383), (1.62, .408), (2.16, .437), (2.42, .462)], (0, 1), crest(.0070, .115, .055, .008), lambda x, y, z: side_(z) * smooth((x - .46) / .60) * smooth((2.60 - x) / .22))  # the line low on the doors, rising towards the rear wheel; it begins softly behind the front wheel
hood_ = lambda x, y, z: smooth((y - .74) / .06) * smooth((x + .60) / .32) * smooth((.56 - x) / .20)
BONNET = Crease([(-.60, .285), (-.40, .325), (-.05, .365), (.36, .395), (.56, .420)], (0, 2), step(.0042, .050, .012), hood_, -1)  # one soft line on each half of the hood: its middle lies a little higher
across_ = lambda P: P[..., 2]; high_ = lambda P: P[..., 1]; round_ = lambda P: (P[..., 0] + P[..., 2]) * .7071  # round the front corner: along the bumper at 45 degrees
RECESS = Hollow([(-.5, .895), (.412, .895), (.402, .868), (.373, .811), (.328, .767), (.272, .723), (.205, .694), (.12, .681), (-.5, .681)], (across_, high_), .016, .034, .004, lambda P: smooth((P[..., 0] - 3.60) / .03) * smooth((.925 - P[..., 1]) / .02))  # the place of the number plate, let into the lid under the bright bar
SCOOP = Hollow([(.300, .205), (.185, .425), (.060, .448), (-.130, .452), (-.225, .320), (-.090, .205)], (round_, high_), .016, .060, .036, lambda P: smooth((-.40 - P[..., 0]) / .05) * smooth((P[..., 2] - .42) / .06), 3)  # the bumper turns in towards the openings at its corners
CREASES = [(FOLD, 'flank', .52, 2.42, .17), (BONNET, 'top', -.50, .50, .14)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (flare, bowls, FOLD, BONNET, RECESS, SCOOP)
WAY = [-.25, -.16, -.115, -.07, .06, .15, .24, .28], [-.76, -.735, -.715, -.690, -.590, -.520, -.450, -.420], [.40, .505, .552, .590, .675, .732, .789, .816]  # the front corner of the bumper by round_: x and z there

# ---- the outlines. Every one is told by its corners; between them it runs straight, or bends one way (made in lines.py). What each thing is, is written in notes.md
HOOD_SIDE = [(-.372, .757), (-.28, .764), (-.126, .771), (.04, .778), (.22, .781), (.40, .778), (.50, .766), (.57, .751), (.615, .737), (.655, .712)]  # the hood ends here beside the fender (x, z)
GRILLE = [(.0005, .7000), (.462, .6890), (.470, .632), (.372, .5010), (.0005, .4490)], (0, .046, .040, .110, 0), (-.002, 0, .004, .006)  # the mouth, left half (z, y): flat above, round at the side, narrower below; corners, how round each is
NET = [(.0005, .4070), (.446, .4090), (.384, .3020), (.0005, .3010)], (0, .010, .022, 0)  # the opening behind the plate: level above and below, its sides slanting inwards
VENT = [(-.450, .251, .790), (-.520, .372, .752), (-.600, .399, .680), (-.702, .394, .556), (-.739, .322, .503), (-.690, .262, .597)], (.012, .070, .060, .050, .036, .060)  # the opening at each corner of the bumper
FINS = [[(-.519, .334, .754), (-.62, .334, .660), (-.722, .336, .532)], [(-.512, .313, .757), (-.62, .312, .660), (-.722, .313, .533)]]  # two bright fins across it
LIP = [(-.02, .2740), (.300, .2740), (.405, .2490), (.468, .2130), (.520, .2030)], (0, .10, .05, .03, 0)  # below: the paint ends here, a dark lip under it
EDGE_LOW = [(.0004, .2370), (.16, .2372), (.310, .2355), (.394, .2258), (.452, .2075)]  # the fine bright line along the lip (z, y)
LAMP_IN = [(-.608, .716, .588), (-.640, .668, .562), (-.682, .597, .529), (-.708, .543, .500)]  # the head lamp: its inner edge down to the point,
LAMP_LOW = [(-.708, .543, .500), (-.679, .534, .552), (-.600, .556, .652), (-.503, .593, .729), (-.419, .639, .775), (-.332, .668, .812), (-.280, .702, .823), (-.255, .732, .817), (-.280, .760, .802)]  # and its lower edge out and up to the round outer end
DAY = [(-.697, .556, .512), (-.668, .609, .546), (-.615, .657, .603), (-.530, .692, .680), (-.430, .724, .741), (-.335, .741, .784), (-.284, .744, .806)], .0074  # the light: one stroke from the inner point up and out under the upper edge; half its width
TURN = [(-.592, .702, .622), (-.52, .7205, .678), (-.425, .7445, .738)], .0060
FIN = [(-.560, .5745, .683), (-.625, .5660, .620), (-.682, .5570, .545)], .0036  # a bright line low in the lamp
CELLS = dict(high0=((-.594, .6205, .643), .029), low0=((-.484, .6480, .732), .031))  # two lenses: middle and radius
SEAM = {'F': [(-.250, .754), (-.230, .730), (-.212, .67), (-.155, .60)], 'R': [(3.352, .875), (3.325, .80), (3.25, .70), (3.09, .60)]}  # where the two charts part beside the tips of the lamps: no line of the car, the true gaps are GAPS
GAPS = {'front': ([(-.331, .666, .822), (-.206, .628, .886)], 0), 'rear': ([(3.578, .761, .764), (3.500, .700, .820), (3.300, .652, .875), (3.078, .611, .897)], (0, .08, .10, 0))}  # the gaps between bumpers and fenders
TAIL_TOP = [(3.364, .888, .804), (3.372, .912, .779), (3.416, .930, .740), (3.519, .926, .690), (3.608, .908, .650), (3.655, .882, .603), (3.697, .831, .550), (3.726, .773, .518), (3.744, .712, .502)]  # the tail lamp, a drop that lies on the body alone: from the outer tip over the top and down along the lid,
TAIL_LOW = [(3.744, .712, .502), (3.740, .695, .528), (3.716, .690, .588), (3.650, .699, .698), (3.601, .720, .750), (3.551, .754, .776), (3.469, .813, .799), (3.397, .862, .805), (3.364, .888, .804)]  # and its lower edge back out
LID_SIDE = [(3.206, .590), (3.240, .642), (3.300, .664), (3.40, .656), (3.50, .637), (3.58, .624), (3.614, .617), (3.70, .600)]  # the gap beside the lid of the boot, from the corner of the glass to the edge (x, z),
LID = [(3.614, .950, .617), (3.642, .928, .604), (3.697, .845, .540), (3.748, .752, .452), (3.792, .674, .346), (3.814, .646, .210), (3.822, .638, .100), (3.824, .637, .002)]  # and on down round it
STRIP_LO, STRIP_HI = [(.605, .8880), (.42, .8745), (.20, .8765), (-.02, .8780)], [(.605, .9010), (.40, .9110), (.20, .9115), (-.02, .9095)]  # the bright bar across the lid (z, y)
LOOPS = dict(loop=([(3.446, .900, .772), (3.500, .908, .735), (3.590, .890, .686), (3.640, .868, .630), (3.664, .840, .600), (3.569, .848, .715)], .0085), loop_low=([(3.548, .817, .750), (3.625, .8225, .675), (3.685, .796, .597), (3.716, .756, .551), (3.669, .764, .640), (3.588, .777, .735)], .0085))  # the red light: two leaves one above the other, each a bright line round a darker field; how broad the line is
WHITE = [(3.588, .762, .742), (3.727, .7375, .522), (3.724, .7190, .542), (3.640, .7340, .702)], .004  # below them the clear part with the reversing light, in upright bars
REFLECTOR = [(3.246, .426, .878), (3.295, .409, .876), (3.440, .428, .858), (3.664, .486, .765), (3.500, .4665, .846)], (.003, .030, .06, .002, .06)  # a slim bright blade on each side of the bumper
APRON = [(3.600, .246, .790), (3.717, .350, .715), (3.759, .392, .660), (3.808, .417, .550), (3.855, .424, .339), (3.870, .426, .18), (3.876, .427, .002)]  # the paint ends here; below it the bumper is dark
PIPE = [(3.752, .312, .655), (3.796, .361, .592), (3.848, .3665, .378), (3.826, .334, .478)], (.006, .050, .008, .040)  # the bright end of the exhaust on each side,
JOIN = [(3.846, .3650, .392), (3.856, .3690, .300), (3.868, .3730, .16), (3.872, .3740, .0004)]  # and the bright line that joins them
FLAP = [(2.880, .820), (2.912, .958), (3.172, .958), (3.150, .820)]  # the flap of the tank (x, y)


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    stroke = strokes(); bright, rail_ = stroke['bright'], stroke['rail']; on = lambda x, y=0., z=0.: b.uv(np.stack([x, bright(x)[0] + y, bright(x)[1] + z], 1))
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.30)); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.50); lay = lambda q: r.uv(np.array(q, float)); edge_ = lambda t: sides(lay(t[0]), *t[1:]); flat_ = lambda view, t: sides(view(np.array(t[0], float)), *t[1:])
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, rear window, lid
    hood_side = top(flow(HOOD_SIDE, 6)); hood_side = np.vstack([hood_side[:1] * 2 - hood_side[1:2], hood_side])
    hood_rear = top(flow([(.552, .002), (.557, .2), (.577, .4), (.612, .58), (.664, .74)], 4)); low = top(flow([(.632, .002), (.637, .2), (.655, .4), (.683, .58), (.716, .70)], 4)); x = np.linspace(.56, 1.50, 60); edge = top(np.stack([x, rail_(x)[1] - .012], 1))
    high = top(flow([(1.205, .002), (1.216, .2), (1.250, .36), (1.300, .47), (1.375, .58)], 4)); x = np.linspace(1.10, 2.90, 90); rail = top(np.stack([x, rail_(x)[1]], 1))
    roof_end = top(flow([(2.772, .002), (2.774, .2), (2.782, .36), (2.794, .50), (2.802, .57)], 4)); glass_side = top(flow([(2.64, .435), (2.80, .522), (2.924, .584), (3.08, .624), (3.21, .641), (3.32, .646)], 4)); glass_end = top(flow([(3.418, .002), (3.399, .15), (3.360, .30), (3.285, .48), (3.216, .610), (3.165, .70)], 4)); lid_side = top(flow(LID_SIDE, 6))
    B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead)); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .030)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(roof_end, ahead) & side_of(rail, up)); B['back'] = rounded(b, biggest(DB & side_of(roof_end, behind) & side_of(glass_side, up) & side_of(glass_end, ahead)), .040); B['lid'] = biggest(DB & side_of(glass_end, behind) & side_of(lid_side, up) - B['back'])
    # ---- the side: windows, doors, sill, wheels
    x = np.linspace(.728, 2.866, 120); low_ = on(x); over = flank(flow([(2.866, 1.007), (2.869, 1.054), (2.850, 1.100), (2.822, 1.137), (2.730, 1.221), (2.598, 1.299), (2.428, 1.349), (2.165, 1.374), (1.894, 1.380), (1.770, 1.375), (1.608, 1.354), (1.407, 1.310), (1.288, 1.266), (1.156, 1.200), (1.036, 1.124), (.915, 1.043), (.800, .960), (.728, .912)], 9, 160)); window = np.vstack([low_, over[1:-1]])  # two strokes: the bright line below, an arch above
    B['dlo'] = soft(Polygon(window).buffer(0), .010); B['clear'] = B['dlo'].buffer(-EDGE - SEAL); line = lambda *q: flank(flow(q, 3, 24))
    sail, post0, post1, bar0, bar1 = line((.930, .88), (.905, 1.20)), line((1.727, .96), (1.750, 1.10), (1.818, 1.40)), line((1.926, .96), (1.932, 1.10), (1.962, 1.40)), line((2.444, .97), (2.468, 1.38)), line((2.487, .97), (2.506, 1.38))
    B['pane_F'], B['pane_R'], B['pane_Q'] = (biggest(B['clear'] & side_of(p, behind) & side_of(q, ahead)) if q is not None else biggest(B['clear'] & side_of(p, behind)) for p, q in ((sail, post0), (post1, bar0), (bar1, None)))
    gap = flank(flow([(.742, .15), (.717, .266), (.681, .405), (.664, .588), (.666, .744), (.684, .846), (.706, .888), (.742, .922), (.79, .952)], 6)); close = flank(flow([(1.832, .15), (1.804, .279), (1.782, .394), (1.772, .563), (1.776, .719), (1.795, .875), (1.827, 1.011), (1.862, 1.20), (1.905, 1.42)], 6))
    last = flank(np.vstack([flow([(2.402, .19), (2.412, .311), (2.435, .422), (2.479, .526), (2.550, .615), (2.652, .729), (2.767, .851), (2.830, .925), (2.872, .990), (2.884, 1.04)], 7), [(2.886, 1.10), (2.886, 1.45)]])); foot = flank(flow([(.36, .258), (1.0, .269), (1.8, .287), (2.60, .306)], 3)); x = np.linspace(.62, 2.92, 60); sill_line = on(x, .004)
    glazed = biggest(B['dlo'] & side_of(last, ahead)); lower = biggest(side_of(gap, behind) & side_of(last, ahead) & side_of(foot, up) - side_of(sill_line, up)); doors = soft(biggest((soft(lower, .022) | glazed.buffer(.006)) & DB & side_of(last, ahead)), .010); B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind))
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the bumpers end. The same line on both charts
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {h: np.vstack([p, (lambda q: q[0] + (q[1] - q[0]) * np.linspace(.12, .92, 8)[:, None])(np.stack([p, np.array(SEAM[h][0])])), flow(SEAM[h], 3)]) for h, p in (('F', P0), ('R', P1))}; ends = {}; row = S.row(7)
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; rest = lambda names: body - unary_union([B[k] for k in names]); bonnets = ('hood', 'cowl', 'shield', 'roof', 'back', 'lid')
    fend = np.vstack([gap[b.at(gap)[0][:, 1] < .912], top(flow([(.728, .768), (.712, .752), (.690, .734), (.655, .713), (.620, .702)], 3, 16))]); step_ = flank(flow([(.30, .2085), (1.0, .2065), (1.8, .2075), (2.70, .216)], 3)); B['skirt'] = biggest(rest(()) & side_of(step_, down)); B['sill'] = biggest(rest(()) & side_of(foot, down) - B['skirt']); B['fender'] = biggest(side_of(fend, ahead, .3) & rest(bonnets) - B['sill'] - B['skirt'])
    B['side'] = biggest(rest((*bonnets, 'doorF', 'doorR', 'fender', 'sill', 'skirt'))); B['body'] = body; B['wheels'] = wheels
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); nose_, tail_ = R['nose'], R['tail_whole']; poly = lambda q, by=0.: soft(Polygon(lay(q)).buffer(0), by); above = lambda u, d=.4: Polygon(np.vstack([u, u[-1:] + [0, d], u[:1] + [0, d]])).buffer(0); between = lambda u, v: Polygon(np.vstack([u, v[::-1]])).buffer(0)
    R['grille'] = biggest(Polygon(np.vstack([flat_(front, GRILLE), front(np.array([[-.03, .4490], [-.03, .7000]]))])).buffer(0) & nose_)
    R['net'] = biggest(Polygon(np.vstack([flat_(front, NET), front(np.array([[-.03, .3010], [-.03, .4070]]))])).buffer(0) & nose_); R['mouth'] = biggest(Polygon(sides(lay(VENT[0]), VENT[1], closed=True)).buffer(0) & nose_)
    R['lip'] = biggest(nose_ & above(flat_(front, LIP), -.4))
    u = np.vstack([lay(flow(LAMP_IN, 3)), lay(flow(LAMP_LOW, 6))]); R['head'] = biggest(soft(Polygon(np.vstack([u, u[-1:] + [.0, .4], u[:1] + [0, .4]])).buffer(0), .010) & nose_); R['front'] = biggest(nose_ - unary_union([R[k] for k in ('grille', 'head', 'net', 'mouth', 'lip')]))
    inner = lambda by: R['head'].buffer(-by, join_style='round'); stroke_ = lambda q, w: LineString(q).buffer(w, cap_style='flat', join_style='mitre')
    R['day'] = biggest(stroke_(lay(flow(DAY[0], 5, 40)), DAY[1]) & inner(.006)); R['turn_F'] = biggest(stroke_(lay(flow(TURN[0], 3, 20)), TURN[1]) & inner(.006) - R['day'].buffer(.002)); R['fin'] = biggest(stroke_(lay(flow(FIN[0], 3, 20)), FIN[1]) & inner(.004) - R['day'].buffer(.004) - R['turn_F'].buffer(.003))
    t = np.arange(20) * 2 * np.pi / 20
    for k, (c, rad) in CELLS.items():
        e = lay([(c[0], c[1], c[2])])[0]; P, _ = r.at(np.array([e, e + [.01, 0], e + [0, .01]])); J = np.stack([P[1] - P[0], P[2] - P[0]], 1) / .01; W_ = np.linalg.inv(np.linalg.cholesky(J.T @ J).T); R[k] = biggest(Polygon(e + (W_ @ np.stack([np.cos(t), np.sin(t)]) * rad).T) & inner(.004) - R['fin'].buffer(.003))  # a circle on the metal, not on the chart
    g = lay(flow(LID, 5)); lid = tail_ & Polygon(np.vstack([g[:1] + (g[:1] - g[1:2]) * 8, g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0); lamp = soft(Polygon(np.vstack([lay(flow(TAIL_TOP, 5)), lay(flow(TAIL_LOW, 7))])).buffer(0), .009) & tail_
    lo, hi = (back(flow(q, 4)) for q in (STRIP_LO, STRIP_HI)); R['strip'] = biggest(between(lo, hi) & lid); under_ = biggest(lid & above(lo, -.6) - R['strip']); R['tail'] = biggest(lamp - lid.buffer(.004)); R['lidlow'] = under_; R['lid'] = biggest(lid - under_ - R['strip'])
    u = lay(flow(APRON, 4)); dark = biggest(tail_ & Polygon(np.vstack([u[:1] - (u[1:2] - u[:1]) * 4, u, u[-1:] + [.1, 0], [[u[-1][0] + .1, -2]], [[u[0][0], -2]]])).buffer(0)); R['pipe'] = biggest(Polygon(sides(lay(PIPE[0]), PIPE[1], closed=True)).buffer(0) & dark); R['mark'] = biggest(Polygon(sides(lay(REFLECTOR[0]), REFLECTOR[1], closed=True)).buffer(0) & tail_); R['apron'] = biggest(dark - R['pipe']); R['rear'] = biggest(tail_ - lid - R['tail'] - dark - R['mark'])
    for (n, (q, w)), to in zip(LOOPS.items(), ('brake', 'turn_R')): g = poly(q, .007) & R['tail'].buffer(-.0035); R[n] = g - g.buffer(-w, join_style='mitre'); R[to] = biggest(g.buffer(-w - .0020, join_style='mitre'))
    R['white'] = biggest(poly(*WHITE) & R['tail'].buffer(-.004) - R['loop_low'].buffer(.002)); a, b_, c, d = (np.array(p) for p in WHITE[0])
    for i in range(4): u, v = (i + .10) / 4, (i + .80) / 4; R[f'reverse{i}'] = biggest(poly([a + (b_ - a) * u, a + (b_ - a) * v, d + (c - d) * v, d + (c - d) * u]) & R['white'].buffer(-.003))
    return B, R, edges


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


even3 = dense


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0031, bend=.075, turn=.10, rows='all', cells=(.050, .035)), dict(step=.8, fine=.0068, sag=.0170, bend=.26, turn=.26, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    if not rows: body = [(S.body.U[S.h * 2:S.h * 20, S.row(7)], .5)]; back = View(Sheets(S), S.ring, Z, Y, lambda P: P[..., 0] > 3.50); return dict(body=body, ring=[(back(np.stack([np.linspace(0, .60, 41), np.full(41, y)], 1)), .28) for y in (1.0, .63, .585)])  # the back of the car stays upright under the edge of the lid
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(5.2))); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.30); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.50); many = rows == 'all'; body, band = [], []
    for h in 'FR':
        for k in ((.024, .036, .050) if many else (.040,)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .075 if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    see = dict(flank=(flank, body), top=(top, body), front=(front, band), back=(back, band))
    for c, view, u0, u1, gap in CREASES:
        if not many and c is not FOLD: continue
        see_, into = see[view]; into += [(see_(q), gap if many else gap * 3) for q in c.rows(u0, u1, not many)]
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1., .69, .38): t = np.linspace(0, 2 * np.pi, 41); u = BOWL[0] * np.cos(t) * k ** .5; v = np.sign(np.sin(t)) * BOWL[1] * (k - (u / BOWL[0]) ** 2).clip(0); body.append((flank(np.stack([gx + u, gy + v + u * lean], 1)), .036 if k > .5 else .05))
        band += [(back(q[(q[:, 0] > .02) & (q[:, 1] < .885)]), None) for q in RECESS.rows(61)] + [(r.uv(np.stack([np.interp(q[:, 0], WAY[0], WAY[1]), q[:, 1], np.interp(q[:, 0], WAY[0], WAY[2])], 1)), None) for q in SCOOP.rows(25, at=(0, .5, 1))]
        crease = b.U[:, S.row(7)]; body += [(crease[S.h * 5:S.h * 20] + [0, k], .12) for k in (-.012, .012)] + [(b.U[int(S.h * 6.3):int(S.h * 9.5), int(S.row(j))], .055) for j in (3.45, 3.9, 4.4)]  # the last: the hollow at the foot of the pillar
        z = np.linspace(.03, .74, 40); band += [(back(np.stack([z, 0 * z + y], 1)), .13) for y in (.62, .585, .55)]
        for i, part in ((0, slice(None, (COLUMNS - 1) * S.h + 1)), (-1, slice((COLUMNS + STATIONS - 2) * S.h, None))):  # close to both sides of the edge of the hood and of the lid: the slope changes there within a hand's breadth
            for k in (.008, .026):
                for c, q, into in ((b, b.U[i, S.row(7) + 2:] + [-k if i else k, 0], body), (r, r.U[part, -1][2:-1] - [0, k], band)):
                    z = c.at(q)[0][:, 2]; dip = np.nonzero((z > .42) & (z < .60))[0]  # where the edge of the hood dips to the inner corner of the lamp the points stand closer
                    into += [(q, .058)] if i else [(q[:dip[0] + 1], .08), (q[dip[0]:dip[-1] + 1], .022), (q[dip[-1]:], .08)]
            for k in (.048, .074) if i else (): band.append((r.U[part, -1][2:-1] - [0, k], .09))
    if not many: body += [(b.U[S.h * 8:S.h * 17, S.row(5)], .6), (b.U[S.h * 2:S.h * 20, S.row(7)], .28), (b.U[S.h * 2:S.h * 20, S.row(6)], .40), *((flank(np.stack([np.linspace(.50, 2.46, 40), np.full(40, y)], 1)), .36) for y in (.80, .66))]  # the doors stay one calm sheet from the shoulder down
    return dict(body=body, ring=band)


def wider(g, by):
    """a little larger all round, without new points: what lies behind an opening reaches past its edge"""
    return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def across(K, g, by):
    """the strip along the middle of the car as long as the opening g there: the frame round it and the glass in it have other points on that line, and slivers would be left between them"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < 1e-6]; return substring(m, min(at), max(at)).buffer(by, cap_style='flat') if at else Polygon()


def rolled(S, g, p):
    """the bright line round the windows is a rounded moulding: its slope turns outwards at its outer edge and inwards at the inner one, or it mirrors the same sky as the paint beside it and is not seen"""
    E, N = S.body.at(dense(np.array(g.exterior.coords), .01)); d, k = cKDTree(E).query(p['P']); t = unit(np.gradient(E, axis=0))[k]; out = np.cross(t, N[k]); out *= np.sign(((E[k] - E.mean(0)) * out).sum(1))[:, None]; return dict(p, N=unit(p['N'] + out * (.75 * (1 - 2 * np.clip(d / EDGE, 0, 1)))[:, None]))


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (flare, FOLD, BONNET), (flare,))[level]
    K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, V['rows']); whole, near = level == 2, level == 0; rough = dict(void=8, dark=8, marker=2, glass=1.6, trim=2.5, gloss=2.5); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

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
    ring_nose, ring_tail = ('head', 'grille', 'net', 'mouth', 'lip', 'front'), ('tail', 'strip', 'mark', 'pipe', 'apron', 'lidlow', 'lid', 'rear')
    whole_ = set_precision(B['body'], GRID); area = lambda A, whole_=whole_: {k: biggest(shapely.intersection(biggest(set_precision(g, GRID)), whole_, grid_size=GRID)) for k, g in A.items()}  # an outline that ends on the edge of the skin may leave a speck of a line there beside the area
    flat = dict(body=tiled(B['body'], area(dict(dloF=B['dlo'] & B['doorF'], dloR=B['dlo'] & B['doorR'], back=B['back'], shield=B['shield'], doorF=B['doorF'] - B['dlo'], doorR=B['doorR'] - B['dlo'], sill=B['sill'], skirt=B['skirt'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], side=B['side']))), ring=tiled(R['nose'], area({k: R[k] for k in ring_nose}, set_precision(R['nose'], GRID))) | tiled(R['tail_whole'], area({k: R[k] for k in ring_tail if not (whole and k in ('mark',))}, set_precision(R['tail_whole'], GRID)))); lines = {}
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k not in ('dloF', 'dloR')} | dict(dlo=biggest(shapely.union_all([flat['body'][k] for k in ('dloF', 'dloR')], grid_size=GRID)))
    metal = dict(body=['hood', 'fender', 'roof', 'lid', 'doorF', 'doorR', 'side', 'sill'], ring=['front', 'lid', 'lidlow', 'rear']); grid = {}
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
    y = np.interp(.0, *RECESS.line_().T); foot_ = View(Sheets(S), S.ring, Z, Y, lambda P: P[..., 0] > 3.50)(np.array([[.0, y + d] for d in (RECESS.wide * np.array([1, .67, .33, 0]) - RECESS.out)])) if near else ()
    for i, c in enumerate(charts): lines[c.name] = [(n, LineString(pair[i]), list(borders[n][i])) for n, pair in edges.items()]; flat[c.name] = agreed(c, flat[c.name], [Kept(e, k) for _, e, k in lines[c.name]] + ([Kept(m, list(foot_)) for m in middle[c.name] if m.distance(Point(foot_[0])) < .005] if near and c is S.ring else []), middle[c.name], V['fine'])
    b, r = flat['body'], flat['ring']; called = dict(sill='side', lidlow='lid')
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (ring_nose, ring_tail))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', group(r, ['lid']), 'rear'); cut('paint', 'ring', r['lidlow'], 'rear'); cut('paint', 'ring', r['rear'], 'rear')
    else:
        for chart, A in flat.items():
            names = metal[chart]; seams = [A[m].boundary & A[n].boundary for i, m in enumerate(names) for n in names[i + 1:]]
            for n, e, k in lines[chart]:  # the lines between the charts: a gap at the hood; none over the edge of the boot, and where the charts part on the sides there is none on the car (GAPS)
                if n == 'top F': seams.append(LineString(k))
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            for n in names: cut('paint', chart, A[n], called.get(n, n), seam=seams)
    # ---- glass and what frames it
    thin = V['fine']
    if whole: cut('glass', 'body', b['dlo'], 'side'); cut('glass', 'body', b['shield'], 'shield'); cut('glass', 'body', b['back'], 'back')
    else:
        for n, g, P in (('doorF', b['dloF'], ('pane_F',)), ('doorR', b['dloR'], ('pane_R', 'pane_Q'))):
            panes = [B[p].simplify(thin * 2) for p in P]; panes = [p for p in panes if not p.is_empty and p.area > 1e-3]; frame = (g - B['dlo'].buffer(-EDGE).simplify(thin * 1.5)); rubber = (unary_union([p.buffer(SEAL, join_style='mitre') for p in panes]) & g - frame.buffer(1e-4)).simplify(thin * 2); m = len(K.parts); cut('chrome', 'body', frame, n); K.parts[m:] = [rolled(S, B['dlo'], p) for p in K.parts[m:]]; cut('gloss', 'body', g - rubber - frame, n); cut('seal', 'body', rubber - unary_union(panes), n); [cut('glass', 'body', p, n, .006 if near else .004) for p in panes]; [wall('seal', 'body', p, .042, n) for p in panes if near]
        for n, by in (('shield', .034), ('back', .036)): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B[n], by).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), n); cut('glass', 'body', clear, n); wall('gloss', 'body', clear, .042, n)
    for (n, q), v in zip(GAPS.items(), ('fender', 'side')): m = len(K.parts); K.ribbon('gap', 'ring', sides(S.ring.uv(np.array(q[0])), q[1], step=.03), .0052, -.0019 if near else -.006, name=n, step=.05 if near else .14)
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near); cut('gloss', 'ring', r['apron'], 'rear'); cut('shadow', 'ring', r['lip'], 'front'); cut('shadow', 'body', b['skirt'], 'side')
    if whole: cut('bright', 'ring', r['strip'], 'lid'); cut('void', 'ring', r['pipe'], 'rear')
    if not whole: cut('chrome', 'ring', r['mark'], 'rear', size=.03); cut('gloss', 'ring', r['strip'], 'lid')
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    # ---- the openings in front and the lamps. Near by they are hollow; from afar their floors lie in the skin itself, on the same outlines, so that no gap is left round them, and what is in them lies `out` metres before it
    over, rim = (.0012, .0045) if near else (-.006, 0)  # the clear cover of a lamp: with the skin; from afar before all that lies in it
    out = (0, .008, .010)[level]
    if near:
        for k, d in (('grille', .070), ('net', .045), ('mouth', .060)): cut('void', 'ring', wider(r[k], .010) & nose_, 'front', d, own=.004); wall('void', 'ring', r[k].simplify(.0012), d, 'front')
        cut('void', 'ring', wider(r['pipe'], .006) & tail_, 'rear', .070, own=.003); wall('void', 'ring', r['pipe'], .070, 'rear')
        cut('dark', 'ring', wider(r['head'], .004) & nose_, 'front', .046, piece='lamp', own=.004); wall('dark', 'ring', r['head'], .046, 'front', 'lamp')
    else: [cut('void', 'ring', r[k], 'front') for k in ('grille', 'net', 'mouth')]; [cut('void', 'ring', r['pipe'], 'rear') for _ in range(not whole)]; cut('housing', 'ring', r['head'], 'front', piece='lamp')
    if near: K.cover('ring', r['head'].simplify(thin), 'front', over, rim)
    marks = (('light_tail', 'loop'), ('light_tail', 'loop_low'), ('light_brake', 'brake'), ('light_rear_L', 'turn_R'))  # behind there is red glass in the skin itself, with the light let into it, and a hollow only where the lamp is clear
    if whole: cut('marker', 'ring', r['tail'], 'rear', piece='lamp'); [cut(role, 'ring', R[k], 'rear', -out, piece='lamp', own=thin * .7) for role, k in marks]
    else:
        clear = biggest(R['white'].simplify(thin * .5) & r['tail']); lit = [(role, R[k].simplify(thin * (.4 if near else .8)) & r['tail'] - clear) for role, k in marks]; cut('marker', 'ring', r['tail'] - clear - unary_union([g for _, g in lit]), 'rear', piece='lamp'); [cut(role, 'ring', g, 'rear', piece='lamp') for role, g in lit]
        cut('dark', 'ring', wider(clear, .003) & tail_ if near else clear, 'rear', .021 * near, piece='lamp')
        if near: wall('gloss', 'ring', clear, .021, 'rear', 'lamp'); K.cover('ring', clear, 'rear', over, 0)
    lights = [('light_drl', 'day', 'front', .008), ('light_front_L', 'turn_F', 'front', .010), ('light_low', 'low0', 'front', .018), ('light_high', 'high0', 'front', .018), ('silver', 'fin', 'front', .012)] + [('light_reverse', f'reverse{i}', 'rear', .010) for i in range(4)]
    for role, k, name, at in lights:
        if whole and k in ('reverse0', 'reverse2', 'fin'): continue
        cut(role, 'ring', R[k], name, at if near else -out, piece='lamp', own=thin * (.6 if near else .8), size=.010 if role == 'light_drl' else None)
        if near and role in ('light_low', 'light_high', 'light_reverse'): wall('silver' if name == 'front' else 'dark', 'ring', R[k].simplify(thin * .6), at + .014, name, 'lamp', top=at, stands=True)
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
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'clear'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k, oy - q.y * k), n, fill='black')
        for n, g in A.items(): print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
