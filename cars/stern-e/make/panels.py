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

ARCH = .380  # radius of the openings for the wheels
EDGE, SEAL = .017, .009  # how broad the bright line round the side windows is, and the dull black rubber within it
BOWL = (.140, .050)  # the hollow behind a handle, half its length and half its height: a lens with a point at both ends, a little longer than the handle
GRIP = {'F': (1.602, .905, .015), 'R': (2.605, .910, .010)}  # the handles: x, y, how they lean


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """a lip round each wheel opening"""
    out = np.zeros(P.shape[:-1])
    for h, much in (('F', .0026), ('R', .0026)):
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


side_ = lambda z: smooth((z - .6) / .1)
FOLD = Crease([(.42, .345), (1.40, .372), (2.56, .402)], (0, 1), crest(.0062, .110, .050, .008), lambda x, y, z: side_(z) * smooth((x - .46) / .45) * smooth((2.56 - x) / .40))  # the only line below the shoulder: over the sill from wheel to wheel, dying out at both ends
hood_ = lambda x, y, z: smooth((y - .74) / .06) * smooth((x + .62) / .30) * smooth((.52 - x) / .25)
BONNET = Crease([(-.62, .150), (-.29, .222), (.09, .372), (.52, .500)], (0, 2), step(.0055, .034, .007), hood_, -1), Crease([(-.62, .100), (-.20, .135), (.50, .215)], (0, 2), step(.0022, .040, .009), hood_, -1)  # the line on each half of the hood, spreading towards the windscreen: its middle lies higher; and a faint one within it
CREASES = [(FOLD, 'flank', .50, 2.52, .17), (BONNET[0], 'top', -.50, .47, .13), (BONNET[1], 'top', -.48, .45, .14)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (flare, bowls, *(c[0] for c in CREASES))

# ---- the outlines. Every one is told by its corners; between them it runs straight, or bends one way (made in lines.py). What each thing is, is written in notes.md
HOOD_SIDE = [(-.555, .765), (-.488, .775), (-.36, .789), (-.15, .7895), (.014, .788), (.22, .782), (.40, .770), (.50, .759), (.566, .745), (.616, .718)]  # the hood ends here beside the fender (x, z)
GRILLE = [(.0005, .7315), (.456, .7225), (.500, .626), (.428, .4960), (.0005, .4700)], (0, .042, .030, .060, 0), (-.002,)  # the wide mouth, left half (z, y): flat above, a blunt point at the side, narrower below; corners, how round each is
NET_TOP = [(-.86, .409, -.02), (-.829, .409, .425), (-.665, .464, .735), (-.526, .279, .850)], (0, .060, .075, 0), (0, 0, -.014)  # the lower opening: level behind the plate, then up over the corner and down to a point
CHROME_HI = [(-.86, .331, -.02), (-.820, .331, .462), (-.770, .2865, .600), (-.526, .2830, .8485)], (0, .045, .045, 0)  # the upper edge of the bright blade across the bumper: level, one step down, level again out to the point
CHROME_LO = [(-.86, .311, -.02), (-.825, .307, .440), (-.778, .2510, .568), (-.600, .2580, .806), (-.526, .2800, .8480)], (0, .045, .045, .020, 0)  # and its lower edge
MOUTH = .508  # how far out the low opening under the blade reaches; LIP is its lower edge
LIP = [(-.02, .2565), (.512, .2560), (.600, .2300), (.95, .2230)], (0, .02, .05, 0)  # below: the dark apron in the middle, paint runs under the blade outside it
LAMP_LOW = [(-.747, .727, .542), (-.748, .5880, .592), (-.590, .5860, .775), (-.384, .737, .8305)], (.014, .055, .075, 0), (.0, .003, -.004)  # the head lamp from its inner tip: down, along, and up to its outer tip
DAY = [(-.728, .668, .590), (-.737, .697, .570), (-.655, .7315, .678), (-.507, .7515, .775), (-.412, .7455, .815)], (0, .008, .12, .10, 0), .0078  # the light: a short foot at the inner end, then all along the upper edge; half its width
TURN = [(-.60, .7275, .715), (-.505, .7365, .778), (-.430, .7330, .815)], .0045
FIN = [(-.625, .6165, .738), (-.545, .6210, .800), (-.408, .710, .8315)], .0050  # a bright blade at the lower outer edge of the lamp
CELLS = dict(high0=((-.648, .667, .692), .027), low0=((-.558, .684, .766), .027))  # two lenses: middle and radius
SEAM = {'F': [(-.315, .735), (-.24, .69), (-.16, .61)], 'R': [(3.46, .82), (3.34, .73), (3.13, .58)]}  # where the two charts part under the tips of the lamps: no line of the car, the true gaps are GAPS
GAPS = {'front': ([(-.436, .6745, .838), (-.238, .632, .896)], 0), 'rear': ([(3.722, .764, .786), (3.665, .695, .838), (3.182, .628, .926)], (0, .07, 0))}  # the gaps between bumpers and fenders
TAIL_TOP = [(3.563, .887, .8345), (3.605, .913, .813), (3.656, .925, .790), (3.74, .929, .736), (3.812, .9255, .648), (3.860, .920, .570), (3.90, .912, .493), (3.938, .9015, .392)]  # the tail lamp, one shape across the gap of the lid: its upper edge from the outer tip in,
TAIL_LOW = [(3.950, .846, .374), (3.941, .8285, .412), (3.913, .8145, .505), (3.866, .7985, .618), (3.782, .7750, .733), (3.722, .7635, .787)]  # its lower edge from the inner end out
LID = [(3.800, 1.003, .640), (3.857, .918, .573), (3.936, .764, .487), (4.012, .632, .420), (4.043, .6305, .002)], (0, .05, .05, .110, 0)  # the gap round the lid of the boot
STRIP_LO, STRIP_HI = [(.584, .9165), (.42, .9125), (.20, .920), (-.02, .9245)], [(.584, .9320), (.40, .9405), (.20, .9445), (-.02, .9455)]  # the bright blade across the lid (z, y)
LOOP = [(3.598, .888, .823), (3.866, .889, .566), (3.894, .842, .540), (3.672, .837, .794)], .0125  # the red light: a line above and one below that meet at both ends; how broad the line is
LOOP_LID = [(3.884, .889, .533), (3.929, .884, .432), (3.944, .856, .394), (3.902, .845, .512)], .0095  # and the same once more on the lid
DOTS = [(3.660, .9045, .787), (3.846, .9045, .598)], 7, (.0085, .0042)  # a row of equal points above it; half their length and height
WHITE = [(3.728, .8315, .755), (3.892, .8315, .546), (3.884, .810, .580), (3.768, .7905, .738)], .004  # below it the clear part with the reversing light, in upright bars
REFLECTOR = [(3.930, .556, .752), (4.036, .5835, .497), (4.034, .5625, .524), (3.957, .5455, .732)], (.004, .006, .008, .006), (-.010, 0, .004)  # a thin red blade
APRON = [(3.880, .322, .752), (3.985, .4235, .688), (4.043, .4235, .440), (4.052, .4075, .392), (4.080, .4075, .002)], (0, .10, .03, .03, 0)  # upper edge of the bright line over the pipes; below it the bumper is dark
PIPE = [(3.925, .3185, .728), (3.995, .390, .648), (4.044, .390, .432), (4.010, .3185, .528)], (.010, .060, .016, .030)  # the bright end of the exhaust on each side
FLAP = [(2.985, .850), (2.985, .985), (3.285, .985), (3.285, .850)]  # the flap of the tank (x, y)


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
    hood_rear = top(flow([(.500, .002), (.505, .2), (.533, .4), (.578, .62), (.640, .80)], 4)); low = top(flow([(.545, .002), (.550, .2), (.577, .4), (.622, .62), (.655, .74)], 4)); x = np.linspace(.56, 1.46, 60); edge = top(np.stack([x, rail_(x)[1] - .012], 1))
    high = top(flow([(1.328, .002), (1.322, .2), (1.303, .4), (1.272, .56), (1.255, .64)], 4)); x = np.linspace(1.24, 2.94, 90); rail = top(np.stack([x, rail_(x)[1]], 1))
    roof_end = top(flow([(2.876, .002), (2.872, .2), (2.858, .4), (2.842, .51), (2.832, .56)], 4)); glass_side = top(flow([(2.70, .420), (2.848, .505), (3.006, .583), (3.136, .632), (3.306, .679), (3.42, .690)], 4)); glass_end = top(flow([(3.566, .002), (3.560, .2), (3.530, .4), (3.474, .55), (3.408, .690), (3.39, .72)], 4)); lid_side = top(flow([(3.36, .672), (3.44, .6985), (3.557, .695), (3.679, .676), (3.788, .643), (3.86, .600)], 4))
    B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead)); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .030)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(roof_end, ahead) & side_of(rail, up)); B['back'] = rounded(b, biggest(DB & side_of(roof_end, behind) & side_of(glass_side, up) & side_of(glass_end, ahead)), .040); B['lid'] = biggest(DB & side_of(glass_end, behind) & side_of(lid_side, up) - B['back'])
    # ---- the side: windows, doors, sill, wheels
    x = np.linspace(.705, 2.932, 120); low_ = on(x); over = flank(flow([(2.932, 1.031), (2.927, 1.070), (2.905, 1.120), (2.851, 1.182), (2.764, 1.243), (2.664, 1.293), (2.530, 1.348), (2.40, 1.379), (2.25, 1.396), (2.10, 1.402), (1.90, 1.401), (1.744, 1.395), (1.60, 1.380), (1.412, 1.339), (1.284, 1.297), (1.158, 1.239), (1.032, 1.173), (.908, 1.097), (.784, 1.012), (.705, .943)], 8, 160)); window = np.vstack([low_, over[1:-1]])  # two strokes: the bright line below, an arch above
    B['dlo'] = soft(Polygon(window).buffer(0), .010); B['clear'] = B['dlo'].buffer(-EDGE - SEAL); line = lambda *q: flank(flow(q, 3, 24))
    sail, post0, post1, bar0, bar1 = line((.950, .90), (.925, 1.24)), line((1.782, .97), (1.798, 1.10), (1.850, 1.42)), line((1.932, .97), (1.946, 1.10), (1.992, 1.42)), line((2.517, .98), (2.530, 1.38)), line((2.556, .98), (2.558, 1.38))
    B['pane_F'], B['pane_R'], B['pane_Q'] = (biggest(B['clear'] & side_of(p, behind) & side_of(q, ahead)) if q is not None else biggest(B['clear'] & side_of(p, behind)) for p, q in ((sail, post0), (post1, bar0), (bar1, None)))
    gap = flank(flow([(.706, .15), (.692, .27), (.669, .40), (.656, .55), (.652, .70), (.656, .82), (.671, .90), (.704, .955), (.76, 1.008)], 6)); close = flank(flow([(1.835, .15), (1.806, .30), (1.779, .42), (1.770, .56), (1.773, .70), (1.785, .81), (1.801, .915), (1.822, 1.014), (1.862, 1.22), (1.905, 1.44)], 6))
    last = flank(np.vstack([flow([(2.475, .19), (2.490, .315), (2.516, .45), (2.558, .56), (2.637, .685), (2.761, .820), (2.860, .908), (2.925, .975), (2.950, 1.04)], 6), [(2.953, 1.10), (2.953, 1.45)]])); foot = flank(flow([(.36, .261), (1.0, .278), (1.8, .299), (2.62, .3155)], 3)); x = np.linspace(.62, 2.99, 60); sill_line = on(x, .004)
    glazed = biggest(B['dlo'] & side_of(last, ahead)); lower = biggest(side_of(gap, behind) & side_of(last, ahead) & side_of(foot, up) - side_of(sill_line, up)); doors = soft(biggest((soft(lower, .022) | glazed.buffer(.006)) & DB & side_of(last, ahead)), .010); B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind))
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the bumpers end. The same line on both charts
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {h: np.vstack([p, (lambda q: q[0] + (q[1] - q[0]) * np.linspace(.12, .92, 8)[:, None])(np.stack([p, np.array(SEAM[h][0])])), flow(SEAM[h], 3)]) for h, p in (('F', P0), ('R', P1))}; ends = {}; row = S.row(7)
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; rest = lambda names: body - unary_union([B[k] for k in names]); bonnets = ('hood', 'cowl', 'shield', 'roof', 'back', 'lid')
    fend = np.vstack([gap[b.at(gap)[0][:, 1] < .940], top(flow([(.752, .776), (.728, .757), (.680, .735), (.610, .710)], 3, 16))]); step_ = flank(flow([(.30, .204), (1.0, .200), (1.8, .203), (2.70, .212)], 3)); B['skirt'] = biggest(rest(()) & side_of(step_, down)); B['sill'] = biggest(rest(()) & side_of(foot, down) - B['skirt']); B['fender'] = biggest(side_of(fend, ahead, .3) & rest(bonnets) - B['sill'] - B['skirt'])
    B['side'] = biggest(rest((*bonnets, 'doorF', 'doorR', 'fender', 'sill', 'skirt'))); B['body'] = body; B['wheels'] = wheels
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); nose_, tail_ = R['nose'], R['tail_whole']; poly = lambda q, by=0.: soft(Polygon(lay(q)).buffer(0), by); above = lambda u, d=.4: Polygon(np.vstack([u, u[-1:] + [0, d], u[:1] + [0, d]])).buffer(0); between = lambda u, v: Polygon(np.vstack([u, v[::-1]])).buffer(0)
    R['grille'] = biggest(Polygon(np.vstack([flat_(front, GRILLE), front(np.array([[-.03, .470], [-.03, .7315]]))])).buffer(0) & nose_)
    hi, lo = edge_(CHROME_HI), edge_(CHROME_LO); R['blade_F'] = biggest(between(lo, hi) & nose_); R['net'] = biggest(between(hi, edge_(NET_TOP)) & nose_ - R['blade_F'])
    u = flat_(front, LIP); box = Polygon(front(np.array([(-.03, .20), (MOUTH, .20), (MOUTH, .36), (-.03, .36)]))).buffer(0); R['mouth'] = biggest(above(u) & above(lo, -.4) & box & nose_ - R['blade_F']); R['lip'] = biggest(nose_ & above(u, -.4) - R['blade_F'] - R['mouth'])
    u = edge_(LAMP_LOW); R['head'] = biggest(Polygon(np.vstack([u, u[-1:] + [.0, .4], u[:1] + [0, .4]])).buffer(0) & nose_); R['front'] = biggest(nose_ - unary_union([R[k] for k in ('grille', 'head', 'net', 'blade_F', 'mouth', 'lip')]))
    inner = lambda by: R['head'].buffer(-by, join_style='round'); stroke_ = lambda q, w: LineString(q).buffer(w, cap_style='flat', join_style='mitre')
    R['day'] = biggest(stroke_(sides(lay(DAY[0]), DAY[1], step=.02), DAY[2]) & inner(.006)); R['turn_F'] = biggest(stroke_(lay(flow(TURN[0], 3, 20)), TURN[1]) & inner(.006) - R['day'].buffer(.002)); R['fin'] = biggest(stroke_(lay(flow(FIN[0], 3, 20)), FIN[1]) & inner(.004) - R['day'].buffer(.004) - R['turn_F'].buffer(.003))
    t = np.arange(20) * 2 * np.pi / 20
    for k, (c, rad) in CELLS.items():
        e = lay([(c[0], c[1], c[2])])[0]; P, _ = r.at(np.array([e, e + [.01, 0], e + [0, .01]])); J = np.stack([P[1] - P[0], P[2] - P[0]], 1) / .01; W_ = np.linalg.inv(np.linalg.cholesky(J.T @ J).T); R[k] = biggest(Polygon(e + (W_ @ np.stack([np.cos(t), np.sin(t)]) * rad).T) & inner(.004) - R['fin'].buffer(.003))  # a circle on the metal, not on the chart
    g = edge_(LID); lid = tail_ & Polygon(np.vstack([g[:1] + (g[:1] - g[1:2]) * 8, g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0); lamp = soft(Polygon(np.vstack([lay(flow(TAIL_TOP, 5)), lay(flow(TAIL_LOW, 4))])).buffer(0), .007) & tail_
    lo, hi = (back(flow(q, 4)) for q in (STRIP_LO, STRIP_HI)); R['strip'] = biggest(between(lo, hi) & lid); under_ = biggest(lid & above(lo, -.6) - R['strip']); R['tail'], R['tail_lid'] = biggest(lamp - lid), biggest(lamp & under_); R['lidlow'] = biggest(under_ - R['tail_lid']); R['lid'] = biggest(lid - under_ - R['strip'])
    u = edge_(APRON); dark = biggest(tail_ & Polygon(np.vstack([u[:1] - (u[1:2] - u[:1]) * 4, u, u[-1:] + [.1, 0], [[u[-1][0] + .1, -2]], [[u[0][0], -2]]])).buffer(0)); R['pipe'] = biggest(Polygon(sides(lay(PIPE[0]), PIPE[1], closed=True)).buffer(0) & dark); R['mark'] = biggest(Polygon(sides(lay(REFLECTOR[0]), REFLECTOR[1], REFLECTOR[2], closed=True)).buffer(0)); R['apron'] = biggest(dark - R['pipe']); R['rear'] = biggest(tail_ - lid - R['tail'] - dark - R['mark'])
    for n, (q, w), into in (('loop', LOOP, 'tail'), ('loop_lid', LOOP_LID, 'tail_lid')): g = poly(q, .006) & R[into].buffer(-.0035); R[n] = g - g.buffer(-w, join_style='mitre'); R['turn_R' if into == 'tail' else 'brake_lid'] = biggest(g.buffer(-w - .0025, join_style='mitre'))
    a, c = np.array(DOTS[0]); L_, H_ = DOTS[2]
    for i, k in enumerate(np.linspace(0, 1, DOTS[1])): m = a + (c - a) * k; e = (c - a) / np.linalg.norm(c - a) * L_; R[f'dot{i}'] = poly([m - e - [0, H_, 0], m + e - [0, H_, 0], m + e + [0, H_, 0], m - e + [0, H_, 0]]) & R['tail'].buffer(-.002)
    R['white'] = biggest(poly(*WHITE) & R['tail'].buffer(-.004) - R['loop'].buffer(.002)); a, b_, c, d = (np.array(p) for p in WHITE[0])
    for i in range(4): u, v = (i + .10) / 4, (i + .80) / 4; R[f'reverse{i}'] = biggest(poly([a + (b_ - a) * u, a + (b_ - a) * v, d + (c - d) * v, d + (c - d) * u]) & R['white'].buffer(-.003))
    return B, R, edges


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


even3 = dense


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0031, bend=.075, turn=.10, rows='all', cells=(.043, .031)), dict(step=.8, fine=.006, sag=.0145, bend=.26, turn=.26, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    if not rows: body = [(S.body.U[S.h * 2:S.h * 20, S.row(7)], .5)]; back = View(Sheets(S), S.ring, Z, Y, lambda P: P[..., 0] > 3.50); return dict(body=body, ring=[(back(np.stack([np.linspace(0, .60, 41), np.full(41, y)], 1)), .28) for y in (1.0, .63, .585)])  # the back of the car stays upright under the edge of the lid
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(5.2))); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.30); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.50); many = rows == 'all'; body, band = [], []
    for h in 'FR':
        for k in ((.024, .036, .050) if many else (.040,)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .075 if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    see = dict(flank=(flank, body), top=(top, body), front=(front, band), back=(back, band))
    for c, view, u0, u1, gap in CREASES:
        if not many and c not in (FOLD, BONNET[0]): continue
        see_, into = see[view]; into += [(see_(q), gap if many else gap * 3) for q in c.rows(u0, u1, not many)]
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1., .69, .38): t = np.linspace(0, 2 * np.pi, 41); u = BOWL[0] * np.cos(t) * k ** .5; v = np.sign(np.sin(t)) * BOWL[1] * (k - (u / BOWL[0]) ** 2).clip(0); body.append((flank(np.stack([gx + u, gy + v + u * lean], 1)), .036 if k > .5 else .05))
        crease = b.U[:, S.row(7)]; body += [(crease[S.h * 5:S.h * 20] + [0, k], .12) for k in (-.012, .012)]
        z = np.linspace(.03, .74, 40); band += [(back(np.stack([z, 0 * z + y], 1)), .13) for y in (.62, .585, .55)]
        for i, part in ((0, slice(None, (COLUMNS - 1) * S.h + 1)), (-1, slice((COLUMNS + STATIONS - 2) * S.h, None))):  # close to both sides of the edge of the hood and of the lid: the slope changes there within a hand's breadth
            for k in (.008, .026): body.append((b.U[i, S.row(7) + 2:] + [-k if i else k, 0], .08)); band.append((r.U[part, -1][2:-1] - [0, k], .08))
            for k in (.048, .074) if i else (): band.append((r.U[part, -1][2:-1] - [0, k], .09))
    if not many: body += [(b.U[S.h * 8:S.h * 17, S.row(5)], .6), (b.U[S.h * 2:S.h * 20, S.row(7)], .28), (b.U[S.h * 2:S.h * 20, S.row(6)], .40), *((flank(np.stack([np.linspace(.50, 2.62, 40), np.full(40, y)], 1)), .36) for y in (.80, .66))]  # the doors stay one calm sheet from the shoulder down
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
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (flare, FOLD, BONNET[0]), (flare,))[level]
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
    ring_nose, ring_tail = ('head', 'grille', 'net', 'blade_F', 'mouth', 'lip', 'front'), ('tail', 'tail_lid', 'strip', 'mark', 'pipe', 'apron', 'lidlow', 'lid', 'rear')
    whole_ = set_precision(B['body'], GRID); area = lambda A: {k: biggest(shapely.intersection(biggest(set_precision(g, GRID)), whole_, grid_size=GRID)) for k, g in A.items()}  # an outline that ends on the edge of the skin may leave a speck of a line there beside the area
    flat = dict(body=tiled(B['body'], area(dict(dloF=B['dlo'] & B['doorF'], dloR=B['dlo'] & B['doorR'], back=B['back'], shield=B['shield'], doorF=B['doorF'] - B['dlo'], doorR=B['doorR'] - B['dlo'], sill=B['sill'], skirt=B['skirt'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], side=B['side']))), ring=tiled(R['nose'], {k: R[k] for k in ring_nose}) | tiled(R['tail_whole'], {k: R[k] for k in ring_tail if not (whole and k in ('mark',))})); lines = {}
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
    for i, c in enumerate(charts): lines[c.name] = [(n, LineString(pair[i]), list(borders[n][i])) for n, pair in edges.items()]; flat[c.name] = agreed(c, flat[c.name], [Kept(e, k) for _, e, k in lines[c.name]], middle[c.name], V['fine'])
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
    if whole: [cut('bright', 'ring', r[k], n) for k, n in (('blade_F', 'front'), ('strip', 'lid'))]; cut('void', 'ring', r['pipe'], 'rear')
    if not whole: cut('reflector', 'ring', r['mark'], 'rear', size=.018); [cut('gloss', 'ring', r[k], n) for k, n in (('blade_F', 'front'), ('strip', 'lid'))]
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
    marks = dict(tail=(('light_tail', 'loop'), ('light_rear_L', 'turn_R'), *(('light_brake', f'dot{i}') for i in range(DOTS[1]))), tail_lid=(('light_tail', 'loop_lid'), ('light_brake', 'brake_lid')))
    for h, name in (('tail', 'rear'), ('tail_lid', 'lid')):  # behind there is red glass in the skin itself, with the light let into it, and a hollow only where the lamp is clear
        if whole:
            cut('marker', 'ring', r[h], name, piece='lamp'); [cut(role, 'ring', R[k], name, -out, piece='lamp', own=thin * .7) for role, k in marks[h] if not k.startswith('dot')]; continue
        clear = biggest(R['white'].simplify(thin * .5) & r[h]) if h == 'tail' else Polygon(); lit = [(role, R[k].simplify(thin * .4) & r[h] - clear) for role, k in marks[h]]; cut('marker', 'ring', r[h] - clear - unary_union([g for _, g in lit]), name, piece='lamp'); [cut(role, 'ring', g, name, piece='lamp') for role, g in lit]
        if h == 'tail': cut('dark', 'ring', wider(clear, .003) & tail_ if near else clear, name, .021 * near, piece='lamp'); [wall('gloss', 'ring', clear, .021, name, 'lamp') for _ in range(near)]; [K.cover('ring', clear, name, over, 0) for _ in range(near)]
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
