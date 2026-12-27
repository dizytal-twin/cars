"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places seen from above (x, z), from the side (x, y), from in front (z, y) or in space (x, y, z), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them. To alter the car by hand move these places: each line says what it is."""
import numpy as np
from shape import COLUMNS, HUB, STATIONS, strokes  # noqa: F401  first: it knows where made/ is
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from sheet import Sheets, soft
from surface import smooth, unit
from lines import flow, sides
from cut import GRID, Cut, Kept, View, X, Y, Z, agreed, along, biggest, cells, chains, mirrored, picked, side_of, straight, tiled

ARCH = .392  # radius of the openings for the wheels
STRIP = .0145  # half the bright line on the hood, and the gap beside it
EDGE, SEAL = .017, .010  # how broad the bright line round the side windows is, and the dull black rubber within it
BOWL = (.143, .052)  # the hollow behind a handle, half its length and half its height: a lens with a point at both ends, a little longer than the handle
GRIP = {'F': (1.470, .811, .088), 'R': (2.493, .845, .075)}  # the handles: x, y, how they lean


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """a lip round each wheel opening"""
    out = np.zeros(P.shape[:-1])
    for h, much in (('F', .0040), ('R', .0040)):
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
FOLD_F = Crease([(.50, .420), (1.05, .4445), (1.62, .460)], (0, 1), crest(.010, .110, .036, .004), lambda x, y, z: side_(z) * smooth((x - .58) / .42) * smooth((1.60 - x) / .30))  # low on the front door: an edge that starts at the wheel and dies out
FOLD_R = Crease([(1.68, .468), (2.10, .493), (2.60, .503)], (0, 1), crest(.011, .110, .040, .004), lambda x, y, z: side_(z) * smooth((x - 1.72) / .42) * smooth((2.62 - x) / .10))  # and on the rear door, from nothing to the wheel
hood_ = lambda x, y, z: smooth((y - .69) / .05) * smooth((x + .86) / .10) * smooth((.29 - x) / .20)
BONNET = Crease([(-.86, .290), (-.28, .374), (.30, .452)], (0, 2), step(.0055, .026, .006), hood_, -1), Crease([(-.80, .455), (-.25, .553), (.30, .620)], (0, 2), step(.0030, .034, .008), hood_, -1)  # the two lines on each half of the hood: its middle lies higher
BROW = Crease([(.50, .574), (.68, .590), (.87, .628)], (2, 1), step(-.010, .030, .007), lambda x, y, z: (x < -.2) * smooth((z - .53) / .09) * smooth((.885 - z) / .20) * smooth((y - .44) / .11), -1)  # under the lamp: below it the bumper falls back
STEP = Crease([(0, .7655), (.30, .7650), (.62, .7640)], (2, 1), step(-.008, .020, .005), lambda x, y, z: (x > 3.3) * smooth((.606 - z) / .12) * smooth((y - .650) / .10), -1)  # under the red line across the boot its lid goes in
CREASES = [(FOLD_F, 'flank', .62, 1.58, .16), (FOLD_R, 'flank', 1.74, 2.56, .16), (BONNET[0], 'top', -.80, .24, .13), (BONNET[1], 'top', -.72, .24, .13), (BROW, 'front', .56, .86, .055), (STEP, 'back', .01, .585, .10)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (flare, bowls, *(c[0] for c in CREASES))

# ---- the outlines. Every one is told by its corners; between them it runs straight, or bends one way (made in lines.py). What each thing is, is written in notes.md
GRILLE = [(.0005, .661), (.462, .648), (.584, .594), (.462, .3945), (.0005, .3945)], (0, .030, .012, .016, 0), (-.004,)  # one wide six-sided mouth, left half (z, y): corners, how round each is, how its sides bow; its top follows the edge of the hood
NET = [(.0005, .3535), (.480, .3505), (.572, .233), (.545, .2285), (.0005, .2285)], (0, .014, .010, .008, 0)  # the lower opening, a flat trapezoid
LIP = [(-.02, .222), (.575, .2265), (.700, .2045), (.97, .2045)], (0, .03, .05, 0)  # under it the dark lip: level in front, then it runs out towards the wheel
CHROME = [(-.94, .375, .0), (-.489, .3725, .880), (-.578, .553, .820)], (0, .030, 0)  # the bright line of the bumper: level across the car, then up in a hook: two straight strokes and one tight bend
VENT = [(-.586, .533, .815), (-.710, .3845, .728), (-.508, .3845, .868)], (.004, .003, .014), (.034,)  # the black corner inside the hook: straight below and outside, hollow towards the car
LAMP_LOW = [(-.806, .684, .528), (-.716, .619, .708), (-.497, .649, .834), (-.275, .790, .811)], (0, .070, .080, 0), (.004, .003, .002)  # the head lamp from its inner tip: down, along, and up to its outer tip
BAND_IN, BAND = .007, .0225  # the light at its lower edge: how far inside, how broad
CELLS = dict(high0=.345, high1=.485, low0=.625, low1=.765)  # four equal lamps in a row: where their middles lie, as shares of the way along the lamp
LAMP_TOP = [(-.806, .684, .528), (-.60, .752, .735), (-.275, .790, .811)]
SEAM = {'F': [(-.262, .700), (-.10, .50)], 'R': [(3.455, .790), (3.34, .665), (3.0, .60)]}  # where the two charts part under the tips of the lamps: no line of the car, the true gaps are GAPS
GAPS = {'front': ([(-.425, .703, .834), (-.205, .629, .890)], 0), 'rear': ([(3.603, .815, .765), (3.532, .706, .838), (3.110, .619, .900)], (0, .06, 0))}  # the gaps between bumpers and fenders
SHELF = [(3.835, .424), (3.700, .658), (3.480, .772)]  # the inner edge of the black top of the tail lamp (x, z); its outer edge is that of the skin
TAIL_LOW = [(3.480, .923, .783), (3.592, .8105, .770), (3.830, .7675, .585)], (0, .022, 0), (.0, .003)  # its lower edge, from the tip to the lid
LID = [(3.755, .985, .633), (3.830, .645, .600), (3.893, .632, .002)], (0, .125, 0)  # the gap round the lid of the boot: straight down, one round corner, and across
BLADE = [(.645, .931), (.434, .9745), (.420, 1.03)], (0, .006, 0)  # the part of the lamp that runs up along the edge of the lid
STRIPE = (.7675, .7925)  # and the line across it: from, to (y)
LOOP = [(3.664, .914, .742), (3.768, .964, .626), (3.768, .934, .626), (3.7135, .908, .699), (3.7315, .822, .674), (3.790, .806, .606), (3.808, .773, .616), (3.7135, .795, .728)], .007  # the bent light in the body half, one band of even width in three straight strokes
WHITE = [(3.716, .906, .697), (3.766, .931, .627), (3.779, .812, .620), (3.733, .824, .673)], .003  # inside it the reversing light, in bars
THREE = [(3.528, .904, .775), (3.612, .892, .754), (3.655, .832, .762), (3.594, .834, .778)]  # the three short bars at the tip: over, over, below, below
APRON = [(3.400, .283, .890), (3.735, .326, .780), (3.906, .548, .538), (3.920, .541, .002)], (0, .050, .045, 0), (0, 0, .002)  # upper edge of the black part of the rear bumper: along, up, and across over the plate
PANEL = [(-.05, .514), (.515, .522), (.625, .4275), (.332, .4275), (.280, .379), (-.05, .379)], (0, .026, .006, .010, .010, 0)  # what is painted inside it (z, y)
REFLECTOR = [(.430, .4145), (.648, .4045), (.638, .3830), (.422, .3865)]
FOG = [(.322, .4195), (.427, .4148), (.419, .3865), (.322, .3910)]
FLAP = [(2.755, .853), (2.800, 1.010), (3.075, 1.010), (3.000, .853)]  # the flap of the tank, on the left (x, y)


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    stroke = strokes(); bright, rail_ = stroke['bright'], stroke['rail']; on = lambda x, y=0., z=0.: b.uv(np.stack([x, bright(x)[0] + y, bright(x)[1] + z], 1))
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.30)); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.45); lay = lambda q: r.uv(np.array(q, float)); edge_ = lambda t: sides(lay(t[0]), *t[1:]); flat_ = lambda view, t: sides(view(np.array(t[0], float)), *t[1:])
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, rear window, lid
    x = np.linspace(-.806, .60, 90); q = on(x); n = np.gradient(q, axis=0); n = np.stack([-n[:, 1], n[:, 0]], 1) / np.linalg.norm(n, axis=1)[:, None]; n *= np.sign(n[:, 1].mean()); hood_side = q + n * STRIP  # the hood ends at the bright line
    hood_rear = top(flow([(.300, .002), (.305, .2), (.325, .4), (.385, .66), (.45, .80)], 4)); low = top(flow([(.342, .002), (.347, .2), (.364, .4), (.420, .66), (.452, .725)], 4)); x = np.linspace(.30, 1.16, 60); edge = top(np.stack([x, rail_(x)[1] - .006], 1))
    high = top(flow([(.980, .002), (.986, .2), (1.010, .4), (1.045, .56), (1.068, .64)], 4)); x = np.linspace(.97, 2.85, 90); rail = top(np.stack([x, rail_(x)[1]], 1))
    roof_end = top(flow([(2.800, .002), (2.793, .2), (2.763, .4), (2.715, .51), (2.690, .56)], 4)); x = np.linspace(2.58, 3.52, 60); glass_side = top(np.stack([x, rail_(x)[1] - .006], 1)); glass_end = top(flow([(3.520, .002), (3.508, .2), (3.460, .4), (3.395, .505), (3.360, .56)], 4)); lid_side = top(flow([(3.34, .480), (3.40, .533), (3.47, .588), (3.562, .624), (3.66, .634), (3.755, .633), (3.80, .630)], 5))
    B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead)); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .018)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(roof_end, ahead) & side_of(rail, up)); B['back'] = rounded(b, biggest(DB & side_of(roof_end, behind) & side_of(glass_side, up) & side_of(glass_end, ahead)), .030); B['lid'] = biggest(DB & side_of(glass_end, behind) & side_of(lid_side, up))
    shelf = soft(Polygon(dark_shelf(b, top)).buffer(0), .002) & DB; B['shelf'], B['shelf_lid'] = biggest(shelf - B['lid'].buffer(.0022)), biggest(shelf & B['lid'].buffer(-.0022))
    # ---- the side: windows, doors, sill, wheels
    x = np.linspace(.565, 2.93, 120); low_ = on(x, -EDGE / 2); over = flank(flow([(2.955, 1.117), (2.900, 1.163), (2.83, 1.198), (2.70, 1.251), (2.55, 1.299), (2.38, 1.336), (2.20, 1.360), (2.0, 1.375), (1.80, 1.381), (1.62, 1.377), (1.45, 1.361), (1.30, 1.333), (1.15, 1.285), (1.0, 1.217), (.84, 1.126), (.70, 1.040), (.565, .9455)], 7, 160)); window = np.vstack([low_, over[1:-1]])  # two strokes: the bright line below, an arch above
    B['dlo'] = soft(Polygon(window).buffer(0), .016); B['clear'] = B['dlo'].buffer(-EDGE - SEAL); line = lambda *q: flank(flow(q, 3, 24))
    sail, post0, post1, bar0, bar1 = line((.850, .90), (.842, 1.16)), line((1.555, .95), (1.572, 1.0), (1.700, 1.37)), line((1.727, .95), (1.738, 1.0), (1.820, 1.37)), line((2.480, .98), (2.465, 1.04), (2.365, 1.36)), line((2.695, 1.00), (2.670, 1.05), (2.505, 1.32))
    B['pane_F'], B['pane_R'], B['pane_Q'] = (biggest(B['clear'] & side_of(p, behind) & side_of(q, ahead)) if q is not None else biggest(B['clear'] & side_of(p, behind)) for p, q in ((sail, post0), (post1, bar0), (bar1, None))); B['pane_S'] = biggest(B['clear'] & side_of(line((.822, .90), (.816, 1.16)), ahead))
    gap = sides(flank(np.array([(.553, .14), (.486, .862), (.660, 1.018)])), (0, .085, 0), (-.006,)); close = sides(flank(np.array([(1.631, .14), (1.643, .925), (1.768, 1.41)])), (0, .12, 0), (-.008,))
    last = sides(flank(np.array([(1.42, .195), (2.345, .322), (2.690, .752), (2.722, .945), (2.375, 1.42)])), (0, .14, .16, .10, 0)); foot = flank(flow([(.40, .258), (.95, .273), (1.60, .290), (2.10, .303), (2.32, .309)], 3)); x = np.linspace(.45, 2.90, 60); sill_line = on(x, .004)
    glazed = biggest(B['dlo'] & side_of(last, ahead)); lower = biggest(side_of(gap, behind) & side_of(last, ahead) & side_of(foot, up) - side_of(sill_line, up)); doors = soft(biggest((soft(lower, .022) | glazed.buffer(.009)) & DB & side_of(last, ahead)), .004); B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind))
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the bumpers end. The same line on both charts
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {h: np.vstack([p, (lambda q: q[0] + (q[1] - q[0]) * np.linspace(.12, .92, 8)[:, None])(np.stack([p, np.array(SEAM[h][0])])), flow(SEAM[h], 3)]) for h, p in (('F', P0), ('R', P1))}; ends = {}; row = S.row(7)
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; rest = lambda names: body - unary_union([B[k] for k in names]); bonnets = ('hood', 'cowl', 'shield', 'roof', 'back', 'lid')
    fend = np.vstack([gap[b.at(gap)[0][:, 1] < .930], top(flow([(.535, .800), (.485, .783), (.452, .760), (.440, .725)], 3, 16))]); step_ = flank(flow([(.30, .229), (.60, .234), (1.0, .238), (1.6, .238), (2.1, .233), (2.60, .205)], 4)); B['skirt'] = biggest(rest(()) & side_of(step_, down)); B['sill'] = biggest(rest(()) & side_of(foot, down) - B['skirt']); B['fender'] = biggest(side_of(fend, ahead, .3) & rest(bonnets) - B['sill'] - B['skirt'])
    B['side'] = biggest(rest((*bonnets, 'doorF', 'doorR', 'fender', 'sill', 'skirt'))); B['body'] = body; B['wheels'] = wheels
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); nose_, tail_ = R['nose'], R['tail_whole']; poly = lambda q, by=0.: soft(Polygon(lay(q)).buffer(0), by); above = lambda u, d=.4: Polygon(np.vstack([u, u[-1:] + [0, d], u[:1] + [0, d]])).buffer(0); flat = lambda q, by=0.: soft(Polygon(back(np.array(q))).buffer(0), by)
    mouth = lambda t: Polygon(np.vstack([flat_(front, t), front(np.array([[-.03, t[0][-1][1]], [-.03, t[0][0][1]]]))])).buffer(0); R['grille'] = biggest(mouth(GRILLE) & nose_.buffer(-.003, join_style='mitre').union(Polygon(front(np.array([(-.03, .661), (.012, .661), (.012, .394), (-.03, .394)])))) & nose_)
    u = edge_(LAMP_LOW); R['head'] = biggest(Polygon(np.vstack([u, u[-1:] + [.10, .4], u[:1] + [0, .4]])).buffer(0) & nose_ - R['grille'].buffer(.004))
    R['net'] = biggest(mouth(NET) & nose_); R['vent'] = biggest(Polygon(sides(lay(VENT[0]), VENT[1], VENT[2], closed=True)).buffer(0)); u = flat_(front, LIP); R['lip'] = biggest(nose_ & above(u, -.4)); R['front'] = biggest(nose_ - unary_union([R[k] for k in ('grille', 'head', 'net', 'vent', 'lip')]))
    inner = lambda by: R['head'].buffer(-by, join_style='round'); low_edge = LineString(u_ := edge_(LAMP_LOW)); way = 1 if R['head'].contains(low_edge.offset_curve(.02).interpolate(.5, normalized=True)) else -1; band = lambda a, w, t0, t1: biggest(Polygon(np.vstack([np.array(substring(low_edge, t0, t1, normalized=True).offset_curve(way * d).coords)[::k] for d, k in ((a, 1), (a + w, -1))])).buffer(0) & inner(BAND_IN)); R['day'] = band(BAND_IN, BAND, .01, .97); R['turn_F'] = band(BAND_IN + BAND + .003, .011, .10, .42)
    L_, T_ = LineString(u_), LineString(lay(flow(LAMP_TOP, 3))); at_ = lambda t, h: np.array(L_.interpolate(t, normalized=True).coords[0]) * (1 - h) + np.array(T_.interpolate(t, normalized=True).coords[0]) * h; w = .021
    for k, t in CELLS.items(): a, c = at_(t, .36), at_(t, .74); e = (at_(t + .02, .36) - at_(t - .02, .36)); e /= np.linalg.norm(e); high_ = np.array([-e[1], e[0]]); high_ *= np.sign(high_ @ (c - a)); R[k] = biggest(soft(Polygon([a - e * w, a + e * w, a + e * w * .80 + high_ * .034, a - e * w * 1.2 + high_ * .034]), .003) & inner(.006))  # one cell: a small slanted window, the same four times
    for i, y in enumerate((.505, .4735, .442, .4105)): R[f'slat{i}'] = LineString(front(np.array([(.70, y), (.92, y)]))).buffer(.0028, cap_style='flat') & R['vent'].buffer(-.004)
    g = edge_(LID); lid = tail_ & Polygon(np.vstack([g[:1] + [0, .4], g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0); u = edge_(TAIL_LOW); R['tail'] = biggest(tail_ & above(u) - lid)
    R['blade'] = biggest(above(flat_(back, BLADE)) & lid); u = [back(dense([(-.02, y), (.66, y)])) for y in STRIPE]; R['strip'] = biggest(above(u[0]) & lid - above(u[1])); R['lidlow'] = biggest(lid - above(u[0])); R['lid'] = biggest(lid - R['strip'] - R['blade'] - R['lidlow'])
    u = edge_(APRON); dark = biggest(tail_ & Polygon(np.vstack([u, u[-1:] + [.1, 0], [[u[-1][0] + .1, -2]], [[u[0][0], -2]]])).buffer(0)); R['panel'] = biggest(Polygon(flat_(back, PANEL)).buffer(0) & dark); R['mark'], R['fog'] = flat(REFLECTOR, .002), flat(FOG, .002); R['apron'] = biggest(dark - R['panel'] - R['mark'] - R['fog']); R['rear'] = biggest(tail_ - lid - R['tail'] - dark)
    inside = R['tail'].buffer(-.003); white = biggest(poly(*WHITE) & inside); R['white'] = white; loop = biggest(poly(*LOOP) & inside - white); R['turn_R'] = biggest(loop & white.buffer(.0125)); R['loop'] = biggest(loop - R['turn_R'].buffer(.0008)); R['red_line'] = biggest(R['strip'].buffer(-.0055) | R['strip'].buffer(-.0055).buffer(.02) & back_mid(back, STRIPE) & R['strip']); R['red_blade'] = biggest(R['blade'].buffer(-.006, join_style='mitre'))
    a, b_, c, d = (np.array(p) for p in THREE)
    for i, (u, v) in enumerate(((0, .28), (.36, .64), (.72, 1.))): R[f'three{i}'] = biggest(poly([a + (d - a) * u, b_ + (c - b_) * u, b_ + (c - b_) * v, a + (d - a) * v]) & inside - loop.buffer(.003))
    a, b_, c, d = (np.array(p) for p in WHITE[0])
    for i, (u, v) in enumerate(((.04, .28), (.37, .62), (.71, .95))): R[f'reverse{i}'] = biggest(poly([a + (d - a) * u, b_ + (c - b_) * u, b_ + (c - b_) * v, a + (d - a) * v]) & white.buffer(-.003))
    return B, R, edges


def dark_shelf(b, top):
    """the shelf over the tail lamp: from the edge of the skin itself (over which its outer places run) to its inner places"""
    q = top(flow(SHELF, 3)); e = b.U[-1]; w = b.at(e)[0]; k = (w[:, 2] >= .418) & (w[:, 2] <= .783); e = e[k]; e = e[np.argsort(-w[k][:, 2])]; out = e + (b.U[-1][k] - b.U[-3][k])[np.argsort(-w[k][:, 2])] * 3; return np.vstack([out, q])


def back_mid(back, band):
    """a small patch on the middle of the car at the height of the red line, so that the light in it goes through from one half to the other"""
    lo, hi = band; q = back(np.array([(.002, lo + .0055), (.03, lo + .0055), (.03, hi - .0055), (.002, hi - .0055)])); q[[0, 3], 0] += .02 * np.sign(q[0, 0] - q[1, 0]); return Polygon(q).buffer(0)


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


even3 = dense


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0031, bend=.075, turn=.10, rows='all', cells=(.043, .031)), dict(step=.8, fine=.006, sag=.0145, bend=.26, turn=.26, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    if not rows: back = View(Sheets(S), S.ring, Z, Y, lambda P: P[..., 0] > 3.45); return dict(ring=[(back(np.stack([np.linspace(0, .60, 41), np.full(41, y)], 1)), .28) for y in (.985, .63, .588)])  # the back of the car stays upright under the edge of the lid
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(5.2))); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.30); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.45); many = rows == 'all'; body, band = [], []
    for h in 'FR':
        for k in ((.024, .036, .050) if many else (.040,)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .075 if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    see = dict(flank=(flank, body), top=(top, body), front=(front, band), back=(back, band))
    for c, view, u0, u1, gap in CREASES:
        if not many and c not in (FOLD_F, FOLD_R, BONNET[0]): continue
        see_, into = see[view]; into += [(see_(q), gap if many else gap * 3) for q in c.rows(u0, u1, not many)]
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1., .69, .38): t = np.linspace(0, 2 * np.pi, 41); u = BOWL[0] * np.cos(t) * k ** .5; v = np.sign(np.sin(t)) * BOWL[1] * (k - (u / BOWL[0]) ** 2).clip(0); body.append((flank(np.stack([gx + u, gy + v + u * lean], 1)), .036 if k > .5 else .05))
        crease = b.U[:, S.row(7)]; body += [(crease[S.h * 5:S.h * 20] + [0, k], .12) for k in (-.012, .012)]
        z = np.linspace(.03, .74, 40); band += [(back(np.stack([z, 0 * z + y], 1)), .13) for y in (.655, .615, .600, .588, .576, .560)]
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
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (flare, FOLD_F, FOLD_R, BONNET[0], BROW, STEP), (flare,))[level]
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
    ring_nose, ring_tail = ('head', 'grille', 'net', 'vent', 'lip', 'front'), ('tail', 'blade', 'strip', 'mark', 'fog', 'panel', 'apron', 'lidlow', 'lid', 'rear')
    flat = dict(body=tiled(B['body'], dict(dloF=B['dlo'] & B['doorF'], dloR=B['dlo'] & B['doorR'], dloQ=B['dlo'] - B['doorF'] - B['doorR'], back=B['back'], shield=B['shield'], doorF=B['doorF'] - B['dlo'], doorR=B['doorR'] - B['dlo'], sill=B['sill'], skirt=B['skirt'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], side=B['side'])), ring=tiled(R['nose'], {k: R[k] for k in ring_nose}) | tiled(R['tail_whole'], {k: R[k] for k in ring_tail if not (whole and k in ('fog', 'mark'))})); lines = {}
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k not in ('dloF', 'dloR', 'dloQ')} | dict(dlo=biggest(shapely.union_all([flat['body'][k] for k in ('dloF', 'dloR', 'dloQ')], grid_size=GRID)))
    metal = dict(body=['hood', 'fender', 'roof', 'lid', 'doorF', 'doorR', 'side', 'sill'], ring=['front', 'lid', 'lidlow', 'panel', 'rear']); grid = {}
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
    b, r = flat['body'], flat['ring']; called = dict(sill='side', lidlow='lid', panel='rear')
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (ring_nose, ring_tail))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', group(r, ['lid']), 'rear'); cut('paint', 'ring', r['lidlow'], 'rear'); cut('paint', 'ring', r['panel'], 'rear'); cut('paint', 'ring', r['rear'], 'rear')
    else:
        for chart, A in flat.items():
            names = metal[chart]; seams = [A[m].boundary & A[n].boundary for i, m in enumerate(names) for n in names[i + 1:]]
            for n, e, k in lines[chart]:  # the lines between the charts: a gap at the hood; none over the edge of the boot, and where the charts part on the sides there is none on the car (GAPS)
                if n == 'top F': seams.append(LineString(k))
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            under = unary_union([B['shelf'], B['shelf_lid']]).buffer(-.0045).simplify(.0010) if chart == 'body' and near else Polygon()  # no paint lies under the black shelf
            for n in names: cut('paint', chart, biggest(A[n] - under) if n in ('side', 'lid') else A[n], called.get(n, n), seam=seams)
    # ---- glass and what frames it
    thin = V['fine']
    if whole: cut('glass', 'body', b['dlo'], 'side'); cut('glass', 'body', b['shield'], 'shield'); cut('glass', 'body', b['back'], 'back')
    else:
        for n, g, P in (('doorF', b['dloF'], ('pane_F', 'pane_S')), ('doorR', b['dloR'], ('pane_R',)), ('side', b['dloQ'], ('pane_Q',))):
            panes = [B[p].simplify(thin * 2) for p in P]; panes = [p for p in panes if not p.is_empty and p.area > 1e-3]; frame = (g - B['dlo'].buffer(-EDGE).simplify(thin * 1.5)); rubber = (unary_union([p.buffer(SEAL, join_style='mitre') for p in panes]) & g - frame.buffer(1e-4)).simplify(thin * 2); cut('chrome', 'body', frame, n, -.0016 * near); cut('gloss', 'body', g - rubber - frame, n); cut('seal', 'body', rubber - unary_union(panes), n); [cut('glass', 'body', p, n, .006 if near else .004) for p in panes]; [wall('seal', 'body', p, .042, n) for p in panes if near]
        for n, by in (('shield', .034), ('back', .036)): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B[n], by).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), n); cut('glass', 'body', clear, n); wall('gloss', 'body', clear, .042, n)
        for k, n in (('shelf', 'side'), ('shelf_lid', 'lid')): cut('gloss', 'body', B[k], n, -.0012 if near else -.005, own=thin, piece='lamp')
        if near:  # the black edge between the lamp and its shelf, on both charts: no paint shows between the two
            for lo, hi, n in ((.433, .628, 'lid'), (.636, .775, 'side')):
                for c in (S.ring, S.body):
                    e = c.U[(COLUMNS + STATIONS - 2) * S.h:, -1] if c is S.ring else c.U[-1]; away = (c.U[(COLUMNS + STATIONS - 2) * S.h:, -4] if c is S.ring else c.U[-4]) - e; z = c.at(e)[0][:, 2]; k = (z > lo) & (z < hi); q = e[k] + away[k] / np.linalg.norm(away[k], axis=1)[:, None] * .0036; K.ribbon('gloss', c.name, q[np.argsort(-z[k])], .0066, -.0016, name=n, step=.06)
    for (n, q), v in zip(GAPS.items(), ('fender', 'side')): m = len(K.parts); K.ribbon('gap', 'ring', sides(S.ring.uv(np.array(q[0])), q[1], step=.03), .0052, -.0019 if near else -.006, name=n, step=.05 if near else .14)
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near); cut('gloss', 'ring', r['apron'], 'rear'); cut('shadow', 'ring', r['lip'], 'front'); cut('shadow', 'body', b['skirt'], 'side')
    if not whole: cut('reflector', 'ring', r['mark'], 'rear', size=.018); cut('silver', 'ring', r['fog'], 'rear')
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    # ---- the openings in front and the lamps. Near by they are hollow; from afar their floors lie in the skin itself, on the same outlines, so that no gap is left round them, and what is in them lies `out` metres before it
    over, rim = (.0012, .0045) if near else (-.006, 0)  # the clear cover of a lamp: with the skin; from afar before all that lies in it
    out = (0, .003, .006)[level]
    if near:
        for k in ('grille', 'net'): cut('void', 'ring', wider(r[k], .010) & nose_, 'front', .075, own=.004); wall('void', 'ring', r[k].simplify(.0012), .075, 'front')
        cut('void', 'ring', wider(r['vent'], .006), 'front', .034, own=.004); wall('gloss', 'ring', r['vent'], .034, 'front'); [cut('slat', 'ring', R[f'slat{i}'], 'front', .010, own=.001) for i in range(4)]
        cut('dark', 'ring', wider(r['head'], .004) & nose_, 'front', .046, piece='lamp', own=.004); wall('dark', 'ring', r['head'], .046, 'front', 'lamp')
    else: [cut('void', 'ring', r[k], 'front') for k in ('grille', 'net', 'vent')]; cut('housing', 'ring', r['head'], 'front', piece='lamp')
    if near: K.cover('ring', r['head'].simplify(thin), 'front', over, rim)
    marks = dict(tail=(('light_tail', 'loop'), ('light_rear_L', 'turn_R'), ('light_brake', 'three0'), ('light_brake', 'three1'), ('light_brake', 'three2')), blade=(('light_tail', 'red_blade'),), strip=(('light_tail', 'red_line'),))
    for h, name in (('tail', 'side'), ('blade', 'lid'), ('strip', 'lid')):  # behind there is red glass in the skin itself, with the light let into it, and a hollow only where the lamp is clear
        if whole:
            cut('marker', 'ring', r[h], name, piece='lamp'); [cut(role, 'ring', R[k], name, -out, piece='lamp', own=thin * .7) for role, k in marks[h] if k not in ('three0', 'three2')]; continue
        clear = biggest(R['white'].simplify(thin * .5) & r[h]) if h == 'tail' else Polygon(); lit = [(role, biggest(R[k].simplify(thin * .4) & r[h] - clear)) for role, k in marks[h]]; cut('marker', 'ring', r[h] - clear - unary_union([g for _, g in lit]), name, piece='lamp'); [cut(role, 'ring', g, name, piece='lamp') for role, g in lit]
        if h == 'tail': cut('dark', 'ring', wider(clear, .003) & tail_ if near else clear, name, .021 * near, piece='lamp'); [wall('gloss', 'ring', clear, .021, name, 'lamp') for _ in range(near)]; [K.cover('ring', clear, name, over, 0) for _ in range(near)]
    lights = [('light_drl', 'day', 'front', .010), ('light_front_L', 'turn_F', 'front', .012), ('light_low', 'low0', 'front', .020), ('light_low', 'low1', 'front', .020), ('light_high', 'high0', 'front', .020), ('light_high', 'high1', 'front', .020)] + [('light_reverse', f'reverse{i}', 'side', .010) for i in range(3)]
    for role, k, name, at in lights:
        if whole and k in ('reverse0', 'reverse2'): continue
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
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'clear', 'white'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k, oy - q.y * k), n, fill='black')
        for n, g in A.items(): print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
