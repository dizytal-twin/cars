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
from lines import flow, paired, sides
from cut import GRID, Cut, Kept, View, X, Y, Z, agreed, along, biggest, cells, chains, mirrored, picked, side_of, straight, tiled

ARCH = .408  # radius of the openings for the wheels
EDGE, SEAL = .017, .009  # how broad the bright line round the side windows is, and the dull black rubber within it
BOWL = (.140, .050)  # the hollow behind a handle, half its length and half its height: a lens with a point at both ends, a little longer than the handle
GRIP = {'F': (1.538, .862, .032), 'R': (2.520, .885, .046)}  # the handles: x, y, how they lean


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """a flat band with an edge round each wheel opening"""
    out = np.zeros(P.shape[:-1])
    for h, much in (('F', .0036), ('R', .0036)):
        d = P[..., :2] - HUB[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH
        out += much * smooth((.053 - far) / .014) * smooth((far + .08) / .02) * smooth((P[..., 1] - .235) / .10)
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
FOLD = Crease([(.55, .316), (1.10, .322), (1.69, .335), (2.10, .358), (2.40, .392)], (0, 1), [(-.058, 0), (-.046, .22), (-.006, .22), (.006, -.150), (.045, -.110), (.115, 0)], lambda x, y, z: side_(z) * smooth((x - .52) / .75) * smooth((2.50 - x) / .34))  # the only line below the shoulder: over the sill, and above it a face that looks up and catches the light, a wedge that opens backwards
hood_ = lambda x, y, z: smooth((y - .725) / .05) * smooth((x + .87) / .16) * smooth((.47 - x) / .20)
BONNET = (Crease([(-.86, .368), (-.80, .398), (-.665, .458), (-.476, .507), (-.25, .572), (.02, .628), (.47, .688)], (0, 2), [(-.125, 0), (-.030, .085), (-.004, .150), (.004, -.012), (.10, 0)], hood_, -1),)  # the edge on each half of the hood: from the upper corner of the grille it spreads back to the foot of the pillar; its middle lies higher
LEDGE = Crease([(.46, .470), (.60, .477), (.75, .495), (.90, .520)], (2, 1), [(-.018, 0), (-.007, .42), (-.004, .42), (.004, -.06), (.05, -.05), (.12, 0)], lambda x, y, z: smooth((-.36 - x) / .16) * smooth((z - .50) / .09) * smooth((.785 - z) / .12))  # the edge across the bumper over the honeycomb: a broad face above it, a short undercut below; it is gone before the corner turns, or the corner gets a row of dents
CREASES = [(FOLD, 'flank', .52, 2.48, .13), (BONNET[0], 'top', -.78, .45, .13), (LEDGE, 'front', .50, .79, .07)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (flare, bowls, *(c[0] for c in CREASES))

# ---- the outlines. Every one is told by its corners; between them it runs straight, or bends one way (made in lines.py). What each thing is, is written in notes.md
HOOD_SIDE = [(-.66, .715), (-.61, .718), (-.46, .727), (-.26, .755), (-.06, .780), (.07, .793), (.285, .807), (.42, .811), (.50, .803), (.555, .783), (.590, .745), (.602, .715)]  # the hood ends here beside the fender (x, z)
FRAME = [(.0005, .7285), (.383, .7305), (.5215, .641), (.4175, .3220), (.0005, .3200)], [(.0005, .7145), (.3680, .7165), (.4890, .6430), (.4005, .3360), (.0005, .3340)], (0, .010, .014, .045, 0)  # the one grille, left half (z, y), a wide low hexagon: outer and inner edge of its bright frame, and how round each corner is
COMB = [(-.660, .4615, .8190), (-.800, .4430, .6000), (-.846, .3400, .5600), (-.826, .3050, .5920), (-.655, .2960, .8190)], (.004, .012, .012, .020, .004)  # the opening in the outer end of the bumper, with a honeycomb in it
BLADE = [(-.617, .4640, .8515), (-.617, .3150, .8580), (-.680, .2420, .8130), (-.806, .2330, .6080), (-.832, .2550, .5660)], [(-.668, .4640, .8210), (-.683, .2950, .8210), (-.700, .2570, .7960), (-.806, .2545, .6080), (-.832, .2565, .5660)], (0, .030, .030, .010, 0)  # the silver blade round its outer end: down, and inwards along the bottom to a point; outer and inner edge
MOUTH = [(-.03, .3130), (.392, .3135), (.440, .3400), (.480, .3920), (.5150, .4210), (.4960, .3700), (.4800, .3180), (.5310, .2740), (-.03, .2640)], (0, .02, .02, .01, 0, .01, .010, .004, 0)  # the low slot under the grille; its ends run up beside it to a point
LAMP_LOW = [(-.8155, .7365, .4240), (-.799, .6720, .5480), (-.738, .6680, .6560), (-.703, .6300, .7280), (-.519, .6435, .8600), (-.403, .7800, .8460)], (0, .012, .016, .016, .016, 0), ()  # the head lamp from its inner tip: slanting out, level, one step down, level again, and up the outer edge
DAY = [(.4600, .7270), (.5530, .6900), (.7750, .7000)], (0, .012, 0), .0042  # the light of the day (z, y): from the inner tip down along the lower edge of the main lamp, outwards;
BARS_ = [[(-.576, .668, .826), (-.536, .679, .846), (-.448, .7500, .842)], [(-.590, .682, .806), (-.558, .697, .822), (-.492, .7490, .822)], [(-.604, .693, .786), (-.578, .708, .800), (-.532, .7465, .799)]], .0052  # and three slanting bars one behind the other at its outer end
TURN = [(.565, .6985), (.770, .7095)], .0030
FIN = [(.560, .6800), (.660, .6765), (.7270, .6400), (.835, .6480)], (0, .012, .012, 0), .0022  # a bright line along the lower edge
LENS = dict(low0=[(.655, .7165), (.755, .7190), (.755, .7400), (.655, .7365)], high0=[(.545, .7130), (.635, .7155), (.635, .7345), (.545, .7290)])  # the windows of the two main lamps (z, y)
SEAM = {'F': [(-.345, .745), (-.265, .715), (-.17, .65)], 'R': [(3.46, .82), (3.34, .73), (3.13, .58)]}  # where the two charts part under the tips of the lamps: no line of the car, the true gaps are GAPS
GAPS = {'front': ([(-.519, .6435, .861), (-.24, .642, .92)], 0), 'rear': ([(3.697, .785, .808), (3.705, .690, .815), (3.285, .605, .930)], (0, .045, 0))}  # the gaps between bumpers and fenders
SLIT = [(3.812, .492, .779), (3.770, .400, .800), (3.715, .285, .820)]  # the dark groove beside the painted blade at the end of the rear bumper
TAIL = [(3.586, .9610, .7900), (3.697, .7860, .8080), (3.733, .7860, .7740), (3.757, .8170, .7440), (3.839, .8180, .6180), (3.909, .8260, .4320), (3.930, .8970, .3130), (3.893, .9370, .4100), (3.814, .9470, .6080), (3.689, .9550, .7450)], (.012, .008, .008, .012, .02, .010, .003, .012, .02, .02)  # the tail lamp, one shape across the gap of the lid
LID = [(3.795, .9850, .6120), (3.828, .9400, .6090), (3.845, .8200, .6090), (3.894, .6560, .5360), (3.955, .6520, .0020)], (0, .02, .03, .045, 0)  # the gap round the lid of the boot
STRIP = .7480, [(.7480, .8860), (.60, .8880), (.313, .8885), (-.02, .8890)], [(.7480, .9050), (.60, .9075), (.313, .9095), (-.02, .9105)]  # the slim bright strip from lamp to lamp (z, y)
LOOP = [(3.680, .9470, .7560), (3.590, .9510, .7950), (3.639, .8710, .8130), (3.702, .7940, .8000), (3.730, .7940, .7750), (3.735, .8700, .7500)], .0125  # the red light at its outer end, a slanted hexagon; how broad its line is
DOTS = np.arange(.4450, .72, .0300), .8630, .8260, .0088  # the row of equal upright bars under the strip: where (z), from, to (y), half as wide as each is
UP, UP_LID = [(.6260, .9150), (.7400, .9130), (.7300, .9430), (.6260, .9390)], [(.3600, .9170), (.5960, .9150), (.5960, .9390), (.4200, .9310)]  # the low band over the strip
REVERSE = [(.3500, .8810), (.4280, .8810), (.4280, .8350), (.4080, .8420)]
REFLECTOR = [(3.979, .4990, .4540), (3.972, .5345, .4950), (3.850, .5280, .7500), (3.820, .4980, .7740)], (.003, .010, .012, .004), ()  # a red wedge
APRON = [(3.770, .3180, .7830), (3.857, .4520, .7380), (3.998, .4700, .3330), (4.020, .4700, .0020)], (0, .030, .02, 0)  # below this line the bumper is dark
PIPE = [(3.973, .3810, .4050), (3.973, .4200, .4430), (3.888, .4150, .6930), (3.864, .3460, .7070), (3.960, .3545, .4450)], (.004, .012, .014, .014, .012)  # the end of the exhaust on each side, a hexagon with a bright frame
FLAP = [(2.955, .905), (2.945, .985), (3.115, .985), (3.140, .905)]  # the flap of the tank (x, y)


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
    hood_rear = top(flow([(.447, .002), (.452, .2), (.480, .4), (.540, .62), (.622, .80)], 4)); low = top(flow([(.489, .002), (.494, .2), (.522, .4), (.580, .62), (.622, .74)], 4)); x = np.linspace(.56, 1.40, 60); edge = top(np.stack([x, rail_(x)[1] - .016], 1))
    high = top(flow([(1.165, .002), (1.171, .2), (1.196, .4), (1.236, .56), (1.260, .64)], 4)); x = np.linspace(1.22, 2.80, 90); rail = top(np.stack([x, rail_(x)[1]], 1))
    roof_end = top(flow([(2.672, .002), (2.675, .2), (2.688, .4), (2.706, .54), (2.716, .60)], 4)); glass_side = top(flow([(2.60, .560), (2.739, .577), (2.95, .600), (3.15, .625), (3.345, .646), (3.44, .652)], 4)); glass_end = top(flow([(3.392, .002), (3.389, .2), (3.380, .4), (3.362, .57), (3.346, .66), (3.338, .72)], 4)); lid_side = top(flow([(3.29, .662), (3.372, .645), (3.50, .622), (3.62, .607), (3.72, .604), (3.795, .612), (3.86, .625)], 4))
    B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead)); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .3)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .3)), .030)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(roof_end, ahead) & side_of(rail, up)); B['back'] = rounded(b, biggest(DB & side_of(roof_end, behind) & side_of(glass_side, up) & side_of(glass_end, ahead)), .040); B['lid'] = biggest(DB & side_of(glass_end, behind) & side_of(lid_side, up) - B['back'])
    # ---- the side: windows, doors, sill, wheels
    x = np.linspace(.655, 3.145, 120); low_ = on(x); over = flank(np.vstack([[(3.158, 1.050)], flow([(3.156, 1.070), (3.113, 1.117), (3.004, 1.163), (2.868, 1.218), (2.73, 1.268), (2.522, 1.331), (2.187, 1.386), (1.822, 1.401), (1.504, 1.377), (1.232, 1.321), (.989, 1.200), (.83, 1.104), (.655, .992)], 8, 160)])); window = np.vstack([low_, over[1:-1]])  # two strokes: the bright line below, an arch above
    B['dlo'] = soft(Polygon(window).buffer(0), .010); B['inner'] = soft(biggest(B['dlo'].buffer(-EDGE) & side_of(flank(flow([(3.085, .98), (3.035, 1.25)], 2, 9)), ahead)), .010); B['clear'] = B['inner'].buffer(-SEAL); line = lambda *q: flank(flow(q, 3, 24))
    sail, post0, post1, bar0, bar1 = line((.800, .95), (.800, 1.24)), line((1.655, .97), (1.690, 1.12), (1.768, 1.42)), line((1.832, .97), (1.850, 1.12), (1.890, 1.42)), line((2.664, .98), (2.548, 1.18), (2.448, 1.35)), line((2.773, .98), (2.669, 1.17), (2.570, 1.35))
    B['pane_F'], B['pane_R'], B['pane_Q'] = (biggest(B['clear'] & side_of(p, behind) & side_of(q, ahead)) if q is not None else biggest(B['clear'] & side_of(p, behind)) for p, q in ((sail, post0), (post1, bar0), (bar1, None)))
    gap = flank(flow([(.588, .12), (.581, .268), (.576, .453), (.571, .60), (.571, .724), (.577, .887), (.598, .938), (.633, .973), (.68, 1.02)], 7)); close = flank(flow([(1.694, .12), (1.692, .292), (1.687, .44), (1.687, .59), (1.690, .78), (1.706, .943), (1.735, 1.020), (1.781, 1.208), (1.822, 1.401), (1.832, 1.46)], 7))
    last = flank(np.vstack([flow([(2.33, .19), (2.397, .325), (2.491, .484), (2.572, .619), (2.653, .755), (2.707, .863), (2.742, .960)], 5, 40), sides([(2.742, .960), (2.750, .993), (2.688, 1.044), (2.597, 1.192), (2.522, 1.330), (2.45, 1.46)], (0, .02, .012, 0, 0, 0))[1:]])); foot = flank(flow([(.36, .263), (1.0, .277), (1.7, .294), (2.62, .317)], 3)); x = np.linspace(.58, 2.80, 60); sill_line = on(x, .004)
    glazed = biggest(B['dlo'] & side_of(last, ahead)); lower = biggest(side_of(gap, behind) & side_of(last, ahead) & side_of(foot, up) - side_of(sill_line, up)); doors = soft(biggest((soft(lower, .030) | glazed.buffer(.006)) & DB & side_of(last, ahead)), .010); B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind))
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the bumpers end. The same line on both charts
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {h: np.vstack([p, (lambda q: q[0] + (q[1] - q[0]) * np.linspace(.12, .92, 8)[:, None])(np.stack([p, np.array(SEAM[h][0])])), flow(SEAM[h], 3)]) for h, p in (('F', P0), ('R', P1))}; ends = {}; row = S.row(7)
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; rest = lambda names: body - unary_union([B[k] for k in names]); bonnets = ('hood', 'cowl', 'shield', 'roof', 'back', 'lid')
    fend = np.vstack([gap[b.at(gap)[0][:, 1] < .965], top(flow([(.650, .800), (.640, .775), (.622, .745), (.600, .712)], 3, 16))]); step_ = flank(flow([(.30, .190), (1.0, .190), (1.8, .195), (2.70, .210)], 3)); B['skirt'] = biggest(rest(()) & side_of(step_, down)); B['sill'] = biggest(rest(()) & side_of(foot, down) - B['skirt']); B['fender'] = biggest(side_of(fend, ahead, .3) & rest(bonnets) - B['sill'] - B['skirt'])
    B['side'] = biggest(rest((*bonnets, 'doorF', 'doorR', 'fender', 'sill', 'skirt'))); B['body'] = body; B['wheels'] = wheels
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); nose_, tail_ = R['nose'], R['tail_whole']; poly = lambda q, by=0.: soft(Polygon(lay(q)).buffer(0), by); above = lambda u, d=.4: Polygon(np.vstack([u, u[-1:] + [0, d], u[:1] + [0, d]])).buffer(0); between = lambda u, v: Polygon(np.vstack([u, v[::-1]])).buffer(0)
    def hoop(t, view, most=(24, 16, 20, 24)): return paired(view(np.array(t[0], float)), view(np.array(t[1], float)), t[2], most)
    out_, in_ = hoop(FRAME, front); full = lambda q: Polygon(np.vstack([q, front(np.array([[-.03, FRAME[0][-1][1]], [-.03, FRAME[0][0][1]]]))])).buffer(0) & nose_
    R['grille'] = biggest(Polygon(np.vstack([in_, front(np.array([[-.03, FRAME[1][-1][1]], [-.03, FRAME[1][0][1]]]))])).buffer(0) & nose_); R['frame'] = biggest(full(out_) - R['grille'])
    out_, in_ = hoop(BLADE, lay); R['blade_F'] = biggest(between(out_, in_) & nose_); R['comb'] = biggest(Polygon(sides(lay(COMB[0]), COMB[1], closed=True)).buffer(0) & nose_ - R['blade_F'])
    R['mouth'] = biggest(Polygon(sides(front(np.array(MOUTH[0], float)), MOUTH[1], closed=True)).buffer(0) & nose_ - unary_union([R['frame'], R['grille']]).buffer(.002))
    u = edge_(LAMP_LOW); R['head'] = biggest(Polygon(np.vstack([u, u[-1:] + [.0, .4], u[:1] + [0, .4]])).buffer(0) & nose_); R['front'] = biggest(nose_ - unary_union([R[k] for k in ('grille', 'frame', 'head', 'comb', 'blade_F', 'mouth')]))
    inner = lambda by: R['head'].buffer(-by, join_style='round'); stroke_ = lambda q, w: LineString(q).buffer(w, cap_style='flat', join_style='mitre')
    R['day'] = biggest(stroke_(sides(front(np.array(DAY[0])), DAY[1], step=.02), DAY[2]) & inner(.005)); lit = R['day']
    for i, q in enumerate(BARS_[0]): R[f'bar{i}'] = biggest(stroke_(sides(lay(q), (0, .010, 0), step=.02), BARS_[1]) & inner(.005) - lit.buffer(.002)); lit = lit | R[f'bar{i}']
    R['turn_F'] = biggest(stroke_(front(np.linspace(*TURN[0], 6)), TURN[1]) & inner(.006) - lit.buffer(.0015)); lit = lit | R['turn_F']; R['fin'] = biggest(stroke_(sides(front(np.array(FIN[0])), FIN[1], step=.02), FIN[2]) & inner(.004) - lit.buffer(.002))
    for k, q in LENS.items(): R[k] = biggest(soft(Polygon(front(np.array(q))), .004) & inner(.004) - lit.buffer(.002))
    g = edge_(LID); lid = tail_ & Polygon(np.vstack([g[:1] + (g[:1] - g[1:2]) * 8, g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0); lamp = biggest(Polygon(sides(lay(TAIL[0]), TAIL[1], closed=True)).buffer(0) & tail_)
    lo, hi = (back(flow(q, 4)) for q in STRIP[1:]); strip = between(lo, hi); R['strip'] = biggest(strip & lid); under_ = biggest(lid & above(lo, -.6) - R['strip']); R['strip_R'] = biggest(strip & lamp - lid); R['tail'] = biggest(lamp - lid - R['strip_R']); R['tail_lid'] = biggest(lamp & under_); R['tail_up'] = biggest(lamp & lid - under_ - R['strip']); R['lidlow'] = biggest(under_ - R['tail_lid']); R['lid'] = biggest(lid - under_ - R['strip'] - R['tail_up'])
    u = edge_(APRON); dark = biggest(tail_ & Polygon(np.vstack([u[:1] - (u[1:2] - u[:1]) * 4, u, u[-1:] + [.1, 0], [[u[-1][0] + .1, -2]], [[u[0][0], -2]]])).buffer(0)); R['pipe'] = biggest(Polygon(sides(lay(PIPE[0]), PIPE[1], closed=True)).buffer(0) & dark); R['mark'] = biggest(Polygon(sides(lay(REFLECTOR[0]), REFLECTOR[1], REFLECTOR[2], closed=True)).buffer(0) - dark.buffer(.004)); R['apron'] = biggest(dark - R['pipe']); R['rear'] = biggest(tail_ - lid - lamp - dark - R['mark'])
    g = biggest(poly(LOOP[0], .006) & R['tail'].buffer(-.0035)); R['turn_R'] = biggest(g.buffer(-LOOP[1], join_style='mitre')); R['loop'] = g - R['turn_R'].buffer(.0001); R['turn_R'] = R['turn_R'].buffer(-.0025, join_style='mitre')
    see = lambda q: Polygon(back(np.array(q, float))).buffer(0); R['up'] = biggest(see(UP) & R['tail'].buffer(-.0035) - g.buffer(.003)); R['up_lid'] = biggest(see(UP_LID) & R['tail_up'].buffer(-.0035)); R['reverse'] = biggest(see(REVERSE) & R['tail_lid'].buffer(-.004))
    for i, z in enumerate(DOTS[0]):
        t, l, w = DOTS[1:]
        for n in ('tail', 'tail_lid'):
            q = see([(z - w, l), (z + w, l), (z + w, t), (z - w, t)]) & R[n].buffer(-.0035) - g.buffer(.004)
            if not q.is_empty and biggest(q).area > .5 * see([(z - w, l), (z + w, l), (z + w, t), (z - w, t)]).area: R[f'dot{i}'] = biggest(q); R['dots_' + n] = R.get('dots_' + n, ()) + (f'dot{i}',)
    return B, R, edges


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


even3 = dense


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0031, bend=.075, turn=.10, rows='all', cells=(.043, .031)), dict(step=.8, fine=.0066, sag=.0155, bend=.26, turn=.26, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    if not rows: body = [(S.body.U[S.h * 2:S.h * 20, S.row(7)], .5)]; back = View(Sheets(S), S.ring, Z, Y, lambda P: P[..., 0] > 3.50); return dict(body=body, ring=[(back(np.stack([np.linspace(0, .60, 41), np.full(41, y)], 1)), .28) for y in (1.0, .66, .60)])  # the back of the car stays upright under the edge of the lid
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(5.2))); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.30); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.50); many = rows == 'all'; body, band = [], []
    for h in 'FR':
        for k in ((.036, .046, .056) if many else (.10,)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .075 if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    see = dict(flank=(flank, body), top=(top, body), front=(front, band), back=(back, band))
    for c, view, u0, u1, gap in CREASES:
        if not many and c is LEDGE: continue
        see_, into = see[view]; into += [(see_(q), gap if many else gap * 3) for q in c.rows(u0, u1, not many)]
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1., .69, .38): t = np.linspace(0, 2 * np.pi, 41); u = BOWL[0] * np.cos(t) * k ** .5; v = np.sign(np.sin(t)) * BOWL[1] * (k - (u / BOWL[0]) ** 2).clip(0); body.append((flank(np.stack([gx + u, gy + v + u * lean], 1)), .036 if k > .5 else .05))
        crease = b.U[:, S.row(7)]; body += [(crease[S.h * 5:S.h * 20] + [0, k], .12) for k in (-.012, .012)]
        z = np.linspace(.03, .74, 40); band += [(back(np.stack([z, 0 * z + y], 1)), .13) for y in (.66, .60, .56)]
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
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (FOLD, BONNET[0]), ())[level]  # from afar without the band round the wheels: with few points its edge comes out as a row of dents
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
    ring_nose, ring_tail = ('head', 'grille', 'frame', 'comb', 'blade_F', 'mouth', 'front'), ('tail', 'tail_lid', 'tail_up', 'strip', 'strip_R', 'mark', 'pipe', 'apron', 'lidlow', 'lid', 'rear')
    whole_ = set_precision(B['body'], GRID); area = lambda A: {k: biggest(shapely.intersection(biggest(set_precision(g, GRID)), whole_, grid_size=GRID)) for k, g in A.items()}  # an outline that ends on the edge of the skin may leave a speck of a line there beside the area
    flat = dict(body=tiled(B['body'], area(dict(dloF=B['dlo'] & B['doorF'], dloR=B['dlo'] & B['doorR'], dloQ=B['dlo'] - B['doorF'] - B['doorR'], back=B['back'], shield=B['shield'], doorF=B['doorF'] - B['dlo'], doorR=B['doorR'] - B['dlo'], sill=B['sill'], skirt=B['skirt'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], side=B['side'] - B['dlo']))), ring=tiled(R['nose'], {k: R[k] for k in ring_nose}) | tiled(R['tail_whole'], {k: R[k] for k in ring_tail if not (whole and k in ('mark',))})); lines = {}
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k not in ('dloF', 'dloR', 'dloQ')} | dict(dlo=biggest(shapely.union_all([flat['body'][k] for k in ('dloF', 'dloR', 'dloQ')], grid_size=GRID)))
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
        for n, g, P in (('doorF', b['dloF'], ('pane_F',)), ('doorR', b['dloR'], ('pane_R',)), ('side', b['dloQ'], ('pane_Q',))):
            panes = [B[p].simplify(thin * 2) for p in P]; panes = [p for p in panes if not p.is_empty and p.area > 1e-3]; frame = (g - B['inner'].simplify(thin * 1.5)); rubber = (unary_union([p.buffer(SEAL, join_style='mitre') for p in panes]) & g - frame.buffer(1e-4)).simplify(thin * 2); m = len(K.parts); cut('chrome', 'body', frame, n); K.parts[m:] = [rolled(S, B['dlo'], p) for p in K.parts[m:]]; cut('gloss', 'body', g - rubber - frame, n); cut('seal', 'body', rubber - unary_union(panes), n); [cut('glass', 'body', p, n, .006 if near else .004) for p in panes]; [wall('seal', 'body', p, .042, n) for p in panes if near]
        for n, by in (('shield', .034), ('back', .036)): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B[n], by).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), n); cut('glass', 'body', clear, n); wall('gloss', 'body', clear, .042, n)
    for n, q in GAPS.items(): K.ribbon('gap', 'ring', sides(S.ring.uv(np.array(q[0])), q[1], step=.03), .0052, -.0019 if near else -.006, name=n, step=.05 if near else .14)
    if near: K.ribbon('shadow', 'ring', paired(S.ring.uv(np.array(BLADE[0])), S.ring.uv(np.array(BLADE[1])), BLADE[2], (14, 10, 14, 6))[0], .0042, -.0010, name='front', step=.05)  # the shadow round the silver blade
    if not whole: K.ribbon('shadow', 'ring', S.ring.uv(np.array(SLIT)), .0095, -.0012 if near else -.004, name='rear', step=.05 if near else .14)
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near); cut('gloss', 'ring', r['apron'], 'rear'); cut('shadow', 'body', b['skirt'], 'side')
    if whole: [cut('bright', 'ring', r[k], n) for k, n in (('blade_F', 'front'), ('frame', 'front'), ('strip', 'lid'), ('strip_R', 'rear'))]; cut('void', 'ring', r['pipe'], 'rear')
    if not whole: cut('reflector', 'ring', r['mark'], 'rear', size=.018); [cut('gloss', 'ring', r[k], n) for k, n in (('blade_F', 'front'), ('frame', 'front'), ('strip', 'lid'), ('strip_R', 'rear'))]
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    # ---- the openings in front and the lamps. Near by they are hollow; from afar their floors lie in the skin itself, on the same outlines, so that no gap is left round them, and what is in them lies `out` metres before it
    over, rim = (.0012, .0045) if near else (-.006, 0)  # the clear cover of a lamp: with the skin; from afar before all that lies in it
    out = (0, .008, .010)[level]
    if near:
        for k, d in (('grille', .070), ('comb', .040), ('mouth', .060)): cut('void', 'ring', wider(r[k], .010) & nose_, 'front', d, own=.004); wall('void', 'ring', r[k].simplify(.0012), d, 'front')
        cut('void', 'ring', wider(r['pipe'], .006) & tail_, 'rear', .070, own=.003); wall('void', 'ring', r['pipe'], .070, 'rear')
        cut('dark', 'ring', wider(r['head'], .004) & nose_, 'front', .046, piece='lamp', own=.004); wall('dark', 'ring', r['head'], .046, 'front', 'lamp')
    else: [cut('void', 'ring', r[k], 'front') for k in ('grille', 'comb', 'mouth')]; [cut('void', 'ring', r['pipe'], 'rear') for _ in range(not whole)]; cut('housing', 'ring', r['head'], 'front', piece='lamp')
    if near: K.cover('ring', r['head'].simplify(thin), 'front', over, rim)
    marks = dict(tail=(('light_tail', 'loop'), ('light_rear_L', 'turn_R'), ('light_brake', 'up'), *(('light_tail', k) for k in R['dots_tail'])), tail_lid=(*(('light_tail', k) for k in R['dots_tail_lid']), ('light_reverse', 'reverse')), tail_up=(('light_brake', 'up_lid'),))
    for h, name in (('tail', 'rear'), ('tail_lid', 'lid'), ('tail_up', 'lid')):  # red glass in the skin itself, with the light let into it
        if whole:
            cut('marker', 'ring', r[h], name, piece='lamp'); [cut(role, 'ring', R[k], name, -out, piece='lamp', own=thin * .7) for role, k in marks[h] if not k.startswith('dot')]; continue
        lit = [(role, R[k].simplify(thin * .4) & r[h]) for role, k in marks[h]]; cut('marker', 'ring', r[h] - unary_union([g for _, g in lit]), name, piece='lamp'); [cut(role, 'ring', g, name, piece='lamp') for role, g in lit]
    lights = [('light_drl', 'day', 'front', .010), *(('light_drl', f'bar{i}', 'front', .006 + .004 * i) for i in range(3)), ('light_front_L', 'turn_F', 'front', .012), ('light_low', 'low0', 'front', .018), ('light_high', 'high0', 'front', .018), ('silver', 'fin', 'front', .012)]
    for role, k, name, at in lights:
        if whole and k in ('bar1', 'fin'): continue
        cut(role, 'ring', R[k], name, at if near else -out, piece='lamp', own=thin * (.6 if near else .8), size=.010 if role == 'light_drl' else None)
        if near and role in ('light_low', 'light_high'): wall('silver' if name == 'front' else 'dark', 'ring', R[k].simplify(thin * .6), at + .014, name, 'lamp', top=at, stands=True)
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
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'clear', 'inner') or n.startswith('dots_'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k, oy - q.y * k), n, fill='black')
        for n, g in ((n, g) for n, g in A.items() if not n.startswith('dots_')): print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
