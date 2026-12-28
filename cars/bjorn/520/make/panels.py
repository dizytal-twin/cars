"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places seen from above (x, z), from the side (x, y), from in front (z, y) or in space (x, y, z), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them. To alter the car by hand move these places: each line says what it is."""
import numpy as np
from shape import COLUMNS, HUB, STATIONS, strokes  # noqa: F401  first: it knows where made/ is
import shapely
from shapely import affinity, set_precision
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from sheet import Sheets, soft
from surface import smooth, unit
from lines import flow, sides
from cut import GRID, Cut, Kept, View, X, Y, Z, agreed, along, biggest, cells, chains, mirrored, picked, side_of, straight, tiled

ARCH = .376  # radius of the openings for the wheels
EDGE, SEAL = .017, .009  # how broad the bright line round the side windows is, and the dull black rubber within it
BOWL = (.140, .050)  # the hollow behind a handle, half its length and half its height: a lens with a point at both ends, a little longer than the handle
GRIP = {'F': (1.638, .861, .035), 'R': (2.602, .896, .025)}  # the handles: x, y, how they lean


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """a lip round each wheel opening"""
    out = np.zeros(P.shape[:-1])
    for h, much in (('F', .0020), ('R', .0020)):
        d = P[..., :2] - HUB[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH
        out += much * smooth((.062 - far) / .044) * smooth((far + .08) / .02) * smooth((P[..., 1] - .235) / .10)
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
FOLD = Crease([(.42, .362), (1.40, .392), (2.56, .455)], (0, 1), crest(.0062, .110, .050, .008), lambda x, y, z: side_(z) * smooth((x - .55) / .45) * smooth((2.56 - x) / .40))  # the only line below the shoulder: over the sill from wheel to wheel, rising to the rear, dying out at both ends
hood_ = lambda x, y, z: smooth((y - .74) / .06) * smooth((x + .62) / .30) * smooth((.52 - x) / .25)
BONNET = Crease([(-.60, .385), (-.29, .470), (-.02, .550), (.25, .620), (.52, .665)], (0, 2), step(.0065, .040, .008), hood_, -1), Crease([(-.62, .110), (-.20, .170), (.50, .300)], (0, 2), step(.0022, .040, .009), hood_, -1)  # the line on each half of the hood, from the outer end of the grille to the foot of the pillar: the hood lies higher within it; and a faint one within that
LEDGE = Crease([(-.02, .8655), (.20, .8655), (.36, .8665)], (2, 1), [(-.100, 0), (-.080, -.10), (-.020, -.10), (-.013, .62), (-.004, .62), (.002, 0)], lambda x, y, z: smooth((x - 3.7) / .1) * smooth((.350 - z) / .05))  # under this edge of the lid, between the lamps, the metal goes in to the plate: the hand takes the lid there
CREASES = [(FOLD, 'flank', .55, 2.52, .17), (BONNET[0], 'top', -.50, .47, .11), (BONNET[1], 'top', -.48, .45, .16), (LEDGE, 'back', .0, .345, .09)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (flare, bowls, *(c[0] for c in CREASES))

# ---- the outlines. Every one is told by its corners; between them it runs straight, or bends one way (made in lines.py). What each thing is, is written in notes.md
HOOD_SIDE = [(-.470, .757), (-.435, .773), (-.400, .783), (-.277, .796), (-.135, .803), (.02, .805), (.18, .808), (.33, .811), (.49, .809), (.58, .799), (.650, .778)]  # the hood ends here beside the fender (x, z)
KIDNEY = [(.066, .7555), (.0135, .722), (.0190, .5370), (.360, .5370), (.4675, .690), (.4530, .7400)], (0, .028, .034, .070, .030, 0), (0, 0, .001, -.002)  # one of the two grilles, its chrome frame included (z, y): above it ends at the edge of the hood; corners, how round each is
OPEN = [(.0265, .716), (.0290, .5515), (.336, .5515), (.4370, .682), (.4100, .7190)], (.034, .030, .058, .026, .030), (0, .001, -.002, 0, .002)  # what is open within the frame: broad chrome above and at the outer end, narrow inside and below
NET = [(.0005, .3850), (.4900, .3810), (.4080, .2800), (.0005, .2750)], (0, .012, .055, 0), (0, 0, -.002)  # the lower opening (z, y): level under the plate, its ends lean inwards
FOG = [(-.780, .416, .522), (-.612, .464, .836), (-.550, .395, .864), (-.553, .262, .860), (-.753, .250, .612), (-.778, .292, .550), (-.764, .374, .592)], (.003, .045, .040, .022, .040, .015, .010)  # the dark field round the opening at each corner: a point at its inner end, highest outside
HOLE = [(-.764, .379, .592), (-.640, .411, .815), (-.612, .402, .834), (-.600, .230, .834), (-.753, .230, .612), (-.773, .293, .562)], (.004, .010, .012, 0, 0, .012)  # and what is open in it, under the glossy blade
BEAM = [(-.765, .3945, .576), (-.676, .4030, .772), (-.679, .3760, .774), (-.769, .3670, .572)]  # the fog lamp right below the blade
LIP = [(-.02, .2475), (.360, .2500), (.500, .2270), (.700, .2220), (.95, .1750)], (0, .03, .06, .08, 0)  # below: dark apron; at the corner paint runs down to the end
LAMP_LOW = [(-.790, .613, .400), (-.740, .6155, .532), (-.713, .6005, .590), (-.590, .6060, .770)], (0, .018, .022, 0)  # the lower edge of the head lamp from the grille outwards: level, one step down,
LAMP_OUT = [(-.590, .6060, .770), (-.505, .6180, .829), (-.400, .6480, .864), (-.345, .6840, .872), (-.320, .7230, .8718), (-.306, .7540, .8722)]  # and in one arch up to the outer tip. Its upper edge is the edge of the hood
DAY = [(-.752, .660, .478), (-.728, .660, .533), (-.712, .6200, .577), (-.665, .6210, .655), (-.645, .667, .676), (-.630, .6250, .702), (-.565, .6240, .785), (-.450, .6430, .845), (-.330, .690, .869)], (0, .010, .014, .014, .004, .014, .030, .035, 0), .0062  # the light: a short foot at the inner end, then round under both lenses like two open hexagons; half its width
BROW = [(-.749, .7120, .474), (-.681, .7215, .598), (-.546, .7340, .729), (-.382, .7395, .835), (-.330, .7340, .860)]  # the lower edge of the bright brow along the top of the lamp
TURN = [(-.738, .7270, .500), (-.681, .7340, .600), (-.546, .7455, .727), (-.420, .7500, .812)], .0042  # and the turn signal, a line in it
FIN = [(-.742, .6215, .535), (-.722, .6085, .582), (-.640, .6090, .705), (-.560, .6135, .790), (-.440, .6330, .851)], .0032  # a bright thread at the lower edge of the lamp
CELLS = dict(high0=[(-.709, .664, .572), (-.663, .666, .645), (-.681, .638, .630), (-.708, .639, .588)], low0=[(-.611, .680, .705), (-.519, .682, .783), (-.571, .640, .768), (-.613, .640, .726)])  # two lenses, each a flat window wider above
SEAM = {'F': [(-.315, .735), (-.24, .69), (-.16, .61)], 'R': [(3.50, .855), (3.34, .790), (3.10, .665)]}  # where the two charts part under the tips of the lamps: no line of the car, the true gaps are GAPS
GAPS = {'front': ([(-.369, .6605, .8643), (-.315, .6430, .888), (-.225, .6260, .908)], (0, .03, 0)), 'rear': ([(3.763, .7920, .795), (3.700, .7300, .838), (3.560, .7000, .882), (3.196, .6550, .924)], (0, .05, .05, 0))}  # the gaps between bumpers and fenders
TAIL_TOP = [(3.600, .9000, .806), (3.660, .9180, .785), (3.760, .9320, .742), (3.840, .9360, .700), (3.905, .9340, .619), (3.940, .9300, .540)]  # the tail lamp on the body: its upper edge from the outer tip in, past the gap of the lid
TAIL_LOW = [(3.952, .7560, .540), (3.900, .7610, .680), (3.850, .7640, .745), (3.780, .7800, .790), (3.667, .8330, .815), (3.604, .8720, .812)]  # its lower edge from the gap out
TAIL_LID = [(3.915, .9060, .625), (3.937, .8970, .575), (3.970, .8800, .474), (3.990, .8640, .340), (3.991, .7520, .296), (3.980, .7520, .390), (3.950, .7560, .557), (3.940, .7580, .610)], (0, .02, .02, .008, .012, .03, .03, 0)  # and on the lid, all round
LID = [(3.860, 1.010, .608), (3.905, .9400, .618), (3.937, .8980, .5745), (3.949, .7530, .5630), (4.012, .6270, .5350), (4.066, .6090, .002)], (0, .012, .016, .03, .085, 0)  # the gap round the lid of the boot
BANDS = dict(low=[(3.946, .7870, .570), (3.905, .7900, .670), (3.866, .7990, .718), (3.832, .8280, .744), (3.824, .8580, .744)], high=[(3.941, .8300, .580), (3.903, .8370, .660), (3.878, .8500, .690), (3.864, .8680, .700)])  # the red light on the body: two lines from the gap outwards that turn up at the outer end
BANDS_LID = dict(high_lid=[(3.949, .8250, .551), (3.968, .8160, .470), (3.984, .8090, .368)], low_lid=[(3.951, .7855, .548), (3.968, .7820, .470), (3.986, .7790, .345)])  # and the same two on the lid
BROAD = dict(low=.0120, high=.0070, high_lid=.0070, low_lid=.0120)  # half as broad as each is
BLINK = [(3.832, .8860, .722), (3.874, .8640, .690), (3.938, .8520, .586), (3.938, .8700, .586), (3.870, .8850, .702)]  # over them the turn signal
STOP_ = [(3.936, .8860, .586), (3.880, .9000, .694), (3.880, .9240, .680), (3.901, .9240, .622)], [(3.944, .8800, .553), (3.984, .8490, .352), (3.984, .8570, .352), (3.944, .8890, .553)]  # and on top the brake light: a broad field on the body, a line on the lid
WHITE = [(3.965, .8460, .495), (3.985, .8375, .372), (3.983, .8210, .366), (3.966, .8285, .478)], .003  # the clear part with the reversing light, on the lid
REFLECTOR = [(3.930, .4680, .751), (3.957, .4940, .731), (4.027, .4920, .580), (4.027, .4640, .556)], (.003, .006, .003, .002)  # a red blade
APRON = [(3.850, .200, .748), (3.878, .360, .766), (3.913, .4830, .765), (3.976, .5290, .710), (4.040, .5110, .525), (4.050, .4530, .385), (4.079, .4440, .002)], (0, .10, .040, .035, .060, .035, 0)  # the dark lower part of the rear bumper: high round the reflectors, one step down between them
PIPE = [(3.960, .2960, .668), (3.990, .3520, .608), (4.016, .3460, .484), (4.006, .2960, .492)], (.012, .022, .014, .014)  # the bright end of the exhaust on each side: slanting outside
FLAP = [(3.045, .855), (2.985, .985), (3.225, .985), (3.290, .855)]  # the flap of the tank (x, y)
VENT = [(.428, .493), (.492, .498), (.655, .312), (.588, .316)], (.006, .010, .006, .010)  # the blade behind the front wheel (x, y)


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    stroke = strokes(); bright, rail_ = stroke['bright'], stroke['rail']; on = lambda x, y=0., z=0.: b.uv(np.stack([x, bright(x)[0] + y, bright(x)[1] + z], 1))
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.30)); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.50); lay = lambda q: r.uv(np.array(q, float)); edge_ = lambda t: sides(lay(t[0]), *t[1:]); flat_ = lambda view, t: sides(view(np.array(t[0], float)), *t[1:])
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, rear window, lid
    hood_side = top(flow(HOOD_SIDE, 6)); hood_side = np.vstack([hood_side[:1] + [[-.5, -1.5], [-.030, -1.5], [-.006, -.06]], hood_side])  # before this the hood ends on the lamp itself; its line comes down to the lamp in one short step, no thin tongue of the fender between them
    hood_rear = top(flow([(.505, .002), (.511, .2), (.540, .4), (.590, .62), (.628, .74), (.662, .82)], 4)); low = top(flow([(.552, .002), (.560, .2), (.592, .4), (.645, .62), (.700, .76)], 4)); x = np.linspace(.60, 1.50, 60); edge = top(np.stack([x, rail_(x)[1] - .012], 1))
    high = top(flow([(1.272, .002), (1.284, .2), (1.312, .4), (1.342, .56), (1.360, .64)], 4)); x = np.linspace(1.28, 2.94, 90); rail = top(np.stack([x, rail_(x)[1]], 1))
    roof_end = top(flow([(2.888, .002), (2.880, .2), (2.850, .4), (2.826, .51), (2.808, .58)], 4)); glass_side = top(flow([(2.70, .530), (2.812, .562), (2.960, .590), (3.110, .613), (3.300, .640), (3.450, .650)], 4)); glass_end = top(flow([(3.558, .002), (3.553, .2), (3.533, .4), (3.490, .55), (3.432, .655), (3.40, .70)], 4)); lid_side = top(flow([(3.36, .650), (3.434, .656), (3.503, .655), (3.584, .649), (3.703, .629), (3.800, .611), (3.870, .609)], 4))
    B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead)); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .030)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(roof_end, ahead) & side_of(rail, up)); B['back'] = rounded(b, biggest(DB & side_of(roof_end, behind) & side_of(glass_side, up) & side_of(glass_end, ahead)), .040); B['lid'] = biggest(DB & side_of(glass_end, behind) & side_of(lid_side, up) - B['back'])
    # ---- the side: windows, doors, sill, wheels
    x = np.linspace(.785, 2.898, 120); low_ = on(x); over = flank(np.vstack([flow([(2.898, 1.017), (2.942, 1.055), (2.978, 1.097), (2.990, 1.135), (2.968, 1.174)], 4, 24)[:-1], flow([(2.968, 1.174), (2.857, 1.246), (2.730, 1.298), (2.600, 1.334), (2.400, 1.371), (2.20, 1.388), (2.00, 1.390), (1.80, 1.379), (1.622, 1.357), (1.460, 1.319), (1.260, 1.243), (1.067, 1.135), (.919, 1.035), (.785, .950)], 7, 140)])); window = np.vstack([low_, over[1:-1]])  # two strokes: the bright line below, an arch above
    B['dlo'] = soft(Polygon(window).buffer(0), .010); B['clear'] = B['dlo'].buffer(-EDGE - SEAL); line = lambda *q: flank(flow(q, 3, 24))
    sail, post0, post1, bar0, bar1 = line((1.005, .90), (.975, 1.28)), line((1.806, .97), (1.832, 1.10), (1.915, 1.42)), line((1.972, .97), (1.984, 1.10), (2.028, 1.42)), line((2.538, .98), (2.578, 1.38)), line((2.568, .98), (2.604, 1.38))
    B['pane_F'], B['pane_R'], B['pane_Q'] = (biggest(B['clear'] & side_of(p, behind) & side_of(q, ahead)) if q is not None else biggest(B['clear'] & side_of(p, behind)) for p, q in ((sail, post0), (post1, bar0), (bar1, None)))
    gap = flank(flow([(.712, .15), (.694, .27), (.684, .40), (.683, .55), (.688, .67), (.702, .785), (.728, .868), (.764, .922), (.825, .985)], 6)); close = flank(flow([(1.812, .15), (1.802, .30), (1.793, .45), (1.789, .60), (1.795, .73), (1.811, .84), (1.836, .930), (1.868, 1.02), (1.915, 1.19), (1.982, 1.46)], 6))
    last = flank(np.vstack([flow([(2.440, .20), (2.470, .330), (2.515, .400), (2.563, .460), (2.640, .555), (2.728, .672), (2.792, .795), (2.843, .915), (2.888, .990), (2.930, 1.025), (2.976, 1.068)], 6), [(3.004, 1.105), (3.010, 1.45)]])); foot = flank(flow([(.36, .260), (.70, .274), (1.3, .284), (1.8, .294), (2.15, .305), (2.40, .335), (2.62, .366)], 3)); x = np.linspace(.70, 2.96, 60); sill_line = on(x, .004)
    glazed = biggest(B['dlo'] & side_of(last, ahead)); lower = biggest(side_of(gap, behind) & side_of(last, ahead) & side_of(foot, up) - side_of(sill_line, up)); doors = soft(biggest((soft(lower, .022) | glazed.buffer(.006)) & DB & side_of(last, ahead)), .010); B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind))
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the bumpers end. The same line on both charts
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {h: np.vstack([p, (lambda q: q[0] + (q[1] - q[0]) * np.linspace(.12, .92, 8)[:, None])(np.stack([p, np.array(SEAM[h][0])])), flow(SEAM[h], 3)]) for h, p in (('F', P0), ('R', P1))}; ends = {}; row = S.row(7)
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; rest = lambda names: body - unary_union([B[k] for k in names]); bonnets = ('hood', 'cowl', 'shield', 'roof', 'back', 'lid')
    fend = np.vstack([gap[b.at(gap)[0][:, 1] < .940], top(flow([(.800, .805), (.770, .785), (.725, .765), (.650, .742)], 3, 16))]); step_ = flank(flow([(.30, .200), (1.0, .199), (1.8, .203), (2.70, .212)], 3)); B['skirt'] = biggest(rest(()) & side_of(step_, down)); B['sill'] = biggest(rest(()) & side_of(foot, down) - B['skirt']); B['fender'] = biggest(side_of(fend, ahead, .3) & rest(bonnets) - B['sill'] - B['skirt'])
    B['side'] = biggest(rest((*bonnets, 'doorF', 'doorR', 'fender', 'sill', 'skirt'))); B['body'] = body; B['wheels'] = wheels; B['vent'] = Polygon(sides(flank(np.array(VENT[0], float)), VENT[1], closed=True)).buffer(0)
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); nose_, tail_ = R['nose'], R['tail_whole']; poly = lambda q, by=0.: soft(Polygon(lay(q)).buffer(0), by); above = lambda u, d=.4: Polygon(np.vstack([u, u[-1:] + [0, d], u[:1] + [0, d]])).buffer(0); between = lambda u, v: Polygon(np.vstack([u, v[::-1]])).buffer(0)
    q = flat_(front, KIDNEY); R['kidney'] = biggest(Polygon(np.vstack([q, q[-1:] + [0, .4], q[:1] + [0, .4]])).buffer(0) & nose_); R['open'] = biggest(Polygon(sides(front(np.array(OPEN[0], float)), OPEN[1], OPEN[2], closed=True)).buffer(0) & R['kidney'].buffer(-.004))
    R['bridge'] = biggest(Polygon(np.vstack([front(np.array([(-.03, .600), (.030, .600), (.075, .7500)])), front(np.array([(.075, .7500), (-.03, .7500)])) + [0, .1]])).buffer(0) & nose_ - R['kidney'])  # the dark field between the two
    q = flat_(front, NET); R['net'] = biggest(Polygon(np.vstack([q, front(np.array([[-.03, .2750], [-.03, .3850]]))])).buffer(0) & nose_); closed = lambda t: Polygon(sides(lay(t[0]), *t[1:], closed=True)).buffer(0); R['fog'] = biggest(closed(FOG) & nose_); R['hole'] = biggest(closed(HOLE) & R['fog'].buffer(-.0075)); R['beam'] = biggest(poly(BEAM, .002) & R['hole'].buffer(-.002))
    R['lip'] = biggest(nose_ & above(flat_(front, LIP), -.4))
    u = np.vstack([edge_(LAMP_LOW)[:-1], lay(flow(LAMP_OUT, 4, 30))]); R['head'] = biggest(Polygon(np.vstack([u, u[-1:] + [.0, .4], u[:1] + [0, .4]])).buffer(0) & nose_ - R['kidney']); R['front'] = biggest(nose_ - unary_union([R[k] for k in ('kidney', 'head', 'net', 'fog', 'lip', 'bridge')]))
    inner = lambda by: R['head'].buffer(-by, join_style='round'); stroke_ = lambda q, w: LineString(q).buffer(w, cap_style='flat', join_style='mitre')
    brow = lay(flow(BROW, 4, 30)); R['brow'] = biggest(above(brow) & inner(.0055)); R['turn_F'] = biggest(stroke_(lay(flow(TURN[0], 3, 20)), TURN[1]) & R['brow'].buffer(-.002)); R['day'] = biggest(stroke_(sides(lay(DAY[0]), DAY[1], step=.02), DAY[2]) & inner(.006) - R['brow'].buffer(.004)); R['fin'] = biggest(stroke_(lay(flow(FIN[0], 4, 24)), FIN[1]) & inner(.003) - R['day'].buffer(.002))
    for k, q in CELLS.items(): R[k] = biggest(poly(q, .005) & inner(.004) - R['day'].buffer(.003))
    g = edge_(LID); lid = tail_ & Polygon(np.vstack([g[:1] + (g[:1] - g[1:2]) * 8, g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0); u = lay(flow(TAIL_TOP, 5)); lamp = Polygon(np.vstack([u[u[:, 0] < lay([TAIL_TOP[2]])[0, 0]] + [0, .03], u[u[:, 0] >= lay([TAIL_TOP[2]])[0, 0]], lay(flow(TAIL_LOW, 5))])).buffer(0) & tail_; lamp_lid = Polygon(sides(lay(TAIL_LID[0]), TAIL_LID[1], closed=True)).buffer(0)  # outside, the lamp ends above at the edge of the band itself
    R['tail'] = biggest(lamp - lid); R['tail_lid'] = biggest(lamp_lid & lid); R['lid'] = biggest(lid - R['tail_lid'])
    u = edge_(APRON); dark = biggest(tail_ & Polygon(np.vstack([u[:1] - (u[1:2] - u[:1]) * 4, u, u[-1:] + [.1, 0], [[u[-1][0] + .1, -2]], [[u[0][0], -2]]])).buffer(0)); R['pipe'] = biggest(closed(PIPE) & dark); R['mark'] = biggest(closed(REFLECTOR) & dark); R['apron'] = biggest(dark - R['pipe'] - R['mark']); R['rear'] = biggest(tail_ - lid - R['tail'] - dark)
    for n, q in {**BANDS, **BANDS_LID}.items(): R[n] = biggest(stroke_(lay(flow(q, 4 if n in BANDS else 3, 24)), BROAD[n]) & R['tail_lid' if n in BANDS_LID else 'tail'].buffer(-.0045))
    R['turn_R'] = biggest(poly(BLINK, .002) & R['tail'].buffer(-.0045) - R['high'].buffer(.003)); R['brake'] = biggest(poly(STOP_[0], .003) & R['tail'].buffer(-.006) - R['turn_R'].buffer(.004)); R['brake_lid'] = biggest(poly(STOP_[1]) & R['tail_lid'].buffer(-.0045))
    R['white'] = biggest(poly(*WHITE) & R['tail_lid'].buffer(-.004) - R['high_lid'].buffer(.002) - R['brake_lid'].buffer(.002)); a, b_, c, d = (np.array(p) for p in WHITE[0])
    for i in range(3): u, v = (i + .08) / 3, (i + .86) / 3; R[f'reverse{i}'] = biggest(poly([a + (b_ - a) * u, a + (b_ - a) * v, d + (c - d) * v, d + (c - d) * u]) & R['white'].buffer(-.0025))
    return B, R, edges


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


even3 = dense


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0031, bend=.075, turn=.10, rows='all', cells=(.050, .037)), dict(step=.8, fine=.007, sag=.0155, bend=.26, turn=.26, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    if not rows: body = [(S.body.U[S.h * 2:S.h * 20, S.row(7)], .5)]; back = View(Sheets(S), S.ring, Z, Y, lambda P: P[..., 0] > 3.50); return dict(body=body, ring=[(back(np.stack([np.linspace(0, .60, 41), np.full(41, y)], 1)), .28) for y in (.995, .640, .590)])  # the back of the car stays upright under the edge of the lid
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
        z = np.linspace(.03, .74, 40); band += [(back(np.stack([z, 0 * z + y], 1)), .13) for y in (.640, .600, .560)]
        for i, part in ((0, slice(None, (COLUMNS - 1) * S.h + 1)), (-1, slice((COLUMNS + STATIONS - 2) * S.h, None))):  # close to both sides of the edge of the hood and of the lid: the slope changes there within a hand's breadth
            for k in (.008, .026): body.append((b.U[i, S.row(7) + 2:] + [-k if i else k, 0], .08)); band.append((r.U[part, -1][2:-1] - [0, k], .08))
            for k in (.048, .074) if i else (): band.append((r.U[part, -1][2:-1] - [0, k], .09))
    if not many: body += [(b.U[S.h * 8:S.h * 17, S.row(5)], .6), (b.U[S.h * 2:S.h * 20, S.row(7)], .28), (b.U[S.h * 2:S.h * 20, S.row(6)], .40), *((flank(np.stack([np.linspace(.50, 2.62, 40), np.full(40, y)], 1)), .36) for y in (.78, .64))]  # the doors stay one calm sheet from the shoulder down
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
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (flare, FOLD, BONNET[0], LEDGE), (flare,))[level]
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
    ring_nose, ring_tail = ('kidney', 'head', 'bridge', 'net', 'fog', 'lip', 'front'), ('tail', 'tail_lid', 'mark', 'pipe', 'apron', 'lid', 'rear')
    whole_ = set_precision(B['body'], GRID); area = lambda A: {k: biggest(shapely.intersection(biggest(set_precision(g, GRID)), whole_, grid_size=GRID)) for k, g in A.items()}  # an outline that ends on the edge of the skin may leave a speck of a line there beside the area
    flat = dict(body=tiled(B['body'], area(dict(dloF=B['dlo'] & B['doorF'], dloR=B['dlo'] & B['doorR'], back=B['back'], shield=B['shield'], doorF=B['doorF'] - B['dlo'], doorR=B['doorR'] - B['dlo'], sill=B['sill'], skirt=B['skirt'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], side=B['side']))), ring=tiled(R['nose'], {k: R[k] for k in ring_nose}) | tiled(R['tail_whole'], {k: R[k] for k in ring_tail if not (whole and k in ('mark',))})); lines = {}
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k not in ('dloF', 'dloR')} | dict(dlo=biggest(shapely.union_all([flat['body'][k] for k in ('dloF', 'dloR')], grid_size=GRID)))
    metal = dict(body=['hood', 'fender', 'roof', 'lid', 'doorF', 'doorR', 'side', 'sill'], ring=['front', 'lid', 'rear']); grid = {}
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
    b, r = flat['body'], flat['ring']; called = dict(sill='side')
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (ring_nose, ring_tail))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', group(r, ['lid']), 'rear'); cut('paint', 'ring', r['rear'], 'rear')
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
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near); cut('shadow', 'ring', r['apron'], 'rear'); cut('gloss', 'ring', r['bridge'], 'front'); cut('shadow', 'ring', r['lip'], 'front'); cut('shadow', 'body', b['skirt'], 'side')
    if whole: cut('void', 'ring', r['pipe'], 'rear')
    else: cut('reflector', 'ring', r['mark'], 'rear', size=.018)
    if level < 2: vent = B['vent'].simplify(thin * .5); cut('gloss', 'body', vent, 'fender', -.0035 if near else -.006); cut('silver', 'body', biggest(vent & affinity.translate(vent, .020 if near else .024, .004)), 'fender', -.0070 if near else -.011)
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    # ---- the openings in front and the lamps. Near by they are hollow; from afar their floors lie in the skin itself, on the same outlines, so that no gap is left round them, and what is in them lies `out` metres before it
    over, rim = (.0012, .0045) if near else (-.006, 0)  # the clear cover of a lamp: with the skin; from afar before all that lies in it
    out = (0, .008, .010)[level]
    if near:
        for k, d in (('kidney', .075), ('net', .045)): cut('void', 'ring', wider(r[k], .010) & nose_, 'front', d, own=.004); wall('void', 'ring', r[k].simplify(.0012), d, 'front')
        hole = R['hole'].simplify(.0008); cut('gloss', 'ring', r['fog'].buffer(0) - hole, 'front'); cut('void', 'ring', wider(hole, .004) & r['fog'], 'front', .040, own=.003); wall('gloss', 'ring', hole, .040, 'front'); cut('housing', 'ring', wider(R['beam'], .003) & hole, 'front', .013, own=.001); cut('silver', 'ring', R['beam'], 'front', .010, own=.0006); wall('gloss', 'ring', R['beam'], .040, 'front', top=.010, stands=True)
        cut('void', 'ring', wider(r['pipe'], .006) & tail_, 'rear', .070, own=.003); wall('void', 'ring', r['pipe'], .070, 'rear')
        cut('dark', 'ring', wider(r['head'], .004) & nose_, 'front', .046, piece='lamp', own=.004); wall('dark', 'ring', r['head'], .046, 'front', 'lamp')
    else: [cut('void', 'ring', r[k], 'front') for k in ('kidney', 'net')]; cut('void' if whole else 'gloss', 'ring', r['fog'], 'front'); [cut('void', 'ring', R['hole'], 'front', -out * .5, own=thin) for _ in range(not whole)]; [cut('silver', 'ring', R['beam'], 'front', -out, own=thin * .5) for _ in range(not whole)]; [cut('void', 'ring', r['pipe'], 'rear') for _ in range(not whole)]; cut('housing', 'ring', r['head'], 'front', piece='lamp')
    if near: K.cover('ring', r['head'].simplify(thin), 'front', over, rim)
    marks = dict(tail=(('light_tail', 'low'), ('light_tail', 'high'), ('light_rear_L', 'turn_R'), ('light_brake', 'brake')), tail_lid=(('light_tail', 'low_lid'), ('light_tail', 'high_lid'), ('light_brake', 'brake_lid')))
    for h, name in (('tail', 'rear'), ('tail_lid', 'lid')):  # behind there is red glass in the skin itself, with the light let into it, and a hollow only where the lamp is clear
        if whole:
            cut('marker', 'ring', r[h], name, piece='lamp'); [cut(role, 'ring', R[k], name, -out, piece='lamp', own=thin * .7) for role, k in marks[h]]; continue
        clear = biggest(R['white'].simplify(thin * .5) & r[h]) if h == 'tail_lid' else Polygon(); lit = [(role, R[k].simplify(thin * .4) & r[h] - clear) for role, k in marks[h]]; cut('marker', 'ring', r[h] - clear - unary_union([g for _, g in lit]), name, piece='lamp'); [cut(role, 'ring', g, name, piece='lamp') for role, g in lit]
        if h == 'tail_lid': cut('dark', 'ring', wider(clear, .003) & tail_ if near else clear, name, .021 * near, piece='lamp'); [wall('gloss', 'ring', clear, .021, name, 'lamp') for _ in range(near)]; [K.cover('ring', clear, name, over, 0) for _ in range(near)]
    lights = [('chrome', 'brow', 'front', .008), ('light_drl', 'day', 'front', .012), ('light_front_L', 'turn_F', 'front', .008), ('light_low', 'low0', 'front', .024), ('light_high', 'high0', 'front', .024), ('silver', 'fin', 'front', .012)] + [('light_reverse', f'reverse{i}', 'lid', .010) for i in range(3)]
    for role, k, name, at in lights:
        if whole and k in ('reverse0', 'reverse2', 'fin'): continue
        if not near and k == 'turn_F': at, out_ = 0, out + (.003, .003)[level - 1]
        else: out_ = out
        cut(role, 'ring', R[k], name, at if near else -out_, piece='lamp', own=thin * (.6 if near else .5), size=.010 if role == 'light_drl' else None)
        if near and (role in ('light_low', 'light_high', 'light_reverse')): wall('silver' if name == 'front' else 'dark', 'ring', R[k].simplify(thin * .6), at + .014, name, 'lamp', top=at, stands=True)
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
