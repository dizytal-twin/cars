"""Which line on the skin bounds which panel, and the sheets cut along them for each level (cut.py, made/sheet.py).

Every outline is drawn once and laid on the two charts of the skin. All levels are cut along these same outlines; a coarser one only takes fewer points on them.
The places were read from photographs of the car: a line of a photograph is laid on the skin through the camera that took it. The way this file is put together, bent(), fair(), wider(), across() and most of build() come from cars/science-evening/make/panels.py."""
import numpy as np
from shape import COLUMNS, HUB, LAST, STATIONS  # first: it knows where made/ is
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from cut import X, Y, Z, Cut, Kept, View, agreed, along, biggest, cells, chains, curve, mirrored, picked, side_of, straight, tiled
from sheet import Sheets, soft
from surface import smooth, unit

ARCH = {'F': .412, 'R': .422}  # radius of the openings for the wheels
SEAL = .006  # the rubber round a pane
# the outer edge of the black trim round each opening: angle from the way backwards over the top (degrees), distance from the hub. It is not a circle: narrow over the wheel, broader towards the sill
TRIM = {'F': np.array([(-30, .462), (-8, .458), (20, .455), (45, .455), (90, .452), (135, .452), (160, .452), (188, .458), (210, .468)]), 'R': np.array([(-30, .530), (-8, .515), (20, .484), (45, .478), (90, .470), (135, .474), (160, .478), (188, .500), (210, .520)])}


# ---- small forms the cage is too coarse for: how far the skin stands out
def beyond(P, h):
    """how far outside the edge of the trim a place lies, seen from the side"""
    d = P[..., :2] - HUB[h]; a = np.degrees(np.arctan2(d[..., 1], d[..., 0])); a = np.where(a < -90, a + 360, a); return np.hypot(d[..., 0], d[..., 1]) - np.interp(a, *TRIM[h].T)


def flare(P, N):
    """the metal rises softly towards the trim round the wheels"""
    out = np.zeros(P.shape[:-1])
    for h in 'FR':
        far = beyond(P, h); out += .005 * smooth((.090 - far) / .09) * smooth((far + .16) / .02)
    return out * smooth((P[..., 2] - .60) / .16) * (P[..., 1] < 1.0)


LEDGE = (.997, .986, .700)  # across the hatch, from the tip of one lamp to the other: the edge, the foot of the step under it, and where the hollow for the plate ends in a soft crease


def ledge(P, N):
    """the hatch stands back under a sharp edge between the lamps and comes out again towards the bumper"""
    top, foot, end = LEDGE; y, z = P[..., 1], np.abs(P[..., 2]); return -.011 * smooth((top - y) / (top - foot)) * np.clip((y - end) / (foot - end), 0, 1) * (1 - smooth((z - .42) / .13)) * (P[..., 0] > 3.4)


RELIEF = (flare, ledge)
FAR = (flare,)  # from 55 m the step is less than a pixel
LIP_ROWS = (1.232, 1.218, 1.198)
TAIL_ROWS = (1.165, 1.12, 1.06, 1.02, LEDGE[0] + .003, (LEDGE[0] + LEDGE[1]) / 2, LEDGE[1] - .003, .94, .84, .76, LEDGE[2] + .004, LEDGE[2] - .004, .58)  # heights at which points lie across the hatch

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


SEAM = {'F': ([(-.290, .884), (-.348, .845), (-.417, .797), (-.462, .769)], [(-.462, .769), (-.380, .774), (-.281, .762), (-.200, .744), (-.080, .690)]),
        'R': ([(3.417, 1.074), (3.511, 1.018), (3.588, .976)], [(3.588, .976), (3.510, .703), (3.300, .700), (3.150, .640)])}  # along the lamps, then where the bumpers end (x, y)
REAR_END = [(3.304, .7015), (3.250, .698), (3.150, .640)]  # the last piece of that seam, from the last station of the skin to the wheel
LAMP_LOW = [(-.462, .769, .856), (-.547, .736, .812), (-.607, .717, .745), (-.654, .709, .676), (-.688, .708, .600), (-.708, .716, .540)]  # the lower edge of the head lamp, one curve, with a round corner at its inner end
LAMP_END = [(-.7155, .7215, .515), (-.712, .738, .500)]
LEAF = [(-.262, .908, .822), (-.300, .908, .790), (-.351, .899, .748), (-.420, .873, .718), (-.500, .838, .690), (-.545, .818, .684), (-.505, .826, .745), (-.440, .846, .785), (-.360, .876, .803)]  # the day light: a leaf along the upper edge of the lamp, broad at its tip
STRIP = [(-.470, .782, .851), (-.540, .757, .818), (-.605, .742, .765), (-.655, .733, .695), (-.684, .735, .615)]  # and a thin bright line along its lower edge
EYES = [(.655, .700, .752, .797), (.706, .748, .757, .806), (.754, .792, .764, .815), (.798, .830, .774, .824)]  # the lenses in a row between them (z0, z1, y0, y1)
MOUTH = [(0, .389), (.22, .391), (.445, .393), (.594, .296), (.540, .272), (.350, .257), (0, .249)]  # one flat opening, pointed at its ends (z, y)
MOUTH_ROUND = (.5, .060, .012, .10, .5)
FOG = [(-.567, .470, .881), (-.674, .461, .780), (-.764, .446, .609), (-.740, .421, .675), (-.678, .422, .784), (-.588, .428, .875)]  # the slim lamp low at the corner, from its outer end to its tip
FOG_TURN = [(-.728, .60, .700), (-.728, .30, .700), (-.80, .30, .55), (-.80, .60, .55)]  # its inner third is the indicator
SLOT = [(-.566, .474, .882), (-.588, .428, .875), (-.619, .343, .857), (-.606, .338, .863), (-.577, .410, .882), (-.552, .478, .887)]  # the upright slit beside it, for the air along the wheel
LIP = [(0, .222), (.30, .226), (.55, .238), (.72, .245), (.96, .248)]  # below it the front bumper is black (z, y)
SILL = [(.35, .254), (.690, .259), (1.146, .268), (1.587, .280), (2.026, .291), (2.60, .302)]  # below it the side is black: the foot of the doors
HOOD = [(-.743, .371), (-.651, .473), (-.531, .543), (-.383, .604), (-.212, .647), (-.038, .676), (.153, .702), (.335, .713)]  # the side edge of the hood from above (x, z)
FOOT = [(.125, .002), (.140, .24), (.195, .48), (.268, .64), (.318, .715)]  # the lower edge of the windscreen
SCREEN_TOP = [(1.045, .002), (1.062, .20), (1.115, .42), (1.215, .625)]  # where the windscreen ends and the glass of the roof begins
SEAM_TOP = [(3.075, .002), (3.045, .15), (2.965, .30), (2.872, .43), (2.795, .550), (2.760, .640)]  # and where that ends: the rear window begins, and the hatch
GLASS_EDGE = [(2.767, 1.482, .555), (2.962, 1.424, .551), (3.140, 1.378, .548), (3.289, 1.339, .539), (3.402, 1.306, .520), (3.494, 1.279, .480), (3.557, 1.264, .410), (3.595, 1.257, .312), (3.611, 1.257, .173), (3.614, 1.257, .002)]  # the painted frame round the rear window
RAIL = [(.520, 1.020), (.597, 1.132), (.685, 1.227), (.815, 1.323), (.992, 1.410), (1.251, 1.487), (1.547, 1.531), (1.860, 1.550), (2.165, 1.543), (2.494, 1.510), (2.825, 1.441), (3.000, 1.391), (3.128, 1.346)]  # the lower edge of the roof's side: over the windows one arc, without a break
BELT = [(3.128, 1.346), (3.050, 1.284), (2.908, 1.224), (2.780, 1.194), (2.620, 1.170), (2.309, 1.143), (2.007, 1.122), (1.687, 1.099), (1.372, 1.077), (1.084, 1.056), (.787, 1.038), (.520, 1.020)]  # their sill: nearly straight, then up to the tip
DOOR_FRONT = [(.520, 1.020), (.501, .940), (.490, .850), (.485, .728), (.484, .600), (.488, .449), (.497, .330), (.510, .200)]
DOOR_REAR = [(2.735, 1.160), (2.768, 1.118), (2.772, 1.060), (2.752, .971), (2.728, .891), (2.695, .790), (2.655, .680), (2.60, .55)]
CLOSE = [(1.858, 1.580), (1.838, 1.480), (1.757, 1.108), (1.708, .980), (1.678, .875), (1.660, .720), (1.650, .595), (1.647, .500), (1.655, .396), (1.675, .20)]  # the gap between the doors: along the pillar, then curved
QUARTER = [(2.705, 1.56), (2.645, 1.205)]  # behind it the pane stands in the body, not in the door
GATE_SIDE = [(2.745, 1.445, .632), (2.825, 1.425, .631), (3.000, 1.374, .630), (3.128, 1.336, .625), (3.245, 1.310, .642), (3.361, 1.268, .684), (3.450, 1.222, .708), (3.520, 1.168, .727), (3.553, 1.115, .738)]  # the gap round the hatch: across the roof's side, along the window, down to the lamp
LID = [(3.553, 1.122, .736), (3.600, 1.116, .697), (3.682, 1.112, .622), (3.700, 1.040, .625), (3.722, .961, .614), (3.734, .898, .616), (3.760, .793, .613), (3.797, .640, .590), (3.850, .628, .440), (3.904, .617, .100), (3.905, .617, .002)]  # over the outer lamp, down between the two lamps, a round corner, level below
LID_ROUND = (.02, .008, .05, .05, .2, .2, .075, .3, .3)
TAIL_LOW = [(3.588, .976, .757), (3.650, .969, .700), (3.722, .962, .615)]
LENS_IN = [(.655, 1.1115), (.576, 1.110), (.521, 1.103), (.465, 1.081), (.425, 1.041), (.404, 1.002), (.509, .999), (.569, .990), (.606, .971), (.655, .960)]  # the lamp on the hatch (z, y)
DARK_IN = [(.655, 1.083), (.580, 1.081), (.527, 1.074), (.478, 1.052), (.446, 1.015), (.52, 1.013), (.575, 1.004), (.655, .982)]  # what is dark in both of them inside the red bow
DARK_OUT = [(.600, 1.085), (.665, 1.083), (.706, 1.076), (.722, 1.054), (.738, 1.004), (.722, .999), (.600, .992)]
BAR_1 = [(.700, 1.0655), (.640, 1.0665), (.560, 1.0615), (.495, 1.0450), (.483, 1.0325), (.560, 1.0505), (.640, 1.0555), (.703, 1.0545)]  # the two bright bars in it
BAR_2 = [(.713, 1.0355), (.640, 1.0365), (.560, 1.0305), (.480, 1.0175), (.560, 1.0205), (.640, 1.0255), (.716, 1.0245)]
TIP = [(3.30, 1.20), (3.574, 1.20), (3.556, 1.070), (3.560, .90), (3.30, .90)]  # the black end of the lamp (x, y), with a red mark
TIP_MARK = [(3.440, 1.074), (3.543, 1.076), (3.541, 1.040), (3.499, 1.037)]
BLACK = [(.96, .300), (.899, .340), (.752, .366), (.690, .468), (.600, .530), (.520, .5475), (.300, .550), (0, .550)]  # below it the rear bumper is black (z, y)
BLACK_ROUND = (.05, .03, .15, .15, .10, .5)
REFLECTOR = [(.634, .484), (.582, .510), (.345, .520), (.366, .499), (.435, .488)]
HANDLE = {'F': [(1.612, .981), (1.578, .982), (1.549, .960), (1.411, .950), (1.413, .936), (1.566, .945)], 'R': [(2.622, 1.039), (2.588, 1.041), (2.560, 1.021), (2.420, 1.011), (2.426, .997), (2.590, 1.007)]}  # flush with the door: a broad end to press, a long one that swings out
GRIP = {'F': (1.500, .955, 0), 'R': (2.510, 1.014, 0)}
SIDE_LAMP = [(.312, .834), (.452, .843), (.362, .781)]  # the three-cornered window of the camera on the fender


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(7.5))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.4) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.05)); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.2)
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, the glass of the roof, hatch
    rim = b.U[int(4.6 * S.h):int(15.4 * S.h), S.row(3)]; hood_side = np.vstack([(lambda u: np.vstack([u[:1] - (u[3:4] - u[:1]) * 15, u]))(top(fair(HOOD, 60, 6)))]); low = top(curve(FOOT)); hood_rear = top(curve([(x - .030 + .014 * (z / .715) ** 4, z) for x, z in FOOT])); high = top(curve(SCREEN_TOP)); seam_top = top(curve(SEAM_TOP)); g_side = b.uv(fair(GATE_SIDE, 80, 7))
    B['hood'] = biggest(DB & side_of(hood_side, up, .05) & side_of(hood_rear, ahead)); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(rim, up, .05)); B['shield'] = biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(rim, up, .05)); B['glass'] = biggest(DB & side_of(high, behind) & side_of(seam_top, ahead) & side_of(rim, up, .05))
    B['gate'] = biggest(DB & side_of(seam_top, behind) & Polygon(np.vstack([g_side[:1] + [0, 3], g_side, g_side[-1:] + [[0, -.5], [2, -.5], [2, 3]]])).buffer(0)); go = b.P[:, S.row(3)]; near_ = lambda x: go[np.abs(go[:, 0] - x).argmin()]; edge = b.uv(np.vstack([[near_(x) for x in (2.58, 2.66, 2.74)], fair([near_(2.80), *GLASS_EDGE[1:]], 80, 8)]))  # it goes on from the edge of the roof's glass without a step
    w = Polygon(np.vstack([edge, edge[-1:] + [0, .3], edge[:1] + [0, .6]])).buffer(0); B['back'] = biggest(w & B['gate']); fair_gate = B['gate']
    # ---- the side: windows, doors, sill, wheels
    poly = lambda *q: Polygon(flank(np.vstack([fair(a, 90, 8) if len(a) > 2 else dense(a) for a in q]))).buffer(0); dark = biggest(soft(poly(RAIL, BELT), .003)); B['gate'] = biggest(fair_gate - dark)
    turn = np.radians(np.linspace(-30, 210, 121)); opening = lambda h, by=0: np.c_[HUB[h][0] + (ARCH[h] + by) * np.cos(turn), HUB[h][1] + (ARCH[h] + by) * np.sin(turn)]; edge_of = lambda h: (lambda t: np.c_[HUB[h][0] + t * np.cos(turn), HUB[h][1] + t * np.sin(turn)])(fair(np.c_[np.degrees(turn), np.interp(np.degrees(turn), *TRIM[h].T)], 121, 9)[:, 1])
    hole = lambda view, q: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.5], q[:1] + [0, -.5]])).buffer(0))(view(q)); holes = {n: unary_union([hole(v, opening(h)) for h in 'FR']) for n, v in (('body', flank), ('ring', flank_r))}; wheels = holes['body']
    doors = poly(DOOR_FRONT, [(.510, .200), (2.60, .200)], DOOR_REAR[::-1], [(2.735, 1.160), (2.722, 1.186)], [(2.722, 1.186), (2.60, 1.35)], [(2.60, 1.35), (2.60, 1.56), (.40, 1.56), (.520, 1.020)]); below = side_of(flank(curve(SILL)), down); behind_q = side_of(flank(dense(QUARTER, .02)), behind, .03)
    trims = {h: hole(flank, edge_of(h)) for h in 'FR'}; close = flank(np.vstack([dense(CLOSE[:3]), fair(CLOSE[2:], 60, 5)[1:]])); upper = biggest(dark - behind_q); doors = biggest(soft(biggest((doors - side_of(flank(fair(BELT[::-1], 90, 8)), up, .05)) | upper).buffer(1e-4), .004) - below - trims['F'] - trims['R'])
    B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind)); B['dlo_F'], B['dlo_R'] = biggest(dark & B['doorF']), biggest(dark & B['doorR']); B['dlo_Q'] = biggest(dark - B['doorF'].buffer(1e-4) - B['doorR'].buffer(1e-4)); inner = lambda g, by: g.buffer(-by); band = biggest(dark.buffer(-.012) - side_of(flank(fair(BELT[::-1], 90, 8) + [0, .020]), down, .05))
    shifted = lambda by: flank(np.array(dense(CLOSE[:3])) + [by, 0]); B['pane_F'] = biggest(band & B['dlo_F'] & side_of(shifted(-.046), ahead) & side_of(flank(np.array([(.655, .98), (.700, 1.30)])), behind)); B['pane_R'] = biggest(band & B['dlo_R'] & side_of(shifted(.046), behind) & side_of(flank(dense(QUARTER, .02) + [-.012, 0]), ahead)); B['pane_Q'] = biggest(inner(band, .004) & side_of(flank(dense(QUARTER, .02) + [.014, 0]), behind))
    # where the bumpers end. The same line on both charts
    row = S.row(COLUMNS - 1); P0, P1 = b.at(b.U[[0, -1], row])[0][:, :2]; seam = {'F': np.vstack([fair([P0, *SEAM['F'][0]], 40, 4), fair(SEAM['F'][1], 40, 4)[1:]]), 'R': np.array(REAR_END, float)}; ends = {}; col = np.arange(row, int(np.abs(b.P[-1, :row, 1] - REAR_END[0][1]).argmin()) - 1, -1)  # behind, the two charts meet along the last station, from the tip of the lamp down to the seam; only from there to the wheel is their border the seam
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]) if h == 'F' else np.vstack([b.U[-1, col], flank(seam[h][1:])]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}; edges = {'top F': (b.U[0, row:], r.U[corner['F']::-1, -1]), 'top R': (b.U[-1, row:], r.U[corner['R']:, -1])}
    edges['seam F'] = tuple(np.vstack([c.U[0 if c is b else corner['F'], row if c is b else -1], v(seam['F'][1:])]) for c, v in ((b, flank), (r, flank_r))); edges['join R'] = (b.U[-1, col], r.U[corner['R'], col]); edges['seam R'] = tuple(np.vstack([e[-1:], v(seam['R'][1:])]) for e, v in zip(edges['join R'], (flank, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; rest = lambda names: body - unary_union([B[k] for k in names])
    for h in 'FR': B['trim_' + h] = biggest(trims[h] & body)
    tops = ('hood', 'cowl', 'shield', 'glass', 'gate', 'trim_F', 'trim_R'); B['sill'] = biggest(body & below - trims['F'] - trims['R'] - doors); fend = np.vstack([flank(fair(DOOR_FRONT, 60, 5)[::-1]), b.uv(dense([(.500, 1.030, .806), (.335, 1.073, .713)], .02))])
    B['fender'] = biggest(side_of(fend, ahead, .05) & rest((*tops, 'doorF', 'sill', 'dlo_Q'))); B['side'], B['rail'] = sorted(rest((*tops, 'doorF', 'doorR', 'fender', 'sill', 'dlo_Q')).buffer(-1e-4).buffer(1e-4).geoms, key=lambda g: -g.area)[:2]; B['side'], B['rail'] = sorted((B['side'], B['rail']), key=lambda g: -g.centroid.x); B['body'] = body; B['wheels'] = wheels; B['handle_F'], B['handle_R'] = (biggest(soft(Polygon(flank(dense([*HANDLE[h], HANDLE[h][0]])[:-1])).buffer(0), .004)) for h in 'FR'); B['side_lamp'] = biggest(soft(Polygon(flank(dense([*SIDE_LAMP, SIDE_LAMP[0]])[:-1])).buffer(0), .008))
    # ---- the band round the car
    cut = {}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]) if h == 'F' else np.vstack([r.U[corner['R'], col], flank_r(seam[h][1:])]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    nose_, tail_ = R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes['ring']), biggest(DR & cut['R'] - holes['ring']); on = lambda u, by: np.vstack([u[:1] + [by, 0], u]); below = lambda u: Polygon(np.vstack([u, u[-1:] + [0, -.4], u[:1] + [0, -.4]])).buffer(0)
    face = lambda view, q, by=0.: soft(Polygon(view(np.maximum(dense([*q, q[0]])[:-1], [-9, -9]))).buffer(0), by); place = lambda q, by=0.: soft(Polygon(r.uv(dense([*q, q[0]], .01)[:-1])).buffer(0), by)
    half = lambda view, q: Polygon(mirrored(view, r, np.maximum(dense(q), [.002, -9]))).buffer(0)  # from the middle of the car and back to it
    for h, c in (('F', nose_), ('R', tail_)): R['trim_' + h] = biggest(hole(flank_r, edge_of(h)) & c)
    u = r.uv(np.vstack([fair(LAMP_LOW, 40, 5), LAMP_END])); u[0] = flank_r(np.array(SEAM['F'][0][-1:]))[0]; R['head'] = biggest(Polygon(np.vstack([u, u[-1:] + [-.02, .3], u[:1] + [0, .4]])).buffer(0) & nose_ - R['trim_F'])
    R['mouth'] = biggest(half(front, bent(MOUTH, MOUTH_ROUND)) & nose_); R['fog'] = biggest(place(FOG, .006) & nose_); R['slot'] = biggest(place(SLOT, .002) & nose_ - R['fog'].buffer(.004)); u = r.uv(S.ring.at(front(np.maximum(fair(LIP, 40, 4)[:34], [.002, 0])))[0]); R['lip'] = biggest(nose_ & below(np.vstack([on(u, -.01), u[-1:] + [.6, .004]])) - R['trim_F']); R['front'] = biggest(nose_ - unary_union([R[k] for k in ('trim_F', 'head', 'mouth', 'fog', 'slot', 'lip')]))
    shell = R['head'].buffer(-.0055); R['leaf'] = biggest(place(np.vstack([fair(LEAF[:6], 30, 5), fair(LEAF[5:] + LEAF[:1], 30, 4)[1:-1]])) & shell); R['strip'] = biggest(LineString(r.uv(fair(STRIP, 40, 4))).buffer(.0032, cap_style='flat') & shell); R['fog_turn'] = biggest(place(FOG_TURN) & R['fog'].buffer(-.004)); R['fog_lamp'] = biggest(R['fog'].buffer(-.004) - R['fog_turn'].buffer(.003))
    for i, (z0, z1, y0, y1) in enumerate(EYES): R[f'eye{i}'] = biggest(face(front, [(z0, y0), (z1, y0), (z1 - .006, y1), (z0 - .006, y1)], .006) & shell - R['leaf'].buffer(.004) - R['strip'].buffer(.004))
    g = r.uv(dense(bent(LID, LID_ROUND), .008)); g[0] = r.U[:, -1][np.linalg.norm(r.U[:, -1] - g[0], axis=1).argmin()]; lid = R['lidpart'] = biggest(tail_ & Polygon(np.vstack([g[:1] + [0, .4], g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0)); u = np.vstack([flank_r(fair([P1, *SEAM['R'][0]], 40, 4)), r.uv(fair(TAIL_LOW, 30, 3))[1:]]); u[0] = r.U[corner['R'], -1]; R['tail'] = biggest(tail_ & Polygon(np.vstack([u, u[-1:] + [.05, .01], u[-1:] + [.05, .5], u[:1] + [0, .5]])).buffer(0) - lid - R['trim_R'])
    q = dense(bent(SEAM['R'][1], (.045, .05)), .01); q = flank_r(np.vstack([q[q[:, 0] > REAR_END[0][0] + .004], REAR_END[:1]])); R['quarter'] = biggest(tail_ & Polygon(np.vstack([q[:1] + [0, .4], q, q[-1:] + [0, .4]])).buffer(0) - R['tail'] - R['trim_R'] - lid).buffer(2e-4, join_style='mitre')  # what lies behind the last station but belongs to the side
    R['lens'] = biggest(face(back, np.vstack([fair(LENS_IN[:6], 40, 6), fair(LENS_IN[5:], 20, 4)[1:]])) & lid); u = back(np.maximum(dense(bent(BLACK, BLACK_ROUND))[::-1], [.002, 0])); u = u[u[:, 0].argsort()[::-1]]; R['apron'] = biggest(tail_ & below(np.vstack([u[:1] + [.02, 0], u, u[-1:] + [-.3, -.01]])) - R['trim_R']); R['lid'] = biggest(lid - R['lens']); R['rear'] = biggest(tail_ - lid - unary_union([R[k] for k in ('tail', 'quarter', 'apron', 'trim_R')]))
    tip = Polygon(flank_r(dense([*TIP, TIP[0]], .02)[:-1])).buffer(0); tip = R['tip'] = biggest(R['tail'] & Polygon(np.vstack([flank_r(np.array([(3.572, 1.125), (3.553, 1.070), (3.560, .960)])), flank_r(np.array([(3.560, .960)])) + [-.6, -.3], flank_r(np.array([(3.572, 1.125)])) + [-.6, .3]])).buffer(0)); R['tip_mark'] = biggest(soft(Polygon(flank_r(dense([*TIP_MARK, TIP_MARK[0]])[:-1])).buffer(0), .004) & tip.buffer(-.004))
    R['dark_out'] = biggest(face(back, DARK_OUT, .010) & R['tail'].buffer(-1e-5) - tip.buffer(.004)); R['dark_in'] = biggest(face(back, np.vstack([fair(DARK_IN[:5], 30, 5), DARK_IN[5:]]), .003) & R['lens'].buffer(-.0045 * 0 - 1e-5))
    for k, q in (('bar1', BAR_1), ('bar2', BAR_2)): R[k + '_out'], R[k + '_in'] = (biggest(face(back, q, .003) & R[d].buffer(-.004)) for d in ('dark_out', 'dark_in'))
    R['reflector'] = biggest(face(back, REFLECTOR, .003) & R['apron'].buffer(-.002))
    return B, R, edges


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0029, bend=.075, turn=.10, rows='all', cells=(.042, .034)), dict(step=.95, fine=.010, sag=.0155, bend=.20, turn=.32, rows='few'), dict(step=1.2, fine=.015, sag=.030, bend=np.inf, rows='far')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the forms keep their shape"""
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(6) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.2); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.05); many = rows == 'all'; body, band = [], []; round_ = lambda h, by, t: np.stack([HUB[h][0] + (np.interp(np.degrees(t), *TRIM[h].T) + by) * np.cos(t), HUB[h][1] + (np.interp(np.degrees(t), *TRIM[h].T) + by) * np.sin(t)], 1)
    if not many:
        for col, gap in ((6.05, (.40, .30)), (7.2, (.45, .40)), (8, (.45, .40))): body.append((b.U[int(5.5 * S.h):int(18.6 * S.h):4, int(round(S.row(col)))], gap[rows == 'few']))  # from afar the points lie where the skin turns: under the windows and on the shoulder
        for y, gap in ((.62, .38), (.42, .40)): x = np.linspace(.55, 2.35, 60); body.append((flank(np.stack([x, 0 * x + y], 1)), gap))
        z = np.linspace(.03, .62, 30); band += [(front(np.stack([z, 0 * z + y], 1)), .22) for y in ((.66, .54, .44) if rows == 'far' else (.722, .66, .54, .44))] + [(back(np.stack([z, 0 * z + y], 1)), .22) for y in ((1.10, .84, .70, .60) if rows == 'far' else (1.10, LEDGE[0] + .002, LEDGE[1] - .002, .84, .70, .60))]
    if rows == 'few': band += [(q[::-1], .15) for q in under_lip(S)[1:2]]
    if rows == 'far':
        for h in 'FR': t = np.linspace(.35, np.pi - .35, 40); body.append((flank(round_(h, .09, t)), .30))
        return dict(body=body, ring=band)
    for h in 'FR':
        for k in ((.004, .030, .060, .090) if many else (.090,)): t = np.linspace(-.05, np.pi + .05, 70); q = round_(h, k, t); gap = (.05 if k < .01 else .09) if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    if many: z = np.linspace(.03, .70, 30); band += [(back(np.stack([z, 0 * z + y], 1)), .055 if .97 < y < 1.01 else .10) for y in TAIL_ROWS] + [(q[::-1], .06) for q in under_lip(S)] + [(front(np.stack([z, 0 * z + y], 1)), .10) for y in (.72, .70, .67, .63, .56, .48, .42)]
    body += [(b.U[int(s_ * S.h), S.row(0):int(S.row(3.4)):-2], .10 if many else .35) for s_ in ((17.2, 17.6, 18, 18.3, 18.6, 18.85) if many else (18, 18.8))] + [(b.U[int(s_ * S.h), S.row(0):int(S.row(3.0)):-2], .16 if many else .40) for s_ in ((6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16) if many else (7, 9, 11, 13, 15))]  # the edge of the tail; and across the glass of the roof, so that it mirrors the sky without folds
    return dict(body=body, ring=band)


def under_lip(S):
    """lines right under the edge of the tail, where the skin turns down within a few centimetres"""
    r = S.ring; k = (COLUMNS + STATIONS - 2) * S.h; mid = r.P[-1, :, 1]; out = []
    for y in LIP_ROWS: j = int(np.abs(mid - y).argmin()); q = r.U[k:, j]; out.append(q[(r.P[k:, j, 2] < .60) & (r.P[k:, j, 2] > .03)])
    return out


def wider(g, by):
    """a little larger all round, without new points: what lies behind an opening reaches past its edge"""
    return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def across(K, g, by):
    """the strip along the middle of the car as long as the opening g there: the frame round it and the glass in it have other points on that line, and slivers would be left between them"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < 1e-6]; return substring(m, min(at), max(at)).buffer(by, cap_style='flat') if at else Polygon()


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = FAR if level == 2 else RELIEF
    K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, V['rows']); whole, near = level == 2, level == 0; rough = dict(void=8, dark=8, marker=2, glass=1.0, trim=2.5, gloss=1.6 if near else 2.5); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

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
    ring_nose, ring_tail = ('trim_F', 'head', 'mouth', 'fog', 'slot', 'lip', 'front'), ('trim_R', 'tail', 'lens', 'apron', 'lid', 'quarter', 'rear')
    def only(whole, A):
        """areas alone, without the lines and points a difference may leave; along the edge of the skin each reaches a hair over it, so that none is left there again"""
        rim = whole.boundary.buffer(4e-4); return {n: (lambda q: unary_union([q, q.buffer(3e-4, join_style='mitre') & rim]).buffer(0))(unary_union([p for p in getattr(g, 'geoms', [g]) if isinstance(p, Polygon) and p.area > 1e-6])) for n, g in A.items()}
    flat = dict(body=tiled(B['body'], only(B['body'], dict(trim_F=B['trim_F'], trim_R=B['trim_R'], dloF=B['dlo_F'], dloR=B['dlo_R'], dloQ=B['dlo_Q'], back=B['back'], shield=B['shield'], doorF=B['doorF'] - B['dlo_F'], doorR=B['doorR'] - B['dlo_R'], sill=B['sill'], hood=B['hood'], cowl=B['cowl'], glass=B['glass'], lid=B['gate'], fender=B['fender'], side=B['side'], rail=B['rail']))), ring=tiled(R['nose'], only(R['nose'], {k: R[k] for k in ring_nose})) | tiled(R['tail_whole'], only(R['tail_whole'], {k: R[k] for k in ring_tail}))); lines = {}
    metal = dict(body=['hood', 'fender', 'lid', 'doorF', 'doorR', 'side', 'rail'], ring=['front', 'lid', 'quarter', 'rear']); grid = {}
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
    m = S.ring.U[-1]; y_ = S.ring.P[-1, :, 1]; o = np.argsort(y_); rows = LIP_ROWS + TAIL_ROWS if near else (LIP_ROWS[1], 1.10, LEDGE[0] + .002, LEDGE[1] - .002, .84, .70) if level == 1 else (1.10, .84, .70); mids = [np.array([np.interp(y, y_[o], m[o, k]) for k in (0, 1)]) for y in rows]  # the middle of the hatch bends at the same heights as the rest of it, or a crease stands there
    for n in ('lid', 'rear'):
        q = [np.array(p) for p in flat['ring'][n].exterior.coords]; out = []
        for a, c_ in zip(q, q[1:]): out.append(a); w = c_ - a; l = w @ w; t = sorted((p - a) @ w / l for p in mids if l > 1e-8 and np.linalg.norm(p - a - w * np.clip((p - a) @ w / l, 0, 1)) < 1e-4); out += [a + w * v for v in t if .004 < v * l ** .5 < l ** .5 - .004]
        flat['ring'][n] = Polygon(out)
    b, r = flat['body'], flat['ring']; called = dict(rail='side', quarter='side'); thin = V['fine']
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (ring_nose, ring_tail))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', group(r, ['lid', 'quarter', 'rear']), 'rear')
    else:
        for chart, A in flat.items():
            names = metal[chart]; seams = [A[m].boundary & A[n].boundary for i, m in enumerate(names) for n in names[i + 1:]]
            for n, e, k in lines[chart]:  # the lines between the charts: a gap along both bumpers and before the hood
                if n.startswith('seam') or n == 'top F': seams.append(LineString(k))
            if chart == 'body': seams += [A[m].boundary & A[n].boundary for m, n in (('hood', 'cowl'),)]
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            for n in names: cut('paint', chart, A[n], called.get(n, n), seam=seams)
    for h, name in (('F', 'front'), ('R', 'rear')): cut('trim', 'body', b['trim_' + h], 'side', -.005 * near); cut('trim', 'ring', r['trim_' + h], name, -.005 * near)  # it stands out from the metal
    if near: [wall('trim', c, A['trim_' + h], .004, name, top=-.005, stands=True) for h in 'FR' for c, A, name in (('body', b, 'side'), ('ring', r, {'F': 'front', 'R': 'rear'}[h]))]
    cut('trim', 'body', b['sill'], 'side'); cut('trim', 'ring', r['lip'], 'front'); cut('shadow', 'ring', r['apron'], 'rear')
    # ---- glass and what frames it. The roof is one dark pane from the windscreen to the hatch, and the rear window goes on from it: only thin black joints between them
    if whole:
        for n, name in (('dloF', 'side'), ('dloR', 'side'), ('dloQ', 'side'), ('shield', 'shield'), ('back', 'back')): cut('glass', 'body', b[n], name)
        cut('glass', 'body', b['glass'], 'roof')
    else:
        for n, g, P in (('doorF', b['dloF'], ('pane_F',)), ('doorR', b['dloR'], ('pane_R',)), ('side', b['dloQ'], ('pane_Q',))): panes = [B[p].simplify(thin * 2) for p in P]; rubber = (unary_union([p.buffer(SEAL, join_style='mitre') for p in panes]) & g).simplify(thin * 2); cut('gloss', 'body', g - rubber, n); cut('seal', 'body', rubber - unary_union(panes), n); [cut('glass', 'body', p, n, .0025 * near) for p in panes]; [wall('seal', 'body', p, .040, n) for p in panes if near]
        for n, by, name in (('shield', .034, 'shield'), ('glass', .020, 'roof'), ('back', .022, 'back')): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B['glass' if n == 'glass' else n], by).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), name); cut('glass', 'body', clear, name); wall('gloss', 'body', clear, .042, name)
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near)
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    if not whole:
        for h in 'FR': cut('gloss', 'body', B['handle_' + h], 'door' + h, -.0018 if near else -.004, own=thin * .5, size=.018)
        cut('gloss', 'body', B['side_lamp'], 'fender', -.0018 if near else -.004, own=thin * .5, size=.03)
    # ---- the mouth, the slim lamps at the corners and the slit beside each
    out = (0, .003, .006)[level]
    if near:
        cut('void', 'ring', wider(r['mouth'], .008) & nose_, 'front', .060, own=.003); wall('gloss', 'ring', r['mouth'], .060, 'front')
        cut('void', 'ring', wider(r['slot'], .003) & nose_, 'front', .018, own=thin); wall('gloss', 'ring', r['slot'], .018, 'front')
        cut('housing', 'ring', wider(r['fog'], .003) & nose_, 'front', .012, piece='lamp', own=thin); wall('dark', 'ring', r['fog'], .012, 'front', 'lamp'); K.cover('ring', r['fog'].simplify(thin), 'front', .0010, .0040)
    else: cut('void', 'ring', r['mouth'], 'front'); cut('void', 'ring', r['slot'], 'front'); cut('housing', 'ring', r['fog'], 'front', piece='lamp')
    cut('light_fog', 'ring', R['fog_lamp'].buffer(-.004), 'front', .007 if near else -out, piece='lamp', own=thin, size=.014); cut('light_front_L', 'ring', R['fog_turn'], 'front', .007 if near else -out, piece='lamp', own=thin, size=.018)
    # ---- the head lamps
    if near: cut('housing', 'ring', wider(r['head'], .004) & nose_, 'front', .034, piece='lamp', own=.003); wall('dark', 'ring', r['head'], .034, 'front', 'lamp'); K.cover('ring', r['head'].simplify(thin), 'front', .0010, .0045)
    else: cut('housing', 'ring', r['head'], 'front', piece='lamp')
    for role, k, at in [('light_drl', 'leaf', .010), ('light_drl', 'strip', .008)] + [(role, f'eye{i}', .014) for i, role in enumerate(('light_high', 'light_low', 'light_low', 'light_low'))]:
        if whole and k in ('strip', 'eye2', 'eye3'): continue
        cut(role, 'ring', R[k], 'front', at if near else -out, piece='lamp', own=thin * (.6 if near else 1), size=.010 if role == 'light_drl' else None)
        if near: wall('silver' if k[0] == 'e' else 'dark', 'ring', R[k].simplify(thin * .6), at + (.010 if k[0] == 'e' else .015), 'front', 'lamp', top=at, stands=True)
    # ---- behind: one lamp on the body and one on the hatch, a red bow round a dark field with two bright bars
    for base, dark, name in (('tail', 'dark_out', 'side'), ('lens', 'dark_in', 'lid')):
        if whole: cut('light_tail', 'ring', r[base], name, piece='lamp'); cut('housing', 'ring', R[dark], name, -out, piece='lamp', own=thin * .5); [cut(role, 'ring', R[k + dark[4:]], name, -out - .004, piece='lamp', own=thin * .3) for role, k in (('light_rear_L', 'bar1'),)]; continue
        hollow = R[dark].simplify(thin * .5); end = R['tip'].simplify(thin * .5) if base == 'tail' else Polygon(); rim = r[base].boundary.buffer(.0030) & r[base]; cut('gloss', 'ring', rim | (end & r[base]) - R['tip_mark'].simplify(thin * .5), name, piece='lamp') if near else cut('gloss', 'ring', end & r[base], name, piece='lamp')
        cut('light_tail', 'ring', (r[base] - hollow - end - (rim if near else Polygon())) & r[base], name, piece='lamp', size=.022)
        if base == 'tail': cut('marker', 'ring', R['tip_mark'].simplify(thin * .5), name, 0 if near else -out, piece='lamp')
        cut('housing', 'ring', wider(hollow, .002) & r[base] if near else hollow & r[base], name, .010 * near, piece='lamp', own=thin * .5)
        if near: wall('marker', 'ring', hollow & r[base], .010, name, 'lamp')
        for role, k in (('light_rear_L', 'bar1'), ('light_reverse', 'bar2')): cut(role, 'ring', R[k + dark[4:]], name, .004 if near else -out, piece='lamp', own=thin * .4, size=.012)
    cut('marker', 'ring', R['reflector'], 'rear', -.0018 if near else -out, piece='lamp', own=thin * .5, size=.022)
    for p in K.parts:  # what reaches the middle of the car ends there exactly, square to it: a hair more or less shows as a line down the glass and the paint
        on = np.abs(p['P'][:, 2]) < 4e-4
        if on.any(): p['P'], p['N'] = p['P'].copy(), p['N'].copy(); p['P'][on, 2] = 0; p['N'][on, 2] = 0; p['N'][on] = unit(p['N'][on] + 1e-12)
    return K


if __name__ == '__main__':  # python panels.py <picture.png>: the regions as a drawing, to see that they fit together
    import sys
    import shape
    from PIL import Image, ImageDraw
    S = shape.surface(); S.body.relief = S.ring.relief = RELIEF; print(S.look()); B, R, _ = outlines(S); im = Image.new('RGB', (2300, 1900), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4)
    for A, oy, ox, k in ((B, 900, 420, 520), (R, 1560, 60, 600)):
        for n, g in A.items():
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'lidpart'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k - 1150 * (A is R and g.centroid.x > 2.2), oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k - 1150 * (A is R and g.centroid.x > 2.2), oy - q.y * k), n, fill='black')
        for n, g in A.items():
            print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
