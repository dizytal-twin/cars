"""Which line on the skin bounds which panel, and the sheets cut along them for each level (cut.py, made/sheet.py).

Every outline is drawn once and laid on the two charts of the skin. All levels are cut along these same outlines; a coarser one only takes fewer points on them.
The places were read from the maker's photographs: a line of a photograph is laid on the skin through the camera that took it."""
import numpy as np
from shape import COLUMNS, HUB, STATIONS  # first: it knows where made/ is
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from cut import GRID, X, Y, Z, Cut, Kept, View, agreed, along, biggest, cells, chains, curve, mirrored, picked, ring, side_of, straight, tiled
from sheet import Sheets, soft
from surface import smooth, unit

ARCH = .347  # radius of the openings for the wheels
GRIP = {'F': (1.245, .853, .035), 'R': (2.184, .911, .030)}  # the grips of the doors: x, y, how they lean
SEAL = .006  # the rubber round a pane


# ---- small forms the cage is too coarse for: how far the skin stands out
def flare(P, N):
    """round each wheel opening a step stands out from the side; a softer one lies outside it"""
    out = np.zeros(P.shape[:-1])
    for h in 'FR':
        d = P[..., :2] - HUB[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH
        out += (.0075 * smooth((.078 - far) / .024) + .004 * smooth((.135 - far) / .05)) * smooth((far + .08) / .02) * smooth((P[..., 1] - (.22 + .12 * (P[..., 0] > 1.2))) / .14)
    return out * smooth((P[..., 2] - .62) / .10)


def bowls(P, N):
    """what the hand goes into behind each grip"""
    out = np.zeros(P.shape[:-1])
    for x, y, lean in GRIP.values(): u, v = P[..., 0] - x, P[..., 1] - y - (P[..., 0] - x) * lean; out -= .014 * smooth((1 - np.sqrt((u / .070) ** 2 + (v / .036) ** 2)) / .60)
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


FOLD = Crease([(.44, .318), (1.0, .326), (1.6, .340), (1.90, .372), (2.05, .420)], (0, 1), step(-.012, .040, .008), lambda x, y, z: smooth((np.interp(x, [.44, 2.05], [.56, .68]) - y) / .20) * smooth((x - .44) / .22) * smooth((2.06 - x) / .25) * smooth((z - .6) / .1))  # the line low on the doors: over it the side sinks in
BONNET = Crease([(-.47, .505), (-.30, .515), (-.05, .528), (.10, .535)], (0, 2), step(.0035, .070, .022), lambda x, y, z: smooth((y - .74) / .04) * smooth((x + .52) / .12) * smooth((.06 - x) / .42), -1)  # the line on each side of the hood, from the lamp to the windscreen: its middle lies higher
CHIN = Crease([(.48, .418), (.54, .438), (.74, .512)], (2, 1), step(-.009, .045, .010), lambda x, y, z: smooth((-.24 - x) / .14) * smooth((z - .50) / .05) * smooth((y - .235) / .08), -1)  # from under the lamp to the corner of the mouth the bumper folds: below the line it stands further back
SHELF = Crease([(0, .632), (.35, .630), (.60, .628), (.78, .640)], (2, 1), step(-.016, .022, .005), lambda x, y, z: (x > 2.5) * smooth((.73 - z) / .13) * smooth((y - .29) / .26), -1)  # under the ledge of the rear bumper the field of the plate lies deeper
CREASES = [(FOLD, 'flank', .50, 2.02, .20), (BONNET, 'top', -.45, .08, .04), (SHELF, 'back', .002, .68, .10), (CHIN, 'front', .53, .72, .06)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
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


SEAM = {'F': ([(-.170, .826), (-.355, .757)], [(-.355, .757), (-.255, .663), (-.155, .565)]), 'R': ([(2.594, .955), (2.603, .908), (2.632, .843), (2.665, .803), (2.697, .778)], [(2.697, .778), (2.638, .680), (2.565, .520)])}  # along the lamps, then where the bumpers end (x, y)
LAMP_LOW = [(.371, .702), (.573, .704), (.590, .596), (.704, .540)]  # the lower edge of the head lamp as seen from in front (z, y): level from the bar, down, out to its foot; the lens is one piece, straight sides and round corners
LAMP_OUT = [(-.355, .757, .716)]  # and straight up its outer side
LAMP_ROUND = (.045, .050, .022)
BAR_LOW = [(0, .677), (.290, .678), (.371, .702)]  # of the dark bar between the lamps (z, y)
BAR_LINE = [(.001, .736), (.20, .737), (.366, .738), (.366, .729), (.238, .727), (.194, .710), (.001, .708)]  # the bright strip in it
DRL_TOP = [(.375, .742), (.640, .798), (.676, .809), (.656, .846), (.665, .848), (.693, .797), (.640, .785), (.375, .733)]  # the day light: along the upper edge of the lamp and a little up towards its tip; and down its outer side, with a short foot at both ends (z, y)
DRL_SIDE = [(.692, .768), (.664, .762), (.664, .752), (.680, .755), (.679, .576), (.660, .573), (.660, .561), (.691, .565)]
EYES = [(.612, .668, .710, .750), (.604, .664, .650, .692), (.606, .662, .592, .630)]  # the three lamps one above the other (z0, z1, y0, y1)
TURN = [(.403, .728), (.560, .750), (.572, .724), (.517, .717), (.403, .714)]  # the ribs beside them: the indicator
MOUTH = [(0, .589), (.352, .589), (.533, .428), (.538, .295), (.500, .233), (.415, .233), (.360, .250), (0, .250)]
MOUTH_ROUND = (.050, .030, .020, .020, .03, .03)
SILVER = [(0, .538), (.173, .538), (.209, .522), (.433, .520), (.416, .510), (.209, .504), (0, .504)]
FIELD = [(0, .503), (.457, .503), (.530, .434), (.430, .377), (0, .377)]  # the black panel behind the plate
RADAR = [(0, .357), (.077, .357), (.068, .280), (0, .280)]
FOG = [(.449, .424), (.505, .430), (.527, .403), (.527, .268), (.504, .238), (.458, .238), (.429, .268), (.429, .394)]
CORNER = [(.676, .432), (.700, .462), (.711, .448), (.722, .420), (.727, .300), (.710, .274), (.686, .268), (.536, .253), (.536, .279), (.655, .296), (.664, .330)]  # the upright slot at the corner of the bumper and the dark strip from it to the mouth
LIP = [(0, .214), (.50, .216), (.66, .226), (.76, .240)]  # below it the edge of the front bumper is black
DOOR = [(.386, .898), (.373, .842), (.366, .765), (.366, .691), (.377, .601), (.399, .436), (.420, .326), (.443, .284), (.476, .266)], [(.476, .266), (.85, .267), (1.235, .272), (1.55, .283), (1.824, .299)], [(1.824, .299), (1.887, .328), (1.950, .384), (2.035, .483), (2.118, .582), (2.204, .692), (2.277, .801), (2.332, .890), (2.366, .957), (2.386, 1.014), (2.384, 1.050), (2.356, 1.115)], [(2.356, 1.115), (2.306, 1.184), (2.238, 1.264), (2.156, 1.330), (2.073, 1.369), (1.965, 1.386), (1.750, 1.393), (1.493, 1.400), (1.374, 1.397), (1.213, 1.386), (1.106, 1.372), (.993, 1.351), (.879, 1.317), (.764, 1.266), (.652, 1.197), (.591, 1.154), (.411, 1.040)]  # both doors together: front, foot, rear, top (x, y)
CLOSE = [(1.500, 1.45), (1.496, 1.397), (1.470, 1.200), (1.447, 1.016), (1.422, .828), (1.411, .651), (1.411, .495), (1.423, .281), (1.424, .24)]  # the gap between the doors
GLASS_F = [(.275, .933), (.330, .982), (.411, 1.040), (.591, 1.150), (.764, 1.243), (.878, 1.298), (.993, 1.335), (1.106, 1.357), (1.251, 1.371), (1.437, 1.378)], [(1.360, .998), (1.241, .986), (.884, .949), (.556, .917), (.386, .899)], [(.386, .899), (.315, .904), (.275, .933)]  # what is dark on the front door and before it: over the pane from the corner with the mirror on, one arc; under it, nearly straight; the corner
GLASS_R = [(1.548, 1.380), (1.688, 1.374), (1.857, 1.367), (2.039, 1.351), (2.107, 1.326), (2.174, 1.280), (2.255, 1.205), (2.314, 1.136), (2.334, 1.111)], [(2.227, 1.086), (2.021, 1.050), (1.731, 1.025), (1.526, 1.007)]
FLAP = (2.501, .782, .079)  # the flap of the tank, on the left: its middle, its radius
GATE_SIDE = [(2.40, 1.402, .440), (2.412, 1.376, .497), (2.430, 1.355, .517), (2.534, 1.272, .564), (2.626, 1.155, .583), (2.709, 1.062, .600), (2.745, 1.030, .603), (2.80, .982, .605)]  # the gap round the hatch, from the roof down
LID = [(2.800, .979, .604), (2.811, .731, .597), (2.858, .677, .405), (2.869, .679, .002)]  # the hatch: down along the lamp, a slanting corner, level below
TAIL_TOP = [(2.590, 1.005), (2.583, 1.024), (2.590, 1.040), (2.604, 1.048), (2.628, 1.053), (2.699, 1.060), (2.76, 1.062)]  # the part of the tail lamp above its ledge (x, y)
TAIL_LOW = [(2.697, .778, .737), (2.730, .757, .720), (2.768, .742, .690), (2.800, .734, .640), (2.812, .728, .592)]
BAR_REAR = [(0, .951), (.535, .946), (.598, .903)]  # under it the hatch is painted (z, y)
RED_BAR = [(.169, .978), (.233, .972), (.530, .974), (.600, .975), (.600, .958), (.534, .957), (.236, .955), (.202, .960)]
RED_BEND = [(.604, .975), (.671, .975), (.689, .959), (.689, .794), (.672, .776), (.671, .947), (.664, .958), (.604, .958)]
TURN_REAR = [(.612, .940), (.658, .940), (.655, .872), (.612, .885)]
MARK = [(.622, .612), (.692, .607), (.701, .592), (.698, .482), (.676, .452), (.632, .424), (.624, .455)]  # the dark slot at the corner of the rear bumper; a reflector and the reversing light in it
RED_MARK = [(.668, .592), (.693, .590), (.689, .484), (.664, .474)]
WHITE_MARK = [(.628, .535), (.659, .535), (.658, .470), (.632, .440)]
APRON = [(0, .381), (.330, .381), (.355, .397), (.495, .397), (.640, .262), (.70, .24)]


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.05)); back = View(K, r, Z, Y, lambda P: P[..., 0] > 2.55); fine = lambda q, by=.006: r.uv(dense(q, by)); hold = lambda q: b.uv(dense(q, .02))
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, hatch
    shut = top(curve([(-.527, .002), (-.522, .118), (-.505, .260), (-.482, .376), (-.476, .476), (-.478, .60)])); hood_side = np.vstack([top(np.array([(-.078, .7)])) + [[-.7, -.5], [0, 0]], top(fair([(-.076, .690), (-.040, .678), (.003, .657), (.060, .627), (.10, .612)], 30, 4))]); hood_rear = top(curve([(.044, .002), (.046, .2), (.050, .4), (.056, .55), (.066, .66)]))
    low = top(curve([(.150, .002), (.163, .25), (.205, .45), (.262, .58), (.330, .66)])); edge = np.vstack([top(np.array([(.05, .627)])), top(bent([(.12, .640), (.318, .641), (.90, .508), (.98, .500)], (.05, .30)))])
    high = top(curve([(.880, .002), (.884, .2), (.896, .4), (.920, .56)])); rail = top(curve([(.90, .512), (1.0, .505), (1.2, .503), (1.7, .503), (2.2, .503), (2.45, .498)])); gate_top = top(curve([(2.384, .002), (2.388, .2), (2.400, .40), (2.408, .46), (2.42, .52)])); g_side = b.uv(fair(GATE_SIDE, 60, 5))
    B['cap'] = biggest(DB & side_of(shut, ahead)); B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead) - B['cap']); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .022)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(gate_top, ahead) & side_of(rail, up)); B['gate'] = biggest(DB & side_of(gate_top, behind) & side_of(g_side, up, .05))
    glass_top = np.vstack([b.U[15 * S.h, S.row(0):int(S.row(3.1)):-2] + [.004, 0], hold([(2.532, 1.268, .566)])]); bar_top = hold([(2.842, 1.018, .002), (2.838, 1.019, .15), (2.824, 1.022, .293), (2.800, 1.024, .42), (2.770, 1.028, .541), (2.735, 1.035, .61)])
    B['back'] = rounded(b, biggest(B['gate'] & side_of(glass_top, behind) & side_of(bar_top, ahead)), .006); B['bar_R'] = biggest(B['gate'] & side_of(bar_top, behind)); B['back'] = biggest(unary_union([B['back'].buffer(1e-5), *[p for p in getattr(B['gate'] - B['back'] - B['bar_R'], 'geoms', []) if p.centroid.x > 2.62]])); B['tailtop'] = biggest(DB & side_of(flank(fair(TAIL_TOP, 40, 5)), behind, .02) - B['gate'])
    # ---- the side: windows, doors, sill, wheels
    poly = lambda *q: Polygon(flank(np.vstack([fair(a, 40, 6) if len(a) > 2 else dense(a) for a in q]))).buffer(0); dark = biggest(soft(poly(*GLASS_F), .003)); dark_r = soft(poly(*GLASS_R), .010); doors = biggest(soft(poly(*DOOR), .006)); close = flank(fair(CLOSE, 90, 5)); B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind))
    B['dlo_F'], B['dlo_R'] = biggest(dark & B['doorF']), biggest(dark_r & B['doorR']); B['sail'] = biggest(dark - B['doorF'].buffer(2e-4)); inner = lambda g, by: g.buffer(-by); post = flank(np.array([(.584, .88), (.591, 1.20)])); bar = [flank(np.array([(x, 1.0), (x + .016, 1.40)])) for x in (2.066, 2.090)]
    B['pane_F'] = biggest(inner(B['dlo_F'], .010) & side_of(post, behind)); B['pane_R'], B['pane_Q'] = biggest(inner(B['dlo_R'], .010) & side_of(bar[0], ahead)), biggest(inner(B['dlo_R'], .010) & side_of(bar[1], behind))
    belt = flank(curve([(.30, .925), (.60, .945), (1.0, .985), (1.45, 1.025), (2.05, 1.075), (2.40, 1.140)])); B['strip'] = biggest(unary_union([g.buffer(.001) - g.buffer(-.0095) for g in (B['dlo_F'], B['dlo_R'])]).buffer(.0005) & side_of(belt, down)); B['strips'] = {h: biggest((B['dlo_' + h].buffer(.001) - B['dlo_' + h].buffer(-.0095)) & side_of(belt, down) & side_of(flank(np.array([(.56, .8), (.57, 1.1)])), behind)) for h in 'FR'}
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the bumpers end. The same line on both charts
    row = S.row(7); P0, P1 = b.at(b.U[[0, -1], row])[0][:, :2]; seam = {h: np.vstack([fair([P, *SEAM[h][0]], 40, 4), fair(SEAM[h][1], 40, 3)[1:]]) for h, P in (('F', P0), ('R', P1))}; ends = {}
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; tops = ('cap', 'hood', 'cowl', 'shield', 'roof', 'gate', 'tailtop'); rest = lambda names: body - unary_union([B[k] for k in names]); B['sill'] = biggest(body & side_of(flank(curve([(.20, .248), (.476, .260), (1.235, .264), (1.72, .284), (2.2, .300)])), down) - doors)
    pillar = flank(np.array([(.411, 1.045), (.345, 1.020)])); fend = np.vstack([flank(np.vstack([[(.50, .24)], fair(DOOR[0], 40, 6)[::-1]])), flank(np.array([(.411, 1.040)])), hold([(.345, 1.020, .655), (.322, 1.000, .642), (.30, .99, .62)])])
    B['fender'] = biggest(side_of(fend, ahead, .05) & rest((*tops, 'sail', 'doorF')) - B['sill']); B['side'] = biggest(rest((*tops, 'doorF', 'doorR', 'fender', 'sill', 'sail'))); B['body'] = body; B['wheels'] = wheels
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); nose_, tail_ = R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); on = lambda u, by: np.vstack([u[:1] + [by, 0], u]); below = lambda u: Polygon(np.vstack([u, u[-1:] + [0, -.4], u[:1] + [0, -.4]])).buffer(0); above = lambda u: Polygon(np.vstack([u, u[-1:] + [0, .4], u[:1] + [0, .4]])).buffer(0)
    face = lambda view, q, by=0.: soft(Polygon(view(np.maximum(dense([*q, q[0]])[:-1], [-9, -9]))).buffer(0), by)
    half = lambda view, q: Polygon(mirrored(view, r, np.maximum(dense(q), [.002, -9]))).buffer(0)  # from the middle of the car and back to it
    q = r.uv(np.vstack([S.ring.at(front(np.array(LAMP_LOW)))[0], np.array(LAMP_OUT)])); q[-1] = flank_r(np.array(SEAM['F'][0][-1:]))[0]; u = dense(bent(q, LAMP_ROUND)); R['head'] = biggest(Polygon(np.vstack([u, u[-1:] + [.02, .4], u[:1] + [0, .4]])).buffer(0) & nose_); R['bar'] = biggest(nose_ & above(on(front(np.maximum(dense(bent(BAR_LOW, .06)), [.002, 0])), -.01)) - R['head'])
    R['mouth'] = biggest(half(front, bent(MOUTH, MOUTH_ROUND)) & nose_); R['corner_F'] = biggest(face(front, CORNER, .005) & nose_ - R['mouth']); R['lip'] = biggest(nose_ & below((lambda u: np.vstack([u, u[-1:] + [.5, 0]]))(on(front(np.maximum(fair(LIP, 40, 4), [.002, 0])), -.01)))); R['front'] = biggest(nose_ - unary_union([R[k] for k in ('head', 'bar', 'mouth', 'corner_F', 'lip')]))
    inside = R['mouth'].buffer(-.002) | (R['mouth'] & Polygon(front(np.array([(.002, .2), (.06, .2), (.06, .66), (.002, .66)]))).buffer(0)); R['fog'] = biggest(face(front, FOG, .006) & inside); R['fogdeep'] = R['fog'].buffer(-.013, join_style='mitre'); R['fogline'] = LineString(front(np.array([(.482, .392), (.482, .278)]))).buffer(.0036, cap_style='flat')
    R['field'] = biggest(half(front, FIELD) & R['mouth'] - R['fog'].buffer(.004)); R['silver'] = biggest(half(front, SILVER) & R['mouth']); R['radar'] = biggest(half(front, RADAR) & R['mouth']); R['barline'] = biggest(half(front, BAR_LINE) & R['bar'])
    shell = R['head'].buffer(-.0045); R['drl_top'], R['drl_side'], R['turn_F'] = (biggest(face(front, q) & shell) for q in (DRL_TOP, DRL_SIDE, TURN))
    for i, (z0, z1, y0, y1) in enumerate(EYES): R[f'eye{i}'] = biggest(face(front, [(z0, y0), (z1, y0), (z1, y1), (z0, y1)], .006) & shell)
    for i, (z0, z1, y0, y1) in enumerate(EYES):  # each is two lenses one above the other, the upper one larger
        for k, (a, c) in enumerate(((.37, 1.), (0., .29))): v0, v1 = (y0 + (y1 - y0) * v for v in (a, c)); R[f'lens{i}{k}'] = biggest(face(front, [(z0, v0), (z1, v0), (z1, v1), (z0, v1)], .003) & R[f'eye{i}'])
    fins = [Polygon(front(np.array([(z, .708), (z + .010, .708), (z + .036, .765), (z + .026, .765)]))) for z in np.arange(.385, .60, .0215)]; R['ribs'] = [biggest(R['turn_F'] & f.buffer(0)) for f in fins]
    g = dense(bent(r.uv(np.array(LID)), (.012, .070))); lid = tail_ & Polygon(np.vstack([g[:1] + [0, .4], g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0); u = dense(fair(r.uv(np.array(TAIL_LOW)), 40, 4)); R['tail'] = biggest(tail_ & Polygon(np.vstack([u[:1] + [-.03, .02], u, u[-1:] + [.3, 0], u[-1:] + [.3, .5], u[:1] + [-.03, .5]])).buffer(0) - lid); u = on(back(np.maximum(dense(bent(BAR_REAR, .025)), [.002, 0])), .01); R['bar_R'] = biggest(lid & above(np.vstack([u[-1:] + [-.06, 0], u[-1:], u[::-1][1:]]))); R['lid'] = biggest(lid - R['bar_R'])
    R['apron'] = biggest(tail_ & below(on(back(np.maximum(dense(bent(APRON, .02)), [.002, 0])), .01))); R['mark'] = biggest(face(back, MARK, .005) & tail_ - R['apron']); R['rear'] = biggest(tail_ - lid - unary_union([R[k] for k in ('tail', 'apron', 'mark')])); R['lidpart'] = lid
    R['red_bar'] = biggest(face(back, RED_BAR) & R['bar_R'].buffer(-.001)); R['red_bend'], R['turn_R'] = (biggest(face(back, q) & R['tail'].buffer(-.001)) for q in (RED_BEND, TURN_REAR)); R['red_mark'], R['white_mark'] = (biggest(face(back, q) & R['mark'].buffer(-.002)) for q in (RED_MARK, WHITE_MARK)); q = back(dense([(.002, .949), (.150, .949), (.128, .926), (.002, .926)])); R['notch'] = biggest(Polygon(np.vstack([q, q[-1:] + [.02, 0], q[:1] + [.02, 0]])).buffer(0) & R['lid'])
    return B, R, edges


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0029, bend=.075, turn=.10, rows='all', cells=(.037, .029)), dict(step=.95, fine=.012, sag=.016, bend=.20, turn=.32, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='far')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(5.2))); back = View(K, r, Z, Y, lambda P: P[..., 0] > 2.55); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.05); many = rows == 'all'; body, band = [], []
    for col, gap in ((5, (.45, .30)), (6.4, (.50, .40))) if not many else (): line = b.U[int(4.5 * S.h):int(17.5 * S.h):4, int(round(S.row(col)))]; body.append((line, gap[rows == 'few']))  # from afar the points lie where the skin turns: under the windows and on the shoulder
    if not many: x = np.linspace(.45, 1.95, 60); body.append((flank(np.stack([x, 0 * x + .62], 1)), .38))
    if rows == 'far':
        for h in 'FR': t = np.linspace(.35, np.pi - .35, 40); body.append((flank(np.stack([HUB[h][0] + (ARCH + .11) * np.cos(t), HUB[h][1] + (ARCH + .11) * np.sin(t)], 1)), .30))
        return dict(body=body, ring=band)
    for h in 'FR':
        for k in ((.054, .066, .078, .092, .110, .135) if many else (.054, .078, .135)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .060 if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    see = dict(flank=(flank, body), top=(top, body), back=(back, band), front=(front, band))
    for c, view, u0, u1, gap in CREASES:
        see_, into = see[view]; swap = False
        into += [(see_(q), gap if many else max(gap * 2, .20)) for q in c.rows(u0, u1, not many)]
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1.02, .70, .40): t = np.linspace(0, 2 * np.pi, 41); u, v = .070 * k * np.cos(t), .036 * k * np.sin(t); body.append((flank(np.stack([gx + u, gy + v + u * lean], 1)), .03 if k > .5 else .04))
        z = np.linspace(.03, .56, 30); band += [(back(np.stack([z, 0 * z + y], 1)), .13) for y in (.90, .84, .78, .72)]; z = np.linspace(.03, .70, 30); band += [(back(np.stack([z, 0 * z + y], 1)), .09) for y in (.56, .48, .42, .375, .345, .315)]  # the last ones where the bumper turns under
    body += [(b.U[int(s_ * S.h), S.row(0):int(S.row(3.4)):-2], .09 if many else .35) for s_ in ((13.55, 13.8, 13.94, 14, 14.06, 14.25, 14.55, 14.85, 15) if many else (14, 14.9))]  # the edge over the rear window
    return dict(body=body, ring=band)


def wider(g, by):
    """a little larger all round, without new points: what lies behind an opening reaches past its edge"""
    return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def across(K, g, by):
    """the strip along the middle of the car as long as the opening g there: the frame round it and the glass in it have other points on that line, and slivers would be left between them"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < 1e-6]; return substring(m, min(at), max(at)).buffer(by, cap_style='flat') if at else Polygon()


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (flare, FOLD, BONNET, SHELF, CHIN), (flare,))[level]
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
    ring_nose, ring_tail = ('head', 'bar', 'mouth', 'corner_F', 'lip', 'front'), ('tail', 'bar_R', 'mark', 'apron', 'lid', 'rear')
    flat = dict(body=tiled(B['body'], dict(dloF=B['dlo_F'], dloR=B['dlo_R'], sail=B['sail'], back=B['back'], shield=B['shield'], bar_R=B['bar_R'], doorF=B['doorF'] - B['dlo_F'], doorR=B['doorR'] - B['dlo_R'], sill=B['sill'], cap=B['cap'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['gate'], tailtop=B['tailtop'], fender=B['fender'], side=B['side'])), ring=tiled(R['nose'], {k: R[k] for k in ring_nose}) | tiled(R['tail_whole'], {k: R[k] for k in ring_tail})); lines = {}
    metal = dict(body=['cap', 'hood', 'fender', 'roof', 'lid', 'doorF', 'doorR', 'side', 'sill'], ring=['front', 'lid', 'rear']); grid = {}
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
    b, r = flat['body'], flat['ring']; called = dict(sill='side', cap='front'); thin = V['fine']
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (ring_nose, ring_tail))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', group(r, ['lid', 'rear']), 'rear')
    else:
        for chart, A in flat.items():
            names = metal[chart]; seams = [A[m].boundary & A[n].boundary for i, m in enumerate(names) for n in names[i + 1:] if (m, n) != ('side', 'sill')]
            for n, e, k in lines[chart]:  # the lines between the charts: a gap along both bumpers
                if n.startswith('seam'): seams.append(LineString(k))
            if chart == 'body': seams += [A[m].boundary & A[n].boundary for m, n in (('sail', 'doorF'), ('bar_R', 'tailtop'), ('hood', 'cowl'))]
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            for n in names: cut('paint', chart, A[n], called.get(n, n), seam=seams)
    # ---- glass and what frames it
    if whole: cut('glass', 'body', b['dloF'], 'side'); cut('glass', 'body', b['dloR'], 'side'); cut('glass', 'body', b['shield'], 'shield'); cut('glass', 'body', b['back'], 'back')
    else:
        for n, g, P in (('doorF', b['dloF'], ('pane_F',)), ('doorR', b['dloR'], ('pane_R', 'pane_Q'))): panes = [B[p].simplify(thin * 2) for p in P]; rubber = (unary_union([p.buffer(SEAL, join_style='mitre') for p in panes]) & g).simplify(thin * 2); cut('gloss', 'body', g - rubber, n); cut('seal', 'body', rubber - unary_union(panes), n); [cut('glass', 'body', p, n, .005 * near) for p in panes]; [wall('seal', 'body', p, .040, n) for p in panes if near]
        for n, by, name in (('shield', .028, 'shield'), ('back', .030, 'back')): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B[n], by).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), name); cut('glass', 'body', clear, name); wall('gloss', 'body', clear, .042, name)
        for h in 'FR': cut('chrome', 'body', B['strips'][h], 'door' + h, -.0022 if near else -.004, size=.010, own=thin * .8)
    cut('gloss', 'body', b['sail'], 'side')
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near); cut('shadow', 'ring', r['apron'], 'rear'); cut('trim', 'ring', r['lip'], 'front')
    if near: wall('trim', 'body', b['cowl'], .010, 'cowl')
    # ---- the mouth and the slots at the corners of the bumper
    over, rim = (.0010, .0045) if near else (-.006, 0)  # the clear cover of a lamp: with the skin; from afar before all that lies in it
    out = (0, .003, .006)[level]
    if near:
        cut('void', 'ring', wider(r['mouth'], .008) & nose_, 'front', .060, own=.003); wall('void', 'ring', r['mouth'], .060, 'front'); cut('gloss', 'ring', R['field'], 'front', .016, own=thin); wall('gloss', 'ring', R['field'].simplify(thin), .045, 'front', top=.016, stands=True)
        cut('gloss', 'ring', R['fog'] - R['fogdeep'], 'front', .004, own=thin * .5); wall('gloss', 'ring', R['fog'].simplify(thin), .050, 'front', top=.004, stands=True); cut('void', 'ring', R['fogdeep'], 'front', .024, own=thin); wall('void', 'ring', R['fogdeep'], .024, 'front', top=.004)
        cut('gloss', 'ring', wider(r['corner_F'], .003) & nose_, 'front', .014, own=thin); wall('gloss', 'ring', r['corner_F'], .014, 'front')
    else: cut('void', 'ring', r['mouth'], 'front'); cut('gloss', 'ring', r['corner_F'], 'front')
    if level == 1: cut('gloss', 'ring', R['field'], 'front', -.003, own=thin); cut('gloss', 'ring', R['fog'], 'front', -.003, own=thin)
    cut('satin', 'ring', R['silver'], 'front', .002 if near else -.006, own=thin); cut('gloss', 'ring', R['radar'], 'front', .012 if near else -.003, own=thin)
    if near: wall('satin', 'ring', R['silver'].simplify(thin), .040, 'front', top=.002, stands=True); wall('gloss', 'ring', R['radar'].simplify(thin), .045, 'front', top=.012, stands=True)
    cut('light_fog', 'ring', R['fogline'], 'front', .010 if near else -.007, piece='lamp', own=thin, size=.007)
    # ---- the head lamps and the bar between them
    strip = biggest(R['barline'].simplify(thin * .5) & r['bar']); cut('gloss', 'ring', r['bar'] - strip if not whole else r['bar'], 'front'); cut('satin', 'ring', strip, 'front', -.006 if whole else 0)
    if near: cut('housing', 'ring', wider(r['head'], .004) & nose_, 'front', .030, piece='lamp', own=.003); wall('dark', 'ring', r['head'], .030, 'front', 'lamp')
    else: cut('housing', 'ring', r['head'], 'front', piece='lamp')
    if near: K.cover('ring', r['head'].simplify(thin), 'front', over, rim)
    eyes = [(role, f'lens{i}{k}' if near else f'eye{i}', 'front', .013, 1) for i, role in enumerate(('light_low', 'light_low', 'light_high')) for k in range(1 + near)]
    shine = [('light_drl', 'drl_top', 'front', .008, 1), ('light_drl', 'drl_side', 'front', .010, 1)] + eyes
    for role, k, name, at, stands in shine:
        cut(role, 'ring', R[k], name, at if near else -out, piece='lamp', own=thin * (.6 if near else 1), size=.010 if role == 'light_drl' else None)
        if near: wall('silver' if k[0] == 'l' else 'dark', 'ring', R[k].simplify(thin * .6), at + (.008 if k[0] == 'l' else .015), name, 'lamp', top=at, stands=True)
    if near: [cut('light_front_L', 'ring', f, 'front', .016, piece='lamp', own=thin) for f in R['ribs'] if f.area > 1e-5]
    else: cut('light_front_L', 'ring', R['turn_F'], 'front', -out, piece='lamp', own=thin)
    # ---- behind: red glass in the skin itself, with the lights let into it
    cut('marker', 'body', b['tailtop'], 'side', piece='lamp'); cut('marker', 'body', b['bar_R'], 'lid', piece='lamp'); lit = {'tail': ('red_bend', 'turn_R'), 'bar_R': ('red_bar',)}
    for h, name in (('tail', 'side'), ('bar_R', 'lid')):
        if whole: cut('marker', 'ring', r[h], name, piece='lamp')
        else: cut('marker', 'ring', r[h] - unary_union([R[k].simplify(thin) for k in lit[h]]), name, piece='lamp')
        for k in lit[h]: cut('light_rear_L' if k == 'turn_R' else 'light_tail', 'ring', R[k].simplify(thin) if whole else R[k].simplify(thin) & r[h], name, -out if whole else 0, piece='lamp', size=.017)
    # ---- the corners of the rear bumper, and the grip of the hatch
    if near: cut('gloss', 'ring', wider(r['mark'], .003) & tail_, 'rear', .014, own=thin); wall('gloss', 'ring', r['mark'], .014, 'rear')
    else: cut('gloss', 'ring', r['mark'], 'rear')
    for role, k in (('marker', 'red_mark'), ('light_reverse', 'white_mark')): cut(role, 'ring', R[k], 'rear', .006 if near else -out - .002, piece='lamp', own=thin, size=.025)
    if not whole: cut('shadow', 'ring', R['notch'], 'lid', -.0016 if near else -.005, own=thin, size=.05)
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
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'lidpart', 'strips', 'ribs'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k - 1150 * (A is R and g.centroid.x > 2.5), oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k - 1150 * (A is R and g.centroid.x > 2.5), oy - q.y * k), n, fill='black')
        for n, g in A.items():
            if n not in ('strips', 'ribs'): print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
