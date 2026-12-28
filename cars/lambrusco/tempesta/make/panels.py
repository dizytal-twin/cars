"""Which line on the skin bounds which panel, and the sheets cut along them for each level (cut.py, made/sheet.py).

Every outline is drawn once and laid on the two charts of the skin. All levels are cut along these same outlines; a coarser one only takes fewer points on them.
The places were read from photographs of the car: a line of a photograph is laid on the skin through the camera that took it. This car is drawn with straight lines that meet in round corners, so nearly every outline here is a handful of corners and their radii (bent). bent(), dense() and the way build() keeps the panels together come from cars/gauss/y/make/panels.py."""
import numpy as np
from shape import COLUMNS, STATIONS, surface  # first: it knows where made/ is
import shapely
from shapely import set_precision
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
from scipy.spatial import cKDTree
from cut import GRID, X, Y, Z, Cut, Kept, View, agreed, along, biggest, cells, chains, picked, side_of, straight, tiled
from sheet import Sheets, soft
from surface import unit

RELIEF = ()
WELL = {'F': ((0., .335), .366, (-.344, .334)), 'R': ((2.615, .340), .395, (2.236, 3.012))}  # the openings for the wheels: middle, radius, where their sides stand below it (x)

# ---- the outlines: places in space (x, y, z), or seen from the side (x, y), from in front or behind (z, y)
RAIL = ([(.150, .804), (.800, 1.026), (1.180, 1.088), (1.560, 1.080), (1.850, 1.047), (2.232, .893)], [.9, 1.2, 1.4, .30])  # the upper edge of the side windows and of the intake behind them: one line from tip to tip
BELT = ([(2.232, .893), (2.125, .856), (1.900, .876), (1.583, .832), (.445, .732), (.150, .804)], [.010, .20, 1.6, .035])  # their lower edge
POST = [(1.608, .790), (1.445, 1.120)]  # between the pane of the door and the one behind it
SAIL = [(.585, .700), (.660, 1.010)]  # before the pane of the door its opening is filled in with black
QUARTER = [(1.935, .845), (1.785, 1.100)]  # behind that one the opening goes on as an intake
DOOR_FRONT = [(.418, .760), (.400, .660), (.394, .500), (.404, .330), (.422, .198)]
DOOR_LOW = [(.422, .198), (1.505, .2535)]
DOOR_REAR = ([(1.505, .2535), (1.690, .530), (1.766, .742), (1.583, .840)], [.9, .018])
SILL_REAR = ([(1.612, .366), (1.790, .384), (2.170, .296), (2.330, .288)], [.35, .20])  # behind the door the sill ends in this seam, over the intake
SCOOP = ([(1.727, .357), (1.940, .262), (1.828, .226), (1.731, .229), (1.727, .357)], [.006, .010, .008])  # the intake before the rear wheel
ROOF_END = [(1.828, 1.124, .002), (1.838, 1.119, .20), (1.862, 1.105, .37), (1.915, 1.077, .512)]  # where the roof ends and the cover of the engine begins; then out to the windows
ROOF_SIDE = [(1.915, 1.077, .512), (1.850, 1.048, .612)]
DECK = [(1.915, 1.077, .512), (2.130, 1.043, .478), (2.440, .985, .435), (2.720, .931, .408), (2.960, .888, .393), (3.145, .862, .385)]  # the sides of the black field in it
DECK_REAR = [(3.145, .862, .385), (3.166, .866, .20), (3.170, .867, .002)]
LID_SIDE = [(3.145, .862, .385), (3.302, .882, .463)]  # from its corner to the edge of the tail, and down between the lamps
LID_FACE = [(3.302, .882, .463), (3.300, .848, .455), (3.288, .779, .402)]
LID_LOW = [(3.288, .779, .402), (3.292, .782, .20), (3.293, .783, .002)]
NOTCH = [(-.99, .002), (-.99, .118), (-.880, .118), (-.853, .076), (-.853, .002)]  # what the front keeps of the hood behind the badge (x, z)
LAMP_LOW = ([(-.453, .634, .787), (-.603, .553, .754), (-.673, .514, .705), (-.796, .481, .541), (-.785, .533, .472)], [.12, .06, .022])  # the head lamp: its upper edge is the edge of the hood's side
MOUTH = 4, 6  # the opening below the nose lies between this row of the band and its lower edge, as far out as this column: its edges are creases of the cage itself
MESH = [(.300, .322), (.681, .391), (.790, .250), (.745, .204), (.500, .202), (.270, .292)]  # in each of its six-sided halves hangs a mesh (z, y); the blades that part them are pieces of their own (parts.blades)
LAMP_UP = ([(3.292, .832, .425), (3.250, .834, .605), (3.183, .803, .765), (3.098, .703, .866)], [.10, .16])  # the upper edge of the tail lamp under the painted edge of the tail
LAMP_DOWN = [(3.288, .779, .402), (3.256, .764, .576), (3.200, .746, .704), (3.190, .674, .739), (3.098, .690, .866)]  # and its lower one, along the mesh and the bumper
MESH_LOW = ([(0, .702), (.365, .698), (.455, .670), (.585, .672), (.745, .672), (.840, .682)], [.02, .02, .8, .5])  # the upper edge of the bumper (z, y)
APRON = 4  # its lower edge is a line of the cage itself (this row of the band): the crease under which the skin runs out to the black ledge
DEN = ([(0, .452), (.520, .449), (.835, .398), (.880, .335), (.835, .262), (.600, .238), (0, .238)], [.03, .04, .02, .03, .06])  # below the ledge the black part is hollow: the mouths of the exhausts and the plate stand in it (z, y)
HANDLE = [(1.700, .688), (1.689, .704), (1.488, .681), (1.461, .654), (1.464, .637), (1.667, .661)]
GRIP = (1.580, .672)
MARK_F = [(-.330, .500), (-.462, .477), (-.449, .464), (-.334, .470)]  # the side markers (x, y)
MARK_R = [(3.104, .533, .853), (2.990, .488, .943), (2.998, .461, .942), (3.086, .500, .875)]
STRIP = [(-.503, .609, .776), (-.594, .564, .744), (-.662, .523, .708), (-.705, .507, .665), (-.750, .4985, .604), (-.722, .5075, .640), (-.676, .531, .693), (-.605, .572, .730), (-.520, .612, .762)]  # the day light: a long arm along the lower edge of the lamp ...
STEM = [(-.646, .567, .673), (-.662, .559, .663), (-.677, .532, .679), (-.671, .531, .690)]  # ... with a short one standing on it: a Y that lies on its side
ARM = [(-.628, .583, .665), (-.642, .581, .640), (-.690, .552, .625), (-.770, .497, .570), (-.752, .498, .598), (-.686, .543, .646)]  # and the same again nearer to the middle
STEM_2 = [(-.726, .553, .561), (-.735, .549, .548), (-.767, .508, .560), (-.759, .511, .570)]
EYES = [[(-.560, .603, .700), (-.610, .585, .672), (-.628, .562, .690), (-.585, .584, .722)], [(-.670, .573, .610), (-.712, .558, .572), (-.730, .538, .582), (-.690, .560, .618)]]  # the main lamps between them, low and high
RED = [(3.268, .806, .520), (3.228, .797, .655), (3.183, .786, .752), (3.160, .775, .792), (3.112, .712, .842), (3.112, .702, .838), (3.166, .757, .782), (3.190, .768, .745), (3.232, .783, .652), (3.268, .799, .520)]  # the red line of the tail lamp: it bends down at its outer end
FORK = [(3.186, .762, .742), (3.176, .762, .752), (3.140, .706, .800), (3.148, .704, .792)]  # and has a second end: a Y again
TURN = [(3.270, .794, .520), (3.236, .780, .640), (3.196, .765, .728), (3.194, .757, .726), (3.238, .770, .640), (3.272, .785, .520)]
BACKUP = [(3.283, .815, .440), (3.268, .816, .508), (3.270, .803, .508), (3.284, .802, .440)]
STOP = [(0, .858), (.295, .8565), (.297, .846), (0, .8475)]  # the third brake lamp (z, y)


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def bent(q, r, n=9):
    """straight sides through the corners q, each corner rounded: r one radius or one for each inner corner"""
    q = np.asarray(q, float); r = np.broadcast_to(r, len(q) - 2); out = [q[:1]]; room = [np.linalg.norm(b - a) for a, b in zip(q, q[1:])]
    for k, (a, p, c, by) in enumerate(zip(q, q[1:], q[2:], r)):
        u, v = (a - p) / room[k], (c - p) / room[k + 1]; half = np.arccos(np.clip(u @ v, -1, 1)) / 2; d = min(by / np.tan(half), (.49 if k else .95) * room[k], (.49 if k < len(r) - 1 else .95) * room[k + 1]) if half < 1.55 else 0
        t = np.linspace(0, 1, n)[:, None]; w = np.sin(half); A, C = p + u * d, p + v * d; out.append(((1 - t) ** 2 * A + 2 * w * t * (1 - t) * p + t ** 2 * C) / ((1 - t) ** 2 + 2 * w * t * (1 - t) + t ** 2) if d else p[None])
    return np.vstack([*out, q[-1:]])


def curve_(q, n=40):
    """one curve of few controls near the places q"""
    from scipy.interpolate import BSpline
    q = np.asarray(q, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t /= t[-1]; k = min(5, len(q)); p = min(3, k - 1); K = np.r_[[0.] * p, np.linspace(0, 1, k - p + 1), [1.] * p]; B = lambda x: BSpline.design_matrix(np.clip(x, 0, 1 - 1e-12), K, p).toarray()
    w = np.ones(len(q)); w[[0, -1]] = 1e3; c = np.linalg.lstsq(B(t) * w[:, None], q * w[:, None], rcond=None)[0]; return B(np.linspace(0, 1, n)) @ c


def views(S):
    """the skin from the side, from in front and from behind: places in metres -> places on the charts"""
    K = Sheets(S); b, r = S.body, S.ring; row = np.arange(b.P.shape[1])
    return dict(flank=View(K, b, X, Y, lambda P: (row[None] < S.row(3.6)) & (P[..., 2] > .55)), flank_r=View(K, r, X, Y, lambda P: P[..., 2] > .60), front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 2.95), top=View(K, b, X, Z, lambda P: row[None] > S.row(6.6) + 0 * P[..., 0]))


def well(h, by=0., n=81):
    (x, y), r, (x0, x1) = WELL[h]; t = np.radians(np.linspace(-8, 188, n)); q = np.c_[x + (r + by) * np.cos(t), y + (r + by) * np.sin(t)]; return np.vstack([[x1 + by, .02], [x1 + by, y - .15], q, [x0 - by, y - .15], [x0 - by, .02]])


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band; and the lines both charts have"""
    K = Sheets(S); b, r = S.body, S.ring; h = S.h; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB = whole(b); B, R = {}, {}; V = views(S); flank, flank_r, top = V['flank'], V['flank_r'], V['top']
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]; row = S.row(COLUMNS - 1); laid = lambda q, by=.01: b.uv(dense(q, by)); shut = lambda q: Polygon(q).buffer(0)
    holes = {n: unary_union([shut(v(dense(well(k), .02))) for k in 'FR']) for n, v in (('body', flank), ('ring', flank_r))}; body = B['body'] = DB - holes['body']; B['wheels'] = holes['body']
    # ---- on top
    edge = b.U[:4 * h + 1, S.row(3)]; foot = b.U[4 * h, S.row(3):]; pillar = b.U[4 * h, S.row(4):S.row(3) + 1]; before = b.uv(b.P[4 * h, S.row(3):] - [.026, 0, 0]); edge = np.vstack([edge[:1] - (edge[3:4] - edge[:1]) * 5, edge])
    front_top = biggest(body & Polygon(np.vstack([edge, edge[-1:] + [0, 3], edge[:1] + [-.5, 3]])).buffer(0)); B['cowl'] = biggest(front_top & side_of(before, behind)); u = top(dense(NOTCH, .01)); B['notch'] = biggest(front_top & shut(np.vstack([u, [[u[-1][0], 9], [-9, 9], [-9, u[0][1]]]])))
    B['hood'] = biggest(front_top - B['cowl'] - B['notch']); high = b.U[6 * h, S.row(3):]; B['shield'] = biggest(body & Polygon(np.vstack([b.U[4 * h:6 * h + 1, S.row(3)], high[1:], high[-1:] + [0, .3], foot[-1:] + [0, .3], foot[::-1][:-1]])).buffer(0))
    end = np.vstack([laid(curve_(ROOF_END)), laid(ROOF_SIDE)[1:]]); side = laid(curve_(DECK)); mid_ = lambda q: np.vstack([q[:1] + [0, .3], q]) if q[0][1] > q[-1][1] else np.vstack([q, q[-1:] + [0, .3]])
    out = np.vstack([side, laid(LID_SIDE)[1:]]); first = laid(curve_(ROOF_END))[::-1]; lid = B['lid_all'] = biggest(body & Polygon(np.vstack([first[::-1][:1] + [0, .5], first[::-1], out[1:], out[-1:] + [.4, 0], out[-1:] + [.4, 3]])).buffer(0)); B['deck'] = biggest(lid & side_of(laid(curve_(DECK_REAR)), ahead)); B['lid'] = biggest(lid - B['deck'])
    # ---- the side
    rail, belt = flank(dense(bent(*RAIL), .012)), flank(dense(bent(*BELT), .012)); dark = biggest(shut(np.vstack([rail, belt[1:-1]]))); post, quarter = flank(dense(POST, .02)), flank(dense(QUARTER, .02))
    B['dlo_F'] = biggest(dark & side_of(post, ahead)); B['duct'] = biggest(dark & side_of(quarter, behind)); B['dlo_Q'] = biggest(dark - B['dlo_F'] - B['duct']); B['roof'] = biggest(body & Polygon(np.vstack([pillar, foot, [foot[-1] + [0, 1]], end[:1] + [0, 1], end, rail[rail[:, 0] < end[-1][0]][::-1]])).buffer(0) - B['shield'] - dark)
    door = shut(flank(dense(np.vstack([curve_(DOOR_FRONT), DOOR_LOW[1:], bent(*DOOR_REAR)[1:], [(1.50, .93), (.60, .85)]]), .015))); B['doorF'] = biggest(biggest(soft(door, .006)) & body - (dark - B['dlo_F'])) | B['dlo_F']; B['doorF'] = biggest(B['doorF'].buffer(2e-4).buffer(-2e-4))
    rear = bent(*SILL_REAR); low = np.vstack([[(.20, .1865)], DOOR_LOW, bent(*DOOR_REAR)[1:]]); low = low[(low[:, 1] < .366) | (low[:, 0] < 1.5)]; low = np.vstack([low, rear]); q = flank(dense(low, .015)); B['sill'] = biggest(body & Polygon(np.vstack([q, q[-1:] + [0, -1], q[:1] + [0, -1]])).buffer(0) - B['doorF']); B['scoop'] = biggest(shut(flank(dense(bent(*SCOOP), .006))) & B['sill'])
    named = unary_union([B[k] for k in ('hood', 'cowl', 'notch', 'shield', 'deck', 'lid', 'roof', 'dlo_F', 'dlo_Q', 'duct', 'doorF', 'sill')]); rest = (body - named).buffer(-2e-4).buffer(2e-4); some = sorted(rest.geoms, key=lambda g: -g.area)[:2]; B['fender'], B['side'] = sorted(some, key=lambda g: g.centroid.x)
    B['pane_F'] = biggest(dark.buffer(-.008) & B['dlo_F'] & side_of(flank(dense(np.array(POST) - [.020, 0], .02)), ahead) & side_of(flank(dense(SAIL, .02)), behind)); B['pane_Q'] = biggest(dark.buffer(-.008) & side_of(flank(dense(np.array(POST) + [.018, 0], .02)), behind) & side_of(flank(dense(np.array(QUARTER) - [.008, 0], .02)), ahead)); B['handle'] = biggest(soft(shut(flank(dense([*HANDLE, HANDLE[0]])[:-1])), .004))
    # ---- the band round the car: the nose up to the corner where the side begins, and the tail
    cF, cR = (COLUMNS - 1) * h, (COLUMNS + STATIONS - 2) * h; n = int(3.0 * h); part = lambda a, z: Polygon(np.vstack([r.U[a:z + 1, -1], r.U[z, ::-1], r.U[a:z + 1, 0][::-1], r.U[a, :]])).buffer(0); nose_, tail_ = R['nose'], R['tail_all'] = biggest(part(0, cF) - holes['ring']), biggest(part(cR, len(r.U) - 1) - holes['ring'])
    edges = {'top F': (b.U[0, row:], r.U[cF::-1, -1]), 'top R': (b.U[-1, row:], r.U[cR:, -1]), 'seam F': (b.U[0, row:row - n:-1], r.U[cF, row:row - n:-1]), 'seam R': (b.U[-1, row:row - n:-1], r.U[cR, row:row - n:-1])}
    lay = lambda q, by=.008: r.uv(dense(q, by)); half = lambda v, q: v(np.maximum(dense(q, .008), [.002, -9])); mid = {'F': -1, 'R': 1}
    j = len(r.U[0]) - 1 - MOUTH[0] * h; k = MOUTH[1] * h; R['mouth'] = biggest(shut(np.vstack([r.U[:k + 1, j], r.U[k, j - 1::-1], [r.U[k, 0] + [0, -.3], r.U[0, 0] + [-.1, -.3], r.U[0, j] + [-.1, 0]]])) & nose_)
    q = lay(bent(*LAMP_LOW)); R['head'] = biggest(shut(np.vstack([q, q[-1:] + [0, .2], q[:1] + [0, .2]])) & nose_); i = len(r.U[0]) - 1 - 3 * h; R['rim'] = biggest(shut(np.vstack([r.U[:k + 1, i], r.U[k, i:j - 1:-1], r.U[k::-1, j], [r.U[0, j] + [-.1, 0], r.U[0, i] + [-.1, 0]]])) & nose_ - R['mouth']); R['front'] = biggest(nose_ - unary_union([R[k] for k in ('mouth', 'head', 'rim')]))
    face = lay(LID_FACE); q = np.vstack([face, half_(r, LID_LOW)[1:]]); R['lid'] = biggest(tail_ & Polygon(np.vstack([face[:1] + [0, .2], q, q[-1:] + [.2, 0], [q[-1] + [.2, .5]]])).buffer(0)); lu, ld = lay(bent(*LAMP_UP)), lay(LAMP_DOWN); corner = lay([(3.098, .690, .866), (3.080, .681, .894), (3.040, .655, .912)])
    R['tail'] = biggest(soft(shut(np.vstack([lay([LID_FACE[-1], LAMP_UP[0][0]])[:-1], lu, ld[::-1]])), .002) & tail_ - R['lid']); q = half(V['back'], bent(*MESH_LOW))[::-1]; m = shut(np.vstack([q, q[-1:] + [.2, 0], [q[-1] + [.2, .1]], half_(r, LID_LOW)[::-1], lay(LAMP_DOWN[:4])])); R['mesh'] = biggest(m & tail_ - R['lid'] - R['tail'])
    q = r.U[cR:, len(r.U[0]) - 1 - APRON * h]; R['apron'] = biggest(shut(np.vstack([q[:1] - [.2, 0], q, q[-1:] + [.2, 0], [q[-1] + [.2, -.6]], [q[0] + [-.2, -.6]]])) & tail_); q = half(V['back'], bent(*DEN)); R['den'] = biggest(shut(np.vstack([q, q[-1:] + [.2, 0], q[:1] + [.2, 0]])) & R['apron'].buffer(-.004) | shut(np.vstack([q, q[-1:] + [.2, 0], q[:1] + [.2, 0]])) & R['apron'] & side_of(r.U[-1] - [.01, 0], [1, 0])); R['den'] = biggest(R['den'].buffer(1e-4)) & tail_; rest = tail_ - unary_union([R[k] for k in ('lid', 'tail', 'mesh', 'apron')]); over = Polygon(np.vstack([lu, corner[1:], corner[-1:] + [-.05, .4], lu[:1] + [0, .4]])).buffer(0); R['quarter'] = biggest(rest & over); R['rear'] = biggest(rest - R['quarter'])
    piece = lambda q, by=.0: soft(shut(lay([*q, q[0]], .004)[:-1]), by)
    for k, q in dict(strip=STRIP, stem=STEM, arm=ARM, stem2=STEM_2, eye0=EYES[0], eye1=EYES[1]).items(): R[k] = biggest(piece(q, .001) & R['head'].buffer(-.006))
    R['strip'] = biggest((R['strip'] | R['stem']).buffer(.0012).buffer(-.0012)); R['arm'] = biggest((R['arm'] | R['stem2']).buffer(.0012).buffer(-.0012)); shell = R['tail'].buffer(-.004)
    for k, q in dict(red=RED, fork=FORK, turn=TURN, backup=BACKUP).items(): R[k] = biggest(piece(q, .001) & shell)
    R['red'] = biggest(R['red'] | R['fork']); R['turn'] = biggest(R['turn'] - R['red'].buffer(.003)); R['backup'] = biggest(R['backup'] - R['turn'].buffer(.003) - R['red'].buffer(.003))
    R['mark_F'] = biggest(soft(shut(flank_r(dense([*MARK_F, MARK_F[0]])[:-1])), .002) & nose_.buffer(-.002)); R['mark_R'] = biggest(piece(MARK_R, .002) & tail_.buffer(-.002)); q = half(V['back'], STOP); R['stop'] = biggest(shut(np.vstack([q, q[-1:] + [.1, 0], q[:1] + [.1, 0]])) & R['lid'])
    return B, R, edges


def half_(r, q): return r.uv(dense(np.maximum(np.asarray(q, float), [-9, -9, .002]), .01))


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0009, sag=.0026, bend=.075, turn=.10, cells=(.042, .040)), dict(step=.80, fine=.0065, sag=.0120, bend=.18, turn=.30), dict(step=1.2, fine=.015, sag=.034, bend=np.inf)]


def lines_of(S, level):
    """lines the points of the sheets follow, so that the forms keep their shape: the creases of the skin"""
    b, r, h = S.body, S.ring, S.h; cF, cR = (COLUMNS - 1) * h, (COLUMNS + STATIONS - 2) * h; gap = (.11, .30, .42)[level]; body, band = [], []; J = lambda j: int(round(S.row(j))); low = (len(r.U[0]) - 1) // h
    for i0, i1, j in ((0, 4, 2), (5, 14.6, 7), (10, 15, 5)) if level < 2 else ((5, 14.6, 7),): body.append((b.U[int(i0 * h):int(i1 * h), J(j)], gap))
    for k in (2, 3) if level == 2 else (2, 3, 4): body.append((b.U[int(6.2 * h):int(11.5 * h), k * h], gap))  # over and along the sill
    for i in (.35, .7) if level == 0 else (): body.append((b.U[int(i * h), J(3.2):], gap))  # the hood bends down before its lip, evenly
    for i in (14.7,) if level == 0 else (): body.append((b.U[int(i * h), J(7):], gap))  # the lip of the tail turns up before its edge
    for i in (4.5, 5.5, 7, 8, 9, 10) if level == 0 else (): body.append((b.U[int(i * h), J(5.8):J(4.2)], gap))
    for k, on in (((5, 'F'), (2, 'R'), (3, 'R'), (5, 'R'), *(((.5, 'F'), (1, 'F'), (1.5, 'F'), (2.2, 'F'), (3.86, 'R'), (4.14, 'R'), (4.85, 'R'), (5.15, 'R')) if level == 0 else ())) if level < 2 else ((2, 'R'), (5, 'R'))): j = int(round((low - k) * h)); q = r.U[2:cF - 4, j] if on == 'F' else r.U[cR + 4:, j]; band.append((q, gap))
    for k, a, z in ((3, .1, 2.9), (6, 1., 2.9)) if level < 2 else (): band.append((r.U[k * h, int((low - z) * h):int((low - a) * h)], gap))  # the folds of the nose: under the corner of the hood, and round its own corner
    return dict(body=body, ring=band)


def wider(g, by): return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def honeycomb(K, chart, g, deep, size, thick, name, role='slat', squash=.62, clear=0.):
    """a mesh of six-sided holes across an opening: every wire once, a flat strip. size: how wide a hole is, squash: how high it is for that"""
    c = getattr(K.S, chart); x0, y0, x1, y1 = g.bounds; a = size / 2; hh = size * squash; L = []; g_ = g.buffer(-clear); P, N, F = [], [], []; m = 0
    for i in range(int((x1 - x0) / (1.5 * a)) + 3):
        for j in range(int((y1 - y0) / hh) + 3):
            x, y = x0 - a + i * 1.5 * a, y0 - hh + (j + (i % 2) / 2) * hh; q = [(x + a, y), (x + a / 2, y + hh / 2), (x - a / 2, y + hh / 2), (x - a, y)]; L += [LineString(s) for s in zip(q, q[1:])]
    for l in L:
        l = l & g_
        if l.is_empty or l.length < .004 or l.geom_type != 'LineString': continue
        q = np.array(l.coords); d = unit(q[1] - q[0]); w = np.array([-d[1], d[0]]) * thick / 2; u = np.array([q[0] - w, q[1] - w, q[1] + w, q[0] + w]); X_, M = c.at(u); P.append(X_ - M * deep); N.append(M); F.append(np.array([[0, 1, 2], [0, 2, 3]]) + m); m += 4
    if P: K.add(role, np.concatenate(P), np.concatenate(N), np.concatenate(F), name)


SLATS = [((1.930, .492), (2.290, .265), .030, .455), ((2.150, .470), (2.580, .250), .034, .412), ((2.440, .425), (2.890, .245), .036, .385)]  # the three louvres on the cover: where each begins and ends (x, half its width), how high its edge stands, half how wide its foot is there
VENT = [(2.905, -.004), (2.905, .235), (3.045, .362), (3.128, .350), (3.105, .160), (3.100, -.004)]  # behind the last one the cover is open (x, z)


def slats(K, S, level, name='lid'):
    """the louvres: each lies on the cover in front, rises to a sharp edge behind, and drops there into the dark"""
    top = views(S)['top']; n, m = ((5, 5), (3, 4), (2, 3))[level]; b = S.body; field = np.array(DECK); room = lambda x: float(np.interp(x, field[:, 0], field[:, 2])) - .012  # they end inside the black field
    for (x0, w0), (x1, w1), high, foot in SLATS:
        t = np.linspace(0, 1, n); G, M = [], []
        for v in t:
            x = x0 + (x1 - x0) * v; inner = w0 + (w1 - w0) * v; outer = max(inner + .004, min(inner + (foot - w1 + .015) * v + .004, room(x + .085 * v))); z = np.r_[np.linspace(0.002, inner, m - 1), outer]; lift = np.r_[np.full(m - 1, high * v), 0]; q = np.c_[np.r_[np.full(m - 1, x), x + .085 * v], z]; P, N = b.at(top(q)); P = P + N * (lift + .0025)[:, None]; P[0, 2] = 0; G.append(P); M.append(N)
        G, M = np.array(G), np.array(M); a = np.gradient(G, axis=0); c = np.gradient(G, axis=1); N = unit(np.cross(a, c)); N *= np.sign((N * M).sum(-1))[..., None]; N[:, 0, 2] = 0; N = unit(N); k = m - 1; K.grid('louvre', G[:, :k], np.repeat(N[:, :1], k, 1), name); s = unit(np.cross(G[-1, k] - G[-1, k - 1], G[0, k] - G[-1, k])); s *= np.sign(s[1]); K.grid('louvre', G[:, k - 1:], np.tile(s, (n, 2, 1)), name)
        rear = G[-1]; P, N = b.at(b.uv(rear)); down = P - N * .010; down[0, 2] = 0; edge = np.stack([rear, rear - [0, .007, 0]], 1); K.grid('louvre', edge, np.tile([.95, .3, 0], (m, 2, 1)), name); K.grid('void', np.stack([rear - [.004, .007, 0], down - [.030, 0, 0]], 1), np.tile([1., 0, 0], (m, 2, 1)), name)


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, level); whole, near = level == 2, level == 0; rough = dict(void=8, dark=8, marker=2, glass=1.0, trim=2.5, gloss=2., shadow=2.); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

    def cut(role, chart, g, name, depth=0., seam=None, size=None, piece=None, own=0., near_=False):
        """own: this outline belongs to the part alone: it is thinned here; near_: it keeps to the skin as closely as the paint does"""
        if g.is_empty: return
        old, n = (K.sag, K.bend), len(K.parts); K.sag, K.bend = old[0] * (1 if near_ else rough.get(role, 1)), V['bend'] if role == 'paint' or near_ else np.inf; g = g.simplify(own) if own else g
        K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name=name, follow=role == 'paint' or near_, **(dict(seam=seam) if seam is not None else {}), **(dict(size=size) if size else {})); K.sag, K.bend = old
        if piece: K.parts[n:] = [dict(p, piece=piece) for p in K.parts[n:]]

    def wall(role, chart, g, floor, name, piece=None, top=0., stands=False):
        """the sides of a hollow, seen from inside it; stands: the sides of something that stands in a hollow, seen from outside it"""
        n = len(K.parts); K.wall(role, chart, g, top, floor, name); K.parts[n:] = [dict(p, **(dict(N=-p['N'], F=p['F'][:, ::-1]) if stands else {}), **(dict(piece=piece) if piece else {})) for p in K.parts[n:]]

    # ---- the regions that lie in the skin itself, with points they agree on
    def only(whole, A):
        """areas alone, without the lines and points a difference may leave; along the edge of the skin each reaches a hair over it, so that none is left there again"""
        rim, W = whole.boundary.buffer(4e-4), set_precision(whole, GRID); clean = lambda g: next(q for q in (g.buffer(k * 3e-5) for k in (0, 1, -1, 2, -2, 3, -3)) if shapely.intersection(biggest(set_precision(q, GRID)), W, grid_size=GRID).geom_type.endswith('Polygon')); return {n: clean((lambda q: unary_union([q, q.buffer(3e-4, join_style='mitre') & rim]).buffer(0))(unary_union([p for p in getattr(g, 'geoms', [g]) if isinstance(p, Polygon) and p.area > 1e-6]))) for n, g in A.items()}
    pick = lambda A, names: {n: A[n] for n in names}; flat = dict(body=tiled(B['body'], only(B['body'], dict(duct=B['duct'], dloF=B['dlo_F'], dloQ=B['dlo_Q'], shield=B['shield'], deck=B['deck'], doorF=B['doorF'] - B['dlo_F'], scoop=B['scoop'], sill=B['sill'] - B['scoop'], **pick(B, ('notch', 'hood', 'cowl', 'lid', 'roof', 'fender', 'side'))))), ring=tiled(R['nose'], only(R['nose'], pick(R, ('head', 'mouth', 'front', 'rim')))) | tiled(R['tail_all'], only(R['tail_all'], pick(R, ('tail', 'mesh', 'lid', 'apron', 'quarter', 'rear'))))); lines = {}
    metal = dict(body=['notch', 'hood', 'fender', 'lid', 'roof', 'doorF', 'sill', 'side'], ring=['front', 'lid', 'quarter', 'rear'])
    if V.get('cells'):
        for c in (S.body, S.ring): K.features[c.name] += [(q, 'cells') for q in cells(c, [flat[c.name][n] for n in metal[c.name]], V['cells'][c is S.ring], V['sag'])]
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
    b, r = flat['body'], flat['ring']; called = dict(quarter='side', notch='front', sill='side'); thin = V['fine']; nose_ = unary_union([r[k] for k in ('head', 'mouth', 'front', 'rim')]); tail_ = unary_union([r[k] for k in ('tail', 'mesh', 'lid', 'apron', 'quarter', 'rear')])
    if whole:
        cut('paint', 'body', unary_union([b[n] for n in metal['body']]), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', r['rim'], 'front'); [cut('paint', 'ring', p, 'rear') for n in ('quarter', 'rear', 'lid') for p in [r[n]]]
    else:
        for chart, A in flat.items():
            names = metal[chart]; seams = [A[m].boundary & A[n].boundary for i, m in enumerate(names) for n in names[i + 1:]]
            for n, e, k in lines[chart]:  # the lines between the charts: a gap along both bumpers and before the hood, but not where the front runs on into its notch
                if n.startswith('seam') or n == 'top F': c = getattr(S, chart); z = c.at(np.array(k))[0][:, 2]; k = [p for p, w in zip(k, z) if w > .118 or n != 'top F']; seams.append(LineString(k))
            if chart == 'body': seams += [A['hood'].boundary & A['cowl'].boundary]
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4]) - unary_union(middle[chart]).buffer(6e-4)  # never along the middle of the car
            for n in names: cut('paint', chart, A[n], called.get(n, n), seam=seams)
        cut('paint', 'ring', r['rim'], 'front')
    folded(K, S)
    if whole: calm(K, S)
    if near: ridge(K, S)
    # ---- glass and the black round it
    snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B['shield'], .030).simplify(thin) & b['shield']), snap); m = LineString(K.middle(S.body)[0])
    if whole:
        for n, name in (('dloF', 'side'), ('dloQ', 'side'), ('shield', 'shield')): cut('glass', 'body', b[n], name)
        cut('void', 'body', b['duct'], 'side')
    else:
        for n, g, k in (('doorF', b['dloF'], 'pane_F'), ('side', b['dloQ'], 'pane_Q')): p = biggest(B[k].simplify(thin) & g); cut('gloss', 'body', g - p, n); cut('glass', 'body', p, n, .0025 * near); near and wall('seal', 'body', p, .036, n)
        across = m.buffer(thin * 4) & LineString([c for c in clear.exterior.coords if m.distance(Point_(c)) < 1e-5][:2]).buffer(thin * 4, cap_style='flat') if near else Polygon(); cut('gloss', 'body', straight(K, 'body', biggest(b['shield'] - clear - across), snap), 'shield'); cut('glass', 'body', clear, 'shield'); wall('gloss', 'body', clear, .038, 'shield')
        if near: cut('void', 'body', wider(b['duct'], .006), 'side', .085, own=.002); wall('louvre', 'body', b['duct'], .085, 'side')
        else: cut('void', 'body', b['duct'], 'side')
    cut('trim', 'body', b['cowl'], 'cowl', .008 * near)
    if near: wall('trim', 'body', b['cowl'], .008, 'cowl')
    # ---- the cover of the engine: a black field with louvres
    if near: vent = biggest(shut_(S, VENT) & (b['deck'].buffer(-.004) | (b['deck'] & m.buffer(.020)))); cut('shadow', 'body', straight(K, 'body', biggest(b['deck'] - vent), snap), 'lid'); cut('void', 'body', wider(vent, .003), 'lid', .070, own=.002); wall('louvre', 'body', vent, .070, 'lid'); ribs(K, S)
    else: vent = straight(K, 'body', biggest(shut_(S, VENT) & (b['deck'].buffer(-.004) | (b['deck'] & m.buffer(.020)))).simplify(thin), snap); cut('shadow', 'body', straight(K, 'body', biggest(b['deck'] - vent), snap), 'lid'); cut('void', 'body', vent, 'lid')
    slats(K, S, level)
    # ---- the intake before the rear wheel, the handle
    out = (0, .0050, .0110)[level]
    if near: cut('void', 'body', wider(b['scoop'], .004), 'side', .080, own=.002); wall('louvre', 'body', b['scoop'], .080, 'side'); honeycomb(K, 'body', b['scoop'], .030, .040, .0030, 'side')
    else: cut('void', 'body', b['scoop'], 'side')
    if not whole: cut('dark', 'body', B['handle'].buffer(.0035), 'doorF', -.0012 if near else -.003, own=thin * .5, size=.004); cut('paint', 'body', B['handle'], 'doorF', -.0030 if near else -.006, own=thin * .5); near and wall('paint', 'body', B['handle'].simplify(thin * .5), 0, 'doorF', top=-.0030, stands=True)
    # ---- the nose: one deep dark opening with mesh in both mouths, the lamps
    if near:
        n = len(K.parts); wall('dark', 'ring', r['mouth'], .030, 'front'); K.parts[n:] = [dict(q, F=q['F'][q['P'][q['F'], 1].min(1) > .24]) for q in K.parts[n:]]  # the rest of the hollow: parts.hollow
        honeycomb(K, 'ring', biggest(R['mouth'] & Polygon(views(S)['front'](dense([*MESH, MESH[0]], .02))).buffer(0)), .050, .056, .0034, 'front', clear=.002)
        cut('housing', 'ring', wider(r['head'], .004) & nose_, 'front', .036, piece='lamp', own=.002); wall('dark', 'ring', r['head'], .036, 'front', 'lamp'); K.cover('ring', r['head'].simplify(thin), 'front', .0010, .0055)
    else: cut('housing', 'ring', r['head'], 'front', piece='lamp')
    for role, k, at in (('light_drl', 'strip', .009), ('light_drl', 'arm', .009), ('light_low', 'eye0', .018), ('light_high', 'eye1', .018)):
        cut(role, 'ring', R[k], 'front', at if near else -out, piece='lamp', own=thin * (.5 if near else .8), size=.012 if role == 'light_drl' else None)
        if near: wall('silver' if k[0] == 'e' else 'dark', 'ring', R[k].simplify(thin * .5), at + .016, 'front', 'lamp', top=at, stands=True)
    cut('light_front_L', 'ring', R['mark_F'], 'front', -.0018 if near else -out, piece='lamp', own=thin * .5, size=.02)
    # ---- the tail
    den = biggest(R['den'] & r['apron'])
    if near: cut('shadow', 'ring', biggest(r['apron'] - den.simplify(thin)), 'rear', near_=True); cut('void', 'ring', wider(den, .004) & tail_, 'rear', .075, own=.002); wall('louvre', 'ring', den.simplify(thin), .075, 'rear')
    else: cut('shadow', 'ring', biggest(r['apron'] - den.simplify(thin)), 'rear'); cut('void', 'ring', den.simplify(thin), 'rear')
    if near: cut('void', 'ring', wider(r['mesh'], .006) & tail_, 'rear', .070, own=.003); wall('dark', 'ring', r['mesh'], .070, 'rear'); honeycomb(K, 'ring', R['mesh'], .012, .050, .0034, 'rear', clear=.002)
    else: cut('void', 'ring', r['mesh'], 'rear')
    if near: cut('housing', 'ring', wider(r['tail'], .003) & tail_, 'side', .020, piece='lamp', own=.002); wall('dark', 'ring', r['tail'], .020, 'side', 'lamp'); K.cover('ring', r['tail'].simplify(thin), 'side', .0010, .0045)
    else: cut('housing', 'ring', r['tail'], 'side', piece='lamp')
    for role, k in (('light_tail', 'red'), ('light_rear_L', 'turn'), ('light_reverse', 'backup')):
        cut(role, 'ring', R[k], 'side', .008 if near else -out, piece='lamp', own=thin * (.5 if near else .7), size=.012)
        if near: wall('dark', 'ring', R[k].simplify(thin * .5), .020, 'side', 'lamp', top=.008, stands=True)
    cut('marker', 'ring', R['mark_R'], 'rear', -.0018 if near else -out, piece='lamp', own=thin * .5, size=.02); cut('light_stop', 'ring', R['stop'], 'lid', -.0018 if near else -out, piece='lamp', own=thin * .5, size=.010)
    for p in K.parts:  # what reaches the middle of the car ends there exactly, square to it: a hair more or less shows as a line down the glass and the paint
        on = np.abs(p['P'][:, 2]) < 4e-4
        if on.any(): p['P'], p['N'] = p['P'].copy(), p['N'].copy(); p['P'][on, 2] = 0; p['N'][on, 2] = 0; p['N'][on] = unit(p['N'][on] + 1e-12)
    return K


def folded(K, S):
    """along the fold over the openings each of its two faces keeps its own light: a point on it takes the slope a little way into the face it belongs to"""
    r = S.ring; h = S.h; i = len(r.U[0]) - 1 - 3 * h; from_ = cKDTree(r.P[:6 * h + 1, i]); low = r.P[:6 * h + 1, i - h // 2, 1]
    for p in K.parts:
        if p['role'] != 'paint' or p['name'] != 'front': continue
        d, k = from_.query(p['P']); on = d < .004
        if on.any(): up = np.median(p['P'][~on, 1] if (~on).any() else [0]) > .400; N = p['N'].copy(); q = k[on]; own = r.N[np.minimum(q, 6 * h - (4 if up else 8)), i + (6 if up else -6)]; t = np.clip((q - 5 * h) / h, 0, 1)[:, None]; t = t * t * (3 - 2 * t); N[on] = unit(own * (1 - t) + r.N[q, i] * t); p['N'] = N  # the fold dies away over its last column
    # the middle face of the nose: one plain surface of slopes over it, not the slopes of each point
    rows = slice(i + 4, len(r.U[0]) - 4); C = r.P[:3 * h, rows].reshape(-1, 3); M = r.N[:3 * h, rows].reshape(-1, 3); at = cKDTree(r.P[:4 * h, i:].reshape(-1, 3)); wide = len(r.U[0]) - i
    even = lambda P: np.stack([np.ones(len(P)), P[:, 1] - .45, P[:, 2] ** 2, (P[:, 1] - .45) * P[:, 2] ** 2], 1); odd = lambda P: np.stack([P[:, 2], P[:, 2] * (P[:, 1] - .45), P[:, 2] ** 3], 1)
    a, b = np.linalg.lstsq(even(C), M[:, :2], rcond=None)[0], np.linalg.lstsq(odd(C), M[:, 2:], rcond=None)[0]
    for p in K.parts:
        if p['role'] != 'paint' or p['name'] != 'front' or np.median(p['P'][:, 1]) < .400: continue
        d, k = at.query(p['P']); t = np.clip((3 * h - k // wide) / h, 0, 1) * (d < .012); t = (t * t * (3 - 2 * t))[:, None]; p['N'] = unit(p['N'] * (1 - t) + t * unit(np.c_[even(p['P']) @ a, odd(p['P']) @ b]))


def calm(K, S):
    """far away the side takes the mean of the slopes round each point: the fold over the sill is narrower than a triangle there and only made blots"""
    b = S.body; ring = [(x, y) for x in (-.30, -.15, 0, .15, .30) for y in (-.16, -.08, 0, .08, .16)]
    for p in K.parts:
        if p['role'] != 'paint' or p['name'] != 'side': continue
        on = np.abs(p['N'][:, 2]) > .80
        if on.any(): u = b.uv(p['P'][on]); N = p['N'].copy(); lo, hi = b.U[..., 0].min(), b.U[..., 0].max(); N[on] = unit(sum(b.at(np.c_[np.clip(u[:, 0] + x, lo, hi), u[:, 1] + y])[1] for x, y in ring)); p['N'] = N


CREASE = (-.250, -.755), .010, .0065  # from where to where along the car the creases stand on the hood, half how wide, how high


def ridge(K, S):
    """the two creases of the hood: a low sharp ridge along the line of the cage where its faces meet, sunk into the skin at its sides and running out at both ends"""
    b = S.body; h = S.h; j = S.row(2); (x1, x0), wide, high = CREASE; q = b.P[:5 * h, j]; m = np.linspace(x0, x1, 15); q = np.stack([np.interp(m, q[:, 0], q[:, k]) for k in range(3)], 1); u = b.uv(q); P, N = b.at(u); t = unit(np.gradient(P, axis=0)); a = unit(np.cross(N, t)); a *= np.sign(a[:, 2:]); e = np.minimum(1, np.minimum(np.arange(15), np.arange(15)[::-1]) / 3); w = wide * (.35 + .65 * e)[:, None]; top = P + N * (high * e - .0004 * (e == 0))[:, None]
    for s in (1, -1): side = P + a * w * s - N * .0008; G = np.stack([top, side], 1); n = unit(np.cross(side - top, t)); n *= np.sign((n * N).sum(1))[:, None]; K.grid('paint', G, np.stack([n, unit(n * .35 + N * .65)], 1), 'hood')


def Point_(c):
    from shapely.geometry import Point
    return Point(c)


def shut_(S, q): u = views(S)['top'](dense(np.maximum(q, [-9, .002]), .01)); u[[0, -1], 1] += .1; return Polygon(u).buffer(0)


def ribs(K, S):
    """the ribbed cover seen through the opening behind the louvres"""
    top = views(S)['top']
    for z in (.055, .125, .195): P, N = S.body.at(top(np.array([(2.92, z), (3.09, z), (3.09, z + .028), (2.92, z + .028)]))); K.add('louvre', P - N * .050, N, np.array([[0, 1, 2], [0, 2, 3]]), 'lid')


if __name__ == '__main__':  # python panels.py <picture.png>: the regions as a drawing, to see that they fit together
    import sys
    from PIL import Image, ImageDraw
    S = surface(); print(S.look()); B, R, _ = outlines(S); im = Image.new('RGB', (2300, 1900), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4)
    for A, oy, ox, k in ((B, 900, 520, 480), (R, 1560, 60, 700)):
        far = max(g.bounds[2] for g in A.values()); wrap = lambda g: (far - 1.6) * k if A is R and g.centroid.x > 2.2 else 0
        for n, g in A.items():
            if n in ('body', 'wheels', 'nose', 'tail_all', 'lid_all'): continue
            col = tuple(rng.integers(90, 235, 3).tolist()); w = wrap(g) - 1300 * (wrap(g) > 0)
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k - w, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k - w, oy - q.y * k), n, fill='black')
        for n, g in A.items(): print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
