"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places in space seen from one side (from above, from the side, from in front, from behind, and along the way a lamp looks), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them. The places are written as they were read off the drawing; r_ brings them to the data sheet as shape.real does."""
import numpy as np
from scipy.spatial import cKDTree
from shape import COLUMNS, HUB, STATIONS, WHEELBASE  # first: it knows where made/ is
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, soft
from surface import smooth, unit
from wheels import sheet
from cut import GRID, Cut, Kept, View, X, Y, Z, agreed, along, biggest, chains, curve, mirrored, picked, ring, side_of, straight, tiled

ARCH = .399                                              # radius of the openings for the wheels
AT = {'F': (HUB['F'][0] + .008, HUB['F'][1] - .001), 'R': (HUB['R'][0] + .0035, HUB['R'][1] - .001)}  # their middles


# ---- from the drawing to the car: x, y, z one by one
def rx(x): x = np.asarray(x, float); return np.where(x > WHEELBASE, WHEELBASE + (x - WHEELBASE) * 1.140 / 1.060, x)
def ry(y): return np.asarray(y, float) + .015
def rz(z): return np.asarray(z, float) * .9625 / .950
def xy(q): q = np.asarray(q, float); return np.stack([rx(q[:, 0]), ry(q[:, 1])], 1)
def xz(q): q = np.asarray(q, float); return np.stack([rx(q[:, 0]), rz(q[:, 1])], 1)
def zy(q): q = np.asarray(q, float); return np.stack([rz(q[:, 0]), ry(q[:, 1])], 1)


def smoothed(u, n):
    """a smooth line that runs near places on the paper"""
    from scipy.interpolate import splev, splprep
    t, _ = splprep(u.T, s=len(u) * .003 ** 2, k=3); return np.stack(splev(np.linspace(0, 1, n), t), 1)


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """a rounded lip round each wheel opening"""
    out = np.zeros(P.shape[:-1])
    for h in 'FR':
        d = P[..., :2] - AT[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH
        out += .007 * smooth((.085 - far) / .060) * smooth((far + .08) / .02) * smooth((P[..., 1] - .26) / .10)
    return out * smooth((P[..., 2] - .70) / .10)


FOLD = xz([(-.70, .113), (-.40, .150), (-.10, .178), (.20, .197), (.45, .207)])  # the two folds on the hood, from the front edge to the windscreen


def dome(P, N):
    """between the two folds of the hood the metal lies higher: a flat field, a steep face 18 mm wide, and a soft foot"""
    z = np.interp(P[..., 0], *FOLD.T); t = np.abs(P[..., 2]) - z
    return .0095 * np.where(t > 0, np.where(t < .018, 1 - .80 * t / .018, .20 * np.exp(-np.maximum(t - .018, 0) / .016)), 1 - .35 * (1 - np.clip(P[..., 2] / z, -1, 1) ** 2)) * smooth((P[..., 0] + .72) / .16) * smooth((.48 - P[..., 0]) / .06) * smooth((P[..., 1] - .72) / .03)


HOLLOW = xy([(.45, .330), (.70, .362), (1.0, .400), (1.5, .436), (1.9, .446), (2.2, .438), (2.55, .405)])  # low on the doors the side draws in and comes out again to the bright strip: the line where it does


def waist(P, N):
    y = np.interp(P[..., 0], *HOLLOW.T); d = P[..., 1] - y
    return (-.013 * np.exp(-np.where(d > 0, d / .13, d / .055) ** 2) + .004 * smooth(-d / .10)) * smooth((P[..., 0] - .42) / .22) * smooth((2.60 - P[..., 0]) / .22) * smooth((P[..., 2] - .7) / .1)


BROW = zy([(0, .327), (.15, .366), (.30, .420), (.42, .452), (.585, .4685), (.69, .477), (.79, .477), (.90, .470)])  # from this line down the bumper turns in towards the lower opening
MOUTH = zy([(0, .309), (.133, .328), (.300, .362), (.447, .392), (.578, .415), (.688, .429), (.79, .437), (.90, .438)])  # its upper edge
SILL = zy([(0, .2785), (.337, .277), (.490, .276), (.648, .275), (.758, .277), (.90, .282)])                    # and its lower one


OUTER = zy([(.862, .2815), (.870, .295), (.867, .313), (.855, .361), (.843, .404), (.832, .427), (.818, .450), (.806, .480)])  # and its outer end, from below


def brow(P, N):
    z, y = np.abs(P[..., 2]), P[..., 1]; a, b = np.interp(z, *BROW.T), np.interp(z, *MOUTH.T); end = np.interp(y, OUTER[:, 1], OUTER[:, 0]); t = smooth((z - end + .030) / .035)
    return -.024 * smooth((a - y) / (a - b)) ** .8 * smooth((y - np.interp(z, *SILL.T)) / (.012 + .060 * t)) * (1 - .45 * t) * smooth((end + .034 - z) / .034) * (P[..., 0] < -.2)


SHELF = zy([(0, .668), (.40, .668), (.587, .672), (.66, .680), (.76, .700)])


def step(P, N):
    """the shelf of the rear bumper under the edge of the boot lid"""
    z, y = np.abs(P[..., 2]), P[..., 1]; line = np.interp(z, *SHELF.T)
    return (.010 * smooth((line + .008 - y) / .034) * smooth((y - line + .11) / .10)) * smooth((rz(.80) - z) / .10) * (P[..., 0] > 3.2)


GRIPS = dict(doorF=(1.624, .8365, .076), doorR=(2.654, .843, .077))  # where the grips of the doors lie: x, y, how they lean


def bowl(P, N):
    """what the hand goes into behind the grips"""
    out = 0
    for x, y, lean in GRIPS.values(): u, v = P[..., 0] - x, P[..., 1] - y - (P[..., 0] - x) * lean; out = out - .012 * smooth((1 - np.sqrt((u / .075) ** 2 + (v / .040) ** 2)) / .55)
    return out * smooth((P[..., 2] - .7) / .1)


RELIEF = (flare, dome, waist, brow, step, bowl)
RELIEFS = RELIEF, RELIEF[:5], ()  # for each level: also what stands behind or on the panels must be made with it (make.py)


# ---- the lamps, each drawn as it is seen along the way it looks: s across that view, y up
TURN = dict(head=.80, tail=.45)  # how far that way is turned outwards from straight ahead or straight back (radians)
seen = lambda x, z, t, back: -x * np.sin(t) + z * np.cos(t) if back else x * np.sin(t) + z * np.cos(t)
def corners(kind, q):
    """four corners as (x, y, z) of the drawing -> (s, y)"""
    q = np.asarray(q, float); return np.stack([seen(rx(q[:, 0]), rz(q[:, 2]), TURN[kind], kind == 'tail'), ry(q[:, 1])], 1)


# inner end below, inner end above, outer end above, outer end below
LAMPS = dict(headU=('head', [(-.6575, .647, .605), (-.628, .708, .628), (-.2655, .7295, .923), (-.341, .6665, .912)]), headL=('head', [(-.6995, .558, .5755), (-.674, .618, .590), (-.375, .638, .917), (-.443, .573, .904)]),
             tailU=('tail', [(3.940, .813, .389), (3.948, .865, .358), (3.590, .860, .851), (3.627, .806, .842)]), tailL=('tail', [(3.951, .736, .441), (3.9405, .788, .405), (3.640, .786, .840), (3.697, .731, .833)]))


def lamp(name):
    kind, q = LAMPS[name]; q = corners(kind, q); return Polygon(q).buffer(-.008, quad_segs=3).buffer(.008, quad_segs=3)


def across(q, u, v):
    """a place in the four corners: u from the inner end outwards, v upwards"""
    a, b, c, d = q; u, v = np.asarray(u, float)[..., None], np.asarray(v, float)[..., None]; return (a * (1 - v) + b * v) * (1 - u) + (d * (1 - v) + c * v) * u


def inside_of(name):
    """what lies behind the cover of a lamp, on the paper of its view: { piece: region }"""
    kind, q = LAMPS[name]; q = corners(kind, q); o = lamp(name); out = {}; box = lambda u0, u1, v0, v1: Polygon(across(q, np.array([u0, u0, u1, u1]), np.array([v0, v1, v1, v0]))); up = 1 if name[-1] == 'U' else -1
    if kind == 'head':  # a line of light along one long side, thin at both ends; in the dark field beside it two eyes, each in a thin bright frame
        edge = across(q, np.array([-.2, -.2, 1.2, 1.2]), np.array([-.5, 1.5, 1.5, -.5])); slab = Polygon(edge); room = o.buffer(-.0055); core = o.buffer(-.0098, join_style='mitre') & box(-.5, 1.5, *((.31, 2) if up > 0 else (-1, .69))); core = unary_union([core, shapely.affinity.translate(core, 0, up * .012)]).convex_hull; out['day'] = biggest((room - (core & slab)).buffer(-.0004).buffer(.0004))
        eyes, v = (((.215, .345), (.59, .72)), (.38, .78)) if up > 0 else (((.18, .35), (.53, .70)), (.14, .56)); cups = ((.16, .40), (.535, .745)) if up > 0 else ((.105, .425), (.445, .785))
        for k, (e, c) in enumerate(zip(eyes, cups)): out[f'eye{k}'] = box(*e, *v); out[f'cup{k}'] = box(*c, v[0] - .06, v[1] + .06)
    else:  # a field of red with a loop of light in it that ends before the corner of the car, and a clear strip along the side that faces the other lamp
        lo, hi = ((.36, .93) if up > 0 else (.07, .64)); clear = ((.09, .29) if up > 0 else (.71, .91)); out['field'] = box(.010, .992, lo, hi); out['strip'] = box(.014, .988, *clear); a, b = (.855, .78) if up > 0 else (.78, .855)
        out['loop'] = Polygon(across(q, np.array([.018, .018, b, a]), np.array([lo, hi, hi, lo])))
    return out


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band; and the lines the two charts share"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); front = View(K, r, Z, Y, lambda P: P[..., 0] < .2); back = View(K, r, Z, Y, lambda P: P[..., 0] > 2.8)
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]; T = lambda q, n=60: top(curve(xz(q), n)); F = lambda q, n=60: flank(curve(xy(q), n)); through = lambda q, n=90: smoothed(b.uv(np.stack([rx(np.array(q)[:, 0]), ry(np.array(q)[:, 1]), rz(np.array(q)[:, 2])], 1)), n); shut = lambda view, q: Polygon(view(np.array(Polygon(q).segmentize(.02).exterior.coords)[:-1])).buffer(0)
    # ---- on top: hood, cowl, windscreen, roof, rear window, boot lid
    hood_side = through([(-.619, .709, .628), (-.604, .723, .634), (-.578, .747, .6465), (-.532, .769, .662), (-.477, .791, .679), (-.4056, .812, .697), (-.322, .833, .716), (-.219, .854, .734), (-.128, .868, .747), (0, .886, .768), (.111, .8985, .785), (.249, .912, .806), (.386, .923, .826), (.522, .931, .838), (.580, .934, .834), (.613, .937, .822), (.640, .958, .800), (.665, .985, .765)]); hood_side = np.vstack([hood_side[:1] - (hood_side[3] - hood_side[0]) * 3, hood_side])
    hood_rear = T([(.500, .002), (.505, .15), (.527, .30), (.562, .50), (.598, .65), (.632, .745), (.655, .80)])
    low = T([(.546, .002), (.550, .15), (.572, .30), (.604, .50), (.634, .65), (.660, .74), (.68, .79)]); high = T([(1.312, .002), (1.314, .15), (1.322, .35), (1.334, .50), (1.352, .62)]); edge = T([(.58, .773), (.70, .752), (.80, .732), (1.0, .686), (1.25, .627), (1.38, .597), (1.48, .572)])
    rail = T([(1.28, .622), (1.36, .600), (1.50, .558), (1.65, .540), (1.85, .528), (2.20, .521), (2.60, .520), (2.93, .520)]); roof_end = T([(2.870, .002), (2.870, .2), (2.868, .40), (2.866, .62)])
    B['hood'] = DB & side_of(hood_side, up) & side_of(hood_rear, ahead); B['cowl'] = DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)
    def rounded(g, by): w, d = K.over(b, g); return biggest(soft(w, by) & d)
    B['shield'] = rounded(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1), .020); B['roof'] = biggest(DB & side_of(high, behind) & side_of(roof_end, ahead) & side_of(rail, up))
    pane = [T(q) for q in ([(2.83, .553), (2.90, .563), (3.00, .574), (3.20, .588), (3.48, .604), (3.58, .608)], [(3.575, .002), (3.572, .15), (3.558, .30), (3.530, .50), (3.488, .612)])]
    B['back'] = rounded(DB & side_of(roof_end, behind) & side_of(pane[0], up) & side_of(pane[1], ahead), .030)
    B['lid'] = biggest(DB & side_of(pane[1], behind) & side_of(T([(3.38, .575), (3.462, .602), (3.484, .620), (3.529, .643), (3.574, .660), (3.62, .6675), (3.66, .667), (3.72, .661), (3.79, .651), (3.86, .637), (3.90, .626), (3.95, .610), (4.03, .590)]), up))
    # ---- the side: windows, doors, wheels
    lowest = [(.857, .970), (.991, .976), (1.193, .981), (1.328, .986), (1.513, .993), (1.664, .996), (1.853, .999), (2.135, 1.006), (2.337, 1.013), (2.540, 1.023), (2.675, 1.031), (2.844, 1.036), (2.946, 1.042), (2.998, 1.049), (3.046, 1.066), (3.111, 1.097), (3.170, 1.131)]; highest = [(3.169, 1.156), (3.132, 1.176), (3.054, 1.212), (2.957, 1.248), (2.821, 1.286), (2.686, 1.317), (2.515, 1.346), (2.345, 1.368), (2.209, 1.379), (2.073, 1.387), (1.93, 1.388), (1.731, 1.379), (1.629, 1.366), (1.527, 1.347), (1.391, 1.310), (1.256, 1.255), (1.122, 1.187), (.989, 1.108), (.923, 1.066), (.856, 1.023), (.806, .991)]
    B['dlo'] = soft(Polygon(flank(np.vstack([curve(xy(lowest), 90), curve(xy(highest), 90)]))).buffer(0), .010); B['clear'] = B['dlo'].buffer(-.017)
    front_gap = F([(.727, .205), (.723, .255), (.708, .288), (.694, .395), (.682, .529), (.676, .663), (.678, .763), (.685, .830), (.700, .880), (.722, .914), (.737, .930), (.770, .966), (.83, 1.030)]); mid_gap = F([(1.818, .25), (1.8155, .289), (1.8085, .326), (1.8045, .459), (1.8015, .56), (1.794, .66), (1.796, .761), (1.802, .821), (1.8165, .887), (1.8355, .944), (1.852, .995), (1.873, 1.079), (1.901, 1.198), (1.939, 1.378), (1.955, 1.45)])
    rear_gap = F([(2.850, .62), (2.865, .702), (2.884, .775), (2.901, .850), (2.911, .893), (2.905, .939), (2.883, .986), (2.857, 1.027), (2.841, 1.044), (2.748, 1.197), (2.684, 1.301), (2.672, 1.325), (2.605, 1.44)]); inner = lambda line, d: side_of(line + [d, 0], ahead if d < 0 else behind)
    glass = lambda *q: soft(Polygon(flank(np.array(Polygon(xy(q)).segmentize(.03).exterior.coords)[:-1])).buffer(0), .012); B['pane_F'] = biggest(B['clear'] & side_of(F([(1.082, .95), (1.078, 1.02), (1.070, 1.10), (1.058, 1.22)]), behind) & side_of(F([(1.716, .95), (1.738, 1.009), (1.868, 1.353), (1.893, 1.42)]), ahead))
    B['pane_R'] = biggest(B['clear'] & side_of(F([(1.952, .95), (1.960, 1.005), (2.001, 1.360), (2.006, 1.42)]), behind) & side_of(F([(2.660, .95), (2.665, 1.037), (2.683, 1.197), (2.620, 1.315), (2.56, 1.42)]), ahead)); B['pane_Q'] = biggest(B['clear'] & glass((2.762, 1.240), (2.886, 1.236), (3.066, 1.152), (3.046, 1.126), (2.965, 1.082), (2.874, 1.074)))
    foot = F([(.25, .2525), (.42, .2535), (.723, .255), (1.128, .265), (1.463, .276), (1.8, .289), (2.165, .307), (2.615, .328), (2.8, .337)]); strip_top = F([(.25, .281), (.423, .284), (.707, .290), (1.128, .301), (1.463, .313), (1.8, .3245), (1.998, .334), (2.332, .352), (2.615, .368), (2.8, .378)]); closed = biggest(side_of(foot, up) - side_of(F([(.55, 1.012), (1.2, 1.018), (2.0, 1.032), (3.1, 1.055)]), up)) | B['dlo'].buffer(.004)
    B['doorF'] = soft(biggest(DB & closed & side_of(front_gap, behind) & side_of(mid_gap, ahead)), .004); B['doorR'] = soft(biggest(DB & closed & side_of(mid_gap, behind) & side_of(rear_gap, ahead)), .004)
    turn = np.linspace(-.04, np.pi + .04, 80); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([AT[h][0] + ARCH * np.cos(turn), AT[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    B['strip'] = biggest((side_of(foot + [0, .002], up) & side_of(strip_top, down) & side_of(F([(.36, .1), (.36, .6)]), behind) & side_of(F([(2.70, .1), (2.70, .6)]), ahead)) - wheels)
    # where the bumpers end: from the outer end of the upper lamp to the opening for the wheel. The same line on both charts
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {'F': curve([P0, (-.300, .7490), (-.264, .7465), (-.235, .7335), (-.205, .7190), (-.178, .7045), (-.130, .675)]), 'R': curve([P1, (3.72, .893), (3.655, .8805), (3.620, .861), (3.5425, .810), (3.420, .734), (3.275, .647), (3.20, .598)])}; ends = {}
    for h, s in (('F', -1), ('R', 1)): q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([b.U[0 if s < 0 else -1, S.row(7)], q, [q[-1] + [0, -.8], [q[-1][0] + s * 2, -2], [q[-1][0] + s * 2, b.U[0 if s < 0 else -1, S.row(7)][1]]]])).buffer(0)
    edges = {'top F': (b.U[0, S.row(7):], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, S.row(7):], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, S.row(7) if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; taken = unary_union([B[k] for k in ('hood', 'cowl', 'shield', 'roof', 'back', 'lid', 'doorF', 'doorR', 'dlo')])
    B['sill'] = biggest(body & side_of(foot, down)); above = np.vstack([front_gap[b.at(front_gap)[0][:, 1] < ry(.975)], T([(.752, .811), (.72, .800), (.690, .786), (.668, .773), (.645, .757)], 20)]); B['fender'] = biggest((side_of(above, ahead, .3) & body) - taken - B['sill']); B['side'] = biggest(body - taken - B['fender'] - B['sill'])
    leaf = lambda q, by=.003: soft(Polygon(flank(np.array(Polygon(xy(q)).segmentize(.03).exterior.coords)[:-1])).buffer(0), by)  # the vents: a bright line and a slot with a lamp in it, joined in front by a dark plate; between them the metal of the wing
    B['flap'] = biggest(Polygon(F([(3.085, 1.021), (3.133, 1.026), (3.180, 1.020), (3.216, 1.002), (3.232, .972), (3.237, .941), (3.225, .917), (3.191, .904), (3.150, .901), (3.113, .901), (3.070, .905), (3.037, .918), (3.021, .940), (3.017, .965), (3.028, .993), (3.050, 1.013), (3.085, 1.021)], 60)).buffer(0))
    B['slots'] = [leaf([(.278, .7225), (.629, .732), (.636, .730), (.636, .715), (.629, .713), (.330, .701), (.307, .702)], .004), leaf([(.341, .671), (.350, .678), (.629, .682), (.636, .680), (.636, .665), (.629, .663), (.360, .655)], .004)]; B['noses'] = [leaf([(.234, .7535), (.326, .753), (.341, .7235), (.278, .7215)]), leaf([(.360, .6565), (.430, .6585), (.451, .632), (.394, .630)])]
    B['lines'] = [leaf([(.234, .753), (.280, .7595), (.633, .7685), (.633, .763), (.300, .753)], .0015), leaf([(.394, .6315), (.632, .634), (.632, .6275), (.403, .6235)], .0015)]; B['rays'] = [g.buffer(-.0052) for g in B['slots']]
    B['doorR'] = biggest(B['doorR'] - wheels); B['doorF'] = biggest(B['doorF'] - wheels)
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); nose, tail = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes)
    look = {k: View(K, r, [(1 if k == 'head' else -1) * np.sin(t), 0, np.cos(t)], Y, (lambda P: (P[..., 0] < .1) & (P[..., 2] > .3)) if k == 'head' else (lambda P: (P[..., 0] > 3.2) & (P[..., 2] > .15))) for k, t in TURN.items()}
    lay = lambda kind, g: Polygon(look[kind](np.array(g.segmentize(.02).exterior.coords)[:-1]), [look[kind](np.array(i.coords)[:-1]) for i in g.interiors]).buffer(0)
    R['inner'] = {}
    for n in LAMPS: kind = LAMPS[n][0]; R[n] = lay(kind, lamp(n)); R['inner'][n] = {k: lay(kind, g) for k, g in inside_of(n).items()}
    half = lambda view, q, n=90: Polygon(mirrored(view, r, curve(zy(q), n))).buffer(0)
    shield = np.vstack([curve(zy([(.002, .7555), (.092, .7535), (.191, .750), (.291, .746), (.392, .739), (.494, .7305), (.542, .7235)]), 40), curve(zy([(.558, .7155), (.562, .705), (.559, .689), (.550, .645), (.532, .592), (.510, .543), (.488, .509), (.448, .4845), (.388, .4585), (.328, .4345), (.237, .400), (.147, .3720), (.068, .3508)]), 60), zy([(.012, .3365), (.002, .3343)])])
    R['grille'] = biggest(DR & Polygon(mirrored(front, r, shield)).buffer(0)); a, b_, c, _ = corners('head', [(-.684, .7065, .550), *LAMPS['headU'][1][1:3], (0, 0, 0)]); h = corners('head', [(-.6105, .7166, .6312)])[0]; way = {id(a): np.array([0, .03]), id(b_): (h - b_) * 4, id(c): np.array([0, .03])}; band = lambda p, q: lay('head', Polygon([p, q, q + way[id(q)], p + way[id(p)]])) & DR; wing = band(b_, c) - R['headU']; lid = band(a, b_) - R['grille'].buffer(1e-5)  # over the lamp the edge of the hood and of the wing comes further down than the line the two charts share
    R['eaveF'] = biggest(wing); R['eaveH'] = biggest(lid - R['eaveF'] - R['headU']); R['headU'] = biggest(R['headU'] | (wing - R['eaveF']).buffer(1e-6)); R['mouth'] = biggest(R['grille'] & K.narrowed('ring', R['grille'], .0135))
    lower = np.vstack([curve(MOUTH[:-1], 60), zy([(.817, .435), (.832, .427), (.843, .404), (.855, .361), (.867, .313), (.870, .295), (.862, .2815)]), curve(SILL[::-1][1:], 30)]); lower[:, 0] = np.maximum(lower[:, 0], .002)
    R['intake'] = biggest(nose & Polygon(mirrored(front, r, lower)).buffer(0)); R['fin'] = shut(front, zy([(.569, .3475), (.576, .352), (.680, .357), (.8605, .3655), (.8645, .349), (.679, .3455), (.576, .3435)])); R['fin_in'] = shut(front, zy([(.600, .3485), (.680, .3515), (.856, .3585), (.858, .3535), (.680, .3490), (.602, .3463)]))
    flat = lambda q: biggest(nose & Polygon(mirrored(front, r, q)).buffer(0)); low_ = curve(zy([(.503, .2295), (.435, .235), (.360, .2375), (.284, .2390), (.2, .2397), (.1, .2402), (.002, .2405)]), 40)
    R['chin'] = flat(np.vstack([curve(zy([(.002, .2525), (.1, .2522), (.2, .2517), (.285, .2510), (.36, .2494), (.436, .2465), (.477, .242), (.513, .2325)]), 50), low_])); R['lip'] = biggest(flat(np.vstack([curve(zy([(.002, .2565), (.1, .2562), (.2, .2558), (.285, .2550), (.36, .2536), (.436, .2510), (.485, .2470), (.518, .2390), (.532, .2300)]), 50), low_])) - R['chin']); R['under'] = biggest((nose & side_of(front(curve(zy([(.002, .2405), (.1, .2402), (.2, .2397), (.284, .2390), (.360, .2375), (.435, .235), (.503, .2295), (.545, .2220), (.60, .2150), (.69, .2100), (.86, .190)]))), down)) - R['chin'] - R['lip'])
    gate = np.vstack([back(curve(zy([(.628, 1.045), (.627, 1.00), (.6255, .975), (.6195, .943), (.601, .865), (.5885, .809), (.5795, .771), (.569, .737), (.5645, .723), (.546, .7045), (.5205, .694), (.495, .690), (.46, .687)]), 60)), back(curve(zy([(.42, .686), (.3, .686), (.2, .6865), (.002, .6875)]), 20))]); B_ = [gate[-1][0] + .5, gate[0][1] + .4]; R['gate'] = biggest(tail & Polygon(np.vstack([gate[:1] + [0, .4], gate, gate[-1:] + [.5, 0], [B_]])).buffer(0))
    for n in ('tailU', 'tailL'): R[n + '_lid'], R[n + '_side'] = biggest(R[n] & R['gate']), biggest(R[n] - R['gate'])
    R['corner'] = biggest((tail & side_of(back(curve(zy([(.40, .8745), (.60, .8745), (.76, .8745)]))), up)) - R['gate'] - R['tailU']); R['blade'] = shut(back, np.vstack([curve(zy([(.002, .9875), (.15, .985), (.30, .978), (.45, .967), (.55, .957), (.614, .9475)]), 20), curve(zy([(.611, .9445), (.58, .945), (.42, .950), (.21, .9535), (.002, .954)]), 20)]))
    R['valance'] = biggest(tail & Polygon(mirrored(back, r, np.vstack([zy([(.002, .4100), (.28, .4075), (.45, .4085), (.677, .4060), (.722, .3965), (.737, .384), (.7445, .366), (.7415, .333), (.735, .306)]), curve(zy([(.75, .300), (.80, .280), (.845, .256), (.875, .225)]), 20), zy([(.875, .10), (.002, .10)])]))).buffer(0)); axis = LineString(r.U[-1]).buffer(.02); R['valance'] = biggest(R['valance'].buffer(-.004).buffer(.004) | (R['valance'] & axis))
    R['plate'] = biggest(tail & Polygon(mirrored(back, r, zy([(.002, .612), (.107, .612), (.315, .6105), (.337, .607), (.344, .599), (.337, .575), (.288, .4365), (.106, .434), (.002, .434)]))).buffer(0)); R['plate'] = biggest(soft(R['plate'], .004) | (R['plate'] & axis))
    R['lintel'] = biggest(R['plate'] & Polygon(mirrored(back, r, zy([(.002, .70), (.5, .70), (.5, .596), (.107, .600), (.002, .600)]))).buffer(0))
    R['pipe'] = shut(back, zy([(.424, .370), (.428, .379), (.437, .383), (.690, .3785), (.701, .3775), (.706, .370), (.697, .340), (.686, .316), (.676, .310), (.562, .303), (.470, .324), (.452, .332), (.440, .345)])); R['grate'] = biggest(tail & Polygon(mirrored(back, r, zy([(.002, .382), (.237, .383), (.265, .355), (.260, .349), (.002, .347)]))).buffer(0)); R['bar'] = biggest(tail & Polygon(mirrored(back, r, zy([(.002, .336), (.390, .340), (.404, .337), (.412, .324), (.407, .312), (.002, .309)]))).buffer(0)); R['clear'] = shut(back, zy([(.237, .3835), (.386, .3805), (.393, .377), (.404, .359), (.265, .355)]))
    R['mark'] = shut(back, zy([(.4215, .4745), (.432, .482), (.445, .491), (.462, .4975), (.60, .4985), (.7335, .4955), (.7465, .467), (.60, .4725)])); R['bright'] = shut(flank_r, xy([(3.33, .444), (3.375, .4475), (3.55, .464), (3.734, .480), (3.9165, .4945), (3.9055, .4675), (3.733, .448), (3.55, .4315), (3.385, .4135), (3.33, .4085)]))
    R['nose'], R['tail_whole'], B['body'] = nose, tail, body; return B, R, edges


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.42, fine=.0013, sag=.0028, bend=.14, rows='all'), dict(step=1.2, fine=.010, sag=.015, bend=.31, turn=.27, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    if not rows: return {}
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); many = rows == 'all'; body, band = [], []
    for h in 'FR':
        for k in ((.022, .050, .085) if many else (.05,)): t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([AT[h][0] + (ARCH + k) * np.cos(t), AT[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .10 if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    x = np.linspace(.52, 2.50, 50); line = lambda k: flank(np.stack([x, np.interp(x, *HOLLOW.T) + k], 1)); body += [(line(k), .30 if many else .7) for k in ((-.09, -.045, 0, .06, .13) if many else (0,))]
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5))); x = np.linspace(-.66, .47, 40); z = np.interp(x, *FOLD.T); body += [(top(np.stack([x, z + k], 1)), .22 if many else .6) for k in ((-.012, 0, .009, .018, .045) if many else (0,))]
    if many:
        for g in GRIPS.values():
            for k in (1.03, .55): t = np.linspace(0, 2 * np.pi, 41); u, v = .075 * k * np.cos(t), .040 * k * np.sin(t); body.append((flank(np.stack([g[0] + u, g[1] + v + u * g[2]], 1)), .05))
    front = View(K, r, Z, Y, lambda P: P[..., 0] < .2); z = np.linspace(.03, rz(.88), 40); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.0); w = np.linspace(.004, rz(.74), 40); shelf = np.interp(w, *SHELF.T)
    if many: band += [(front(np.stack([z, np.interp(z, *BROW.T)], 1)), .12), (front(np.stack([z, (np.interp(z, *BROW.T) + np.interp(z, *MOUTH.T)) / 2], 1)), .12), (front(np.stack([z, np.interp(z, *SILL.T) - .012], 1)), .12), (front(OUTER[:6] + [.034, 0]), .05), (front(OUTER[:6] + [.016, 0]), .05)] + [(back(np.stack([w, shelf + k], 1)), .15) for k in (.010, -.009, -.028, -.065)]
    body += [(top(np.stack([np.linspace(rx(1.25), rx(3.60), 30), np.full(30, z)], 1)), .19 if many else .6) for z in ((.17, .34) if many else (.26,))]  # the arch across the roof
    if not many: band += [(back(np.stack([w, np.interp(w, rz(np.array([0, .30, .61])), ry(np.array([.971, .964, .946]))) + k], 1)), .20) for k in (.018, -.020)]
    if many: lip = b.at(b.U[-1, S.row(7):])[0][:, [0, 2]]; lip = lip[(lip[:, 1] > .006) & (lip[:, 1] < .66)]; body += [(top(lip - [d, 0]), .09) for d in (.010, .032)]; lip = r.at(r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])[0][:, [2, 1]]; lip = lip[(lip[:, 0] > .006) & (lip[:, 0] < .66)]; band += [(View(K, r, Z, Y, lambda P: P[..., 0] > 3.0)(lip - [0, d]), .09) for d in (.007, .022)]
    belt = b.U[:, S.row(5)]; body += [(belt[S.h * 7:S.h * 16] + [0, k], .12 if many else .5) for k in ((-.075, -.045, -.020, .006) if many else (0,))]
    return dict(body=body, ring=band)


def net(S, room, wide, high, bar, many, step, name, front='chrome', side='gloss', face=.010, deep=.014, lo=.30, hi=.80):
    """bars in both directions across an opening at the front: diamonds `wide` across and `high` up, one corner of them in the middle of the car -> parts of the left half. many: 3 a rounded face and the side that looks up, 1 a flat face"""
    K = Sheets(S); c = S.ring; view = View(K, c, Z, Y, lambda P: P[..., 0] < .2); out = []; run = (hi - lo) * wide / high; room = room.buffer(0)
    for k in range(-int(run / wide) - 2, int(1.1 / wide) + 2):
        for s in (1, -1):
            a, b = np.array([k * wide + (0 if s > 0 else run), lo]), np.array([k * wide + (run if s > 0 else 0), hi]); t0, t1 = sorted(((z - a[0]) / (b[0] - a[0]) for z in (0., .93))); t0, t1 = max(t0, 0), min(t1, 1)  # from the middle of the car outwards
            if t1 - t0 < .02: continue
            l = LineString(view(a + (b - a) * np.linspace(t0, t1, 40)[:, None])) & room
            for g in getattr(l, 'geoms', [l]):
                if g.geom_type != 'LineString' or g.length < .02: continue
                q = np.array(g.simplify(.0006 if many > 1 else .002).coords); d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t_ = np.linspace(0, d[-1], max(2, int(np.ceil(d[-1] / step)) + 1)); q = np.stack([np.interp(t_, d, q[:, i]) for i in (0, 1)], 1); P, N = c.at(q); way = unit(np.cross(N, np.gradient(P, axis=0))); way *= np.where(way[:, 1:2] < 0, -1, 1); row = lambda v, w: P + way * v - N * w; h = bar / 2
                if many > 1: out += [dict(sheet(front, np.stack([row(h, face + h * .9), row(0, face), row(-h, face + h * .9)], 1), name=name, out=lambda p, N=N: np.repeat(N, 3, 0)), N=unit(np.stack([N * .6 + way * .8, N, N * .6 - way * .8], 1)).reshape(-1, 3)), sheet(side, np.stack([row(h, face + h * .9), row(h, deep)], 1), name=name, out=lambda p, w=way: np.repeat(w, 2, 0))]
                else: out.append(dict(sheet(front, np.stack([row(h, face), row(-h, face)], 1), name=name, out=lambda p, N=N: np.repeat(N, 2, 0)), N=unit(np.stack([N * .55 + way * .83, N * .55 - way * .83], 1)).reshape(-1, 3)))
    return out


def build(S, level, roof='gloss', drawn=None):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = RELIEFS[level]
    K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, V['rows']); whole = level == 2; rough = dict(void=6, dark=1.5, glass=1.6, trim=2.5, gloss=2.5); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}; thin = (.0010, .0030, .008)[level]

    def cut(role, chart, g, name, depth=0., seam=None, size=None, piece=None, own=0.):
        """own: this outline belongs to the part alone: it is thinned here"""
        old, n = (K.sag, K.bend), len(K.parts); K.sag, K.bend = old[0] * rough.get(role, 1), V['bend'] if role == 'paint' else np.inf; g = g.simplify(own) if own else g
        K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name=name, **(dict(seam=seam) if seam is not None else {}), **(dict(size=size) if size else {})); K.sag, K.bend = old
        if piece: K.parts[n:] = [dict(p, piece=piece) for p in K.parts[n:]]

    def wall(role, chart, g, floor, name, piece=None, top=0.): n = len(K.parts); K.wall(role, chart, g, top, floor, name); K.parts[n:] = [dict(p, **(dict(piece=piece) if piece else {})) for p in K.parts[n:]]

    def leaned(k): K.parts[k:] = [dict(p, N=unit(np.stack([p['N'][:, 0], -.22 * np.hypot(p['N'][:, 0], p['N'][:, 2]), p['N'][:, 2]], 1))) if p['role'] == 'chrome' else p for p in K.parts[k:]]  # the long strip along the side leans a little downward all the way: it shows the ground, dark, whatever the metal round it does

    # ---- the regions that lie in the skin itself, with points they agree on
    lamps_f, lamps_r = ['headU', 'headL'], ['tailU_lid', 'tailU_side', 'tailL_lid', 'tailL_side']
    flat = dict(body=tiled(B['body'], dict(dloF=B['dlo'] & B['doorF'], dloR=B['dlo'] & B['doorR'], dloQ=B['dlo'] - B['doorF'] - B['doorR'], back=B['back'], shield=B['shield'], doorF=B['doorF'] - B['dlo'], doorR=B['doorR'] - B['dlo'], sill=B['sill'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], side=B['side'] - B['dlo'])),
                ring=tiled(R['nose'], {k: R[k] for k in (*lamps_f, 'grille', 'intake', 'chin', 'lip', 'under')} | dict(front=R['nose'])) | tiled(R['tail_whole'], {k: R[k] for k in (*lamps_r, 'plate', 'valance', 'gate', 'corner')} | dict(rear=R['tail_whole']))); lines = {}
    if not level: P = {k: R[k] for k in ('eaveH', 'eaveF', *lamps_f, 'grille', 'intake', 'chin', 'lip', 'under')}; flat['ring'] |= tiled(R['nose'], P | dict(front=R['nose']))
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k not in ('dloF', 'dloR', 'dloQ')} | dict(dlo=biggest(shapely.union_all([flat['body'][k] for k in ('dloF', 'dloR', 'dloQ')], grid_size=GRID)))
    charts, borders = (S.body, S.ring), {}; ends = [np.array([p for q in chains(flat[c.name], [LineString(pair[i]) for pair in edges.values()]) for p in (q[0], q[-1])]) for i, c in enumerate(charts)]
    for n, pair in edges.items():  # what both charts keep of a line between them: its own bends and every point where another line ends on it, on either side
        P = S.body.at(pair[0])[0]; far = np.arange(len(P)); at = np.unique(np.concatenate([along(pair[i], ends[i]) for i in (0, 1)]).round(4)); at = at[np.r_[True, np.diff(at) > .02]] if len(at) else at
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; where = lambda t: np.interp(t, far, length); bends = [k for k in picked(P, V['fine']) if not len(at) or np.abs(where(at) - where(k)).min() > .004]; t = np.sort(np.r_[at, bends])
        put = lambda t: [np.stack([np.interp(t, far, q[:, k]) for k in (0, 1)], 1) for q in pair]; K.sag, kept = K.edge_sag, K.sag
        for _ in range(4):  # divided here for both, as finely as the more curved of the two charts asks, so that neither divides it alone later
            Q = put(t); many = np.max([K.divide(c, q[:-1], q[1:]) for c, q in zip(charts, Q)], 0); L = where(t)
            if many.max() < 2: break
            t = np.unique(np.concatenate([np.interp(np.linspace(a, b, m + 1), length, far) for a, b, m in zip(L[:-1], L[1:], many)]).round(6))
        K.sag = kept; borders[n] = put(t)
    for i, c in enumerate(charts): lines[c.name] = [(n, LineString(pair[i]), list(borders[n][i])) for n, pair in edges.items()]; flat[c.name] = agreed(c, flat[c.name], [Kept(e, k) for _, e, k in lines[c.name]], middle[c.name], V['fine'])
    vents = [straight(K, 'body', unary_union([B[n][k].buffer(.0012) for n in ('slots', 'noses', 'lines')]).buffer(-.0012).simplify(thin * .5)) for k in range(2)]
    if not whole: flat['body']['fender'] = flat['body']['fender'] - unary_union(vents)
    b, r = flat['body'], flat['ring']; metal = dict(body=['hood', 'fender', 'lid', 'doorF', 'doorR', 'side', 'sill'] + (['roof'] if roof == 'paint' else []), ring=['front', 'gate', 'corner', 'rear'] + ([] if level else ['eaveH', 'eaveF'])); of = dict(eaveH='hood', eaveF='fender', gate='lid', corner='side', sill='side')
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', group(r, ['gate', 'corner', 'rear', 'plate']), 'rear')
    else:
        same = shapely.union_all([r['eaveH'], r['eaveF']]).buffer(1e-4) if not level else Polygon(); joined = {n: [same.contains(Point(m)) for m in (q[1:] + q[:-1]) / 2] for n in ('top F', 'seam F') for q in [np.array(borders[n][1])]}
        for chart, A in flat.items():
            names = metal[chart]; pairs = [(m, n) for i, m in enumerate(names) for n in names[i + 1:]] + ([('roof', 'side')] if chart == 'body' and roof != 'paint' else []); pairs = [p for p in pairs if set(p) not in ({'side', 'sill'}, {'fender', 'sill'}, {'corner', 'rear'})]; seams = [A[m].boundary & A[n].boundary for m, n in pairs]
            for n, e, k in lines[chart]:  # the lines between the charts: a gap in front all along, behind only between the bumper and the side
                q = np.array(k); y = getattr(S, chart).at(q)[0]
                if n in joined: seams += [LineString(q[i:i + 2]) for i in range(len(q) - 1) if not joined[n][i]]
                elif n == 'seam R' and (y[:, 0] < 3.662).sum() > 1: seams.append(LineString(q[y[:, 0] < 3.662]))
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            if chart == 'body' and not level: flap = straight(K, 'body', B['flap'].simplify(thin)); A['side'] = A['side'] - flap; seams = unary_union([seams, flap.boundary]); cut('paint', chart, flap, 'side', seam=flap.boundary); K.flap = S.body.at(np.array(flap.exterior.segmentize(.004).coords))[0]
            for n in names: cut('paint', chart, A[n], of.get(n, n), seam=seams)
    if roof != 'paint': cut(roof, 'body', b['roof'], 'roof')
    # ---- glass and what frames it
    if whole: cut('bright', 'body', b['dlo'] - straight(K, 'body', B['dlo'].buffer(-.013).simplify(thin)), 'side'); cut('glass', 'body', b['dlo'], 'side', .004); cut('glass', 'body', b['shield'], 'shield', .003); cut('glass', 'body', b['back'], 'back', .003, piece='glass_R')
    else:
        for n, g, pane in (('doorF', b['dloF'], B['pane_F']), ('doorR', b['dloR'], B['pane_R']), ('side', b['dloQ'], B['pane_Q'])): pane = pane.simplify(thin); cut('gloss', 'body', g - pane.buffer(-.004), n, .003); cut('glass', 'body', pane, n, .007)
        for n, g, whole_, by, piece in (('shield', b['shield'], B['shield'], .030, 'glass_F'), ('back', b['back'], B['back'], .040, 'glass_R')): clear = straight(K, 'body', K.narrowed('body', whole_, by).simplify(thin)); cut('gloss', 'body', straight(K, 'body', biggest(g - clear)), n, .002, piece=piece); cut('glass', 'body', straight(K, 'body', biggest(K.narrowed('body', whole_, by - .003).simplify(thin) & g)), n, .0035, piece=piece)
        frame = B['dlo'].buffer(.0035) - B['dlo'].buffer(-.0095); doors = dict(doorF=B['doorF'], doorR=B['doorR'], side=B['body'] - B['doorF'] - B['doorR'])
        for n, g in doors.items():
            for p in (q for q in getattr(frame & g, 'geoms', [frame & g]) if isinstance(q, Polygon) and q.area > 2e-4): cut('chrome', 'body', p, n, -.0022, size=.012, own=thin); K.parts[-1]['N'] = unit(K.parts[-1]['N'] + [0, .55, 0])  # rounded: its upper side shows the sky
        for n, g in dict(doors, fender=B['fender']).items():
            for p in (q for q in getattr(B['strip'] & g, 'geoms', [B['strip'] & g]) if isinstance(q, Polygon) and q.area > 3e-3): k = len(K.parts); cut('chrome', 'body', p, n, -.0040, size=.045, own=thin); leaned(k); (wall('trim', 'body', p.buffer(.0008).simplify(thin), .004, n, top=-.0040) if not level else None)
        for k, g in enumerate(vents):  # the two vents on the front wing: a hollow with a bright line, a plate of dark chrome in front and the side indicator in it
            cut('gloss', 'body', g, 'fender', .006); (wall('gloss', 'body', g, .006, 'fender') if not level else None)
            for role, key, d in (('chrome', 'noses', -.0006), ('chrome', 'lines', -.0010), ('turn', 'rays', .0022)): cut(role, 'body', B[key][k] & g, 'fender', d, size=.012, own=thin * .6)
    cut('trim', 'body', b['cowl'], 'cowl', .004); cut('trim', 'ring', r['under'], 'front'); cut('chrome', 'ring', r['chin'], 'front'); cut('gloss', 'ring', r['lip'], 'front'); cut('trim', 'ring', r['valance'], 'rear', .012)
    # ---- the mouth: frame, net, what lies behind it
    deep = (.075, .050, .012)[level]; frame = straight(K, 'ring', biggest(R['grille'] - R['mouth'].simplify(thin))); room = straight(K, 'ring', R['mouth'].simplify(thin)); cut('chrome', 'ring', biggest(r['grille'] - room), 'front', -.0025, size=.018); K.parts[-1]['N'] = unit(K.parts[-1]['N'] + [0, .5, 0])
    if whole: cut('mesh', 'ring', r['grille'], 'front', deep); cut('mesh_low', 'ring', r['intake'], 'front', deep)
    else:
        k = len(K.parts); cut('void', 'ring', room, 'front', deep); wall('trim', 'ring', room, deep, 'front', top=-.0025); cut('void', 'ring', r['intake'], 'front', deep); wall('trim', 'ring', r['intake'], deep, 'front')
        for p in K.parts[k:]: p['P'][:, 1] = np.maximum(p['P'][:, 1], .264)  # what lies behind the lower mouth does not hang out below the chin
        K.parts += net(S, R['mouth'].buffer(.003), .0775, .0415, .0056 if level == 0 else .0070, 3 if level == 0 else 1, .13 if level == 0 else .26, 'front', 'chrome', face=.0045, deep=.018)
        relief, S.ring.relief = S.ring.relief, (); K.parts += net(S, R['intake'].buffer(.014), .0675, .0361, .0054 if level == 0 else .0080, 3 if level == 0 else 1, .16 if level == 0 else .30, 'front', 'gloss', face=.030, deep=.042, lo=.24); S.ring.relief = relief  # the net lies even, behind the hollow
        fin = biggest(R['fin'] & R['intake']); cut('chrome', 'ring', fin - R['fin_in'] if not level else fin, 'front', -.002, size=.014, own=thin * .6); K.parts[-1]['N'] = unit(K.parts[-1]['N'] + [0, .8, 0]); (cut('gloss', 'ring', R['fin_in'], 'front', .002, size=.014, own=thin) if not level else None); wall('gloss', 'ring', fin.simplify(thin), .030, 'front', top=-.002)
        eye = Polygon(mirrored(View(Sheets(S), S.ring, Z, Y, lambda P: P[..., 0] < .2), S.ring, zy([(.002, .742), (.100, .742), (.113, .730), (.113, .650), (.098, .632), (.002, .632)]))).buffer(0) & R['nose']; cut('gloss', 'ring', straight(K, 'ring', biggest(eye)), 'front', .022, own=thin)
    # ---- the lamps
    deep = (.030, .022, .008)[level]
    for n in lamps_f: cut('dark', 'ring', r[n], 'front', deep, piece='lamp'); (None if whole else wall('gloss', 'ring', r[n], deep, 'front', 'lamp'))
    for n in lamps_r: name = 'lid' if n.endswith('lid') else 'side'; cut('dark', 'ring', r[n], name, deep, piece='lamp'); (None if whole else wall('dark', 'ring', r[n], deep, name, 'lamp'))
    for n in (*lamps_f, *lamps_r) if not whole else (): K.cover('ring', r[n].simplify(thin), 'front' if n in lamps_f else 'lid' if n.endswith('lid') else 'side', .001, 0 if level else .004)  # the clear covers
    for n in lamps_f:
        I = R['inner'][n]; beams = dict(zip('01', ('low', 'low') if n == 'headU' else ('high', 'low')))  # two rows, and both of them shine with the low beam: the outer lens of the lower one does, the inner one is the high beam
        if whole: cut('low', 'ring', unary_union([I['eye0'], I['eye1']]).convex_hull, 'front', .003, piece='lamp', own=thin)
        else:
            for k in '01': (cut('silver', 'ring', I['cup' + k] - I['cup' + k].buffer(-.0024, join_style='mitre'), 'front', .008, piece='lamp', own=thin * .6) if not level else None); cut(beams[k], 'ring', I['eye' + k], 'front', .012, piece='lamp', own=thin)
        cut('day', 'ring', I['day'], 'front', .0035 if not whole else .001, piece='lamp', own=thin)
    for n in ('tailU', 'tailL'):
        I = R['inner'][n]
        for part in ('lid', 'side'):
            home = R[f'{n}_{part}'].buffer(-.0035) if not whole else R[f'{n}_{part}']; field, strip, loop = (biggest(I[k] & home) for k in ('field', 'strip', 'loop'))
            if whole: (cut('marker', 'ring', field - loop, part, .002, piece='lamp', own=thin) if part == 'side' else None); cut('band', 'ring', loop, part, .002, piece='lamp', own=thin); cut('turn', 'ring', strip, part, .002, piece='lamp', own=thin); continue
            cut('marker', 'ring', field, part, .008, piece='lamp', own=thin); cut('band', 'ring', loop - loop.buffer(-.0068 if level else -.0055, join_style='mitre'), part, .003, piece='lamp', own=thin); cut('turn', 'ring', strip, part, .005, piece='lamp', own=thin)
    # ---- the rear: the bright edge under the lip of the lid, reflectors, the bed of the plate, what lies in the lower opening
    if not whole:
        cut('chrome', 'ring', straight(K, 'ring', biggest(R['blade'] & R['gate'])), 'lid', -.0060 if level else -.0030, size=.015, own=thin); k = len(K.parts); cut('chrome', 'ring', R['bright'] & R['tail_whole'], 'rear', -.0030, size=.034, own=thin); leaned(k)
        bed(K, r['plate'], R['lintel'] if not level else None); (wall('trim', 'ring', r['valance'], .012, 'rear') if not level else None); cut('void', 'ring', straight(K, 'ring', R['grate']), 'rear', .030, own=thin); cut('paint', 'ring', straight(K, 'ring', R['bar']), 'rear', .002, own=thin); cut('reverse', 'ring', R['clear'], 'rear', .004, own=thin)
        cut('chrome', 'ring', R['pipe'] - R['pipe'].buffer(-.0090), 'rear', -.010, own=thin); mouth = R['pipe'].buffer(-.0090).simplify(thin); wall('trim', 'ring', mouth, .070, 'rear', top=-.010); cut('void', 'ring', mouth, 'rear', .070)
        K.parts += [outward(p) for p in rim_of(K, R['pipe'].simplify(thin), -.010, .014)]
    else: cut('chrome', 'ring', R['pipe'], 'rear', -.002, own=thin)
    cut('marker', 'ring', R['mark'], 'rear', -.0022, size=.034, own=thin)
    if level: calmed(K.parts, (0, .6, 1.)[level])
    return K


def calmed(A, how):
    """from afar the metal has few points; one of them that sits in a small hollow would show as a dent. Its direction there is (by `how` much) that of the faces round it, not that of the skin"""
    A = [p for p in A if p['role'] == 'paint']; P = np.concatenate([p['P'] for p in A]); k = np.cumsum([0] + [len(p['P']) for p in A]); F = np.concatenate([p['F'] + i for p, i in zip(A, k)]); _, one = np.unique(P.round(4), axis=0, return_inverse=True); one = one.reshape(-1)
    f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N = np.zeros((one.max() + 1, 3)); [np.add.at(N, one[F[:, i]], f) for i in range(3)]; N = N[one]; old = np.concatenate([p['N'] for p in A]); N = np.where((N * old).sum(1, keepdims=True) < 0, -N, N); N[np.abs(P[:, 2]) < 1e-4, 2] = 0
    N = unit(unit(N + 1e-12) * how + old * (1 - how)); N = np.where((N * old).sum(1, keepdims=True) < .7, old, N)
    for p, i, j in zip(A, k, k[1:]): p['N'] = N[i:j]


def both(K):
    """both halves; the flap of the tank is on the left only: on the right its gap is not drawn"""
    A = K.both()
    if getattr(K, 'flap', None) is None: return A
    tree = cKDTree(K.flap * [1, 1, -1.]); return [dict(p, uv=np.where((tree.query(p['P'])[0] < .034)[:, None], 9., p['uv'])) if p.get('right') and p['name'] == 'side' and p.get('uv') is not None else p for p in A]


def bed(K, g, lintel=None):
    """the hollow the number plate lies in: deep under its upper edge, flush at the lower one"""
    c = K.S.ring; q, mid = K.rim(c, g.exterior); P, N, go = K.outward(c, q, mid); y0, y1 = float(ry(.438)), float(ry(.6125)); depth = lambda P, N=None: .008 + .028 * smooth((P[..., 1] - y0) / (y1 - y0) * .9)
    for role, a in (('paint', g - lintel), ('trim', biggest(g & lintel))) if lintel else (('paint', g),): K.cut(role, 'ring', a, gap=0, edge=0, skirt=0, corner=0, depth=depth, name='rear', follow=False)  # dark under the upper edge: the lamps of the plate sit there
    n = len(q); k = np.nonzero(mid == 0)[0]; k1 = (k + 1) % n; from surface import unit
    K.add('paint', np.concatenate([P, P - N * depth(P)[:, None]]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, k1, k1 + n], 1), np.stack([k, k1 + n, k + n], 1)]), 'rear')


def rim_of(K, g, top, floor):
    """the outer side of something that stands out of the skin"""
    n = len(K.parts); K.wall('chrome', 'ring', g, top, floor, 'rear'); new = K.parts[n:]; del K.parts[n:]; return new


def outward(p): return dict(p, N=-p['N'], F=p['F'][:, ::-1])


if __name__ == '__main__':  # python panels.py <picture>: the regions as a drawing, to see that they fit together
    import sys, shape
    from PIL import Image, ImageDraw
    S = shape.surface(relief=RELIEF); print(S.look()); B, R, _ = outlines(S); im = Image.new('RGB', (2000, 1500), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4)
    for A, oy, ox, k in ((B, 760, 360, 380), (R, 1330, 40, 300)):
        for n, g in A.items():
            if n in ('body', 'nose', 'tail_whole', 'inner'): continue
            for p in [q for h in (g if isinstance(g, list) else [g]) for q in getattr(h, 'geoms', [h])]:
                if p.area > 1e-6: d.polygon([(ox + x * k, oy - y * k) for x, y in p.exterior.coords], fill=tuple(rng.integers(90, 235, 3).tolist()), outline='black')
        for n, g in A.items(): print(n, *([g.geom_type, round(g.area, 4), g.is_valid] if hasattr(g, 'area') else ['-']), end='; ')
    im.save(sys.argv[1])
