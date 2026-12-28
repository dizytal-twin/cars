"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py). Built like cars/exodus/x80/make/panels.py.

Every outline is drawn once, as places in space seen from one side (from above, from the side, from in front, from behind), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them. The places were traced on photographs and laid on the skin from their cameras (notes.md)."""
import numpy as np
from scipy.spatial import cKDTree
from shape import COLUMNS, HUB, STATIONS, WHEELBASE  # first: it knows where made/ is
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, soft
from surface import smooth, unit
from wheels import sheet
from cut import GRID, Cut, Kept, View, X, Y, Z, agreed, along, biggest, chains, curve, mirrored, picked, side_of, straight, tiled

ARCH = .404                                              # radius of the openings for the wheels
AT = {'F': (-.005, .344), 'R': (2.880, .343)}            # their middles


def smoothed(u, n):
    """a smooth line that runs near places on the paper"""
    from scipy.interpolate import splev, splprep
    t, _ = splprep(u.T, s=len(u) * .003 ** 2, k=3); return np.stack(splev(np.linspace(0, 1, n), t), 1)


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """the flat band round each wheel opening, 8 cm wide, with a soft outer edge"""
    out = np.zeros(P.shape[:-1])
    for h in 'FR':
        d = P[..., :2] - AT[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH
        out += .0036 * smooth((.084 - far) / .034) * smooth((far + .08) / .02) * smooth((P[..., 1] - .30) / .14)
    return out * smooth((P[..., 2] - .70) / .10)


GRIPS = dict(doorF=(1.4815, .8224, .010), doorR=(2.547, .8310, .009))  # where the grips of the doors lie, flush with the skin: x, y, how they lean; 236 mm long, 35 mm high
GRIP = (.118, .0175)
RELIEF = (flare,)
RELIEFS = RELIEF, RELIEF, ()  # for each level: also what stands behind or on the panels must be made with it (make.py)


# ---- the front face, seen from in front (z, y). One dark opening holds the net and, at both ends, the headlamps; below it a second net, a black band and the painted chin
MOUTH_UP = [(.0052, .6711), (.1922, .6719), (.3920, .6724), (.5933, .6742), (.6078, .6757), (.6246, .6850), (.6427, .6906), (.6748, .6928), (.7487, .6960), (.8169, .6964)]
MOUTH_OUT = [(.8169, .6964), (.8302, .6925), (.8386, .6833), (.8400, .6518), (.8414, .5856), (.8436, .5026), (.8432, .4523), (.8382, .4300), (.8265, .4217)]
MOUTH_LOW = [(.8265, .4217), (.7891, .4211), (.7138, .4222), (.6424, .4228), (.5866, .4234), (.3947, .4226), (.1937, .4205), (.0053, .4192)]
HOUSE = [(.690, .705), (.6782, .6866), (.6528, .6761), (.6370, .6575), (.6317, .6291), (.6291, .5656), (.6311, .5015), (.6378, .4723), (.6556, .4527), (.6810, .4361), (.690, .410)]  # where the net ends and the headlamp begins
FRAME = [(.806, .6805), (.740, .6850), (.678, .6840), (.6540, .6740), (.6405, .6560), (.6350, .6280), (.6325, .5656), (.6345, .5015), (.6415, .4740), (.6580, .4560), (.6825, .4395), (.720, .4370), (.775, .4400), (.803, .4480), (.8125, .4640), (.8150, .505), (.8010, .571), (.8150, .600), (.8140, .650), (.8120, .6720)]  # the ring of dark metal round the lens
LENS = [(.7908, .6659), (.7252, .6692), (.6956, .6655), (.6747, .6562), (.6605, .6410), (.6567, .6216), (.6560, .5486), (.6579, .4939), (.6659, .4741), (.6807, .4604), (.7021, .4528), (.7277, .4510), (.7688, .4541), (.7926, .4584), (.8020, .4706), (.8055, .5068), (.8042, .5429), (.7932, .5714), (.8055, .5987), (.8050, .6379), (.8020, .6590)]
INNER = dict(low=[(.6760, .6442), (.7644, .6410), (.7644, .6275), (.6762, .6306)], high=[(.6791, .5795), (.7544, .5756), (.7545, .5641), (.6793, .5681)], shelf0=[(.6678, .6018), (.7635, .5988), (.7635, .5966), (.6678, .5996)], shelf1=[(.6717, .5348), (.7496, .5312), (.7496, .5290), (.6717, .5326)], shelf2=[(.6720, .4960), (.7560, .4925), (.7560, .4903), (.6720, .4938)])
INTAKE_UP = [(.0053, .3973), (.1748, .3984), (.3908, .3980), (.5150, .3975), (.6190, .3972), (.7293, .3962), (.8330, .3921), (.8485, .3804), (.8640, .3577), (.8735, .3330)]
INTAKE_LOW = [(.8735, .3245), (.7875, .3250), (.6706, .3244), (.6518, .3146), (.6190, .2932), (.6085, .2910), (.4641, .2942), (.2694, .2975), (.0054, .2985)]
NODES = dict(wide=.0776, high=.0460, upper=.6524, lower=.3507)  # the net: how far its corners are from each other, and the height of one corner in the middle of the car, above and below


def eased(q, n=2, open_=False):
    """a clicked outline without its corners: every corner is cut off, twice (Chaikin)"""
    q = np.array(q, float)
    for _ in range(n):
        a, b = (q[:-1], q[1:]) if open_ else (q, np.roll(q, -1, 0)); r = np.stack([a * .75 + b * .25, a * .25 + b * .75], 1).reshape(-1, 2); q = np.vstack([q[:1], r, q[-1:]]) if open_ else r
    return q


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band; and the lines the two charts share"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); front = View(K, r, Z, Y, lambda P: P[..., 0] < .2); back = View(K, r, Z, Y, lambda P: P[..., 0] > 2.8)
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]; T = lambda q, n=60: top(curve(q, n)); F = lambda q, n=60: flank(curve(q, n)); through = lambda q, n=90: smoothed(b.uv(np.array(q, float)), n); shut = lambda view, q: Polygon(view(np.array(Polygon(q).segmentize(.02).exterior.coords)[:-1])).buffer(0)
    # ---- on top: hood, cowl, windscreen, roof, rear window, boot lid
    hood_side = through([(-.797, .786, .611), (-.771, .808, .620), (-.727, .838, .634), (-.669, .868, .648), (-.583, .893, .665), (-.493, .912, .682), (-.392, .928, .700), (-.265, .943, .720), (-.138, .955, .738), (-.010, .9646, .756), (.144, .9738, .774), (.300, .983, .787), (.433, .9886, .797), (.520, .993, .803), (.6017, .9965, .807)]); hood_side = np.vstack([hood_side[:1] - (hood_side[3] - hood_side[0]) * 3, hood_side])
    hood_rear = T([(.362, .002), (.366, .15), (.380, .30), (.408, .50), (.445, .66), (.472, .730), (.466, .752), (.433, .797), (.405, .83)]); low = T([(.398, .002), (.402, .15), (.415, .30), (.440, .50), (.474, .66), (.494, .735), (.505, .79)])
    high = T([(1.055, .002), (1.065, .15), (1.092, .30), (1.142, .50), (1.205, .64)]); edge = T([(.40, .762), (.49, .748), (.61, .7335), (.86, .692), (1.04, .656), (1.19, .627), (1.30, .605)])
    rail = T([(1.10, .650), (1.17, .628), (1.25, .608), (1.45, .592), (1.65, .584), (1.85, .578), (2.20, .567), (2.50, .558), (2.86, .550)]); roof_end = T([(2.885, .002), (2.872, .20), (2.842, .40), (2.806, .545), (2.790, .62)])
    B['hood'] = DB & side_of(hood_side, up) & side_of(hood_rear, ahead); B['cowl'] = DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)
    def rounded(g, by): w, d = K.over(b, g); return biggest(soft(w, by) & d)
    B['shield'] = rounded(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1), .014); B['roof'] = biggest(DB & side_of(high, behind) & side_of(roof_end, ahead) & side_of(rail, up))
    pane = [T(q) for q in ([(2.72, .558), (2.80, .572), (3.00, .596), (3.27, .611), (3.50, .6145), (3.60, .616)], [(3.556, .002), (3.552, .20), (3.541, .45), (3.522, .55), (3.498, .62)])]
    B['back'] = rounded(DB & side_of(roof_end, behind) & side_of(pane[0], up) & side_of(pane[1], ahead), .012); B['lid'] = biggest(DB & side_of(pane[1], behind) & side_of(T([(3.42, .6150), (3.50, .6165), (3.60, .6175), (3.75, .6165), (3.88, .6140), (4.03, .610)]), up))
    # ---- the side: windows, doors, wheels
    lowest = [(.6453, 1.0145), (.7778, 1.0188), (1.0450, 1.0263), (1.3150, 1.0326), (1.7044, 1.0383), (2.1361, 1.0387), (2.5529, 1.0378), (2.7682, 1.0341)]; highest = [(2.7682, 1.0341), (2.7273, 1.0766), (2.6541, 1.1561), (2.5574, 1.2623), (2.4861, 1.3341), (2.4660, 1.3440), (2.4300, 1.3510), (2.2654, 1.3611), (2.0438, 1.3734), (1.8226, 1.3778), (1.6307, 1.3767), (1.4939, 1.3682), (1.3558, 1.3476), (1.2163, 1.3088), (1.0747, 1.2517), (.9594, 1.1973), (.8426, 1.1353), (.7212, 1.0631), (.6453, 1.0145)]
    B['dlo'] = soft(Polygon(flank(np.vstack([curve(lowest, 90), curve(highest, 140)[1:-1]]))).buffer(0), .004); B['clear'] = B['dlo'].buffer(-.013)
    front_gap = F([(.602, .21), (.5961, .2756), (.5854, .2900), (.5753, .3684), (.5635, .4971), (.5508, .6258), (.5452, .7543), (.5518, .8571), (.5645, .9344), (.5880, .9731), (.6197, .9964), (.6508, 1.0205), (.720, 1.0720), (.840, 1.1520), (.960, 1.2180), (1.100, 1.2850), (1.250, 1.3500), (1.450, 1.4100)]); mid_gap = F([(1.6735, .25), (1.6713, .3018), (1.6613, .3823), (1.6580, .6159), (1.6658, .8754), (1.6890, 1.0056), (1.7046, 1.0396), (1.7850, 1.3760), (1.800, 1.43)])
    rear_gap = F([(2.735, .62), (2.7704, .7238), (2.7970, .7890), (2.8181, .8544), (2.8304, .9068), (2.8267, .9463), (2.7980, .9860), (2.7720, 1.0360), (2.7310, 1.0800), (2.6580, 1.1600), (2.5615, 1.2660), (2.4890, 1.3390), (2.4500, 1.3800), (2.40, 1.44)]); glass = lambda *q: soft(Polygon(flank(np.array(Polygon(q).segmentize(.03).exterior.coords)[:-1])).buffer(0), .010)
    B['pane_F'] = biggest(B['clear'] & side_of(F([(.800, .98), (.812, 1.03), (.866, 1.150), (.92, 1.26)]), behind) & side_of(F([(1.600, .95), (1.6282, 1.0400), (1.7422, 1.3753), (1.76, 1.43)]), ahead)); B['pane_R'] = biggest(B['clear'] & side_of(F([(1.756, .95), (1.7702, 1.0393), (1.8247, 1.3751), (1.835, 1.43)]), behind) & side_of(F([(2.70, .93), (2.6313, 1.0374), (2.5425, 1.1645), (2.4322, 1.3475), (2.38, 1.43)]), ahead))
    B['pane_S'] = biggest(B['clear'] & side_of(F([(2.725, .93), (2.6563, 1.0374), (2.5675, 1.1645), (2.4572, 1.3475), (2.405, 1.43)]), behind)); B['opera'] = soft(Polygon(F([(2.5874, 1.3367), (2.6268, 1.2967), (2.7182, 1.2035), (2.8416, 1.0840), (2.8785, 1.0494), (2.9089, 1.0308), (2.9439, 1.0227), (3.0858, 1.0167), (3.2021, 1.0162), (3.2249, 1.0220), (3.2300, 1.0346), (3.2108, 1.0507), (3.1057, 1.1095), (2.9470, 1.1923), (2.7887, 1.2698), (2.6834, 1.3153), (2.6050, 1.3440), (2.5874, 1.3367)], 160)).buffer(0), .003); B['pane_Q'] = B['opera'].buffer(-.010)
    foot = F([(.25, .268), (.5961, .2756), (1.0121, .2895), (1.655, .3020), (2.0963, .3118), (2.4815, .3212), (2.8, .328)]); strip_top = F([(.25, .333), (.4138, .3369), (.5696, .3402), (1.0126, .3545), (1.6558, .3798), (2.0974, .3958), (2.4884, .4099), (2.8, .421)]); strip_low = F([(.25, .288), (.4108, .2907), (.5693, .2940), (1.0122, .3120), (1.6552, .3357), (2.0967, .3516), (2.4793, .3656), (2.8, .377)])
    closed = biggest(side_of(foot, up) - side_of(F([(.55, 1.0125), (.6453, 1.0165), (.7778, 1.0208), (1.0450, 1.0283), (1.7044, 1.0403), (2.5529, 1.0398), (2.7682, 1.0361), (3.1, 1.031)]), up)) | B['dlo'].buffer(.003)
    B['doorF'] = soft(biggest(DB & closed & side_of(front_gap, behind) & side_of(mid_gap, ahead)), .003); B['doorR'] = soft(biggest(DB & closed & side_of(mid_gap, behind) & side_of(rear_gap, ahead)), .003)
    turn = np.linspace(-.04, np.pi + .04, 80); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([AT[h][0] + ARCH * np.cos(turn), AT[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    B['strip'] = biggest((side_of(strip_low, up) & side_of(strip_top, down) & side_of(F([(.30, .1), (.30, .6)]), behind) & side_of(F([(2.60, .1), (2.60, .6)]), ahead)) - wheels)
    # where the bumpers end: in front from the outer end of the light bar, behind round the outer end of the tail lamp, to the opening for the wheel. The same line on both charts
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {'F': curve([P0, (-.3863, .7846), (-.3188, .7547), (-.2544, .7223), (-.2128, .6949), (-.160, .655)]), 'R': np.vstack([curve([P1, (3.6530, .870), (3.6430, .8510)], 12), curve([(3.6430, .8510), (3.600, .8300), (3.5530, .8070)], 12)[1:], curve([(3.5530, .8070), (3.4280, .7580), (3.3000, .7025), (3.1900, .6520), (3.1600, .6400), (3.090, .600)], 40)[1:]])}; ends = {}
    for h, s in (('F', -1), ('R', 1)): q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([b.U[0 if s < 0 else -1, S.row(7)], q, [q[-1] + [0, -.8], [q[-1][0] + s * 2, -2], [q[-1][0] + s * 2, b.U[0 if s < 0 else -1, S.row(7)][1]]]])).buffer(0)
    edges = {'top F': (b.U[0, S.row(7):], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, S.row(7):], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, S.row(7) if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; taken = unary_union([B[k] for k in ('hood', 'cowl', 'shield', 'roof', 'back', 'lid', 'doorF', 'doorR', 'dlo', 'opera')]); B['sill'] = biggest(body & side_of(foot, down))
    gap = front_gap[(b.at(front_gap)[0][:, 1] < .9960)][::-1]; path = np.vstack([hood_side, gap]); B['fender'] = biggest((Polygon(np.vstack([[-4, path[0][1]], path, [path[-1][0], -3], [-4, -3]])).buffer(0) & body) - taken - B['sill']); B['side'] = biggest(body - taken - B['fender'] - B['sill'])
    B['flap'] = biggest(Polygon(F([(3.1589, .9551), (3.1672, .9630), (3.1919, .9669), (3.3630, .9648), (3.3755, .9541), (3.3690, .8951), (3.3613, .8481), (3.3414, .8246), (3.2893, .8144), (3.2104, .8149), (3.1781, .8283), (3.1652, .8600), (3.1589, .9551)], 60)).buffer(0))
    def grip(x, y, lean): u = GRIP[0] * np.array([-1, 1, 1, -1]); v = GRIP[1] * np.array([-1, -1, 1, 1]); return soft(Polygon(flank(np.array(Polygon(np.stack([x + u, y + v + u * lean], 1)).segmentize(.04).exterior.coords)[:-1])).buffer(0), .006)
    B['grips'] = {n: grip(*g) for n, g in GRIPS.items()}; B['doorR'] = biggest(B['doorR'] - wheels); B['doorF'] = biggest(B['doorF'] - wheels)
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); nose, tail = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); inmost = lambda u: np.vstack([u[:1] + [np.sign(u[0, 0] - u[-1, 0]) * .1, 0], u]); fr = lambda q, n=40: front(curve(q, n)); bk = lambda q, n=40: back(curve(q, n)); fl = lambda q, n=30: flank_r(curve(q, n))
    # the light bar: from the edge of the hood down to this line, and out to its tip on the wing
    line = np.vstack([fr([(.002, .7491), (.2929, .7494), (.6076, .7500), (.7173, .7512)]), fl([(-.625, .7520), (-.552, .7528), (-.500, .7547)], 12), flank_r([(-.4153, .7895)])]); above = np.vstack([line, line[-1:] + [0, .3], [[line[0, 0], line[-1, 1] + .3]]]); above[[0, -1], 0] -= .1; R['bar'] = biggest(nose & Polygon(above).buffer(0))
    flat = lambda *q: biggest(nose & Polygon((lambda u: np.vstack([u, u[-1:] - [.1, 0], u[:1] - [.1, 0]]))(np.vstack(q))).buffer(0))  # an outline that starts and ends in the middle of the car
    R['open'] = flat(front(np.array(LineString(eased([*MOUTH_UP, *MOUTH_OUT[1:], *MOUTH_LOW[1:]], open_=True)).segmentize(.02).coords))); R['house'] = biggest(R['open'] & side_of(front(curve(HOUSE, 80)), behind, .05)); R['grille'] = biggest(R['open'] - R['house']); R['lens'] = shut(front, eased(LENS)); R['inner'] = {k: shut(front, q) for k, q in INNER.items()}
    R['intake'] = flat(front(np.array(LineString([*INTAKE_UP, *INTAKE_LOW]).segmentize(.02).coords)))
    R['band'] = flat(front(np.array(LineString(INTAKE_LOW[::-1]).segmentize(.02).coords)), fl([(-.570, .3245), (-.411, .3243), (-.33, .3243)]), fl([(-.33, .2788), (-.411, .2788), (-.560, .2782)]), fr([(.7598, .2768), (.6196, .2775), (.5150, .2790), (.3653, .2820), (.0054, .2847)]))
    chin = np.vstack([fr([(.0054, .2509), (.2700, .2499), (.4658, .2440), (.6448, .2369), (.7300, .2300)]), fl([(-.640, .2255), (-.5609, .2221), (-.4045, .2131), (-.33, .209)])]); R['lip'] = biggest(nose & Polygon(np.vstack([chin, chin[-1:] - [0, .5], [[chin[0, 0] - .1, chin[-1, 1] - .5]], chin[:1] - [.1, 0]])).buffer(0)); R['chin'] = biggest((nose & Polygon(np.vstack([chin[:1] - [.1, 0], chin, fl([(-.33, .2790), (-.411, .2790), (-.560, .2785)]), fr([(.7598, .2771), (.6196, .2778), (.5150, .2793), (.3653, .2823), (.0054, .2850)]), front([(.0054, .2850)]) - [.1, 0]])).buffer(0)) - R['band'])
    R['eye'] = flat(front(np.array(LineString([(.002, .390), (.098, .390), (.103, .385), (.103, .322), (.098, .317), (.002, .317)]).segmentize(.03).coords)))
    # ---- the tail
    tail_flat = lambda *q: biggest(tail & Polygon((lambda u: np.vstack([u, u[-1:] + [.1, 0], u[:1] + [.1, 0]]))(np.vstack(q))).buffer(0))
    gate = np.vstack([back(curve([(.6165, 1.000), (.6139, .9716), (.6008, .8740), (.5927, .8291), (.5800, .7616), (.5684, .7136), (.5532, .6902), (.5308, .6797), (.4900, .6750), (.4238, .6736)], 60)), back(curve([(.40, .6735), (.3, .6735), (.2, .6738), (.002, .6742)], 20))]); R['gate'] = biggest(tail & Polygon(np.vstack([gate[:1] + [0, .4], gate, gate[-1:] + [.5, 0], [[gate[-1][0] + .5, gate[0][1] + .4]]])).buffer(0))
    R['tail'] = tail_flat(bk([(.002, .8803), (.30, .8785), (.6007, .8735), (.7000, .8672)]), fl([(3.780, .8605), (3.710, .8555), (3.6430, .8510)], 10), fl([(3.6430, .8510), (3.600, .8300), (3.5500, .8056)], 8), fl([(3.560, .8060), (3.627, .8121), (3.72, .8185)], 10), bk([(.7500, .8262), (.5991, .8348), (.30, .8385), (.002, .8406)]))
    R['tail_lid'], R['tail_side'] = biggest(R['tail'] & R['gate']), biggest(R['tail'] - R['gate']); R['corner'] = biggest((tail & side_of(np.vstack([bk([(.40, .8765), (.6007, .8735), (.7000, .8672)]), fl([(3.780, .8605), (3.710, .8555), (3.6430, .8510)], 10)])[::-1], up)) - R['gate'] - R['tail'])
    R['strip'] = tail_flat(bk([(.002, .5992), (.20, .5985), (.4046, .5962), (.6929, .5833)]), fl([(3.800, .5640), (3.6965, .5500), (3.4802, .5180), (3.2710, .4859), (3.18, .472)]), fl([(3.18, .428), (3.2881, .4437), (3.4813, .4732), (3.6967, .5025), (3.800, .5160)]), bk([(.6929, .5350), (.4743, .5480), (.3500, .5520)], 10), back([(.3172, .5583), (.002, .5615)]))
    R['hollow'] = tail_flat(back(np.array(LineString([(.002, .5615), (.3172, .5583), (.3434, .5404), (.4756, .4185), (.002, .4252)]).segmentize(.03).coords)))
    rim = np.vstack([back([(.002, .4249)]), back([(.4756, .4182)]), bk([(.52, .4160), (.6600, .4020), (.7300, .3920)], 10), fl([(3.810, .3780), (3.6970, .3650), (3.4832, .3335), (3.2962, .3055), (3.18, .287)])]); R['valance'] = biggest(tail & Polygon(np.vstack([rim, rim[-1:] - [0, .5], [[rim[0, 0] + .1, rim[-1, 1] - .5]], rim[:1] + [.1, 0]])).buffer(0)); R['skirt'] = biggest(tail & Polygon(np.vstack([rim, rim[-1:] + [0, .16], [[rim[-1, 0], rim[0, 1] + .14]], [[rim[0, 0] + .1, rim[0, 1] + .14]], rim[:1] + [.1, 0]])).buffer(0)) - R['strip'] - R['hollow']
    R['skirt'] = biggest(R['skirt'] & Polygon(np.vstack([rim[:1] + [.1, -.3], rim[-1:] + [-.1, -.3], fl([(3.18, .430), (3.2881, .4457), (3.4813, .4752), (3.6967, .5045), (3.800, .5180)]), bk([(.6929, .5370), (.4743, .5500), (.002, .5640)]), back([(.002, .5640)]) + [.1, 0]])).buffer(0))
    R['red'] = tail_flat(back(np.array(LineString([(.002, .3928), (.5431, .3778), (.5433, .3545), (.002, .3736)]).segmentize(.05).coords))); R['clear'] = shut(back, [(.5490, .3775), (.7202, .3666), (.6981, .3471), (.5490, .3542)]); R['line'] = R['valance'] & LineString(rim).buffer(.0085)
    end = front(np.stack([np.full(12, .795), np.linspace(.740, .7845, 12)], 1)); glow = biggest(unary_union([shapely.affinity.translate(R['bar'], d, 0) for d in (0, -.05, -.10)]).buffer(-.0060) & R['bar']); R['day'], R['blink'] = biggest(glow & side_of(end, ahead)), biggest(glow & side_of(end + [.004, 0], behind))  # the light bar shines from one side of the car to the other; its ends are the indicators
    mid = np.vstack([bk([(.002, .8612), (.30, .8596), (.6007, .8550), (.7000, .8480)]), fl([(3.780, .8420), (3.710, .8370), (3.640, .8310), (3.612, .8265)], 10)]); R['thread'] = {k: LineString(mid).buffer(.0036, cap_style='flat') & R[k].buffer(-.004) for k in ('tail_lid', 'tail_side')}  # the thread of red one sees in the dark band while it is not lit
    cutat = back(np.stack([np.full(8, .642), np.linspace(.33, .39, 8)], 1)); R['reverse'], R['blink_R'] = (biggest(R['clear'] & side_of(cutat + [d, 0], way)) for d, way in ((.002, behind), (-.002, ahead)))
    R['gate_up'], R['gate_low'] = sorted(sorted((g for g in getattr(R['gate'] - R['tail'], 'geoms', [])), key=lambda g: -g.area)[:2], key=lambda g: -g.centroid.y)  # the lamp cuts the metal of the lid in two
    R['nose'], R['tail_whole'], B['body'] = nose, tail, body; return B, R, edges


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.42, fine=.0013, sag=.0028, bend=.14, rows='all'), dict(step=1.2, fine=.010, sag=.015, bend=.31, turn=.27, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    if not rows: return {}
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); many = rows == 'all'; body, band = [], []
    for h in 'FR':
        for k in ((.026, .050, .067, .084) if many else (.05,)): t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([AT[h][0] + (ARCH + k) * np.cos(t), AT[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .075 if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    x = np.linspace(.50, 2.42, 50); body += [(flank(np.stack([x, np.full(50, y)], 1)), .28 if many else .7) for y in ((.905, .83, .53, .455, .405) if many else (.47,))]
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5))); body += [(top(np.stack([np.linspace(-.80, .33, 30), np.full(30, z)], 1)), .22 if many else .5) for z in ((.18, .36, .53) if many else (.30,))]
    body += [(top(np.stack([np.linspace(1.12, 3.98, 40), np.full(40, z)], 1)), .19 if many else .6) for z in ((.17, .34, .50) if many else (.30,))]  # the arch across the roof
    if many: wing = np.stack([np.linspace(-.60, .45, 30), np.interp(np.linspace(-.60, .45, 30), [-.60, -.40, -.10, .45], [.745, .800, .845, .850])], 1); body.append((top(wing), .12))
    front = View(K, r, Z, Y, lambda P: P[..., 0] < .2); z = np.linspace(.004, .82, 40); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.0); w = np.linspace(.004, .80, 40)
    band += [(front(np.stack([z, np.full(40, y)], 1)), .11 if many else .25) for y in ((.735, .716, .700, .262, .232) if many else (.715,))] + [(back(np.stack([w, np.full(40, y) - .02 * (w / .8) ** 2], 1)), .12 if many else .25) for y in ((.955, .915, .80, .735, .690, .655, .630, .612, .505) if many else (.690, .625))]
    if many: lip = b.at(b.U[-1, S.row(7):])[0][:, [0, 2]]; lip = lip[(lip[:, 1] > .006) & (lip[:, 1] < .60)]; body += [(top(lip - [d, 0]), .09) for d in (.012, .040, .090)]; lip = r.at(r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])[0][:, [2, 1]]; lip = lip[(lip[:, 0] > .006) & (lip[:, 0] < .60)]; band += [(View(K, r, Z, Y, lambda P: P[..., 0] > 3.0)(lip - [0, d]), .09) for d in (.008, .026)]
    belt = b.U[:, S.row(5)]; body += [(belt[S.h * 7:S.h * 16] + [0, k], .12 if many else .5) for k in ((-.075, -.045, -.020, .006) if many else (0,))]
    if many: crease = b.U[:, S.row(7)]; body += [(crease[S.h:S.h * 12] + [0, k], .10) for k in (-.022, 0, .022)] + [(crease[S.h * 15:] + [0, k], .08) for k in (-.02, .02)] + [(belt[S.h * 5:S.h * 7] + [0, k], .09) for k in (-.045, -.015, .012)]
    return dict(body=body, ring=band)


def net(S, room, lo, hi, level):
    """the net of the mouths: thin bright lines that run across the car in steps (a short flat, down, a long flat, up again), the next line half a step aside, and under every long flat a ribbed gusset down to the next line -> parts of the left half"""
    c = S.ring; view = View(Sheets(S), c, Z, Y, lambda P: P[..., 0] < .2); room = room.buffer(0); wide, high = NODES['wide'], NODES['high'] / 2; half, long, drop, bar = .0055, .0200, .0105, .0017; out, T = [], []; rows = int((hi - lo) / high) + 2
    for j in range(rows):
        y = lo + j * high; z0 = (j % 2) * wide / 2
        for i in range(-1, int(.92 / wide) + 1): z = z0 + (i + .5) * wide; T.append([(z - long * .92, y - drop - .0030), (z + long * .92, y - drop - .0030), (z + half, y - high + .0020), (z - half, y - high + .0020)] if not level else [(z - .027, y - drop + .002), (z + .027, y - drop + .002), (z, y - high)])
        if level: continue
        q = np.array([(z0 + i * wide + u, y - d) for i in range(-1, int(.92 / wide) + 1) for u, d in ((-half, 0), (half, 0), (wide / 2 - long, drop), (wide / 2 + long, drop))]); l = LineString(q[(q[:, 0] > -.03) & (q[:, 0] < .92)]) & Polygon([(0, 0), (.9, 0), (.9, 1), (0, 1)])
        for g in getattr(l, 'geoms', [l]):
            u = LineString(view(np.array(g.coords))) & room
            for g in (g for g in getattr(u, 'geoms', [u]) if g.geom_type == 'LineString' and g.length > .012):
                P, N = c.at(np.array(g.coords)); way = unit(np.cross(N, np.gradient(P, axis=0))); way *= np.where(way[:, 1:2] < 0, -1, 1); out.append(dict(sheet('net', np.stack([P + way * bar - N * .0065, P - way * bar - N * .0065], 1), name='front', out=lambda p, N=N: np.repeat(N, 2, 0)), N=unit(np.stack([N * .75 + way * .66, N * .75 - way * .66], 1)).reshape(-1, 3)))
    T = np.array(T); m = T.shape[1]; T = T[(T[..., 0].max(1) > .004) & (T[..., 0].max(1) < .92)]; T[..., 0] = np.maximum(T[..., 0], 0); u = view(T.reshape(-1, 2)).reshape(-1, m, 2); u = u[[room.contains(Point(q.mean(0))) for q in u]]; inside = np.array([[room.contains(Point(p)) for p in t] for t in u]); u = np.where(inside[..., None], u, u.mean(1, keepdims=True) * .55 + u * .45)
    P, N = c.at(u.reshape(-1, 2)); P = P - N * .0085; F = np.arange(len(P)).reshape(-1, m); F = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]) if m == 4 else F; f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); F = np.where((f * N[F[:, 0]]).sum(1, keepdims=True) < 0, F[:, ::-1], F); return out + [dict(role='mesh', P=P, N=unit(N + [0, .45, 0]), F=F, name='front')]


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


    # ---- the regions that lie in the skin itself, with points they agree on
    flat = dict(body=tiled(B['body'], dict(dloF=B['dlo'] & B['doorF'], dloR=B['dlo'] & B['doorR'], opera=B['opera'], back=B['back'], shield=B['shield'], doorF=B['doorF'] - B['dlo'], doorR=B['doorR'] - B['dlo'], sill=B['sill'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], side=B['side'] - B['dlo'])),
                ring=tiled(R['nose'], {k: R[k] for k in ('bar', 'house', 'grille', 'intake', 'band', 'lip', 'chin')} | dict(front=R['nose'])) | tiled(R['tail_whole'], {k: R[k] for k in ('tail_lid', 'tail_side', 'strip', 'hollow', 'valance', 'skirt', 'gate_up', 'gate_low', 'corner')} | dict(rear=R['tail_whole']))); lines = {}
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k not in ('dloF', 'dloR')} | dict(dlo=biggest(shapely.union_all([flat['body'][k] for k in ('dloF', 'dloR')], grid_size=GRID)))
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
    b, r = flat['body'], flat['ring']; metal = dict(body=['hood', 'fender', 'lid', 'doorF', 'doorR', 'side', 'sill'] + (['roof'] if roof == 'paint' else []), ring=['front', 'chin', 'gate_up', 'gate_low', 'corner', 'rear', 'skirt']); of = dict(chin='front', gate_up='lid', gate_low='lid', corner='side', sill='side', skirt='rear')
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', r['chin'], 'front'); cut('paint', 'ring', group(r, ['gate_up', 'gate_low', 'corner', 'rear']), 'rear'); cut('paint', 'ring', group(r, ['skirt', 'hollow']), 'rear')
    else:
        for chart, A in flat.items():
            names = metal[chart]; pairs = [(m, n) for i, m in enumerate(names) for n in names[i + 1:]] + ([('roof', 'side')] if chart == 'body' and roof != 'paint' else []); pairs = [p for p in pairs if set(p) not in ({'side', 'sill'}, {'fender', 'sill'}, {'corner', 'rear'}, {'front', 'chin'}, {'skirt', 'rear'})]; seams = [A[m].boundary & A[n].boundary for m, n in pairs]
            for n, e, k in lines[chart]:  # the lines between the charts: a gap in front all along, behind only between the bumper and the side
                q = np.array(k); y = getattr(S, chart).at(q)[0]
                if n in ('top F', 'seam F'): seams.append(LineString(q))
                elif n == 'seam R' and (y[:, 0] < 3.565).sum() > 1: seams.append(LineString(q[y[:, 0] < 3.565]))
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            if chart == 'body' and not level:
                flap = straight(K, 'body', B['flap'].simplify(thin)); A['side'] = A['side'] - flap; grips = {n: g.simplify(thin * .5) for n, g in B['grips'].items()}; seams = unary_union([seams, flap.boundary, *(g.boundary for g in grips.values())]); cut('paint', chart, flap, 'side', seam=flap.boundary); K.flap = S.body.at(np.array(flap.exterior.segmentize(.004).coords))[0]
                for n, g in grips.items(): A[n] = A[n] - g; cut('paint', chart, g, n, seam=g.boundary)
            for n in names: cut('paint', chart, A[n], of.get(n, n), seam=seams)
    if roof != 'paint': cut(roof, 'body', b['roof'], 'roof')
    # ---- glass and what frames it
    if whole: cut('bright', 'body', b['dlo'] - straight(K, 'body', B['dlo'].buffer(-.010).simplify(thin)), 'side'); cut('glass', 'body', b['dlo'], 'side', .004); cut('glass', 'body', b['opera'], 'side', .002); cut('glass', 'body', b['shield'], 'shield', .003); cut('glass', 'body', b['back'], 'back', .003, piece='glass_R')
    else:
        for n, g, panes in (('doorF', b['dloF'], [B['pane_F']]), ('doorR', b['dloR'], [B['pane_R'], B['pane_S']]), ('side', b['opera'], [B['pane_Q']])): panes = [p.simplify(thin) for p in panes]; cut('gloss', 'body', g - unary_union([p.buffer(-.004) for p in panes]), n, .003); [cut('glass', 'body', p, n, .007) for p in panes]
        for n, g, whole_, by, piece in (('shield', b['shield'], B['shield'], .022, 'glass_F'), ('back', b['back'], B['back'], .034, 'glass_R')): clear = straight(K, 'body', K.narrowed('body', whole_, by).simplify(thin)); cut('gloss', 'body', straight(K, 'body', biggest(g - clear)), n, .002, piece=piece); cut('glass', 'body', straight(K, 'body', biggest(K.narrowed('body', whole_, by - .003).simplify(thin) & g)), n, .0035, piece=piece)
        frame = B['dlo'].buffer(.0025) - B['dlo'].buffer(-.0060); doors = dict(doorF=B['doorF'], doorR=B['doorR'])
        for n, g in doors.items():
            for p in (q for q in getattr(frame & g, 'geoms', [frame & g]) if isinstance(q, Polygon) and q.area > 2e-4): cut('chrome', 'body', p, n, -.0018, size=.008, own=thin); K.parts[-1]['N'] = unit(K.parts[-1]['N'] + [0, .55, 0])  # rounded: its upper side shows the sky
        for n, g in dict(doors, fender=B['fender']).items():  # the black strip low along the side
            for p in (q for q in getattr(B['strip'] & g, 'geoms', [B['strip'] & g]) if isinstance(q, Polygon) and q.area > 3e-3): cut('gloss', 'body', p, n, -.0022, size=.045, own=thin); (wall('gloss', 'body', p.buffer(.0006).simplify(thin), .003, n, top=-.0022) if not level else None)
    if whole: cut('gloss', 'body', straight(K, 'body', B['strip'].simplify(thin)), 'side', -.007)
    cut('trim', 'body', b['cowl'], 'cowl', .004); cut('gloss', 'ring', r['band'], 'front'); cut('trim', 'ring', r['lip'], 'front', .003); cut('gloss', 'ring', r['strip'], 'rear', .002); cut('trim', 'ring', r['valance'], 'rear', .004)
    # ---- the mouth: one dark opening with the net and the headlamps in it, and the lower opening
    deep = (.075, .050, .012)[level]; room = straight(K, 'ring', r['grille'])
    if whole: cut('mesh_low', 'ring', r['grille'], 'front', deep); cut('mesh_low', 'ring', r['intake'], 'front', deep)
    else:
        k = len(K.parts); cut('void', 'ring', room, 'front', deep); wall('trim', 'ring', room, deep, 'front'); hollow(K, r['intake'], deep)
        for p in K.parts[k:]: p['P'][:, 1] = np.maximum(p['P'][:, 1], .262)  # what lies behind the lower mouth does not hang out below the chin
        edge = straight(K, 'ring', biggest((R['grille'] - K.narrowed('ring', R['open'], .0062)) & r['grille']).simplify(thin * .5)); cut('smoke', 'ring', edge, 'front', -.0010, size=.006); K.parts[-1]['N'] = unit(K.parts[-1]['N'] + [0, .5, 0])
        plate = Polygon(View(K, S.ring, Z, Y, lambda P: P[..., 0] < .2)(np.array([(.002, .545), (.255, .545), (.255, .438), (.002, .438)])) - [[.05, 0], [0, 0], [0, 0], [.05, 0]])  # nothing of the net behind the number plate
        K.parts += net(S, (r['grille'] - plate).buffer(.002), NODES['upper'] - NODES['high'] * 6, .71, level) + net(S, r['intake'].buffer(.002), NODES['lower'] - NODES['high'] * 3, .42, level)
        eye = straight(K, 'ring', biggest(R['eye'] & R['nose'])); cut('gloss', 'ring', eye, 'front', .004, own=thin); (wall('gloss', 'ring', eye, .020, 'front', top=.004) if not level else None)
    # ---- the lamps in front: the light bar under the edge of the hood; the headlamps at both ends of the mouth, each a lens in a ring of dark metal
    deep = (.022, .018, .010)[level]; cut('dark', 'ring', r['bar'], 'front', deep, piece='lamp')
    if not level: wall('gloss', 'ring', r['bar'], deep, 'front', 'lamp')
    if not whole: K.cover('ring', r['bar'].simplify(thin), 'front', .001, 0)
    if not level: cut('dark', 'ring', rim_of(r['bar'].simplify(thin), .0035, -1), 'front', .0026, piece='lamp', size=.0035)
    cut('day', 'ring', straight(K, 'ring', R['day']), 'front', (.007, .009, -.002)[level], piece='lamp', own=thin); cut('turn', 'ring', R['blink'], 'front', (.007, .009, -.002)[level], piece='lamp', own=thin)
    I, lens = R['inner'], R['lens'].simplify(thin * .6)
    if whole: cut('gloss', 'ring', r['house'], 'front', .004, piece='lamp'); cut('low', 'ring', I['low'].buffer(.006), 'front', .001, piece='lamp', own=thin); cut('high', 'ring', I['high'].buffer(.006), 'front', .001, piece='lamp', own=thin)
    else:
        house = r['house']; cut('smoke', 'ring', biggest(house - lens), 'front', .0030, piece='lamp'); K.parts[-1]['N'] = unit(K.parts[-1]['N'] + [0, .25, 0]); wall('gloss', 'ring', house, .012, 'front', 'lamp') if not level else None
        floor = .055 if not level else .030; cut('dark', 'ring', lens, 'front', floor, piece='lamp'); wall('gloss', 'ring', lens, floor, 'front', 'lamp', top=.0025); K.cover('ring', lens, 'front', .0065, 0 if level else .004)
        for role in ('low', 'high'): (cut('silver', 'ring', I[role].buffer(.0045, join_style='mitre') - I[role].buffer(-.0004), 'front', .020, piece='lamp', own=thin * .5) if not level else None); cut(role, 'ring', I[role], 'front', .022, piece='lamp', own=thin)
        if not level: [cut('silver', 'ring', I[f'shelf{k}'], 'front', .026, piece='lamp', size=.003, own=thin * .4) for k in range(3)]
    # ---- the tail: the band across the whole width, the bed of the plate, the red strip and the clear lamps low in the bumper
    for part in ('lid', 'side'):
        g = r['tail_' + part]; field = R['tail_' + part]; field = field - rim_of(field, .0062, 1 if part == 'lid' else 0); cut('dark', 'ring', g, part, (.022, .016, .006)[level], piece='lamp')
        if not whole: wall('gloss', 'ring', g, (.022, .016)[level], part, 'lamp'); K.cover('ring', g.simplify(thin), part, .001, 0)
        if not level: cut('dark', 'ring', rim_of(g.simplify(thin), .0035, 1 if part == 'lid' else 0), part, .0026, piece='lamp', size=.0035)
        field = biggest(field); cut('band', 'ring', field, part, .008 if not whole else .001, piece='lamp', own=thin); cut('marker', 'ring', biggest(R['thread']['tail_' + part]), part, .0055 if not whole else -.001, piece='lamp', own=thin * .6)
    if not whole: bed(K, r['hollow']); cut('silver', 'ring', straight(K, 'ring', biggest(R['line'] & r['valance'])), 'rear', -.0010, size=.008, own=thin); K.parts[-1]['N'] = unit(K.parts[-1]['N'] + [0, .4, 0])
    cut('marker', 'ring', straight(K, 'ring', R['red']), 'rear', .001, size=.022, own=thin); cut('reverse', 'ring', R['reverse'], 'rear', .001, own=thin); cut('turn', 'ring', R['blink_R'], 'rear', .001, own=thin)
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


def rim_of(g, wide, way):
    """the edge of a lamp, `wide` metres of it, but none in the middle of the car, where the lamp goes on into the other half (way: -1 in front, 1 behind, 0: it ends before the middle)"""
    return g - unary_union([shapely.affinity.translate(g, way * d, 0) for d in (0, .03, .06)]).buffer(-wide, join_style='mitre')


def hollow(K, g, deep):
    """the lower opening: `deep` in the middle, shallow at its ends round the corner of the car, where one looks along the skin and would see past a deep floor"""
    c = K.S.ring; q, mid = K.rim(c, g.exterior); P, N, go = K.outward(c, q, mid); depth = lambda P, N=None: deep + (.014 - deep) * smooth((P[..., 2] - .52) / .22); K.cut('void', 'ring', g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name='front', follow=False)
    n = len(q); k = np.nonzero(mid == 0)[0]; k1 = (k + 1) % n; K.add('trim', np.concatenate([P, P - N * depth(P)[:, None]]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, k1, k1 + n], 1), np.stack([k, k1 + n, k + n], 1)]), 'front')


def bed(K, g):
    """the hollow the number plate lies in: a facet that goes in 50 mm at its lower edge and 72 mm under the black strip"""
    c = K.S.ring; q, mid = K.rim(c, g.exterior); P, N, go = K.outward(c, q, mid); depth = lambda P, N=None: .050 + .022 * smooth((P[..., 1] - .42) / .14); K.cut('paint', 'ring', g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name='rear', follow=False)
    n = len(q); k = np.nonzero(mid == 0)[0]; k1 = (k + 1) % n; K.add('paint', np.concatenate([P, P - N * depth(P)[:, None]]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, k1, k1 + n], 1), np.stack([k, k1 + n, k + n], 1)]), 'rear')


if __name__ == '__main__':  # python panels.py <picture>: the regions as a drawing, to see that they fit together
    import sys, shape
    from PIL import Image, ImageDraw
    S = shape.surface(relief=RELIEF); print(S.look()); B, R, _ = outlines(S); im = Image.new('RGB', (2100, 1500), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4)
    for A, oy, ox, k in ((B, 760, 400, 400), (R, 1330, 30, 420)):
        for n, g in A.items():
            if isinstance(g, dict) or n in ('body', 'nose', 'tail_whole', 'open'): continue
            for p in [q for h in (g if isinstance(g, list) else [g]) for q in getattr(h, 'geoms', [h])]:
                if p.area > 1e-6: d.polygon([(ox + (x - (2.6 if A is R and x > 3 else 0)) * k, oy - y * k) for x, y in p.exterior.coords], fill=tuple(rng.integers(90, 235, 3).tolist()), outline='black')
        for n, g in A.items(): print(n, *([g.geom_type, round(g.area, 4), g.is_valid] if hasattr(g, 'area') else ['-']), end='; ')
    im.save(sys.argv[1])
