"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places in space seen from one side (from above, from the side, from in front), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them."""
import numpy as np
from shape import COLUMNS, HUB, STATIONS  # first: it knows where made/ is
import shapely
from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, polygonize, unary_union
from scipy.spatial import cKDTree
from sheet import Sheets, even, grown, soft
from surface import smooth, unit

ARCH = .342  # radius of the openings for the wheels
X, Y, Z = np.eye(3)


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """a rounded lip round each wheel opening"""
    out = np.zeros(P.shape[:-1])
    for h in 'FR':
        d = P[..., :2] - HUB[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH
        out += .010 * smooth((.075 - far) / .050) * smooth((far + .08) / .02) * smooth((P[..., 1] - .235) / .10)
    return out * smooth((P[..., 2] - .56) / .12)


def waist(P, N):
    """low on the doors the side draws in and comes out again over the sill"""
    x, y = P[..., 0], P[..., 1]
    return -.010 * smooth((x - .42) / .22) * smooth((1.98 - x) / .25) * np.exp(-((y - .405) / .062) ** 2) * smooth((P[..., 2] - .6) / .1)


GRIP = (1.545, .842, .045)  # where the grip of the door lies: x, y, how it leans


def bowl(P, N):
    """what the hand goes into behind the grip"""
    u, v = P[..., 0] - GRIP[0], P[..., 1] - GRIP[1] - (P[..., 0] - GRIP[0]) * GRIP[2]
    return -.013 * smooth((1 - np.sqrt((u / .088) ** 2 + (v / .032) ** 2)) / .55) * smooth((P[..., 2] - .6) / .1)


RELIEF = (flare, waist, bowl)


class View:
    """the skin seen along one direction: places (a, b) of the picture -> places on the chart. The part of the skin that is looked at is where `on` is true"""
    def __init__(s, sheets, chart, a, b, on):
        s.K, s.c, s.a, s.b = sheets, chart, np.asarray(a, float), np.asarray(b, float); keep = on(chart.P)
        s.u = chart.U[keep]; s.tree = cKDTree(np.stack([chart.P[keep] @ s.a, chart.P[keep] @ s.b], 1))

    def __call__(s, *q):
        q = np.asarray(q[0] if len(q) == 1 else q, float).reshape(-1, 2); u = s.u[s.tree.query(q)[1]].copy()
        for _ in range(14):
            P, _, Pu, Pv = s.K.frame(s.c, u); r = q - np.stack([P @ s.a, P @ s.b], 1)
            J = np.stack([np.stack([Pu @ s.a, Pv @ s.a], 1), np.stack([Pu @ s.b, Pv @ s.b], 1)], 1)
            u = u + np.clip(np.linalg.solve(J + np.eye(2) * 1e-9, r[..., None])[..., 0], -.03, .03)
        return u


def curve(q, n=60):
    """a smooth line through a few places"""
    from scipy.interpolate import splev, splprep
    q = np.asarray(q, float); t, _ = splprep(q.T, s=0, k=min(3, len(q) - 1)); return np.stack(splev(np.linspace(0, 1, n), t), 1)


def ring(q, n=160):
    """a smooth closed line through a few places"""
    from scipy.interpolate import splev, splprep
    q = np.asarray(q, float); t, _ = splprep(np.vstack([q, q[:1]]).T, s=0, k=3, per=True); return np.stack(splev(np.linspace(0, 1, n + 1)[:-1], t), 1)


def side_of(q, way, by=.6):
    """all that lies on one side of a line on the paper"""
    q = grown(np.asarray(q, float), by); return Polygon(np.vstack([q, q[::-1] + np.asarray(way, float) * 6])).buffer(0)


def biggest(g):
    return max((p for p in g.geoms if isinstance(p, Polygon)), key=lambda p: p.area, default=Polygon()) if hasattr(g, 'geoms') else g


ACORN = [(0, .098), (.040, .092), (.074, .070), (.088, .038), (.084, .004), (.066, -.040), (.036, -.078), (0, -.098), (-.036, -.078), (-.066, -.040), (-.084, .004), (-.088, .038), (-.074, .070), (-.040, .092)]


def cap(o, at=.030, dip=.012):
    """the part of an acorn above the brim of its cap"""
    x = np.linspace(-.2, .2, 41); return o & Polygon(np.vstack([np.c_[x, at - dip * (1 - (x / .09) ** 2)], [[.2, .4], [-.2, .4]]]))


def brow(c, inset=.008, wide=.012, foot=.044):
    """the day lamp: a narrow arch along the edge of the cap. A cap that shines as a whole is a white patch by day, for the light of a day lamp is given for each point of it, not for the lamp"""
    return biggest(biggest(c.buffer(-inset)) - c.buffer(-inset - wide) - Polygon([(-.3, -.3), (.3, -.3), (.3, foot), (-.3, foot)]))


HEAD = dict(at=(.556, .640), turn=.50, size=1.20)   # middle of the lamp (across the car, height), how far it is turned outwards (radians) and its size
TAIL = dict(at=(.648, .738), turn=.62, size=1.06)


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); front = View(K, r, Z, Y, lambda P: (P[..., 0] < .2)); back = View(K, r, Z, Y, lambda P: P[..., 0] > 2.2)
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    # ---- on top: hood, cowl, windscreen, roof, tailgate
    hood_side = top(curve([(-.48, .478), (-.30, .553), (0, .612), (.20, .640), (.36, .655)])); hood_rear = top(curve([(.312, .002), (.316, .2), (.334, .4), (.364, .55), (.398, .66)])); low = top(curve([(.362, .002), (.367, .2), (.386, .4), (.418, .56), (.442, .64)]))
    high = top(curve([(.906, .002), (.911, .2), (.930, .38), (.952, .50), (.968, .56)])); edge = top(curve([(.22, .588), (.40, .596), (.58, .630), (.76, .612), (.92, .574), (1.02, .556)]))
    rail = top(curve([(.92, .570), (1.2, .560), (1.7, .554), (2.2, .552), (2.46, .548)])); gate_top = top(curve([(2.478, .002), (2.474, .2), (2.458, .4), (2.436, .56)])); gate_side = top(curve([(2.42, .545), (2.58, .551), (2.72, .556), (2.84, .552)]))
    B['hood'] = DB & side_of(hood_side, up) & side_of(hood_rear, ahead); B['cowl'] = DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)
    B['shield'] = DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1); B['roof'] = biggest(DB & side_of(high, behind) & side_of(gate_top, ahead) & side_of(rail, up))
    def rounded(g, by): w, d = K.over(b, g); return biggest(soft(w, by) & d)
    B['shield'] = rounded(B['shield'], .022); B['gate'] = biggest(DB & side_of(gate_top, behind) & side_of(gate_side, up))
    g = [top(curve(q)) for q in ([(2.572, .002), (2.570, .2), (2.558, .4), (2.545, .52)], [(2.50, .475), (2.64, .498), (2.76, .512), (2.86, .515)], [(2.862, .002), (2.859, .2), (2.846, .4), (2.826, .54)])]
    B['back'] = rounded(biggest(DB & side_of(g[0], behind) & side_of(g[1], up) & side_of(g[2], ahead)), .040)
    # ---- the side: windows, door, wheels
    window = Polygon(flank(ring([(.640, .985), (.622, 1.012), (.700, 1.108), (.830, 1.212), (1.02, 1.312), (1.24, 1.366), (1.50, 1.384), (1.80, 1.378), (2.06, 1.346), (2.25, 1.284), (2.365, 1.190), (2.405, 1.085), (2.370, 1.014), (2.25, 1.000), (1.9, .996), (1.5, .988), (1.1, .981), (.80, .977)]))).buffer(0)
    B['dlo'] = soft(window, .018); B['clear'] = B['dlo'].buffer(-.013); post = flank(curve([(1.665, .60), (1.672, .90), (1.668, 1.2), (1.655, 1.44)])); inner = lambda d: side_of(post + [d, 0], ahead if d < 0 else behind)
    B['pane_F'], B['pane_Q'] = B['clear'] & inner(-.030), B['clear'] & inner(.040); under = flank(curve([(.60, 1.030), (.75, 1.020), (1.2, 1.022), (1.8, 1.034), (2.2, 1.040), (2.45, 1.050)])); B['strip'] = biggest((B['dlo'].buffer(.004) - B['dlo'].buffer(-.0085)) & side_of(under, down))
    gap = flank(curve([(.520, .235), (.507, .32), (.500, .50), (.512, .70), (.545, .87), (.577, .955), (.604, 1.002), (.645, 1.052)])); close = flank(curve([(1.560, .235), (1.602, .32), (1.648, .50), (1.670, .70), (1.674, .90), (1.672, 1.0), (1.668, 1.06)])); foot = flank(curve([(.45, .256), (.8, .250), (1.2, .250), (1.7, .256)]))
    lower = biggest(side_of(gap, behind) & side_of(close, ahead) & side_of(foot, up) - side_of(flank(curve([(.45, 1.022), (1.0, 1.030), (1.8, 1.040)])), up)); B['door'] = biggest((soft(lower, .030) | (B['dlo'].buffer(.013) & inner(-1e-4))) & DB); B['door'] = soft(B['door'], .008)
    turn = np.linspace(-.30, np.pi + .30, 80); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the bumpers end: from the corner of the lamp down to the opening for the wheel. The same line on both charts
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {'F': curve([P0, (-.354, .722), (-.326, .640), (-.262, .535), (-.20, .45)]), 'R': curve([P1, (2.740, .800), (2.718, .700), (2.655, .550), (2.60, .45)])}; ends = {}
    for h, s in (('F', -1), ('R', 1)): q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([b.U[0 if s < 0 else -1, S.row(7)], q, [q[-1] + [0, -.8], [q[-1][0] + s * 2, -2], [q[-1][0] + s * 2, b.U[0 if s < 0 else -1, S.row(7)][1]]]])).buffer(0)
    edges = {'top F': (b.U[0, S.row(7):], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, S.row(7):], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, S.row(7) if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; fend = np.vstack([gap[flank_y(b, gap) < .925], top(curve([(.548, .737), (.495, .713), (.430, .676), (.396, .656), (.33, .61)], 20))]); fender = biggest(side_of(fend, ahead, .3) & body - B['hood'] - B['cowl'] - B['shield'])
    B['sill'] = biggest(body & side_of(foot, down)); B['fender'] = biggest(fender - B['sill'])
    B['side'] = biggest(body - unary_union([B[k] for k in ('hood', 'cowl', 'shield', 'roof', 'gate', 'door', 'fender', 'sill')]))
    rest = body - unary_union([B[k] for k in ('hood', 'cowl', 'shield', 'roof', 'gate', 'door', 'fender', 'sill', 'side')]); B['sill'] = biggest(unary_union([B['sill'], *[p.buffer(1e-5) for p in getattr(rest, 'geoms', [rest]) if p.area > 1e-5]]))
    # ---- the band round the car
    tip = {'F': r.U[0], 'R': r.U[-1]}; cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); nose, tail = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes)
    def lamp(view_at, place, sign):
        """an acorn seen along the way the lamp looks"""
        t = place['turn']; look = View(K, r, [sign * np.sin(t), 0, np.cos(t)], Y, view_at); m = K.S.ring.at((front if sign > 0 else back)(place['at']))[0][0]; at = np.array([m @ look.a, m @ look.b])
        o = Polygon(ring(np.array(ACORN), 96) * place['size']); lay = lambda g: Polygon(look(np.array(g.segmentize(.006).exterior.coords)[:-1] + at), [look(np.array(i.coords)[:-1] + at) for i in g.interiors]).buffer(0); return o, lay
    o, lay = lamp(lambda P: P[..., 0] < .1, HEAD, 1); c = cap(o); nut = biggest(o - c); lens = Polygon(ring([(.046 * np.cos(a), .046 * np.sin(a) - .016) for a in np.linspace(0, 2 * np.pi, 13)[:-1]], 48))
    R['head'] = lay(o); R['head_day'] = lay(brow(c)); R['head_ring'] = lay(lens.buffer(.010) - lens.buffer(-.001)); R['head_low'] = lay(lens); R['head_high'] = lay(Polygon(ring([(.013 * np.cos(a), .013 * np.sin(a) - .0835 * HEAD['size'] + .012) for a in np.linspace(0, 2 * np.pi, 9)[:-1]], 24)) & o.buffer(-.004))
    o, lay = lamp(lambda P: P[..., 0] > 2.2, TAIL, -1); c = cap(o); nut = biggest(o - c); inner_nut = biggest(nut.buffer(-.024)); R['tail'] = lay(o)
    R['tail_band'] = lay(biggest(c.buffer(-.007)).buffer(-.004).buffer(.004)); R['tail_loop'] = lay(biggest(nut.buffer(-.006)) - inner_nut.buffer(.006)); R['tail_slat'] = lay(inner_nut)
    R['intake'] = DR & Polygon(mirrored(front, r, curve([(.002, .345), (.20, .348), (.36, .355), (.47, .358), (.520, .340), (.512, .306), (.44, .280), (.30, .268), (.15, .264), (.002, .262)], 90))).buffer(0)
    R['chin'] = nose & side_of(front(curve([(.002, .226), (.3, .227), (.6, .236), (.70, .245)])), down)
    gate = np.vstack([back(curve([(.552, .885), (.545, .80), (.535, .70), (.520, .625)], 30)), back(curve([(.490, .600), (.3, .592), (.002, .590)], 30))]); R['gate'] = tail & Polygon(np.vstack([gate[:1] + [0, .4], gate, gate[-1:] + [.4, 0], [[gate[-1][0] + .4, gate[0][1] + .4]]])).buffer(0)
    R['apron'] = tail & side_of(back(curve([(.72, .395), (.58, .372), (.3, .365), (.002, .365)])), down); R['mark'] = Polygon(back(ring([(.590, .452), (.640, .455), (.690, .458), (.694, .436), (.640, .430), (.590, .428)], 40))).buffer(0)
    R['front'] = nose - R['head'] - R['intake'] - R['chin']; R['corner'] = biggest(tail & side_of(back(curve([(.76, .612), (.65, .606), (.50, .600), (.45, .600)])), up) - R['gate']); R['rear'] = biggest(tail - R['gate'] - R['corner'] - R['apron'] - R['mark'])
    R['nose'], R['tail_whole'] = nose, tail; B['body'] = body; R['corner'] = R['corner'] - R['tail']; return B, R, edges


GRID = 2e-5


def tiled(whole, regions):
    """the same regions so that they fill `whole` and never overlap: the first ones take what they claim, slivers left between them go to the neighbour they touch most"""
    whole = set_precision(whole, GRID); out, used = {}, Polygon()
    for n, g in regions.items(): out[n] = biggest(shapely.difference(biggest(shapely.intersection(biggest(set_precision(g, GRID)), whole, grid_size=GRID)), used, grid_size=GRID)); used = shapely.union(used, out[n], grid_size=GRID)
    for _ in range(3):
        rest = shapely.difference(whole, shapely.union_all(list(out.values()), grid_size=GRID), grid_size=GRID); left = [p for p in getattr(rest, 'geoms', [rest]) if isinstance(p, Polygon) and p.area > 0]
        if not left: break
        for p in left: n = max(out, key=lambda k: p.boundary.intersection(out[k].boundary.buffer(GRID)).length); out[n] = biggest(shapely.union(out[n], p, grid_size=GRID))
    return out


def flank_y(c, q): return c.at(q)[0][:, 1]


def mirrored(view, c, q):
    """an outline that starts and ends in the middle of the car, closed on the paper behind the middle"""
    u = view(q); return np.vstack([u, u[-1:] - [.1, 0], u[:1] - [.1, 0]])


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.42, fine=.0013, sag=.0028, bend=.14, rows='all'), dict(step=.8, fine=.005, sag=.009, bend=.18, turn=.16, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    if not rows: return {}
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); many = rows == 'all'; body, band = [], []
    for h in 'FR':
        for k in ((.028, .050, .074) if many else (.045,)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .085 if many else .26; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    x = np.linspace(.50, 1.95, 40); body += [(flank(np.stack([x, 0 * x + y], 1)), .26 if many else .6) for y in ((.335, .405, .475) if many else (.405,))]
    if many:
        for k in (1.03, .55): t = np.linspace(0, 2 * np.pi, 41); u, v = .088 * k * np.cos(t), .032 * k * np.sin(t); body.append((flank(np.stack([GRIP[0] + u, GRIP[1] + v + u * GRIP[2]], 1)), .045))
    if many:  # rows across the tail: it is nearly flat, so there light shows every turn of a triangle
        for c, to, ys in ((b, body, (.985, 1.035)), (r, band, (.895, .845, .770, .690))):
            tail = View(K, c, Z, Y, lambda P: P[..., 0] > 2.45); to += [(tail(np.stack([np.linspace(.004, .60, 40), 0 * np.linspace(0, 1, 40) + y], 1)), .15) for y in ys]
    belt = b.U[:, S.row(5)]; body += [(belt[S.h * 5:S.h * 15] + [0, k], .14 if many else .5) for k in ((-.022, .008) if many else (0,))]
    return dict(body=body, ring=band)


class Cut(Sheets):
    """sheets whose outlines have been made ready before (agreed): their points are taken as they are, so that two sheets share every point of the line between them"""
    def rim(s, c, ring_):
        q = np.array(ring_.coords)[:-1]; q = q if ring_.is_ccw else q[::-1]; M = [LineString(m) for m in s.middle(c)]; onm = lambda p, by=4e-5: min(m.distance(Point(p)) for m in M) < by
        ends = [onm(a) for a in q]; inner, s.sag = s.sag, s.edge_sag; D = s.divide(c, q, np.roll(q, -1, 0)); s.sag = inner; out, flag = [], []  # an outline is divided alike whatever lies within it
        for i, (a, b) in enumerate(zip(q, np.roll(q, -1, 0))):
            on = ends[i] and ends[(i + 1) % len(q)] and onm((a + b) / 2, s.loose * 1.5); m = min(M, key=lambda m: m.distance(Point((a + b) / 2)))
            for k in range(D[i]): p = a + (b - a) * k / D[i]; out.append(m.interpolate(m.project(Point(p))).coords[0] if on and k else p); flag.append(on)
        return np.array(out, float), np.array(flag)


    def divide(s, c, a, b):
        """into how many equal pieces straight lines on the paper (from the points a to the points b) have to go so that none of them leaves the skin by more than the sag, the same from both ends; and as many more as the slope
        of the skin asks along the line: under the windows it turns within a hand's breadth, and a long side shows as a stain"""
        f = np.linspace(0, 1, 25)[None, :, None]; A = c.at((a[:, None] + (b - a)[:, None] * f).reshape(-1, 2))[0].reshape(-1, 25, 3); most = np.ceil(np.hypot(*(b - a).T) / s.step).astype(int); D = []
        for P, m in zip(A, most):
            for n in (1, 2, 3, 4, 6, 8, 12):
                k = np.linspace(0, 24, n + 1); C = np.stack([np.interp(np.arange(25), k, np.interp(k, np.arange(25), P[:, i])) for i in range(3)], 1)
                if n >= m and np.linalg.norm(P - C, axis=1).max() <= s.sag * 1.05: break
            D.append(max(n, m))
        if not s.turn: return D
        t = np.linspace(0, 1, 25); N = c.at((a[:, None] + (b - a)[:, None] * t[None, :, None]).reshape(-1, 2))[1].reshape(-1, 25, 3); long = np.linalg.norm(c.at(b)[0] - c.at(a)[0], axis=1); out = []
        for M, d, l in zip(N, D, long):
            for n in (1, 2, 3, 4, 6):
                k = np.linspace(0, 24, n + 1); m = unit(np.stack([np.interp(np.arange(25), k, np.interp(k, np.arange(25), M[:, i])) for i in range(3)], 1))
                if l / n < .05 or np.linalg.norm(M - m, axis=1).max() <= s.turn: break
            out.append(max(n, d))
        return out


def straight(K, chart, g, by=.004):
    """a region whose edge along the middle of the car lies on it exactly: narrowing and thinning leave it a millimetre off, and the two halves would not meet"""
    M = [LineString(m) for m in K.middle(getattr(K.S, chart))]
    def snap(r): return [next((m.interpolate(m.project(Point(p))).coords[0] for m in M if m.distance(Point(p)) < by), p) for p in r.coords]
    return biggest(Polygon(snap(g.exterior), [snap(i) for i in g.interiors]).buffer(0))


def picked(P, fine):
    """which points of a line in space are enough for it to stay within `fine` of itself"""
    keep = {0, len(P) - 1}; todo = [(0, len(P) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2: continue
        d = P[b] - P[a]; t = np.clip((P[a:b + 1] - P[a]) @ d / max(d @ d, 1e-12), 0, 1); off = np.linalg.norm(P[a:b + 1] - P[a] - t[:, None] * d, axis=1); k = int(off.argmax())
        if off[k] > fine: keep.add(a + k); todo += [(a, a + k), (a + k, b)]
    return sorted(keep)


def chains(regions, borders):
    """the lines between the regions, cut where three of them meet and where one joins, leaves or ends a border with the other chart -> [points]"""
    lines = linemerge(shapely.unary_union([g.boundary for g in regions.values()], grid_size=GRID)); corners = np.array([B.coords[k] for B in borders for k in (0, -1)]); out = []
    for l in getattr(lines, 'geoms', [lines]):
        q = np.array(l.coords); P = shapely.points(q); on = np.array([shapely.distance(B, P) < 1e-4 for B in borders]); ends = np.linalg.norm(corners[:, None] - q, axis=-1).min(0) < 1e-4
        k = [k for k in range(1, len(q) - 1) if ends[k] or (on[:, k] & (on[:, k - 1] != on[:, k + 1])).any()]; out += [q[a:b + 1] for a, b in zip([0, *k], [*k, len(q) - 1])]
    return out


def along(q, points):
    """where on the line q (counted in its own points) those of `points` lie that lie on it"""
    a, d = q[:-1], np.diff(q, axis=0); t = np.clip(((points[:, None] - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-18), 0, 1); off = np.linalg.norm(a + t[..., None] * d - points[:, None], axis=-1); k = off.argmin(1); i = np.arange(len(points)); return (k + t[i, k])[off[i, k] < 2e-4]


def agreed(c, regions, borders, middle, fine):
    """the same regions with fewer points on their outlines, thinned once for each line between two of them. borders: lines on which the other chart has the same points -> {name: region}"""
    thin = []
    for q in chains(regions, [B.line for B in borders]):
        on = next((B for B in borders if max(B.distance(Point(p)) for p in q[::max(1, len(q) // 12)]) < 2e-4), None)
        if on is not None: t = sorted((on.project(Point(q[0])), on.project(Point(q[-1])))); at = [on.project(Point(p)) for p in on.kept]; m = [p for p, v in zip(on.kept, at) if t[0] + 2e-3 < v < t[1] - 2e-3]; m = m if on.project(Point(q[0])) <= on.project(Point(q[-1])) else m[::-1]; q = np.vstack([q[:1], *[np.array(p)[None] for p in m], q[-1:]])
        else: q = np.array(LineString(q).simplify(fine).coords)
        for m in middle:  # what lies in the middle of the car lies there exactly
            q = np.array([m.interpolate(m.project(Point(p))).coords[0] if m.distance(Point(p)) < 1e-4 else p for p in q])
        thin.append(LineString(q))
    faces = list(polygonize(unary_union(thin))); out = {}
    for n, g in regions.items(): own = [f for f in faces if g.contains(f.representative_point())]; out[n] = biggest(unary_union(own)) if own else Polygon()
    lost = {n: round(g.symmetric_difference(out[n]).area / g.length * 1000, 2) for n, g in regions.items() if g.symmetric_difference(out[n]).area > fine * g.length}
    if lost: print('outlines that moved more than they may (mm)', c.name, lost)
    return out


def build(S, level, roof='paint', drawn=None):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (flare, waist), (flare,))[level]
    K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, V['rows']); whole = level == 2; rough = dict(void=4, dark=4, glass=1.6, trim=2.5, gloss=2.5); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

    def cut(role, chart, g, name, depth=0., seam=None, size=None, piece=None, own=0.):
        """own: this outline belongs to the part alone: it is thinned here"""
        old, n = (K.sag, K.bend), len(K.parts); K.sag, K.bend = old[0] * rough.get(role, 1), V['bend'] if role == 'paint' else np.inf; g = g.simplify(own) if own else g
        K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name=name, **(dict(seam=seam) if seam is not None else {}), **(dict(size=size) if size else {})); K.sag, K.bend = old
        if piece: K.parts[n:] = [dict(p, piece=piece) for p in K.parts[n:]]

    def wall(role, chart, g, floor, name, piece=None): n = len(K.parts); K.wall(role, chart, g, 0., floor, name); K.parts[n:] = [dict(p, **(dict(piece=piece) if piece else {})) for p in K.parts[n:]]

    # ---- the regions that lie in the skin itself, with points they agree on
    flat = dict(body=tiled(B['body'], dict(dloF=B['dlo'] & B['door'], dloQ=B['dlo'] - B['door'], back=B['back'], shield=B['shield'], doorF=B['door'] - B['dlo'], sill=B['sill'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['gate'] - B['back'], fender=B['fender'], side=B['side'] - B['dlo'])),
                ring=tiled(R['nose'], {k: R[k] for k in ('head', 'intake', 'chin', 'front')}) | tiled(R['tail_whole'], {k: R[k] for k in ('tail', 'mark', 'apron', 'gate', 'rear', 'corner')})); lines = {}
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k not in ('dloF', 'dloQ')} | dict(dlo=biggest(shapely.union(flat['body']['dloF'], flat['body']['dloQ'], grid_size=GRID)))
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
    b, r = flat['body'], flat['ring']; metal = dict(body=['hood', 'fender', 'roof', 'lid', 'doorF', 'side'], ring=['front', 'gate', 'corner', 'rear'])
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names]); plain = [n for n in metal['body'] if n != 'roof' or roof == 'paint']; cut('paint', 'body', group(b, plain), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', group(r, ['gate', 'corner', 'rear']), 'rear')
        if roof != 'paint': cut(roof, 'body', b['roof'], 'roof')
    else:
        for chart, A in flat.items():
            names = metal[chart]; pairs = [(m, n) for i, m in enumerate(names) for n in names[i + 1:]] + ([('doorF', 'sill')] if chart == 'body' else []); seams = [A[m].boundary & A[n].boundary for m, n in pairs]
            for n, e, k in lines[chart]:  # the lines between the charts: a gap in front all along, behind only over the bumper
                q = np.array(k); y = getattr(S, chart).at(q)[0][:, 1]
                if n in ('top F', 'seam F'): seams.append(LineString(q))
                elif n == 'seam R' and (y < .607).sum() > 1: seams.append(LineString(q[y < .607]))
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            for n in names: cut(roof if n == 'roof' else 'paint', chart, A[n], 'lid' if n == 'gate' else n, seam=seams)
    # ---- glass and what frames it
    if whole: cut('glass', 'body', b['dlo'], 'side', .004); cut('glass', 'body', b['shield'], 'shield', .003); cut('glass', 'body', b['back'], 'lid', .003, piece='glass_R')
    else:
        thin = V['fine']
        for n, g, pane in (('doorF', b['dloF'], B['pane_F']), ('side', b['dloQ'], B['pane_Q'])): pane = pane.simplify(thin); cut('gloss', 'body', g - pane.buffer(-.004), n, .003); cut('glass', 'body', pane, n, .007)
        for n, g, whole_, by, piece in (('shield', b['shield'], B['shield'], .030, 'glass_F'), ('lid', b['back'], B['back'], .034, 'glass_R')): clear = straight(K, 'body', K.narrowed('body', whole_, by).simplify(thin)); cut('gloss', 'body', straight(K, 'body', biggest(g - clear)), n, .002, piece=piece); cut('glass', 'body', straight(K, 'body', biggest(K.narrowed('body', whole_, by - .003).simplify(thin) & g)), n, .0035, piece=piece)
    if not whole:
        for n, g in (('doorF', b['dloF']), ('side', b['dloQ'])): cut('chrome', 'body', biggest(B['strip'] & g.buffer(.004) & (B['door'] if n == 'doorF' else B['body'] - B['door'])), n, -.0022, size=.011, own=thin)
    cut('trim', 'body', b['cowl'], 'cowl', .004); cut('trim', 'body', b['sill'], 'side'); cut('trim', 'ring', r['chin'], 'front'); cut('trim', 'ring', r['apron'], 'rear'); cut('marker', 'ring', r['mark'], 'rear', .001, size=.022)
    # ---- the mouth
    deep = (.055, .035, .012)[level]; cut('void', 'ring', (R['intake'].buffer(.012) & R['nose']).simplify(V['fine']), 'front', deep)
    if not whole: wall('void', 'ring', r['intake'], deep, 'front')
    # ---- the lamps: a dark acorn with its shining pieces; the cap is the day lamp in front and the tail lamp behind
    deep = (.030, .022, .010)[level]; thin = (.0010, .0026, .006)[level]
    for h, name in (('head', 'front'), ('tail', 'corner')):
        cut('dark', 'ring', r[h].buffer(.012) if whole else r[h], name, deep, piece='lamp')
        if not whole: wall('dark', 'ring', r[h], deep, name, 'lamp'); K.cover('ring', r[h].simplify(thin), name, .001, 0 if level else .004)
    shine = [('low', 'head_low', 'front', .72), ('day', 'head_day', 'front', .25), ('band', 'tail_band', 'corner', .25), ('band', 'tail_loop', 'corner', .35), ('slat', 'tail_slat', 'corner', .6)] + ([] if whole else [('silver', 'head_ring', 'front', .55), ('high', 'head_high', 'front', .7)])
    for role, k, name, at in shine: cut(role, 'ring', R[k], name, deep * at, piece='lamp', own=thin)
    return K


class Kept:
    """a line of a chart that the other chart has as well, and the points both keep of it"""
    def __init__(s, line, kept): s.line, s.kept = line, kept
    def distance(s, p): return s.line.distance(p)
    def project(s, p): return s.line.project(p)


if __name__ == '__main__':  # python panels.py: the regions as a drawing, to see that they fit together
    import sys, shape
    from PIL import Image, ImageDraw
    S = shape.surface(); print(S.look()); B, R, _ = outlines(S); im = Image.new('RGB', (1800, 1500), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4)
    for A, oy, ox, k in ((B, 760, 330, 440), (R, 1330, 40, 330)):
        for n, g in A.items():
            if n in ('body', 'nose', 'tail_whole'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black')
        rest = A['body' if A is B else 'nose'] - unary_union([g for n, g in A.items() if n not in ('body', 'nose', 'tail_whole')]); print('left over', [(round(p.area, 5), np.round(p.centroid.coords[0], 3).tolist()) for p in getattr(rest, 'geoms', [rest]) if p.area > 2e-5])
        for n, g in A.items(): print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
