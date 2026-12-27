"""What is not cut from the skin: the scales in the grille and in the opening below it, the bars at the corners, the lenses in the head lamps, mirrors, handles, plates, wheels, the wheel houses and the pan, what an open door shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, RAIL, TYRE
import bits
import panels
import wheels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest, curve
from panels import ARCH, GRIP
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = {h: dict(radius=RADIUS, width=TYRE[h], rim=.2235, face=.090, hub=.048, disc=.1525 if h == 'F' else .142) for h in 'FR'}  # 17 inch
ARMS = [(.028, .0068, .0085, -.020), (.082, .0088, .0092, -.007), (.139, .0310, .0088, 0.), (.2195, .0165, .0058, None)]  # five spokes that part into two arms, which bow away from each other and close again at the rim: distance from the axle, how far the middle of an arm lies beside the middle of its spoke, half its width, how far its face lies behind the foremost place (None: at the rim)
PLATE = dict(F=(-.957, .452), R=(3.957, .502))  # x and y of the middle of their faces
MIRROR = dict(at=(1.022, 1.022, .902), size=(.245, .062, .097), foot=(.775, .932, .062))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there
LENS = [('light_high', (-.742, .693, .613), .0165), ('light_high', (-.687, .696, .664), .0165), ('light_low', (-.628, .700, .713), .0165), ('light_low', (-.570, .704, .763), .0160)]  # the four lamps of the left side: places on the cover in front of them, half their width. Which of them burn with the low beam is a guess
PIPE = dict(at=(3.835, .215, .480), radius=.026)  # where the exhaust ends, under the black lower part and out of sight (a guess); what looks like its end on the bumper is only a frame
FLAP = [(2.785, .992), (3.000, 1.003), (3.026, .882), (2.815, .862)]  # the flap of the tank, on the left only: its corners before they are rounded (x, y)


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.45), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2))))


def few(q, fine):
    """a closed line in space with fewer points"""
    n = len(q); half = n // 2; a = panels.picked(q[:half + 1], fine); b = panels.picked(np.vstack([q[half:], q[:1]]), fine); return [*a[:-1], *[half + i for i in b[:-1]]]


# ---- in front
def scales(S, region, level, long, high, first, deep, lean=.85):
    """the moulded grid of the grille: one cell is a flat four-cornered scale as long as `long` and as high as a row; it hangs from a bright edge that is level, leans back towards its foot, and both its ends are slanted, its foot is a little shorter than its top like a tooth, with a slot to the next. All cells are the same, each row is shifted by half a cell; the opening cuts them off"""
    if level: return []
    c = S.ring; front = views(S)['front']; G = {}; y0, y1 = first; e = high * .115; step = deep * .55
    def put(role, q, depth, n):
        for g in parts_of(Polygon(front(np.array(q, float))).buffer(0) & region):
            u = np.array(g.simplify(.0006).exterior.coords)[:-1][::1 if g.exterior.is_ccw else -1]
            if len(u) < 3 or g.area < 3e-6: continue
            P, N = c.at(u); P = P + np.array([1., 0, 0]) * depth(P[:, 2], P[:, 1])[:, None]; N = np.tile(unit(N.mean(0) * [1, 0, 1] + np.array(n, float)), (len(P), 1)); F = turn_to(np.array(ears(u)), P, N[0]); G.setdefault(role, []).append((P, N, F))
    for j in range(int(np.ceil((y1 - y0) / high)) + 1):
        y = y0 + j * high; s = lean * high; slot, tooth = .11 * long, .15 * long
        for i in range(0, int(.80 / long) + 2):
            a = (i - .5 * (j % 2)) * long; b = a + long; at = lambda z, v, a=a, y=y: .006 + deep * np.clip((y - v) / high, 0, 1) + step * np.clip((z - a) / long, 0, 1); put('blade', [(a, y), (a + s, y - high), (b + s - slot - tooth, y - high), (b - slot, y)] if a > 0 else [(0, y), (0, y - high), (b + s - slot - tooth, y - high), (b - slot, y)], at, (0, -.22, 0))
            put('scale', [(max(a, 0), y - e), (b - slot, y - e), (b - slot, y), (max(a, 0), y)], lambda z, v, a=a: .0045 + step * np.clip((z - a) / long, 0, 1), (0, .9, 0))
    out = []
    for role, L in G.items(): k = np.cumsum([0] + [len(l[0]) for l in L[:-1]]); out.append(dict(role=role, P=np.concatenate([l[0] for l in L]), N=np.concatenate([l[1] for l in L]), F=np.concatenate([l[2] + a for l, a in zip(L, k)]), name='front', part='grille' if long < .1 else 'net'))
    return out


def ears(u):
    """triangles of a small flat outline (counter-clockwise)"""
    i = list(range(len(u))); T = []; area = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    while len(i) > 3:
        best = None
        for k in range(len(i)):
            a, b, c = i[k - 1], i[k], i[(k + 1) % len(i)]; w = area(u[a], u[b], u[c])
            if w <= 0 or any(min(area(u[a], u[b], u[p]), area(u[b], u[c], u[p]), area(u[c], u[a], u[p])) > 1e-12 for p in i if p not in (a, b, c)): continue
            q = w / max(np.sum((u[a] - u[c]) ** 2), 1e-12)
            if best is None or q > best[0]: best = (q, k, (a, b, c))
        if best is None: break
        T.append(best[2]); i.pop(best[1])
    return T + [tuple(i)] if len(i) == 3 else T


def fins(S, R, level):
    """the black bars across the opening at the corner of the bumper, over, between and under its two lights"""
    if level: return []
    c = S.ring; front = views(S)['front']; out = []
    for q in ([(.690, .478), (.760, .500), (.822, .512)], [(.655, .360), (.740, .366), (.838, .380)], [(.690, .332), (.760, .336), (.836, .346)]):
        g = LineString(front(np.array(q))) & R['corner_F'].buffer(-.003)
        if g.is_empty or g.geom_type != 'LineString': continue
        P, N = c.at(np.array([g.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, 4)])); up = np.array([0, 1., 0]); face = P - N * .004; out.append(dict(sheet('gloss', np.stack([P - N * .030 + up * .010, face + up * .0055, face - up * .0055, P - N * .030 - up * .010], 1), name='front', out=lambda V, m=P.mean(0) - N.mean(0) * .045: V - m), part='fog'))
    return out


def lens(S, role, at, half, level):
    """one lamp: a clear lens in a bright square mouth, looking forwards"""
    r = S.ring; q = r.uv(np.array([at])); P, N = r.at(q); P, N = P[0], N[0]; look = unit(np.array([-1., 0, 0]) * .8 + N * .45); side = unit(np.cross([0, 1., 0], look)); side *= np.sign(side[2]); up = np.cross(look, side); up *= np.sign(up[1])
    if level:
        c = P + N * .006; flat = lambda role, lo, hi: (lambda V: dict(role=role, P=V, N=np.tile(N, (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), V, N), name='front', piece='lamp', part='headlamp'))(np.array([c + side * half * a + up * half * .85 * b for a, b in ((-1, lo), (1, lo), (1, hi), (-1, hi))])); return [flat(role, -1, 1)]
    c = P + np.array([1., 0, 0]) * .026; n = 8; t = (np.arange(n) + .5) * 2 * np.pi / n; sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; a, b = sgn(np.cos(t), .62), sgn(np.sin(t), .62); ring = lambda k, d: c + (side * a[:, None] * k + up * b[:, None] * k * .88 + look * d); out = lambda P: P - (c - look * half)
    face = [(1., .0), (.80, .0052), (.45, .0088), (.02, .0100)]; L = [dict(sheet(r, np.stack([ring(half * k, d) for k, d in q], 1), True, 'front', out), piece='lamp', part='headlamp') for r, q in ((role, face),)]
    mouth = [(1.30, .0125), (1.24, .0135), (1.02, -.001)]; L.append(dict(sheet('silver', np.stack([ring(half * k, d) for k, d in mouth], 1), True, 'front', lambda P: look - (P - c) * 25), piece='lamp', part='headlamp')); L.append(dict(sheet('dark', np.stack([ring(half * 1.30, .0125), ring(half * 1.34, -.03)], 1), True, 'front', lambda P: P - c), piece='lamp', part='headlamp'))
    return L


# ---- fittings
def mirror(S, level):
    """a shell with flat faces and round edges, highest at the car, its outer end lower and swept back; black below, on a flat black foot"""
    at, (L, h, w), (x, y, long) = np.array(MIRROR['at']), MIRROR['size'], MIRROR['foot']; m, n = ((5, 18), (3, 10), (3, 8))[level]; s = np.sin(np.linspace(0, np.pi / 2, m)); t = np.arange(n + 1) * 2 * np.pi / n; sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; name = 'doorF'
    def ring(s, grow=1.):
        k = (1 - s ** 2.7) ** .55 * grow; a, b = sgn(np.sin(t), .62), sgn(np.cos(t), .60)
        return np.stack([at[0] - L * s + .046 * b * (1 - s) + .008 * a * (1 - s), at[1] + h * k * a * (1 - .30 * b * (a > 0)) - .010 * b * k - .012 * s, at[2] + w * k * b - .022 * s], -1)
    G = np.stack([ring(v) for v in s], 1); mid = at - [L * .35, 0, 0]; up = sgn(np.sin(t), .62); low = np.nonzero((up <= 1e-6) & (t > 1))[0]  # the lower half is black: seen from a man's height a quarter of it shows
    order = np.r_[low[-1]:n + 1, 1:low[0] + 1]; out = lambda P: P - mid; back = lambda P: np.tile([1., 0, 0], (len(P), 1))
    parts = [bits.sheet('paint', G[order], name=name, out=out), bits.sheet('gloss', G[low[0]:low[-1] + 1], name=name, out=out)]; lip = np.stack([ring(0), ring(0, .95) + [-.001, 0, 0], ring(.05, .92)], 1); parts.append(bits.sheet('gloss', lip, name=name, out=lambda P: back(P) + (mid - P) * 3)); face = ring(.045, .925); c = face[:-1].mean(0); parts.append(bits.sheet('mirror', np.stack([face, np.tile(c, (n + 1, 1))], 1), name=name, out=back))
    X, N = S.body.at(S.body.uv(bits.lift(S, np.array([[x, y]])))); X, N = X[0], N[0]; end = at + [-L * .40, -h * .80, -w * .35]; k = np.linspace(0, 1, (4, 2, 2)[level])[:, None]; go = (X - N * .016) * (1 - k) + end * k
    parts.append(bits.tube('gloss', go, [1, 0, 0], unit(np.cross(end - X, [1., 0, 0])), long + (.060 - long) * k[:, 0] ** .7, np.interp(k[:, 0], [0, 1], [.034, .024]), .6, (8, 6, 6)[level], name)); return parts


def handle(S, x, y, lean, name, level, length=.250):
    """a painted grip as tall as in the photographs, 42 mm in the middle, over the bowl in the door: it springs from the skin, stands off it in the middle and comes back; its front end is the blunter one"""
    k, n = ((11, 8), (5, 4), (4, 4))[level]; s = bits.rounded(1, k); u = s * length / 2; X, N = S.body.at(S.body.uv(bits.lift(S, np.stack([x + u, y + u * lean], 1)))); out = unit(N.mean(0) * [0, 0, 1]); C = np.stack([np.interp(s, [-1, 1], X[[0, -1], i]) for i in range(3)], 1) + out * (.023 * (1 - np.abs(s) ** 3.2) - .004)[:, None]
    along = unit(C[-1] - C[0]); up = unit(np.cross(out, along)); up *= np.sign(up[1]); end = (1 - np.abs(s) ** 5) ** .5; return [bits.tube('paint', C, up, out, .0205 * (1 - .14 * s) * end + 1e-5, .0095 * end + 1e-5, .8, n, name)]


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += scales(S, R['grille'].buffer(-.002), level, .0760, .0235, (.5645, .720), .010) + scales(S, R['net'].buffer(-.002), level, .152, .0400, (.282, .470), .016) + fins(S, R, level); two += [p for role, at, half in LENS for p in lens(S, role, at, half, level)]; two += of('mirror', mirror(S, level))
    K = Sheets(S, .5, 0, 1, 0, 2e-4, .004)
    for x in ((2.648, 2.664),): P, N = S.body.at(V['top'](np.array([[a, z] for a in x for z in (.002, .10, .20)]))); P, N = P - N * .012, N.copy(); P[[0, 3], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, N[0]), name='back', piece='lamp', part='stop'))  # the third brake lamp, behind the upper edge of the rear glass
    two += K.parts; front = bits.plate(PLATE['F'], True, name='front', deep=.040); rear = [dict(p, piece='plate') for p in bits.plate(PLATE['R'], False, name='rear', deep=.034)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        two += [dict(p, part='handle') for h in 'FR' for p in handle(S, *GRIP[h], 'door' + h, level)]; one += [dict(p, part='fin') for p in bits.fin(S, 2.565, fine=fine, long=.165, tall=.052, half=.030)] + ([dict(p, part='wiper') for p in wipers(S, fine)] if level == 0 else [])
    if level == 0: K = Sheets(S, .2, 0, 1, 0, .0006, .002); g = Polygon(V['flank'](dense(FLAP))).buffer(0).buffer(-.030).buffer(.030, quad_segs=5).simplify(.0008); K.ribbon('gloss', 'body', np.array(g.exterior.coords), .0036, -.0026, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if not p.get('right')]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .2, .389, .53, .64, .70], [.381, .391, .418, .453, .488, .514]) + d * .87; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.56, -.015), (.20, .025)], [(.53, .020), (-.06, .034)], fine=fine, high=.008) + bits.wiper(screen, [(.02, -.015), (-.32, .022)], [(-.10, .014), (-.56, .026)], fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """five double arms with a face cut bright, and between them five dark ones that lie deeper and lean"""
    A = np.array([(*q[:3], q[3] if q[3] is not None else 0) for q in ARMS]); x = s['face'] + A[:, 3]; x[-1] = s['width'] / 2 - .016; pick = slice(None) if level == 0 else [0, 2, 3]; A, x = A[pick], x[pick]; k = len(A); out = lambda P: np.tile([1., 0, 0], (len(P), 1)); L = []
    for i in range(5):
        a = 2 * np.pi * i / 5; mid, across = np.array([0, np.cos(a), np.sin(a)]), np.array([0, -np.sin(a), np.cos(a)])
        b = a + np.pi / 5; mid2, across2 = np.array([0, np.cos(b), np.sin(b)]), np.array([0, -np.sin(b), np.cos(b)]); r_ = np.array([.040, .120, .2185]); far = np.array([.030, .024, .030]); wide = np.array([.0130, .0125, .0200]); row = lambda u, back: np.c_[s['face'] - far - back, np.zeros((3, 2))] + mid2 * r_[:, None] + across2 * (wide * u)[:, None]
        L.append(sheet('spoke', np.stack([row(-1, .016), row(.25, 0), row(1, .012)], 1), name='arm', out=lambda P: np.tile([1., 0, 0] - across2 * .35, (len(P), 1))))
        if level == 0:
            L += [sheet('spoke', np.stack([row(u, .014), row(u * .8, .045)], 1), name='arm', out=lambda P, u=u: np.tile(across2 * u, (len(P), 1))) for u in (-1, 1)]
            v = b + np.radians(np.array([-17, -13, 0, 13, 17])); ro = np.full(5, s['rim'] - .001); ri = s['rim'] - np.array([.004, .0145, .0145, .0145, .004]); arc = lambda q, x_: np.c_[np.full(5, x_), q * np.cos(v), q * np.sin(v)]; x_ = s['width'] / 2 - .0092; L += [sheet('cutface', np.stack([arc(ri, x_), arc(ro, x_)], 1), name='lip', out=out), sheet('spoke', np.stack([arc(ri, x_), arc(ri + .003, x_ - .022)], 1), name='lip', out=lambda P: -P * [0, 1, 1])]
        for f in (-1, 1):
            at = lambda u, back=0.: np.c_[x - back, np.zeros((k, 2))] + mid * A[:, :1] + across * (A[:, 1] * f + A[:, 2] * u)[:, None]
            if level: L.append(sheet('cutface', np.stack([at(-1), at(1)], 1), name='arm', out=out)); continue
            L.append(sheet('cutface', np.stack([at(-1), at(1)], 1), name='arm', out=out))
            for u in (-1, 1): L.append(sheet('spoke', np.stack([at(u), at(u * .90, .034)], 1), name='arm', out=lambda P, u=u: np.tile(across * u, (len(P), 1))))
    return L


def bolts(s):
    """the five nuts, each in the foot of a dark spoke"""
    t = np.arange(6) * 2 * np.pi / 6; L = []
    for i in range(5):
        a = 2 * np.pi * (i + .5) / 5; c = np.array([0, np.cos(a), np.sin(a)]) * .0572; ring = lambda x, r: c + np.stack([np.full(6, x), r * np.cos(t), r * np.sin(t)], 1); x = s['face'] - .030; L += [sheet('void', ring(x - .001, .0145)[[[0, 1], [5, 2], [4, 3]]], name='hub', out=lambda P: np.tile([1., 0, 0], (len(P), 1))), sheet('bright', np.stack([ring(x - .001, .0095), ring(x + .012, .0085), ring(x + .013, .0002)], 1), True, 'hub', lambda P, c=c: (P - c) * [0, 1, 1] + [.004, 0, 0])]
    return L


def tyre(s, n, fine):
    """its section from the outer bead over the tread to the inner one"""
    if not fine: return wheels.tyre(s, n, fine)
    r, R, w = s['rim'], s['radius'], s['width'] / 2; h = R - r; side = [(w - .012, r + .001), (w - .004, r + .014), (w + .001, r + h * .48), (w - .008, r + h * .84), (w - .025, R - .001)]; X, Y = np.array(side + [(-x, y) for x, y in (side[4], side[3], side[0])]).T
    return [turned('tyre', X, Y, n, lambda q: q * [.6, 1, 1], 'tyre')]


def wheel(h, level):
    """x out of the car, its middle at the origin. level 0 and 1: the nodes of LOD0 and LOD1; 2: a part of the body of LOD2"""
    s = WHEEL[h]
    if level == 2: return wheels.wheel(dict(wheels.MIDDLE, **s), 3) + [turned("liner", [.03 - s["width"] / 2] * 2, [s["radius"] - .03, .0002], 10, lambda q: np.array([-1., 0, 0]), "inner")]  # closed on its inner side too: from across the street one sees it under the car
    fine, n = 1 - level, (28, 13)[level]; f, r = s['face'], s['hub']; out = lambda q: q * [0, .5, .5] + [.05, 0, 0]; L = tyre(s, n, fine) + [dict(p, role='cutface' if p['name'] == 'lip' else 'barrel') for p in wheels.rim(s, n, fine)] + arms(s, level); L.append(turned('cutface', [s['width'] / 2 - .0098] * 2, [s['rim'] + .0030, s['rim'] - .0060], n, lambda q: np.array([1., 0, 0]), 'lip'))  # only its foremost edge is cut bright
    L.append(turned('liner', [.03 - s['width'] / 2] * 2, [s['rim'] + .004, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner'))  # seen from under the car the wheel is closed
    if fine: return L + [turned('gloss', [f - .016, f - .0185], [.0002, .030], 10, out, 'cap'), turned('cutface', [f - .0185, f - .021], [.030, .036], 10, out, 'hub'), turned('spoke', [f - .021, f - .026, f - .060], [.036, r, r + .010], 10, out, 'hub')] + bolts(s) + [turned('iron', [.030, .030, .012], [.060, s['disc'] - .002, s['disc']], 16, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')] + [turned('liner', [.002, .002], [s['disc'] - .004, s['rim'] - .024], 16, lambda q: np.array([1., 0, 0]), 'back')]
    return L + [turned('gloss', [f - .017, f - .022], [.0002, r], 8, out, 'hub'), turned('liner', [.02, .02], [.0002, s['rim'] - .02], 12, lambda q: np.array([1., 0, 0]), 'back')]


# ---- below and inside
PAN = [-.75, -.45, 0, 2.40, 2.80, 3.20, 3.70], [.215, .205, .198, .198, .210, .245, .270]  # how high the pan lies along the car (x, y)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); inner = .47; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        t = np.linspace(-.40, np.pi + .40, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - ARCH; q = HUB[h] + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[HUB[h] + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .55)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .004); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > 8e-3]); j = (k + 1) % n
    K.add('trim', np.concatenate([P - N * top, P - N * floor]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]), 'frame')


def longer(l, by=.0025):
    """a line that goes on a little at both ends: what was kept off the edge of a chart reaches it again"""
    q = np.array(l.coords); return LineString(np.vstack([q[0] + unit(q[0] - q[1]) * by, q, q[-1] + unit(q[-1] - q[-2]) * by]))


def tidy(g, by=.0012, least=4e-5):
    """without specks and pinholes, which cannot be filled with triangles"""
    return unary_union([Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area > least and not Polygon(h).buffer(-by * 5).is_empty]) for p in parts_of(g.buffer(-by).buffer(by, join_style='mitre')) if p.area > least])


class Whole(Sheets):
    """sheets that leave out what is smaller than an outline may stray at their level"""
    def cut(s, role, chart, poly, **k): 
        c = getattr(s.S, chart); round_ = lambda ring: len(s.rim(c, ring)[0]) > 3  # at a coarse level a speck is left with two points, and those are no outline
        poly = unary_union([Polygon(p.exterior, [h for h in p.interiors if round_(h)]) for p in parts_of(tidy(poly, s.fine * .12, max(4e-5, s.fine ** 2 * 1.5))) if round_(p.exterior)]); return s if poly.is_empty else super().cut(role, chart, poly, **k)


def opened(S, B, R, level):
    """what an open door, hood or boot shows: the frames of the doors, the inner side of the lids, the tray under the hood, the floor and the sides of the boot"""
    step, fine, sag = ((.8, .009, .014), (1., .022, .020))[level]; K = Whole(S, step, 0, 1, 0, fine, sag); W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    def edged(*a):
        """the side of an opening whose edge follows the skin closely: between two of its points it is a straight line, and where the side is creased it would come through"""
        old, K.fine = K.fine, .0045 if level == 0 else fine; K.wall(*a); K.fine = old
    for F in (B['doorF'], B['doorR']): F = F.simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame')
    for F, name in ((B['doorF'], 'doorF'), (B['doorR'], 'doorR')):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(.004).buffer(-.002, join_style='mitre'), .006, .036, name)
        if level == 0: F = F.simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.050, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = unary_union([R['lid'], R['tail_lid'], R['lip']]).buffer(1e-4)
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in (lambda o: getattr(o, 'geoms', [o]))(g.boundary - rest[chart].buffer(2e-3))])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .065), ('body', B['lid'], 'lid', .022, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the lid: a painted edge, and a mat of felt within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, tidy(g & edge, fine * .3, 1e-3), depth=d, name=name, **plain); K.cut('felt', chart, tidy((g - edge).simplify(fine), fine * .7, 4e-3), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.016, cap_style='flat') for q in ([(-.72, .20), (.22, .16)], [(-.56, .50), (.24, .48)], [(-.22, .002), (-.22, .66)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it: at the nose it would leave a gap
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.006 + .012 * smooth((np.abs(P[:, 2]) - .50) / .20) + .082 * smooth((nose_.query(P)[0] - .02) / .30))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps and of the grille lie right below it
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['lid']), ('ring', whole_lid)): own = g.boundary - rest[chart].buffer(2e-3); K.cut('paint', chart, unary_union([g & longer(l).buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    low = [(2.72, .455), (3.27, .455), (3.36, .62), (3.62, .62), (3.80, .47)]; high = [(3.02, .455), (3.27, .455), (3.34, .60), (3.55, .60), (3.71, .47)]; y0, y1 = .47, .975  # the boot from above (x, z): narrow between the wheels, wide behind them; its foot and its upper edge
    for (a, b), (c, d) in zip(zip(low, low[1:]), zip(high, high[1:])):
        for k in (1, -1): quad([(a[0], y0, a[1] * k), (b[0], y0, b[1] * k), (d[0], y1, d[1] * k), (c[0], y1, c[1] * k)], (b[1] - a[1], 0, (a[0] - b[0]) * k))
        quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y0, -b[1]), (a[0], y0, -a[1])], (0, 1, 0))
    for k in (1, -1): quad([(3.02, y1, .455 * k), (3.27, y1, .455 * k), (3.34, y1, .60 * k), (3.02, y1 + .01, .62 * k)], (0, 1, 0))
    quad([(low[0][0], y0, .455), (low[0][0], y0, -.455), (high[0][0], y1, -.455), (high[0][0], y1, .455)], (1, 0, 0)); quad([(3.80, y0, .47), (3.80, y0, -.47), (3.80, .635, -.47), (3.80, .635, .47)], (-1, 0, 0)); quad([(.62, .20, .84), (.62, .20, -.84), (.54, .60, -.82), (.54, .60, .82)], (1, .08, 0)); quad([(.54, .60, .82), (.54, .60, -.82), (.47, .915, -.72), (.47, .915, .72)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the towers of the front axle with their struts, tank, boxes and the panel over the grille. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.036: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by  # as high as there is room for below the lining of the hood
    n, m = (8, 4) if level == 0 else (6, 3); L = [box(r, (x, under_(x + (a if x > 0 else -a) * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', -.16, .04, .20, .045, .27), ('cover', -.52, .40, .12, .036, .15), ('tank', -.42, -.50, .09, .036, .09), ('ridge', -.22, -.50, .10, .032, .10), ('ridge', -.22, .54, .07, .032, .08))[:1 if level else None]]
    if level: return L
    t = np.arange(10) * 2 * np.pi / 10
    for k in (1, -1):
        c = np.array([.02, under_(.02, .62) - .004, .53 * k]); ring = lambda r, y: c + np.stack([r * np.cos(t), np.full(10, y), r * np.sin(t)], 1); L += [sheet('ridge', np.stack([ring(.095, -.06), ring(.085, -.004)], 1), True, 'tray', lambda P: P - c), sheet('steel', np.stack([ring(.085, -.004), ring(.030, .004), ring(.0002, .004)], 1), True, 'tray', lambda P: np.tile([0, 1., 0], (len(P), 1)))]
        a, b = c + [.05, .002, -.05 * k], np.array([.27, under_(.27, .20) - .002, .20 * k]); side = unit(np.cross(b - a, [0, 1., 0])) * .017; L.append(sheet('steel', np.stack([np.stack([p - side - [0, .02, 0], p - side, p + side, p + side - [0, .02, 0]]) for p in (a, b)], 0), name='tray', out=lambda P: P - (a + b) / 2 + [0, .03, 0]))
    z = np.linspace(-.46, .46, 7); y = np.array([under_(-.64, v, .030) for v in z]); L.append(sheet('ridge', np.stack([np.c_[np.full(7, x) + .10 * np.abs(z) ** 2, y - d, z] for x, d in ((-.68, .012), (-.66, 0), (-.58, 0), (-.57, .03))], 1), name='tray', out=lambda P: np.tile([0, 1., 0], (len(P), 1)))); return L


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, a bright line in it, the arm rest, the pocket
    'F': [('interior', .060, [(.80, .845), (1.620, 0.897), (1.650, 0.967), (.84, .918)]), ('field', .050, [(.82, .665), (1.600, 0.702), (1.620, 0.884), (.80, .832)]), ('silver', .056, [(.84, .800), (1.610, 0.850), (1.610, 0.862), (.84, .813)]), ('interior', .100, [(0.910, 0.590), (1.590, 0.652), (1.600, 0.724), (1.190, 0.707), (0.910, 0.667)]), ('interior', .075, [(0.950, 0.320), (1.570, 0.335), (1.540, 0.465), (1.010, 0.455)]), ('ridge', .052, [(.84, .36), (.97, .36), (.97, .50), (.84, .50)])],
    'R': [('interior', .060, [(1.746, 0.907), (2.648, 0.937), (2.714, 0.997), (1.768, 0.972)]), ('field', .050, [(1.735, 0.717), (2.406, 0.737), (2.582, 0.917), (1.746, 0.894)]), ('silver', .056, [(1.757, 0.860), (2.538, 0.883), (2.549, 0.895), (1.757, 0.872)]), ('interior', .100, [(1.768, 0.642), (2.340, 0.677), (2.406, 0.747), (2.032, 0.737), (1.768, 0.704)]), ('interior', .075, [(1.746, 0.345), (2.098, 0.360), (2.186, 0.470), (1.746, 0.455)])]}


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    K = Sheets(S, .5, 0, 1, 0, (.004, .010)[level], .010); flank = views(S)['flank']; W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]).buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for h, L in DOORS.items():
        for role, deep, q in L[1:2] if level else L:
            g = Polygon(flank(dense(q, .04))).buffer(0); g = biggest((g.buffer(-.012).buffer(.012, quad_segs=2) if role != 'silver' else g) & B['door' + h].buffer(-.022) - W).simplify((.0015, .006)[level])
            K.cut(role, 'body', g, depth=deep, name='door' + h, **plain)
            if role != 'silver' and not level: K.wall(role, 'body', g, .028, deep, 'door' + h)
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


# ---- what is seen through the windows
CABIN = dict(seats=[(1.42, .520, .375, .235), (1.42, .520, -.375, .235)], bench=(2.36, .545, .475), dash=[(.54, .935), (.76, .975), (.92, .935), (.94, .79), (.84, .60), (.70, .45)], wheel=(1.005, .885, .375, .182, .42), floor=(.66, 2.75, .27, .64), console=1.34, rests=.30)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .54, z), floor=.27, feet=((f, .345, z + .09), (f, .345, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.42, .375, .85), ('passenger', 'right', 'FR', 1.42, -.375, .90), ('rear_left', 'left', 'RL', 2.32, .37, 1.76), ('rear_right', 'right', 'RR', 2.32, -.37, 1.76))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    edge = [(.335, .978, 0), (.36, .938, .58), (.46, .930, .72), (1.20, .972, .765), (1.90, .998, .745), (2.60, 1.012, .725), (3.50, 1.000, .60), (3.70, 1.000, .44)]; [face([a, c, (*c[:2], 0), (*a[:2], 0)][:3 if a[2] == 0 else 4] if k == 1 else [(*p[:2], -p[2]) for p in ([a, c, (*c[:2], 0), (*a[:2], 0)][:3 if a[2] == 0 else 4])], (0, 1, 0)) for a, c in zip(edge, edge[1:]) for k in (1, -1)]  # up to the lower edge of the windows all round
    lip = [(.46, .900, .765), (1.20, .935, .830), (1.90, .950, .820), (2.60, .962, .800), (3.50, .955, .705), (3.70, .965, .560)]; [face([(*p[:2], p[2] * k) for p in (a, c, d, b)], (0, 1, 0)) for a, c, b, d in zip(edge[2:], edge[3:], lip, lip[1:]) for k in (1, -1)]  # and on down to the metal
    for x0, x1, y, z, w, k in ((1.62, 1.72, 1.17, .37, .20, .13), (1.62, 1.72, 1.17, -.37, .20, .13), (2.66, 2.76, 1.10, 0, .58, .50)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, .90, z + w), (x0, .90, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, .90, z + w), (x1 + .02, .90, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    # and what closes the car over the windows: a lining under the roof, down to the windows, and at the pillars, or their far sides are open to the sky
    V = views(S); inner = lambda uv, d=.022: (lambda X, N: X - N * d)(*S.body.at(uv)); xs = np.array([.64, .86, 1.12, 1.50, 2.05, 2.55, 2.95, 3.28]); z = np.interp(xs, *np.array(RAIL)[:, [0, 2]].T); y = np.interp(xs, [.572, .700, .820, .964, 1.070, 1.170, 1.316, 1.450, 1.584, 1.773, 2., 2.228, 2.463, 2.598, 2.822, 2.993, 3.171, 3.303], [.955, 1.016, 1.088, 1.179, 1.246, 1.299, 1.349, 1.370, 1.380, 1.386, 1.383, 1.371, 1.336, 1.299, 1.241, 1.194, 1.144, 1.111]) - .016
    rows = [inner(V['top'](np.stack([xs, z * k], 1))) for k in (0, .55, np.where((xs > 2.6) | (xs < 1.), .94, 1))] + [inner(V['flank'](np.stack([xs, y], 1)))]; rows[0][:, 2] = 0  # beside the glass it reaches in under its edge
    def quad(q, n): [face(q * [1, 1, k], np.array(n) * [1, 1, k]) for k in (1, -1)]
    for r in range(3):
        for i in range(len(xs) - 1):
            if r < 2 and not 1.0 < xs[i] < 2.5: continue  # there it is glass
            quad(np.stack([rows[r][i], rows[r][i + 1], rows[r + 1][i + 1], rows[r + 1][i]]), (0, -1, -.6))
    quad(inner(V['flank'](np.array([(2.90, 1.165), (3.28, 1.085), (3.50, 1.030), (3.50, .975), (2.94, .975)]))), (0, 0, -1)); belt = np.array([(.62, .962), (1.0, .981), (1.7, 1.016), (2.2, 1.036), (2.92, 1.046)])
    for a, c in zip(belt, belt[1:]): quad(inner(V['flank'](np.array([a, c, (c[0], .945), (a[0], .925)]))), (0, 0, -1))  # the metal under the windows
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); u0, u1 = .56, 3.50; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .036), ('back', .040))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest((B['side'] | B['rail'] | B['bright']) & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035)] + [('body', rest(B[n], clear[n]), 'cabin', 'interior', .035) for n in clear] + [('body', rest(B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(2.62, .962, .77), (2.62, .962, -.77), (3.15, .975, -.725), (3.42, .988, -.66), (3.60, 1.002, -.48), (3.60, 1.002, .48), (3.42, .988, .66), (3.15, .975, .725)], (0, 1, 0))  # the shelf behind the back seat
    plane([(.345, .908, .60), (.345, .908, -.60), (.40, .915, -.68), (.58, .935, -.74), (.58, .935, .74), (.40, .915, .68)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    x0, x1, y, wide = CABIN['floor']; x0, x1 = x0 - .06, 2.42; plane([(x0, y, wide), (x1, y, wide), (x1, y + .09, .864), (x0, y + .09, .864)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.42, .27, .822), (2.44, .55, .875), (2.60, .735, .880), (2.86, .765, .880), (3.40, .765, .840)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .46), (*c[:2], .46), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
