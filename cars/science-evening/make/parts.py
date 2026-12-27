"""What is not cut from the skin: the bars in the mouth, mirrors, handles, wipers, plates, wheels, the wheel houses and the pan, what an open door or hatch shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, TYRE
import bits
import panels
import wheels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest, curve
from panels import ARCH, FLAP, GRIP
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = dict(radius=RADIUS, width=TYRE['F'], rim=.2105, face=.082, hub=.046, disc=.126)  # 16 inch
PLATE = dict(F=(-.690, .434), R=(2.901, .506))  # x and y of the middle of their faces
MIRROR = dict(at=(.585, .991, .832), size=(.122, .062, .098), foot=(.500, .912, .060))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there
PIPE = dict(at=(2.700, .268, -.40), radius=.021)  # the end of the exhaust, hidden behind the lower edge of the bumper (only guessed at)


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 2.6), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2)) & (P[..., 0] < 2.5)), pane=View(K, b, Z, Y, lambda P: P[..., 0] > 2.60))


# ---- in front
def blade(chart, line, room, front='silver', role='gloss', high=.0055, deep=.040, face=.010, step=.05, fine=2, name=''):
    """bits.blade, but a bar keeps the places where it is bent: there points are taken at even steps and the bends are lost. A bar that lies across an opening behind the skin: its bright edge looks out, its flat sides go in. line: places on the chart; room: the opening it is cut to"""
    out = []; g = LineString(line) & room
    for l in (g.geoms if hasattr(g, 'geoms') else [g]):
        if l.length < .03: continue
        q = np.array(l.simplify(.0004 if fine == 2 else .002).coords); d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t = np.unique(np.concatenate([np.linspace(a, b, int(np.ceil((b - a) / step)) + 1) for a, b in zip(d, d[1:])]).round(6)); q = np.stack([np.interp(t, d, q[:, i]) for i in (0, 1)], 1); h = high
        way = q[-1] - q[0]; way = np.array([-way[1], way[0]]) / np.hypot(*way); way = way if way[1] > 1e-3 or abs(way[1]) <= 1e-3 and way[0] > 0 else -way # across it: up, or outward for one that stands
        def rows(R): G = []; [G.append((lambda P, N: P - N * w)(*chart.at(q + way * v))) for v, w in R]; return np.stack(G, 1)
        c = chart.at(q)[0]; ahead = chart.at(q)[1]
        for r, R in ((front, [(h / 2 - .0008, face + .0012), (h / 2 - .0014, face), (-h / 2 + .0014, face), (-h / 2 + .0008, face + .0012)] if fine == 2 else [(h / 2, face), (-h / 2, face)]), (role, [(h / 2, face + .0012), (h / 2 + .0015, deep)]), (role, [(-h / 2, face + .0012), (-h / 2 - .0060, deep)]))[:3 if fine == 2 else 1]: # from afar its sides are as dark as what lies behind them
            G = rows(R); m = len(R); side = 0 if r == front and len(R) != 2 or r == front else np.sign(R[0][0]); up = unit(chart.at(q + way * .01)[0] - c); out.append(sheet(r, G, name=name, out=lambda P, s=side, m=m: np.repeat(ahead if s == 0 else up * s, m, 0)))
            if m == 2 and side == 0: out[-1]['N'] = unit(np.stack([ahead * .55 + up * .83, ahead * .55 - up * .83], 1)).reshape(-1, 3) # one flat strip stands for the rounded edge: the slopes of its two rims, or it would mirror only the dark ground
    return out


def bars(S, R, level):
    """the bars that lie across the two openings of the mouth"""
    if level == 2: return []
    front = views(S)['front']; room = R['mouth'].buffer(-.002) - unary_union([R[k] for k in ('fog', 'field', 'silver', 'radar')]).buffer(.002); out = []
    bar = lambda q, high: blade(S.ring, front(panels.dense(q, .02)), room, 'slat', 'void', high, .050, .018, .16, 1 - level, 'front')
    out += bar([(.002, .566), (.42, .566)], .008 if level == 0 else .012)  # one level bar in the upper slit
    for k in range(4 if level == 0 else 2):  # below the plate one bar, repeated: it steps up twice on its way to the middle, a third of the pitch each time
        y = .359 - .043 * k if level == 0 else .330 - .055 * k; out += bar([(.002, y + .030), (.130, y + .030), (.170, y + .016), (.328, y + .016), (.354, y), (.45, y)], .014 if level == 0 else .018)
    if level == 0:
        for y in (.41, .375, .34, .305): out += blade(S.ring, front(np.array([(.676, y), (.72, y)])), R['corner_F'].buffer(-.001), 'slat', 'void', .006, .014, .004, .1, 1, 'front')
    return [dict(p, part='grille') for p in out]


# ---- fittings
def mirror(S, level):
    """a shell with flat faces and round edges, broad at the car and lower at its outer end, on a flat black foot that runs on under it to its outer end"""
    at, (L, h, w), (x, y, long) = np.array(MIRROR['at']), MIRROR['size'], MIRROR['foot']; m, n = ((6, 22), (3, 10), (3, 8))[level]; s = np.sin(np.linspace(0, np.pi / 2, m)); t = np.arange(n + 1) * 2 * np.pi / n; sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; name = 'doorF'
    def ring(s, grow=1.):
        k = (1 - s ** 3.2) ** .52 * grow; p = .55 + .45 * s ** 1.5; a, b = sgn(np.sin(t), p), sgn(np.cos(t), p)  # square at the glass, round at the nose
        return np.stack([at[0] - L * s + .030 * b * (1 - s) + .008 * a * (1 - s), at[1] + h * k * a * (1 - .12 * b) - .012 * b * k - .012 * s, at[2] + w * k * b - .022 * s], -1)
    G = np.stack([ring(v) for v in s], 1); mid = at - [L * .35, 0, 0]; out = lambda P: P - mid; back = lambda P: np.tile([1., 0, 0], (len(P), 1))
    parts = [bits.sheet('paint', G, name=name, out=out)]; lip = np.stack([ring(0), ring(0, .95) + [-.001, 0, 0], ring(.05, .92)], 1); parts.append(bits.sheet('gloss', lip, name=name, out=lambda P: back(P) + (mid - P) * 3)); face = ring(.045, .925); c = face[:-1].mean(0); parts.append(bits.sheet('mirror', np.stack([face, np.tile(c, (n + 1, 1))], 1), name=name, out=back))
    X, N = S.body.at(S.body.uv(bits.lift(S, np.array([[x, y]])))); X, N = X[0], N[0]; end = at + [-L * .40, -h * .98, -w * .60]; last = at + [-L * .36, -h * .90, w * .84]; go = np.stack([X - N * .016, end, (end + last) / 2 + [0, -.004, 0], last, last + [0, .004, .006]]); k = np.array([0, .5, .8, .96, 1.])[:, None]
    parts.append(bits.tube('gloss', go, [1, 0, 0], unit(np.cross(end - X, [1., 0, 0])), np.interp(k[:, 0], [0, .5, .96, 1], [long, .050, .040, 1e-4]), np.interp(k[:, 0], [0, .5, .96, 1], [.022, .014, .010, 1e-4]), .6, (10, 4, 4)[level], name)); return parts


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += bars(S, R, level) + of('mirror', mirror(S, level))
    q = S.body.uv(np.array([[x, y, z] for x, y in ((2.600, 1.358), (2.610, 1.337)) for z in (0, .065, .125)])); P, N = S.body.at(q); P = P + N * (.0015 if level == 0 else .005); P[[0, 3], 2] = 0; N = N.copy(); N[[0, 3], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, N[0]), name='lid', piece='lamp', part='stop'))  # the third brake lamp, in the edge over the rear window
    front = bits.plate(PLATE['F'], True, name='front', deep=.040); rear = bits.plate(PLATE['R'], False, name='rear', deep=.030); plates = of('plate', front) + of('plate', rear); one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        two += [dict(p, part='handle') for h in 'FR' for p in bits.handle(S, *GRIP[h], 'door' + h, fine, .205, 'paint')]; one += [dict(p, part='fin') for p in bits.fin(S, 2.27, fine=fine, long=.145, tall=.046, half=.026)]
        x, y, z = PIPE['at']; r = PIPE['radius']; n = (10, 6)[level]; T = np.array([(-.30, r), (0, r), (-.03, r - .003)]); one += [dict(p, P=p['P'] + [x, y, z], part='exhaust') for p in (turned('steel', T[:2, 0], T[:2, 1], n, lambda q: q * [0, 1, 1] + [1e-3, 0, 0], 'pan'), turned('void', [-.01, -.01], [.0002, r - .001], n, lambda q: np.array([1., 0, 0]), 'pan'))]
    if level == 0:
        one += [dict(p, part='wiper') for p in wipers(S, fine)] + [dict(p, part='wiper_rear', name='lid') for p in wiper_rear(S, fine)]
        K = Sheets(S, .2, 0, 1, 0, .0006, .002); x, y, r = FLAP; t = np.linspace(0, 2 * np.pi, 33); K.ribbon('gloss', 'body', V['flank'](np.stack([x + r * np.cos(t), y + r * np.sin(t)], 1)), .0032, -.0012, name='side', step=.03); one += [dict(p, part='flap') for p in K.parts]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .25, .45, .58, .66], [.150, .163, .205, .262, .330]) + d * .80; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.50, -.030), (.17, .030)], [(.50, .022), (-.10, .040)], fine=fine, high=.009) + bits.wiper(screen, [(-.02, -.030), (-.33, .026)], [(-.12, .018), (-.52, .034)], fine=fine, high=.009)


def wiper_rear(S, fine):
    pane = views(S)['pane']
    def screen(z, d): z, d = np.asarray(z, float), np.asarray(d, float); P, N = S.body.at(pane(np.stack([np.maximum(np.abs(z), .002), 1.030 + d], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.0, .010), (-.05, .026), (-.17, .034)], [(-.01, .042), (-.33, .044)], fine=fine, high=.010)


# ---- the wheels
DEG = lambda a, r: (-r * np.sin(np.radians(a)), r * np.cos(np.radians(a)))  # an angle from the top, clockwise as seen from outside the left side (its front is on the left), and a radius -> (z, y)
ARC = lambda a, b, r, n=5: [DEG(t, r) for t in np.linspace(a, b, n)]
OUT = .2085  # where the bright faces end at the rim
WINDOW = [(8, .1790), (35, .1870), (63, .1600), (67, .0830), (3, .0920), (0, .1150)]  # one of the four openings (degrees, metres)
BLADE = [*ARC(1.5, 66.4, OUT, 9), DEG(68, .1785), *ARC(34.7, 4, .2035, 5), DEG(-13.4, .119), DEG(-18.4, .155), DEG(-4.6, .161)]  # the bright face, read from the photograph from the side laid flat: a broad blade along the rim, a thin line on along it and in, and a point at its inner end
RIB = [(68.8, .2060), (90, .2060), (84.5, .1665), (70.5, .1660)]  # between two of them fine ribs


def turned90(q, i): a = np.pi / 2 * i; q = np.asarray(q, float); return np.stack([q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a), q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a)], 1)


def flat(role, g, x, name='face'):
    """a flat region (z, y of the wheel) as a sheet facing outwards; x: how far out it lies at a distance from the axle"""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    P, E = [], []
    for ring in (g.exterior, *g.interiors): q = np.array(ring.coords)[:-1]; k = len(P); P += q.tolist(); E += [(k + i, k + (i + 1) % len(q)) for i in range(len(q))]
    V, _, F, *_ = delaunay_2d_cdt([Vector(p) for p in P], E, [], 0, 1e-6, True); V, F = np.array([tuple(v) for v in V]), np.array([tuple(f) for f in F]); c = V[F].mean(1); F = F[[g.contains(Point(p)) for p in c]]
    rad = np.hypot(*V.T); h = 1e-4; slope = (x(rad + h) - x(rad - h)) / (2 * h); N = unit(np.c_[np.ones(len(V)), -V * (slope / np.maximum(rad, 1e-6))[:, None]]); Q = np.c_[x(rad), V[:, 1], V[:, 0]]; f = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]]); return dict(role=role, P=Q, N=N[:, [0, 2, 1]], F=np.where(f[:, :1] < 0, F[:, ::-1], F), name=name)


def wheel(h, level):
    """x out of the car, its middle at the origin. level 0 and 1: the nodes of LOD0 and LOD1; 2: a part of the body of LOD2"""
    s = WHEEL; w, r, f = s['width'] / 2, s['rim'], s['face']; n = (28, 14, 12)[level]; out = lambda q: np.array([1., 0, 0]); face = lambda q: f + .008 * smooth((q - .06) / .13) - .006 * smooth((.044 - q) / .010)  # the face lies deepest at the hub and comes out to the rim
    blades = [Polygon(turned90(BLADE, i)).buffer(0) for i in range(4)]; windows = [Polygon(turned90([DEG(*p) for p in WINDOW], i)) for i in range(4)]; disc = Polygon([((r - .004) * np.sin(t), (r - .004) * np.cos(t)) for t in np.arange(n) * 2 * np.pi / n])
    if level == 2:
        return [turned('tyre', [w - .015, w, w - .022, -w + .022], [r, r + .040, RADIUS, RADIUS], 12, lambda q: q * [.6, 1, 1], 'tyre'), turned('gloss', [f, w - .015], [.0002, r], 12, out, 'rim'), turned('tyre', [-w + .022, -w + .022], [RADIUS, .0002], 8, lambda q: np.array([-1., 0, 0]), 'inner')] + [flat('cutface', biggest(g.simplify(.006)), lambda q: 0 * q + f + .016) for g in blades]
    fine = 1 - level; side = [(w - .012, r + .001), (w - .003, r + .011), (w + .001, r + .038), (w - .007, RADIUS - .012), (w - .022, RADIUS - .001)] if fine else [(w - .012, r), (w, r + .036), (w - .02, RADIUS - .001)]
    T = np.array(side + ([(-w + .022, RADIUS - .001), (-w, r + .040), (-w + .012, r)] if fine else [(-w + .02, RADIUS - .001), (-w + .006, r)])); L = [turned('tyre', T[:, 0], T[:, 1], n, lambda q: q * [.6, 1, 1], 'tyre')]
    lip = np.array([(w - .012, r + .004), (w - .0075, r - .0005), (w - .010, r - .004)] if fine else [(w - .012, r + .004), (w - .010, r - .004)]); barrel = np.array([(w - .014, r - .006), (.02, r - .020), (-w + .012, r - .002)] if fine else [(w - .014, r - .006), (0., r - .020)])
    L += ([turned('alloy', *lip.T, n, lambda q: q * [0, -.4, -.4] + [1, 0, 0], 'lip')] if fine else []) + [turned('barrel', *barrel.T, n, lambda q: -q * [0, 1, 1], 'barrel')]
    hole = unary_union(windows); bright = unary_union([g.simplify(.0006 if fine else .004) for g in blades]) - hole; plate = disc - hole - bright; L += [flat('alloy', g, face) for g in parts_of(plate)] + [flat('cutface', g, lambda q: face(q) + .0004) for g in parts_of(bright)]
    for g in windows:  # the sides of the openings: a bevel, then straight in
        q = np.array(g.exterior.coords)[:-1]; x = face(np.hypot(*q.T)); m = np.array(g.centroid.coords[0]); rows = [np.c_[x, q[:, ::-1]], np.c_[x - .012, (q + (m - q) * .09)[:, ::-1]], np.c_[x - .045, (q + (m - q) * .12)[:, ::-1]]] if fine else [np.c_[x, q[:, ::-1]], np.c_[x - .035, (q + (m - q) * .10)[:, ::-1]]]; L.append(sheet('alloy', np.stack(rows, 1), True, 'side of an opening', lambda P, m=m: np.array([0, m[1], m[0]]) - P * [0, 1, 1]))
    if fine:
        for i in range(4):
            for u in (.10, .32, .54, .76, .98): a = [RIB[0][0] + (RIB[1][0] - RIB[0][0]) * u, RIB[3][0] + (RIB[2][0] - RIB[3][0]) * u]; lo = RIB[3][1] + (RIB[2][1] - RIB[3][1]) * u; q = turned90([DEG(a[0] - .9, .2060), DEG(a[0] + .9, .2060), DEG(a[1] + .9, lo), DEG(a[1] - .9, lo)], i); L.append(flat('slate', Polygon(q), lambda q: face(q) + .0006))
            c = turned90([DEG(-6, .0455)], i)[0]; t = np.arange(6) * np.pi / 3; L.append(dict(role='steel', P=np.c_[np.full(6, f + .002), c[1] + .0085 * np.sin(t), c[0] + .0085 * np.cos(t)], N=np.tile([1., 0, 0], (6, 1)), F=np.array([[0, k + 1, k] for k in range(1, 5)]), name='nut'))
        L += [turned('gloss', [f - .001, f - .003], [.0002, .024], 10, out, 'cap'), turned('iron', [.030, .030, .012], [.050, s['disc'] - .002, s['disc']], 16, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')]
    L += [turned('liner', [.004, .004] if fine else [.02, .02], [.0002, r - .02], 12 if fine else 8, out, 'back'), turned('liner', [.03 - w] * 2, [r + .004, .0002], 12 if fine else 8, lambda q: np.array([-1., 0, 0]), 'inner')]  # seen from under the car the wheel is closed
    return L


# ---- below and inside
PAN = [-.62, -.40, 0, 1.95, 2.35, 2.62, 2.90], [.228, .222, .216, .216, .222, .245, .262]  # how high the pan lies along the car (x, y)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); inner = .47; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        t = np.linspace(-.40, np.pi + .40, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - ARCH; q = HUB[h] + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[HUB[h] + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .55)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .004); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > .035]); j = (k + 1) % n
    K.add('trim', np.concatenate([P - N * top, P - N * floor]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]), 'frame')


def opened(S, B, R, level):
    """what an open door, hood or boot shows: the frames of the doors, the inner side of the lids, the tray under the hood, the floor and the sides of the boot"""
    step, fine, sag = ((.8, .009, .014), (1., .022, .020))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    def edged(*a):
        """the side of an opening whose edge follows the skin closely: between two of its points it is a straight line, and where the side is creased it would come through"""
        old, K.fine = K.fine, .0045 if level == 0 else fine; K.wall(*a); K.fine = old
    for F in (B['doorF'], B['doorR']): F = F.simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame')
    for F, name in ((B['doorF'], 'doorF'), (B['doorR'], 'doorR')):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(.004).buffer(-.002, join_style='mitre'), .006, .036, name)
        if level == 0: F = F.simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.050, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = biggest(R['lidpart'].buffer(1e-4)); upper = biggest(B['gate'] - B['back'].buffer(-.022))
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    def own_(chart, g):
        """the edges of a lid that are edges of the car, without those that run along the join of the two charts"""
        o = g.boundary - rest[chart].buffer(2e-3); return [l for l in getattr(o, 'geoms', [o]) if not l.within(rest[chart].buffer(.05))]
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in own_(chart, g)])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the hatch: a painted edge, and a mat of felt or a panel within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, g & edge, depth=d, name=name, **plain); K.cut('felt', chart, (g - edge).simplify(fine), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.014, cap_style='flat') for q in ([(-.40, .16), (-.02, .14)], [(-.33, .44), (-.02, .42)], [(-.20, .002), (-.20, .52)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    k = len(K.parts); K.cut('interior', 'body', inset('body', upper, .004).simplify(fine), depth=.024, name='lid', **plain); K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]  # the frame of the window of the hatch, from inside
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.024 + .071 * smooth((nose_.query(P)[0] - .09) / .20))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps lie right below it
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['gate']), ('ring', whole_lid)): own = own_(chart, g); K.cut('paint', chart, unary_union([g & l.buffer(.040, cap_style='flat') for l in own]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    x0, x1, y0, y1, w = 2.16, 2.805, .600, .985, .510  # the boot: from the back of the rear seat to the sill, its floor and its shelf, half its width
    quad([(x0, y0, w), (x0, y0, -w), (x1, y0, -w), (x1, y0, w)], (0, 1, 0)); quad([(x1, y0, w), (x1, y0, -w), (x1 + .012, .672, -w), (x1 + .012, .672, w)], (-1, .1, 0))
    for k in (1, -1): quad([(x0, y0, w * k), (x1, y0, w * k), (x1 - .035, y1, .555 * k), (x0 + .1, y1, .555 * k)], (0, .1, -k))
    quad([(x0, y0, w), (x0, y0, -w), (x0 + .10, y1, -w), (x0 + .10, y1, w)], (1, 0, 0)); quad([(.46, .20, .62), (.46, .20, -.62), (.40, .60, -.62), (.40, .60, .62)], (1, .08, 0)); quad([(.40, .60, .62), (.40, .60, -.62), (.38, .93, -.62), (.38, .93, .62)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the battery, the tank. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.040: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by; n, m = (8, 4) if level == 0 else (6, 3)
    return [box(r, (x, under_(x - a * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', -.17, .05, .12, .036, .17), ('cover', -.20, .33, .11, .034, .10), ('tank', -.12, -.42, .06, .030, .07), ('ridge', -.20, -.26, .10, .034, .08))[:1 if level else None]]


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, the arm rest, the pocket
    'F': [('interior', .060, [(.50, .815), (1.38, .860), (1.39, .925), (.52, .885)]), ('field', .050, [(.48, .640), (1.36, .660), (1.37, .845), (.47, .800)]), ('interior', .095, [(.66, .575), (1.34, .610), (1.35, .680), (.95, .665), (.66, .630)]), ('interior', .072, [(.70, .325), (1.32, .335), (1.31, .450), (.74, .440)]), ('ridge', .052, [(.50, .35), (.63, .35), (.63, .49), (.50, .49)])],
    'R': [('interior', .060, [(1.48, .870), (2.20, .905), (2.27, .965), (1.49, .935)]), ('field', .050, [(1.47, .675), (2.06, .695), (2.20, .885), (1.48, .855)]), ('interior', .095, [(1.49, .615), (2.00, .640), (2.05, .710), (1.72, .700), (1.49, .680)]), ('interior', .072, [(1.48, .345), (1.80, .355), (1.86, .455), (1.48, .450)])]}


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    K = Sheets(S, .5, 0, 1, 0, (.004, .010)[level], .010); flank = views(S)['flank']; W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]).buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for h, L in () if level else DOORS.items():
        for role, deep, q in L[1:2] if level else L:
            g = Polygon(flank(dense(q, .04))).buffer(0); g = biggest((g.buffer(-.012).buffer(.012, quad_segs=2) if role != 'silver' else g) & B['door' + h].buffer(-.022) - W).simplify((.0015, .006)[level])
            K.cut(role, 'body', g, depth=deep, name='door' + h, **plain)
            if role != 'silver' and not level: K.wall(role, 'body', g, .028, deep, 'door' + h)
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


# ---- what is seen through the windows
CABIN = dict(seats=[(1.20, .535, .335, .220), (1.20, .535, -.335, .220)], bench=(1.93, .560, .50), dash=[(.40, .945), (.62, .975), (.76, .945), (.79, .80), (.70, .60), (.56, .43)], wheel=(.880, .900, .335, .178, .42), floor=(.50, 2.20, .275, .58), console=1.16, rests=.30)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .555, z), floor=.275, feet=((f, .35, z + .085), (f, .35, z - .085))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.20, .335, .66), ('passenger', 'right', 'FR', 1.20, -.335, .70), ('rear_left', 'left', 'RL', 1.90, .30, 1.45), ('rear_right', 'right', 'RR', 1.90, -.30, 1.45))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    edge = [(.05, .900, .60), (.25, .902, .685), (.90, .905, .700), (2.20, .945, .695), (2.55, .975, .690), (2.79, .990, .58)]  # out to the skin on every side
    floor = edge + [(x, y, -z) for x, y, z in edge[::-1]]; face(floor, (0, 1, 0)); face(floor, (0, -1, 0))
    for k in (1, -1): face([(2.38, .985, .660 * k), (2.75, .985, .57 * k), (2.50, 1.30, .45 * k), (2.28, 1.33, .46 * k)], (0, 0, -k))  # the rear pillars from inside
    roof = [(1.06, 1.345, .480), (1.70, 1.375, .480), (2.25, 1.350, .470), (2.48, 1.315, .440)]; face(roof + [(x, y, -z) for x, y, z in roof[::-1]], (0, -1, 0))  # and the roof
    for x0, x1, y, z, w, k in ((1.42, 1.52, 1.20, .335, .20, .13), (1.42, 1.52, 1.20, -.335, .20, .13), (2.20, 2.30, 1.16, 0, .50, .42)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, .92, z + w), (x0, .92, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, .92, z + w), (x1 + .02, .92, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); u0, u1 = .36, 2.70; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .028), ('back', .030))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest((B['side'] | B['sill'] | B['fender']) & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035), ('body', rest(B['shield'], clear['shield']), 'cabin', 'interior', .035)] + [('body', rest(B['tailtop']), 'cabin', 'interior', .035), ('body', rest(B['bar_R']), 'lid', 'interior', .035)] + [('body', rest(B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    def plane(q, n, both=False, role='interior', name='cabin'):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role=role, P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name=name))
    plane([(2.27, .985, .555), (2.27, .985, -.555), (2.725, .990, -.54), (2.725, .990, .54)], (0, 1, 0), name='lid')  # the shelf over the boot goes up with the hatch
    plane([(2.27, .984, .555), (2.27, .984, -.555), (2.725, .989, -.54), (2.725, .989, .54)], (0, -1, 0), name='lid')  # and is seen from below then
    plane([(.46, .940, .50), (.46, .940, .685), (.80, .935, .690), (.80, .935, .50)], (0, 1, 0), True)  # the ends of the dashboard reach the doors
    plane([(.055, .905, .56), (.055, .905, -.56), (.22, .925, -.635), (.22, .925, .635)], (0, 1, 0)); plane([(.22, .925, .635), (.22, .925, -.635), (.46, .943, -.685), (.46, .943, .685)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    plane([(2.735, .75, .53), (2.735, .75, .66), (2.735, .980, .655), (2.735, .985, .53)], (-1, 0, 0), True); plane([(2.735, .75, .66), (2.655, .75, .715), (2.655, .972, .712), (2.735, .980, .655)], (-1, 0, -.6), True)  # before the rear lamps, or their red glass shows from in front through the windscreen
    x0, x1, y, wide = CABIN['floor']; plane([(x0, y, wide), (2.0, y, wide), (2.0, y + .05, .715), (x0, y + .05, .715)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.0, .27, .715), (2.04, .50, .72), (2.16, .655, .725), (2.40, .690, .725), (2.70, .640, .70)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .44), (*c[:2], .44), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
