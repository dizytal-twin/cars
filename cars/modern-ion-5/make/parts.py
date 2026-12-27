"""What is not cut from the skin: mirrors, wipers, plates, wheels, the wheel houses and the pan, what an open door or hatch shows, and what is seen through the windows. How it is put together follows cars/science-evening/make/parts.py.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, ROUND, TYRE
import bits
import panels
import wheels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest
from panels import ARCH
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = dict(radius=RADIUS, width=TYRE['F'], rim=.2485, face=.098, hub=.050, disc=.160)  # 19 inch
PLATE = dict(F=(-.838, .500), R=(3.800, .607))  # x and y of the middle of their faces
MIRROR = dict(at=(.930, 1.158, .972), size=(.165, .066, .102), foot=(.790, 1.048, .075))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.05), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.2), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(6.5)) & (P[..., 0] < 2.8)))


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
    two += of('mirror', mirror(S, level))
    q = S.body.uv(np.array([[x, y, z] for x, y in ((3.206, 1.474), (3.220, 1.447)) for z in (0, .07, .14, .20, .27)])); P, N = S.body.at(q); P = P + N * (.004 if level == 0 else .006); P[[0, 5], 2] = 0; N = N.copy(); N[[0, 5], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([f for i in range(4) for f in ([i, i + 1, i + 6], [i, i + 6, i + 5])]), P, N[0]), name='lid', piece='lamp', part='stop'))  # the third brake lamp, in the edge over the rear window
    front = bits.plate(PLATE['F'], True, name='front', deep=.045); rear = bits.plate(PLATE['R'], False, name='rear', deep=.045); plates = of('plate', front) + of('plate', rear); one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        one += [dict(p, part='fin') for p in bits.fin(S, 2.600, fine=fine, long=.165, tall=.052, half=.028)]
    if level == 0: one += [dict(p, part='wiper') for p in wipers(S, fine)]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .15, .32, .48, .62, .71], [.150, .158, .184, .232, .302, .375]) + d * .93; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.58, -.030), (.22, .030)], [(.60, .022), (-.05, .040)], fine=fine, high=.009) + bits.wiper(screen, [(.02, -.030), (-.34, .026)], [(-.10, .018), (-.60, .034)], fine=fine, high=.009)


# ---- the wheels
DEG = lambda a, r: (-r * np.sin(np.radians(a)), r * np.cos(np.radians(a)))  # an angle from the top, clockwise as seen from outside the left side (its front is on the left), and a radius -> (z, y)
ARC = lambda a, b, r, n=5: [DEG(t, r) for t in np.linspace(a, b, n)]
OUT = .2450  # where the bright faces end at the rim
# One of five blades, bent like a hook, read from two photographs laid flat (metres, back and up from the axle). The bright face: from the bolts out to the bend, on to the rim, a thin line along the rim, and a short leg back in
HOOK = [(.0417, .0332), (.0469, .1491), (.0010, .2450), *[(-.2450 * np.sin(t), .2450 * np.cos(t)) for t in np.radians(np.linspace(4, 31, 5))], (-.1406, .1491), (-.1302, .1504), (-.1085, .2105), *[(-.2372 * np.sin(t), .2372 * np.cos(t)) for t in np.radians(np.linspace(25.5, 8.5, 4))], (.0350, .1393), (.0326, .0352)]
OPEN = [[(.0030, .2400), *[(.2440 * np.sin(t), .2440 * np.cos(t)) for t in np.radians(np.linspace(6, 38, 4))], (.0990, .1810), (.0570, .1500)],  # the two openings of one fifth: between a blade and the leg of the next one, and behind the bright line, in the blade itself
        [(-.1040, .2090), *[(-.2350 * np.sin(t), .2350 * np.cos(t)) for t in np.radians(np.linspace(24, 11, 3))], (-.0450, .2080), (-.1200, .1010), (-.1290, .1300), (-.1290, .1490)]]
BOLT = (9., .0575, .0160)  # the holes of the bolts: angle, how far out, radius

def turned_(q, i): a = -2 * np.pi / 5 * i; q = np.asarray(q, float); return np.stack([q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a), q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a)], 1)


def flat(role, g, x, name='face'):
    """a flat region (z, y of the wheel) as a sheet facing outwards; x: how far out it lies at a distance from the axle"""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    P, E = [], []
    for ring in (g.exterior, *g.interiors): q = np.array(ring.coords)[:-1]; k = len(P); P += q.tolist(); E += [(k + i, k + (i + 1) % len(q)) for i in range(len(q))]
    V, _, F, *_ = delaunay_2d_cdt([Vector(p) for p in P], E, [], 0, 1e-6, True); V, F = np.array([tuple(v) for v in V]), np.array([tuple(f) for f in F]); c = V[F].mean(1); F = F[[g.contains(Point(p)) for p in c]]
    rad = np.hypot(*V.T); h = 1e-4; slope = (x(rad + h) - x(rad - h)) / (2 * h); N = unit(np.c_[np.ones(len(V)), -V * (slope / np.maximum(rad, 1e-6))[:, None]]); Q = np.c_[x(rad), V[:, 1], V[:, 0]]; f = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]]); return dict(role=role, P=Q, N=N[:, [0, 2, 1]], F=np.where(f[:, :1] < 0, F[:, ::-1], F), name=name)


def outward(g, P):
    """which way is out of the flat region g at places on its outline (x, y, z of the wheel)"""
    q = np.array(g.exterior.coords)[:-1]; q = q if g.exterior.is_ccw else q[::-1]; d = unit(np.roll(q, -1, 0) - q); n = np.c_[d[:, 1], -d[:, 0]]; n = n + np.roll(n, 1, 0); k = cKDTree(q).query(np.asarray(P)[..., [2, 1]])[1]; return np.stack([0 * k, n[k][..., 1], n[k][..., 0]], -1)


def wheel(h, level):
    """x out of the car, its middle at the origin. level 0 and 1: the nodes of LOD0 and LOD1; 2: a part of the body of LOD2"""
    s = WHEEL; w, r, f = s['width'] / 2, s['rim'], s['face']; n = (26, 12, 11)[level]; out = lambda q: np.array([1., 0, 0]); face = lambda q: f + .008 * smooth((q - .06) / .13) - .006 * smooth((.044 - q) / .010)  # the face lies deepest at the hub and comes out to the rim
    blades = [Polygon(turned_(HOOK, i)).buffer(0) for i in range(5)]; windows = [Polygon(turned_(q, i)).buffer(0) for i in range(5) for q in OPEN]; disc = Polygon([((r - .004) * np.sin(t), (r - .004) * np.cos(t)) for t in np.arange(n) * 2 * np.pi / n])
    if level == 2:
        return [turned('tyre', [w - .015, w, w - .022, -w + .022], [r, r + .040, RADIUS, RADIUS], 12, lambda q: q * [.6, 1, 1], 'tyre'), turned('slate', [f, w - .015], [.0002, r], 12, out, 'rim'), turned('tyre', [-w + .022, -w + .022], [RADIUS, .0002], 11, lambda q: np.array([-1., 0, 0]), 'inner')] + [flat('cutface', biggest(g.simplify(.009)), lambda q: 0 * q + f + .018) for g in blades]
    fine = 1 - level; side = [(w - .012, r + .001), (w - .003, r + .011), (w, r + .050), (w - .022, RADIUS - .001)] if fine else [(w - .012, r), (w, r + .036), (w - .02, RADIUS - .001)]
    T = np.array(side + ([(-w + .022, RADIUS - .001), (-w, r + .040), (-w + .012, r)] if fine else [(-w + .02, RADIUS - .001), (-w + .006, r)])); L = [turned('tyre', T[:, 0], T[:, 1], n, lambda q: q * [.6, 1, 1], 'tyre')]
    lip = np.array([(w - .012, r + .004), (w - .008, r - .003)] if fine else [(w - .012, r + .004), (w - .010, r - .004)]); barrel = np.array([(w - .014, r - .006), (.02, r - .020), (-w + .012, r - .002)] if fine else [(w - .014, r - .006), (0., r - .020)])
    L += ([turned('alloy', *lip.T, n, lambda q: q * [0, -.4, -.4] + [1, 0, 0], 'lip')] if fine else []) + [turned('barrel', *barrel.T, n, lambda q: -q * [0, 1, 1], 'barrel')]
    hole = unary_union(windows); bright = unary_union([g.simplify(.0006 if fine else .003) for g in blades]); hole = hole - bright.buffer(.0004); plate = disc - hole - bright; L += [flat('slate', g, lambda q: face(q) - .004) for g in parts_of(plate)] + [flat('cutface', g, lambda q: face(q)) for g in parts_of(bright)]
    if fine:
        for g in parts_of(bright): q = np.array(g.exterior.coords)[:-1]; x = face(np.hypot(*q.T)); m = q - np.array([Point(p) .distance(g) for p in q])[:, None]; L.append(sheet('slate', np.stack([np.c_[x, q[:, ::-1]], np.c_[x - .006, q[:, ::-1]]], 1), True, 'edge', lambda P, g=g: outward(g, P)))  # they stand a little over the dark blades
    for g in parts_of(hole) if fine else ():  # the sides of the openings: a bevel, then straight in
        q = np.array(g.exterior.coords)[:-1]; x = face(np.hypot(*q.T)); m = np.array(g.centroid.coords[0]); rows = [np.c_[x, q[:, ::-1]], np.c_[x - .045, (q + (m - q) * .16)[:, ::-1]]] if fine else [np.c_[x, q[:, ::-1]], np.c_[x - .035, (q + (m - q) * .10)[:, ::-1]]]; L.append(sheet('slate', np.stack(rows, 1), True, 'side of an opening', lambda P, g=g: -outward(g, P)))
    if fine:
        for i in range(5): c = turned_([(BOLT[1] * np.sin(np.radians(BOLT[0])), BOLT[1] * np.cos(np.radians(BOLT[0])))], i)[0]; t = np.arange(6) * np.pi / 3; L.append(dict(role='void', P=np.c_[np.full(6, f - .0010), c[1] + BOLT[2] * np.sin(t), c[0] + BOLT[2] * np.cos(t)], N=np.tile([1., 0, 0], (6, 1)), F=np.array([[0, k + 1, k] for k in range(1, 5)]), name='nut'))
        L += [turned('gloss', [f + .003, f + .001, f - .010], [.0002, .0285, .031], 12, lambda q: q * [0, .3, .3] + [1, 0, 0], 'cap'), turned('iron', [.030, .030, .012], [.050, s['disc'] - .002, s['disc']], 16, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')]
    L += [turned('liner', [.004, .004] if fine else [.02, .02], [.0002, r - .02], 12 if fine else 8, out, 'back'), turned('liner', [.03 - w] * 2, [r + .004, .0002], n if not fine else 13, lambda q: np.array([-1., 0, 0]), 'inner')]  # seen from under the car the wheel is closed
    return L


# ---- below and inside
PAN = [-.82, -.40, 0, 3.0, 3.35, 3.60, 3.80], [.245, .228, .226, .226, .245, .300, .335]  # how high the pan lies along the car (x, y)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); inner = .52; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        t = np.linspace(-.40, np.pi + .40, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - ARCH; mid_ = np.array(ROUND[h]); q = mid_ + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[mid_ + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .55)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .002); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*ROUND[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > .035]); j = (k + 1) % n
    K.add('trim', np.concatenate([P - N * top, P - N * floor]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]), 'frame')


def beneath(S, by=.008):
    """keeps what lies behind the lip of the hatch inside the car. The lip is a sharp edge: a sheet laid square behind the face under it comes out through the top, one laid below the top comes out through that face (cars/modern-andante/make/parts.py)"""
    b, r = S.body.P.reshape(-1, 3), S.ring.P.reshape(-1, 3); b, r = b[(b[:, 0] > 3.30) & (b[:, 1] > .98)], r[(r[:, 0] > 3.45) & (r[:, 1] > .84)]; top, back = LinearNDInterpolator(b[:, [0, 2]], b[:, 1]), LinearNDInterpolator(r[:, [2, 1]], r[:, 0])
    def within(P):
        P = P.copy(); k = np.nonzero((P[:, 0] > 3.40) & (P[:, 1] > .85) & (P[:, 2] < .72))[0]
        for turn in (0, 1, 0): q = P[k]; most = (back(q[:, 2], q[:, 1]) if turn == 0 else top(q[:, 0], q[:, 2])) - by; P[k, turn] = np.fmin(q[:, turn], most)
        return P
    return within


def opened(S, B, R, level):
    """what an open door, hood or boot shows: the frames of the doors, the inner side of the lids, the tray under the hood, the floor and the sides of the boot"""
    step, fine, sag = ((.8, .009, .014), (1., .022, .020))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); W = unary_union([B[k] for k in ('pane_F', 'pane_R')]); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    def edged(*a):
        """the side of an opening whose edge follows the skin closely: between two of its points it is a straight line, and where the side is creased it would come through"""
        old, K.fine = K.fine, .0045 if level == 0 else fine; K.wall(*a); K.fine = old
    for F in (B['doorF'], B['doorR']): F = biggest(F.simplify(fine) - B['wheels'].buffer(.016)); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre', mitre_limit=1.2)).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame')
    for F, name in ((B['doorF'], 'doorF'), (B['doorR'], 'doorR')):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(.004).buffer(-.002, join_style='mitre'), .006, .036, name)
        if level == 0: F = biggest(F.simplify(.02) - B['wheels'].buffer(.018)); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre', mitre_limit=1.2) - W.simplify(.02), depth=.050, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = biggest(R['lidpart'].buffer(1e-4)); upper = biggest(B['gate'] - B['back'].buffer(-.022))
    b_, c_ = S.body, S.ring; rest = dict(body=unary_union([LineString(b_.U[:, 0]), LineString(b_.U[-1, S.row(4):]), LineString(b_.U[:, -1])]), ring=unary_union([LineString(c_.U[:, 0]), LineString(c_.U[0]), LineString(c_.U[-1]), LineString(c_.U[:, -1])]))  # the edges of the charts themselves are no edges of the car, but the front edge of the hood is one
    def own_(chart, g):
        """the edges of a lid that are edges of the car, without those that run along the join of the two charts"""
        o = g.boundary - rest[chart].buffer(2e-3); return [l for l in getattr(o, 'geoms', [o]) if not l.within(rest[chart].buffer(.05))]
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in own_(chart, g)])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the hatch: a painted edge, and a mat of felt or a panel within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, g & edge, depth=d, name=name, **plain); K.cut('felt', chart, (g - edge).simplify(fine), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.014, cap_style='flat') for q in ([(-.58, .20), (.02, .17)], [(-.48, .52), (.08, .49)], [(-.28, .002), (-.28, .60)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    k = len(K.parts); K.cut('interior', 'body', inset('body', upper, .004).simplify(fine), depth=.024, name='lid', **plain); K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]  # the frame of the window of the hatch, from inside
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.024 + .080 * smooth((nose_.query(P)[0] - .11) / .22) * (1 - .8 * smooth((P[:, 2] - .60) / .16)))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps lie right below it
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['gate']), ('ring', whole_lid)): own = own_(chart, g); K.cut('paint', chart, unary_union([g & l.buffer(.040, cap_style='flat') for l in own]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    within = beneath(S)
    for p in K.parts:
        if p['name'] in ('lid', 'frame'): p['P'] = within(p['P'])
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    x0, x1, y0, y1, w = 2.66, 3.640, .700, 1.070, .505  # the boot: from the back of the rear seat to the sill, its floor and its shelf, half its width
    quad([(x0, y0, w), (x0, y0, -w), (x1, y0, -w), (x1, y0, w)], (0, 1, 0)); quad([(x1, y0 - .16, w), (x1, y0 - .16, -w), (x1 + .010, y0 + .004, -w), (x1 + .010, y0 + .004, w)], (1, .1, 0))
    for k in (1, -1): quad([(x0, y0, w * k), (x1, y0, w * k), (x1 - .06, .87, w * k), (x0 + .06, .87, w * k)], (0, 0, -k)); quad([(x0 + .06, .87, w * k), (x1 - .06, .87, w * k), (x1 - .20, y1, .640 * k), (x0 + .12, y1, .690 * k)], (0, .6, -k))
    quad([(x0, y0, w), (x0, y0, -w), (x0 + .12, y1, -w), (x0 + .12, y1, w)], (1, 0, 0)); quad([(.55, .24, .72), (.55, .24, -.72), (.48, .70, -.72), (.48, .70, .72)], (1, .08, 0)); quad([(.48, .70, .72), (.48, .70, -.72), (.40, 1.02, -.70), (.40, 1.02, .70)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the lid of the small box for luggage, the battery, the tank: there is no engine"""
    top = views(S)['top']; under_ = lambda x, z, by=.040: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by; n, m = (8, 4) if level == 0 else (6, 3)
    return [box(r, (x, under_(x - a * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('cover', -.20, .02, .20, .040, .34), ('ridge', -.18, .50, .10, .034, .08), ('tank', -.10, -.54, .06, .030, .07), ('ridge', -.30, -.50, .08, .030, .07))][:0 if level else None]


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, the arm rest, the pocket
    'F': [('interior', .062, [(.66, .955), (1.66, 1.000), (1.67, 1.065), (.68, 1.025)]), ('field', .052, [(.64, .760), (1.64, .780), (1.65, .985), (.63, .940)]), ('interior', .098, [(.84, .690), (1.62, .725), (1.63, .800), (1.15, .785), (.84, .745)]), ('interior', .074, [(.86, .410), (1.60, .420), (1.59, .550), (.90, .540)])],
    'R': [('interior', .062, [(1.76, 1.005), (2.72, 1.040), (2.80, 1.100), (1.77, 1.070)]), ('field', .052, [(1.75, .800), (2.55, .820), (2.72, 1.020), (1.76, .985)]), ('interior', .098, [(1.77, .735), (2.42, .760), (2.48, .835), (2.05, .820), (1.77, .800)]), ('interior', .074, [(1.76, .430), (2.24, .440), (2.32, .560), (1.76, .555)])]}


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    K = Sheets(S, .5, 0, 1, 0, (.004, .010)[level], .010); flank = views(S)['flank']; W = unary_union([B[k] for k in ('pane_F', 'pane_R')]).buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for h, L in () if level else DOORS.items():
        for role, deep, q in L[1:2] if level else L:
            g = Polygon(flank(dense(q, .04))).buffer(0); g = biggest((g.buffer(-.012).buffer(.012, quad_segs=2) if role != 'silver' else g) & B['door' + h].buffer(-.022) - W).simplify((.0015, .006)[level])
            K.cut(role, 'body', g, depth=deep, name='door' + h, **plain)
            if role != 'silver' and not level: K.wall(role, 'body', g, .028, deep, 'door' + h)
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


# ---- what is seen through the windows
CABIN = dict(seats=[(1.360, .620, .375, .250), (1.360, .620, -.375, .250)], bench=(2.330, .630, .600), dash=[(.42, 1.040), (.76, 1.050), (.90, 1.020), (.93, .920), (.80, .800), (.66, .560)], wheel=(1.000, .985, .375, .182, .42), floor=(.58, 2.62, .330, .700), console=1.36, rests=.36)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .640, z), floor=.330, feet=((f, .41, z + .09), (f, .41, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.36, .375, .76), ('passenger', 'right', 'FR', 1.36, -.375, .80), ('rear_left', 'left', 'RL', 2.30, .37, 1.78), ('rear_right', 'right', 'RR', 2.30, -.37, 1.78))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    edge = [(.20, 1.010, .45), (.42, 1.012, .70), (.80, 1.015, .800), (2.40, 1.075, .790), (2.95, 1.090, .755), (3.32, 1.100, .690), (3.54, 1.095, .30)]  # out to the skin on every side
    floor = edge + [(x, y, -z) for x, y, z in edge[::-1]]; face(floor, (0, 1, 0)); face(floor, (0, -1, 0))
    for k in (1, -1): face([(2.86, 1.08, .750 * k), (3.30, 1.09, .680 * k), (3.02, 1.36, .56 * k), (2.62, 1.43, .59 * k)], (0, 0, -k))  # the rear pillars from inside
    roof = [(1.36, 1.460, .520), (1.90, 1.500, .530), (2.60, 1.480, .530), (3.05, 1.420, .480)]; face(roof + [(x, y, -z) for x, y, z in roof[::-1]], (0, -1, 0))  # and the roof
    for x0, x1, y, z, w, k in ((1.60, 1.71, 1.30, .375, .24, .15), (1.60, 1.71, 1.30, -.375, .24, .15), (2.62, 2.74, 1.28, 0, .60, .50)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, 1.03, z + w), (x0, 1.03, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, 1.03, z + w), (x1 + .02, 1.03, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R')]); u0, u1 = .44, 3.50; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .026), ('back', .040))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .039), ('body', rest((B['side'] | B['fender']) & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035), ('body', rest(B['shield'], clear['shield']), 'cabin', 'interior', .035)] + [('body', rest(B['lid_low']), 'lid', 'interior', .035), ('body', rest(B['lid_top']), 'lid', 'lining', .039)] + [('body', rest(B[d], W), d, 'interior', .031) for d in ('doorF', 'doorR')]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    def plane(q, n, both=False, role='interior', name='cabin'):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role=role, P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name=name))
    plane([(2.76, 1.075, .725), (2.76, 1.075, -.725), (3.30, 1.080, -.665), (3.545, 1.040, -.50), (3.545, 1.040, .50), (3.30, 1.080, .665)], (0, 1, 0), name='lid')  # the shelf over the boot goes up with the hatch
    plane([(2.76, 1.071, .725), (2.76, 1.071, -.725), (3.30, 1.076, -.665), (3.545, 1.036, -.50), (3.545, 1.036, .50), (3.30, 1.076, .665)], (0, -1, 0), name='lid')  # and is seen from below then
    plane([(.50, 1.035, .60), (.50, 1.035, .765), (.92, 1.025, .795), (.92, 1.025, .60)], (0, 1, 0), True)  # the ends of the dashboard reach the doors
    plane([(.19, 1.015, .45), (.19, 1.015, -.45), (.34, 1.025, -.66), (.34, 1.025, .66)], (0, 1, 0)); plane([(.34, 1.025, .66), (.34, 1.025, -.66), (.50, 1.037, -.755), (.50, 1.037, .755)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    plane([(3.515, .80, .55), (3.515, .80, .70), (3.490, 1.020, .690), (3.500, 1.030, .55)], (-1, 0, 0), True); plane([(3.515, .80, .70), (3.42, .80, .765), (3.40, 1.020, .745), (3.490, 1.020, .690)], (-1, 0, -.6), True)  # before the rear lamps, or their red glass shows from in front through the windscreen
    x0, x1, y, wide = CABIN['floor']; plane([(x0, y, wide), (2.50, y, wide), (2.50, y, .800), (2.42, y - .018, .858), (x0, y - .018, .858)], (0, 1, 0), True)  # and the floor sideways, down to the upper edge of the sills
    over = [(2.50, .33, .800), (2.55, .60, .810), (2.72, .82, .850), (3.0, .875, .850), (3.30, .820, .810), (3.45, .68, .77)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .50), (*c[:2], .50), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
