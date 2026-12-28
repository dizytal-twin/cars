"""What is not skin: wheels, the visor over the rear window, mirrors, grips, wipers, plates, the wheel houses and the pan, and what is seen when something stands open. Parts are [{ role, P, N, F, name }]."""
import numpy as np
from shape import HALF, HUB, RADIUS, TYRE, WHEELBASE
import bits
import wheels
from cabin import cabin
from cage import normals
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even
from surface import smooth, unit
from wheels import sheet, turned
import panels
from panels import ARCH, GRIP, biggest, curve

WHEEL = dict(radius=RADIUS, width=TYRE, rim=.2080, face=.080, hub=.058, disc=.128)


# ---- the wheel: x out of the car, its middle at the origin
def petals(s, by=0.):
    """five openings between broad spokes, each round at the rim and narrow at the hub"""
    out = []
    for i in range(5):
        a = 2 * np.pi * i / 5; q = [(.084, 0), (.102, .024), (.138, .045), (.168, .047), (.181, .024), (.183, 0), (.181, -.024), (.168, -.047), (.138, -.045), (.102, -.024)]; t = [(r * np.cos(a) - v * np.sin(a), r * np.sin(a) + v * np.cos(a)) for r, v in q]
        out.append(Polygon(panels.ring(t, 40)).buffer(by))
    return out


def wheel(level):
    """a plate of light grey paint with dark openings, inside a bright lip. level 0 and 1: the nodes of LOD0 and LOD1; 2: a part of the body of LOD2"""
    s = WHEEL; w, r = s['width'] / 2, s['rim']
    if level == 2:
        return [turned('tyre', [w - .015, w, w - .022, -w + .022], [r, r + .045, RADIUS, RADIUS], 12, lambda q: q * [.6, 1, 1], 'tyre'), turned('wheel', [s['face'], w - .015], [.0002, r], 12, lambda q: np.array([1., 0, 0]), 'rim'), turned('tyre', [-w + .022, -w + .022], [RADIUS, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner')] + [flat('gloss', p.simplify(.006), lambda q: 0 * q + s['face'] + .012) for p in petals(s)]
    fine = 1 - level; n = (24, 14)[level]; out = lambda q: np.array([1., 0, 0]); face = lambda q: s['face'] + .011 * smooth((q - .07) / .13) - .010 * smooth((.050 - q) / .012)  # the face lies deepest at the hub and comes out to the rim
    tyre = [(w - .012, r + .001), (w - .003, r + .012), (w + .001, r + .045), (w - .007, RADIUS - .014), (w - .024, RADIUS - .002)] if fine else [(w - .012, r), (w, r + .045), (w - .02, RADIUS - .002)]
    crown = [(.040, RADIUS)] if fine else []; T = np.array(tyre + crown + ([(-.040, RADIUS), (-w + .022, RADIUS - .002), (-w, r + .045), (-w + .012, r)] if fine else [(-x, y) for x, y in tyre[::-1]])); parts = [turned('tyre', T[:, 0], T[:, 1], n, lambda q: q * [.6, 1, 1], 'tyre')]
    lip = np.array([(w - .012, r + .004), (w - .0065, r - .001), (w - .012, r - .009)] if fine else [(w - .012, r + .004), (w - .012, r - .009)]); barrel = np.array([(w - .012, r - .009), (.02, r - .022), (-w + .012, r + .002)] if fine else [(w - .012, r - .009), (0., r - .020)])
    parts += [turned('rim', *lip.T, n, lambda q: q * [0, -.4, -.4] + [1, 0, 0], 'lip'), turned('gloss', *barrel.T, n, lambda q: -q * [0, 1, 1], 'barrel')]
    disc = Polygon([((r - .0075) * np.cos(t), (r - .0075) * np.sin(t)) for t in np.arange(n) * 2 * np.pi / n]); hole = unary_union([p.simplify(.0022 if fine else .005) for p in petals(s)]); parts.append(flat('wheel', disc - hole, face, .034 if fine else .06))
    for p in hole.geoms:  # the sides of the openings
        q = np.array(p.exterior.coords)[:-1]; x = face(np.hypot(*q.T)); m = p.centroid.coords[0]; G = np.stack([np.c_[x, q], np.c_[x - (.030 if fine else .02), q * .985 + np.array(m) * .015]], 1); parts.append(sheet('gloss', G, True, 'side of an opening', lambda P, m=m: np.array([0, *m]) - P * [0, 1, 1]))
    parts.append(turned('liner', [.010, .010], [r - .012, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner'))  # seen from under the car the wheel is closed
    if fine: parts += [turned('gloss', [s['face'] - .005, s['face'] - .007, s['face'] - .013], [.0002, .024, .029], 12, out, 'cap'), turned('steel', [.030, .030], [.060, s['disc']], 20, out, 'disc'), turned('liner', [.012, .012], [s['disc'] - .004, r - .02], 14, out, 'back')]
    else: parts.append(turned('liner', [.030, .030], [.0002, r - .02], 12, out, 'back'))
    return parts


def flat(role, g, x, step=None, name='face'):
    """a flat region (z, y of the wheel) as a sheet facing outwards; x: how far out it lies at a distance from the axle"""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    P, E = [], []
    for ring in (g.exterior, *g.interiors): q = np.array(ring.coords)[:-1]; k = len(P); P += q.tolist(); E += [(k + i, k + (i + 1) % len(q)) for i in range(len(q))]
    if step: a = np.concatenate([np.stack([r * np.cos(t), r * np.sin(t)], 1) for r, m in ((.055, 10), (.092, 10), (.135, 10)) for t in (np.arange(m) * 2 * np.pi / m + np.pi / m,)]); P += [p for p in a.tolist() if g.buffer(-.004).contains(Point(p))]
    V, _, F, *_ = delaunay_2d_cdt([Vector(p) for p in P], E, [], 0, 1e-6, True); V, F = np.array([tuple(v) for v in V]), np.array([tuple(f) for f in F]); c = V[F].mean(1); F = F[[g.contains(Point(p)) for p in c]]
    rad = np.hypot(*V.T); h = 1e-4; slope = (x(rad + h) - x(rad - h)) / (2 * h); N = unit(np.c_[np.ones(len(V)), -V * (slope / np.maximum(rad, 1e-6))[:, None]]); Q = np.c_[x(rad), V[:, 1], V[:, 0]]; f = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]]); return dict(role=role, P=Q, N=N[:, [0, 2, 1]], F=np.where(f[:, :1] < 0, F[:, ::-1], F), name=name)


# ---- on the skin
WING = dict(at=(2.492, 1.3896, 0), limits=[0, .42])  # its front edge in the middle, and how far its tail goes up


def visor(S, level, role='paint'):
    """the brim of the cap: a thin lip that carries the line of the roof on over the rear window. It is the wing: it turns up about its front edge (WING), and it hangs on the tailgate. Its edge at the back is two lamps, one for each side: the indicators that run outwards (make.py, lights)"""
    n, m = ((17, 9), (9, 5), (5, 4))[level]; z = np.linspace(-1, 1, n); K = Sheets(S); top = panels.View(K, S.body, panels.X, panels.Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5))); half = .535; G = []
    for t in z:
        a = abs(t); x0 = 2.492 - .040 * a ** 2.2; P, N = S.body.at(top([[x0, max(half * a, .002)]])); p, nrm = P[0].copy(), N[0].copy(); q, _ = S.body.at(top([[x0 + .100 * (1 - .75 * a ** 3), max(half * a, .002) * (1 - .01 * a)]])); q = q[0]; along = unit(np.array([1., -.235, 0])); reach = .175 * (1 - .62 * a ** 4); tip = p + along * reach; thick = .017 * (1 - .4 * a ** 4)
        up = [p + nrm * .0015, p + along * reach * .5 + [0, .004, 0], tip + [-.012, .0015, 0], tip + [0, -.004, 0]]; low = [tip + [-.006, -thick, 0], q + nrm * .0005]
        L = np.array(up + low); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]; L = L if m > 5 else L[[0, 2, 3, 4, 5]] if m == 5 else L[[0, 2, 4, 5]]; L[:, 2] = np.sign(t if t else 1) * np.abs(L[:, 2]); G.append(L)
    G = np.array(G); G[n // 2, :, 2] = 0; mid = G.mean(1); k = (4, 3, 2)[level]; parts = [sheet(role, G[:, :k], name='wing', out=lambda P: np.tile([0, 1., 0], (len(P), 1))), sheet('gloss', G[:, k:], name='wing', out=lambda P: np.tile([.4, -1., 0], (len(P), 1))), *(sheet('light_flow_' + s, G[of, k - 1:k + 1], name='wing', out=lambda P: np.tile([1., 0, 0], (len(P), 1))) for s, of in (('L', slice(n // 2, n)), ('R', slice(0, n // 2 + 1))))]
    for e, s in ((0, -1), (n - 1, 1)): q = G[e]; c = q.mean(0); parts.append(dict(role=role, P=np.vstack([q, c]), N=np.tile([0., .3, s], (len(q) + 1, 1)) / np.hypot(.3, 1), F=turn_to(np.array([[i, i + 1, len(q)] for i in range(len(q) - 1)]), np.vstack([q, c]), [0, 0, s]), name='wing'))
    return parts


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


MIRROR = (.700, 1.045, .868)  # the middle of its glass


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; of = lambda piece, L: [dict(p, piece=piece) for p in L]; two, one = [], []
    size, foot = (.140, .064, .092), (.690, .938, .075); two += of('mirror', bits.mirror(S, MIRROR, 'doorF', fine, size, foot))
    out = lambda y, front: (lambda P: P[:, 0].min() if front else P[:, 0].max())(on_ring(S, y, front)); plates = of('plate', bits.plate((out(.455, True) - .010, .455), True, name='front') + bits.plate((out(.478, False) + .008, .478), False, name='rear')); one += [plates[0], plates[6]] if level == 2 else plates
    if level == 2: return two, one
    two += bits.handle(S, *GRIP, 'doorF', fine, .150, 'chrome' if level == 0 else 'gloss')
    one += wipers(S, fine) + bits.fin(S, 2.27, fine=fine, long=.130, tall=.040, half=.026)
    room = R['intake'].buffer(-.002); front = panels.View(Sheets(S), S.ring, panels.Z, panels.Y, lambda P: P[..., 0] < .2)
    for y in (.330, .304, .280) if level == 0 else (.317, .290): two += bits.blade(S.ring, front(curve([(.002, y), (.25, y + .002), (.50, y + .004)], 30)), room, 'gloss', 'void', .010 if level == 0 else .013, .045, .014, .14, fine, 'front')
    return two, one


def on_ring(S, y, front, half=.27):
    P = S.ring.P[::8, ::4].reshape(-1, 3); P = P[P[:, 0] < 0] if front else P[P[:, 0] > 2.4]; return P[(np.abs(P[:, 1] - y) < .07) & (P[:, 2] < half)]


def wipers(S, fine):
    K = Sheets(S); top = panels.View(K, S.body, panels.X, panels.Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5)))
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .2, .4, .56, .64], [.362, .367, .386, .418, .442]) + d * .80; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.50, -.020), (.17, .055)], [(.47, .040), (-.12, .062)], fine=fine, high=.010) + bits.wiper(screen, [(-.02, -.020), (-.33, .050)], [(-.10, .034), (-.55, .050)], fine=fine, high=.010)


# ---- below and inside
def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); inner = .47; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = panels.View(K, S.ring, panels.X, panels.Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        t = np.linspace(-.33, np.pi + .33, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + .003) / np.cos((t[1] - t[0]) / 2) - ARCH; q = HUB[h] + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[HUB[h] + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .55)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .006); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], [-.6, -.4, 2.30, 2.60, 2.95], [.200, .175, .180, .250, .275]); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > 8e-3]); j = (k + 1) % n
    K.add('trim', np.concatenate([P - N * top, P - N * floor]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]), 'frame')


def opened(S, B, R, level):
    """what an open door, hood or tailgate shows: the frame of the door, the inner side of the lids, the tray under the hood, the floor and the sides of the boot"""
    step, fine, sag = ((.6, .005, .010), (1., .016, .014))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); W = B['pane_F'] | B['pane_Q']; F = B['door']; plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    K.cut('paint', 'body', (F.buffer(.002) - F.buffer(-.055)) - W, depth=.048, name='frame', **plain); K.wall('paint', 'body', F.buffer(-.001), .006, .048, 'frame')
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3))
    for chart, g, name, d in (('body', B['hood'], 'hood', .020), ('body', B['gate'] - B['back'], 'lid', .022), ('ring', R['gate'], 'lid', .026)): k = len(K.parts); K.cut('trim', chart, inset(chart, g, .004), depth=d, name=name, **plain); K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('under', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it: at the nose it would leave a gap
    for p in K.parts[k:]: p['P'] = p['P'] - [0, .10, 0]
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('under', np.concatenate([P - [0, .004 + sag, 0], P - [0, .10, 0]]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    for chart, g in (('body', B['gate']), ('ring', R['gate'])): own = g.boundary - rest[chart].buffer(1e-3); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    A = K.both(); x0, x1, y0, y1, z = 2.30, 2.86, .59, .98, .50; quad = lambda q, n: A.append(dict(role='interior', P=np.array(q, float), N=np.tile(np.array(n, float), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    quad([(x0, y0, z), (x0, y0, -z), (x1, y0, -z), (x1, y0, z)], (0, 1, 0)); quad([(x0, y0, z), (x1, y0, z), (x1 - .13, y1, z), (x0, y1, z)], (0, 0, -1)); quad([(x0, y0, -z), (x1, y0, -z), (x1 - .13, y1, -z), (x0, y1, -z)], (0, 0, 1)); quad([(.50, .20, .62), (.50, .20, -.62), (.44, .97, -.62), (.44, .97, .62)], (1, .08, 0)); return A


CABIN = dict(seats=[(1.27, .530, .345, .225), (1.27, .530, -.345, .225)], bench=(1.98, .545, .52), dash=[(.40, .965), (.70, .985), (.80, .935), (.80, .77), (.70, .57), (.55, .42)], wheel=(.930, .885, .345, .176, .42), floor=(.52, 2.55, .29, .60), console=1.32, rests=.38)
SEATS = [dict(name=n, side=s, door=d, hip=(1.27, .55, z), floor=.29, feet=((f, .365, z + .09), (f, .365, z - .09))) for n, s, d, z, f in (('driver', 'left', 'FL', .345, .70), ('passenger', 'right', 'FR', -.345, .75))]


def inside(S, B, level):
    W = B['pane_F'] | B['pane_Q']; u0, u1 = .62, 2.86; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); lining = [('body', B['roof'], 'cabin', 'interior', .035), ('body', biggest((B['side'] & between_) - W - B['door']), 'cabin', 'interior', .035), ('body', biggest((B['door'] - W).buffer(-.003)), 'doorF', 'interior', .035)]
    return cabin(S, CABIN, lining, -level)
