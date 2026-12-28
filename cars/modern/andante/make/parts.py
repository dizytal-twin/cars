"""What is not cut from the skin: the facets in the grille, mirrors, handles, plates, pipes, wheels, the wheel houses and the pan, what an open door shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, TYRE
import bits
import panels
import wheels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest, curve
from panels import ARCH, GRIP
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = {h: dict(radius=RADIUS, width=TYRE[h], rim=.2240, face=.090, hub=.046, disc=.140 if h == 'F' else .131) for h in 'FR'}  # 17 inch
# one of the five arms of the wheel as one sees it from outside when it points down: (how far below the axle, how far to the right), metres, read from a picture taken square from the side
SWORD = [(.029, -.028), (.110, -.043), (.2235, .0165), (.180, .0150), (.166, .0105), (.032, -.021)]  # the face that is cut bright: a long blade
SHOE = [(.198, -.104), (.171, -.031), (.168, -.018), (.2255, -.001), (.2150, -.058)]  # and the bright piece beside it at the rim
LEG = [(.030, -.020), (.166, .0105), (.180, .0150), (.2230, .0200), (.2060, .0700), (.083, .0185), (.050, .0100)]  # the dark flank on its other side
WEB = [(.050, -.034), (.110, -.043), (.166, .0105), (.200, .003), (.168, -.018), (.171, -.031), (.110, -.055)]  # the dark hollow between blade and shoe
PLATE = dict(F=(-.900, .490), R=(3.724, .522))  # x and y of the middle of their faces
MIRROR = dict(at=(.872, .988, .893), size=(.205, .062, .088), foot=(.735, .918, .062))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there
PIPE = dict(at=(3.500, .262, -.520), radius=.024)  # the end of the exhaust: on the right, under the bumper and bent down, so that one does not see it from behind
BADGE = dict(front=.700, lid=.928)  # where the maker's badge sits: only a plain disc (y)
FLAP = [(2.727, .858), (2.740, .905), (2.780, .932), (2.830, .934), (2.880, .917), (2.915, .880), (2.928, .834), (2.905, .803), (2.861, .790), (2.815, .792), (2.770, .808), (2.738, .832)]  # the flap of the tank, on the left (x, y)


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.1), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2))))


def few(q, fine):
    """a closed line in space with fewer points"""
    n = len(q); half = n // 2; a = panels.picked(q[:half + 1], fine); b = panels.picked(np.vstack([q[half:], q[:1]]), fine); return [*a[:-1], *[half + i for i in b[:-1]]]


# ---- in front
ROWS_ = np.linspace(.641, .338, 7)  # heights of the ledges of the grille: evenly spaced
KNOTS = np.array([-.112, .112, .281, .450, .619, .788])  # and its upright lines at the upper edge (z), a cell .169 wide apart; downwards they lean in to the middle, the upper ones as much as the lower
LEAN, TOE, RISE = .052, .050, .011  # by what share a row is narrower than the one over it; how far a facet reaches towards the middle; how much its outer corner lies higher


def jewels(S, R, level):
    """the grille: one moulded lattice of black plastic. Upright lines and ledges meet in knots and make the same cell again and again. At the outer side of each cell a three-cornered facet stands: its point is up on the upright line, its foot is the ledge; it reaches towards the middle and catches the light. A thin bright edge runs along every ledge from knot to knot: level, then up along the foot of the facet"""
    front = views(S)['front']; hole = panels.dense([*panels.GRILLE, panels.GRILLE[0]]); hole = unary_union([Polygon(np.r_[hole, [[-.01, hole[-1, 1]]], [[-.01, .337]]]).buffer(0), Polygon(hole).buffer(0), Polygon([(-.01, .337), (.002, .337), (.002, .642), (-.01, .642)])]).buffer(-.003) & Polygon([(.0004, 0), (1, 0), (1, 1), (.0004, 1)]); out = []; k_ = lambda i: 1 - LEAN * i; deep = (.007, -.0165, -.003)[level]; way = np.array([-1., 0, 0])
    if level == 2: return []  # at the second level the floor of the opening lies in the skin: there all of it stands before that
    def place(q, back): P, _ = S.ring.at(front(np.array(q, float))); return P + np.stack([deep + np.asarray(back), 0 * np.asarray(back), 0 * np.asarray(back)], -1)
    def patch(role, q, back):
        """a flat piece given by three or four places (z, y) and how deep each lies, as far as it lies in the opening"""
        q = np.array(q, float); C = np.linalg.lstsq(np.c_[q, np.ones(len(q))], np.array(back, float), rcond=None)[0]; g = Polygon(q).buffer(0) & hole
        for p in getattr(g, 'geoms', [g]):
            if p.area < 4e-6: continue
            v = np.array(p.exterior.coords)[:-1]; P = place(v, np.c_[v, np.ones(len(v))] @ C); n = np.linalg.svd(P - P.mean(0))[2][2]; n = n if n @ way > 0 else -n; out.append(dict(role=role, P=P, N=np.tile(n, (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, n), name='front', part='grille'))
    h = .0028 if level == 0 else .004
    for i in range(1, len(ROWS_)):
        y0, y1, up, low = ROWS_[i - 1], ROWS_[i], KNOTS * k_(i - 1), KNOTS * k_(i); last = i == len(ROWS_) - 1
        for j in range(1, len(KNOTS)):
            toe, a = low[j] - TOE * k_(i), max(low[j - 1], .0005); foot, knot, tip = (toe, y1), (low[j], y1 + RISE), (up[j], y0 + (RISE if i > 1 else 0))
            patch('jewel', [foot, knot, tip], [.004, .000, .012]); level or patch('slat', [knot, (low[j] + .012, y1 + RISE), (up[j] + .004, tip[1]), tip], [.000, .022, .026, .012])  # the facet, and the side of the upright line that looks away from the middle
            if last: continue
            if level: patch('silver', [(a, y1 - h), (low[j], y1 - h + RISE / 2), (low[j], y1 + h + RISE / 2), (a, y1 + h)], [-.002] * 4); continue
            for p, q in (((a, y1), foot), (foot, knot)):
                patch('silver', [(p[0], p[1] - h), (q[0], q[1] - h), (q[0], q[1] + h), (p[0], p[1] + h)], [-.002, -.002, -.002, -.002])
                if level == 0: patch('slat', [(p[0], p[1] + h), (q[0], q[1] + h), (q[0], q[1] + h + .007), (p[0], p[1] + h + .007)], [-.002, -.002, .030, .030])
    if level == 0: patch('gloss', [(.0005, .356), (.075, .356), (.075, .432), (.0005, .432)], [.001] * 4)  # the cover of the radar under the plate
    return out


# ---- fittings
def mirror(S, level):
    """a shell with flat faces and round edges, broad at the car and lower at its outer end, black below, on a flat black foot"""
    at, (L, h, w), (x, y, long) = np.array(MIRROR['at']), MIRROR['size'], MIRROR['foot']; m, n = ((5, 14), (3, 8), (3, 8))[level]; s = np.sin(np.linspace(0, np.pi / 2, m)); t = np.arange(n + 1) * 2 * np.pi / n; sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; name = 'doorF'
    def ring(s, grow=1.):
        k = (1 - s ** 2.7) ** .55 * grow; a, b = sgn(np.sin(t), .62), sgn(np.cos(t), .60)
        return np.stack([at[0] - L * s + .030 * b * (1 - s) + .008 * a * (1 - s), at[1] + h * k * a * (1 - .20 * b) - .012 * b * k - .012 * s, at[2] + w * k * b - .022 * s], -1)
    G = np.stack([ring(v) for v in s], 1); mid = at - [L * .35, 0, 0]; up = sgn(np.sin(t), .62); low = np.nonzero(up <= -.62)[0]; order = np.r_[low[-1]:n + 1, 1:low[0] + 1]; out = lambda P: P - mid; back = lambda P: np.tile([1., 0, 0], (len(P), 1))
    parts = [bits.sheet('paint', G[order], name=name, out=out), bits.sheet('gloss', G[low[0]:low[-1] + 1], name=name, out=out)]; lip = np.stack([ring(0), ring(0, .95) + [-.001, 0, 0], ring(.05, .92)], 1); parts.append(bits.sheet('gloss', lip, name=name, out=lambda P: back(P) + (mid - P) * 3)); face = ring(.045, .925); c = face[:-1].mean(0); parts.append(bits.sheet('mirror', np.stack([face, np.tile(c, (n + 1, 1))], 1), name=name, out=back))
    X, N = S.body.at(S.body.uv(bits.lift(S, np.array([[x, y]])))); X, N = X[0], N[0]; end = at + [-L * .40, -h * .80, -w * .35]; k = np.linspace(0, 1, (4, 2, 2)[level])[:, None]; go = (X - N * .016) * (1 - k) + end * k
    parts.append(bits.tube('gloss', go, [1, 0, 0], unit(np.cross(end - X, [1., 0, 0])), long + (.052 - long) * k[:, 0] ** .7, np.interp(k[:, 0], [0, 1], [.024, .018]), .6, (8, 6, 6)[level], name)); return parts


def disc(K, chart, view, y, radius, name, role, by, region, part='badge'):
    """a flat round patch on the skin in the middle of the car: its left half"""
    t = np.linspace(-np.pi / 2, np.pi / 2, 9); g = Polygon(view(np.maximum(np.stack([radius * np.cos(t), y + radius * np.sin(t)], 1), [1e-4, -9]))).buffer(0) & region; k = len(K.parts); K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=by, follow=False, name=name); K.parts[k:] = [dict(p, part=part) for p in K.parts[k:]]


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += jewels(S, R, level) + of('mirror', mirror(S, level))
    K = Sheets(S, .5, 0, 1, 0, 2e-4, .004)
    if level < 2:
        disc(K, 'ring', V['front'], BADGE['front'], .036, 'front', 'chrome', -.0015, R['brow']); disc(K, 'ring', V['front'], BADGE['front'], .031, 'front', 'gloss', -.0025, R['brow']); disc(K, 'ring', V['back'], BADGE['lid'], .036, 'lid', 'chrome', -.0015, R['lid']); disc(K, 'ring', V['back'], BADGE['lid'], .031, 'lid', 'gloss', -.0025, R['lid'])
    for x in ((2.662, 2.680),): P, N = S.body.at(V['top'](np.array([[a, z] for a in x for z in (.002, .10, .20)]))); P, N = P - N * .012, N.copy(); P[[0, 3], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, N[0]), name='back', piece='lamp', part='stop'))  # the third brake lamp, behind the upper edge of the rear glass
    two += K.parts; front = bits.plate(PLATE['F'], True, name='front', deep=.030); rear = [dict(p, piece='plate') for p in bits.plate(PLATE['R'], False, name='rear', deep=.012)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        if level == 0: x, y, z = PIPE['at']; d = unit(np.array([.85, -.30, 0])); c = np.array([x, y, z]); one += [dict(p, part='exhaust') for p in (bits.tube('iron', np.stack([c - d * .16, c]), [0, 0, 1], np.cross(d, [0, 0, 1.]), PIPE['radius'], PIPE['radius'], 1., 10, 'rear'), bits.tube('void', np.stack([c, c + d * .001]), [0, 0, 1], np.cross(d, [0, 0, 1.]), PIPE['radius'] * .85, PIPE['radius'] * .85, 1., 10, 'rear'))]
        two += [dict(p, part='handle') for h in 'FR' for p in bits.handle(S, *GRIP[h], 'door' + h, fine, .205, 'paint')]; one += [dict(p, part='fin') for p in bits.fin(S, 2.42, fine=fine, long=.160, tall=.050, half=.026)] + ([dict(p, part='wiper') for p in wipers(S, fine)] if level == 0 else [])
    if level == 0: K = Sheets(S, .2, 0, 1, 0, .0006, .002); g = Polygon(V['flank'](dense(FLAP))).buffer(0).buffer(-.020).buffer(.020, quad_segs=5).simplify(.0008); K.ribbon('gloss', 'body', np.array(g.exterior.coords), .0036, -.0026, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if not p.get('right')]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .2, .42, .60, .735], [.262, .275, .312, .360, .415]) + d * .85; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.60, -.015), (.22, .025)], [(.60, .020), (-.05, .034)], fine=fine, high=.008) + bits.wiper(screen, [(.02, -.015), (-.34, .022)], [(-.12, .014), (-.58, .026)], fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """five arms, each a long blade that is cut bright and leans, a dark flank on one side of it and a bright shoe at the rim on the other"""
    f, w = s['face'], s['width'] / 2; L = []; high = lambda r: np.interp(r, [.028, .110, .170, .2255], [f - .020, f - .004, f, w - .0155])
    def face(role, q, back, a, edge=None, deep=.040):
        q = np.array(q); c, d = np.cos(a), np.sin(a); y, z = -q[:, 0], -q[:, 1]; P = np.c_[high(q[:, 0]) - np.broadcast_to(back, len(q)), y * c - z * d, y * d + z * c]; m = P.mean(0); n = unit(np.cross(np.roll(P, -1, 0) - m, P - m).sum(0)); n = n * np.sign(n[0]); F = np.array([[len(q), i, (i + 1) % len(q)] for i in range(len(q))]); P_ = np.vstack([P, m]); L.append(dict(role=role, P=P_, N=np.tile(n, (len(P_), 1)), F=turn_to(F, P_, n), name='arm'))
        for i in edge or () if level == 0 else ():
            A, B = P[i], P[(i + 1) % len(q)]; o = (A + B) / 2 - m; k = unit(np.array([0, *(o - (B - A) * (o @ (B - A)) / ((B - A) @ (B - A)))[1:]])); Q = np.stack([A, B, B - [deep, 0, 0], A - [deep, 0, 0]]); L.append(dict(role='gloss', P=Q, N=np.tile(k, (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), Q, k), name='arm'))
    for i in range(5):
        a = 2 * np.pi * i / 5; face('cutface', SWORD, 0, a); face('cutface', SHOE, .002, a, (0, 4) if level == 0 else None, .030)
        face('gloss', LEG, [0, .001, .001, .002, .016, .018, .012], a, (4, 5)); face('gloss', WEB, [.006, .001, .004, .004, .003, .003, .016], a, (5, 6))
    return L


def tyre(s, n, fine):
    """its section from the outer bead over the tread to the inner one"""
    if not fine: return wheels.tyre(s, n, fine)
    r, R, w = s['rim'], s['radius'], s['width'] / 2; h = R - r; side = [(w - .012, r + .001), (w - .004, r + .014), (w + .001, r + h * .48), (w - .008, r + h * .84), (w - .025, R - .001)]; X, Y = np.array(side + [(-x, y) for x, y in (side[4], side[3], side[0])]).T
    return [turned('tyre', X, Y, n, lambda q: q * [.6, 1, 1], 'tyre')]


def wheel(h, level):
    """x out of the car, its middle at the origin. level 0 and 1: the nodes of LOD0 and LOD1; 2: a part of the body of LOD2"""
    s = WHEEL[h]
    if level == 2: return wheels.wheel(dict(wheels.MIDDLE, **s), 3)
    fine, n = 1 - level, (28, 10)[level]; f, r = s['face'], s['hub']; out = lambda q: q * [0, .5, .5] + [.05, 0, 0]; L = tyre(s, n, fine) + [dict(p, role='cutface' if p['name'] == 'lip' else 'barrel') for p in wheels.rim(s, n, fine)] + arms(s, level); L.append(turned('cutface', [s['width'] / 2 - .0098] * 2, [s['rim'] + .0030, s['rim'] - .0060], n, lambda q: np.array([1., 0, 0]), 'lip'))  # only its foremost edge is cut bright
    L.append(turned('liner', [.03 - s['width'] / 2] * 2, [s['rim'] + .004, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner'))  # seen from under the car the wheel is closed
    if fine: return L + [turned('gloss', [f - .016, f - .0185], [.0002, .030], 10, out, 'cap'), turned('alloy', [f - .0185, f - .022, f - .060], [.030, r, r + .004], 10, out, 'hub')] + [turned('iron', [.030, .030, .012], [.060, s['disc'] - .002, s['disc']], 16, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')] + [turned('liner', [.002, .002], [s['disc'] - .004, s['rim'] - .024], 16, lambda q: np.array([1., 0, 0]), 'back')]
    return L + [turned('alloy', [f - .017, f - .022], [.0002, r], 8, out, 'hub'), turned('liner', [.02, .02], [.0002, s['rim'] - .02], 12, lambda q: np.array([1., 0, 0]), 'back')]


# ---- below and inside
PAN = [-.86, -.45, 0, 2.25, 2.70, 3.10, 3.62], [.200, .180, .165, .165, .195, .240, .285]  # how high the pan lies along the car (x, y)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = r.at(np.vstack([r.U[::8, 0], r.U[-1:, 0]]))[0]; inner = .47; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        t = np.linspace(-.40, np.pi + .40, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - ARCH; q = HUB[h] + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[HUB[h] + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .55)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .004); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > 8e-3]); j = (k + 1) % n
    K.add('trim', np.concatenate([P - N * top, P - N * floor]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]), 'frame')


def solid(g):
    """without the slivers that cutting one region out of another leaves: a sheet needs a face to lie on"""
    return unary_union([p for p in (lambda o: getattr(o, 'geoms', [o]))(g.buffer(-.001).buffer(.001, join_style='mitre')) if p.geom_type == 'Polygon' and p.area > 1e-4 and len(p.exterior.coords) > 4])


def beneath(S, by=.008):
    """keeps what lies behind the lip of the boot inside the car. The lip is a sharp edge: a sheet laid square behind the face under it comes out through the top, one laid below the top comes out through that face"""
    b, r = S.body.P.reshape(-1, 3), S.ring.P.reshape(-1, 3); b, r = b[(b[:, 0] > 3.20) & (b[:, 1] > .87)], r[(r[:, 0] > 3.36) & (r[:, 1] > .84)]; top, back = LinearNDInterpolator(b[:, [0, 2]], b[:, 1]), LinearNDInterpolator(r[:, [2, 1]], r[:, 0])
    def within(P):
        P = P.copy(); k = np.nonzero((P[:, 0] > 3.25) & (P[:, 1] > .85) & (P[:, 2] < .78))[0]
        for turn in (0, 1, 0): q = P[k]; most = (back(q[:, 2], q[:, 1]) if turn == 0 else top(q[:, 0], q[:, 2])) - by; P[k, turn] = np.fmin(q[:, turn], most)
        return P
    return within


def opened(S, B, R, level):
    """what an open door, hood or boot shows: the frames of the doors, the inner side of the lids, the tray under the hood, the floor and the sides of the boot"""
    step, fine, sag = ((.8, .009, .014), (1., .022, .020))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); W = unary_union([B[k] for k in ('pane_F', 'pane_R')]); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    def edged(*a):
        """the side of an opening whose edge follows the skin closely: between two of its points it is a straight line, and where the side is creased it would come through"""
        old, K.fine = K.fine, .0045 if level == 0 else fine; K.wall(*a); K.fine = old
    for F in (B['doorF'], B['doorR']): F = F.simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame')
    for F, name in ((B['doorF'], 'doorF'), (B['doorR'], 'doorR')):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(.004).buffer(-.002, join_style='mitre'), .006, .036, name)
        if level == 0: F = F.simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.050, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = unary_union([R['lid'], R['tail_lid']]).buffer(1e-4)
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in (lambda o: getattr(o, 'geoms', [o]))(g.boundary - rest[chart].buffer(2e-3))])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .065), ('body', B['lid'], 'lid', .022, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the lid: a painted edge, and a mat of felt within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, solid(g & edge), depth=d, name=name, **plain); K.cut('felt', chart, solid(solid(g - edge).simplify(fine)), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.016, cap_style='flat') for q in ([(-.54, .20), (.08, .16)], [(-.42, .50), (.10, .50)], [(-.20, .002), (-.20, .62)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it: at the nose it would leave a gap
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.006 + .094 * smooth((nose_.query(P)[0] - .02) / .30))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps and of the grille lie right below it
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['lid']), ('ring', whole_lid)): own = g.boundary - rest[chart].buffer(2e-3); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    within = beneath(S)
    for p in K.parts:
        if p['name'] in ('lid', 'frame'): p['P'] = within(p['P'])
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    low = [(2.60, .455), (3.12, .455), (3.20, .58), (3.42, .58), (3.58, .44)]; high = [(2.86, .455), (3.12, .455), (3.17, .55), (3.33, .55), (3.47, .42)]; y0, y1 = .45, .90  # the boot from above (x, z): narrow between the wheels, wide behind them; its foot and its upper edge
    for (a, b), (c, d) in zip(zip(low, low[1:]), zip(high, high[1:])):
        for k in (1, -1): quad([(a[0], y0, a[1] * k), (b[0], y0, b[1] * k), (d[0], y1, d[1] * k), (c[0], y1, c[1] * k)], (b[1] - a[1], 0, (a[0] - b[0]) * k))
        quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y0, -b[1]), (a[0], y0, -a[1])], (0, 1, 0))
    for k in (1, -1): quad([(2.86, y1, .455 * k), (3.12, y1, .455 * k), (3.17, y1, .55 * k), (2.86, y1 + .01, .56 * k)], (0, 1, 0))
    quad([(low[0][0], y0, .455), (low[0][0], y0, -.455), (high[0][0], y1, -.455), (high[0][0], y1, .455)], (1, 0, 0)); quad([(3.58, y0, .44), (3.58, y0, -.44), (3.585, .655, -.44), (3.585, .655, .44)], (-1, 0, 0)); quad([(.40, .20, .80), (.40, .20, -.80), (.40, .60, -.80), (.40, .60, .80)], (1, .08, 0)); quad([(.40, .60, .80), (.40, .60, -.80), (.30, .885, -.74), (.30, .885, .74)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the towers of the front axle with their struts, tank, boxes and the panel over the grille. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.036: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by  # as high as there is room for below the lining of the hood
    n, m = (8, 4) if level == 0 else (6, 3); L = [box(r, (x, under_(x + (a if x > 0 else -a) * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', -.18, .02, .20, .045, .24), ('cover', -.50, .30, .09, .036, .15), ('tank', -.40, -.48, .08, .036, .09), ('ridge', -.02, -.56, .10, .032, .08), ('ridge', .02, .54, .07, .032, .09))[:1 if level else None]]
    if level: return L
    t = np.arange(10) * 2 * np.pi / 10
    for k in (1, -1):
        c = np.array([.10, under_(.10, .66) - .004, .60 * k]); ring = lambda r, y: c + np.stack([r * np.cos(t), np.full(10, y), r * np.sin(t)], 1); L += [sheet('ridge', np.stack([ring(.095, -.06), ring(.085, -.004)], 1), True, 'tray', lambda P: P - c), sheet('steel', np.stack([ring(.085, -.004), ring(.030, .004), ring(.0002, .004)], 1), True, 'tray', lambda P: np.tile([0, 1., 0], (len(P), 1)))]
        continue; a = b = side = c; side = unit(np.cross(b - a, [0, 1., 0])) * .017; L.append(sheet('steel', np.stack([np.stack([p - side - [0, .02, 0], p - side, p + side, p + side - [0, .02, 0]]) for p in (a, b)], 0), name='tray', out=lambda P: P - (a + b) / 2 + [0, .03, 0]))
    z = np.linspace(-.46, .46, 7); y = np.array([under_(-.66, v, .030) for v in z]); L.append(sheet('ridge', np.stack([np.c_[np.full(7, x) + .10 * np.abs(z) ** 2, y - d, z] for x, d in ((-.70, .012), (-.68, 0), (-.60, 0), (-.59, .03))], 1), name='tray', out=lambda P: np.tile([0, 1., 0], (len(P), 1)))); return L


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, a bright line in it, the arm rest, the pocket
    'F': [('interior', .060, [(.594, .845), (1.539, .885), (1.570, .955), (.636, .918)]), ('field', .050, [(.615, .665), (1.518, .690), (1.539, .872), (.594, .832)]), ('silver', .056, [(.636, .800), (1.529, .838), (1.529, .850), (.636, .813)]), ('interior', .100, [(.802, .590), (1.508, .640), (1.518, .712), (1.093, .695), (.802, .655)]), ('interior', .075, [(.844, .320), (1.487, .335), (1.456, .465), (.906, .455)]), ('ridge', .052, [(.636, .36), (.771, .36), (.771, .50), (.636, .50)])],
    'R': [('interior', .060, [(1.667, .895), (2.463, .925), (2.521, .985), (1.687, .960)]), ('field', .050, [(1.658, .705), (2.249, .725), (2.404, .905), (1.667, .882)]), ('silver', .056, [(1.677, .848), (2.366, .871), (2.375, .883), (1.677, .860)]), ('interior', .100, [(1.687, .630), (2.191, .665), (2.249, .735), (1.919, .725), (1.687, .692)]), ('interior', .075, [(1.667, .345), (1.978, .360), (2.055, .470), (1.667, .455)])]}


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    K = Sheets(S, .5, 0, 1, 0, (.004, .010)[level], .010); flank = views(S)['flank']; W = unary_union([B[k] for k in ('pane_F', 'pane_R')]).buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for h, L in DOORS.items():
        for role, deep, q in L[1:2] if level else L:
            g = Polygon(flank(dense(q, .04))).buffer(0); g = biggest((g.buffer(-.012).buffer(.012, quad_segs=2) if role != 'silver' else g) & B['door' + h].buffer(-.022) - W).simplify((.0015, .006)[level])
            K.cut(role, 'body', g, depth=deep, name='door' + h, **plain)
            if role != 'silver' and not level: K.wall(role, 'body', g, .028, deep, 'door' + h)
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


# ---- what is seen through the windows
CABIN = dict(seats=[(1.36, .505, .360, .235), (1.36, .505, -.360, .235)], bench=(2.20, .525, .455), dash=[(.40, .880), (.62, .945), (.80, .918), (.83, .78), (.76, .60), (.62, .45)], wheel=(.935, .865, .360, .182, .42), floor=(.60, 2.55, .26, .63), console=1.28, rests=.30)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .53, z), floor=.26, feet=((f, .335, z + .09), (f, .335, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.36, .36, .79), ('passenger', 'right', 'FR', 1.36, -.36, .84), ('rear_left', 'left', 'RL', 2.16, .35, 1.65), ('rear_right', 'right', 'RR', 2.16, -.35, 1.65))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    face([(.12, .862, .60), (.12, .862, -.60), (.30, .880, -.74), (1.00, .895, -.82), (2.45, .945, -.74), (3.42, .955, -.52), (3.60, .955, -.40), (3.60, .955, .40), (3.42, .955, .52), (2.45, .945, .74), (1.00, .895, .82), (.30, .880, .74)], (0, 1, 0))
    for x0, x1, y, z, w, k in ((1.55, 1.65, 1.15, .36, .20, .13), (1.55, 1.65, 1.15, -.36, .20, .13), (2.48, 2.58, 1.09, 0, .55, .46)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, .90, z + w), (x0, .90, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, .90, z + w), (x1 + .02, .90, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def behind(A):
    """from afar the roof and the posts have no lining of their own: the same few triangles again, 4 mm further in and turned to the cabin, or one looks out through their backs"""
    out = []
    for p in A:
        if p['role'] not in ('paint', 'gloss', 'trim', 'marker') or p['name'] in ('mirror', 'fin'): continue
        M = p['P'][p['F']].mean(1); F = p['F'][(M[:, 1] > .90) & (M[:, 0] > .05) & (M[:, 0] < 3.45)]
        if len(F): i, G = np.unique(F, return_inverse=True); out.append(dict(role='interior', P=p['P'][i] - p['N'][i] * .004, N=-p['N'][i], F=G.reshape(-1, 3)[:, ::-1], name='cabin'))
    return out


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R')]); u0, u1 = .44, 3.24; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .036), ('back', .040))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest((B['side'] | B['sill']).buffer(1e-5) & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035)] + [('body', rest(B[n], clear[n]), 'cabin', 'interior', .035) for n in clear] + [('body', rest(B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + (panels_of(S, B, level) if level == 0 else [])  # the ledges of the doors do not show from afar
    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(2.56, .960, .66), (2.56, .960, -.66), (3.22, 1.030, -.52), (3.22, 1.030, .52)], (0, 1, 0))  # the shelf behind the back seat
    plane([(.33, .905, .70), (.33, .905, -.70), (.60, .925, -.74), (.60, .925, .74)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    x0, x1, y, wide = CABIN['floor']; x0, x1 = x0 - .10, 2.28; plane([(x0, y, wide), (x1, y, wide), (x1, y + .07, .808), (x0, y + .07, .808)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.28, .26, .808), (2.30, .53, .850), (2.46, .700, .855), (2.72, .735, .850), (3.18, .735, .800)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .46), (*c[:2], .46), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
