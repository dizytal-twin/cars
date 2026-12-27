"""What is not cut from the skin: the facets in the grille, mirrors, handles, plates, pipes, wheels, the wheel houses and the pan, what an open door shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, TYRE
import bits
import panels
import wheels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest, curve
from panels import ARCH, GRIP, LONG
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = {h: dict(radius=RADIUS, width=TYRE[h], rim=.2170, face=.088, hub=.030, disc=.140 if h == 'F' else .131) for h in 'FR'}  # 16 inch
# one of the five arms of the wheel as one sees it from outside when it points down: (how far below the axle, how far to the right, how far behind the face), metres, read from a picture taken square from the side. Each is broad at the rim and narrow at the hub, silver all over, with one bent fold down its middle
NEAR = [(.032, -.028, 0), (.075, -.024, 0), (.137, -.031, 0), (.190, -.039, 0), (.2150, -.0415, 0), (.2165, .002, 0), (.168, -.014, .000), (.120, .003, .004), (.078, .014, .007), (.032, .006, .004)]  # the face on one side of the fold
FAR = [(.032, .006, .004), (.078, .014, .007), (.120, .003, .004), (.168, -.014, .000), (.2165, .002, 0), (.2140, .0480, 0), (.190, .046, .001), (.137, .036, .003), (.075, .025, .006), (.032, .028, .006)]  # and on the other: it lies a little deeper, and mirrors another part of the sky
SIDES = [[(.045, -.029, .001), (.075, -.024, .0), (.137, -.031, .0), (.208, -.041, .0), (.208, -.048, .026), (.137, -.041, .026), (.075, -.037, .026), (.045, -.043, .022)], [(.045, .029, .006), (.075, .025, .006), (.137, .036, .003), (.208, .048, .0), (.208, .056, .026), (.137, .049, .026), (.075, .041, .028), (.045, .044, .024)]]  # its flanks: they fall away to the drum of the rim and show from outside
BOLT, NUT = .0560, .0125  # the five bolts lie in the roots of the arms
PLATE = dict(F=(-.910, .478), R=(3.547, .812))  # x and y of the middle of their faces
MIRROR = dict(at=(.742, 1.046, .908), size=(.175, .074, .124), foot=(.630, .962, .046))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there
PIPE = dict(at=(3.430, .250, -.500), radius=.022)  # the end of the exhaust: on the right, under the bumper and bent down, so that one does not see it from behind
BADGE = dict(front=(.617, .086, .041), lid=(.971, .073, .036))  # where the maker's badge sits: only a plain oval (y, half its width, half its height)
FLAP = [(2.795 + .077 * np.cos(a), .845 + .077 * np.sin(a)) for a in np.arange(20) * np.pi / 10]  # the round flap of the tank, on the left (x, y)


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.1), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2))))


def few(q, fine):
    """a closed line in space with fewer points"""
    n = len(q); half = n // 2; a = panels.picked(q[:half + 1], fine); b = panels.picked(np.vstack([q[half:], q[:1]]), fine); return [*a[:-1], *[half + i for i in b[:-1]]]


# ---- in front
# what stands in the two openings, all of it read from the picture taken square from the front (z, y)
WING = [(.378, .653, .6545), (.353, .642, .647), (.286, .631, .637), (.176, .620, .629), (.112, .611, .627), (.086, .599, .629), (.061, .584, .632), (.027, .575, .60), (0, .5735, .59)]  # the bright bar: it sinks from the corner, broadens and swings under the badge (z, lower edge, upper edge)
SLATS = [[(.440, .447), (.418, .437), (.351, .414), (.285, .401), (.195, .397), (0, .397)], [(.415, .418), (.386, .405), (.324, .382), (.268, .368), (.195, .365), (0, .364)], [(.375, .386), (.342, .372), (.294, .352), (.242, .335), (.152, .330), (0, .330)]]  # the three ledges of the lower opening, their lower edges: level in the middle, up along the bright strip at the sides
POSTS = [.195]  # the uprights between them


def jewels(S, R, level):
    """what stands in the grille and in the opening below it: a net of flat six-cornered cells with the bright bar before it, and three dark ledges with uprights behind them"""
    front = views(S)['front']; out = []; way = np.array([-1., 0, 0]); half = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    if level == 2: return []  # at the second level the floor of the opening lies in the skin: there all of it stands before that
    def hole_(k): P = S.ring.at(np.array(R[k].exterior.coords))[0]; return biggest(Polygon(P[:, [2, 1]]).buffer(0)).buffer(-.0025).union(Polygon(P[:, [2, 1]]).buffer(0) & Polygon([(0, 0), (.004, 0), (.004, 1), (0, 1)])).simplify(.0012) & half if level == 0 else biggest(Polygon(P[:, [2, 1]]).buffer(0).buffer(-.003).simplify(.004) & half)
    def place(q, back): P, _ = S.ring.at(front(np.array(q, float))); return P + np.stack([np.asarray(back), 0 * np.asarray(back), 0 * np.asarray(back)], -1)
    def patch(role, hole, q, back):
        """a flat piece given by three or four places (z, y) and how deep each lies, as far as it lies in the opening"""
        q = np.array(q, float); C = np.linalg.lstsq(np.c_[q, np.ones(len(q))], np.array(back, float), rcond=None)[0]; g = Polygon(q).buffer(0) & hole
        for p in getattr(g, 'geoms', [g]):
            if p.geom_type != 'Polygon' or p.area < 3e-6: continue
            v = np.array(p.exterior.coords)[:-1]; P = place(v, np.c_[v, np.ones(len(v))] @ C); P[v[:, 0] < 1e-6, 2] = 0; n = np.linalg.svd(P - P.mean(0))[2][2]; n = n if n @ way > 0 else -n; out.append(dict(role=role, P=P, N=np.tile(n, (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, n), name='front', part='grille'))
    def bar(role, hole, line, low, high, back0, back1):
        """a strip along a line, from `low` to `high` above it"""
        q = np.array(line, float)
        for a, b in zip(q, q[1:]): patch(role, hole, [(a[0], a[1] + low), (b[0], b[1] + low), (b[0], b[1] + high), (a[0], a[1] + high)], [back0, back0, back1, back1])
    G, M = hole_('grille'), hole_('mouth'); w = np.array(WING)
    for a, b in zip(w, w[1:]): patch('chrome', G, [(a[0], a[1]), (b[0], b[1]), (b[0], b[2]), (a[0], a[2])], [.001, .001, .004, .004])
    for a, b in zip(w[:6], w[1:6]): patch('slat', G, [(a[0], a[2]), (b[0], b[2]), (b[0], b[2] + .009), (a[0], a[2] + .009)], [.004, .004, .024, .024])  # its upper side, dark and flat
    wide, high = .040, .0165
    for i in range(1, 7) if level == 0 else (2, 4, 6):
        y = .560 + high * i; z = np.arange(20 if level == 0 else 2) * (wide / 2 if level == 0 else .40); q = np.c_[z, y + (.0045 * (-1.) ** (np.arange(len(z)) + i) if level == 0 else 0) + 0 * z]; bar('jewel', G, q, 0, .003 if level == 0 else .005, .013, .015)
        if level == 0:
            for k in range(i % 2, 20, 2): z0 = k * wide / 2; patch('jewel', G, [(z0 - .0014, y + .004), (z0 + .0014, y + .004), (z0 + .0014, y + high - .003), (z0 - .0014, y + high - .003)], [.015] * 4)
    for line in SLATS:
        if level: line = [line[0], line[2], line[5]]  # from afar three places are enough
        bar('ridge', M, line, 0, .015, .004, .006)
        if level == 0: bar('slat', M, line, .015, .023, .006, .034)
    bar('ridge', M, [(.470, .462), (.40, .455), (.330, .444), (.266, .436), (0, .432)], -.016, 0, .004, .002)
    if level == 0:
        for z in POSTS: patch('ridge', M, [(max(z - .003, 0), .29), (z + .003, .29), (z + .003, .44), (max(z - .003, 0), .44)], [.020] * 4)
        bar('slat', M, [(.35, .315), (0, .315)], 0, .006, .012, .020)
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
    X, N = S.body.at(S.body.uv(bits.lift(S, np.array([[x, y]])))); X, N = X[0], N[0]; end = at + [-L * .40, -h * .50, -w * .35]; k = np.linspace(0, 1, (4, 2, 2)[level])[:, None]; go = (X - N * .016) * (1 - k) + end * k
    parts.append(bits.tube('gloss', go, [1, 0, 0], unit(np.cross(end - X, [1., 0, 0])), long + (.052 - long) * k[:, 0] ** .7, np.interp(k[:, 0], [0, 1], [.024, .018]), .6, (8, 6, 6)[level], name)); return parts


def disc(K, chart, view, at, grow, name, role, by, region, part='badge'):
    """a flat oval patch on the skin in the middle of the car: its left half. at: (y, half its width, half its height)"""
    y, a, b = at; t = np.linspace(-np.pi / 2, np.pi / 2, 13); g = Polygon(view(np.maximum(np.stack([(a - grow) * np.cos(t), y + (b - grow) * np.sin(t)], 1), [1e-4, -9]))).buffer(0) & region; k = len(K.parts); K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=by, follow=False, name=name); K.parts[k:] = [dict(p, part=part) for p in K.parts[k:]]


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += jewels(S, R, level) + of('mirror', mirror(S, level))
    K = Sheets(S, .5, 0, 1, 0, 2e-4, .004)
    if level < 2:
        disc(K, 'ring', V['front'], BADGE['front'], 0, 'front', 'chrome', -.003, R['grille']); disc(K, 'ring', V['front'], BADGE['front'], .008, 'front', 'gloss', -.0045, R['grille'])
        if level == 0: disc(K, 'ring', V['back'], BADGE['lid'], 0, 'lid', 'chrome', -.0015, R['lid']); disc(K, 'ring', V['back'], BADGE['lid'], .005, 'lid', 'gloss', -.0025, R['lid'])
    for x in ((2.590, 2.608),): P, N = S.body.at(V['top'](np.array([[a, z] for a in x for z in (.002, .10, .20)]))); P, N = P - N * .012, N.copy(); P[[0, 3], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, N[0]), name='back', piece='lamp', part='stop'))  # the third brake lamp, behind the upper edge of the rear glass
    two += K.parts; front = bits.plate(PLATE['F'], True, name='front', deep=.070); rear = [dict(p, piece='plate') for p in bits.plate(PLATE['R'], False, name='lid', deep=.030)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        if level == 0: x, y, z = PIPE['at']; d = unit(np.array([.85, -.30, 0])); c = np.array([x, y, z]); one += [dict(p, part='exhaust') for p in (bits.tube('iron', np.stack([c - d * .16, c]), [0, 0, 1], np.cross(d, [0, 0, 1.]), PIPE['radius'], PIPE['radius'], 1., 10, 'rear'), bits.tube('void', np.stack([c, c + d * .001]), [0, 0, 1], np.cross(d, [0, 0, 1.]), PIPE['radius'] * .85, PIPE['radius'] * .85, 1., 10, 'rear'))]
        two += [dict(p, part='handle') for h in 'FR' for p in bits.handle(S, *GRIP[h], 'door' + h, fine, LONG, 'chrome')]; one += [dict(p, part='fin') for p in bits.fin(S, 2.36, fine=fine, long=.150, tall=.052, half=.026)] + ([dict(p, part='wiper') for p in wipers(S, fine)] if level == 0 else [])
    if level == 0: K = Sheets(S, .2, 0, 1, 0, .0006, .002); g = Polygon(V['flank'](dense(FLAP))).buffer(0).simplify(.0006); K.ribbon('gloss', 'body', np.array(g.exterior.coords), .0036, -.0026, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if not p.get('right')]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .2, .40, .56, .665], [.125, .133, .155, .190, .228]) + d * .85; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.60, -.015), (.22, .025)], [(.60, .020), (-.05, .034)], fine=fine, high=.008) + bits.wiper(screen, [(.02, -.015), (-.34, .022)], [(-.12, .014), (-.58, .026)], fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """five broad arms, each of two faces that meet in a bent fold, with flanks that fall away to the drum of the rim"""
    f, w = s['face'], s['width'] / 2; L = []; high = lambda r: np.interp(r, [.030, .075, .150, .2165], [f - .012, f - .002, f, w - .0135])
    def face(role, q, a):
        q = np.array(q); c, d = np.cos(a), np.sin(a); y, z = -q[:, 0], -q[:, 1]; P = np.c_[high(q[:, 0]) - q[:, 2], y * c - z * d, y * d + z * c]; m = P.mean(0); n = unit(np.cross(np.roll(P, -1, 0) - m, P - m).sum(0)); n = n * np.sign(n[0]); F = np.array([[len(q), i, (i + 1) % len(q)] for i in range(len(q))]); P_ = np.vstack([P, m]); L.append(dict(role=role, P=P_, N=np.tile(n, (len(P_), 1)), F=turn_to(F, P_, n), name='arm'))
    def flank(q, a):
        q = np.array(q); c, d = np.cos(a), np.sin(a); y, z = -q[:, 0], -q[:, 1]; P = np.c_[high(q[:, 0]) - q[:, 2], y * c - z * d, y * d + z * c]; n = len(q) // 2; G = np.stack([P[:n], P[n:][::-1]], 1); F = np.array([t for i in range(n - 1) for t in ([i, i + 1, n + i + 1], [i, n + i + 1, n + i])]); Q = np.vstack([G[:, 0], G[:, 1]]); k = unit(np.cross(Q[1] - Q[0], Q[n] - Q[0])); k = k * np.sign(k[0]); L.append(dict(role='flank', P=Q, N=np.tile(k, (len(Q), 1)), F=turn_to(F, Q, k), name='arm'))
    for i in range(5):
        a = 2 * np.pi * i / 5; face('cutface', NEAR, a); face('cutface', FAR, a); [flank(q, a) for q in SIDES if level == 0]
        c = np.array([0, -BOLT * np.cos(a), -BOLT * np.sin(a)]); t = np.arange(6) * np.pi / 3
        for role, r, x in (('void', NUT + .0045, .0015), ('steel', NUT - .001, .0050))[:2 if level == 0 else 0]: X = f - .005 + x; Q = np.r_[np.c_[np.full(len(t), X), c[1] + r * np.cos(t), c[2] + r * np.sin(t)], [[X, c[1], c[2]]]]; n = len(t); k = np.array([1., 0, 0]); L.append(dict(role=role, P=Q, N=np.tile(k, (n + 1, 1)), F=turn_to(np.array([[n, j, (j + 1) % n] for j in range(n)]), Q, k), name='arm'))
    t = np.arange(14 if level == 0 else 8) * 2 * np.pi / (14 if level == 0 else 8); L.append(turned('cutface', [f - .010, f - .013, f - .034], [.028, .047, .056], len(t), lambda q: q * [0, .6, .6] + [.06, 0, 0], 'arm')); return L


def tyre(s, n, fine):
    """its section from the outer bead over the tread to the inner one"""
    if not fine: return wheels.tyre(s, n, fine)
    r, R, w = s['rim'], s['radius'], s['width'] / 2; h = R - r; side = [(w - .012, r + .001), (w - .004, r + .014), (w + .001, r + h * .48), (w - .008, r + h * .84), (w - .025, R - .001)]; X, Y = np.array(side + [(-x, y) for x, y in (side[4], side[3], side[0])]).T
    return [turned('tyre', X, Y, n, lambda q: q * [.6, 1, 1], 'tyre')]


def wheel(h, level):
    """x out of the car, its middle at the origin. level 0 and 1: the nodes of LOD0 and LOD1; 2: a part of the body of LOD2"""
    s = WHEEL[h]
    if level == 2: return [dict(p, role='far_wheel') if p['role'] == 'alloy' else p for p in wheels.wheel(dict(wheels.MIDDLE, **s), 3)]  # spokes and the dark between them in one tone
    fine, n = 1 - level, (28, 10)[level]; f, r = s['face'], s['hub']; out = lambda q: q * [0, .5, .5] + [.05, 0, 0]; L = tyre(s, n, fine) + [dict(p, role='cutface' if p['name'] == 'lip' else 'barrel') for p in wheels.rim(s, n, fine)] + arms(s, level); L.append(turned('cutface', [s['width'] / 2 - .0098] * 2, [s['rim'] + .0035, s['rim'] - .0045], n, lambda q: np.array([1., 0, 0]), 'lip'))  # only its foremost edge is cut bright
    L.append(turned('liner', [.03 - s['width'] / 2] * 2, [s['rim'] + .004, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner'))  # seen from under the car the wheel is closed
    if fine: return L + [turned('alloy', [f - .004, f - .005, f - .012], [.0002, .026, r], 10, out, 'cap')] + [turned('iron', [.030, .030, .012], [.024, s['disc'] - .002, s['disc']], 12, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')] + [turned('liner', [.002, .002], [s['disc'] - .008, s['rim'] - .020], 16, lambda q: np.array([1., 0, 0]), 'back')]
    return L + [turned('alloy', [f - .004, f - .012], [.0002, r], 8, out, 'cap'), turned('liner', [.02, .02], [.0002, s['rim'] - .02], 12, lambda q: np.array([1., 0, 0]), 'back')]


# ---- below and inside
PAN = [-.82, -.45, 0, 2.25, 2.70, 3.10, 3.58], [.235, .215, .214, .214, .220, .255, .300]  # how high the pan lies along the car (x, y)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = r.at(np.vstack([r.U[::8, 0], r.U[-1:, 0]]))[0]; inner = .47; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        t = np.linspace(-.40, np.pi + .40, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - ARCH; q = HUB[h] + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[HUB[h] + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .55)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .004); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > 8e-3]); mean = (P + np.roll(P, -1, 0)) / 2; k = k[~((mean[k, 0] > 3.40) & (mean[k, 1] > .85) & (np.abs(mean[k, 2]) < .43))]; j = (k + 1) % n  # nor along the lip of the lid, where its upper half only passes into its lower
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
        old, K.fine = K.fine, .0045 if level == 0 else fine; a = (*a[:3], a[3] + (.012 if level else 0), *a[4:]); K.wall(*a); K.fine = old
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
    for chart, g in (('body', B['lid']), ('ring', whole_lid)): own = g.boundary - rest[chart].buffer(2e-3); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006 if level == 0 else .024, .045)
    within = beneath(S)
    for p in K.parts:
        if p['name'] in ('lid', 'frame'): p['P'] = within(p['P'])
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    low = [(2.58, .455), (3.10, .455), (3.17, .57), (3.42, .57), (3.50, .47)]; high = [(2.84, .455), (3.10, .455), (3.14, .55), (3.40, .565), (3.500, .47)]; y0, y1 = .45, .90  # the boot from above (x, z): narrow between the wheels, wide behind them; its foot and its upper edge
    tops = [y1, y1, y1, y1, .655]
    for (a, b), (c, d), (e, f) in zip(zip(low, low[1:]), zip(high, high[1:]), zip(tops, tops[1:])):  # behind the wheels wide, out to the frame of the lid
        for k in (1, -1): quad([(a[0], y0, a[1] * k), (b[0], y0, b[1] * k), (d[0], f, d[1] * k), (c[0], e, c[1] * k)], (b[1] - a[1], 0, (a[0] - b[0]) * k))
        quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y0, -b[1]), (a[0], y0, -a[1])], (0, 1, 0))
    for k in (1, -1): quad([(2.84, y1, .455 * k), (3.10, y1, .455 * k), (3.14, y1, .55 * k), (2.84, y1 + .01, .56 * k)], (0, 1, 0))
    skin = np.concatenate([c.P.reshape(-1, 3) for c in (S.body, S.ring)]); skin = skin[(skin[:, 0] > 2.7) & (skin[:, 1] > .70)]; tree = cKDTree(skin[:, [0, 1]]); out = lambda x, y: float(skin[tree.query([x, y], 12)[1], 2].max()) - .035
    for (c, d), (e, f) in zip(zip(high, high[1:]), zip(tops, tops[1:])):  # a ledge from the top of each side out to just within the skin
        C, D = (max(out(q[0], t - .06), q[1] + .01) for q, t in ((c, e), (d, f)))
        for k in (1, -1): quad([(c[0], e, c[1] * k), (d[0], f, d[1] * k), (d[0], f - .06, D * k), (c[0], e - .06, C * k)], (0, 1, 0))
    quad([(low[0][0], y0, .455), (low[0][0], y0, -.455), (high[0][0], y1, -.455), (high[0][0], y1, .455)], (1, 0, 0)); quad([(3.50, y0, .47), (3.50, y0, -.47), (3.535, .598, -.47), (3.535, .598, .47)], (-1, 0, 0)); quad([(.40, .20, .80), (.40, .20, -.80), (.40, .60, -.80), (.40, .60, .80)], (1, .08, 0)); quad([(.40, .60, .80), (.40, .60, -.80), (.24, .900, -.70), (.24, .900, .70)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the towers of the front axle with their struts, tank, boxes and the panel over the grille. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.036: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by  # as high as there is room for below the lining of the hood
    n, m = (8, 4) if level == 0 else (6, 3); L = [box(r, (x, under_(x + (a if x > 0 else -a) * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', -.18, .02, .20, .045, .24), ('cover', -.50, .30, .09, .036, .15), ('ridge', -.02, -.56, .10, .032, .08), ('ridge', .02, .54, .07, .032, .09))[:1 if level else None]]
    if level: return L
    t = np.arange(10) * 2 * np.pi / 10
    for k in (1, -1):
        c = np.array([.10, under_(.10, .66) - .004, .60 * k]); ring = lambda r, y: c + np.stack([r * np.cos(t), np.full(10, y), r * np.sin(t)], 1); L += [sheet('ridge', np.stack([ring(.095, -.06), ring(.085, -.004)], 1), True, 'tray', lambda P: P - c), sheet('steel', np.stack([ring(.085, -.004), ring(.030, .004), ring(.0002, .004)], 1), True, 'tray', lambda P: np.tile([0, 1., 0], (len(P), 1)))]
        continue; a = b = side = c; side = unit(np.cross(b - a, [0, 1., 0])) * .017; L.append(sheet('steel', np.stack([np.stack([p - side - [0, .02, 0], p - side, p + side, p + side - [0, .02, 0]]) for p in (a, b)], 0), name='tray', out=lambda P: P - (a + b) / 2 + [0, .03, 0]))
    z = np.linspace(-.46, .46, 7); y = np.array([under_(-.66, v, .030) for v in z]); L.append(sheet('ridge', np.stack([np.c_[np.full(7, x) + .10 * np.abs(z) ** 2, y - d, z] for x, d in ((-.70, .012), (-.68, 0), (-.60, 0), (-.59, .03))], 1), name='tray', out=lambda P: np.tile([0, 1., 0], (len(P), 1)))); return L


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, a bright line in it, the arm rest, the pocket
    'F': [('interior', .060, [(.594, .845), (1.484, 0.903), (1.515, 0.973), (.636, .918)]), ('field', .050, [(.615, .665), (1.463, 0.708), (1.484, 0.890), (.594, .832)]), ('silver', .056, [(.636, .800), (1.474, 0.856), (1.474, 0.868), (.636, .813)]), ('interior', .100, [(.802, .590), (1.453, 0.658), (1.463, 0.730), (1.038, 0.713), (.802, .655)]), ('interior', .075, [(.844, .320), (1.432, 0.353), (1.401, 0.483), (.906, .455)]), ('ridge', .052, [(.636, .36), (.771, .36), (.771, .50), (.636, .50)])],
    'R': [('interior', .060, [(1.632, 0.917), (2.428, 0.947), (2.486, 1.007), (1.652, 0.982)]), ('field', .050, [(1.623, 0.727), (2.214, 0.747), (2.369, 0.927), (1.632, 0.904)]), ('silver', .056, [(1.642, 0.870), (2.331, 0.893), (2.340, 0.905), (1.642, 0.882)]), ('interior', .100, [(1.652, 0.652), (2.156, 0.687), (2.214, 0.757), (1.884, 0.747), (1.652, 0.714)]), ('interior', .075, [(1.632, 0.367), (1.943, 0.382), (2.020, 0.492), (1.632, 0.477)])]}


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
CABIN = dict(seats=[(1.30, .515, .355, .235), (1.30, .515, -.355, .235)], bench=(2.12, .535, .455), dash=[(.32, .885), (.54, .955), (.72, .935), (.76, .80), (.70, .61), (.56, .45)], wheel=(.875, .880, .355, .184, .42), floor=(.54, 2.47, .27, .63), console=1.22, rests=.30)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .54, z), floor=.27, feet=((f, .345, z + .09), (f, .345, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.30, .355, .73), ('passenger', 'right', 'FR', 1.30, -.355, .78), ('rear_left', 'left', 'RL', 2.08, .35, 1.59), ('rear_right', 'right', 'RR', 2.08, -.35, 1.59))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    face([(.14, .905, .58), (.14, .905, -.58), (.30, .900, -.72), (1.00, .925, -.78), (2.45, 1.010, -.68), (3.10, 1.040, -.52), (3.28, 1.040, -.40), (3.28, 1.040, .40), (3.10, 1.040, .52), (2.45, 1.010, .68), (1.00, .925, .78), (.30, .900, .72)], (0, 1, 0))
    for x0, x1, y, z, w, k in ((1.49, 1.59, 1.16, .355, .20, .13), (1.49, 1.59, 1.16, -.355, .20, .13), (2.40, 2.50, 1.13, 0, .53, .45)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, .90, z + w), (x0, .90, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, .90, z + w), (x1 + .02, .90, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def behind(A):
    """from afar the roof and the posts have no lining of their own: the same few triangles again, 4 mm further in and turned to the cabin, or one looks out through their backs"""
    out = []
    for p in A:
        if p['role'] not in ('paint', 'gloss', 'trim', 'marker') or p['name'] in ('mirror', 'fin'): continue
        M = p['P'][p['F']].mean(1); F = p['F'][(M[:, 1] > .90) & (M[:, 0] > .05) & (M[:, 0] < 3.30)]
        if len(F): i, G = np.unique(F, return_inverse=True); out.append(dict(role='interior', P=p['P'][i] - p['N'][i] * .004, N=-p['N'][i], F=G.reshape(-1, 3)[:, ::-1], name='cabin'))
    return out


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R')]); u0, u1 = .36, 3.20; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .036), ('back', .040))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest((B['side'] | B['sill']).buffer(1e-5) & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035)] + [('body', rest(B[n], clear[n]), 'cabin', 'interior', .035) for n in clear] + [('body', rest(B[d], W), d, 'interior', .029) for d in ('doorF', 'doorR')]
    hide = [(c, g.simplify(.008) if level else g, *more) for c, g, *more in hide]; A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + (panels_of(S, B, level) if level == 0 else [])  # the ledges of the doors do not show from afar
    for p in A:
        if p['name'] == 'cabin' and p['role'] == 'interior': p['P'] = p['P'] * [1, 0, 1] + np.maximum(p['P'], .225) * [0, 1, 0]  # the lining of the sill ends above its foot

    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(2.48, 1.000, .66), (2.48, 1.000, -.66), (3.16, 1.055, -.49), (3.16, 1.055, .49)], (0, 1, 0))  # the shelf behind the back seat
    plane([(.19, .915, .60), (.19, .915, -.60), (.53, .940, -.73), (.53, .940, .73)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    x0, x1, y, wide = CABIN['floor']; x0, x1 = x0 - .10, 2.28; plane([(x0, y, wide), (x1, y, wide), (x1, y + .07, .808), (x0, y + .07, .808)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.28, .27, .800), (2.30, .53, .835), (2.44, .700, .840), (2.70, .735, .835), (3.14, .735, .770)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .46), (*c[:2], .46), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
