"""What is not cut from the skin: the cells of the grille, mirrors, rails, handles, wipers, plates, wheels, the wheel houses and the pan, what an open door or hatch shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car.
blade, mirror, flat, under, lining, opened, bay, panels_of, dim and inside are laid out as in cars/science-evening/make/parts.py (about.json)."""
import numpy as np
from shape import HUB, LIP, RADIUS, TYRE
import bits
import panels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest, curve  # noqa: F401
from panels import ARCH, FLAP, GRIP, dense as dense_
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = dict(radius=RADIUS, width=TYRE['F'], rim=.2487, face=.098, hub=.050, disc=.150)  # 19 inch
PLATE = dict(F=(-.930, .537), R=(3.710, .990))  # x and y of the middle of their faces
MIRROR = dict(z=(.866, 1.080))  # from its inner to its outer end
PIPE = dict(at=(3.470, .300, -.52), radius=.026)  # the end of the exhaust, hidden behind the lower edge of the bumper (only guessed at)


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.2), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .85) & (row > S.row(5.2)) & (P[..., 0] < 3.1)), pane=View(K, b, Z, Y, lambda P: (P[..., 0] > 3.32) & (row > S.row(4))))


# ---- in front
def blade(chart, line, room, front='silver', role='gloss', high=.0055, deep=.040, face=.010, step=.05, fine=2, name=''):
    """bits.blade, but a bar keeps the places where it is bent. A bar that lies across an opening behind the skin: its bright edge looks out, its flat sides go in. line: places on the chart; room: the opening it is cut to"""
    out = []; g = LineString(line) & room
    for l in (g.geoms if hasattr(g, 'geoms') else [g]):
        if l.length < .03: continue
        q = np.array(l.simplify(.0004 if fine == 2 else .002).coords); d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t = np.unique(np.concatenate([np.linspace(a, b, int(np.ceil((b - a) / step)) + 1) for a, b in zip(d, d[1:])]).round(6)); q = np.stack([np.interp(t, d, q[:, i]) for i in (0, 1)], 1); h = high
        way = q[-1] - q[0]; way = np.array([-way[1], way[0]]) / np.hypot(*way); way = way if way[1] > 1e-3 or abs(way[1]) <= 1e-3 and way[0] > 0 else -way
        def rows(R): G = []; [G.append((lambda P, N: P - N * w)(*chart.at(q + way * v))) for v, w in R]; return np.stack(G, 1)
        c = chart.at(q)[0]; ahead = chart.at(q)[1]
        for r, R in ((front, [(h / 2, face), (-h / 2, face)]), (role, [(h / 2, face + .0012), (h / 2 + .0015, deep)]), (role, [(-h / 2, face + .0012), (-h / 2 - .0060, deep)]))[:3 if fine == 2 else 1]:
            G = rows(R); m = len(R); side = 0 if r == front else np.sign(R[0][0]); up = unit(chart.at(q + way * .01)[0] - c); out.append(sheet(r, G, name=name, out=lambda P, s=side, m=m: np.repeat(ahead if s == 0 else up * s, m, 0)))
            if side == 0: out[-1]['N'] = unit(np.stack([ahead * .55 + up * .83, ahead * .55 - up * .83], 1)).reshape(-1, 3)  # one flat strip stands for the rounded edge
    return out


def facets(role, T, out, name, **more):
    """flat triangles, each with its own slope: T (n, 3, 3), out: roughly where they look"""
    T = np.array(T, float); f = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); keep = np.linalg.norm(f, axis=1) > 1e-9; T, f = T[keep], f[keep]; back = (f * out).sum(1) < 0; T[back] = T[back][:, ::-1]; f[back] *= -1; return dict(role=role, P=T.reshape(-1, 3), N=np.repeat(unit(f), 3, 0), F=np.arange(len(T) * 3).reshape(-1, 3), name=name, **more)


def jewels(S, R, level):
    """the grille: four rows of cells, one rule for all. The edge where the lamps begin slants inwards going down (panels.EDGE_IN); every row is divided from it to the middle in the same shares, 1 : 1 : a half, so the cells grow narrower from row to row in step. A cell is a hole under a folded bar that is high at its outer end and thin at its inner one, and a slanting wall at its outer side; the lit cells beyond the edge go on in the same rows"""
    front = views(S)['front']; y_ = panels.ROWS_Y; edge = lambda y: np.interp(-y, -np.array(panels.EDGE_IN)[:, 0], np.array(panels.EDGE_IN)[:, 1]); shares = [1, .6, .2, 0]; out, under_ = [], []
    def at(z, y, d): P, N = S.ring.at(front(np.array([[max(z, .002), y]]))); p = P[0] - N[0] * d; p[2] = 0 if z <= 0 else p[2]; return p
    for i, (a, c) in enumerate(zip(y_, y_[1:])):
        a = a - .002
        for o, n in zip(shares, shares[1:]):
            zo, zi, lo, li = edge(a) * o, edge(a) * n, edge(c) * o, edge(c) * n; high = .036 if n else .026; k = high / (a - c); low = lambda z0, z1, t: z0 + (z1 - z0) * t
            A, B = at(zo, a, .006), at(zi, a, .013); C, D = at(low(zo, lo, k), a - high, .001), at(low(zi, li, .20 if n else k), a - (a - c) * (.20 if n else k), .008); out += [[A, B, D], [A, D, C]]  # the folded bar
            if level < 2:
                e = .030; W = at(low(zo, lo, k) - .012, a - high - .002, e); V = at(lo - .030 * (o > .1), c + .003, e); G = at(lo, c, .006); out += [[C, W, V], [C, V, G]]  # the slanting wall at its outer side
                if level == 0: I = at(low(zi, li, .20 if n else k), a - (a - c) * (.20 if n else k) - .004, e); under_ += [[C, D, I], [C, I, W]]  # and what the bar shows below
    ahead = np.array([-1., .25, .1]); L = [facets('jewel', out, ahead, 'front')] + ([facets('gloss', under_, np.array([-.2, -1., 0]), 'front')] if under_ else [])
    z = np.linspace(0, .80, (9, 5, 3)[level]); top_ = np.interp(z, [0, .30, .48, .64, .80], [.893, .893, .889, .901, .911]); L.append(facets('gloss', [t for i in range(len(z) - 1) for t in ([at(z[i], top_[i], .002), at(z[i + 1], top_[i + 1], .002), at(z[i + 1], top_[i + 1] - .010, .003)], [at(z[i], top_[i], .002), at(z[i + 1], top_[i + 1] - .010, .003), at(z[i], top_[i] - .010, .003)])], ahead, 'front'))  # the rim under the hood
    return [dict(p, part='grille') for p in L]


def bars(S, R, level):
    """the fine bars across the lower opening, four level ones and two that slant; and the diamonds on the outer end of the black band"""
    if level == 2: return []
    front = views(S)['front']; room = R['mouth'].buffer(-.002) - R['radar'].buffer(.002); out = []; bar = lambda q, high, role='slat': blade(S.ring, front(panels.dense(q, .03)), room, role, 'void', high, .050, .016, .20, 1 + (level == 0), 'front')
    for y in (.464, .441, .418) if level == 0 else (.452, .420): out += bar([(.002, y), (.73, y)], .005 if level == 0 else .009)
    if level == 0: out += bar([(.300, .49), (.345, .384)], .005) + bar([(.455, .48), (.515, .384)], .005)
    return [dict(p, part='grille') for p in out]


def badge(S, level):
    """where the maker's sign stands on the real car: a plain disc with a bright rim, nothing on it"""
    n = (24, 14, 8)[level]; t = np.arange(n) * 2 * np.pi / n; x, y = -.912, .800; e = lambda a, c, d: np.stack([np.full(n, x + d) + .012 * np.cos(t) ** 2, y + c * np.sin(t), a * np.cos(t)], 1); disc = lambda role, P: dict(role=role, P=np.vstack([P, P.mean(0) - [.003, 0, 0]]), N=np.tile([-1., .12, 0], (n + 1, 1)), F=turn_to(np.array([[n, i, (i + 1) % n] for i in range(n)]), np.vstack([P, P.mean(0)]), (-1, 0, 0)), name='front', part='badge')
    G = np.stack([e(.078, .039, .030), e(.078, .039, 0), e(.070, .033, .001)], 1); return ([dict(sheet('satin', G, True, 'front', lambda P: P - [x + .02, y, 0]), part='badge')] if level < 2 else []) + [disc('gloss', e(.071, .034, .002))]


# ---- fittings
def mirror(S, level):
    """a wedge that runs out to a point at its outer end: flat towards the car and behind, where the glass is. It stands on an arm that comes from the front corner of the window, with a bright line along the top of the arm"""
    m, n = ((9, 13), (5, 7), (3, 5))[level]; s = np.linspace(0, 1, m) ** .9; on = lambda *q: np.interp(s, *np.array(q).T)
    s = np.r_[s[:-1], .93, 1] if level < 2 else s; m = len(s)
    z = MIRROR['z'][0] + (MIRROR['z'][1] - MIRROR['z'][0]) * s; top, low = on((0, 1.262), (.25, 1.262), (.55, 1.252), (.85, 1.232), (.93, 1.223), (1, 1.200)), on((0, 1.150), (.25, 1.122), (.60, 1.121), (.85, 1.134), (.93, 1.143), (1, 1.168)); ahead, back = on((0, .632), (.25, .610), (.60, .632), (.85, .668), (.93, .690), (1, .738)), on((0, .752), (1, .776))
    t = np.linspace(0, np.pi, n); c = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .72; f = np.sin(t) ** .62; G = np.stack([back[:, None] - (back - ahead)[:, None] * f, ((top + low) / 2)[:, None] + ((top - low) / 2)[:, None] * c, np.repeat(z[:, None], n, 1)], -1); mid = np.array([.72, 1.19, .97]); name = 'doorF'
    parts = [bits.sheet('paint', G.transpose(1, 0, 2), name=name, out=lambda P: P - mid)]; end = lambda role, q, out: parts.append(dict(role=role, P=np.vstack([q, q.mean(0)]), N=np.tile(unit(np.array(out, float)), (len(q) + 1, 1)), F=turn_to(np.array([[len(q), i, (i + 1) % len(q)] for i in range(len(q))]), np.vstack([q, q.mean(0)]), out), name=name))
    end('gloss', G[0], (0, 0, -1)); end('paint', G[-1], (.2, 0, 1)); rim = np.vstack([G[:, 0], G[::-1, -1]]); q = rim.mean(0); glass = q + (rim - q) * [1, .90, .955] - [.006, 0, 0]; parts.append(sheet('gloss', np.stack([rim, glass], 1), True, name, lambda P: np.tile([1., 0, 0], (len(P), 1)))); end('mirror', glass, (1, 0, 0))
    a = np.array([(.552, 1.137, .772), (.612, 1.136, .845), (.668, 1.133, .905), (.700, 1.132, .960)]); d = unit(np.gradient(a, axis=0)); side = unit(np.cross(d, [0, 1., 0])); k = 4 if level else 8
    parts.append(bits.tube('gloss', a, [0, 1., 0], side, np.array([.015, .015, .016, .010]), np.array([.022, .034, .040, .030]), .45, k, name))
    if level < 2: q = a + side * np.sign(side[1, 0] * -1) * np.array([.022, .0345, .0405, .0305])[:, None] + [0, .011, 0]; parts.append(sheet('satin', np.stack([q + [.004, .0055, 0], q - [.001, .0045, 0]], 1), name=name, out=lambda P: np.tile([-.8, .35, .5], (len(P), 1))))
    return parts


RAIL = [(1.115, 1.535, .590), (1.160, 1.566, .592), (1.240, 1.603, .590), (1.360, 1.634, .586), (1.570, 1.655, .581), (2.000, 1.661, .573), (2.420, 1.650, .564), (2.700, 1.625, .558), (2.840, 1.602, .556), (2.925, 1.578, .554)]  # the rail on each side of the roof (x, y, z): it springs from the roof before and behind and stands free between


def rail(level):
    q = np.array(RAIL); q = q[[0, 2, 3, 5, 7, 9]] if level == 1 else q[[0, 3, 7, 9]] if level == 2 else q; k = len(q); a = np.full(k, .0135); a[[0, -1]] = .010; d = unit(np.gradient(q, axis=0)); up = unit(np.cross([0, 0, 1.], d)); up *= np.sign(up[:, 1:2]); return [bits.tube('gloss', q, up, [0, 0, 1.], a, .0125, .62, (8, 5, 3)[level], 'roof')]


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += jewels(S, R, level) + bars(S, R, level) + of('mirror', mirror(S, level)) + [dict(p, part='rail') for p in rail(level)]; one += badge(S, level)
    z = np.array([0, .16, .30]); P = np.array([(np.interp(v, [0, .30], [3.366, 3.345]) + d, np.interp(v, [0, .30], [1.541, 1.536]) + u, v) for d, u in ((.0, .0), (-.018, -.017)) for v in z]); two.append(dict(role='light_stop', P=P, N=np.tile(unit(np.array([.75, -.66, 0])), (6, 1)), F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, (.75, -.66, 0)), name='lid', piece='lamp', part='stop'))  # the third brake lamp, under the lip of the spoiler
    front = bits.plate(PLATE['F'], True, name='front', deep=.050); rear = bits.plate(PLATE['R'], False, name='rear', deep=.030); plates = of('plate', front) + of('plate', rear); one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        two += [dict(p, part='handle') for h in 'FR' for p in bits.handle(S, *GRIP[h], 'door' + h, fine, .262, 'paint')]; one += [dict(p, part='fin') for p in bits.fin(S, 2.80, fine=fine, long=.175, tall=.070, half=.030)]
        x, y, z = PIPE['at']; r = PIPE['radius']; n = (10, 6)[level]; T = np.array([(-.30, r), (0, r), (-.03, r - .003)]); one += [dict(p, P=p['P'] + [x, y, z], part='exhaust') for p in (turned('steel', T[:2, 0], T[:2, 1], n, lambda q: q * [0, 1, 1] + [1e-3, 0, 0], 'pan'), turned('void', [-.01, -.01], [.0002, r - .001], n, lambda q: np.array([1., 0, 0]), 'pan'))]
        tip = R['turn_F']  # diamonds over the indicator, as the cells of the grille grow small towards the end of the band
        front_ = V['front']; at = lambda z, y, d: (lambda P, N: P[0] - N[0] * d)(*S.ring.at(front_(np.array([[z, y]])))); T = []
        for i in range(7):
            for j in range(3): z, y = .805 - .023 * i - .008 * j, .902 - .0060 * i - .0145 * j; c = Point(front_(np.array([[z, y]]))[0]); T += [[at(z + u * .010, y, .009), at(z, y + v * .0062, .009), at(z, y, .004)] for u in (1, -1) for v in (1, -1)] if tip.buffer(-.003).contains(c) and not level else []
        if T: two.append(dict(facets('jewel', T, np.array([-1., .2, .6]), 'front'), part='headlamp', piece='lamp'))
    if level == 0:
        one += [dict(p, part='wiper') for p in wipers(S, fine)]
        K = Sheets(S, .2, 0, 1, 0, .0006, .002); q = V['flank'](panels.bent(np.vstack([(np.array(FLAP[0]) + FLAP[1]) / 2, *FLAP[1:], FLAP[0], (np.array(FLAP[0]) + FLAP[1]) / 2]), .028)); K.ribbon('gloss', 'body', q, .0034, -.0012, name='side', step=.04); one += [dict(p, part='flap') for p in K.parts]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .15, .375, .56, .738], [.157, .165, .190, .245, .342]) + d * .86; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.56, -.030), (.20, .030)], [(.58, .024), (-.07, .042)], fine=fine, high=.010) + bits.wiper(screen, [(-.03, -.030), (-.38, .026)], [(-.12, .020), (-.60, .036)], fine=fine, high=.010)


# ---- the wheels
DEG = lambda a, r: (-r * np.sin(np.radians(a)), r * np.cos(np.radians(a)))  # an angle from the top, clockwise as seen from outside, and a radius -> (z, y)
ARC = lambda a, b, r, n=5: [DEG(t, r) for t in np.linspace(a, b, n)]
OUT = .2445  # where the bright faces end at the rim
SIX = lambda t, r: (-t * OUT, r * OUT)  # beside a spoke that stands upright: across it (clockwise) and out along it, in shares of the rim
LONG = [SIX(.020, .905), SIX(.36, .905), SIX(.545, .835), SIX(.505, .775), SIX(.080, .700), SIX(.050, .180), SIX(.018, .180)]  # the bright face of a spoke: a fine line from the hub, that bends at the rim into a broad blade reaching far round
SHORT = [SIX(-.020, .905), SIX(-.018, .180), SIX(-.050, .180), SIX(-.078, .700), SIX(-.255, .925), *[DEG(a, OUT * .968) for a in (-20, -26, -32)], *[DEG(a, OUT * 1.02) for a in (-32, -26, -20, -14, -9)]]  # and its twin beyond the dark groove: a short bend the other way, that runs out in a thin line along the rim
WINDOW = [(7.5, .70), (33.0, .895), (36, .962), (44, .962), (50, .885), (22, .42), (12.5, .33), (12.5, .30)]  # the opening after it (degrees clockwise from the spoke, shares)
WEB = [(51.5, .90), (24, .42), (40, .33), (62, .33), (65.8, .69), (57, .90)]  # the sunken dark web with short ribs, before the next spoke


def turned72(q, i): a = -2 * np.pi / 5 * i; q = np.asarray(q, float); return np.stack([q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a), q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a)], 1)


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
    s = WHEEL; w, r, f = s['width'] / 2, s['rim'], s['face']; n = (32, 14, 12)[level]; out = lambda q: np.array([1., 0, 0]); face = lambda q: f - .012 * smooth((.15 - q) / .11)  # the face lies deepest at the hub
    share = lambda q: [DEG(a, b * OUT) for a, b in q]; long_, short = ([Polygon(turned72(q, i)).buffer(0) for i in range(5)] for q in (LONG, SHORT)); windows = [Polygon(turned72(share(WINDOW), i)).simplify(0 if level == 0 else .006) for i in range(5)]; webs = [Polygon(turned72(share(WEB), i)).buffer(0) for i in range(5)]; disc = Polygon([((r - .004) * np.sin(t), (r - .004) * np.cos(t)) for t in np.arange(n) * 2 * np.pi / n]); blades = long_ + short
    if level == 2:
        return [turned('tyre', [w - .015, w, w - .022, -w + .022], [r, r + .045, RADIUS, RADIUS], 12, lambda q: q * [.6, 1, 1], 'tyre'), turned('gloss', [f, w - .015], [.0002, r], 12, out, 'rim'), turned('tyre', [-w + .022, -w + .022], [RADIUS, .0002], 8, lambda q: np.array([-1., 0, 0]), 'inner')] + [flat('cutface', biggest(g.simplify(.008)), lambda q: 0 * q + w - .014) for g in long_]
    fine = 1 - level; side = [(w - .012, r + .001), (w - .003, r + .011), (w + .001, r + .042), (w - .008, RADIUS - .013), (w - .024, RADIUS - .001)] if fine else [(w - .012, r), (w, r + .040), (w - .022, RADIUS - .001)]
    T = np.array(side + ([(-w + .024, RADIUS - .001), (-w, r + .045), (-w + .012, r)] if fine else [(-w + .022, RADIUS - .001), (-w + .006, r)])); L = [turned('tyre', T[:, 0], T[:, 1], n, lambda q: q * [.6, 1, 1], 'tyre')]
    lip = np.array([(w - .012, r + .004), (w - .0075, r - .0005), (w - .010, r - .004)] if fine else [(w - .012, r + .004), (w - .010, r - .004)]); barrel = np.array([(w - .010, r - .0035), (.02, r - .022), (-w + .012, r - .002)] if fine else [(w - .010, r - .0035), (0., r - .022)])
    L += ([turned('gloss', *lip.T, n, lambda q: q * [0, -.4, -.4] + [1, 0, 0], 'lip')] if fine else []) + [turned('barrel', *barrel.T, n, lambda q: -q * [0, 1, 1], 'barrel')]
    hole = unary_union(windows); bright = unary_union([g.simplify(.0004 if fine else .005) for g in blades]) & disc - hole; deep = unary_union([g.simplify(0 if fine else .008) for g in webs]) - bright - hole; plate = disc - hole - bright - deep; rest = parts_of(plate); bright = unary_union([bright, *[g.buffer(1e-6) for g in rest if g.area < 6e-5]]); plate = unary_union([g for g in rest if g.area >= 6e-5])  # slivers left at the rim go to the bright faces
    L += [flat('gloss', g, face) for g in parts_of(plate)] + [flat('cutface', g, lambda q: face(q) + .0008) for g in parts_of(bright)] + [flat('slate', g, lambda q: face(q) - .010 * fine) for g in parts_of(deep)]
    for g in windows if fine else ():  # the sides of the openings
        q = np.array(g.exterior.coords)[:-1]; x = face(np.hypot(*q.T)); m = np.array(g.centroid.coords[0]); rows = [np.c_[x, q[:, ::-1]], np.c_[x - .012, (q + (m - q) * .07)[:, ::-1]], np.c_[x - .050, (q + (m - q) * .12)[:, ::-1]]] if fine else [np.c_[x, q[:, ::-1]], np.c_[x - .040, (q + (m - q) * .10)[:, ::-1]]]; L.append(sheet('gloss', np.stack(rows, 1), True, 'side of an opening', lambda P, m=m: np.array([0, m[1], m[0]]) - P * [0, 1, 1]))
    if fine:
        for i in range(5):
            for u in (.12, .30, .48, .66, .84): a, c = 24 + (51.5 - 24) * u, .42 + (.90 - .42) * u; q = turned72(share([(a + 3, c - .004), (a + 3 + 11 * (1 - .25 * u), c - .030), (a + 3 + 11 * (1 - .25 * u), c - .006), (a + 3, c + .020)]), i); L.append(flat('ridge', Polygon(q).buffer(0), lambda q: face(q) - .005))
            c = turned72([DEG(17, .0575)], i)[0]; t = np.arange(6) * np.pi / 3; L.append(dict(role='steel', P=np.c_[np.full(6, f - .007), c[1] + .0095 * np.sin(t), c[0] + .0095 * np.cos(t)], N=np.tile([1., 0, 0], (6, 1)), F=np.array([[0, k + 1, k] for k in range(1, 5)]), name='nut'))
        L += [turned('gloss', [f + .003, f - .002], [.0002, .036], 16, out, 'cap'), turned('iron', [.030, .030, .012], [.055, s['disc'] - .002, s['disc']], 18, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')]
    L += [turned('liner', [.004, .004] if fine else [.02, .02], [.0002, r - .02], 12 if fine else 8, out, 'back'), turned('liner', [.03 - w] * 2, [r + .004, .0002], 12 if fine else 8, lambda q: np.array([-1., 0, 0]), 'inner')]  # seen from under the car the wheel is closed
    return L


# ---- below and inside
PAN = [-.86, -.55, 0, 2.30, 2.75, 3.20, 3.45, 3.68], [.290, .275, .272, .272, .290, .365, .400, .420]  # how high the pan lies along the car (x, y)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); inner = .56; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .58)
    for h in 'FR':
        t = np.linspace(-.25, np.pi + .25, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - ARCH; q = HUB[h] + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[HUB[h] + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.006 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .65)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .004); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.4), (rim[:, 0].min(), 1.4)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > .035]); j = (k + 1) % n
    K.add('trim', np.concatenate([P - N * top, P - N * floor]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]), 'frame')


def opened(S, B, R, level):
    """what an open door, hood or hatch shows: the frames of the doors, the inner side of the lids, the tray under the hood, the floor and the sides of the boot"""
    step, fine, sag = ((.8, .009, .014), (1., .030, .026))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    def edged(*a):
        """the side of an opening whose edge follows the skin closely: between two of its points it is a straight line, and where the side is creased it would come through"""
        old, K.fine = K.fine, .0045 if level == 0 else fine; K.wall(*a); K.fine = old
    shown = {h: biggest(B['door' + h] - B['wheels'].buffer(.03)) for h in 'FR'}
    for F in shown.values(): F = F.simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .012, .048, 'frame')
    for F, name in ((shown['F'], 'doorF'), (shown['R'], 'doorR')):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(.004).buffer(-.002, join_style='mitre'), .008, .036, name)
        if level == 0: F = F.simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.050, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = biggest(R['lidpart'].buffer(1e-4)); U = S.body.U; i0, i1 = int((LIP - .45) * S.h), int((LIP + .9) * S.h); mid_, end_ = U.shape[1] - 1, int(S.row(3.6)); lip = Polygon(np.vstack([U[i0:i1, mid_] + [0, .1], U[i1, end_:mid_ + 1][::-1], U[i0:i1, end_][::-1], U[i0, end_:mid_ + 1]])).buffer(0)  # the lip of the spoiler: too thin for a lining at the usual depth
    upper = biggest(B['gate'] - B['back'].buffer(-.040) - lip)
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    def own_(chart, g):
        """the edges of a lid that are edges of the car, without those that run along the join of the two charts"""
        o = g.boundary - rest[chart].buffer(2e-3); return [l for l in getattr(o, 'geoms', [o]) if not l.within(rest[chart].buffer(.05))]
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in own_(chart, g)])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .022, .055), ('ring', whole_lid, 'lid', .034, .055)):  # under the hood and the hatch: a painted edge, and a mat of felt or a panel within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, g & edge, depth=d, name=name, **plain); K.cut('felt', chart, (g - edge).simplify(fine), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.016, cap_style='flat') for q in ([(-.66, .20), (.06, .18)], [(-.52, .56), (.06, .52)], [(-.28, .002), (-.28, .66)])]) & (g - edge.buffer(.01)), depth=d + .018, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    k = len(K.parts); K.cut('interior', 'body', inset('body', upper, .004).simplify(fine), depth=.026, name='lid', **plain); [K.cut('interior', 'body', g.simplify(fine), depth=.007, name='lid', **plain) for g in parts_of((B['gate'] & lip) - LineString(U[LIP * S.h, end_ - 8:]).buffer(.034)) if g.area > 1e-3 and level == 0]; K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]  # the frame of the window of the hatch, from inside
    i0, i1, j0, j1 = int(5.7 * S.h), int(17.2 * S.h), int(S.row(5.4)), int(S.row(2.8)); posts = Polygon(np.vstack([U[i0:i1:4, j0], U[i1, j0:j1], U[i0:i1:4, j1][::-1], U[i0, j0:j1][::-1]])).buffer(0) & B['body']  # the pillars and the side of the roof, right behind their metal: through the glass one would look past its back into the street
    posts = posts - unary_union([B['shield'], B['gate'], B['hood'], B['cowl'], B['doorF'], B['doorR'], W, *(B[k] for k in ('chrome_F', 'chrome_R', 'chrome_Q', 'dlo_F', 'dlo_R', 'dlo_Q'))]).buffer(-.002); k = len(K.parts); [K.cut('interior', 'body', g.simplify(fine * .5), depth=(.007, .016)[level], name='frame', **plain) for g in parts_of(posts) if g.area > 1e-3]; K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.026 + .080 * smooth((nose_.query(P)[0] - .10) / .22))[:, None]
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    if level == 0:  # its front edge is seen from ahead too, over the grille
        front_ = i[nose_.query(P[i])[0] < .12]; j = (front_ + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([front_, j + n, j], 1), np.stack([front_, front_ + n, j + n], 1)]), 'tray')
    for chart, g in (('body', B['gate']), ('ring', whole_lid)): own = own_(chart, g); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in own]), depth=.052, name='frame', **plain); lining(K, chart, g, rest[chart], .008, .052)
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    x0, x1, y0, y1, w = 2.62, 3.56, .720, 1.160, .545  # the boot: from the back of the rear seat to the sill, its floor and its cover, half its width
    quad([(x0, y0, w), (x0, y0, -w), (x1, y0, -w), (x1, y0, w)], (0, 1, 0)); quad([(x1, y0, w), (x1, y0, -w), (x1 + .03, .640, -w), (x1 + .03, .640, w)], (-1, .1, 0))
    for k in (1, -1):
        q = np.array([(x0, y0, w * k), (x1, y0, w * k), (3.600, .960, .560 * k), (3.545, y1, .572 * k), (x0 + .1, y1, .60 * k)]); A.append(dict(role='felt', P=q, N=np.tile(unit(np.array([0, .1, -k])), (5, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]]), q, (0, .1, -k)), name='boot'))
        out_ = np.array([(3.31, 1.334, .642), (3.45, 1.232, .651), (3.545, 1.190, .649), (3.609, 1.085, .667), (3.625, .953, .635), (3.643, .850, .619), (3.645, .680, .605)]) - [.040, 0, .034]; in_ = np.array([(3.20, 1.250, .590), (3.38, 1.200, .580), (3.545, y1, .572), (3.575, 1.060, .566), (3.600, .960, .560), (3.580, .840, .552), (x1, y0, w)])  # from the gap round the hatch in to the sides of the boot
        for a, b, c, d in zip(out_, out_[1:], in_[1:], in_): quad([v * [1, 1, k] for v in (a, b, c, d)], (.75, 0, -.66 * k))
    quad([(x1, y0, w), (x1, y0, -w), (3.640, .634, .03 - w), (3.640, .634, w - .03)], (.7, .7, 0))  # the sill
    quad([(x0, y0, w), (x0, y0, -w), (x0 + .10, y1, -w), (x0 + .10, y1, w)], (1, 0, 0)); quad([(.60, .262, .74), (.60, .262, -.74), (.53, .72, -.74), (.53, .72, .74)], (1, .08, 0)); quad([(.53, .72, .74), (.53, .72, -.74), (.50, 1.12, -.74), (.50, 1.12, .74)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the battery, the tank. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.045: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by; n, m = (8, 4) if level == 0 else (6, 3)
    return [box(r, (x, under_(x - a * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', -.30, .02, .17, .040, .24), ('cover', -.32, .47, .14, .038, .14), ('tank', -.16, -.60, .08, .032, .08), ('ridge', -.33, -.42, .13, .038, .11))[:1 if level else None]]


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, the arm rest, the pocket
    'F': [('interior', .066, [(.62, .985), (1.52, 1.045), (1.54, 1.115), (.64, 1.075)]), ('field', .056, [(.62, .790), (1.51, .820), (1.52, 1.025), (.62, .965)]), ('interior', .105, [(.82, .700), (1.48, .745), (1.49, .825), (1.10, .805), (.82, .765)]), ('interior', .080, [(.85, .420), (1.46, .430), (1.45, .570), (.90, .560)]), ('ridge', .058, [(.62, .45), (.76, .45), (.76, .60), (.62, .60)])],
    'R': [('interior', .066, [(1.64, 1.055), (2.55, 1.100), (2.57, 1.170), (1.66, 1.125)]), ('field', .056, [(1.64, .830), (2.40, .860), (2.55, 1.080), (1.64, 1.035)]), ('interior', .105, [(1.65, .755), (2.28, .785), (2.34, .865), (1.92, .850), (1.65, .825)]), ('interior', .080, [(1.64, .440), (2.05, .450), (2.10, .570), (1.64, .565)])]}


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    K = Sheets(S, .5, 0, 1, 0, (.004, .010)[level], .010); flank = views(S)['flank']; W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]).buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for h, L in () if level else DOORS.items():
        for role, deep, q in L:
            g = Polygon(flank(dense(q, .04))).buffer(0); g = biggest(g.buffer(-.012).buffer(.012, quad_segs=2) & B['door' + h].buffer(-.022) - W).simplify(.0015); K.cut(role, 'body', g, depth=deep, name='door' + h, **plain); K.wall(role, 'body', g, .030, deep, 'door' + h)
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


# ---- what is seen through the windows
CABIN = dict(seats=[(1.40, .700, .385, .245), (1.40, .700, -.385, .245)], bench=(2.25, .720, .62), dash=[(.55, 1.105), (.80, 1.120), (.93, 1.085), (.96, .95), (.86, .72), (.72, .52)], wheel=(1.045, 1.040, .385, .185, .42), floor=(.62, 2.55, .335, .70), console=1.36, rests=.36)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .72, z), floor=.335, feet=((f, .41, z + .09), (f, .41, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.40, .385, .80), ('passenger', 'right', 'FR', 1.40, -.385, .84), ('rear_left', 'left', 'RL', 2.22, .38, 1.70), ('rear_right', 'right', 'RR', 2.22, -.38, 1.70))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    edge = [(.12, 1.060, .70), (.45, 1.065, .775), (1.10, 1.075, .795), (2.50, 1.130, .770), (3.05, 1.165, .720), (3.55, 1.150, .62)]  # out to the skin on every side
    floor = edge + [(x, y, -z) for x, y, z in edge[::-1]]; face(floor, (0, 1, 0)); face(floor, (0, -1, 0))
    for k in (1, -1): face([(3.05, 1.17, .690 * k), (3.48, 1.17, .60 * k), (3.12, 1.44, .535 * k), (2.92, 1.46, .555 * k)], (0, 0, -k))  # the rear pillars from inside
    roof = [(1.16, 1.505, .52), (1.90, 1.565, .53), (2.70, 1.535, .51), (3.08, 1.475, .50)]; face(roof + [(x, y, -z) for x, y, z in roof[::-1]], (0, -1, 0))  # and the roof
    for x0, x1, y, z, w, k in ((1.62, 1.74, 1.42, .385, .22, .14), (1.62, 1.74, 1.42, -.385, .22, .14), (2.52, 2.64, 1.38, 0, .60, .50)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, 1.08, z + w), (x0, 1.08, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, 1.08, z + w), (x1 + .02, 1.08, z - w), (x1 + .06, y, z - k), (x1 + .06, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); u0, u1 = .45, 3.40; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .030), ('back', .050))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest((B['side'] | B['clad_s'] | B['chrome_Q'] | B['dlo_Q'] | B['sill'] | B['fender'] | B['clad_f']) & (between_ | B['shield'].buffer(.09)), W, B['doorF'], B['doorR']), 'cabin', 'interior', .038), ('body', rest(B['shield'], clear['shield']), 'cabin', 'interior', .035)] + [('body', rest(B[d], W), d, 'interior', .038) for d in ('doorF', 'doorR')]
    A = cabin(S, CABIN, hide, -level); A = A if level == 0 else [p for p in A if p['name'] != 'steering'] + [p for p in A if p['name'] == 'steering'][:-1]; A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    def plane(q, n, both=False, role='interior', name='cabin'):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role=role, P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name=name))
    plane([(2.72, 1.130, .640), (2.72, 1.130, -.640), (3.46, 1.150, -.60), (3.46, 1.150, .60)], (0, 1, 0)); plane([(2.72, 1.129, .640), (2.72, 1.129, -.640), (3.46, 1.149, -.60), (3.46, 1.149, .60)], (0, -1, 0))  # the cover over the boot
    plane([(.60, 1.100, .56), (.60, 1.100, .772), (.95, 1.095, .775), (.95, 1.095, .56)], (0, 1, 0), True)  # the ends of the dashboard reach the doors
    plane([(.13, 1.075, .60), (.13, 1.075, -.60), (.33, 1.085, -.72), (.33, 1.085, .72)], (0, 1, 0)); plane([(.33, 1.085, .72), (.33, 1.085, -.72), (.60, 1.102, -.768), (.60, 1.102, .768)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    x0, x1, y, wide = CABIN['floor']; plane([(x0, y, wide), (2.30, y, wide), (2.30, y + .05, .835), (x0, y + .05, .835)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.30, .335, .835), (2.34, .60, .835), (2.48, .800, .830), (2.76, .850, .820), (3.14, .790, .79), (3.35, .72, .72)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .54), (*c[:2], .54), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
