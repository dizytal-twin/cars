"""What is not cut from the skin: the frame and the net of the grille, the lenses in the head lamps, the small things of the model the skin came from (donor.glb: blades, mirrors, pipes, handles), plates, wheels, the wheel houses and the pan, what an open door shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
from pathlib import Path
import numpy as np
from shape import HUB, RADIUS, TYRE
import alter
import bits
import panels
import wheels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest, curve
from panels import ARCH, ROUND
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = {h: dict(radius=RADIUS, width=TYRE[h], rim=.2495, face=.100, hub=.050, disc=.185 if h == 'F' else .165) for h in 'FR'}  # 19 inch, 9 inches wide
ARMS = [(.040, .0120, .0095, -.024), (.105, .0290, .0100, -.010), (.175, .0510, .0125, 0.), (.2455, .0745, .0170, None)]  # ten spokes in five pairs that spread towards the rim: distance from the axle, how far the middle of a spoke lies beside the middle of its pair, half its width, how far its face lies behind the foremost place (None: at the rim)
PLATE = dict(F=(-.905, .435), R=(3.690, .752))  # x and y of the middle of their faces
LENS = [('light_low', (-.505, .670, .730), .0215), ('light_inner', (-.600, .650, .609), .0195)]  # the two lamps of the left side: places on the cover in front of them, half their width
BADGE = dict(grille=(-.862, .592), lid=(3.6729, .930, .566))  # where the maker's badge sits: only a plain disc (x, y; how far it looks up)


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.15), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2))))


# ---- things of the model the skin came from
OF = dict(mirror='doorF', handle='doorF', blade='front', diffuser='rear', pipe='rear', lip='lid', fin='fin', gill='front')  # what each hangs on
ROLE = dict(silver='satin', trim='gloss')
MANY = dict(mirror=(1, .38, .14), handle=(1, .30, 0), blade=(1, .26, 0), diffuser=(1, .18, .09), pipe=(1, .33, 0), lip=(1, .40, .25), fin=(1, .30, 0), gill=(1, 0, 0))  # how much of it is left on each level


def pipe(L, level):
    """the end of the exhaust: a bright rim, everything else of it dark"""
    P, F = (np.concatenate(q) for q in ([p['P'] for p in L], [p['F'] + k for p, k in zip(L, np.cumsum([0] + [len(p['P']) for p in L]))])); N = np.concatenate([p['N'] for p in L]); n = unit(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])); end = n[:, 0] > .15; Q = P[np.unique(F[end])] if level == 0 else P[P[:, 0] > PIPE[0] - .065]
    a = np.linalg.lstsq(np.c_[np.ones(len(Q)), Q[:, 1:]], Q[:, 0], rcond=None)[0]; c, half = (Q.max(0) + Q.min(0)) / 2, (Q.max(0) - Q.min(0)) / 2; t = np.linspace(0, 2 * np.pi, (17, 9)[level]); at = lambda k, out: (lambda q: np.c_[q @ a[1:] + a[0] + out, q])(np.stack([c[1] + half[1] * k * np.sin(t), c[2] + half[2] * k * np.cos(t)], 1)); round__ = np.stack([0 * t, np.sin(t), np.cos(t)], 1)
    G = np.stack([at(1.03, 0), at(.87, .003)], 1); M = unit(np.stack([[.8, 0, 0] + round__ * .6, [1, 0, 0] - round__ * .3], 1)); m = len(t); i = np.arange(m - 1) * 2; E = np.concatenate([np.stack([i, i + 1, i + 3], 1), np.stack([i, i + 3, i + 2], 1)]); V = G.reshape(-1, 3); keep = ~end if level == 0 else np.ones(len(F), bool); own, g = np.unique(F[keep], return_inverse=True)
    return [dict(role='shadow', P=P[own], N=N[own], F=g.reshape(-1, 3), name='rear', part='pipe'), dict(role='chrome', P=V, N=M.reshape(-1, 3), F=turn_to(E, V, [1, 0, 0]), name='rear', part='pipe')]


def donor(level):
    D = alter.read(Path(__file__).resolve().parent / 'donor.glb'); out = []
    for n, on in OF.items():
        k = MANY[n][level]
        if not k: continue
        P = [dict(role=ROLE.get(q['role'], q['role']), P=q['P'], N=q['N'], F=q['F'], name=on, part=n) for q in D[n]]
        if n == 'mirror': P = [dict(p, role='satin' if p['role'] == 'paint' else 'mirror' if p['role'] == 'satin' else p['role'], piece='mirror') for p in P]  # its shell is matt aluminium
        if n == 'blade' and level == 0: P = [dict(p, P=p['P'] + np.outer((np.abs(p['P'][:, 2] - .705) < .045) & (np.abs(p['P'][:, 1] - .25) < .05), [.006, 0, 0])) if p['role'] in ('gloss', 'trim') else p for p in P]  # a black corner that looked out over the bright ledge
        P = alter.thinned(P, k * sum(len(p['F']) for p in P)) if k < 1 else P; out += [dict(q, P=q['P'] - [PIPE_IN, 0, 0]) for q in pipe(P, level)] if n == 'pipe' else P
    return out


# ---- in front
def outline(g, from_top):
    """the outline of a region that touches the middle of the car, from its one end there to the other"""
    q = np.array(g.exterior.coords)[:-1]; q = q if g.exterior.is_ccw else q[::-1]; on = q[:, 0] < 1e-4; k = int(np.nonzero(on & ~np.roll(on, -1))[0][0]); q = np.roll(q, -k, 0); n = int(np.nonzero(q[:, 0] < 1e-4)[0][1]); return q[:n + 1]  # against the clock: along the bottom outwards, up and back along the top


def frame(S, R, level):
    """the matt bright band round the grille: it stands out of the front a little and turns in towards the net"""
    c = S.ring; q = outline(R['grille'].simplify((.0012, .005, .012)[level]), True); d = unit(np.diff(q, axis=0)); a, b = np.vstack([d[:1], d]), np.vstack([d, d[-1:]]); left = lambda v: np.stack([-v[:, 1], v[:, 0]], 1); way = left(a) + left(b); way = way / (np.linalg.norm(way, axis=1) ** 2 / 2)[:, None]; way[[0, -1], 0] = 0; G = []
    rows = ([(-.0008, -.004), (.0010, .0035), (.0045, .0055), (.0160, .0040), (.0185, -.022)], [(-.0008, 0), (.0040, .0050), (.0175, .002)], [(0, .006), (.018, .006)])[level]
    for by, high in rows: P, N = c.at(q + way * by); P = P + N * high; P[[0, -1], 2] = 0; G.append(P)
    G = np.stack(G, 1); N = c.at(q)[1]; m = len(rows); cut = m - 1 if level == 0 else m; band = lambda role, i, j: dict(sheet(role, G[:, i:j], False, 'front', lambda P: np.repeat(N, j - i, 0)), part='grille'); return [band('satin', 0, cut)] + ([band('void', cut - 1, m)] if level == 0 else [])  # the side that goes in to the net is black


def net(S, region, level, name='front', wide=.060, high=.0262, line=.0048, deep=.012, y0=.22, top=.47, sides=0.):
    """a net of six-sided holes across an opening: strips along the sides of the holes, cut to the opening. A row of them is one strip that goes up and down (its pieces share their corners), what joins it to the row below are short ones. sides: how far the walls between the holes go back"""
    if level: return []
    c = S.ring; front = views(S)['front']; a, h = wide / 2, high / 2; L = []
    for j in range(-1, int((top - y0) / high) + 2):
        y = y0 + j * high + h; q = []
        for i in range(int(.86 / (1.5 * a)) + 2): z = 1.5 * a * i; v = y + h * (i % 2); q += [(z - a / 2, v), (z + a / 2, v)]; L.append([(z + a / 2, y - h * (i % 2)), (z + a, y - h * (1 - i % 2))])
        L.append(q)
    P, N, F, n = [], [], [], 0
    def add(A, B, na, nb, way):
        nonlocal n
        k = len(A); V = np.stack([A, B], 1).reshape(-1, 3); i = np.arange(k - 1) * 2; P.append(V); N.append(np.stack([na, nb], 1).reshape(-1, 3)); F.append(turn_to(np.concatenate([np.stack([i, i + 1, i + 3], 1), np.stack([i, i + 3, i + 2], 1)]), V, way) + n); n += 2 * k
    for q in L:
        q = np.array(q, float); q[:, 0] = np.maximum(q[:, 0], 1e-4); g = LineString(front(q)) & region
        for l in getattr(g, 'geoms', [g]):
            if l.is_empty or not hasattr(l, 'coords') or l.length < .004: continue
            X_, M = c.at(np.array(l.coords)); d = unit(np.diff(X_, axis=0)); t = unit(np.vstack([d[:1], d[:-1] + d[1:], d[-1:]])); w = 1 / np.maximum((t * np.vstack([d, d[-1:]])).sum(1), .5); side = unit(np.cross(t, M)); half = side * line / 2 * w[:, None]; A, B = X_ - half - M * deep, X_ + half - M * deep; own = n; add(A, B, M - side * .6, M + side * .6, M.mean(0))
            if sides and len(X_) > 2:
                E, s = (B, 1) if side[:, 1].mean() > 0 else (A, -1); d = np.diff(X_, axis=0)
                for k in np.nonzero(np.abs(d[:, 1]) < .3 * np.linalg.norm(d, axis=1))[0]: V = np.concatenate([E[k:k + 2], (E - M * sides)[k:k + 2]]); at = np.array([own + 2 * k + (s > 0), own + 2 * k + 2 + (s > 0), n, n + 1]); P.append(V[2:]); N.append((side * s)[k:k + 2]); F.append(at[turn_to(np.array([[0, 2, 3], [0, 3, 1]]), V, np.array([0, 1., 0]))]); n += 2  # only the ledges: one sees the car from above the grille; they hang on the points of the strip
    return [dict(role='gloss', P=np.concatenate(P), N=unit(np.concatenate(N)), F=np.concatenate(F), name=name, part='net')] if P else []


def lens(S, role, at, half, level):
    """one lamp: a clear lens in a bright square mouth, looking forwards"""
    r = S.ring; q = r.uv(np.array([at])); P, N = r.at(q); P, N = P[0], N[0]; look = unit(np.array([-1., 0, 0]) * .8 + N * .45); side = unit(np.cross([0, 1., 0], look)); side *= np.sign(side[2]); up = np.cross(look, side); up *= np.sign(up[1])
    if level:
        c = P + N * .006; flat = lambda role, lo, hi: (lambda V: dict(role=role, P=V, N=np.tile(N, (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), V, N), name='front', piece='lamp', part='headlamp'))(np.array([c + side * half * a + up * half * .85 * b for a, b in ((-1, lo), (1, lo), (1, hi), (-1, hi))])); return [flat(role, -1, 1)] if role != 'light_inner' else [flat(role, -.35, 1), flat('light_high', -1, -.35)]
    c = P + np.array([1., 0, 0]) * .030; n = 10; t = (np.arange(n) + .5) * 2 * np.pi / n; sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; a, b = sgn(np.cos(t), .62), sgn(np.sin(t), .62); ring = lambda k, d: c + (side * a[:, None] * k + up * b[:, None] * k * .88 + look * d); out = lambda P: P - (c - look * half)
    face = [(1., .0), (.80, .0052), (.45, .0088), (.02, .0100)]; L = [dict(sheet(r, np.stack([ring(half * k, d) for k, d in q], 1), True, 'front', out), piece='lamp', part='headlamp') for r, q in (((role, face),) if role != 'light_inner' else (('light_high', face[:2]), (role, face[1:])))]
    mouth = [(1.30, .0125), (1.24, .0135), (1.02, -.001)]; L.append(dict(sheet('silver', np.stack([ring(half * k, d) for k, d in mouth], 1), True, 'front', lambda P: look - (P - c) * 25), piece='lamp', part='headlamp')); L.append(dict(sheet('dark', np.stack([ring(half * 1.30, .0125), ring(half * 1.34, -.03)], 1), True, 'front', lambda P: P - c), piece='lamp', part='headlamp'))
    return L


def rungs(S, level):
    """the three ribs in the black field behind the head lamp"""
    if level: return []
    L = []; r = S.ring
    for (x0, z0), (x1, z1), y in (((-.440, .832), (-.408, .8615), .652), ((-.417, .8305), (-.380, .862), .684), ((-.392, .829), (-.353, .859), .717)):
        a, b = np.array([x0, y, z0]), np.array([x1, y, z1]); h, d = np.array([0, .0045, 0]), np.array([.010, 0, -.012]); G = np.stack([np.stack([p + h + d, p + h, p - h, p - h + d]) for p in (a, b)]); mid = (a + b) / 2 + d; L.append(dict(sheet('gloss', G, name='front', out=lambda P: P - mid), part='gill'))
    return L


# ---- fittings
def disc(K, chart, view, at, radius, name, role, by, region, part='badge'):
    """a flat round patch on the skin in the middle of the car: its left half"""
    t = np.linspace(-np.pi / 2, np.pi / 2, 9); a = np.array(at) if name == 'hood' else np.array(at)[::-1]
    q = np.stack([a[0] + radius * np.sin(t), radius * np.cos(t)], 1) if name == 'hood' else np.stack([radius * np.cos(t), a[0] + radius * np.sin(t)], 1); g = Polygon(view(np.maximum(q, [-9, 1e-4] if name == 'hood' else [1e-4, -9]))).buffer(0) & region; k = len(K.parts); K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=by, follow=False, name=name); K.parts[k:] = [dict(p, part=part) for p in K.parts[k:]]


def round_(role, at, out_, radius, name, n=18, up=0.):
    """the left half of a plain disc that looks forwards or back; up: how far (rad) it looks upwards"""
    x, y = at; t = np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1); c, k = np.cos(up), np.sin(up); P = np.vstack([[x, y, 0], np.stack([x - out_ * k * radius * np.sin(t), y + c * radius * np.sin(t), radius * np.cos(t)], 1)]); P[[1, -1], 2] = 0; w = np.array([out_ * c, k, 0.]); return dict(role=role, P=P, N=np.tile(w, (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, w), name=name, part='badge')


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += donor(level) + frame(S, R, level) + net(S, R['grille'].buffer(-.0185), level, wide=.0667, high=.046, line=.0085, deep=.009, y0=.302, top=.655, sides=.022) + net(S, R['net'], level, wide=.0540, high=.0300, line=.0060, deep=.030) + rungs(S, level); two += [p for role, at, half in LENS for p in lens(S, role, at, half, level)]
    if level < 2:
        x, y = BADGE['grille']; two += [round_('chrome', (x, y), -1, .046, 'front'), round_('gloss', (x - .0012, y), -1, .040, 'front')]; x, y, up = BADGE['lid']; c, k = np.cos(up), np.sin(up); two += [round_(r, (x + by * c, y + by * k), 1, wide, 'lid', up=up) for r, by, wide in (('chrome', .0035, .040), ('gloss', .0047, .035))]
    front = bits.plate(PLATE['F'], True, name='front', deep=.030); rear = [dict(p, piece='plate') for p in bits.plate(PLATE['R'], False, name='lid', deep=.012)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:  # the inside of the pipes is dark
        for deep in ((-.075, -.002)[:1] if level == 0 else (-.012,)): t = np.linspace(0, 2 * np.pi, 13)[:-1]; c = np.array([PIPE[0] + deep, *PIPE[1:3]]); P = np.vstack([c, c + np.stack([0 * t, PIPE[4] * np.sin(t), PIPE[3] * np.cos(t)], 1)]); two.append(dict(role='void', P=P, N=np.tile([1., 0, 0], (13, 1)), F=turn_to(np.array([[0, 1 + i, 1 + (i + 1) % 12] for i in range(12)]), P, [1, 0, 0]), name='rear', part='pipe'))
    if level == 0:
        one += [dict(p, part='wiper') for p in wipers(S, fine)]
        K = Sheets(S, .2, 0, 1, 0, .0006, .002); g = Polygon(V['flank'](dense(panels.FLAP))).buffer(0).buffer(-.030).buffer(.030, quad_segs=5).simplify(.0008); K.ribbon('gloss', 'body', np.array(g.exterior.coords), .0036, -.0026, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if p.get('right')]
    return two, one


PIPE = (3.700, .338, .597, .072, .043)  # the end of the exhaust, left: x, y, z of its middle, half its width and height
PIPE_IN = .008  # how much further in it sits than in the model: in the photographs its side does not show from behind


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    b = S.body; rear = curve([p for p in panels.HOOD_REAR[2:]][::-1], 60)
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); a = np.abs(z); q = np.stack([np.interp(a, rear[:, 2], rear[:, k]) for k in (0, 1)] + [a], -1); u = b.uv(q); up = np.stack([d * .10, panels.COWL + .004 + d], -1); P, N = b.at(u + up); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.55, -.025), (.20, .025)], [(.56, .020), (-.08, .034)], fine=fine, high=.008) + bits.wiper(screen, [(-.02, -.025), (-.32, .022)], [(-.10, .014), (-.58, .026)], fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """five pairs of spokes, bright all over, each a flat face with sides that go back"""
    A = np.array([(*q[:3], q[3] if q[3] is not None else 0) for q in ARMS]); x = s['face'] + A[:, 3]; x[-1] = s['width'] / 2 - .016; pick = slice(None) if level == 0 else [0, 2, 3]; A, x = A[pick], x[pick]; k = len(A); out = lambda P: np.tile([1., 0, 0], (len(P), 1)); L = []
    for i in range(5):
        a = 2 * np.pi * i / 5; mid, across = np.array([0, np.cos(a), np.sin(a)]), np.array([0, -np.sin(a), np.cos(a)])
        for f in (-1, 1):
            at = lambda u, back=0.: np.c_[x - back, np.zeros((k, 2))] + mid * A[:, :1] + across * (A[:, 1] * f + A[:, 2] * u)[:, None]
            if level: L.append(sheet('cutface', np.stack([at(-1), at(1)], 1), name='arm', out=out)); continue
            L.append(sheet('cutface', np.stack([at(-1), at(1)], 1), name='arm', out=out))
            for u in (-1, 1): L.append(sheet('spoke', np.stack([at(u), at(u * 1.12, .046)], 1), name='arm', out=lambda P, u=u: np.tile(across * u, (len(P), 1))))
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
    fine, n = 1 - level, (28, 13)[level]; f, r = s['face'], s['hub']; out = lambda q: q * [0, .5, .5] + [.05, 0, 0]; L = tyre(s, n, fine) + [dict(p, role='cutface' if p['name'] == 'lip' else 'barrel') for p in wheels.rim(s, n, fine)] + arms(s, level); L.append(turned('cutface', [s['width'] / 2 - .0098] * 2, [s['rim'] + .0030, s['rim'] - .0060], n, lambda q: np.array([1., 0, 0]), 'lip'))  # only its foremost edge is cut bright
    L.append(turned('liner', [.03 - s['width'] / 2] * 2, [s['rim'] + .004, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner'))  # seen from under the car the wheel is closed
    if fine: return L + [turned('gloss', [f - .016, f - .0185], [.0002, .030], 10, out, 'cap'), turned('cutface', [f - .0185, f - .022, f - .060], [.030, r, r + .004], 10, out, 'hub')] + [turned('iron', [.030, .030, .012], [.060, s['disc'] - .002, s['disc']], 16, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')] + [turned('liner', [.002, .002], [s['disc'] - .004, s['rim'] - .024], 16, lambda q: np.array([1., 0, 0]), 'back')]
    return L + [turned('cutface', [f - .017, f - .022], [.0002, r], 8, out, 'hub'), turned('liner', [.02, .02], [.0002, s['rim'] - .02], 12, lambda q: np.array([1., 0, 0]), 'back')]


# ---- below and inside
PAN = [-.80, -.45, 0, 2.35, 2.75, 3.15, 3.65], [.190, .165, .150, .150, .180, .230, .270]  # how high the pan lies along the car (x, y)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); inner = .47; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        t = np.linspace(-.40, np.pi + .40, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - ARCH; q = np.array(ROUND[h]) + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[np.array(ROUND[h]) + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .55)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .004); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*ROUND[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > 8e-3]); j = (k + 1) % n
    K.add('trim', np.concatenate([P - N * top, P - N * floor]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]), 'frame')


def opened(S, B, R, level):
    """what an open door, hood or boot shows: the frames of the doors, the inner side of the lids, the tray under the hood, the floor and the sides of the boot"""
    step, fine, sag = ((.8, .009, .014), (1., .022, .020))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); W = B['pane_F']; plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    def edged(*a):
        """the side of an opening whose edge follows the skin closely: between two of its points it is a straight line, and where the side is creased it would come through"""
        old, K.fine = K.fine, .0045 if level == 0 else fine; K.wall(*a); K.fine = old
    for F in (B['door'],): F = F.simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame')
    for F, name in ((B['door'], 'doorF'),):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(.004).buffer(-.002, join_style='mitre'), .006, .036, name)
        if level == 0: F = F.simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.050, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = unary_union([R['lid'], R['tail_lid']]).buffer(1e-4)
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    whole = lambda g: unary_union([p for p in getattr(g, 'geoms', [g]) if p.area > 5e-5])  # without slivers
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in (lambda o: getattr(o, 'geoms', [o]))(g.boundary - rest[chart].buffer(2e-3))])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .065), ('body', B['lid'], 'lid', .022, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the lid: a painted edge, and a mat of felt within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, whole(g & edge), depth=d, name=name, **plain); K.cut('felt', chart, whole((g - edge).simplify(fine)), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.016, cap_style='flat') for q in ([(-.58, .18), (.18, .15)], [(-.45, .50), (.26, .52)], [(-.20, .002), (-.20, .64)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it: at the nose it would leave a gap
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.006 + .094 * smooth((nose_.query(P)[0] - .02) / .30))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps and of the grille lie right below it
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['lid']), ('ring', whole_lid)): own = g.boundary - rest[chart].buffer(2e-3); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    low = [(2.62, .455), (3.17, .455), (3.25, .60), (3.47, .60), (3.63, .46)]; high = [(2.95, .455), (3.16, .455), (3.22, .585), (3.42, .585), (3.55, .46)]; y0, y1 = .47, .985  # the boot from above (x, z): narrow between the wheels, wide behind them; its foot and its upper edge
    for (a, b), (c, d) in zip(zip(low, low[1:]), zip(high, high[1:])):
        for k in (1, -1): quad([(a[0], y0, a[1] * k), (b[0], y0, b[1] * k), (d[0], y1, d[1] * k), (c[0], y1, c[1] * k)], (b[1] - a[1], 0, (a[0] - b[0]) * k))
        quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y0, -b[1]), (a[0], y0, -a[1])], (0, 1, 0))
    for k in (1, -1): quad([(2.95, y1, .455 * k), (3.16, y1, .455 * k), (3.22, y1, .585 * k), (2.95, y1 + .01, .60 * k)], (0, 1, 0))
    quad([(low[0][0], y0, .455), (low[0][0], y0, -.455), (high[0][0], y1, -.455), (high[0][0], y1, .455)], (1, 0, 0)); quad([(3.63, y0, .46), (3.63, y0, -.46), (3.63, .650, -.46), (3.63, .650, .46)], (-1, 0, 0)); quad([(.69, .20, .82), (.69, .20, -.82), (.62, .60, -.82), (.62, .60, .82)], (1, .08, 0)); quad([(.62, .60, .82), (.62, .60, -.82), (.60, .905, -.72), (.60, .905, .72)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the towers of the front axle with their struts, tank, boxes and the panel over the grille. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.036: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by  # as high as there is room for below the lining of the hood
    n, m = (8, 4) if level == 0 else (6, 3); L = [box(r, (x, under_(x + (a if x > 0 else -a) * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', -.18, .0, .30, .045, .25), ('cover', -.50, .36, .11, .034, .14), ('tank', -.42, -.46, .08, .034, .10), ('ridge', .20, -.50, .08, .030, .10), ('ridge', .20, .50, .07, .030, .10))[:1 if level else None]]
    if level: return L
    t = np.arange(10) * 2 * np.pi / 10
    for k in (1, -1):
        c = np.array([.02, under_(.02, .62) - .004, .53 * k]); ring = lambda r, y: c + np.stack([r * np.cos(t), np.full(10, y), r * np.sin(t)], 1); L += [sheet('ridge', np.stack([ring(.095, -.06), ring(.085, -.004)], 1), True, 'tray', lambda P: P - c), sheet('steel', np.stack([ring(.085, -.004), ring(.030, .004), ring(.0002, .004)], 1), True, 'tray', lambda P: np.tile([0, 1., 0], (len(P), 1)))]
        a, b = c + [.05, .002, -.05 * k], np.array([.27, under_(.27, .18) - .002, .18 * k]); side = unit(np.cross(b - a, [0, 1., 0])) * .017; L.append(sheet('steel', np.stack([np.stack([p - side - [0, .02, 0], p - side, p + side, p + side - [0, .02, 0]]) for p in (a, b)], 0), name='tray', out=lambda P: P - (a + b) / 2 + [0, .03, 0]))
    z = np.linspace(-.46, .46, 7); y = np.array([under_(-.64, v, .030) for v in z]); L.append(sheet('ridge', np.stack([np.c_[np.full(7, x) + .16 * np.abs(z) ** 2, y - d, z] for x, d in ((-.68, .012), (-.66, 0), (-.58, 0), (-.57, .03))], 1), name='tray', out=lambda P: np.tile([0, 1., 0], (len(P), 1)))); return L


DOORS = {  # the inner side of the door, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, a bright line in it, the arm rest, the pocket, the loudspeaker
    'F': [('interior', .060, [(.74, .845), (1.83, .880), (1.84, .945), (.78, .912)]), ('field', .050, [(.76, .665), (1.82, .690), (1.84, .868), (.74, .832)]), ('silver', .056, [(.78, .800), (1.82, .838), (1.82, .850), (.78, .813)]), ('interior', .100, [(.98, .590), (1.76, .640), (1.78, .712), (1.28, .695), (.98, .655)]), ('interior', .075, [(1.00, .345), (1.66, .365), (1.66, .480), (1.06, .465)]), ('ridge', .052, [(.76, .37), (.90, .37), (.90, .51), (.76, .51)])]}


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    K = Sheets(S, .5, 0, 1, 0, (.004, .010)[level], .010); flank = views(S)['flank']; W = B['pane_F'].buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for h, L in DOORS.items():
        for role, deep, q in L[1:2] if level else L:
            g = Polygon(flank(dense(q, .04))).buffer(0); g = biggest((g.buffer(-.012).buffer(.012, quad_segs=2) if role != 'silver' else g) & B['door'].buffer(-.022) - W).simplify((.0015, .006)[level])
            K.cut(role, 'body', g, depth=deep, name='door' + h, **plain)
            if role != 'silver' and not level: K.wall(role, 'body', g, .028, deep, 'door' + h)
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


# ---- what is seen through the windows
CABIN = dict(seats=[(1.46, .475, .370, .245), (1.46, .475, -.370, .245)], bench=(2.26, .490, .430), dash=[(.60, .905), (.80, .945), (.94, .915), (.96, .77), (.86, .60), (.72, .45)], wheel=(1.035, .860, .370, .180, .42), floor=(.70, 2.62, .24, .62), console=1.36, rests=.27)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .50, z), floor=.24, feet=((f, .315, z + .09), (f, .315, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.46, .37, .88), ('passenger', 'right', 'FR', 1.46, -.37, .93), ('rear_left', 'left', 'FL', 2.22, .33, 1.74), ('rear_right', 'right', 'FR', 2.22, -.33, 1.74))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    face([(.50, .905, .72), (.50, .905, -.72), (1.15, .905, -.79), (2.50, .955, -.74), (3.15, 1.01, -.58), (3.15, 1.01, .58), (2.50, .955, .74), (1.15, .905, .79)], (0, 1, 0))
    for x0, x1, y, z, w, k in ((1.66, 1.76, 1.14, .37, .20, .13), (1.66, 1.76, 1.14, -.37, .20, .13), (2.55, 2.65, 1.07, 0, .54, .46)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, .90, z + w), (x0, .90, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, .90, z + w), (x1 + .02, .90, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_Q')]); u0, u1 = .62, 3.17; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .034), ('back', .036))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    sides = unary_union([B[k] for k in ('side', 'trim_Q', 'rear_glass')]).buffer(1e-4); hide = [('body', rest(unary_union([B['roof'], B['strip']]).buffer(1e-4)), 'cabin', 'lining', .035), ('body', rest(sides & between_, W, B['door']), 'cabin', 'interior', .035)] + [('body', rest(B[n], clear[n]), 'cabin', 'interior', .035) for n in clear] + [('body', rest(B['door'], W), 'doorF', 'interior', .035)]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(2.62, .965, .62), (2.62, .965, -.62), (3.20, 1.012, -.56), (3.20, 1.012, .56)], (0, 1, 0))  # the shelf behind the back seat
    plane([(.40, .895, .74), (.40, .895, -.74), (.66, .905, -.72), (.66, .905, .72)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    x0, x1, y, wide = CABIN['floor']; x0, x1 = x0 - .06, 2.30; plane([(x0, y, wide), (x1, y, wide), (x1, y + .07, .815), (x0, y + .07, .815)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.30, .25, .815), (2.32, .55, .850), (2.46, .735, .860), (2.76, .765, .860), (3.17, .765, .820)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .46), (*c[:2], .46), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
