"""What is not cut from the skin: the grille with its frame and bars, the nets, the lenses in the head lamps, mirrors, handles, plates, pipes, wheels, the wheel houses and the pan, what an open door shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, TYRE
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

WHEEL = {h: dict(radius=RADIUS, width=TYRE[h], rim=.2495, face=.086 if h == 'F' else .100, hub=.050, disc=.170 if h == 'F' else .160) for h in 'FR'}  # 19 inch
ARMS = [(.030, .0065, .0070, -.026), (.092, .0130, .0125, -.007), (.155, .0270, .0165, 0.), (.2455, .0345, .0200, None)]  # five spokes that part into two arms, from the hub to the rim: distance from the axle, how far the middle of an arm lies beside the middle of its spoke, half its width, how far its face lies behind the foremost place (None: at the rim)
PLATE = dict(F=(-.822, .452), R=(3.822, .795))  # x and y of the middle of their faces
MIRROR = dict(at=(1.085, 1.028, .932), size=(.158, .069, .108), foot=(.985, .922, .070))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there
LENS = [('light_inner', (-.633, .669, .575), .0225), ('light_low', (-.489, .675, .731), .0240)]  # the two lamps of the left side: places on the cover in front of them, half their width. Both burn with the low beam (seen in a film of the car's own lamps); the outer ring of the inner one is the high beam
PIPE = dict(at=(3.840, .292, .545), radius=.049)  # the end of the exhaust, left; the same on the right
BADGE = dict(hood=(-.688, 0.), lid=(3.83, .950))  # where the maker's badge sits: only a plain disc (x, z on the hood; x, y on the lid)
FLAP = [(2.826, .975), (3.088, .987), (3.139, .859), (2.893, .846)]  # the flap of the tank, on the right only: its corners before they are rounded (x, y)


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.45), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2))))


def few(q, fine):
    """a closed line in space with fewer points"""
    n = len(q); half = n // 2; a = panels.picked(q[:half + 1], fine); b = panels.picked(np.vstack([q[half:], q[:1]]), fine); return [*a[:-1], *[half + i for i in b[:-1]]]


# ---- in front
def frame(S, R, level):
    """the bright frame round one half of the grille: a rounded band that stands out of the front a little and turns in towards the bars. Round, not flat: chrome is seen by the sky on its one side and the ground on the other"""
    c = S.ring; q = np.array(R['kidney'].exterior.coords)[:-1]; q = q if R['kidney'].exterior.is_ccw else q[::-1]; q = q[few(c.at(q)[0], (.0022, .011, .014)[level])]; d = unit(np.roll(q, -1, 0) - np.roll(q, 1, 0)); inward = np.stack([-d[:, 1], d[:, 0]], 1); G = []
    rows = ([(-.0010, -.006), (.0010, .0030), (.0072, .0068), (.0160, .0042), (.0195, -.030)], [(-.0010, -.001), (.0065, .0068), (.0190, .001)], [(0, .006), (.020, .006)])[level]
    for by, high in rows: P, N = c.at(q + inward * by); P = P + N * high; P[:, 2] = np.maximum(P[:, 2], .0004); G.append(P)
    G = np.stack(G, 1); N = c.at(q)[1]; m = len(rows); return [dict(sheet('chrome', G, True, 'front', lambda P: np.repeat(N, m, 0)), part='grille')]


BARS = [.075, .118, .164, .208, .252, .298, .342, .383]  # eight upright bars in each half: z of their middle


def bars(S, R, level):
    if level == 2: return []
    c = S.ring; front = views(S)['front']; room = R['kidney'].buffer(-.014); out = []; w = .0115
    for z in BARS:
        y0, y1 = .50, .75; t = np.linspace(y0, y1, 60); q = front(np.stack([np.full(60, z - .012 * (z / .4)), t], 1)); on = np.array([room.contains(Point(p)) for p in q]); q = q[on]
        if len(q) < 4: continue
        q = q[np.linspace(0, len(q) - 1, 4 if level == 0 else 2).round().astype(int)]; P, N = c.at(q); face = P + np.array([1., 0, 0]) * (.014 if level == 0 else -.003); s = np.array([0, 0, 1.])
        if level: out.append(sheet('slat', np.stack([face - s * w, face + s * w], 1), name='front', out=lambda P: np.tile([-1., 0, 0], (len(P), 1)))); continue
        back = face + [.036, 0, 0]; out += [sheet('slat', np.stack([face + s * k * w + [.004, 0, 0], face + s * k * w * .45], 1), name='front', out=lambda P, k=k: np.tile([-1., 0, .9 * k], (len(P), 1))) for k in (-1, 1)] + [sheet('slat', np.stack([face - s * w * .45, face + s * w * .45], 1), name='front', out=lambda P: np.tile([-1., 0, 0], (len(P), 1)))]
        for k in (-1, 1): out.append(sheet('slat', np.stack([face + s * k * w + [.004, 0, 0], back + s * k * w * .7], 1)[[0, -1]], name='front', out=lambda P, k=k: np.tile([0., 0, k], (len(P), 1))))
    return [dict(p, part='grille') for p in out]


def net(S, region, level, name='front', wide=.060, high=.0262, line=.0048, deep=.012, skip=None):
    """a net of flat six-sided holes across an opening: strips along the sides of the holes, cut to the opening. A row of them is one strip that goes up and down (its pieces share their corners), what joins it to the row below are short ones"""
    if level: return []
    c = S.ring; front = views(S)['front']; y0, top = .22, .42; a, h = wide / 2, high / 2; region = region if skip is None else region - skip; L = []
    for j in range(-1, int((top - y0) / high) + 2):
        y = y0 + j * high + h; q = []
        for i in range(int(.86 / (1.5 * a)) + 2): z = 1.5 * a * i; v = y + h * (i % 2); q += [(z - a / 2, v), (z + a / 2, v)]; L.append([(z + a / 2, y - h * (i % 2)), (z + a, y - h * (1 - i % 2))])
        L.append(q)
    P, N, F, n = [], [], [], 0
    for q in L:
        q = np.array(q, float); q[:, 0] = np.maximum(q[:, 0], 1e-4); g = LineString(front(q)) & region
        for l in getattr(g, 'geoms', [g]):
            if l.is_empty or not hasattr(l, 'coords') or l.length < .004: continue
            X_, M = c.at(np.array(l.coords)); d = unit(np.diff(X_, axis=0)); t = np.vstack([d[:1], d[:-1] + d[1:], d[-1:]]); t = unit(t); w = 1 / np.maximum((t * np.vstack([d, d[-1:]])).sum(1), .5); side = unit(np.cross(t, M)) * line / 2 * w[:, None]; k = len(X_); P.append(np.stack([X_ - side, X_ + side], 1).reshape(-1, 3) - np.repeat(M, 2, 0) * deep); N.append(np.repeat(M, 2, 0) + np.stack([-side, side], 1).reshape(-1, 3) / line * 1.2)
            i = np.arange(k - 1) * 2; f = np.concatenate([np.stack([i, i + 1, i + 3], 1), np.stack([i, i + 3, i + 2], 1)]); F.append(turn_to(f, P[-1], M.mean(0)) + n); n += 2 * k
    return [dict(role='gloss', P=np.concatenate(P), N=unit(np.concatenate(N)), F=np.concatenate(F), name=name, part='net')] if P else []


def lens(S, role, at, half, level):
    """one lamp: a clear lens in a bright square mouth, looking forwards"""
    r = S.ring; q = r.uv(np.array([at])); P, N = r.at(q); P, N = P[0], N[0]; look = unit(np.array([-1., 0, 0]) * .8 + N * .45); side = unit(np.cross([0, 1., 0], look)); side *= np.sign(side[2]); up = np.cross(look, side); up *= np.sign(up[1])
    if level:
        c = P + N * .006; flat = lambda role, lo, hi: (lambda V: dict(role=role, P=V, N=np.tile(N, (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), V, N), name='front', piece='lamp', part='headlamp'))(np.array([c + side * half * a + up * half * .85 * b for a, b in ((-1, lo), (1, lo), (1, hi), (-1, hi))])); return [flat(role, -1, 1)] if role != 'light_inner' else [flat(role, -.35, 1), flat('light_high', -1, -.35)]
    c = P + np.array([1., 0, 0]) * .026; n = 12; t = (np.arange(n) + .5) * 2 * np.pi / n; sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; a, b = sgn(np.cos(t), .62), sgn(np.sin(t), .62); ring = lambda k, d: c + (side * a[:, None] * k + up * b[:, None] * k * .88 + look * d); out = lambda P: P - (c - look * half)
    face = [(1., .0), (.80, .0052), (.45, .0088), (.02, .0100)]; L = [dict(sheet(r, np.stack([ring(half * k, d) for k, d in q], 1), True, 'front', out), piece='lamp', part='headlamp') for r, q in (((role, face),) if role != 'light_inner' else (('light_high', face[:2]), (role, face[1:])))]
    mouth = [(1.30, .0125), (1.24, .0135), (1.02, -.001)]; L.append(dict(sheet('silver', np.stack([ring(half * k, d) for k, d in mouth], 1), True, 'front', lambda P: look - (P - c) * 25), piece='lamp', part='headlamp')); L.append(dict(sheet('dark', np.stack([ring(half * 1.30, .0125), ring(half * 1.34, -.03)], 1), True, 'front', lambda P: P - c), piece='lamp', part='headlamp'))
    return L


# ---- fittings
def mirror(S, level):
    """a shell with flat faces and round edges, broad at the car and lower at its outer end, black below, on a flat black foot"""
    at, (L, h, w), (x, y, long) = np.array(MIRROR['at']), MIRROR['size'], MIRROR['foot']; m, n = ((5, 14), (3, 10), (3, 8))[level]; s = np.sin(np.linspace(0, np.pi / 2, m)); t = np.arange(n + 1) * 2 * np.pi / n; sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; name = 'doorF'
    def ring(s, grow=1.):
        k = (1 - s ** 2.7) ** .55 * grow; a, b = sgn(np.sin(t), .62), sgn(np.cos(t), .60)
        return np.stack([at[0] - L * s + .030 * b * (1 - s) + .008 * a * (1 - s), at[1] + h * k * a * (1 - .20 * b) - .012 * b * k - .012 * s, at[2] + w * k * b - .022 * s], -1)
    G = np.stack([ring(v) for v in s], 1); mid = at - [L * .35, 0, 0]; up = sgn(np.sin(t), .62); low = np.nonzero(up <= -.62)[0]; order = np.r_[low[-1]:n + 1, 1:low[0] + 1]; out = lambda P: P - mid; back = lambda P: np.tile([1., 0, 0], (len(P), 1))
    parts = [bits.sheet('paint', G[order], name=name, out=out), bits.sheet('gloss', G[low[0]:low[-1] + 1], name=name, out=out)]; lip = np.stack([ring(0), ring(0, .95) + [-.001, 0, 0], ring(.05, .92)], 1); parts.append(bits.sheet('gloss', lip, name=name, out=lambda P: back(P) + (mid - P) * 3)); face = ring(.045, .925); c = face[:-1].mean(0); parts.append(bits.sheet('mirror', np.stack([face, np.tile(c, (n + 1, 1))], 1), name=name, out=back))
    X, N = S.body.at(S.body.uv(bits.lift(S, np.array([[x, y]])))); X, N = X[0], N[0]; end = at + [-L * .40, -h * .80, -w * .35]; k = np.linspace(0, 1, (4, 2, 2)[level])[:, None]; go = (X - N * .016) * (1 - k) + end * k
    parts.append(bits.tube('gloss', go, [1, 0, 0], unit(np.cross(end - X, [1., 0, 0])), long + (.052 - long) * k[:, 0] ** .7, np.interp(k[:, 0], [0, 1], [.024, .018]), .6, (8, 6, 6)[level], name)); return parts


def disc(K, chart, view, at, radius, name, role, by, region, part='badge'):
    """a flat round patch on the skin in the middle of the car: its left half"""
    t = np.linspace(-np.pi / 2, np.pi / 2, 9); a = np.array(at) if name == 'hood' else np.array(at)[::-1]
    q = np.stack([a[0] + radius * np.sin(t), radius * np.cos(t)], 1) if name == 'hood' else np.stack([radius * np.cos(t), a[0] + radius * np.sin(t)], 1); g = Polygon(view(np.maximum(q, [-9, 1e-4] if name == 'hood' else [1e-4, -9]))).buffer(0) & region; k = len(K.parts); K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=by, follow=False, name=name); K.parts[k:] = [dict(p, part=part) for p in K.parts[k:]]


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += frame(S, R, level) + bars(S, R, level) + net(S, R['net'], level, skip=R['strut'].buffer(.004)) + net(S, R['net_F'], level, deep=.028); two += [p for role, at, half in LENS for p in lens(S, role, at, half, level)]; two += of('mirror', mirror(S, level))
    K = Sheets(S, .5, 0, 1, 0, 2e-4, .004)
    if level < 2:
        disc(K, 'body', V['top'], BADGE['hood'], .041, 'hood', 'chrome', -.0015, B['hood']); disc(K, 'body', V['top'], BADGE['hood'], .036, 'hood', 'gloss', -.0025, B['hood']); disc(K, 'ring', V['back'], BADGE['lid'], .041, 'lid', 'chrome', -.0015, R['lid']); disc(K, 'ring', V['back'], BADGE['lid'], .036, 'lid', 'gloss', -.0025, R['lid'])
    t = np.linspace(0, 2 * np.pi, 17)[:-1] if level == 0 else np.linspace(0, 2 * np.pi, 9)[:-1]; k = len(K.parts)
    if level < 2: K.cut('void', 'ring', Polygon(V['back'](np.stack([PIPE['at'][2] + .066 * np.cos(t), PIPE['at'][1] + .066 * np.sin(t)], 1))).buffer(0) & R['apron'], gap=0, edge=0, skirt=0, corner=0, depth=-.0015 if level == 0 else -.004, follow=False, name='rear')  # the hollow round the pipe
    for x in ((2.803, 2.820),): P, N = S.body.at(V['top'](np.array([[a, z] for a in x for z in (.002, .10, .20)]))); P, N = P - N * .012, N.copy(); P[[0, 3], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, N[0]), name='back', piece='lamp', part='stop'))  # the third brake lamp, behind the upper edge of the rear glass
    two += K.parts; front = bits.plate(PLATE['F'], True, name='front', deep=.040); rear = [dict(p, piece='plate') for p in bits.plate(PLATE['R'], False, name='lid', deep=.014)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    x, y, z = PIPE['at']; r = PIPE['radius']; n = (14, 9, 6)[level]; shift = lambda p: dict(p, P=p['P'] + [x, y, z], part='exhaust')
    if level < 2:
        tip = [(-.19, r), (-.003, r), (0, r - .003), (-.006, r - .012), (-.075, r - .012)] if level == 0 else [(-.12, r), (0, r - .002)]; T = np.array(tip); two += [shift(turned('alloy', T[:2, 0], T[:2, 1], n, lambda q: q * [0, 1, 1] + [1e-3, 0, 0], 'rear')), *([shift(turned('bright', T[1:3, 0], T[1:3, 1], n, lambda q: q * [0, .3, .3] + [1, 0, 0], 'rear'))] if level == 0 else []), shift(turned('void', [-.002, -.002] if level else [-.060, -.060], [.0002, r - .002], n, lambda q: np.array([1., 0, 0]), 'rear'))]
        if level == 0: two.append(shift(turned('void', T[2:, 0], T[2:, 1], n, lambda q: -q * [0, 1, 1] + [1e-3, 0, 0], 'rear')))
        two += [dict(p, part='handle') for h in 'FR' for p in bits.handle(S, *GRIP[h], 'door' + h, fine, .205, 'paint')]; one += [dict(p, part='fin') for p in bits.fin(S, 2.56, fine=fine, long=.150, tall=.048, half=.028)] + ([dict(p, part='wiper') for p in wipers(S, fine)] if level == 0 else [])
    if level == 0: K = Sheets(S, .2, 0, 1, 0, .0006, .002); g = Polygon(V['flank'](dense(FLAP))).buffer(0).buffer(-.030).buffer(.030, quad_segs=5).simplify(.0008); K.ribbon('gloss', 'body', np.array(g.exterior.coords), .0036, -.0026, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if p.get('right')]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .2, .389, .515, .620, .70], [.600, .607, .628, .660, .706, .775]) + d * .80; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.56, -.015), (.20, .025)], [(.53, .020), (-.06, .034)], fine=fine, high=.008) + bits.wiper(screen, [(.02, -.015), (-.32, .022)], [(-.10, .014), (-.56, .026)], fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """five double arms, each with a bright face along its outer edge; the rest is dark"""
    A = np.array([(*q[:3], q[3] if q[3] is not None else 0) for q in ARMS]); x = s['face'] + A[:, 3]; x[-1] = s['width'] / 2 - .016; pick = slice(None) if level == 0 else [0, 2, 3]; A, x = A[pick], x[pick]; k = len(A); out = lambda P: np.tile([1., 0, 0], (len(P), 1)); L = []
    for i in range(5):
        a = 2 * np.pi * i / 5; mid, across = np.array([0, np.cos(a), np.sin(a)]), np.array([0, -np.sin(a), np.cos(a)])
        for f in (-1, 1):
            at = lambda u, back=0.: np.c_[x - back, np.zeros((k, 2))] + mid * A[:, :1] + across * (A[:, 1] * f + A[:, 2] * u)[:, None]
            if level: L.append(sheet('cutface', np.stack([at(-1), at(1)], 1), name='arm', out=out)); continue
            w = np.clip(.0215 / A[:, 2], 0, 1.4)[:, None]; edge = lambda k, back=0.: np.c_[x - back, np.zeros((len(x), 2))] + mid * A[:, :1] + across * ((A[:, 1] + A[:, 2]) * f - f * A[:, 2] * (w[:, 0] if k else 0))[:, None]  # the bright face: a narrow band along the outer edge; from it the arm falls off towards the middle of the pair
            L += [sheet('cutface', np.stack([edge(0), edge(1)], 1), name='arm', out=out), sheet('alloy', np.stack([edge(1), at(-f, .013)], 1), name='arm', out=out)]
            for u in (-1, 1): L.append(sheet('alloy', np.stack([at(u) if u == f else at(u, .013), at(u * .80, .046)], 1), name='arm', out=lambda P, u=u: np.tile(across * u, (len(P), 1))))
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
    if fine: return L + [turned('gloss', [f - .016, f - .0185], [.0002, .030], 10, out, 'cap'), turned('alloy', [f - .0185, f - .022, f - .060], [.030, r, r + .004], 10, out, 'hub')] + [turned('iron', [.030, .030, .012], [.060, s['disc'] - .002, s['disc']], 16, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')] + [turned('liner', [.002, .002], [s['disc'] - .004, s['rim'] - .024], 16, lambda q: np.array([1., 0, 0]), 'back')]
    return L + [turned('alloy', [f - .017, f - .022], [.0002, r], 8, out, 'hub'), turned('liner', [.02, .02], [.0002, s['rim'] - .02], 12, lambda q: np.array([1., 0, 0]), 'back')]


# ---- below and inside
PAN = [-.75, -.45, 0, 2.40, 2.80, 3.20, 3.70], [.210, .185, .165, .165, .195, .245, .270]  # how high the pan lies along the car (x, y)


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
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = unary_union([R['lid'], R['tail_lid']]).buffer(1e-4)
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in (lambda o: getattr(o, 'geoms', [o]))(g.boundary - rest[chart].buffer(2e-3))])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .065), ('body', B['lid'], 'lid', .022, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the lid: a painted edge, and a mat of felt within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, g & edge, depth=d, name=name, **plain); K.cut('felt', chart, (g - edge).simplify(fine), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.016, cap_style='flat') for q in ([(-.50, .20), (.36, .16)], [(-.42, .52), (.34, .50)], [(-.12, .002), (-.12, .66)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it: at the nose it would leave a gap
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.006 + .094 * smooth((nose_.query(P)[0] - .02) / .30))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps and of the grille lie right below it
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['lid']), ('ring', whole_lid)): own = g.boundary - rest[chart].buffer(2e-3); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    low = [(2.72, .455), (3.27, .455), (3.36, .62), (3.62, .62), (3.80, .47)]; high = [(3.02, .455), (3.27, .455), (3.34, .60), (3.55, .60), (3.71, .47)]; y0, y1 = .47, .975  # the boot from above (x, z): narrow between the wheels, wide behind them; its foot and its upper edge
    for (a, b), (c, d) in zip(zip(low, low[1:]), zip(high, high[1:])):
        for k in (1, -1): quad([(a[0], y0, a[1] * k), (b[0], y0, b[1] * k), (d[0], y1, d[1] * k), (c[0], y1, c[1] * k)], (b[1] - a[1], 0, (a[0] - b[0]) * k))
        quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y0, -b[1]), (a[0], y0, -a[1])], (0, 1, 0))
    for k in (1, -1): quad([(3.02, y1, .455 * k), (3.27, y1, .455 * k), (3.34, y1, .60 * k), (3.02, y1 + .01, .62 * k)], (0, 1, 0))
    quad([(low[0][0], y0, .455), (low[0][0], y0, -.455), (high[0][0], y1, -.455), (high[0][0], y1, .455)], (1, 0, 0)); quad([(3.80, y0, .47), (3.80, y0, -.47), (3.80, .635, -.47), (3.80, .635, .47)], (-1, 0, 0)); quad([(.76, .20, .84), (.76, .20, -.84), (.70, .60, -.84), (.70, .60, .84)], (1, .08, 0)); quad([(.70, .60, .84), (.70, .60, -.84), (.70, .92, -.74), (.70, .92, .74)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the towers of the front axle with their struts, tank, boxes and the panel over the grille. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.036: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by  # as high as there is room for below the lining of the hood
    n, m = (8, 4) if level == 0 else (6, 3); L = [box(r, (x, under_(x + (a if x > 0 else -a) * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', .12, .02, .27, .045, .19), ('cover', -.40, .34, .12, .036, .15), ('tank', -.30, -.46, .09, .036, .10), ('ridge', .33, -.52, .10, .032, .10), ('ridge', .36, .52, .07, .032, .09))[:1 if level else None]]
    if level: return L
    t = np.arange(10) * 2 * np.pi / 10
    for k in (1, -1):
        c = np.array([.02, under_(.02, .62) - .004, .53 * k]); ring = lambda r, y: c + np.stack([r * np.cos(t), np.full(10, y), r * np.sin(t)], 1); L += [sheet('ridge', np.stack([ring(.095, -.06), ring(.085, -.004)], 1), True, 'tray', lambda P: P - c), sheet('steel', np.stack([ring(.085, -.004), ring(.030, .004), ring(.0002, .004)], 1), True, 'tray', lambda P: np.tile([0, 1., 0], (len(P), 1)))]
        a, b = c + [.05, .002, -.05 * k], np.array([.47, under_(.47, .20) - .002, .20 * k]); side = unit(np.cross(b - a, [0, 1., 0])) * .017; L.append(sheet('steel', np.stack([np.stack([p - side - [0, .02, 0], p - side, p + side, p + side - [0, .02, 0]]) for p in (a, b)], 0), name='tray', out=lambda P: P - (a + b) / 2 + [0, .03, 0]))
    z = np.linspace(-.46, .46, 7); y = np.array([under_(-.56, v, .030) for v in z]); L.append(sheet('ridge', np.stack([np.c_[np.full(7, x) + .10 * np.abs(z) ** 2, y - d, z] for x, d in ((-.60, .012), (-.58, 0), (-.50, 0), (-.49, .03))], 1), name='tray', out=lambda P: np.tile([0, 1., 0], (len(P), 1)))); return L


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, a bright line in it, the arm rest, the pocket
    'F': [('interior', .060, [(.80, .845), (1.71, .885), (1.74, .955), (.84, .918)]), ('field', .050, [(.82, .665), (1.69, .690), (1.71, .872), (.80, .832)]), ('silver', .056, [(.84, .800), (1.70, .838), (1.70, .850), (.84, .813)]), ('interior', .100, [(1.00, .590), (1.68, .640), (1.69, .712), (1.28, .695), (1.00, .655)]), ('interior', .075, [(1.04, .320), (1.66, .335), (1.63, .465), (1.10, .455)]), ('ridge', .052, [(.84, .36), (.97, .36), (.97, .50), (.84, .50)])],
    'R': [('interior', .060, [(1.84, .895), (2.66, .925), (2.72, .985), (1.86, .960)]), ('field', .050, [(1.83, .705), (2.44, .725), (2.60, .905), (1.84, .882)]), ('silver', .056, [(1.85, .848), (2.56, .871), (2.57, .883), (1.85, .860)]), ('interior', .100, [(1.86, .630), (2.38, .665), (2.44, .735), (2.10, .725), (1.86, .692)]), ('interior', .075, [(1.84, .345), (2.16, .360), (2.24, .470), (1.84, .455)])]}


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
CABIN = dict(seats=[(1.50, .520, .370, .235), (1.50, .520, -.370, .235)], bench=(2.36, .545, .465), dash=[(.66, .905), (.86, .955), (1.00, .925), (1.02, .78), (.92, .60), (.78, .45)], wheel=(1.085, .880, .370, .182, .42), floor=(.76, 2.75, .27, .64), console=1.42, rests=.30)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .54, z), floor=.27, feet=((f, .345, z + .09), (f, .345, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.50, .37, .93), ('passenger', 'right', 'FR', 1.50, -.37, .98), ('rear_left', 'left', 'RL', 2.32, .36, 1.80), ('rear_right', 'right', 'RR', 2.32, -.36, 1.80))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    face([(.60, .905, .74), (.60, .905, -.74), (1.20, .905, -.82), (2.60, .945, -.82), (3.46, 1., -.66), (3.46, 1., .66), (2.60, .945, .82), (1.20, .905, .82)], (0, 1, 0))
    for x0, x1, y, z, w, k in ((1.70, 1.80, 1.17, .37, .20, .13), (1.70, 1.80, 1.17, -.37, .20, .13), (2.66, 2.76, 1.10, 0, .58, .50)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, .90, z + w), (x0, .90, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, .90, z + w), (x1 + .02, .90, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); u0, u1 = .70, 3.45; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .036), ('back', .040))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest(B['side'] & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035)] + [('body', rest(B[n], clear[n]), 'cabin', 'interior', .035) for n in clear] + [('body', rest(B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(2.74, .965, .66), (2.74, .965, -.66), (3.455, 1.003, -.62), (3.455, 1.003, .62)], (0, 1, 0))  # the shelf behind the back seat
    plane([(.50, .885, .78), (.50, .885, -.78), (.72, .905, -.74), (.72, .905, .74)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    x0, x1, y, wide = CABIN['floor']; x0, x1 = x0 - .06, 2.42; plane([(x0, y, wide), (x1, y, wide), (x1, y + .07, .822), (x0, y + .07, .822)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.42, .27, .822), (2.44, .55, .875), (2.60, .735, .880), (2.86, .765, .880), (3.40, .765, .840)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .46), (*c[:2], .46), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
