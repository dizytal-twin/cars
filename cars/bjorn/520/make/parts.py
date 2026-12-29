"""What is not cut from the skin: the bars of the grille, the bright lines, mirrors, handles, plates, wheels, the wheel houses and the pan, what an open door shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, TYRE, strokes
import bits
import panels
import wheels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest
from lines import flow, sides
from panels import ARCH, GRIP
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = {h: dict(radius=RADIUS, width=TYRE[h], rim=.2340, face=.098, hub=.052, disc=.158 if h == 'F' else .150) for h in 'FR'}  # 18 inch
# one of the five groups of a wheel, seen from outside with the group upwards (to the right, up from the axle): two spokes that leave the hub close together, spread, and after a knee run on side by side to the rim. The other is its mirror
BAR = [(.0150, .048, .0084), (.0290, .096, .0080), (.0398, .140, .0090), (.0470, .2215, .0122)]  # middle of the bar and half its width
PLATE = dict(F=(-.868, .4415), R=(4.024, .770))  # x and y of the middle of their faces
MIRROR = dict(at=(1.075, 1.052, .954), size=(.190, .078, .106), foot=(.975, .968, .050))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there
BADGE = dict(hood=(-.706, 0.), lid=(4.03, .937))  # where the maker's badge sits: only a plain disc (x, z on the hood; x, y on the lid)
PITCH, RIB = .0430, .0062  # the upright ribs of the grille: how far apart, half as wide as each is
MESH = (.0600, .0230, .0018)  # the combs in the lower openings: how long one is with its neighbour, how far apart the threads, half as thick as the thread


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.50), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2))))


def few(q, fine):
    """a closed line in space with fewer points"""
    n = len(q); half = n // 2; a = panels.picked(q[:half + 1], fine); b = panels.picked(np.vstack([q[half:], q[:1]]), fine); return [*a[:-1], *[half + i for i in b[:-1]]]


# ---- in front
def rod(S, chart, q, rows, role, name, level, part, cap=True):
    """a bright line that stands out of the skin: a rounded band along places q on a chart. rows for each level: (how far beside the line, how far out)"""
    c = getattr(S, chart); at = panels.picked(c.at(q)[0], (.0018, .008, .014)[level]); at = sorted({*at, *([] if level else np.linspace(0, len(q) - 1, 9).round().astype(int).tolist())}); q = q[at]; d = unit(np.gradient(q, axis=0)); side = np.stack([-d[:, 1], d[:, 0]], 1); G = []
    if len(q) > 2: e = unit(np.diff(q, axis=0)); w = 1 / np.maximum((d[1:-1] * e[1:]).sum(1), .75); side[1:-1] *= w[:, None]
    for by, high in rows[level]:
        P, N = c.at(q + side * by); h = np.full(len(q), high)
        if cap: h[[0, -1]] = np.minimum(h[[0, -1]], .0006)
        G.append(P + N * h[:, None])
    G = np.stack(G, 1); N = c.at(q)[1]; return [dict(sheet(role, G, False, name, lambda P: np.repeat(N, len(rows[level]), 0)), part=part)]


def flat_middle(L, near=.004): return [dict(p, P=np.where((np.arange(3) == 2) & (np.abs(p['P']) < near), 0, p['P'])) for p in L]


def loops(S, R):
    """the outer edge of the frame of a grille and the edge of its opening as places on the band that belong together: seen from the middle of the opening they lie in the same direction"""
    a, b = (np.array(R[k].exterior.coords)[:-1] for k in ('kidney', 'open')); m = np.array(R['open'].centroid.coords[0]) ; t = np.linspace(0, 2 * np.pi, 361)[:-1]; far = np.stack([np.cos(t), np.sin(t)], 1) * 2
    def hit(g): return np.array([max(((np.array(c)[:2] for q in (lambda o: getattr(o, 'geoms', [o]))(g.exterior.intersection(LineString([m, m + d]))) for c in q.coords)), key=lambda c: -np.linalg.norm(c - m)) for d in far])
    return hit(R['kidney']), hit(R['open'])


def frame(S, R, level):
    """the chrome round each grille: broad and rounded, one closed band that dives into the opening"""
    c = S.ring; a, b = loops(S, R); A = c.at(a)[0]; tol = (.0014, .005, .012)[level]; q = np.concatenate([A, c.at(b)[0]], 1); at = panels.picked(np.vstack([q, q[:1]]), tol)[:-1]; a, b = a[at], b[at]; G, H = [], []
    for t, high in ([(-.02, -.002), (.12, .0072), (.50, .0100), (.86, .0062), (1.01, -.016)], [(0, .001), (.40, .0100), (1., .001)], [(0, .012), (1., .012)])[level]: P, N = c.at(a + (b - a) * t); G.append(P + N * high); H.append(N)
    P0, P1 = c.at(a)[0], c.at(b)[0]; across_ = unit(P1 - P0); G = np.stack(G, 1); lean = ([-.9, -.60, 0, .70, 1.6], [-.6, 0, .6], [0, 0])[level]; N = np.stack([unit(H[i] + across_ * k) for i, k in enumerate(lean)], 1); n = G.shape[1]; m = len(G); F = np.array([f for i in range(m) for k in range(n - 1) for f in ((i * n + k, (i + 1) % m * n + k, (i + 1) % m * n + k + 1), (i * n + k, (i + 1) % m * n + k + 1, i * n + k + 1))]); P = G.reshape(-1, 3); N = N.reshape(-1, 3); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); F = np.where(((f * N[F[:, 0]]).sum(1) < 0)[:, None], F[:, ::-1], F)
    return [dict(role='chrome', P=P, N=N, F=F, name='front', part='grille')]


def lines(S, R, level):
    """what else is bright outside: the ends of the exhaust and the edge under the reflectors"""
    c = S.ring; out = []; band = lambda w, h: ([(-w, -.004), (-w * .6, h), (w * .6, h), (w, -.006)], [(-w, 0), (0, h * 1.4), (w, 0)], [(-w, .006), (w, .006)])
    if level < 2: q = sides(c.uv(np.array(panels.PIPE[0], float)), panels.PIPE[1], closed=True); q = np.vstack([q, q[:1]]); out += rod(S, 'ring', q, band(.0058, .0065), 'chrome', 'rear', level, 'pipes', cap=False)
    return out


def comb(S, g, deep, level):
    """what fills the openings below: rows of flat six-sided combs, drawn by the threads between the rows; each second row is shifted by half"""
    c = S.ring; x0, y0, x1, y1 = g.bounds; long, high, thin = MESH; out = []; rows = int((y1 - y0) / high) + 2
    for r in range(rows):  # each thread is a flat wave; the next one is shifted by half a wave, so that the two nearly touch where they come together
        x = np.arange(np.floor(x0 / long) * long, x1 + long, long / 2); q = np.array([(a + long * (.09 if e else -.09), y0 + r * high + (.44 if (k + r) % 2 else -.44) * high) for k, a in enumerate(x) for e in (0, 1)])
        for l in (lambda o: getattr(o, 'geoms', [o]))(LineString(q) & g):
            if l.geom_type != 'LineString' or l.length < .02: continue
            q_ = np.array(l.coords); e = np.array([0, thin]); P, N = c.at(np.concatenate([q_ - e, q_ + e])); m = len(q_); G = np.stack([(P - N * deep)[:m], (P - N * deep)[m:]], 1); out.append(dict(sheet('slat', G, name='front', out=lambda X, v=N[:m]: np.repeat(v, 2, 0) + [0, .5, 0]), part='intake_net'))
    return out


def bars(S, R, level):
    """the upright ribs of the grilles, each broad one with a narrow one deeper beside it; the combs in the openings below and the flat cover in the middle of the lower one"""
    c = S.ring; front = views(S)['front']; out = []
    if level == 2: return out
    room = R['open'].buffer(.012)
    for k, z in enumerate(np.arange(.0265 + PITCH * .42, .47, PITCH / 2)):
        if k % 2 and level: continue
        t = np.linspace(.50, .76, 80); q = front(np.stack([np.full(80, z), t], 1)); q = q[[room.contains(Point(p)) for p in q]]
        if len(q) < 6: continue
        q = q[np.linspace(0, len(q) - 1, 4 if level == 0 and not k % 2 else 3 - level).round().astype(int)]; P, N = c.at(q); deep, wide = ((.010, RIB), (.024, RIB * .55))[k % 2]; face = P - N * deep; s = np.array([0, 0, 1.]) * wide; out.append(sheet('slat', np.stack([face - s, face + s], 1), name='front', out=lambda P: np.tile([-1., 0, 0], (len(P), 1))))
        for w in (-1, 1) if level == 0 and not k % 2 else (): out.append(sheet('slat', np.stack([face + s * w, face + s * w * .5 + [.040, 0, 0]], 1), name='front', out=lambda P, w=w: np.tile([-.3, 0, w], (len(P), 1))))
    out = [dict(p, part='grille') for p in out]
    if level == 0:
        cover_ = Polygon(front(np.array([(.0005, .295), (.080, .295), (.092, .310), (.092, .392), (.0005, .392)]))).buffer(0); out += comb(S, R['net'].buffer(.001) - cover_, .010, level) + comb(S, R['hole'].buffer(.001) - R['beam'].buffer(.006), .014, level)
        q = front(np.array([(.0005, .288), (.088, .288), (.088, .394), (.0005, .394)])); P, N = c.at(q); P = P - N * .006; P[[0, 3], 2] = 0; out.append(dict(role='gloss', P=P, N=N, F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), P, [-1, 0, 0]), name='front', part='intake_net'))
    return out


def disc(K, chart, view, at, radius, name, role, by, region, part='badge'):
    """a flat round patch on the skin in the middle of the car: its left half"""
    t = np.linspace(-np.pi / 2, np.pi / 2, 9); a = np.array(at) if name == 'hood' else np.array(at)[::-1]
    q = np.stack([a[0] + radius * np.sin(t), radius * np.cos(t)], 1) if name == 'hood' else np.stack([radius * np.cos(t), a[0] + radius * np.sin(t)], 1); g = Polygon(view(np.maximum(q, [-9, 1e-4] if name == 'hood' else [1e-4, -9]))).buffer(0) & region; k = len(K.parts); K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=by, follow=False, name=name); K.parts[k:] = [dict(p, part=part) for p in K.parts[k:]]


# ---- fittings
def grip(S, x, y, tilt, name, level, length=.224):
    """a handle: a broad flat bar that springs from the skin at both ends and stands free over its bowl, with a bright line along its lower half"""
    k, n = ((9, 10), (5, 6))[level]; s = np.sin(np.linspace(-np.pi / 2, np.pi / 2, k)); u = s * length / 2; q = S.body.uv(bits.lift(S, np.stack([x + u, y + u * tilt], 1))); X, N = S.body.at(q); out = unit(N.mean(0) * [0, 0, 1]); mid = np.stack([np.interp(s, [-1, 1], [X[0, i], X[-1, i]]) for i in range(3)], 1); off = .022 * (1 - np.abs(s) ** 4) - .004; up = unit(np.cross(out, unit(mid[-1] - mid[0]))); up *= np.sign(up[1]); end = (1 - np.abs(s) ** 6) ** .5; shut = np.where(np.abs(s) > .999, .01, 1.)  # both ends run to a point inside the skin: no open tube
    L = [bits.tube('paint', mid + out * off[:, None], up, out, .0170 * (1 - .15 * s) * (.35 + .65 * end) * shut, .0085 * (.2 + .8 * end) * shut, .7, n, name)]
    if level == 0: L.append(bits.tube('chrome', mid + out * (off + .0050)[:, None] - up * .0085, up, out, .0040 * (.2 + .8 * end) * shut, .0046 * (.2 + .8 * end) * shut, .8, 6, name))
    return L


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


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += frame(S, R, level) + bars(S, R, level) + lines(S, R, level); two += of('mirror', mirror(S, level))
    K = Sheets(S, .5, 0, 1, 0, 2e-4, .004)
    for at, n, chart, see, g in ((BADGE['hood'], 'hood', 'body', 'top', B['hood']), (BADGE['lid'], 'lid', 'ring', 'back', R['lid'])) if level < 2 else (): disc(K, chart, V[see], at, .041, n, 'chrome', -.0015 - .004 * level, g); disc(K, chart, V[see], at, .0355, n, 'gloss', -.0026 - .006 * level, g)
    two += K.parts
    P, N = S.body.at(V['top'](np.array([[a, z] for a in (2.932, 2.948) for z in (.002, .10, .20)]))); P, N = P - N * .012, N.copy(); P[[0, 3], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, N[0]), name='back', piece='lamp', part='stop'))  # the third brake lamp, behind the upper edge of the rear glass
    front = bits.plate(PLATE['F'], True, name='front', deep=.036); rear = [dict(p, piece='plate') for p in bits.plate(PLATE['R'], False, name='lid', deep=.034)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        two += [dict(p, part='handle') for h in 'FR' for p in grip(S, *GRIP[h], 'door' + h, level)]; one += [dict(p, part='fin') for p in bits.fin(S, 2.640, fine=fine, long=.165, tall=.056, half=.030)] + ([dict(p, part='wiper') for p in wipers(S, fine)] if level == 0 else [])
    if level == 0: K = Sheets(S, .2, 0, 1, 0, .0006, .002); g = Polygon(V['flank'](np.array(panels.FLAP))).buffer(0).buffer(-.030).buffer(.030, quad_segs=5).simplify(.0008); K.ribbon('gap', 'body', np.array(g.exterior.coords), .0042, -.0010, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if p.get('right')]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .2, .4, .5, .62, .70], [.552, .560, .592, .615, .645, .672]) + d * .87; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.56, -.015), (.20, .025)], [(.53, .020), (-.06, .034)], fine=fine, high=.008) + bits.wiper(screen, [(.02, -.015), (-.32, .022)], [(-.10, .014), (-.56, .026)], fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """five groups of spokes. The bright faces are cut flat; the dark ones lie behind them"""
    r0, r1 = .050, .222; L = []; depth = lambda r: s['face'] - .018 + (s['width'] / 2 - .0145 - s['face'] + .018) * smooth((np.asarray(r) - r0) / (r1 - r0) * .9 + .1); ahead = lambda P: np.tile([1., 0, 0], (len(P), 1))
    for i in range(5):
        a = 2 * np.pi * i / 5; up, right = np.array([0, np.cos(a), np.sin(a)]), np.array([0, np.sin(a), -np.cos(a)]); at = lambda q, back=0.: np.c_[depth(np.hypot(*np.asarray(q).T)) - back, np.zeros((len(q), 2))] + right * np.asarray(q)[:, :1] + up * np.asarray(q)[:, 1:]
        for m in (-1, 1):
            q = np.array(BAR) * [m, 1, 1]; q, wide = q[:, :2], q[:, 2]; d = unit(np.gradient(q, axis=0)); n = np.stack([d[:, 1], -d[:, 0]], 1); e = {k: q + n * wide[:, None] * k for k in (-1, 1)}; L.append(sheet('cutface', np.stack([at(e[-1]), at(e[1])], 1), name='arm', out=ahead))
            for k in (-1, 1) if not level else (): flat = (right * n[:, :1] + up * n[:, 1:]) * k; L.append(sheet('alloy', np.stack([at(e[k]), at(e[k] + n * k * .0045, .050)], 1), name='arm', out=lambda P, v=flat: np.repeat(v, 2, 0) + [.25, 0, 0]))
        if level: continue
        b = np.pi / 5; hole = (right * np.sin(b) + up * np.cos(b)) * .056; t = np.arange(8) * np.pi / 4; x = lambda v: np.array([v, 0, 0]); disc = lambda r, n_: hole + right * np.cos(t[::8 // n_])[:, None] * r + up * np.sin(t[::8 // n_])[:, None] * r
        L.append(dict(role='alloy', P=disc(.019, 8) + x(depth(.056) - .006), N=np.tile([1., 0, 0], (8, 1)), F=turn_to(np.array([[0, k, k + 1] for k in range(1, 7)]), disc(.019, 8), [1., 0, 0]), name='arm')); L.append(dict(role='void', P=disc(.0125, 8) + x(depth(.056) - .0045), N=np.tile([1., 0, 0], (8, 1)), F=turn_to(np.array([[0, k, k + 1] for k in range(1, 7)]), disc(.0125, 8), [1., 0, 0]), name='arm')); L.append(dict(role='iron', P=disc(.007, 4) + x(depth(.056) - .003), N=np.tile([1., 0, 0], (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), disc(.007, 4), [1., 0, 0]), name='arm'))  # an ear of the hub with the hollow of a wheel nut and the nut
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
    if fine: return L + [turned('gloss', [f - .012, f - .0185], [.0002, .030], 14, out, 'cap'), turned('alloy', [f - .0185, f - .0205, f - .060], [.030, r + .010, r + .014], 14, out, 'hub')] + [turned('iron', [.030, .030, .012], [.060, s['disc'] - .002, s['disc']], 16, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')] + [turned('liner', [.002, .002], [s['disc'] - .004, s['rim'] - .024], 16, lambda q: np.array([1., 0, 0]), 'back')]
    return L + [turned('alloy', [f - .017, f - .022], [.0002, r], 8, out, 'hub'), turned('liner', [.02, .02], [.0002, s['rim'] - .02], 12, lambda q: np.array([1., 0, 0]), 'back')]


# ---- below and inside
PAN = [-.80, -.45, 0, 2.48, 2.93, 3.33, 3.63, 4.0], [.200, .190, .180, .181, .200, .235, .255, .275]  # how high the pan lies along the car (x, y)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); inner = .47; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        t = np.linspace(-.40, np.pi + .40, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - ARCH; q = HUB[h] + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[HUB[h] + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .55)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .004); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def sound(g, least=.003, by=.004):
    """without shreds, and without holes too small to cut"""
    return unary_union([Polygon(q.exterior, [h for h in q.interiors if Polygon(h).area > least]) for q in parts_of(g.buffer(-by, join_style='mitre').buffer(by, join_style='mitre') & g) if q.area > least])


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
    doors = [biggest(B[k] - B['wheels'].buffer(.018)) for k in ('doorF', 'doorR')]  # where a door reaches the opening for the wheel its frame stays behind the house of the wheel
    for F in doors: F = F.simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame')
    for F, name in zip(doors, ('doorF', 'doorR')):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(.004).buffer(-.002, join_style='mitre'), .006, .036, name)
        if level == 0: F = F.simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.050, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = unary_union([R[k] for k in ('lid', 'tail_lid')]).buffer(1e-4)
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in (lambda o: getattr(o, 'geoms', [o]))(g.boundary - rest[chart].buffer(2e-3))])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .065), ('body', B['lid'], 'lid', .022, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the lid: a painted edge, and a mat of felt within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, sound(g & edge), depth=d, name=name, **plain); K.cut('felt', chart, sound((g - edge).simplify(fine)), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.016, cap_style='flat') for q in ([(-.55, .20), (.32, .16)], [(-.42, .46), (.32, .50)], [(-.14, .002), (-.14, .60)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it: at the nose it would leave a gap
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.006 + .094 * smooth((nose_.query(P)[0] - .02) / .30))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps and of the grille lie right below it
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['lid']), ('ring', whole_lid)): own = g.boundary - rest[chart].buffer(2e-3); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    low = [(2.89, .455), (3.41, .455), (3.50, .62), (3.76, .62), (3.92, .47)]; high = [(3.17, .455), (3.41, .455), (3.48, .60), (3.69, .59), (3.83, .47)]; y0, y1 = .47, .985  # the boot from above (x, z): narrow between the wheels, wide behind them; its foot and its upper edge
    for (a, b), (c, d) in zip(zip(low, low[1:]), zip(high, high[1:])):
        for k in (1, -1): quad([(a[0], y0, a[1] * k), (b[0], y0, b[1] * k), (d[0], y1, d[1] * k), (c[0], y1, c[1] * k)], (b[1] - a[1], 0, (a[0] - b[0]) * k))
        quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y0, -b[1]), (a[0], y0, -a[1])], (0, 1, 0))
    for k in (1, -1): quad([(3.17, y1, .455 * k), (3.41, y1, .455 * k), (3.48, y1, .60 * k), (3.17, y1 + .01, .62 * k)], (0, 1, 0))
    quad([(low[0][0], y0, .455), (low[0][0], y0, -.455), (high[0][0], y1, -.455), (high[0][0], y1, .455)], (1, 0, 0)); quad([(3.92, y0, .47), (3.92, y0, -.47), (3.92, .60, -.47), (3.92, .60, .47)], (-1, 0, 0)); quad([(.72, .21, .80), (.72, .21, -.80), (.70, .60, -.80), (.70, .60, .80)], (1, .08, 0)); quad([(.70, .60, .80), (.70, .60, -.80), (.67, .91, -.72), (.67, .91, .72)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the towers of the front axle with their struts, tank, boxes and the panel over the grille. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.036: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by  # as high as there is room for below the lining of the hood
    n, m = (8, 4) if level == 0 else (6, 3); L = [box(r, (x, under_(x + (a if x > 0 else -a) * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', -.18, .02, .22, .045, .30), ('cover', -.42, .30, .12, .036, .14), ('tank', -.28, -.50, .08, .032, .08), ('ridge', -.10, .52, .10, .032, .09), ('ridge', .12, -.54, .07, .032, .08))[:1 if level else None]]
    if level: return L
    t = np.arange(10) * 2 * np.pi / 10
    for k in (1, -1):
        c = np.array([.05, under_(.05, .62) - .004, .56 * k]); ring = lambda r, y: c + np.stack([r * np.cos(t), np.full(10, y), r * np.sin(t)], 1); L += [sheet('ridge', np.stack([ring(.095, -.06), ring(.085, -.004)], 1), True, 'tray', lambda P: P - c), sheet('steel', np.stack([ring(.085, -.004), ring(.030, .004), ring(.0002, .004)], 1), True, 'tray', lambda P: np.tile([0, 1., 0], (len(P), 1)))]
        a, b = c + [.05, .002, -.05 * k], np.array([.22, under_(.22, .30) - .002, .24 * k]); side = unit(np.cross(b - a, [0, 1., 0])) * .017; L.append(sheet('steel', np.stack([np.stack([p - side - [0, .02, 0], p - side, p + side, p + side - [0, .02, 0]]) for p in (a, b)], 0), name='tray', out=lambda P: P - (a + b) / 2 + [0, .03, 0]))
    z = np.linspace(-.42, .42, 7); y = np.array([under_(-.70, v, .010) for v in z]); L.append(sheet('ridge', np.stack([np.c_[np.full(7, x) + .10 * np.abs(z) ** 2, y - d, z] for x, d in ((-.76, .030), (-.74, .010), (-.66, 0), (-.65, .03))], 1), name='tray', out=lambda P: np.tile([0, 1., 0], (len(P), 1)))); return L


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, a bright line in it, the arm rest, the pocket
    'F': [('interior', 0.06, [(0.763, 0.875), (1.723, 0.915), (1.754, 0.985), (0.805, 0.948)]), ('field', 0.05, [(0.784, 0.695), (1.702, 0.720), (1.723, 0.902), (0.763, 0.862)]), ('silver', 0.056, [(0.805, 0.830), (1.712, 0.868), (1.712, 0.880), (0.805, 0.843)]), ('interior', 0.1, [(0.974, 0.620), (1.691, 0.670), (1.702, 0.742), (1.269, 0.725), (0.974, 0.685)]), ('interior', 0.075, [(1.016, 0.350), (1.670, 0.365), (1.638, 0.495), (1.079, 0.485)]), ('ridge', 0.052, [(0.805, 0.390), (0.942, 0.390), (0.942, 0.530), (0.805, 0.530)])],
    'R': [('interior', 0.06, [(1.903, 0.925), (2.752, 0.955), (2.814, 1.015), (1.924, 0.990)]), ('field', 0.05, [(1.893, 0.735), (2.524, 0.755), (2.690, 0.935), (1.903, 0.912)]), ('silver', 0.056, [(1.914, 0.878), (2.648, 0.901), (2.659, 0.913), (1.914, 0.890)]), ('interior', 0.1, [(1.924, 0.660), (2.462, 0.695), (2.524, 0.765), (2.172, 0.755), (1.924, 0.722)]), ('interior', 0.075, [(1.903, 0.375), (2.234, 0.390), (2.317, 0.500), (1.903, 0.485)])]}


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    K = Sheets(S, .5, 0, 1, 0, (.004, .010)[level], .010); flank = views(S)['flank']; W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]).buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for h, L in DOORS.items():
        for role, deep, q in () if level else L:
            g = Polygon(flank(dense(q, .04))).buffer(0); g = biggest((g.buffer(-.012).buffer(.012, quad_segs=2) if role != 'silver' else g) & B['door' + h].buffer(-.022) - W).simplify((.0015, .006)[level])
            K.cut(role, 'body', g, depth=deep, name='door' + h, **plain)
            if role != 'silver' and not level: K.wall(role, 'body', g, .028, deep, 'door' + h)
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


# ---- what is seen through the windows
CABIN = dict(seats=[(1.55, .530, .375, .240), (1.55, .530, -.375, .240)], bench=(2.50, .555, .480), dash=[(.65, .945), (.87, 1.000), (1.03, .970), (1.06, .815), (.96, .635), (.81, .460)], wheel=(1.125, .905, .375, .185, .42), floor=(.81, 2.89, .27, .63), console=1.45, rests=.30)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .55, z), floor=.27, feet=((f, .345, z + .09), (f, .345, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.55, .375, .98), ('passenger', 'right', 'FR', 1.55, -.375, 1.03), ('rear_left', 'left', 'RL', 2.46, .37, 1.92), ('rear_right', 'right', 'RR', 2.46, -.37, 1.92))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    face([(.62, .930, .72), (.62, .930, -.72), (1.0, .945, -.77), (2.80, 1.0, -.76), (3.52, 1.045, -.60), (3.52, 1.045, .60), (2.80, 1.0, .76), (1.0, .945, .77)], (0, 1, 0))
    for x0, x1, y, z, w, k in ((1.75, 1.85, 1.20, .375, .20, .13), (1.75, 1.85, 1.20, -.375, .20, .13), (2.80, 2.90, 1.16, 0, .56, .48)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, .90, z + w), (x0, .90, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, .90, z + w), (x1 + .02, .90, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); u0, u1 = .70, 3.53; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .034), ('back', .036))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest(B['side'] & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035)] + [('body', rest(B[n], clear[n]), 'cabin', 'interior', .035) for n in clear] + [('body', rest(B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(2.83, .990, .755), (2.83, .990, -.755), (3.25, 1.018, -.735), (3.53, 1.045, -.655), (3.53, 1.045, .655), (3.25, 1.018, .735)], (0, 1, 0))  # the shelf behind the back seat
    plane([(.640, .945, .68), (.575, .955, .42), (.532, .965, .20), (.524, .967, 0), (.532, .965, -.20), (.575, .955, -.42), (.640, .945, -.68), (.72, .950, -.72), (.72, .950, .72)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen, as far as its foot
    plane([(.695, .250, .84), (.695, .250, -.84), (.86, .271, -.84), (.86, .271, .84)], (0, 1, 0)); plane([(2.87, .47, .80), (2.87, .47, -.80), (2.89, .995, -.76), (2.89, .995, .76)], (-1, 0, 0))  # the foot of the bulkhead; and behind the back seat the boot is closed off
    x0, x1, y, wide = CABIN['floor']; x0, x1 = x0 - .06, 2.53; plane([(x0, y, wide), (x1, y, wide), (x1, y + .07, .855), (x0, y + .07, .855)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.53, .27, .80), (2.57, .55, .845), (2.73, .745, .850), (2.97, .775, .850), (3.49, .775, .800)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .46), (*c[:2], .46), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
