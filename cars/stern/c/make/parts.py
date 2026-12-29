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

WHEEL = {h: dict(radius=RADIUS, width=TYRE[h], rim=.2320, face=.094, hub=.050, disc=.150 if h == 'F' else .142) for h in 'FR'}  # 18 inch
# one of the five groups of a wheel, seen from outside with the group upwards (to the right, up from the axle): two straight bars side by side that part a little towards the rim. The other bar is its mirror
BAR = [(.0130, .048, .0075), (.0195, .112, .0085), (.0310, .152, .0160), (.0385, .2210, .0185)]  # middle of the bar and half its width
PLATE = dict(F=(-.826, .388), R=(3.783, .790))  # x and y of the middle of their faces
LEAN = np.array([[np.cos(.15), -np.sin(.15), 0], [np.sin(.15), np.cos(.15), 0], [0, 0, 1]])  # the rear plate leans with the lid, its foot further back
MIRROR = dict(at=(1.080, 1.028, .872), size=(.222, .078, .072), foot=(.905, .950, .055))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there
DISC = ((-.806, .582), (.084, .084), -1)  # in the middle of the grille: only a plain disc with a ring. x and y of its middle, half its width and height, which way it looks
BARS = [(.6430, .6275, .4660), (.5820, .5660, .4360)]  # the two broad bars of the grille on each side: middle of the silver bar, the bright edge under it, how far out they reach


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
    c = getattr(S, chart); at = panels.picked(c.at(q)[0], (.0010, .008, .014)[level]); at = sorted({*at, *([] if level else np.linspace(0, len(q) - 1, 9).round().astype(int).tolist())}); q = q[at]; d = unit(np.gradient(q, axis=0)); side = np.stack([-d[:, 1], d[:, 0]], 1); G = []
    if len(q) > 2: e = unit(np.diff(q, axis=0)); w = 1 / np.maximum((d[1:-1] * e[1:]).sum(1), .75); side[1:-1] *= w[:, None]
    for by, high in rows[level]:
        P, N = c.at(q + side * by); h = np.full(len(q), high)
        if cap: h[[0, -1]] = np.minimum(h[[0, -1]], .0006)
        G.append(P + N * h[:, None])
    G = np.stack(G, 1); N = c.at(q)[1]; return [dict(sheet(role, G, False, name, lambda P: np.repeat(N, len(rows[level]), 0)), part=part)]


def flat_middle(L, near=.004): return [dict(p, P=np.where((np.arange(3) == 2) & (np.abs(p['P']) < near), 0, p['P'])) for p in L]


def outline(S, t):
    """one of the outlines of panels.py as places on the band; one that starts beyond the middle of the car starts on it"""
    q = [tuple(v) for v in t[0]]; q = [(v[0], v[1], .0004 if v[2] == -.02 else v[2]) for v in q]; return sides(S.ring.uv(np.array(q)), *t[1:])


def blade(S, lo, hi, rows, name, level, part):
    """a bright moulding that fills the strip between two lines, rounded. rows for each level: (how far across from the lower line to the upper, how far out)"""
    c = S.ring; many = 90; go = lambda q: (lambda l: np.stack([np.interp(np.linspace(0, l[-1], many), l, q[:, k]) for k in (0, 1)], 1))(np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]); lo, hi = go(np.asarray(lo)), go(np.asarray(hi)); at = sorted({*panels.picked(c.at(lo)[0], (.0016, .007, .012)[level]), *panels.picked(c.at(hi)[0], (.0016, .007, .012)[level]), *([] if level else np.linspace(0, many - 1, 11).round().astype(int).tolist())}); lo, hi = lo[at], hi[at]; G = []
    for t, high in rows[level]: P, N = c.at(lo + (hi - lo) * t); G.append(P + N * high)
    N = c.at((lo + hi) / 2)[1]; return flat_middle([dict(sheet('chrome', np.stack(G, 1), False, name, lambda P: np.repeat(N, len(rows[level]), 0)), part=part)])


def lines(S, level):
    """what is bright outside the windows: the bar across the boot, the fine line along the lip in front, the fins at the corners, the line over the sills, the line between the pipes and their ends"""
    V = views(S); c = S.ring; out = []; bar = ([(-.05, 0), (.12, .0075), (.45, .0110), (.80, .0080), (1.05, 0)], [(-.05, 0), (.5, .010), (1.05, 0)], [(0, .008), (1, .008)])
    mid = lambda q: V['back'](flow([(max(z, .0004), y) for z, y in q], 4)); out += blade(S, mid(panels.STRIP_LO), mid(panels.STRIP_HI), bar, 'lid', level, 'chrome_lid')
    band = lambda w, h: ([(-w, 0), (-w * .7, h), (w * .7, h), (w, 0)], [(-w, 0), (0, h * 1.4), (w, 0)], [(-w, .006), (w, .006)])
    q = V['front'](flow(panels.EDGE_LOW, 4, 30)); out += flat_middle(rod(S, 'ring', q, band(.0042, .0060), 'chrome', 'front', level, 'chrome_front', cap=False))
    if level < 2:
        for q in panels.FINS: out += rod(S, 'ring', c.uv(flow(np.array(q), 3, 16)), ([(-.0050, -.004), (-.0040, .0040), (.0040, .0040), (.0050, -.004)], [(-.006, 0), (0, .005), (.006, 0)]), 'chrome', 'front', level, 'chrome_front', cap=False)
    x = np.linspace(.405, 2.415, 30); q = V['flank'](np.stack([x, np.interp(x, [.36, 1.0, 1.8, 2.6], [.2440, .2550, .2730, .2920])], 1)); out += [dict(p, piece=None) for p in rod(S, 'body', q, band(.0085, .0060), 'chrome', 'side', level, 'chrome_sill')]
    q = c.uv(flow(np.array(panels.JOIN), 3, 24)); out += flat_middle(rod(S, 'ring', q, band(.0078, .0070), 'chrome', 'rear', level, 'chrome_rear', cap=False))
    if level < 2: q = sides(c.uv(np.array(panels.PIPE[0], float)), panels.PIPE[1], closed=True); q = np.vstack([q, q[:1]]); out += rod(S, 'ring', q, band(.0066, .0080), 'chrome', 'rear', level, 'pipes', cap=False)
    return out


def bars(S, R, level):
    """the grille: on either side of its disc two broad silver bars with a bright edge below, a silver collar round the disc, and a dark net behind them; the same net in the openings of the bumper"""
    c = S.ring; front = views(S)['front']; K = Sheets(S); out = []; o = lambda L: [dict(p, part='grille') for p in L]
    for y, low, z1 in BARS:
        q = front(np.array([(.070, y), (.20, y), (.33, y + .001), (z1, y + .002)])); w = .0125; out += o(rod(S, 'ring', q, ([(-w, -.004), (-w * .9, .0040), (w * .4, .0020), (w, -.020)], [(-w, 0), (0, .004), (w, -.012)], [(-w, .004), (w, .004)]), 'silver', 'front', level, 'grille', cap=False))
        q = front(np.array([(.070, low), (.20, low), (.33, low + .001), (z1 - .004, low + .002)])); w = .0052; out += o(rod(S, 'ring', q, ([(-w, -.006), (-w * .7, .0050), (w * .7, .0065), (w, -.002)], [(-w, -.002), (0, .008), (w, 0)], [(-w * 1.2, .006), (w * 1.2, .006)]), 'chrome', 'front', level, 'grille', cap=False))
    if level == 2: return out
    n = (22, 9)[level]; t = np.arange(n) * 2 * np.pi / n; ring_ = lambda k, d: np.stack([np.full(n, DISC[0][0] + d), DISC[0][1] + k * np.sin(t), k * np.cos(t)], 1); out += o([sheet('silver', np.stack([ring_(.105, .034), ring_(.096, .018), ring_(.080, .012)], 1), True, 'front', lambda P: np.tile([-1., 0, 0], (len(P), 1)) + (P - [DISC[0][0], DISC[0][1], 0]) * [0, 6, 6])])  # one ring for both sides
    out[-1]['one'] = True
    if level: return out
    for k, deep, gap, half in (('grille', .030, .040, .0028), ('net', .016, .042, .0030), ('mouth', .020, .042, .0030)):  # two families of slanting threads
        low = K.narrowed('ring', R[k], .002); x0, y0, x1, y1 = low.bounds; high = y1 - y0
        for way in (1, -1):
            for a in np.arange(x0 - high * 1.7, x1 + high * 1.7, gap):
                l = LineString([(a, y0), (a + way * high * 1.7, y1)]) & low
                for g in getattr(l, 'geoms', [l]):
                    if g.length < .02: continue
                    q = np.array(g.coords)[[0, -1]]; d = unit(q[1] - q[0]); m_ = np.array([-d[1], d[0]]) * half; q = np.linspace(q[0], q[1], max(2, int(g.length / .11) + 1)); P, N = c.at(np.concatenate([q - m_, q + m_])); m = len(q); G = np.stack([(P - N * deep)[:m], (P - N * deep)[m:]], 1); out.append(dict(sheet('slat', G, name='front', out=lambda X, v=N[:m]: np.repeat(v, 2, 0)), part='grille'))
    return out


def oval(at, half, way, name, level):
    """a plain bright oval with a dark field, in the middle of the car"""
    n = (22, 12)[level]; t = np.arange(n) * 2 * np.pi / n; ring_ = lambda k, d: np.stack([np.full(n, at[0] + way * d), at[1] + half[1] * k(np.sin(t), half[1]), half[0] * k(np.cos(t), half[0])], 1); by = lambda e: (lambda v, h: v * (h - e) / h); rows = [(by(0), -.022), (by(0), .004), (by(.0050), .0080), (by(.0110), .0030)]; out = lambda P: np.tile([way, 0., 0], (len(P), 1)) + (P - [at[0], at[1], 0]) * [0, 12, 12]
    return [dict(sheet('chrome', np.stack([ring_(k, d) for k, d in (rows if level == 0 else rows[1:])], 1), True, name, out), part='badge'), dict(sheet('gloss', np.stack([ring_(by(.0110), .0030), ring_(lambda v, h: v * .002, .0050)], 1), True, name, lambda P: np.tile([way, 0., 0], (len(P), 1))), part='badge')]


# ---- fittings
def grip(S, x, y, tilt, name, level, length=.232):
    """a handle: a broad flat bar that springs from the skin at both ends and stands free over its bowl"""
    k, n = ((9, 10), (5, 6))[level]; s = np.sin(np.linspace(-np.pi / 2, np.pi / 2, k)); u = s * length / 2; q = S.body.uv(bits.lift(S, np.stack([x + u, y + u * tilt], 1))); X, N = S.body.at(q); out = unit(N.mean(0) * [0, 0, 1]); mid = np.stack([np.interp(s, [-1, 1], [X[0, i], X[-1, i]]) for i in range(3)], 1); off = .022 * (1 - np.abs(s) ** 4) - .004; up = unit(np.cross(out, unit(mid[-1] - mid[0]))); up *= np.sign(up[1]); end = (1 - np.abs(s) ** 6) ** .5; shut = np.where(np.abs(s) > .999, .01, 1.)  # both ends run to a point inside the skin: no open tube
    return [bits.tube('paint', mid + out * off[:, None], up, out, .0170 * (1 - .10 * s) * (.35 + .65 * end) * shut, .0085 * (.2 + .8 * end) * shut, .7, n, name)]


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
    G = bars(S, R, level); one += [{k: v for k, v in p.items() if k != 'one'} for p in G if p.get('one')]; two += [p for p in G if not p.get('one')] + lines(S, level); two += of('mirror', mirror(S, level))
    if level < 2: one += [p for p in oval(*DISC, 'front', level)]
    P, N = S.body.at(V['top'](np.array([[a, z] for a in (2.826, 2.842) for z in (.002, .10, .20)]))); P, N = P - N * .012, N.copy(); P[[0, 3], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, N[0]), name='back', piece='lamp', part='stop'))  # the third brake lamp, behind the upper edge of the rear glass
    front = bits.plate(PLATE['F'], True, name='front', deep=.034); rear = [dict(p, piece='plate') for p in bits.plate(PLATE['R'], False, name='lid', deep=.045)]; rear = [dict(p, P=(p['P'] - [PLATE['R'][0], PLATE['R'][1], 0]) @ LEAN + [PLATE['R'][0], PLATE['R'][1], 0], N=p['N'] @ LEAN) for p in rear]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        two += [dict(p, part='handle') for h in 'FR' for p in grip(S, *GRIP[h], 'door' + h, level)]; one += [dict(p, part='fin', role='gloss') for p in bits.fin(S, 2.545, fine=fine, long=.170, tall=.062, half=.030)] + ([dict(p, part='wiper') for p in wipers(S, fine)] if level == 0 else [])
    if level == 0: K = Sheets(S, .2, 0, 1, 0, .0006, .002); g = Polygon(V['flank'](np.array(panels.FLAP))).buffer(0).buffer(-.030).buffer(.030, quad_segs=5).simplify(.0008); K.ribbon('gap', 'body', np.array(g.exterior.coords), .0042, -.0010, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if p.get('right')]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .2, .4, .5, .62, .70], [.634, .638, .656, .668, .690, .716]) + d * .87; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.56, -.015), (.20, .025)], [(.53, .020), (-.06, .034)], fine=fine, high=.008) + bits.wiper(screen, [(.02, -.015), (-.32, .022)], [(-.10, .014), (-.56, .026)], fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """five groups of spokes. The bright faces are cut flat; the dark ones lie behind them"""
    r0, r1 = .050, .222; L = []; depth = lambda r: s['face'] - .018 + (s['width'] / 2 - .0145 - s['face'] + .018) * smooth((np.asarray(r) - r0) / (r1 - r0) * .9 + .1); ahead = lambda P: np.tile([1., 0, 0], (len(P), 1))
    for i in range(5):
        a = 2 * np.pi * i / 5; up, right = np.array([0, np.cos(a), np.sin(a)]), np.array([0, np.sin(a), -np.cos(a)]); at = lambda q, back=0.: np.c_[depth(np.hypot(*np.asarray(q).T)) - back, np.zeros((len(q), 2))] + right * np.asarray(q)[:, :1] + up * np.asarray(q)[:, 1:]
        for m in (-1, 1):
            q = np.array(BAR if not level else [BAR[k] for k in (0, 2, 3)]) * [m, 1, 1]; q, wide = q[:, :2], q[:, 2]; d = unit(np.gradient(q, axis=0)); n = np.stack([d[:, 1], -d[:, 0]], 1); e = {k: q + n * wide[:, None] * k for k in (-1, 1)}; L.append(sheet('cutface', np.stack([at(e[-1]), at(e[1])], 1), name='arm', out=ahead))
            for k in (-1, 1) if not level else (): flat = (right * n[:, :1] + up * n[:, 1:]) * k; L.append(sheet('alloy', np.stack([at(e[k]), at(e[k] + n * k * .0045, .012), at(e[k] + n * k * .0060, .044)], 1), name='arm', out=lambda P, v=flat: np.repeat(v, 3, 0) + [.35, 0, 0]))
        if level: continue
        q = np.array([(-.012, .060), (.012, .060), (.017, .222), (-.017, .222)]); L.append(dict(role='alloy', P=at(q, .024), N=ahead(q), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), at(q, .024), [1., 0, 0]), name='arm'))  # the floor of the slot between the two bars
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
PAN = [-.76, -.42, 0, 2.36, 2.80, 3.20, 3.50, 3.86], [.206, .194, .178, .179, .198, .240, .268, .318]  # how high the pan lies along the car (x, y)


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
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = unary_union([R[k] for k in ('lid', 'lidlow', 'strip')]).buffer(1e-4)
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in (lambda o: getattr(o, 'geoms', [o]))(g.boundary - rest[chart].buffer(2e-3))])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .065), ('body', B['lid'], 'lid', .022, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the lid: a painted edge, and a mat of felt within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, sound(g & edge), depth=d, name=name, **plain); K.cut('felt', chart, sound((g - edge).simplify(fine)), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.016, cap_style='flat') for q in ([(-.50, .20), (.36, .16)], [(-.36, .44), (.36, .50)], [(-.10, .002), (-.10, .60)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it: at the nose it would leave a gap
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.006 + .094 * smooth((nose_.query(P)[0] - .02) / .30) + .016 * np.exp(-((P[:, 0] + .60) ** 2 + (np.abs(P[:, 2]) - .54) ** 2) / .014))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps and of the grille lie right below it. By the inner corner of the lamp the hood dips between two points of the tray: there it lies lower
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - np.minimum(drop(P) * .6, [0, .012, 0]), P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['lid']), ('ring', whole_lid)): own = g.boundary - rest[chart].buffer(2e-3); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    low = [(2.76, .455), (3.26, .455), (3.34, .60), (3.56, .60), (3.70, .44)]; high = [(3.02, .455), (3.24, .455), (3.32, .56), (3.44, .56), (3.58, .44)]; y0, y1 = .47, .955  # the boot from above (x, z): narrow between the wheels, wide behind them; its foot and its upper edge
    for (a, b), (c, d) in zip(zip(low, low[1:]), zip(high, high[1:])):
        for k in (1, -1): quad([(a[0], y0, a[1] * k), (b[0], y0, b[1] * k), (d[0], y1, d[1] * k), (c[0], y1, c[1] * k)], (b[1] - a[1], 0, (a[0] - b[0]) * k))
        quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y0, -b[1]), (a[0], y0, -a[1])], (0, 1, 0))
    for k in (1, -1): quad([(3.02, y1, .455 * k), (3.24, y1, .455 * k), (3.32, y1, .56 * k), (3.02, y1 + .01, .60 * k)], (0, 1, 0))
    quad([(low[0][0], y0, .455), (low[0][0], y0, -.455), (high[0][0], y1, -.455), (high[0][0], y1, .455)], (1, 0, 0)); quad([(3.70, y0, .44), (3.70, y0, -.44), (3.70, .62, -.44), (3.70, .62, .44)], (-1, 0, 0)); quad([(.72, .21, .79), (.72, .21, -.79), (.70, .60, -.79), (.70, .60, .79)], (1, .08, 0)); quad([(.70, .60, .79), (.70, .60, -.79), (.69, .90, -.71), (.69, .90, .71)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the towers of the front axle with their struts, tank, boxes and the panel over the grille. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.036: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by  # as high as there is room for below the lining of the hood
    n, m = (8, 4) if level == 0 else (6, 3); L = [box(r, (x, under_(x + (a if x > 0 else -a) * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', -.10, .02, .23, .045, .24), ('cover', -.34, .32, .10, .034, .12), ('tank', -.22, -.50, .08, .030, .08), ('ridge', -.02, .54, .09, .030, .08), ('ridge', .20, -.54, .07, .030, .08))[:1 if level else None]]
    if level: return L
    t = np.arange(10) * 2 * np.pi / 10
    for k in (1, -1):
        c = np.array([.06, under_(.06, .60) - .004, .56 * k]); ring = lambda r, y: c + np.stack([r * np.cos(t), np.full(10, y), r * np.sin(t)], 1); L += [sheet('ridge', np.stack([ring(.095, -.06), ring(.085, -.004)], 1), True, 'tray', lambda P: P - c), sheet('steel', np.stack([ring(.085, -.004), ring(.030, .004), ring(.0002, .004)], 1), True, 'tray', lambda P: np.tile([0, 1., 0], (len(P), 1)))]
        a, b = c + [.05, .002, -.05 * k], np.array([.26, under_(.26, .30) - .002, .24 * k]); side = unit(np.cross(b - a, [0, 1., 0])) * .017; L.append(sheet('steel', np.stack([np.stack([p - side - [0, .02, 0], p - side, p + side, p + side - [0, .02, 0]]) for p in (a, b)], 0), name='tray', out=lambda P: P - (a + b) / 2 + [0, .03, 0]))
    z = np.linspace(-.36, .36, 7); y = np.array([under_(-.60, v, .030) for v in z]); L.append(sheet('ridge', np.stack([np.c_[np.full(7, x) + .10 * np.abs(z) ** 2, y - d, z] for x, d in ((-.655, .030), (-.64, .010), (-.56, 0), (-.55, .03))], 1), name='tray', out=lambda P: np.tile([0, 1., 0], (len(P), 1)))); return L


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, a bright line in it, the arm rest, the pocket
    'F': [('interior', .060, [(.785, .872), (1.700, .905), (1.722, .968), (.830, .925)]), ('field', .050, [(.790, .690), (1.680, .712), (1.700, .892), (.785, .858)]), ('silver', .056, [(.815, .800), (1.690, .848), (1.690, .862), (.815, .816)]), ('interior', .095, [(.985, .612), (1.665, .660), (1.675, .730), (1.260, .712), (.985, .675)]), ('interior', .074, [(1.000, .345), (1.655, .360), (1.625, .485), (1.060, .475)]), ('ridge', .052, [(.800, .385), (.935, .385), (.935, .520), (.800, .520)])],
    'R': [('interior', .060, [(1.880, .912), (2.690, .935), (2.745, .975), (1.900, .965)]), ('field', .050, [(1.870, .725), (2.455, .745), (2.620, .915), (1.880, .898)]), ('silver', .056, [(1.890, .862), (2.575, .878), (2.585, .892), (1.890, .876)]), ('interior', .095, [(1.900, .650), (2.395, .682), (2.455, .750), (2.130, .742), (1.900, .712)]), ('interior', .074, [(1.880, .365), (2.170, .378), (2.250, .485), (1.880, .472)])]}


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
CABIN = dict(seats=[(1.520, .515, .370, .238), (1.520, .515, -.370, .238)], bench=(2.360, .535, .475), dash=[(.70, .930), (.90, .985), (1.03, .955), (1.06, .800), (.96, .620), (.82, .450)], wheel=(1.110, .890, .370, .184, .42), floor=(.81, 2.76, .26, .62), console=1.43, rests=.28)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .535, z), floor=.26, feet=((f, .335, z + .09), (f, .335, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.52, .370, .965), ('passenger', 'right', 'FR', 1.52, -.370, 1.02), ('rear_left', 'left', 'RL', 2.325, .365, 1.84), ('rear_right', 'right', 'RR', 2.325, -.365, 1.84))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    face([(.70, .930, .70), (.70, .930, -.70), (1.0, .935, -.75), (2.72, .985, -.73), (3.36, 1.040, -.52), (3.36, 1.040, .52), (2.72, .985, .73), (1.0, .935, .75)], (0, 1, 0))
    for x0, x1, y, z, w, k in ((1.72, 1.82, 1.19, .370, .20, .13), (1.72, 1.82, 1.19, -.370, .20, .13), (2.67, 2.77, 1.14, 0, .55, .46)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, .90, z + w), (x0, .90, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, .90, z + w), (x1 + .02, .90, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); u0, u1 = .69, 3.36; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .034), ('back', .036))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest(B['side'] & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035)] + [('body', rest(B[n], clear[n]), 'cabin', 'interior', .035) for n in clear] + [('body', rest(B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(2.735, .975, .725), (2.735, .975, -.725), (3.12, 1.010, -.690), (3.345, 1.040, -.500), (3.345, 1.040, .500), (3.12, 1.010, .690)], (0, 1, 0))  # the shelf behind the back seat
    plane([(.700, .925, .66), (.655, .945, .42), (.622, .962, .20), (.615, .965, 0), (.622, .962, -.20), (.655, .945, -.42), (.700, .925, -.66), (.76, .935, -.70), (.76, .935, .70)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen, as far as its foot
    plane([(.700, .245, .815), (.700, .245, -.815), (.86, .261, -.815), (.86, .261, .815)], (0, 1, 0)); plane([(2.74, .47, .79), (2.74, .47, -.79), (2.76, .980, -.735), (2.76, .980, .735)], (-1, 0, 0))  # the foot of the bulkhead; and behind the back seat the boot is closed off
    x0, x1, y, wide = CABIN['floor']; x0, x1 = x0 - .06, 2.40; plane([(x0, y, wide), (x1, y, wide), (x1, y + .06, .828), (x0, y + .06, .828)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.40, .26, .79), (2.44, .54, .830), (2.60, .730, .835), (2.84, .760, .835), (3.33, .760, .770)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .46), (*c[:2], .46), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
