"""What is not cut from the skin: the bars of the grille, the bright lines, mirrors, handles, plates, wheels, the wheel houses and the pan, what an open door shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, TYRE, strokes
import bits
import panels
import wheels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest
from lines import flow, paired, sides
from panels import ARCH, GRIP
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = {h: dict(radius=RADIUS, width=TYRE[h], rim=.2490, face=.100, hub=.050, disc=.169 if h == 'F' else .165) for h in 'FR'}  # 19 inch; the discs 338 and 330 mm across
# one of the five pairs of spokes, seen from outside with the pair upwards (to the right, up from the axle). They spring from either side of a wheel nut and part towards the rim, broad and flat; the other spoke is the mirror of this one
BAR = [(.0215, .062, .0115), (.0262, .130, .0148), (.0365, .2375, .0212)]  # middle of the spoke and half its width
PLATE = dict(F=(-.946, .490), R=(3.958, .803))  # x and y of the middle of their faces
MIRROR = dict(at=(.985, 1.055, .944), size=(.170, .076, .108), foot=(.850, .948, .060))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there. In the photographs the mirrors are folded; how far out they reach is the 2110 mm of the data sheet
DISC = ((-.928, .649), (.078, .047), -1)  # in the middle of the grille: only a plain oval. x and y of its middle, half its width and height, which way it looks
BARS = [(.689, [(.060, .412)]), (.6475, [(.060, .480)]), (.6040, [(.060, .285), (.412, .482)]), (.5570, [(.0004, .474)]), (.5130, [(.240, .462)]), (.4680, [(.240, .449)]), (.4250, [(.0004, .436)]), (.3795, [(.0004, .420)])]  # the bright bars of the grille: how high, and from where to where; the oval, the two sensors and the number plate stand before some of them
EYE = (.297, .402, .5730, .6400)  # the two dark sensors behind the bars: z from, to, y from, to
PITCH, RIB = .0530, .0028  # the upright ribs behind them: how far apart, half as wide as each is


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.50), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2))))


def few(q, fine):
    """a closed line in space with fewer points"""
    n = len(q); half = n // 2; a = panels.picked(q[:half + 1], fine); b = panels.picked(np.vstack([q[half:], q[:1]]), fine); return [*a[:-1], *[half + i for i in b[:-1]]]


# ---- in front
def moulding(S, a, b, round_, most, rows, role, name, level, part):
    """a frame between two lines that run side by side round the same corners. rows for each level: (how far across from the first to the second, how far out of the skin)"""
    c = S.ring; a, b = paired(a, b, round_, most); fine = (.0010, .007, .012)[level]; at = sorted({*panels.picked(c.at(a)[0], fine), *panels.picked(c.at(b)[0], fine)}); a, b = a[at], b[at]; G = []
    for t, high in rows[level]: P, N = c.at(a + (b - a) * t); G.append(P + N * high)
    N = c.at((a + b) / 2)[1]; return flat_middle([dict(sheet(role, np.stack(G, 1), False, name, lambda P: np.repeat(N, len(rows[level]), 0)), part=part)])


def thread(S, view, q, half, deep, name):
    """a thin flat bar between two places of a picture"""
    a, b = np.array(q, float); d = unit(b - a); n = np.array([-d[1], d[0]]) * half; P, N = S.ring.at(view(np.array([a - n, a + n, b - n, b + n]))); P = P - N * deep; return sheet('slat', P.reshape(2, 2, 3), name=name, out=lambda X: N)


def honeycomb(S, view, room, at, long, slant, high, half, deep, name):
    """cells with six corners, broader than high, in even rows: the bars between them, as far as they lie in room (a shape in the picture)"""
    x0, y0, x1, y1 = room.bounds; out = []; step = long + slant
    for i in range(int((x0 - at[0]) / step) - 2, int((x1 - at[0]) / step) + 2):
        for m in range(int((y0 - at[1]) / high) - 2, int((y1 - at[1]) / high) + 2):
            x, y = at[0] + i * step, at[1] + m * high + (i % 2) * high / 2
            for q in ([(x, y), (x + long, y)], [(x + long, y), (x + step, y + high / 2)], [(x + long, y), (x + step, y - high / 2)]):
                l = LineString(q) & room
                if isinstance(l, LineString) and l.length > .004: out.append(thread(S, view, l.coords, half, deep, name))
    return out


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


def outline(S, t):
    """one of the outlines of panels.py as places on the band; one that starts beyond the middle of the car starts on it"""
    q = [tuple(v) for v in t[0]]; q = [(v[0], v[1], .0004 if v[2] == -.02 else v[2]) for v in q]; return sides(S.ring.uv(np.array(q)), *t[1:])


def blade(S, lo, hi, rows, name, level, part):
    """a bright moulding that fills the strip between two lines, rounded. rows for each level: (how far across from the lower line to the upper, how far out)"""
    c = S.ring; many = 90; go = lambda q: (lambda l: np.stack([np.interp(np.linspace(0, l[-1], many), l, q[:, k]) for k in (0, 1)], 1))(np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]); lo, hi = go(np.asarray(lo)), go(np.asarray(hi)); at = sorted({*panels.picked(c.at(lo)[0], (.0016, .007, .012)[level]), *panels.picked(c.at(hi)[0], (.0016, .007, .012)[level]), *([] if level else np.linspace(0, many - 1, 11).round().astype(int).tolist())}); lo, hi = lo[at], hi[at]; G = []
    for t, high in rows[level]: P, N = c.at(lo + (hi - lo) * t); G.append(P + N * high)
    N = c.at((lo + hi) / 2)[1]; return flat_middle([dict(sheet('chrome', np.stack(G, 1), False, name, lambda P: np.repeat(N, len(rows[level]), 0)), part=part)])


def lines(S, level):
    """what is bright outside the windows: the blade across the front bumper, the one across the boot, the frame of the grille, the line over the pipes and their ends"""
    V = views(S); out = []; c = S.ring; lay = lambda q: c.uv(np.array(q, float))
    frame = ([(-.02, -.002), (.10, .0085), (.42, .0105), (.86, .0060), (1.0, -.010)], [(-.02, 0), (.35, .009), (1.0, -.003)], [(0, .008), (1, .008)]); flat = ([(-.02, -.001), (.08, .0065), (.86, .0085), (1.02, -.002)], [(-.02, 0), (.5, .008), (1.02, 0)], [(0, .008), (1, .008)]); slim = ([(-.05, 0), (.20, .0060), (.50, .0080), (.80, .0060), (1.05, 0)], [(-.05, 0), (.5, .008), (1.05, 0)], [(0, .007), (1, .007)])
    out += moulding(S, *(V['front'](np.array(q, float)) for q in panels.FRAME[:2]), panels.FRAME[2], (24, 16, 20, 24), frame, 'chrome', 'front', level, 'grille')
    out += moulding(S, *(lay(q) for q in panels.BLADE[:2]), panels.BLADE[2], (14, 10, 14, 6), flat, 'silver', 'front', level, 'chrome_front')
    z = np.linspace(panels.STRIP[0], .0004, 60); lo, hi = (V['back'](np.stack([z, np.interp(z, *zip(*sorted(q)))], 1)) for q in panels.STRIP[1:]); x = c.at(lo)[0]; edge = np.interp(z, *zip(*sorted((v[2], v[2]) for v in x))); inner = z < .604
    for k, name in ((inner, 'lid'), (z > .614, 'rear')): out += blade(S, lo[k], hi[k], slim, name, level, 'chrome_lid')
    if level < 2: q = sides(c.uv(np.array(panels.PIPE[0], float)), panels.PIPE[1], closed=True); q = np.vstack([q, q[:1]]); w, h = .0085, .0080; out += rod(S, 'ring', q, ([(-w, 0), (-w * .7, h), (w * .7, h), (w, -.012)], [(-w, 0), (0, h * 1.4), (w, 0)], []), 'chrome', 'rear', level, 'pipes', cap=False)
    return out


def bars(S, R, level):
    """the bright bars of the grille one above the other at equal distances, the upright ribs and the two sensors behind them, the ribs of the slot below and the honeycombs"""
    c = S.ring; front = views(S)['front']; K = Sheets(S); out = []; w = .0050; room = K.narrowed('ring', R['grille'], .001)
    for k, (y, L) in enumerate(BARS):
        for a, b in L if level < 2 or k % 2 else ():
            q = front(np.stack([np.linspace(a, b, 24), np.full(24, y)], 1)); q = q[[room.contains(Point(p)) or i == 0 for i, p in enumerate(q)]]; w_ = w * (1, 1.1, 1.9)[level]
            out += flat_middle([dict(p, part='grille') for p in rod(S, 'ring', q[np.linspace(0, len(q) - 1, (6, 4, 2)[level]).round().astype(int)], ([(-w, -.014), (-w * .8, .0010), (w * .8, .0030), (w, -.010)], [(-w_, .002), (w_, .002)], [(-w_, .005), (w_, .005)]), 'chrome', 'front', level, 'grille', cap=False)])
    if level == 2: return out
    def rib(z, y0, y1, half, deep, back):
        q = front(np.array([(z, y0), (z, (y0 + y1) / 2), (z, y1)])); P, N = c.at(q); face = P + [deep, 0, 0]; s = np.array([0, 0, 1.]) * half; L = [sheet('slat', np.stack([face - s, face + s], 1), name='front', out=lambda P: np.tile([-1., 0, 0], (len(P), 1)))]
        return L + [sheet('slat', np.stack([face + s * k, face + s * k + [back, 0, 0]], 1), name='front', out=lambda P, k=k: np.tile([-.3, 0, k], (len(P), 1))) for k in ((-1, 1) if level == 0 else ())]
    outer, inner_ = np.array(panels.FRAME[1][1:4]), .004
    for z in np.arange(PITCH / 2, .47, PITCH): top_, low_ = np.interp(z, *outer[:2].T), (np.interp(z, *outer[[2, 1]].T) if z > outer[2, 0] else outer[2, 1]); out += rib(z, low_ + inner_, top_ - inner_, RIB * (1 + level), .014, .030)
    z0, z1, y0, y1 = EYE; q = front(np.array([(z0, y0), (z1, y0), (z1, y1), (z0, y1)])); P, N = c.at(q); P = P + [.004, 0, 0]; out.append(dict(role='gloss', P=P, N=np.tile([-1., 0, 0], (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), P, [-1., 0, 0]), name='front'))
    if level == 0:
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)): G = np.stack([P[[a, b]], P[[a, b]] + [.030, 0, 0]], 1); out.append(sheet('gloss', G, name='front', out=lambda X, m=P.mean(0): (X - m) * [0, 1, 1]))
        for z in np.arange(PITCH / 2, .46, PITCH): out += rib(z, .266, .3115 if z < .39 else .345, .0024, .010, .030)
        shape_ = lambda q, by: Polygon(np.array(q)[:, [2, 1]]).buffer(-by); out += honeycomb(S, front, shape_(panels.COMB[0], .001), (.578, .318), .050, .013, .0300, .0021, .006, 'front')
    return [dict(p, part=p.get('part', 'grille')) for p in out]


def oval(at, half, way, name, level):
    """a plain bright oval with a dark field, in the middle of the car"""
    n = (22, 12)[level]; t = np.arange(n) * 2 * np.pi / n; ring_ = lambda k, d: np.stack([np.full(n, at[0] + way * d), at[1] + half[1] * k(np.sin(t), half[1]), half[0] * k(np.cos(t), half[0])], 1); by = lambda e: (lambda v, h: v * (h - e) / h); rows = [(by(0), -.022), (by(0), .004), (by(.0050), .0080), (by(.0110), .0030)]; out = lambda P: np.tile([way, 0., 0], (len(P), 1)) + (P - [at[0], at[1], 0]) * [0, 12, 12]
    return [dict(sheet('chrome', np.stack([ring_(k, d) for k, d in (rows if level == 0 else rows[1:])], 1), True, name, out), part='badge'), dict(sheet('gloss', np.stack([ring_(by(.0110), .0030), ring_(lambda v, h: v * .002, .0050)], 1), True, name, lambda P: np.tile([way, 0., 0], (len(P), 1))), part='badge')]


# ---- fittings
def grip(S, x, y, tilt, name, level, length=.258):
    """a handle: a broad flat bar that springs from the skin at both ends and stands free over its bowl"""
    k, n = ((9, 10), (5, 6))[level]; s = np.sin(np.linspace(-np.pi / 2, np.pi / 2, k)); u = s * length / 2; q = S.body.uv(bits.lift(S, np.stack([x + u, y + u * tilt], 1))); X, N = S.body.at(q); out = unit(N.mean(0) * [0, 0, 1]); mid = np.stack([np.interp(s, [-1, 1], [X[0, i], X[-1, i]]) for i in range(3)], 1); off = .022 * (1 - np.abs(s) ** 4) - .004; up = unit(np.cross(out, unit(mid[-1] - mid[0]))); up *= np.sign(up[1]); end = (1 - np.abs(s) ** 6) ** .5; shut = np.where(np.abs(s) > .999, .01, 1.)  # both ends run to a point inside the skin: no open tube
    return [bits.tube('paint', mid + out * off[:, None], up, out, .0185 * (1 - .15 * s) * (.35 + .65 * end) * shut, .0085 * (.2 + .8 * end) * shut, .7, n, name)]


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
    two += bars(S, R, level) + lines(S, level); two += of('mirror', mirror(S, level))
    if level < 2: one += [p for p in oval(*DISC, 'front', level)]
    P, N = S.body.at(V['top'](np.array([[a, z] for a in (2.700, 2.716) for z in (.002, .10, .20)]))); P, N = P - N * .012, N.copy(); P[[0, 3], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, N[0]), name='back', piece='lamp', part='stop'))  # the third brake lamp, behind the upper edge of the rear glass
    front = bits.plate(PLATE['F'], True, name='front', deep=.034); rear = [dict(p, piece='plate') for p in bits.plate(PLATE['R'], False, name='rear', deep=.030)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        two += [dict(p, part='handle') for h in 'FR' for p in grip(S, *GRIP[h], 'door' + h, level)]; one += [dict(p, part='fin', role='gloss') for p in bits.fin(S, 2.600, fine=fine, long=.170, tall=.062, half=.030)] + ([dict(p, part='wiper') for p in wipers(S, fine)] if level == 0 else [])
    if level == 0: K = Sheets(S, .2, 0, 1, 0, .0006, .002); g = Polygon(V['flank'](np.array(panels.FLAP))).buffer(0).buffer(-.030).buffer(.030, quad_segs=5).simplify(.0008); K.ribbon('gap', 'body', np.array(g.exterior.coords), .0042, -.0010, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if p.get('right')]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .2, .4, .5, .62, .70], [.494, .499, .527, .550, .585, .612]) + d * .87; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.56, -.015), (.20, .025)], [(.53, .020), (-.06, .034)], fine=fine, high=.008) + bits.wiper(screen, [(.02, -.015), (-.32, .022)], [(-.10, .014), (-.56, .026)], fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """five groups of spokes. The bright faces are cut flat; the dark ones lie behind them"""
    r0, r1 = .050, .238; L = []; depth = lambda r: s['face'] - .018 + (s['width'] / 2 - .0145 - s['face'] + .018) * smooth((np.asarray(r) - r0) / (r1 - r0) * .9 + .1); ahead = lambda P: np.tile([1., 0, 0], (len(P), 1))
    for i in range(5):
        a = 2 * np.pi * i / 5 + np.pi; up, right = np.array([0, np.cos(a), np.sin(a)]), np.array([0, np.sin(a), -np.cos(a)]); at = lambda q, back=0.: np.c_[depth(np.hypot(*np.asarray(q).T)) - back, np.zeros((len(q), 2))] + right * np.asarray(q)[:, :1] + up * np.asarray(q)[:, 1:]
        for m in (-1, 1):
            q = np.array(BAR) * [m, 1, 1]; q, wide = q[:, :2], q[:, 2]; d = unit(np.gradient(q, axis=0)); n = np.stack([d[:, 1], -d[:, 0]], 1); e = {k: q + n * wide[:, None] * k for k in (-1, 1)}; L.append(sheet('cutface', np.stack([at(e[-1]), at(e[1])], 1), name='arm', out=ahead))
            for k in (-1, 1) if not level else (): flat = (right * n[:, :1] + up * n[:, 1:]) * k; L.append(sheet('alloy', np.stack([at(e[k]), at(e[k] + n * k * .0045, .012), at(e[k] + n * k * .0060, .044)], 1), name='arm', out=lambda P, v=flat: np.repeat(v, 3, 0) + [.35, 0, 0]))
        if level: continue
        q = np.array([(-.010, .066), (.010, .066), (.0170, .238), (-.0170, .238)]); L.append(dict(role='liner', P=at(q, .040), N=ahead(q), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), at(q, .040), [1., 0, 0]), name='arm'))  # the dark between the two spokes of a pair
        hole = up * .0545; t = np.arange(8) * np.pi / 4; x = lambda v: np.array([v, 0, 0]); disc = lambda r, n_: hole + right * np.cos(t[::8 // n_])[:, None] * r + up * np.sin(t[::8 // n_])[:, None] * r
        L.append(dict(role='alloy', P=disc(.0185, 8) + x(depth(.0545) - .006), N=np.tile([1., 0, 0], (8, 1)), F=turn_to(np.array([[0, k, k + 1] for k in range(1, 7)]), disc(.0185, 8), [1., 0, 0]), name='arm')); L.append(dict(role='void', P=disc(.0125, 8) + x(depth(.0545) - .0045), N=np.tile([1., 0, 0], (8, 1)), F=turn_to(np.array([[0, k, k + 1] for k in range(1, 7)]), disc(.0125, 8), [1., 0, 0]), name='arm')); L.append(dict(role='iron', P=disc(.007, 4) + x(depth(.0545) - .003), N=np.tile([1., 0, 0], (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), disc(.007, 4), [1., 0, 0]), name='arm'))  # the foot of the pair with the hollow of a wheel nut and the nut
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
    L.append(turned('liner', [.013 - s['width'] / 2] * 2, [s['rim'] + .004, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner'))  # seen from under the car the wheel is closed
    if fine: return L + [turned('gloss', [f - .012, f - .0185], [.0002, .030], 14, out, 'cap'), turned('alloy', [f - .0185, f - .0205, f - .060], [.030, r + .010, r + .014], 14, out, 'hub')] + [turned('iron', [.030, .030, .012], [.060, s['disc'] - .002, s['disc']], 16, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')] + [turned('liner', [.002, .002], [s['disc'] - .004, s['rim'] - .024], 16, lambda q: np.array([1., 0, 0]), 'back')]
    return L + [turned('alloy', [f - .017, f - .022], [.0002, r], 8, out, 'hub'), turned('liner', [.02, .02], [.0002, s['rim'] - .02], 12, lambda q: np.array([1., 0, 0]), 'back')]


# ---- below and inside
PAN = [-.86, -.64, -.45, 0, .42, 2.45, 2.90, 3.33, 3.60, 4.0], [.224, .212, .189, .182, .177, .194, .212, .231, .264, .312]  # how high the pan lies along the car (x, y)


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
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = unary_union([R[k] for k in ('lid', 'lidlow', 'strip', 'tail_lid')]).buffer(1e-4)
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
    low = [(2.81, .455), (3.35, .455), (3.44, .62), (3.66, .62), (3.83, .47)]; high = [(3.09, .455), (3.35, .455), (3.42, .575), (3.62, .565), (3.74, .47)]; y0, y1 = .47, .985  # the boot from above (x, z): narrow between the wheels, wide behind them; its foot and its upper edge
    for (a, b), (c, d) in zip(zip(low, low[1:]), zip(high, high[1:])):
        for k in (1, -1): quad([(a[0], y0, a[1] * k), (b[0], y0, b[1] * k), (d[0], y1, d[1] * k), (c[0], y1, c[1] * k)], (b[1] - a[1], 0, (a[0] - b[0]) * k))
        quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y0, -b[1]), (a[0], y0, -a[1])], (0, 1, 0))
    for k in (1, -1): quad([(3.09, y1, .455 * k), (3.35, y1, .455 * k), (3.42, y1, .575 * k), (3.09, y1 + .01, .60 * k)], (0, 1, 0))
    quad([(low[0][0], y0, .455), (low[0][0], y0, -.455), (high[0][0], y1, -.455), (high[0][0], y1, .455)], (1, 0, 0)); quad([(3.83, y0, .47), (3.83, y0, -.47), (3.83, .62, -.47), (3.83, .62, .47)], (-1, 0, 0)); quad([(.65, .21, .80), (.65, .21, -.80), (.63, .60, -.80), (.63, .60, .80)], (1, .08, 0)); quad([(.63, .60, .80), (.63, .60, -.80), (.60, .92, -.72), (.60, .92, .72)], (1, .08, 0)); return A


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
    z = np.linspace(-.42, .42, 7); y = np.array([under_(-.70, v, .030) for v in z]); L.append(sheet('ridge', np.stack([np.c_[np.full(7, x) + .10 * np.abs(z) ** 2, y - d, z] for x, d in ((-.76, .030), (-.74, .010), (-.66, 0), (-.65, .03))], 1), name='tray', out=lambda P: np.tile([0, 1., 0], (len(P), 1)))); return L


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, a bright line in it, the arm rest, the pocket
    'F': [('interior', 0.06, [(0.683, 0.875), (1.643, 0.915), (1.674, 0.985), (0.725, 0.948)]), ('field', 0.05, [(0.704, 0.695), (1.622, 0.720), (1.643, 0.902), (0.683, 0.862)]), ('silver', 0.056, [(0.725, 0.830), (1.632, 0.868), (1.632, 0.880), (0.725, 0.843)]), ('interior', 0.1, [(0.894, 0.620), (1.611, 0.670), (1.622, 0.742), (1.189, 0.725), (0.894, 0.685)]), ('interior', 0.075, [(0.936, 0.350), (1.590, 0.365), (1.558, 0.495), (0.999, 0.485)]), ('ridge', 0.052, [(0.725, 0.390), (0.862, 0.390), (0.862, 0.530), (0.725, 0.530)])],
    'R': [('interior', 0.06, [(1.815, 0.925), (2.664, 0.955), (2.726, 1.015), (1.836, 0.990)]), ('field', 0.05, [(1.805, 0.735), (2.436, 0.755), (2.602, 0.935), (1.815, 0.912)]), ('silver', 0.056, [(1.826, 0.878), (2.560, 0.901), (2.571, 0.913), (1.826, 0.890)]), ('interior', 0.1, [(1.836, 0.660), (2.374, 0.695), (2.436, 0.765), (2.084, 0.755), (1.836, 0.722)]), ('interior', 0.075, [(1.815, 0.375), (2.146, 0.390), (2.229, 0.500), (1.815, 0.485)])]}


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
CABIN = dict(seats=[(1.48, .530, .375, .240), (1.48, .530, -.375, .240)], bench=(2.41, .555, .480), dash=[(.60, .965), (.81, 1.000), (.97, .970), (1.00, .815), (.90, .635), (.75, .460)], wheel=(1.065, .905, .375, .185, .42), floor=(.75, 2.80, .27, .63), console=1.39, rests=.30)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .55, z), floor=.27, feet=((f, .345, z + .09), (f, .345, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.48, .375, .92), ('passenger', 'right', 'FR', 1.48, -.375, .97), ('rear_left', 'left', 'RL', 2.37, .37, 1.83), ('rear_right', 'right', 'RR', 2.37, -.37, 1.83))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    face([(.60, .945, .70), (.60, .945, -.70), (1.0, .960, -.77), (2.80, 1.0, -.74), (3.34, 1.050, -.59), (3.34, 1.050, .59), (2.80, 1.0, .74), (1.0, .960, .77)], (0, 1, 0))
    for x0, x1, y, z, w, k in ((1.68, 1.78, 1.20, .375, .20, .13), (1.68, 1.78, 1.20, -.375, .20, .13), (2.70, 2.80, 1.16, 0, .56, .48)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, .90, z + w), (x0, .90, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, .90, z + w), (x1 + .02, .90, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); u0, u1 = .62, 3.34; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .034), ('back', .036))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest(B['side'] & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035)] + [('body', rest(B[n], clear[n]), 'cabin', 'interior', .035) for n in clear] + [('body', rest(B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(2.77, .990, .755), (2.77, .990, -.755), (3.12, 1.020, -.710), (3.36, 1.055, -.610), (3.36, 1.055, .610), (3.12, 1.020, .710)], (0, 1, 0))  # the shelf behind the back seat
    plane([(.590, .962, .67), (.530, .982, .42), (.497, .994, .20), (.491, .996, 0), (.497, .994, -.20), (.530, .982, -.42), (.590, .962, -.67), (.68, .965, -.72), (.68, .965, .72)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen, as far as its foot
    plane([(-.735, .670, .42), (-.735, .670, -.42), (-.735, .716, -.42), (-.735, .716, .42)], (-1, 0, 0)); A[-1].update(role='liner', name='well')  # behind the upper edge of the grille, or one looks through the engine bay
    plane([(.630, .250, .84), (.630, .250, -.84), (.80, .271, -.84), (.80, .271, .84)], (0, 1, 0)); plane([(2.78, .47, .46), (2.78, .47, -.46), (2.79, .80, -.46), (2.79, .80, .46)], (-1, 0, 0)); plane([(2.79, .80, .79), (2.79, .80, -.79), (2.80, .995, -.76), (2.80, .995, .76)], (-1, 0, 0))  # the foot of the bulkhead; and behind the back seat the boot is closed off
    x0, x1, y, wide = CABIN['floor']; x0, x1 = x0 - .06, 2.44; plane([(x0, y, wide), (x1, y, wide), (x1, y + .07, .855), (x0, y + .07, .855)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.44, .27, .80), (2.48, .56, .845), (2.66, .765, .850), (2.92, .800, .850), (3.40, .800, .800)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .46), (*c[:2], .46), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
