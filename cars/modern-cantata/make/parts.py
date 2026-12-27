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
from panels import ARCH, CHROME, EDGE, GRIP
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = {h: dict(radius=RADIUS, width=TYRE[h], rim=.2215, face=.088, hub=.050, disc=.152 if h == 'F' else .142) for h in 'FR'}  # 17 inch
# one of the five groups of a wheel, seen from outside with the group upwards (to the right, up from the axle): a V of two bright lines, the left one bent, a short bright blade at the rim and the broad dark spoke between
BENT = [(-.006, .050, .0060), (-.009, .150, .0090), (-.058, .203, .0125)]  # middle of the line and half its width
STRAIGHT = [(.002, .050, .0055), (.016, .135, .0070), (.037, .210, .0105)]
BLADE = [(.086, .198, .019), (.100, .130, .012), (.106, .046, .014)]  # the short spoke
CUT = [(.058, .206), (.108, .185), (.100, .124)]  # its bright end, a wedge at the rim
PLATE = dict(F=(-.957, .470), R=(3.952, .447))  # x and y of the middle of their faces
MIRROR = dict(at=(.883, 1.020, .878), size=(.166, .062, .096), foot=(.715, .915, .072))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there
BADGE = dict(front=((-.923, .598), (.082, .046), -1), rear=((3.872, .868), (.066, .037), 1))  # where the maker's badge sits: only a plain oval disc. x and y of its middle, half its width and height, which way it looks
PITCH, BARS, RIBS = .0443, [.6385 - .0443 * k for k in range(6)], [.110, .385]  # the bright bars of the grille (y) and the thin dark ribs before them (z, to both sides)
LOWER = [.3115, .2700]  # the bars of the lower opening
FOOT = [(.002, .3265), (.45, .3275), (.755, .3440)]  # the bright line along the foot of the rear bumper (z, y)


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.45), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2))))


def few(q, fine):
    """a closed line in space with fewer points"""
    n = len(q); half = n // 2; a = panels.picked(q[:half + 1], fine); b = panels.picked(np.vstack([q[half:], q[:1]]), fine); return [*a[:-1], *[half + i for i in b[:-1]]]


# ---- in front
def rod(S, chart, q, rows, role, name, level, part, cap=True):
    """a bright line that stands out of the skin: a rounded band along places q on a chart. rows for each level: (how far beside the line, how far out)"""
    c = getattr(S, chart); at = panels.picked(c.at(q)[0], (.0012, .005, .014)[level]); at = sorted({*at, *([] if level else np.linspace(0, len(q) - 1, 14).round().astype(int).tolist())}); q = q[at]; d = unit(np.gradient(q, axis=0)); side = np.stack([-d[:, 1], d[:, 0]], 1); G = []
    if len(q) > 2: e = unit(np.diff(q, axis=0)); w = 1 / np.maximum((d[1:-1] * e[1:]).sum(1), .75); side[1:-1] *= w[:, None]
    for by, high in rows[level]:
        P, N = c.at(q + side * by); h = np.full(len(q), high)
        if cap: h[[0, -1]] = np.minimum(h[[0, -1]], .0006)
        G.append(P + N * h[:, None])
    G = np.stack(G, 1); N = c.at(q)[1]; return [dict(sheet(role, G, False, name, lambda P: np.repeat(N, len(rows[level]), 0)), part=part)]


def lines(S, level):
    """the line from the head lamp along the hood to the windows (its foremost part is the day light that fades into it), the one across the front bumper with its hooks, the one at the foot of the rear bumper"""
    V = views(S); b, r = S.body, S.ring; out = []; w = .0125; band = lambda w, h: ([(-w, 0), (-w * .7, h), (w * .7, h), (w, 0)], [(-w, 0), (0, h * 1.4), (w, 0)], [(-w, .007), (w, .007)])
    x = np.linspace(-.80, .63, 160); y, z = strokes()['bright'](x); q = b.uv(np.stack([x, y, z], 1))  # one line: what lies on the hood here is the lower frame of the windows there
    for role, a, z, name in (('light_drl', -.795, -.42, 'fender'), ('chrome', -.42, .535, 'fender'), ('chrome', .5405, .612, 'doorF')):  # the last piece lies on the door, up to the frame of its window
        if level == 2 and name == 'doorF': continue
        k = (x >= a) & (x <= z); out += [dict(p, **({'piece': 'lamp'} if role == 'light_drl' else {})) for p in rod(S, 'body', q[k], band(np.interp(x[k].mean(), [.45, .60], [w, EDGE / 2]), .0032), role, name, level, 'strip', cap=False)]
    q = sides(r.uv(np.array(CHROME[0])), CHROME[1]); q[0] = V['front'](np.array([(.0003, .375)]))[0]; out += [dict(p, P=np.where((np.arange(3) == 2) & (np.abs(p['P']) < .003), 0, p['P'])) for p in rod(S, 'ring', q, band(.0165, .0080), 'chrome', 'front', level, 'chrome_front', cap=False)]
    q = V['back'](flow(FOOT, 3, 60)); out += [dict(p, P=np.where((np.arange(3) == 2) & (np.abs(p['P']) < .003), 0, p['P'])) for p in rod(S, 'ring', q, band(.0080, .0060), 'chrome', 'rear', level, 'chrome_rear', cap=False)]
    return out


def bars(S, R, level):
    """the bright bars across both openings, and the thin upright ribs before them"""
    c = S.ring; front = views(S)['front']; K = Sheets(S); out = []
    if level == 2:
        for y in BARS[::2]: out += [dict(p, part='grille') for p in rod(S, 'ring', front(np.array([(.002, y), (.25, y), (.46 if y < .48 else .52, y)])), [None, None, [(-.0075, .004), (.0075, .004)]], 'bright', 'front', 2, 'grille', cap=False)]
        return out
    room, low = (K.narrowed('ring', R[k], .003) for k in ('grille', 'net'))
    for Y_, g, z1, h, deep in ((BARS, room, .60, .0066, .007), (LOWER, low, .60, .0050, .012)):
        for y in Y_:
            z = np.linspace(.001, z1, 40); q = front(np.stack([z, 0 * z + y], 1)); q[0] = q[1] + (q[0] - q[1]) * 1.2
            if level == 0: L = bits.blade(c, q, g, front='chrome', role='slat', high=h, deep=.040, face=deep, step=.10, fine=1, name='front'); under = bits.blade(c, q - [0, h * .85], g, front='slat', role='slat', high=h * .8, deep=.040, face=deep + .010, step=.14, fine=1, name='front'); L += under
            else: L = bits.blade(c, q, g, front='bright', role='slat', high=h, face=-.003, step=.25, fine=0, name='front')
            out += [dict(p, P=np.where((np.arange(3) == 2) & (np.abs(p['P']) < .008), 0, p['P'])) for p in L]
    w = .0042
    for z in RIBS if level == 0 else ():
        for region, y0, y1 in ((room, .39, .67), (low, .22, .36)):
            t = np.linspace(y0, y1, 50); q = front(np.stack([np.full(50, z) - .010 * (z / .4), t], 1)); q = q[[region.contains(Point(p)) for p in q]]
            if len(q) < 4: continue
            q = q[np.linspace(0, len(q) - 1, 4).round().astype(int)]; P, N = c.at(q); face = P + [.0015, 0, 0]; s = np.array([0, 0, 1.]); out.append(sheet('slat', np.stack([face - s * w, face + s * w], 1), name='front', out=lambda P: np.tile([-1., 0, 0], (len(P), 1))))
            for k in (-1, 1): out.append(sheet('slat', np.stack([face + s * k * w, face + s * k * w + [.040, 0, 0]], 1)[[0, -1]], name='front', out=lambda P, k=k: np.tile([0., 0, k], (len(P), 1))))
    return [dict(p, part='grille') for p in out]


def oval(at, half, way, name, level):
    """a plain bright oval with a dark field, in the middle of the car"""
    n = (22, 12)[level]; t = np.arange(n) * 2 * np.pi / n; ring_ = lambda k, d: np.stack([np.full(n, at[0] + way * d), at[1] + half[1] * k(np.sin(t), half[1]), half[0] * k(np.cos(t), half[0])], 1); by = lambda e: (lambda v, h: v * (h - e) / h); rows = [(by(0), -.010), (by(0), .003), (by(.0045), .0065), (by(.0090), .0040)]; out = lambda P: np.tile([way, 0., 0], (len(P), 1)) + (P - [at[0], at[1], 0]) * [0, 12, 12]
    return [dict(sheet('chrome', np.stack([ring_(k, d) for k, d in (rows if level == 0 else rows[1:])], 1), True, name, out), part='badge'), dict(sheet('gloss', np.stack([ring_(by(.0090), .0040), ring_(lambda v, h: v * .002, .0065)], 1), True, name, lambda P: np.tile([way, 0., 0], (len(P), 1))), part='badge')]


# ---- fittings
def grip(S, x, y, tilt, name, level, length=.232):
    """a handle: a broad flat bar that springs from the skin at both ends and stands free over its bowl"""
    k, n = ((9, 10), (5, 6))[level]; s = np.sin(np.linspace(-np.pi / 2, np.pi / 2, k)); u = s * length / 2; q = S.body.uv(bits.lift(S, np.stack([x + u, y + u * tilt], 1))); X, N = S.body.at(q); out = unit(N.mean(0) * [0, 0, 1]); mid = np.stack([np.interp(s, [-1, 1], [X[0, i], X[-1, i]]) for i in range(3)], 1); off = .022 * (1 - np.abs(s) ** 4) - .004; up = unit(np.cross(out, unit(mid[-1] - mid[0]))); up *= np.sign(up[1]); end = (1 - np.abs(s) ** 6) ** .5; shut = np.where(np.abs(s) > .999, .01, 1.)  # both ends run to a point inside the skin: no open tube
    return [bits.tube('paint', mid + out * off[:, None], up, out, .0170 * (1 - .15 * s) * (.35 + .65 * end) * shut, .0085 * (.2 + .8 * end) * shut, .7, n, name)]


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
    if level < 2: one += [p for (at, half, way), n in zip(BADGE.values(), ('front', 'lid')) for p in oval(at, half, way, n, level)]
    P, N = S.body.at(V['top'](np.array([[a, z] for a in (2.842, 2.858) for z in (.002, .10, .20)]))); P, N = P - N * .012, N.copy(); P[[0, 3], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, N[0]), name='back', piece='lamp', part='stop'))  # the third brake lamp, behind the upper edge of the rear glass
    front = bits.plate(PLATE['F'], True, name='front', deep=.034); rear = [dict(p, piece='plate') for p in bits.plate(PLATE['R'], False, name='rear', deep=.030)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        two += [dict(p, part='handle') for h in 'FR' for p in grip(S, *GRIP[h], 'door' + h, level)]; one += [dict(p, part='fin', role='gloss') for p in bits.fin(S, 2.645, fine=fine, long=.170, tall=.062, half=.030)] + ([dict(p, part='wiper') for p in wipers(S, fine)] if level == 0 else [])
    if level == 0: K = Sheets(S, .2, 0, 1, 0, .0006, .002); g = Polygon(V['flank'](np.array(panels.FLAP))).buffer(0).buffer(-.030).buffer(.030, quad_segs=5).simplify(.0008); K.ribbon('gap', 'body', np.array(g.exterior.coords), .0042, -.0010, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if not p.get('right')]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .2, .389, .515, .620, .70], [.342, .347, .363, .386, .418, .447]) + d * .87; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.56, -.015), (.20, .025)], [(.53, .020), (-.06, .034)], fine=fine, high=.008) + bits.wiper(screen, [(.02, -.015), (-.32, .022)], [(-.10, .014), (-.56, .026)], fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """five groups of spokes. The bright faces are cut flat; the dark ones lie behind them"""
    r0, r1 = .055, .210; L = []; depth = lambda r: s['face'] - .020 + (s['width'] / 2 - .0135 - s['face'] + .020) * smooth((np.asarray(r) - r0) / (r1 - r0) * .9 + .1)
    for i in range(5):
        a = 2 * np.pi * i / 5; up, right = np.array([0, np.cos(a), np.sin(a)]), np.array([0, np.sin(a), -np.cos(a)]); flat = lambda q: right * np.asarray(q)[:, :1] + up * np.asarray(q)[:, 1:]; at = lambda q, back=0.: np.c_[depth(np.hypot(*np.asarray(q).T)) - back, np.zeros((len(q), 2))] + flat(q)
        def spoke(q, wide, role, back, deep, sides=(-1, 1)):
            """a bar along places q, wide to both sides, its face `back` behind the bright plane, its flanks `deep`"""
            q = np.array(q, float); wide = np.asarray(wide, float); d = unit(np.gradient(q, axis=0)); n = np.stack([d[:, 1], -d[:, 0]], 1); e = {k: q + n * wide[:, None] * k for k in (-1, 1)}; L.append(sheet(role, np.stack([at(e[-1], back), at(e[1], back)], 1), name='arm', out=lambda P: np.tile([1., 0, 0], (len(P), 1))))
            for k in sides if not level else (): L.append(sheet('alloy', np.stack([at(e[k], back), at(e[k] + n * k * .003, deep)], 1), name='arm', out=lambda P, v=flat(n) * k: np.repeat(v, 2, 0)))
        B, C = np.array(BENT), np.array(STRAIGHT); spoke(B[:, :2], B[:, 2], 'cutface', 0, .042); spoke(C[:, :2], C[:, 2], 'cutface', 0, .012)
        spoke(C[:, :2] + [[.012, 0], [.014, 0], [.012, -.004]], [.011, .012, .009], 'alloy', .010, .046)  # the dark shoulder beside the straight line
        K_ = np.array(BLADE); mid, half = K_[:, :2], K_[:, 2]; spoke(mid, half, 'alloy', .008, .046)  # the short spoke, from the rim to the bent line of the next group
        F = np.array(CUT); L.append(dict(role='cutface', P=at(F), N=np.tile([1., 0, 0], (len(F), 1)), F=turn_to(np.array([[0, k, k + 1] for k in range(1, len(F) - 1)]), at(F), [1., 0, 0]), name='arm'))  # its bright end
        if level: continue
        L.append(sheet('alloy', np.stack([at(F[[1, 2]]), at(F[[1, 2]], .012)], 1), name='arm', out=lambda P, v=right: np.tile(v, (len(P), 1)))); L.append(sheet('alloy', np.stack([at(F[[0, 2]]), at(F[[0, 2]], .012)], 1), name='arm', out=lambda P, v=right: np.tile(-v, (len(P), 1))))
        q = np.array([(-.002, .075), (-.0045, .150), (-.046, .205), (.031, .207), (.012, .135)]); L.append(dict(role='alloy', P=at(q, .012), N=np.tile([1., 0, 0], (5, 1)), F=turn_to(np.array([[0, 1, 4], [1, 2, 3], [1, 3, 4]]), at(q, .012), [1., 0, 0]), name='arm'))  # what fills the V between the two lines
        b = np.pi / 5; hole = (right * np.sin(b) + up * np.cos(b)) * .042; t = np.arange(8) * np.pi / 4; o = hole + right * np.cos(t)[:, None] * .0115 + up * np.sin(t)[:, None] * .0115; x = lambda v: np.array([v, 0, 0]); L.append(dict(role='void', P=o + x(depth(.042) + .0012), N=np.tile([1., 0, 0], (8, 1)), F=turn_to(np.array([[0, k, k + 1] for k in range(1, 7)]), o + x(0), [1., 0, 0]), name='arm')); c = hole + right * np.cos(t[::2])[:, None] * .0065 + up * np.sin(t[::2])[:, None] * .0065
        L.append(dict(role='iron', P=c + x(depth(.042) + .003), N=np.tile([1., 0, 0], (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), c + x(0), [1., 0, 0]), name='arm'))  # the hollow of a wheel nut and the nut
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
PAN = [-.85, -.45, 0, 2.40, 2.80, 3.20, 3.75], [.215, .195, .175, .200, .245, .285, .330]  # how high the pan lies along the car (x, y)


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
    doors = [biggest(B[k] - B['wheels'].buffer(.018)) for k in ('doorF', 'doorR')]  # where a door reaches the opening for the wheel its frame stays behind the house of the wheel
    for F in doors: F = F.simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame')
    for F, name in zip(doors, ('doorF', 'doorR')):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(.004).buffer(-.002, join_style='mitre'), .006, .036, name)
        if level == 0: F = F.simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.050, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = unary_union([R[k] for k in ('lid', 'lidlow', 'strip', 'blade')]).buffer(1e-4)
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in (lambda o: getattr(o, 'geoms', [o]))(g.boundary - rest[chart].buffer(2e-3))])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .065), ('body', B['lid'], 'lid', .022, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the lid: a painted edge, and a mat of felt within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, g & edge, depth=d, name=name, **plain); K.cut('felt', chart, (g - edge).simplify(fine), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.016, cap_style='flat') for q in ([(-.62, .20), (.12, .16)], [(-.50, .46), (.14, .50)], [(-.26, .002), (-.26, .60)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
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
    quad([(low[0][0], y0, .455), (low[0][0], y0, -.455), (high[0][0], y1, -.455), (high[0][0], y1, .455)], (1, 0, 0)); quad([(3.80, y0, .47), (3.80, y0, -.47), (3.80, .635, -.47), (3.80, .635, .47)], (-1, 0, 0)); quad([(.60, .20, .82), (.60, .20, -.82), (.54, .60, -.82), (.54, .60, .82)], (1, .08, 0)); quad([(.54, .60, .82), (.54, .60, -.82), (.50, .90, -.72), (.50, .90, .72)], (1, .08, 0)); return A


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
    'F': [('interior', 0.06, [(0.648, 0.857), (1.608, 0.897), (1.639, 0.967), (0.69, 0.93)]), ('field', 0.05, [(0.669, 0.677), (1.587, 0.702), (1.608, 0.884), (0.648, 0.844)]), ('silver', 0.056, [(0.69, 0.812), (1.597, 0.85), (1.597, 0.862), (0.69, 0.825)]), ('interior', 0.1, [(0.859, 0.602), (1.576, 0.652), (1.587, 0.724), (1.154, 0.707), (0.859, 0.667)]), ('interior', 0.075, [(0.901, 0.332), (1.555, 0.347), (1.523, 0.477), (0.964, 0.467)]), ('ridge', 0.052, [(0.69, 0.372), (0.827, 0.372), (0.827, 0.512), (0.69, 0.512)])],
    'R': [('interior', 0.06, [(1.753, 0.907), (2.602, 0.937), (2.664, 0.997), (1.774, 0.972)]), ('field', 0.05, [(1.743, 0.717), (2.374, 0.737), (2.54, 0.917), (1.753, 0.894)]), ('silver', 0.056, [(1.764, 0.86), (2.498, 0.883), (2.509, 0.895), (1.764, 0.872)]), ('interior', 0.1, [(1.774, 0.642), (2.312, 0.677), (2.374, 0.747), (2.022, 0.737), (1.774, 0.704)]), ('interior', 0.075, [(1.753, 0.357), (2.084, 0.372), (2.167, 0.482), (1.753, 0.467)])]}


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
CABIN = dict(seats=[(1.36, .520, .365, .235), (1.36, .520, -.365, .235)], bench=(2.30, .545, .470), dash=[(.46, .930), (.68, .985), (.84, .955), (.87, .80), (.77, .62), (.62, .45)], wheel=(.935, .895, .365, .183, .42), floor=(.62, 2.70, .27, .63), console=1.26, rests=.30)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .54, z), floor=.27, feet=((f, .345, z + .09), (f, .345, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.36, .365, .79), ('passenger', 'right', 'FR', 1.36, -.365, .84), ('rear_left', 'left', 'RL', 2.26, .36, 1.72), ('rear_right', 'right', 'RR', 2.26, -.36, 1.72))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    face([(.44, .925, .72), (.44, .925, -.72), (1.0, .93, -.80), (2.60, 1.0, -.72), (3.44, 1.06, -.50), (3.44, 1.06, .50), (2.60, 1.0, .72), (1.0, .93, .80)], (0, 1, 0))
    for x0, x1, y, z, w, k in ((1.56, 1.66, 1.18, .365, .20, .13), (1.56, 1.66, 1.18, -.365, .20, .13), (2.60, 2.70, 1.15, 0, .56, .48)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, .90, z + w), (x0, .90, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, .90, z + w), (x1 + .02, .90, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); u0, u1 = .52, 3.40; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .034), ('back', .036))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest(B['side'] & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035)] + [('body', rest(B[n], clear[n]), 'cabin', 'interior', .035) for n in clear] + [('body', rest(B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(2.68, .985, .68), (2.68, .985, -.68), (3.47, 1.050, -.52), (3.47, 1.050, .52)], (0, 1, 0))  # the shelf behind the back seat
    plane([(.36, .925, .72), (.36, .925, -.72), (.52, .935, -.72), (.52, .935, .72)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    x0, x1, y, wide = CABIN['floor']; x0, x1 = x0 - .06, 2.38; plane([(x0, y, wide), (x1, y, wide), (x1, y + .07, .80), (x0, y + .07, .80)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.38, .27, .80), (2.42, .55, .855), (2.58, .745, .862), (2.84, .775, .862), (3.36, .775, .830)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .46), (*c[:2], .46), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
