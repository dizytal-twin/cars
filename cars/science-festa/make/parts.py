"""What is not cut from the skin: the bars of the grille, mirrors, handles, roof rails, the spoiler, plates, wheels, the wheel houses and the pan, what an open door shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, TYRE, far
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

WHEEL = dict(radius=RADIUS, width=TYRE, rim=.2495, face=.094, hub=.052, disc=.165)  # 19 inch
SPOKE = [(.050, .0125, .0125 - .0045, -.020), (.100, .0120, .0075, -.014), (.148, .0165, .0110, -.007), (.170, .0270, 0., -.004), (.2465, .0400, 0., None)]  # one of ten: distance from the axle, half its width, where the bright band along its edge ends inwards (0: the whole face is bright), how far its face lies behind the foremost place (None: at the rim)
PLATE = dict(F=.548, R=.962)  # y of their middle; the skin says how far out they are
MIRROR = dict(at=(.785, 1.156, 1.028), size=(.165, .086, .112), foot=(.690, 1.060, .060))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there
PIPE = dict(at=(3.86, .292, -.52), radius=.028)  # the end of the exhaust, hidden under the bumper, on the right
BADGE = dict(hood=(-.829, 0., .034, .064), lid=(1.118, 0., .030, .056))  # where the maker's badge sits: only a plain oval (x or y, z, half its height, half its width)
RAIL = [(1.375, 1.678), (1.41, 1.700), (1.47, 1.728), (1.60, 1.746), (1.90, 1.758), (2.35, 1.763), (2.80, 1.757), (3.15, 1.744), (3.38, 1.729), (3.48, 1.712), (3.535, 1.690)]  # the bar on the roof (x, y)


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.6), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2))), behind=View(K, b, Z, Y, lambda P: (P[..., 0] > 3.80) & (row > S.row(6.8))))


# ---- in front
PITCH, ROW, NODES = .070, .078, .838  # the lattice of the grille: how broad a cell is at the top, how far the rows of nodes lie apart, how high the first row under the points is
POINTS = [(0, .910), (.17, .907), (.24, .899), (.285, .896), (.45, .899), (.62, .912)]  # (z, y) where the upper points end, a finger under the hood and the bright line


def bars(S, R, level):
    """the grille is one moulded lattice: straight bars that turn at every node and touch the next bar there, so that tall diamonds stand side by side. A cell is drawn once and repeated: the points of the top row stand at 0, 1, 2 .. cells from the middle, the nodes of the next row half way between, and so on down; downwards the cells draw together a little, as the opening does. The bars of the top row are the broadest and stand out most"""
    if level == 2: return []
    c = S.ring; front = views(S)['front']; mid = LineString(Sheets(S).middle(c)[0]); room = (R['grille'].buffer(-.003) | (R['grille'] & mid.buffer(.006))) - (R['high'].buffer(.012) if 'high' in R else Polygon()); out = []
    node = lambda k, i: (lambda z: np.array([z, np.interp(z, *np.array(POINTS).T) if k == 0 else NODES - ROW * (k - 1)]))((i + (k % 2) / 2) * PITCH * (1 - .045 * k))
    for k in range(3):
        for i in range(11):
            for j in ((i, i - 1) if k % 2 == 0 else (i, i + 1)):
                if j < 0: continue
                a, b = node(k, i), node(k + 1, j); q3 = np.stack([a, (a + b) / 2 + [np.sign(b[0] - a[0]) * .0035, 0], b]) if k == 0 and level == 0 else np.stack([a, b]); g = LineString(front(np.maximum(np.vstack([u + (v - u) * np.linspace(0, 1, 9)[:-1, None] for u, v in zip(q3, q3[1:])] + [q3[-1:]]), [4e-4, 0]))) & room
                for l in getattr(g, 'geoms', [g]):
                    if l.is_empty or not hasattr(l, 'coords') or l.length < .012: continue
                    m = 3 if k == 0 and level == 0 else 2; q = np.array([l.interpolate(v, normalized=True).coords[0] for v in np.linspace(0, 1, m)]); P, N = c.at(q); d = unit(np.gradient(P, axis=0)); side = unit(np.cross(d, N)); w = np.linspace(.0052, .0036, m)[:, None] if k == 0 else np.full((m, 1), .0026); lift = np.linspace(.004, .010, m)[:, None] if k == 0 else np.full((m, 1), .010)
                    if level: out.append(sheet('chrome', np.stack([P + N * .004 - side * w * 1.2, P + N * .004 + side * w * 1.2], 1), name='front', out=lambda P, N=N: np.repeat(N, 2, 0))); continue
                    edge = P - N * lift; out.append(sheet('chrome', np.stack([edge - side * w - N * .009, edge, edge + side * w - N * .009], 1), name='front', out=lambda P, N=N: np.repeat(N, 3, 0)))
    for p in out:
        on = np.abs(p['P'][:, 2]) < 6e-4; p['P'][on, 2] = 0
    return [dict(p, part='grille') for p in out]


def slats(S, R, level):
    """the lower opening: three flat bars across and the cover of the radar in the middle"""
    if level: return []
    c = S.ring; front = views(S)['front']; room = R['net'].buffer(-.002); out = []
    for y in (.436, .407, .378): z = np.linspace(.002, .60, 16); g = LineString(front(np.stack([z, np.full(16, y)], 1))) & room; l = max(getattr(g, 'geoms', [g]), key=lambda v: v.length); q = np.array([l.interpolate(v, normalized=True).coords[0] for v in np.linspace(0, 1, 8)]); P, N = c.at(q); P = P - N * .016; P[0, 2] = 0; out.append(sheet('slat', np.stack([P - [0, .004, 0], P + [0, .004, 0]], 1), name='front', out=lambda P, N=N: np.repeat(N, 2, 0)))
    q = front(np.array([[.002, .375], [.070, .375], [.070, .450], [.002, .450]])); P, N = c.at(q); P = P - N * .008; P[[0, 3], 2] = 0; out.append(dict(role='gloss', P=P, N=N, F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), P, N[0]), name='front')); return [dict(p, part='net') for p in out]


# ---- fittings
def mirror(S, level):
    """a painted shell with round edges, black below, on a flat black foot on the door"""
    at, (L, h, w), (x, y, long) = np.array(MIRROR['at']), MIRROR['size'], MIRROR['foot']; m, n = ((6, 16), (3, 10), (3, 8))[level]; s = np.sin(np.linspace(0, np.pi / 2, m)); t = np.arange(n + 1) * 2 * np.pi / n; sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; name = 'doorF'
    def ring(s, grow=1.):
        k = (1 - s ** 2.5) ** .55 * grow; a, b = sgn(np.sin(t), .70), sgn(np.cos(t), .66)
        return np.stack([at[0] - L * s + .034 * b * (1 - s) + .008 * a * (1 - s), at[1] + h * k * a * (1 - .16 * b) - .010 * b * k - .012 * s, at[2] + w * k * b - .024 * s], -1)
    G = np.stack([ring(v) for v in s], 1); mid = at - [L * .35, 0, 0]; up = sgn(np.sin(t), .70); low = np.nonzero(up <= -.55)[0]; order = np.r_[low[-1]:n + 1, 1:low[0] + 1]; out = lambda P: P - mid; back = lambda P: np.tile([1., 0, 0], (len(P), 1))
    parts = [bits.sheet('paint', G[order], name=name, out=out), bits.sheet('gloss', G[low[0]:low[-1] + 1], name=name, out=out)]; lip = np.stack([ring(0), ring(0, .95) + [-.001, 0, 0], ring(.05, .92)], 1); parts.append(bits.sheet('gloss', lip, name=name, out=lambda P: back(P) + (mid - P) * 3)); face = ring(.045, .925); c = face[:-1].mean(0); parts.append(bits.sheet('mirror', np.stack([face, np.tile(c, (n + 1, 1))], 1), name=name, out=back))
    X_, N = S.body.at(S.body.uv(bits.lift(S, np.array([[x, y]])))); X_, N = X_[0], N[0]; end = at + [-L * .42, -h * .78, -w * .30]; k = np.linspace(0, 1, (4, 2, 2)[level])[:, None]; go = (X_ - N * .016) * (1 - k) + end * k
    parts.append(bits.tube('gloss', go, [1, 0, 0], unit(np.cross(end - X_, [1., 0, 0])), long + (.052 - long) * k[:, 0] ** .7, np.interp(k[:, 0], [0, 1], [.030, .022]), .6, (8, 6, 6)[level], name)); return parts


def moulding(S, level):
    """the two bright mouldings of the front: the sill of the grille and the band over the lower opening. Each is one pressed strip, round across, so that somewhere on it the sky always shows; it lies on the bright field that panels.py cuts for it. Given by its two edges (z, y)"""
    if level == 2: return []
    front = views(S)['front']; out = []; n, m = ((30, 5), (8, 3))[level]
    for part, high, a, b in (('grille_sill', .0075, [(0, .681), (.130, .6805), (.215, .662), (.386, .6655), (.425, .675), (.460, .699)], [(0, .659), (.100, .659), (.180, .652), (.235, .632), (.386, .636), (.452, .643), (.477, .662)]),
                             ('intake_band', .0060, [(0, .465), (.25, .464), (.453, .456), (.507, .428), (.560, .377)], [(0, .480), (.25, .479), (.457, .471), (.520, .440), (.583, .388)])):
        def along_(q): q = np.array(q, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t = np.linspace(0, 1, n) * s[-1]; return np.stack([np.interp(t, s, q[:, k]) for k in (0, 1)], 1)
        A, B_ = along_(a), along_(b); t = np.linspace(0, 1, m); q = A[:, None] * (1 - t[:, None]) + B_[:, None] * t[:, None]; q[0, :, 0] = 4e-4
        P, N = S.ring.at(front(q.reshape(-1, 2))); end = np.minimum(1, np.minimum(np.arange(n)[::-1], 99) / 2)[:, None, None]; P = P.reshape(n, m, 3) + N.reshape(n, m, 3) * (.0012 + high * np.sin(np.pi * t)[:, None] ** .8 * end); P[0, :, 2] = 0
        out.append(dict(sheet('chrome', P, name='front', out=lambda P, N=N: N.reshape(-1, 3)), part=part))
    return out


def rails(S, level):
    """the bar on each side of the roof, on three feet"""
    q = np.array(RAIL)[(slice(None) if level == 0 else [0, 2, 5, 8, 10])]; z = np.interp(q[:, 0], [1.38, 3.535], [.592, .549]); C = np.c_[far(q[:, 0]), q[:, 1] - .016, z]; k = np.r_[.45, np.ones(len(q) - 2), .45]; out = [bits.tube('bright', C, [0, 0, 1], unit(np.cross(unit(np.gradient(C, axis=0)), [0, 0, 1.])), .0175 * k, .0105 * k, .8, (8, 5, 4)[level], 'roof')]
    if level == 0:
        for x, l in ((1.425, .060), (2.42, .045), (3.475, .060)): y = np.interp(x, *np.array(RAIL).T); z = np.interp(x, [1.38, 3.535], [.592, .549]); out.append(bits.tube('trim', np.array([[far(x), y - .082, z], [far(x), y - .016, z]]), [1, 0, 0], [0, 0, 1], [l * 1.3, l], [.016, .012], .5, 6, 'roof'))
    return [dict(p, part='roof_rail') for p in out]


def spoiler(S, level):
    """the painted end of the roof that stands out over the rear glass, with the third brake lamp under its lip: half of it"""
    V = views(S)['top']; z = np.array(([.0005, .15, .27, .38, .48, .56, .615, .650], [.0005, .27, .50, .640], [.0005, .45, .640])[level]); q = lambda x, d: (lambda p: p[0] + p[1] * d)(S.body.at(V(np.stack([far(x), z], 1)))); t = np.clip(z / .65, 0, 1)
    a = q(3.670 - .070 * t ** 5 - .03 * t ** 2, .0004); b = q(3.805 - .110 * t ** 4 - .015 * t ** 2, -.004); lip = np.stack([far(3.905 - .055 * t ** 2 - .145 * t ** 6), 1.634 - .062 * t ** 2 - .030 * t ** 6, z], 1); d = .5 * (1 - t ** 8); mid = (a + lip) / 2 + np.stack([0 * z, .010 * (1 - t ** 6), 0 * z], 1); low = lip + np.stack([-.010 * (1 - t ** 8), -.030 * (1 - .6 * t ** 6), 0 * z], 1); under_ = (low + b) / 2 + np.stack([0 * z, .012 * (1 - t ** 6), 0 * z], 1); up = lambda P: np.tile([.15, 1., 0], (len(P), 1)); G = [a, mid, lip] if level < 2 else [a, lip]
    out = [sheet('paint', np.stack(G, 1), name='lid', out=up), sheet('paint', np.stack([lip, low], 1), name='lid', out=lambda P: np.tile([1., -.2, 0], (len(P), 1))), sheet('gloss' if level else 'paint', np.stack([low, under_, b] if level == 0 else [low, b], 1), name='lid', out=lambda P: np.tile([0, -1., 0], (len(P), 1)))]
    for p in out:
        k = p['P'][:, 2] < 1e-3; p['P'][k, 2] = 0; p['N'][k, 2] = 0; p['N'] = unit(p['N'])
    zs = np.array([0, .13, .255]); at = lambda A, k: np.stack([np.interp(zs, z, A[:, i]) for i in (0, 1)] + [zs], 1) + [.0025, 0, 0]; A, B_ = at(lip, 0), at(low, 0); u = A * .86 + B_ * .14; v = A * .10 + B_ * .90; out.append(dict(sheet('light_stop', np.stack([u, v], 1), name='lid', out=lambda P: np.tile([1., 0, 0], (len(P), 1))), piece='lamp', part='stop')); return [dict(p, part=p.get('part', 'spoiler')) for p in out]


def disc(K, chart, view, name, role, by, region, grow=1., part='badge'):
    """a flat oval on the skin in the middle of the car: its left half"""
    a, _, h, w = BADGE[name]; t = np.linspace(-np.pi / 2, np.pi / 2, 11); u, v = a + h * grow * np.sin(t), np.maximum((w - h * (1 - grow)) * np.cos(t), 1e-4); q = np.stack([u, v], 1) if name == 'hood' else np.stack([v, u], 1); g = Polygon(view(q)).buffer(0) & region; k = len(K.parts); K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=by, follow=False, name=name); K.parts[k:] = [dict(p, part=part) for p in K.parts[k:]]


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += bars(S, R, level) + moulding(S, level) + slats(S, R, level) + rails(S, level) + spoiler(S, level); two += of('mirror', mirror(S, level)); K = Sheets(S, .5, 0, 1, 0, 2e-4, .004); band = unary_union([R['tail_lid'], R['lid']]).buffer(1e-4)
    if level < 2:
        for n, c, v, g in (('hood', 'body', V['top'], B['hood']), ('lid', 'ring', V['back'], band)): disc(K, c, v, n, 'chrome', -.0020, g); disc(K, c, v, n, 'gloss', -.0032, g, .86)
    two += K.parts; face = lambda view, y, z=.24: S.ring.at(view(np.array([[a, y + b] for a in (.002, z) for b in (-.05, 0, .05)])))[0][:, 0]
    front = bits.plate((face(V['front'], PLATE['F']).min() - .013, PLATE['F']), True, name='front', deep=.055); rear = [dict(p, piece='plate') for p in bits.plate((face(V['back'], PLATE['R']).max() + .004, PLATE['R']), False, name='lid', deep=.030)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        x, y, z = PIPE['at']; one.append(dict(bits.tube('iron', np.array([[x - .30, y + .01, z], [x, y, z]]), [0, 0, 1], [0, 1, .0], PIPE['radius'], PIPE['radius'], 1., (10, 6)[level], 'rear'), part='exhaust'))
        two += [dict(p, part='handle') for h in 'FR' for p in bits.handle(S, *GRIP[h], 'door' + h, fine, .235, 'paint')]; one += [dict(p, part='fin') for p in bits.fin(S, far(3.405), fine=fine, long=.170, tall=.066, half=.026)] + ([dict(p, part='wiper') for p in wipers(S, fine)] if level == 0 else [])
        two += arm(S, level)
    if level == 0:
        K = Sheets(S, .2, 0, 1, 0, .0006, .002); line = lambda q, r: np.array(Polygon(q).buffer(0).buffer(-r).buffer(r, quad_segs=5).simplify(.0008).exterior.coords); K.ribbon('gloss', 'body', line(V['flank'](dense(panels.out_(panels.FLAP))), .030), .0036, -.0026, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if not p.get('right')]  # over the tank, on the left only
        K = Sheets(S, .2, 0, 1, 0, .0006, .002); q = np.array([(.0005, .738), (.215, .738), (.246, .728), (.240, .700), (.205, .672), (.0005, .669)]); K.ribbon('gloss', 'ring', V['back'](np.vstack([a + (b - a) * np.linspace(0, 1, 5)[:-1, None] for a, b in zip(q, q[1:])] + [q[-1:]])), .0034, -.0024, name='lid', step=.05); g = Polygon(V['back'](np.array([(.0005, .712), (.180, .712), (.172, .686), (.0005, .684)]))).buffer(0) & R['lid']; K.cut('shadow', 'ring', g, gap=0, edge=0, skirt=0, corner=0, depth=-.0020, follow=False, name='lid'); two += [dict(p, part='grip') for p in K.parts]  # the hollow one lifts the tailgate by
    return two, one


ARM = (2.86, 1.080)  # where the middle hinge of the sliding door stands in its rail while the door is shut (x, y)


def arm(S, level):
    """the middle hinge: a bracket that runs in the rail on the side; it shows when the door is open"""
    P, N = S.body.at(S.body.uv(bits.lift(S, np.array([ARM])))); P, N = P[0], N[0]; n = (6, 4)[level]; a = P - [0, 0, .030]; return [dict(bits.tube('steel', np.array([a, a + [-.045, 0, 0], a + [-.10, 0, -.008]]), [0, 1, 0], [0, 0, 1], [.0050, .0060, .024], [.022, .012, .008], .5, n, 'arm'), part='arm')]


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .2, .324, .50, .666, .79], [.012, .030, .062, .115, .175, .232]) + d * .90; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.66, -.015), (.30, .022)], [(.62, .018), (-.04, .030)], fine=fine, high=.008) + bits.wiper(screen, [(.06, -.015), (-.36, .022)], [(-.10, .014), (-.68, .024)], fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """ten spokes: a thin stem with two bright lines that opens into a broad bright foot at the rim; what lies between is dark"""
    A = np.array([(*q[:3], q[3] if q[3] is not None else 0) for q in SPOKE]); x = s['face'] + A[:, 3]; x[-1] = s['width'] / 2 - .016; pick = [0, 1, 2, 3, 4] if level == 0 else [0, 2, 4]; A, x = A[pick], x[pick]; k = len(A); out = lambda P: np.tile([1., 0, 0], (len(P), 1)); L = []
    for i in range(10):
        a = 2 * np.pi * (i + .5) / 10; mid, across = np.array([0, np.cos(a), np.sin(a)]), np.array([0, -np.sin(a), np.cos(a)]); at = lambda w, back=0.: np.c_[x - back, np.zeros((k, 2))] + mid * A[:, :1] + across * np.asarray(w)[:, None]; w, v = A[:, 1], A[:, 2]
        if level: L += [sheet('cutface', np.stack([at(-w), at(w)], 1)[1:], name='arm', out=out), sheet('alloy', np.stack([at(-w), at(w)], 1)[:2], name='arm', out=out)]; continue
        for u in (-1, 1): L += [sheet('cutface', np.stack([at(w * u), at(v * u)], 1), name='arm', out=out), sheet('alloy', np.stack([at(w * u), at(w * .9 * u, .040)], 1), name='arm', out=lambda P, u=u: np.tile(across * u, (len(P), 1)))]
        L.append(sheet('alloy', np.stack([at(-v, .004), at(v, .004)], 1)[:4], name='arm', out=out))
    return L


def wheel(level):
    """x out of the car, its middle at the origin. level 0 and 1: the nodes of LOD0 and LOD1; 2: a part of the body of LOD2"""
    s = WHEEL
    if level == 2: return wheels.wheel(dict(wheels.MIDDLE, **s), 3)
    fine, n = 1 - level, (28, 11)[level]; f, r = s['face'], s['hub']; out = lambda q: q * [0, .5, .5] + [.05, 0, 0]
    if fine: R_, r_, w = s['radius'], s['rim'], s['width'] / 2; h = R_ - r_; side = [(w - .012, r_ + .001), (w - .004, r_ + .014), (w + .001, r_ + h * .48), (w - .008, r_ + h * .84), (w - .025, R_ - .001)]; q = np.array(side + [(-a, b) for a, b in (side[4], side[3], side[0])]).T; L = [turned('tyre', *q, n, lambda q: q * [.6, 1, 1], 'tyre')]
    else: L = wheels.tyre(s, n, fine)
    L += [dict(p, role='cutface' if p['name'] == 'lip' else 'barrel') for p in wheels.rim(s, n, fine)] + arms(s, level); L.append(turned('liner', [.03 - s['width'] / 2] * 2, [s['rim'] + .004, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner'))  # seen from under the car the wheel is closed
    if not fine: return L + [turned('alloy', [f - .017, f - .022], [.0002, r], 8, out, 'hub'), turned('liner', [.02, .02], [.0002, s['rim'] - .02], 12, lambda q: np.array([1., 0, 0]), 'back')]
    for i in range(5): a = 2 * np.pi * i / 5; c = np.array([0, np.cos(a), np.sin(a)]) * .052; L.append((lambda p: dict(p, P=p['P'] + c))(turned('bright', [f - .0155, f - .019], [.0001, .0095], 6, out, 'nut')))
    return L + [turned('gloss', [f - .012, f - .0145], [.0002, .032], 10, out, 'cap'), turned('alloy', [f - .0145, f - .019, f - .060], [.032, r + .012, r + .016], 12, out, 'hub'), turned('iron', [.030, .030, .012], [.060, s['disc'] - .002, s['disc']], 16, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc'), turned('liner', [.002, .002], [s['disc'] - .004, s['rim'] - .024], 16, lambda q: np.array([1., 0, 0]), 'back')]


# ---- below and inside
PAN = [-.85, -.45, 0, .45, 2.60, 3.10, 3.60, 4.10], [.205, .200, .215, .238, .238, .235, .250, .285]  # how high the pan lies along the car (x, y)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); inner = .56; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        t = np.linspace(-.40, np.pi + .40, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - ARCH; q = HUB[h] + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[HUB[h] + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .55)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .004); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > 8e-3]); j = (k + 1) % n
    K.add('trim', np.concatenate([P - N * top, P - N * floor]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]), 'frame')


PANES = ('pane_S', 'pane_F', 'pane_R', 'pane_Q')


def opened(S, B, R, level):
    """what an open door, hood or tailgate shows: the frames of the doors, the inner side of the lids, the tray under the hood, the floor and the sides of the boot"""
    step, fine, sag = ((.8, .009, .014), (1., .022, .020))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); W = unary_union([B[k] for k in PANES]); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    def edged(*a):
        """the side of an opening whose edge follows the skin closely: between two of its points it is a straight line, and where the side is creased it would come through"""
        old, K.fine = K.fine, .0045 if level == 0 else fine; K.wall(*a); K.fine = old
    for F in (B['doorF'], B['doorR']): F = F.simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame')
    for F, name in ((B['doorF'], 'doorF'), (B['doorR'], 'doorR')):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(.004).buffer(-.002, join_style='mitre'), .006, .036, name)
        if level == 0: F = F.simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.050, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = unary_union([R['lid'], R['tail_lid']]).buffer(1e-4); clear = panels.filled(K, biggest(K.narrowed('body', B['back'], .050) & B['back']), B['back']); clear = clear | (clear.buffer(.012) & LineString(K.middle(S.body)[0]).buffer(.015))
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in (lambda o: getattr(o, 'geoms', [o]))(g.boundary - rest[chart].buffer(2e-3))])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .065), ('body', B['gate'], 'lid', .024, .045), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the tailgate: a painted edge, and felt within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); g = g - clear if name == 'lid' and chart == 'body' else g; K.cut('paint', chart, g & edge, depth=d, name=name, **plain); K.cut('felt', chart, (g - edge).simplify(fine), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.016, cap_style='flat') for q in ([(-.62, .20), (-.12, .16)], [(-.50, .52), (-.06, .50)], [(-.32, .002), (-.28, .66)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it: at the nose it would leave a gap
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.006 + .110 * smooth((nose_.query(P)[0] - .02) / .30))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps and of the grille lie right below it
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['gate']), ('ring', whole_lid)): own = g.boundary - rest[chart].buffer(2e-3); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    y0, y1 = .60, 1.10; foot, head = [(2.75, .545), (3.54, .545), (3.72, .66), (4.06, .64)], [(2.75, .80), (3.54, .80), (3.72, .74), (4.02, .665)]  # the boot from above (x, z): narrow between the wheels, wide behind them; its foot and its upper edge
    for (a, b), (c, d) in zip(zip(foot, foot[1:]), zip(head, head[1:])):
        for k in (1, -1): quad([(a[0], y0, a[1] * k), (b[0], y0, b[1] * k), (b[0], .80, b[1] * k), (a[0], .80, a[1] * k)], (b[1] - a[1], 0, (a[0] - b[0]) * k)); quad([(a[0], .80, a[1] * k), (b[0], .80, b[1] * k), (d[0], y1, d[1] * k), (c[0], y1, c[1] * k)], (b[1] - a[1], .5, (a[0] - b[0]) * k))  # upright beside the wheel, and only over the house of the wheel outwards
        quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y0, -b[1]), (a[0], y0, -a[1])], (0, 1, 0))
    quad([(4.06, y0, .64), (4.15, .575, .60), (4.15, .575, -.60), (4.06, y0, -.64)], (0, 1, 0)); quad([(.44, .24, .88), (.44, .24, -.88), (.40, .70, -.86), (.40, .70, .86)], (1, .08, 0)); quad([(.40, .70, .86), (.40, .70, -.86), (.36, 1.03, -.78), (.36, 1.03, .78)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the towers of the front axle, tank, boxes and the panel over the grille. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.036: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by  # as high as there is room for below the lining of the hood
    n, m = (8, 4) if level == 0 else (6, 3); L = [box(r, (x, under_(x - a * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', -.33, .02, .19, .045, .27), ('cover', -.36, .48, .14, .036, .13), ('tank', -.46, -.52, .08, .036, .09), ('ridge', -.22, -.52, .11, .032, .11))[:1 if level else None]]
    if level: return L
    t = np.arange(10) * 2 * np.pi / 10
    for k in (1, -1): c = np.array([.00, under_(.00, .66) - .004, .60 * k]); ring = lambda r, y: c + np.stack([r * np.cos(t), np.full(10, y), r * np.sin(t)], 1); L += [sheet('ridge', np.stack([ring(.085, -.06), ring(.075, -.004)], 1), True, 'tray', lambda P: P - c), sheet('steel', np.stack([ring(.075, -.004), ring(.030, .004), ring(.0002, .004)], 1), True, 'tray', lambda P: np.tile([0, 1., 0], (len(P), 1)))]
    z = np.linspace(-.50, .50, 7); y = np.array([under_(-.72, v, .030) for v in z]); L.append(sheet('ridge', np.stack([np.c_[np.full(7, x) + .30 * np.abs(z) ** 2, y - d, z] for x, d in ((-.77, .012), (-.75, 0), (-.68, 0), (-.67, .03))], 1), name='tray', out=lambda P: np.tile([0, 1., 0], (len(P), 1)))); return L


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, a bright line in it, the arm rest, the pocket
    'F': [('interior', .060, [(.60, .985), (1.52, 1.010), (1.54, 1.090), (.62, 1.060)]), ('field', .050, [(.62, .790), (1.51, .805), (1.52, .995), (.60, .970)]), ('silver', .056, [(.64, .930), (1.51, .955), (1.51, .968), (.64, .943)]), ('interior', .100, [(.82, .700), (1.50, .740), (1.51, .820), (1.10, .810), (.82, .770)]), ('interior', .075, [(.86, .440), (1.48, .450), (1.46, .590), (.92, .580)])],
    'R': [('interior', .060, [(1.65, 1.015), (2.66, 1.040), (2.68, 1.110), (1.66, 1.095)]), ('field', .050, [(1.65, .810), (2.58, .825), (2.66, 1.025), (1.65, 1.000)]), ('silver', .056, [(1.67, .965), (2.58, .985), (2.59, .998), (1.67, .978)]), ('interior', .090, [(1.70, .730), (2.30, .755), (2.36, .830), (2.05, .820), (1.70, .795)]), ('ridge', .060, [(1.70, .47), (2.38, .48), (2.46, .60), (1.70, .59)])]}


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    if level: return []
    K = Sheets(S, .5, 0, 1, 0, (.004, .010)[level], .010); flank = views(S)['flank']; W = unary_union([B[k] for k in PANES]).buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for h, L in DOORS.items():
        for role, deep, q in L[1:2] if level else L:
            g = Polygon(flank(dense(q, .04))).buffer(0); g = biggest((g.buffer(-.012).buffer(.012, quad_segs=2) if role != 'silver' else g) & B['door' + h].buffer(-.022) - W).simplify((.0015, .006)[level])
            K.cut(role, 'body', g, depth=deep, name='door' + h, **plain)
            if role != 'silver' and not level: K.wall(role, 'body', g, .028, deep, 'door' + h)
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


# ---- what is seen through the windows: 2 + 2 + 2 + 3 seats
ROWS = [(1.30, .690, .400, .250), (2.06, .690, .430, .235), (2.72, .690, .420, .235)]  # hip x, y, z and half the width of the first three rows
CABIN = dict(seats=[(x, y, z * k, w) for x, y, z, w in ROWS for k in (1, -1)], bench=(3.27, .690, .540), dash=[(.42, 1.030), (.60, 1.075), (.76, 1.045), (.79, .90), (.70, .74), (.56, .58)], wheel=(.885, 1.010, .400, .184, .46), floor=(.46, 2.62, .37, .70), console=1.14, rests=.40)
_seat = lambda n, s, d, x, z, f: dict(name=n, side=s, door=d, hip=(x, .71, z), floor=.37, feet=((f, .445, z + .09), (f, .445, z - .09)))
SEATS = [_seat('driver', 'left', 'FL', 1.30, .40, .76), _seat('passenger', 'right', 'FR', 1.30, -.40, .80)]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    face([(.02, 1.05, .34), (.02, 1.05, -.34), (.20, 1.045, -.86), (.70, 1.045, -.925), (2.90, 1.06, -.915), (3.80, 1.09, -.78), (4.04, 1.12, -.64), (4.04, 1.12, .64), (3.80, 1.09, .78), (2.90, 1.06, .915), (.70, 1.045, .925), (.20, 1.045, .86)], (0, 1, 0))
    for x0, y, z, w, k in [(x + .22, 1.36, z * s, .21, .14) for x, _, z, _ in ROWS for s in (1, -1)] + [(3.49, 1.32, 0, .58, .50)]:
        a, b = [(x0, 1., z + w), (x0, 1., z - w), (x0 + .10, y, z - k), (x0 + .10, y, z + k)], [(x0 + .12, 1., z + w), (x0 + .12, 1., z - w), (x0 + .16, y, z - k), (x0 + .16, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in PANES]); u0, u1 = .20, 3.86; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: (lambda g: panels.filled(K, g, B[n]) if n == 'back' else g)(biggest(K.narrowed('body', B[n], by) & B[n])) for n, by in (('shield', .036), ('back', .060))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([Polygon(p.exterior, [i for i in p.interiors if Polygon(i).area > 1e-3]) for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    known = unary_union([B[k] for k in ('side', 'cant', 'wing', 'quarter', 'post')]); more = (B['body'] - known - unary_union([B[k] for k in ('hood', 'cowl', 'shield', 'roof', 'gate', 'doorF', 'doorR', 'fender', 'sill')])).buffer(-.004).buffer(.004); sides = unary_union([known, *[p.buffer(.002) for p in getattr(more, 'geoms', [more]) if p.area > 4e-4]]).buffer(.0006) & B['body']; hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest(sides & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035), ('body', rest(B['shield'], clear['shield']), 'cabin', 'interior', .035)] + [('body', rest(B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    hide = [(c, g.simplify(.012), *k) for c, g, *k in hide] if level else hide
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 3 * len(CABIN['seats']) + 4 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    if level: many = 3 * len(CABIN['seats']); A = [p for k, p in enumerate(A) if not (6 <= k < many and k % 3 != 1)]  # from afar the cushions of the back rows are not seen
    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(.17, 1.060, .80), (.17, 1.060, -.80), (.46, 1.045, -.88), (.46, 1.045, .88)], (0, 1, 0)); plane([(-.01, 1.070, .32), (-.01, 1.070, -.32), (.17, 1.060, -.80), (.17, 1.060, .80)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    x0, x1, y, wide = CABIN['floor']; plane([(x0 + .02, y, wide), (x1, y, wide), (x1, y + .04, .905), (x0 + .02, y + .04, .905)], (0, 1, 0), True)  # and the floor sideways up to the sills
    plane([(.48, y + .04, .872), (x1, y + .04, .872), (x1, .262, .846), (.48, .262, .846)], (0, .1, 1), True)  # from the floor down to the sill, seen when a door stands open
    for q in ([(.04, .845, 1.055, .770), (.20, .870, 1.095, .805), (.36, .875, 1.125, .830), (.56, .875, 1.140, .845)], [(3.66, .845, 1.150, .825), (3.80, .800, 1.150, .780), (3.90, .752, 1.150, .732)]):  # what closes the corners one sees into through the side windows: before the front doors down behind the fender, and behind, before the tail lamps (x, z, how high, z up there)
        for a, c in zip(q, q[1:]): plane([(a[0], .86, a[1]), (c[0], .86, c[1]), (c[0], c[2], c[3]), (a[0], a[2], a[3])], (0, 0, -1), True)
    lid = [(3.985, .655), (4.035, .45), (4.060, .2), (4.062, 0)]
    for a, c in zip(lid, lid[1:]): plane([(a[0], 1.02, a[1]), (c[0], 1.02, c[1]), (c[0] - .012, 1.150, c[1]), (a[0] - .012, 1.150, a[1])], (-1, 0, 0), True); [p.update(name='lid') for p in A[-2:]]
    over = [(2.62, .37, .900), (2.64, .62, .925), (2.78, .815, .930), (3.40, .815, .915), (3.60, .66, .880), (3.92, .60, .72)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .54), (*c[:2], .54), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
