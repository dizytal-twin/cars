"""What is not cut from the skin: the mesh and the bright bar of the grille, mirrors, handles, plates, wheels, the wheel houses and the pan, what an open door shows, and what is seen through the windows.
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

WHEEL = dict(radius=RADIUS, width=TYRE, rim=.2115, face=.080, hub=.036, disc=.148)  # 16 inch
PLATE = dict(F=.520, R=.800)  # y of their middle; the skin says how far out they are
MIRROR = dict(at=(.470, 1.338, 1.046), size=(.090, .103, .088), foot=(.485, 1.268, .036))  # the middle of its glass; how deep, half its height, half its width (in the photographs it is folded against the door: its broad side looks outwards there); where its foot stands on the black corner of the window (x, y) and half how long it is there
PIPE = dict(at=(3.98, .275, -.56), radius=.028)  # the end of the exhaust, under the bumper, on the right
BADGE = dict(front=(.851, 0., .047, .094), lid=(1.112, 0., .036, .070))  # where the maker's badge sits: only a plain oval (y, z, half its height, half its width)


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.6), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2))), behind=View(K, b, Z, Y, lambda P: (P[..., 0] > 3.80) & (row > S.row(6.8))))


# ---- in front
MESH = .046  # how far apart the bars of the mesh stand


def bars(S, R, level):
    """behind the bright bar the grille is a mesh of diamonds: two families of flat straight bars that cross"""
    if level: return []
    c = S.ring; front = views(S)['front']; room = R['grille'].buffer(-.002) | (R['grille'] & LineString(Sheets(S).middle(c)[0]).buffer(.006)); out = []
    for way in (1, -1):
        for k in range(-6, 22):
            t = np.linspace(.738, .960, 9); z = (k + .5) * MESH + way * (t - .85) * .62; keep = z > 4e-4; low = np.array([(4e-4, .85 + (4e-4 - (k + .5) * MESH) / (way * .62))]); q = np.stack([z, t], 1)[keep]
            if .738 < low[0, 1] < .960: q = np.vstack([low, q]) if way > 0 else np.vstack([q, low])
            if len(q) < 2: continue
            g = LineString(front(q)) & room
            for l in getattr(g, 'geoms', [g]):
                if l.is_empty or not hasattr(l, 'coords') or l.length < .012: continue
                a = np.array([l.interpolate(v, normalized=True).coords[0] for v in (0, 1)]); P, N = c.at(a); side = unit(np.cross(unit(P[1:] - P[:1]), N)); P = P - N * .020; w = .0042; out.append(sheet('slat', np.stack([P - side * w, P + side * w], 1), name='front', out=lambda P, N=N: np.repeat(N, 2, 0)))
    for p in out:
        on = np.abs(p['P'][:, 2]) < 6e-3; p['P'][on, 2] *= .0
    return [dict(p, part='grille') for p in out]


def slats(S, R, level):
    """the lower opening: two flat bars across"""
    if level: return []
    c = S.ring; front = views(S)['front']; room = R['net'].buffer(-.002) - R['fog'].buffer(.004); out = []
    for y in (.436, .412): z = np.linspace(.002, .80, 16); g = LineString(front(np.stack([z, np.full(16, y)], 1))) & room; l = max(getattr(g, 'geoms', [g]), key=lambda v: v.length); q = np.array([l.interpolate(v, normalized=True).coords[0] for v in np.linspace(0, 1, 8)]); P, N = c.at(q); P = P - N * .018; P[0, 2] = 0; out.append(sheet('slat', np.stack([P - [0, .0045, 0], P + [0, .0045, 0]], 1), name='front', out=lambda P, N=N: np.repeat(N, 2, 0)))
    return [dict(p, part='net') for p in out]


# ---- fittings
def mirror(S, level):
    """an upright black box with round edges, a little narrower at the top, on a short flat arm at its foot"""
    at, (L, h, w), (x, y, long) = np.array(MIRROR['at']), MIRROR['size'], MIRROR['foot']; m = (3, 1, 1)[level]; name = 'doorF'
    def ring(back, by=0., r=.034):
        """its outline `back` metres before the glass, drawn in by so much: straight sides and four round corners"""
        r = max(r - by * .4, .010); a, b = w - by, h - by; q = np.concatenate([np.stack([cx * (a - r) + r * np.cos(t), cy * (b - r) + r * np.sin(t)], 1) for cx, cy, t0 in ((1, 1, 0), (-1, 1, .5), (-1, -1, 1), (1, -1, 1.5)) for t in [np.pi * (t0 + np.linspace(0, .5, m + 1))]]); q = np.vstack([q[-(m + 1) // 2:], q[:-(m + 1) // 2]]); q = np.vstack([q, q[:1]])
        return np.stack([at[0] - back + .012 * q[:, 1] / h - .016 * q[:, 0] / w, at[1] + q[:, 1], at[2] + q[:, 0] * (1 - .07 * q[:, 1] / h)], 1)
    rows = ([(0, 0), (.30, 0), (.62, .004), (.84, .016), (1, .042)], [(0, 0), (.62, .004), (1, .036)], [(0, 0), (1, .026)])[level]; G = [ring(L * a, by) for a, by in rows]; front = ring(L * 1.06, .075); front[:] = front[:-1].mean(0); mid = at - [L * .45, 0, 0]; out = lambda P: P - mid; back = lambda P: np.tile([1., 0, 0], (len(P), 1))
    parts = [bits.sheet('trim', np.stack([*G, front], 1), name=name, out=out)]; lip = np.stack([ring(0), ring(-.001, .006), ring(.006, .010)], 1); face = ring(.005, .009); parts += [bits.sheet('gloss', lip, name=name, out=lambda P: back(P) + (mid - P) * 3)] if level < 2 else []; parts.append(bits.sheet('mirror', np.stack([face, np.tile(face[:-1].mean(0), (len(face), 1))], 1), name=name, out=back))
    X_, N = S.body.at(S.body.uv(bits.lift(S, np.array([[x, y]])))); X_, N = X_[0], N[0]; end = at + [-L * .48, -h * .74, -w * .55]; k = np.linspace(0, 1, (4, 2, 2)[level])[:, None]; go = (X_ - N * .016) * (1 - k) + end * k
    parts.append(bits.tube('gloss', go, [1, 0, 0], unit(np.cross(end - X_, [1., 0, 0])), long, .024, .45, (8, 6, 4)[level], name)); return parts


def tread(S, R, level):
    """the black tread on the step of the rear bumper: even flat ribs across it"""
    if level: return []
    from shape import STRIP
    out = []; edge = S.ring.P[:panels.TREAD[1]:-1, STRIP[2]]
    for z in np.arange(.035, .60, .0565):
        b = np.interp(z, edge[:, 2], edge[:, 0]) - .006; a = np.interp(-z, -S.ring.P[900:, 88, 2], S.ring.P[900:, 88, 0]) + .002
        P, N = S.ring.at(S.ring.uv(np.array([(x, .546, z + s) for x in (a, b) for s in (-.0065, .0065)]))); out.append(dict(role='slat', P=np.c_[P[:, 0], P[:, 1].max() + .0035 + 0 * P[:, 1], P[:, 2]], N=np.tile([0, 1., 0], (4, 1)), F=turn_to(np.array([[0, 1, 3], [0, 3, 2]]), P, (0, 1, 0)), name='rear', part='tread'))
    return out


def moulding(S, level):
    """pressed strips, round across, so that somewhere on each the sky always shows: the bright bar across the grille, and behind the painted cover over the number plate with a bright line below it. Each is given by its two edges (z, y)"""
    if level == 2: return []
    V = views(S); out = []; n, m = ((11, 5), (8, 3))[level]
    for role, part, name, view, high, a, b in (('chrome', 'grille', 'front', 'front', .009, [(0, .869), (.30, .867), (.496, .874)], [(0, .829), (.30, .831), (.482, .836)]), ('paint', 'garnish', 'lid', 'back', .024, [(0, .972), (.25, .971), (.415, .966)], [(0, .900), (.25, .899), (.415, .896)]), ('chrome', 'garnish', 'lid', 'back', .020, [(0, .9190), (.25, .9180), (.412, .9150)], [(0, .894), (.25, .893), (.412, .890)])):
        def along_(q): q = np.array(q, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t = np.linspace(0, 1, n) * s[-1]; return np.stack([np.interp(t, s, q[:, k]) for k in (0, 1)], 1)
        A, B_ = along_(a), along_(b); t = np.linspace(0, 1, m); q = A[:, None] * (1 - t[:, None]) + B_[:, None] * t[:, None]; q[0, :, 0] = 4e-4
        P, N = S.ring.at(V[view](q.reshape(-1, 2))); end = np.minimum(1, np.arange(n)[::-1] / 1.5)[:, None, None]; P = P.reshape(n, m, 3) + N.reshape(n, m, 3) * (.0012 + high * np.sin(np.pi * t)[:, None] ** .35 * end); P[0, :, 2] = 0; p = sheet(role, P, name=name, out=lambda P, N=N: N.reshape(-1, 3)); e = p['P'][:, 2] == 0; p['N'][e, 2] = 0; p['N'] = unit(p['N']); out.append(dict(p, part=part))
    return out


def stop(S, level):
    """the third brake lamp in the painted end of the tailgate, over the glass: half of it"""
    V = views(S)['top']; z = np.array([4e-4, .06, .125]); P, N = S.body.at(V(np.concatenate([np.stack([np.full(3, x), z], 1) for x in (3.838, 3.860)]))); P = (P + N * (.0016, .003, .006)[level]).reshape(2, 3, 3); P[:, 0, 2] = 0; return [dict(sheet('light_stop', P, name='lid', out=lambda q: np.tile([1., .4, 0], (len(q), 1))), piece='lamp', part='stop')]


def flaps(S, level):
    """the black flaps behind the wheels"""
    out = []
    for x, y1 in ((.428, .31), (3.640, .33)):
        for s in (1, -1): q = np.array([[x + .012, .175, .735], [x + .012, .175, .860], [x, y1, .860], [x, y1, .735]]) + [s * .004, 0, 0]; out.append(dict(role='liner', P=q, N=np.tile([float(s), 0, 0], (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), q, (s, 0, 0)), name='side', part='mudflap'))
    return out if level < 2 else []


def grip(S, fine):
    """the handle of the sliding door: a grip that stands upright over its hollow"""
    x, y, _ = GRIP['R']; k, n = (7, 6) if fine else (4, 4); s = bits.rounded(1, k); X_, N = S.body.at(S.body.uv(bits.lift(S, np.stack([0 * s + x, y + s * .064], 1)))); out = np.array([0, 0, 1.]); line = X_[0] + (X_[-1] - X_[0]) * (s[:, None] + 1) / 2; thin = (1 - np.abs(s) ** 9) ** .5; return [dict(bits.tube('paint', line + out * (.021 * (1 - np.abs(s) ** 3.2) - .004)[:, None], [1, 0, 0], out, .0118 * thin + 1e-5, .0072 * thin + 1e-5, .8, n, 'doorR'), part='handle')]


def disc(K, chart, view, name, role, by, region, grow=1., part='badge'):
    """a flat oval on the skin in the middle of the car: its left half"""
    a, _, h, w = BADGE[name]; t = np.linspace(-np.pi / 2, np.pi / 2, 11); u, v = a + h * grow * np.sin(t), np.maximum((w - h * (1 - grow)) * np.cos(t), 1e-4); q = np.stack([v, u], 1); g = Polygon(view(q)).buffer(0) & region; k = len(K.parts); K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=by, follow=False, name=name); K.parts[k:] = [dict(p, part=part, P=np.where(np.abs(p['P']) * [0, 0, 1] + [1, 1, 0] < 2e-3, 0, p['P'])) for p in K.parts[k:]]


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += bars(S, R, level) + moulding(S, level) + slats(S, R, level) + stop(S, level) + flaps(S, level) + tread(S, R, level); two += of('mirror', mirror(S, level)); K = Sheets(S, .5, 0, 1, 0, 2e-4, .004); band = R['lid']
    if level < 2:
        for n, c, v, g in (('front', 'ring', V['front'], unary_union([R['grille'], R['frame']]).buffer(1e-4)), ('lid', 'ring', V['back'], band)): up = .011 if n == 'front' else 0; disc(K, c, v, n, 'chrome', -.0020 - up, g); disc(K, c, v, n, 'gloss', -.0032 - up - .003 * level, g, .86)
    two += K.parts; face = lambda view, y, z=.24: S.ring.at(view(np.array([[a, y + b] for a in (.002, z) for b in (-.05, 0, .05)])))[0][:, 0]
    front = bits.plate((face(V['front'], PLATE['F']).min() - .010, PLATE['F']), True, name='front', deep=.050); rear = [dict(p, piece='plate') for p in bits.plate((face(V['back'], PLATE['R']).max() + .004, PLATE['R']), False, name='lid', deep=.034)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        x, y, z = PIPE['at']; one.append(dict(bits.tube('iron', np.array([[x - .30, y + .01, z], [x, y, z]]), [0, 0, 1], [0, 1, .0], PIPE['radius'], PIPE['radius'], 1., (10, 6)[level], 'rear'), part='exhaust'))
        two += [dict(p, part='handle') for p in bits.handle(S, *GRIP['F'], 'doorF', fine, .235, 'paint')] + grip(S, fine); one += ([dict(p, part='wiper') for p in wipers(S, fine)] if level == 0 else [])
        two += arm(S, level)
    if level == 0:
        K = Sheets(S, .2, 0, 1, 0, .0006, .002); line = lambda q, r: np.array(Polygon(q).buffer(0).buffer(-r).buffer(r, quad_segs=5).simplify(.0008).exterior.coords); K.ribbon('gloss', 'body', line(V['flank'](dense(panels.out_(panels.FLAP))), .030), .0036, -.0026, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if not p.get('right')]  # over the tank, on the left only
    return two, one


ARM = (2.765, 1.2445)  # where the middle hinge of the sliding door stands in its rail while the door is shut (x, y)


def arm(S, level):
    """the middle hinge: a bracket that runs in the rail on the side; it shows when the door is open"""
    P, N = S.body.at(S.body.uv(bits.lift(S, np.array([ARM])))); P, N = P[0], N[0]; n = (6, 4)[level]; a = P - [0, 0, .030]; return [dict(bits.tube('steel', np.array([a, a + [-.045, 0, 0], a + [-.10, 0, -.008]]), [0, 1, 0], [0, 0, 1], [.0050, .0060, .024], [.022, .012, .008], .5, n, 'arm'), part='arm')]


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .25, .50, .66, .75, .82], [-.070, -.061, -.030, .020, .070, .130]) + d * .80; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    behind = views(S)['behind']
    def rear(z, d):
        """places on the rear glass d metres over y = 1.30"""
        z, d = np.asarray(z, float), np.asarray(d, float); P, N = S.body.at(behind(np.stack([np.maximum(np.abs(z), .002), 1.30 + d], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.66, -.010), (.30, .030)], [(.64, .026), (-.02, .038)], fine=fine, high=.008) + bits.wiper(screen, [(.02, -.010), (-.36, .030)], [(-.08, .022), (-.68, .032)], fine=fine, high=.008) + bits.wiper(rear, [(-.10, -.005), (.20, .036)], [(-.03, .032), (.44, .046)], name='lid', fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """the cast face: a dish round the hub that parts into five spokes, each forked before it reaches the rim. Between two spokes a large window that is round towards the hub; in each fork a hollow that falls to a small window at the rim. Seen from the axle: r the distance, `wide` half the angle of a spoke, `fork` half the angle of its hollow"""
    r = np.array([.030, .088, .095, .110, .134, .175, .2045] if level == 0 else [.030, .092, .112, .2045]); d5 = np.pi / 5; f = s['face']; out = lambda P: np.tile([1., 0, 0], (len(P), 1)); L = []
    gap = .325 * np.clip((r - .0885) / .045, 0, 1) ** .5; wide = d5 - gap; fork = .135 * np.clip((r - .118) / .080, 0, 1) ** .8; x = np.interp(r, [.030, .060, .090, .130, .170, .2045], [f - .010, f - .010, f - .004, f, f - .001, s['width'] / 2 - .0195])
    at = lambda a, back=0.: np.stack([x - back, r * np.cos(a), r * np.sin(a)], 1)
    for i in range(5):
        a = 2 * np.pi * i / 5
        for u in (-1, 1):
            L.append(sheet('cast', np.stack([at(a + u * fork), at(a + u * (fork + wide) / 2), at(a + u * wide)] if level == 0 else [at(a + u * fork), at(a + u * wide)], 1), name='arm', out=out)); k = slice(1, None)
            if level == 0: side = np.array([0, -np.sin(a), np.cos(a)]) * u; L.append(sheet('cast', np.stack([at(a + u * wide), at(a + u * (wide + .035 * np.sin(np.pi * np.clip((r - .088) / .13, 0, 1))), .034)], 1)[k], name='arm', out=lambda P, side=side: np.tile(side, (len(P), 1))))
            if level == 0: q = np.stack([at(a + u * fork), at(np.full(len(r), a), .045 * np.clip((r - .118) / .06, 0, 1))], 1)[3:]; L.append(sheet('cast', q, name='arm', out=lambda P, side=side: np.tile(-side + [.5, 0, 0], (len(P), 1))))
    return L


def wheel(level):
    """x out of the car, its middle at the origin. level 0 and 1: the nodes of LOD0 and LOD1; 2: a part of the body of LOD2"""
    s = WHEEL
    if level == 2: return wheels.wheel(dict(wheels.MIDDLE, **s), 3)
    fine, n = 1 - level, (24, 11)[level]; f, r = s['face'], s['hub']; out = lambda q: q * [0, .5, .5] + [.05, 0, 0]
    if fine: R_, r_, w = s['radius'], s['rim'], s['width'] / 2; h = R_ - r_; side = [(w - .012, r_ + .001), (w - .004, r_ + .014), (w + .001, r_ + h * .48), (w - .008, r_ + h * .84), (w - .025, R_ - .001)]; q = np.array(side + [(-a, b) for a, b in (side[4], side[3], side[0])]).T; L = [turned('tyre', *q, n, lambda q: q * [.6, 1, 1], 'tyre')]
    else: L = wheels.tyre(s, n, fine)
    L += [dict(p, role='cast' if p['name'] == 'lip' else 'barrel') for p in wheels.rim(s, n, fine)] + arms(s, level); L.append(turned('liner', [.03 - s['width'] / 2] * 2, [s['rim'] + .004, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner'))  # seen from under the car the wheel is closed
    if not fine: return L + [turned('cast', [f + .003, f - .010], [.0002, r], 8, out, 'hub'), turned('liner', [.02, .02], [.0002, s['rim'] - .02], 12, lambda q: np.array([1., 0, 0]), 'back')]
    for i in range(6): a = 2 * np.pi * (i + .5) / 6; c = np.array([0, np.cos(a), np.sin(a)]) * .0698; L += [dict(p, P=p['P'] + c) for p in (turned('iron', [f - .0050, f - .0055], [.0155, .0001], 6, lambda q: np.tile([1., 0, 0], (len(q), 1)), 'hole'), turned('bright', [f - .0020, f - .0060], [.0001, .0088], 6, out, 'nut'))]
    return L + [turned('cast', [f + .004, f + .002, f - .010], [.0002, .027, r + .001], 12, out, 'cap'), turned('iron', [.030, .030, .012], [.060, s['disc'] - .002, s['disc']], 16, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc'), turned('liner', [.002, .002], [s['disc'] - .004, s['rim'] - .024], 16, lambda q: np.array([1., 0, 0]), 'back')]


# ---- below and inside
PAN = [-.85, -.45, 0, .45, 2.70, 3.20, 3.70, 4.20], [.265, .225, .220, .235, .240, .240, .330, .372]  # how high the pan lies along the car (x, y)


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
    step, fine, sag = ((.8, .012, .016), (1., .026, .026))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); W = unary_union([B[k] for k in PANES]); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    def edged(*a):
        """the side of an opening whose edge follows the skin closely: between two of its points it is a straight line, and where the side is creased it would come through"""
        old, K.fine = K.fine, .0045 if level == 0 else fine; K.wall(*a); K.fine = old
    for F in (B['doorF'], B['doorR']): F = F.simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame')
    for F, name in ((B['doorF'], 'doorF'), (B['doorR'], 'doorR')):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(.004).buffer(-.002, join_style='mitre'), .006, .036, name)
        if level == 0: F = F.simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.050, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = R['lid']; clear = panels.filled(K, biggest(K.narrowed('body', B['back'], .050) & B['back']), B['back']); clear = clear | (clear.buffer(.012) & LineString(K.middle(S.body)[0]).buffer(.015))
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in (lambda o: getattr(o, 'geoms', [o]))(g.boundary - rest[chart].buffer(2e-3))])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .065), ('body', B['gate'], 'lid', .024, .045), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the tailgate: a painted edge, and felt within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); g = g - clear if name == 'lid' and chart == 'body' else g; K.cut('paint', chart, g & edge, depth=d, name=name, **plain); K.cut('felt', chart, (g - edge).simplify(fine), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.016, cap_style='flat') for q in ([(-.62, .20), (-.18, .18)], [(-.52, .52), (-.14, .50)], [(-.36, .002), (-.32, .66)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it: at the nose it would leave a gap
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.006 + .110 * smooth((nose_.query(P)[0] - .02) / .30))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps and of the grille lie right below it
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['gate']), ('ring', whole_lid)): own = g.boundary - rest[chart].buffer(2e-3); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    y0, y1 = .60, 1.24; foot, head = [(3.05, .545), (3.62, .545), (3.78, .66), (4.00, .64)], [(3.05, .80), (3.62, .80), (3.78, .76), (3.98, .68)]  # the boot from above (x, z): narrow between the wheels, wide behind them; its foot and its upper edge
    for (a, b), (c, d) in zip(zip(foot, foot[1:]), zip(head, head[1:])):
        for k in (1, -1): quad([(a[0], y0, a[1] * k), (b[0], y0, b[1] * k), (b[0], .80, b[1] * k), (a[0], .80, a[1] * k)], (b[1] - a[1], 0, (a[0] - b[0]) * k)); quad([(a[0], .80, a[1] * k), (b[0], .80, b[1] * k), (d[0], y1, d[1] * k), (c[0], y1, c[1] * k)], (b[1] - a[1], .5, (a[0] - b[0]) * k))  # upright beside the wheel, and only over the house of the wheel outwards
        quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y0, -b[1]), (a[0], y0, -a[1])], (0, 1, 0))
    quad([(4.00, y0, .64), (4.08, .592, .60), (4.08, .592, -.60), (4.00, y0, -.64)], (0, 1, 0)); quad([(.46, .26, .86), (.46, .26, -.86), (.40, .72, -.86), (.40, .72, .86)], (1, .08, 0)); quad([(.40, .72, .86), (.40, .72, -.86), (.29, 1.19, -.80), (.29, 1.19, .80)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the towers of the front axle, tank, boxes and the panel over the grille. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.036: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by  # as high as there is room for below the lining of the hood
    n, m = (8, 4) if level == 0 else (6, 3); L = [box(r, (x, under_(x - a * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', -.33, .02, .19, .045, .27), ('cover', -.36, .48, .14, .036, .13), ('tank', -.46, -.52, .08, .036, .09), ('ridge', -.22, -.52, .11, .032, .11))[:1 if level else None]]
    if level: return L
    t = np.arange(10) * 2 * np.pi / 10
    for k in (1, -1): c = np.array([-.17, under_(-.17, .66) - .004, .62 * k]); ring = lambda r, y: c + np.stack([r * np.cos(t), np.full(10, y), r * np.sin(t)], 1); L += [sheet('ridge', np.stack([ring(.085, -.06), ring(.075, -.004)], 1), True, 'tray', lambda P: P - c), sheet('steel', np.stack([ring(.075, -.004), ring(.030, .004), ring(.0002, .004)], 1), True, 'tray', lambda P: np.tile([0, 1., 0], (len(P), 1)))]
    z = np.linspace(-.50, .50, 7); y = np.array([under_(-.700 + .3 * v * v, v, .034) for v in z]); L.append(sheet('ridge', np.stack([np.c_[np.full(7, x) + .30 * np.abs(z) ** 2, y - d, z] for x, d in ((-.715, .012), (-.70, 0), (-.635, 0), (-.625, .03))], 1), name='tray', out=lambda P: np.tile([0, 1., 0], (len(P), 1)))); return L


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, the arm rest, the pocket
    'F': [('interior', .060, [(.46, 1.130), (1.38, 1.150), (1.38, 1.235), (.46, 1.195)]), ('field', .050, [(.47, .900), (1.39, .915), (1.39, 1.135), (.46, 1.115)]), ('interior', .100, [(.70, .840), (1.36, .870), (1.37, .950), (.95, .940), (.70, .900)]), ('interior', .075, [(.62, .430), (1.40, .440), (1.38, .600), (.66, .590)])],
    'R': [('interior', .060, [(1.56, 1.120), (2.60, 1.135), (2.60, 1.205), (1.55, 1.190)]), ('field', .050, [(1.57, .900), (2.60, .915), (2.60, 1.120), (1.56, 1.105)]), ('ridge', .060, [(1.63, .47), (2.50, .48), (2.52, .62), (1.62, .61)])]}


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


# ---- what is seen through the windows: four rows of three seats
ROWS = [(1.14, .900), (1.96, .930), (2.70, .930)]  # hip x, y of the first three rows
CABIN = dict(seats=[(x, y, z, w) for x, y in ROWS for z, w in ((.440, .225), (-.440, .225), (0, .170))], bench=(3.34, .950, .560), dash=[(.32, 1.215), (.50, 1.255), (.66, 1.225), (.70, 1.08), (.61, .90), (.46, .78)], wheel=(.790, 1.170, .420, .195, .62), floor=(.42, 2.74, .560, .70), console=.62, rests=.36)
_seat = lambda n, s, d, x, z, f: dict(name=n, side=s, door=d, hip=(x, .92, z), floor=.56, feet=((f, .635, z + .09), (f, .635, z - .09)))
SEATS = [_seat('driver', 'left', 'FL', 1.14, .42, .56), _seat('passenger', 'right', 'FR', 1.14, -.42, .60)]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    edge = [(-.050, 1.200, .45), (.050, 1.205, .775), (.20, 1.205, .850), (.70, 1.212, .872), (1.60, 1.218, .874), (2.70, 1.228, .863), (3.40, 1.245, .850), (3.68, 1.260, .834), (3.90, 1.275, .785), (4.01, 1.265, .680), (4.05, 1.245, .45)]; face([*edge, *[(x, y, -z) for x, y, z in edge[::-1]]], (0, 1, 0))  # close along the skin all round
    for q in ([(3.71, 1.26, .830), (3.92, 1.28, .770), (3.86, 1.72, .690), (3.70, 1.78, .690)], [(1.34, 1.22, .868), (1.62, 1.22, .868), (1.62, 1.80, .735), (1.37, 1.79, .735)], [(.12, 1.21, .820), (.42, 1.22, .855), (.62, 1.56, .735), (.52, 1.52, .715)]):  # the inner sides of the posts: behind, between the doors, in front
        for k in (1, -1): face([(x, y, z * k) for x, y, z in q], (0, 0, -k))
    for x0, y, z, w, k in [(x + .26, 1.60, z, .21, .13) for x, _ in ROWS for z in (.44, -.44)] + [(3.58, 1.56, 0, .56, .46)]:
        a, b = [(x0, 1.19, z + w), (x0, 1.19, z - w), (x0 + .10, y, z - k), (x0 + .10, y, z + k)], [(x0 + .12, 1.19, z + w), (x0 + .12, 1.19, z - w), (x0 + .16, y, z - k), (x0 + .16, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in PANES]); u0, u1 = .12, 3.90; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: (lambda g: panels.filled(K, g, B[n]) if n == 'back' else g)(biggest(K.narrowed('body', B[n], by) & B[n])) for n, by in (('shield', .030), ('back', .055))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([Polygon(p.exterior, [i for i in p.interiors if Polygon(i).area > 1e-3]) for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    known = unary_union([B[k] for k in ('side', 'quarter', 'tri')]); more = (B['body'] - known - unary_union([B[k] for k in ('hood', 'cowl', 'shield', 'roof', 'gate', 'doorF', 'doorR', 'fender', 'sill')])).buffer(-.004).buffer(.004); sides = unary_union([known, *[p.buffer(.002) for p in getattr(more, 'geoms', [more]) if p.area > 4e-4]]).buffer(.0006) & B['body']; hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest(sides & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035), ('body', rest(B['shield'], clear['shield']), 'cabin', 'interior', .035)] + [('body', rest(B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    hide = [(c, g.simplify(.012), *k) for c, g, *k in hide] if level else hide
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 3 * len(CABIN['seats']) + 4 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    A = [p for k, p in enumerate(A) if not (k < 27 and k % 9 == 8)]  # the seats in the middle have no head rest of their own: a low back that folds
    if level: many = 3 * len(CABIN['seats']) - 3; A = [p for k, p in enumerate(A) if not (k < many and (k >= 8 and k % 8 not in (1, 4) or k in (6, 7)))]  # from afar the cushions of the back rows are not seen
    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(.15, 1.225, .80), (.15, 1.225, -.80), (.36, 1.215, -.852), (.36, 1.215, .852)], (0, 1, 0)); plane([(-.055, 1.205, .46), (-.055, 1.205, -.46), (.15, 1.225, -.80), (.15, 1.225, .80)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    x0, x1, y, wide = CABIN['floor']; plane([(x0 + .02, y, wide), (x1, y, wide), (x1, y + .02, .865), (x0 + .02, y + .02, .865)], (0, 1, 0), True)  # and the floor sideways up to the sills
    plane([(.44, y + .02, .865), (x1, y + .02, .865), (x1, .330, .850), (.44, .330, .850)], (0, .1, 1), True)  # from the floor down to the sill, seen when a door stands open
    for q in ([(.08, .850, 1.215, .770), (.24, .865, 1.215, .815), (.42, .870, 1.215, .840)], [(3.58, .860, 1.255, .820), (3.76, .820, 1.265, .775), (3.90, .750, 1.270, .705)]):  # what closes the corners one sees into through the side windows: before the front doors down behind the fender, and behind, before the tail lamps (x, z, how high, z up there)
        for a, c in zip(q, q[1:]): plane([(a[0], .86, a[1]), (c[0], .86, c[1]), (c[0], c[2], c[3]), (a[0], a[2], a[3])], (0, 0, -1), True)
    plane([(2.74, .60, .545), (2.74, .60, -.545), (3.07, .60, -.545), (3.07, .60, .545)], (0, 1, 0))  # and on to the boot
    lid = [(3.955, .655), (4.000, .45), (4.022, .2), (4.026, 0)]
    for a, c in zip(lid, lid[1:]): plane([(a[0], 1.14, a[1]), (c[0], 1.14, c[1]), (c[0] - .012, 1.285, c[1]), (a[0] - .012, 1.285, a[1])], (-1, 0, 0), True); [p.update(name='lid') for p in A[-2:]]
    over = [(2.76, .56, .870), (2.78, .80, .880), (3.62, .80, .862), (3.66, .66, .840), (3.92, .60, .70)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .54), (*c[:2], .54), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
