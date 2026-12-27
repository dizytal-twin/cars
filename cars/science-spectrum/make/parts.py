"""What is not cut from the skin: the lattice of the grille, the bars in the openings, bright bands, mirrors, handles, roof rails, the spoiler, wipers, plates, wheels, the wheel houses and the pan, what an open door or hatch shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, TYRE
import bits
import panels
import wheels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest, curve
from panels import ARCH, BELT, FLAP, GRIP, SILL_BAND, STRIP, fair
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = dict(radius=RADIUS, width=TYRE['F'], rim=.2465, face=.094, hub=.046, disc=.160)  # 19 inch
PLATE = dict(F=.556, R=.735)  # y of their middle; the skin says how far out they are
MIRROR = dict(at=(.745, 1.184, .905), size=(.165, .063, .094), foot=(.690, 1.088, .055))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there
PIPE = dict(at=(3.50, .285, -.45), radius=.026)  # the end of the exhaust, hidden behind the lower edge of the bumper (only guessed at)
RAIL = [(1.090, 1.538, .600), (1.155, 1.574, .597), (1.30, 1.615, .592), (1.50, 1.636, .588), (1.85, 1.641, .585), (2.25, 1.625, .582), (2.62, 1.587, .580), (2.86, 1.550, .578), (2.965, 1.516, .577)]  # the bar on the roof


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.0), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .80) & (row > S.row(5.2)) & (P[..., 0] < 3.6)), pane=View(K, b, Z, Y, lambda P: P[..., 0] > 3.24))


# ---- in front
def blade(chart, line, room, front='silver', role='gloss', high=.0055, deep=.040, face=.010, step=.05, fine=2, name=''):
    """bits.blade, but a bar keeps the places where it is bent: there points are taken at even steps and the bends are lost. A bar that lies across an opening behind the skin: its bright edge looks out, its flat sides go in. line: places on the chart; room: the opening it is cut to"""
    out = []; g = LineString(line) & room
    for l in (g.geoms if hasattr(g, 'geoms') else [g]):
        if l.length < .03: continue
        q = np.array(l.simplify(.0004 if fine == 2 else .002).coords); d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t = np.unique(np.concatenate([np.linspace(a, b, int(np.ceil((b - a) / step)) + 1) for a, b in zip(d, d[1:])]).round(6)); q = np.stack([np.interp(t, d, q[:, i]) for i in (0, 1)], 1); h = high
        way = q[-1] - q[0]; way = np.array([-way[1], way[0]]) / np.hypot(*way); way = way if way[1] > 1e-3 or abs(way[1]) <= 1e-3 and way[0] > 0 else -way # across it: up, or outward for one that stands
        def rows(R): G = []; [G.append((lambda P, N: P - N * w)(*chart.at(q + way * v))) for v, w in R]; return np.stack(G, 1)
        c = chart.at(q)[0]; ahead = chart.at(q)[1]
        for r, R in ((front, [(h / 2 - .0008, face + .0012), (h / 2 - .0014, face), (-h / 2 + .0014, face), (-h / 2 + .0008, face + .0012)] if fine == 2 else [(h / 2, face), (-h / 2, face)]), (role, [(h / 2, face + .0012), (h / 2 + .0015, deep)]), (role, [(-h / 2, face + .0012), (-h / 2 - .0060, deep)]))[:3 if fine == 2 else 1]: # from afar its sides are as dark as what lies behind them
            G = rows(R); m = len(R); side = 0 if r == front and len(R) != 2 or r == front else np.sign(R[0][0]); up = unit(chart.at(q + way * .01)[0] - c); out.append(sheet(r, G, name=name, out=lambda P, s=side, m=m: np.repeat(ahead if s == 0 else up * s, m, 0)))
            if m == 2 and side == 0: out[-1]['N'] = unit(np.stack([ahead * .55 + up * .83, ahead * .55 - up * .83], 1)).reshape(-1, 3) # one flat strip stands for the rounded edge: the slopes of its two rims, or it would mirror only the dark ground
    return out


WIDE, HIGH, FLAT = .111, .0445, .030  # a cell of the grille: how far its columns and its rows lie apart, half how long its level bar is


def cell(c, y):
    """how far across the car a place of the lattice lies at the height y: straight in the middle, further out the columns lean, their feet inwards, as the edge beside the lamp does"""
    return c - .56 * (.806 - y) * min(1.5, c / .50) ** 2


def bars(S, R, level):
    """from 16 m on: four level lines from edge to edge. Nearer: the grille is one cell repeated: a level bar, and from each of its ends two slanting ones to the next columns, which stand half a cell lower. Every bar is straight and broader at the ends, where a facet turns to the light"""
    if level == 2: return []
    c, front = S.ring, views(S)['front']; mid = LineString(Sheets(S).middle(c)[0]); room = R['net'].buffer(-.0015) | (R['net'] & mid.buffer(.006)); out = []
    if level:
        for y in .781 - HIGH * np.arange(4):
            g = LineString(front(np.stack([np.linspace(4e-4, .84, 60), np.full(60, y)], 1))) & room; l = max(getattr(g, 'geoms', [g]), key=lambda l: l.length)
            if l.length < .10: continue
            P, N = c.at(np.array([l.interpolate(v, normalized=True).coords[0] for v in np.linspace(0, 1, 6)])); side = np.array([0, .0045, 0]); P[0, 2] = 0; out.append(sheet('slat', np.stack([P + N * .0125 - side, P + N * .0125 + side], 1), name='front', out=lambda P, N=N: np.repeat(N, 2, 0)))
        return [dict(p, part='grille') for p in out]
    def bar(a, b, wide):
        q = np.array([a, b]); q = np.array([(max(cell(z, y), 4e-4), y) for z, y in q[0] + (q[1] - q[0]) * np.linspace(0, 1, 9)[:, None]]); g = LineString(front(q)) & room
        for l in getattr(g, 'geoms', [g]):
            if l.is_empty or not hasattr(l, 'coords') or l.length < .010: continue
            m = 3 if wide else 2; t = np.linspace(0, 1, m); P, N = c.at(np.array([l.interpolate(v, normalized=True).coords[0] for v in t])); d = unit(np.gradient(P, axis=0)); side = unit(np.cross(d, N)); side = side * np.where(side[:, 1:2] < 0, -1, 1); w = (.0032 + .0050 * np.abs(2 * t - 1) * 1.7 if m == 3 else np.full(m, .0028))[:, None]
            e = P - N * .006; out.append(sheet('grille', np.stack([e - side * w - N * .016, e - side * w * .25, e + side * w - N * .010], 1), name='front', out=lambda P, N=N: np.repeat(N, 3, 0)))
    for k in range(7):
        for i in range(-1, 6):
            z, y = k * WIDE, .803 - i * HIGH - (k % 2) * HIGH / 2; bar((max(z - FLAT, 0), y), (z + FLAT, y), True)
            for up in (-1, 1): bar((z + FLAT, y), (z + WIDE - FLAT, y + up * HIGH / 2), False)
    for p in out:
        on = np.abs(p['P'][:, 2]) < 6e-4; p['P'][on, 2] = 0
    return [dict(p, part='grille') for p in out]


def slats(S, R, level):
    """level bars across the lower mouth, the openings beside it and the net behind; the cover of the radar in the middle of the mouth"""
    if level: return []
    c = S.ring; V = views(S); out = []
    for view, room, name, ys, face, high in ((V['front'], R['mouth'], 'front', (.452, .412, .380), .012, .0062), (V['front'], R['pit'], 'front', (.462, .440, .418, .396), .010, .0060), (V['back'], R['net_R'], 'rear', (.5435, .500, .480, .460), .006, .0050)):
        for y in ys: out += blade(c, view(panels.dense([(.0004, y), (.84, y)], .02)), room.buffer(-.001), 'slat', 'void', high, face + .016, face, .16, 1, name)
    q = V['front'](np.array([[.002, .366], [.066, .366], [.072, .482], [.002, .482]])); P, N = c.at(q); P = P - N * .008; P[[0, 3], 2] = 0; out.append(dict(role='gloss', P=P, N=N, F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), P, N[0]), name='front')); return [dict(p, part='net') for p in out]


def moulding(S, level):
    """bright bands: under the windows from the mirror to the rear pillar, and in the black foot of the doors. Each is one pressed strip, round across, so that somewhere on it the sky always shows. Given by its two edges as seen from the side; every door carries its own piece"""
    flank = views(S)['flank']; out = []; m = (4, 3, 2)[level]; belt = fair(BELT, 80, 8)
    for part, role, high, a, b, cuts in (('belt', 'chrome', .0050, np.c_[belt[:, 0], belt[:, 1] + STRIP], belt, ((.522, .568, 'side'), (.578, 1.599, 'doorF'), (1.609, 2.612, 'doorR'), (2.624, 3.16, 'side'))), ('sill_band', 'satin', .0060, fair(SILL_BAND[0], 40, 5), fair(SILL_BAND[1], 40, 5), ((.566, 1.571, 'doorF'), (1.581, 2.268, 'doorR')))):
        for x0, x1, name in cuts:
            n = max(2, int((x1 - x0) / (.075, .40, 1.3)[level]) + 1); x = np.linspace(x0, x1, n); t = np.linspace(0, 1, m); up, lo = np.interp(x, *a.T), np.interp(x, *b.T); q = np.stack([np.repeat(x[:, None], m, 1), lo[:, None] + (up - lo)[:, None] * t], 2); P, N = S.body.at(flank(q.reshape(-1, 2))); P, N = P.reshape(n, m, 3), N.reshape(n, m, 3); P = P + N * ((.0012, .005, .008)[level] + (high * np.sin(np.pi * t)[:, None] ** .8 if m > 2 else 0)); out.append(dict(sheet(role, P, name=name, out=lambda P, N=N: N.reshape(-1, 3)), part=part))
    return out


def rails(S, level):
    """the bar on each side of the roof: its ends run down onto the roof, one foot in the middle"""
    q = np.array(RAIL)[(slice(None) if level == 0 else [0, 2, 4, 6, 8] if level == 1 else [0, 2, 5, 8])]; k = np.r_[.5, np.ones(len(q) - 2), .5]; out = [bits.tube('bright', q, [0, 0, 1], unit(np.cross(unit(np.gradient(q, axis=0)), [0, 0, 1.])), .0165 * k, .0125 * k, .8, (8, 5, 4)[level], 'roof')]
    if level == 0: out.append(bits.tube('trim', np.array([[2.02, 1.575, .585], [2.02, 1.645, .584]]), [1, 0, 0], [0, 0, 1], [.055, .040], [.014, .011], .5, 6, 'roof'))
    return [dict(p, part='roof_rail') for p in out]


def spoiler(S, level):
    """the painted end of the roof that stands out over the rear glass, black below, with the third brake lamp under its lip: half of it"""
    V = views(S)['top']; z = np.array(([.0005, .15, .27, .38, .46, .53, .575, .600], [.0005, .27, .47, .600], [.0005, .42, .600])[level]); q = lambda x, d: (lambda p: p[0] + p[1] * d)(S.body.at(V(np.stack([x, z], 1)))); t = np.clip(z / .60, 0, 1)
    a = q(3.205 - .035 * t ** 2 - .070 * t ** 6, .0004); b = q(3.345 - .030 * t ** 2 - .070 * t ** 6, -.004); lip = np.stack([3.368 - .040 * t ** 2 - .115 * t ** 6, 1.503 - .010 * t ** 2 - .030 * t ** 6, z], 1); mid = (a + lip) / 2 + np.stack([0 * z, .006 * (1 - t ** 6), 0 * z], 1); low = lip + np.stack([-.008 * (1 - t ** 8), -.024 * (1 - .7 * t ** 6), 0 * z], 1); under_ = (low + b) / 2 + np.stack([0 * z, .010 * (1 - t ** 6), 0 * z], 1); up = lambda P: np.tile([.15, 1., 0], (len(P), 1)); G = [a, mid, lip] if level < 2 else [a, lip]
    out = [sheet('paint', np.stack(G, 1), name='lid', out=up), sheet('gloss', np.stack([lip, low], 1), name='lid', out=lambda P: np.tile([1., -.2, 0], (len(P), 1))), sheet('gloss', np.stack([low, under_, b] if level == 0 else [low, b], 1), name='lid', out=lambda P: np.tile([0, -1., 0], (len(P), 1)))]
    for p in out:
        k = p['P'][:, 2] < 1e-3; p['P'][k, 2] = 0; p['N'][k, 2] = 0; p['N'] = unit(p['N'])
    zs = np.array([0, .12, .235]); at = lambda A: np.stack([np.interp(zs, z, A[:, i]) for i in (0, 1)] + [zs], 1) + [.0025, 0, 0]; A, B_ = at(lip), at(low); u = A * .80 + B_ * .20; v = A * .15 + B_ * .85; out.append(dict(sheet('light_stop', np.stack([u, v], 1), name='lid', out=lambda P: np.tile([1., 0, 0], (len(P), 1))), piece='lamp', part='stop')); return [dict(p, part=p.get('part', 'spoiler')) for p in out]


# ---- fittings
def mirror(S, level):
    """a shell with flat faces and round edges, broad at the car and lower at its outer end, on a flat black foot that runs on under it to its outer end"""
    at, (L, h, w), (x, y, long) = np.array(MIRROR['at']), MIRROR['size'], MIRROR['foot']; m, n = ((6, 20), (3, 10), (3, 6))[level]; s = np.sin(np.linspace(0, np.pi / 2, m)); t = np.arange(n + 1) * 2 * np.pi / n; sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; name = 'doorF'
    def ring(s, grow=1.):
        k = (1 - s ** 3.2) ** .52 * grow; p = .55 + .45 * s ** 1.5; a, b = sgn(np.sin(t), p), sgn(np.cos(t), p)  # square at the glass, round at the nose
        return np.stack([at[0] - L * s + .030 * b * (1 - s) + .008 * a * (1 - s), at[1] + h * k * a * (1 - .12 * b) - .012 * b * k - .012 * s, at[2] + w * k * b - .022 * s], -1)
    G = np.stack([ring(v) for v in s], 1); mid = at - [L * .35, 0, 0]; out = lambda P: P - mid; back = lambda P: np.tile([1., 0, 0], (len(P), 1))
    parts = [bits.sheet('paint', G, name=name, out=out)]; lip = np.stack([ring(0), ring(0, .95) + [-.001, 0, 0], ring(.05, .92)], 1) if level < 2 else np.stack([ring(0), ring(.05, .92)], 1); parts.append(bits.sheet('gloss', lip, name=name, out=lambda P: back(P) + (mid - P) * 3)); face = ring(.045, .925); c = face[:-1].mean(0); parts.append(bits.sheet('mirror', np.stack([face, np.tile(c, (n + 1, 1))], 1), name=name, out=back))
    X, N = S.body.at(S.body.uv(bits.lift(S, np.array([[x, y]])))); X, N = X[0], N[0]; end = at + [-L * .40, -h * .98, -w * .60]; last = at + [-L * .36, -h * .90, w * .84]; go = np.stack([X - N * .016, end, (end + last) / 2 + [0, -.004, 0], last, last + [0, .004, .006]]); k = np.array([0, .5, .8, .96, 1.])[:, None]; go, k = (go, k) if level < 2 else (go[[0, 3]], k[[0, 3]])
    parts.append(bits.tube('gloss', go, [1, 0, 0], unit(np.cross(end - X, [1., 0, 0])), np.interp(k[:, 0], [0, .5, .96, 1], [long, .050, .040, 1e-4]), np.interp(k[:, 0], [0, .5, .96, 1], [.022, .014, .010, 1e-4]), .6, (10, 4, 4)[level], name)); return parts


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += bars(S, R, level) + slats(S, R, level) + moulding(S, level) + rails(S, level) + spoiler(S, level) + of('mirror', mirror(S, level))
    face = lambda view, y, z=.24: S.ring.at(view(np.array([[a, y + b] for a in (.002, z) for b in (-.05, 0, .05)])))[0][:, 0]
    front = bits.plate((face(V['front'], PLATE['F']).min() - .013, PLATE['F']), True, name='front', deep=.055); rear = [dict(p, piece='plate') for p in bits.plate((face(V['back'], PLATE['R']).max() + .006, PLATE['R']), False, name='lid', deep=.035)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    low = S.ring.P[::-1, 0]; low = low[(low[:, 0] > 3.24) & (low[:, 2] < .90)]; a = low[np.linspace(0, len(low) - 1, (10, 7, 4)[level]).astype(int)]; z = a[:, 2]; f = z / z.max(); a = a + [-.006, .003, 0]; g = a + np.stack([-.14 + .02 * f, -.085 * (1 - f ** 4) - .004, -.05 * f], 1); g[0, 2] = 0; two.append(sheet('shadow', np.stack([a, g], 1), name='rear', out=lambda P: np.tile([1., -.1, 0], (len(P), 1))))  # behind the lower edge of the rear bumper: what is seen under it is the dark underside, not the road through the car
    if level < 2:
        two += [dict(p, part='handle') for h in 'FR' for p in bits.handle(S, *GRIP[h], 'door' + h, fine, .225, 'paint')]; one += [dict(p, part='fin') for p in bits.fin(S, 2.83, fine=fine, long=.170, tall=.070, half=.028)]
        x, y, z = PIPE['at']; r = PIPE['radius']; n = (10, 6)[level]; T = np.array([(-.30, r), (0, r), (-.03, r - .003)]); one += [dict(p, P=p['P'] + [x, y, z], part='exhaust') for p in (turned('steel', T[:2, 0], T[:2, 1], n, lambda q: q * [0, 1, 1] + [1e-3, 0, 0], 'pan'), turned('void', [-.01, -.01], [.0002, r - .001], n, lambda q: np.array([1., 0, 0]), 'pan'))]
    if level == 0:
        one += [dict(p, part='wiper') for p in wipers(S, fine)]
        K = Sheets(S, .2, 0, 1, 0, .0006, .002); x0, x1, y0, y1, r = FLAP; line = np.array(Polygon([(x0 + r, y0 + r), (x1 - r, y0 + r), (x1 - r, y1 - r), (x0 + r, y1 - r)]).buffer(r, quad_segs=5).exterior.coords); K.ribbon('gloss', 'body', V['flank'](panels.dense(line, .04)), .0032, -.0012, name='side', step=.03); one += [dict(p, part='flap') for p in K.parts]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .19, .38, .56, .70, .79], [.118, .130, .174, .255, .355, .45]) + d * .90; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.60, -.020), (.26, .024)], [(.58, .018), (-.06, .032)], fine=fine, high=.008) + bits.wiper(screen, [(.02, -.020), (-.34, .024)], [(-.12, .014), (-.62, .028)], fine=fine, high=.008)


# ---- the wheels
DEG = lambda a, r: (-r * np.sin(np.radians(a)), r * np.cos(np.radians(a)))  # an angle from the top, clockwise as seen from outside the left side (its front is on the left), and a radius -> (z, y)
ARC = lambda a, b, r, n=5: [DEG(t, r) for t in np.linspace(a, b, n)]
OUT = .2405  # where the bright faces end at the rim
WINDOWS = [[(-18.0, .2330), (5.6, .2330), (7.4, .1800), (-12.8, .1870)], [(-44, .2310), (-14.5, .1675), (-10.5, .1240), (-22.4, .1020), (-55, .2230)], [(2, .1570), (15, .1610), (31.5, .0880), (8, .0900)]]  # the openings of one of the five parts (degrees, metres): between the bright tooth and the rim, the large one under the blade, the slot beside the star in the middle
BLADE = [*ARC(-44.7, -20.6, OUT, 5), DEG(-14.2, .1823), DEG(9.1, .1752), DEG(7.1, OUT), *ARC(9.5, 27.3, OUT, 4), *ARC(27.3, 12.2, .2310, 4), DEG(16.4, .1690)]  # the bright face: broad along the rim, in to a tooth, back out to the rim and on along it as a thin line to the next one
SLOT = [(-25.2, .2330), (-22.9, .2330), (-18.9, .1980), (-21.8, .1995)]  # a dark slot in the broad part


def turned72(q, i): a = np.pi * 2 / 5 * i; q = np.asarray(q, float); return np.stack([q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a), q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a)], 1)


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
    s = WHEEL; w, r, f = s['width'] / 2, s['rim'], s['face']; n = (26, 12, 10)[level]; out = lambda q: np.array([1., 0, 0]); face = lambda q: f + .008 * smooth((q - .06) / .13) - .006 * smooth((.044 - q) / .010)  # the face lies deepest at the hub and comes out to the rim
    blades = [Polygon(turned72(BLADE, i)).buffer(0) for i in range(5)]; windows = [Polygon(turned72([DEG(*p) for p in q], i)) for i in range(5) for q in (WINDOWS if level == 0 else WINDOWS[:2])]; slots = [Polygon(turned72([DEG(*p) for p in SLOT], i)) for i in range(5)]; disc = Polygon([((r - .004) * np.sin(t), (r - .004) * np.cos(t)) for t in np.arange(n) * 2 * np.pi / n])
    if level == 2:
        return [turned('tyre', [w - .015, w, w - .022, -w + .022], [r, r + .040, RADIUS, RADIUS], 10, lambda q: q * [.6, 1, 1], 'tyre'), turned('gloss', [f, w - .015], [.0002, r], 12, out, 'rim'), turned('tyre', [-w + .022, -w + .022], [RADIUS, .0002], 8, lambda q: np.array([-1., 0, 0]), 'inner')] + [flat('cutface', biggest(g.simplify(.006)), lambda q: 0 * q + f + .016) for g in blades]
    fine = 1 - level; m_ = 12 if fine else 8  # corners of the discs that close it: their sides, not their corners, must reach the rim
    side = [(w - .012, r + .001), (w - .003, r + .011), (w + .001, r + .038), (w - .007, RADIUS - .012), (w - .022, RADIUS - .001)] if fine else [(w - .012, r), (w, r + .036), (w - .02, RADIUS - .001)]
    T = np.array(side + ([(-w + .022, RADIUS - .001), (-w, r + .040), (-w + .012, r)] if fine else [(-w + .02, RADIUS - .001), (-w + .006, r)])); L = [turned('tyre', T[:, 0], T[:, 1], n, lambda q: q * [.6, 1, 1], 'tyre')]
    lip = np.array([(w - .012, r + .004), (w - .0075, r - .0005), (w - .010, r - .004)] if fine else [(w - .012, r + .004), (w - .010, r - .004)]); barrel = np.array([(w - .010, r - .004), (.02, r - .020), (-w + .012, r - .002)] if fine else [(w - .012, r), (0., r - .020)])  # it begins where the lip ends
    L += ([turned('alloy', *lip.T, n, lambda q: q * [0, -.4, -.4] + [1, 0, 0], 'lip')] if fine else []) + [turned('barrel', *barrel.T, n, lambda q: -q * [0, 1, 1], 'barrel')]
    hole = unary_union(windows); bright = unary_union([g.simplify(.0006 if fine else .003) for g in blades]) - hole - (unary_union(slots) if fine else Polygon()); plate = disc - hole - bright; L += [flat('alloy', g, face) for g in parts_of(plate)] + [flat('cutface', g, lambda q: face(q) + .0004) for g in parts_of(bright)]
    for g in windows if fine else ():  # the sides of the openings: a bevel, then straight in
        q = np.array(g.exterior.coords)[:-1]; x = face(np.hypot(*q.T)); m = np.array(g.centroid.coords[0]); rows = [np.c_[x, q[:, ::-1]], np.c_[x - .012, (q + (m - q) * .09)[:, ::-1]], np.c_[x - .045, (q + (m - q) * .12)[:, ::-1]]]; L.append(sheet('alloy', np.stack(rows, 1), True, 'side of an opening', lambda P, m=m: np.array([0, m[1], m[0]]) - P * [0, 1, 1]))
    if fine:
        for i in range(5):
            c = turned72([DEG(20, .0570)], i)[0]; t = np.arange(6) * np.pi / 3; L.append(dict(role='steel', P=np.c_[np.full(6, f + .002), c[1] + .0085 * np.sin(t), c[0] + .0085 * np.cos(t)], N=np.tile([1., 0, 0], (6, 1)), F=np.array([[0, k + 1, k] for k in range(1, 5)]), name='nut'))
        L += [turned('gloss', [f - .001, f - .003], [.0002, .030], 10, out, 'cap'), turned('iron', [.030, .030, .012], [.060, s['disc'] - .002, s['disc']], 16, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')]
    L += [turned('liner', [.004, .004] if fine else [.02, .02], [.0002, (r - .018) / np.cos(np.pi / m_)], m_, out, 'back'), turned('liner', [.03 - w] * 2, [(r + .004) / np.cos(np.pi / m_), .0002], m_, lambda q: np.array([-1., 0, 0]), 'inner')]  # seen from under the car the wheel is closed
    return L


# ---- below and inside
PAN = [-.80, -.45, 0, 2.10, 2.70, 3.10, 3.50, 3.70], [.250, .225, .212, .212, .225, .245, .300, .365]  # how high the pan lies along the car (x, y)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); inner = .565; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .55)
    for h in 'FR':
        t = np.linspace(-.40, np.pi + .40, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - ARCH; q = HUB[h] + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[HUB[h] + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .72)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .004); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > .035]); j = (k + 1) % n
    K.add('trim', np.concatenate([P - N * top, P - N * floor]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]), 'frame')


def opened(S, B, R, level):
    """what an open door, hood or boot shows: the frames of the doors, the inner side of the lids, the tray under the hood, the floor and the sides of the boot"""
    step, fine, sag = ((.8, .009, .014), (1., .022, .020))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); W = unary_union([B[k] for k in ('pane_S', 'pane_F', 'pane_R', 'pane_Q')]); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    def edged(*a):
        """the side of an opening whose edge follows the skin closely: between two of its points it is a straight line, and where the side is creased it would come through"""
        old, K.fine = K.fine, .0045 if level == 0 else fine; K.wall(*a); K.fine = old
    for F in (B['doorF'], B['doorR']): F = F.simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame')
    for F, name in ((B['doorF'], 'doorF'), (B['doorR'], 'doorR')):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(max(.004, fine * level)).buffer(-.002, join_style='mitre'), .006, .036, name)
        if level == 0: F = F.simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.056, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = biggest(R['lidpart'].buffer(1e-4)); upper = biggest(B['gate'] - inset('body', B['pane_B'], .022))  # all but the pane itself, also behind the black border of the glass; `inset` leaves no bar down the middle
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    def own_(chart, g):
        """the edges of a lid that are edges of the car, without those that run along the join of the two charts"""
        o = g.boundary - rest[chart].buffer(2e-3); return [l for l in getattr(o, 'geoms', [o]) if not l.within(rest[chart].buffer(.05))]
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in own_(chart, g)])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the hatch: a painted edge, and a mat of felt or a panel within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, g & edge, depth=d, name=name, **plain); K.cut('felt', chart, (g - edge).simplify(fine), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.014, cap_style='flat') for q in ([(-.60, .20), (.00, .17)], [(-.48, .56), (.08, .52)], [(-.28, .002), (-.28, .62)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    k = len(K.parts); K.cut('interior', 'body', inset('body', upper, .004).simplify(fine), depth=.024, name='lid', **plain); K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]  # the frame of the window of the hatch, from inside
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it
    nose_ = cKDTree(S.body.P[0, S.row(7):]); back = lambda P: np.array([-.016, 0, 0]) * (1 - smooth(nose_.query(P)[0] / .12))[:, None]; drop = lambda P: back(P) + np.array([0, 1., 0]) * (.024 + .071 * smooth((nose_.query(P)[0] - .09) / .20))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps lie right below it; and there it also stands back, for the lip of the hood is upright
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0] - back(P), P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['gate']), ('ring', whole_lid)): own = own_(chart, g); K.cut('paint', chart, unary_union([g & l.buffer(.040, cap_style='flat') for l in own]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    x0, x1, y0, y1, w = 2.62, 3.54, .735, 1.120, .550  # the boot: from the back of the rear seat to the sill, its floor and its shelf, half its width
    quad([(x0, y0, w), (x0, y0, -w), (x1, y0, -w), (x1, y0, w)], (0, 1, 0))
    near = [(3.36, 1.12, .605), (3.44, 1.12, .600), (3.471, 1.0, .584), (3.513, .84, .564), (x1, y0, w), (x1, y0, .40), (x1, y0, 0)]; far = [(3.35, 1.225, .690), (3.490, 1.162, .702), (3.535, .960, .684), (3.560, .780, .640), (3.590, .682, .590), (3.655, .640, .420), (3.682, .638, 0)]
    for k in (1, -1): [quad([(x, y, z * k) for x, y, z in (near[i], near[i + 1], far[i + 1], far[i])], (1, .3, -.4 * k)) for i in range(6)]  # from the mouth of the boot out to the frame of the hatch: without it one looks past the trim at the street
    for k in (1, -1): quad([(x0, y0, w * k), (x1, y0, w * k), (x1 - .10, y1, .600 * k), (x0 + .12, y1, .640 * k)], (0, .1, -k))
    quad([(x0, y0, w), (x0, y0, -w), (x0 + .10, y1, -w), (x0 + .10, y1, w)], (1, 0, 0)); quad([(.56, .27, .74), (.56, .27, -.74), (.51, .72, -.74), (.51, .72, .74)], (1, .08, 0)); quad([(.51, .72, .74), (.51, .72, -.74), (.49, 1.09, -.72), (.49, 1.09, .72)], (1, .08, 0)); [quad([(.60, .345, .655 * k), (2.36, .345, .655 * k), (2.36, .300, .835 * k), (.60, .300, .835 * k)], (0, 1, .001)) for k in (1, -1)]; low = [(.125, 0), (.174, .38), (.255, .56), (.355, .70)]; [quad([(p[0], 1.09, p[1] * k), (q[0], 1.09, q[1] * k), (.49, 1.09, q[1] * k), (.49, 1.09, p[1] * k)], (0, 1, .001)) for k in (1, -1) for p, q in zip(low, low[1:])]; return A  # from the floor out over the sills, or an open door shows the street; and from the top of the bulkhead forward under the cowl


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the battery, the tank. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.040: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by; n, m = (8, 4) if level == 0 else (6, 3)
    return [box(r, (x, under_(x - a * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', -.18, .06, .17, .042, .23), ('cover', -.24, .44, .14, .036, .12), ('tank', -.10, -.56, .07, .032, .08), ('ridge', -.26, -.38, .13, .036, .10))[:1 if level else None]]


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, the arm rest, the pocket
    'F': [('interior', .060, [(.62, 1.00), (1.54, 1.03), (1.55, 1.10), (.64, 1.075)]), ('field', .050, [(.60, .78), (1.52, .80), (1.53, 1.01), (.59, .975)]), ('interior', .095, [(.80, .71), (1.50, .745), (1.51, .82), (1.10, .80), (.80, .765)]), ('interior', .072, [(.82, .40), (1.48, .41), (1.47, .54), (.86, .53)]), ('ridge', .052, [(.62, .42), (.76, .42), (.76, .58), (.62, .58)])],
    'R': [('interior', .060, [(1.64, 1.035), (2.52, 1.08), (2.57, 1.135), (1.65, 1.11)]), ('field', .050, [(1.63, .81), (2.46, .83), (2.55, 1.06), (1.64, 1.02)]), ('interior', .095, [(1.65, .75), (2.25, .775), (2.32, .85), (1.92, .84), (1.65, .82)]), ('interior', .072, [(1.64, .41), (2.02, .42), (2.08, .54), (1.64, .54)])]}


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    K = Sheets(S, .5, 0, 1, 0, (.004, .010)[level], .010); flank = views(S)['flank']; W = unary_union([B[k] for k in ('pane_S', 'pane_F', 'pane_R', 'pane_Q')]).buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for h, L in () if level else DOORS.items():
        for role, deep, q in L[1:2] if level else L:
            g = Polygon(flank(dense(q, .04))).buffer(0); g = biggest((g.buffer(-.012).buffer(.012, quad_segs=2) if role != 'silver' else g) & B['door' + h].buffer(-.022) - W).simplify((.0015, .006)[level])
            K.cut(role, 'body', g, depth=deep, name='door' + h, **plain)
            if role != 'silver' and not level: K.wall(role, 'body', g, .028, deep, 'door' + h)
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


# ---- what is seen through the windows
CABIN = dict(seats=[(1.36, .640, .370, .250), (1.36, .640, -.370, .250)], bench=(2.20, .665, .57), dash=[(.52, 1.090), (.74, 1.115), (.89, 1.080), (.92, .93), (.83, .72), (.69, .54)], wheel=(1.010, 1.040, .370, .180, .42), floor=(.62, 2.45, .345, .66), console=1.32, rests=.33)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .665, z), floor=.345, feet=((f, .42, z + .085), (f, .42, z - .085))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.36, .37, .80), ('passenger', 'right', 'FR', 1.36, -.37, .84), ('rear_left', 'left', 'RL', 2.17, .34, 1.68), ('rear_right', 'right', 'RR', 2.17, -.34, 1.68))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    edge = [(.17, 1.100, .55), (.40, 1.105, .705), (1.0, 1.112, .790), (2.0, 1.165, .780), (2.6, 1.225, .745), (3.1, 1.270, .690), (3.48, 1.195, .64)]  # out to the skin on every side
    floor = edge + [(x, y, -z) for x, y, z in edge[::-1]]; face(floor, (0, 1, 0)); face(floor, (0, -1, 0))
    for k in (1, -1): face([(3.02, 1.27, .68 * k), (3.38, 1.20, .64 * k), (3.18, 1.41, .55 * k), (2.93, 1.45, .58 * k)], (0, 0, -k))  # the rear pillars from inside
    roof = [(1.22, 1.525, .545), (1.85, 1.575, .550), (2.60, 1.540, .540), (3.10, 1.480, .530)]; face(roof + [(x, y, -z) for x, y, z in roof[::-1]], (0, -1, 0))  # and the roof
    for x0, x1, y, z, w, k in ((1.60, 1.72, 1.40, .37, .22, .14), (1.60, 1.72, 1.40, -.37, .22, .14), (2.50, 2.62, 1.37, 0, .56, .47)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, 1.12, z + w), (x0, 1.12, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, 1.12, z + w), (x1 + .02, 1.12, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_S', 'pane_F', 'pane_R', 'pane_Q')]); u0, u1 = .47, 3.36; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[m], by) & B[m]) for n, m, by in (('shield', 'shield', .028), ('back', 'pane_B', .030))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest(unary_union([B[k] for k in ('side', 'foot_F', 'foot_R', 'fender', 'sail', 'dlo_Q')]) & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035), ('body', rest(B['shield'], clear['shield']), 'cabin', 'interior', .035)] + [('body', rest(B[d].simplify(.012 * level) if level else B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge', P=p['P'] - p['N'] * .005 * smooth((.37 - p['P'][:, 1:2]) / .05)) if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    def plane(q, n, both=False, role='interior', name='cabin'):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role=role, P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name=name))
    plane([(2.72, 1.135, .66), (2.72, 1.135, -.66), (3.42, 1.150, -.60), (3.42, 1.150, .60)], (0, 1, 0)); plane([(2.72, 1.134, .66), (2.72, 1.134, -.66), (3.42, 1.149, -.60), (3.42, 1.149, .60)], (0, -1, 0))  # the blind over the boot
    plane([(.56, 1.095, .55), (.56, 1.095, .755), (.92, 1.075, .765), (.92, 1.075, .55)], (0, 1, 0), True)  # the ends of the dashboard reach the doors
    plane([(.165, 1.105, .50), (.165, 1.105, -.50), (.34, 1.112, -.66), (.34, 1.112, .66)], (0, 1, 0)); plane([(.34, 1.112, .66), (.34, 1.112, -.66), (.56, 1.095, -.745), (.56, 1.095, .745)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    plane([(3.44, .92, .55), (3.44, .92, .675), (3.44, 1.150, .665), (3.44, 1.150, .55)], (-1, 0, 0), True); plane([(3.44, .92, .675), (3.12, .92, .805), (3.12, 1.150, .770), (3.44, 1.150, .665)], (-1, 0, -.6), True)  # before the rear lamps, or their red glass shows from in front through the windscreen
    x0, x1, y, wide = CABIN['floor']; plane([(x0, y, wide), (2.28, y, wide), (2.28, y + .05, .820), (x0, y + .05, .820)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.28, .36, .820), (2.33, .60, .825), (2.50, .78, .830), (2.76, .835, .835), (3.12, .78, .81)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .50), (*c[:2], .50), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
