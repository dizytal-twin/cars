"""What is not cut from the skin: the slats in the mouth, mirrors, wipers, plates, wheels, the wheel houses and the pan, what an open door or hatch shows, and what is seen through the windows. The way it is put together comes from cars/science-evening/make/parts.py.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, TYRE
import bits
import panels
import wheels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest, curve
from panels import ARCH
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = dict(radius=RADIUS, width=TYRE['F'], rim=.2520, face=.096, hub=.046, disc=.168)  # 19 inch under a cover
PLATE = dict(F=(-.862, .505), R=(3.874, .900))  # x and y of the middle of their faces
MIRROR = dict(at=(.862, 1.130, .962), size=(.205, .064, .098), foot=(.690, 1.030, .070))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.2), flank=View(K, b, X, Y, lambda P: row[None] < S.row(6) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(7.5)) & (P[..., 0] < 2.6)))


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


def bars(S, R, level):
    """the slats that lie deep in the one opening of the nose: level, each the same"""
    if level == 2: return []
    front = views(S)['front']; room = R['mouth'].buffer(-.004); out = []
    for y in (.292, .322, .352) if level == 0 else (.300, .345): out += blade(S.ring, front(panels.dense([(.002, y), (.50, y)], .02)), room, 'slat', 'void', .007 if level == 0 else .012, .050, .026, .16, 1 - level, 'front')
    return [dict(p, part='grille') for p in out]


# ---- fittings
def mirror(S, level):
    """a shell with flat faces and round edges, broad at the car and lower at its outer end, on a flat black foot that runs on under it to its outer end"""
    at, (L, h, w), (x, y, long) = np.array(MIRROR['at']), MIRROR['size'], MIRROR['foot']; m, n = ((6, 22), (3, 10), (3, 8))[level]; s = np.sin(np.linspace(0, np.pi / 2, m)); t = np.arange(n + 1) * 2 * np.pi / n; sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; name = 'doorF'
    def ring(s, grow=1.):
        k = (1 - s ** 3.2) ** .52 * grow; p = .55 + .45 * s ** 1.5; a, b = sgn(np.sin(t), p), sgn(np.cos(t), p)  # square at the glass, round at the nose
        return np.stack([at[0] - L * s + .030 * b * (1 - s) + .008 * a * (1 - s), at[1] + h * k * a * (1 - .12 * b) - .012 * b * k - .012 * s, at[2] + w * k * b - .022 * s], -1)
    G = np.stack([ring(v) for v in s], 1); mid = at - [L * .35, 0, 0]; out = lambda P: P - mid; back = lambda P: np.tile([1., 0, 0], (len(P), 1))
    parts = [bits.sheet('paint', G, name=name, out=out)]; lip = None if level == 2 else np.stack([ring(0), ring(0, .95) + [-.001, 0, 0], ring(.05, .92)], 1); parts += [] if level == 2 else [bits.sheet('gloss', lip, name=name, out=lambda P: back(P) + (mid - P) * 3)]; face = ring(.045, .925); c = face[:-1].mean(0); parts.append(bits.sheet('mirror', np.stack([face, np.tile(c, (n + 1, 1))], 1), name=name, out=back))
    X, N = S.body.at(S.body.uv(bits.lift(S, np.array([[x, y]])))); X, N = X[0], N[0]; end = at + [-L * .40, -h * .98, -w * .60]; last = at + [-L * .36, -h * .90, w * .84]; go = np.stack([X - N * .016, end, (end + last) / 2 + [0, -.004, 0], last, last + [0, .004, .006]]); k = np.array([0, .5, .8, .96, 1.])[:, None]
    parts.append(bits.tube('gloss', go, [1, 0, 0], unit(np.cross(end - X, [1., 0, 0])), np.interp(k[:, 0], [0, .5, .96, 1], [long, .050, .040, 1e-4]), np.interp(k[:, 0], [0, .5, .96, 1], [.022, .014, .010, 1e-4]), .6, (10, 4, 4)[level], name)); return parts


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += bars(S, R, level) + of('mirror', mirror(S, level))
    top = View(Sheets(S), S.body, X, Z, lambda P: (P[..., 1] > 1.2) & (P[..., 0] > 2.6)); q = top(np.array([(x + .08 * (z / .15) ** 2 * -.25, z) for x in (3.082, 3.094) for z in (.002, .075, .15)])); P, N = S.body.at(q); P = P + N * (.0018 if level == 0 else .006); P[[0, 3], 2] = 0; N = N.copy(); N[[0, 3], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, N[0]), name='lid', piece='lamp', part='stop'))  # the third brake lamp, along the upper edge of the rear window
    front = bits.plate(PLATE['F'], True, name='front', deep=.040); rear = bits.plate(PLATE['R'], False, name='lid', deep=.050); plates = [dict(p, piece='plate', part='plate') for p in front] + [dict(p, piece='plate_R', part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level == 0: one += [dict(p, part='wiper') for p in wipers(S, fine)]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .24, .48, .64, .715], [.125, .140, .195, .268, .318]) + d * .85; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.60, -.012), (.24, .030)], [(.58, .024), (-.06, .034)], fine=fine, high=.009) + bits.wiper(screen, [(-.05, -.012), (-.36, .028)], [(-.13, .022), (-.60, .030)], fine=fine, high=.009)


# ---- the wheels
DEG = lambda a, r: (-r * np.sin(np.radians(a)), r * np.cos(np.radians(a)))  # an angle from the top, clockwise as seen from outside the left side (its front is on the left), and a radius -> (z, y)
# The cover of the wheel (read from a photograph from the side): seven broad blades of one flat face each, and between them deep dark pockets. A blade has one straight edge, that runs on to the hub, and one that swings in near the hub
SLOT = [(28.0, .962), (29.6, .840), (28.6, .700), (24.8, .560), (26.6, .425), (36.0, .366), (47.0, .336), (60.2, .322), (55.4, .560), (52.0, .962)]  # a pocket: degrees after the straight edge of its blade, share of the radius
HOLE = [(31.6, .830), (30.6, .700), (27.4, .570), (30.0, .450), (39.0, .405), (43.0, .430), (41.2, .600), (40.6, .830)]  # the half of it beside the swung edge is open, the other a black slope
BLADES = 7


def turned_(q, i, by=0.): return [DEG(a + 360 / BLADES * i + by, r * WHEEL['rim']) for a, r in q]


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
    s = WHEEL; w, r, f = s['width'] / 2, s['rim'], s['face']; n = (28, 16, 12)[level]; out = lambda q: np.array([1., 0, 0]); face = lambda q: f + .010 * smooth((q - .05) / .15)  # the face lies a little deeper at the hub
    slots = [Polygon(turned_(SLOT, i)).buffer(0) for i in range(BLADES)]; holes = [Polygon(turned_(HOLE, i)).buffer(0) for i in range(BLADES)]; around = lambda q, m=n: Polygon([(q * np.sin(t), q * np.cos(t)) for t in np.arange(m) * 2 * np.pi / m])
    if level == 2:
        return [turned('tyre', [w - .015, w, w - .022, -w + .022], [r, r + .040, RADIUS, RADIUS], 14, lambda q: q * [.6, 1, 1], 'tyre'), turned('gloss', [f, w - .015], [.0002, r], 14, out, 'rim'), turned('tyre', [-w + .022, -w + .022], [RADIUS, .0002], 8, lambda q: np.array([-1., 0, 0]), 'inner')] + [flat('cutface', Polygon([DEG(a + 360 / BLADES * i, q * r) for a, q in ((0, .99), (28, .99), (27, .55), (9, .30))]), lambda q: 0 * q + f + .018) for i in range(BLADES)] + [flat('cutface', around(.105, 7), lambda q: 0 * q + f + .018)]
    fine = 1 - level; side = [(w - .012, r + .001), (w - .003, r + .011), (w + .001, r + .038), (w - .007, RADIUS - .012), (w - .022, RADIUS - .001)] if fine else [(w - .012, r), (w, r + .036), (w - .02, RADIUS - .001)]
    T = np.array(side + ([(-w + .022, RADIUS - .001), (-w, r + .040), (-w + .012, r)] if fine else [(-w + .02, RADIUS - .001), (-w + .006, r)])); L = [turned('tyre', T[:, 0], T[:, 1], n, lambda q: q * [.6, 1, 1], 'tyre')]
    lip = np.array([(w - .013, r + .003), (w - .0085, r - .0010), (w - .0125, r - .0055)] if fine else [(w - .013, r + .003), (w - .011, r - .005)]); L += [turned('alloy', *lip.T, n, lambda q: q * [0, .5, .5] + [1, 0, 0], 'lip'), turned('gloss', [w - .0125, f + .008], [r - .0050, r - .0085], n, lambda q: -q * [0, 1, 1] + [.03, 0, 0], 'joint')]
    disc = around(r - .0065); thin = .0004 if fine else .003; cap = around(.0375, 14 if fine else 7); slots = [g.simplify(thin) for g in slots]; holes = [g.simplify(thin) for g in holes]; bright = disc - unary_union(slots) - cap; L += [flat('cutface', g, face) for g in parts_of(bright)]
    def side_of_(g, role, top, deep, by):
        q = np.array(g.exterior.coords)[:-1]; x = top(np.hypot(*q.T)); m = np.array(g.centroid.coords[0]); rows = [np.c_[x, q[:, ::-1]], np.c_[x - deep, (q + (m - q) * by)[:, ::-1]]]; return sheet(role, np.stack(rows, 1), True, 'side of an opening', lambda P: np.array([0, m[1], m[0]]) - P * [0, 1, 1])
    low = lambda q: face(q) - .014
    for g, k in zip(slots, holes):
        L += [side_of_(g, 'gloss' if not fine else 'cutface', face, .005, .035)] if fine else []; g_ = Polygon(np.array(g.exterior.coords) + (np.array(g.centroid.coords[0]) - np.array(g.exterior.coords)) * .035) if fine else g; L += [flat('gloss', p, (lambda q: face(q) - .005) if fine else face) for p in parts_of(g_ - k)]; L.append(side_of_(k, 'gloss', (lambda q: face(q) - .005) if fine else face, .050, .08))
    L += [turned('cutface', [face(.0375), f - .006, f - .006], [.0375, .0300, .0285], 14, lambda q: -q * [0, 1, 1] + [.02, 0, 0], 'bowl'), turned('cutface', [f + .001, f - .001, f - .008], [.0002, .0262, .0285], 14, lambda q: q * [0, .3, .3] + [.05, 0, 0], 'cap')] if fine else [flat('cutface', cap, face)]
    if fine: L += [turned('iron', [.030, .030, .012], [.050, s['disc'] - .002, s['disc']], 18, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')]
    L += [turned('barrel', [w - .02, -w + .012], [r - .010, r - .002], n, lambda q: -q * [0, 1, 1], 'barrel'), turned('liner', [.004, .004] if fine else [.02, .02], [.0002, r - .004], 12 if fine else 8, out, 'back'), turned('liner', [.03 - w] * 2, [r + .004, .0002], 12 if fine else 8, lambda q: np.array([-1., 0, 0]), 'inner')]  # seen from under the car the wheel is closed
    return L


# ---- below and inside
PAN = [-.80, -.45, 0, 2.40, 2.89, 3.45, 3.86], [.236, .228, .226, .226, .232, .290, .318]  # how high the pan lies along the car (x, y)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); inner = .55; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        wide = ARCH[h]; side = low[(low[:, 2] > .55)]; foot = [np.arcsin(np.clip((HUB[h][1] - np.interp(HUB[h][0] + k * wide * .97, side[:, 0], side[:, 1])) / wide, 0, .9)) for k in (1, -1)]; t = np.linspace(-foot[0], np.pi + foot[1], n)  # down to the lower edge of the skin and no further: a point lifted up to it would leave the circle
        d = np.stack([np.cos(t), np.sin(t)], 1); out = (wide + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - wide; q = HUB[h] + d * wide; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[HUB[h] + d * (wide + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .004); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > .035]); j = (k + 1) % n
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
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = biggest(R['lidpart'].buffer(1e-4)); upper = biggest(B['gate'] - B['back'].buffer(-.022) - LineString(K.middle(S.body)[0]).buffer(.030).intersection(B['back'])) if B['gate'].area > B['back'].area else B['gate']
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    def own_(chart, g):
        """the edges of a lid that are edges of the car, without those that run along the join of the two charts"""
        o = g.boundary - rest[chart].buffer(2e-3); return [l for l in getattr(o, 'geoms', [o]) if not l.within(rest[chart].buffer(.05))]
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in own_(chart, g)])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the hatch: a painted edge, and a mat of felt or a panel within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, g & edge, depth=d, name=name, **plain); K.cut('felt', chart, (g - edge).simplify(fine), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.014, cap_style='flat') for q in ([(-.60, .16), (-.02, .16)], [(-.45, .42), (-.02, .50)], [(-.20, .002), (-.20, .58)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    k = len(K.parts); K.cut('interior', 'body', inset('body', upper, .004).simplify(fine), depth=.024, name='lid', **plain); K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]  # the frame of the window of the hatch, from inside
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it
    nose_ = cKDTree(S.body.P[0, S.row(8):]); drop = lambda P: np.array([0, 1., 0]) * (.024 + .071 * smooth((nose_.query(P)[0] - .09) / .20))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps lie right below it
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['gate']), ('ring', whole_lid)): own = own_(chart, g); K.cut('paint', chart, unary_union([g & l.buffer(.040, cap_style='flat') for l in own]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    A = K.both() + bay(S, level); q = [(-.64, .30), (-.62, .62), (-.50, .72), (-.28, .80), (-.28, .30)]; A += [dict(role='cover', P=(P := np.array([(x, .68, z * k) for x, z in q])), N=np.tile([0, 1., 0], (5, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]]), P, (0, 1, 0)), name='tray') for k in (1, -1)]  # under the ends of the tray, beside the lamps
    quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    x0, x1, y0, y1, w = 2.72, 3.765, .690, 1.060, .530  # the boot: from the back of the rear seat to the sill, its floor and its shelf, half its width
    quad([(x0, y0, w), (x0, y0, -w), (x1, y0, -w), (x1, y0, w)], (0, 1, 0)); sill = [(x1 + .100, -.002), (x1 + .092, .20), (x1 + .060, .40), (x1 + .007, .56), (x1 - .050, .665)]  # and on to the bumper, whose edge is round: no street between the two
    for k in (1, -1): [quad([(x1 - .12, y0 - .001, a[1] * k), (x1 - .12, y0 - .001, b[1] * k), (b[0], y0 - .001, b[1] * k), (a[0], y0 - .001, a[1] * k)], (0, 1, 0)) for a, b in zip(sill, sill[1:])]
    for k in (1, -1): quad([(x0, y0, w * k), (x1, y0, w * k), (x1 - .115, y1, .600 * k), (x0 + .1, y1, .600 * k)], (0, .1, -k))
    quad([(x0, y0, w), (x0, y0, -w), (x0 + .10, y1, -w), (x0 + .10, y1, w)], (1, 0, 0)); quad([(.60, .24, .74), (.60, .24, -.74), (.52, .66, -.74), (.52, .66, .74)], (1, .08, 0)); quad([(.52, .66, .74), (.52, .66, -.74), (.50, 1.0, -.74), (.50, 1.0, .74)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the rim of the front boot and its dark well. Large things in few steps of light and dark"""
    top = views(S)['top']; under_ = lambda x, z, by=.040: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by; n, m = (8, 4) if level == 0 else (6, 3); y = under_(-.60, .42) - .062; return [box('ridge', (-.36, y, 0), (.23, .026, .42), 'tray', n, m, .22), box('felt', (-.36, y + .010, 0), (.20, .020, .38), 'tray', n, m, .20)][:2 if level == 0 else 1]


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, the arm rest, the pocket
    'F': [('interior', .060, [(.62, .900), (1.60, .945), (1.62, 1.040), (.64, .985)]), ('field', .050, [(.60, .700), (1.58, .720), (1.60, .930), (.60, .885)]), ('interior', .095, [(.80, .630), (1.56, .670), (1.57, .750), (1.15, .735), (.80, .695)]), ('interior', .072, [(.80, .350), (1.55, .360), (1.54, .500), (.84, .490)])],
    'R': [('interior', .060, [(1.74, .950), (2.58, .990), (2.62, 1.085), (1.76, 1.045)]), ('field', .050, [(1.72, .730), (2.46, .760), (2.58, .975), (1.73, .935)]), ('interior', .095, [(1.72, .675), (2.38, .705), (2.42, .780), (2.02, .770), (1.72, .745)]), ('interior', .072, [(1.72, .370), (2.20, .380), (2.26, .500), (1.72, .490)])]}


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    K = Sheets(S, .5, 0, 1, 0, (.004, .010)[level], .010); flank = views(S)['flank']; W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]).buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for h, L in () if level else DOORS.items():
        for role, deep, q in L[1:2] if level else L:
            g = Polygon(flank(dense(q, .04))).buffer(0); g = biggest((g.buffer(-.012).buffer(.012, quad_segs=2) if role != 'silver' else g) & B['door' + h].buffer(-.022) - W).simplify((.0015, .006)[level])
            K.cut(role, 'body', g, depth=deep, name='door' + h, **plain)
            if role != 'silver' and not level: K.wall(role, 'body', g, .028, deep, 'door' + h)
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


# ---- what is seen through the windows
CABIN = dict(seats=[(1.46, .690, .375, .250), (1.46, .690, -.375, .250)], bench=(2.36, .720, .60), dash=[(.50, .985), (.86, 1.010), (.985, .985), (1.000, .930), (.930, .800), (.80, .56)], wheel=(1.085, .960, .375, .180, .42), floor=(.62, 2.62, .360, .72), console=1.30, rests=.34)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .710, z), floor=.360, feet=((f, .435, z + .09), (f, .435, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.46, .375, .86), ('passenger', 'right', 'FR', 1.46, -.375, .90), ('rear_left', 'left', 'RL', 2.33, .36, 1.82), ('rear_right', 'right', 'RR', 2.33, -.36, 1.82))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    edge = [(.24, .985, .76), (.50, .990, .825), (1.20, 1.010, .845), (2.40, 1.075, .780), (3.00, 1.110, .755), (3.50, 1.130, .720), (3.72, 1.135, .52), (3.805, 1.135, .24)]  # out to the skin on every side
    floor = edge + [(x, y, -z) for x, y, z in edge[::-1]]; face(floor, (0, 1, 0)); face(floor, (0, -1, 0))
    low = [(.500, 1.040, .800), (.655, 1.133, .730), (.870, 1.295, .690), (1.080, 1.402, .658), (1.530, 1.517, .615), (2.270, 1.515, .592), (2.780, 1.437, .597), (3.250, 1.305, .612)]; high = [(.340, 1.062, .690), (.510, 1.178, .690), (.755, 1.338, .655), (1.000, 1.448, .620), (1.500, 1.559, .580), (2.310, 1.536, .562), (2.840, 1.445, .538), (3.300, 1.320, .520)]  # the sides of the roof from inside, over the windows
    for a, b, c, d in zip(low, low[1:], high[1:], high): [face([p * np.array([1, 1, k]) for p in map(np.array, (a, b, c, d))], (0, -.3, -k)) for k in (1, -1)]
    for k in (1, -1): face([(3.02, 1.110, .660 * k), (3.48, 1.130, .57 * k), (3.24, 1.300, .50 * k), (2.98, 1.380, .55 * k)], (0, 0, -k))  # the rear pillars from inside
    for x0, x1, y, z, w, k in ((1.70, 1.84, 1.36, .375, .22, .13), (1.70, 1.84, 1.36, -.375, .22, .13), (2.62, 2.78, 1.32, 0, .58, .48)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, 1.00, z + w), (x0, 1.00, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, 1.00, z + w), (x1 + .02, 1.00, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]).buffer((0, -.028)[level], join_style='mitre'); u0, u1 = .20, 9.; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .034), ('glass', .020), ('back', .022))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it
    hide = [('body', rest((B['side'] | B['rail'] | B['dlo_Q'] | B['sill'] | B['trim_R'] | B['trim_F'] | B['fender']) & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035), ('body', rest(B['shield'], clear['shield']), 'cabin', 'interior', .035), ('body', rest(B['glass'], clear['glass']), 'cabin', 'interior', .035)] + [('body', rest(B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A) if k not in (11, 14)] + panels_of(S, B, level)  # no cluster before the driver and no small screen: one flat shelf, and in its middle
    x, y, z = CABIN['dash'][2][0] + .02, 1.055, 0; A.append(box('gloss', (x, y, z), (.010, .108, .178), 'cabin', 8, 4, .16)); A.append(box('ridge', (x - .030, y - .10, 0), (.020, .080, .040), 'cabin', 6, 3))
    def plane(q, n, both=False, role='interior', name='cabin'):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role=role, P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name=name))
    plane([(2.90, 1.075, .70), (2.90, 1.075, -.70), (3.52, 1.100, -.69), (3.52, 1.100, .69)], (0, 1, 0)); plane([(2.90, 1.074, .70), (2.90, 1.074, -.70), (3.52, 1.099, -.69), (3.52, 1.099, .69)], (0, -1, 0))  # the cover over the boot stays in its rails when the hatch goes up
    plane([(3.60, .93, .55), (3.60, .93, .655), (3.52, .93, .735), (3.52, 1.115, .705), (3.60, 1.145, .62), (3.60, 1.145, .55)], (-1, 0, -.3), True); plane([(3.29, .70, .865), (3.29, 1.115, .790), (3.525, 1.115, .705), (3.525, .70, .740)], (-.4, 0, -1), True)  # before the rear lamps, or their red shows from in front through the windscreen
    plane([(.07, .985, .46), (.07, .985, -.46), (.24, .985, -.56), (.24, .985, .56)], (0, 1, 0)); plane([(.24, .985, .56), (.24, .985, -.56), (.36, .985, -.70), (.36, .985, .70)], (0, 1, 0)); plane([(.36, .985, .70), (.36, .985, -.70), (.52, .985, -.77), (.52, .985, .77)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    plane([(.50, .984, .70), (.50, .984, .775), (.98, .984, .785), (.98, .984, .70)], (0, 1, 0), True)  # and its ends reach the doors
    x0, x1, y, wide = CABIN['floor']; plane([(x0, y, wide), (2.40, y, wide), (2.40, y + .03, .866), (x0, y + .03, .866)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.40, .36, .80), (2.47, .60, .86), (2.60, .76, .895), (2.89, .84, .91), (3.18, .76, .895), (3.40, .69, .80)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .565), (*c[:2], .565), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
