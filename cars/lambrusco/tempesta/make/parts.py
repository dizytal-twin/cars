"""What is not cut from the skin: mirrors, wipers, plates, exhausts, wheels, the wheel houses and the pan, what an open door or lid shows, and what is seen through the windows. The way it is put together comes from cars/gauss/y/make/parts.py.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, TYRE  # first: it knows where made/ is
import bits
import panels
from cabin import cabin, lump, swept
from cut import X, Y, Z, View, biggest
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

PLATE = dict(F=(-1.036, .255), R=(3.402, .366))  # x and y of the middle of their faces
PIPES = [(3.340, .370, .644), (3.276, .354, .769)]  # the middle of the mouths, two on a side
PIPE = (.052, .043)  # half as wide and half as high as one is


def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def flatly(role, q, away, name, **more):
    """a flat piece through the corners q, facing away from the place `away`"""
    q = np.asarray(q, float); F = np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]); n = unit(np.cross(q[1] - q[0], q[2] - q[0]) + (np.cross(q[2] - q[0], q[3] - q[0]) if len(q) > 3 else 0)); n = n if n @ (q.mean(0) - away) > 0 else -n; return dict(role=role, P=q, N=np.tile(n, (len(q), 1)), F=turn_to(F, q, n), name=name, **more)


# ---- fittings
GLASS = np.array([(.620, .868, .885), (.700, .866, 1.030), (.757, .826, 1.116), (.733, .762, 1.062), (.655, .752, .930), (.612, .800, .872)])  # the mirror: a six-sided glass, its places read in five photographs
NOSE = np.array([(.480, .822, .905), (.545, .826, 1.010), (.620, .810, 1.070), (.612, .784, 1.045), (.535, .775, .950), (.478, .795, .902)])  # and the far end of its shell


def mirror(level):
    name = 'doorF'; n = len(GLASS); out = []; soft_ = lambda q, k: np.concatenate([[p + (a - p) * k, p + (c - p) * k] for a, p, c in zip(np.roll(q, 1, 0), q, np.roll(q, -1, 0))])  # a corner becomes two points: round, but its faces stay flat
    ring = lambda t, grow, k: soft_((lambda q: q.mean(0) + (q - q.mean(0)) * grow)(GLASS * (1 - t) + NOSE * t), k); rows = [ring(0, 1, .10), ring(.10, 1.03, .10), ring(.55, 1.06, .14), ring(.85, .96, .22), ring(.98, .66, .30), ring(1.03, .004, .33)] if level == 0 else [ring(0, 1, .12), ring(.6, 1.05, .2), ring(.95, .7, .3), ring(1.0, .02, .3)] if level == 1 else [ring(0, 1, .2)[::2], ring(.7, 1, .2)[::2], ring(1, .1, .2)[::2]]
    mid = (GLASS.mean(0) + NOSE.mean(0)) / 2; out.append(sheet('paint', np.stack(rows, 1), True, name, lambda P: P - mid)); c = GLASS.mean(0); inner = c + (GLASS - c) * .88; back = unit(np.cross(GLASS[2] - GLASS[0], GLASS[3] - GLASS[0])); back = back if back[0] > 0 else -back
    if level < 2: out += [flatly('gloss', [GLASS[i], GLASS[(i + 1) % n], inner[(i + 1) % n] - back * .006, inner[i] - back * .006], c - back, name) for i in range(n)]
    out.append(flatly('mirror', inner - back * .006 if level < 2 else GLASS, c - back, name)); foot = np.array([(.610, .690, .822), (.735, .662, .850), (.722, .640, .858), (.600, .668, .830)]); head = np.array([(.545, .768, .925), (.640, .764, .965), (.648, .750, .985), (.560, .752, .945)]); m = (foot.mean(0) + head.mean(0)) / 2  # the arm: flat, broad along the car
    return out + [flatly('paint', [foot[i], foot[(i + 1) % 4], head[(i + 1) % 4], head[i]], m, name) for i in range(4)]


def blades(S, level):
    """the lower half of the front: from the outer tip of each opening a painted frame runs down, bends under it and rises again towards the middle as a blade; below and behind the two stands a thin dark one over the road. Flat faces between corners measured in three photographs"""
    E, F, G, H = np.array([(-.657, .242, .795), (-.718, .182, .753), (-.916, .180, .492), (-.972, .274, .252)])  # along the opening
    K_, I, T = np.array([(-.783, .161, .768), (-.989, .162, .481), (-.985, .252, .230)]); k, i, t = np.array([(-.788, .146, .770), (-1.000, .148, .477), (-.990, .238, .226)]); back = np.array([.150, .004, .006]); m = (G + I) / 2; up = m - [0, .3, 0]; out = []
    face = lambda role, q, away: out.append(dict(flatly(role, q, away, 'front')))
    face('paint', [E, K_, F], [-.61, -.03, .93]); face('paint', [F, K_, I, G], up); face('paint', [G, I, T, H], m + [.2, -.3, .1]); face('paint', [K_, k, i, I], m + [.4, 0, 0]); face('paint', [I, i, t, T], m + [.4, 0, .1])  # what lies along the opening, and the narrow edge before it
    face('paint', [i, i + back, t + back, t], m + [0, .2, .1]); face('trim', [k, k + [.10, 0, -.02], i + back, i], m + [0, .3, 0]); face('paint', [T, t, t + back, H + back * .8, H], T + [0, 0, .2])  # the side to the middle, from below, and the tip
    r, h = S.ring, S.h; rows = np.arange(len(r.U[0]) - panels.MOUTH[0] * h)[::-1]; k_ = panels.MOUTH[1] * h; rows = rows[r.P[k_, rows, 1] < E[1] + .012]; rows = np.append(rows[::(3, 8, 16)[level]], 0); edge, under = [r.P[k_ + q, rows] - r.N[k_ + q, rows] * d for q, d in ((0, (.0012, .0025, .004)[level]), (h // 3, (.0030, .014, .025)[level]))]; y = edge[:, 1]; line = np.array([k, K_, E, E + [-.008, .012, -.006]]); to = np.stack([np.interp(y, line[:, 1], line[:, c]) for c in range(3)], 1); K = Sheets(S); K.grid('paint', np.stack([under, edge, to], 1), np.tile(unit(np.array([-.75, -.10, .65])), (len(y), 3, 1)), 'front'); out += K.parts  # closes the frame to the skin beside it, whose own edge is a little rounder, and goes on a little way behind it
    for a, b in ((E, F), (F, G), (G, H)) if level < 2 else (): face('dark', [a, b, b + back, a + back], (a + b) / 2 - [0, .2, -.02] if b is not F else [-.6, .1, .95])  # the sides of the opening go back from it
    a, b, c = np.array([(-1.022, .150, 0), (-1.014, .150, .300), (-.950, .150, .440)]); lift, deep = np.array([.012, .024, 0]), np.array([.16, .004, 0]); low = m - [0, 0, .2]
    for p, q in ((a, b), (b, c)): face('trim', [p, q, q + lift, p + lift], [0, .16, .2]); level < 2 and face('trim', [p + lift, q + lift, q + deep + [0, .02, 0], p + deep + [0, .02, 0]], [-.9, 0, .2]); level < 2 and face('trim', [p, q, q + deep, p + deep], [-.9, .5, .2])
    hollow = lambda q: out.append(dict(q, name='front')); rim = np.array([(-1.000, .3185, 0), (-.986, .3245, .298), (-.806, .3915, .681), (-.647, .242, .795), (-.775, .149, .765), (-.900, .152, .400), (-.900, .152, 0)]); deep_ = rim + np.array([(.17, -.02, 0), (.17, -.02, 0), (.17, -.03, -.03), (.10, .01, -.10), (.15, .02, -.09), (.12, .006, 0), (.12, .006, 0)]); mid = np.array([-.80, .26, .35])  # what the openings are open to: a deep dark box
    for n in range(6): q = np.array([rim[n], rim[n + 1], deep_[n + 1], deep_[n]]); c = q.mean(0); hollow(flatly('dark' if n < 3 else 'void', q, c * 2 - np.array([c[0], mid[1], mid[2]]), 'front'))
    for q in ((0, 1, 5, 6), (1, 2, 4, 5), (2, 3, 4)): hollow(flatly('void', deep_[list(q)], deep_[list(q)].mean(0) + [.3, 0, 0], 'front'))
    if level < 2: a, b = np.array([(-.965, .276, 0), (-.955, .276, .250)]); face('slat', [a, b, b - [0, .012, 0], a - [0, .012, 0]], [0, .27, .1]); face('slat', [a, b, b + [.06, 0, 0], a + [.06, 0, 0]], [-.9, 0, .1])  # and a bar between their tips
    return out


def pipes(level):
    """four oval mouths with a bright rim, dark inside"""
    n = (20, 10, 6)[level]; t = np.arange(n) * 2 * np.pi / n; a, b = PIPE; out = []
    for x, y, z in PIPES:
        ring = lambda dx, k: np.stack([np.full(n, x + dx), y + b * k * np.sin(t), z + a * k * np.cos(t)], 1); mid = np.array([x, y, z])
        if level == 2: out.append(dict(flatly('void', ring(-.006, .82), mid - [1, 0, 0], 'rear'))); out.append(sheet('bright', np.stack([ring(0, 1), ring(-.004, .80)], 1), True, 'rear', lambda P: np.tile([1., 0, 0], (len(P), 1)))); continue
        out += [sheet('chrome', np.stack([ring(-.120, .97), ring(-.006, 1), ring(0, .955), ring(-.004, .885)], 1) if level == 0 else np.stack([ring(-.06, 1), ring(0, .98), ring(-.004, .87)], 1), True, 'rear', lambda P: P - mid + [.05, 0, 0]), sheet('void', np.stack([ring(-.004, .885), ring(-.110, .80), ring(-.112, .01)], 1), True, 'rear', lambda P: mid - P + [-.03, 0, 0])]
    return out


def fittings(S, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    two = [dict(p, piece='mirror') for p in mirror(level)] + pipes(level) + blades(S, level); front = bits.plate(PLATE['F'], True, name='front', deep=.030); rear = bits.plate(PLATE['R'], False, name='rear', deep=.060); plates = [dict(p, piece='plate') for p in front + rear]; one = [plates[0], plates[6]] if level == 2 else plates
    return two, one + (wipers(S) if level == 0 else [])


def wipers(S):
    """one long blade and one short one, both turning at the left half of the foot of the glass"""
    top = panels.views(S)['top']; foot = S.body.P[4 * S.h, S.row(3):][::-1]
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), foot[:, 2], foot[:, 0]) + d * .9; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.42, -.014), (.02, .036)], [(.40, .030), (-.32, .042)], fine=1, high=.009) + bits.wiper(screen, [(-.20, -.014), (-.44, .036)], [(-.28, .024), (-.66, .040)], fine=1, high=.009)


# ---- the wheels
BEAD = .254  # 20 inch
WHEEL = dict(F=dict(face=.098, dish=.030, disc=.190), R=dict(face=.126, dish=.055, disc=.178))  # how far out the design stands at its rim, how much deeper it is at the hub, the radius of the brake disc
CELL = [(-16, .2545), (16, .2545), (24.5, .224), (19, .139), (0, .126), (-19, .139), (-24.5, .224)]  # one of the five frames: degrees from its axis, radius
ROUND, FIRST = 5, 13.  # how many of them; the axis of the first, from the top
polar = lambda a, r: (-r * np.sin(np.radians(a)), r * np.cos(np.radians(a)))  # an angle from the top, clockwise as seen from outside the left side, and a radius -> (z, y)


def flat(role, g, x, name='face'):
    """a flat region (z, y of the wheel) as a sheet facing outwards; x: how far out it lies at a distance from the axle"""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    P, E = [], []
    for ring in (g.exterior, *g.interiors): q = np.array(ring.coords)[:-1]; k = len(P); P += q.tolist(); E += [(k + i, k + (i + 1) % len(q)) for i in range(len(q))]
    V, _, F, *_ = delaunay_2d_cdt([Vector(p) for p in P], E, [], 0, 1e-6, True); V, F = np.array([tuple(v) for v in V]), np.array([tuple(f) for f in F]); c = V[F].mean(1); F = F[[g.contains(Point(p)) for p in c]]
    rad = np.hypot(*V.T); h = 1e-4; slope = (x(rad + h) - x(rad - h)) / (2 * h); N = unit(np.c_[np.ones(len(V)), -V * (slope / np.maximum(rad, 1e-6))[:, None]]); Q = np.c_[x(rad), V[:, 1], V[:, 0]]; f = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]]); return dict(role=role, P=Q, N=N[:, [0, 2, 1]], F=np.where(f[:, :1] < 0, F[:, ::-1], F), name=name)


def wheel(h, level):
    """x out of the car, its middle at the origin. level 0 and 1: the nodes of LOD0 and LOD1; 2: a part of the body of LOD2. Five six-sided frames, each held by two slender arms from the hub"""
    s = WHEEL[h]; w, r, R = TYRE[h] / 2, BEAD, RADIUS[h]; n = (32, 18, 12)[level]; out = lambda q: np.array([1., 0, 0]); face = lambda q: s['face'] - s['dish'] * (1 - smooth((q - .03) / .21)); turn = [FIRST + 360 / ROUND * i for i in range(ROUND)]; bar = lambda *q, wide: LineString([polar(a, d) for a, d in q]).buffer(wide / 2, cap_style='flat', join_style='mitre')
    if level == 2:
        arms = [Polygon([polar(t + k * 4, .03), polar(t + k * 21, .140), polar(t + k * 27, .226), polar(t + k * 17, .252), polar(t + k * 20, .220), polar(t + k * 13, .135)]) for t in turn for k in (-1, 1)]
        return [turned('tyre', [s['face'] - .022, w, w - .020, -w + .020], [r + .006, r + .035, R, R], 14, lambda q: q * [.6, 1, 1], 'tyre'), turned('barrel', [s['face'] - .024, s['face'] - .024], [.0002, r + .010], 14, out, 'rim'), turned('tyre', [-w + .020, -w + .020], [R, .0002], 8, lambda q: np.array([-1., 0, 0]), 'inner')] + [flat('cutface', g.buffer(0), lambda q: 0 * q + s['face'] - .008) for g in arms]
    fine = level == 0; side = [(w - .010, r + .012), (w - .001, r + .022), (w + .001, r + (R - r) * .55), (w - .008, R - .011), (w - .022, R - .001)] if fine else [(w - .010, r + .012), (w, r + .034), (w - .020, R - .001)]
    T = np.array(side + ([(-w + .022, R - .001), (-w, r + .035), (-w + .012, r)] if fine else [(-w + .02, R - .001), (-w + .006, r)])); L = [turned('tyre', T[:, 0], T[:, 1], n, lambda q: q * [.6, 1, 1], 'tyre')]
    lip = np.array([(w - .011, r + .0125), (w - .005, r + .0105), (w - .006, r + .003), (s['face'] + .004, r - .001)] if fine else [(w - .011, r + .0125), (w - .006, r + .004), (s['face'], r - .001)]); L.append(turned('alloy', *lip.T, n, lambda q: q * [0, -.6, -.6] + [1, 0, 0], 'lip'))
    frames = [LineString([polar(t + a, d - .003) for a, d in CELL + CELL[:1]]).buffer(.0098, join_style='mitre') for t in turn]; arms = [bar((t + k * 6, .030), (t + k * 19, .139), wide=.0190) for t in turn for k in (-1, 1)]; hub = Polygon([polar(360 / 15 * i, .052) for i in range(15)] if fine else [polar(36 * i, .052) for i in range(10)]); disc = Polygon([polar(360 / n * (i + .5), r) for i in range(n)])
    bright = unary_union([*frames, *arms, hub]).buffer(0) & disc; bright = biggest(bright.simplify(.0006 if fine else .003)); L.append(flat('cutface', bright, face)); deep = .030 if fine else .024
    for which, ring in enumerate((bright.exterior, *bright.interiors)) if fine else ():  # the sides of the bars
        q = np.array(ring.coords)[:-1]; q = q if ring.is_ccw else q[::-1]; j = np.roll(np.arange(len(q)), -1); d = q[j] - q; far = np.hypot(*q.T).min() > r - .012
        if far: continue
        nrm = unit(np.stack([d[:, 1], -d[:, 0]], 1)); nrm = -nrm if which else nrm; x = face(np.hypot(*q.T)); m = len(q); A, B_ = np.c_[x, q[:, ::-1]], np.c_[x - deep, (q * .996)[:, ::-1]]; P = np.stack([A, A[j], B_[j], B_], 1).reshape(-1, 3); N = np.repeat(np.c_[np.zeros(m), nrm[:, ::-1]], 4, 0); F = (np.arange(m)[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3); g = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); F = np.where(((g * N[F[:, 0]]).sum(1) < 0)[:, None], F[:, ::-1], F); L.append(dict(role='alloy', P=P, N=N, F=F, name='side'))
    if fine:
        c = float(face(np.array(.0))); L += [turned('gloss', [c + .006, c + .005, c], [.0002, .030, .034], 14, lambda q: q * [0, .3, .3] + [.05, 0, 0], 'cap')]; x = s['face'] - s['dish'] - .034; L += [turned('iron', [x, x, x - .034], [.055, s['disc'] - .003, s['disc']], 24, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc'), turned('barrel', [x + .010, x], [.0002, .078], 10, out, 'bell')]
        t = np.radians(np.linspace(62, 118, 6) + (0 if h == 'F' else 180)); G = np.stack([np.stack([np.full(6, x + b), q * np.cos(t), q * np.sin(t)], 1) for q, b in ((.110, -.012), (.112, .020), (s['disc'] + .012, .020), (s['disc'] + .016, -.02))], 1); L.append(sheet('caliper', G, name='caliper', out=lambda P: P * [0, .2, .2] + [.2, 0, 0]))
    b = s['face'] - (.040 if fine else .030); L += [turned('barrel', [s['face'], b, -w + .012], [r - .001, r - .010, r - .004], n, lambda q: -q * [0, 1, 1], 'barrel'), turned('liner', [-.02, -.02] if fine else [s['face'] - s['dish'] - .02] * 2, [.0002, r - .006], 12 if fine else 9, out, 'back'), turned('liner', [.03 - w] * 2, [r + .004, .0002], 12 if fine else 8, lambda q: np.array([-1., 0, 0]), 'inner')]  # seen from under the car the wheel is closed
    return L


# ---- below and inside
PAN = [-1.0, -.45, 0, 2.40, 3.0, 3.40], [.130, .122, .122, .126, .165, .235]  # how high the pan lies along the car (x, y)
INNER = dict(F=.500, R=.590)  # how far in the wheel houses reach


def flank_z(S):
    """how far out the skin lies at a place seen from the side"""
    P = np.concatenate([S.body.P[:, :int(S.row(4.5))].reshape(-1, 3), S.ring.P.reshape(-1, 3)]); P = P[P[:, 2] > .50]; T = cKDTree(P[:, :2]); return lambda q: np.sort(P[T.query(q, k=6)[1], 2], 1)[:, -3:].mean(1)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); side = low[low[:, 2] > .55]; Z_ = flank_z(S); floor = lambda x: np.interp(x, side[:, 0], side[:, 1])
    for h in 'FR':  # along the outline of the opening itself, a hair wider
        by = .004 if n == 13 else .010; q = panels.well(h, by, n if n > 6 else 7)[1:-1]; x0, x1 = q[:, 0].min(), q[:, 0].max(); q = np.vstack([[x1, floor(x1) + .004], q, [x0, floor(x0) + .004]]); m = len(q); d = np.gradient(q, axis=0); d = unit(np.stack([d[:, 1], -d[:, 0]], 1)); c = np.array(HUB[h]); d *= np.sign(((q - c) * d).sum(1))[:, None]; z = Z_(q); inner = INNER[h]
        G = np.stack([np.c_[q + d * a, z + (inner - z) * w + b] for w, a, b in ((0, 0, -.004 if n == 13 else -.012), (.10, .004, 0), (1, .006, 0))], 1); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * z][:, None], 3, 1); K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (m, 1))], 1), np.tile([0, 0, 1.], (m, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def solid(g):
    """without slivers"""
    return unary_union([p for p in parts_of(g.buffer(0)) if p.area > 2e-4 and p.buffer(-.002).area > 0])


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > .035]); j = (k + 1) % n
    K.add('trim', np.concatenate([P - N * top, P - N * floor]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]), 'frame')


TUB = [(-.700, .002), (-.700, .330), (-.250, .400), (-.180, .002)], .330  # the luggage well under the front lid: its rim from above (x, z), and how high its floor lies


def opened(S, B, R, level):
    """what an open door or lid shows: the frames of the doors, the inner side of the lids, the luggage well in the nose, the dark covers over the engine"""
    step, fine, sag = ((.8, .009, .014), (1., .022, .020))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); top = panels.views(S)['top']; W = unary_union([B[k] for k in ('pane_F', 'pane_Q')]); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    def edged(*a):
        """the side of an opening whose edge follows the skin closely: between two of its points it is a straight line, and where the side is creased it would come through"""
        old, K.fine = K.fine, .0045 if level == 0 else fine; K.wall(*a); K.fine = old
    F = B['doorF'].simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame'); k = len(K.parts); edged('paint', 'body', B['doorF'].simplify(.004).buffer(-.002, join_style='mitre'), .006, .036, 'doorF')
    if level == 0: F = B['doorF'].simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.050, name='frame', **plain)
    K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    gate = biggest((B['deck'] | B['lid']).buffer(1e-4)); inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    def own_(chart, g):
        """the edges of a lid that are edges of the car, without those that run along the join of the two charts"""
        o = g.boundary - rest[chart].buffer(2e-3); return [l for l in getattr(o, 'geoms', [o]) if not l.within(rest[chart].buffer(.05))]
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in own_(chart, g)])
    vent = biggest(panels.shut_(S, panels.VENT).buffer(.012) & (B['deck'].buffer(-.010) | (B['deck'] & LineString(K.middle(S.body)[0]).buffer(.030))))
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .050), ('body', gate, 'lid', .022, .045), ('ring', R['lid'], 'lid', .018, .030)):  # a painted edge, and a dark panel within it
        k = len(K.parts); g = inset(chart, g, .004); g = g - vent if name == 'lid' and chart == 'body' else g; edge = band(chart, g, by); K.cut('paint' if name == 'hood' else 'cover', chart, solid(g & edge), depth=d, name=name, **plain); K.cut('felt' if name == 'hood' else 'cover', chart, solid((g - edge).simplify(fine)), depth=d + .003, name=name, **plain); K.parts[k:] = [dict(p, P=np.minimum(p['P'], [9, .866, 9]) if chart == 'ring' else p['P'], N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    k = len(K.parts); K.cut('cover', 'body', vent.simplify(fine), depth=.078, name='lid', **plain); K.wall('cover', 'body', vent.simplify(fine), .022, .078, 'lid'); K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    # ---- what lies below them, straight down and not square to the skin
    tub = Polygon((lambda u: np.vstack([u, u[-1:] + [0, .3], u[:1] + [0, .3]]))(top(panels.dense(TUB[0], .03)))).buffer(0); nose_ = cKDTree(np.vstack([S.body.P[0, S.row(3):], S.body.P[-1]]))
    low = dict(hood=lambda P: .024 + .025 * smooth((nose_.query(P)[0] - .06) / .20), lid=lambda P: .026 + .075 * smooth((nose_.query(P)[0] - .06) / .25))
    for g, what in ((B['hood'], 'hood'), (gate, 'lid')):
        tray = inset('body', g, .003).simplify(fine); drop = lambda P, f=low[what]: np.array([0, 1., 0]) * f(P)[:, None]; k = len(K.parts); K.cut('cover', 'body', tray - tub if what == 'hood' else tray, name='tray', **plain)
        for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
        for ring in [q.exterior for q in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]) - np.tile((P[:, :1] > 3.27) * [.016, .008, 0], (2, 1)), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    q = panels.dense(TUB[0], .12 if level == 0 else .3); P = S.body.at(top(q))[0]; P = P - np.array([0, 1., 0]) * low['hood'](P)[:, None]; P[[0, -1], 2] = 0; c = P.mean(0) * [1, 1, 0]; foot = np.c_[P[:, 0] + (c[0] - P[:, 0]) * .06, np.full(len(P), TUB[1]), P[:, 2] * .95]
    for i in range(len(P) - 1): K.parts.append(flatly('carpet', [P[i], P[i + 1], foot[i + 1], foot[i]], 2 * P[i] - c, 'boot'))
    foot = foot[np.r_[True, np.linalg.norm(np.diff(foot, axis=0), axis=1) > 1e-4]]; K.parts.append(dict(role='carpet', P=foot, N=np.tile([0, 1., 0], (len(foot), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(foot) - 1)]), foot, (0, 1, 0)), name='boot'))
    g = inset('ring', R['lid'], .002).simplify(fine); k = len(K.parts); K.cut('cover', 'ring', g, depth=.045, name='frame', **plain); K.parts[k:] = [dict(p, P=np.minimum(p['P'], [9, .846, 9])) for p in K.parts[k:]]; lining(K, 'ring', R['lid'], rest['ring'], .006, .045); A = K.both()
    for q in A:  # what faces the middle of the car was made for the left half: both() turned it over for the right one
        pass
    n, m = (8, 4) if level == 0 else (6, 3); skin = lambda x, z: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1])
    A += [dict(lump((2.42, skin(2.42, 0) - .105, z), (.33, .030, .105), .28, .12, n, m, 'ridge'), name='tray') for z in (-.15, .15)]; return A  # the two long covers over the banks of the engine, under the louvres


# ---- what is seen through the windows
CABIN = dict(seats=[(1.28, .36, .36, .24), (1.28, .36, -.36, .24)], bench=(1.6, .4, .4), dash=[(.20, .778), (.52, .798), (.70, .790), (.725, .755), (.665, .640), (.560, .420)], wheel=(.865, .735, .360, .172, .40), floor=(.20, 1.66, .185, .66), console=1.10, rests=.34)
SEATS = [dict(name=n, side=s, door=d, hip=(1.28, .355, z), floor=.185, feet=((.62, .27, z + .09), (.62, .27, z - .09))) for n, s, d, z in (('driver', 'left', 'FL', .36), ('passenger', 'right', 'FR', -.36))]
DOOR = [('interior', .060, [(.50, .700), (1.50, .775), (1.54, .825), (.48, .738)]), ('field', .050, [(.50, .560), (1.60, .640), (1.52, .765), (.50, .690)]), ('interior', .090, [(.72, .480), (1.52, .520), (1.60, .610), (.72, .555)])]  # the inner side of the door, seen from the side (x, y): how far each piece stands off the skin


def seat(x, y, z, w, fine):
    n, m = (8, 5) if fine == 0 else (6, 4); return [lump((x - .06, y - .03, z), (.27, .085, w), .4, -.16, n, m, 'seat'), lump((x + .215, y + .275, z), (.060, .32, w * .92), .42, .46, n, m, 'seat'), lump((x + .385, y + .590, z), (.040, .075, w * .50), .5, .30, n, m, 'seat')]


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    K = Sheets(S, .5, 0, 1, 0, .004, .010); flank = panels.views(S)['flank']; W = unary_union([B[k] for k in ('pane_F', 'pane_Q')]).buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for role, deep, q in () if level else DOOR: g = Polygon(flank(panels.dense(q + q[:1], .04))).buffer(0); g = biggest(g.buffer(-.012).buffer(.012, quad_segs=2) & B['doorF'].buffer(-.022) - W).simplify(.0015); K.cut(role, 'body', g, depth=deep, name='doorF', **plain); K.wall(role, 'body', g, .028, deep, 'doorF')
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


SILL = [(-.075, .762, .42), (-.02, .770, .64), (.10, .770, .725), (.45, .735, .785), (1.00, .765, .748), (1.60, .815, .680), (1.92, .840, .665)]  # just below the windows, out to the skin
LOW = [(.200, .822, .775), (.433, .904, .735), (.743, 1.005, .668), (.973, 1.055, .626), (1.234, 1.080, .598), (1.560, 1.074, .592), (1.840, 1.046, .595)]; HIGH = [(.130, .830, .725), (.420, .938, .672), (.760, 1.046, .598), (1.060, 1.092, .555), (1.380, 1.108, .530), (1.680, 1.094, .518), (1.900, 1.062, .495)]  # the sides of the roof from inside

WALL = [[(1.66, .185, 0), (1.66, .185, .845), (1.80, .840, .520), (1.80, .840, 0)], [(1.66, .185, .845), (1.93, .830, .690), (1.80, .840, .520)], [(1.80, .840, 0), (1.80, .840, .520), (1.80, 1.086, .455), (1.80, 1.100, 0)], [(1.80, .840, .520), (1.93, .830, .690), (1.815, 1.040, .590), (1.80, 1.086, .455)]]  # what closes the cabin behind the seats, its left half


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats, the wall before the engine, or one looks through the car at the street"""
    A = []; face = lambda q, n: A.append(dict(role='interior', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), np.array(q, float), n), name='cabin')); floor = SILL + [(x, y, -z) for x, y, z in SILL[::-1]]; face(floor, (0, 1, 0)); face(floor, (0, -1, 0))
    for a, b, c, d in zip(LOW, LOW[1:], HIGH[1:], HIGH): [face([(np.array(p) - [0, .022, .032]) * [1, 1, k] for p in (a, b, c, d)], (0, -.3, -k)) for k in (1, -1)]
    for k in (1, -1): [face([np.array(p) * [1, 1, k] for p in q], (-1, 0, -.4 * k)) for q in WALL[2:]]
    for z in (.36, -.36): [face([(1.42, .79, z + .21), (1.42, .79, z - .21), (1.62, 1.01, z - .12), (1.62, 1.01, z + .12)], (s, -.6 * s, 0)) for s in (1, -1)]
    return A


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_Q')]).buffer((0, -.028)[level], join_style='mitre'); between_ = Polygon([(.10, -9), (1.90, -9), (1.90, 9), (.10, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = biggest(K.narrowed('body', B['shield'], .034) & B['shield']); clear = clear | (clear.buffer(.012) & mid); rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it
    hide = [('body', rest((B['side'] | B['roof'] | B['dlo_Q'] | B['sill'] | B['fender']) & between_, W, B['doorF'], B['duct'], B['scoop'].buffer(.012)), 'cabin', 'interior', .035), ('body', rest(B['shield'], clear), 'cabin', 'interior', .035), ('body', rest(B['doorF'], W), 'doorF', 'interior', .035)]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='ridge') if p['name'] == 'doorF' else p for k, p in enumerate(A) if k not in (*range(10), 11, 14)] + [q for s in CABIN['seats'] for q in seat(*s, -level)] + panels_of(S, B, level)
    def plane(q, n, both=False, role='interior'):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role=role, P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    for q in WALL: plane(q, (-1, 0, -.4), True)  # the wall before the engine; its ends go back to the rear edge of the small windows
    for k in (1, -1) if level == 0 else (): plane([(.385, .185, 0), (.385, .185, .855 * k), (.385, .560, .855 * k), (.385, .740, .780 * k), (.385, .775, .740 * k), (.385, .775, 0)], (1, 0, 0))  # and the one before the feet
    plane([(-.05, .772, .50), (.02, .775, .660), (.10, .777, .720), (.21, .777, .740), (.21, .777, -.740), (.10, .777, -.720), (.02, .775, -.660), (-.05, .772, -.50)], (0, 1, 0)); plane([(.20, .776, .66), (.20, .776, .735), (.70, .752, .755), (.70, .786, .66)], (0, 1, 0), True)  # the dashboard goes on forwards under the windscreen, and its ends reach the doors
    x0, x1, y, wide = CABIN['floor']; plane([(x0, y, wide), (x1, y, wide), (x1, y + .03, .850), (x0, y + .03, .850)], (0, 1, 0), True); A.append(dict(lump((.690, .745, 0), (.020, .055, .15), .25, .3, 6, 3, 'gloss'), name='cabin')); return A  # and the floor sideways up to the sills; a small screen in the middle
