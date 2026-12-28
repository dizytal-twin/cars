"""The wheel, in axes of its own: x out of the car, its middle at the origin."""
import numpy as np
from shape import TYRE  # first: it knows where made/ is
from cut import biggest
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from surface import smooth, unit
from wheels import sheet, turned

# ---- the wheel: eighteen thin bars that pass the axle at 5 cm and leap sideways half way out into a broad one, like lightning. Read off a photograph taken square to it
WHEEL = {'F': dict(radius=TYRE['F'][0], width=TYRE['F'][1], hub=.064, disc=.170), 'R': dict(radius=TYRE['R'][0], width=TYRE['R'][1], hub=.068, disc=.170)}
LIP, INNER = .2570, .2500                                # the edge of the rim, where the bars end in it
CAP, MANY = .0790, 18                                    # the dark cap over the bolts; how many bars
BAR = np.array([(.0600, .0420), (.0561, .1740), (.0632, .1702), (.0694, .2543), (.0450, .2570), (.0462, .1922), (.0416, .1849), (.0540, .0420)])  # one of them, standing: (forwards, up)
polar = lambda r, a: (r * np.cos(a), r * np.sin(a))


def bars(by=0.):
    """the bars and the cap on the paper (z, y of the wheel)"""
    out = [Point(0, 0).buffer(CAP, quad_segs=6)]
    for i in range(MANY): a = 2 * np.pi * i / MANY; c, d = np.cos(a), np.sin(a); out.append(Polygon(BAR @ np.array([[c, d], [-d, c]])).buffer(by, join_style='mitre'))
    return unary_union(out)


def openings(least=2e-5, by=0.):
    disc = Point(0, 0).buffer(INNER, quad_segs=9); return [p for p in getattr(disc - bars(by), 'geoms', []) if p.area > least]


def face_of(s):
    """how far out the face of the wheel lies at a distance from the axle: deepest round the bolts, flush with the rim at the end of the arms"""
    w = s['width'] / 2; return lambda r: s['hub'] + .012 * smooth((np.asarray(r) - .050) / .03) + (w - .016 - s['hub'] - .012) * np.clip((np.asarray(r) - .07) / (.240 - .07), 0, 1) ** 1.35


def wheel(level, end='F'):
    """level 0 and 1: the nodes of LOD0 and LOD1; 2: a part of the body of LOD2"""
    s = WHEEL[end]; w, R = s['width'] / 2, s['radius']; face = face_of(s); out = lambda q: np.array([1., 0, 0]); inward = lambda q: -q * [0, 1, 1]
    if level == 2:
        dark = [Polygon([polar(.090, a - .10), polar(.225, a - .13), polar(.235, a), polar(.225, a + .13), polar(.090, a + .10)]) for a in (np.arange(9) * 2 * np.pi / 9)]
        return [turned('tyre', [w - .010, w, w - .022, -w + .022], [LIP, LIP + .045, R, R], 12, lambda q: q * [.6, 1, 1], 'tyre'), turned('alloy', [face(0.), w - .010], [.0002, LIP], 12, out, 'rim'), turned('tyre', [-w + .022, -w + .022], [R, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner')] + [flat('gloss', p, lambda q: face(q) + .016) for p in dark]
    fine = level == 0; n = (36, 18)[level]
    tyre = [(w - .013, LIP - .001), (w - .003, LIP + .012), (w + .001, LIP + .040), (w - .005, R - .018), (w - .022, R - .002)] if fine else [(w - .012, LIP - .001), (w, LIP + .042), (w - .02, R - .002)]
    T = np.array(tyre + ([(-w + .022, R - .003), (-w, LIP + .045), (-w + .012, LIP)] if fine else [(.02 - w, R - .002), (.012 - w, LIP)])); parts = [turned('tyre', T[:, 0], T[:, 1], n, lambda q: q * [.6, 1, 1], 'tyre')]
    lip = np.array([(w - .012, LIP), (w - .0095, LIP - .0025), (w - .016, INNER)] if fine else [(w - .012, LIP), (w - .015, INNER - .002)]); parts.append(turned('alloy', *lip.T, n, lambda q: q * [0, -.4, -.4] + [1, 0, 0], 'lip')); c = s['hub']
    cap = [turned('gloss', [c + .004, c + .012, c + .010], [.0002, .036, CAP], 18 if fine else 10, lambda q: q * [0, .3, .3] + [1, 0, 0], 'cap')]
    if not fine:  # from 16 m on: a shallow dark cup with the bars laid on it
        cup = np.array([(face(r) - .012, r) for r in (.0002, .110, INNER - .002)]); parts += [turned('gloss', *cup.T, n, out, 'face'), turned('liner', [-.03, -.03], [LIP, .0002], 10, lambda q: np.array([-1., 0, 0]), 'inner')] + cap
        disc = Point(0, 0).buffer(INNER - .001, quad_segs=8); return parts + [flat('alloy', p, lambda q: face(q)) for p in getattr(bars().intersection(disc) - Point(0, 0).buffer(CAP + .002, quad_segs=6), 'geoms', [])]
    disc = Point(0, 0).buffer(INNER, quad_segs=9); hole = openings(); plate = [p for p in getattr(biggest(disc - unary_union(hole)) - Point(0, 0).buffer(CAP - .004, quad_segs=6), 'geoms', [biggest(disc - unary_union(hole)) - Point(0, 0).buffer(CAP - .004, quad_segs=6)])]; parts += [flat('alloy', p, face, .09) for p in plate if p.area > 1e-5]
    for p in hole:  # the sides of the openings: black metal, a little wider towards the back
        q = np.array(p.exterior.coords)[:-1]; q = q if p.exterior.is_ccw else q[::-1]; m = np.array(p.centroid.coords[0]); rim = np.hypot(*q.T) > INNER - .003; low = np.hypot(*q.T) < CAP + .002
        if rim.any(): k = next(i for i in range(len(q)) if rim[i] and not rim[(i + 1) % len(q)]); q, rim = np.roll(q, -k, 0), np.roll(rim, -k); last = int(np.nonzero(~rim)[0].max()) + 2; q = np.vstack([q, q[:1]])[:last]  # not along the rim: there one looks at the barrel
        a, b = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q
        if rim.any(): a[0], b[-1] = b[0], a[-1]
        a, b = ([-1, 1] * v[:, ::-1] / np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None] for v in (a, b)); d = a + b; d /= np.maximum((d * d).sum(1) / 2, .6)[:, None]; x = face(np.hypot(*q.T)); wide, deep = np.where(np.hypot(*q.T) > INNER - .003, 0, .0020)[:, None], .034
        G = np.stack([np.c_[x, q[:, ::-1]], np.c_[x - deep, (q + d * wide)[:, ::-1]]], 1); parts.append(sheet('spoke', G, not rim.any(), 'side of an opening', lambda P, m=m: np.array([0, *m[::-1]]) - P * [0, 1, 1]))
    barrel = np.array([(w - .016, INNER), (w - .052, INNER - .013), (-.040, INNER - .020)]); parts += [turned('spoke', *barrel.T, 32, inward, 'barrel'), turned('liner', [-.040, -.040], [INNER - .012, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner')]
    parts += cap + [turned('silver', [c + .0132, c + .0140, c + .0128], [.0325, .0345, .0365], 18, out, 'ring'), turned('disc', [c - .034, c - .034], [.070, s['disc']], 24, out, 'disc'), turned('liner', [c - .040, c - .040], [s['disc'] - .004, INNER - .008], 16, out, 'back')]
    return parts


def flat(role, g, x, step=None, name='face'):
    """a flat region (z, y of the wheel) as a sheet facing outwards; x: how far out it lies at a distance from the axle; step: no side longer than this"""
    import bpy  # noqa: F401  mathutils comes with it
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    P, E = [], []; g = g.segmentize(step) if step else g
    for ring in (g.exterior, *g.interiors): q = np.array(ring.coords)[:-1]; k = len(P); P += q.tolist(); E += [(k + i, k + (i + 1) % len(q)) for i in range(len(q))]
    V, _, F, *_ = delaunay_2d_cdt([Vector(p) for p in P], E, [], 0, 1e-6, True); V, F = np.array([tuple(v) for v in V]), np.array([tuple(f) for f in F]); c = V[F].mean(1); F = F[[g.contains(Point(p)) for p in c]]
    rad = np.maximum(np.hypot(*V.T), 1e-3); h = 5e-4; slope = (x(rad + h) - x(rad - h)) / (2 * h); N = unit(np.c_[np.ones(len(V)), -V * (slope / rad)[:, None]]); Q = np.c_[x(rad), V[:, 1], V[:, 0]]; f = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]]); return dict(role=role, P=Q, N=N[:, [0, 2, 1]], F=np.where(f[:, :1] < 0, F[:, ::-1], F), name=name)
