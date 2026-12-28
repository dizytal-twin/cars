"""The wheel, in axes of its own: x out of the car, its middle at the origin."""
import numpy as np
from shape import TYRE  # first: it knows where made/ is
from cut import biggest
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from surface import smooth, unit
from wheels import sheet, turned

# ---- the wheel: ten straight spokes that part into two, whose arms cross those of their neighbours and run on to the rim: a net. Measured off photographs taken square to it
WHEEL = {'F': dict(radius=TYRE['F'][0], width=TYRE['F'][1], hub=.050, disc=.1725), 'R': dict(radius=TYRE['R'][0], width=TYRE['R'][1], hub=.052, disc=.1625)}  # hub: how far out of its middle the bolts sit
LIP, INNER = .2550, .2505                                # the edge of the rim, where the spokes end in it
PAD, BOLT, HOLE = .0455, .0600, .0185                    # the ring round the cap; how far out the holes of the bolts lie, and how wide they are
FORK, CROSS, END = .1748, .2085, .2517                   # how far from the axle: where a spoke parts, where its arms cross their neighbours, where they end
SPOKE, ARM = .0068, .0048                                # half their widths
polar = lambda r, a: (r * np.cos(a), r * np.sin(a))


def bars(by=0.):
    """spokes and arms on the paper (z, y of the wheel)"""
    bolts = [Point(*polar(BOLT, np.pi * (.2 + .4 * i))) for i in range(5)]; out = [Point(0, 0).buffer(PAD, quad_segs=5)] + [b.buffer(HOLE + .0055 + by, quad_segs=3) for b in bolts]
    for i in range(10):
        a = 2 * np.pi * i / 10; out.append(LineString([polar(BOLT if i % 2 else .03, a), polar(FORK, a)]).buffer(SPOKE + by, cap_style='flat'))
        for s in (-1, 1): out.append(LineString([polar(FORK - .006, a), polar(CROSS, a + s * np.pi / 10), polar(END + .004, a + s * np.radians(28))]).buffer(ARM + by, cap_style='flat', join_style='mitre'))
    return unary_union(out) - unary_union([b.buffer(HOLE, quad_segs=3) for b in bolts])


def openings(least=2e-5, by=0.):
    disc = Point(0, 0).buffer(INNER, quad_segs=8); return [p for p in getattr(disc - bars(by), 'geoms', []) if p.area > least]


def face_of(s):
    """how far out the face of the wheel lies at a distance from the axle: deepest round the bolts, flush with the rim at the end of the arms"""
    w = s['width'] / 2; return lambda r: s['hub'] + .012 * smooth((np.asarray(r) - .050) / .03) + (w - .016 - s['hub'] - .012) * np.clip((np.asarray(r) - .07) / (.240 - .07), 0, 1) ** 1.35


def wheel(level, end='F'):
    """level 0 and 1: the nodes of LOD0 and LOD1; 2: a part of the body of LOD2"""
    s = WHEEL[end]; w, R = s['width'] / 2, s['radius']; face = face_of(s); out = lambda q: np.array([1., 0, 0]); inward = lambda q: -q * [0, 1, 1]
    if level == 2:
        dark = [Polygon([polar(.078, a - .19), polar(.078, a + .19), polar(.150, a + .235), polar(.170, a), polar(.150, a - .235)][:5]) for a in (np.arange(5) * 2 * np.pi / 5)]
        return [turned('tyre', [w - .010, w, w - .022, -w + .022], [LIP, LIP + .045, R, R], 12, lambda q: q * [.6, 1, 1], 'tyre'), turned('alloy', [face(0.), w - .010], [.0002, LIP], 12, out, 'rim'), turned('tyre', [-w + .022, -w + .022], [R, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner')] + [flat('gloss', p, lambda q: face(q) + .016) for p in dark]
    fine = level == 0; n = (32, 16)[level]
    tyre = [(w - .013, LIP - .001), (w - .003, LIP + .012), (w + .001, LIP + .042), (w - .005, R - .018), (w - .022, R - .002)] if fine else [(w - .012, LIP - .001), (w, LIP + .045), (w - .02, R - .002)]
    T = np.array(tyre + ([(-w + .022, R - .003), (-w, LIP + .045), (-w + .012, LIP)] if fine else [(.02 - w, R - .002), (.012 - w, LIP)])); parts = [turned('tyre', T[:, 0], T[:, 1], n, lambda q: q * [.6, 1, 1], 'tyre')]
    lip = np.array([(w - .012, LIP), (w - .0095, LIP - .0025), (w - .016, INNER)] if fine else [(w - .012, LIP), (w - .015, INNER - .002)]); parts.append(turned('alloy', *lip.T, n, lambda q: q * [0, -.4, -.4] + [1, 0, 0], 'lip'))
    if not fine:  # from 16 m on: a shallow cup with the openings laid on it as dark faces
        cup = np.array([(face(r), r) for r in (.0002, .110, INNER - .002)]); parts += [turned('alloy', *cup.T, n, out, 'face'), turned('liner', [-.03, -.03], [LIP, .0002], 10, lambda q: np.array([-1., 0, 0]), 'inner')]
        return parts + [flat('gloss', p.simplify(.007), lambda q: face(q) + .006) for p in openings(1.2e-4, -.0004)]
    hole = [p.simplify(.0011) for p in openings()]; disc = Point(0, 0).buffer(INNER, quad_segs=8); plate = biggest(disc - unary_union(hole)); parts.append(flat('alloy', plate, face, .09))
    for p in hole:  # the sides of the openings: metal that turns away from the light, a little wider towards the back
        q = np.array(p.exterior.coords)[:-1]; q = q if p.exterior.is_ccw else q[::-1]; m = np.array(p.centroid.coords[0]); rim = np.hypot(*q.T) > INNER - .003; bolt = abs(np.hypot(*m) - BOLT) < .004
        if rim.any(): k = next(i for i in range(len(q)) if rim[i] and not rim[(i + 1) % len(q)]); q, rim = np.roll(q, -k, 0), np.roll(rim, -k); last = int(np.nonzero(~rim)[0].max()) + 2; q = np.vstack([q, q[:1]])[:last]  # not along the rim: there one looks at the barrel
        a, b = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q
        if rim.any(): a[0], b[-1] = b[0], a[-1]
        a, b = ([-1, 1] * v[:, ::-1] / np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None] for v in (a, b)); d = a + b; d /= np.maximum((d * d).sum(1) / 2, .6)[:, None]; x = face(np.hypot(*q.T)); wide, deep = (.0010, .018) if bolt else (np.where(np.hypot(*q.T) > INNER - .003, 0, .0085)[:, None], .030)
        G = np.stack([np.c_[x, q[:, ::-1]], np.c_[x - deep, (q + d * wide)[:, ::-1]]], 1); parts.append(sheet('spoke', G, not rim.any(), 'side of an opening', lambda P, m=m: np.array([0, *m[::-1]]) - P * [0, 1, 1]))
    barrel = np.array([(w - .016, INNER), (w - .052, INNER - .013), (-.040, INNER - .020)]); parts += [turned('alloy', *barrel.T, 32, inward, 'barrel'), turned('liner', [-.040, -.040], [INNER - .012, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner')]
    c = s['hub']; parts += [turned('gloss', [c + .0060, c + .0040], [.0002, .0295], 14, out, 'cap'), turned('spoke', [c - .024, c - .024], [.070, s['disc']], 24, out, 'disc'), turned('liner', [c - .030, c - .030], [s['disc'] - .004, INNER - .008], 16, out, 'back')]
    for i in range(5):  # the bolts, each at the bottom of its hole
        a = np.pi * (.2 + .4 * i); m = np.array([0, *polar(BOLT, a)[::-1]]); b = m * (1 - .0028 / BOLT); f = float(face(BOLT)); parts += [dict(turned('void', [f - .017, f - .017], [.0001, HOLE], 8, out, 'hole'), P=turned('void', [f - .017, f - .017], [.0001, HOLE], 8, out, 'hole')['P'] + m), (lambda p: dict(p, P=p['P'] + b))(turned('alloy', [f - .008, f - .009, f - .017], [.0001, .0085, .0095], 6, out, 'bolt'))]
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
