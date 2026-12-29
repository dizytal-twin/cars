"""The sheet metal of the cab: one smooth surface said by a function, looked at from several sides, and panels cut from it along lines in space.
A car's tools (made/cage.py) have a nose, a bonnet and a tail; a cab over its engine has none of them. Here the cab is the inside of a few gently curved walls (front, sides, roof, back) whose edges are rounded, so that every line on it is the edge of two walls or a curve of few points.
Frame of the measuring: x back from the front axle, y up, z to the left.
  Skin(f)                       f(P): how far a point lies outside (metres, roughly)
  Look(way, a, b)               a side it is looked at from: the way one looks, and the two directions of the picture
  skin.on(look, q)              places of the picture -> points on the surface
  skin.line(look, q, fine, ..)  a curve through a few places of a picture, laid on the surface, with as many points as it needs to stay within `fine`
  sheet(skin, look, ring, ...)  a panel: what lies inside a closed line in space, as triangles no further than `sag` from the surface
Two panels that meet are given the same line, so they share every point of it."""
import numpy as np
from scipy.interpolate import PchipInterpolator, splev, splprep
import bpy  # noqa: F401  brings mathutils
from mathutils.geometry import delaunay_2d_cdt
import shapely
from shapely.geometry import LineString, Polygon

unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
smooth = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))


def rounded(a, b, r, p=2.35):
    """inside both walls, the edge between them round. p a little above 2: the curvature grows into the edge and does not jump there, so a reflection runs over it without a kink"""
    u, v = np.maximum(r + a, 0), np.maximum(r + b, 0); return np.minimum(np.maximum(a, b), -r) + (u ** p + v ** p + 1e-18) ** (1 / p)


class Look:
    def __init__(s, way, a, b): s.way, s.a, s.b = (np.asarray(v, float) for v in (unit(np.asarray(way, float)), a, b))
    def flat(s, P): return np.stack([P @ s.a, P @ s.b], -1)


FRONT = Look([1, 0, 0], [0, 0, 1], [0, 1, 0])       # places are (z, y)
SIDE = Look([0, 0, -1], [1, 0, 0], [0, 1, 0])       # (x, y)
TOP = Look([0, -1, 0], [1, 0, 0], [0, 0, 1])        # (x, z)
BACK = Look([-1, 0, 0], [0, 0, 1], [0, 1, 0])       # (z, y)
CORNER = Look([1, 0, -1], unit(np.array([1., 0, 1])), [0, 1, 0])   # ((x + z) / 1.414, y)


class Skin:
    def __init__(s, f): s.f = f

    def on(s, look, q):
        q = np.asarray(q, float).reshape(-1, 2); G = np.linalg.inv(np.stack([look.a, look.b, look.way])); P = (G @ np.stack([q[:, 0], q[:, 1], np.full(len(q), -2.6)])).T
        for _ in range(140):
            d = s.f(P); P = P + look.way * np.clip(d, -.02, .5)[:, None] * .85
            if np.abs(d).max() < 1e-7: break
        for _ in range(6): d = s.f(P); g = s.slope(P) @ look.way; P = P - look.way * np.clip(d / np.where(np.abs(g) < .15, -.15, g), -.004, .004)[:, None]
        return P

    def slope(s, P, h=3e-4):
        return np.stack([(s.f(P + e) - s.f(P - e)) / (2 * h) for e in np.eye(3) * h], -1)

    def normal(s, P): return unit(s.slope(P))

    def snap(s, P):
        """the nearest point of the surface"""
        for _ in range(6): g = s.slope(P); P = P - g * (s.f(P) / np.maximum((g * g).sum(1), 1e-6))[:, None]
        return P

    def line(s, look, q, fine=.001, straight=False, ends=(None, None), most=.30):
        """straight: from place to place, not a curve. ends: points in space that its ends have to be"""
        q = np.asarray(q, float)
        if straight or len(q) < 3: d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t = np.unique(np.r_[np.linspace(0, d[-1], 160), d]); Q = np.stack([np.interp(t, d, q[:, i]) for i in (0, 1)], 1)
        else: t, _ = splprep(q.T, s=0, k=min(3, len(q) - 1)); Q = np.stack(splev(np.linspace(0, 1, 240), t), 1)
        P = s.on(look, Q)
        for i, e in ((0, ends[0]), (-1, ends[1])):
            if e is not None: P[i] = e
        return P[picked(P, fine, most)]


def picked(P, fine, most=.30):
    """which points of a line are enough for it to stay within `fine` of itself, none further than `most` from the next"""
    keep, todo = {0, len(P) - 1}, [(0, len(P) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2: continue
        d = P[b] - P[a]; t = np.clip((P[a:b + 1] - P[a]) @ d / max(d @ d, 1e-12), 0, 1); off = np.linalg.norm(P[a:b + 1] - P[a] - t[:, None] * d, axis=1); k = int(off.argmax()) + a
        if off.max() > fine and a < k < b: keep.add(k); todo += [(a, k), (k, b)]
        elif np.linalg.norm(d) > most: k = (a + b) // 2; keep.add(k); todo += [(a, k), (k, b)]
    return sorted(keep)


def ring_of(*lines):
    """lines that follow each other, each a list of points -> one closed line without doubled points"""
    P = np.concatenate(lines); keep = np.linalg.norm(P - np.roll(P, 1, 0), axis=1) > 2e-5; return P[keep]


def ccw(look, R):
    q = look.flat(R); x, y = q.T; return R if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() > 0 else R[::-1]


def moved(skin, look, R, by, free=None):
    """a closed line drawn in by `by` along the surface. free: which points stay (they lie on a line shared with a neighbour)"""
    R = ccw(look, R); N = skin.normal(R); a, b = unit(R - np.roll(R, 1, 0)), unit(np.roll(R, -1, 0) - R); face = np.sign(np.sum(np.cross(look.a, look.b) * -look.way)); into = lambda t: unit(np.cross(N, t)) * face
    m, n = into(a), into(b); d = m + n; d = d * (2 / np.maximum((d * d).sum(1), .8))[:, None]; stay = np.zeros(len(R), bool) if free is None else free(R); Q = R + d * np.where(stay, 0, by)[:, None]; go = ~stay; Q[go] = skin.snap(Q[go]) if go.any() else Q[go]; return Q


def rows(region, guides, keep):
    """guide lines cut to a region: none nearer than `keep` to its edge or to one before it -> lists of places"""
    room, out = region.buffer(-keep), []
    for q in guides:
        g = LineString(q).intersection(room); g = shapely.line_merge(g) if hasattr(g, 'geoms') and all(l.geom_type == 'LineString' for l in g.geoms) else g
        for l in (g.geoms if hasattr(g, 'geoms') else [g]):
            if l.geom_type == 'LineString' and l.length > keep * 2: c = np.array(l.coords); c = c[np.r_[True, np.hypot(*np.diff(c, axis=0).T) > keep * .2]]; out.append(c[:-1] if np.hypot(*(c[0] - c[-1])) < keep * .2 else c); room = room.difference(l.buffer(keep * .8))
    return out


def sheet(skin, look, ring, holes=(), role='paint', sag=.001, turn=.06, gap=0., free=None, depth=.012, name='', piece='shell', least=.012, most=.45, wall=True, back=False, sink=0., guides=(), keep=.005, still=None):
    """gap: half the width of the joint round it; depth: how deep its rim is folded in. Holes: closed lines; their rims are shared, not folded. sink: how far the whole lies below the surface (what lines the inside: back=True turns it round). guides: lines of the picture that the triangles follow, where the surface turns fast; still: where no further points are wanted between them"""
    R = ccw(look, ring); O = moved(skin, look, R, gap, free) if gap else R; H = [ccw(look, h)[::-1] for h in holes]; rings = [O, *H]; V = np.concatenate(rings); q = look.flat(V); E = []; n = 0
    for r in rings: i = np.arange(len(r)) + n; E += list(zip(i.tolist(), np.roll(i, -1).tolist())); n += len(r)
    near = Polygon(look.flat(O), [look.flat(h) for h in H]); G = rows(near, guides, keep)
    for g in G: E += [(n + i, n + i + 1) for i in range(len(g) - 1)]; n += len(g)
    P = np.vstack([V, *[skin.on(look, g) for g in G]]); F = None
    for step in range(26):
        q = look.flat(P); out = delaunay_2d_cdt([tuple(v) for v in q], E, [], 0, 1e-9); at = np.array([o[0] if o else -1 for o in out[3]])
        if (at < 0).any() or len(at) != len(P): raise ValueError(f'{piece} {role}: an outline crosses itself ({len(P)} places, {len(at)} found) near {[(o, q[o].round(4).tolist()) for o in out[3] if len(o) != 1][:4]}')
        T = at[np.array(out[2])]; T = T[shapely.contains_xy(near, *q[T].mean(1).T)]; F = T; C = P[T].mean(1); nf = skin.normal(P)
        A = P[T]; size = np.linalg.norm(A - np.roll(A, 1, 1), axis=2).max(1); sub = skin.on(look, look.flat(C)); err = np.linalg.norm(sub - C, axis=1); bend = np.linalg.norm(skin.normal(sub) - unit(nf[T].mean(1)), axis=1)
        need = np.maximum.reduce([err / sag, bend / turn * (size > least * 2), size / most]); need = np.where(still(sub), 0, need) if still else need; todo = np.argsort(-need); new = []; fresh = np.zeros((0, 2))
        for t in todo[:400]:
            if need[t] <= 1 or size[t] < least: break
            c = look.flat(sub[t]); gapto = .22 * size[t]
            if len(fresh) and np.hypot(*(fresh - c).T).min() < max(gapto, least * .5): continue
            if np.hypot(*(q - c).T).min() < least * .4 or near.exterior.distance(shapely.Point(*c)) < least * .25: continue
            new.append(sub[t]); fresh = np.vstack([fresh, c])
        if not new: break
        P = np.vstack([P, new])
    N = skin.normal(P); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); F = np.where(((f * N[F].sum(1)).sum(1) < 0)[:, None], F[:, ::-1], F); P0 = P; P = P - N * sink; out = [dict(role=role, P=P, N=-N if back else N, F=F[:, ::-1] if back else F, name=name, piece=piece)]
    if gap and wall and depth:
        m = len(O); stay = np.zeros(m, bool) if free is None else free(R); out += fold(P0[:m], N[:m], look, depth, role, name, piece, ~(stay & np.roll(stay, -1)))
    return out


def fold(O, N, look, depth, role, name='', piece='shell', on=None):
    """the rim of a panel folded in: seen in the joint. Its normal looks out of the panel"""
    m = len(O); t = unit(np.roll(O, -1, 0) - O); face = np.sign(np.sum(np.cross(look.a, look.b) * -look.way)); i = np.arange(m); j = (i + 1) % m; i, j = (i, j) if on is None else (i[on], j[on]); k = np.arange(len(i)); s = -unit(np.cross(N[i], t[i])) * face
    P = np.concatenate([O[i], O[j], O[j] - N[j] * depth, O[i] - N[i] * depth]); M = np.tile(s, (4, 1)); n = len(i); F = np.concatenate([np.stack([k, k + n, k + 2 * n], 1), np.stack([k, k + 2 * n, k + 3 * n], 1)]); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); F = np.where(((f * M[F[:, 0]]).sum(1) < 0)[:, None], F[:, ::-1], F); return [dict(role=role, P=P, N=M, F=F, name=name, piece=piece)]


def strip(A, B, NA, NB, role, name='', piece='shell', closed=True, **more):
    """a band between two lines of as many points"""
    m = len(A); i = np.arange(m if closed else m - 1); j = (i + 1) % m; P = np.concatenate([A, B]); N = np.concatenate([NA, NB]); F = np.concatenate([np.stack([i, j, j + m], 1), np.stack([i, j + m, i + m], 1)]); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); F = np.where(((f * N[F].sum(1)).sum(1) < 0)[:, None], F[:, ::-1], F); F = F[np.linalg.norm(f, axis=1) > 1e-11]; return dict(role=role, P=P, N=unit(N), F=F, name=name, piece=piece, **more)


def under(skin, L, wide, depth, role='dark', name='', piece='shell', closed=False):
    """what one sees at the bottom of a joint: a band that lies under the line"""
    N = skin.normal(L); t = np.roll(L, -1, 0) - np.roll(L, 1, 0) if closed else np.gradient(L, axis=0); s = unit(np.cross(N, unit(t))); return strip(L + s * wide - N * depth, L - s * wide - N * depth, N, N, role, name, piece, closed)
