"""What cutting panels from a skin needs whatever the car is (the same as in cars/dizytal/dotori/make/panels.py): seeing the skin from one side to draw on it, regions that share their edges to the point, and sheets that take those edges as they are."""
import numpy as np
import shape  # noqa: F401  first: it knows where made/ is
import shapely
from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, polygonize, unary_union
from scipy.spatial import cKDTree
from sheet import Sheets, grown
from surface import unit

X, Y, Z = np.eye(3)


class View:
    """the skin seen along one direction: places (a, b) of the picture -> places on the chart. The part of the skin that is looked at is where `on` is true"""
    def __init__(s, sheets, chart, a, b, on):
        s.K, s.c, s.a, s.b = sheets, chart, np.asarray(a, float), np.asarray(b, float); keep = on(chart.P)
        s.u = chart.U[keep]; s.tree = cKDTree(np.stack([chart.P[keep] @ s.a, chart.P[keep] @ s.b], 1))

    def __call__(s, *q):
        q = np.asarray(q[0] if len(q) == 1 else q, float).reshape(-1, 2); u = s.u[s.tree.query(q)[1]].copy()
        for _ in range(14):
            P, _, Pu, Pv = s.K.frame(s.c, u); r = q - np.stack([P @ s.a, P @ s.b], 1)
            J = np.stack([np.stack([Pu @ s.a, Pv @ s.a], 1), np.stack([Pu @ s.b, Pv @ s.b], 1)], 1)
            u = u + np.clip(np.linalg.solve(J + np.eye(2) * 1e-9, r[..., None])[..., 0], -.03, .03)
        return u


def curve(q, n=60):
    """a smooth line through a few places"""
    from scipy.interpolate import splev, splprep
    q = np.asarray(q, float); t, _ = splprep(q.T, s=0, k=min(3, len(q) - 1)); return np.stack(splev(np.linspace(0, 1, n), t), 1)


def ring(q, n=160):
    """a smooth closed line through a few places"""
    from scipy.interpolate import splev, splprep
    q = np.asarray(q, float); t, _ = splprep(np.vstack([q, q[:1]]).T, s=0, k=3, per=True); return np.stack(splev(np.linspace(0, 1, n + 1)[:-1], t), 1)


def side_of(q, way, by=.6):
    """all that lies on one side of a line on the paper"""
    q = grown(np.asarray(q, float), by); return Polygon(np.vstack([q, q[::-1] + np.asarray(way, float) * 6])).buffer(0)


def biggest(g):
    return max((p for p in g.geoms if isinstance(p, Polygon)), key=lambda p: p.area, default=Polygon()) if hasattr(g, 'geoms') else g


GRID = 2e-5


def tiled(whole, regions):
    """the same regions so that they fill `whole` and never overlap: the first ones take what they claim, slivers left between them go to the neighbour they touch most"""
    whole = set_precision(whole, GRID); out, used = {}, Polygon()
    for n, g in regions.items(): out[n] = biggest(shapely.difference(biggest(shapely.intersection(biggest(set_precision(g, GRID)), whole, grid_size=GRID)), used, grid_size=GRID)); used = shapely.union(used, out[n], grid_size=GRID)
    for _ in range(3):
        rest = shapely.difference(whole, shapely.union_all(list(out.values()), grid_size=GRID), grid_size=GRID); left = [p for p in getattr(rest, 'geoms', [rest]) if isinstance(p, Polygon) and p.area > 0]
        if not left: break
        for p in left: n = max(out, key=lambda k: p.boundary.intersection(out[k].boundary.buffer(GRID)).length); out[n] = biggest(shapely.union(out[n], p, grid_size=GRID))
    return out


def flank_y(c, q): return c.at(q)[0][:, 1]


def mirrored(view, c, q):
    """an outline that starts and ends in the middle of the car, closed on the paper behind the middle"""
    u = view(q); by = [.1 * np.sign(u[[0, -1], 0].mean() - u[:, 0].mean()), 0]; return np.vstack([u, u[-1:] + by, u[:1] + by])


class Cut(Sheets):
    """sheets whose outlines have been made ready before (agreed): their points are taken as they are, so that two sheets share every point of the line between them"""
    def rim(s, c, ring_):
        q = np.array(ring_.coords)[:-1]; q = q if ring_.is_ccw else q[::-1]; M = [LineString(m) for m in s.middle(c)]; onm = lambda p, by=4e-5: min(m.distance(Point(p)) for m in M) < by
        ends = [onm(a) for a in q]; inner, s.sag = s.sag, s.edge_sag; D = s.divide(c, q, np.roll(q, -1, 0)); s.sag = inner; out, flag = [], []  # an outline is divided alike whatever lies within it
        for i, (a, b) in enumerate(zip(q, np.roll(q, -1, 0))):
            on = ends[i] and ends[(i + 1) % len(q)] and onm((a + b) / 2, s.loose * 1.5); m = min(M, key=lambda m: m.distance(Point((a + b) / 2)))
            for k in range(D[i]): p = a + (b - a) * k / D[i]; out.append(m.interpolate(m.project(Point(p))).coords[0] if on and k else p); flag.append(on)
        return np.array(out, float), np.array(flag)


    def divide(s, c, a, b):
        """into how many equal pieces straight lines on the paper (from the points a to the points b) have to go so that none of them leaves the skin by more than the sag, the same from both ends; and as many more as the slope
        of the skin asks along the line: under the windows it turns within a hand's breadth, and a long side shows as a stain"""
        f = np.linspace(0, 1, 25)[None, :, None]; A = c.at((a[:, None] + (b - a)[:, None] * f).reshape(-1, 2))[0].reshape(-1, 25, 3); most = np.ceil(np.hypot(*(b - a).T) / s.step).astype(int); D = []
        for P, m in zip(A, most):
            for n in (1, 2, 3, 4, 6, 8, 12):
                k = np.linspace(0, 24, n + 1); C = np.stack([np.interp(np.arange(25), k, np.interp(k, np.arange(25), P[:, i])) for i in range(3)], 1)
                if n >= m and np.linalg.norm(P - C, axis=1).max() <= s.sag * 1.05: break
            D.append(max(n, m))
        if not s.turn: return D
        t = np.linspace(0, 1, 25); N = c.at((a[:, None] + (b - a)[:, None] * t[None, :, None]).reshape(-1, 2))[1].reshape(-1, 25, 3); long = np.linalg.norm(c.at(b)[0] - c.at(a)[0], axis=1); out = []
        for M, d, l in zip(N, D, long):
            for n in (1, 2, 3, 4, 6):
                k = np.linspace(0, 24, n + 1); m = unit(np.stack([np.interp(np.arange(25), k, np.interp(k, np.arange(25), M[:, i])) for i in range(3)], 1))
                if l / n < .05 or np.linalg.norm(M - m, axis=1).max() <= s.turn: break
            out.append(max(n, d))
        return out


def straight(K, chart, g, by=.004):
    """a region whose edge along the middle of the car lies on it exactly: narrowing and thinning leave it a millimetre off, and the two halves would not meet"""
    M = [LineString(m) for m in K.middle(getattr(K.S, chart))]
    def snap(r): return [next((m.interpolate(m.project(Point(p))).coords[0] for m in M if m.distance(Point(p)) < by), p) for p in r.coords]
    return biggest(Polygon(snap(g.exterior), [snap(i) for i in g.interiors]).buffer(0))


def picked(P, fine):
    """which points of a line in space are enough for it to stay within `fine` of itself"""
    keep = {0, len(P) - 1}; todo = [(0, len(P) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2: continue
        d = P[b] - P[a]; t = np.clip((P[a:b + 1] - P[a]) @ d / max(d @ d, 1e-12), 0, 1); off = np.linalg.norm(P[a:b + 1] - P[a] - t[:, None] * d, axis=1); k = int(off.argmax())
        if off[k] > fine: keep.add(a + k); todo += [(a, a + k), (a + k, b)]
    return sorted(keep)


def chains(regions, borders):
    """the lines between the regions, cut where three of them meet and where one joins, leaves or ends a border with the other chart -> [points]"""
    lines = linemerge(shapely.unary_union([g.boundary for g in regions.values()], grid_size=GRID)); corners = np.array([B.coords[k] for B in borders for k in (0, -1)]); out = []
    for l in getattr(lines, 'geoms', [lines]):
        q = np.array(l.coords); P = shapely.points(q); on = np.array([shapely.distance(B, P) < 1e-4 for B in borders]); ends = np.linalg.norm(corners[:, None] - q, axis=-1).min(0) < 1e-4
        k = [k for k in range(1, len(q) - 1) if ends[k] or (on[:, k] & (on[:, k - 1] != on[:, k + 1])).any()]; out += [q[a:b + 1] for a, b in zip([0, *k], [*k, len(q) - 1])]
    return out


def along(q, points):
    """where on the line q (counted in its own points) those of `points` lie that lie on it"""
    a, d = q[:-1], np.diff(q, axis=0); t = np.clip(((points[:, None] - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-18), 0, 1); off = np.linalg.norm(a + t[..., None] * d - points[:, None], axis=-1); k = off.argmin(1); i = np.arange(len(points)); return (k + t[i, k])[off[i, k] < 2e-4]


def agreed(c, regions, borders, middle, fine):
    """the same regions with fewer points on their outlines, thinned once for each line between two of them. borders: lines on which the other chart has the same points -> {name: region}"""
    thin = []
    for q in chains(regions, [B.line for B in borders]):
        on = next((B for B in borders if max(B.distance(Point(p)) for p in q[::max(1, len(q) // 12)]) < 2e-4), None)
        if on is not None: t = sorted((on.project(Point(q[0])), on.project(Point(q[-1])))); at = [on.project(Point(p)) for p in on.kept]; m = [p for p, v in zip(on.kept, at) if t[0] + 2e-3 < v < t[1] - 2e-3]; m = m if on.project(Point(q[0])) <= on.project(Point(q[-1])) else m[::-1]; q = np.vstack([q[:1], *[np.array(p)[None] for p in m], q[-1:]])
        else: q = np.array(LineString(q).simplify(fine).coords)
        for m in middle:  # what lies in the middle of the car lies there exactly
            q = np.array([m.interpolate(m.project(Point(p))).coords[0] if m.distance(Point(p)) < 1e-4 else p for p in q])
        thin.append(LineString(q))
    faces = list(polygonize(unary_union(thin))); out = {}
    for n, g in regions.items(): own = [f for f in faces if g.contains(f.representative_point())]; out[n] = biggest(unary_union(own)) if own else Polygon()
    lost = {n: round(g.symmetric_difference(out[n]).area / g.length * 1000, 2) for n, g in regions.items() if g.symmetric_difference(out[n]).area > fine * g.length}
    if lost: print('outlines that moved more than they may (mm)', c.name, lost)
    return out


class Kept:
    """a line of a chart that the other chart has as well, and the points both keep of it"""
    def __init__(s, line, kept): s.line, s.kept = line, kept
    def distance(s, p): return s.line.distance(p)
    def project(s, p): return s.line.project(p)
