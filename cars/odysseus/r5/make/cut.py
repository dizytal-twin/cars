"""What any car cut from our charts needs: the skin seen along one direction, lines, regions that fit together, sheets whose neighbours have the same points.
It is the general half of cars/dizytal/dotori/make/panels.py, unchanged in what it does; nothing in it knows this car."""
import numpy as np
import shape  # noqa: F401  first: it knows where made/ is
import shapely
import shapely.prepared
from scipy.spatial import cKDTree
from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, polygonize, unary_union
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
    u = view(q); return np.vstack([u, u[-1:] - [.1, 0], u[:1] - [.1, 0]])


class Cut(Sheets):
    """sheets whose outlines have been made ready before (agreed): their points are taken as they are, so that two sheets share every point of the line between them"""
    least = .05  # an outline is not divided into shorter pieces than this because of its slope
    def rim(s, c, ring_):
        q = np.array(ring_.coords)[:-1]; q = q if ring_.is_ccw else q[::-1]; M = [LineString(m) for m in s.middle(c)]; s.now = unary_union(M).buffer(.022) if M else Polygon(); onm = lambda p, by=4e-5: min(m.distance(Point(p)) for m in M) < by
        ends = [onm(a) for a in q]; inner, s.sag = s.sag, s.edge_sag; D = s.divide(c, q, np.roll(q, -1, 0)); s.sag = inner; short = [i for i in range(len(q)) if ends[i] and ends[(i + 1) % len(q)]]
        if short and s.turn: s.least = .015; D = [d if i not in short else max(d, s.divide(c, q[[i]], q[[(i + 1) % len(q)]])[0]) for i, d in enumerate(D)]; s.least = .05  # no other points lie near the middle: it has to follow the slope by itself
        out, flag = [], []  # an outline is divided alike whatever lies within it
        for i, (a, b) in enumerate(zip(q, np.roll(q, -1, 0))):
            on = ends[i] and ends[(i + 1) % len(q)] and onm((a + b) / 2, max(s.loose * 1.5, .02)); m = min(M, key=lambda m: m.distance(Point((a + b) / 2)))
            for k in range(D[i]): p = a + (b - a) * k / D[i]; out.append(m.interpolate(m.project(Point(p))).coords[0] if on and k else p); flag.append(on)
        return np.array(out, float), np.array(flag)


    def fill(s, rings, step, lines=(), more=None):
        """as in sheet.py, but of the lines of cells() (their gap says 'cells') only the points well inside: where they were cut off at the outline there would be slivers"""
        g = Polygon(rings[0][0], [p for p, _ in rings[1:]]); g = g if g.is_valid else g.buffer(0); deep = g.buffer(-.010); out, lone = [], [] if more is None else [np.asarray(more).reshape(-1, 2)]; rest = [(q, gap) for q, gap in lines if not isinstance(gap, str)]; near = unary_union([LineString(q) for q, _ in rest]).buffer(.012) if rest else Polygon(); near = near | getattr(s, 'now', Polygon())  # and none beside the middle of the car, which has points of its own: the two halves would meet in slivers
        for q, gap in lines:
            if not isinstance(gap, str): continue
            on = shapely.contains_xy(deep, q[:, 0], q[:, 1]) & ~shapely.contains_xy(near, q[:, 0], q[:, 1]); run = []
            for k in range(len(q) + 1):
                if k < len(q) and on[k] and (not run or shapely.contains(g, LineString(q[k - 1:k + 1]))): run.append(q[k]); continue
                if len(run) > 1: out.append((np.array(run), None))
                elif run: lone.append(np.array(run))
                run = [q[k]] if k < len(q) and on[k] else []
        return super().fill(rings, step, rest + out, np.concatenate(lone) if lone else None)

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
                if l / n < s.least or np.linalg.norm(M - m, axis=1).max() <= s.turn: break
            out.append(max(n, d))
        return out


def cells(c, regions, bend, sag, least=8):
    """lines that run with the skin (the rows of its own grid), each only as long as it is needed, and only the points on them that are needed: a rectangle of the grid is halved, across or along, whichever is more wrong, until the slope between
    its corners is right within `bend` and the place within `sag`. A side of a car turns within a hand's breadth across it and hardly at all along it: such long flat triangles carry the edge of the mirrored sky in one line, where evenly spread ones tear it.
    regions: where the sheets lie. -> [line with its points]"""
    g = unary_union([r for r in regions]).buffer(.012); g_ = shapely.prepared.prep(g); n, m = c.n - 1, c.m - 1; todo = [(i, min(i + 64, n), j, min(j + 32, m)) for i in range(0, n, 64) for j in range(0, m, 32)]; rows = {}; count = 0
    while todo:
        i0, i1, j0, j1 = todo.pop(); I, J = (np.unique(np.linspace(a, b, 9).round().astype(int)) for a, b in ((i0, i1), (j0, j1))); U = c.U[np.ix_(I, J)]; q = Polygon([U[0, 0], U[-1, 0], U[-1, -1], U[0, -1]])
        if not g_.intersects(q): continue
        on = shapely.contains_xy(g, U[..., 0], U[..., 1]); P, N = c.P[np.ix_(I, J)], c.N[np.ix_(I, J)]; u, v = ((I - i0) / (i1 - i0))[:, None, None], ((J - j0) / (j1 - j0))[None, :, None]; off = []
        for A, B, t, long in ((lambda X: X[:1], lambda X: X[-1:], u, i1 - i0), (lambda X: X[:, :1], lambda X: X[:, -1:], v, j1 - j0)):
            e = np.maximum(np.linalg.norm(unit(A(N) * (1 - t) + B(N) * t) - N, axis=-1) / bend, np.linalg.norm(A(P) * (1 - t) + B(P) * t - P, axis=-1) / sag); off.append(float((e * on).max()) if long >= 2 * least else 0.)
        if max(off) > 1:
            if off[0] > off[1]: k = (i0 + i1) // 2; todo += [(i0, k, j0, j1), (k, i1, j0, j1)]
            else: k = (j0 + j1) // 2; todo += [(i0, i1, j0, k), (i0, i1, k, j1)]
            continue
        count += 1; [rows.setdefault(j, set()).add((i0, i1)) for j in (j0, j1)]
    out = []
    for j, L in rows.items():  # one row: its stretches joined where they touch, with every corner on them
        ends = sorted({i for s in L for i in s}); cover = lambda a, b: any(x <= a and b <= y for x, y in L); run = [ends[0]]
        for a, b in zip(ends, ends[1:]):
            if cover(a, b): run.append(b)
            else:
                if len(run) > 1: out.append(c.U[run, j].copy())
                run = [b]
        if len(run) > 1: out.append(c.U[run, j].copy())
    return out


class Fold:
    """a line of a chart along which the skin turns sharply. line: its middle; sides: the lines beside (and on) it that a sheet needs points on; turn: by how many degrees"""
    def __init__(s, line, sides, turn): s.line, s.sides, s.turn = line, sides, turn


def rows_of(D, N, turn=2.6, least=.0065, most=4):
    """which lines beside a fold a sheet needs. D: places across it, N: [place along][place across] slopes. The outermost two lie where the skin is smooth again, those between where the slope between two rows would be furthest from the true one"""
    a = np.degrees(np.arccos(np.clip((N[:, 1:] * N[:, :-1]).sum(-1), -1, 1))) / (D[1] - D[0]) / 1000; a = np.sqrt((a ** 2).mean(0)); m = (D[1:] + D[:-1]) / 2; on = a > max(.30 * a.max(), .15); peak = int(np.argmax(a * (np.abs(m) < .012))); i = j = peak
    while i > 0 and on[i - 1]: i -= 1
    while j < len(a) - 1 and on[j + 1]: j += 1
    keep = [i, j + 1]
    while len(keep) < most:
        keep.sort(); t = D[keep]; k = np.clip(np.searchsorted(t, D) - 1, 0, len(t) - 2); w = np.clip((D - t[k]) / (t[k + 1] - t[k]), 0, 1)[None, :, None]; at = np.array(keep); M = unit(N[:, at[k]] * (1 - w) + N[:, at[k + 1]] * w); off = np.degrees(np.arccos(np.clip((M * N).sum(-1), -1, 1))); off = np.sqrt((off ** 2).mean(0)); off[(D <= t[0]) | (D >= t[-1]) | (np.abs(D[:, None] - t).min(1) < least)] = 0
        if off.max() < turn: break
        keep.append(int(off.argmax()))
    return D[sorted(keep)]


def folds(c, lines, rows={}, reach=.022):
    """the sharp lines of a skin that is given as points (shape.py). lines: { name: places in space along each }, drawn by hand to a centimetre or two: each is pulled to where the slope turns most across it and made smooth. A sheet with a row of
    points on either side of such a line shows a clean edge; with points anywhere else it shows teeth. rows: { name: how far from it its rows lie } where they are not to be found by themselves (two folds side by side). -> { name: Fold }"""
    from scipy.ndimage import gaussian_filter1d
    out, d = {}, np.arange(-reach - .010, reach + .0101, .002)
    for name, q in lines.items():
        q = c.uv(np.array(q, float)); l = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t = np.linspace(0, l[-1], max(6, int(l[-1] / .012))); q = np.stack([np.interp(t, l, q[:, k]) for k in (0, 1)], 1); q = np.stack([gaussian_filter1d(q[:, k], 2.5, mode='nearest') for k in (0, 1)], 1); ends = c.uv(np.array([lines[name][0], lines[name][-1]], float)); q[0], q[-1] = ends
        for turn in range(2):
            g = unit(np.gradient(q, axis=0)); n = np.stack([-g[:, 1], g[:, 0]], 1); N = c.at((q[:, None] + n[:, None] * d[None, :, None]).reshape(-1, 2))[1].reshape(len(q), len(d), 3); a = np.degrees(np.arccos(np.clip((N[:, 1:] * N[:, :-1]).sum(-1), -1, 1))); a = gaussian_filter1d(gaussian_filter1d(a, 1.5, axis=1, mode='nearest'), 2., axis=0, mode='nearest'); m = (d[1:] + d[:-1]) / 2; w = (a - a.min(1, keepdims=True)) ** 2 * (1 - (m / (reach + .010)) ** 2)
            off = (w * m).sum(1) / np.maximum(w.sum(1), 1e-9); q = q + n * gaussian_filter1d(np.clip(off, -reach, reach), 3., mode='nearest')[:, None]
        g = unit(np.gradient(q, axis=0)); n = np.stack([-g[:, 1], g[:, 0]], 1); D = np.arange(-.036, .0361, .003); N = c.at((q[:, None] + n[:, None] * D[None, :, None]).reshape(-1, 2))[1].reshape(len(q), len(D), 3); r = np.array(rows[name]) if name in rows else rows_of(D, N); i, j = (int(np.abs(D - k).argmin()) for k in (r[0], r[-1]))
        M = [LineString(c.U[:, -1])] if c.name == 'body' else [LineString(c.U[0]), LineString(c.U[-1])]; far = [min(m.distance(Point(q[e])) for m in M) < .012 for e in (0, -1)]
        def out_to(l):  # a fold that comes to the middle of the car goes over it, so that the middle gets a point on each of its rows
            return np.vstack(([l[:1] - unit(l[1:2] - l[:1]) * .03] if far[0] else []) + [l] + ([l[-1:] + unit(l[-1:] - l[-2:-1]) * .03] if far[1] else []))
        out[name] = Fold(LineString(out_to(q)), [LineString(out_to(q + n * k)) for k in r], float(np.median(np.degrees(np.arccos(np.clip((N[:, i] * N[:, j]).sum(-1), -1, 1)))))); out[name].at = (r * 1000).round(1).tolist()
    return out


def crossings(line, marks):
    """the places where a line is crossed by any of the marks, lying on it"""
    out = []
    for m in marks: g = line & m; out += [q.coords[0] for q in getattr(g, 'geoms', [g]) if isinstance(q, Point) and not q.is_empty]
    return np.array(out, float).reshape(-1, 2)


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


def agreed(c, regions, borders, middle, fine, marks=()):
    """the same regions with fewer points on their outlines, thinned once for each line between two of them. marks: lines (folds) that get a point on every outline they cross. borders: lines on which the other chart has the same points -> {name: region}"""
    thin = []
    for q in chains(regions, [B.line for B in borders]):
        on = next((B for B in borders if max(B.distance(Point(p)) for p in q[::max(1, len(q) // 12)]) < 2e-4), None)
        if on is not None: t = sorted((on.project(Point(q[0])), on.project(Point(q[-1])))); at = [on.project(Point(p)) for p in on.kept]; m = [p for p, v in zip(on.kept, at) if t[0] + 2e-3 < v < t[1] - 2e-3]; m = m if on.project(Point(q[0])) <= on.project(Point(q[-1])) else m[::-1]; q = np.vstack([q[:1], *[np.array(p)[None] for p in m], q[-1:]])
        else:
            l = LineString(q).simplify(fine); q = np.array(l.coords); at = [l.project(Point(p)) for p in q[:-1]] + [l.length]; new = [t for t in (l.project(Point(p)) for p in crossings(l, marks)) if min(abs(t - a) for a in at) > .003]
            if new: q = np.array([l.interpolate(t).coords[0] for t in sorted([*at, *new])])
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
