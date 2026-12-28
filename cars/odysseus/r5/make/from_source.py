"""The skin of the car, taken from the model it stands on ("Audi RS5" by WillisChiejina, CC BY 4.0; address in about.json). Needed once: what it gives lies in this folder.

  python cars/odysseus/r5/make/from_source.py <folder with scene.gltf of that model>    -> skin-body.glb, skin-ring.glb, donor.glb

skin-*.glb  the left half as two even grids of points over the whole car, drawn over grille, lamps, windows and gaps alike: what shape.py cuts panels from
donor.glb  small things of that model that are used as they are, thinned out: mirror, handle, vent, blades, diffuser, pipes, antenna
Not taken: emblems, letters, the honeycomb, wheels, cabin.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres."""
import json
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import PchipInterpolator
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(next(p / 'domains/vehicles/_module/pipeline/made' for p in HERE.parents if (p / 'domains').is_dir())), str(HERE)]
from cage import Cage, refine  # noqa: E402
from surface import gridnormals, unit  # noqa: E402

SCALE, AXLE, GROUND, MIDDLE_ = .0043174, 333.4, -160.392, 2.703  # its unit in metres (from the wheelbase), where its front axle, the road and its middle lie
HIGH = (1.372 - .335) / (1.383 - .335)  # above the axles the model is 11 mm too high (data sheet: 1372 mm)
STATIONS, COLUMNS, ROWS, LEVEL = 22, 8, 8, 4
LAST = STATIONS - 1

# ---- a coarse cage that only says how the grids run over the car; the shape comes from the model
RAIL = [(.60, .785), (1.0, .70), (1.21, .655), (1.30, .625), (1.55, .605), (1.75, .597), (2.0, .595), (2.2, .60), (2.4, .605), (2.6, .618), (2.8, .63), (3.05, .645), (3.2, .635), (3.35, .585), (3.52, .515)]  # the edge of the roof and of the rear window (x, z)
RIDGE = [(-.80, .375), (-.70, .455), (-.60, .51), (-.50, .56), (-.40, .595), (-.20, .65), (0, .70), (.20, .74), (.40, .77), (.58, .787)]  # the outer fold of the hood (x, z)
BELT = [(.58, .927), (.85, .943), (1.35, .958), (1.85, .977), (2.6, 1.006), (2.9, 1.012), (3.2, 1.002), (3.44, .972)]  # the foot of the windows and on (x, y)
CREASE = [(-.345, .762), (-.25, .785), (-.15, .806), (0, .822), (.2, .830), (.45, .834), (.76, .836), (1.2, .855), (1.65, .872), (2., .885), (2.3, .900), (2.6, .918), (2.9, .927), (3.2, .918), (3.355, .892)]  # the edge of the hood, then the shoulder (x, y)
FRONT = [(-.812, .672, 0), (-.811, .672, .14), (-.806, .671, .28), (-.790, .664, .405), (-.715, .690, .49), (-.60, .735, .605), (-.46, .757, .745), (-.345, .762, .835)]
REAR = [(3.640, 1.038, 0), (3.632, 1.036, .17), (3.61, 1.03, .33), (3.575, 1.012, .48), (3.53, .987, .605), (3.47, .955, .68), (3.41, .915, .755), (3.355, .892, .80)]
AT = dict(middle=[None, -.68, -.50, -.30, -.08, .12, .26, .345, .60, .89, 1.17, 1.44, 1.73, 2.02, 2.29, 2.52, 2.73, 2.94, 3.13, 3.30, 3.48, None],
          rail=[None] * 7 + [.63, .82, 1.03, 1.24, 1.47, 1.74, 2.01, 2.26, 2.48, 2.68, 2.87, 3.05, 3.22, 3.38, None],
          belt=[None, -.55, -.40, -.21, 0, .22, .44, .64, .85, 1.07, 1.29, 1.51, 1.75, 2.00, 2.24, 2.45, 2.64, 2.82, 2.98, 3.13, 3.29, None],
          crease=[None, -.25, -.13, .02, .19, .37, .54, .70, .89, 1.10, 1.31, 1.52, 1.75, 1.99, 2.22, 2.42, 2.60, 2.77, 2.92, 3.06, 3.20, None])
PLAN = dict(F=[(0, -.872), (.25, -.866), (.45, -.848), (.58, -.80), (.70, -.72), (.81, -.60), (.87, -.50), (.90, -.40), (.915, -.33)], R=[(0, 3.775), (.30, 3.760), (.50, 3.72), (.68, 3.645), (.79, 3.54), (.845, 3.40), (.88, 3.28), (.90, 3.16)])  # the plan of the bumpers (z, x)
SIDE = [(-.36, .905), (0, .925), (.35, .915), (.60, .905), (1.7, .905), (2.2, .915), (2.75, .928), (3.1, .92), (3.2, .90)]
LOW = dict(F=[0, .165, .325, .470, .600, .720, .820, .900], R=[.880, .760, .640, .505, .375, .245, .120, 0])
NOSE_Y, SIDE_Y, TAIL_Y = [0, .600, .535, .465, .395, .325, .260, .190], [0, .765, .685, .585, .480, .375, .275, .180], [0, .960, .875, .765, .655, .545, .435, .345]
REAR_LOW = {6: [.315, .325, .350, .380, .405, .425, .435, .435], 7: [.232, .240, .265, .295, .320, .335, .345, .345]}  # the two lowest rows behind the rear wheel: they rise towards the middle
BOWL = (1.722, .786, .078, .056)  # where the hand goes into behind the handle (x, y, half sizes): the skin is drawn over it, panels.py puts it back finer

GAPS = dict(side=[  # the gaps between the panels (x, y): their rounded edges are not the shape of the car, the skin is drawn over them too
    [(.605, .255), (.595, .30), (.59, .38), (.58, .45), (.573, .55), (.569, .65), (.572, .75), (.582, .80), (.587, .83), (.600, .87), (.620, .90), (.640, .925)], [(1.874, .962), (1.892, .92), (1.912, .87), (1.914, .80), (1.909, .72), (1.895, .62), (1.874, .54), (1.857, .48), (1.84, .43), (1.774, .36), (1.755, .33)],
    [(1.857, .477), (2.10, .493), (2.35, .508), (2.45, .514)], [(-.488, .550), (-.478, .542), (-.465, .5405), (-.33, .540), (-.30, .54)], [(3.055, .57), (3.15, .587), (3.25, .603), (3.35, .617), (3.44, .627), (3.462, .64)]],
    top=[[(1.136, 0), (1.14, .25), (1.17, .45), (1.20, .55), (1.214, .585)], [(2.553, 0), (2.54, .35), (2.515, .45), (2.49, .565)], [(2.597, 0), (2.575, .35), (2.55, .45), (2.52, .565)]])  # and on the roof (x, z)


def model(folder):
    """every loose piece of the model: [{ mat, P, N, F }]"""
    J = json.loads((Path(folder) / 'scene.gltf').read_text(encoding='utf-8')); B = (Path(folder) / 'scene.bin').read_bytes(); out = []

    def take(i):
        a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = np.dtype({5126: '<f4', 5123: '<u2', 5125: '<u4'}[a['componentType']]); k = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]; return np.ndarray((a['count'], k), t, B, v.get('byteOffset', 0) + a.get('byteOffset', 0), (v.get('byteStride') or t.itemsize * k, t.itemsize)).copy()

    def walk(i, M):
        n = J['nodes'][i]; W = M @ (np.array(n['matrix']).reshape(4, 4).T if 'matrix' in n else np.eye(4))
        for p in J['meshes'][n['mesh']]['primitives'] if 'mesh' in n and not n['name'].startswith('Wheel') else ():
            P = take(p['attributes']['POSITION']) @ W[:3, :3].T + W[:3, 3]; N = unit(take(p['attributes']['NORMAL']) @ np.linalg.inv(W[:3, :3])); F = take(p['indices']).reshape(-1, 3).astype(int); P = np.stack([(AXLE - P[:, 2]) * SCALE, (P[:, 1] - GROUND) * SCALE, (P[:, 0] - MIDDLE_) * SCALE], 1); N = np.stack([-N[:, 2], N[:, 1], N[:, 0]], 1); P[:, 1] = np.where(P[:, 1] > .335, .335 + (P[:, 1] - .335) * HIGH, P[:, 1])
            k = np.unique(np.round(P, 4), axis=0, return_inverse=True)[1].ravel(); G = k[F]; m = k.max() + 1; c = connected_components(sp.coo_matrix((np.ones(len(G) * 2), (np.r_[G[:, 0], G[:, 1]], np.r_[G[:, 1], G[:, 2]])), (m, m)), False)[1][G[:, 0]]
            for u in np.unique(c): f = F[c == u]; own, g = np.unique(f, return_inverse=True); out.append(dict(mat=J['materials'][p['material']]['name'], P=P[own], N=N[own], F=g.reshape(-1, 3)))
        for c in n.get('children', []): walk(c, W)
    for r in J['scenes'][0]['nodes']: walk(r, np.eye(4))
    return out


def piece(L, mat, lo, hi, by=.022):
    """the piece whose box is this one, to 2 cm"""
    off = lambda p: np.abs(np.r_[p['P'].min(0) - lo, p['P'].max(0) - hi]).max(); best = min((p for p in L if p['mat'] == mat), key=off); assert off(best) < by, (mat, lo, hi, off(best)); return best


def line(q):
    q = np.array(q, float); f = [PchipInterpolator(q[:, 0], q[:, k]) for k in range(1, q.shape[1])]; return lambda x: np.array([g(np.clip(x, q[0, 0], q[-1, 0])) for g in f])


class Rays:
    """a heap of pieces that lines are shot at"""
    def __init__(s, L):
        import bpy  # noqa: F401  it brings mathutils
        from mathutils.bvhtree import BVHTree
        n = np.cumsum([0] + [len(p['P']) for p in L]); s.P = np.concatenate([p['P'] for p in L]); s.N = np.concatenate([p['N'] for p in L]); s.F = np.concatenate([p['F'] + k for p, k in zip(L, n)]); s.of = np.repeat(np.arange(len(L)), [len(p['F']) for p in L]); s.tree = BVHTree.FromPolygons(s.P.tolist(), s.F.tolist())

    def shoot(s, O, D, far):
        """-> how far to the first hit (nan: none), the smooth normal there, which piece"""
        t, N, of = np.full(len(O), np.nan), np.zeros((len(O), 3)), np.full(len(O), -1)
        for i, (o, d) in enumerate(zip(O.tolist(), D.tolist())):
            at, _, k, dist = s.tree.ray_cast(o, d, far)
            if k is None: continue
            a, b, c = s.P[s.F[k]]; p = np.array(at); e, f, g = b - a, c - a, p - a; ee, ef, ff, ge, gf = e @ e, e @ f, f @ f, g @ e, g @ f; q = max(ee * ff - ef * ef, 1e-18); v, w = (ff * ge - ef * gf) / q, (ee * gf - ef * ge) / q; t[i] = dist; N[i] = np.array([1 - v - w, v, w]) @ s.N[s.F[k]]; of[i] = s.of[k]
        return t, unit(N), of

    def near(s, p, far):
        q = s.tree.find_nearest(p, far)[0]; return p if q is None else np.array(q)


def targets(c, R):
    rail, ridge, belt, crease, side = map(line, (RAIL, RIDGE, BELT, CREASE, SIDE)); P = np.full((c.n, 3), np.nan); put = lambda i, j, p: P.__setitem__(c.top[i, j], p); far = 3.
    down = lambda x, z: 2 - R.shoot(np.array([[x, 2., max(z, 1e-3)]]), np.array([[0, -1., 0]]), far)[0][0]; inwards = lambda x, y: 2 - R.shoot(np.array([[x, y, 2.]]), np.array([[0, 0, -1.]]), far)[0][0]
    for j in range(COLUMNS): put(0, j, FRONT[j]); put(LAST, j, REAR[j])
    for i in range(1, LAST):
        xm, xb, xc = AT['middle'][i], AT['belt'][i], AT['crease'][i]; put(i, 0, (xm, down(xm, 0), 0)); yc = crease(xc)[0]; pc = np.array([xc, yc, np.nan_to_num(inwards(xc, yc - .004), nan=.872)]); put(i, 7, pc)
        if i <= 6: z = ridge(xb)[0]; pb = np.array([xb, down(xb, z), z]); inner = 5
        else: y = belt(xb)[0]; pb = np.array([xb, y, inwards(xb, y)]); inner = 3; xr = AT['rail'][i]; z = rail(xr)[0]; pr = np.array([xr, down(xr, z), z]); put(i, 3, pr); m = (pr + pb) / 2; put(i, 4, R.near(m + [0, .015, .02], .06))
        put(i, 5, pb); m = (pb + pc) / 2; put(i, 6, R.near(m + [0, .015, .01], .06)); x1, z1 = (pb if i <= 6 else pr)[[0, 2]]
        for j in range(1, inner): t = j / inner; x, z = xm + (x1 - xm) * t ** 2.2, z1 * t; put(i, j, (x, down(x, z), z))
    front, tail, corner = line(PLAN['F']), line(PLAN['R']), COLUMNS - 1
    for r in range(1, ROWS):
        t = min(1, (r / 3.2) ** .9)
        for k in range(COLUMNS): e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['F'][k] * t; w = max(0, (k - 4) / 3); y = NOSE_Y[r] * (1 - w) + SIDE_Y[r] * w; y = min(y, e[1] - .035 * r) if r < 4 else y; P[c.ring[k, r]] = R.near((front(z)[0] * t + (e[0] - .02) * (1 - t), y, z), .05)
        for n in range(COLUMNS): k = corner + LAST + n; e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['R'][n] * t; w = max(0, 1 - n / 3); y = SIDE_Y[r] * w + TAIL_Y[r] * (1 - w); y = min(y, e[1] - .035 * r) if r < 4 else REAR_LOW[r][n] if r in REAR_LOW else y; P[c.ring[k, r]] = R.near((tail(z)[0] * t + (e[0] + .03) * (1 - t), y, z), .05)
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]]; x = AT['crease'][i] * (1 - t) + (a[0] + (b[0] - a[0]) * u) * t; f = max(0, 1 - i / 2.5) ** 2; g = max(0, 1 - (LAST - i) / 3.5) ** 2; y = min(SIDE_Y[r], P[c.ring[k, 0]][1] - .05 * r) if r < 3 else SIDE_Y[r]; y = y * (1 - f - g) + a[1] * f + b[1] * g; P[c.ring[k, r]] = R.near((x, y, side(x)[0]), .05)
    P[c.middle, 2] = 0; return P


def cage_of(R):
    """the cage whose surface goes near the targets, drawn as straight as that allows"""
    along = lambda a, b, v: {i: v for i in range(a, b)}; K = COLUMNS - 1 + LAST
    c = Cage(STATIONS, COLUMNS, ROWS, {('j', 3): along(8, 18, .5), ('j', 7): along(0, 21, 1.), ('i', 0): along(0, 7, 1.), ('i', LAST): along(0, 7, 1.6)}); T = targets(c, R); f = c.fine(2); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr(); assert np.isfinite(T).all(), np.argwhere(~np.isfinite(T).all(1)).ravel()
    rows = [c.top[:, j] for j in range(COLUMNS)] + list(c.top) + [c.ring[:, r] for r in range(1, ROWS)] + list(c.ring); D = [q[n:n + 4] for q in rows for n in range(len(q) - 3)]; M = sp.csr_matrix((np.tile([-1, 3, -3, 1.], len(D)), (np.repeat(np.arange(len(D)), 4), np.concatenate(D))), (len(D), c.n)); FAIR = .06
    C = np.zeros((c.n, 3))
    for k, B in ((0, A), (1, A)): C[:, k] = spsolve((B.T @ B + FAIR * M.T @ M).tocsc(), B.T @ T[:, k])
    free = np.setdiff1d(np.arange(c.n), c.middle); B, m = Z[:, free], M[:, free]; C[free, 2] = spsolve((B.T @ B + FAIR * m.T @ m).tocsc(), B.T @ T[:, 2]); return c, C


def at_gap(P, N, by=.012):
    """which points of a grid lie on a gap between two panels"""
    out = np.zeros(P.shape[:-1], bool)
    for k, L in GAPS.items():
        b = 1 if k == 'side' else 2; on = np.nonzero((np.abs(N[..., 3 - b]) > .4) & ((P[..., 2] > .55) | (k == 'top')) & ((P[..., 1] > 1.1) | (k == 'side'))); q = P[on][:, [0, b]]
        for l in L:
            for u, v in zip(np.array(l), np.array(l)[1:]): t = np.clip((q - u) @ (v - u) / ((v - u) @ (v - u)), 0, 1); out[on] |= np.linalg.norm(q - u - t[:, None] * (v - u), axis=1) < by
    return out


def round_lamp(P, by=.009):
    """which points lie on the rim of the head lamp. Its glass lies some millimetres deeper than the paint: the skin goes down there over a finger's breadth and not at a step, or an outline that is a hair beside the rim would jump up and down it"""
    import panels as p
    q = P.reshape(-1, 3); near = np.zeros(len(q), bool); l = np.array(p.HEAD, float); l = np.vstack([l, l[:1]])
    for u, v in zip(l, l[1:]): t = np.clip((q - u) @ (v - u) / max((v - u) @ (v - u), 1e-12), 0, 1); near |= np.linalg.norm(q - u - t[:, None] * (v - u), axis=1) < by
    return near.reshape(P.shape[:-1])


def drawn_over(P, N, R, mirror):
    """a grid moved onto the model along its own normals. Where the model has a gap, a hole or something deep, the grid is drawn over it as a thin sheet would lie (least squares, what lies off the sheet counts less and less)"""
    n, m = P.shape[:2]; reach = .09; t, H, _ = R.shoot((P + N * reach).reshape(-1, 3), -N.reshape(-1, 3), reach * 2.2); D = (reach - t).reshape(n, m); H = H.reshape(n, m, 3); ok = np.isfinite(D) & ((H * N).sum(-1) > .35) & (((P[..., 0] - BOWL[0]) / BOWL[2]) ** 2 + ((P[..., 1] - BOWL[1]) / BOWL[3]) ** 2 > 1); ok &= ~at_gap(P, N); D = np.where(ok, D, 0); ok &= ~round_lamp(P + N * D[..., None]); I = np.arange(n * m).reshape(n, m); L = []
    for a, b, c_, w in ((I[:-2], I[1:-1], I[2:], 1.), (I[:, :-2], I[:, 1:-1], I[:, 2:], 1.)): k = a.size; L.append(sp.csr_matrix((np.concatenate([np.full(k, w), np.full(k, -2 * w), np.full(k, w)]), (np.tile(np.arange(k), 3), np.concatenate([a.ravel(), b.ravel(), c_.ravel()]))), (k, n * m)))
    a, b, c_, d = I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]; k = a.size; L.append(sp.csr_matrix((np.concatenate([np.full(k, v) for v in (1., -1., 1., -1.)]), (np.tile(np.arange(k), 4), np.concatenate([q.ravel() for q in (a, b, c_, d)]))), (k, n * m)))
    for e, f in ((I[0], I[1]), (I[-1], I[-2])) if 'i0' in mirror else ((I[:, -1], I[:, -2]),): k = len(e); L.append(sp.csr_matrix((np.r_[np.ones(k), -np.ones(k)], (np.tile(np.arange(k), 2), np.r_[e, f])), (k, n * m)))  # square to the middle of the car
    B = sp.vstack(L).tocsr(); B = (B.T @ B).tocsc(); W = ok.astype(float)
    for turn in range(9):
        d = spsolve(sp.diags(W.ravel()) + .012 * B + sp.identity(n * m) * 3e-7, (W * D).ravel()).reshape(n, m); off = np.abs(D - d); c0 = (.030, .015, .008, .005, .003, .002, .0014, .0012, .0012)[turn]; G = gridnormals(P + N * d[..., None], mirror); G *= np.sign((G * N).sum(-1).mean()); lean = np.clip((np.degrees(np.arccos(np.clip((G * H).sum(-1), -1, 1))) - 14) / 10, 0, 1) if turn > 3 else 0; W = ok * np.clip(1 - (off / c0 / 2) ** 2, 0, 1) ** 2 * (1 - lean)
    Q = P + N * d[..., None]; G = gridnormals(Q, mirror); G *= np.sign((G * N).sum(-1).mean())
    print('  points on the model: %.1f %%, off it (mm): half %.2f, most %.2f' % (100 * (W > .5).mean(), np.median(off[W > .5]) * 1000, off[W > .5].max() * 1000)); return Q, evened(Q, G, H, W, B), W


def beside(P, N):
    """which points of a grid lie so near an outline that is cut later (panels.py) that the rolled edge of a panel may be under them"""
    import panels as p
    out, up = at_gap(P, N), np.abs(N[..., 1]) > .4; ahead, behind, flank, high = P[..., 0] < -.3, P[..., 0] > 3.1, (np.abs(N[..., 2]) > .3) & (P[..., 2] > .5), up & (P[..., 1] > .7)
    for by, k, on, L in ((.020, (0, 1, 2), ahead, (p.HEAD, p.GILL)), (.010, (0, 1, 2), ahead, (p.CORNER, p.SLIT)), (.014, (0, 1, 2), behind, (p.TAIL,)), (.014, (0, 1), flank, (p.WINDOW, p.VENT, p.HOOD_SIDE, p.INLAY, p.FENDER, p.BUMPER)), (.012, (2, 1), ahead, (p.GRILLE,)), (.018, (2, 1), behind, (p.LID_REAR, p.INSET)), (.012, (0, 2), high, (p.LID_SIDE, p.SCREEN_TOP, p.ROOF_END, p.STRIP_END)), (.012, (0, 1, 2), high, (p.HOOD_REAR, p.SCREEN_SIDE, p.BACK_SIDE, p.BACK_END))):
        q = P[on][:, list(k)]; near = np.zeros(len(q), bool)
        for l in L:
            l = np.array(l, float); l = np.vstack([l, l[:1]]) if np.linalg.norm(l[0] - l[-1]) < .12 else l
            for u, v in zip(l, l[1:]): t = np.clip((q - u) @ (v - u) / max((v - u) @ (v - u), 1e-12), 0, 1); near |= np.linalg.norm(q - u - t[:, None] * (v - u), axis=1) < by
        out[on] |= near
    return out


def evened(P, G, H, W, B, soft=.0016):
    """the slopes of the skin. P: its points; G: of the grid as it lies; H, W: of the model, and how much of it counts; B: the sum of squares of the bends of a field on the grid. Beside a gap, a lamp or a window the edge of the panel is rolled over, and a hair more or less in the place
    of the grid turns its slope by degrees: both would be seen in the paint as teeth along every outline. There the slope is carried on evenly from the middle of the panel"""
    from scipy.ndimage import minimum_filter
    n, m = W.shape; solid = ((W > .5) & ~beside(P, G)).astype(float); deep = minimum_filter(solid, 3, mode='nearest'); near = minimum_filter(solid, 5, mode='nearest') < .5; w = deep + .02 * solid + 1e-4; N = np.where(W[..., None] > .5, H, G)
    for turn in range(5):
        A = sp.diags(w.ravel()) + soft * B; M = unit(np.stack([spsolve(A.tocsc(), (w * N[..., k]).ravel()) for k in range(3)], -1).reshape(n, m, 3)); off = np.degrees(np.arccos(np.clip((M * N).sum(-1), -1, 1)))
        if turn < 4: w = np.where(near, (deep + .02 * solid) * np.clip(1 - (off / (8, 5, 4, 3)[turn]) ** 2, 0, 1) ** 2, deep) + 1e-4
    print('  slopes against the model where it is whole (degrees at 50/90/99 %% of the points): %.2f %.2f %.2f' % tuple(np.percentile(off[deep > .5], [50, 90, 99]))); return M


def write(path, grids):
    """GLB of points, row by row (extras.grid says how many), in whole numbers (KHR_mesh_quantization): the scale of the node makes metres of them"""
    import struct
    J = dict(asset=dict(version='2.0', generator='make/from_source.py', copyright='"Audi RS5" by WillisChiejina, CC BY 4.0, https://sketchfab.com/3d-models/audi-rs5-75d636ab26b1423ca61ffd0fd758fd0a (changed: only the outer skin, drawn over gaps and openings)'), extensionsUsed=['KHR_mesh_quantization'], extensionsRequired=['KHR_mesh_quantization'], scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], accessors=[], bufferViews=[], buffers=[]); B = bytearray()

    def put(a, kind, target, **more): B.extend(b'\0' * (-len(B) % 4)); J['bufferViews'].append(dict(buffer=0, byteOffset=len(B), byteLength=a.nbytes, target=target, **({'byteStride': 8} if kind == 'VEC3' else {}))); B.extend(a.tobytes()); J['accessors'].append(dict(bufferView=len(J['bufferViews']) - 1, componentType=5122, count=len(a), type=kind, **more)); return len(J['accessors']) - 1
    for name, (P, N) in grids.items():
        n, m = P.shape[:2]; wide = np.abs(P).max() * 1.001; p = np.zeros((n * m, 4), '<i2'); q = p.copy(); p[:, :3] = np.rint(P.reshape(-1, 3) / wide * 32767); q[:, :3] = np.rint(N.reshape(-1, 3) * 32767)
        J['meshes'].append(dict(name=name, primitives=[dict(attributes=dict(POSITION=put(p, 'VEC3', 34962, normalized=True, min=(p[:, :3].min(0) / 32767).tolist(), max=(p[:, :3].max(0) / 32767).tolist()), NORMAL=put(q, 'VEC3', 34962, normalized=True)), mode=0)])); J['nodes'].append(dict(name=name, mesh=len(J['meshes']) - 1, scale=[wide] * 3, extras=dict(grid=[n, m]))); J['scenes'][0]['nodes'].append(len(J['nodes']) - 1)
    B.extend(b'\0' * (-len(B) % 4)); J['buffers'] = [dict(byteLength=len(B))]; j = json.dumps(J, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4); Path(path).write_bytes(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(B)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(B), b'BIN\0') + bytes(B)); print(Path(path).name, Path(path).stat().st_size, 'bytes')


STRIP_ = [(0, .404), (.36, .403), (.445, .401), (.48, .412), (.52, .431), (.56, .440), (.60, .441), (.655, .4375), (.69, .428), (.715, .405), (.745, .360), (.765, .325)]  # the bright band over the diffuser and round the pipe (z, y)


def BLADE(c, n):
    """which faces of the front blade are bright: all of it but the slot and the lip under the grille. c: middle of a face (z as if on the left), n: its normal"""
    return (c[:, 1] > np.interp(c[:, 2], [0, .39, .55], [.259, .259, .221])) & ~(c[:, 2] > .851) & ~((c[:, 1] > np.interp(c[:, 2], [.55, .60, .61, .80, .83], [.308, .315, .405, .452, .455])) & (c[:, 2] < .80))


def STRIP(c, n):
    a = np.array(STRIP_); q = c[:, [2, 1]]; d = np.full(len(c), 9.); out = np.zeros(len(c))
    for u, v in zip(a, a[1:]): w = v - u; t = np.clip((q - u) @ w / (w @ w), 0, 1); r = q - u - t[:, None] * w; k = np.linalg.norm(r, axis=1); near = k < d; d = np.where(near, k, d); out = np.where(near, r @ [-w[1], w[0]] / np.linalg.norm(w), out)
    return d < np.where((c[:, 2] > .69) & (out > 0), .036, .019)  # broader where it comes down beside the pipe


RULE = dict(blade=BLADE, diffuser=STRIP)
SMALL = dict(  # name: [(finish, material, its box in the model)], how many triangles are left near by, is it one piece over both sides (then only the left half is taken)
    mirror=([('trim', 'Car_Body', (.778, .876, .806), (.990, 1.059, 1.020)), ('paint', 'Paint', (.80, .95, .81), (.98, 1.06, 1.02)), ('silver', 'Car_Body', (.91, .93, .83), (.96, 1.05, 1.01))], 190, False),
    handle=([('paint', 'Paint', (1.62, .77, .86), (1.85, .81, .92))], 64, False), vent=([('gloss', 'Car_Body', (.43, .791, .862), (.736, .831, .871))], 44, False),
    blade=([('gloss', 'Car_Body', (-.92, .19, -.87), (-.49, .47, .87))], 330, True), diffuser=([('gloss', 'Car_Body', (3.31, .27, -.82), (3.79, .48, .82))], 360, True), pipe=([('chrome', 'Car_Body', (3.385, .283, .509), (3.716, .392, .679))], 110, False),
    lip=([('gloss', 'Car_Body', (3.50, .985, -.61), (3.651, 1.042, .61))], 56, True), fin=([('paint', 'Car_Body', (2.42, 1.31, -.03), (2.54, 1.38, .03))], 44, True), sillblade=([('gloss', 'Car_Body', (.48, .21, .88), (2.25, .34, .91))], 60, False),
    gill=([('gloss', 'Car_Body', (-.46, .62, .82), (-.30, .76, .87))], 70, False), frame=([('gloss', 'Car_Body', (-.88, .30, -.48), (-.79, .67, .48))], 60, True))


def halved(p):
    """the left half of a piece that lies over the middle of the car"""
    import bmesh
    import bpy
    b = bmesh.new(); V = [b.verts.new(q) for q in np.unique(p['P'].round(5), axis=0)]; k = np.unique(p['P'].round(5), axis=0, return_inverse=True)[1].ravel()
    for f in p['F']:
        if len({*k[f]}) == 3 and not b.faces.get([V[i] for i in k[f]]): b.faces.new([V[i] for i in k[f]])
    bmesh.ops.bisect_plane(b, geom=[*b.verts, *b.edges, *b.faces], plane_co=(0, 0, 0), plane_no=(0, 0, 1), clear_inner=True); bmesh.ops.triangulate(b, faces=b.faces[:]); b.verts.index_update(); P = np.array([v.co[:] for v in b.verts]); F = np.array([[v.index for v in f.verts] for f in b.faces]); b.free(); return dict(p, P=P, F=F)


LINES = dict(  # where the bright part of a piece ends: lines (z, y) its faces are cut along first, or the edge would go from corner to corner of them
    blade=[(0, .259), (.39, .259), (.55, .221)], blade_=[(.55, .308), (.60, .315), (.61, .405), (.80, .452), (.83, .455)], blade__=[(.851, .20), (.851, .49)])


def scored(p, lines):
    """the piece with its faces cut along lines (z, y; both sides of the car if it lies over the middle)"""
    import bmesh
    import bpy
    b = bmesh.new(); V, k = np.unique(p['P'].round(5), axis=0, return_inverse=True); v = [b.verts.new(q) for q in V]; k = k.ravel()
    for f in p['F']:
        if len({*k[f]}) == 3 and not b.faces.get([v[i] for i in k[f]]): b.faces.new([v[i] for i in k[f]])
    for l in lines:
        for u, w in zip(np.array(l), np.array(l)[1:]):
            lo, hi = np.minimum(u, w) - 1e-4, np.maximum(u, w) + 1e-4; near = []
            for f in b.faces:
                q = np.array([x.co[:] for x in f.verts])[:, [2, 1]]
                if (q.max(0) > lo).all() and (q.min(0) < hi).all(): near.append(f)
            d = w - u; bmesh.ops.bisect_plane(b, geom=[*near, *{e for f in near for e in f.edges}, *{x for f in near for x in f.verts}], dist=2e-4, plane_co=(0, u[1], u[0]), plane_no=(0, d[0], -d[1]))
    bmesh.ops.triangulate(b, faces=b.faces[:]); b.verts.index_update(); P = np.array([x.co[:] for x in b.verts]); F = np.array([[x.index for x in f.verts] for f in b.faces]); b.free(); return dict(p, P=P, F=F)


def finished(p, rule):
    """a piece as its bright and its black part"""
    if rule is None: return [p]
    if rule is BLADE: p = scored(p, [v for k, v in LINES.items() if k.startswith('blade')])
    P, F = p['P'], p['F']; n = unit(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])); c = P[F].mean(1); c[:, 2] = np.abs(c[:, 2]); k = rule(c, n); out = []
    for role, on in (('silver', k), (p['role'], ~k)): own, g = np.unique(F[on], return_inverse=True); out.append(dict(p, role=role, P=P[own], F=g.reshape(-1, 3)))
    return out


def small(L):
    import alter
    out = {}
    for name, (parts, many, whole) in SMALL.items():
        A = [dict(piece(L, mat, lo, hi), role=role) for role, mat, lo, hi in parts]; A = [halved(p) for p in A] if whole else A; A = [q for p in A for q in finished(p, RULE.get(name))]; A = [dict(zip('PNF', alter.smooth(p['P'], p['F'])), role=p['role']) for p in A]; was = sum(len(p['F']) for p in A); A = alter.thinned(A, many); out[name] = [{k: p[k] for k in ('role', 'P', 'N', 'F')} for p in A]; print(name, was, '->', sum(len(p['F']) for p in A))
    return out


def skin(L):
    left = lambda mat, lo, hi: piece(L, mat, lo, hi); hull = [left('Paint', (-.88, .16, -.93), (3.79, 1.35, .93)), left('Car_Body', (.31, .89, -.75), (3.29, 1.38, .75)), left('Car_Body', (.63, .93, .61), (2.66, 1.31, .79)), left('Car_Body', (1.82, .98, .61), (1.90, 1.28, .77)), left('Glass', (-.75, .60, .44), (-.35, .76, .83)), left('Car_Body', (-.46, .62, .82), (-.30, .76, .87))]  # not the tail lamp: its glass is hollowed out
    R = Rays(hull); c, C = cage_of(R); r = refine(c, C, LEVEL); T, Q = r['P'][r['top']], r['P'][r['ring']]; h = 2 ** LEVEL; J_, I_ = COLUMNS - 1, STATIONS - 1; side = Q[J_ * h:(J_ + I_) * h + 1]; B = np.concatenate([side[:, :0:-1], T[:, ::-1]], 1); Q = Q[:, ::-1]; NB, NQ = gridnormals(B, ('j1',)), gridnormals(Q, ('i0', 'i1')); NB *= np.sign((NB[:, 5 * h] @ [0, 0, 1]).mean()); NQ *= -np.sign((NQ[3 * h] * [1, 0, 0]).sum()); out = {}
    for name, P, N, mirror in (('body', B, NB, ('j1',)), ('ring', Q, NQ, ('i0', 'i1'))): print(name, P.shape); P, N, W = drawn_over(P, N, R, mirror); (P.__setitem__((slice(None), -1, 2), 0) if name == 'body' else [P.__setitem__((i, slice(None), 2), 0) for i in (0, -1)]); out[name] = (P, N); out[name + '_on'] = W
    return out


if __name__ == '__main__':
    L = model(sys.argv[1]); G = skin(L) if 'small' not in sys.argv else {}; [write(HERE / f'skin-{k}.glb', {k: G[k]}) for k in G if k in ('body', 'ring')]  # small: only the small things anew
    import alter
    looks = dict(paint=((.45, .47, .5), .35, 0), gloss=((.02, .02, .022), .15, 0), trim=((.03, .03, .032), .5, 0), silver=((.6, .61, .62), .3, .9), chrome=((.8, .8, .8), .12, 1)); alter.write(HERE / 'donor.glb', small(L), lambda r: looks[r], []); print('donor.glb', (HERE / 'donor.glb').stat().st_size, 'bytes')
    if len(sys.argv) > 2 and G: np.savez(sys.argv[2], **{k: v for k, v in G.items() if k.endswith('_on')})
