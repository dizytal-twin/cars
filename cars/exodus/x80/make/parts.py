"""What is not skin: mirrors, grips, wipers, the fin, plates, the wheel houses and the pan, what is seen when something stands open, and the cabin. The wheel is in rims.py. Parts are [{ role, P, N, F, name }] in the axes of shape.py."""
import numpy as np
import shape  # noqa: F401  first: it knows where made/ is
import bits
import cabin as cabins
from cut import View, X, Y, Z, biggest
from panels import ARCH, AT, GRIPS, xz
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even
from surface import smooth, unit
from wheels import sheet

def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


# ---- on the skin
MIRROR = dict(at=(1.150, 1.075, .945), size=(.200, .066, .100), foot=(.965, .950, .055))  # the middle of its glass; how deep, half its height, half its width; where its leg stands


def upper(S): return View(Sheets(S), S.body, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5)))


def on_ring(S, z, y, front):
    """a place on the nose or the tail"""
    return S.ring.at(View(Sheets(S), S.ring, Z, Y, (lambda P: P[..., 0] < .2) if front else (lambda P: P[..., 0] > 2.8))([[z, y]]))[0][0]


PLATES = dict(front=.478, rear=.540)  # how high the plates hang: in the lower middle of the grille, in the hollow of the rear bumper


def grip(S, x, y, lean, name, level):
    """the bar one pulls the door open with: 250 mm long and as high as three fingers"""
    k, n = ((8, 8), (5, 4), (4, 4))[level]; t = np.linspace(-1, 1, k); s = np.sign(t) * (1 - (1 - np.abs(t)) ** 1.8); u = s * .125; X, N = S.body.at(S.body.uv(bits.lift(S, np.stack([x + u, y + u * lean], 1)))); out = unit(N.mean(0) * [0, 0, 1]); line = np.stack([np.interp(s, [-1, 1], [X[0, i], X[-1, i]]) for i in range(3)], 1); way = unit(line[-1] - line[0]); up = unit(np.cross(out, way)); up *= np.sign(up[1]); end = (1 - np.abs(s) ** 7) ** .5
    return bits.tube('paint', line + out * (.024 * (1 - np.abs(s) ** 3.2) - .004)[:, None], up, out, .0165 * (1 - .18 * s) * end + 1e-5, .0085 * end + 1e-5, .8, n, name)


def side_lamp(shell):
    """the indicator along the lower front edge of the mirror's shell (as the kit makes it for LOD0: five points from the glass to the nose)"""
    G = shell['P'].reshape(-1, 5, 3)[:2]; N = shell['N'].reshape(-1, 5, 3)[:2]; k = np.linspace(.8, 3.55, 6); i = np.minimum(k.astype(int), 3); f = (k - i)[:, None]; (a, b), (n, _) = ([g[j, i] * (1 - f) + g[j, i + 1] * f for j in (0, 1)] for g in (G, N)); d = b - a; wide = np.linalg.norm(d, axis=1, keepdims=True); d *= np.minimum(1, .011 / np.maximum(wide, 1e-6))
    return dict(sheet('turn', np.stack([a + d * .1, a + d * 1.1], 1) + n[:, None] * .0022, name='doorF', out=lambda P: np.tile(n.mean(0), (len(P), 1))), piece='mirror', size=np.full(12, .011))


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two = [dict(p, piece='mirror') for p in bits.mirror(S, MIRROR['at'], 'doorF', fine, MIRROR['size'], MIRROR['foot'])]; h = .055; two += [side_lamp(two[0])] if not level else []
    x0 = min(on_ring(S, z, PLATES['front'] + k, True)[0] for z in (.002, .26) for k in (-h, h)) - .004; x1 = min(on_ring(S, .1, PLATES['rear'] + k, False)[0] for k in (-h, h)) - .002 + (.014 if level == 2 else 0)
    plates = [dict(p, piece='plate') for p in bits.plate((x0, PLATES['front']), True, name='front') + bits.plate((x1, PLATES['rear']), False, name='rear')]; one = [plates[0], plates[6]] if level == 2 else plates
    if level == 2: return two, one
    for name, (x, y, lean) in GRIPS.items(): two.append(grip(S, x, y, lean, name, level))
    return two, one + (wipers(S, fine) if not level else []) + [dict(p, role='gloss') for p in bits.fin(S, 2.80, fine=fine, long=.150, tall=.050, half=.028)]


def wipers(S, fine):
    top = upper(S); low = xz([(.546, .002), (.550, .15), (.572, .30), (.604, .50), (.634, .65), (.660, .74), (.70, .80)])
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), low[:, 1], low[:, 0]) + d * .90; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.60, -.012), (.24, .050)], [(.56, .030), (-.06, .052)], fine=fine, high=.008) + bits.wiper(screen, [(-.02, -.012), (-.40, .046)], [(-.12, .026), (-.66, .044)], fine=fine, high=.008)


# ---- below and inside
INNER_WALL = .575


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); inner = INNER_WALL; near = {19: .012, 8: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        t = np.linspace(-.42, np.pi + .42, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + .003) / np.cos((t[1] - t[0]) / 2) - ARCH; q = AT[h] + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[AT[h] + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .55)]; side = side[np.argsort(side[:, 0])]
        G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .006); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*AT[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], -near], [edge[0][0], -near]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V)
    base = np.interp(V[:, 0], [-.80, -.5, .5, 2.6, 3.1, 3.5, 4.0], [.215, .195, .184, .190, .205, .272, .300]); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .20)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor, role='trim'):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > 8e-3]); j = (k + 1) % n
    K.add(role, np.concatenate([P - N * top, P - N * floor]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]), 'frame')


def back_of(p): return dict(p, N=-p['N'], F=p['F'][:, ::-1])


def opened(S, B, R, level):
    """what an open door, hood or boot shows: the frames, the inner side of the lids, the tray under the hood, the floor and the sides of the boot"""
    step, fine, sag = ((.6, .005, .010), (1.2, .022, .020))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False); clear = B['body'].buffer(-(.022, .050)[level]); doors = [biggest(B[n] & clear) for n in ('doorF', 'doorR')]  # not into the houses of the wheels
    K.cut('paint', 'body', (unary_union([F.buffer(.002) - F.buffer(-.055) for F in doors]) & clear) - W, depth=.037, name='frame', **plain)  # hardly deeper than the lining (.035): from the seats nothing of its paint shows
    K.fine = (.0020, .006)[level]  # close along the hollow of the doors: as chords these walls come out through the paint, a dark dash beside the gap
    for F in doors: K.wall('paint', 'body', F.buffer(-.001), (.007, .012)[level], .037, 'frame')
    K.fine = fine
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3))
    for chart, g, name, d in (('body', B['hood'], 'hood', .020), ('body', B['lid'], 'lid', .022), ('ring', R['gate'], 'lid', .030)): k = len(K.parts); K.cut('felt', chart, inset(chart, g, .004), depth=d, name=name, **plain); K.parts[k:] = [back_of(p) for p in K.parts[k:]]
    lamps = cKDTree(np.concatenate([S.ring.at(np.array(R[n].exterior.segmentize(.01).coords))[0] for n in ('headU', 'headL')])); nose = lambda P: 1 - smooth((P[:, 0] + .68) / .10); down = lambda P: np.stack([-.030 * nose(P), .022 + .078 * smooth((lamps.query(P)[0] - .04) / .12), 0 * P[:, 0]], 1)  # shallow beside the lamps: at its full depth the tray stood in them; and leaning back at the nose, which is steep
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('under', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it: at the nose it would leave a gap
    for p in K.parts[k:]: p['P'] = p['P'] - down(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('under', np.concatenate([P - np.stack([-.010 * nose(P), np.full(n, .004 + sag), np.zeros(n)], 1), P - down(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    for chart, g in (('body', B['lid']), ('ring', R['gate'])):
        own = g.boundary - rest[chart].buffer(1e-3); k = len(K.parts); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
        if chart == 'ring': K.parts[k:] = [dict(p, F=p['F'][p['P'][p['F']][:, :, 1].max(1) < .985]) for p in K.parts[k:]]  # the lip is thinner than the frame is deep: there it would come out on top
    A = K.both(); quad = lambda q, n, name='boot': A.append(dict(role='felt', P=np.array(q, float), N=np.tile(np.array(n, float), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name=name))
    x0, x1, x2, y0, y1, z = 3.02, 3.98, 3.86, .52, 1.00, .56; quad([(x0, y0, z), (x0, y0, -z), (x1, y0, -z), (x1, y0, z)], (0, 1, 0)); quad([(x0, y0, z), (x0, y0, -z), (x0, y1, -z), (x0, y1, z)], (1, 0, 0)); quad([(x1, y0, z), (x1, y0, -z), (x1, .67, -z), (x1, .67, z)], (-1, 0, 0))
    for s in (1, -1): quad([(x0, y0, z * s), (x1, y0, z * s), (x2, y1 - .06, z * s), (x0, y1, z * s)], (0, 0, -s))
    quad([(.56, .20, .87), (.56, .20, -.87), (.50, .98, -.74), (.50, .98, .74)], (1, .08, 0), 'bulkhead'); return A


# ---- the cabin: read off photographs through the open doors and over the seats
CABIN = dict(seats=[(1.50, .500, .375, .250), (1.50, .500, -.375, .250)], bench=(2.40, .530, .640), dash=[(.58, .985), (.80, 1.000), (.93, .975), (.96, .870), (.90, .640), (.70, .42)], wheel=(1.150, .905, .375, .185, .40), floor=(.62, 2.58, .255, .800), console=1.42, rests=.375)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .53, z), floor=.262, feet=((f, .30, z + .085), (f, .30, z - .085))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.50, .375, .86), ('passenger', 'right', 'FR', 1.50, -.375, .92), ('rearLeft', 'left', 'RL', 2.42, .375, 1.96), ('rearRight', 'right', 'RR', 2.42, -.375, 1.96))]


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); u0, u1 = S.body.uv(np.array([[.66, .9, .85]]))[0][0], S.body.uv(np.array([[3.05, .9, .83]]))[0][0]; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); doors = B['doorF'] | B['doorR']
    lined = [('body', B['roof'], 'cabin', 'interior', .035), ('body', biggest((B['side'] & between_) - W - doors), 'cabin', 'interior', .035)] + [('body', biggest((B[n] - W).buffer(-.003)), n, 'interior', .035) for n in ('doorF', 'doorR')]; A = cabins.cabin(S, CABIN, lined, -level); fine = -level
    q = np.array([(2.74, 1.005), (2.98, 1.030), (3.40, 1.040), (3.55, 1.085)]); A.append(cabins.swept(q, -.70, .70)); A[-1] = A[-1] if (A[-1]['N'][:, 1].mean() > 0) else back_of(A[-1])  # the shelf under the rear window, narrower towards the back as the car is
    A[-1]['P'][:, 2] *= np.interp(A[-1]['P'][:, 0], [3.20, 3.55], [1, .60 / .70])
    A.append(cabins.lump((.875, 1.045, -.02), (.014, .058, .200), .25, .12, *cabins.DIV[fine]['bit'], 'gloss'))  # the wide screen on the dashboard
    if not level: A += [dict(cabins.swept(np.array([(.9635, .868), (.9620, .856)]), -.78, .16), role='silver'), dict(cabins.swept(np.array([(.9600, .900), (.9628, .872)]), -.78, .16), role='gloss')]  # the long strip under the vents
    for s in (1, -1):  # from the floor up to the lining of the doors: else one looks out between the two
        q = np.array([(.795, .253), (.800, .385), (.885, .395)]); G = np.stack([np.c_[np.full(3, x), q[:, 1], q[:, 0] * s] for x in (.52, 2.58)], 1); A.append(sheet('interior', G, name='cabin', out=lambda P, s=s: np.tile([0, .4, -s], (len(P), 1))))
    return A
