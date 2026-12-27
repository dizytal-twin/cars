"""Behind the cab: ladder frame, axles, springs and what hangs on them, the bed with its three drop sides, lamps and guards. In the frame of the file (x left, y up, z forward), written with at(x): how far behind the front axle."""
import numpy as np
from blocks import both, box, filled, rod, slab
from bits import plate, tube
from skin import unit
from wheels import turned

MID = 1.35                                               # the middle of the car lies this far behind the front axle
at = lambda x: MID - x
FLOOR, TOPS, FOOT, INNER, OUT = .780, 1.135, .702, .815, .870     # the bed: its floor, the upper edge of the sides, their lower edge; half the width inside and outside
HEAD, TAIL = .975, 3.835                                 # the bed inside, front to back: 2.860
PIN = dict(L=(.873, .697), B=(3.893, .697))              # where the sides turn: outwards, height
# the sheet of a side as it is folded, from its foot up: outwards from the inner face, height. Two pressed grooves below, a hollow under the rail
SHEET = [(.040, FOOT), (.0535, FOOT + .004), (.0535, .741), (.0465, .7455), (.0465, .7525), (.0535, .757), (.0535, .790), (.0465, .7945), (.0465, .8015), (.0535, .806), (.0535, .850), (.0525, .900), (.0475, .945), (.0390, .985), (.0310, 1.020), (.0270, 1.050), (.0275, 1.062), (.0385, 1.067), (.0405, 1.075), (.0405, 1.100)]
CAP = [(.0405, 1.100), (.0455, 1.102), (.0455, 1.126), (.0400, TOPS), (.0040, TOPS), (0, 1.131), (0, 1.100)]
POST = [(.040, FOOT), (.0560, FOOT + .004), (.0560, .870), (.0480, .960), (.0430, 1.060), (.0430, 1.100)]


def led(role, Q, a, b, frame, k, closed=False, sharp=38, name='', piece='shell', caps=False, facing=1):
    """a folded sheet: a section led from a to b. frame(q, s): section places and how far along -> points. Bends of less than `sharp` degrees are round to the light"""
    Q = np.asarray(Q, float); m = len(Q); seg = [(i, (i + 1) % m) for i in range(m if closed else m - 1)]; n = np.array([unit(np.array([(Q[j] - Q[i])[1], -(Q[j] - Q[i])[0]])) for i, j in seg]) * facing; P, N, F = [], [], []; c = np.cos(np.radians(sharp)); link = lambda s, t: 0 <= t < len(seg) and n[s] @ n[t] > c
    for s, (i, j) in enumerate(seg):
        e = [(n[s] + n[t % len(seg)]) if (closed or 0 <= t < len(seg)) and n[s] @ n[t % len(seg)] > c else n[s] for t in (s - 1, s + 1)]; o = len(P) * 4; P.append(np.vstack([frame(Q[[i, j]], a), frame(Q[[j, i]], b)])); z = frame(np.zeros((1, 2)), a); N.append(np.array([frame(np.array([v]), a)[0] - z[0] for v in (e[0], e[1], e[1], e[0])])); F += [[o, o + 1, o + 2], [o, o + 2, o + 3]]
    P, N, F = np.concatenate(P), unit(np.concatenate(N)), np.array(F); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); F = np.where(((f * N[F].sum(1)).sum(1) < 0)[:, None], F[:, ::-1], F); out = [dict(role=role, P=P, N=N, F=F, name=name, piece=piece)]
    if caps:
        T = filled(Q if (Q[:, 0] * np.roll(Q[:, 1], -1) - Q[:, 1] * np.roll(Q[:, 0], -1)).sum() > 0 else Q[::-1]); q = Q if (Q[:, 0] * np.roll(Q[:, 1], -1) - Q[:, 1] * np.roll(Q[:, 0], -1)).sum() > 0 else Q[::-1]
        for s, o in ((a, b), (b, a)): V = frame(q, s); d = unit(V[0] - frame(q[:1], o)[0]); f = np.cross(V[T[0][1]] - V[T[0][0]], V[T[0][2]] - V[T[0][0]]); out.append(dict(role=role, P=V, N=np.tile(d, (len(V), 1)), F=T if f @ d > 0 else T[:, ::-1], name=name, piece=piece))
    return out


def gate(name, frame, a, b, k, hooks, hinges):
    """a drop side: outer sheet, a flat post at each end, the zinc cap and lining"""
    o = dict(name=name, piece=name); pick = {0: SHEET, 1: [SHEET[i] for i in (0, 1, 10, 13, 15, 17, 19)], 2: [SHEET[i] for i in (0, 1, 11, 15, 19)]}[k]; w = .046; A = []
    A += led('paint', pick, a + w, b - w, frame, k, **o); inner = [(0, 1.100), (0, FOOT), (.040, FOOT)]; A += led('zinc', inner[:2], a + w, b - w, frame, k, **o) + led('paint', inner[1:], a + w, b - w, frame, k, **o)
    A += led('zinc', CAP if k == 0 else [CAP[1], CAP[3], CAP[5], (0, 1.100)] if k == 1 else [CAP[1], (.0455, TOPS), (0, TOPS), (0, 1.1)], a + .004, b - .004, frame, k, caps=True, sharp=50, **o)
    for s, e in ((a, a + w), (b - w, b)): A += led('paint', POST + [(0, 1.100), (0, FOOT)] if k < 2 else [(.040, FOOT), (.056, .72), (.056, .87), (.043, 1.1), (0, 1.1), (0, FOOT)], s, e, frame, k, closed=True, caps=True, **o)
    if k == 0:
        for s in hooks: q = frame(np.array([(.030, 1.066), (.060, 1.060), (.062, 1.035), (.060, 1.005), (.034, .984)]), s); along = unit(frame(np.zeros((1, 2)), s + 1)[0] - frame(np.zeros((1, 2)), s)[0]); out_ = unit(frame(np.array([[1., 0]]), s)[0] - frame(np.zeros((1, 2)), s)[0]); A.append(dict(tube('paint', q, along, unit(np.cross(along, unit(np.gradient(q, axis=0)))), SHUT * .0062, SHUT * .0062, 1., 5), **o))
    if k == 0:
        for s in hinges: pin = np.array([[.058, .697]]); q = np.vstack([frame(pin, s - .055), frame(pin, s + .055)]); up = np.array([0, 1., 0]); d = unit(q[1] - q[0]); A.append(dict(tube('paint', q, up, np.cross(d, up), .0125, .0125, 1., (8, 4)[k]), **o)); A += [dict(ends_(q[i], d * (1 if i else -1), .0125, 8), **o) for i in (0, 1)] if k == 0 else []
    return A


def ends_(c, d, r, n, role='trim'):
    t = np.arange(n) * 2 * np.pi / n; u = np.array([0, 1., 0]) if abs(d[1]) < .5 else np.array([1., 0, 0]); v = np.cross(d, u); P = c + r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v); return dict(role=role, P=P, N=np.tile(d, (n, 1)), F=np.array([[0, i, i + 1] for i in range(1, n - 1)]))


def side(q, s): return np.stack([INNER + q[:, 0], q[:, 1], np.full(len(q), at(s))], 1)
def rear(q, s): return np.stack([np.full(len(q), s), q[:, 1], at(TAIL + q[:, 0])], 1)


SHUT = np.array([.002, 1, 1, 1, .002])   # a hook ends in a point inside the sheet it is welded to: no open end


def pipe(role, X, r, k, n=(8, 4, 3), name='', piece='shell'):
    """a round tube through a few places (x behind the front axle, y, z left)"""
    P = np.array([[z, y, at(x)] for x, y, z in X], float); d = unit(np.gradient(P, axis=0)); u = [unit(np.cross(d[0], [0, 1., 0] if abs(d[0, 1]) < .9 else [1., 0, 0]))]
    for e in d[1:]: u.append(unit(u[-1] - e * (u[-1] @ e)))   # carried along the tube, so it is not wrung
    u = np.array(u); return [dict(tube(role, P, u, np.cross(d, u), r, r, 1., n[k]), name=name, piece=piece)]


def block(role, x, y, z, k, corner=.012, edge=.006, name='', piece='shell', axis='x', **m): return box(role, (z[0], y[0], at(x[1])), (z[1], y[1], at(x[0])), 1 if role == 'under' else k, axis, corner=corner if role != 'under' and (k == 0 or k == 1 and corner >= .02) else 0, edge=edge if k == 0 else 0, name=name, piece=piece, **m)


def bed(k):
    A = []; g = lambda *a: gate(*a); L = [1.52, 1.957, 2.415, 2.869, 3.314, 3.754]
    left = gate('gate_l', side, HEAD + .012, TAIL + .010, k, [1.10] + L, [1.11, 1.64, 2.25, 2.70, 3.21, 3.735]); A += left
    if k == 0: # latches: a black lever on the front post, one on each end of the tail gate, the pins they close on
        A += pipe('trim', [(1.022, 1.075, .885), (1.030, 1.040, .893), (1.036, .985, .894), (1.030, .925, .888)], .0085, 0, (7, 5, 4), 'gate_l', 'gate_l') + block('paint', (1.004, 1.036), (1.040, 1.085), (.855, .884), 1, name='gate_l', piece='gate_l')
        A += pipe('trim', [(3.878, 1.062, .872), (3.880, 1.025, .884), (3.886, .975, .884), (3.880, .915, .878)], .0085, 0, (7, 5, 4), 'gate_b', 'gate_b') + block('paint', (3.866, 3.892), (1.030, 1.075), (.8125, .876), 1, name='gate_b', piece='gate_b')
    if k < 2: A += block('paint', (3.8480, 3.8885), (.712, .895), (.8195, .8740), k, corner=.006) # the fixed corner post, half as high as the sides
    # floor: a folded sheet with low ribs along it, its edge, the cross members
    if k == 0:
        z = [0]; ribs = [(0, 0)]; c = np.arange(.09, .80, .115); ribs = [(0, FLOOR)] + [p for x in c for p in ((x - .020, FLOOR), (x - .012, FLOOR + .006), (x + .012, FLOOR + .006), (x + .020, FLOOR))] + [(INNER - .0005, FLOOR)]
    else: ribs = [(0, FLOOR), (INNER - .0005, FLOOR)]
    A += led('zinc', ribs, HEAD, TAIL - .0005, lambda q, s: np.stack([q[:, 0], q[:, 1], np.full(len(q), at(s))], 1), k, facing=-1)
    A += led('under', [(0, .742), (INNER - .004, .742)], HEAD, TAIL - .003, lambda q, s: np.stack([q[:, 0], q[:, 1], np.full(len(q), at(s))], 1), k) + block('paint', (HEAD, TAIL - .002), (.705, .7795), (.7865, .8110), k, corner=.004, edge=.002) + block('paint', (TAIL - .036, TAIL - .0002), (.700, FLOOR + .0066), (0, .7860), k, corner=.004, edge=.002, ends=(False, True))
    if k < 1:
        for x in (1.20, 1.66, 2.10, 2.64, 3.16, 3.58): A += block('under', (x - .035, x + .035), (.655, .7425), (0, .786), 1, corner=.002, ends=(False, True))
    # the board behind the cab, its hoop and bars
    t = lambda y: float(np.interp(y, [1.13, 1.50], [.800, .752])); board = [(0, .706), (.800, .706), (.800, 1.13), (t(1.5), 1.500), (0, 1.500)]; A += slab('zinc', board, at(HEAD - .002), at(HEAD - .022), k, 'z', corner=.004, edge=.002) if False else slab('zinc', board, at(HEAD), at(HEAD - .020), k, 'z', corner=.003, edge=.0)
    if k < 2:
        for y in ((1.022, 1.212, 1.240, 1.292) if k == 0 else ()): A += slab('paint', [(0, y - .006), (t(y) - .012, y - .006), (t(y) - .012, y + .006), (0, y + .006)], at(HEAD + .006), at(HEAD), 1, 'z', corner=0, edge=.0, ends=(True, False))
        A += rod('paint', (.645, 1.128), .046, at(HEAD + .004), at(HEAD), k, 'z', n=(16, 8)[k], edge=.001, ends=(True, False)) + rod('dark', (.645, 1.128), .037, at(HEAD + .0065), at(HEAD), k, 'z', n=(16, 8)[k], edge=.001, ends=(True, False))
    h = [(.945, .640, .812), (.945, 1.00, .806), (.945, 1.40, .762), (.945, 1.72, .690), (.945, 1.86, .640), (.945, 1.925, .590), (.945, 1.947, .520), (.945, 1.950, 0)]; h = h if k < 2 else [h[i] for i in (0, 2, 5, 7)]; P = np.array([[z, y, at(x)] for x, y, z in h], float); d = unit(np.gradient(P, axis=0)); d[-1] = [-1, 0, 0]; A.append(dict(tube('paint', P, [0, 0, 1.], unit(np.cross(d, [0, 0, 1.])), .0225, .0200, .30, (10, 6, 4)[k]), name='', piece='shell'))
    A += block('paint', (.932, .958), (1.480, 1.935), (.3075, .3500), k, corner=.006)
    if k == 0: A += rod('trim', (.560, 1.947), .009, at(.972), at(.960), 0, 'z', n=8)
    # the bracket behind the cab: a white plate with a window in it
    if k < 2:
        o, w = [(.868, .447), (1.205, .447), (1.285, .520), (1.285, .632), (.868, .632)], [(1.004, .496), (1.186, .496), (1.226, .530), (1.226, .598), (.996, .598)]
        for lo, hi in ((.838, .866),): A += framed_([(at(x), y) for x, y in o], [(at(x), y) for x, y in w], lo, hi, k)
        A += block('paint', (.920, .970), (.620, .800), (.770, .836), 1) + block('under', (.90, .96), (.50, .56), (.35, .838), 1, ends=(False, True))
        if k == 0: A += rod('trim', (at(1.245), .476), .020, .866, .905, 0, 'x', n=10) + [q for x, y in ((.893, .470), (.930, .470), (.893, .605), (.930, .605)) for q in rod('dark', (at(x), y), .008, .866, .869, 1, 'x', n=5, ends=(False, True))]
    # lamps behind: a white box under each corner
    s = [(at(3.640), .698), (at(3.8745), .698), (at(3.8745), .505), (at(3.775), .505)]; A += slab('paint', s, .400 if k < 2 else .39, .838, k, 'x', corner=.012, edge=.006)
    st = lambda z0, z1, n: [(z, y) for z, y in stadium(z0, z1, .600, .0685, n)]
    n = (10, 5, 3)[k]; lamp = lambda role, q, lo, hi, **m: slab(role, q, at(3.8745 + hi), at(3.8745 + lo), 1, 'z', corner=0, edge=0, piece='lamp_RL', ends=(True, False), **m)
    A += lamp('band', st(.408, .786, n), 0, .012); inner = stadium(.420, .774, .600, .0565, n); cut_ = lambda a, b: clip(inner, a, b)
    A += lamp('turn', cut_(.668, .80), .012, .0165) + (lamp('reflector', cut_(.575, .664), .012, .0150) if k == 0 else []) + [q for q in rod('reverse', (.4745, .600), .0530, at(3.8745 + .0175), at(3.8745 + .012), k, 'z', n=(16, 8, 5)[k], piece='lamp_RL', ends=(True, False), edge=.001)]
    if k == 0: A += [q for y in (.578, .622) for q in lamp('band', [(.535, y - .006), (.664, y - .006), (.664, y + .006), (.535, y + .006)], .012, .0175)] + rod('trim', (.758, .528), .020, at(3.898), at(3.874), 0, 'z', n=10) + rod('trim', (at(3.835), .540), .020, .838, .872, 0, 'x', n=10)
    # guards over the wheels, flaps
    c, hw = np.array([2.640, .300]), .360; a = np.radians(np.linspace(-4, 184, (15, 9, 5)[k])); a = a[(a > np.radians(12))]; arc_ = np.stack([c[0] - hw * np.cos(a), c[1] + hw * np.sin(a) * 1.0], 1); arc_ = np.vstack([arc_, [3.020, .300]]); Z = (.600, .868); O = np.array([[z, y, at(x)] for z in Z for x, y in arc_]).reshape(2, -1, 3); N = np.stack([0 * arc_[:, 0], arc_[:, 1] - c[1], -(arc_[:, 0] - c[0])], 1); N = unit(N)
    from skin import strip
    A += [strip(O[0], O[1], N, N, 'trim', closed=False), strip(O[0] - N * .006, O[1] - N * .006, -N, -N, 'trim', closed=False)]
    e = O[1]; A.append(strip(e, e - N * (.030 if k < 2 else .02), np.tile([1., 0, 0], (len(e), 1)), np.tile([1., 0, 0], (len(e), 1)), 'trim', closed=False))
    if k < 2: A.append(strip(e - N * .030 - [.004, 0, 0], e - [.004, 0, 0], np.tile([-1., 0, 0], (len(e), 1)), np.tile([-1., 0, 0], (len(e), 1)), 'trim', closed=False))
    A += block('trim', (3.018, 3.030), (.165, .400), (.565, .862), k, corner=.004, edge=.002); A += block('trim', (.452, .464), (.190, .460), (.560, .790), k, corner=.004, edge=.002)
    # frame: two rails with a flange above and below, seen from outside
    r = lambda x0, x1: block('under', (x0, x1), (.520, .655), (.335, .385), k, corner=.004, edge=.0) + (block('under', (x0, x1), (.520, .530), (.385, .415), 1, corner=0, edge=0) + block('under', (x0, x1), (.645, .655), (.385, .415), 1, corner=0, edge=0) if k == 0 else []); A += r(.80, 3.79)
    if k < 2:
        spring = np.array([(2.02, .490), (2.30, .400), (2.64, .366), (2.98, .400), (3.27, .490)])
        for i, (cutx, dy) in enumerate(((0, 0), (.13, -.011), (.26, -.022)) if k == 0 else ((0, -.008),)): q = spring.copy(); q = q[1:-1] if i == 2 else q; q[0, 0] += cutx * .6; q[-1, 0] -= cutx * .6; q[:, 1] += dy; V = np.array([[.50, y, at(x)] for x, y in q]); A.append(dict(tube('under', V, [1., 0, 0], [0, 1., .001], .030, .0052 if k == 0 else .014, .2, 4), name='', piece='shell'))
        if k == 0: A += block('under', (2.00, 2.05), (.480, .560), (.380, .520), 1) + block('under', (3.24, 3.29), (.480, .560), (.380, .520), 1) + pipe('under', [(2.70, .60, .43), (2.66, .34, .50)], .024, k, (8, 5, 4)) + rod('steel', (at(2.64), .302), .115, .478, .490, k, 'x', n=(14, 8, 6)[k])
    # the hook and rope cleats under the edge of the bed
    if k == 0:
        for x in (1.384, 1.664, 1.969, 3.068, 3.615): A += pipe('paint', [(x, .700, .800), (x - .006, .672, .822), (x - .012, .640, .826), (x - .004, .626, .820)], SHUT[[0, 1, 2, 4]] * .0062, 0, (4, 4, 4))
    return A


def stadium(z0, z1, y, r, n): t = np.linspace(-np.pi / 2, np.pi / 2, n); return [(z1 - r + r * np.cos(v), y + r * np.sin(v)) for v in t] + [(z0 + r - r * np.cos(v), y - r * np.sin(v)) for v in t]


def clip(q, a, b):
    from shapely.geometry import Polygon, box as rect
    g = Polygon(q).intersection(rect(a, 0, b, 2)); return list(g.exterior.coords)[:-1]


def framed_(o, w, lo, hi, k):
    """a plate with a window in it"""
    from shapely.geometry import Polygon
    from shapely import make_valid, constrained_delaunay_triangles
    import shapely
    g = lambda q, r: np.array(Polygon(q).buffer(-r).buffer(r, quad_segs=3 if k == 0 else 1).simplify(.0008).exterior.coords)[:-1]; O, W = g(o, .014), g(w, .018); region = Polygon(O, [W]); T = [np.array(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(region).geoms]; A = []
    for x, s in ((hi, 1.), (lo, -1.)): V = np.concatenate([np.c_[np.full(3, x), t[:, 1], t[:, 0]] for t in T]); F = np.arange(len(V)).reshape(-1, 3); f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); F = np.where((f[:, 0] * s < 0)[:, None], F[:, ::-1], F); A.append(dict(role='paint', P=V, N=np.tile([s, 0, 0], (len(V), 1)), F=F, name='', piece='shell'))
    fr = lambda q, s: np.stack([np.full(len(q), s), q[:, 1], q[:, 0]], 1)
    for q, sign in ((O, 1), (W, -1)): ccw = (q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)).sum() > 0; A += led('paint', q, lo, hi, fr, k, closed=True, facing=sign * (1 if ccw else -1))
    return A


def single(k):
    """what stands once, in the middle or on one side"""
    A = [dict(p, P=np.stack([p['P'][:, 2], p['P'][:, 1], at(p['P'][:, 0])], 1), N=np.stack([p['N'][:, 2], p['N'][:, 1], -p['N'][:, 0]], 1), piece='bumper_R', name='') for p in plate((3.872, .590), False, deep=.030)]
    A += block('paint', (.932, .958), (1.480, 1.935), (-.0205, .0220), k, corner=.006)   # the middle bar of the hoop
    A += gate('gate_b', rear, -.8135, .8135, k, (-.60, -.20, .20, .60), (-.72, -.24, .24, .72))
    A += block('trim', (3.800, 3.835), (.530, .690), (-.398, .398), k, corner=.006, edge=.003); A += pipe('trim', [(3.74, .56, .215), (3.80, .47, .220), (3.835, .400, .195), (3.845, .388, .12), (3.845, .388, -.12), (3.835, .400, -.195), (3.80, .47, -.220), (3.74, .56, -.215)], .0135, k) if k < 2 else []
    if k < 2:
        A += rod('under', (at(2.64), .302), .048, -.50, .50, k, 'x', n=(12, 7, 6)[k]) + [ball('under', (2.62, .305, 0), (.150, .135, .120), k)] + pipe('under', [(.75, .455, 0), (1.60, .425, 0), (2.50, .325, 0)], .040, k)
        for x in (1.05, 1.85, 3.36, 3.74)[:4 if k == 0 else 0]: A += block('under', (x - .03, x + .03), (.530, .645), (-.34, .34), 1, corner=.002)
        A += block('trim', (1.33, 1.97), (.345, .625), (-.800, -.440), k, corner=.050, edge=.014) + block('trim', (1.42, 1.72), (.390, .640), (.560, .800), k, corner=.016, edge=.008) + block('trim', (3.070, 3.440), (.385, .650), (.520, .828), k, corner=.012, edge=.006)
        if k == 0: A += block('trim', (3.105, 3.405), (.425, .610), (.8275, .8325), 0, corner=.02, edge=.002, ends=(False, True)) + block('steel', (1.50, 1.54), (.342, .628), (-.803, -.437), 1, corner=.052) + block('steel', (1.76, 1.80), (.342, .628), (-.803, -.437), 1, corner=.052) + rod('trim', (at(1.42), .560), .034, -.815, -.800, 0, 'x', n=12)
        A += rod('trim', (.14, at(1.55)) if False else (.10, .470), .078, at(1.72), at(1.22), k, 'z', n=(14, 8, 6)[k]) if False else rod('steel', (.20, .480), .080, at(1.80), at(1.28), k, 'z', n=(14, 8, 6)[k])
        A += pipe('steel', [(.70, .50, .20), (1.30, .48, .20)], .024, k) + pipe('steel', [(1.78, .48, .20), (2.20, .47, .16), (2.45, .56, -.10), (2.95, .56, -.36), (3.45, .47, -.66), (3.868, .455, -.680)], .024, k) + [dict(ends_(np.array([-.680, .455, at(3.862)]), np.array([0, 0, -1.]), .0235, 10, 'dark'), name='', piece='shell')]
        A += pipe('trim', [(.90, .60, .60), (1.35, .48, .62), (1.75, .47, .66), (1.99, .56, .66), (2.06, .66, .60)], .036, k)
        c = at(3.39); y = .425; T = turned('tyre', [-.070, -.075, -.066, -.045, 0, .045, .066, .075, .070], [.170, .235, .285, .300, .302, .300, .285, .235, .170], (18, 8)[k], lambda q: q * [.6, 1, 1], 'spare'); D = turned('steel', [-.030, -.050, -.030, -.030], [.170, .150, .110, .0002], (14, 6)[k], lambda q: np.array([-1., 0, 0]), 'spare'); sw = lambda V: np.stack([V[:, 1], V[:, 0], -V[:, 2] * -1], 1) * [1, 1, -1]
        for q in (T, D): P, N = sw(q['P']) + [0, y, c], sw(q['N']); f = np.cross(P[q['F'][:, 1]] - P[q['F'][:, 0]], P[q['F'][:, 2]] - P[q['F'][:, 0]]); F = np.where(((f * N[q['F'][:, 0]]).sum(1) < 0)[:, None], q['F'][:, ::-1], q['F']); A.append(dict(role=q['role'], P=P, N=N, F=F, name='', piece='shell'))
    else: A += block('under', (1.0, 3.7), (.42, .66), (-.33, .33), 2) + block('trim', (1.33, 1.97), (.345, .625), (-.800, -.440), 2) + block('trim', (3.07, 3.44), (.385, .65), (.52, .828), 2)
    # under the cab: a tray, the engine between the wheels
    A += block('under', (-1.02, -.74), (.375, .395), (-.62, .62), k, corner=.01, edge=0) + block('under', (-.74, -.40), (.375, .395), (-.775, .775), k, corner=.01, edge=0) + block('under', (-.43, .36), (.330, .735), (-.40, .40), k, corner=.01, edge=0) + block('under', (.352, .800), (.440, .735), (-.745, .745), k, corner=.01, edge=0) + block('under', (-.985, -.43), (.395, .735), (-.66, .66), k, corner=.01, edge=0); return A


def ball(role, c, h, k):
    from cabin import lump
    p = lump((0, 0, 0), h, .8, 0, *((12, 7), (7, 4))[k], role); return dict(p, P=np.stack([p['P'][:, 2] + c[2], p['P'][:, 1] + c[1], at(p['P'][:, 0] + c[0])], 1), N=np.stack([p['N'][:, 2], p['N'][:, 1], -p['N'][:, 0]], 1), name='', piece='shell')


def wheel(k, radius, width, rim, twin=False):
    """a pressed steel wheel: rim, dished disc with slots round it, a cap over the hub"""
    n, w = (24, 15, 9)[k], width / 2; each = .148 if twin else width; h = each / 2; A = []; round_ = lambda q: q * [0, 1, 1]
    for c in ([w - h, -w + h] if twin and k < 2 else [0.]):
        h_ = h if k < 2 else w; out = [(h_ - .012, rim - .002), (h_ - .004, rim + .008), (h_ + .001, rim + .45 * (radius - rim)), (h_ - .004, radius - .034), (h_ - .013, radius - .012), (h_ - .028, radius - .002)]; mid = [(.009, radius), (.006, radius - .007)] if k == 0 and not twin else []; far = k == 0 and c < 0; half = (out[:1] + out[2:] + mid) if k == 0 and not far else [out[i] for i in ((0, 3, 5) if k == 0 or k == 1 and c >= 0 else (0, 5))]; sec = [(c + x, y) for x, y in half] + [(c - x, y) for x, y in (half if k or twin else out[:1] + out[3:5] + mid)[::-1]]; A.append(turned('tyre', *np.array(sec).T, n, lambda q, c=c: round_(q) + (q - [c, 0, 0]) * [.5, 0, 0], 'tyre'))
    s = rim / .1935; d = .022 if twin else 0; f = lambda S: np.array([(w - a - (d if r < .19 else 0), r * s) for a, r in S]).T; o = lambda q: np.array([1., 0, 0]) - round_(q) * .3
    lip = [(.0115, .1920), (.014, .1890), (.036, .1850), (.050, .1740)]; disc = [(.050, .1740), (.036, .1660), (.030, .1540), (.031, .1300), (.044, .1040), (.030, .0860), (.019, .0600), (.011, .0002)]
    A += [turned('wheel', *f(lip if k == 0 else [lip[0], lip[-1]] if k == 1 else [lip[0], (.032, .150)]), n, lambda q: np.array([1., 0, 0]) - round_(q) * 12, 'rim'), turned('wheel', *f(disc if k == 0 else [disc[i] for i in (0, 2, 4, 7)] if k == 1 else [(.032, .150), disc[-1]]), n, lambda q: np.array([1., 0, 0]), 'disc')]
    if k < 2:
        for i in range(10): t = i * 2 * np.pi / 10; a = np.arange(6 if k == 0 else 4) * 2 * np.pi / (6 if k == 0 else 4) + (.78 if k else 0); u, r = .021 * np.cos(a), .1430 + .0085 * np.sin(a); P = np.stack([np.full(len(a), w - .0285 - d), r * s * np.cos(t) - u * s * np.sin(t), r * s * np.sin(t) + u * s * np.cos(t)], 1); F = np.array([[0, j, j + 1] for j in range(1, len(a) - 1)]); g = np.cross(P[1] - P[0], P[2] - P[0]); A.append(dict(role='dark', P=P, N=np.tile([1., 0, 0], (len(a), 1)), F=F if g[0] > 0 else F[:, ::-1], name='slot'))
        A.append(turned('liner', [-w + .02, -w + .02], [rim, .0002], n, lambda q: np.array([-1., 0, 0]), 'inner'))
    if twin and k == 0: A.append(turned('liner', [-w + .021, -w + .021], [rim, .0002], 12, lambda q: np.array([1., 0, 0]), 'inner'))
    return A
