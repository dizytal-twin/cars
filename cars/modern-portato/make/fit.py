"""What is set into the cab and hung on it: lamps, the black mouth of the bumper, mirrors, wipers, grip, wheel houses, and what is seen through the windows. Frame of the measuring (x back, y up, z left)."""
import numpy as np
import bits
import cabin
import cab
from cab import CAB, LOW, LEVEL, arc, near_arch
from skin import BACK, CORNER, FRONT, SIDE, TOP, ccw, fold, moved, ring_of, sheet, strip, unit
from wheels import sheet as grid

SEATS = [dict(name='driver', side='left', door='FL', hip=(.10, 1.075, .40), floor=.76, feet=((-.52, .86, .50), (-.52, .86, .30))), dict(name='passenger', side='right', door='FR', hip=(.10, 1.075, -.40), floor=.76, feet=((-.52, .86, -.30), (-.52, .86, -.50)))]
WHEEL = (-.400, 1.200, .40, .195, .72)                   # middle of the steering wheel, its radius, how it lies (a lorry's lies flatter than a car's)
HINGE, GRIP = (-.700, .80, .795), (.372, 1.086)


def bowl(skin, z, y, r, deep, edge, role, k, piece, n=None):
    """a round reflector in a lamp: its rim lies `edge` below the skin, its middle `deep` further in"""
    n = n or (20, 9, 6)[k]; t = np.arange(n) * 2 * np.pi / n; S = np.array([1, .8, .5, .001] if k == 0 else [1, .001]); G = []
    for s in S: P = skin.on(FRONT, np.stack([z + r * s * np.cos(t), y + r * s * np.sin(t)], 1)); G.append(P - unit(skin.normal(P)) * (edge + deep * (1 - s * s)))
    return [dict(grid(role, np.stack(G, 1), True, '', lambda P: np.tile([-1., 0, .35], (len(P), 1))), piece=piece)]


def brick(c, h, role, **m):
    P, N, F = [], [], []
    for a in range(3):
        for s in (-1, 1): u, v = np.eye(3)[(a + 1) % 3], np.eye(3)[(a + 2) % 3]; n = np.eye(3)[a] * s; o = len(P); P += [n + x * u + y * v for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; N += [n] * 4; F += [[o, o + 1, o + 2], [o, o + 2, o + 3]] if s > 0 else [[o, o + 2, o + 1], [o, o + 3, o + 2]]
    return dict(role=role, P=np.array(P) * h + c, N=np.array(N, float), F=np.array(F), **m)


def spot(skin, look, q, sink, role, k, piece='shell', name='', **more): return sheet(skin, look, skin.on(look, np.asarray(q, float)), role=role, sink=sink, piece=piece, name=name, **{**dict(sag=(.002, .006, .02)[k], turn=(.2, .5, 9)[k], least=.03), **more})


def lamps(k, L):
    A = []; p = 'lamp_FL'; ring = ccw(FRONT, ring_of(L['lamp corner'], L['lamp hood'], L['lamp in'], L['lamp low'], L['lamp out'])); v = LEVEL[k]
    if k == 2: return spot(CAB, FRONT, [(.55, .905), (.60, .962), (.655, 1.006), (.73, 1.03), (.78, .95), (.79, .905)], -.002, 'turn', 2, p) + sheet(CAB, FRONT, ring, role='trim', piece=p, sag=.02, turn=9, least=.1) + bowl(CAB, .655, .80, .090, 0, -.003, 'low', 2, p) + bowl(CAB, .548, .728, .030, 0, -.004, 'day', 2, p, 4)
    inner = ring; N = CAB.normal(inner); A += sheet(CAB, FRONT, inner, role='clear', piece=p, sag=v['sag'], turn=.25, least=.04); A += fold(inner, N, FRONT, .045, 'trim', '', p); A[-1]['N'] = -A[-1]['N']; A[-1]['F'] = A[-1]['F'][:, ::-1]
    A += sheet(CAB, FRONT, inner, role='trim', sink=.044, piece=p, sag=.004, turn=.4, least=.06)
    A += spot(CAB, FRONT, arc([(.558, .900), (.605, .957), (.655, .999), (.727, 1.023), (.768, .972), (.782, .900)], [.004, .02, .03, .02, .03, .006]) if k == 0 else [(.56, .902), (.605, .957), (.655, .999), (.727, 1.023), (.768, .972), (.782, .902)], .016, 'turn', k, p)
    A += bowl(CAB, .655, .800, .093, .020, .018, 'low', k, p) + bowl(CAB, .655, .800, .030, .004, .020, 'high', k, p, 10 if k == 0 else 5) + bowl(CAB, .548, .729, .034, .010, .014, 'day', k, p, 12 if k == 0 else 6)
    if k == 0: t = np.arange(24) * 2 * np.pi / 24; ring_ = [(lambda P: P - CAB.normal(P) * s)(CAB.on(FRONT, np.stack([.655 + r * np.cos(t), .800 + r * np.sin(t)], 1))) for r, s in ((.099, .024), (.097, .015), (.093, .018))]; A.append(dict(grid('silver', np.stack(ring_, 1), True, '', lambda P: np.tile([-1., 0, .4], (len(P), 1))), piece=p))
    return A


def mouth(k, L):
    """the black mouth of the bumper: a frame round the fog lamp, bars across the middle"""
    p = 'bumper_F'; b = dict(piece=p); half = ring_of(L['mouth top'], L['mouth end'], L['mouth low'][::-1], LOW.line(FRONT, [(0, .402), (0, .545)], straight=True)); half = ccw(FRONT, half)
    if k == 2: return sheet(LOW, FRONT, half, role='trim', sag=.03, turn=9, least=.2, **b)
    A = sheet(LOW, FRONT, half, role='trim', sink=.030, sag=.005, turn=.3, least=.05, **b); N = LOW.normal(half); f = fold(half, N, FRONT, .032, 'trim', '', p, ~(np.abs(half[:, 2]) < 1e-6) | ~(np.abs(np.roll(half, -1, 0)[:, 2]) < 1e-6)); f[0]['N'], f[0]['F'] = -f[0]['N'], f[0]['F'][:, ::-1]; A += f
    A += spot(LOW, FRONT, arc([(.505, .468), (.692, .497), (.708, .570), (.562, .551)], [.012, .014, .014, .012], 4) if k == 0 else [(.505, .468), (.692, .497), (.708, .570), (.562, .551)], .010, 'clear', k, p) + spot(LOW, FRONT, [(.515, .474), (.686, .501), (.700, .564), (.565, .546)], .016, 'silver', k, p)
    A += spot(LOW, FRONT, [(0, .412), (.40, .412), (.44, .422), (.45, .535), (0, .535)], .019 if k else .0245, 'dark', k, p)
    for y in ((.437, .470, .503) if k == 0 else (.455, .50)):
        for r, a, c, u, w in (('gloss', .008, -.008, .010, .012), ('trim', .008, .012, .010, .026), ('trim', -.008, -.012, .012, .026)): z = np.linspace(0, .43, 5 if k == 0 else 3); G = [(lambda P: P - LOW.normal(P) * s)(LOW.on(FRONT, np.stack([z, np.full(len(z), y + d)], 1))) for d, s in ((a, u), (c, w))]; A.append(dict(grid(r, np.stack(G, 1), out=lambda P, r=r, a=a: np.tile([-1., 0, 0] if r == 'gloss' else [0, np.sign(a), 0], (len(P), 1))), piece=p)); end = [*(end if r != 'gloss' else []), G[0][-1], G[1][-1]]
        if k == 0: q = np.array([end[0], end[1], end[3], end[5]]); f = np.array([[0, 1, 2], [1, 2, 3]]); n = np.cross(q[f[:, 1]] - q[f[:, 0]], q[f[:, 2]] - q[f[:, 0]]); A.append(dict(role='trim', P=q, N=np.tile([0, 0, 1.], (4, 1)), F=np.where((n[:, 2] < 0)[:, None], f[:, ::-1], f), piece=p))
    return A


def door(k, L):
    A = []; d = dict(name='door_FL', piece='door_FL')
    # the grip: a black half round plate in its bowl, a slot behind it
    t = np.linspace(np.pi / 2, 3 * np.pi / 2, (11, 6, 4)[k]); q = np.stack([.393 + .070 * np.cos(t), 1.086 + .076 * np.sin(t)], 1); A += spot(CAB, SIDE, q, -.006, 'trim', k, **d)
    if k == 0: R = ccw(SIDE, CAB.on(SIDE, q)); A += fold(R + CAB.normal(R) * .006, CAB.normal(R), SIDE, .014, 'trim', **d)
    # the lamp on the side
    t = np.arange((14, 8, 5)[k]) * 2 * np.pi / (14, 8, 5)[k]; c = lambda v, e: np.sign(v) * np.abs(v) ** e; q = np.stack([-.612 + .047 * c(np.cos(t), .7), .962 + .020 * c(np.sin(t), .8)], 1); A += spot(CAB, SIDE, q, -.007, 'turn', k, **d)
    if k == 0: R = ccw(SIDE, CAB.on(SIDE, q)); A += fold(R + CAB.normal(R) * .007, CAB.normal(R), SIDE, .009, 'turn', **d)
    # the mirror on its leg
    m = dict(name='door_FL', piece='mirror_L'); n, h = ((14, 8), (7, 4), (6, 3))[k]; lump = lambda c, half, p, lean, n, h, role='trim': dict(cabin.lump(c, half, p, lean, n, h, role), **m)
    A.append(lump((-.500, 1.358, .905), (.046, .144, .070), .42, .06, n, h) if k < 2 else brick(np.array([-.500, 1.358, .905]), (.036, .136, .064), 'trim', **m))
    if k < 2: A += [lump((-.548, 1.222, .862), (.036, .022, .062), .6, 0, *(((10, 6), (6, 4))[k])), lump((-.555, 1.215, .818), (.052, .044, .020), .6, 0, *(((10, 6), (6, 4))[k]))]; g = arc([(1.248, .858), (1.248, .952), (1.468, .952), (1.468, .858)], .022, 4)[:, ::-1]; X = -.4525 + .055 * (g[:, 1] - 1.358); P = np.stack([X + .0005, g[:, 1], g[:, 0]], 1); F = np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]); N = np.tile([1., -.055, 0], (len(P), 1)); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); F = F if f[0, 0] > 0 else F[:, ::-1]; A += [dict(role='mirror', P=P, N=unit(N), F=F, **m)] + [dict(role='trim', P=P - [.003, 0, 0], N=-unit(N), F=F[:, ::-1], **m)] * (k == 0)
    return A


def lower(k):
    """the vents behind the wheel"""
    return [q for x in cab.VENTS for q in spot(CAB, SIDE, [(x - .010, .524), (x - .001, .524), (x + .010, .600), (x + .001, .600)], -.0025, 'dark', 1, sag=.02, turn=9, least=.2)] if k == 0 else []


def house(k, L):
    """the wheel house: from the lip of the opening inwards"""
    E = np.vstack([L['arch door'], L['arch mid'][1:], L['arch low'][1:]]); E = E[::(1, 2, 3)[k]] if len(E) > 12 else E; a = E - [0, 0, .002]; N = np.stack([-.03 - E[:, 0], .30 - E[:, 1], 0 * E[:, 0]], 1); b = a.copy(); b[:, 2] = .40; out = [strip(a, b, unit(N), unit(N), 'liner', closed=False)]; out += [strip(a - unit(N) * .004, b - unit(N) * .004, -unit(N), -unit(N), 'under', closed=False)] if k < 2 else []
    if k == 0: c = a - unit(N) * .0035 - [0, 0, .003]; lip = a + unit(N) * .008 - [0, 0, .030]; out.append(strip(c, lip, unit(N), unit(N), 'trim', closed=False))
    return out


def lining(k, L):
    """what the panels look like from within"""
    if k > 1: return []
    o = dict(sag=(.015, .09)[k], turn=(.5, 2)[k], least=(.12, .5)[k], back=True); hole = ring_of(L['window top'], L['window back'], L['belt'], L['triangle'][::-1]); A = []; slim = lambda R: R[::(3, 2)[k]] if len(R) > 24 else R
    from shapely.geometry import Polygon
    rim = Polygon(SIDE.flat(ring_of(L['door front'], L['door front low'], L['door foot'], L['arch door'], L['door back'], L['door corner'], L['door top']))).buffer(-.003).simplify((.0015, .008)[k]); A += sheet(CAB, SIDE, CAB.on(SIDE, np.array(rim.exterior.coords)[:-1]), holes=[hole], role='interior', sink=.030, name='door_FL', piece='door_FL', **o)
    A += sheet(CAB, SIDE, CAB.on(SIDE, [(.412, .640), (.790, .640), (.800, 1.2), (.785, 1.60), (.750, 1.846), (.421, 1.846)]), holes=[L['quarter']], role='lining', sink=.028, name='cabin', **o)
    even = lambda Q, n=(14, 6)[k]: np.stack([np.interp(np.linspace(0, 1, n), np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))] / np.linalg.norm(np.diff(Q, axis=0), axis=1).sum(), Q[:, i]) for i in range(3)], 1); q = CAB.snap(even(np.vstack([L['glass side'], L['roof side'][1:]]))); w = CAB.snap(even(np.vstack([L['door top'][::-1], [L['quarter'][0], L['roof side'][-1] - [.02, .03, 0]]]))); m, n = CAB.normal(q), CAB.normal(w); A.append(strip(q - m * .030, w - n * .030, -m, -n, 'lining', 'cabin', 'shell', False))
    q = np.vstack([L['glass low'], L['glass corner'][1:]]); m = CAB.normal(q); q = q - m * .030; w = np.stack([np.full(len(q), -.735), np.full(len(q), 1.196), q[:, 2] * .98], 1); up = np.tile([0, 1., 0], (len(q), 1)); A.append(strip(q, w, up, up, 'interior', 'cabin', 'shell', False))   # the shelf under the windscreen
    A += sheet(CAB, TOP, ring_of(L['glass top'], L['mid roof'], L['roof back'][::-1], L['roof side'][::-1]), role='lining', sink=.028, name='cabin', **o); w = L['back window']; A += sheet(CAB, BACK, ring_of(L['roof back'], L['mid back high'], w, L['mid back low'], L['back foot'], L['post low'][::-1], L['post'][::-1]), role='interior', sink=.028, name='cabin', **o); return A


def whole(k):
    """what is not the same on both sides, and the inside"""
    A = []; low = lambda z: 1.2065 + .0165 * np.minimum(np.abs(z) / .69, 1.2) ** 2.4
    def at(z, d): z, d = np.atleast_1d(z), np.atleast_1d(d); P = CAB.on(FRONT, np.stack([z, low(z) + d], 1)); return P, CAB.normal(P)
    if k < 2:
        for pivot, mid, ends in ((.545, .035, (-.215, .285)), (.050, -.485, (-.690, -.285))): A += [dict(q, piece='shell') for q in bits.wiper(at, [(pivot, -.050), (pivot - .10, -.022), (mid + .03, .050)], [(ends[0], .044), (mid, .050), (ends[1], .036)], fine=1 - k)] + [dict(cabin.lump(at(pivot, -.050)[0][0] + [-.004, .006, 0], (.020, .018, .020), .6, 0, 8, 5, 'trim'), name='', piece='shell')] * (k == 0)
        # the round mirror over the right front corner, by which the driver sees what stands before the nose
        c = np.array([-.985, 1.330, -.800]); foot = np.array([-.745, 1.262, -.772]); arm = np.array([foot, foot + [-.011, .009, -.001], foot + [-.055, .045, -.004], foot + [-.13, .085, -.012], c + [.018, .007, .002], c]); r = .0075 * np.array([.002, 1, 1, 1, 1, .002]); A.append(dict(bits.tube('trim', arm, [0, .3, 1.], [0, 1, -.3], r, r, 1., (6, 3)[k]), piece='shell')); A.append(dict(cabin.lump(foot, (.030, .038, .014), .6, 0, (8, 5)[k], (5, 3)[k], 'trim'), name='', piece='shell')); A.append(dict(cabin.lump(c, (.030, .078, .078), .95, -.35, (14, 7)[k], (7, 4)[k], 'trim'), name='', piece='shell'))
        t = np.arange((18, 10)[k]) * 2 * np.pi / (18, 10)[k]; r = np.stack([.0125 + 0 * t, .060 * np.cos(t), .060 * np.sin(t)], 1); lean = np.array([[np.cos(.35), -np.sin(.35), 0], [np.sin(.35), np.cos(.35), 0], [0, 0, 1]]); d = lean @ [1., 0, 0]; P = c + (r + [.0075, 0, 0]) @ lean.T; P = np.vstack([P, P.mean(0) + d * .0165]); m = len(t); F = np.array([[i, (i + 1) % m, m] for i in range(m)]); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); A.append(dict(role='mirror', P=P, N=np.tile(d, (m + 1, 1)), F=F if (f[0] @ d) > 0 else F[:, ::-1], name='', piece='shell'))
    A += [dict(q, piece=q.get('piece') or 'bumper_F') for q in bits.plate((-1.200, .612), True, deep=.030)]
    if k == 2: A.append(brick(np.array([.12, 1.02, 0]), (.62, .30, .72), 'interior', name='', piece='shell'))   # something dark behind the panes
    if k < 2:
        n = (0, -1)[k]; seat = lambda x, z, w: cabin.seat(x, SEATS[0]['hip'][1] - .03, z, w, n); I = seat(.10, .40, .235) + seat(.10, -.27, .225 if k == 0 else .40)[:3] + (seat(.10, -.565, .13)[:2] if k == 0 else [])
        I.append(cabin.swept([(-.74, .90), (-.755, 1.13), (-.755, 1.180), (-.72, 1.200), (-.600, 1.165), (-.565, 1.09), (-.585, .96), (-.68, .90)], -.725, .725)); I += [*([cabin.lump((-.640, 1.205, .40), (.10, .040, .17), .5, 0, 8, 4)] if k == 0 else []), cabin.lump((-.572, 1.05, 0), (.03, .12, .17), .4, .10, 6, 4, 'gloss')]
        I += cabin.ring(WHEEL[:3], WHEEL[3], WHEEL[4], *((.0150, 18, 5), (.015, 10, 3))[k], n) + [dict(bits.tube('trim', np.array([[-.40, 1.19, .40], [-.62, 1.0, .40]]), [0, 0, 1.], [.65, .75, 0], .035, .035, 1., 6), name='cabin')]
        for x, y, z, a, b, c in ((-.16, .765, 0, .84, .020, .745), (.20, .870, 0, .42, .110, .70)): I.append(cabin.lump((x, y, z), (a, b, c), .10, 0, 12 if k == 0 else 6, 5 if k == 0 else 3))
        I = I if k == 0 else [q for q in I if q['role'] != 'gloss']; A += [dict(q, piece='shell') for q in I]
    return A
