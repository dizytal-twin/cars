"""What is set into the skin and hung on it: lamps, the mouth of the bumper, grips, rail, mirrors, wipers, wheel houses, the underside, and what is seen through the windows and the open doors. Frame of the measuring (x back, y up, z left)."""
import numpy as np
import bits
import cabin
import walls
import panels
from panels import BODY, CAP, FACE, HIND, LEVEL, LID, LOW, STERN, arc, chain, ring
from skin import BACK, CORNER, FRONT, SIDE, TOP, ccw, fold, ring_of, sheet, strip, unit
from wheels import sheet as grid, turned

SEATS = [dict(name='driver', side='left', door='FL', hip=(.225, .905, .335), floor=.615, feet=((-.36, .70, .42), (-.36, .70, .25))), dict(name='passenger', side='right', door='FR', hip=(.225, .905, -.335), floor=.615, feet=((-.36, .70, -.25), (-.36, .70, -.42)))]
WHEEL = (-.215, 1.115, .335, .185, .82)                  # middle of the steering wheel, its radius, how flat it lies: one sits over the axle
HINGE, GRIP, LIFT = (-.555, .85, .640), (.290, .998), (2.462, .700)
FLOOR = .600


def dense(q, step):
    """a closed outline with places all along it: a long edge laid on a round corner would cut through it"""
    q = np.asarray(q, float); return np.concatenate([a + (b - a) * np.linspace(0, 1, max(1, int(np.ceil(np.linalg.norm(b - a) / step))) + 1)[:-1, None] for a, b in zip(q, np.roll(q, -1, 0))])


def spot(skin, look, q, sink, role, k, piece='shell', name='', step=None, **more): return sheet(skin, look, skin.on(look, dense(q, step or (.030, .07, .3)[k])), role=role, sink=sink, piece=piece, name=name, **{**dict(sag=(.002, .006, .02)[k], turn=(.2, .5, 9)[k], least=.03), **more})


def rim(skin, look, q, up, deep, role, piece='shell', name='', inward=False):
    """the wall round a spot: from `up` over the skin, `deep` down. inward: the wall of a hollow, seen from within"""
    R = ccw(look, skin.on(look, dense(q, .030))); N = skin.normal(R); f = fold(R + N * up, N, look, deep, role, name, piece); return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in f] if inward else f


def bowl(skin, look, a, b, r, deep, edge, role, k, piece, n=None, way=(-1., 0, .3), name=''):
    """a round reflector: its rim lies `edge` below the skin, its middle `deep` further in"""
    n = n or (20, 9, 6)[k]; t = np.arange(n) * 2 * np.pi / n; S = np.array([1, .8, .5, .001] if k == 0 else [1, .001]); rx, ry = r if np.ndim(r) else (r, r); G = []
    for s in S: P = skin.on(look, np.stack([a + rx * s * np.cos(t), b + ry * s * np.sin(t)], 1)); G.append(P - unit(skin.normal(P)) * (edge + deep * (1 - s * s)))
    return [dict(grid(role, np.stack(G, 1), True, name, lambda P: np.tile(way, (len(P), 1))), piece=piece)]


def brick(lo, hi, role, **m):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); c, h = (lo + hi) / 2, (hi - lo) / 2; P, N, F = [], [], []
    for a in range(3):
        for s in (-1, 1): u, v = np.eye(3)[(a + 1) % 3], np.eye(3)[(a + 2) % 3]; n = np.eye(3)[a] * s; o = len(P); P += [n + x * u + y * v for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; N += [n] * 4; F += [[o, o + 1, o + 2], [o, o + 2, o + 3]] if s > 0 else [[o, o + 2, o + 1], [o, o + 3, o + 2]]
    return dict(role=role, P=np.array(P) * h + c, N=np.array(N, float), F=np.array(F), **{**dict(name='', piece='shell'), **m})


def place(look, z, y): return look.flat(BODY.on(FRONT, [(z, y)]))[0]


def headlamp(k, L):
    """one clear glass, round at its inner end; behind it the low beam outside and the high beam inside"""
    p = 'lamp_FL'; R = ccw(FACE, L['lamp']); v = LEVEL[k]; o = dict(piece=p); A = []; (a0, b0), (a1, b1), (a3, b3) = (place(FACE, z, y) for z, y in ((.482, .8185), (.350, .8185), (.588, .782)))
    if k == 2: return sheet(BODY, FACE, R, role='bright', sag=.02, turn=9, least=.1, **o) + bowl(BODY, FACE, a0, b0, (.070, .055), 0, -.004, 'low', 2, p) + bowl(BODY, FACE, a1, b1, .038, 0, -.004, 'high', 2, p) + bowl(BODY, FACE, a3, b3, .016, 0, -.004, 'day', 2, p)
    A += sheet(BODY, FACE, R, role='clear', sag=v['sag'], turn=.25, least=.05, **o); N = BODY.normal(R); f = fold(R, N, FACE, .036, 'silver', '', p); A += [dict(q, N=-q['N'], F=q['F'][:, ::-1]) for q in f]
    A += sheet(BODY, FACE, R, role='bright', sink=.034, sag=.004, turn=.4, least=.06, **o); A += bowl(BODY, FACE, a0, b0, (.074, .053), .010, .022, 'low', k, p) + bowl(BODY, FACE, a1, b1, .044, .010, .022, 'high', k, p, 16 if k == 0 else 6) + bowl(BODY, FACE, a3, b3, .013, .002, .028, 'day', k, p, (10, 4)[k])   # the small side lamp, in the outer corner
    if k == 0:
        for (a, b), rx, ry, n in (((a0, b0), .074, .053, 20), ((a1, b1), .044, .044, 16)): t = np.arange(n) * 2 * np.pi / n; G = [(lambda P, s=s: P - BODY.normal(P) * s)(BODY.on(FACE, np.stack([a + (rx + g) * np.cos(t), b + (ry + g) * np.sin(t)], 1))) for g, s in ((.012, .0335), (0, .022))]; A.append(dict(grid('bright', np.stack(G, 1), True, '', lambda P: np.tile([-1., 0, .4], (len(P), 1))), piece=p))
    return A


def tail(k, L):
    """the red corner lamp: a round red one above, below it an upright capsule with the turn and the reversing lamp"""
    p = 'lamp_RL'; R = ring(L, 'tail out', 'tail low', '-tail in', '-tail top'); R = R if len(R) > 3 else R; o = dict(piece=p); w = lambda x, y: HIND.flat(BODY.on(HIND, HIND.flat(np.array([[x, y, .60]]))))[0]; c = HIND.flat(BODY.on(BACK, [(.606, .95)]))[0]
    lo = -.007 if k == 0 else -.004 if k == 1 else 0; A = sheet(BODY, HIND, R, role='band', sink=lo, sag=(.0006, .003, .02)[k], turn=.3, least=(.02, .05, .2)[k], **o)
    if k == 0: q = ccw(HIND, R); N = BODY.normal(q); A += fold(q - N * lo, N, HIND, .010, 'band', '', p)
    disc = lambda y, rx, ry, n, d, role, s=1.: spot(BODY, HIND, np.stack([c[0] + rx * np.cos(t := np.arange(n) * 2 * np.pi / n), y + ry * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** s], 1), lo - d, role, k, p, sag=(.0006, .003, .02)[k], turn=9, least=(.02, .05, .2)[k])
    A += disc(.943, .037, .050, (18, 10, 6)[k], .0035 if k == 0 else .006, 'marker')
    cap = lambda y0, y1, g, d, role: spot(BODY, HIND, arc([(c[0] - .032 - g, y0 - g), (c[0] + .032 + g, y0 - g), (c[0] + .032 + g, y1 + g), (c[0] - .032 - g, y1 + g)], [.030 if y0 < .80 else .001, .030 if y0 < .80 else .001, .030 if y1 > .85 else .001, .030 if y1 > .85 else .001], (5, 3, 2)[k]), lo - d, role, k, p, sag=(.0006, .003, .02)[k], turn=9, least=(.02, .05, .2)[k])
    A += cap(.757, .873, .0035, .0032, 'silver') if k == 0 else []; A += cap(.820, .873, 0, .0064 if k < 2 else .009, 'turn') + cap(.757, .8185, 0, .0064 if k < 2 else .009, 'reverse'); return A


def nose(k, L):
    """what is in the front bumper: the turn lamps in their field, the slot with its mesh"""
    o = dict(piece='bumper_F'); on = lambda q: FACE.flat(LOW.on(FRONT, np.asarray(q, float))); A = []
    lens = lambda g: on(arc([(.368 - g, .478 - g), (.560 + g, .478 - g), (.560 + g, .527 + g), (.368 - g, .527 + g)], [.016, .010, .010, .016], (4, 2, 2)[k])); A += spot(LOW, FACE, lens(0), -.001 if k < 2 else -.012, 'turn', k, **o, **(dict(sag=.0008) if k == 0 else {}))
    if k == 0: A += rim(LOW, FACE, lens(0), .001, .009, 'turn', **o)
    half = ring_of(L['mouth'], L['mid mouth']); half = ccw(FACE, half)
    if k == 2: return A + sheet(LOW, FACE, half, role='dark', sag=.03, turn=9, least=.2, **o)
    A += sheet(LOW, FACE, half, role='dark', sink=.022, sag=.005, turn=.3, least=.08, **o); N = LOW.normal(half); f = fold(half, N, FACE, .024, 'trim', '', 'bumper_F', ~(np.abs(half[:, 2]) < 1e-6) | ~(np.abs(np.roll(half, -1, 0)[:, 2]) < 1e-6)); A += [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in f]
    if k == 0:                                             # the mesh: two crossing sets of slanting wires, and one that runs along
        P, F = [], []
        for s in (1, -1):
            for c in np.arange(.012, .548, .0245):
                a, b = np.array([c - s * .0225, .3530]), np.array([c + s * .0225, .4010])
                if min(a[0], b[0]) < 0 or max(a[0], b[0]) > .552: continue
                Q = LOW.on(FRONT, [a - [.0014, 0], a + [.0014, 0], b + [.0014, 0], b - [.0014, 0]]); i = len(P); P += list(Q + [.012, 0, 0]); F += [[i, i + 1, i + 2], [i, i + 2, i + 3]]
        P, F = np.array(P), np.array(F); g = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); A.append(dict(role='trim', P=P, N=np.tile([-1., 0, 0], (len(P), 1)), F=np.where((g[:, 0] > 0)[:, None], F[:, ::-1], F), **o))
    return A


def side(k, L):
    """grips, the lamp on the post, the rail of the sliding door, the gutter"""
    A = []; n = (5, 3, 2)[k]; box = lambda x0, x1, y0, y1, r: arc([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], r, n)
    for q, d, up in ((box(.226, .354, .974, 1.022, .012), dict(name='door_FL', piece='door_FL'), .004), (box(.671, .713, .884, 1.024, .012), dict(name='slider_l', piece='slider_l'), .007)):
        A += spot(BODY, SIDE, q, -up, 'gloss' if k < 2 else 'trim', k, **d)
        if k == 0: A += rim(BODY, SIDE, q, up, .016, 'trim', **d)
    if k == 0:                                             # the keyholes
        t = np.arange(10) * 2 * np.pi / 10
        for x, y, d in ((.332, .940, 'door_FL'), (.700, .853, 'slider_l')): A += spot(BODY, SIDE, np.stack([x + .0095 * np.cos(t), y + .0095 * np.sin(t)], 1), -.004, 'silver', k, name=d, piece=d)
    q = box(.442, .507, 1.325, 1.389, .010); A += spot(BODY, SIDE, q, -.011, 'turn', k)
    if k == 0: A += rim(BODY, SIDE, q, .011, .013, 'turn')
    q = panels.RAIL; A += spot(BODY, SIDE, q, -.004 if k < 2 else -.012, 'trim', k)
    if k == 0: A += rim(BODY, SIDE, q, .004, .006, 'trim') + spot(BODY, SIDE, [(1.495, .803), (2.255, .814), (2.255, .840), (1.495, .829)], -.0070, 'dark', k)
    if k < 2: A += both(spot(BODY, SIDE, [(1.000, 1.112), (1.026, 1.112), (1.026, 1.580), (1.000, 1.580)], -.004, 'trim', k, name='slider_l', piece='slider_l', sag=.004), k)   # where the two panes of the sliding window meet
    if k < 2: A.append(brick((1.488, .803, .640), (1.532, .829, .668), 'dark', name='arm_l', piece='slider_l'))   # the arm of the sliding door, that runs in the rail
    # the gutter: a thin lip from the windscreen to the tail
    e = L['drip'][:: (1, 2, 4)[k]]; e = e if np.allclose(e[-1], L['drip'][-1]) else np.vstack([e, L['drip'][-1]]); N = BODY.normal(e); up = np.array([0, 1., 0]); out = unit(N * [.3, 0, 1]); fade = np.clip(np.linspace(0, 6, len(e)), .15, 1)[:, None]
    if k < 2: a, b, c = e + up * .004, e + out * .011 * fade + up * .002, e + out * .0105 * fade - up * .004; A += [strip(a, b, N + up, N + up, 'paint', closed=False), strip(b, c, out, out, 'paint', closed=False), strip(c, e - up * .006, -up + 0 * N, -up + 0 * N, 'dark', closed=False)]
    return A


def mirror(k):
    """a black upright mirror held above and below by a bent tube"""
    m = dict(name='door_FL', piece='mirror_L'); n, h = ((14, 8), (7, 4), (6, 3))[k]; c = np.array([-.243, 1.305, .722])
    if k == 2: return [brick(c - [.030, .118, .064], c + [.030, .118, .064], 'trim', **m)]
    A = [dict(cabin.lump(c, (.040, .124, .070), .40, .05, n, h, 'trim'), **m)]; g = arc([(1.200, .663), (1.200, .781), (1.410, .781), (1.410, .663)], .016, 4)[:, ::-1]; X = c[0] + .0412 + .05 * (g[:, 1] - c[1]); P = np.stack([X, g[:, 1], g[:, 0]], 1); F = np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]); N = np.tile([1., -.05, 0], (len(P), 1)); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); F = F if f[0, 0] > 0 else F[:, ::-1]; A += [dict(role='mirror', P=P, N=unit(N), F=F, **m), dict(role='trim', P=P - [.003, 0, 0], N=-unit(N), F=F[:, ::-1], **m)]
    hi, lo = BODY.on(SIDE, [(-.150, 1.532), (-.330, 1.150)]); W = arc([hi - [0, 0, .004], hi + [-.030, .012, .030], [c[0] - .006, 1.500, .700], [c[0] - .006, 1.410, .712]], [0, .02, .03, 0], (4, 2)[k]) if False else np.array([hi - [0, 0, .004], hi + [-.012, .010, .024], [c[0] + .012, 1.512, .668], [c[0] - .004, 1.488, .700], [c[0] - .004, 1.41, .716]]); r = .0085 * np.array([.01, 1, 1, 1, .01]); A.append(dict(bits.tube('trim', W, unit(np.array([1., 0, .625])), unit(np.array([-.1875, 1.1125, .30])), r, r, 1., (7, 4)[k]), **m))
    W = np.array([lo - [0, 0, .004], lo + [.012, .002, .020], [c[0] - .012, 1.158, .690], [c[0] - .004, 1.20, .712]]); r = .010 * np.array([.01, 1, 1, .01]); A.append(dict(bits.tube('trim', W, unit(np.array([1., -1, 0])), unit(np.array([1., 1, -2])), r, r, 1., (7, 4)[k]), **m)); A.append(dict(cabin.lump(lo + [.010, -.004, .004], (.085, .020, .012), .5, 0, *((8, 5) if k == 0 else (5, 3)), 'trim'), **m)); return A


def both(A, k): return A + ([dict(p, P=p['P'] - p['N'] * .008, N=-p['N'], F=p['F'][:, ::-1]) for p in A] if k < 2 else [])   # a strip on the glass is seen from inside too


def corner(k):
    """the black triangle in the front corner of the door's window, where the mirror stands"""
    return both(spot(BODY, SIDE, [(-.440, 1.131), (-.300, 1.131), (-.300, 1.150), (-.322, 1.292)], -.004, 'trim', k, name='door_FL', piece='door_FL'), k) if k < 2 else []


def house(k, L):
    """the wheel houses: from the lip of the opening inwards"""
    out = []
    for name, x, deep in (('arch F', 0., .36), ('arch R', 1.84, .40)):
        E = L[name]; m = (16, 9, 5)[k]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(E, axis=0), axis=1))]
        if k: a = E - [0, 0, .002]
        else: a = E - [0, 0, .002]
        N = np.stack([x - E[:, 0], .28 - E[:, 1], 0 * E[:, 0]], 1); b = a.copy(); b[:, 2] = deep; out.append(strip(a, b, unit(N), unit(N), 'liner', closed=False)); out += [strip(a - unit(N) * .004, b - unit(N) * .004, -unit(N), -unit(N), 'under', closed=False)] if k < 2 else []
        mid = np.array([x, .30, deep]); P = np.vstack([b, mid]); F = np.array([[i, i + 1, len(b)] for i in range(len(b) - 1)]); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); out.append(dict(role='liner', P=P, N=np.tile([0, 0, 1.], (len(P), 1)), F=np.where((f[:, 2] < 0)[:, None], F[:, ::-1], F)))
    return out


def even(Q, n): d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; return np.stack([np.interp(np.linspace(0, d[-1], n), d, Q[:, i]) for i in range(3)], 1)


def lining(k, L):
    """what the panels look like from within, and the jambs one sees when a door stands open"""
    if k > 1: return []
    if k: L = {**L, **{n: panels.framed(BODY, SIDE, L[n], k, d)[1] for n, d in (('window', .013), ('middle', .017), ('quarter', .017))}}   # further away the lining reaches the pane itself
    o = dict(sag=(.015, .025)[k], turn=(.5, 2)[k], least=(.12, .3)[k], back=True); deep = (.0275, .011)[k]; slim = lambda R, t=(.0015, .008)[k]: R[_kept(R, t)]; A = []; from_ = panels.Polygon
    for line, hole, name in ((ring(L, 'door front', 'door front low', 'door back', 'door top'), 'window', 'door_FL'), (ring(L, 'slide', '-slide low'), 'middle', 'slider_l')):
        g = from_(SIDE.flat(line)).buffer(-.003).simplify((.0015, .008)[k]); A += sheet(BODY, SIDE, BODY.on(SIDE, np.array(g.exterior.coords)[:-1]), holes=[L[hole]], role='interior', sink=deep, name=name, piece=name, **o)
    wall = lambda q, sink, role='lining', holes=(): sheet(BODY, SIDE, BODY.on(SIDE, q), role=role, sink=sink, name='cabin', holes=list(holes), **o)
    A += wall([(1.500, .625), (2.140, .625), (2.170, .500), (2.372, .500), (2.372, .98), (2.350, 1.15), (2.310, 1.35), (2.262, 1.53), (2.222, 1.632), (1.485, 1.632)], (.030, .011)[k], holes=[L['quarter']]); A += wall([(.472, .610), (.526, .610), (.530, 1.10), (.536, 1.612), (.441, 1.612), (.441, 1.17), (.472, 1.13)], .030)
    # the walls of the windows, from the rubber to the lining
    for names, look, name in ((('window',), SIDE, 'door_FL'), (('middle',), SIDE, 'slider_l'), (('quarter',), SIDE, 'cabin'), (('backlight',), BACK, 'trunk'), (('glass low', 'glass corner', 'glass side', 'glass top'), FRONT, 'cabin')):
        if k: continue
        e = np.concatenate([L[names[0]], *[L[n][1:] for n in names[1:]]]); e = e[_kept(e, (.002, .012)[k])] if len(names) > 1 or name == 'trunk' else e; closed = name in ('door_FL', 'slider_l') or names == ('quarter',); N = BODY.normal(e); t = unit(np.roll(e, -1, 0) - np.roll(e, 1, 0)) if closed else unit(np.gradient(e, axis=0)); s = np.cross(t, N); c = e.mean(0) * [1, 1, 1 if look is SIDE else 0]; s = s * np.sign((s * (c - e)).sum(1))[:, None]; b = e - N * .031; a = e - N * .003
        if not closed: a[[0, -1], 2] = b[[0, -1], 2] = 0
        A.append(strip(a, b, s, s, 'interior', name, name if name in ('door_FL', 'slider_l', 'trunk') else 'shell', closed))
    # jambs: from the edge of the opening inwards
    for names, d in ((('door front', 'door front low', 'door back', 'door top'), .055), (('slide',), .060)):
        e = np.concatenate([L[names[0]], *[L[n][1:] for n in names[1:]]]); g = SIDE.flat(e); c = g.mean(0); N = BODY.normal(e); t = unit(np.gradient(e, axis=0)); s = np.cross(t, N); s = s * np.sign((s * np.c_[c - g, np.zeros(len(g))]).sum(1))[:, None]; e = e - s * .003; A.append(strip(e - N * .010, e - N * d, s, s, 'interior', 'cabin', 'shell', False))
    q = BODY.snap(even(np.vstack([L['glass side'], L['drip'][1:]]), (18, 7)[k])); m = BODY.normal(q); w = BODY.snap(even(np.vstack([L['door top'][::-1]]), (18, 7)[k])); A.append(strip(q[:len(w)] - m[:len(w)] * .030, w - BODY.normal(w) * .032, -m[:len(w)], -m[:len(w)], 'lining', 'cabin', 'shell', False)) if False else None
    a = BODY.on(SIDE, [(-.545, 1.055), (-.505, 1.10), (-.34, 1.325), (-.165, 1.520), (-.10, 1.565)]); a = BODY.snap(even(a, (9, 7)[k])); b = BODY.snap(even(np.vstack([L['glass corner'], L['glass side'][1:]]), (9, 7)[k])); n = BODY.normal(a); A.append(strip(b - BODY.normal(b) * (.026, .004)[k], a - n * (.030, .010)[k], -n, -n, 'lining', 'cabin', 'shell', False))
    q = np.vstack([L['glass low'], L['glass corner'][1:]]); m = BODY.normal(q); q = q - m * .024; w = np.stack([np.full(len(q), -.500), np.full(len(q), 1.050), q[:, 2] * .98], 1); up = np.tile([0, 1., 0], (len(q), 1)); A.append(strip(q, w, up, up, 'interior', 'cabin', 'shell', False))
    A += sheet(BODY, CAP, ring(L, 'glass top', 'mid roof', '-over', '-drip'), role='lining', sink=(.028, .012)[k], name='cabin', **o)
    if k:
        q = panels.framed(BODY, BACK, ring(L, 'backlight', 'mid light'), k, .020, half=True)[1]; i = [j for j in range(len(q)) if abs(q[j, 2]) < 1e-6 and q[j, 1] > 1.4 and abs(q[(j + 1) % len(q), 2]) > 1e-6]; q = np.roll(q, -i[0], 0) if i else np.roll(q[::-1], -[j for j in range(len(q)) if abs(q[::-1][j, 2]) < 1e-6 and q[::-1][j, 1] > 1.4][-1], 0)
        end = [j for j in range(1, len(q)) if abs(q[j, 2]) < 1e-6][0]; q = q[:end + 1]; L = {**L, 'backlight': q, 'mid lid': np.vstack([L['mid lid'][:-1], q[:1]]), 'mid low': np.vstack([q[-1:], L['mid low'][1:]])}
    A += sheet(BODY, LID, ring(L, 'over', 'mid lid', 'backlight', 'mid low', '-mid plate', 'mid foot', '-lid low', '-tail in', '-tail top', '-post'), role='interior', sink=(.0275, .010)[k], name='trunk', piece='trunk', **o)
    e = np.concatenate([L['over'][::-1], L['post'][1:], L['tail top'][1:], L['tail in'][1:], L['lid low'][1:]]); N = BODY.normal(e); g = LID.flat(e); t = unit(np.gradient(e, axis=0)); s = np.cross(t, N); s = s * np.sign((s * (np.array([2.40, 1.15, 0]) - e)).sum(1))[:, None]; e = e - s * .003; e[[0, -1], 2] = 0; f = e - N * .060; f[[0, -1], 2] = 0; A.append(strip(e - N * .010, f, s, s, 'interior', 'cabin', 'shell', False))
    # over the doors, from the lining of the roof down to the jambs
    if k < 2:
        from walls import gutter
        x = np.linspace(-.03, 2.215, (12, 5)[k]); a = BODY.on(SIDE, np.stack([x, gutter(x) + .003], 1)); a = a - BODY.normal(a) * .027; b = BODY.on(SIDE, np.stack([x, gutter(x) - .026], 1)); b = b - BODY.normal(b) * .040; n = np.tile(unit(np.array([0, -.4, -1.])), (len(x), 1)); A.append(strip(a, b, n, n, 'lining', 'cabin', 'shell', False))
    # the inside of the rear corner, from the lining of the side to the jamb of the tailgate
    y = np.array(([.40, .625, .80, .98, 1.15, 1.35, 1.53, 1.632], [.40, .80, 1.15, 1.40, 1.632])[k]); x = np.interp(y, [.625, .98, 1.15, 1.35, 1.53, 1.632], [2.372, 2.372, 2.350, 2.310, 2.262, 2.222]); a = BODY.on(SIDE, np.stack([x - .004, y], 1)); a = a - BODY.normal(a) * .0295
    g = f[f[:, 2] > .40]; g = g[np.argsort(g[:, 1])]; b = np.stack([np.interp(y, g[:, 1], g[:, i]) for i in range(3)], 1) + [.002, 0, 0]; b[:, 1] = y; n = np.tile(unit(np.array([-.6, 0, -.8])), (len(y), 1)); A.append(strip(a, b, n, n, 'interior', 'cabin', 'shell', False)); return A


def _kept(R, t):
    from skin import picked
    return picked(R, t)


def seat(x, y, z, w, fine, tall=.33): s = cabin.seat(x, y, z, w, fine); return s


def whole(k):
    """what is not the same on both sides, the inside, and what hangs under the floor"""
    A = []; low = lambda z: 1.0615 + .0085 * np.minimum(np.abs(z) / .56, 1.15) ** 2.6
    def at(z, d): z, d = np.atleast_1d(z), np.atleast_1d(d); P = BODY.on(FRONT, np.stack([z, low(z) + d], 1)); return P, BODY.normal(P)
    if k < 2:
        for pivot, mid, ends in ((.045, .305, (.105, .505)), (-.505, -.195, (-.390, .010))): A += [dict(q, piece='shell') for q in bits.wiper(at, [(pivot, .012), ((pivot + mid) / 2, .030), (mid, .060)], [(ends[0], .068), (mid, .062), (ends[1], .048)], fine=1 - k)] + [dict(cabin.lump(at(pivot, .012)[0][0] + [-.004, .006, 0], (.018, .016, .018), .6, 0, 8, 5, 'trim'), name='', piece='shell')] * (k == 0)
        q = np.concatenate([[(z, .003) for z in np.linspace(-.52, .52, (11, 4)[k])], [(z, .036) for z in np.linspace(.52, -.52, (11, 4)[k])]]); P = np.stack([q[:, 0], low(q[:, 0]) + q[:, 1]], 1); A += spot(BODY, FRONT, P, -.004, 'trim', k, piece='glass_F')   # the black grating at the foot of the windscreen
        # rear wiper
        def hind(z, d): z, d = np.atleast_1d(z), np.atleast_1d(d); P = BODY.on(BACK, np.stack([z, 1.105 + d], 1)); return P, BODY.normal(P)
        A += [dict(q, name='trunk', piece='trunk') for q in bits.wiper(hind, [(-.035, -.012), (.05, .030), (.13, .066)], [(-.10, .052), (.12, .068), (.335, .080)], fine=1 - k)] + [dict(cabin.lump(hind(-.035, -.012)[0][0] + [.006, 0, 0], (.016, .020, .026), .6, 0, 8, 5, 'trim'), name='trunk', piece='trunk')] * (k == 0)
        # the lip over the plate, as wide as its hollow, and the handle of the tailgate with its lock
        q = arc([(-.300, .968), (.300, .968), (.292, 1.040), (-.292, 1.040)], .012, (4, 2)[k]); A += spot(BODY, BACK, q, -.012, 'paint', k, name='trunk', piece='trunk', step=.08) + (rim(BODY, BACK, q, .012, .014, 'paint', name='trunk', piece='trunk') if k == 0 else [])
        q = arc([(-.102, .681), (.102, .681), (.102, .735), (-.102, .735)], .008, (4, 2)[k]); A += spot(BODY, BACK, q, -.005, 'trim', k, name='trunk', piece='trunk')
        if k == 0: A += rim(BODY, BACK, q, .005, .007, 'trim', name='trunk', piece='trunk') + spot(BODY, BACK, [(.012 * np.cos(t), .708 + .012 * np.sin(t)) for t in np.arange(12) * np.pi / 6], -.0085, 'silver', k, name='trunk', piece='trunk')
        # the lid over the filler, on the right: flat, it lies over the ribs
        was = walls.PLAIN[0]; walls.PLAIN[0] = 1
        for q, d, role in ((arc([(.330, .458), (.480, .458), (.480, .592), (.330, .592)], .014, (4, 2)[k]), .0020, 'dark'), (arc([(.3325, .4605), (.4775, .4605), (.4775, .5895), (.3325, .5895)], .012, (4, 2)[k]), .0050, 'paint')): P = spot(BODY, SIDE, q, -d, role, k, sag=.0012); A += [dict(p, P=p['P'] * [1, 1, -1], N=p['N'] * [1, 1, -1], F=p['F'][:, ::-1]) for p in P] if k == 0 else []
        walls.PLAIN[0] = was
        # an aerial on the left post
        a = BODY.on(SIDE, [(-.335, 1.352)])[0]; W = np.array([a + [0, 0, -.004], a + [-.010, .006, .012], a + [.297, .495, -.020], a + [.30, .50, -.020]]); r = np.array([.0001, .0030, .0022, .0001]); A.append(dict(bits.tube('trim', W, [1., -.7, 0], [0, 0, 1.], r, r, 1., (5, 3)[k]), piece='shell')) if k == 0 else None
    A += [dict(q, piece='bumper_F') for q in bits.plate((-.9735, .510), True, deep=.020)] + [dict(q, piece='trunk', name='trunk') for q in bits.plate((2.4745, .872), False, deep=.020)]
    # the reflectors in the rear bumper
    for s in (1, -1): P = spot(STERN, HIND, HIND.flat(STERN.on(BACK, arc([(.447, .455), (.531, .455), (.531, .503), (.447, .503)], .010, (4, 2, 2)[k]))), -.003, 'reflector', k, piece='bumper_R'); A += [dict(p, P=p['P'] * [1, 1, s], N=p['N'] * [1, 1, s], F=p['F'] if s > 0 else p['F'][:, ::-1]) for p in P]
    if k == 2: A += [brick((-.45, .60, -.60), (2.25, 1.10, .60), 'interior'), brick((.28, 1.09, -.50), (.44, 1.50, .50), 'interior'), brick((1.48, 1.09, -.51), (1.64, 1.48, .51), 'interior')]; A.append(brick((-.80, .345, -.58), (2.40, .50, .58), 'under')); return A
    n = (0, -1)[k]; up = SEATS[0]['hip'][1] - .03; I = cabin.seat(.225, up, .335, .235, n) + cabin.seat(.225, up, -.335, .235, n); w = .52; m = ((8, 4), (6, 3))[k]
    I += [cabin.lump((1.24, .875, 0), (.24, .085, w), .28, -.08, *m), cabin.lump((1.53, 1.16, 0), (.065, .27, w * .98), .28, .22, *m)] + [cabin.lump((1.605, 1.46, z), (.04, .06, .12), .5, .15, *((8, 4) if k == 0 else (4, 3))) for z in (.29, -.29) if k == 0]
    dash = np.array([(-.52, .74), (-.53, .96), (-.525, 1.030), (-.50, 1.046), (-.410, 1.030), (-.375, .965), (-.40, .84), (-.48, .74)]); I.append(cabin.swept(dash, -.585, .585))
    for s in (1, -1)[: 2 * (k == 0)]:   # its ends, that one sees with the door open
        F = np.array([[0, i, i + 1] for i in range(1, 7)]); a, b = dash[F[0, 1]] - dash[0], dash[F[0, 2]] - dash[0]; F = F if (a[0] * b[1] - a[1] * b[0]) * s > 0 else F[:, ::-1]; I.append(dict(role='interior', P=np.c_[dash, np.full(8, s * .585)], N=np.tile([0, 0, float(s)], (8, 1)), F=F, name='cabin'))
    I += [cabin.lump((-.435, 1.068, .335), (.085, .036, .16), .5, 0, 8, 4)] * (k == 0) + [cabin.lump((-.383, .93, 0), (.028, .11, .16), .4, .10, 6, 4, 'gloss')] * (k == 0)
    I += cabin.ring(WHEEL[:3], WHEEL[3], WHEEL[4], *((.0140, 18, 5), (.014, 9, 3))[k], n) + [dict(bits.tube('trim', np.array([[-.21, 1.105, .335], [-.45, .88, .335]]), [0, 0, 1.], [.68, .72, 0], .032, .032, 1., 6), name='cabin')]
    # the floor, the box over the engine under the front seats, the tail floor
    o = dict(name='cabin'); I += [brick((-.60, .575, -.33), (.36, FLOOR, .33), 'interior', **o), brick((.36, .575, -.625), (1.50, FLOOR, .625), 'interior', **o), brick((1.50, .575, -.375), (2.42, FLOOR, .375), 'interior', **o), brick((-.02, .605, -.60), (.50, .80, .60), 'interior', **o), brick((-.70, .56, -.53), (-.53, .90, .53), 'interior', **o), brick((-.60, .575, -.59), (-.36, .598, .59), 'interior', **o), brick((-.36, .604, -.60), (-.02, .624, .60), 'interior', **o), brick((2.19, .575, -.53), (2.42, .602, .53), 'interior', **o), brick((1.50, .632, .36), (2.20, .665, .625), 'interior', **o), brick((1.50, .632, -.625), (2.20, .665, -.36), 'interior', **o)]
    if k == 0: I += [brick(*q, 'interior', **o) for z in (1, -1) for q in (((1.50, .570, min(z * .36, z * .38)), (2.20, .640, max(z * .36, z * .38))), ((2.18, .570, min(z * .38, z * .62)), (2.20, .640, max(z * .38, z * .62))))] + [brick((1.02, FLOOR, -.52), (1.50, .80, .52), 'interior', **o), brick((-.600, .60, -.585), (-.585, .95, .585), 'interior', **o)]
    A += [dict(q, piece='shell') for q in I]
    # below: the floor pan, the engine, frame rails, propeller shaft, axle with its leaf springs, tank, muffler and pipe, flaps
    A += [brick((-.80, .420, -.35), (2.40, .565, .35), 'under'), brick((.31, .340, -.655), (1.53, .575, .655), 'under'), brick((2.17, .400, -.62), (2.38, .575, .62), 'under'), brick((-.80, .335, -.55), (-.40, .575, .55), 'under')]
    rod = lambda a, b, r, role='under', m=8: dict(bits.tube(role, np.array([a, a + (np.array(b) - a) * .001, a + (np.array(b) - a) * .999, b], float), [0, 1., 0] if abs(b[1] - a[1]) < .1 else [1., 0, 0], np.cross(unit(np.array(b, float) - a), [0, 1., 0] if abs(b[1] - a[1]) < .1 else [1., 0, 0]), np.array([.002, r, r, .002]), np.array([.002, r, r, .002]), 1., (m, 5)[k]), piece='shell', name='')
    A += [brick((.05, .235, -.22), (.62, .42, .20), 'under'), rod(np.array([1.84, .268, -.52]), (1.84, .268, .52), .038)] + ([rod(np.array([.62, .30, .02]), (1.80, .285, .02), .030), dict(cabin.lump((1.84, .270, .02), (.105, .100, .095), .9, 0, 8, 5, 'under'), name='', piece='shell')] if k == 0 else [])
    if k == 0:
        for s in (1, -1): A += [brick((1.42, .275, s * .47 - .03), (2.14, .295, s * .47 + .03), 'under'), brick((.300, .165, s * .60 - .075), (.312, .345, s * .60 + .075), 'trim'), brick((2.165, .165, s * .60 - .075), (2.177, .375, s * .60 + .075), 'trim')]
    A += [rod(np.array([2.02, .275, -.30]), (2.34, .275, -.30), .055, 'under', 10), rod(np.array([2.33, .270, -.33]), (2.505, .262, -.33), .017, 'steel', 8)]
    return A


def cog(k, radius=.276, width=.155, rim_=.1545):
    """the 12-inch wheel: tyre 155 R12, a pressed wheel under a silver plastic cover with six oval holes near its edge and a round boss"""
    n, w = (24, 14, 9)[k], width / 2; A = []; r_ = lambda q: q * [0, 1, 1]; out = [(w - .014, rim_), (w - .004, rim_ + .010), (w + .001, rim_ + .055), (w - .004, radius - .032), (w - .013, radius - .012), (w - .027, radius - .002)]; mid = [(.020, radius), (.017, radius - .006)] if k == 0 else []
    half = out + mid if k == 0 else [out[i] for i in ((0, 2, 3, 5) if k == 1 else (0, 5))]; sec = half + [(-x, y) for x, y in (half if k else out[:1] + out[2:4] + out[5:] + mid)[::-1]]; A.append(turned('tyre', *np.array(sec).T, n, lambda q: r_(q) + q * [.5, 0, 0], 'tyre'))
    s = rim_ / .1545; cover = [(w - .012, .1560), (w - .008, .1530), (w - .0095, .1460), (w - .016, .1380), (w - .014, .1140), (w - .009, .0880), (w - .010, .0520), (w - .004, .0470), (w - .001, .0400), (w, .0002)]; c = cover if k == 0 else [cover[i] for i in ((0, 3, 5, 9) if k == 1 else (0, 9))]; A.append(turned('wheel', *(np.array(c) * [1, s]).T, n, lambda q: np.array([1., 0, 0]) + r_(q) * .8, 'cover'))
    if k < 2:
        for i in range(6): t = (i + .5) * np.pi / 3; a = np.arange((10, 5)[k]) * 2 * np.pi / (10, 5)[k]; u, r = .0350 * np.cos(a), .1170 + .0175 * np.sin(a) - .005 * np.cos(a) ** 2; X = np.interp(r, [.088, .114, .138], [w - .009, w - .014, w - .016]) + .0012; P = np.stack([X, r * np.cos(t) - u * np.sin(t), r * np.sin(t) + u * np.cos(t)], 1); F = np.array([[0, j, j + 1] for j in range(1, len(a) - 1)]); g = np.cross(P[1] - P[0], P[2] - P[0]); A.append(dict(role='dark', P=P, N=np.tile([1., 0, 0], (len(a), 1)), F=F if g[0] > 0 else F[:, ::-1], name='slot'))
        A.append(turned('liner', [-w + .02, -w + .02], [rim_, .0002], n, lambda q: np.array([-1., 0, 0]), 'inner'))
    return A
