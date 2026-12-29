"""The outlines that part the skin of the van (each a few places), and the panels of each level cut along them. Two panels that meet are given the same line, so they share every point of it. Frame of the measuring: x back from the front axle, y up, z left."""
import numpy as np
from scipy.interpolate import splev, splprep
from shapely import affinity
from shapely.geometry import Polygon
import shapely
import walls
from skin import BACK, CORNER, FRONT, SIDE, Look, Skin, ccw, fold, picked, ring_of, sheet, strip, under, unit
from walls import ARCH_F, ARCH_R, CREASE, GROOVE, LEDGE, PLAIN, RIBS, rise

tilted = lambda way, a, b: Look(way, unit(np.array(a, float)), unit(np.array(b, float)))
FACE = tilted([1, 0, -.6], [.6, 0, 1], [0, 1, 0])        # the front with the corner it runs round
HIND = tilted([-1, 0, -.6], [-.6, 0, 1], [0, 1, 0])      # the back with its corner
LID = tilted([-1, -.55, 0], [0, 0, 1], [-.55, 1, 0])     # the tailgate, which goes over into the roof
CAP = tilted([0, -1, -.75], [1, 0, 0], [0, -.75, 1])     # the roof with its flank
BODY, LOW, STERN = Skin(walls.body), Skin(walls.bumper_f), Skin(walls.bumper_r)

LEVEL = [dict(fine=.0012, sag=.0022, turn=.17, least=.022), dict(fine=.006, sag=.008, turn=.42, least=.07), dict(fine=.019, sag=.024, turn=1.1, least=.2)]

# ---- places in the side view (x, y)
DOOR_FRONT = [(-.521, 1.077), (-.545, 1.013), (-.566, .950), (-.577, .860), (-.582, .740), (-.583, .630)]
DOOR_TOP = [(.434, 1.6085), (.250, 1.6065), (.070, 1.596), (-.035, 1.582), (-.105, 1.556), (-.170, 1.508), (-.340, 1.317), (-.440, 1.189), (-.521, 1.077)]
DOOR_BACK = [(.466, .5985), (.466, 1.149), (.4175, 1.156), (.434, 1.6085)]
WINDOW = [(-.448, 1.127), (-.183, 1.468), (-.125, 1.514), (-.050, 1.542), (.040, 1.555), (.180, 1.563), (.398, 1.568), (.388, 1.146)]
SLIDE = [(.531, .318), (.531, 1.10), (.5405, 1.610), (1.473, 1.6235), (1.473, 1.10), (1.480, .326)]
DRIP = walls.DRIP_LINE[:-1]
MIDDLE = [(.572, 1.590), (1.418, 1.602), (1.418, 1.106), (.572, 1.094)]
QUARTER = [(1.493, 1.603), (2.208, 1.609), (2.290, 1.130), (1.493, 1.118)]
RAIL = [(1.487, .789), (2.378, .803), (2.378, .855), (1.487, .841)]
FOOT = .318                                               # the lower edge of the side
# ---- from the front (z, y)
SCREEN = [(0, 1.0600), (.22, 1.0600), (.42, 1.0635), (.515, 1.0675), (.566, 1.0715), (.596, 1.090), (.6015, 1.125), (.590, 1.205), (.5655, 1.295), (.5385, 1.407), (.5095, 1.520), (.493, 1.560), (.460, 1.583), (.400, 1.593), (.255, 1.599), (0, 1.603)]
SEAM = [(.567, .931), (.318, .931), (.246, .871), (0, .871)]
LAMP = [(.6410, .884), (.415, .891), (.300, .891), (.300, .748), (.415, .748), (.6440, .742)]
MOUTH = [(0, .4045), (.45, .4045), (.575, .4010), (.555, .3600), (.45, .3480), (0, .3460)]
# ---- from the back (z, y)
BACKLIGHT = [(0, 1.683), (.22, 1.680), (.422, 1.668), (.5745, 1.1225), (0, 1.1225)]


def arc(q, r, n=6):
    """a line of straight pieces with round corners. r: one radius for each corner, or one for all"""
    q = np.asarray(q, float); m = len(q); r = np.broadcast_to(r, m); out = []
    for i in range(m):
        p, a, b = q[i], q[i - 1], q[(i + 1) % m]; u, v = unit(a - p), unit(b - p); c = np.clip(u @ v, -1, 1); half = np.arccos(c) / 2
        if r[i] < 1e-6 or half > 1.54: out.append(p); continue
        t = min(r[i] / np.tan(half), .48 * min(np.linalg.norm(a - p), np.linalg.norm(b - p))); e = np.linspace(0, 1, n)[:, None]; s, g = p + u * t, p + v * t; w = np.sin(half); B = [(1 - e) ** 2, 2 * e * (1 - e) * w, e ** 2]; out += list((s * B[0] + p * B[1] + g * B[2]) / sum(B))
    return np.array(out)


def smoothly(q, n=90): return np.stack(splev(np.linspace(0, 1, n), splprep(np.asarray(q, float).T, s=0, k=3)[0]), 1)


def lines(k):
    """every line of the left half, as points on the skin"""
    f = LEVEL[k]['fine']; L = {}; n = (6, 3, 2)[k]; B = BODY; line = lambda look, q, skin=B, **o: skin.line(look, q, **{'fine': f, **o}); one = lambda look, q, skin=B: skin.on(look, [q])[0]; at = lambda look, p: look.flat(p)
    path = lambda look, q, r=0., skin=B, **o: line(look, np.vstack([np.asarray(q, float)[:1], arc(q, r, n)[1:-1], np.asarray(q, float)[-1:]]) if np.any(r) else q, skin, straight=True, **o)
    # the windscreen: below, round its corner, up the post, round the upper corner, above
    q = smoothly(SCREEN, 260); i, j, m = (int(np.argmin(np.hypot(*(q - p).T))) for p in ((.566, 1.0715), (.6015, 1.125), (.493, 1.560))); hl, pl, pt = (one(FRONT, q[a]) for a in (i, j, m)); q[0, 0] = q[-1, 0] = 0
    L['glass low'] = line(FRONT, q[:i + 1], straight=True, ends=(None, hl)); L['glass corner'] = line(FRONT, q[i:j + 1], straight=True, ends=(hl, pl)); L['glass side'] = line(FRONT, q[j:m + 1], straight=True, ends=(pl, pt)); L['glass top'] = line(FRONT, q[m:], straight=True, ends=(pt, None))
    # the front: upper lid, the panel round the lamps
    hg = one(FRONT, SEAM[0]); L['hood side'] = line(FRONT, [at(FRONT, hl), (.5655, 1.010), at(FRONT, hg)], ends=(hl, hg)); L['seam'] = path(FRONT, SEAM, [0, .060, .060, 0], ends=(hg, None)); go = one(SIDE, (-.668, .677))
    L['seam out'] = path(FACE, [at(FACE, hg), at(FACE, one(SIDE, (-.664, .924))), at(FACE, go)], [0, .045, 0], ends=(hg, go)); gm = one(FRONT, (0, .672)); L['panel low'] = line(FACE, [at(FACE, go), at(FACE, one(FRONT, (.575, .675))), at(FACE, one(FRONT, (.50, .674))), at(FACE, one(FRONT, (.25, .672))), at(FACE, gm)], ends=(go, gm))
    L['lamp'] = line(FACE, np.array([at(FACE, p) for p in B.on(FRONT, arc(LAMP, [.022, .02, .0715, .0715, .02, .012], n + 2))]), straight=True)
    be = one(SIDE, DOOR_FRONT[-1]); L['fender low'] = path(SIDE, [at(SIDE, go), (-.664, .630), at(SIDE, be)], [0, .02, 0], ends=(go, be)); gt = one(SIDE, DOOR_FRONT[0]); L['cowl'] = line(CORNER, [at(CORNER, gt), at(CORNER, (gt + pl) / 2) + [0, .004], at(CORNER, pl)], ends=(gt, pl))
    # the front door
    dl, db = one(SIDE, (-.583, .5985)), one(SIDE, (.434, 1.6085)); L['door front'] = line(SIDE, DOOR_FRONT, ends=(gt, be)); L['door front low'] = np.array([be, dl]); L['door back'] = path(SIDE, [at(SIDE, dl), *DOOR_BACK], [0, .035, .040, .014, 0], ends=(dl, db)); L['door top'] = line(SIDE, DOOR_TOP, ends=(db, gt)); w = arc(WINDOW, [.012, .02, 0, 0, 0, 0, .018, .012], n); L['window'] = line(SIDE, np.vstack([w, w[:1]]), straight=True)[:-1]
    # the sliding door
    s0, s1 = one(SIDE, SLIDE[0]), one(SIDE, SLIDE[-1]); L['slide'] = path(SIDE, SLIDE, [0, 0, .022, .022, 0, 0], ends=(s0, s1)); L['slide low'] = line(SIDE, [at(SIDE, s0), (1.0, .3185), at(SIDE, s1)], ends=(s0, s1))
    for name, w, r in (('middle', MIDDLE, .058), ('quarter', QUARTER, [.058, .075, .085, .058])): w = arc(w, r, n + 1); L[name] = line(SIDE, np.vstack([w, w[:1]]), straight=True)[:-1]
    # roof and tail
    g3 = one(SIDE, walls.DRIP_LINE[-1]); L['drip'] = line(SIDE, [at(SIDE, pt), *DRIP, at(SIDE, g3)], ends=(pt, g3)); t1 = one(SIDE, (2.388, 1.012)); L['post'] = line(SIDE, [at(SIDE, g3), (2.279, 1.528), (2.330, 1.353), (2.369, 1.158), at(SIDE, t1)], ends=(g3, t1))
    over = np.array([g3, one(SIDE, (2.200, 1.735)), one(CAP, CAP.flat(np.array([2.160, 1.822, .425]))), one(CAP, CAP.flat(np.array([2.140, 1.860, .30]))), one(CAP, CAP.flat(np.array([2.134, 1.874, .15]))), one(CAP, CAP.flat(np.array([2.132, 1.88, 0.])))]); over[-1, 2] = 0; L['over'] = line(LID, LID.flat(over), ends=(g3, None))
    t2 = one(HIND, HIND.flat(np.array([2.394, .738, .655]))); i1, i2 = one(BACK, (.5555, 1.012)), one(BACK, (.5555, .738)); L['tail out'] = line(HIND, HIND.flat(np.array([t1, t2])), straight=True, ends=(t1, t2)); L['tail top'] = line(HIND, HIND.flat(np.array([t1, i1])), straight=True, ends=(t1, i1)); L['tail in'] = line(BACK, [at(BACK, i1), at(BACK, i2)], straight=True, ends=(i1, i2)); L['tail low'] = line(HIND, HIND.flat(np.array([t2, i2])), straight=True, ends=(t2, i2))
    L['lid low'] = path(BACK, [at(BACK, i2), (.548, .680), (.540, .580), (0, .580)], [0, .05, .045, 0], ends=(i2, None)); c1, c2 = one(HIND, HIND.flat(np.array([2.396, .60, .66]))), one(BACK, (.542, .60)); L['stern out'] = line(HIND, HIND.flat(np.array([t2, c1])), straight=True, ends=(t2, c1)); L['stern low'] = line(HIND, HIND.flat(np.array([c1, c2])), straight=True, ends=(c1, c2)); e = one(SIDE, (2.380, .372)); L['stern side'] = line(SIDE, [at(SIDE, c1), at(SIDE, e)], straight=True, ends=(c1, e))
    # the lower edge of the side, the wheel openings
    a0, a1, a2, a3 = (one(SIDE, p) for p in (ARCH_F[0], ARCH_F[-1], ARCH_R[0], ARCH_R[-1])); L['arch F'] = line(SIDE, ARCH_F, ends=(a0, a1)); L['arch R'] = line(SIDE, ARCH_R, ends=(a2, a3)); foot = lambda p, q: line(SIDE, [at(SIDE, p), at(SIDE, q)], straight=True, ends=(p, q)); fl = one(SIDE, (-.572, .318)); L['foot a'] = foot(dl, fl); L['foot b'] = foot(fl, a0); L['foot c'] = foot(a1, s0); L['foot d'] = foot(s1, a2); L['foot e'] = foot(a3, e)
    w = arc(BACKLIGHT, [0, .5, .075, .045, 0], n + 2); w[[0, -1], 0] = 0; L['backlight'] = line(BACK, w, straight=True)
    # bumpers
    F, R = LOW, STERN; lo = lambda q: at(FACE, F.on(FRONT, [q])[0]); sd = lambda skin, look, q: at(look, skin.on(SIDE, [q])[0]); L['b top'] = path(FACE, [lo((0, .673)), lo((.25, .673)), lo((.50, .674)), sd(F, FACE, (-.700, .676)), sd(F, FACE, (-.664, .628)), sd(F, FACE, (-.572, .628))], [0, 0, 0, .02, .02, 0], F); L['b end'] = line(SIDE, [(-.572, .628), (-.572, .318)], F, straight=True)
    L['b low'] = line(FACE, [sd(F, FACE, (-.572, .318)), sd(F, FACE, (-.70, .318)), lo((.52, .318)), lo((.35, .316)), lo((.15, .315)), lo((0, .315))], F); w = arc(MOUTH, [0, .1, .012, .05, .1, 0], n); L['mouth'] = line(FACE, FACE.flat(F.on(FRONT, w)), F, straight=True)
    bk = lambda q: at(HIND, R.on(BACK, [q])[0]); L['r top'] = path(HIND, [bk((0, .570)), bk((.25, .570)), bk((.536, .570)), bk((.544, .677)), sd(R, HIND, (2.366, .682))], [0, 0, .035, .02, 0], R); L['r end'] = line(SIDE, [(2.366, .682), (2.352, .366)], R, straight=True); L['r low'] = line(HIND, [sd(R, HIND, (2.352, .366)), sd(R, HIND, (2.42, .368)), bk((.52, .372)), bk((.25, .374)), bk((0, .374))], R)
    for name in ('b end', 'b low', 'r end', 'r low'): p = dict({'b end': 'b top', 'b low': 'b end', 'r end': 'r top', 'r low': 'r end'})[name]; L[name][0] = L[p][-1]
    for name, ends in (('glass low', 0), ('glass top', -1), ('seam', -1), ('panel low', -1), ('over', -1), ('lid low', -1), ('backlight', 0), ('backlight', -1), ('b top', 0), ('b low', -1), ('mouth', 0), ('mouth', -1), ('r top', 0), ('r low', -1)): L[name][ends, 2] = 0
    mid = lambda skin, look, a, b: skin.line(look, look.flat(np.array([a, b])), fine=f, straight=True, ends=(a, b))
    L['mid glass'] = mid(B, FRONT, L['glass low'][0], L['glass top'][-1]); L['mid hood'] = mid(B, FRONT, L['glass low'][0], L['seam'][-1]); L['mid panel'] = mid(B, FRONT, L['seam'][-1], L['panel low'][-1]); L['mid roof'] = mid(B, CAP, L['glass top'][-1], L['over'][-1]); L['mid lid'] = mid(B, LID, L['over'][-1], L['backlight'][0]); L['mid light'] = mid(B, BACK, L['backlight'][-1], L['backlight'][0]); L['plate'] = path(BACK, [(0, .966), (.290, .966), (.290, .758), (0, .758)], [0, .018, .030, 0]); L['plate'][[0, -1], 2] = 0; L['mid low'] = mid(B, BACK, L['backlight'][-1], L['plate'][0]); L['mid foot'] = mid(B, BACK, L['plate'][-1], L['lid low'][-1]); L['mid plate'] = mid(B, BACK, L['plate'][-1], L['plate'][0])
    if k < 2:                                               # the outline of the field in the bumper, from its foot in the middle round to its top
        y0, y1 = walls.BAND; m = (9, 5)[k]; z = np.linspace(0, .56, m); on = lambda q: FACE.flat(F.on(FRONT, np.asarray(q, float)))
        q = np.vstack([on(np.stack([z, np.full(m, y0)], 1)), FACE.flat(F.on(SIDE, [(-.795, y0), (-.795, y1)])), on(np.stack([z[::-1], np.full(m, y1)], 1))])
        L['band'] = F.on(FACE, arc(q, [0, *[0] * (m - 1), .03, .03, *[0] * (m - 1), 0], (6, 3)[k])); L['band'][[0, -1], 2] = 0; L['mid foot b'] = mid(F, FRONT, L['band'][0], L['mouth'][0]); L['mid band'] = mid(F, FRONT, L['band'][-1], L['band'][0])
    L['mid b'] = mid(F, FRONT, L['b top'][0], L['band'][-1] if k < 2 else L['mouth'][0]); L['mid chin'] = mid(F, FRONT, L['mouth'][-1], L['b low'][-1]); L['mid mouth'] = mid(F, FRONT, L['mouth'][-1], L['mouth'][0]); L['mid r'] = mid(R, BACK, L['r top'][0], L['r low'][-1])
    for name in L:
        if name.startswith('mid '): L[name][:, 2] = 0
    return L


mid_line = lambda P: np.abs(P[:, 2]) < 1e-6
chain = lambda L, *names: np.concatenate([L[n[1:]][::-1] if n[0] == '-' else L[n] for n in names])
ring = lambda L, *names: ring_of(*[L[n[1:]][::-1] if n[0] == '-' else L[n] for n in names])


def starts(on): i = np.arange(len(on)); return int(i[on & ~np.roll(on, -1)][0])


def framed(skin, look, line, k, inset, role='trim', name='', piece='shell', half=False):
    """a rubber round a pane -> its parts and the line within, where the pane begins. half: the pane goes on beyond the middle of the car"""
    g = Polygon(look.flat(ccw(look, line))); g = g.union(affinity.scale(g, -1, 1, origin=(0, 0))).buffer(1e-6) if half else g; g = g.buffer(-inset, quad_segs=6); g = g.intersection(shapely.box(0, -9, 9, 9)) if half else g
    q = np.array(g.simplify(LEVEL[k]['fine'] * .8).exterior.coords)[:-1]; e = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1); q = np.concatenate([a + (b - a) * np.linspace(0, 1, int(np.ceil(l / .3)) + 1)[:-1, None] for a, b, l in zip(q, np.roll(q, -1, 0), e) if l > 1e-5]); Q = skin.on(look, q); o = dict(role=role, name=name, piece=piece, sag=LEVEL[k]['sag'] * 1.5, turn=.5, least=.05)
    if not half: return sheet(skin, look, line, holes=[Q], **o), Q
    Q[np.abs(q[:, 0]) < 2e-6, 2] = 0; R = ccw(look, line); R = np.roll(R, -starts(mid_line(R)), 0); Q = ccw(look, Q); Q = np.roll(Q, -starts(mid_line(Q)), 0); return sheet(skin, look, np.vstack([R, Q[::-1]]), **o), Q


def within(f, k, name): return [dict(p, role='interior', P=p['P'] - p['N'] * .005, N=-p['N'], F=p['F'][:, ::-1], name=name, piece='shell') for p in f] if k == 0 else []


def panes(skin, look, q, k, tint, name='', piece='', **more): return [dict(p, tint=np.full(len(p['P']), tint)) for p in sheet(skin, look, q, role='glass', name=name, piece=piece, **{**{n: LEVEL[k][n] for n in ('sag', 'turn', 'least')}, **more})]


def along(k, x0, x1):
    """the rows of the side: on both edges and the bottom of every pressing, all of them climbing alike"""
    if k > 1: return []
    n = (7, 4)[k]; row = lambda y, a=x0, b=x1, m=n: np.stack([np.linspace(a, b, m), y + rise(np.linspace(a, b, m))], 1); G = []
    if k == 0:
        G += [row(GROOVE + d) for d in (-.0105, -.0045, .0045, .0105)] + [row(LEDGE + d) for d in (-.0085, .0005, .0095)] + [row(CREASE + d) for d in (-.0115, 0, .0115)]
        for a, b in ((.232, 1.608), (2.117, 2.353)): G += [row(r + d, a, b, 6 if a < 1 else 3) for r in RIBS for d in (-.0125, -.0050, .0050, .0125)]
        G += [row(1.10)]
    else: G += [row(CREASE + d) for d in (-.0125, 0, .0125)]
    return G


def bowls():
    out = []
    for cx, cy, a, b in ((.290, .998, .076, .034), (.692, .954, .067, .080)):
        for d in (.002, -.008, -.018): c = np.array(shapely.box(cx - a + .026, cy - b + .026, cx + a - .026, cy + b - .026).buffer(.026 + d, quad_segs=3).exterior.coords); out.append(c)
    return out


def over_rows():
    """the rows of the roof's shoulder, beside the gutter"""
    x = np.linspace(.03, 2.20, 13); return [CAP.flat(BODY.on(SIDE, np.stack([x, walls.gutter(x) + d], 1))) for d in (.010, .0375, .0445, .0525)]


def build(k):
    """the panels of the left half that have a twin on the right, all in the frame of the measuring"""
    PLAIN[0] = k; v = LEVEL[k]; L = lines(k); gap = (.0020, 0, 0)[k]; A = []; o = {n: v[n] for n in ('sag', 'turn', 'least')}; r = lambda *n: ring(L, *n)
    put = lambda *a, **q: A.extend(sheet(*a, **{**o, 'gap': gap, 'wall': k == 0, 'free': mid_line, 'keep': .0035, 'still': walls.still if k == 0 else None, **q})); near = lambda *names: (lambda S: lambda P: np.array([np.linalg.norm(S - p, axis=1).min() < 1e-6 for p in P]))(chain(L, *names))
    # the front
    put(BODY, FRONT, r('glass low', 'hood side', 'seam', '-mid hood'), piece='hood', guides=[np.stack([np.linspace(0, .56, 5), np.full(5, y)], 1) for y in (1.02, .975)] if k == 0 else [])
    put(BODY, FACE, r('seam', 'mid panel', '-panel low', '-seam out'), holes=[L['lamp']], piece='grille')
    put(BODY, CORNER, r('cowl', '-glass corner', 'hood side', 'seam out', 'fender low', '-door front'))
    g = r('glass low', 'glass corner', 'glass side', 'glass top', '-mid glass'); f, q = framed(BODY, FRONT, g, k, .016, half=True); A += f + within(f, 0 if k < 2 else k, 'cabin')
    if k == 0: f, q = framed(BODY, FRONT, q, k, .022, 'gloss', piece='glass_F', half=True); A += f + within(f, k, 'cabin')
    A += panes(BODY, FRONT, q, k, .32, piece='glass_F')
    # the side: one sheet from the windscreen to the tail lamp, the doors cut out of it
    side = r('glass side', 'drip', 'post', 'tail out', 'stern out', 'stern side', '-foot e', '-arch R', '-foot d', '-slide', '-foot c', '-arch F', '-foot b', '-foot a', 'door back', 'door top', 'cowl')
    put(BODY, SIDE, side, holes=[L['quarter']], free=near('drip', 'glass side', 'stern out', 'stern side', 'foot e', 'arch R', 'foot d', 'foot c', 'arch F', 'foot b', 'foot a', 'tail out'), guides=along(k, -.50, 2.36)); f, q = framed(BODY, SIDE, L['quarter'], k, .017, piece='glass_QL'); A += f + within(f, k // 2 * 2, 'cabin') + panes(BODY, SIDE, q, k, .7, piece='glass_QL')
    d = dict(name='door_FL', piece='door_FL'); put(BODY, SIDE, r('door front', 'door front low', 'door back', 'door top'), holes=[L['window']], guides=along(k, -.57, .46) + (bowls()[:3] if k == 0 else []), depth=.028, **d); f, q = framed(BODY, SIDE, L['window'], k, .013, **d); A += f + within(f, k // 2 * 2, 'door_FL') + panes(BODY, SIDE, q, k, .55, name='door_FL', piece='glass_FL')
    d = dict(name='slider_l', piece='slider_l'); put(BODY, SIDE, r('slide', '-slide low'), holes=[L['middle']], guides=along(k, .54, 1.465) + (bowls()[3:] if k == 0 else []), depth=.028, **d); f, q = framed(BODY, SIDE, L['middle'], k, .017, **d); A += f + within(f, k, 'slider_l') + panes(BODY, SIDE, q, k, .7, name='slider_l', piece='slider_l')
    # roof and tailgate
    A += sheet(BODY, CAP, r('glass top', 'mid roof', '-over', '-drip'), guides=over_rows() if k == 0 else [], still=walls.still if k == 0 else None, keep=.0035, **o)
    t = dict(name='trunk', piece='trunk'); put(BODY, LID, r('over', 'mid lid', 'backlight', 'mid low', 'plate', 'mid foot', '-lid low', '-tail in', '-tail top', '-post'), depth=.028, free=lambda P: mid_line(P) | near('plate')(P), **t); A += hollow(k, L, t); f, q = framed(BODY, BACK, r('backlight', 'mid light'), k, .020, half=True, **t); A += f + within(f, k, 'trunk') + panes(BODY, BACK, q, k, .7, name='trunk', piece='trunk')
    A += sheet(BODY, HIND, ring_of(L['tail low'], corner_edge(L), L['stern low'][::-1], L['stern out'][::-1]), **o)
    # bumpers
    A += bumpers(k, L, o)
    if k < 2:
        for n in ('hood side', 'seam', 'seam out', 'panel low', 'cowl', 'door front', 'door front low', 'door back', 'door top', 'slide', 'post', 'tail top', 'tail in', 'lid low', 'fender low'):
            if k == 0 or n in ('door front', 'door back', 'slide', 'seam', 'lid low', 'post'): A.append(under(BODY, L[n], .014, (.012, .007)[k]))
    return A, L


def hollow(k, L, t):
    """the hollow the number plate lies in: a floor sunk into the tailgate, and the wall round it"""
    R = ccw(BACK, ring(L, "plate", "mid plate")); deep = (.013, .005, .013)[k]; A = sheet(BODY, BACK, R, sink=deep, sag=.004, turn=.3, least=.06, **t)
    if k == 2: return A
    on = mid_line(R); f = fold(R, BODY.normal(R), BACK, deep, 'paint', on=~(on & np.roll(on, -1)), **t); return A + [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in f]


def sunk(skin, look, line, deep, **o):
    """a field that lies a little deeper than what is round it, with the wall of the step"""
    R = ccw(look, line); on = np.abs(R[:, 2]) < 1e-6; f = fold(R, skin.normal(R), look, deep, 'paint', '', o['piece'], ~(on & np.roll(on, -1))); return sheet(skin, look, R, sink=deep, **o) + [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in f]


def corner_edge(L):
    """the edge of the tailgate under the lamp, as far down as the bumper covers it"""
    e = L['lid low']; e = e[e[:, 1] > .602]; return np.vstack([e, L['stern low'][-1:]])


def bumpers(k, L, o):
    A = []; b = dict(piece='bumper_F', **o); level = lambda y, m: FACE.flat(LOW.on(FRONT, np.stack([np.linspace(0, .60, m), np.full(m, y)], 1)))
    G = [level(y, 9) for y in (.662, .640, .600, .420)] if k == 0 else [level(y, 5) for y in (.640,)] if k == 1 else []
    lo, hi = walls.BAND; A += sheet(LOW, FACE, ring_of(L['b top'], L['b end'], L['b low'], L['mid chin'][::-1], L['mouth'][::-1], *([L['mid foot b'][::-1], L['band']] if k < 2 else []), L['mid b'][::-1]), guides=G, keep=.0035, **b); A += sunk(LOW, FACE, ring_of(L['band'], L['mid band']), .009, **{**b, 'sag': (.0008, .006)[k]}) if k < 2 else []; r = dict(piece='bumper_R', **o); level = lambda y, m: HIND.flat(STERN.on(BACK, np.stack([np.linspace(0, .60, m), np.full(m, y)], 1)))
    A += sheet(STERN, HIND, ring_of(L['r top'], L['r end'], L['r low'], L['mid r'][::-1]), guides=[level(y, 7) for y in (.53, .43)] if k == 0 else [], **r)
    if k == 2: return A
    for skin, top, low, piece, s in ((LOW, 'b top', 'b low', 'bumper_F', 1), (STERN, 'r top', 'r low', 'bumper_R', -1)):   # the shelves on top, and the edges turned in below
        for name, d, y in ((top, .075, -.004), (low, .04, .012)): e = L[name]; n = skin.normal(e) * [1, 0, 1]; n = unit(n); up = np.tile([0, 1. if name == top else -1., 0], (len(e), 1)); A.append(strip(e, e - n * d + [0, y, 0], up, up, 'paint', '', piece, False))
    return A
