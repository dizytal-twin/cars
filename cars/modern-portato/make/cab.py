"""The cab: its skin (walls and the small forms on them), the lines that bound its panels, and the panels of each level.
All numbers are metres in the frame of the measuring (x back from the front axle, y up, z left), read from photographs with made/photo.py solve; notes.md says which."""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon
from scipy.interpolate import PchipInterpolator, CubicSpline
from skin import BACK, CORNER, FRONT, SIDE, TOP, Look, Skin, ccw, moved, ring_of, rounded, sheet, smooth, strip, under, unit

UP = .012                                                # photographed trucks stand a little lower than an empty one
# ---- the walls
NOSE = CubicSpline(*np.array([(.30, -1.060), (.60, -1.100), (.76, -1.1185), (.86, -1.108), (.98, -1.066), (1.10, -1.001), (1.212, -.917)]).T, bc_type=((1, -.10), (1, .802)))
GLASS = lambda y: -.917 + .802 * (y - 1.212) - .030 * np.clip((y - 1.212) * (1.80 - y), 0, None) / .0865 * .30
BUMPER = PchipInterpolator(*np.array([(.25, -1.03), (.330, -1.090), (.38, -1.140), (.45, -1.170), (.55, -1.186), (.615, -1.187), (.650, -1.176), (.672, -1.152), (.690, -1.112), (.74, -1.02)]).T)
SIDEWALL = CubicSpline(*np.array([(.25, .778), (.42, .803), (.69, .829), (.90, .8385), (1.12, .8395), (1.32, .8340), (1.50, .8030), (1.82, .7090), (2.05, .634)]).T)
ROOF = CubicSpline(*np.array([(-.60, 1.872), (-.30, 1.906), (0, 1.924), (.35, 1.931), (.90, 1.921)]).T)
REAR = CubicSpline(*np.array([(.25, .842), (.90, .851), (1.30, .853), (1.60, .840), (2.0, .800)]).T)
ARCH = [(-.392, .372), (-.374, .433), (-.311, .544), (-.227, .633), (-.135, .687), (-.034, .705), (.066, .689), (.160, .638), (.236, .561), (.313, .443), (.330, .400)]
plan = lambda z: .045 * (np.abs(z) / .55) ** 2.3        # how the front falls back towards its ends
near_arch = CubicSpline(np.radians([-20, 30, 60, 90, 120, 150, 200]), [.355, .350, .352, .365, .352, .350, .355])

PLAIN = [0]                                              # the level that is being made: far away the small forms are left out, they would only stain the light


def forms(P):
    """what stands out of the walls: the shoulder that runs round the cab, the lips of the wheel openings, the bowl behind the grip, the chamfer of the front panel, the ribs of the roof"""
    x, y, z = P.T; w = np.abs(z); front = smooth((-.72 - x) / .16); side = 1 - front
    if PLAIN[0] == 2: return 0 * x
    h = (.013 * front + .009 * side * smooth((.42 - x) / .75)) * smooth((1.112 - y) / .036) * smooth((y - .90) / .17)
    a, b = x + .030, y - .340; far = np.hypot(a, b) - near_arch(np.clip(np.arctan2(b, -a), -.3, 3.44)); h += .011 * smooth((.100 - far) / .075) * smooth((far + .10) / .03) * smooth((w - .62) / .08) * side
    d = np.hypot((x - .402) / .088, (y - 1.086) / .092); h -= .013 * smooth((1 - d) / .55) * smooth((w - .6) / .1)
    if PLAIN[0] == 0: h -= .017 * smooth((y - .866) / .030) * smooth((.9085 - y) / .003) * smooth((.62 - w) / .02) * smooth((-.8 - x) / .1)
    top = smooth((y - 1.80) / .06)
    for c in (.13, .39): h += .007 * np.exp(-((w - c - .03 * (x - .3)) / .017) ** 2) * top * smooth((x + .27) / .22) * smooth((.74 - x) / .10)
    f = np.maximum(np.abs(w - .0) - .455, np.abs(y - 1.660) - .135); f = np.where(f > -.06, np.hypot(np.maximum(w - .395, 0), np.maximum(np.abs(y - 1.660) - .075, 0)) - .06, f); h -= .014 * smooth((.075 - f) / .035) * smooth((x - .72) / .05)
    return h


def walls(P):
    x, y, z = P.T; w = np.sqrt(z * z + 1e-10); up = y > 1.212; F = np.where(up, GLASS(y), NOSE(y)); s = np.where(up, .80, np.clip(NOSE(np.clip(y, .3, 1.212), 1), -.3, 1.)); front = (F + plan(z) - x) / np.sqrt(1 + s * s)
    side = (w - SIDEWALL(np.clip(y, .2, 2.05)) + (.006 + .029 * smooth((y - 1.0) / .26)) * np.clip((.10 - x) / .85, 0, None) ** 2.4) * .985; top = y - ROOF(np.clip(x, -.9, 1.1)) + .078 * z * z; back = x - REAR(np.clip(y, .2, 2.0))
    q = rounded(front, side, .19); q = rounded(q, top, .125 + .115 * smooth((-.02 - x) / .30)); return rounded(q, back, .085)


def low(P):
    """the bumper: in front of the cab, and one with it at the doors"""
    x, y, z = P.T; w = np.sqrt(z * z + 1e-10); front = (BUMPER(np.clip(y, .25, .74)) + plan(z) * 1.02 - x) * .96; side = (w - SIDEWALL(np.clip(y, .2, 1)) + .006 * np.clip((.10 - x) / .85, 0, None) ** 2.4) * .985
    return rounded(front, side, .25)


CAB, LOW = Skin(lambda P: walls(P) - forms(P)), Skin(low)

# ---- the outlines, each a few places
WINDOW_TOP = [(-.470, 1.428), (-.362, 1.553), (-.260, 1.658), (-.187, 1.717), (-.101, 1.760), (.008, 1.784), (.175, 1.796), (.330, 1.800)]
BELT = [(.341, 1.380), (.210, 1.373), (.044, 1.355), (-.101, 1.328), (-.237, 1.288), (-.351, 1.246), (-.487, 1.190)]
DOOR_TOP = [(.385, 1.8265), (.281, 1.829), (.061, 1.822), (-.050, 1.810), (-.160, 1.787), (-.269, 1.747), (-.375, 1.679), (-.456, 1.591), (-.530, 1.488), (-.612, 1.366), (-.695, 1.237)]
DOOR_BACK = [(.160, .638), (.243, .704), (.310, .762), (.366, .820), (.390, .880), (.399, .993), (.406, 1.201), (.4185, 1.378), (.4185, 1.628), (.416, 1.790)]
DOOR_FRONT = [(-.695, 1.237), (-.712, 1.140), (-.728, 1.001), (-.738, .841), (-.741, .690)]
LAMP_OUT = [(.800, .688), (.7985, .80), (.792, .90), (.778, .975), (.756, 1.022), (.728, 1.036)]
LAMP_TOP = [(.728, 1.036), (.700, 1.032), (.655, 1.013), (.600, .969), (.551, .9105)]
LAMP_IN = [(.551, .9105), (.529, .830), (.512, .750), (.501, .688)]
VENTS = [.626, .673, .720, .767]


def arc(q, r, n=6):
    """a line of straight pieces with round corners. r: one radius for each corner, or one for all"""
    q = np.asarray(q, float); m = len(q); r = np.broadcast_to(r, m); out = []
    for i in range(m):
        p, a, b = q[i], q[i - 1], q[(i + 1) % m]; u, v = unit(a - p), unit(b - p); c = np.clip(u @ v, -1, 1); half = np.arccos(c) / 2
        if r[i] < 1e-6 or half > 1.54: out.append(p); continue
        t = min(r[i] / np.tan(half), .48 * min(np.linalg.norm(a - p), np.linalg.norm(b - p))); e = np.linspace(0, 1, n)[:, None]; s, g = p + u * t, p + v * t; k = 1 / np.sin(half); w = np.sin(half); B = [(1 - e) ** 2, 2 * e * (1 - e) * w, e ** 2]; out += list((s * B[0] + p * B[1] + g * B[2]) / sum(B))
    return np.array(out)


def lines(fine):
    """every line of the left half, as points on the skin"""
    L = {}; C = CAB; f = fine; line = lambda look, q, **k: C.line(look, q, **{'fine': f, **k}); one = lambda look, q: C.on(look, [q])[0]
    # windscreen: from the middle below, round its lower corner, up along the post, round the upper corner, to the middle above
    low_, side_, high = [(0, 1.206), (.2, 1.207), (.4, 1.2105), (.55, 1.2165)], [(.706, 1.262), (.7135, 1.300), (.711, 1.36), (.697, 1.50), (.672, 1.65), (.650, 1.735)], [(.560, 1.790), (.42, 1.7945), (.2, 1.7965), (0, 1.797)]
    q = np.array(low_ + [(.650, 1.2235), (.688, 1.236)] + side_ + [(.628, 1.773), (.600, 1.7855)] + high); from scipy.interpolate import splev, splprep
    t, u = splprep(q.T, s=0, k=3); cuts = {n: u[i] for n, i in dict(hood=4, low=5, top=12).items()}; part = lambda a, b: np.stack(splev(np.linspace(a, b, 60), t), 1)
    hl, pl, pt = (one(FRONT, np.stack(splev(cuts[n], t))) for n in ('hood', 'low', 'top'))
    L['glass low'] = line(FRONT, part(0, cuts['hood']), ends=(None, hl), straight=True); L['glass corner'] = line(FRONT, part(cuts['hood'], cuts['low']), ends=(hl, pl), straight=True); L['glass side'] = line(FRONT, part(cuts['low'], cuts['top']), ends=(pl, pt), straight=True); L['glass top'] = line(FRONT, part(cuts['top'], 1), ends=(pt, None), straight=True)
    # the front: hood, panel, lamps
    top, pan, bo, bi = (one(FRONT, p) for p in (LAMP_OUT[-1], LAMP_IN[0], LAMP_OUT[0], LAMP_IN[-1])); hh = one(FRONT, (.676, 1.0225))
    outer = C.line(FRONT, LAMP_TOP, fine=f * .5, ends=(top, pan)); L['lamp out'] = line(FRONT, LAMP_OUT, ends=(bo, top)); k = int(np.argmin(np.linalg.norm(outer - hh, axis=1))); k = min(max(k, 1), len(outer) - 2); hh = outer[k]; L['lamp corner'], L['lamp hood'] = outer[:k + 1], outer[k:]; L['lamp in'] = line(FRONT, LAMP_IN, ends=(pan, bi)); L['lamp low'] = line(FRONT, [(.501, .688), (.65, .688), (.800, .688)], ends=(bi, bo))
    L['hood side'] = line(FRONT, [FRONT.flat(hh), (.690, 1.060), (.699, 1.105), (.694, 1.160), FRONT.flat(hl)], ends=(hh, hl)); L['seam'] = line(FRONT, [(.551, .9105), (.4, .9105), (.2, .9105), (0, .9105)], ends=(pan, None)); L['panel low'] = line(FRONT, [(0, .688), (.25, .688), (.501, .688)], ends=(None, bi))
    # door
    gt, be = one(SIDE, DOOR_FRONT[0]), one(SIDE, DOOR_FRONT[-1]); foot = one(SIDE, (-.731, .390)); a0, a1 = one(SIDE, ARCH[0]), one(SIDE, DOOR_BACK[0]); s_ = one(SIDE, (.186, .614))
    L['door front'] = line(SIDE, DOOR_FRONT, ends=(gt, be)); L['door front low'] = line(SIDE, [DOOR_FRONT[-1], (-.738, .517), (-.731, .390)], ends=(be, foot)); L['door foot'] = line(SIDE, [(-.731, .390), ARCH[0]], ends=(foot, a0), straight=True)
    arch = C.on(SIDE, np.stack(splev(np.linspace(0, 1, 400), splprep(np.array(ARCH).T, s=0)[0]), 1)); ia, ib = (int(np.argmin(np.linalg.norm(arch - p, axis=1))) for p in (a1, s_)); from skin import picked
    a1, s_ = arch[ia], arch[ib]; a0 = arch[0]; cutp = lambda Q: Q[picked(Q, f)]; L['door foot'][-1] = a0; L['arch door'], L['arch mid'], L['arch low'] = cutp(arch[:ia + 1]), cutp(arch[ia:ib + 1]), cutp(arch[ib:])
    corner = arc([DOOR_BACK[-3], (.4155, 1.8265), DOOR_TOP[1]], [0, .034, 0])[1:-1]; L['door back'] = line(SIDE, DOOR_BACK, ends=(a1, None)); L['door corner'] = line(SIDE, corner, straight=True); L['door top'] = line(SIDE, DOOR_TOP, ends=(None, gt)); L['door corner'] = np.vstack([L['door back'][-1:], L['door corner'][1:-1], L['door top'][:1]])
    # window of the door, with the black triangle that carries the mirror
    v0, v1 = one(SIDE, BELT[-1]), one(SIDE, WINDOW_TOP[0]); L['belt'] = line(SIDE, BELT, ends=(None, v0)); L['window front'] = line(SIDE, [BELT[-1], WINDOW_TOP[0]], ends=(v0, v1), straight=True); L['window top'] = line(SIDE, WINDOW_TOP, ends=(v1, None)); rear = arc([(.200, 1.7965), (.3685, 1.8015), (.341, 1.380), (.210, 1.373)], [0, .016, .010, 0])[1:-1]; L['window back'] = np.vstack([L['window top'][-1:], line(SIDE, rear, straight=True)[1:-1], L['belt'][:1]])
    L['triangle'] = np.vstack([v1, line(SIDE, arc([WINDOW_TOP[0], (-.500, 1.478), (-.680, 1.231), (-.602, 1.181), (-.551, 1.166), (-.523, 1.171), BELT[-1]], [0, .010, .006, .05, .03, .03, 0])[1:-1], straight=True), v0])
    L['quarter'] = line(SIDE, arc([(.434, 1.8215), (.606, 1.8245), (.637, 1.500), (.622, 1.480), (.508, 1.388), (.478, 1.378), (.4365, 1.377)], [.012, .034, .02, .02, .03, .03, .006]), straight=True); L['quarter'] = np.vstack([L['quarter'], line(SIDE, [arc([(.434, 1.8215), (.606, 1.8245), (.637, 1.5), (.622, 1.48), (.508, 1.388), (.478, 1.378), (.4365, 1.377)], [.012, .034, .02, .02, .03, .03, .006])[k] for k in (-1, 0)], straight=True)[1:-1]])
    # cowl, roof, back
    L['cowl'] = line(CORNER, [CORNER.flat(gt), CORNER.flat((gt + pl) / 2) + [0, .004], CORNER.flat(pl)], ends=(gt, pl)); L['lamp side'] = line(CORNER, [CORNER.flat(bo), CORNER.flat((bo + be) / 2) + [0, .001], CORNER.flat(be)], ends=(bo, be))
    t3 = one(SIDE, (.782, 1.852)); L['roof side'] = line(SIDE, [SIDE.flat(pt), (-.24, 1.824), (-.10, 1.853), (.10, 1.868), (.40, 1.873), (.68, 1.868), (.782, 1.852)], ends=(pt, t3)); L['roof back'] = line(TOP, [TOP.flat(t3), (.792, .52), (.795, .3), (.796, 0)], ends=(t3, None))
    c3 = one(SIDE, (float(REAR(.614)) - .024, .614)); L['post'] = line(SIDE, [(.782, 1.852), (.808, 1.70), (.820, 1.55), (.829, 1.3), (.828, .9), SIDE.flat(c3)], ends=(t3, c3)); L['post low'] = line(SIDE, [SIDE.flat(c3), (.817, .425)], ends=(c3, None), straight=True)
    L['press'] = line(SIDE, [SIDE.flat(c3), (.5, .614), SIDE.flat(s_)], ends=(c3, s_), straight=True); L['foot'] = line(SIDE, [SIDE.flat(L['arch low'][-1]), SIDE.flat(L['post low'][-1])], ends=(L['arch low'][-1], L['post low'][-1]), straight=True)
    L['back middle'] = line(BACK, [(0, BACK.flat(L['roof back'][-1])[1]), (0, .425)], ends=(L['roof back'][-1], None), straight=True); L['back foot'] = line(BACK, [(0, .425), BACK.flat(L['post low'][-1])], ends=(L['back middle'][-1], L['post low'][-1]), straight=True)
    w = arc([(0, 1.827), (.40, 1.8195), (.484, 1.775), (.482, 1.62), (.452, 1.505), (0, 1.491)], [0, .07, .05, .10, .055, 0], 8); L['back window'] = line(BACK, w[1:-1] if False else w, straight=True)
    # bumper
    B = LOW; g = f; b = lambda look, q, **k: B.line(look, q, **{'fine': g, **k}); on = lambda look, q: B.on(look, [q])[0]
    m, j = on(FRONT, (.60, .690)), on(SIDE, (-.741, .690)); e = on(SIDE, (-.731, .390)); L['b top'] = b(FRONT, [(0, .690), (.3, .690), (.60, .690)], ends=(None, m)); L['b top corner'] = b(CORNER, [CORNER.flat(m), CORNER.flat(on(FRONT, (.76, .690))), CORNER.flat(j)], ends=(m, j)); L['b end'] = b(SIDE, [(-.741, .690), (-.738, .517), (-.731, .390)], ends=(j, e))
    lo = on(FRONT, (.60, .323)); L['b low'] = b(FRONT, [(0, .353), (.25, .349), (.42, .336), (.52, .325), (.60, .323)], ends=(None, lo)); L['b low corner'] = b(CORNER, [CORNER.flat(lo), CORNER.flat(on(FRONT, (.70, .330))), CORNER.flat(on(FRONT, (.755, .350))), CORNER.flat(e)], ends=(lo, e))
    U, D = arc([(0, .545), (.445, .545), (.525, .588), (.60, .5925)], [0, .05, .05, 0]), arc([(0, .402), (.40, .402), (.54, .438), (.60, .4500)], [0, .06, .05, 0]); u1, d1 = on(FRONT, U[-1]), on(FRONT, D[-1]); L['mouth top'] = b(FRONT, U, ends=(None, u1), straight=True); L['mouth low'] = b(FRONT, D, ends=(None, d1), straight=True)
    L['mouth end'] = b(FRONT, arc([(.60, .5925), (.757, .602), (.748, .480), (.60, .4500)], [0, .022, .045, 0]), ends=(u1, d1), straight=True)
    zero = lambda P: P * np.array([1, 1, np.where(True, 1, 1)]); L = {n: np.array(p) for n, p in L.items()}
    for n in ('glass low', 'glass top', 'seam', 'panel low', 'roof back', 'back middle', 'back foot', 'back window', 'b top', 'b low', 'mouth top', 'mouth low'): p = L[n]; p[np.abs(p[:, 2]) < 1e-4, 2] = 0
    mid = lambda skin, a, b_: skin.line(FRONT, [FRONT.flat(a), FRONT.flat(b_)], fine=f, straight=True, ends=(a, b_)); L['mid glass'] = mid(CAB, L['glass top'][-1], L['glass low'][0]); L['mid hood'] = mid(CAB, L['glass low'][0], L['seam'][-1]); L['mid panel'] = mid(CAB, L['seam'][-1], L['panel low'][0]); L['mid roof'] = CAB.line(TOP, [TOP.flat(L['glass top'][-1]), TOP.flat(L['roof back'][-1])], fine=f, straight=True, ends=(L['glass top'][-1], L['roof back'][-1]))
    L['mid bumper'] = mid(LOW, L['b top'][0], L['mouth top'][0]); L['mid chin'] = mid(LOW, L['mouth low'][0], L['b low'][0]); k = L['back window']; L['mid back high'] = CAB.line(BACK, [BACK.flat(L['roof back'][-1]), BACK.flat(k[0])], fine=f, straight=True, ends=(L['roof back'][-1], k[0])); L['mid back low'] = CAB.line(BACK, [BACK.flat(k[-1]), BACK.flat(L['back middle'][-1])], fine=f, straight=True, ends=(k[-1], L['back middle'][-1])); L['mid back glass'] = CAB.line(BACK, [BACK.flat(k[-1]), BACK.flat(k[0])], fine=f, straight=True, ends=(k[-1], k[0]))
    L['split'] = LOW.line(FRONT, [(.60, .690), (.60, .5925)], fine=f, straight=True, ends=(m, u1)); L['split low'] = LOW.line(FRONT, [(.60, .4500), (.60, .323)], fine=f, straight=True, ends=(d1, lo)); L['rocker'] = line(SIDE, [SIDE.flat(a0), (-.400, .330), (-.722, .338), SIDE.flat(foot)], ends=(a0, foot), straight=True); return L


mid_line = lambda P: np.abs(P[:, 2]) < 1e-6
LEVEL = [dict(fine=.0013, sag=.0024, turn=.17, least=.022), dict(fine=.006, sag=.009, turn=.42, least=.07), dict(fine=.019, sag=.026, turn=1.1, least=.2)]


def framed(skin, look, ring, k, inset, role='trim', name='', piece='shell', half=False):
    """a rubber round a pane -> its parts and the line within, where the pane begins. half: the pane goes on beyond the middle of the car"""
    g = Polygon(look.flat(ccw(look, ring))); g = g.union(affinity.scale(g, -1, 1, origin=(0, 0))).buffer(1e-6) if half else g; g = g.buffer(-inset, quad_segs=6); g = g.intersection(shapely.box(0, -9, 9, 9)) if half else g
    g = max(g.geoms, key=lambda q: q.area) if hasattr(g, 'geoms') else g; q = np.array(g.simplify(LEVEL[k]['fine'] * .8).exterior.coords)[:-1]; e = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1); q = np.concatenate([a + (b - a) * np.linspace(0, 1, int(np.ceil(l / .3)) + 1)[:-1, None] for a, b, l in zip(q, np.roll(q, -1, 0), e) if l > 1e-5]); Q = skin.on(look, q); Q[np.abs(q[:, 0]) < 2e-6, 2 if look is not SIDE else 0] *= 0 if half else 1
    if not half: return sheet(skin, look, ring, holes=[Q], role=role, name=name, piece=piece, sag=LEVEL[k]['sag'] * 1.5, turn=.5, least=.05), Q
    R, on = ccw(look, ring), lambda P: np.abs(P[:, 2]) < 1e-6; R = np.roll(R, -starts(on(R)), 0); Q = ccw(look, Q); Q = np.roll(Q, -starts(on(Q)), 0); return sheet(skin, look, np.vstack([R, Q[::-1]]), role=role, name=name, piece=piece, sag=LEVEL[k]['sag'] * 1.5, turn=.5, least=.05), Q


def within(f, k, name):
    """the same frame as it is seen from the seats"""
    return [dict(p, role='interior', P=p['P'] - p['N'] * .005, N=-p['N'], F=p['F'][:, ::-1], name=name, piece='shell') for p in f] if k == 0 else []


def starts(on):
    """a line that lies partly in the middle of the car: where it leaves it"""
    i = np.arange(len(on)); return int(i[on & ~np.roll(on, -1)][0])


def panes(skin, look, q, k, tint, name='', piece='', **more): return [dict(p, tint=np.full(len(p['P']), tint)) for p in sheet(skin, look, q, role='glass', name=name, piece=piece, **{**{n: LEVEL[k][n] for n in ("sag", "turn", "least")}, **more})]


def guided(look, k):
    """the lines the triangles follow on each side the cab is looked at from"""
    if k > 1: return []
    n = k == 0; lo, hi = {FRONT: (0, .9), SIDE: (-1.1, .9), CORNER: (-.6, .2), TOP: (-.6, .9), BACK: (0, .9)}[look]; level = lambda y, step: np.stack([np.linspace(lo, hi, int((hi - lo) / step) + 1), np.full(int((hi - lo) / step) + 1, y)], 1); G = []
    if look in (FRONT, SIDE, CORNER): G += [level(y, (.045 if n else .11) if look is CORNER else .15 if n else .45) for y in ((1.072, 1.0885, 1.100, 1.118) if n else (1.074, 1.112))]
    if look is SIDE and n: G += [level(y, .2) for y in (.945, 1.02)]
    if look is FRONT and n: G += [level(y, .10) for y in (.862, .879, .894, 1.02)]
    if look is SIDE:
        for d in ((.028, .052, .078, .104) if n else ()): a = np.radians(np.arange(-15, 196, 9 if n else 25)); r = near_arch(a) + d; G.append(np.stack([-.030 - r * np.cos(a), .340 + r * np.sin(a)], 1))
        if n:
            for d in (1.04, .74, .44): t = np.linspace(0, 2 * np.pi, 17); G.append(np.stack([.402 + .088 * d * np.cos(t), 1.086 + .092 * d * np.sin(t)], 1))
            G += [level(y, .12) for y in (1.840, 1.857)] + [np.stack([np.full(8, x), np.linspace(.65, 1.82, 8)], 1) for x in (.775, .802)]
    if look is TOP:
        x = np.linspace(-.24, .72, 6)
        for c in ((.13, .39) if n else ()): G += [np.stack([x, c + .03 * (x - .3) + d], 1) for d in (-.034, -.017, 0, .017, .034)]
        if n: G += [np.stack([x, np.full(6, z)], 1) for z in ()]
    if look is BACK and n:
        for d in (.045, .058, .070): G.append(np.array(shapely.box(-.395, 1.585, .395, 1.735).buffer(.06 + d, quad_segs=5).exterior.coords))
        G += [level(y, .12) for y in (1.875, 1.855)] + [np.stack([np.full(5, z), np.linspace(.5, 1.45, 5)], 1) for z in (.79, .768)]
    return G


def low_guides(look, k):
    if k > 1: return []
    lo, hi = ((0, .6) if look is FRONT else (-.6, .1)); return [np.stack([np.linspace(lo, hi, (6 if look is FRONT else 13) if k == 0 else 4), np.full((6 if look is FRONT else 13) if k == 0 else 4, y)], 1) for y in ((.679, .666, .650, .630, .60, .42) if k == 0 else (.665, .635))]


def build(k):
    """the panels of the left half that have a twin on the right, all in the frame of the measuring"""
    PLAIN[0] = k; v = LEVEL[k]; L = lines(v['fine']); gap = (.0021, 0, 0)[k]; A = []; r = lambda *n: ring_of(*[L[i[1:]][::-1] if i[0] == '-' else L[i] for i in n]); put = lambda *a, **q: A.extend(sheet(*a, **{**{n: v[n] for n in ('sag', 'turn', 'least')}, 'gap': gap, 'wall': k == 0, 'free': mid_line, 'guides': guided(a[1], k), **q})); door = dict(name='door_FL', piece='door_FL')
    line_of = lambda *n: np.concatenate([L[n[0]], *[L[i][1:] for i in n[1:]]])
    # front
    put(CAB, FRONT, r('glass low', '-hood side', '-lamp hood') if False else ring_of(L['glass low'], L['hood side'][::-1], L['lamp hood'], L['seam'], L['mid hood'][::-1]), piece='hood', keep=.013)
    put(CAB, FRONT, ring_of(L['seam'], L['mid panel'], L['panel low'], L['lamp in'][::-1]), piece='grille')
    put(CAB, CORNER, ring_of(L['cowl'], L['glass corner'][::-1], L['hood side'][::-1], L['lamp corner'][::-1], L['lamp out'][::-1], L['lamp side'], L['door front'][::-1]), piece='shell')
    g = ring_of(L['glass low'], L['glass corner'], L['glass side'], L['glass top'], L['mid glass']); f, q = framed(CAB, FRONT, g, k, .012, half=True); A += f + within(f, k, 'cabin')
    if k < 2: f, q = framed(CAB, FRONT, q, k, .028, 'gloss', piece='glass_F', half=True); A += f + within(f, k, 'cabin')
    A += panes(CAB, FRONT, q, k, .32, piece='glass_F')
    # side
    side = ring_of(L['glass side'], L['roof side'], L['post'], L['press'], L['arch mid'][::-1], L['door back'], L['door corner'], L['door top'], L['cowl']); seams = np.concatenate([L['roof side'], L['post'], L['glass side'][:0]]); on = lambda P: np.array([np.linalg.norm(seams - p, axis=1).min() < 1e-6 for p in P])
    put(CAB, SIDE, side, holes=[L['quarter']], free=on); f, q = framed(CAB, SIDE, L['quarter'], k, .013, piece='glass_QL'); A += f + panes(CAB, SIDE, q, k, .8, piece='glass_QL')
    ps = L['post low']; put(CAB, SIDE, ring_of(L['press'], L['arch low'], L['foot'], ps[::-1]), free=lambda P: np.array([np.linalg.norm(ps - p, axis=1).min() < 1e-6 for p in P]))
    put(CAB, SIDE, ring_of(L['door foot'], L['rocker']))
    opening = ring_of(L['triangle'][::-1], L['window top'], L['window back'], L['belt']) if False else ring_of(L['window top'], L['window back'], L['belt'], L['triangle'][::-1])
    put(CAB, SIDE, ring_of(L['door front'], L['door front low'], L['door foot'], L['arch door'], L['door back'], L['door corner'], L['door top']), holes=[opening], depth=.0315, **{**door, 'gap': (.0021, .0045, 0)[k]})
    f, q = framed(CAB, SIDE, ring_of(L['window top'], L['window back'], L['belt'], L['window front']), k, .013, **door); A += f + within(f, k, 'door_FL') + panes(CAB, SIDE, q, k, .6, name='door_FL', piece='glass_FL')
    A += sheet(CAB, SIDE, ring_of(L['window front'], L['triangle']), role='trim', sag=.004, turn=.3, least=.05, **door)
    # roof and back
    A += sheet(CAB, TOP, ring_of(L['glass top'], L['mid roof'], L['roof back'][::-1], L['roof side'][::-1]), sag=v['sag'], turn=v['turn'], least=v['least'], guides=guided(TOP, k))
    w = L['back window']; A += sheet(CAB, BACK, ring_of(L['roof back'], L['mid back high'], w, L['mid back low'], L['back foot'], ps[::-1], L['post'][::-1]), sag=v['sag'], turn=v['turn'], least=v['least'], guides=guided(BACK, k))
    f, q = framed(CAB, BACK, ring_of(w, L['mid back glass']), k, .016, piece='glass_R', half=True); A += f + panes(CAB, BACK, q, k, .8, piece='glass_R')
    # bumper, in three pieces of one skin
    b = dict(piece='bumper_F', sag=v['sag'], turn=v['turn'], least=v['least'])
    A += sheet(LOW, FRONT, ring_of(L['b top'], L['split'], L['mouth top'][::-1], L['mid bumper'][::-1]), guides=low_guides(FRONT, k), **b); A += sheet(LOW, FRONT, ring_of(L['mouth low'], L['split low'], L['b low'][::-1], L['mid chin'][::-1]), guides=low_guides(FRONT, k), **b)
    A += sheet(LOW, CORNER, ring_of(L['split'][::-1], L['b top corner'], L['b end'], L['b low corner'][::-1], L['split low'][::-1], L['mouth end'][::-1]), guides=low_guides(CORNER, k), **b)
    if k == 1: A.append(under(CAB, L['seam'], .0035, -.0025, 'dark', piece='hood'))
    # the bottoms of the joints, and the folded edges below
    if k < 2:
        d = .010 if k == 0 else .006; w = .016
        for n, closed, nm in (('hood side', 0, ''), ('lamp hood', 0, ''), ('lamp corner', 0, ''), ('lamp out', 0, ''), ('lamp in', 0, ''), ('seam', 0, ''), ('panel low', 0, ''), ('cowl', 0, ''), ('lamp side', 0, ''), ('door front', 0, ''), ('door front low', 0, ''), ('door foot', 0, ''), ('door back', 0, ''), ('door corner', 0, ''), ('door top', 0, ''), ('press', 0, ''), ('glass low', 0, ''), ('glass corner', 0, '')): A += [under(CAB, L[n], w, .030 if n == 'seam' else d + .002, 'dark')] if k == 0 or n.startswith('door') else []
        ends = line_of('b low', 'b low corner'); N = LOW.normal(ends); A.append(strip(ends, ends - N * .035, N * .2 + [0, -1, 0], N * .2 + [0, -1, 0], 'paint', '', 'bumper_F', False)); top = line_of('b top', 'b top corner'); A.append(strip(top - [0, .005, 0], top + [.06, -.009, 0], np.tile([0, 1., 0], (len(top), 1)), np.tile([0, 1., 0], (len(top), 1)), 'dark', '', 'bumper_F', False))
    return A, L
