"""What is not cut from the skin: the facets in the grille, mirrors, handles, plates, pipes, wheels, the wheel houses and the pan, what an open door shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import HUB, RADIUS, TYRE
import bits
import panels
import wheels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest, curve
from panels import ARCH, GRIP, LONG
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = {h: dict(radius=RADIUS, width=TYRE[h], rim=.2420, face=.097, hub=.029, disc=.150 if h == 'F' else .142) for h in 'FR'}  # 18 inch
# one of the five petals of the wheel as one sees it from outside when it points down: (how far below the axle, how far aside, how far behind the face), metres, read from a picture taken square from the side. Two straight outer edges that spread to the rim, a flat face, and within it a leaf-shaped hollow with a bevelled edge round one long slot
OUTER = [(.038, .031, .004), (.080, .0445, .001), (.125, .0600, 0), (.175, .0772, 0), (.2215, .0930, 0), (.2335, .0550, 0), (.2385, .0200, 0), (.2395, 0, 0)]
LEAF = [(.044, .0190, .006), (.076, .0235, .002), (.115, .0315, .001), (.160, .0430, .001), (.200, .0470, .001), (.2240, .0375, .001), (.2315, .0170, .001), (.2330, 0, .001)]
SLOT = [(.0930, 0, .020), (.1000, .0100, .022), (.1180, .0155, .024), (.1500, .0215, .025), (.1900, .0260, .026), (.2080, .0245, .026), (.2130, .0110, .026), (.2135, 0, .026)]
BOLT, NUT = .0575, .0122  # the five bolts lie at the foot of the leaves
PLATE = dict(F=(-.945, .443), R=(3.800, .818))  # x and y of the middle of their faces
MIRROR = dict(at=(.760, 1.085, .930), size=(.170, .077, .118), foot=(.655, 1.000, .046))  # the middle of its glass; how deep, half its height, half its width; where its foot stands on the door (x, y) and half how long it is there
PIPE = dict(at=(3.620, .232, -.500), radius=.024)  # the end of the exhaust: under the bumper and bent down, so that one does not see it from behind; on which side is a guess
BADGE = dict(front=(.657, .094, .0435), lid=(.996, .066, .0335))  # where the maker's badge sits: only a plain oval (y, half its width, half its height)
FLAP = [(2.937, .861), (2.941, .872), (2.953, .8785), (3.03, .883), (3.103, .8835), (3.116, .879), (3.122, .868), (3.136, .782), (3.134, .765), (3.122, .755), (3.04, .7485), (2.966, .7485), (2.951, .754), (2.944, .768)]  # the square flap of the tank with round corners, on the left (x, y)
SENSORS = [(.619, .544), (.238, .544)]  # the four eyes of the parking aid in the rear bumper (z, y)

def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.35), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2))), tail=View(K, b, Z, Y, lambda P: (P[..., 0] > 3.60) & (P[..., 1] < 1.05) & (row > S.row(6.98))))


def few(q, fine):
    """a closed line in space with fewer points"""
    n = len(q); half = n // 2; a = panels.picked(q[:half + 1], fine); b = panels.picked(np.vstack([q[half:], q[:1]]), fine); return [*a[:-1], *[half + i for i in b[:-1]]]


# ---- in front
# what stands in the grille, read from the picture taken square from the front: three bright bars on each side. Two thirds of the way in each has a step: the outer part ends in a point below, the inner one runs on level behind the badge. (z, lower edge, upper edge)
BARS = [([(.455, .727, .731), (.422, .708, .716), (.389, .696, .7135), (.326, .686, .712), (.262, .681, .7125)], [(.262, .681), (.222, .675), (.250, .706), (.262, .7125)], [(.250, .706), (.222, .675), (.199, .682), (.199, .7045)], [(.199, .682, .7045), (.137, .680, .703), (.069, .680, .700), (0, .680, .699)]),
        ([(.395, .676, .679), (.375, .661, .6735), (.349, .648, .671), (.299, .640, .666), (.224, .628, .660)], [(.224, .628), (.184, .621), (.211, .653), (.224, .660)], [(.211, .653), (.184, .621), (.161, .627), (.161, .6525)], [(.161, .627, .6525), (.100, .625, .652), (0, .625, .650)]),
        ([(.322, .619, .622), (.298, .600, .616), (.260, .586, .610), (.198, .574, .6045)], [(.198, .574), (.145, .563), (.171, .598), (.198, .6045)], [(.171, .598), (.145, .563), (.124, .570), (.124, .596)], [(.124, .570, .596), (.075, .569, .594), (0, .569, .593)])]
SLATS = [[(.470, .333), (.35, .329), (0, .326)]]  # the ledge in the lower opening
POSTS = [.13, .27]  # and the uprights behind it


def jewels(S, R, level):
    """what stands in the grille and in the opening below it: three bright bars with a step in each, dark ledges over them, and one ledge with uprights below"""
    front = views(S)['front']; out = []; way = np.array([-1., 0, 0]); half = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    if level == 2: return []  # at the second level the floor of the opening lies in the skin: there all of it stands before that
    def hole_(k): P = S.ring.at(np.array(R[k].exterior.coords))[0]; return biggest(Polygon(P[:, [2, 1]]).buffer(0)).buffer(-.0025).union(Polygon(P[:, [2, 1]]).buffer(0) & Polygon([(0, 0), (.004, 0), (.004, 1), (0, 1)])).simplify(.0012) & half if level == 0 else biggest(Polygon(P[:, [2, 1]]).buffer(0).buffer(-.003).simplify(.004) & half)
    def place(q, back): P, _ = S.ring.at(front(np.array(q, float))); return P + np.stack([np.asarray(back), 0 * np.asarray(back), 0 * np.asarray(back)], -1)
    def patch(role, hole, q, back):
        """a flat piece given by three or four places (z, y) and how deep each lies, as far as it lies in the opening"""
        q = np.array(q, float); C = np.linalg.lstsq(np.c_[q, np.ones(len(q))], np.array(back, float), rcond=None)[0]; g = Polygon(q).buffer(0) & hole
        for p in getattr(g, 'geoms', [g]):
            if p.geom_type != 'Polygon' or p.area < 3e-6: continue
            v = np.array(p.exterior.coords)[:-1]; P = place(v, np.c_[v, np.ones(len(v))] @ C); P[v[:, 0] < 1e-6, 2] = 0; n = np.linalg.svd(P - P.mean(0))[2][2]; n = n if n @ way > 0 else -n; out.append(dict(role=role, P=P, N=np.tile(n, (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, n), name='front', part='grille'))
    def bar(role, hole, line, low, high, back0, back1):
        """a strip along a line, from `low` to `high` above it"""
        q = np.array(line, float)
        for a, b in zip(q, q[1:]): patch(role, hole, [(a[0], a[1] + low), (b[0], b[1] + low), (b[0], b[1] + high), (a[0], a[1] + high)], [back0, back0, back1, back1])
    G, M = hole_('grille'), hole_('mouth')
    for outer, point, start, inner in BARS:  # each leans: its foot stands before its upper edge; the inner part lies a little deeper, and that is the step one sees
        if level: outer, inner = [outer[0], outer[2], outer[-1]], [inner[0], inner[-1]]
        for line, d in ((outer, 0), (inner, .007)):
            for a, b in zip(line, line[1:]):
                patch('chrome', G, [(a[0], a[1]), (b[0], b[1]), (b[0], b[2]), (a[0], a[2])], [.006 + d, .006 + d, .016 + d, .016 + d])
                if level == 0: patch('slat', G, [(a[0], a[2]), (b[0], b[2]), (b[0], b[2] + .007), (a[0], a[2] + .007)], [.016 + d, .016 + d, .040, .040]); patch('slat', G, [(a[0], a[1]), (b[0], b[1]), (b[0], b[1] - .005), (a[0], a[1] - .005)], [.006 + d, .006 + d, .035, .035])
        patch('chrome', G, point, [.006, .006, .016, .016]); patch('chrome', G, start, [.022, .009, .013, .023])
    for line in SLATS:
        bar('ridge', M, line, 0, .009, .008, .010)
        if level == 0: bar('slat', M, line, .009, .014, .010, .034)
    if level == 0:
        for z in POSTS: patch('ridge', M, [(z - .003, .29), (z + .003, .29), (z + .003, .36), (z - .003, .36)], [.020] * 4)
    return out


# ---- fittings
def mirror(S, level):
    """a shell with flat faces and round edges, broad at the car and lower at its outer end, black below, on a flat black foot"""
    at, (L, h, w), (x, y, long) = np.array(MIRROR['at']), MIRROR['size'], MIRROR['foot']; m, n = ((5, 14), (3, 8), (3, 8))[level]; s = np.sin(np.linspace(0, np.pi / 2, m)); t = np.arange(n + 1) * 2 * np.pi / n; sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; name = 'doorF'
    def ring(s, grow=1.):
        k = (1 - s ** 2.7) ** .55 * grow; a, b = sgn(np.sin(t), .62), sgn(np.cos(t), .60)
        return np.stack([at[0] - L * s + .030 * b * (1 - s) + .008 * a * (1 - s), at[1] + h * k * a * (1 - .20 * b) - .012 * b * k - .012 * s, at[2] + w * k * b - .022 * s], -1)
    G = np.stack([ring(v) for v in s], 1); mid = at - [L * .35, 0, 0]; up = sgn(np.sin(t), .62); low = np.nonzero(up <= -.62)[0]; order = np.r_[low[-1]:n + 1, 1:low[0] + 1]; out = lambda P: P - mid; back = lambda P: np.tile([1., 0, 0], (len(P), 1))
    parts = [bits.sheet('paint', G[order], name=name, out=out), bits.sheet('gloss', G[low[0]:low[-1] + 1], name=name, out=out)]; lip = np.stack([ring(0), ring(0, .95) + [-.001, 0, 0], ring(.05, .92)], 1); parts.append(bits.sheet('gloss', lip, name=name, out=lambda P: back(P) + (mid - P) * 3)); face = ring(.045, .925); c = face[:-1].mean(0); parts.append(bits.sheet('mirror', np.stack([face, np.tile(c, (n + 1, 1))], 1), name=name, out=back))
    if level == 0:  # the strip of the indicator on its front, round to the outer side
        v = np.linspace(.42, .93, 7); k = (1 - v ** 2.7) ** .55; eye = lambda a: np.stack([at[0] - L * v + .030 * (1 - v), at[1] + h * k * a - .012 * k - .012 * v, at[2] + w * k - .022 * v], -1); G = np.stack([eye(-.02), eye(.16)], 1); d = unit(G - (at - [L * .2, 0, w * .2])); parts.append(bits.sheet('swoosh', G + d * .0022, name=name, out=out))
    X, N = S.body.at(S.body.uv(bits.lift(S, np.array([[x, y]])))); X, N = X[0], N[0]; end = at + [-L * .40, -h * .50, -w * .35]; k = np.linspace(0, 1, (4, 2, 2)[level])[:, None]; go = (X - N * .016) * (1 - k) + end * k
    parts.append(bits.tube('gloss', go, [1, 0, 0], unit(np.cross(end - X, [1., 0, 0])), long + (.052 - long) * k[:, 0] ** .7, np.interp(k[:, 0], [0, 1], [.024, .018]), .6, (8, 6, 6)[level], name)); return parts


def disc(K, chart, view, at, grow, name, role, by, region, part='badge'):
    """a flat oval patch on the skin in the middle of the car: its left half. at: (y, half its width, half its height)"""
    y, a, b = at; t = np.linspace(-np.pi / 2, np.pi / 2, 13); g = Polygon(view(np.maximum(np.stack([(a - grow) * np.cos(t), y + (b - grow) * np.sin(t)], 1), [1e-4, -9]))).buffer(0) & region; k = len(K.parts); K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=by, follow=False, name=name); K.parts[k:] = [dict(p, part=part) for p in K.parts[k:]]


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    two += jewels(S, R, level) + of('mirror', mirror(S, level))
    K = Sheets(S, .5, 0, 1, 0, 2e-4, .004)
    if level < 2:
        disc(K, 'ring', V['front'], BADGE['front'], 0, 'front', 'chrome', -.003, R['grille']); disc(K, 'ring', V['front'], BADGE['front'], .008, 'front', 'gloss', -.0045, R['grille'])
        if level == 0: disc(K, 'body', V['tail'], BADGE['lid'], 0, 'lid', 'chrome', -.0015, B['lid']); disc(K, 'body', V['tail'], BADGE['lid'], .005, 'lid', 'gloss', -.0025, B['lid'])
    for x in ((2.634, 2.652),): P, N = S.body.at(V['top'](np.array([[a, z] for a in x for z in (.002, .10, .20)]))); P, N = P - N * .012, N.copy(); P[[0, 3], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, N[0]), name='back', piece='lamp', part='stop'))  # the third brake lamp, behind the upper edge of the rear glass
    two += K.parts; front = bits.plate(PLATE['F'], True, name='front', deep=.070); rear = [dict(p, piece='plate') for p in bits.plate(PLATE['R'], False, name='lid', deep=.030)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        if level == 0: x, y, z = PIPE['at']; d = unit(np.array([.85, -.30, 0])); c = np.array([x, y, z]); one += [dict(p, part='exhaust') for p in (bits.tube('iron', np.stack([c - d * .16, c]), [0, 0, 1], np.cross(d, [0, 0, 1.]), PIPE['radius'], PIPE['radius'], 1., 10, 'rear'), bits.tube('void', np.stack([c, c + d * .001]), [0, 0, 1], np.cross(d, [0, 0, 1.]), PIPE['radius'] * .85, PIPE['radius'] * .85, 1., 10, 'rear'))]
        two += [dict(p, part='handle') for h in 'FR' for p in bits.handle(S, *GRIP[h], 'door' + h, fine, LONG, 'chrome')]; one += [dict(p, part='fin', role='gloss') for p in bits.fin(S, 2.47, fine=fine, long=.150, tall=.056, half=.026)] + ([dict(p, part='wiper') for p in wipers(S, fine)] if level == 0 else [])
    if level == 0: K = Sheets(S, .2, 0, 1, 0, .0006, .002); g = Polygon(V['flank'](dense(FLAP))).buffer(0).simplify(.0006); K.ribbon('gloss', 'body', np.array(g.exterior.coords), .0036, -.0026, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if not p.get('right')]
    if level == 0:
        t = np.arange(9) * np.pi / 4
        for z, y in SENSORS: G = [S.ring.at(V['back'](np.stack([z + q * np.cos(t), y + q * np.sin(t)], 1))) for q in (.0135, .0108)]; two.append(dict(sheet('gloss', np.stack([P + N * .0008 for P, N in G], 1), False, 'rear', lambda P: np.tile([1., 0, 0], (len(P), 1))), part='sensor'))
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .2, .40, .56, .665], [.112, .125, .162, .206, .240]) + d * .85; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.60, -.015), (.22, .025)], [(.60, .020), (-.05, .034)], fine=fine, high=.008) + bits.wiper(screen, [(.02, -.015), (-.34, .022)], [(-.12, .014), (-.58, .026)], fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """five petals, each with a leaf-shaped hollow and a slot in it, and flanks that fall away to the drum of the rim"""
    f, w = s['face'], s['width'] / 2; L = []; high = lambda r: np.interp(r, [.030, .075, .150, .2215, .2400], [f - .010, f - .002, f, w - .0145, w - .0120]); on = [0, 2, 4, 5, 7] if level else range(8); O, I, H = (np.array(q)[on] for q in (OUTER, LEAF, SLOT))
    def lay(q, side, a): c, d = np.cos(a), np.sin(a); y, z = -q[:, 0], -q[:, 1] * side; return np.c_[high(np.hypot(q[:, 0], q[:, 1])) - q[:, 2], y * c - z * d, y * d + z * c]
    for i in range(5):
        a = 2 * np.pi * i / 5; m = lay(np.array([[.15, 0, .3]]), 1, a)[0]
        for k in (1, -1):
            L.append(sheet('cutface', np.stack([lay(O, k, a), lay(I, k, a)], 1), False, 'arm', lambda P: np.tile([1., 0, 0], (len(P), 1)))); J = I.copy(); J[0] = (.083, 0, .002); J[1] = J[1] if level else (.090, .0215, .001); L.append(sheet('alloy', np.stack([lay(J, k, a), lay(H, k, a)], 1), False, 'arm', lambda P: np.tile([1., 0, 0], (len(P), 1))))
            if level == 0: e = np.array([OUTER[j] for j in (0, 2, 4)]); L.append(sheet('flank', np.stack([lay(e, k, a), lay(e + [0, .006, .034], k, a)], 1), False, 'arm', lambda P: P - m * [0, 1, 1] - [f, 0, 0]))
        q = np.array([(.036, -.031, .004), (.046, -.020, .004), (.076, -.0235, .002), (.083, 0, .002), (.076, .0235, .002), (.046, .020, .004), (.036, .031, .004)]); P = lay(q, 1, a); n = np.array([1., 0, 0]); L.append(dict(role='cutface', P=P, N=np.tile(n, (7, 1)), F=turn_to(np.array([[3, 2, 4], [2, 1, 5], [2, 5, 4], [1, 0, 6], [1, 6, 5]]), P, n), name='arm'))
        c = np.array([0, -BOLT * np.cos(a), -BOLT * np.sin(a)]); t = np.arange(6) * np.pi / 3
        for role, r, x in (('void', NUT + .0045, .0015), ('steel', NUT - .001, .0050))[:2 if level == 0 else 0]: X_ = f - .004 + x; Q = np.r_[np.c_[np.full(len(t), X_), c[1] + r * np.cos(t), c[2] + r * np.sin(t)], [[X_, c[1], c[2]]]]; n = len(t); k = np.array([1., 0, 0]); L.append(dict(role=role, P=Q, N=np.tile(k, (n + 1, 1)), F=turn_to(np.array([[n, j, (j + 1) % n] for j in range(n)]), Q, k), name='arm'))
    t = np.arange(14 if level == 0 else 8) * 2 * np.pi / (14 if level == 0 else 8); L.append(turned('cutface', [f - .008, f - .012, f - .034], [.026, .046, .056], len(t), lambda q: q * [0, .6, .6] + [.06, 0, 0], 'arm')); return L


def tyre(s, n, fine):
    """its section from the outer bead over the tread to the inner one"""
    if not fine: return wheels.tyre(s, n, fine)
    r, R, w = s['rim'], s['radius'], s['width'] / 2; h = R - r; side = [(w - .012, r + .001), (w - .004, r + .014), (w + .001, r + h * .48), (w - .008, r + h * .84), (w - .025, R - .001)]; X, Y = np.array(side + [(-x, y) for x, y in (side[4], side[3], side[0])]).T
    return [turned('tyre', X, Y, n, lambda q: q * [.6, 1, 1], 'tyre')]


def wheel(h, level):
    """x out of the car, its middle at the origin. level 0 and 1: the nodes of LOD0 and LOD1; 2: a part of the body of LOD2"""
    s = WHEEL[h]
    if level == 2: return [dict(p, role='far_wheel') if p['role'] == 'alloy' else p for p in wheels.wheel(dict(wheels.MIDDLE, **s), 3)]  # spokes and the dark between them in one tone
    fine, n = 1 - level, (30, 12)[level]; f, r = s['face'], s['hub']; out = lambda q: q * [0, .5, .5] + [.05, 0, 0]; L = tyre(s, n, fine) + [dict(p, role='cutface' if p['name'] == 'lip' else 'barrel') for p in wheels.rim(s, n, fine)] + arms(s, level); L.append(turned('cutface', [s['width'] / 2 - .0098] * 2, [s['rim'] + .0035, s['rim'] - .0045], n, lambda q: np.array([1., 0, 0]), 'lip'))  # only its foremost edge is cut bright
    L.append(turned('liner', [.03 - s['width'] / 2] * 2, [s['rim'] + .004, .0002], 12, lambda q: np.array([-1., 0, 0]), 'inner'))  # seen from under the car the wheel is closed
    if fine: return L + [turned('gloss', [f - .002, f - .003], [.0002, .0275], 10, out, 'cap'), turned('chrome', [f - .003, f - .012], [.0275, r + .002], 10, out, 'cap')] + [turned('iron', [.030, .030, .012], [.024, s['disc'] - .002, s['disc']], 12, lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc')] + [turned('liner', [.002, .002], [s['disc'] - .008, s['rim'] - .020], 16, lambda q: np.array([1., 0, 0]), 'back')]
    return L + [turned('gloss', [f - .002, f - .012], [.0002, r], 8, out, 'cap'), turned('liner', [.02, .02], [.0002, s['rim'] - .02], 12, lambda q: np.array([1., 0, 0]), 'back')]


# ---- below and inside
PAN = [-.84, -.45, 0, 2.32, 2.795, 3.20, 3.80], [.232, .200, .196, .196, .205, .245, .300]  # how high the pan lies along the car (x, y)


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = r.at(np.vstack([r.U[::8, 0], r.U[-1:, 0]]))[0]; inner = .47; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        t = np.linspace(-.40, np.pi + .40, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - ARCH; q = HUB[h] + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[HUB[h] + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .55)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .004); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def lining(K, chart, g, rest, top, floor, own=False):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does; own: the side of the lid itself, seen from outside"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > 8e-3]); mean = (P + np.roll(P, -1, 0)) / 2; k = k[~((mean[k, 0] > 3.60) & (mean[k, 1] > .85) & (mean[k, 1] < .96) & (np.abs(mean[k, 2]) < .56))]; j = (k + 1) % n  # nor along the lip of the lid, where its upper half only passes into its lower
    F = np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]); K.add('paint' if own else 'trim', np.concatenate([P - N * top, P - N * floor]), np.tile(unit(go + 1e-12) * (1 if own else -1), (2, 1)), F[:, ::-1] if own else F, 'lid' if own else 'frame')


def solid(g):
    """without the slivers that cutting one region out of another leaves: a sheet needs a face to lie on"""
    return unary_union([p for p in (lambda o: getattr(o, 'geoms', [o]))(g.buffer(-.001).buffer(.001, join_style='mitre')) if p.geom_type == 'Polygon' and p.area > 1e-4 and len(p.exterior.coords) > 4])


def beneath(S, by=.008):
    """keeps what lies behind the lip of the boot inside the car. The lip is a sharp edge: a sheet laid square behind the face under it comes out through the top, one laid below the top comes out through that face"""
    b, r, n, m = (a[::2, ::2].reshape(-1, 3) for a in (S.body.P, S.ring.P, S.body.N, S.ring.N)); t = b[(b[:, 0] > 3.38) & (b[:, 1] > .92) & (n[:, 1] > .55)]; h = np.vstack([b[(b[:, 0] > 3.55) & (n[:, 0] > .45)], r[(r[:, 0] > 3.45) & (r[:, 1] > .60) & (m[:, 0] > .30)]]); top, back = LinearNDInterpolator(t[:, [0, 2]], t[:, 1]), LinearNDInterpolator(h[:, [2, 1]], h[:, 0])
    def within(P):
        P = P.copy(); k = np.nonzero((P[:, 0] > 3.42) & (P[:, 1] > .66) & (P[:, 2] < .78))[0]
        for turn in (0, 1, 0): q = P[k]; most = (back(q[:, 2], q[:, 1]) if turn == 0 else top(q[:, 0], q[:, 2])) - by; P[k, turn] = np.fmin(q[:, turn], most)
        return P
    return within


def opened(S, B, R, level):
    """what an open door, hood or boot shows: the frames of the doors, the inner side of the lids, the tray under the hood, the floor and the sides of the boot"""
    step, fine, sag = ((.8, .009, .014), (1., .022, .020))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); W = unary_union([B[k] for k in ('pane_F', 'pane_R')]); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    def edged(*a):
        """the side of an opening whose edge follows the skin closely: between two of its points it is a straight line, and where the side is creased it would come through"""
        old, K.fine = K.fine, .0045 if level == 0 else fine; a = (*a[:3], a[3] + (.012 if level else 0), *a[4:]); K.wall(*a); K.fine = old
    for F in (B['doorF'], B['doorR']): F = F.simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame')
    for F, name in ((B['doorF'], 'doorF'), (B['doorR'], 'doorR')):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(.004).buffer(-.002, join_style='mitre'), .006, .036, name)
        if level == 0: F = F.simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.050, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    hood_ = B['hood']; B = dict(B, hood=biggest(unary_union([B['hood'], B['bar']]).buffer(1e-4) & B['body']), lid=biggest(unary_union([B['lid'], B['boot']]).buffer(1e-4) & B['body']))  # the bright bars lie on them
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = unary_union([R['lid'], R['tail_lid']]).buffer(1e-4)
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in (lambda o: getattr(o, 'geoms', [o]))(g.boundary - rest[chart].buffer(2e-3))])
    for chart, g, name, d, by in (('body', hood_, 'hood', .020, .065), ('body', B['lid'], 'lid', .022, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the lid: a painted edge, and a mat of felt within it
        k = len(K.parts); g = inset(chart, g, .004)
        if name == 'hood': g = biggest(g - (band(chart, B['hood'], .030) & Polygon([(-.56, -.6), (.12, -.6), (.12, 0), (-.56, 0)])))  # not along the lamps: the hood turns down there and its underside would come out before it
        edge = band(chart, g, by)
        def under_(role, g, d):
            n = len(K.parts); K.cut(role, chart, g, depth=0 if name == 'hood' else d, name=name, **plain)
            for p in K.parts[n:] if name == 'hood' else []: p['below'] = d
        under_('paint', solid(g & edge), d); under_('felt', solid(solid(g - edge).simplify(fine)), d + .003)
        if name == 'hood' and level == 0: under_('ridge', unary_union([LineString(views(S)['top'](np.array(q))).buffer(.016, cap_style='flat') for q in ([(-.54, .20), (.08, .16)], [(-.42, .50), (.10, .50)], [(-.20, .002), (-.20, .62)])]) & (g - edge.buffer(.01)), d + .016)
        if name == 'hood':  # straight below the hood, not square to it: at the point of the lamp the metal stands so steep that a sheet moved square to it comes out over the hood
            for p in K.parts[k:]: p['P'] = p['P'] - np.c_[0 * p['P'][:, 0], np.full(len(p['P']), p.pop('below')), .010 * smooth((p['P'][:, 2] - .55) / .15)]
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it: at the nose it would leave a gap
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.006 + .094 * smooth((nose_.query(P)[0] - .02) / .30))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps and of the grille lie right below it
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['lid']), ('ring', whole_lid)): own = g.boundary - rest[chart].buffer(2e-3); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006 if level == 0 else .024, .045); lining(K, chart, g.buffer(-.004), rest[chart].buffer(.006), .003, .032, True) if level == 0 else None
    within = beneath(S)
    for p in K.parts:
        if p['name'] in ('lid', 'frame'): p['P'] = within(p['P'])
    A = K.both() + bay(S, level); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    low = [(2.66, .465), (3.18, .465), (3.26, .60), (3.62, .60), (3.70, .50)]; high = [(2.94, .465), (3.18, .465), (3.22, .58), (3.60, .595), (3.700, .50)]; y0, y1 = .45, .94  # the boot from above (x, z): narrow between the wheels, wide behind them; its foot and its upper edge
    tops = [y1, y1, y1, .90, .675]
    for (a, b), (c, d), (e, f) in zip(zip(low, low[1:]), zip(high, high[1:]), zip(tops, tops[1:])):  # behind the wheels wide, out to the frame of the lid
        for k in (1, -1): quad([(a[0], y0, a[1] * k), (b[0], y0, b[1] * k), (d[0], f, d[1] * k), (c[0], e, c[1] * k)], (b[1] - a[1], 0, (a[0] - b[0]) * k))
        quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y0, -b[1]), (a[0], y0, -a[1])], (0, 1, 0))
    for k in (1, -1): quad([(2.94, y1, .465 * k), (3.18, y1, .465 * k), (3.22, y1, .58 * k), (2.94, y1 + .01, .58 * k)], (0, 1, 0))
    skin = np.concatenate([c.P.reshape(-1, 3) for c in (S.body, S.ring)]); skin = skin[(skin[:, 0] > 2.8) & (skin[:, 1] > .70)]; tree = cKDTree(skin[:, [0, 1]]); out = lambda x, y: float(skin[tree.query([x, y], 12)[1], 2].max()) - .035
    for (c, d), (e, f) in zip(zip(high, high[1:]), zip(tops, tops[1:])):  # a ledge from the top of each side out to just within the skin
        C, D = (max(out(q[0], t - .06), q[1] + .01) for q, t in ((c, e), (d, f)))
        for k in (1, -1): quad([(c[0], e, c[1] * k), (d[0], f, d[1] * k), (d[0], f - .06, D * k), (c[0], e - .06, C * k)], (0, 1, 0))
    quad([(low[0][0], y0, .455), (low[0][0], y0, -.455), (high[0][0], y1, -.455), (high[0][0], y1, .455)], (1, 0, 0)); quad([(3.70, y0, .50), (3.70, y0, -.50), (3.755, .632, -.50), (3.755, .632, .50)], (-1, 0, 0)); quad([(.46, .20, .82), (.46, .20, -.82), (.46, .60, -.82), (.46, .60, .82)], (1, .08, 0)); quad([(.46, .60, .82), (.46, .60, -.82), (.27, .945, -.72), (.27, .945, .72)], (1, .08, 0)); return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


def bay(S, level):
    """what stands on the tray under the hood: the cover of the engine, the filter, the towers of the front axle with their struts, tank, boxes and the panel over the grille. Large things in few steps of light and dark: enough to be read as an engine bay"""
    top = views(S)['top']; under_ = lambda x, z, by=.036: float(S.body.at(top(np.array([[x, max(abs(z), .002)]])))[0][0, 1]) - by  # as high as there is room for below the lining of the hood
    n, m = (8, 4) if level == 0 else (6, 3); L = [box(r, (x, under_(x + (a if x > 0 else -a) * .6, abs(z) + c * .7) - b, z), (a, b, c), 'tray', n, m) for r, x, z, a, b, c in (('ridge', -.18, .02, .20, .045, .24), ('cover', -.50, .30, .09, .036, .15), ('ridge', -.02, -.56, .10, .032, .08), ('ridge', .02, .54, .07, .032, .09))[:1 if level else None]]
    if level: return L
    t = np.arange(10) * 2 * np.pi / 10
    for k in (1, -1):
        c = np.array([.10, under_(.10, .66) - .004, .60 * k]); ring = lambda r, y: c + np.stack([r * np.cos(t), np.full(10, y), r * np.sin(t)], 1); L += [sheet('ridge', np.stack([ring(.095, -.06), ring(.085, -.004)], 1), True, 'tray', lambda P: P - c), sheet('steel', np.stack([ring(.085, -.004), ring(.030, .004), ring(.0002, .004)], 1), True, 'tray', lambda P: np.tile([0, 1., 0], (len(P), 1)))]
        continue; a = b = side = c; side = unit(np.cross(b - a, [0, 1., 0])) * .017; L.append(sheet('steel', np.stack([np.stack([p - side - [0, .02, 0], p - side, p + side, p + side - [0, .02, 0]]) for p in (a, b)], 0), name='tray', out=lambda P: P - (a + b) / 2 + [0, .03, 0]))
    z = np.linspace(-.46, .46, 7); y = np.array([under_(-.66, v, .030) for v in z]); L.append(sheet('ridge', np.stack([np.c_[np.full(7, x) + .10 * np.abs(z) ** 2, y - d, z] for x, d in ((-.70, .012), (-.68, 0), (-.60, 0), (-.59, .03))], 1), name='tray', out=lambda P: np.tile([0, 1., 0], (len(P), 1)))); return L


DOORS = {  # the inner side of the doors, places seen from the side (x, y), how far each stands off the skin, its finish: shoulder under the window, a lighter field, a bright line in it, the arm rest, the pocket
    'F': [('interior', .060, [(0.659, 0.880), (1.549, 0.938), (1.580, 1.008), (0.701, 0.953)]), ('field', .050, [(0.680, 0.700), (1.528, 0.743), (1.549, 0.925), (0.659, 0.867)]), ('silver', .056, [(0.701, 0.835), (1.539, 0.891), (1.539, 0.903), (0.701, 0.848)]), ('interior', .100, [(0.867, 0.600), (1.518, 0.693), (1.528, 0.765), (1.103, 0.748), (0.867, 0.690)]), ('interior', .075, [(0.909, 0.330), (1.497, 0.363), (1.466, 0.493), (0.971, 0.465)]), ('ridge', .052, [(0.701, 0.370), (0.836, 0.370), (0.836, 0.510), (0.701, 0.510)])],
    'R': [('interior', .060, [(1.707, 0.952), (2.503, 0.982), (2.561, 1.042), (1.727, 1.017)]), ('field', .050, [(1.698, 0.762), (2.289, 0.782), (2.444, 0.962), (1.707, 0.939)]), ('silver', .056, [(1.717, 0.905), (2.406, 0.928), (2.415, 0.940), (1.717, 0.917)]), ('interior', .100, [(1.727, 0.687), (2.231, 0.722), (2.289, 0.792), (1.959, 0.782), (1.727, 0.749)]), ('interior', .075, [(1.707, 0.377), (2.018, 0.392), (2.095, 0.502), (1.707, 0.487)])]}


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    K = Sheets(S, .5, 0, 1, 0, (.004, .010)[level], .010); flank = views(S)['flank']; W = unary_union([B[k] for k in ('pane_F', 'pane_R')]).buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for h, L in DOORS.items():
        for role, deep, q in L[1:2] if level else L:
            g = Polygon(flank(dense(q, .04))).buffer(0); g = biggest((g.buffer(-.012).buffer(.012, quad_segs=2) if role != 'silver' else g) & B['door' + h].buffer(-.022) - W).simplify((.0015, .006)[level])
            K.cut(role, 'body', g, depth=deep, name='door' + h, **plain)
            if role != 'silver' and not level: K.wall(role, 'body', g, .028, deep, 'door' + h)
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


# ---- what is seen through the windows
CABIN = dict(seats=[(1.36, .525, .365, .240), (1.36, .525, -.365, .240)], bench=(2.20, .545, .470), dash=[(.35, .905), (.58, .975), (.76, .955), (.80, .82), (.74, .62), (.60, .45)], wheel=(.920, .895, .365, .186, .42), floor=(.58, 2.55, .27, .65), console=1.28, rests=.30)
SEATS = [dict(name=n, side=s, door=d, hip=(x, .55, z), floor=.27, feet=((f, .345, z + .09), (f, .345, z - .09))) for n, s, d, x, z, f in (('driver', 'left', 'FL', 1.36, .365, .78), ('passenger', 'right', 'FR', 1.36, -.365, .83), ('rear_left', 'left', 'RL', 2.16, .36, 1.66), ('rear_right', 'right', 'RR', 2.16, -.36, 1.66))]


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []; skin = S.body.P[::4, ::2].reshape(-1, 3)
    def reach(x, y): near = skin[(np.abs(skin[:, 0] - x) < .03) & (np.abs(skin[:, 1] - y) < .02) & (skin[:, 2] > .2)]; return near[:, 2].min() - .010 if len(near) else 9
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    edge = [(.05, .945, .30), (.12, .945, .57), (.24, .940, .72), (.50, .942, .785), (1.00, .960, .815), (1.60, .985, .820), (2.10, 1.005, .805), (2.50, 1.022, .780), (2.90, 1.035, .715), (3.12, 1.030, .640), (3.34, 1.040, .580), (3.50, 1.045, .440)]; edge = [(x, y, min(w, reach(x, y))) for x, y, w in edge]; face(edge + [(x, y, -z) for x, y, z in edge[::-1]], (0, 1, 0))  # out to a finger's breadth from the metal: a narrower one lets the street through all round
    for x0, x1, y, z, w, k in ((1.55, 1.65, 1.17, .365, .20, .13), (1.55, 1.65, 1.17, -.365, .20, .13), (2.48, 2.58, 1.14, 0, .54, .46)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, .94, z + w), (x0, .94, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, .94, z + w), (x1 + .02, .94, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def behind(A):
    """from afar the roof and the posts have no lining of their own: the same few triangles again, 4 mm further in and turned to the cabin, or one looks out through their backs"""
    out = []
    for p in A:
        if p['role'] not in ('paint', 'gloss', 'trim', 'marker') or p['name'] in ('mirror', 'fin'): continue
        M = p['P'][p['F']].mean(1); F = p['F'][(M[:, 1] > .95) & (M[:, 0] > .14) & (M[:, 0] < 3.44)]
        if len(F): i, G = np.unique(F, return_inverse=True); out.append(dict(role='interior', P=p['P'][i] - p['N'][i] * .004, N=-p['N'][i], F=G.reshape(-1, 3)[:, ::-1], name='cabin'))
    return out


def inside(S, B, level):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R')]); u0, u1 = .42, 3.32; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .036), ('back', .040))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest((B['side'] | B['sill']).buffer(1e-5) & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035)] + [('body', rest(B[n], clear[n]), 'cabin', 'interior', .035) for n in clear] + [('body', rest(B[d], W), d, 'interior', .029) for d in ('doorF', 'doorR')]
    hide = [(c, g.simplify(.018) if level else g, *more) for c, g, *more in hide]; A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + (panels_of(S, B, level) if level == 0 else [])  # the ledges of the doors do not show from afar
    for p in A:
        if p['name'] == 'cabin' and p['role'] == 'interior': p['P'] = p['P'] * [1, 0, 1] + np.maximum(p['P'], .225) * [0, 1, 0]  # the lining of the sill ends above its foot

    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(2.56, 1.015, .69), (2.56, 1.015, -.69), (3.47, 1.088, -.53), (3.47, 1.088, .53)], (0, 1, 0))  # the shelf behind the back seat
    plane([(.115, .915, .62), (.115, .915, -.62), (.57, .960, -.76), (.57, .960, .76)], (0, 1, 0))  # the dashboard goes on forwards under the windscreen
    x0, x1, y, wide = CABIN['floor']; x0, x1 = x0 - .10, 2.36; plane([(x0, y, wide), (x1, y, wide), (x1, y + .07, .818), (x0, y + .07, .818)], (0, 1, 0), True)  # and the floor sideways up to the sills
    over = [(2.36, .27, .810), (2.38, .53, .840), (2.52, .710, .845), (2.795, .745, .840), (3.26, .745, .790)]  # over the houses of the rear wheels, out to the lining of the sides (x, y, z)
    for a, c in zip(over, over[1:]): plane([(*a[:2], .46), (*c[:2], .46), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    return A
