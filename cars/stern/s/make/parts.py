# Series S (2019), YunhoKim21. Adapted from Series E (psb0623), CC BY 4.0. See notes.md.
"""What is not cut from the skin: the bars of the grille, the bright lines, mirrors, handles, plates, wheels, the wheel houses and the pan, what an open door shows, and what is seen through the windows.
Parts are [{ role, P, N, F, name }] in the measuring frame (x back from the front axle, y up, z left); `name` says what a part belongs to (made/car.py piece). Places are metres of the real car."""
import numpy as np
from shape import DETAIL, HUB, RADIUS, TYRE, strokes
import bits
import panels
import wheels
from cabin import cabin, lump
from cut import X, Y, Z, View, biggest
from lines import flow, sides
from panels import ARCH, GRIP
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from sheet import Sheets, even, parts_of
from surface import smooth, unit
from wheels import sheet, turned

WHEEL = {h: dict(radius=RADIUS, width=TYRE[h], rim=.2340, face=.105, hub=.055, disc=.171 if h == 'F' else .162) for h in 'FR'}  # 18 inch
# one of the five groups of a wheel, seen from outside with the group upwards (to the right, up from the axle): two straight bars side by side that part a little towards the rim. The other bar is its mirror
PLATE = dict(F=(-.918,.423),R=(4.271,.806))
MIRROR = dict(at=(1.145,1.093,.963),size=(.213,.082,.102),foot=(.991,1.005,.063))
BARS = [(.746,.489),(.677,.473),(.609,.449)]
PITCH,RIB = .068,.003

def turn_to(F, P, way): f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]) @ np.asarray(way, float); return np.where(f[:, None] < 0, F[:, ::-1], F)


def views(S):
    """the skin from in front, from the side, from above and from behind: places in metres -> places on the charts"""
    K = Sheets(S); r, b = S.ring, S.body; row = np.arange(b.P.shape[1])
    return dict(front=View(K, r, Z, Y, lambda P: P[..., 0] < -.30), back=View(K, r, Z, Y, lambda P: P[..., 0] > 3.50), flank=View(K, b, X, Y, lambda P: row[None] < S.row(5) + 0 * P[..., 0]), top=View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(5.2))))


def few(q, fine):
    """a closed line in space with fewer points"""
    n = len(q); half = n // 2; a = panels.picked(q[:half + 1], fine); b = panels.picked(np.vstack([q[half:], q[:1]]), fine); return [*a[:-1], *[half + i for i in b[:-1]]]


# ---- in front
def rod(S, chart, q, rows, role, name, level, part, cap=True):
    """a bright line that stands out of the skin: a rounded band along places q on a chart. rows for each level: (how far beside the line, how far out)"""
    c = getattr(S, chart); at = panels.picked(c.at(q)[0], (.0026, .009, .014)[level]); at = sorted({*at, *([] if level else np.linspace(0, len(q) - 1, 6).round().astype(int).tolist())}); q = q[at]; d = unit(np.gradient(q, axis=0)); side = np.stack([-d[:, 1], d[:, 0]], 1); G = []
    if len(q) > 2: e = unit(np.diff(q, axis=0)); w = 1 / np.maximum((d[1:-1] * e[1:]).sum(1), .75); side[1:-1] *= w[:, None]
    for by, high in rows[level]:
        P, N = c.at(q + side * by); h = np.full(len(q), high)
        if cap: h[[0, -1]] = np.minimum(h[[0, -1]], .0006)
        G.append(P + N * h[:, None])
    G = np.stack(G, 1); N = c.at(q)[1]; return [dict(sheet(role, G, False, name, lambda P: np.repeat(N, len(rows[level]), 0)), part=part)]


def flat_middle(L, near=.004): return [dict(p, P=np.where((np.arange(3) == 2) & (np.abs(p['P']) < near), 0, p['P'])) for p in L]


def outline(S, t):
    """one of the outlines of panels.py as places on the band; one that starts beyond the middle of the car starts on it"""
    q = [tuple(v) for v in t[0]]; q = [(v[0], v[1], .0004 if v[2] == -.02 else v[2]) for v in q]; return sides(S.ring.uv(np.array(q)), *t[1:])


def blade(S, lo, hi, rows, name, level, part):
    """a bright moulding that fills the strip between two lines, rounded. rows for each level: (how far across from the lower line to the upper, how far out)"""
    c = S.ring; many = 90; go = lambda q: (lambda l: np.stack([np.interp(np.linspace(0, l[-1], many), l, q[:, k]) for k in (0, 1)], 1))(np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]); lo, hi = go(np.asarray(lo)), go(np.asarray(hi)); at = sorted({*panels.picked(c.at(lo)[0], (.002, .009, .012)[level]), *panels.picked(c.at(hi)[0], (.002, .009, .012)[level]), *([] if level else np.linspace(0, many - 1, 11).round().astype(int).tolist())}); lo, hi = lo[at], hi[at]; G = []
    for t, high in rows[level]: P, N = c.at(lo + (hi - lo) * t); G.append(P + N * high)
    N = c.at((lo + hi) / 2)[1]; return flat_middle([dict(sheet('chrome', np.stack(G, 1), False, name, lambda P: np.repeat(N, len(rows[level]), 0)), part=part)])


def lines(S, level):
    """what is bright outside the windows: the blade across the front bumper, the one across the boot, the frame of the grille, the line over the pipes and their ends"""
    V = views(S); c = S.ring; out = []; full = ([(-.03, .0005), (.10, .0070), (.38, .0100), (.72, .0085), (1.02, .0005)], [(-.03, 0), (.35, .009), (1.03, 0)], [(0, .008), (1, .008)]); even_ = ([(-.05, 0), (.15, .0060), (.50, .0085), (.85, .0060), (1.05, 0)], [(-.05, 0), (.5, .008), (1.05, 0)], [(0, .007), (1, .007)])
    out += blade(S, outline(S, panels.CHROME_LO), outline(S, panels.CHROME_HI), full, 'front', level, 'chrome_front')
    mid = lambda q: V['back'](flow([(max(z, .0004), y) for z, y in q], 4)); out += blade(S, mid(panels.STRIP_LO), mid(panels.STRIP_HI), even_, 'lid', level, 'chrome_lid')
    band = lambda w, h: ([(-w, 0), (-w * .7, h), (w * .7, h), (w, 0)], [(-w, 0), (0, h * 1.4), (w, 0)], [(-w, .006), (w, .006)])
    q = V['front'](np.array(panels.GRILLE[0], float)); q = sides(q, *panels.GRILLE[1:]); inner = LineString(q).offset_curve(.0050); q = np.array(inner.coords); P = c.at(q)[0]; q = q if P[0, 1] > P[-1, 1] else q[::-1]; out += flat_middle(rod(S, 'ring', q, band(.0150, .0092), 'chrome', 'front', level, 'grille', cap=False))
    q = outline(S, panels.APRON); q = np.array(LineString(q).offset_curve(0).coords); out += flat_middle(rod(S, 'ring', q, band(.0088, .0065), 'chrome', 'rear', level, 'chrome_rear', cap=False))
    if level == 0 or not DETAIL and level == 1: q = sides(c.uv(np.array(panels.PIPE[0], float)), panels.PIPE[1], closed=True); q = np.vstack([q, q[:1]]); out += rod(S, 'ring', q, band(.0072, .0075), 'chrome', 'rear', level, 'pipes', cap=False)
    if level == 0: q = V['front'](np.array([(.0004, .295), (.25, .295), (.505, .284)])); out += flat_middle(rod(S, 'ring', even(q, .1), band(.0028, .0030), 'chrome', 'front', level, 'chrome_front', cap=False))
    if level < 2:
        q=outline(S,([(-.78,.375,.563),(-.70,.389,.705),(-.613,.397,.792)],(0,.061,0)))
        out += rod(S,'ring',q,band(.007,.007),'chrome','front',level,'chrome_front')
    return out


def bars(S, R, level):
    """A wide three-bar radiator with a central spine, paired bright edges and dark inset slats."""
    c = S.ring; front = views(S)['front']; K = Sheets(S); out = []
    for y,z1 in BARS:
        t = np.linspace(.0004,z1,15); H = y + (.008 + (.745-y)*.1)*(t/z1)**1.6
        q = front(np.stack([t,H],1))
        outer = [(-.014,-.012),(-.012,.002),(-.007,.004),(-.004,-.002),(.005,-.002),(.008,.004),(.012,.004),(.015,-.008)]
        out += flat_middle(rod(S,'ring',q,(outer,[(-.011,-.002),(0,.006),(.011,-.002)],[(-.010,.005),(.010,.005)]),'chrome','front',level,'grille',cap=False))
        if level == 0:
            out += flat_middle(rod(S,'ring',q,([(-.004,.002),(.005,.002)],[],[]),'housing','front',level,'grille',cap=False))
    t = np.linspace(.509,.826,24)
    q = front(np.stack([np.full(len(t),.004),t],1))
    out += flat_middle(rod(S,'ring',q,([(-.004,.013),(.002,.012),(.004,.001)],[(-.004,.012),(.004,.007)],[(-.004,.012),(.004,.007)]),'chrome','front',level,'grille',cap=False))
    if level or not DETAIL: return out
    room, low = (K.narrowed('ring', R[k], by) for k, by in (('grille', .004), ('net', .002)))
    for z in np.arange(.036, .51, PITCH * (1 + level)):
        t = np.linspace(.49, .816, 70); q = front(np.stack([np.full(70, z), t], 1)); q = q[[room.contains(Point(p)) for p in q]]
        if len(q) < 6: continue
        q = q[np.linspace(0, len(q) - 1, 3 if level == 0 else 2).round().astype(int)]; P, N = c.at(q); face = P - N * .012; s = np.array([0, 0, 1.]) * RIB * (1 + level * .8); out.append(sheet('slat', np.stack([face - s, face + s], 1), name='front', out=lambda P: np.tile([-1., 0, 0], (len(P), 1))))
        for k in (-1, 1) if level == 0 else (): out.append(sheet('slat', np.stack([face + s * k, face + s * k * .5 + [.036, 0, 0]], 1), name='front', out=lambda P, k=k: np.tile([-.3, 0, k], (len(P), 1))))
    if level == 0:  # the net: two families of slanting threads
        x0, y0, x1, y1 = low.bounds; high = y1 - y0
        for way in (1, -1):
            for a in np.arange(x0 - high * 1.7, x1 + high * 1.7, .053):
                l = LineString([(a, y0), (a + way * high * 1.7, y1)]) & low
                for g in getattr(l, 'geoms', [l]):
                    if g.length < .02: continue
                    q = np.array(g.coords)[[0, -1]]; d = unit(q[1] - q[0]); n = np.array([-d[1], d[0]]) * .0030; q = np.linspace(q[0], q[1], max(2, int(g.length / .09) + 1)); P, N = c.at(np.concatenate([q - n, q + n])); m = len(q); G = np.stack([(P - N * .009)[:m], (P - N * .009)[m:]], 1); out.append(sheet('slat', G, name='front', out=lambda X, v=N[:m]: np.repeat(v, 2, 0)))
    return [dict(p, part='grille') for p in out]


def oval(at, half, way, name, level):
    """a plain bright oval with a dark field, in the middle of the car"""
    n = (16, 10)[level]; t = np.arange(n) * 2 * np.pi / n; ring_ = lambda k, d: np.stack([np.full(n, at[0] + way * d), at[1] + half[1] * k(np.sin(t), half[1]), half[0] * k(np.cos(t), half[0])], 1); by = lambda e: (lambda v, h: v * (h - e) / h); rows = [(by(0), -.022), (by(0), .004), (by(.0050), .0080), (by(.0110), .0030)]; out = lambda P: np.tile([way, 0., 0], (len(P), 1)) + (P - [at[0], at[1], 0]) * [0, 12, 12]
    return [dict(sheet('chrome', np.stack([ring_(k, d) for k, d in (rows if level == 0 else rows[1:])], 1), True, name, out), part='badge'), dict(sheet('gloss', np.stack([ring_(by(.0110), .0030), ring_(lambda v, h: v * .002, .0050)], 1), True, name, lambda P: np.tile([way, 0., 0], (len(P), 1))), part='badge')]


# ---- fittings
def grip(S, x, y, tilt, name, level, length=.232):
    """a handle: a broad flat bar that springs from the skin at both ends and stands free over its bowl"""
    k, n = ((9, 10), (5, 6))[level]; s = np.sin(np.linspace(-np.pi / 2, np.pi / 2, k)); u = s * length / 2; q = S.body.uv(bits.lift(S, np.stack([x + u, y + u * tilt], 1))); X, N = S.body.at(q); out = unit(N.mean(0) * [0, 0, 1]); mid = np.stack([np.interp(s, [-1, 1], [X[0, i], X[-1, i]]) for i in range(3)], 1); off = .022 * (1 - np.abs(s) ** 4) - .004; up = unit(np.cross(out, unit(mid[-1] - mid[0]))); up *= np.sign(up[1]); end = (1 - np.abs(s) ** 6) ** .5; shut = np.where(np.abs(s) > .999, .01, 1.)  # both ends run to a point inside the skin: no open tube
    return [bits.tube('paint', mid + out * off[:, None], up, out, .0170 * (1 - .15 * s) * (.35 + .65 * end) * shut, .0085 * (.2 + .8 * end) * shut, .7, n, name)]


def mirror(S, level):
    """a shell with flat faces and round edges, broad at the car and lower at its outer end, black below, on a flat black foot"""
    at, (L, h, w), (x, y, long) = np.array(MIRROR['at']), MIRROR['size'], MIRROR['foot']; m, n = ((5, 14), (3, 10), (3, 8))[level]; s = np.sin(np.linspace(0, np.pi / 2, m)); t = np.arange(n + 1) * 2 * np.pi / n; sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; name = 'doorF'
    def ring(s, grow=1.):
        k = (1 - s ** 2.7) ** .55 * grow; a, b = sgn(np.sin(t), .62), sgn(np.cos(t), .60)
        return np.stack([at[0] - L * s + .030 * b * (1 - s) + .008 * a * (1 - s), at[1] + h * k * a * (1 - .20 * b) - .012 * b * k - .012 * s, at[2] + w * k * b - .022 * s], -1)
    G = np.stack([ring(v) for v in s], 1); mid = at - [L * .35, 0, 0]; up = sgn(np.sin(t), .62); low = np.nonzero(up <= -.62)[0]; order = np.r_[low[-1]:n + 1, 1:low[0] + 1]; out = lambda P: P - mid; back = lambda P: np.tile([1., 0, 0], (len(P), 1))
    parts = [bits.sheet('paint', G[order], name=name, out=out), bits.sheet('gloss', G[low[0]:low[-1] + 1], name=name, out=out)]; lip = np.stack([ring(0), ring(0, .95) + [-.001, 0, 0], ring(.05, .92)], 1); parts.append(bits.sheet('gloss', lip, name=name, out=lambda P: back(P) + (mid - P) * 3)); face = ring(.045, .925); c = face[:-1].mean(0); parts.append(bits.sheet('mirror', np.stack([face, np.tile(c, (n + 1, 1))], 1), name=name, out=back))
    X, N = S.body.at(S.body.uv(bits.lift(S, np.array([[x, y]])))); X, N = X[0], N[0]; end = at + [-L * .40, -h * .80, -w * .35]; k = np.linspace(0, 1, (4, 2, 2)[level])[:, None]; go = (X - N * .016) * (1 - k) + end * k
    parts.append(bits.tube('gloss', go, [1, 0, 0], unit(np.cross(end - X, [1., 0, 0])), long + (.052 - long) * k[:, 0] ** .7, np.interp(k[:, 0], [0, 1], [.024, .018]), .6, (8, 6, 6)[level], name)); return parts


def fittings(S, B, R, level):
    """-> (parts that come in pairs, parts of which there is one)"""
    fine = (1, 0, 0)[level]; two, one = [], []; V = views(S); of = lambda piece, L: [dict(p, piece=piece, part=piece) for p in L]
    trim_level = 1 if level == 0 and not DETAIL else level
    two += bars(S, R, trim_level) + lines(S, trim_level); two += of('mirror', mirror(S, level))
    if level == 0:
        one += oval((4.241,.992),(.039,.039),1,'lid',level)
        # Bright inlaid sill moulding, below the door cut.
        t = np.linspace(.43,2.741,45); q = V['flank'](np.stack([t,.257+.015*(t-.43)],1))
        two += rod(S,'body',q,([(-.007,0),(-.004,.005),(.005,.005),(.007,0)],[(-.007,.004),(.007,.004)],[]),'chrome','side',level,'strip')

    P, N = S.body.at(V['top'](np.array([[a, z] for a in (3.154, 3.171) for z in (.002, .10, .20)]))); P, N = P - N * .012, N.copy(); P[[0, 3], 2] = 0; two.append(dict(role='light_stop', P=P, N=N, F=turn_to(np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), P, N[0]), name='back', piece='lamp', part='stop'))  # the third brake lamp, behind the upper edge of the rear glass
    front = bits.plate(PLATE['F'], True, name='front', deep=.034); rear = [dict(p, piece='plate') for p in bits.plate(PLATE['R'], False, name='lid', deep=.030)]; plates = of('plate', front) + [dict(p, part='plate') for p in rear]; one += [plates[0], plates[6]] if level == 2 else plates
    if level < 2:
        two += [dict(p, part='handle') for h in 'FR' for p in grip(S, *GRIP[h], 'door' + h, level)]; one += [dict(p, part='fin', role='gloss') for p in bits.fin(S, 2.858, fine=fine, long=.170, tall=.062, half=.030)] + ([dict(p, part='wiper') for p in wipers(S, fine)] if level == 0 else [])
    if level == 0: K = Sheets(S, .2, 0, 1, 0, .0006, .002); g = Polygon(V['flank'](np.array(panels.FLAP))).buffer(0).buffer(-.030).buffer(.030, quad_segs=5).simplify(.0008); K.ribbon('gap', 'body', np.array(g.exterior.coords), .0042, -.0010, name='side', step=.03); one += [dict(p, part='flap') for p in K.both() if p.get('right')]
    return two, one


def dense(q, by=.02): q = np.vstack([q, q[:1]]); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by)))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def wipers(S, fine):
    top = views(S)['top']
    def screen(z, d):
        """places on the windscreen d metres over its lower edge"""
        z, d = np.asarray(z, float), np.asarray(d, float); x = np.interp(np.abs(z), [0, .2, .4, .5, .62, .70], [.613, .619, .649, .669, .696, .714]) + d * .87; P, N = S.body.at(top(np.stack([x, np.maximum(np.abs(z), .002)], 1))); f = np.where(z[:, None] < 0, [1, 1, -1.], 1.); return P * f, N * f
    return bits.wiper(screen, [(.56, -.015), (.20, .025)], [(.53, .020), (-.06, .034)], fine=fine, high=.008) + bits.wiper(screen, [(.02, -.015), (-.32, .022)], [(-.10, .014), (-.56, .026)], fine=fine, high=.008)


# ---- the wheels
def arms(s, level):
    """Five split-spoke groups. Each pair grows from a shallow Y at the hub.
    The machined fronts and cast flanks meet along crisp edges."""
    parts = []
    # radius, offset of one blade, half width, setback below the outer lip
    profile = np.array([[.050, .0160, .0125, .0310],
                        [.088, .0200, .0150, .0110],
                        [.160, .0275, .0155, .0000],
                        [s['rim'] - .010, .0360, .0180, .0035]])
    r, offset, width, setback = (profile[[0,3]] if level == 2 else profile[[0, 2, 3]] if level else profile).T
    forward = lambda P: np.broadcast_to([1., 0, 0], P.shape)
    for i in range(5):
        a = i * 2 * np.pi / 5
        up = np.array([0, np.cos(a), np.sin(a)])
        right = np.array([0, np.sin(a), -np.cos(a)])
        for k in (-1, 1):
            def edge(side, bevel=0., depth=0.):
                z = k * offset + side * (width + bevel)
                x = s['width'] / 2 - .0110 - setback - depth
                return r[:, None] * up + z[:, None] * right + np.c_[x, 0 * x, 0 * x]
            parts.append(sheet('cutface', np.stack([edge(-1), edge(1)], 1), name='arm', out=forward))
            if not level:
                for j in (-1, 1):
                    wall = [edge(j), edge(j, .005, .034)]
                    parts.append(sheet('alloy', np.stack(wall, 1), name='arm',
                                       out=lambda P: np.broadcast_to(right * j + [.32, 0, 0], P.shape)))
        if level: continue
        # Recessed five-bolt pattern, placed in the spaces between the spokes.
        b = a + np.pi / 5
        ctr = np.array([s['face'] - .018, .048 * np.cos(b), .048 * np.sin(b)])
        for role, radius, lift in [('void', .0120, 0.), ('steel', .0069, .002)]:
            t = np.arange(6) * np.pi / 3
            q = ctr + np.c_[np.full(6, lift), radius * np.cos(t), radius * np.sin(t)]
            parts.append(dict(role=role, P=q, N=forward(q).copy(), F=np.array([[0, j, j+1] for j in range(1, 5)]), name='arm'))
    return parts


def tyre(s, n, fine):
    """Rounded shoulder, raised sidewall and flat road contact radius."""
    if not fine:
        w, R, r = .5 * s['width'], s['radius'], s['rim']
        return [turned('tyre', [w - .012, w, w - .023, -w + .023, -w + .013],
                       [r, .48 * r + .52 * R, R, R, r], n, lambda q: q * [.6, 1, 1], 'tyre')]
    r, R, w = s['rim'], s['radius'], s['width'] / 2
    h = R - r
    section = [(w - .013, r + .001), (w - .005, r + .012),
               (w, r + h * .42), (w - .003, r + h * .71),
               (w - .013, R - .007), (w - .033, R),
               (-w + .027, R), (-w + .013, r + .001)]
    return [turned('tyre', *np.array(section).T, n, lambda q: q * [.6, 1, 1], 'tyre')]


def wheel(h, level):
    """Wheel-local +x points out. A common rolling radius is used at all three levels."""
    s = WHEEL[h]
    if level == 2: return wheels.wheel(dict(wheels.MIDDLE, **s), 3)
    fine, n = int(not level and DETAIL), ((29 if DETAIL else 22), 12)[level]
    if level == 1:
        w,r,R = s['width']/2,s['rim'],s['radius']
        t = turned('tyre',[w-.008,w-.018,-w+.016,-w+.008],[r,R,R,r],12,lambda p:p*[.65,1,1],'tyre')
        return [t,turned('cutface',[w-.008,w-.008],[r+.003,r-.012],12,lambda p:np.array([1.,0.,0.]),'lip'),
                turned('barrel',[w-.019,w-.019],[r,.0003],12,lambda p:np.array([1.,0.,0.]),'barrel'),
                turned('liner',[-w+.009,-w+.009],[r,.0003],9,lambda p:np.array([-1.,0.,0.]),'inner'),
                turned('alloy',[w-.01,w-.012],[.0003,.053],7,lambda p:np.array([1.,0.,0.]),'hub')] + arms(s,2)
    f, r = s['face'], s['hub']
    out = lambda q: q * [0, .5, .5] + [.05, 0, 0]
    ahead = lambda q: np.array([1., 0, 0])
    L = tyre(s, n, fine) + [dict(p, role='cutface' if p['name'] == 'lip' else 'barrel')
                           for p in wheels.rim(s, n, fine)] + arms(s, 1 - fine)
    L.append(turned('cutface', [s['width'] / 2 - .0098] * 2,
                    [s['rim'] + .0030, s['rim'] - .0060], n, ahead, 'lip'))
    L.append(turned('liner', [.03 - s['width'] / 2] * 2,
                    [s['rim'] + .004, .0002], (10 if fine else 8), lambda q: np.array([-1., 0, 0]), 'inner'))
    if not fine:
        return L + [turned('alloy', [f - .017, f - .022], [.0002, r], 8, out, 'hub'),
                    turned('liner', [.02, .02], [.0002, s['rim'] - .02], 9, ahead, 'back')]
    return L + [
        turned('gloss', [f - .011, f - .016], [.0002, .026], 12, out, 'cap'),
        turned('silver', [f - .016, f - .017], [.026, .030], 12, ahead, 'cap'),
        turned('alloy', [f - .017, f - .0215, f - .060], [.030, r + .011, r + .015], 12, out, 'hub'),
        turned('iron', [.030, .030, .012], [.060, s['disc'] - .002, s['disc']], 16,
               lambda q: q * [0, .2, .2] + [1, 0, 0], 'disc'),
        turned('liner', [.002, .002], [s['disc'] - .004, s['rim'] - .024], 14, ahead, 'back')]


# ---- below and inside
PAN = ([-.854, -.476, 0, 2.635, 3.12, 3.56, 3.88, 4.298],
       [.218, .201, .182, .178, .201, .246, .275, .318])


def under(S, n, step):
    """the houses of the wheels and the pan: parts of the left half"""
    K = Sheets(S, step); r = S.ring; low = np.vstack([r.P[::8, 0], r.P[-1:, 0]]); inner = .495; near = {13: .003, 9: .012}.get(n, .030); hole = Polygon(); flank = View(K, S.ring, X, Y, lambda P: P[..., 2] > .45)
    for h in 'FR':
        t = np.linspace(-.40, np.pi + .40, n); d = np.stack([np.cos(t), np.sin(t)], 1); out = (ARCH + (.003 if n == 13 else .010)) / np.cos((t[1] - t[0]) / 2) - ARCH; q = HUB[h] + d * ARCH; z = r.at(flank(q))[0][:, 2]; G = np.stack([np.c_[HUB[h] + d * (ARCH + a), z + (inner - z) * w + b] for w, a, b in ((0, out, -.004 if n == 13 else -.012), (.10, out + .006, 0), (1, out + .008, 0))], 1); side = low[(low[:, 2] > .55)]; G[:, :, 1] = np.maximum(G[:, :, 1], np.interp(G[:, :, 0], side[:, 0], side[:, 1]) + .004); G[:, 1:, 1] = np.maximum(G[:, 1:, 1], np.interp(G[:, 1:, 0], *PAN)); D = np.repeat(-np.c_[d, 0 * t][:, None], 3, 1)
        K.grid('liner', G, D, 'well'); rim = G[:, -1]; mid = np.array([*HUB[h], inner]); K.grid('liner', np.stack([rim, np.tile(mid, (n, 1))], 1), np.tile([0, 0, 1.], (n, 2, 1)), 'well'); hole = hole | Polygon([(rim[:, 0].min(), inner), (rim[:, 0].max(), inner), (rim[:, 0].max(), 1.2), (rim[:, 0].min(), 1.2)])
    edge = low[:, [0, 2]]; g = biggest(Polygon(np.vstack([edge, [[edge[-1][0], 0], [edge[0][0], 0]]])).buffer(0).buffer(-near) - hole).simplify(.004); q = np.array(g.exterior.coords)[:-1]; q = np.vstack([even(np.array([a, b]), step)[:-1] for a, b in zip(q, np.roll(q, -1, 0))]); V, F = K.fill([(q, None)], step); d, k = cKDTree(edge).query(V); base = np.interp(V[:, 0], *PAN); y = base + (low[k, 1] + .003 - base) * (1 - smooth(d / .10)); K.add('under', np.c_[V[:, 0], y, V[:, 1]], np.tile([0, -1., 0], (len(V), 1)), F, 'pan'); return K


def sound(g, least=.003, by=.004):
    """without shreds, and without holes too small to cut"""
    return unary_union([Polygon(q.exterior, [h for h in q.interiors if Polygon(h).area > least]) for q in parts_of(g.buffer(-by, join_style='mitre').buffer(by, join_style='mitre') & g) if q.area > least])


def lining(K, chart, g, rest, top, floor):
    """the side of an opening, from `top` to `floor` metres behind the skin, but not where the region ends only because its chart does"""
    c = getattr(K.S, chart); q, mid = K.rim(c, biggest(g).exterior); P, N, go = K.outward(c, q, mid); n = len(q); m = (q + np.roll(q, -1, 0)) / 2; k = np.array([i for i in range(n) if not mid[i] and rest.distance(Point(m[i])) > 8e-3]); j = (k + 1) % n
    K.add('trim', np.concatenate([P - N * top, P - N * floor]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([k, j, j + n], 1), np.stack([k, j + n, k + n], 1)]), 'frame')


def opened(S, B, R, level):
    """what an open door, hood or boot shows: the frames of the doors, the inner side of the lids, the tray under the hood, the floor and the sides of the boot"""
    step, fine, sag = ((.8, .009, .014), (1.2, .029, .027))[level]; K = Sheets(S, step, 0, 1, 0, fine, sag); W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    def edged(*a):
        """the side of an opening whose edge follows the skin closely: between two of its points it is a straight line, and where the side is creased it would come through"""
        old, K.fine = K.fine, .0045 if level == 0 else fine; K.wall(*a); K.fine = old
    doors = [biggest(B[k] - B['wheels'].buffer(.018)) for k in ('doorF', 'doorR')]  # where a door reaches the opening for the wheel its frame stays behind the house of the wheel
    for F in doors: F = F.simplify(fine); K.cut('paint', 'body', (F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre')).simplify(fine) - W.simplify(fine), depth=.048, name='frame', **plain); edged('paint', 'body', F.buffer(-.001), .009, .048, 'frame')
    for F, name in zip(doors, ('doorF', 'doorR')):  # the edges of the doors themselves, between their skin and their lining; and what the frame shows to somebody inside
        k = len(K.parts); edged('paint', 'body', F.simplify(.004 if not level else .015).buffer(-.002, join_style='mitre'), .006, .036, name)
        if level == 0 and DETAIL: F = F.simplify(.02); K.cut('interior', 'body', F.buffer(.002, join_style='mitre') - F.buffer(-.055, join_style='mitre') - W.simplify(.02), depth=.050, name='frame', **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    inset = lambda chart, g, by: (lambda w: w[0].buffer(-by) & g)(K.over(getattr(S, chart), g, .3)); whole_lid = unary_union([R[k] for k in ('lid', 'lidlow', 'strip', 'tail_lid')]).buffer(1e-4)
    rest = {c.name: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0).boundary for c in (S.body, S.ring)}  # the edges of the charts themselves are no edges of the car
    band = lambda chart, g, by: unary_union([l.buffer(by, cap_style='flat') for l in (lambda o: getattr(o, 'geoms', [o]))(g.boundary - rest[chart].buffer(2e-3))])
    for chart, g, name, d, by in (('body', B['hood'], 'hood', .020, .065), ('body', B['lid'], 'lid', .022, .050), ('ring', whole_lid, 'lid', .030, .050)):  # under the hood and the lid: a painted edge, and a mat of felt within it
        k = len(K.parts); g = inset(chart, g, .004); edge = band(chart, g, by); K.cut('paint', chart, sound(g & edge), depth=d, name=name, **plain); K.cut('felt', chart, sound((g - edge).simplify(fine)), depth=d + .003, name=name, **plain)
        if name == 'hood' and level == 0: K.cut('ridge', chart, unary_union([LineString(views(S)['top'](np.array(q))).buffer(.016, cap_style='flat') for q in ([(-.55, .20), (.32, .16)], [(-.42, .46), (.32, .50)], [(-.14, .002), (-.14, .60)])]) & (g - edge.buffer(.01)), depth=d + .016, name=name, **plain)
        K.parts[k:] = [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.parts[k:]]
    tray = inset('body', B['hood'], .003).simplify(fine); k = len(K.parts); K.cut('cover', 'body', tray, name='tray', **plain)  # straight below the hood, not square to it: at the nose it would leave a gap
    nose_ = cKDTree(S.body.P[0, S.row(7):]); drop = lambda P: np.array([0, 1., 0]) * (.006 + .094 * smooth((nose_.query(P)[0] - .02) / .30))[:, None]  # at the front it runs up to the edge of the hood: the hollows of the lamps and of the grille lie right below it
    for p in K.parts[k:]: p['P'] = p['P'] - drop(p['P'])
    for ring in [g.exterior for g in getattr(tray, 'geoms', [tray])]: q, on = K.rim(S.body, ring); P, _, go = K.outward(S.body, q, on); n = len(q); i = np.nonzero(~on & (np.maximum(P[:, 2], np.roll(P[:, 2], -1)) > .012))[0]; j = (i + 1) % n; K.add('cover', np.concatenate([P - [0, .004, 0], P - drop(P)]), np.tile(-unit(go + 1e-12), (2, 1)), np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]), 'tray')
    for chart, g in (('body', B['lid']), ('ring', whole_lid)): own = g.boundary - rest[chart].buffer(2e-3); K.cut('paint', chart, unary_union([g & l.buffer(.045, cap_style='flat') for l in getattr(own, 'geoms', [own])]), depth=.045, name='frame', **plain); lining(K, chart, g, rest[chart], .006, .045)
    A = K.both(); quad = lambda q, n: A.append(dict(role='carpet' if n == (0, 1, 0) else 'felt', P=np.array(q, float), N=np.tile(unit(np.array(n, float)), (4, 1)), F=turn_to(np.array([[0, 1, 2], [0, 2, 3]]), np.array(q, float), n), name='boot'))
    low = [(3.075, .476), (3.638, .476), (3.734, .644), (4.020, .644), (4.190, .493)]; high = [(3.376, .476), (3.638, .476), (3.714, .619), (3.950, .619), (4.084, .493)]; y0, y1 = .488, 1.015  # the boot from above (x, z): narrow between the wheels, wide behind them; its foot and its upper edge
    for (a, b), (c, d) in zip(zip(low, low[1:]), zip(high, high[1:])):
        for k in (1, -1): quad([(a[0], y0, a[1] * k), (b[0], y0, b[1] * k), (d[0], y1, d[1] * k), (c[0], y1, c[1] * k)], (b[1] - a[1], 0, (a[0] - b[0]) * k))
        quad([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y0, -b[1]), (a[0], y0, -a[1])], (0, 1, 0))
    for k in (1, -1): quad([(3.376, y1, .476 * k), (3.638, y1, .476 * k), (3.714, y1, .619 * k), (3.376, y1 + .01, .644 * k)], (0, 1, 0))
    quad([(low[0][0], y0, .476), (low[0][0], y0, -.476), (high[0][0], y1, -.476), (high[0][0], y1, .476)], (1, 0, 0)); quad([(4.190, y0, .493), (4.190, y0, -.493), (4.190, .636, -.493), (4.190, .636, .493)], (-1, 0, 0))
    quad([(.789, .215, .820), (.789, .215, -.820), (.769, .618, -.820), (.769, .618, .820)], (1, .08, 0))
    quad([(.769, .618, .820), (.769, .618, -.820), (.740, .942, -.735), (.740, .942, .735)], (1, .08, 0))
    return A


def box(role, c, half, name, n=8, m=4, p=.30): return dict(lump(c, half, p, 0, n, m, role), name=name)


DOORS = {
    'F': [
        ('interior', .063, [(.850, .883), (1.813, .932), (1.840, .990), (.850, .978)]),
        ('field', .058, [(.855, .776), (1.783, .811), (1.816, .922), (.842, .875)]),
        ('silver', .063, [(.865, .775), (1.779, .806), (1.787, .818), (.865, .787)]),
        ('silver', .068, [(1.060, .847), (1.213, .859), (1.228, .893), (1.100, .879)]),
        ('seat', .116, [(1.046, .632), (1.805, .677), (1.799, .775), (1.314, .737), (1.046, .700)]),
        ('seat', .080, [(1.097, .382), (1.725, .387), (1.721, .533), (1.184, .522)]),
        ('silver', .056, [(.914, .422), (1.026, .422), (1.063, .475), (1.030, .541), (.913, .541), (.884, .485)])],
    'R': [
        ('interior', .063, [(2.000, .936), (2.953, .967), (3.024, 1.045), (2.038, 1.003)]),
        ('field', .058, [(2.014, .821), (2.794, .843), (2.907, .960), (2.010, .925)]),
        ('silver', .063, [(2.029, .812), (2.784, .838), (2.805, .850), (2.029, .824)]),
        ('silver', .068, [(2.205, .885), (2.362, .890), (2.370, .923), (2.243, .915)]),
        ('seat', .116, [(2.058, .670), (2.617, .713), (2.711, .805), (2.302, .774), (2.047, .733)]),
        ('seat', .080, [(2.100, .392), (2.405, .401), (2.500, .520), (2.136, .505)])]}


def panels_of(S, B, level):
    """what stands off the lining of the doors -> parts of both sides"""
    K = Sheets(S, .5, 0, 1, 0, (.004, .010)[level], .010); flank = views(S)['flank']; W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]).buffer(.012); plain = dict(gap=0, edge=0, skirt=0, corner=0, follow=False)
    for h, L in DOORS.items():
        for role, deep, q in () if level else L:
            g = Polygon(flank(dense(q, .04))).buffer(0); g = biggest((g.buffer(-.012).buffer(.012, quad_segs=2) if role != 'silver' else g) & B['door' + h].buffer(-.022) - W).simplify((.0015, .006)[level])
            if g.is_empty or g.area < 1e-5: continue
            K.cut(role, 'body', g, depth=deep, name='door' + h, **plain)
            if role != 'silver' and not level: K.wall(role, 'body', g, .028, deep, 'door' + h)
    return [dict(p, N=-p['N'], F=p['F'][:, ::-1]) for p in K.both()]


# ---- what is seen through the windows
CABIN = dict(
    seats=[(1.640, .542, z, .256) for z in (.395, -.395)],
    bench=(2.665, .562, .473),
    dash=[(.717, .967), (.936, 1.016), (1.100, .995), (1.129, .824), (1.03, .632), (.877, .469)],
    wheel=(1.208, .926, .395, .187, .39),
    floor=(.872, 3.069, .275, .662),
    console=1.56, rests=.366)
SEATS = [dict(name=n, side=s, door=d, hip=(x, y, z), floor=.275,
              feet=((f, .350, z + .09), (f, .350, z - .09)))
         for n, s, d, x, y, z, f in (
             ('driver', 'left', 'FL', 1.640, .564, .395, 1.040),
             ('passenger', 'right', 'FR', 1.640, .564, -.395, 1.106),
             ('rear_left', 'left', 'RL', 2.632, .575, .366, 2.017),
             ('rear_right', 'right', 'RR', 2.632, .575, -.366, 2.017))]


def upholstery():
    """Front seat side bolsters, lap console, rear armrest, wide dashboard display and bright vents."""
    P = []
    for x, y, z, w in CABIN['seats']:
        for k in (-1, 1):
            side = z + k * .81 * w
            P.append(lump((x + .205, y + .305, side), (.092, .255, .055), .52, .34, 6, 4, 'seat'))
            P.append(lump((x - .071, y + .012, side), (.237, .070, .057), .48, -.10, 6, 3, 'seat'))
        P.append(lump((x - .024, .397, z), (.190, .110, .181), .29, 0, 6, 3, 'trim'))
    P.extend([box('seat', (1.744, .679, 0), (.224, .044, .132), 'cabin', 6, 3),
              box('field', (1.338, .669, 0), (.206, .023, .120), 'cabin', 6, 3),
              box('seat', (2.645, .680, 0), (.219, .067, .103), 'cabin', 6, 3),
              box('gloss', (1.103, .944, .171), (.025, .077, .366), 'cabin'),
              box('field', (1.103, .829, 0), (.030, .045, .644), 'cabin'),
              box('silver', (1.132, .793, 0), (.005, .004, .639), 'cabin', 6, 3)])
    for z in (-.546, -.111, -.037, .037, .111, .546):
        for material, x, radii in (('silver', 1.138, (.033, .026)), ('gloss', 1.139, (.026, .0002))):
            vent = turned(material, [x, x], radii, 6, lambda q: np.array([1., 0, 0]), 'cabin')
            P.append(dict(vent, P=vent['P'] + [0., .837, z]))
    return P


def dim(S):
    """what the windows show from afar: a dark floor at the height of the doors, the backs of the seats and the top of the dashboard, or one looks through the car at the street"""
    A = []
    def face(q, n): q = np.array(q, float); A.append(dict(role='interior', P=q, N=np.tile(unit(np.array(n, float)), (len(q), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]), q, n), name='cabin'))
    face([(.695, .950, .734), (.695, .950, -.734), (1.079, .972, -.785), (3.012, 1.020, -.774), (3.788, 1.05, -.610), (3.788, 1.05, .610), (3.012, 1.020, .774), (1.079, .972, .785)], (0, 1, 0))
    for x0, x1, y, z, w, k in ((1.852, 1.952, 1.237, .395, .212, .132), (1.852, 1.952, 1.237, -.395, .212, .132), (2.974, 3.083, 1.188, 0, .584, .505)):  # leaning a little; narrower at the top (w below, k above)
        a, b = [(x0, .90, z + w), (x0, .90, z - w), (x1 - .02, y, z - k), (x1 - .02, y, z + k)], [(x1 + .02, .90, z + w), (x1 + .02, .90, z - w), (x1 + .05, y, z - k), (x1 + .05, y, z + k)]; face(a, (-1, .2, 0)); face(b, (1, .1, 0)); face([a[3], a[2], b[2], b[3]], (0, 1, 0)); face([a[0], a[3], b[3], b[0]], (0, .1, 1)); face([a[1], a[2], b[2], b[1]], (0, .1, -1))
    return A


def inside(S, B, level, distant=False):
    W = unary_union([B[k] for k in ('pane_F', 'pane_R', 'pane_Q')]); u0, u1 = .752, 3.772; between_ = Polygon([(u0, -9), (u1, -9), (u1, 9), (u0, 9)]); K = Sheets(S); lap = .004  # the linings lap over each other and a little into the windows, or the street shows between them
    clear = {n: biggest(K.narrowed('body', B[n], by) & B[n]) for n, by in (('shield', .034), ('back', .036))}; mid = LineString(K.middle(S.body)[0]).buffer(.015); clear = {n: g | (g.buffer(.012) & mid) for n, g in clear.items()}; rest = lambda g, *w: unary_union([p for p in parts_of((g.buffer(lap, join_style='mitre') - unary_union(w).buffer(-lap)) & (B['body'] - B['wheels'].buffer(.020))) if p.area > 1e-4])  # every piece of it: the strips of the pillars hang together with nothing else
    hide = [('body', rest(B['roof']), 'cabin', 'lining', .035), ('body', rest(B['side'] & between_, W, B['doorF'], B['doorR']), 'cabin', 'interior', .035)] + [('body', rest(B[n], clear[n]), 'cabin', 'interior', .035) for n in clear] + [('body', rest(B[d], W), d, 'interior', .035) for d in ('doorF', 'doorR')]
    if distant:
        # At this distance only a shell of the lower door lining and the roof are needed.
        hide = [hide[0]] + [('body',rest(B[d],B['dlo']).simplify(.025),d,'interior',.038) for d in ('doorF','doorR')]
    A = cabin(S, CABIN, hide, -level); A = [dict(p, role='seat') if k < 10 else dict(p, role='ridge') if p['name'] in ('doorF', 'doorR') else p for k, p in enumerate(A)] + panels_of(S, B, level)
    if not level:
        # The wide display replaces the small central display of the common cabin.
        A = [p for p in A if not (p['name'] == 'cabin' and p['role'] == 'gloss')] + upholstery()
    def plane(q, n, both=False):
        q = np.array(q, float)
        for k in (1, -1) if both else (1,): P, N = q * [1, 1, k], np.array(n, float) * [1, 1, k]; A.append(dict(role='interior', P=P, N=np.tile(unit(N), (len(P), 1)), F=turn_to(np.array([[0, i, i + 1] for i in range(1, len(P) - 1)]), P, N), name='cabin'))
    plane([(3.044, 1.009, .770), (3.044, 1.009, -.770), (3.497, 1.039, -.747),
           (3.798, 1.061, -.664), (3.798, 1.061, .664), (3.497, 1.039, .747)], (0, 1, 0))
    plane([(.692, .965, .693), (.625, .974, .428), (.579, .983, .204), (.575, .984, 0),
           (.579, .983, -.204), (.625, .974, -.428), (.692, .965, -.693), (.784, .970, -.735), (.784, .970, .735)], (0, 1, 0))
    plane([(.762, .255, .856), (.762, .255, -.856), (.921, .276, -.856), (.921, .276, .856)], (0, 1, 0))
    plane([(3.060, .488, .815), (3.060, .488, -.815), (3.075, 1.011, -.774), (3.075, 1.011, .774)], (-1, 0, 0))
    x0, x1, y, wide = CABIN['floor']
    x0, x1 = x0 - .06, 2.686
    plane([(x0, y, wide), (x1, y, wide), (x1, y + .07, .871), (x0, y + .07, .871)], (0, 1, 0), True)
    over = [(2.686, .275, .815), (2.727, .562, .86), (2.898, .758, .86),
            (3.165, .789, .86), (3.715, .789, .815)]
    for a, c in zip(over, over[1:]):
        plane([(*a[:2], .477), (*c[:2], .477), c, a], (-(c[1] - a[1]), c[0] - a[0], 0), True)
    # Fixed B pillars. The black caps on the door frames move away from these.
    posts = []
    for x,y,z,w in [(1.887,.252,.818,.069),(1.902,.94,.805,.055),(1.97,1.431,.569,.047)]:
        posts.append(np.array([[x-w,y,z],[x+w,y,z],[x+w,y,z-.048],[x-w,y,z-.048]]))
    for a,b in zip(posts, posts[1:]):
        for j,N in enumerate([(0,0,1),(1,0,0),(0,0,-1),(-1,0,0)]):
            i=(j+1)%4
            plane([a[j],a[i],b[i],b[j]],N,True)
    if level and not distant:
        for door,x0,x1 in [('doorF',.91,1.72),('doorR',2.06,2.68)]:
            for z in (-1.,1.):
                q=np.array([(x0,.674,.817*z),(x1,.704,.817*z),(x1,.801,.812*z),(x0,.766,.812*z)])
                N=np.tile([0,0,-z],(4,1))
                A.append(dict(role='seat',P=q,N=N,F=turn_to(np.array([[0,1,2],[0,2,3]]),q,N[0]),name=door,right=z<0))
    return A
