"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
The lines below were read from seven photographs whose cameras were solved together (made/photo.py; notes.md says which): each is a line one can see on the car.
points() asks the surface, not the cage, to go through them: the cage is solved for (least squares) and drawn as straight as that allows."""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from lines import bent, flow

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 2.840
RADIUS, TYRE = .331, dict(F=.215, R=.215)  # 215/55 R17: .334 free, a little less under load
HALF = dict(F=.8115, R=.815)  # half the tracks with these wheels: 1623 and 1630 mm
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8
LAST = STATIONS - 1

# ---- lines along the car. MIDDLE (x, y); the others (x, y, z)
MIDDLE = [(-.907, .664), (-.875, .688), (-.80, .727), (-.65, .784), (-.50, .830), (-.30, .878), (-.10, .915), (.10, .946), (.25, .967), (.34, .985), (.42, 1.022), (.60, 1.122), (.80, 1.240), (.95, 1.318), (1.03, 1.351), (1.12, 1.377), (1.35, 1.412), (1.60, 1.430), (1.80, 1.433), (2.05, 1.428), (2.30, 1.412),
          (2.50, 1.390), (2.70, 1.356), (2.90, 1.306), (3.10, 1.243), (3.30, 1.168), (3.42, 1.122), (3.50, 1.097), (3.65, 1.062), (3.75, 1.040), (3.862, 1.018)]
RAIL = [(.47, .998, .722), (.62, 1.083, .702), (.85, 1.210, .665), (1.061, 1.320, .625), (1.25, 1.368, .597), (1.50, 1.392, .580), (1.757, 1.400, .570), (2.0, 1.398, .566), (2.3, 1.378, .560), (2.5, 1.356, .550), (2.702, 1.318, .535), (2.95, 1.245, .530), (3.2, 1.160, .525), (3.387, 1.102, .510), (3.60, 1.055, .480), (3.838, 1.001, .425)]
SHUT = [(-.806, .684, .528), (-.65, .749, .587), (-.50, .798, .632), (-.31, .848, .686), (-.10, .887, .737), (.10, .912, .769), (.27, .926, .789), (.42, .935, .800)]  # the bright line of this car, from the inner tip of the head lamp along the hood
BELT = [(.59, .9525), (.72, .9575), (.90, .9645), (1.30, .9825), (1.678, 1.0005), (2.1, 1.0225), (2.4, 1.0415), (2.643, 1.0605), (2.80, 1.074)]  # and on under the windows (x, y): one line, drawn once (bright)
BEHIND = [(2.95, 1.076), (3.10, 1.071), (3.30, 1.048), (3.50, 1.012), (3.762, .966)]  # behind the windows the shoulder of the body goes on from it
ACROSS_BELT = [(.90, .800), (1.30, .790), (1.678, .775), (2.1, .758), (2.4, .742), (2.643, .726), (2.80, .713), (2.95, .705), (3.10, .698), (3.30, .688), (3.50, .674), (3.762, .628)]  # how far out it lies there (x, z)
UPPER = [(1.6, .945, .838), (2.1, .965, .828), (2.55, .985, .802), (2.9, .995, .778), (3.15, .990, .760), (3.35, .975, .750), (3.660, .926, .745)]  # half way between the windows and the crease, over the rear wheel
CREASE = [(-.275, .790, .811), (-.20, .800, .835), (-.05, .815, .862), (.12, .825, .875), (.30, .835, .880), (.55, .848, .882), (1.0, .868, .882), (1.5, .895, .880), (2.0, .912, .875), (2.4, .921, .862), (2.72, .923, .845), (3.0, .926, .828), (3.25, .926, .810), (3.48, .923, .783)]
FRONT = [(-.907, .664, 0), (-.902, .664, .15), (-.882, .661, .30), (-.852, .6595, .412), (-.830, .662, .474), (-.806, .684, .528), (-.60, .752, .735), (-.275, .790, .811)]  # where the hood ends: over the grille, up to the tip of the lamp, then along the lamp to its outer tip
REAR = [(3.862, 1.018, 0), (3.858, 1.015, .15), (3.850, 1.009, .30), (3.838, 1.001, .425), (3.806, .985, .540), (3.762, .966, .628), (3.660, .920, .745), (3.480, .923, .783)]  # the edge of the lid, on to the tip of the lamp
AT = dict(middle=[None, -.80, -.64, -.43, -.18, .05, .23, .34, .55, .80, 1.03, 1.34, 1.70, 2.03, 2.32, 2.58, 2.83, 3.07, 3.30, 3.50, 3.69, None],
          rail=[None] * 7 + [.47, .67, .92, 1.12, 1.38, 1.70, 2.00, 2.27, 2.50, 2.71, 2.93, 3.14, 3.35, 3.58, None],
          belt=[None, -.66, -.50, -.31, -.10, .10, .27, .42, .60, .83, 1.08, 1.37, 1.68, 1.98, 2.25, 2.48, 2.68, 2.87, 3.05, 3.25, 3.48, None],
          crease=[None, -.17, -.06, .06, .18, .29, .38, .47, .64, .86, 1.11, 1.38, 1.68, 1.97, 2.23, 2.45, 2.65, 2.82, 2.98, 3.14, 3.30, None])
ACROSS = {1: (.27, .53, .76, .90), 2: (.25, .50, .72, .88), 3: (.23, .46, .68, .855), 4: (.22, .43, .65, .835), 5: (.205, .41, .62, .82), 6: (.205, .41, .62, .82)}  # where the lines between lie on the hood, as shares of its half width

# ---- the band round the car: heights of its rows, plans (across the car, x) for the nose and the tail, how far out the side is
NOSE_Y = [0, .605, .540, .465, .390, .315, .245, .185]
NOSE = [[(0, -.913), (.20, -.908), (.35, -.887), (.466, -.856), (.578, -.803), (.70, -.725), (.79, -.603), (.83, -.470), (.855, -.360), (.875, -.270)],
        [(0, -.920), (.20, -.915), (.35, -.896), (.466, -.868), (.578, -.820), (.70, -.738), (.79, -.630), (.84, -.505), (.868, -.370), (.885, -.280)],
        [(0, -.930), (.20, -.925), (.35, -.907), (.466, -.880), (.580, -.833), (.70, -.750), (.80, -.632), (.85, -.512), (.880, -.380), (.897, -.280)],
        [(0, -.942), (.20, -.936), (.35, -.917), (.460, -.890), (.580, -.838), (.728, -.722), (.80, -.635), (.870, -.495), (.892, -.390), (.903, -.290)],
        [(0, -.938), (.20, -.933), (.35, -.915), (.480, -.888), (.580, -.843), (.70, -.755), (.80, -.632), (.860, -.500), (.888, -.385), (.898, -.290)],
        [(0, -.945), (.20, -.940), (.35, -.922), (.480, -.894), (.580, -.854), (.70, -.768), (.80, -.638), (.857, -.500), (.880, -.385), (.888, -.300)],
        [(0, -.922), (.20, -.918), (.35, -.900), (.480, -.874), (.580, -.834), (.70, -.750), (.80, -.618), (.850, -.480), (.873, -.370), (.882, -.300)]]
LOW = dict(F=[0, .165, .330, .470, .600, .715, .800, .862], R=[.850, .720, .630, .510, .385, .255, .125, 0])  # places across the car of the columns, low on the nose and on the tail
SIDE_Y = [0, .745, .670, .585, .490, .390, .280, .180]
SIDE_IN = [0, .010, .002, 0, .004, .014, .040, .056]  # how far the side stands back from the plan below
SIDE = [[-.45, -.30, -.205, 0, .40, .90, 1.9, 2.4, 2.75, 2.97, 3.136, 3.30, 3.42, 3.55], [.880, .903, .916, .922, .914, .908, .908, .914, .921, .924, .923, .912, .900, .880]]
TAIL_Y = [0, .955, .865, .770, .645, .585, .425, .318]
TAIL = [[(0, 3.864), (.20, 3.861), (.36, 3.850), (.50, 3.824), (.615, 3.772), (.70, 3.705), (.760, 3.605), (.790, 3.515), (.805, 3.42)],
        [(0, 3.867), (.20, 3.864), (.36, 3.854), (.50, 3.833), (.615, 3.798), (.71, 3.735), (.775, 3.635), (.808, 3.520), (.828, 3.40)],
        [(0, 3.872), (.20, 3.869), (.36, 3.861), (.50, 3.844), (.615, 3.818), (.71, 3.768), (.782, 3.668), (.822, 3.540), (.842, 3.40)],
        [(0, 3.893), (.20, 3.890), (.36, 3.882), (.50, 3.868), (.615, 3.850), (.71, 3.815), (.795, 3.738), (.848, 3.610), (.873, 3.42)],
        [(0, 3.922), (.20, 3.918), (.36, 3.909), (.50, 3.895), (.615, 3.878), (.71, 3.848), (.800, 3.785), (.862, 3.660), (.893, 3.42)],
        [(0, 3.940), (.20, 3.936), (.36, 3.925), (.50, 3.905), (.647, 3.862), (.732, 3.820), (.810, 3.745), (.867, 3.620), (.896, 3.42)],
        [(0, 3.954), (.20, 3.950), (.36, 3.936), (.50, 3.912), (.647, 3.866), (.732, 3.820), (.800, 3.740), (.853, 3.610), (.880, 3.42)]]
CORNER = [(3.512, .872, .806), (3.560, .815, .814), (3.575, .740, .832), (3.570, .640, .860), (3.565, .580, .877), (3.530, .420, .882), (3.480, .260, .858)]  # down from the tip of the tail lamp


def sharp():
    """which lines of the cage are drawn tighter, and along what stretch"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    K = COLUMNS - 1 + LAST
    return {('j', 3): {**along(7, 10, .7), **along(10, 15, .55), **along(15, 18, .5)}, ('j', 5): {**along(0, 7, .7), 7: .8, **along(8, 15, 1.3), 15: .8, 16: .3},
            ('j', 6): {}, ('j', 7): {6: .2, 7: .4, 8: .7, **along(9, 20, 1.1), 20: .8},
            ('i', 0): {**along(0, 3, .8), 3: .7, 4: .3}, ('i', 7): along(0, 3, 1.), ('i', LAST): along(0, 7, 1.4),
            ('r', 5): along(K - 1, K + 7, 1.)}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


def line(q):
    q = np.array(q, float); f = [PchipInterpolator(q[:, 0], q[:, k]) for k in range(1, q.shape[1])]
    return lambda x: np.array([g(np.clip(x, q[0, 0], q[-1, 0])) for g in f])


def strokes():
    """the long lines of the body, each one stroke: which way it bends is fixed (made/lines.py bent), the places read only say where it lies"""
    xy = lambda q: [(v[0], v[1]) for v in q]; xz = lambda q: [(v[0], v[2]) for v in q]; two = lambda a, b: lambda x: np.array([a(x), b(x)])
    middle = bent(MIDDLE, (.27, .70, 3.42), n=60, stiff=.0008)  # hood an arch, hollow at the foot of the windscreen, one arch from there over the roof to the lid
    return dict(middle=lambda x: np.array([middle(x)]), rail=two(bent(xy(RAIL), (3.2,), n=40, stiff=.002), bent(xz(RAIL), (1.05, 2.1))), bright=two(bent(xy(SHUT) + BELT + BEHIND, (.50, 2.72)), bent(xz(SHUT) + ACROSS_BELT)),
                upper=two(bent(xy(UPPER)), bent(xz(UPPER))), crease=two(bent(xy(CREASE)), bent(xz(CREASE))), side=(lambda f: lambda x: np.array([f(x)]))(bent(list(zip(*SIDE)), (.30, 2.45))))


START = [(-.75, .150), (-.30, .165), (.05, .24), (.35, .36), (.70, .46), (1.0, .50)]  # how steeply the fender leaves the bright line across the car (fall for each metre out): as the hood arrives there


def fender():
    """the top of the fender: at every x one arch across the car, from the bright line to the upper edge of the lamp and behind that to the shoulder. It gets steeper all the way out and never flatter, so no hollow lies beside the line -> f(x, z): height, share of the way out"""
    G = strokes(); E = FRONT[5:] + CREASE[1:8]; y1, z1 = bent([(v[0], v[1]) for v in E]), bent([(v[0], v[2]) for v in E]); go = PchipInterpolator(*np.array(START).T)
    def at(x, z):
        a = G['bright'](x); h, w = a[0] - y1(x), z1(x) - a[1]; t = (z - a[1]) / w; s = np.minimum(go(np.clip(x, -.75, 1.)), h / w) * w; return a[0] - s * t - (h - s) * t * t, t
    return at


def targets(c):
    """where the surface should lie at every point of the cage, left half"""
    G = strokes(); mid, rail, belt, upper, crease = (G[k] for k in ('middle', 'rail', 'bright', 'upper', 'crease')); shut = belt; arch = fender(); P = np.full((c.n, 3), np.nan); put = lambda i, j, p: P.__setitem__(c.top[i, j], p)
    for j in range(COLUMNS): put(0, j, FRONT[j]); put(LAST, j, REAR[j])
    ease = lambda a, b: lambda i: a + (b - a) * (lambda t: t * t * (3 - 2 * t))(np.clip((i - 1) / 10, 0, 1)); lift, out = ease(.014, .006), ease(.012, .008)  # how full the shoulder is between the bright line and the crease
    for i in range(1, LAST):
        xm, xb, xc = AT['middle'][i], AT['belt'][i], AT['crease'][i]; ym = mid(xm)[0]; put(i, 0, (xm, ym, 0)); yc, zc = crease(xc); put(i, 7, (xc, yc, zc))
        if i <= 6:  # the hood: a flat arch across, that falls faster towards the fender
            ys, zs = shut(xb); put(i, 5, (xb, ys, zs))
            for j, t in enumerate(ACROSS[i], 1): x = xm + (xb - xm) * t ** 2.2; yk, zk = shut(x); top = mid(x)[0]; put(i, j, (x, top - (top - yk) * min(1, t * zs / zk) ** 2.4, t * zs))
            xm6, z6 = (xb + xc) / 2, (zs + zc) / 2 + out(i); put(i, 6, (xm6, arch(xm6, z6)[0], z6))
        else:
            xr = AT['rail'][i]; yr, zr = rail(xr); yb, zb = belt(xb); put(i, 3, (xr, yr, zr)); put(i, 5, (xb, yb, zb))
            for j, t in ((1, .34), (2, .68)): put(i, j, (xm + (xr - xm) * t ** 2.2, ym + (yr - ym) * t ** 2.1, zr * t))
            bow = np.interp(i, [7, 9, 12, 15, 17, 19], [.002, .007, .013, .016, .016, .010]); put(i, 4, ((xr + xb) / 2, (yr + yb) / 2 + bow * .55, (zr + zb) / 2 + bow))
            a = np.array([(xb + xc) / 2, (yb + yc) / 2 + lift(i), (zb + zc) / 2 + out(i)]); w = np.clip((i - 11) / 3, 0, 1); xu = (xb + xc) / 2; put(i, 6, a * (1 - w) + np.array([xu, *upper(xu)]) * w)
    front, tail = ([line(flow(q, 5, 40)) for q in L] for L in (NOSE, TAIL)); corner = COLUMNS - 1; side = G['side']; turn = flow(CORNER, 4, len(CORNER))
    for r in range(1, ROWS):
        t = min(1, (r / 3.2) ** .9)
        for k in range(COLUMNS):  # the nose: from the edge of the hood to the opening for the wheel
            e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['F'][k] * t; w = max(0, (k - 4) / 3); y = NOSE_Y[r] * (1 - w) + ([None, .725, .655][r] if r < 3 else SIDE_Y[r]) * w; P[c.ring[k, r]] = front[r - 1](z)[0], y, z
        for n in range(COLUMNS):  # the tail, from the tip of the lamp to the middle
            k = corner + LAST + n; e = P[c.ring[k, 0]]; z = e[2] * (1 - t) + LOW['R'][n] * t; w = max(0, 1 - n / 3); y = TAIL_Y[r]
            if r < 4: y = [None, turn[0][1], turn[1][1], turn[2][1]][r] * w + y * (1 - w)
            P[c.ring[k, r]] = (tail[r - 1](z)[0], y, z) if n else turn[r - 1]
        for i in range(1, LAST):
            k = corner + i; u = i / LAST; a, b = P[c.ring[corner, r]], P[c.ring[corner + LAST, r]]; low = a[0] + (b[0] - a[0]) * u; x = AT['crease'][i] * (1 - t) + low * t
            f = max(0, 1 - i / 2.5) ** 2; g = max(0, 1 - (LAST - i) / 3.5) ** 2; y0 = SIDE_Y[r]; y1 = crease(AT['crease'][i])[0]; y = min(y0, y1 - .055 * r) if r < 3 else y0; y = y * (1 - f - g) + a[1] * f + b[1] * g
            near, far = (max(0, 1 - q / 5) ** 2 for q in (i, LAST - i)); z = side(x)[0] - SIDE_IN[r]; z += near * (a[2] - side(a[0])[0] + SIDE_IN[r]) + far * (b[2] - side(b[0])[0] + SIDE_IN[r]); P[c.ring[k, r]] = x, y, z
    P[c.middle, 2] = 0
    return P


ARCH_ = 3.  # how much every point of the top of the fender counts beside those of the lines
FAIR = .04  # how much the lines are drawn straight (third differences) against going through where they were put


def points(c):
    """the cage whose surface goes through the targets"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    T = targets(c); f = c.fine(3); A, Z = f['A'][:c.n].tocsr(), f['Z'][:c.n].tocsr()
    rows = [(c.top[:, j], .6) for j in range(COLUMNS)] + [(c.top[i], .6) for i in range(7)] + [(c.top[i, :4], .6) for i in range(7, STATIONS)] + [(c.top[i, 2:], .12) for i in range(7, STATIONS)] + [(c.ring[:, r], 1.) for r in range(1, ROWS)] + [(c.ring[k], .4 if k < c.K - COLUMNS - 1 else .1) for k in range(c.K)]
    D = [(q[n:n + 4], w) for q, w in rows for n in range(len(q) - 3)]; i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D]); M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, LAST]].ravel()] = 6; keep[c.top[:, 0]] = 4; keep[c.top[7:, 3]] = 3; keep[c.top[1:, 5]] = 3; keep[c.top[1:, 7]] = 3
    W = sp.diags(keep); C = np.stack([spsolve((B.T @ W @ B + FAIR * M.T @ M).tocsc(), B.T @ (keep * T[:, k])) for k, B in ((0, A), (1, A))] + [np.zeros(c.n)], 1); free = np.setdiff1d(np.arange(c.n), c.middle); B = Z[:, free]; m = M[:, free]; C[free, 2] = spsolve((B.T @ W @ B + FAIR * m.T @ m).tocsc(), B.T @ (keep * T[:, 2]))
    arch = fender(); every, out = f['A'].tocsr(), f['Z'].tocsr(); x, z = every @ C[:, 0], out @ C[:, 2]  # the heights once more, now with the whole top of the fender asked to lie on its arch and not only its middle line
    k = np.nonzero((x > -.72) & (x < .50) & (z > .45))[0]; Y, t = arch(x[k], z[k]); near = (t > .04) & (t < .88) & (np.abs(every[k] @ C[:, 1] - Y) < .035); k, Y = k[near], Y[near]; w = ARCH_ * np.clip((.50 - x[k]) / .35, 0, 1) * np.clip((x[k] + .72) / .1, 0, 1); keep[c.top[1:6, 6]] = .05
    W, E = sp.diags(keep), every[k]; C[:, 1] = spsolve((A.T @ W @ A + FAIR * M.T @ M + E.T @ sp.diags(w) @ E).tocsc(), A.T @ (keep * T[:, 1]) + E.T @ (w * Y)); return C


def surface(level=5, relief=()):
    from surface import Surface
    return Surface(sys.modules[__name__], points(cage()), relief, level)


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); C = points(c); T = targets(c); r = refine(c, C, 4); P = r['P']; mid = 1.5; off = np.linalg.norm(P[:c.n] - T, axis=1); print('off the lines, mm: half', round(np.median(off) * 1000, 1), 'most', round(off.max() * 1000, 1))
    views = [((-4.6, 1.45, 3.6), (1.0, .66, 0), 23), ((7.9, 1.6, 3.6), (2.1, .66, 0), 23), ((mid, .9, 13), (mid, .72, 0), 13), ((-9, 1.0, 0), (0, .72, 0), 12), ((13, 1.1, 0), (3, .74, 0), 12), ((mid, 13, .01), (mid, 0, 0), 14)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(900, 480))
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
