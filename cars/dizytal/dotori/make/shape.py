"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
Four lines run along the car: MIDDLE, RAIL (edge of the roof), BELT (sill of the windows), CREASE (shoulder).
From the shoulder down a band goes round the whole car: nose, side, tail."""
import sys
from pathlib import Path
import numpy as np

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE, RADIUS, TYRE, HALF = 2.40, .302, .195, .722  # HALF: half the track
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 18, 8, 8

MIDDLE = [(-.553, .786), (-.496, .858), (-.345, .925), (-.10, .966), (.14, .991), (.360, 1.012), (.530, 1.130), (.715, 1.285), (.925, 1.425),
          (1.18, 1.486), (1.50, 1.503), (1.80, 1.500), (2.12, 1.478), (2.46, 1.425), (2.665, 1.330), (2.785, 1.170), (2.872, 1.020), (2.915, .930)]
RAIL = {5: (.425, .996, .622), 6: (.600, 1.102, .668), 7: (.785, 1.248, .640), 8: (.980, 1.378, .604), 9: (1.225, 1.438, .580), 10: (1.52, 1.456, .568), 11: (1.81, 1.453, .565), 12: (2.11, 1.432, .563),
        13: (2.41, 1.383, .560), 14: (2.590, 1.290, .562), 15: (2.710, 1.140, .560), 16: (2.818, 1.004, .520), 17: (2.888, .925, .43)}
BELT = {5: (.46, .938, .735), 6: (.68, .945, .757), 7: (.90, .950, .767), 8: (1.12, .955, .770), 9: (1.34, .960, .770), 10: (1.58, .966, .767), 11: (1.83, .974, .762), 12: (2.09, .983, .752),
        13: (2.33, .990, .738), 14: (2.500, .990, .720), 15: (2.632, .976, .692), 16: (2.748, .946, .652), 17: (2.832, .909, .582)}
CREASE = [(-.388, .764, .652), (-.275, .806, .716), (-.100, .832, .759), (.09, .848, .782), (.30, .855, .791), (.50, .862, .796), (.70, .867, .799), (.92, .871, .801), (1.13, .875, .802),
          (1.35, .879, .803), (1.58, .884, .803), (1.82, .889, .803), (2.06, .894, .801), (2.28, .897, .796), (2.450, .895, .784), (2.575, .885, .760), (2.688, .874, .726), (2.768, .860, .678)]
HOOD = (.33, .36, .41, .46, .53), (.50, .565, .625, .672, .712)  # how far across the car rail and belt lie on the hood, where they are only places on one round sheet

# plan of the band where it is widest: how far forward the nose is at a place across the car, how wide the side is along it, how far back the tail is
NOSE = [[0, .15, .30, .42, .52, .60, .67, .725, .765, .795], [-.622, -.617, -.600, -.574, -.538, -.492, -.434, -.366, -.290, -.198]]
SIDE = [[-.40, -.30, -.20, -.05, .15, .50, 1.2, 1.9, 2.3, 2.45, 2.60, 2.72, 2.80], [.698, .758, .794, .820, .829, .830, .830, .830, .829, .822, .800, .764, .728]]
TAIL = [[0, .15, .30, .42, .52, .60, .67, .725, .765, .795], [2.978, 2.975, 2.963, 2.943, 2.915, 2.878, 2.828, 2.766, 2.692, 2.605]]
# the band from its upper edge (row 0) to the sill (row 7): heights, and how far it stands back from the plan above
FRONT_Y, FRONT_IN = [0, .708, .630, .545, .455, .365, .275, .198], [0, .036, .012, .0, .0, .008, .024, .062]
SIDE_Y, SIDE_IN = [0, .780, .680, .575, .465, .360, .265, .190], [0, .011, .001, .0, .005, .013, .024, .056]
TAIL_Y, TAIL_IN = [0, .860, .775, .680, .570, .455, .345, .245], [0, .036, .026, .018, .0, .0, .010, .050]
FAIR = .25  # how much the lines of the cage are drawn straight (third differences), against staying where they were put


def sharp():
    """which lines of the cage are drawn tighter: the edge of the roof beside the windscreen, the sill of the windows, the shoulder"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    return {('j', 5): {5: .5, 6: 1., **along(7, 13, 1.4), 13: 1., 14: .6, 15: .3}, ('j', 7): {4: .4, **along(5, 13, .9), 13: .6, 14: .3}, ('r', 7): along(0, 31, 1.)}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


def points(c):
    """the points of the cage, left half"""
    P = np.zeros((c.n, 3)); mix = lambda a, b, t: np.array(a, float) * (1 - t) + np.array(b, float) * t
    for i in range(STATIONS):
        a, e = (*MIDDLE[i], 0.), CREASE[i]
        across = lambda z: (a[0] + (e[0] - a[0]) * (z / e[2]) ** 2.2, a[1] + (e[1] - a[1]) * (z / e[2]) ** 2.7, z)
        b, d = (across(HOOD[0][i]), across(HOOD[1][i])) if i < 5 else (RAIL[i], BELT[i])
        for j, t in ((1, .36), (2, .70)):  # over the roof the skin is a flat arch that turns down towards its edge
            q = mix(a, b, t); s = t ** 2.2; q[0], q[1] = a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s; P[c.top[i, j]] = q
        P[c.top[i, 0]], P[c.top[i, 3]], P[c.top[i, 5]], P[c.top[i, 7]] = a, b, d, e
        P[c.top[i, 4]] = mix(b, d, .50) + [0, .010, .016]; P[c.top[i, 6]] = mix(d, e, .5) + [0, .008, .008]
        if i < 5: P[c.top[i, 4]], P[c.top[i, 6]] = across((b[2] + d[2]) / 2), across(d[2] * .45 + e[2] * .55)
    top = P[c.ring[:, 0]]; last = STATIONS - 1; corner = COLUMNS - 1
    for r in range(1, ROWS):
        t = min(1, r / 2.5)  # from the places of the upper edge to even steps along the plan
        for k in range(corner):
            z = top[k, 2] * (1 - t) + [0, .115, .230, .345, .455, .560, .655][k] * t; w = (k / corner) ** 2
            P[c.ring[k, r]] = np.interp(z, *NOSE) + FRONT_IN[r], FRONT_Y[r] * (1 - w) + SIDE_Y[r] * w - .012 * w * (r < 3), z
        for k in range(corner, corner + last + 1):
            i = k - corner; low = np.linspace(-.395, 2.79, last + 1)[i]; x = top[k, 0] * (1 - t) + low * t
            f = max(0, 1 - i / 3) ** 2; b = max(0, 1 - (last - i) / 3) ** 2; y = SIDE_Y[r] * (1 - b) + TAIL_Y[r] * b
            P[c.ring[k, r]] = x, y, np.interp(x, *SIDE) - SIDE_IN[r] * (1 - max(f, b) * .4)
        for n, k in enumerate(range(corner + last + 1, c.K)):
            z = top[k, 2] * (1 - t) + [.655, .560, .455, .345, .230, .115, 0][n] * t
            P[c.ring[k, r]] = np.interp(z, *TAIL) - TAIL_IN[r], TAIL_Y[r], z
    P[c.middle, 2] = 0
    return faired(c, P)


def faired(c, P):
    """the same points moved a few millimetres so that every line of the cage bends evenly; the sill of the windows stays an edge"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    rows = [(c.top[:, j], 1.) for j in range(COLUMNS)] + [(c.top[i], 1.) for i in (0, 1, 2, 3, 4, 16, 17)] + [(c.ring[:, r], 1.) for r in range(1, ROWS)] + [(c.ring[k], .5) for k in range(c.K)]
    D = [(line[n:n + 4], w) for line, w in rows for n in range(len(line) - 3)]
    i = np.repeat(np.arange(len(D)), 4); j = np.concatenate([q for q, _ in D]); v = np.concatenate([np.array([-1, 3, -3, 1.]) * w for _, w in D])
    M = sp.csr_matrix((v, (i, j)), (len(D), c.n)); keep = np.ones(c.n); keep[c.top[[0, -1], 0]] = 20
    Q = spsolve((sp.diags(keep) + FAIR * M.T @ M).tocsc(), P * keep[:, None]); Q[c.middle, 2] = 0
    return Q


def surface(level=5, relief=()):
    from surface import Surface
    return Surface(sys.modules[__name__], points(cage()), relief, level)


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); r = refine(c, points(c), 4); mid = WHEELBASE / 2 - .02
    views = [((-4.6, 1.45, 3.6), (1.1, .68, 0), 21), ((6.8, 1.6, 3.6), (1.3, .70, 0), 21), ((mid, .9, 11), (mid, .74, 0), 13.5), ((-9, 1.0, 0), (0, .74, 0), 11), ((12, 1.1, 0), (3, .76, 0), 11), ((mid, 11, .01), (mid, 0, 0), 14)]
    look.sheet(r['F'], r['P'], sys.argv[1], views=views, size=(760, 420)); P = r['P']
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3))
