"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
Every number here is a place ON the skin. The cage that leads the surface through these places is solved for (cage_of), so a line can be typed in as it was measured.
The measures come from a drawing of the car in four views; `real` brings them to the figures of the data sheet (length 4.995, width 1.925, height 1.465, overhangs .845 and 1.140)."""
import sys
from pathlib import Path
import numpy as np

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 3.010
HALF = {'F': .815, 'R': .8185}                          # half the track
TYRE = {'F': (.3517, .245), 'R': (.3513, .275)}         # radius and width: 245/45 R19 and 275/40 R19
RADIUS = TYRE['F'][0]
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 20, 8, 9

# along the car. MIDDLE: the middle of the car (x, y). RAIL: on the hood the fold beside its edge, then the pillar and the edge of the roof, then the edge of the boot lid. BELT: the edge of the hood, then the sill of the windows. CREASE: the shoulder
MIDDLE = [(-.753, .755), (-.60, .834), (-.38, .896), (-.10, .957), (.20, 1.002), (.440, 1.025), (.560, 1.018), (.78, 1.118), (1.02, 1.234), (1.28, 1.347),
          (1.52, 1.417), (1.82, 1.447), (2.16, 1.446), (2.52, 1.416), (2.87, 1.363), (3.18, 1.262), (3.47, 1.158), (3.68, 1.092), (3.87, 1.034), (4.005, 1.030)]
RAIL = [(-.670, .712, .585), (-.610, .791, .601), (-.37, .853, .651), (-.10, .900, .700), (.20, .937, .745), (.450, .958, .770), (.615, .980, .772), (.79, 1.047, .768), (1.00, 1.150, .735), (1.23, 1.262, .690),
        (1.47, 1.350, .645), (1.78, 1.395, .614), (2.13, 1.402, .600), (2.48, 1.374, .598), (2.82, 1.312, .604), (3.12, 1.218, .614), (3.42, 1.117, .630), (3.62, 1.034, .640), (3.79, .985, .628), (3.947, .998, .575)]
BELT = [(-.555, .718, .692), (-.49, .778, .698), (-.31, .834, .722), (-.07, .876, .757), (.20, .907, .798), (.450, .929, .828), (.640, .958, .812), (.83, .994, .803), (1.05, 1.003, .803), (1.29, 1.008, .803),
        (1.53, 1.012, .802), (1.83, 1.018, .799), (2.16, 1.024, .794), (2.50, 1.031, .784), (2.84, 1.039, .760), (3.12, 1.043, .738), (3.40, 1.026, .722), (3.60, .998, .714), (3.75, .968, .702), (3.865, .962, .680)]
CREASE = [(-.330, .734, .885), (-.265, .772, .892), (-.165, .820, .882), (.0, .862, .868), (.22, .890, .868), (.450, .904, .868), (.645, .922, .848), (.84, .937, .836), (1.05, .945, .829), (1.29, .949, .832),
          (1.53, .952, .834), (1.83, .954, .836), (2.15, .955, .833), (2.48, .954, .824), (2.80, .951, .806), (3.08, .947, .796), (3.33, .940, .792), (3.50, .932, .794), (3.62, .920, .797), (3.720, .900, .797)]

# the band round the car, from the shoulder (row 0) down to the sill (row 8), in plan: x at places across the car
ACROSS_F = [0, .17, .34, .51, .65, .76, .845, .900]
NOSE = {.685: [-.788, -.782, -.760, -.715, -.602, -.500, -.390, -.310], .600: [-.815, -.808, -.785, -.735, -.632, -.565, -.490, -.442], .510: [-.828, -.822, -.790, -.742, -.655, -.600, -.535, -.468], .420: [-.812, -.792, -.752, -.715, -.662, -.612, -.553, -.470],
        .350: [-.785, -.778, -.745, -.704, -.652, -.603, -.543, -.465], .285: [-.770, -.768, -.738, -.700, -.652, -.602, -.533, -.450], .235: [-.850, -.843, -.812, -.758, -.690, -.615, -.520, -.400], .200: [-.812, -.805, -.778, -.727, -.655, -.560, -.420, -.290]}
ACROSS_R = [0, .17, .34, .50, .62, .71, .760, .800]
TAIL = {.935: [3.982, 3.980, 3.970, 3.943, 3.885, 3.835, 3.785, 3.725], .860: [3.975, 3.972, 3.948, 3.915, 3.872, 3.815, 3.755, 3.690], .775: [3.982, 3.978, 3.955, 3.925, 3.885, 3.830, 3.775, 3.722], .700: [4.022, 4.018, 3.992, 3.950, 3.900, 3.850, 3.810, 3.775],
        .625: [4.066, 4.061, 4.034, 3.998, 3.955, 3.905, 3.865, 3.815], .530: [4.062, 4.058, 4.035, 4.003, 3.965, 3.925, 3.885, 3.830], .420: [4.060, 4.056, 4.036, 4.010, 3.975, 3.940, 3.895, 3.830], .300: [3.990, 3.988, 3.980, 3.965, 3.945, 3.918, 3.885, 3.820]}
SIDE = [[-.50, -.40, -.30, -.20, 0., .23, .40, .68, 1.20, 1.80, 2.30, 2.60, 2.85, 3.01, 3.27, 3.38, 3.50, 3.65, 3.80], [.872, .925, .940, .942, .943, .938, .930, .9215, .915, .9125, .913, .920, .932, .943, .945, .922, .900, .872, .838]]
LOW = [.80, 1.60, 2.70, 3.38, 3.65, 3.90], [0, .011, .012, .034, .074, .115]  # the lower edge of the side rises towards the back, most of it behind the rear wheel: by how much, at places along the car
SIDE_Y, SIDE_IN = [0, .865, .780, .690, .590, .480, .370, .265, .180], [0, .036, .010, .001, 0, .004, .010, .020, .045]  # the section of the side: how far it lies inside its widest line
TUCK = [.6, 1.6, 2.6, 2.9], [0, .05, .06, .02]  # and how far more the lowest line turns under the car
DOOR_IN = [0, -.014, -.008, .003, .012, .015, .010, -.008, 0]  # the same between the wheels, where the doors draw in: more of it
FAIR = .004  # how much the lines are drawn straight (third differences), against going exactly through the places above


def real(P):
    """from the drawing to the data sheet: its tail is 7 cm short, its sides 12 mm narrow, and it stands 15 mm too low on its wheels (seen in photographs from three sides)"""
    P = np.array(P, float); x, y, z = P[..., 0], P[..., 1], P[..., 2]
    return np.stack([np.where(x > WHEELBASE, WHEELBASE + (x - WHEELBASE) * 1.140 / 1.060, x), y + .015, z * .9625 / .950], -1)


def sharp():
    """which lines of the cage are drawn tighter: the lip of the hood and that of the boot, the sill of the windows, the fold of the hood and the pillars, the shoulder"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    return {('i', 0): {**along(0, 3, 1.6), 3: .6}, ('i', 19): {**along(0, 5, 2.2), 5: .5}, ('j', 5): {5: .3, 6: .7, **along(7, 14, 1.5), 14: .9, 15: .4}, ('j', 3): {**along(0, 5, .5), 5: .5, **along(6, 10, .6), **along(16, 19, .5)}, ('j', 7): along(4, 17, .4), ('r', 8): along(0, 33, 1.)}


def cage():
    return Cage(STATIONS, COLUMNS, ROWS, sharp())


def places(c):
    """where on the skin each point of the cage belongs, left half"""
    P = np.zeros((c.n, 3)); mix = lambda a, b, t: np.array(a, float) * (1 - t) + np.array(b, float) * t
    for i in range(STATIONS):
        a, b, d, e = np.array((*MIDDLE[i], 0.)), np.array(RAIL[i]), np.array(BELT[i]), np.array(CREASE[i])
        for j, t in ((1, .36), (2, .70)):  # over the roof the skin is a flat arch that turns down towards its edge
            q = mix(a, b, t); s = t ** 2.1; q[0], q[1] = a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s; P[c.top[i, j]] = q
        P[c.top[i, 0]], P[c.top[i, 3]], P[c.top[i, 5]], P[c.top[i, 7]] = a, b, d, e
        glass = 6 < i < 16; P[c.top[i, 4]] = mix(b, d, .50) + ([0, .008, .013] if glass else [0, .004, .004]); P[c.top[i, 6]] = mix(d, e, .5) + ([0, .003, .003] if glass else [0, .005, .005])
    ny, ty = np.array(list(NOSE)), np.array(list(TAIL)); nx, tx = np.array(list(NOSE.values())), np.array(list(TAIL.values())); last = STATIONS - 1; corner = COLUMNS - 1; top = P[c.ring[:, 0]]
    for r in range(1, ROWS):
        t = min(1, r / 2.2); fall = np.interp(r, [1, 2, 3, 4], [.5, .25, .1, 0])  # from the places of the upper edge to those of the plan
        for k in range(corner + 1): z = top[k, 2] * (1 - t) + ACROSS_F[k] * t; P[c.ring[k, r]] = np.interp(z, ACROSS_F, nx[r - 1]), ny[r - 1] + (.018 * np.exp(-(z / .38) ** 2) if r == ROWS - 1 else 0), z
        for n, k in enumerate(range(c.K - 1, c.K - 2 - corner, -1)): z = top[k, 2] * (1 - t) + ACROSS_R[n] * t; P[c.ring[k, r]] = np.interp(z, ACROSS_R, tx[r - 1]), ty[r - 1] + (top[k, 1] - top[c.K - 1, 1]) * fall, z
        x0, x1 = P[c.ring[corner, r], 0], P[c.ring[corner + last, r], 0]; end = P[c.ring[corner + last, r], 1]; low = np.r_[0, np.cumsum(np.interp(np.arange(last), [0, 3, 6, 12, 15, 18], [.55, .8, 1.1, 1.1, .9, .55]))]; low = x0 + (x1 - x0) * low / low[-1]
        for i in range(1, last):
            f, b = max(0, 1 - i / 4) ** 1.5, max(0, 1 - (last - i) / 4) ** 1.5; x = top[corner + i, 0] * (1 - t) + low[i] * t if r < 3 else low[i]
            y = SIDE_Y[r] * (1 - f - b) + ny[r - 1] * f + end * b + np.interp(x, *LOW) * [0, .1, .5, 1][max(0, r - 5)] * (1 - b); P[c.ring[corner + i, r]] = x, y, np.interp(x, *SIDE) - np.interp(-y, -np.array(SIDE_Y[1:]), SIDE_IN[1:]) - np.interp(-y, -np.array(SIDE_Y[1:]), DOOR_IN[1:]) * np.interp(x, [.45, .95, 2.3, 2.75], [0, 1, 1, 0]) - (np.interp(x, *TUCK) if r == ROWS - 1 else 0)
    P[c.middle, 2] = 0; return real(P)


def cage_of(c, T):
    """the cage whose surface goes through the places T, with lines that bend evenly"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    f = c.fine(4); own = np.arange(c.n); rows = [c.top[:, j] for j in range(COLUMNS)] + [c.top[i] for i in range(STATIONS)] + [c.ring[:, r] for r in range(1, ROWS)] + [c.ring[k] for k in range(c.K)]
    D = [line[n:n + 4] for line in rows for n in range(len(line) - 3)]; i = np.repeat(np.arange(len(D)), 4); M = sp.csr_matrix((np.tile([-1, 3, -3, 1.], len(D)), (i, np.concatenate(D))), (len(D), c.n)); out = np.zeros((c.n, 3))
    for k, A in enumerate((f['A'], f['A'], f['Z'])):
        A = A[own]; keep = sp.identity(c.n) * 1e-6; out[:, k] = spsolve((A.T @ A + FAIR * M.T @ M + keep).tocsc(), A.T @ T[:, k] + 1e-6 * T[:, k])
    out[c.middle, 2] = 0; return out


def points(c): return cage_of(c, places(c))


def surface(level=5, relief=()):
    from surface import Surface
    return Surface(sys.modules[__name__], points(cage()), relief, level)


if __name__ == '__main__':  # python shape.py <picture.png>: the bare skin in clay and in stripes
    import look
    from cage import refine
    c = cage(); T = places(c); C = cage_of(c, T); r = refine(c, C, 4); mid = 1.6; P = r['P']
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3), 'off the places', np.percentile(np.linalg.norm(P[:c.n] - T, axis=1), (50, 90, 100)).round(4))
    views = [((-4.9, 1.45, 3.9), (1.2, .68, 0), 22), ((8.3, 1.6, 3.9), (2.0, .70, 0), 22), ((mid, .9, 13), (mid, .74, 0), 13.5), ((-11, 1.0, 0), (0, .74, 0), 10), ((14, 1.1, 0), (3, .76, 0), 10), ((mid, 13, .01), (mid, 0, 0), 14)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(760, 420))
