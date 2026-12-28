"""The skin of the car: a cage of a few hundred points (made/cage.py) and the smooth surface it stands for. Built like cars/exodus/x80/make/shape.py.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres.
Every number here is a place ON the skin. The cage that leads the surface through these places is solved for (cage_of), so a line can be typed in as it was measured.
The measures were taken from photographs whose cameras were solved for (notes.md), held to the data sheet: length 5.035, width 1.880, height 1.460, wheelbase 2.895."""
import sys
from pathlib import Path
import numpy as np

MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in Path(__file__).resolve().parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402

WHEELBASE = 2.895
HALF = {'F': .812, 'R': .8155}                          # half the track (1624 and 1631 mm on 20 inch wheels)
TYRE = {'F': (.345, .245), 'R': (.345, .245)}           # radius under the load of the car and width: 245/40 R20
RADIUS = TYRE['F'][0]
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 20, 8, 9

# along the car. MIDDLE: the middle of the car (x, y). RAIL: on the hood a line two thirds out, then the pillar and the edge of the roof, then the edge of the boot lid. BELT: the edge of the hood, then the sill of the windows. CREASE: the shoulder
MIDDLE = [(-.921, .785), (-.83, .850), (-.64, .926), (-.38, .980), (-.05, 1.020), (.360, 1.045), (.430, 1.066), (.66, 1.180), (.88, 1.295), (1.12, 1.397),
          (1.40, 1.448), (1.75, 1.4595), (2.12, 1.4585), (2.50, 1.441), (2.82, 1.402), (3.10, 1.298), (3.38, 1.186), (3.62, 1.092), (3.84, 1.030), (4.000, 1.014)]
RAIL = [(-.852, .7865, .480), (-.75, .857, .515), (-.575, .910, .540), (-.33, .953, .585), (.0, .985, .640), (.38, 1.008, .700), (.51, 1.030, .757), (.70, 1.095, .757), (.90, 1.200, .717), (1.15, 1.322, .665),
        (1.42, 1.405, .645), (1.76, 1.425, .638), (2.12, 1.420, .627), (2.48, 1.402, .612), (2.80, 1.345, .605), (3.09, 1.235, .615), (3.37, 1.135, .625), (3.60, 1.055, .632), (3.77, 1.000, .628), (3.883, .968, .613)]
BELT = [(-.789, .7855, .610), (-.70, .860, .632), (-.53, .908, .662), (-.30, .940, .705), (.0, .965, .757), (.30, .983, .787), (.52, .997, .792), (.72, 1.013, .800), (.93, 1.019, .806), (1.20, 1.027, .808),
        (1.48, 1.033, .807), (1.80, 1.0365, .803), (2.13, 1.037, .797), (2.47, 1.036, .788), (2.80, 1.032, .778), (3.08, 1.020, .766), (3.34, 1.003, .748), (3.54, .982, .732), (3.68, .962, .715), (3.79, .945, .700)]
CREASE = [(-.417, .790, .878), (-.35, .818, .890), (-.24, .852, .902), (-.06, .884, .905), (.17, .908, .900), (.40, .928, .886), (.58, .945, .875), (.76, .956, .868), (.95, .963, .865), (1.21, .968, .864),
          (1.48, .971, .865), (1.80, .973, .866), (2.12, .973, .867), (2.46, .971, .868), (2.76, .967, .862), (3.02, .960, .846), (3.25, .950, .818), (3.43, .936, .800), (3.56, .919, .793), (3.655, .898, .790)]
WING = [(-.645, .789, .770), (-.55, .842, .785), (-.40, .884, .802)]  # between BELT and CREASE the nose bends: the first three stations there

# the band round the car, from the shoulder (row 0) down to the sill (row 8), in plan: x at places across the car
ACROSS_F = [0, .17, .34, .51, .65, .76, .845, .900]
NOSE = {.752: [-.947, -.942, -.920, -.870, -.785, -.690, -.565, -.430], .705: [-.974, -.969, -.947, -.896, -.814, -.722, -.620, -.465], .625: [-.970, -.965, -.944, -.893, -.812, -.722, -.628, -.475], .520: [-.962, -.957, -.936, -.887, -.808, -.722, -.628, -.475],
        .420: [-.947, -.943, -.924, -.878, -.802, -.718, -.624, -.465], .345: [-.952, -.948, -.927, -.878, -.800, -.714, -.620, -.410], .278: [-.978, -.971, -.943, -.886, -.800, -.710, -.610, -.390], .205: [-.940, -.935, -.910, -.858, -.770, -.675, -.560, -.390]}
ACROSS_R = [0, .17, .34, .50, .62, .71, .770, .820]
TAIL = {.945: [4.019, 4.013, 3.993, 3.954, 3.903, 3.833, 3.748, 3.648], .865: [4.051, 4.046, 4.027, 3.986, 3.930, 3.845, 3.745, 3.625], .790: [4.058, 4.053, 4.035, 3.996, 3.942, 3.862, 3.772, 3.662], .700: [4.037, 4.032, 4.016, 3.982, 3.938, 3.871, 3.796, 3.706],
        .645: [4.033, 4.028, 4.013, 3.984, 3.944, 3.887, 3.822, 3.742], .580: [4.066, 4.061, 4.045, 4.016, 3.977, 3.925, 3.865, 3.790], .470: [4.051, 4.047, 4.032, 3.996, 3.957, 3.910, 3.858, 3.785], .325: [4.047, 4.043, 4.028, 3.988, 3.948, 3.904, 3.851, 3.776]}
SIDE = [[-.50, -.40, -.30, -.20, 0., .20, .42, .70, 1.00, 1.66, 2.20, 2.50, 2.75, 2.90, 3.16, 3.30, 3.45, 3.60, 3.70, 3.80], [.8980, .9210, .9310, .9350, .9370, .9340, .9240, .9180, .9160, .9160, .9170, .9220, .9310, .9350, .9330, .9280, .9120, .8850, .8580, .8180]]
LOW = [.80, 2.90, 3.30, 3.60, 3.87], [0, 0, .012, .055, .110]  # the lower edge of the side rises towards the back
SIDE_Y, SIDE_IN = [0, .900, .830, .730, .610, .490, .390, .280, .200], [0, .022, .006, 0, .005, .017, .013, .014, .020]  # the section of the side: how far it lies inside its widest line. Over the dark strip it draws in and comes out again
SHOULDER = [2.70, 3.20, 3.60], [0, 1, .6]  # over the rear wheel the side leans in from lower down (and the crease round the tail stands out): by how much more, for each row
BEHIND = [0, .040, .030, .008, -.004, -.018, -.014, -.006, 0]
FAIR = .006  # how much the lines are drawn straight (third differences), against going exactly through the places above


def sharp():
    """which lines of the cage are drawn tighter: the lip of the boot, the sill of the windows, the pillars, the shoulder, the crease round the tail"""
    along = lambda a, b, v: {i: v for i in range(a, b)}
    return {('i', 0): along(0, 7, .5), ('i', 19): {**along(0, 3, 1.3), 3: .8, 4: .4}, ('j', 5): {5: .3, 6: .7, **along(7, 14, 1.4), 14: .8, 15: .3}, ('j', 3): {**along(6, 10, .6), **along(16, 19, .5)}, ('j', 7): along(4, 17, .2), ('r', 6): along(25, 33, .8), ('r', 7): along(0, 7, .8), ('r', 8): along(0, 33, 1.)}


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
        glass = 6 < i < 16; P[c.top[i, 4]] = mix(b, d, .50) + ([0, .008, .013] if glass else [0, .003, .002] if i > 5 else [-.012, .004, 0] if not i else [0, .006, .0]); P[c.top[i, 6]] = WING[i] if i < len(WING) else mix(d, e, .5) + ([0, .004, .004] if glass else [0, .006, .006])
    ny, ty = np.array(list(NOSE)), np.array(list(TAIL)); nx, tx = np.array(list(NOSE.values())), np.array(list(TAIL.values())); last = STATIONS - 1; corner = COLUMNS - 1; top = P[c.ring[:, 0]]
    for r in range(1, ROWS):
        t = min(1, r / 1.6); fall = np.interp(r, [1, 2, 3, 4], [.5, .2, .05, 0]); near = .965 if r == ROWS - 1 else 1.  # from the places of the upper edge to those of the plan; the lowest line draws in
        for k in range(corner + 1): z = top[k, 2] * (1 - t) + ACROSS_F[k] * t; P[c.ring[k, r]] = np.interp(z, ACROSS_F, nx[r - 1]), ny[r - 1], z * near
        for n, k in enumerate(range(c.K - 1, c.K - 2 - corner, -1)): z = top[k, 2] * (1 - t) + ACROSS_R[n] * t; P[c.ring[k, r]] = np.interp(z, ACROSS_R, tx[r - 1]), min(ty[r - 1] + (top[k, 1] - top[c.K - 1, 1]) * fall, top[k, 1] - .036 * r if r < 3 else 9), z
        x0, x1 = P[c.ring[corner, r], 0], P[c.ring[corner + last, r], 0]; end = P[c.ring[corner + last, r], 1]; low = np.r_[0, np.cumsum(np.interp(np.arange(last), [0, 3, 6, 12, 15, 18], [.55, .8, 1.1, 1.1, .9, .55]))]; low = x0 + (x1 - x0) * low / low[-1]
        for i in range(1, last):
            f, b = max(0, 1 - i / 4) ** 1.5, max(0, 1 - (last - i) / 4) ** 1.5; x = top[corner + i, 0] * (1 - t) + low[i] * t if r < 3 else low[i]
            y = SIDE_Y[r] * (1 - f - b) + ny[r - 1] * f + end * b + np.interp(x, *LOW) * [0, .1, .5, 1][max(0, r - 5)] * (1 - b); y = min(y, top[corner + i, 1] - .038 * r) if r < 3 else y; P[c.ring[corner + i, r]] = x, y, np.interp(x, *SIDE) - np.interp(-y, -np.array(SIDE_Y[1:]), SIDE_IN[1:]) - np.interp(x, *SHOULDER) * BEHIND[r]
    for k in range(corner + 16, corner + 25):  # round the tail the shoulder and the crease run together: the two rows between them are drawn mostly on the straight way down, or the skin gets a dent over the lamp
        for r, w in ((1, .33), (2, .68)): q = P[c.ring[k, 0]] * (1 - w) + P[c.ring[k, 3]] * w + [0, 0, .012 if k < corner + 20 else 0]; P[c.ring[k, r]] = P[c.ring[k, r]] * .35 + q * .65
    P[c.middle, 2] = 0; return P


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
    c = cage(); T = places(c); C = cage_of(c, T); r = refine(c, C, 4); mid = 1.55; P = r['P']
    print('size', np.ptp(P, axis=0).round(3), 'x', P[:, 0].min().round(3), P[:, 0].max().round(3), 'top', P[:, 1].max().round(3), 'off the places', np.percentile(np.linalg.norm(P[:c.n] - T, axis=1), (50, 90, 100)).round(4))
    views = [((-4.9, 1.45, 3.9), (1.2, .68, 0), 22), ((8.3, 1.6, 3.9), (2.0, .70, 0), 22), ((mid, .9, 13), (mid, .74, 0), 13.5), ((-11, 1.0, 0), (0, .74, 0), 10), ((14, 1.1, 0), (3, .76, 0), 10), ((mid, 13, .01), (mid, 0, 0), 14)]
    look.sheet(r['F'], P, sys.argv[1], views=views, size=(760, 420))
