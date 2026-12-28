"""The last level (from 180 m): one closed box of the van's own section with its windows, bumpers and wheels as flat faces, about 150 triangles. Each face has one colour: what is fixed (r, g, b) and how much of the paint."""
import numpy as np
from walls import SIDEWALL

MID = .766; at = lambda x: MID - x; UP = .022
PAINT, GLASS, DARK, RED, LAMP = (0, 0, 0, 1), (.05, .055, .06, 0), (.045, .045, .046, 0), (.30, .03, .015, 0), (.40, .40, .41, 0)


def last(X, parts, wheels, roles, n=7):
    F = []
    def face(colour, q, out):
        q = np.array([[z, y + UP, at(x)] for x, y, z in q], float); m = np.cross(q[1] - q[0], q[2] - q[0]); m = m / np.linalg.norm(m); q, m = (q, m) if m @ np.asarray(out, float) > 0 else (q[::-1], -m); k = len(q); far = np.tile(np.array(colour, float), (k, 1))
        F.append(dict(role='far', P=q, N=np.tile(m, (k, 1)), F=np.array([[0, i, i + 1] for i in range(1, k - 1)]), far=far, col=np.clip(far[:, :3] + far[:, 3:], 0, 1)))
    side = [(-.86, .32), (-.945, .42), (-.935, .60), (-.835, .88), (-.66, 1.07), (-.16, 1.62), (.12, 1.746), (.55, 1.806), (1.35, 1.866), (2.06, 1.842), (2.24, 1.755), (2.33, 1.56), (2.455, 1.08), (2.49, .60), (2.47, .37)]
    w = [.60, .62, .63, .60, .585, .52, .43, .39, .39, .37, .42, .54, .625, .645, .64]; mid = np.array([0, 1.0, 0])
    for i in range(len(side) - 1): (x0, y0), (x1, y1) = side[i], side[i + 1]; c = np.array([0, (y0 + y1) / 2, at((x0 + x1) / 2)]); face(PAINT, [(x0, y0, w[i]), (x1, y1, w[i + 1]), (x1, y1, -w[i + 1]), (x0, y0, -w[i])], c - mid)
    face(PAINT, [(-.86, .32, .60), (2.47, .37, .64), (2.47, .37, -.64), (-.86, .32, -.60)], (0, -1, 0)); face(GLASS, [(-.655, 1.09, .55), (-.185, 1.605, .47), (-.185, 1.605, -.47), (-.655, 1.09, -.55)], (0, .6, .8)); face(GLASS, [(2.462, 1.13, .54), (2.330, 1.62, .43), (2.330, 1.62, -.43), (2.462, 1.13, -.54)], (0, .2, -1))
    for s in (1, -1):
        o = np.array([s, 0, 0]); b = [(-.58, .32), (-.60, .62), (-.55, 1.07), (-.14, 1.56), (2.18, 1.63), (2.37, 1.08), (2.40, .60), (2.38, .37)]; bw = [float(SIDEWALL(y)) + .004 for x, y in b]; m = len(b)
        face(PAINT, [(x, y, s * v) for (x, y), v in zip(b, bw)][:3] + [(b[5][0], b[5][1], s * bw[5]), (b[6][0], b[6][1], s * bw[6]), (b[7][0], b[7][1], s * bw[7])], o); face(PAINT, [(b[i][0], b[i][1], s * bw[i]) for i in (2, 3, 4, 5)], o)
        near = [(-.86, .32, .60), (-.935, .60, .63), (-.66, 1.07, .585), (-.16, 1.62, .52)]; f = [(b[i][0], b[i][1], bw[i]) for i in range(4)]
        for i in range(3): face(PAINT, [(x, y, s * z) for x, y, z in (near[i], near[i + 1], f[i + 1], f[i])], (s, 0, .8))
        h = [(.12, 1.746, .43), (.55, 1.806, .39), (1.35, 1.866, .39), (2.06, 1.842, .37), (2.24, 1.755, .42)]; face(PAINT, [(-.16, 1.62, s * .52), *[(x, y, s * z) for x, y, z in h[:3]], (.90, 1.60, s * bw[4]), (-.14, 1.56, s * bw[3])], (s, .8, 0)); face(PAINT, [*[(x, y, s * z) for x, y, z in h[2:]], (2.18, 1.63, s * bw[4]), (.90, 1.60, s * bw[4])], (s, .8, 0))
        back = [(2.24, 1.755, .42), (2.33, 1.56, .54), (2.455, 1.08, .625), (2.49, .60, .645), (2.47, .37, .64)]; f = [(b[i][0], b[i][1], bw[i]) for i in (4, 4, 5, 6, 7)]
        for i in range(4): face(PAINT, [(x, y, s * z) for x, y, z in ((back[i], back[i + 1], f[i + 1]) if i == 0 else (back[i], back[i + 1], f[i + 1], f[i]))], (s, .2, -.8))
        for q in ([(-.43, 1.13), (.39, 1.15), (.40, 1.565), (.03, 1.55), (-.13, 1.505)], [(.58, 1.10), (1.41, 1.11), (1.41, 1.595), (.58, 1.585)], [(1.50, 1.125), (2.27, 1.135), (2.19, 1.60), (1.50, 1.595)]): face(GLASS, [(x, y, s * (float(SIDEWALL(y)) + .012)) for x, y in q], o)
        face(RED, [(2.483, .74, s * .55), (2.483, .74, s * .65), (2.470, 1.01, s * .64), (2.470, 1.01, s * .55)], (0, 0, -1)); face(LAMP, [(-.905, .75, s * .31), (-.905, .75, s * .60), (-.855, .885, s * .59), (-.855, .885, s * .31)], (0, .2, 1))
    for a in wheels:
        s = np.sign(a['at'][0]); x = MID - a['at'][2]; r = a['radius']; y = a['at'][1] - UP; o, i = (abs(a['at'][0]) + a['width'] / 2 + .012) * s, (abs(a['at'][0]) - a['width'] / 2) * s
        face(DARK, [(x + r * np.cos(t), y + r * np.sin(t), o) for t in np.radians([-120, -60, 0, 60, 120, 180])], (s, 0, 0))
        for d in (1, -1): face(DARK, [(x + d * r * .5, y - r * .866, o), (x + d * r, y, o), (x + d * r, y, i), (x + d * r * .5, y - r * .866, i)], (0, 0, -d))
    return F
