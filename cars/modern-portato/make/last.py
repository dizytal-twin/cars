"""The last level (from 180 m): about a hundred triangles. made/hull.py wraps a car in one hood, which over a lorry becomes a tent from the hoop to the bonnet; here cab, bed and frame stay three things. Each face has one colour: what is fixed (r, g, b) and how much of the paint."""
import numpy as np
from bed import FLOOR, HEAD, OUT, TAIL, TOPS, at
from cab import SIDEWALL

PAINT, GLASS, ZINC, DARK, RED, LAMP = (0, 0, 0, 1), (.05, .055, .06, 0), (.25, .30, .35, 0), (.045, .045, .046, 0), (.30, .03, .015, 0), (.30, .20, .13, 0)


def last(X, parts, wheels, roles, n=7):
    F = []
    def face(colour, q, out):
        q = np.array([[z, y, at(x)] for x, y, z in q], float); m = np.cross(q[1] - q[0], q[2] - q[0]); m = m / np.linalg.norm(m); q, m = (q, m) if m @ out > 0 else (q[::-1], -m); k = len(q); far = np.tile(np.array(colour, float), (k, 1))
        F.append(dict(role='far', P=q, N=np.tile(m, (k, 1)), F=np.array([[0, i, i + 1] for i in range(1, k - 1)]), far=far, col=np.clip(far[:, :3] + far[:, 3:], 0, 1)))
    side = [(-1.13, .33), (-1.20, .64), (-1.10, .92), (-.92, 1.222), (-.39, 1.845), (-.10, 1.930), (.79, 1.930), (.850, 1.35), (.842, .43)]; w = [float(SIDEWALL(y)) - (.05 if y > 1.9 else 0) - (.05 if x < -.9 else 0) for x, y in side]; mid = np.array([0, 1.1, at(-.1)])
    for i in range(8): (x0, y0), (x1, y1) = side[i], side[i + 1]; c = np.array([0, (y0 + y1) / 2, at((x0 + x1) / 2)]); face(PAINT, [(x0, y0, w[i]), (x1, y1, w[i + 1]), (x1, y1, -w[i + 1]), (x0, y0, -w[i])], c - mid)
    face(GLASS, [(-.908, 1.25, .69), (-.408, 1.838, .61), (-.408, 1.838, -.61), (-.908, 1.25, -.69)], (0, .6, .8)); face(GLASS, [(.858, 1.53, .43), (.836, 1.79, .43), (.836, 1.79, -.43), (.858, 1.53, -.43)], (0, 0, -1))
    for s in (1, -1):
        o = np.array([s, 0, 0]); face(PAINT, [(x, y, s * v) for (x, y), v in zip(side, w)], o); face(GLASS, [(x, y, s * (float(SIDEWALL(y)) + .012)) for x, y in ((-.55, 1.20), (.60, 1.40), (.60, 1.80), (-.17, 1.75))], o)
        face(PAINT, [(HEAD, .70, s * OUT), (TAIL + .055, .70, s * OUT), (TAIL + .055, TOPS, s * OUT), (HEAD, TOPS, s * OUT)], o); face(ZINC, [(HEAD, FLOOR, s * .815), (TAIL, FLOOR, s * .815), (TAIL, TOPS, s * .815), (HEAD, TOPS, s * .815)], -o); face(DARK, [(.84, .43, s * .60), (3.75, .43, s * .60), (3.75, .70, s * .60), (.84, .70, s * .60)], o)
        face(RED, [(TAIL + .06, .52, s * .40), (TAIL + .06, .52, s * .80), (TAIL + .06, .68, s * .80), (TAIL + .06, .68, s * .40)], (0, 0, -1)); face(LAMP, [(-1.198, .70, s * .54), (-1.198, .70, s * .77), (-1.075, 1.0, s * .76), (-1.075, 1.0, s * .62)], (0, .2, 1))
    face(PAINT, [(TAIL + .055, .50, OUT), (TAIL + .055, .50, -OUT), (TAIL + .055, TOPS, -OUT), (TAIL + .055, TOPS, OUT)], (0, 0, -1)); face(ZINC, [(TAIL, FLOOR, .815), (TAIL, FLOOR, -.815), (TAIL, TOPS, -.815), (TAIL, TOPS, .815)], (0, 0, 1)); face(ZINC, [(HEAD, FLOOR, .815), (TAIL, FLOOR, .815), (TAIL, FLOOR, -.815), (HEAD, FLOOR, -.815)], (0, 1, 0))
    face(ZINC, [(HEAD, FLOOR, .80), (HEAD, FLOOR, -.80), (HEAD, 1.50, -.752), (HEAD, 1.50, .752)], (0, 0, -1)); face(PAINT, [(HEAD - .02, .70, .80), (HEAD - .02, .70, -.80), (HEAD - .02, 1.50, -.752), (HEAD - .02, 1.50, .752)], (0, 0, 1))
    for a in wheels:
        s = np.sign(a['at'][0]); x = 1.35 - a['at'][2]; r = a['radius']; y = a['at'][1]; o, i = (abs(a['at'][0]) + a['width'] / 2) * s, (abs(a['at'][0]) - a['width'] / 2) * s
        face(DARK, [(x + r * np.cos(t), y + r * np.sin(t), o) for t in np.radians([-120, -60, 0, 60, 120, 180])], (s, 0, 0))
        for d in (1, -1): face(DARK, [(x + d * r * .8, .03, o), (x + d * r * .8, y + .15, o), (x + d * r * .8, y + .15, i), (x + d * r * .8, .03, i)], (0, 0, -d))
    return F
