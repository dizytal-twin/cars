"""The skin of the car as something to draw on: two flat charts (made/surface.py), read from skin-body.glb and skin-ring.glb, which from_source.py made once from a CC BY model.

Axes while making (the same as in made/): x back from the front axle, y up, z to the left of the car, metres. Only the left half is made."""
import json
import struct
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MADE = next(p / 'domains/vehicles/_module/pipeline/made' for p in HERE.parents if (p / 'domains').is_dir())
sys.path.insert(0, str(MADE))
from cage import Cage  # noqa: E402
from surface import Chart, girth, smooth, unit  # noqa: E402

WHEELBASE = 2.766
RADIUS, TYRE = .330, dict(F=.265, R=.265)  # 265/35 R19: .334 free, a little less under load
HALF = dict(F=.799, R=.794)  # half the tracks
HUB = {'F': (0., RADIUS), 'R': (WHEELBASE, RADIUS)}
STATIONS, COLUMNS, ROWS = 22, 8, 8  # of the coarse cage the grids of the skin run along (from_source.py)
FINE = 16  # points of the grid from one line of that cage to the next


def grids(path):
    """name -> (points, normals), each [n][m][3]"""
    B = Path(path).read_bytes(); n = struct.unpack('<I', B[12:16])[0]; J = json.loads(B[20:20 + n]); D = B[28 + n:]; out = {}
    for k in J['nodes']:
        at = J['meshes'][k['mesh']]['primitives'][0]['attributes']; A = []
        for a in ('POSITION', 'NORMAL'): q = J['accessors'][at[a]]; A.append(np.frombuffer(D, '<i2', q['count'] * 4, J['bufferViews'][q['bufferView']]['byteOffset']).reshape(*k['extras']['grid'], 4)[..., :3] / 32767.)
        out[k['name']] = (A[0] * k['scale'][0], unit(A[1]))
    return out


def eased(q, by=14):
    """the plan of the bumpers without its small corners: places on the paper are counted along it, and round a sharp corner of it they would leap"""
    from scipy.ndimage import gaussian_filter1d
    e = np.concatenate([q[:0:-1] * [1, -1], q, q[-2::-1] * [1, -1]]); n = len(q); return gaussian_filter1d(e, by, axis=0)[n - 1:2 * n - 1]  # it runs on over the middle of the car as its own picture


class Skin:
    """body and ring as in made/surface.py Surface: the same rows, columns and places on the paper, only that the points come from a file"""
    def __init__(s, relief=()):
        G = {k: grids(HERE / f'skin-{k}.glb')[k] for k in ('body', 'ring')}; (B, NB), (Q, NQ) = ((a.copy() for a in G[n]) for n in ('body', 'ring')); h = FINE; J, I = COLUMNS - 1, STATIONS - 1
        s.h, s.cage = h, Cage(STATIONS, COLUMNS, ROWS, {}); low = (ROWS - 1) * h; s.row = lambda k: low + (J - k) * h; s.corner = (J + I) * h
        # both have the side of the car and the edges of hood and boot: there they are the same to the hair
        B[:, :low + 1], NB[:, :low + 1] = Q[J * h:(J + I) * h + 1], NQ[J * h:(J + I) * h + 1]
        for i, far, r in ((0, np.arange(10), np.s_[J * h::-1, -1]), (-1, -1 - np.arange(10), np.s_[(J + I) * h:, -1])):
            off = Q[r] - B[i, low:]
            for k, j in enumerate(far): B[j, low:] += off * (1 - smooth(np.array(k / 10)))
        for P, N, e in ((B, NB, np.s_[:, -1]), (Q, NQ, np.s_[0]), (Q, NQ, np.s_[-1])): P[e][..., 2] = 0; N[e][..., 2] = 0
        NB, NQ = unit(NB), unit(NQ)
        UB = np.stack([B[..., 0], girth(B, s.row(5), 0)], -1); base = (ROWS - 1 - 4) * h; line = eased(Q[:, base][:, [0, 2]]); far = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]; t = unit(np.gradient(line, axis=0)); q = Q.reshape(-1, 3)[:, [0, 2]]
        from scipy.spatial import cKDTree
        near = cKDTree(line).query(q)[1]; UR = np.stack([(far[near] + ((q - line[near]) * t[near]).sum(1)).reshape(Q.shape[:2]), girth(Q, base, 0)], -1)
        s.body, s.ring = Chart('body', B, NB, UB, relief), Chart('ring', Q, NQ, UR, relief)

    def look(s): return {c.name: dict(folded=round(c.bad, 5), stretch=c.stretch()) for c in (s.body, s.ring)}


def surface(): return Skin()


if __name__ == '__main__': print(surface().look())
