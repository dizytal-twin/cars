"""Makes the car:   uv run --no-project --python 3.13 --with bpy==5.3.1 --with scipy --with shapely python cars/exodus/x80/make/make.py [folder] [fresh] [cores=3] [shade=0]
Writes x80.glb and x80.json (into cars/exodus/x80 when no folder is given).
shape.py is the skin, panels.py what is cut from it, parts.py and rims.py everything else. What was changed by hand in parts.glb (hand.py; notes.md says how) takes the place of what they make.
  fresh       what is in parts.glb does not count, it is written anew from the scripts: always after a change of them. With a folder it is written there, and the car's own stays
At the end the light that reaches each corner is worked out (pipeline/shade.mjs, a few minutes); shade=0 leaves it out, for a quick look at the shape.
The tools are in domains/vehicles/_module/pipeline/made."""
import hashlib
import json
import pickle
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from shape import HALF, HUB, MADE, TYRE, WHEELBASE, surface  # first: it knows where made/ is
import car
import glb
import hand
import hull
import panels
import parts
import rims
import sound
from cut import View, X, Y
from sheet import Sheets

NAME, ROOF = 'x80', 'gloss'                             # the roof between the two screens is black glass
BY, LICENCE = 'YunhoKim21', 'CC-BY-4.0'
MASS, STEER = 1869, 37                                   # kg empty, from the data sheet; degrees: what the turning circle of 11.62 m asks for
PIECES = car.PIECES
glb.ROLE.update(band=((.30, .012, .012), .16, 0, 1), turn=((.30, .30, .31), .20, 0, 1), reverse=((.42, .42, .43), .14, 0, 1), mesh=((.16, .16, .165), .5, 1, 0), mesh_low=((.028, .028, .029), .5, 0, 0), alloy=((.42, .42, .43), .36, .55, 0), spoke=((.15, .15, .155), .45, .5, 0), low=((.16, .16, .17), .06, 0, 1), high=((.16, .16, .17), .06, 0, 1), felt=((.062, .062, .064), .95, 0, 0))  # felt: under the hood and in the boot. As dark as plastic it was a black hole with the lid open
# alloy is lacquered metal: half of its light it scatters. As bare metal it showed nothing but the dark ground, and the wheels looked black
glb.AS.update(mesh='trim', mesh_low='trim', spoke='wheel', felt='trim')
r3 = lambda v: round(float(v), 3)


def points_of(S): return np.concatenate([S.body.P.reshape(-1, 3), S.ring.P.reshape(-1, 3)])


def middle_of(S): x = points_of(S)[:, 0]; return (x.min() + x.max()) / 2


def tinted(p):
    """how dark a pane is"""
    return dict(p, tint=np.full(len(p['P']), car.TINT.get(car.piece(p), .8))) if p['role'] == 'glass' else p


KIT = sorted(p.stem for p in MADE.glob('*.py')); WROTE = {p.stem: p.read_bytes() for d in (MADE, Path(__file__).parent) for p in sorted(d.glob('*.py'))}; KEPT = MADE.parents[4] / '.cache/made' / NAME              # what was cut before, so that a change of one file does not cut everything again


def kept(name, files, make):
    """what `make` gives, from the folder of what was made before when none of the files has changed since"""
    key = hashlib.sha1(b''.join(WROTE[n] for n in [*KIT, *files])).hexdigest()[:16]; f = KEPT / f'{name}-{key}.pickle'
    if f.exists(): return pickle.loads(f.read_bytes())
    out = make(); KEPT.mkdir(parents=True, exist_ok=True); [old.unlink() for old in KEPT.glob(name + '-*.pickle')]; f.write_bytes(pickle.dumps(out)); return out


def made(k):
    """all parts of a level but the wheels, in the frame of the car"""
    S = surface(); mid = middle_of(S); skin = ('shape', 'cut', 'panels'); drawn = lambda: kept(f'drawn{k}', skin, lambda: panels.outlines(S))
    def rest():
        B, R, _ = drawn(); S.body.relief = S.ring.relief = panels.RELIEFS[k]; A = car.pairs(*parts.fittings(S, B, R, k)) + parts.under(S, (19, 8, 7)[k], (.7, 1., 2.)[k]).both(); return A + (parts.opened(S, B, R, k) + parts.inside(S, B, k) if k < 2 else [])
    A = kept(f'skin{k}', skin, lambda: panels.both(panels.build(S, k, ROOF, drawn()))) + kept(f'rest{k}', (*skin, 'parts'), rest)
    if k: A = [dict(p, role='bright') if p['role'] == 'chrome' else p for p in A]
    return [tinted(dict(p, P=car.turn(p['P'], mid), N=car.turn(p['N']))) for p in A]


def told(S, L0):
    """the measured values, and what turns about what"""
    mid = middle_of(S); at = lambda p: car.at(p, mid); side = View(Sheets(S), S.body, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0]); skin = lambda x, y: float(S.body.at(side([[x, y]]))[0][0, 2]); span = lambda i, A: max(p['P'][:, i].max() for p in A) - min(p['P'][:, i].min() for p in A)
    ax = {h: mid - HUB[h][0] for h in 'FR'}; wheels = [dict(name=f'wheel_{e}{s}', at=[r3(HALF[e] * (1 if s == 'L' else -1)), r3(TYRE[e][0]), r3(ax[e])], radius=TYRE[e][0], width=TYRE[e][1], steer=e == 'F', drive=e == 'R', right=s == 'R', look=f'wheel_{e}L') for e in 'FR' for s in 'LR']
    body = [p for p in L0 if p.get('piece') not in ('mirror', 'plate') and p['name'] != 'fin']; size = dict(length=r3(span(2, body)), width=r3(span(0, body)), mirrors=r3(span(0, L0)), height=r3(max(p['P'][:, 1].max() for p in body)))
    doors = [dict(name='hood', side='centre', row='hood', at=at((.50, .925, 0)), axis=[-1, 0, 0], limits=[0, .85], grips=dict(out=at((-.745, .765, 0)), **{'in': at((-.70, .745, 0))}), of=[('hood', None)]),
             dict(name='trunk', side='centre', row='trunk', at=at((3.43, 1.06, 0)), axis=[1, 0, 0], limits=[0, 1.25], grips=dict(out=at((4.06, .72, 0)), **{'in': at((4.02, .71, 0))}), of=[('lid', None)])]
    for row, hinge, high, limit in (('F', .712, .62, 1.12), ('R', 1.822, .64, 1.05)):
        gx, gy, _ = panels.GRIPS['door' + row]
        for s, k in (('left', 1), ('right', -1)): doors.append(dict(name=f'door_{row}{s[0].upper()}', side=s, row='front' if row == 'F' else 'rear', at=at((hinge, high, (skin(hinge, high) - .045) * k)), axis=[0, -k, 0], limits=[0, limit], grips=dict(out=at((gx, gy, (skin(gx, gy) + .02) * k)), **{'in': at((gx - .30, gy - .09, .74 * k))}), of=[('door' + row, k < 0)]))
    x, y, z, radius, lean = parts.CABIN['wheel']; steer = dict(at=at((x, y, z)), rest=[round(float(np.sin(lean / 2)), 5), 0, 0, round(float(np.cos(lean / 2)), 5)], axis=[0, 0, 1], radius=radius)
    old = Path(__file__).resolve().parents[1] / (NAME + '.json'); measured = json.loads(old.read_text(encoding='utf-8')).get('levels') if old.exists() else None  # how loud the recordings are (npm run sounds): still true while they are the same
    info = dict(kind='made-' + NAME, size=size, wheels=wheels, wheelbase=WHEELBASE, track=[2 * HALF['F'], 2 * HALF['R']], mass=MASS, drive='rear', engine=sound.ENGINE, **({'levels': measured} if measured else {}), steer=STEER, middle=round(float(mid), 4), pieces=[dict(name=n, **(dict(on=o) if o else {})) for n, o in PIECES.items()],
                box=dict(centre=[0, r3((.08 + size['height']) / 2), 0], half=[r3(size['width'] / 2), r3((size['height'] - .08) / 2), r3(size['length'] / 2)]), doors=[{k: v for k, v in d.items() if k != 'of'} for d in doors], steering=steer, seats=[dict(s, hip=at(s['hip']), feet=dict(zip('lr', (at(f) for f in s['feet'])))) for s in parts.SEATS])
    return info, [dict(name='cabin', at=[0, 0, 0], of=[('cabin', None)]), dict(steer, name='steering', of=[('steering', None)]), *doors]


def parted(A, hinged):
    """what moves, each in the frame of its hinge, and the rest"""
    out = []
    for j in hinged: mine = [p for p in A if any(p['name'] == n and (r is None or bool(p.get('right')) == r) for n, r in j['of'])]; A = [p for p in A if not any(p is q for q in mine)]; M = car.matrix(j.get('rest')); out.append(car.joined([dict(p, P=(p['P'] - j['at']) @ M, N=p['N'] @ M) for p in mine]))
    return car.joined(A), out


def write(folder, L, wheel, outline=None):
    """levels of the body and of the two wheels -> the files of the car. outline: what was moved by hand, for the points the farthest level is laid round"""
    S = surface(); info, hinged = told(S, L[0]); folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); rolled = lambda e, k: [dict(p, pieces=None) for p in car.joined(wheel[e][k])]; L = L + [L[-1]] * (3 - len(L))
    (a0, b0), (a1, b1) = parted(L[0], hinged), parted(L[1], hinged); a2 = L[2] + [p for e in 'FR' for p in car.placed([w for w in info['wheels'] if w['name'][6] == e], wheel[e][2])]; points = points_of(S) @ np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0.]]) + [0, 0, middle_of(S)]; points = outline(points) if outline else points
    far = hull.hull(points, a2, info['wheels'], glb.ROLE); out = glb.save(str(folder / (NAME + '.glb')), 'made-' + NAME, [a0, a1, car.joined(a2), car.joined(far)], info, {f'wheel_{e}L': [rolled(e, 0), rolled(e, 1)] for e in 'FR'}, [dict(j, levels=[p, q]) for j, p, q in zip(hinged, b0, b1)], by=BY, licence=LICENCE)
    print(out, info['size']); return a2


def main(folder, fresh=False, cores=3, shade=1, levels=(0, 1, 2)):
    """the car, with what was changed by hand in parts.glb. fresh: as the scripts say, and parts.glb is written anew"""
    t = time.time()
    if cores == 1: L = [made(k) for k in levels]
    else:
        with ProcessPoolExecutor(cores) as pool: L = list(pool.map(made, levels))
    print('cut', round(time.time() - t, 1), 's'); W = {e: [rims.wheel(k, e) for k in range(3)] for e in 'FR'}; file = Path(__file__).with_name('parts.glb')
    if fresh and Path(folder).resolve() != file.parents[1]: file = Path(folder) / 'parts.glb'; file.parent.mkdir(parents=True, exist_ok=True)  # a trial in another folder leaves the car's own alone
    outline = None
    if fresh or not file.exists(): print(file.name, hand.write(file, L[0], W, told(surface(), L[0])[0], glb.ROLE), 'bytes')
    else: objects = hand.read(file); L, new, outline = hand.altered(objects, L); L = [[tinted(p) for p in A] for A in L]; W, more = hand.wheels_of(objects, W); print('changed by hand:', *(new + more or ['nothing']))
    a2 = write(folder, L, W, outline); print(round(time.time() - t, 1), 's')
    if shade: subprocess.run(['node', str(MADE.parent / 'shade.mjs'), str(Path(folder) / (NAME + '.glb'))], check=True, cwd=MADE.parents[4])
    for k, A in enumerate([*L[:2], a2]): count = {}; [count.__setitem__((p.get('name', ''), p['role']), count.get((p.get('name', ''), p['role']), 0) + len(p['F'])) for p in A]; print('LOD', k, sum(count.values()), sorted(((v, *n) for n, v in count.items()), reverse=True)[:24])


if __name__ == '__main__':
    A = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); F = [a for a in sys.argv[1:] if '=' not in a]; fresh = 'fresh' in F; F = [a for a in F if a != 'fresh']; main(F[0] if F else Path(__file__).resolve().parents[1], fresh, int(A.get('cores', 3)), int(A.get('shade', 1)))
