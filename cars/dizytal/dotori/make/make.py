"""Makes the car:   uv run --no-project --python 3.13 --with bpy==5.3.1 --with scipy --with shapely python cars/dizytal/dotori/make/make.py [folder]
Writes dotori.glb and dotori.json (into cars/dizytal/dotori when no folder is given). shape.py is the skin, panels.py what is cut from it, parts.py everything else; the tools are in domains/vehicles/_module/pipeline/made."""
import sys
import time
from pathlib import Path
import numpy as np
from shape import CREASE, HALF, HUB, RADIUS, TYRE, WHEELBASE, surface  # noqa: F401  first: it knows where made/ is
import car
import glb
import hull
import panels
import parts
from panels import X, Y, View
from sheet import Sheets

NAME, ROOF = 'dotori', 'paint'
PIECES = dict(shell=None, hood=None, trunk=None, bumper_F=None, bumper_R=None, fender_L=None, fender_R=None, door_FL=None, door_FR=None, glass_F=None, glass_R='trunk', glass_QL=None, glass_QR=None, glass_FL='door_FL', glass_FR='door_FR',
              mirror_L='door_FL', mirror_R='door_FR', lamp_FL='bumper_F', lamp_FR='bumper_F', lamp_RL=None, lamp_RR=None, plate_F='bumper_F', plate_R='bumper_R', wheel_FL=None, wheel_FR=None, wheel_RL=None, wheel_RR=None)
car.PIECES, car.ORDER = PIECES, list(PIECES)
r4 = lambda v: [round(float(x), 4) for x in v]


def main(folder):
    Path(folder).mkdir(parents=True, exist_ok=True); t = time.time(); S = surface(); drawn = panels.outlines(S); B, R, _ = drawn; X_ = np.concatenate([S.body.P.reshape(-1, 3), S.ring.P.reshape(-1, 3)]); mid = (X_[:, 0].min() + X_[:, 0].max()) / 2; at = lambda p: car.at(p, mid); L = []
    for k in range(3):
        A = panels.build(S, k, ROOF, drawn).both() + car.pairs(*parts.fittings(S, B, R, k)) + parts.under(S, (13, 9, 7)[k], (.7, 1., 2.)[k]).both() + parts.visor(S, k, ROOF)
        if k < 2: A += parts.opened(S, B, R, k) + parts.inside(S, B, k)
        if k: A = [dict(p, role='bright') if p['role'] == 'chrome' else p for p in A]
        L.append([dict(p, P=car.turn(p['P'], mid), N=car.turn(p['N'])) for p in A]); print('level', k, round(time.time() - t, 1), 's')
    side = View(Sheets(S), S.body, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0]); skin = lambda x, y: float(S.body.at(side([[x, y]]))[0][0, 2]); r3 = lambda v: round(float(v), 3)
    ax = {h: mid - HUB[h][0] for h in 'FR'}; wheels = [dict(name=f'wheel_{e}{s}', at=[r3(HALF * (1 if s == 'L' else -1)), r3(RADIUS), r3(ax[e])], radius=RADIUS, width=TYRE, steer=e == 'F', drive=e == 'F', right=s == 'R') for e in 'FR' for s in 'LR']
    height = max(p['P'][:, 1].max() for p in L[0]); wide = 2 * max(p['P'][:, 0].max() for p in L[0]); body = [p for p in L[0] if p.get('piece') != 'mirror']; size = dict(length=r3(max(p['P'][:, 2].max() for p in L[0]) - min(p['P'][:, 2].min() for p in L[0])), width=r3(2 * max(p['P'][:, 0].max() for p in body)), mirrors=r3(wide), height=r3(height))
    info = dict(kind='made-' + NAME, size=size, wheels=wheels, wheelbase=WHEELBASE, track=[2 * HALF, 2 * HALF], mass=1180, drive='front', steer=38, middle=round(mid, 4), pieces=[dict(name=n, **(dict(on=o) if o else {})) for n, o in PIECES.items()], box=dict(centre=[0, r3((.08 + size['height']) / 2), 0], half=[r3(size['mirrors'] / 2), r3((size['height'] - .08) / 2), r3(size['length'] / 2)]))
    gx, gy, _ = parts.GRIP; hinge = .575; doors = [dict(name='hood', side='centre', row='hood', at=at((.295, .985, 0)), axis=[-1, 0, 0], limits=[0, .9], grips=dict(out=at((-.560, .765, 0)), **{'in': at((-.52, .745, 0))}), of=[('hood', None)]),
                                                     dict(name='trunk', side='centre', row='trunk', at=at((2.488, 1.412, 0)), axis=[1, 0, 0], limits=[0, 1.30], grips=dict(out=at((2.965, .625, 0)), **{'in': at((2.92, .610, 0))}), of=[('lid', None)])]
    for s, k in (('left', 1), ('right', -1)): doors.append(dict(name='door_F' + s[0].upper(), side=s, row='front', at=at((hinge, .62, (skin(.53, .62) - .045) * k)), axis=[0, -k, 0], limits=[0, 1.15], grips=dict(out=at((gx, gy, (skin(gx, gy) + .02) * k)), **{'in': at((gx - .26, gy - .06, .70 * k))}), of=[('doorF', k < 0)]))
    x, y, z, radius, lean = parts.CABIN['wheel']; steer = dict(at=at((x, y, z)), rest=[round(float(np.sin(lean / 2)), 5), 0, 0, round(float(np.cos(lean / 2)), 5)], axis=[0, 0, 1], radius=radius)
    wing = dict(name='wing', on='trunk', at=at(parts.WING['at']), axis=[1, 0, 0], limits=parts.WING['limits'], speed=.9, by=[{'of': 'speed', 'table': [[17, 0], [21, .24]]}, {'of': 'slows', 'on': 6, 'off': 2}, {'hand': 'wing'}],
                gives=dict(down=[[0, .02], [.24, .22], [.42, .3]], drag=[[0, 0], [.24, .01], [.42, .09]]))  # up a little from 60 km/h on, all the way while it brakes hard or when its driver wants it so
    edge = lambda z: at((2.655, 1.345, z)); flow = lambda s, k: dict(name='flow_' + s, on='wing', colour=[1, .36, .03], power=[3, 2.4], by={'of': 'blink' + s, 'table': [[0, 0], [1, 1]]}, flow={'from': edge(0), 'to': edge(.5 * k), 'seconds': .28})  # runs from the middle outwards, each time the indicators light up
    glow = dict(name='glow', colour={'by': {'every': 8}, 'table': [[0, [.08, .5, 1]], [.5, [.6, .12, 1]], [1, [.08, .5, 1]]]}, power=[.2, 1], by={'hand': 'glow'}, rise=.4, fall=.6, ground=[{'from': [x * .70, 0, -.85], 'to': [x * .70, 0, .85], 'wide': .45, 'much': .6} for x in (1, -1)] + [{'from': [-.4, 0, z], 'to': [.4, 0, z], 'wide': .45, 'much': .5} for z in (1.62, -1.62)])  # light on the road under it, by a key
    info.update(controls=[dict(name='wing', says='뒷날개', kind='switch'), dict(name='glow', says='바닥 등', kind='switch')], joints=[wing], lights=[flow('L', 1), flow('R', -1), glow], doors=[{k: v for k, v in d.items() if k != 'of'} for d in doors], steering=steer, seats=[dict(s, hip=at(s['hip']), feet=dict(zip('lr', (at(f) for f in s['feet'])))) for s in parts.SEATS]); hinged = [dict(name='cabin', at=[0, 0, 0], of=[('cabin', None)]), dict(steer, name='steering', of=[('steering', None)]), *doors, dict({k: wing[k] for k in ('name', 'at', 'axis', 'limits')}, of=[('wing', None)])]

    def parted(A):
        """what moves, each in the frame of its hinge, and the rest"""
        out = []
        for j in hinged: mine = [p for p in A if any(p['name'] == n and (r is None or bool(p.get('right')) == r) for n, r in j['of'])]; A = [p for p in A if not any(p is q for q in mine)]; M = car.matrix(j.get('rest')); out.append(car.joined([dict(p, P=(p['P'] - j['at']) @ M, N=p['N'] @ M) for p in mine]))
        return car.joined(A), out

    rolled = lambda k: [dict(p, pieces=None) for p in car.joined(parts.wheel(k))]; (a0, b0), (a1, b1) = parted(L[0]), parted(L[1]); a2 = L[2] + car.placed(wheels, parts.wheel(2)); points = X_ @ np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0.]]) + [0, 0, mid]
    far = hull.hull(points, a2, wheels, glb.ROLE); told = glb.save(str(Path(folder) / (NAME + '.glb')), 'made-' + NAME, [a0, a1, car.joined(a2), car.joined(far)], info, [rolled(0), rolled(1)], [dict(j, levels=[p, q]) for j, p, q in zip(hinged, b0, b1)])
    print(told, size, round(time.time() - t, 1), 's')
    for k, A in enumerate((L[0], L[1], a2)): count = {}; [count.__setitem__((p.get('name', ''), p['role']), count.get((p.get('name', ''), p['role']), 0) + len(p['F'])) for p in A]; print('LOD', k, sorted(((v, *n) for n, v in count.items()), reverse=True)[:16])


if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
