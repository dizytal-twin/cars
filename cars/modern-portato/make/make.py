"""Makes the truck:   uv run --no-project --python 3.13 --with bpy==5.3.1 --with scipy --with shapely python cars/modern-portato/make/make.py [folder]
Writes modern-portato.glb and modern-portato.json (into cars/modern-portato when no folder is given). skin.py: how a sheet is laid on a surface; cab.py: the cab; fit.py: what is set into it; bed.py: frame, bed, wheels. Then: shade.mjs, npm run engine, npm run check."""
import sys
import time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[2] / 'domains/vehicles/_module/pipeline/made')]
import numpy as np
import skin  # noqa: F401  first: it brings bpy
import blocks
import car
import glb
import bed
import cab
import fit
import last
from bed import MID, at

glb.ROLE.update(zinc=((.25, .30, .35), .52, .15, 0), turn=((.62, .19, .012), .22, 0, 1), band=((.34, .012, .012), .20, 0, 1), reverse=((.50, .50, .51), .16, 0, 1), silver=((.50, .50, .52), .26, .8, 0), low=((.17, .18, .19), .10, .7, 1), high=((.42, .43, .44), .06, .5, 1), wheel=((.46, .465, .475), .40, .35, 0))
glb.AS.update(zinc='trim')
PIECES = ['hood', 'grille', 'bumper_F', 'bumper_R', 'door_FL', 'door_FR', 'glass_F', 'glass_R', 'glass_QL', 'glass_QR', 'glass_FL', 'glass_FR', 'mirror_L', 'mirror_R', 'lamp_FL', 'lamp_FR', 'lamp_RL', 'lamp_RR', 'gate_l', 'gate_r', 'gate_b']
other = lambda n: 'gate_r' if n == 'gate_l' else n[:-1] + 'R' if n and n in {'door_FL', 'glass_QL', 'glass_FL', 'mirror_L', 'lamp_FL', 'lamp_RL', 'gate_l'} else n
FRONT_WHEEL, REAR_WHEEL = dict(radius=.327, width=.195), dict(radius=.302, width=.344)   # 195/70 R15; two 145 R13 side by side
place = lambda x, y, z: [round(float(z), 4), round(float(y), 4), round(float(at(x)), 4)]


def lit(p):
    """a point at the pole of a lump has no normal of its own: it takes that of its triangles"""
    size = np.linalg.norm(p['N'], axis=1); bad = ~(size > .5); p = dict(p, N=p['N'] / np.where(bad, 1, size)[:, None])
    if not bad.any(): return p
    P, F, N = p['P'], p['F'], p['N'].copy(); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); S = np.zeros_like(P); [np.add.at(S, F[:, i], f) for i in range(3)]; S = np.where(np.linalg.norm(S, axis=1)[:, None] > 1e-12, S, P - P.mean(0)); N[bad] = skin.unit(S)[bad]; return dict(p, N=N)


def twin(A): flip = np.array([-1, 1, 1.]); return A + [dict(p, P=p['P'] * flip, N=p['N'] * flip, F=p['F'][:, ::-1], right=True, name=other(p.get('name', '')), piece=other(p.get('piece', 'shell'))) for p in A]


KEPT = {}


def body(k):
    if k in KEPT: return KEPT[k]
    t = time.time(); A, L = cab.build(k); A += fit.lamps(k, L) + fit.mouth(k, L) + fit.door(k, L) + fit.lower(k) + fit.house(k, L) + fit.lining(k, L); turn = lambda P: [dict(p, P=car.turn(p['P'], MID) + [0, cab.UP, 0], N=car.turn(p['N'])) for p in P if len(p['F'])]
    out = twin(turn(A) + [p for p in bed.bed(k) if p.get('name') != 'gate_b']) + turn(fit.whole(k)); back = [p for p in bed.bed(k) if p.get('name') == 'gate_b']; flip = np.array([-1, 1, 1.]); out += back + [dict(p, P=p['P'] * flip, N=p['N'] * flip, F=p['F'][:, ::-1]) for p in back] + bed.single(k)
    out = [dict(lit(p), name=p.get('name') or '', piece=p.get('piece') or 'shell') for p in out]; count = {}
    for p in out: count[p['name'] or p['piece'], p['role']] = count.get((p['name'] or p['piece'], p['role']), 0) + len(p['F'])
    print('level', k, sum(count.values()), 'triangles', round(time.time() - t, 1), 's', sorted(((v, *n) for n, v in count.items()), reverse=True)[:12]); KEPT[k] = out; return out


def wheels():
    out = []
    for e, x, z, w in (('F', 0, .7425, FRONT_WHEEL), ('R', 2.640, .660, REAR_WHEEL)):
        for s, d in (('L', 1), ('R', -1)): out.append(dict(name=f'wheel_{e}{s}', at=[round(z * d, 4), w['radius'], round(at(x), 4)], **w, steer=e == 'F', drive=e == 'R', right=s == 'R', look=f'wheel_{e}L'))
    return out


def info():
    x, y, z, r, lean = fit.WHEEL; up = cab.UP; doors, gates = [], []; gx, gy = fit.GRIP; skin_z = float(cab.CAB.on(skin.SIDE, [(gx, gy)])[0, 2])
    for s, k in (('left', 1), ('right', -1)): doors.append(dict(name='door_F' + s[0].upper(), side=s, row='front', at=place(fit.HINGE[0], fit.HINGE[1] + up, fit.HINGE[2] * k), axis=[0, -k, 0], limits=[0, 1.13], grips={'out': place(gx, gy + up, (skin_z + .01) * k), 'in': place(gx - .25, gy - .04, .755 * k)}))
    zl, yl = bed.PIN['L']; xb, yb = bed.PIN['B']; j = lambda n, hand, p, axis: dict(name=n, at=p, axis=axis, limits=[0, 2.95], speed=1.5, by=dict(hand=hand), when=dict(of='speed', to=1.5))
    gates = [j('gate_l', 'gateleft', [zl, yl, 0], [0, 0, -1]), j('gate_r', 'gateright', [-zl, yl, 0], [0, 0, 1]), j('gate_b', 'gaterear', [0, yb, round(at(xb), 4)], [-1, 0, 0])]
    return dict(size=dict(width=1.740, mirrors=1.952), wheels=wheels(), wheelbase=2.640, track=[1.485, 1.320], mass=1740, drive='rear', steer=36, middle=MID, doors=doors, joints=gates, controls=[dict(name='gateleft', says='왼쪽 문짝', kind='switch'), dict(name='gateright', says='오른쪽 문짝', kind='switch'), dict(name='gaterear', says='뒤 문짝', kind='switch')],
                steering=dict(at=place(x, y + up, z), rest=[round(float(np.sin(lean / 2)), 5), 0, 0, round(float(np.cos(lean / 2)), 5)], axis=[0, 0, 1], radius=r), seats=[dict(s, hip=place(s['hip'][0], s['hip'][1] + up, s['hip'][2]), feet=dict(zip('lr', (place(f[0], f[1] + up, f[2]) for f in s['feet'])))) for s in fit.SEATS],
                clusters=dict(source='bulb'), exhausts=[dict(at=place(3.875, .455, -.680), to=[0, 0, -1], radius=.024, smoke=.12)],
                driving=dict(powerKw=98, torqueNm=255, idle=800, redline=4200, gears=[4.27, 2.25, 1.37, 1.0, .81, .70], reverse=3.81, final=4.18, drag=.46, centre=[0, .60, .30], motor=dict(cylinders=4, litres=2.497, diesel=True, turbo=True, pipe=3.4, tail=1.9, intake=.95)))


if __name__ == '__main__':
    blocks.hull.hull = last.last                         # a last level of its own
    I = info(); moving = [dict(name='cabin', at=[0, 0, 0], of=['cabin']), dict(I['steering'], name='steering', of=['steering']), *[dict(d, of=[d['name']]) for d in I['doors']]]
    print(blocks.save(sys.argv[1] if len(sys.argv) > 1 else HERE.parent, 'modern-portato', I, body, {'wheel_FL': lambda k: bed.wheel(k, .327, .195, .1935), 'wheel_RL': lambda k: bed.wheel(k, .302, .344, .1680, True)}, moving, PIECES, by='psb0623', licence='CC-BY-4.0'))
