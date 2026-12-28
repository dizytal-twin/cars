"""Makes the van:   uv run --no-project --python 3.13 --with bpy==5.3.1 --with scipy --with shapely python cars/cosmos/amigo/make/make.py [folder]
Writes amigo.glb and amigo.json (into cars/cosmos/amigo when no folder is given). skin.py: how a sheet is laid on a surface; walls.py: the skin; panels.py: the outlines and the panels; fit.py: what is set into it; last.py: the shape from afar. Then: shade.mjs, npm run engine, npm run sounds, npm run check."""
import sys
import time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[3] / 'domains/vehicles/_module/pipeline/made')]
import numpy as np
import skin  # first: it brings bpy
import blocks
import car
import glb
import fit
import last
import panels
from last import MID, UP

glb.ROLE.update(turn=((.62, .19, .012), .22, 0, 1), band=((.36, .012, .012), .16, 0, 1), marker=((.44, .010, .010), .10, 0, 1), reverse=((.50, .50, .51), .16, 0, 1), silver=((.50, .50, .52), .26, .8, 0), low=((.17, .18, .19), .10, .7, 1), high=((.42, .43, .44), .08, .5, 1), day=((.40, .405, .41), .20, .3, 1), wheel=((.46, .465, .475), .38, .35, 0))
PIECES = ['hood', 'grille', 'bumper_F', 'bumper_R', 'trunk', 'door_FL', 'door_FR', 'slider_l', 'slider_r', 'glass_F', 'glass_QL', 'glass_QR', 'glass_FL', 'glass_FR', 'mirror_L', 'mirror_R', 'lamp_FL', 'lamp_FR', 'lamp_RL', 'lamp_RR']
other = lambda n: n[:-1] + 'r' if n in ('slider_l', 'arm_l') else n[:-1] + 'R' if n in ('door_FL', 'glass_QL', 'glass_FL', 'mirror_L', 'lamp_FL', 'lamp_RL') else n
place = lambda x, y, z: [round(float(z), 4), round(float(y + UP), 4), round(float(MID - x), 4)]
TRACK, SIZE = (1.220, 1.210), dict(radius=.276, width=.155)
TRAVEL, OUT = .80, .066                                  # how far a sliding door goes back, and how far it comes out before that


def lit(p):
    """a point at the pole of a lump has no normal of its own: it takes that of its triangles"""
    size = np.linalg.norm(p['N'], axis=1); bad = ~(size > .5); p = dict(p, N=p['N'] / np.where(bad, 1, size)[:, None])
    if not bad.any(): return p
    P, F, N = p['P'], p['F'], p['N'].copy(); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); S = np.zeros_like(P); [np.add.at(S, F[:, i], f) for i in range(3)]; S = np.where(np.linalg.norm(S, axis=1)[:, None] > 1e-12, S, P - P.mean(0)); N[bad] = skin.unit(S)[bad]; return dict(p, N=N)


def twin(A): flip = np.array([-1, 1, 1.]); return A + [dict(p, P=p['P'] * flip, N=p['N'] * flip, F=p['F'][:, ::-1], right=True, name=other(p.get('name') or ''), piece=other(p.get('piece') or 'shell')) for p in A]


KEPT = {}


def body(k):
    if k in KEPT: return KEPT[k]
    t = time.time(); A, L = panels.build(k); A += fit.headlamp(k, L) + fit.tail(k, L) + fit.nose(k, L) + fit.side(k, L) + fit.mirror(k) + fit.corner(k) + fit.house(k, L) + fit.lining(k, L); turn = lambda P: [dict(p, P=car.turn(p['P'], MID) + [0, UP, 0], N=car.turn(p['N'])) for p in P if len(p['F'])]
    out = twin(turn(A)) + turn(fit.whole(k)); out = [dict(lit(p), name=p.get('name') or '', piece=p.get('piece') or 'shell') for p in out]; count = {}
    for p in out: count[p['name'] or p['piece'], p['role']] = count.get((p['name'] or p['piece'], p['role']), 0) + len(p['F'])
    print('level', k, sum(count.values()), 'triangles', round(time.time() - t, 1), 's', sorted(((v, *n) for n, v in count.items()), reverse=True)[:14], flush=True); KEPT[k] = out; return out


def info():
    x, y, z, r, lean = fit.WHEEL; doors, slides = [], []; on = lambda q: float(panels.BODY.on(skin.SIDE, [q])[0, 2]); gx, gy = fit.GRIP
    for s, k in (('left', 1), ('right', -1)):
        n = s[0]; doors.append(dict(name='door_F' + n.upper(), side=s, row='front', at=place(fit.HINGE[0], fit.HINGE[1], fit.HINGE[2] * k), axis=[0, -k, 0], limits=[0, 1.12], grips={'out': place(gx, gy, (on(fit.GRIP) + .01) * k), 'in': place(gx - .25, gy - .04, .600 * k)}))
        slides += [dict(name='pull_' + n, limits=[0, 1], speed=.36, by=dict(hand=s + 'door'), when={'of': 'speed', 'from': -.5, 'to': .5}),
                   dict(name='arm_' + n, at=place(1.50, .822, .69 * k), axis=[0, 0, -1], moves='slide', limits=[0, TRAVEL], by=dict(joint='pull_' + n, table=[[.10, 0], [.22, .05], [1, TRAVEL]])),
                   dict(name='slider_' + n, on='arm_' + n, at=place(1.00, .85, .69 * k), axis=[k, 0, 0], moves='slide', limits=[0, OUT], by=dict(joint='pull_' + n, table=[[0, 0], [.16, .056], [.26, OUT]]))]
    doors.append(dict(name='trunk', side='centre', row='trunk', at=place(2.165, 1.835, 0), axis=[1, 0, 0], limits=[0, 1.35], grips={'out': place(2.488, .700, 0), 'in': place(2.44, .68, 0)}))
    wheels = [dict(name=f'wheel_{e}{s}', at=[round(track / 2 * d, 4), SIZE['radius'], round(MID - x, 4)], **SIZE, steer=e == 'F', drive=e == 'R', right=s == 'R', look='wheel_FL') for e, x, track in (('F', 0, TRACK[0]), ('R', 1.840, TRACK[1])) for s, d in (('L', 1), ('R', -1))]
    return dict(size=dict(width=1.400, mirrors=1.584), wheels=wheels, wheelbase=1.840, track=list(TRACK), mass=905, drive='rear', steer=36, middle=MID, doors=doors, joints=slides, controls=[dict(name='leftdoor', says='왼쪽 뒷문', kind='switch'), dict(name='rightdoor', says='오른쪽 뒷문', kind='switch')],
                steering=dict(at=place(x, y, z), rest=[round(float(np.sin(lean / 2)), 5), 0, 0, round(float(np.cos(lean / 2)), 5)], axis=[0, 0, 1], radius=r), seats=[dict(s, hip=place(*s['hip']), floor=round(s['floor'] + UP, 4), feet=dict(zip('lr', (place(*f) for f in s['feet'])))) for s in fit.SEATS],
                clusters=dict(source='bulb'), exhausts=[dict(at=place(2.505, .262, -.330), to=[0, 0, -1], radius=.017, smoke=.05)])


if __name__ == '__main__':
    blocks.hull.hull = last.last                         # a last level of its own
    I = info(); moving = [dict(name='cabin', at=[0, 0, 0], of=['cabin']), dict(I['steering'], name='steering', of=['steering']), *[dict(d, of=[d['name']]) for d in I['doors']]]
    print(blocks.save(sys.argv[1] if len(sys.argv) > 1 else HERE.parent, 'amigo', I, body, {'wheel_FL': fit.cog}, moving, PIECES, by='psb0623', licence='CC-BY-4.0'))
