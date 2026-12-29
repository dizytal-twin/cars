"""Makes the car:   uv run --no-project --python 3.13 --with bpy==5.3.1 --with scipy --with shapely python cars/lambrusco/tempesta/make/make.py [folder]
Writes tempesta.glb and tempesta.json (into cars/lambrusco/tempesta when no folder is given). shape.py is the skin, panels.py what is cut from it, parts.py everything else; the tools are in domains/vehicles/_module/pipeline/made. The order of things comes from cars/gauss/y/make/make.py.
shade=0 leaves out the last step (the light that gets to each corner past the rest of the car, pipeline/shade.mjs), for a quick look at the shape."""
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from shape import HALF, HUB, RADIUS, TYRE, WHEELBASE, surface  # first: it knows where made/ is
import car
import glb
import hull
import panels
import parts
from cut import X, Y, View
from sheet import Sheets

NAME, BY, LICENCE = 'tempesta', 'psb0623', 'CC-BY-4.0'
PIECES = dict(car.PIECES); car.ORDER = list(PIECES)
# finishes of this car that the kit does not have; the game takes them for black plastic (AS) or for a lamp. Clear parts of a lamp that is dark look like bright plastic
glb.ROLE.update(shadow=((.030, .030, .031), .50, 0, 0), louvre=((.036, .036, .038), .46, 0, 0), slat=((.030, .031, .032), .30, 0, 0), housing=((.010, .010, .011), .40, 0, 0), marker=((.55, .53, .52), .22, 0, 1), seal=((.016, .016, .017), .78, 0, 0),
                cutface=((.58, .59, .61), .34, .55, 0), barrel=((.12, .12, .125), .50, .3, 0), iron=((.20, .20, .205), .42, .5, 0), caliper=((.030, .030, .032), .35, 0, 1),  # wheels: the frames, the inside of the rim, disc and calliper of the brake
                cover=((.030, .030, .032), .55, 0, 0), ridge=((.046, .046, .048), .50, 0, 0), felt=((.050, .050, .052), .95, 0, 0), carpet=((.055, .055, .057), .95, 0, 0), field=((.050, .049, .048), .80, 0, 0), seat=((.040, .039, .038), .65, 0, 0),  # what open doors and lids show
                light_drl=((.62, .62, .63), .22, 0, 1), light_low=((.26, .27, .285), .08, 0, 1), light_high=((.26, .27, .285), .08, 0, 1), light_front_L=((.60, .58, .56), .22, 0, 1), light_rear_L=((.40, .30, .28), .18, 0, 1), light_reverse=((.42, .42, .425), .18, 0, 1), light_tail=((.40, .010, .014), .20, 0, 0), light_stop=((.22, .010, .012), .20, 0, 1))
glb.AS.update({k: 'trim' for k in ('shadow', 'louvre', 'slat', 'housing', 'marker', 'seal', 'cover', 'ridge', 'felt', 'carpet', 'caliper')}, cutface='rim', barrel='wheel', iron='wheel', field='interior', seat='interior'); glb.ROLE.update({k[:-1] + 'R': v for k, v in glb.ROLE.items() if k.startswith('light_') and k.endswith('_L')})
GAP = .0031  # half as wide as the gaps between the panels look
TORQUE = [[1000, 340], [2000, 410], [3000, 450], [4000, 490], [5000, 530], [6500, 560], [7500, 545], [8250, 520], [8500, 495]]  # the top of it and its place are from the data sheet, and the end by the power; the way there is guessed
DRIVING = dict(powerKw=449, torqueNm=560, torque=TORQUE, redline=8500, idle=900, gears=[3.13, 2.19, 1.63, 1.29, 1.03, .84, .67], reverse=2.90, final=4.89, drag=.34, frontShare=.42, motor=dict(cylinders=10, bank=90, litres=5.2, pipe=1.9, tail=.45, intake=.42))  # which of them are guessed: about.json and notes.md
MASS, STEER, HIGH = 1553, 35, .45  # ready to drive; HIGH: how high the centre of mass lies (guessed)
r3 = lambda v: round(float(v), 3)


def level(S, B, R, drawn, k, mid):
    """every part of a level but the wheels, in the frame of the car"""
    A = panels.build(S, k, drawn).both() + car.pairs(*parts.fittings(S, k)) + parts.under(S, (13, 9, 6)[k], (.7, 1., 2.)[k]).both()
    A += parts.opened(S, B, R, k) + parts.inside(S, B, k) if k < 2 else parts.dim(S)
    if k: A = [dict(p, role='bright') if p['role'] == 'chrome' else p for p in A]  # a flat strip for a rounded one: rougher, it shows sky and ground at once as the round one does
    A = [dict(p, P=car.turn(p['P'], mid), N=car.turn(p['N']), role=p['role'][:-1] + 'R' if p.get('right') and p['role'].endswith('_L') else p['role'], **(dict(uv=np.where(p['uv'] < 8.9, p['uv'] * .0022 / GAP, p['uv'])) if p.get('seam') else {})) for p in A]
    return [dict(p, tint=np.full(len(p['P']), car.TINT.get(car.piece(p), .8))) if p['role'] == 'glass' else p for p in A]


def moving(S, mid):
    """doors and lids as the game wants them; of: the names of the parts that hang on each"""
    at = lambda p: car.at(p, mid); side = View(Sheets(S), S.body, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.4) + 0 * P[..., 0]); skin = lambda x, y: float(S.body.at(side([[x, y]]))[0][0, 2])
    J = [dict(name='hood', side='centre', row='hood', at=at((-.110, .748, 0)), axis=[-1, 0, 0], limits=[0, .95], grips=dict(out=at((-.900, .530, 0)), **{'in': at((-.87, .505, 0))}), of=[('hood', None)]),
         dict(name='trunk', side='centre', row='trunk', at=at((1.880, 1.092, 0)), axis=[1, 0, 0], limits=[0, .95], grips=dict(out=at((3.310, .880, 0)), **{'in': at((3.27, .800, 0))}), of=[('lid', None)])]
    gx, gy = panels.GRIP; hinge = .470
    for s, k in (('left', 1), ('right', -1)): J.append(dict(name=f'door_F{s[0].upper()}', side=s, row='front', at=at((hinge, .50, (skin(hinge, .50) - .055) * k)), axis=[0, -k, 0], limits=[0, 1.10], grips=dict(out=at((gx, gy, (skin(gx, gy) + .02) * k)), **{'in': at((gx - .20, gy - .10, .74 * k))}), of=[('doorF', k < 0)]))
    return J


RED, AMBER, WHITE = [1, .035, .02], [1, .36, .03], [1, .97, .92]
on = lambda *of: [{'of': k, 'table': [[0, 0], [1, v]]} for k, v in of]
LIGHTS = [  # every lamp says itself when it is lit (docs/values.md 14); where its glare stands is measured on the lamp as it is drawn (glares). cd: candela of the lamp of one side, to: where it shines
    (dict(name='drl', colour=[1, .98, .94], power=[5, 3.2], by=on(('day', 1), ('low', .6))), 0, None),  # lit whenever the car is on; dim beside the main lamps
    (dict(name='low', colour=WHITE, power=[4.6, 6], by=on(('low', 1)), beam='low'), 900, [0, 0, 1]), (dict(name='high', colour=WHITE, power=[6.6, 9], by=on(('high', 1)), beam='high'), 2400, [0, 0, 1]),
    (dict(name='tail', colour=RED, power=[3.7, 4.2], by=on(('tail', .13), ('brake', 1))), 90, [0, 0, -1]), (dict(name='stop', colour=RED, power=[3.7, 4.2], by=on(('brake', 1))), 25, [0, 0, -1]),
    (dict(name='reverse', colour=[1, .97, .93], power=[3.5, 2.9], by=on(('reverse', 1))), 200, [0, 0, -1]),
    *((dict(name=f'{k}_{s}', colour=AMBER, power=[3, 2.4], by=on((f'blink{s}', 1))), 350, to) for s in 'LR' for k, to in (('front', [0, 0, 1]), ('rear', [0, 0, -1])))]


def glares(A):
    """the lamps as the game reads them. The glare of each stands on the lamp itself: the lit faces of one side seen from where it shines, their middle (weighted by area), and there the nearest place of the lamp, 1 cm before it. A lamp of two pieces (the tail: on the body and on the lid) has one for each"""
    out = []
    for l, cd, to in LIGHTS:
        mine = [p for p in A if p['role'] == 'light_' + l['name']]; assert mine, l['name']; g = []
        for s in (1, -1) if cd else ():
            some = []
            for n in dict.fromkeys(p['name'] for p in mine):
                t = np.concatenate([p['P'][p['F']] for p in mine if p['name'] == n]); f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) / 2 @ np.array(to, float); c = t.mean(1); k = (f > 0) & (c[:, 0] * s > 0)
                if k.any(): m = np.average(c[k], axis=0, weights=f[k]); near = c[k][np.linalg.norm(c[k] - m, axis=1).argmin()]; some.append((f[k].sum(), near + np.array(to) * .01))
            g += [dict(at=[r3(v) for v in at], to=to, cd=round(cd * a / sum(q[0] for q in some))) for a, at in some]
        if l['name'] == 'stop': g = [dict(g[0], at=[0, *g[0]['at'][1:]])]
        out.append(dict(l, **(dict(glare=g) if g else {})))
    return out


def ahead(L): lamps = {l['name']: l['glare'][0]['at'] for l in L if l.get('beam')}; x, y, z = lamps['low']; return dict(at=[0, y, z], half=x, wide=1, edge=-.01, power=1)


def unsized(path, roles=('cutface',)):
    """takes the thickness (_SIZE, contract.md: it may be left out) off the bright faces of the wheels: measured triangle by triangle the tapering blades came out at a few millimetres, and the game faded them into the black behind them from 8 m on"""
    import struct
    b = path.read_bytes(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); rest = b[20 + n:]
    for m in J['meshes']:
        for p in m['primitives']:
            if J['materials'][p['material']]['name'] in roles: p['attributes'].pop('_SIZE', None)
    t = json.dumps(J, ensure_ascii=False, separators=(',', ':')).encode(); t += b' ' * (-len(t) % 4); path.write_bytes(b[:8] + struct.pack('<II', 20 + len(t) + len(rest), len(t)) + b[16:20] + t + rest)


def main(folder, shade=True):
    here = Path(__file__).resolve().parent; Path(folder).mkdir(parents=True, exist_ok=True); t = time.time(); S = surface(); drawn = panels.outlines(S); B, R, _ = drawn; X_ = np.concatenate([S.body.P.reshape(-1, 3), S.ring.P.reshape(-1, 3)]); mid = (X_[:, 0].min() + X_[:, 0].max()) / 2; L = []
    for k in range(3): L.append(level(S, B, R, drawn, k, mid)); print('level', k, round(time.time() - t, 1), 's')
    ax = {h: mid - HUB[h][0] for h in 'FR'}; rims = {h: [parts.wheel(h, k) for k in range(3)] for h in 'FR'}; points = X_ @ np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0.]]) + [0, 0, mid]
    W = [dict(name=f'wheel_{e}{s}', at=[r3(HALF[e] * (1 if s == 'L' else -1)), r3(RADIUS[e]), r3(ax[e])], radius=RADIUS[e], width=TYRE[e], steer=e == 'F', drive=dict(F=.3, R=.7)[e], right=s == 'R', look=f'wheel_{e}L') for e in 'FR' for s in 'LR']
    skin = [p for p in L[0] if p.get('piece') not in ('mirror', 'plate') ]; most = lambda A, i, f=max: f(getattr(p['P'][:, i], f.__name__)() for p in A); size = dict(length=r3(most(skin, 2) - most(skin, 2, min)), width=r3(2 * most(skin, 0)), mirrors=r3(2 * most(L[0], 0)), height=r3(most(L[0], 1)))
    old = here.parent / (NAME + '.json'); measured = json.loads(old.read_text(encoding='utf-8')).get('levels') if old.exists() else None  # how loud the recordings are (npm run sounds): still true while they are the same files
    J = moving(S, mid); lamps = glares(L[0]); x, y, z, radius, lean = parts.CABIN['wheel']; steer = dict(at=car.at((x, y, z), mid), rest=[round(float(np.sin(lean / 2)), 5), 0, 0, round(float(np.cos(lean / 2)), 5)], axis=[0, 0, 1], radius=radius)
    info = dict(kind='made-' + NAME, size=size, wheels=W, wheelbase=WHEELBASE, track=[2 * HALF['F'], 2 * HALF['R']], mass=MASS, drive='all', steer=STEER, driving=dict(DRIVING, centre=[0, HIGH, r3(ax['R'] + WHEELBASE * DRIVING['frontShare'])]), middle=round(mid, 4), exhausts=[dict(at=car.at((x + .01, y, z * k), mid), to=[0, -.08, -1], radius=.045) for k in (1, -1) for x, y, z in parts.PIPES], pieces=[dict(name=n, **(dict(on=o) if o else {})) for n, o in PIECES.items()], box=dict(centre=[0, r3((.08 + size['height']) / 2), 0], half=[r3(size['mirrors'] / 2), r3((size['height'] - .08) / 2), r3(size['length'] / 2)]),
                lights=lamps, ahead=ahead(lamps), **({'levels': measured} if measured else {}), doors=[{k: v for k, v in d.items() if k != 'of'} for d in J], steering=steer, seats=[dict(s, hip=car.at(s['hip'], mid), feet=dict(zip('lr', (car.at(f, mid) for f in s['feet'])))) for s in parts.SEATS]); hinged = [dict(name='cabin', at=[0, 0, 0], of=[('cabin', None)]), dict(steer, name='steering', of=[('steering', None)]), *J]

    def parted(A):
        """what moves, each in the frame of its hinge, and the rest"""
        out = []
        for j in hinged: mine = [p for p in A if any(p['name'] == n and (r is None or bool(p.get('right')) == r) for n, r in j['of'])]; A = [p for p in A if not any(p is q for q in mine)]; M = car.matrix(j.get('rest')); out.append(car.joined([dict(p, P=(p['P'] - j['at']) @ M, N=p['N'] @ M) for p in mine]))
        return car.joined(A), out

    rolled = {f'wheel_{h}L': [[dict(p, pieces=None) for p in car.joined(rims[h][k])] for k in (0, 1)] for h in 'FR'}; (a0, b0), (a1, b1) = parted(L[0]), parted(L[1]); a2 = L[2] + [p for w in W for p in car.placed([w], rims[w['look'][6]][2])]
    far = hull.hull(points, a2, W, glb.ROLE); told = glb.save(str(Path(folder) / (NAME + '.glb')), 'made-' + NAME, [a0, a1, car.joined(a2), car.joined(far)], info, rolled, [dict(j, levels=[p, q]) for j, p, q in zip(hinged, b0, b1)], BY, LICENCE)
    print(told, size, round(time.time() - t, 1), 's')
    if shade: subprocess.run(['node', 'domains/vehicles/_module/pipeline/shade.mjs', str((Path(folder) / (NAME + '.glb')).resolve())], check=True, cwd=here.parents[3]); unsized(Path(folder) / (NAME + '.glb')); print('shaded', round(time.time() - t, 1), 's')  # how much light gets into the cabin, the wheel wells and the gaps: without it the glass looks misty and has holes where one sees through both panes
    for k, A in enumerate((L[0], L[1], a2)): count = {}; [count.__setitem__((p.get('name', ''), p['role']), count.get((p.get('name', ''), p['role']), 0) + len(p['F'])) for p in A]; print('LOD', k, sum(count.values()), sorted(((v, *n) for n, v in count.items()), reverse=True)[:40])


if __name__ == '__main__': said = [a for a in sys.argv[1:] if '=' not in a]; main(said[0] if said else Path(__file__).resolve().parents[1], 'shade=0' not in sys.argv)
