# Series S (2019), YunhoKim21. Adapted from Series E (psb0623), CC BY 4.0. See notes.md.
"""Makes the car:   uv run --no-project --python 3.13 --with bpy==5.3.1 --with scipy --with shapely python <this folder>/make.py [folder] [fresh]
Writes <NAME>.glb and <NAME>.json (into the folder above this one when no folder is given). Use the stem s in the folder stern/s. shape.py is the skin, panels.py what is cut from it, parts.py everything else; the tools are in domains/vehicles/_module/pipeline/made.
parts.glb beside this file holds the parts by name, to be changed by hand (notes.md); what was changed in it takes the place of what the scripts make, on every level. fresh: what is in it does not count, it is written anew; always after a change of the scripts. parts=<file>: another file in its place. shade=0 leaves out the last step (the light that gets to each corner past the rest of the car, pipeline/shade.mjs), for a quick look at the shape."""
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from shape import DETAIL, HALF, HUB, RADIUS, TYRE, WHEELBASE, surface  # first: it knows where made/ is
import alter
import car
import glb
import hull
import panels
import parts
from cut import X, Y, View
from sheet import Sheets

NAME, BY, LICENCE = 's', 'YunhoKim21', 'CC-BY-4.0'
PIECES = dict(car.PIECES); car.ORDER = list(PIECES)
# finishes of this car that the kit does not have; the game takes them for black plastic (AS) or for a lamp. Clear parts of a lamp that is dark look like bright plastic
CLEAR, SEEN = (.10, .10, .11), (.20, .20, .205)
glb.ROLE.update(shadow=((.085, .086, .090), .40, .35, 0), housing=((.060, .061, .064), .34, 0, 0), slat=((.035, .036, .038), .16, 0, 1), marker=((.115, .004, .007), .16, 0, 1), seal=((.016, .016, .017), .78, 0, 0),
                cutface=((.90, .91, .92), .42, .10, 0), alloy=((.36, .36, .37), .45, .3, 0), barrel=((.21, .21, .215), .50, .3, 0), iron=((.26, .26, .265), .42, .6, 0),  # wheels: what is cut bright on them, the inside of the rim, disc and bell of the brake
                cover=((.034, .034, .036), .55, 0, 0), ridge=((.048, .048, .050), .50, 0, 0), tank=((.46, .46, .43), .45, 0, 0), felt=((.062, .062, .064), .95, 0, 0), carpet=((.066, .066, .069), .95, 0, 0), field=((.088, .046, .026), .80, 0, 0), seat=((.37, .152, .064), .70, 0, 0),  # what open doors and lids show
                light_drl=((.62, .62, .63), .22, 0, 1), gap=((.012, .012, .013), .7, 0, 0), light_low=((.12, .17, .24), .12, 0, 1), light_high=((.115, .16, .22), .12, 0, 1), light_front_L=((.40, .40, .41), .22, 0, 1), light_rear_L=((.36, .10, .11), .18, 0, 1), light_reverse=((.115, .16, .22), .18, 0, 1), light_tail=((.30, .006, .010), .22, 0, 1), light_brake=((.34, .008, .012), .20, 0, 1), light_stop=((.16, .010, .012), .20, 0, 1))
glb.AS.update(gap='trim', shadow='trim', housing='trim', slat='trim', marker='trim', seal='trim', cutface='rim', barrel='wheel', iron='wheel', cover='trim', ridge='trim', tank='trim', felt='trim', carpet='trim', field='interior', seat='interior'); glb.ROLE.update({k[:-1] + 'R': v for k, v in glb.ROLE.items() if k.startswith('light_') and k.endswith('_L')})
if DETAIL: glb.ROLE['paint'] = ((.032,.059,.099),.24,.54,1)
car.TINT.update(glass_F=.47,glass_FL=.71,glass_FR=.71)
GAP = .00355  # half as wide as the gaps between the panels look. The metal ends 3.5 to 4 mm apart, and beside that each edge is rolled over and mirrors the dark of the gap; the game draws them 4.4 mm wide, and from 8 m the line round a door was gone
DRIVING = dict(powerKw=270, torqueNm=500, redline=6400, idle=680, gears=[5.35, 3.24, 2.25, 1.64, 1.21, 1, .865, .717, .601], reverse=4.80, final=2.82, drag=.24, frontShare=.52, motor=dict(cylinders=6, bank=60, litres=3.0, turbo=True, pipe=3.76, tail=1.12, intake=.65))  # which of these come from a table and which are a reckoning: notes.md
MASS, STEER = 2125, 36
r3 = lambda v: round(float(v), 3)


def level(S, B, R, drawn, k, mid):
    """every part of a level but the wheels, in the frame of the car"""
    A = panels.build(S, k, drawn).both() + car.pairs(*parts.fittings(S, B, R, k)) + parts.under(S, (13, 9, 6)[k], (.7, 1., 2.)[k]).both()
    A += parts.opened(S, B, R, k if DETAIL else 1) + parts.inside(S, B, k if DETAIL else 1, distant=k==1) if k < 2 else parts.dim(S)
    if k: A = [dict(p, role='bright') if p['role'] == 'chrome' else p for p in A]  # a flat strip for a rounded one: rougher, it shows sky and ground at once as the round one does
    A = [dict(p, P=car.turn(p['P'], mid), N=car.turn(p['N']), role=p['role'][:-1] + 'R' if p.get('right') and p['role'].endswith('_L') else p['role'], **(dict(uv=np.where(p['uv'] < 8.9, p['uv'] * .0022 / GAP, p['uv'])) if p.get('seam') else {})) for p in A]
    return [dict(p, tint=np.full(len(p['P']), car.TINT.get(car.piece(p), .8))) if p['role'] == 'glass' else p for p in A]


def moving(S, mid):
    """doors, hood and boot as the game wants them; of: the names of the parts that hang on each"""
    at = lambda p: car.at(p, mid); side = View(Sheets(S), S.body, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0]); skin = lambda x, y: float(S.body.at(side([[x, y]]))[0][0, 2])
    J = [dict(name='hood', side='centre', row='hood', at=at((.564, 1.016, 0)), axis=[-1, 0, 0], limits=[0, .85], grips=dict(out=at((-.805, .844, 0)), **{'in': at((-.74, .825, 0))}), of=[('hood', None)]),
         dict(name='trunk', side='centre', row='trunk', at=at((3.821, 1.086, 0)), axis=[1, 0, 0], limits=[0, 1.25], grips=dict(out=at((4.304, .650, 0)), **{'in': at((4.244, .640, 0))}), of=[('lid', None)])]
    for row, h, hinge, wide in (('front', 'F', .756, 1.15), ('rear', 'R', 1.898, 1.10)):
        gx, gy, _ = panels.GRIP[h]
        for s, k in (('left', 1), ('right', -1)): J.append(dict(name=f'door_{h}{s[0].upper()}', side=s, row=row, at=at((hinge, .60, (skin(hinge, .60) - .045) * k)), axis=[0, -k, 0], limits=[0, wide], grips=dict(out=at((gx, gy, (skin(gx, gy) + .02) * k)), **{'in': at((gx - .28, gy - .07, .72 * k))}), of=[('door' + h, k < 0)]))
    return J


RED, AMBER, WHITE = [1, .035, .02], [1, .36, .03], [1, .97, .92]
on = lambda *of: [{'of': k, 'table': [[0, 0], [1, v]]} for k, v in of]
LIGHTS = [  # every lamp says itself when it is lit (docs/values.md 14); where its glare stands is measured on the lamp as it is drawn (glares). cd: candela of the lamp of one side, to: where it shines
    (dict(name='drl', colour=[1, .98, .94], power=[5, 3.2], by=on(('day', 1), ('low', .6))), 0, None),  # lit whenever the car is on; dim beside the main lamps
    (dict(name='low', colour=WHITE, power=[4.6, 6], by=on(('low', 1)), beam='low'), 1300, [0, 0, 1]), (dict(name='high', colour=WHITE, power=[6.6, 9], by=on(('high', 1)), beam='high'), 2400, [0, 0, 1]),
    (dict(name='tail', colour=RED, power=[3.7, 4.2], by=on(('tail', .13), ('brake', 1))), 90, [0, 0, -1]), (dict(name='brake', colour=RED, power=[3.7, 4.2], by=on(('tail', .10), ('brake', 1))), 40, [0, 0, -1]), (dict(name='stop', colour=RED, power=[3.7, 4.2], by=on(('brake', 1))), 25, [0, 0, -1]),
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


EXHAUSTS = lambda mid: [dict(at=car.at((4.295, .321, .612 * k), mid), to=[0, -.15, -.99], radius=.030) for k in (1, -1)]  # where smoke comes out: the end on each side


def ahead(L): lamps = {l['name']: l['glare'][0]['at'] for l in L if l.get('beam')}; x, y, z = lamps['low']; return dict(at=[0, y, z], half=x, wide=1, edge=-.01, power=1)


def thing(p):
    """the name of the object of parts.glb a part belongs to"""
    n, own, role = p['name'], p.get('part'), p['role']
    if own in ('grille', 'mirror', 'fin', 'wiper', 'strip', 'chrome_front', 'chrome_lid', 'chrome_rear', 'pipes'): return own
    if own in ('plate', 'badge', 'stop', 'flap', 'handle'): return dict(stop='stop_lamp', flap='fuel_flap').get(own, own + dict(front='_front', rear='_rear', lid='_rear', doorF='_front', doorR='_rear').get(n, ''))
    if p.get('piece') == 'lamp': return dict(front='headlamp', rear='taillamp', lid='taillamp_lid')[n]
    if role == 'glass': return dict(doorF='window_front', doorR='window_rear', shield='windscreen', back='rear_window', side='windows')[n]
    return dict(gap_front='bumper_front', front='bumper_front', rear='bumper_rear', lid='trunk', doorF='door_front', doorR='door_rear', shield='windscreen', back='rear_window', side='body', frame='door_frames', well='wheel_wells', pan='underside', tray='underside').get(n, n)


OUTSIDE = ['body', 'fender', 'roof', 'hood', 'trunk', 'door_front', 'door_rear', 'window_front', 'window_rear', 'windscreen', 'rear_window', 'cowl']  # from afar some of them are one


def altered(L, wheels, hubs, path):
    """the levels with what was changed by hand in parts.glb. wheels: { F or R: [parts of the three levels] }"""
    flip, given = np.array([-1, 1, 1.]), L; L = [[dict(p, lone=not any(len(q['P']) == len(p['P']) and bool(q.get('right')) != bool(p.get('right')) and np.abs(q['P'] - p['P'] * flip).max() < 1e-6 for q in A)) for p in A] for A in L]; two = {thing(p) for p in L[0] if not p['lone']}; mixed = two & {thing(p) for p in L[0] if p['lone']}
    called = lambda p: thing(p) + ('_middle' if p['lone'] and thing(p) in mixed else ''); group = lambda A: {n: [p for p in A if called(p) == n and (p['lone'] or not p.get('right'))] for n in dict.fromkeys(map(called, A))}; before = group(L[0]); name = dict(F='wheel_front', R='wheel_rear')
    for h in 'FR': before[name[h]] = [dict(p, P=p['P'] + hubs[h], name=name[h]) for p in wheels[h][0]]
    if path is None: return before, [p for p in L[0] if p.get('right') and not p['lone']]
    ch = alter.Changes(before, alter.read(path)); said = [f'{k} {", ".join(v)}' for k, v in (('옮긴 것:', ch.moved), ('새로 지은 것:', ch.anew), ('뺀 것:', ch.gone), ('더한 것:', ch.new)) if v]; print('parts.glb |', ' | '.join(said) or '손으로 바꾼 것이 없다')
    if not said: return given, wheels
    other = lambda p: dict(p, P=p['P'] * flip, N=p['N'] * flip, F=p['F'][:, ::-1], role=p['role'][:-1] + 'R' if p['role'].endswith('_L') else p['role'], right=True)

    def own(n, like):
        """the parts of an object as they are in the file, with what the game has to know of them"""
        out = []
        for q in ch.now[n]:
            role = q['role']; mine = [p for p in like if p['role'] == role]; keep = {k: (mine or like)[0][k] for k in ('name', 'part', 'piece') if k in (mine or like)[0]}
            if role not in glb.ROLE.keys(): c = q['look']; glb.ROLE[role] = (tuple(c.get('baseColorFactor', [.5, .5, .5])[:3]), c.get('roughnessFactor', .5), c.get('metallicFactor', 0), 0); glb.AS[role] = 'trim'; print('parts.glb | 새 재질:', role)
            P = q['P'].copy(); P[np.abs(P[:, 0]) < 6e-4, 0] = 0; e = dict(keep, role=role, P=P, N=q['N'], F=q['F'])
            for k in ('tint', 'size'):
                if mine and mine[0].get(k) is not None: e[k] = np.full(len(P), np.median(mine[0][k]))
            if role == 'plate' and 'uv' in q or mine and mine[0].get('seam') and 'uv' in q: e['uv'] = q['uv']
            if mine and mine[0].get('seam') and 'uv' in q: e['seam'] = True
            out.append(e)
        return out
    out = []
    for k in range(3):
        G = group(L[k]); A = []
        for n, P in G.items():
            whole = n not in before or k == 2 and n in ('body', 'windows')  # one with others at this level
            if n in ch.gone: continue
            if whole and any(ch.touched(o) for o in OUTSIDE): P = [dict(p, **dict(zip('PN', ch.push(p['P'], p['N'], [o for o in OUTSIDE if o in ch.now and o in before])))) for p in P]
            elif not whole and ch.touched(n) and not (k == 2 and n in ('cabin', 'underside')): P = own(n, before[n]) if k == 0 else ch.level(n, P, own(n, before[n]))
            A += P + [other(p) for p in P if not p.get('lone', n not in two)]
        for n in ch.new:
            on = max((o for o in before if n.startswith(o + '_') and not o.startswith('wheel')), key=len, default='body'); like = {a: before[on][0].get(a) for a in ('name', 'piece') if before[on][0].get(a)}; P = [dict(like, part=n, role=q['role'], P=q['P'], N=q['N'], F=q['F']) for q in own(n, [dict(like, role='')])]; many = sum(len(p['F']) for p in P); X = np.concatenate([p['P'] for p in P])
            if k == 2 and np.ptp(X, 0).max() < .15: continue
            P = alter.thinned(P, max(many * (.35, .10)[k - 1], (60, 24)[k - 1])) if k else P; A += P + ([other(p) for p in P] if n.endswith(alter.HALF) else [])
        out.append(A)
    for h in 'FR':
        if ch.touched(name[h]): back = lambda A: [dict({a: b for a, b in p.items() if a in ('role', 'P', 'N', 'F')}, P=p['P'] - hubs[h]) for p in A]; there = lambda A: [dict(p, P=p['P'] + hubs[h]) for p in A]; wheels[h] = [back(own(name[h], before[name[h]])), *(back(ch.level(name[h], there(wheels[h][k]), own(name[h], before[name[h]]))) for k in (1, 2))]
    return out, wheels


def main(folder, fresh=False, own=None, shade=True):
    if DETAIL and not own: raise ValueError('Pass parts=<separate file> and a separate output folder for detail')
    here = Path(__file__).resolve().parent; Path(folder).mkdir(parents=True, exist_ok=True); t = time.time(); S = surface(); drawn = panels.outlines(S); B, R, _ = drawn; X_ = np.concatenate([S.body.P.reshape(-1, 3), S.ring.P.reshape(-1, 3)]); mid = (X_[:, 0].min() + X_[:, 0].max()) / 2; L = []
    for k in range(3): L.append(level(S, B, R, drawn, k, mid)); print('level', k, round(time.time() - t, 1), 's')
    ax = {h: mid - HUB[h][0] for h in 'FR'}; hubs = {h: np.array([HALF[h], RADIUS, ax[h]]) for h in 'FR'}; rims = {h: [parts.wheel(h, k) for k in range(3)] for h in 'FR'}; points = X_ @ np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0.]]) + [0, 0, mid]; own = Path(own or here / 'parts.glb')
    if fresh or not own.exists(): objects, rest = altered(L, rims, hubs, None); look = lambda r: ((.043, .068, .102), .35, 0) if r == 'paint' else glb.ROLE[r][:3]; alter.write(own, objects, look, rest); print('parts.glb written:', len(objects), 'objects,', own.stat().st_size, 'bytes')
    else: was = L; L, rims = altered(L, rims, hubs, own); points = points if L is was else np.concatenate([p['P'][p['F']].reshape(-1, 3) for p in L[0] if p['role'] in ('paint', 'glass') and p.get('piece') is None and p.get('part') is None])
    W = [dict(name=f'wheel_{e}{s}', at=[r3(HALF[e] * (1 if s == 'L' else -1)), r3(RADIUS), r3(ax[e])], radius=RADIUS, width=TYRE[e], steer=e == 'F', drive=True, right=s == 'R', look=f'wheel_{e}L') for e in 'FR' for s in 'LR']
    skin = [p for p in L[0] if p.get('piece') not in ('mirror', 'plate')]; most = lambda A, i, f=max: f(getattr(p['P'][:, i], f.__name__)() for p in A); size = dict(length=r3(most(skin, 2) - most(skin, 2, min)), width=r3(2 * most(skin, 0)), mirrors=r3(2 * most(L[0], 0)), height=r3(most([p for p in L[0] if p['name'] != 'fin'], 1)))
    old = here.parent / (NAME + '.json'); measured = json.loads(old.read_text(encoding='utf-8')).get('levels') if old.exists() else None  # how loud the recordings are (npm run sounds): still true while they are the same files
    recordings = json.loads(old.read_text(encoding='utf-8')).get('engine') if old.exists() else None
    J = moving(S, mid); lamps = glares(L[0]); x, y, z, radius, lean = parts.CABIN['wheel']; steer = dict(at=car.at((x, y, z), mid), rest=[round(float(np.sin(lean / 2)), 5), 0, 0, round(float(np.cos(lean / 2)), 5)], axis=[0, 0, 1], radius=radius)
    info = dict(kind='made-stern-' + NAME, size=size, wheels=W, wheelbase=WHEELBASE, track=[2 * HALF['F'], 2 * HALF['R']], mass=MASS, drive='all', steer=STEER, driving=DRIVING, middle=round(mid, 4), pieces=[dict(name=n, **(dict(on=o) if o else {})) for n, o in PIECES.items()], box=dict(centre=[0, r3((.08 + size['height']) / 2), 0], half=[r3(size['mirrors'] / 2), r3((size['height'] - .08) / 2), r3(size['length'] / 2)]),
                lights=lamps, **({'engine': recordings} if recordings else {}), ahead=ahead(lamps), exhausts=EXHAUSTS(mid), **({'levels': measured} if measured else {}), doors=[{k: v for k, v in d.items() if k != 'of'} for d in J], steering=steer, seats=[dict(s, hip=car.at(s['hip'], mid), feet=dict(zip('lr', (car.at(f, mid) for f in s['feet'])))) for s in parts.SEATS]); hinged = [dict(name='cabin', at=[0, 0, 0], of=[('cabin', None)]), dict(steer, name='steering', of=[('steering', None)]), *J]

    def parted(A):
        """what moves, each in the frame of its hinge, and the rest"""
        out = []
        for j in hinged: mine = [p for p in A if any(p['name'] == n and (r is None or bool(p.get('right')) == r) for n, r in j['of'])]; A = [p for p in A if not any(p is q for q in mine)]; M = car.matrix(j.get('rest')); out.append(car.joined([dict(p, P=(p['P'] - j['at']) @ M, N=p['N'] @ M) for p in mine]))
        return car.joined(A), out

    rolled = {f'wheel_{h}L': [[dict(p, pieces=None) for p in car.joined(rims[h][k])] for k in (0, 1)] for h in 'FR'}; (a0, b0), (a1, b1) = parted(L[0]), parted(L[1]); a2 = L[2] + [p for w in W for p in car.placed([w], rims[w['look'][6]][2])]
    far = hull.hull(points, a2, W, glb.ROLE); told = glb.save(str(Path(folder) / (NAME + '.glb')), 'made-stern-' + NAME, [a0, a1, car.joined(a2), car.joined(far)], info, rolled, [dict(j, levels=[p, q]) for j, p, q in zip(hinged, b0, b1)], BY, LICENCE)
    if DETAIL:
        # Carry attribution with a detached presentation copy as well as in the package.
        import struct
        dest = Path(folder)/(NAME+'.glb')
        raw = dest.read_bytes()
        end = 20 + struct.unpack_from('<I',raw,12)[0]
        doc = json.loads(raw[20:end])
        doc['asset']['copyright'] = 'Series S 2019 by YunhoKim21. Adapted from Series E scripts by psb0623. CC BY 4.0, https://creativecommons.org/licenses/by/4.0/'
        doc['asset']['extras'] = dict(source='https://github.com/dizytal-twin/cars/tree/727dfb3468b7e48b2df8aba456d9df818bc9babf/cars/stern/e/make',changes='New long-wheelbase cage, panel curves, grille, lamps, wheels, cabin and tuning.')
        data = json.dumps(doc,ensure_ascii=False,separators=(',',':')).encode()
        data += b' ' * (-len(data)%4)
        dest.write_bytes(raw[:8]+struct.pack('<II',20+len(data)+len(raw)-end,len(data))+b'JSON'+data+raw[end:])
    print(told, size, round(time.time() - t, 1), 's')
    if shade: subprocess.run(['node', 'domains/vehicles/_module/pipeline/shade.mjs', str((Path(folder) / (NAME + '.glb')).resolve())], check=True, cwd=here.parents[3]); print('shaded', round(time.time() - t, 1), 's')  # how much light gets into the cabin, the wheel wells and the gaps: without it the glass looks misty and has holes where one sees through both panes
    for k, A in enumerate((L[0], L[1], a2)): count = {}; [count.__setitem__((p.get('name', ''), p['role']), count.get((p.get('name', ''), p['role']), 0) + len(p['F'])) for p in A]; print('LOD', k, sum(count.values()), sorted(((v, *n) for n, v in count.items()), reverse=True)[:40])


if __name__ == '__main__': said = [a for a in sys.argv[1:] if a not in ('fresh','detail') and '=' not in a]; main(said[0] if said else Path(__file__).resolve().parents[1], 'fresh' in sys.argv, next((a[6:] for a in sys.argv if a.startswith('parts=')), None), 'shade=0' not in sys.argv)
