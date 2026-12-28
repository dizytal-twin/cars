"""Makes the car:   uv run --no-project --python 3.13 --with bpy==5.3.1 --with scipy --with shapely python cars/odysseus/r5/make/make.py [folder] [fresh]
Writes r5.glb and r5.json (into cars/odysseus/r5 when no folder is given). shape.py is the skin (its points in skin-*.glb, taken once from a model by from_source.py), panels.py what is cut from it, parts.py everything else; the tools are in domains/vehicles/_module/pipeline/made.
parts.glb beside this file holds the parts by name, to be changed by hand (notes.md); what was changed in it takes the place of what the scripts make, on every level. fresh: what is in it does not count, it is written anew; always after a change of the scripts. parts=<file>: another file in its place. shade=0 leaves out the last step (the light that gets to each corner past the rest of the car, pipeline/shade.mjs), for a quick look at the shape."""
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from shape import HALF, HUB, RADIUS, TYRE, WHEELBASE, surface  # first: it knows where made/ is
import alter
import car
import glb
import hull
import panels
import parts
import sounds
from cut import X, Y, View
from sheet import Sheets

NAME, BY, LICENCE = 'r5', 'YunhoKim21', 'CC-BY-4.0'
PIECES = dict(car.PIECES); car.ORDER = list(PIECES)
# finishes of this car that the kit does not have; the game takes them for black plastic (AS) or for a lamp. Clear parts of a lamp that is dark look like bright plastic
CLEAR, SEEN = (.10, .10, .11), (.20, .20, .205)
glb.ROLE.update(satin=((.58, .59, .60), .36, .55, 0), spoke=((.37, .375, .385), .42, .25, 0),  # matt aluminium: blade, frame of the grille, lines round the windows, shells of the mirrors; the sides of the spokes
                shadow=((.050, .051, .054), .42, .35, 0), housing=((.20, .20, .21), .30, .35, 0), slat=((.035, .036, .038), .16, 0, 1), marker=((.115, .004, .007), .16, 0, 1), seal=((.016, .016, .017), .78, 0, 0),
                cutface=((.77, .775, .785), .40, .25, 0), barrel=((.30, .305, .31), .46, .25, 0), iron=((.15, .15, .155), .46, .6, 0),  # wheels: what is cut bright on them, the inside of the rim, disc and bell of the brake
                cover=((.034, .034, .036), .55, 0, 0), ridge=((.048, .048, .050), .50, 0, 0), tank=((.46, .46, .43), .45, 0, 0), felt=((.062, .062, .064), .95, 0, 0), carpet=((.066, .066, .069), .95, 0, 0), field=((.050, .049, .048), .80, 0, 0), seat=((.042, .041, .040), .70, 0, 0),  # what open doors and lids show
                light_drl=((.36, .36, .37), .22, 0, 1), light_line_L=((.36, .36, .37), .22, 0, 1), light_low=(CLEAR, .06, 0, 1), light_inner=(CLEAR, .06, 0, 1), light_high=(CLEAR, .06, 0, 1), light_front_L=((.56, .56, .57), .22, 0, 1), light_rear_L=((.150, .020, .016), .20, 0, 1), light_reverse=((.24, .24, .245), .18, 0, 1), light_tail=((.30, .006, .010), .22, 0, 1), light_stop=((.16, .010, .012), .20, 0, 1), light_brake=((.30, .020, .020), .20, 0, 1))
glb.AS.update(satin='trim', spoke='rim', shadow='trim', housing='trim', slat='trim', marker='trim', seal='trim', cutface='rim', barrel='wheel', iron='wheel', cover='trim', ridge='trim', tank='trim', felt='trim', carpet='trim', field='interior', seat='interior'); glb.ROLE.update({k[:-1] + 'R': v for k, v in glb.ROLE.items() if k.startswith('light_') and k.endswith('_L')})
GAP = .0031  # half as wide as the gaps between the panels look. The metal ends 3.5 to 4 mm apart, and beside that each edge is rolled over and mirrors the dark of the gap; the game draws them 4.4 mm wide, and from 8 m the line round a door was gone
DRIVING = dict(powerKw=331, torqueNm=600, redline=6700, idle=650, gears=[5, 3.2, 2.143, 1.72, 1.313, 1, .823, .64], reverse=3.478, final=3.204, drag=.32, frontShare=.56)
MASS, STEER = 1707, 37
r3 = lambda v: round(float(v), 3)


ALIKE = dict(carpet='felt', cover='ridge', seal='trim', field='interior', under='liner', dark='void', shadow='void', steel='silver')  # finishes that differ by a shade: on every level one of the two does for both
FEWER = dict(shadow='void', carpet='felt', cover='felt', ridge='felt', field='felt', seal='trim', housing='trim', silver='satin', bright='satin', mirror='gloss')  # finishes nobody can tell apart from where the second level begins: each finish of a level is a piece the game draws by itself


def welded(L):
    """places that stand in a list twice with the same slope (the middle of the car, two sheets that meet), once"""
    out = []
    for p in L:
        n = len(p['P']); rows = [np.round(p['P'] * 1e5), np.round(p['N'] * 500)] + [np.asarray(p[k], float).reshape(n, -1) * 1e5 // 1 for k in ('uv', 'size', 'tint', 'far', 'col') if p.get(k) is not None]; _, first, to = np.unique(np.concatenate(rows, 1), axis=0, return_index=True, return_inverse=True); order = np.argsort(first); back = np.empty(len(first), int); back[order] = np.arange(len(first)); at = first[order]
        out.append(dict(p, **{k: np.asarray(p[k])[at] for k in ('P', 'N', 'uv', 'size', 'tint', 'far', 'col') if p.get(k) is not None}, F=back[to.ravel()][p['F']]))
    return out


def level(S, B, R, drawn, k, mid):
    """every part of a level but the wheels, in the frame of the car"""
    A = panels.build(S, k, drawn).both() + car.pairs(*parts.fittings(S, B, R, k)) + parts.under(S, (13, 9, 6)[k], (.7, 1., 2.)[k]).both()
    A += parts.opened(S, B, R, k) + parts.inside(S, B, k) if k < 2 else parts.dim(S)
    if k: A = [dict(p, role='bright') if p['role'] == 'chrome' else p for p in A]  # a flat strip for a rounded one: rougher, it shows sky and ground at once as the round one does
    A = [dict(p, role='satin' if p['role'] == 'silver' and p['name'].startswith('door') else ALIKE.get(p['role'], p['role'])) for p in A]
    if k: A = [dict(p, role=FEWER.get(p['role'], p['role'])) for p in A]
    A = [dict(p, role='felt') if p['role'] == 'interior' and p['name'] == 'frame' else p for p in A]
    A = [dict(p, role='gloss') if p['role'] == 'trim' and (p['name'] == 'lid' or k and p['name'].startswith('door')) else p for p in A]
    if k == 1: A = [dict(p, role='interior') if p['name'] == 'cabin' and p['role'] == 'gloss' else p for p in A]
    if k == 2: A = [dict(p, role='void') if p['role'] == 'trim' else p for p in A]
    if k == 2: A = [dict(p, P=p['P'] + [0, .007, 0]) if p['name'] == 'pan' else p for p in A]  # of the few faces that are left the floor would lie in the flat of the diffuser
    A = [dict(p, P=car.turn(p['P'], mid), N=car.turn(p['N']), role=p['role'][:-1] + 'R' if p.get('right') and p['role'].endswith('_L') else p['role'], **(dict(uv=np.where(p['uv'] < 8.9, p['uv'] * .0022 / GAP, p['uv'])) if p.get('seam') else {})) for p in A]
    return [dict(p, tint=np.full(len(p['P']), car.TINT.get(car.piece(p), .8))) if p['role'] == 'glass' else p for p in A]


def moving(S, mid):
    """doors, hood and boot as the game wants them; of: the names of the parts that hang on each"""
    at = lambda p: car.at(p, mid); side = View(Sheets(S), S.body, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0]); skin = lambda x, y: float(S.body.at(side([[x, y]]))[0][0, 2])
    J = [dict(name='hood', side='centre', row='hood', at=at((.385, .925, 0)), axis=[-1, 0, 0], limits=[0, .85], grips=dict(out=at((-.805, .680, 0)), **{'in': at((-.77, .660, 0))}), of=[('hood', None)]),
         dict(name='trunk', side='centre', row='trunk', at=at((3.175, 1.015, 0)), axis=[1, 0, 0], limits=[0, 1.25], grips=dict(out=at((3.690, .668, 0)), **{'in': at((3.65, .655, 0))}), of=[('lid', None)])]
    hinge, wide = .650, 1.10; gx, gy, _ = panels.GRIP
    for s, k in (('left', 1), ('right', -1)): J.append(dict(name=f'door_F{s[0].upper()}', side=s, row='front', at=at((hinge, .60, (skin(hinge, .60) - .045) * k)), axis=[0, -k, 0], limits=[0, wide], grips=dict(out=at((gx, gy, (skin(gx, gy) + .02) * k)), **{'in': at((gx - .28, gy - .09, .70 * k))}), of=[('doorF', k < 0)]))
    return J


RED, AMBER, WHITE = [1, .035, .02], [1, .27, .012], [1, .97, .92]
on = lambda *of: [{'of': k, 'table': [[0, 0], [1, v]]} for k, v in of]
LIGHTS = [  # every lamp says itself when it is lit (docs/values.md 14); where its glare stands is measured on the lamp as it is drawn (glares). cd: candela of the lamp of one side, to: where it shines
    (dict(name='drl', colour=[1, .98, .94], power=[5, 3.2], by=on(('day', 1), ('low', .6))), 0, None),  # lit whenever the car is on; dim beside the main lamps
    *((dict(name=f'line_{s}', colour=[1, .98, .94], power=[5, 3.2], by=on(('day', 1), ('low', .6)), when=dict(of=f'turn{s}', to=.5)), 0, None) for s in 'LR'),  # the line over them is dark while the indicator beside it blinks
    (dict(name='low', colour=WHITE, power=[4.6, 6], by=on(('low', 1)), beam='low'), 900, [0, 0, 1]), (dict(name='inner', colour=WHITE, power=[4.6, 6], by=on(('high', 1))), 700, [0, 0, 1]),
    (dict(name='high', colour=WHITE, power=[6.6, 9], by=on(('high', 1)), beam='high'), 2400, [0, 0, 1]),
    (dict(name='tail', colour=RED, power=[3.7, 4.2], by=on(('tail', .13), ('brake', 1))), 110, [0, 0, -1]), (dict(name='stop', colour=RED, power=[3.7, 4.2], by=on(('brake', 1))), 25, [0, 0, -1]), (dict(name='brake', colour=RED, power=[5, 5.4], by=on(('brake', 1))), 60, [0, 0, -1]),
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


EXHAUSTS = lambda mid: [dict(at=car.at((parts.PIPE[0], parts.PIPE[1], parts.PIPE[2] * s), mid), to=[0, 0, -1], radius=.055) for s in (1, -1)]  # where smoke comes out


def ahead(L): lamps = {l['name']: l['glare'][0]['at'] for l in L if l.get('beam')}; x, y, z = lamps['low']; return dict(at=[0, y, z], half=x, wide=1, edge=-.01, power=1)


def thing(p):
    """the name of the object of parts.glb a part belongs to"""
    n, own, role = p['name'], p.get('part'), p['role']
    if own in ('grille', 'headlamp', 'mirror', 'fin', 'wiper', 'handle', 'diffuser', 'gill'): return own
    if own in ('blade', 'pipe', 'lip'): return dict(blade='front_blade', pipe='exhaust', lip='boot_lip')[own]
    if own in ('plate', 'badge', 'flap', 'net'): return dict(net='honeycomb', flap='fuel_flap').get(own, own + dict(front='_front', lid='_rear').get(n, ''))
    if p.get('piece') == 'lamp': return dict(front='headlamp', side='taillamp', lid='taillamp_lid', roof='stop_lamp')[n]
    if role == 'glass': return dict(doorF='window_door', shield='windscreen', back='rear_window', side='window_rear')[n]
    return dict(front='bumper_front', rear='bumper_rear', lid='trunk', doorF='door', shield='windscreen', back='rear_window', side='body', frame='frames', well='wheel_wells', pan='underside', tray='underside').get(n, n)


OUTSIDE = ['body', 'fender', 'roof', 'hood', 'trunk', 'door', 'window_door', 'window_rear', 'windscreen', 'rear_window', 'cowl']  # from afar some of them are one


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
            whole = n not in before or k == 2 and n in ('body', 'window_rear')  # one with others at this level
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
    here = Path(__file__).resolve().parent; Path(folder).mkdir(parents=True, exist_ok=True); t = time.time(); S = surface(); drawn = panels.outlines(S); B, R, *_ = drawn; X_ = np.concatenate([S.body.P.reshape(-1, 3), S.ring.P.reshape(-1, 3)]); mid = (X_[:, 0].min() + X_[:, 0].max()) / 2; L = []
    for k in range(3): L.append(level(S, B, R, drawn, k, mid)); print('level', k, round(time.time() - t, 1), 's')
    ax = {h: mid - HUB[h][0] for h in 'FR'}; hubs = {h: np.array([HALF[h], RADIUS, ax[h]]) for h in 'FR'}; rims = {h: [parts.wheel(h, k) for k in range(3)] for h in 'FR'}; points = X_ @ np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0.]]) + [0, 0, mid]; own = Path(own or here / 'parts.glb')
    if fresh and Path(folder).resolve() != here.parent: own = Path(folder) / 'parts.glb'; own.parent.mkdir(parents=True, exist_ok=True)  # a trial in another folder leaves the car's own alone
    if fresh or not own.exists(): objects, rest = altered(L, rims, hubs, None); look = lambda r: ((.42, .47, .54), .35, 0) if r == 'paint' else glb.ROLE[r][:3]; alter.write(own, objects, look, rest); print('parts.glb written:', len(objects), 'objects,', own.stat().st_size, 'bytes')
    else: was = L; L, rims = altered(L, rims, hubs, own); points = points if L is was else np.concatenate([p['P'][p['F']].reshape(-1, 3) for p in L[0] if p['role'] in ('paint', 'glass') and p.get('piece') is None and p.get('part') is None])
    W = [dict(name=f'wheel_{e}{s}', at=[r3(HALF[e] * (1 if s == 'L' else -1)), r3(RADIUS), r3(ax[e])], radius=RADIUS, width=TYRE[e], steer=e == 'F', drive=True, right=s == 'R', look=f'wheel_{e}L') for e in 'FR' for s in 'LR']
    skin = [p for p in L[0] if p.get('piece') not in ('mirror', 'plate') and p.get('part') != 'pipe']; most = lambda A, i, f=max: f(getattr(p['P'][:, i], f.__name__)() for p in A); size = dict(length=r3(most(skin, 2) - most(skin, 2, min)), width=r3(2 * most(skin, 0)), mirrors=r3(2 * most(L[0], 0)), height=r3(most([p for p in L[0] if p['name'] != 'fin'], 1)))
    old = here.parent / (NAME + '.json'); measured = json.loads(old.read_text(encoding='utf-8')).get('levels') if old.exists() else None  # how loud the recordings are (npm run sounds): still true while they are the same files
    J = moving(S, mid); lamps = glares(L[0]); x, y, z, radius, lean = parts.CABIN['wheel']; steer = dict(at=car.at((x, y, z), mid), rest=[round(float(np.sin(lean / 2)), 5), 0, 0, round(float(np.cos(lean / 2)), 5)], axis=[0, 0, 1], radius=radius)
    info = dict(kind='made-' + NAME, size=size, wheels=W, wheelbase=WHEELBASE, track=[2 * HALF['F'], 2 * HALF['R']], mass=MASS, drive='all', steer=STEER, driving=DRIVING, middle=round(mid, 4), pieces=[dict(name=n, **(dict(on=o) if o else {})) for n, o in PIECES.items()], box=dict(centre=[0, r3((.08 + size['height']) / 2), 0], half=[r3(size['mirrors'] / 2), r3((size['height'] - .08) / 2), r3(size['length'] / 2)]),
                lights=lamps, ahead=ahead(lamps), exhausts=EXHAUSTS(mid), engine=sounds.ENGINE, **({'levels': measured} if measured else {}), doors=[{k: v for k, v in d.items() if k != 'of'} for d in J], steering=steer, seats=[dict(s, hip=car.at(s['hip'], mid), feet=dict(zip('lr', (car.at(f, mid) for f in s['feet'])))) for s in parts.SEATS]); hinged = [dict(name='cabin', at=[0, 0, 0], of=[('cabin', None)]), dict(steer, name='steering', of=[('steering', None)]), *J]

    def parted(A):
        """what moves, each in the frame of its hinge, and the rest"""
        out = []
        for j in hinged: mine = [p for p in A if any(p['name'] == n and (r is None or bool(p.get('right')) == r) for n, r in j['of'])]; A = [p for p in A if not any(p is q for q in mine)]; M = car.matrix(j.get('rest')); out.append(welded(car.joined([dict(p, P=(p['P'] - j['at']) @ M, N=p['N'] @ M) for p in mine])))
        return welded(car.joined(A)), out

    rolled = {f'wheel_{h}L': [[dict(p, pieces=None) for p in welded(car.joined(rims[h][k]))] for k in (0, 1)] for h in 'FR'}; (a0, b0), (a1, b1) = parted(L[0]), parted(L[1]); a2 = L[2] + [p for w in W for p in car.placed([w], rims[w['look'][6]][2])]
    far = hull.hull(points, a2, W, glb.ROLE); told = glb.save(str(Path(folder) / (NAME + '.glb')), 'made-' + NAME, [a0, a1, welded(car.joined(a2)), car.joined(far)], info, rolled, [dict(j, levels=[p, q]) for j, p, q in zip(hinged, b0, b1)], BY, LICENCE)
    print(told, size, round(time.time() - t, 1), 's')
    if shade: subprocess.run(['node', 'domains/vehicles/_module/pipeline/shade.mjs', str((Path(folder) / (NAME + '.glb')).resolve())], check=True, cwd=here.parents[3]); print('shaded', round(time.time() - t, 1), 's')  # how much light gets into the cabin, the wheel wells and the gaps: without it the glass looks misty and has holes where one sees through both panes
    for k, A in enumerate((L[0], L[1], a2)): count = {}; [count.__setitem__(k, count.get(k, 0) + len(p['F'])) for p in A for k in [(p.get('name', ''), p['role'], str(p.get('part') or p.get('piece') or ''))]]; print('LOD', k, sum(count.values()), sorted(((v, *n) for n, v in count.items()), reverse=True)[:40])


if __name__ == '__main__': said = [a for a in sys.argv[1:] if a != 'fresh' and '=' not in a]; main(said[0] if said else Path(__file__).resolve().parents[1], 'fresh' in sys.argv, next((a[6:] for a in sys.argv if a.startswith('parts=')), None), 'shade=0' not in sys.argv)
