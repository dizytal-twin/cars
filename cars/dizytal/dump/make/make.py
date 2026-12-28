"""Makes the car:   uv run --no-project --python 3.13 --with bpy==5.3.1 --with scipy --with shapely python cars/dizytal/dump/make/make.py [folder]
Eight wheels on four axles, two of them steered, two shapes of wheel; a bed that tips and a gate that hangs on it. Plain blocks: what it shows is the values, not the skin."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve(); sys.path.insert(0, str(next(p for p in HERE.parents if (p / 'domains').is_dir()) / 'domains/vehicles/_module/pipeline/made'))
import glb  # noqa: E402
from blocks import both, box, pane, rod, save, slab, wheel  # noqa: E402

glb.ROLE['light_warn'] = (.55, .22, .02), .25, 0, 1  # amber plastic while it is dark
HALF, RADIUS, AXLES = 1.25, .52, (3.10, 1.25, -1.90, -3.25)  # half as wide as it is; the axles from the front
FRONT, BACK = 4.30, -4.30
TIPS, HANGS = [0, 1.14, -4.0], [0, 2.27, -4.2]  # the axis of the bed, low behind; that of the gate, at its upper edge


def body(k):
    p = []
    # what carries the rest
    p += both(box('trim', (.36, .74, -4.10), (.46, 1.00, 3.90), k))
    for z in (3.0, .2, -1.0, -3.9) if k < 2 else (): p += box('trim', (-.36, .78, z - .08), (.36, .94, z + .08), k)
    if k < 2:
        for z in AXLES: p += rod('under', (z, RADIUS), .09, -.95, .95, k, 'x')
    # the cab, over the first axle: its lower edge is cut out round the wheels
    p += slab('paint', [(4.24, 1.02), (4.24, 1.62), (4.05, 2.80), (3.90, 2.92), (2.42, 2.92), (2.36, 2.80), (2.36, 1.22), (3.72, 1.22), (3.86, 1.02)], -1.22, 1.22, k, corner=.09, edge=.05, piece='cab')
    p += pane([(4.250, 1.66), (4.075, 2.72), (4.050, 2.72), (4.225, 1.66)], -1.08, 1.08, k, corner=.008, piece='glass_F')
    p += both(pane([(3.98, 1.72), (3.84, 2.66), (2.92, 2.66), (2.92, 1.72)], 1.19, 1.228, k, piece='glass_FL') + pane([(2.80, 1.95), (2.80, 2.66), (2.50, 2.66), (2.50, 1.95)], 1.19, 1.228, k, piece='glass_FL'))
    if k < 2: p += both(slab('trim', [(3.99, 1.30), (3.99, 1.33), (2.86, 1.33), (2.86, 1.30)], 1.21, 1.232, k, corner=.01, piece='cab') + box('trim', (1.21, 1.50, 2.94), (1.245, 1.54, 3.12), k, corner=.012, piece='cab'))
    # the face: a dark grille between the lamps, the bumper with the lamps in it
    p += box('trim', (-.80, 1.10, 4.20), (.80, 1.50, 4.262), k, 'z', corner=.05, piece='cab')
    if not k:
        for y in (1.18, 1.27, 1.36): p += box('chrome', (-.72, y, 4.24), (.72, y + .030, 4.278), k, 'z', corner=.010, piece='cab')
    p += box('trim', (-1.22, .40, 3.88), (1.22, .98, 4.29), k, 'y', corner=.12, edge=.04, piece='bumper_F')
    p += both(box('silver', (.72, .60, 4.27), (1.12, .84, 4.292), k, 'z', corner=.04, piece='bumper_F') + box('low', (.76, .66, 4.28), (.94, .80, 4.297), k, 'z', corner=.03, piece='bumper_F') + box('high', (.97, .66, 4.28), (1.08, .80, 4.297), k, 'z', corner=.03, piece='bumper_F') + box('day', (.74, .61, 4.28), (1.10, .635, 4.300), k, 'z', corner=.008, piece='bumper_F'))
    p += both(slab('trim', [(1.215, 1.75), (1.215, 2.45), (1.44, 2.45), (1.44, 1.75)], 4.02, 4.12, k, 'z', corner=.05, piece='cab'))  # mirrors on their arms
    p += both(slab('trim', [(3.66, .50), (3.66, .62), (3.78, .80), (3.92, .80), (3.92, .50)], .98, 1.23, k, piece='bumper_F'))
    p += both((rod('trim', (.78, 3.40), .085, 2.90, 2.945, k, 'y', n=(16, 10)[k], piece='cab') if k < 2 else []) + rod('light_warn', (.78, 3.40), .068, 2.94 if k < 2 else 2.90, 3.04, k, 'y', n=(16, 10, 6)[k], piece='cab'))  # the warning lamps on the roof
    # what stands behind the cab: the pipe, the tank, the box of the battery
    p += rod('chrome' if k < 2 else 'trim', (1.02, 2.14), .065, 1.02, 2.60, k, 'y', piece='exhaust') + rod('trim', (1.02, 2.14), .11, 1.30, 2.10, k, 'y', piece='exhaust')
    p += rod('silver', (.84, .72), .30, -.98, .38, k, 'z', n=(24, 12, 8)[k], piece='tank') + box('trim', (-1.16, .46, -.60), (-.56, 1.00, .30), k, piece='tank')
    # guards over the wheels
    for z, r in ((AXLES[1], .66), (AXLES[2], .66), (AXLES[3], .66)): p += both(slab('trim', [(z - r, .62), (z - r, .80), (z - .42, 1.12), (z + .42, 1.12), (z + r, .80), (z + r, .62), (z + r - .04, .62), (z + r - .04, .785), (z + .40, 1.08), (z - .40, 1.08), (z - r + .04, .785), (z - r + .04, .62)], .64, 1.23, k, corner=.012, edge=.008))
    # the bed: a floor, two sides that lean out, the wall behind the cab with its roof over it, the gate
    y0, y1, z0, z1 = 1.18, 2.30, -4.18, 1.86
    p += box('paint', (-1.06, y0, z0), (1.06, y0 + .10, z1), k, piece='bed', name='bed')
    p += both(slab('paint', [(1.04, y0 + .02), (1.17, y1), (1.24, y1), (1.24, y1 - .09), (1.18, y1 - .12), (1.10, y0)], z0, z1, k, 'z', corner=.02, piece='bed', name='bed'))
    if k < 2:
        for z in (-3.6, -2.6, -1.6, -.6, .4, 1.4): p += both(slab('paint', [(1.09, y0 + .04), (1.17, y1 - .13), (1.225, y1 - .13), (1.16, y0 + .04)], z - .05, z + .05, k, 'z', corner=.012, piece='bed', name='bed'))
    p += slab('paint', [(1.84, y0), (1.92, y0), (1.92, 2.62), (2.22, 2.98), (2.18, 3.04), (1.80, 2.62)], -1.20, 1.20, k, corner=.02, piece='bed', name='bed')
    p += box('paint', (-1.16, y0 + .02, -4.26), (1.16, y1 - .06, -4.19), k, 'z', corner=.03, piece='gate', name='gate')
    if k < 2:
        for x in (-.8, 0, .8): p += box('paint', (x - .05, y0 + .06, -4.29), (x + .05, y1 - .10, -4.25), k, 'z', corner=.012, piece='gate', name='gate')
    # the back: a bar with the lamps and the plate
    p += box('trim', (-1.20, .62, -4.24), (1.20, .86, -4.06), k, 'z', corner=.03, piece='bumper_R')
    p += both(box('band', (.86, .66, -4.264), (1.16, .82, -4.23), k, 'z', corner=.02, piece='bumper_R') + box('slat', (.62, .66, -4.264), (.83, .82, -4.23), k, 'z', corner=.02, piece='bumper_R'))
    for z in (.9, -.9, -2.55) if k < 2 else (): p += both(box('marker', (1.10, .92, z - .05), (1.236, .97, z + .05), k, corner=.01))
    p += box('trim', (-.86, .52, -4.30), (.86, .60, -4.18), k, 'z', corner=.02, piece='bumper_R') # keeps small cars from going under it
    return p


def wheels():
    out = []
    for i, z in enumerate(AXLES):
        for s in 'LR':
            w = dict(name=f'wheel_{i + 1}{s}', at=[(1.02 if i < 2 else .93) * (1 if s == 'L' else -1), RADIUS, z], radius=RADIUS, width=.32 if i < 2 else .58, right=s == 'R', look='wheel_1L' if i < 2 else 'wheel_3L')
            out.append(dict(w, **([dict(steer=True), dict(steer=.674), dict(drive=1), dict(drive=1)][i])))
    return out


INFO = dict(size=dict(width=2.5, mirrors=2.88), wheels=wheels(), wheelbase=round(AXLES[0] - AXLES[-1], 3), track=[2.04, 1.86], mass=14200, drive='rear', steer=38,
            controls=[dict(name='bed', says='짐칸', kind='push')],
            joints=[dict(name='bed', at=TIPS, axis=[-1, 0, 0], limits=[0, .87], speed=.07, by=dict(hand='bed'), when=dict(of='speed', to=1.5)),
                    dict(name='gate', on='bed', at=HANGS, axis=[1, 0, 0], limits=[0, .87], by=dict(joint='bed', table=[[0, 0], [.12, 0], [.3, .3], [.87, .87]])),  # shut until the bed is well up, then it hangs straight down
                    dict(name='beep', limits=[0, 1], by=[dict(of='reverse', table=[[0, 0], [1, 1]]), dict(joint='bed', table=[[0, 0], [.01, 1]])], every=1, beat=[[0, 1], [.5, 1], [.501, 0], [1, 0]])],  # the beat of the lamps and the warner, while it backs up or the bed is raised
            lights=[dict(name='warn', colour=[1, .42, .04], power=[4, 4], by=dict(joint='beep', table=[[0, 0], [1, 1]]), glare=[dict(at=[x, 3.04, 3.40], cd=220) for x in (.78, -.78)])],
            sounds=[dict(name='beep', file='beep.ogg', at=[0, .8, -4.2], by=dict(joint='beep', table=[[0, 0], [1, 1]]))],  # make/beep.py
            exhausts=[dict(at=[1.02, 2.62, 2.14], to=[0, 1, 0], radius=.065, smoke=.5)],
            driving=dict(torque=[[600, 900], [1100, 1700], [1500, 1700], [2100, 1200]], idle=550, redline=2300, gears=[9.0, 6.2, 4.3, 3.1, 2.1, 1.5, 1.0, .78], reverse=8.6, final=5.4, drag=.7, centre=[0, 1.25, -.4]))
if __name__ == '__main__':
    print(save(sys.argv[1] if len(sys.argv) > 1 else HERE.parents[1], 'dump', INFO, body, {'wheel_1L': lambda k: wheel(k, RADIUS, .32, .30, dish=-.02), 'wheel_3L': lambda k: wheel(k, RADIUS, .58, .30, dish=.16, twin=True)}, pieces=['cab', 'glass_F', 'glass_FL', 'glass_FR', 'bumper_F', 'bumper_R', 'exhaust', 'tank', 'bed', 'gate']))
