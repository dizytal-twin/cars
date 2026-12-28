"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places seen from above (x, z), from the side (x, y), from in front or behind (z, y) or in space (x, y, z), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them. To alter the car by hand move these places: each line says what it is."""
import numpy as np
from shape import COLUMNS, HUB, STATIONS  # noqa: F401  first: it knows where made/ is
import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from sheet import Sheets, soft
from surface import smooth, unit
from cut import GRID, Cut, Kept, View, X, Y, Z, agreed, along, biggest, cells, chains, crossings, curve, folds, mirrored, picked, side_of, straight, tiled

ROUND = {'F': (-.002, .318), 'R': (2.757, .324)}  # the middle of the openings for the wheels; a little below and ahead of the axles
ARCH = .383  # their radius
SEAL = .010  # how broad the dull black rubber is between the glass of a side window and the bright line round it
TRIM = .016  # how broad that bright line is
GRIP = (1.722, .786, .02)  # the handle: x, y, how it leans


def bowls(P, N):
    """what the hand goes into behind the handle"""
    x, y, lean = GRIP; u, v = P[..., 0] - x, P[..., 1] - y - (P[..., 0] - x) * lean; return -.018 * smooth((1 - np.sqrt((u / .078) ** 2 + (v / .056) ** 2)) / .60) * smooth((P[..., 2] - .6) / .1)


RELIEF = (bowls,)

# ---- the outlines, all of the left half
# hood: its side along the crease and up the front line of the door (x, y); its rear edge, from the corner of the window to the middle (x, y, z)
HOOD_SIDE = [(-.352, .757), (-.25, .783), (-.20, .795), (-.125, .805), (-.05, .812), (0, .816), (.05, .820), (.10, .823), (.20, .8255), (.30, .827), (.43, .8275), (.58, .828)]
HOOD_REAR = [(.642, .924, .773), (.592, .920, .763), (.544, .914, .745), (.498, .938, .719), (.447, .944, .656), (.385, .952, .523), (.342, .956, .343), (.322, .957, .172), (.318, .958, 0)]
COWL = .058  # how broad the black strip between hood and windscreen is
# glass and roof
SCREEN_SIDE = [(.544, .914, .745), (.758, 1.055, .702), (1.0, 1.180, .653), (1.185, 1.262, .606), (1.212, 1.274, .594), (1.216, 1.278, .585)]
SCREEN_TOP = [(1.136, 0), (1.140, .25), (1.170, .45), (1.200, .55), (1.214, .585), (1.235, .62)]  # (x, z)
ROOF_SIDE = [(1.19, .592), (1.26, .577), (1.38, .5635), (1.50, .553), (1.735, .544), (1.954, .541), (2.20, .541), (2.485, .543)]
ROOF_END = [(2.553, 0), (2.540, .35), (2.515, .45), (2.490, .565), (2.485, .60)]  # behind it the dark strip with the third brake lamp
STRIP_END = [(2.597, 0), (2.575, .35), (2.550, .45), (2.520, .565), (2.512, .60)]
BACK_SIDE = [(2.485, 1.257, .562), (2.504, 1.250, .564), (2.848, 1.138, .598), (3.063, 1.064, .613), (3.121, 1.044, .607), (3.152, 1.031, .597)]
BACK_END = [(3.152, 1.031, .597), (3.180, 1.032, .562), (3.206, 1.033, .509), (3.249, 1.045, .363), (3.274, 1.049, .236), (3.286, 1.053, .116), (3.292, 1.054, 0)]
LID_SIDE = [(3.147, .595), (3.177, .620), (3.231, .626), (3.339, .623), (3.487, .611), (3.556, .603), (3.60, .598)]  # (x, z)
# the side window with its bright line: the outer edge of that line (x, y)
WINDOW = [(.634, .926), (.809, .926), (1.101, .932), (1.392, .943), (1.873, .963), (2.30, .984), (2.614, 1.000), (2.640, 1.003), (2.654, 1.006), (2.661, 1.015), (2.658, 1.028), (2.633, 1.052), (2.562, 1.106), (2.492, 1.155), (2.424, 1.196), (2.378, 1.217), (2.325, 1.233), (2.203, 1.256), (2.077, 1.275), (1.95, 1.287), (1.848, 1.293), (1.732, 1.295), (1.616, 1.294), (1.503, 1.288), (1.387, 1.274), (1.274, 1.253), (1.195, 1.228), (1.109, 1.193), (1.0, 1.141), (.886, 1.082), (.784, 1.023)]
SAIL = [(.795, .88), (.800, .925), (.815, 1.03), (.822, 1.08)]  # ahead of it a black triangle: the mirror stands before it
POST = [(1.838, .94), (1.843, .975), (1.885, 1.28), (1.892, 1.33)]  # the rear edge of the glass in the door
DOOR_FRONT = [(.605, .24), (.605, .255), (.595, .30), (.59, .38), (.58, .45), (.573, .55), (.569, .65), (.572, .75), (.582, .80), (.587, .83), (.600, .87), (.620, .90), (.640, .927)]
DOOR_REAR = [(1.872, .975), (1.874, .962), (1.892, .92), (1.912, .87), (1.914, .80), (1.909, .72), (1.895, .62), (1.874, .54), (1.857, .48), (1.84, .43), (1.80, .383), (1.774, .36), (1.755, .33), (1.717, .303), (1.66, .291)]
DOOR_FOOT = [(1.66, .291), (1.4, .285), (1.0, .272), (.605, .257)]
INLAY = [(.477, .253), (.605, .257), (1.0, .272), (1.4, .285), (1.66, .291), (1.717, .303), (1.755, .330), (2.169, .336), (2.206, .330), (2.254, .306), (2.245, .287), (1.71, .250), (1.2, .236), (.761, .223), (.535, .214)]  # the black blade let into the sill
SILL = [(1.857, .477), (2.10, .493), (2.35, .508), (2.47, .515)]  # the joint behind the door, over the sill
VENT = [(.431, .825), (.460, .800), (.489, .788), (.580, .786), (.744, .789), (.725, .809), (.695, .825)]  # the black field behind the front wheel, over the gap of the door
FLAP = [(3.00, .845), (3.155, .845), (3.16, .710), (3.01, .700)]  # the flap of the tank, on the right only (x, y)
# where the two charts meet on the fender and on the quarter: no gap of the car (x, y)
SEAM = {'F': [(-.323, .7485), (-.314, .725), (-.300, .67), (-.285, .62), (-.268, .58), (-.25, .54)], 'R': [(3.33, .80), (3.27, .72), (3.18, .665), (3.10, .63), (3.02, .597), (2.98, .57)]}
# the front (z, y)
GRILLE = [(.002, .680), (.372, .676), (.389, .651), (.456, .589), (.478, .567), (.483, .556), (.482, .541), (.470, .506), (.410, .365), (.375, .308), (.363, .301), (.002, .296)]
HEAD = [(-.713, .594, .563), (-.733, .600, .521), (-.742, .616, .494), (-.750, .662, .437), (-.676, .704, .520), (-.631, .721, .566), (-.591, .730, .616), (-.519, .748, .689), (-.441, .757, .758), (-.353, .753, .824), (-.378, .730, .828), (-.427, .668, .830), (-.457, .619, .830), (-.509, .612, .812), (-.547, .608, .782), (-.603, .604, .719), (-.649, .601, .663), (-.683, .598, .611)]  # the glass of the head lamp (x, y, z)
GILL = [(-.353, .753, .824), (-.378, .730, .828), (-.427, .668, .830), (-.457, .619, .830), (-.451, .616, .844), (-.434, .619, .856), (-.421, .624, .862), (-.407, .634, .863), (-.369, .683, .863), (-.333, .727, .857), (-.328, .739, .852), (-.336, .7475, .838)]  # the black field with ribs behind it
FENDER = [(-.42, .70), (-.455, .612), (-.485, .567), (-.488, .550), (-.478, .542), (-.465, .5405), (-.33, .540), (-.20, .539)]  # the gap between bumper and fender (x, y)
CORNER = [(-.755, .430, .588), (-.692, .452, .70), (-.603, .465, .806), (-.572, .462, .845), (-.552, .452, .858), (-.538, .430, .864), (-.524, .378, .870), (-.506, .300, .873), (-.507, .285, .870), (-.522, .262, .856), (-.60, .234, .815), (-.657, .226, .778), (-.755, .220, .65), (-.80, .216, .575), (-.80, .225, .537), (-.78, .30, .543)]  # the opening at the corner of the bumper
SLIT = [(-.793, .387, .500), (-.797, .345, .481), (-.798, .312, .465), (-.787, .313, .498), (-.777, .318, .518), (-.773, .331, .532), (-.767, .402, .566), (-.765, .413, .564), (-.788, .401, .510)]  # a small one beside it
NET = [(.592, .427), (.70, .447), (.795, .459), (.803, .400), (.800, .300), (.640, .290), (.600, .318), (.556, .318)]  # its part with the net (z, y)
MOUTH = [(.002, .287), (.375, .287), (.530, .222), (.549, .205), (.545, .12)]  # under the grille: above this line the front is dark, down to its foot
BAND = [[(.002, .289), (.375, .289), (.53, .302), (.60, .300), (.80, .285), (.845, .292), (.868, .30), (.868, .262), (.826, .236), (.553, .214), (.40, .262), (.002, .262)], [(.835, .465), (.857, .458), (.873, .30), (.845, .27), (.826, .30)]]  # the bright blade as a flat figure, for the coarsest level
DAY = [(.460, .6590), (.50, .669), (.56, .6816), (.62, .691), (.69, .7056), (.76, .718), (.788, .7225)]  # the light line along the upper edge of the lamp: its middle. Dark while the indicator beside it blinks
DROP = [[(.788, .7225), (.757, .655)], [(.690, .7056), (.665, .645)]]  # and the two that hang from it
WINK = [(.474, .6745), (.53, .690), (.60, .7015), (.69, .7195), (.76, .7315), (.800, .7375)]  # the indicator over it
FOOT = [(.460, .650), (.517, .605), (.535, .604), (.637, .612), (.805, .641)]  # the bright line along its foot; it is never lit
# the rear (x, y, z)
TAIL = [(3.619, .864, .303), (3.669, .869, .303), (3.668, .885, .330), (3.643, .892, .421), (3.567, .898, .600), (3.387, .887, .769), (3.369, .880, .793), (3.359, .868, .804), (3.366, .833, .8155), (3.384, .787, .8185), (3.393, .775, .8165), (3.403, .7715, .809), (3.52, .774, .717), (3.616, .777, .561), (3.630, .805, .383)]
VANE = [(.776, .92), (.776, .884), (.802, .775), (.806, .74)]  # outside this line the lamp is a black field (z, y)
LID_REAR = [(.601, .898), (.592, .860), (.578, .820), (.561, .777), (.530, .737), (.50, .70), (.468, .671), (.435, .661), (.36, .658), (.20, .656), (.002, .656)]
BUMPER = [(2.98, .54), (3.055, .570), (3.15, .587), (3.25, .603), (3.35, .617), (3.44, .627), (3.462, .640), (3.47, .655), (3.46, .680), (3.445, .730), (3.43, .770), (3.425, .80)]  # the gap between quarter and bumper (x, y)
STOP = dict(stop_out=[(.601, .8590), (.690, .8580), (.6965, .8490), (.601, .8500)], stop_in=[(.583, .8610), (.324, .8650), (.319, .8575), (.583, .8520)])  # a thin bright line under it, lit with the brake alone
RED = dict(red_out=[(.765, .8755), (.601, .885), (.601, .862), (.696, .861), (.7355, .796), (.765, .796)], red_in=[(.583, .884), (.331, .8795), (.320, .868), (.583, .864)])  # the lit line: an L lying down (z, y)
AMBER = dict(turn_out=[(.694, .829), (.612, .8295), (.597, .7815), (.738, .7825)], turn_in=[(.576, .829), (.356, .828), (.383, .809), (.555, .7815)])  # the clear ribbed field under it: the indicator
BACKING = [(.503, .833), (.484, .847), (.361, .849), (.372, .833)]  # the reversing light on the lid
INSET = [(.805, .433), (.755, .468), (.725, .482), (.680, .4915), (.60, .495), (.535, .492), (.475, .450), (.445, .445), (.002, .443), (.002, .430), (.44, .432), (.52, .475), (.54, .478), (.67, .475), (.725, .468), (.75, .458), (.785, .435), (.822, .322)]  # black under the bumper, out round the opening
APRON = [(.822, .322), (.785, .435), (.75, .458), (.725, .468), (.67, .475), (.54, .478), (.52, .475), (.44, .432), (.002, .430)]  # below it an opening, filled by the diffuser
MARK = [(.560, .4895), (.700, .4835), (.742, .466), (.735, .461), (.698, .4745), (.560, .4805)]  # the red reflector over the pipe


# ---- the sharp lines of the metal, places in space (cut.py folds pulls each onto the edge itself). Sheets have a row of points on either side of them
FOLDS = dict(body=dict(
    hood_inner=[(-.801, .678, .181), (-.701, .753, .222), (-.568, .823, .249), (-.368, .882, .279), (-.145, .920, .306), (.122, .945, .337)],
    hood_outer=[(-.760, .690, .398), (-.679, .739, .464), (-.568, .789, .521), (-.412, .830, .586), (-.234, .862, .643), (-.012, .884, .701), (.188, .896, .745), (.433, .909, .776), (.544, .913, .781)],
    shoulder=[(.05, .826, .848), (.15, .831, .851), (.25, .834, .853), (.35, .835, .855), (.42, .834, .859), (.50, .831, .863), (.58, .828, .866), (.660, .825, .868), (.878, .827, .869), (1.189, .840, .870), (1.434, .847, .870), (1.856, .860, .865), (2.301, .886, .863), (2.746, .908, .852), (3.080, .914, .822), (3.330, .903, .786)],
    under=[(2.60, .872, .877), (2.746, .877, .882), (2.968, .878, .868), (3.191, .874, .840), (3.325, .876, .811)],
    fender=[(-.300, .746, .860), (-.167, .771, .880), (-.034, .786, .890), (.05, .7955, .884), (.15, .799, .879), (.25, .801, .877), (.35, .802, .873), (.42, .802, .868)],
    door_upper=[(.480, .304, .899), (.611, .339, .883), (.878, .377, .879), (1.145, .396, .875), (1.412, .402, .873), (1.634, .415, .874), (1.812, .432, .873), (1.990, .437, .872), (2.134, .429, .878), (2.212, .392, .892), (2.290, .335, .913)],
    door_lower=[(.744, .300, .890), (1.078, .320, .891), (1.412, .323, .896), (1.678, .333, .898), (1.856, .339, .899)],
    pillar=[(2.346, 1.260, .612), (2.524, 1.215, .623), (2.657, 1.177, .627), (2.835, 1.128, .632), (3.013, 1.074, .635), (3.130, 1.038, .639)]),
    ring=dict(
    under_lamp=[(-.819, .561, .514), (-.790, .567, .549), (-.754, .573, .601), (-.693, .582, .673), (-.642, .586, .731), (-.575, .591, .799), (-.518, .595, .838)],
    brow=[(-.850, .437, .460), (-.834, .443, .490), (-.813, .455, .522), (-.790, .469, .559), (-.750, .481, .621), (-.707, .491, .680), (-.657, .503, .741), (-.616, .512, .784), (-.576, .516, .823), (-.524, .516, .856), (-.454, .514, .887), (-.410, .505, .907)],
    sill_edge=[(.62, .199, .893), (.70, .201, .894), (1.10, .210, .897), (1.50, .220, .902), (1.90, .226, .905), (2.10, .228, .902), (2.20, .228, .903)],
    chin=[(-.841, .203, .555), (-.776, .212, .659), (-.713, .209, .728), (-.672, .213, .773), (-.636, .216, .807)],
    lip=[(3.582, .990, .480), (3.616, 1.007, .330), (3.638, 1.013, .170), (3.645, 1.015, .001)],
    lid_upper=[(3.630, .897, .448), (3.658, .889, .354), (3.677, .884, .258), (3.687, .886, .164), (3.698, .885, .001)],
    lid_middle=[(3.643, .823, .253), (3.650, .825, .160), (3.658, .827, .001)],
    lid_lower=[(3.664, .685, .402), (3.678, .680, .296), (3.689, .679, .183), (3.692, .680, .107), (3.698, .678, .001)],
    bumper=[(3.365, .811, .826), (3.386, .752, .828), (3.409, .697, .825), (3.442, .655, .815), (3.495, .631, .793), (3.573, .610, .739), (3.635, .594, .682), (3.665, .595, .624), (3.698, .596, .551), (3.727, .595, .456), (3.755, .596, .289), (3.764, .598, .171), (3.768, .601, .071), (3.771, .602, .003)],
    bumper_low=[(3.188, .399, .904), (3.354, .420, .853), (3.540, .444, .795), (3.593, .466, .764)],
    rear_low=[(3.673, .478, .660), (3.713, .474, .580), (3.739, .476, .500), (3.755, .482, .420), (3.772, .490, .300), (3.785, .492, .150), (3.790, .492, .003)]))
ROWS = dict(rear_low=(-.021, .021),  # over the diffuser the bumper turns under, slowly
            sill_edge=(-.002, .012))  # the lip at the foot of the sill
FLARE = dict(F=.418, R=.427)  # where the lip round each wheel opening falls off to the side


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}; row = np.arange(b.P.shape[1])
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (row > S.row(6.5))); flank = View(K, b, X, Y, lambda P: row[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.30); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.15); on_b, on_r = (lambda q: b.uv(dense(q, .012))), (lambda q: r.uv(dense(q)))
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]; closed = lambda *q: Polygon(np.vstack(q)).buffer(0); at = lambda *q: np.array(q, float)
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, rear window, lid
    side, door_up, rear = flank(curve(HOOD_SIDE, 90)), flank(dense([p for p in DOOR_FRONT if p[1] > .829])), on_b(HOOD_REAR); screen, screen_top = on_b(SCREEN_SIDE), top(curve(SCREEN_TOP)); roof_side, roof_end, strip_end = (top(curve(q)) for q in (ROOF_SIDE, ROOF_END, STRIP_END)); back_side, back_end, lid_side = on_b(BACK_SIDE), on_b(BACK_END), top(curve(LID_SIDE))
    B['hood'] = biggest(DB & closed(at([-3, side[0, 1]]), side, door_up, rear, at(rear[-1] + [0, .4], [-3, 2])))
    foot = rear[np.linalg.norm(b.at(rear)[0] - SCREEN_SIDE[0], axis=1).argmin():]; zone = biggest(DB & closed(foot[::-1], screen, screen_top[-2::-1], at(screen_top[0] + [0, .4], foot[-1] + [0, .4]))) - B['hood']; B['cowl'] = biggest(zone & LineString(np.vstack([foot, foot[-1:] + [0, .4]])).buffer(COWL)); B['shield'] = rounded(b, biggest(zone - B['cowl']), .014)
    B['roof'] = biggest(DB & side_of(screen_top, behind) & side_of(roof_end, ahead) & side_of(roof_side, up)); B['strip'] = biggest(DB & side_of(roof_end, behind) & side_of(strip_end, ahead) & side_of(back_side, up))
    B['back'] = rounded(b, biggest(DB & side_of(strip_end, behind) & side_of(back_side, up) & side_of(back_end, ahead)), .016); B['lid'] = biggest(DB & side_of(back_end, behind) & side_of(lid_side, up) - B['back'])
    # ---- the side: windows, door, sill, wheels
    w = [curve(WINDOW[:7], 60), WINDOW[7:10], curve([*WINDOW[10:], WINDOW[0]], 160)[:-1]]; B['dlo'] = soft(Polygon(flank(np.vstack(w))).buffer(0), .003); inner = B['dlo'].buffer(-TRIM); clear = inner.buffer(-SEAL); low = B['dlo'] & LineString(flank(w[0])).buffer(TRIM * 1.03)
    sail, post = flank(curve(SAIL)), flank(curve(POST)); end = flank(np.array([(1.874, .90), (1.8745, .9800), (1.853, .9822), *[(x + .009, y) for x, y in curve(POST) if y > .99]])); left = closed(end, at([0, end[-1, 1]], [0, end[0, 1]]))
    B['pane_F'], B['pane_Q'] = biggest(clear & side_of(sail, behind) & side_of(post, ahead)), biggest(clear & side_of(post + [.024, 0], behind))
    lower = closed(flank(dense(DOOR_FRONT)), flank(dense([(.70, .937), (1.86, .972)])), flank(dense(DOOR_REAR)), flank(dense(DOOR_FOOT))) - B['dlo']; B['door'] = biggest(soft(biggest((lower | (B['dlo'] & left & (inner | low))).buffer(1e-4) & DB), .003)); B['trim_F'] = B['door'] & low & B['dlo']; B['trim_Q'] = biggest(B['dlo'] - inner - B['door']); B['rear_glass'] = biggest(inner - B['door'])
    B['inlay'] = biggest(soft(Polygon(flank(dense([*INLAY, INLAY[0]])[:-1])).buffer(0), .004) & DB); vent = soft(Polygon(flank(dense([*VENT, VENT[0]])[:-1])).buffer(0), .003); B['vent_door'], B['vent'] = biggest(vent & B['door']), biggest(vent - B['door'])
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.5], q[:1] + [0, -.5]])).buffer(0))(view(np.stack([ROUND[h][0] + ARCH * np.cos(turn), ROUND[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {'F': np.vstack([P0, curve(np.vstack([P0, SEAM['F']]))[1:]]), 'R': np.vstack([P1, curve(np.vstack([P1, SEAM['R']]))[1:]])}; ends = {}; k7 = S.row(7)
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, k7]; q = flank(seam[h][1:]); ends[h] = closed(c, q, at(q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]))
    edges = {'top F': (b.U[0, k7:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, k7:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, k7 if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; B['body'], B['wheels'] = body, wheels
    fend = flank(dense([p for p in DOOR_FRONT if p[1] < .84])); B['fender'] = biggest((body & side_of(fend, ahead, .3)) - unary_union([B[k] for k in ('hood', 'inlay', 'vent')])); joint = flank(np.vstack([[(.20, .253), (.605, .257)], DOOR_FOOT[-2::-1], DOOR_REAR[-2:7:-1], curve(SILL)]))
    B['sill'] = biggest((body & side_of(joint, down, .3)) - B['inlay'] - B['fender'] - B['door']); B['side'] = biggest(body - unary_union([B[k] for k in ('hood', 'cowl', 'shield', 'roof', 'strip', 'back', 'lid', 'dlo', 'door', 'vent', 'inlay', 'sill', 'fender')]))
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = closed(c, q, at(q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]))
    holes = unary_union([hole(flank_r, h) for h in 'FR']); nose, tail = R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); poly = lambda u, by=0.: soft(Polygon(u).buffer(0), by); see = lambda view, q: view(dense([*q, q[0]])[:-1]); lay = lambda q: on_r([*q, q[0]])[:-1]
    R['grille'] = biggest(soft(Polygon(mirrored(front, r, dense(GRILLE))).buffer(0), .005) & nose)
    R['head'] = biggest(poly(lay(HEAD), .003) & nose - R['grille']); R['gill'] = biggest(poly(lay(GILL), .001).buffer(.0015) & nose - R['head']); R['corner'] = biggest(poly(lay(CORNER), .006) & nose); R['slit'] = biggest(poly(lay(SLIT), .002) & nose - R['corner'].buffer(.004)); R['net'] = biggest(poly(see(front, NET), .008) & R['corner'].buffer(-.004))
    u = front(dense(MOUTH)); R['mouth'] = biggest(closed(u, at([u[-1, 0], -2], [-.1, -2], [-.1, u[0, 1]])) & nose - R['grille'] - R['corner'] - R['slit']); q = flank_r(dense(FENDER)); R['fender'] = biggest(closed(q, at(q[-1] + [1, 0], [q[-1, 0] + 1, 2], [q[0, 0], 2])) & nose - R['head'] - R['gill'] - R['corner'])
    R['front'] = biggest(nose - unary_union([R[k] for k in ('grille', 'head', 'gill', 'corner', 'slit', 'mouth', 'fender')]))
    for k, q in enumerate(BAND): R[f'band{k}'] = biggest(poly(see(front, q)) & nose)
    room = R['head'].buffer(-.0045, join_style='mitre'); strip = lambda view, q, w, by: biggest(LineString(view(dense(q))).buffer(w / 2, cap_style='flat', join_style='mitre') & by)
    R['line_F'] = strip(front, DAY, .0115, room); R['day'], R['drop_F'] = (biggest(strip(front, q, w, room) - R['line_F'].buffer(.0004)) for q, w in ((DROP[0], .0150), (DROP[1], .0130))); lit = R['line_F'] | R['day'] | R['drop_F']; R['turn_F'] = biggest(strip(front, WINK, .0095, room) - lit.buffer(.0006)); R['foot_F'] = biggest(strip(front, FOOT, .0140, room) - lit.buffer(.0025))
    R['brow_F'] = biggest(room & side_of(front(dense(DAY)), up, .3) - lit.buffer(.0012) - R['turn_F'].buffer(.0012))
    lamp = biggest(poly(lay(TAIL), .003) & tail); v = back(dense(VANE)); R['vane'] = biggest(lamp & side_of(v, ahead)); edge = LineString(side_of(lid_side, up).exterior.coords) & LineString(b.U[-1, k7:]); edge = b.at(np.array([biggest_point(edge)]))[0][0]; low_ = back(dense(LID_REAR)); g = np.vstack([r.uv(edge[None]) + (low_[0] - r.uv(edge[None])) * np.linspace(0, 1, 12)[:-1, None], low_]); lid = tail & closed(g[:1] + [0, .4], g, g[-1:] + [.4, 0], at([g[-1, 0] + .4, g[0, 1] + .4])); R['lidpart'] = lid
    R['tail_lid'] = biggest(lamp & lid); R['tail'] = biggest(lamp - lid - R['vane']); R['lid'] = biggest(lid - lamp); body_ = tail - lid - lamp; q = flank_r(dense(BUMPER)); over = side_of(np.vstack([back(np.array([(.80, .83), (.62, .84)]))]), up, .5); R['quarter'] = biggest(body_ & (closed(q, at([q[-1, 0], 2], [q[0, 0] - 1, 2], [q[0, 0] - 1, q[0, 1]])) | over)); bumper = body_ - R['quarter']
    inset = poly(back_closed(back, r, INSET), .001); R['inset'] = biggest(inset & bumper); a = back(dense([*APRON[::-1], (.818, .3225), (.812, .310), (.732, .310), (.735, .262), (.737, .12)])); R['apron'] = biggest(closed(a, at([a[-1, 0], -2], [r.U[-1, 0, 0] + .2, -2], [r.U[-1, 0, 0] + .2, a[0, 1]])) & bumper - R['inset']); R['mark'] = biggest(poly(see(back, MARK), 0) & R['inset'].buffer(-.0015)); R['rear'] = biggest(bumper - R['inset'] - R['apron'])
    for on, A in (('tail', RED), ('tail', AMBER), ('tail', STOP)):
        for k, q in A.items(): h = 'tail_lid' if k.endswith('_in') else 'tail'; R[k] = biggest(poly(see(back, q), .0015) & R[h].buffer(-.003))
    for a_, b_ in (('stop_out', 'red_out'), ('stop_in', 'red_in'), ('turn_out', 'stop_out'), ('turn_in', 'stop_in')): R[a_] = biggest(R[a_] - R[b_].buffer(.0015 if a_[0] == 's' else .003))
    R['stop'] = (B['strip'] | translate(B['strip'], 0, .02)).buffer(-.011) & side_of(top(np.array([(2.50, .30), (2.70, .30)])), up)
    R['backing'] = biggest(poly(see(back, BACKING), .0015) & R['tail_lid'].buffer(-.003) - R['turn_in'].buffer(.002)); F = {}
    for c in (b, r): F[c.name] = folds(c, FOLDS[c.name], ROWS)
    return B, R, edges, F


def biggest_point(g): p = [q for q in getattr(g, 'geoms', [g])]; return p[0].coords[0]


def back_closed(view, c, q):
    """an outline (z, y) that touches the middle of the back twice, closed on the paper behind the middle"""
    i = [k for k, p in enumerate(q) if p[0] < .003]; a, b = i[0], i[1]; one, two = view(dense(q[:a + 1])), view(dense(q[b:])); far = c.U[-1, 0, 0] + .1; return np.vstack([one, [[far, one[-1, 1]], [far, two[0, 1]]], two])


METAL = dict(body=['hood', 'fender', 'roof', 'lid', 'door', 'side', 'sill'], ring=['front', 'fender', 'lid', 'quarter', 'rear'])


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0031, bend=.108, turn=.13, rows='all', cells=(.052, .042)), dict(step=.8, fine=.005, sag=.012, bend=.30, turn=.36, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]
FEW = ('hood_outer', 'shoulder', 'bumper', 'lid_upper', 'door_upper')  # the folds that are still followed on the second level


def lines_of(S, F, rows):
    """lines the points of the sheets follow, so that the sharp lines and the small forms keep their shape"""
    if not rows: return dict(body=[], ring=[])
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); many = rows == 'all'; out = dict(body=[], ring=[])
    for name, L in F.items():
        taken = Polygon()
        for k, f in L.items():
            if not many and k not in FEW: continue
            for l in f.sides if many else (f.sides[0], f.sides[-1]):  # where two folds run side by side one row between them is enough
                for g in (lambda g: getattr(g, 'geoms', [g]))(l - taken):
                    if g.length > .05: out[name].append((np.array(g.coords), .130 if many else .42))
            taken = taken | unary_union(f.sides).buffer(.0065)
    for h in 'FR':
        for k in ((FLARE[h] - .012, FLARE[h] + .014) if many else (FLARE[h] + .004,)): t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([ROUND[h][0] + k * np.cos(t), ROUND[h][1] + k * np.sin(t)], 1); gap = .085 if many else .32; out['body'].append((flank(q), gap)); out['ring'].append((flank_r(q), gap))
    if many:
        for k in (1.02, .70, .40): t = np.linspace(0, 2 * np.pi, 41); u, v = .078 * k * np.cos(t), .056 * k * np.sin(t); out['body'].append((flank(np.stack([GRIP[0] + u, GRIP[1] + v + u * GRIP[2]], 1)), .048 if k > .5 else .07))
    return out


def wider(g, by):
    """a little larger all round, without new points: what lies behind an opening reaches past its edge"""
    return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def across(K, g, by):
    """the strip along the middle of the car as long as the opening g there: the frame round it and the glass in it have other points on that line, and slivers would be left between them"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < 1e-6]; return substring(m, min(at), max(at)).buffer(by, cap_style='flat') if at else Polygon()


def calmed(p):
    """the foot of the sill: a hand's breadth under the black band, with a lip and a hollow of a few millimetres in it. As it is it would mirror sky and ground in turn, in teeth from point to point; here it turns once, evenly, from the ground outwards"""
    P, N = p['P'], p['N']; e = np.array(FOLDS['ring']['sill_edge']); up = P[:, 1] - np.interp(P[:, 0], e[:, 0], e[:, 1]); a = np.radians(np.interp(up, [-.012, .006, .018], [-48, -20, 4])); w = smooth((P[:, 0] - .62) / .05) * smooth((2.30 - P[:, 0]) / .12) * (up < .056); w = np.asarray(w)[:, None]
    return dict(p, N=unit(N * (1 - w) + np.stack([0 * a, np.sin(a), np.cos(a)], 1) * w))


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges, F = drawn; S.body.relief = S.ring.relief = RELIEF if level == 0 else (); K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, F, V['rows']); whole, near = level == 2, level == 0
    marks = {n: [LineString(q) for q, _ in L if len(q) > 1] for n, L in K.features.items()}; rough = dict(void=8, dark=8, marker=2, glass=1.6, trim=2.5, gloss=2.5, housing=4); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

    def cut(role, chart, g, name, depth=0., seam=None, size=None, piece=None, own=0., plain=False):
        """own: this outline belongs to the part alone: it is thinned here. plain: a part nobody looks at closely: no points of its own but on the folds"""
        if g.is_empty: return
        old, n = (K.sag, K.bend, K.turn, K.edge_sag), len(K.parts); K.edge_sag *= 3 if own and role in ('void', 'dark', 'housing', 'trim') else 1; K.sag, K.bend, K.turn = old[0] * rough.get(role, 1), V['bend'] * (.62 if near and name == 'front' else 1) if role == 'paint' else np.inf, None if own else K.turn; g = g.simplify(own) if own else g; lines = K.features.get(chart)
        if plain: K.bend, K.sag = .45, K.sag * 2; K.features[chart] = [q for q in lines if not isinstance(q[1], str)]
        K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name=name, follow=role == 'paint', **(dict(seam=seam) if seam is not None else {}), **(dict(size=size) if size else {})); K.sag, K.bend, K.turn, K.edge_sag = old; K.features[chart] = lines
        if piece: K.parts[n:] = [dict(p, piece=piece) for p in K.parts[n:]]

    def wall(role, chart, g, floor, name, piece=None, top=0., stands=False):
        """the sides of a hollow, seen from inside it; stands: the sides of something that stands in a hollow, seen from outside it"""
        n, old, dull = len(K.parts), (K.turn, K.edge_sag), role in ('void', 'dark', 'trim', 'silver'); K.turn, K.edge_sag = None if dull else K.turn, K.edge_sag * (1 + dull); K.wall(role, chart, g, top, floor, name); K.turn, K.edge_sag = old; K.parts[n:] = [dict(p, **(dict(N=-p['N'], F=p['F'][:, ::-1]) if stands else {}), **(dict(piece=piece) if piece else {})) for p in K.parts[n:]]

    # ---- the regions that lie in the skin itself, with points they agree on
    ring_nose, ring_tail = ('head', 'gill', 'grille', 'corner', 'slit', 'mouth', 'fender', 'front'), ('tail', 'tail_lid', 'vane', 'inset', 'apron', 'lid', 'quarter', 'rear')
    of_body = dict(trim_F=B['trim_F'], door_glass=B['dlo'] & B['door'], trim_Q=B['trim_Q'], rear_glass=B['rear_glass'], back=B['back'], strip=B['strip'], shield=B['shield'], vent_door=B['vent_door'], vent=B['vent'], door=B['door'], inlay=B['inlay'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], sill=B['sill'], side=B['side'])
    if whole: of_body = {k: v for k, v in of_body.items() if k not in ('trim_F', 'door_glass', 'trim_Q', 'rear_glass', 'vent_door', 'vent', 'strip')} | dict(dlo=B['dlo'], back=biggest(unary_union([B['back'], B['strip']]).buffer(.0002).buffer(-.0002))); of_body = dict(dlo=of_body.pop('dlo'), **of_body)
    flat = dict(body=tiled(B['body'], of_body), ring=tiled(R['nose'], {k: R[k] for k in ring_nose if not (whole and k == 'slit')}) | tiled(R['tail_whole'], {k: R[k] for k in ring_tail})); lines = {}; flat['ring'] = {k: v for k, v in flat['ring'].items()}
    grid = {}
    if V.get('cells'):
        for c in (S.body, S.ring): grid[c.name] = cells(c, [flat[c.name][n] for n in METAL[c.name]], V['cells'][c is S.ring], V['sag']); K.features[c.name] += [(q, 'cells') for q in grid[c.name]]
    charts, borders = (S.body, S.ring), {}; ends = [np.array([p for q in chains(flat[c.name], [LineString(pair[i]) for pair in edges.values()]) for p in (q[0], q[-1])]) for i, c in enumerate(charts)]
    for n, pair in edges.items():  # what both charts keep of a line between them: its own bends and every point where another line ends on it or a fold crosses it, on either side
        P = S.body.at(pair[0])[0]; far = np.arange(len(P)); at = np.unique(np.concatenate([along(pair[i], np.vstack([ends[i], crossings(LineString(pair[i]), marks[c.name])])) for i, c in enumerate(charts)]).round(4)); at = at[np.r_[True, np.diff(at) > .02]] if len(at) else at
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; where = lambda t: np.interp(t, far, length); bends = [k for k in picked(np.hstack([P, *pair]), V['fine'] * 1.5) if not len(at) or np.abs(where(at) - where(k)).min() > .004]; t = np.sort(np.r_[at, bends])
        put = lambda t: [np.stack([np.interp(t, far, q[:, k]) for k in (0, 1)], 1) for q in pair]; K.sag, inner = K.edge_sag, K.sag
        for _ in range(4):  # divided here for both, as finely as the more curved of the two charts asks, so that neither divides it alone later
            Q = put(t); many = np.max([K.divide(c, q[:-1], q[1:]) for c, q in zip(charts, Q)], 0); L = where(t)
            if many.max() < 2: break
            t = np.unique(np.concatenate([np.interp(np.linspace(a, b, m + 1), length, far) for a, b, m in zip(L[:-1], L[1:], many)]).round(6))
        K.sag = inner; borders[n] = put(t)
    for i, c in enumerate(charts): lines[c.name] = [(n, LineString(pair[i]), list(borders[n][i])) for n, pair in edges.items()]; flat[c.name] = agreed(c, flat[c.name], [Kept(e, k) for _, e, k in lines[c.name]], middle[c.name], V['fine'], marks[c.name])
    b, r = flat['body'], flat['ring']; called = dict(sill='side', quarter='side', door='doorF'); nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (ring_nose, ring_tail))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, METAL['body']), 'side'); cut('paint', 'ring', group(r, ['front', 'fender']), 'front'); cut('paint', 'ring', group(r, ['lid', 'quarter', 'rear']), 'rear')
    else:
        for chart, A in flat.items():
            names = METAL[chart]; seams = [A[m].boundary & A[n].boundary for i, m in enumerate(names) for n in names[i + 1:]]
            seams += [LineString(k) for n, e, k in lines[chart] if n == 'top F']  # of the lines between the charts only the edge of the hood is a gap
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            for n in names:
                many = len(K.parts); cut('paint', chart, A[n], called.get(n, n), seam=seams, plain=n == 'sill')
                if n == 'sill': K.parts[many:] = [calmed(p) for p in K.parts[many:]]
    # ---- glass and what frames it
    thin = V['fine']
    if whole: cut('glass', 'body', b['dlo'], 'side'); cut('glass', 'body', b['shield'], 'shield'); cut('glass', 'body', b['back'], 'back')
    else:
        for n, g, p in (('doorF', b['door_glass'], B['pane_F']), ('side', b['rear_glass'], B['pane_Q'])): p = biggest(p.simplify(thin * 2) & g); rubber = (p.buffer(SEAL, join_style='mitre') & g).simplify(thin * 2); cut('gloss', 'body', g - rubber, n); cut('seal', 'body', rubber - p, n); cut('glass', 'body', p, n, .005 * near); [wall('seal', 'body', p, .036, n) for _ in (1,) if near]
        cut('satin', 'body', b['trim_F'], 'doorF'); cut('satin', 'body', b['trim_Q'], 'side')
        for n, by in (('shield', .034), ('back', .036)): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B[n], by).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), n); cut('glass', 'body', clear, n); wall('gloss', 'body', clear, .042, n)
        stop = biggest(R['stop'] & b['strip']).simplify(thin); cut('gloss', 'body', b['strip'] - stop, 'roof'); cut('light_stop', 'body', stop, 'roof', piece='lamp'); cut('gloss', 'body', b['vent'], 'fender'); cut('gloss', 'body', b['vent_door'], 'doorF')
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near, own=.0025 * near); cut('gloss', 'body', b['inlay'], 'side'); cut('void', 'ring', r['apron'], 'rear', (.035, .006, 0.)[level], own=.007 * near); cut('gloss', 'ring', r['inset'] if whole else r['inset'] - R['mark'].simplify(thin), 'rear')
    if near: wall('trim', 'body', b['cowl'].simplify(.002), .010, 'cowl'); wall('void', 'ring', r['apron'].simplify(.005), .035, 'rear')
    if not whole: cut('marker', 'ring', R['mark'].simplify(thin) & r['inset'], 'rear', size=.010)
    # ---- the openings in front and the lamps. Near by they are hollow; from afar their floors lie in the skin itself, on the same outlines, so that no gap is left round them, and what is in them lies `out` metres before it
    out = (0, .003, .006)[level]; net = R['net'].simplify(thin)
    if near:
        for k, deep, own in (('grille', .060, .008), ('slit', .030, .003), ('mouth', .032, .009), ('gill', .014, .003)): cut('void', 'ring', wider(r[k], .008) & nose_, 'front', deep, own=own); wall('gloss' if k == 'slit' else 'void', 'ring', r[k].simplify(own * 1.5), deep, 'front')
        cut('gloss', 'ring', r['corner'] - net, 'front', .046); wall('void', 'ring', r['corner'], .046, 'front'); cut('void', 'ring', wider(net, .006), 'front', .062, own=.005); wall('void', 'ring', net.simplify(.004), .062, 'front', top=.046)
        cut('housing', 'ring', wider(r['head'], .004) & nose_, 'front', .046, piece='lamp', own=.004); wall('dark', 'ring', r['head'].simplify(.002), .046, 'front', 'lamp')
    else:
        for k in ('grille', 'slit', 'mouth', 'gill'):
            if k in r: cut('void', 'ring', r[k], 'front')
        cut('gloss', 'ring', r['corner'] if whole else r['corner'] - net, 'front'); cut('housing', 'ring', r['head'], 'front', piece='lamp')
        if not whole: cut('void', 'ring', net, 'front')
    if not whole: K.cover('ring', r['head'].simplify(thin), 'front', *((.0012, .0045) if near else (-.006, 0)))  # the clear cover: with the skin; from afar before all that lies in the lamp
    for h, name, pieces in (('tail', 'side', [('light_tail', 'red_out'), ('light_rear_L', 'turn_out'), ('light_brake', 'stop_out')]), ('tail_lid', 'lid', [('light_tail', 'red_in'), ('light_rear_L', 'turn_in'), ('light_brake', 'stop_in'), ('light_reverse', 'backing')])):  # all of it is one smooth cover: what is lit lies in it
        if whole: cut('marker', 'ring', r[h], name, piece='lamp'); [cut(role, 'ring', R[k], name, -out, piece='lamp', own=.004) for role, k in pieces[:2]]; continue
        G = [(role, biggest(R[k].simplify(thin) & r[h])) for role, k in pieces]; cut('marker', 'ring', r[h] - unary_union([g for _, g in G]), name, piece='lamp'); [cut(role, 'ring', g, name, piece='lamp') for role, g in G]
    cut('gloss', 'ring', r['vane'], 'side', piece='lamp')
    for role, k, at in [('light_drl', 'day', .010), ('light_drl', 'drop_F', .010), ('light_line_L', 'line_F', .010), ('light_front_L', 'turn_F', .010)] + ([] if whole else [('satin', 'foot_F', .012), ('satin', 'brow_F', .013)]):
        cut(role, 'ring', R[k], 'front', at if near else -out, piece='lamp', own=thin * (.6 if near else 1), size=.010 if role in ('light_drl', 'light_line_L') else None)
        if near and k != 'brow_F' and k != 'turn_F': wall('silver', 'ring', R[k].simplify(thin * .6), at + .012, 'front', 'lamp', top=at, stands=True)
    if whole: [cut('satin', 'ring', R[k], 'front', -.02, own=.004) for k in ('band0', 'band1')]
    for p in K.parts:  # what reaches the middle of the car ends there exactly, square to it: a hair more or less shows as a line down the glass and the paint
        on = np.abs(p['P'][:, 2]) < 4e-4
        if on.any(): p['P'], p['N'] = p['P'].copy(), p['N'].copy(); p['P'][on, 2] = 0; p['N'][on, 2] = 0; p['N'][on] = unit(p['N'][on] + 1e-12)
    return K


if __name__ == '__main__':  # python panels.py <picture.png>: the regions as a drawing, to see that they fit together
    import sys
    import shape
    from PIL import Image, ImageDraw
    S = shape.surface(); S.body.relief = S.ring.relief = RELIEF; print(S.look()); B, R, _, F = outlines(S); im = Image.new('RGB', (2300, 1900), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4)
    for A, oy, ox, k, c in ((B, 900, 420, 440, 'body'), (R, 1560, 20, 383, 'ring')):
        for n, g in A.items():
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'lidpart', 'dlo'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k, oy - q.y * k), n, fill='black')
        for n, f in F[c].items(): print('fold', n, round(f.line.length, 2), 'm', round(f.turn, 1), 'deg', f.at); [d.line([(ox + x * k, oy - y * k) for x, y in l.coords], fill=(220, 0, 0)) for l in f.sides]
        for n, g in A.items(): print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
