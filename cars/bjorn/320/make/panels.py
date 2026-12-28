"""Which line on the skin bounds which panel, and the sheets cut along them for each level (made/sheet.py).

Every outline is drawn once, as places seen from above (x, z), from the side (x, y), from in front (z, y) or in space (x, y, z), and laid on the two charts of the skin.
All levels are cut along these same outlines; a coarser one only takes fewer points on them. To alter the car by hand move these places: each line says what it is."""
import numpy as np
from shape import COLUMNS, HUB, STATIONS, SIDE  # noqa: F401  first: it knows where made/ is
import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union
from sheet import Sheets, even, soft
from surface import smooth, unit
from cut import GRID, Cut, Kept, View, X, Y, Z, agreed, along, biggest, cells, chains, curve, mirrored, picked, ring, side_of, straight, tiled

ARCH = .378  # radius of the openings for the wheels
SEAL = .012  # how broad the dull black rubber is between the glass of a side window and the bright black frame round it
GRIP = {'F': (1.577, .856, .055), 'R': (2.530, .904, .060)}  # the handles: x, y, how they lean


# ---- small forms the cage is too coarse for: how far the skin stands out (made/surface.py relief)
def flare(P, N):
    """a lip round each wheel opening"""
    out = np.zeros(P.shape[:-1])
    for h, much in (('F', .0040), ('R', .0040)):
        d = P[..., :2] - HUB[h]; far = np.hypot(d[..., 0], d[..., 1]) - ARCH
        out += much * smooth((.046 - far) / .020) * smooth((far + .08) / .02) * smooth((P[..., 1] - .235) / .10)
    return out * smooth((P[..., 2] - .60) / .12)


def bowls(P, N):
    """what the hand goes into behind the handles"""
    out = np.zeros(P.shape[:-1])
    for x, y, lean in GRIP.values(): u, v = P[..., 0] - x, P[..., 1] - y - (P[..., 0] - x) * lean; out -= .017 * smooth((1 - np.sqrt((u / .096) ** 2 + (v / .050) ** 2)) / .60)
    return out * smooth((P[..., 2] - .6) / .1)


LIP = np.array([(0, .736, -.757, .003), (.06, .739, -.755, .005), (.10, .743, -.752, .005), (.15, .749, -.746, 0), (.21, .754, -.738, -.007), (.24, .754, -.734, -.008), (.27, .751, -.730, -.005), (.30, .746, -.726, 0), (.33, .7375, -.722, .007), (.36, .7285, -.717, .012), (.39, .720, -.711, .012), (.42, .713, -.703, .006), (.45, .709, -.693, 0), (.60, .7216, -.6065, 0)]).T


def lip(P, N):
    """the front edge of the hood runs level over the grille: the cage has too few points there. LIP: across the car, height and place of the edge as the cage gives it, how far out it has to be"""
    z = np.abs(P[..., 2]); y, x, much = (np.interp(z, LIP[0], v) for v in LIP[1:]); return much * smooth(1 - np.hypot(P[..., 0] - x, P[..., 1] - y) / .10) * (P[..., 0] < -.5)


class Crease:
    """a fold of the metal along a line. Across the line the slope is given at a few distances (knots) and runs straight from one to the next, so a sheet with a row of points at every knot shows it without a dent (rows). line: places (u, v); axes: which coordinate of a place is u and which is v; the distance is v less the line; fade: how strong it is at a place"""
    def __init__(s, line, axes, knots, fade, turn=1):
        s.line, s.axes, s.turn, s.fade = np.array(line, float), axes, turn, fade; s.d, s.slope = np.array(knots, float).T; s.high = np.r_[0, np.cumsum((s.slope[1:] + s.slope[:-1]) / 2 * np.diff(s.d))]

    def __call__(s, P, N=None):
        u, v = (P[..., k] for k in s.axes); d = (v - np.interp(u, *s.line.T)) * s.turn; k = np.clip(np.searchsorted(s.d, d) - 1, 0, len(s.d) - 2); t = np.clip(d, s.d[0], s.d[-1]); g = np.interp(t, s.d, s.slope); return (s.high[k] + (s.slope[k] + g) / 2 * (t - s.d[k])) * s.fade(*(P[..., i] for i in range(3)))

    def rows(s, u0, u1, few=False, n=60):
        """the lines (u, v) on which a sheet needs points"""
        u = np.linspace(u0, u1, n); v = np.interp(u, *s.line.T); D = s.d if not few else [s.d[0], s.d[[1, -2]].mean(), s.d[-1]]; return [np.stack([u, v + d * s.turn], 1) for d in D]


def step(high, wide, r): return [(-r, 0), (r, high / wide), (wide - r, high / wide), (wide + r, 0)]  # up by `high` within `wide`, round over r at both ends
def crest(high, a, b, r): return [(-a - r, 0), (-a + r, high / a), (-r, high / a), (r, -high / b), (b - r, -high / b), (b + r, 0)]  # up within a, an edge, down within b


FOLD = Crease([(.46, .318), (1.0, .338), (1.5, .368), (2.0, .435), (2.36, .515)], (0, 1), step(-.011, .036, .007), lambda x, y, z: smooth((np.interp(x, [.46, 2.36], [.548, .745]) - y) / .19) * smooth((x - .44) / .30) * smooth((2.46 - x) / .30) * smooth((z - .6) / .1))  # the line low on the doors, rising to the rear wheel: over it the side sinks in
hood_ = lambda x, y, z: smooth((y - .70) / .04) * smooth((x + .765) / .07) * smooth((.545 - x) / .16)
BONNET = Crease([(-.735, .338), (-.50, .372), (-.20, .418), (.12, .462), (.52, .492)], (0, 2), step(.0075, .024, .005), hood_, -1), Crease([(-.62, .478), (-.44, .574), (-.19, .651), (.144, .705), (.50, .733)], (0, 2), step(.0035, .030, .008), lambda x, y, z: hood_(x, y, z) * smooth((x + .60) / .25), -1)  # the two lines on each half of the hood, from the grille and from the lamp to the windscreen: its middle lies higher
CHIN = Crease([(.205, .372), (.235, .405), (.258, .438), (.295, .470), (.345, .502), (.385, .520), (.425, .530), (.450, .530), (.474, .524)], (1, 2), step(-.011, .018, .005), lambda x, y, z: (x < -.36) * smooth((.52 - y) / .09) * smooth(1.6 - (np.interp(y, [.235, .295, .385, .474], [.405, .470, .520, .524]) - z) / .16) * smooth((y - .16) / .05), -1)  # the edge that frames the middle of the front bumper: inside it the panel lies deeper
BROW = Crease([(.49, .440), (.545, .464), (.615, .486), (.704, .513), (.781, .516), (.825, .492), (.88, .455)], (2, 1), crest(.009, .016, .070, .003), lambda x, y, z: (x < -.36) * smooth((z - .49) / .13) * smooth((.875 - z) / .09))  # over the opening at the corner of the front bumper
BRIDGE = Crease([(.452, .440), (.520, .492), (.580, .534), (.632, .580), (.66, .602)], (2, 1), step(.0055, .022, .008), lambda x, y, z: (x < -.36) * smooth(1 - (np.interp(z, [.452, .520, .580, .632, .66], [.440, .492, .534, .580, .602]) - y) / .13) * smooth((z - .47) / .09) * smooth((.665 - z) / .06), -1)  # from the notch in the lamp down to the middle opening
SLOT = [(3.722, .509, .752), (3.690, .450, .773), (3.657, .392, .789), (3.632, .345, .798)]  # the upright slot at the end of the field in the rear bumper (x, y, z)
_slot = np.array(SLOT)[::-1]
SHELF = Crease([(.25, .478), (.377, .489), (.48, .505), (.60, .516), (.76, .515)], (2, 1), step(-.015, .014, .003), lambda x, y, z: (x > 3.3) * smooth((np.interp(y, _slot[:, 1], _slot[:, 2]) - z) / .016) * smooth((z - .26) / .16) * smooth((y - .16) / .2), -1)  # across the rear bumper: under it a field lies deeper, out to the slot
NICHE = Crease([(.66, .415), (.744, .397), (.775, .380), (.82, .343), (.887, .330)], (1, 2), step(-.016, .024, .005), lambda x, y, z: (x > 3.3) * smooth((.896 - y) / .020) * smooth((y - .67) / .09), -1)  # the field round the number plate: its side (y, z)
CREASES = [(FOLD, 'flank', .62, 2.30, .20), (BONNET[0], 'top', -.70, .45, .12), (BONNET[1], 'top', -.58, .45, .12), (CHIN, 'front', .215, .47, .055), (BROW, 'front', .48, .872, .042), (BRIDGE, 'front', .49, .645, .055), (SHELF, 'back', .27, .75, .08), (NICHE, 'back', .69, .885, .06)]  # where each is seen from, from where to where it needs rows of points, and how far apart they lie
RELIEF = (flare, bowls, lip, *(c[0] for c in CREASES))

# ---- the outlines
KIDNEY = [(.0010, .716), (.040, .733), (.070, .741), (.100, .7455), (.130, .748), (.162, .7495), (.193, .750), (.225, .749), (.257, .747), (.291, .7435), (.325, .738), (.350, .731), (.372, .7225), (.396, .711), (.418, .699), (.433, .689), (.439, .678), (.438, .662), (.431, .640), (.418, .612), (.396, .583), (.367, .558), (.344, .5455), (.310, .534), (.278, .528), (.246, .525), (.197, .5215), (.134, .5195), (.100, .5205), (.076, .5235), (.053, .529), (.036, .5385), (.022, .551), (.0115, .569), (.0055, .590), (.0025, .612), (.0010, .640), (.0010, .670), (.0010, .695)]  # one half of the grille, outside of its frame (z, y); its top follows the edge of the hood
LAMP_LOW = [(-.750, .580, .398), (-.738, .581, .426), (-.713, .584, .485), (-.663, .588, .579), (-.651, .594, .593), (-.633, .606, .609), (-.618, .6135, .628), (-.606, .6145, .644), (-.611, .593, .6555), (-.575, .595, .720), (-.548, .601, .760), (-.510, .611, .798), (-.465, .626, .828), (-.405, .643, .843), (-.346, .663, .850), (-.306, .692, .855), (-.270, .735, .857)]
DAY_IN = [(-.688, .637, .496), (-.693, .609, .505), (-.651, .611, .577), (-.634, .620, .594), (-.609, .640, .620), (-.616, .643, .609), (-.640, .626, .584), (-.650, .6245, .573), (-.682, .6235, .516), (-.681, .638, .510)]  # the lower lines of the day light: two flat hooks
DAY_OUT = [(-.572, .640, .667), (-.578, .611, .675), (-.533, .613, .738), (-.495, .621, .777), (-.440, .637, .812), (-.383, .660, .831), (-.352, .690, .838), (-.364, .691, .827), (-.396, .665, .817), (-.450, .643, .795), (-.503, .629, .764), (-.560, .6275, .690), (-.558, .640, .681)]
CUPS = dict(cup_in=[(.541, .692), (.546, .658), (.560, .645), (.598, .647), (.622, .664), (.640, .692)], cup_out=[(.692, .697), (.697, .661), (.712, .648), (.758, .649), (.784, .666), (.800, .698)])  # the bright cup under each of the two lamps, open at the top (z, y of its middle)
OVER = [(.462, .683), (.520, .690), (.600, .7005), (.700, .7125), (.775, .7165), (.806, .706), (.822, .688), (.88, .678)]  # above this line (z, y) the bright line that runs round the lamp inside its edge is the indicator: broad along the hood and round the outer end; below it is only a thin edge
CORNER = [(-.722, .296, .590), (-.707, .360, .618), (-.695, .425, .641), (-.670, .464, .672), (-.630, .476, .724), (-.585, .479, .775), (-.552, .474, .806), (-.535, .444, .819), (-.520, .360, .827), (-.512, .275, .829), (-.545, .250, .798), (-.605, .252, .742), (-.678, .274, .655)]  # the opening at the corner of the bumper
FOG = [(-.688, .391, .655), (-.583, .391, .785), (-.584, .368, .786), (-.688, .373, .656)]
NET = [(.002, .391), (.20, .391), (.37, .393), (.488, .393), (.480, .355), (.451, .303), (.418, .268), (.37, .250), (.30, .241), (.15, .235), (.002, .233)]  # the middle opening of the front bumper: a black net (z, y)
STRUT = [(.392, .400), (.331, .236)]
TAIL_OUT = [(3.380, .915, .782), (3.436, .934, .767), (3.475, .943, .761), (3.540, .945, .752), (3.578, .938, .732), (3.602, .926, .717), (3.68, .920, .650), (3.745, .915, .583), (3.790, .900, .450), (3.814, .884, .325), (3.812, .855, .328), (3.803, .800, .345), (3.798, .790, .365), (3.785, .787, .460), (3.757, .784, .555), (3.710, .780, .643), (3.600, .777, .742), (3.545, .786, .768), (3.518, .795, .776), (3.474, .840, .785), (3.413, .884, .787), (3.388, .906, .785)]
SEAM = {'F': [(-.262, .7235), (-.235, .7045), (-.200, .684), (-.164, .664), (-.10, .630)], 'R': [(3.398, .9065), (3.425, .887), (3.484, .843), (3.528, .797), (3.505, .770), (3.470, .738), (3.421, .707), (3.350, .681), (3.268, .659), (3.170, .637), (3.10, .620), (3.0, .598)]}  # where the bumpers end on the side (x, y); behind round the end of the lamp first
LID = [(3.66, 1.032, .600), (3.710, 1.012, .599), (3.728, .990, .594), (3.741, .945, .585), (3.748, .890, .575), (3.757, .800, .556), (3.766, .740, .540), (3.776, .698, .523), (3.790, .664, .503), (3.804, .647, .475), (3.820, .638, .43), (3.832, .634, .34), (3.838, .632, .20), (3.840, .632, .002)]  # the gap round the lid of the boot, from its edge down and across
RED_OUT = [(3.457, .937, .765), (3.505, .900, .762), (3.540, .860, .756), (3.572, .826, .745), (3.612, .813, .725), (3.700, .814, .650), (3.758, .813, .558), (3.763, .835, .560), (3.744, .841, .580), (3.662, .846, .685), (3.638, .861, .700), (3.612, .898, .712), (3.590, .930, .724), (3.530, .938, .754)]  # the light of the tail, bent round the corner of the car
RED_IN = [(3.768, .834, .530), (3.804, .824, .340), (3.802, .803, .350), (3.768, .812, .528)]
RED_LINE = [(3.560, .975, .735), (3.597, .930, .720), (3.618, .899, .708), (3.645, .864, .696), (3.668, .849, .681), (3.745, .845, .579), (3.764, .840, .558), (3.780, .837, .480), (3.806, .829, .335), (3.816, .826, .300)]  # above it the lamp is dark and clear, under it red
WINK = [(3.634, .913, .697), (3.741, .902, .586), (3.744, .859, .586), (3.676, .864, .669)]  # behind the clear part: the bar of the brake lamp, and on the lid two of the reversing light (their corners: over, over, below, below)
BACKING = [(3.787, .886, .474), (3.809, .876, .345), (3.805, .850, .358), (3.784, .858, .470)]
BARS = dict(wink=((0, .40),), backing=((0, .36), (.64, 1.)))
TURN_OUT = [(3.612, .801, .730), (3.703, .8015, .648), (3.758, .801, .557), (3.757, .7905, .556), (3.708, .788, .645), (3.604, .786, .738)]  # the indicator: a line along the foot of the lamp, under the light
TURN_IN = [(3.768, .7995, .530), (3.785, .799, .460), (3.799, .7985, .372), (3.798, .7945, .372), (3.785, .7915, .460), (3.768, .7895, .530)]
REFLECTOR = [(3.678, .656, .712), (3.746, .660, .615), (3.788, .658, .514), (3.803, .640, .496), (3.765, .637, .607), (3.718, .638, .686)]
APRON = [(3.630, .230, .780), (3.660, .255, .757), (3.690, .287, .738), (3.744, .347, .708), (3.800, .408, .655), (3.835, .435, .600), (3.868, .437, .520), (3.886, .428, .420), (3.891, .414, .365), (3.885, .385, .325), (3.877, .355, .288), (3.877, .345, .200), (3.877, .343, .002)]  # upper edge of the dark lower part


def outlines(S):
    """every region of the left half on its chart: B on the body, R on the band"""
    K = Sheets(S); b, r = S.body, S.ring; whole = lambda c: Polygon(np.vstack([c.U[:, 0], c.U[-1], c.U[::-1, -1], c.U[0, ::-1]])).buffer(0); DB, DR = whole(b), whole(r); B, R = {}, {}
    top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(6.5))); flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(3.2) + 0 * P[..., 0])
    flank_r = View(K, r, X, Y, lambda P: (P[..., 2] > .45)); front = View(K, r, Z, Y, lambda P: (P[..., 0] < -.30)); lay = lambda q: r.uv(np.array(q, float)); fine = lambda q, by=.006: lay(even3(q, by))
    up, down, ahead, behind = [0, 1], [0, -1], [-1, 0], [1, 0]
    def rounded(c, g, by): w, d = K.over(c, g); return biggest(soft(w, by) & d)
    # ---- on top: hood, cowl, windscreen, roof, rear window, lid
    hood_side = top(curve([(-.455, .748), (-.422, .767), (-.355, .776), (-.19, .784), (0, .787), (.20, .788), (.393, .785), (.476, .778), (.559, .766), (.642, .753), (.72, .735)])); hood_rear = top(curve([(.497, .002), (.505, .2), (.526, .389), (.559, .515), (.618, .632), (.690, .715), (.75, .76)]))
    low = top(curve([(.600, .002), (.607, .2), (.628, .389), (.660, .515), (.706, .620), (.775, .700)])); edge = top(curve([(.47, .770), (.62, .738), (.69, .718), (.745, .704), (.95, .664), (1.231, .592), (1.33, .573)]))
    high = top(curve([(1.262, .002), (1.255, .25), (1.232, .45), (1.195, .60)])); rail = top(curve([(1.16, .617), (1.231, .600), (1.44, .569), (1.70, .546), (2.0, .542), (2.34, .543), (2.55, .555), (2.78, .578)]))
    roof_end = top(curve([(2.762, .002), (2.757, .25), (2.738, .45), (2.700, .60)])); glass_side = top(curve([(2.62, .550), (2.75, .565), (2.892, .585), (3.063, .605), (3.235, .615), (3.36, .615)])); glass_end = top(curve([(3.425, .002), (3.41, .2), (3.375, .42), (3.332, .585), (3.312, .65)])); lid_side = top(curve([(3.27, .622), (3.345, .619), (3.531, .611), (3.66, .601), (3.72, .597)]))
    B['hood'] = biggest(DB & side_of(hood_side, up) & side_of(hood_rear, ahead)); B['cowl'] = biggest(DB & side_of(hood_rear, behind) & side_of(low, ahead) & side_of(edge, up, .1)); B['shield'] = rounded(b, biggest(DB & side_of(low, behind) & side_of(high, ahead) & side_of(edge, up, .1)), .018)
    B['roof'] = biggest(DB & side_of(high, behind) & side_of(roof_end, ahead) & side_of(rail, up)); B['back'] = rounded(b, biggest(DB & side_of(roof_end, behind) & side_of(glass_side, up) & side_of(glass_end, ahead)), .030); B['lid'] = biggest(DB & side_of(glass_end, behind) & side_of(lid_side, up))
    # ---- the side: windows, doors, sill, wheels
    window = np.vstack([curve([(.757, .928), (.90, .929), (1.009, .933), (1.351, .948), (1.693, .965), (2.036, .979), (2.378, .992), (2.638, .998), (2.80, 1.002)]), curve([(2.849, 1.008), (2.890, 1.028), (2.921, 1.060), (2.939, 1.095), (2.934, 1.124), (2.905, 1.158), (2.849, 1.199), (2.764, 1.241), (2.635, 1.289), (2.464, 1.330), (2.293, 1.354), (2.122, 1.369), (1.95, 1.373), (1.779, 1.369), (1.608, 1.356), (1.480, 1.337), (1.384, 1.313), (1.28, 1.270), (1.10, 1.166), (.95, 1.072), (.803, .975), (.765, .946)], 160)])
    B['dlo'] = soft(Polygon(flank(window)).buffer(0), .010); B['clear'] = B['dlo'].buffer(-.0245); line = lambda *q: flank(curve(q, 24))
    sail, post0, post1, bar0, bar1 = line((.925, .88), (.965, 1.12)), line((1.700, .94), (1.822, 1.38)), line((1.903, .94), (1.946, 1.39)), line((2.437, .95), (2.482, 1.33)), line((2.463, .95), (2.508, 1.33))
    B['pane_F'], B['pane_R'], B['pane_Q'] = (biggest(B['clear'] & side_of(p, behind) & side_of(q, ahead)) if q is not None else biggest(B['clear'] & side_of(p, behind)) for p, q in ((sail, post0), (post1, bar0), (bar1, None)))
    gap = flank(curve([(.684, .235), (.668, .32), (.657, .45), (.653, .642), (.661, .79), (.676, .855), (.709, .899), (.748, .930), (.79, .962)])); close = flank(curve([(1.747, .24), (1.740, .32), (1.735, .45), (1.738, .70), (1.752, .82), (1.775, .88), (1.796, .926), (1.822, 1.05), (1.852, 1.21), (1.882, 1.378), (1.89, 1.42)])); last = flank(curve([(2.20, .22), (2.262, .295), (2.345, .39), (2.485, .57), (2.635, .745), (2.745, .88), (2.835, 1.0), (2.885, 1.07)])); foot = flank(curve([(.50, .247), (.66, .252), (1.0, .260), (1.5, .272), (2.2, .292), (2.40, .299)]))
    sill_line = flank(curve([(.60, .955), (1.0, .955), (1.7, .985), (2.4, 1.012), (2.95, 1.022)])); lower = biggest(side_of(gap, behind) & side_of(last, ahead) & side_of(foot, up) - side_of(sill_line, up)); doors = soft(biggest((soft(lower, .022) | B['dlo'].buffer(.011)) & DB), .006); B['doorF'], B['doorR'] = biggest(doors & side_of(close, ahead)), biggest(doors & side_of(close, behind))
    turn = np.linspace(-.42, np.pi + .42, 90); hole = lambda view, h: (lambda q: Polygon(np.vstack([q, q[-1:] + [0, -.4], q[:1] + [0, -.4]])).buffer(0))(view(np.stack([HUB[h][0] + ARCH * np.cos(turn), HUB[h][1] + ARCH * np.sin(turn)], 1))); wheels = unary_union([hole(flank, h) for h in 'FR'])
    # where the bumpers end. The same line on both charts
    P0, P1 = b.at(b.U[[0, -1], S.row(7)])[0][:, :2]; seam = {'F': np.vstack([P0, curve(SEAM['F'])]), 'R': np.vstack([P1, curve(SEAM['R'][:4], 24), curve(SEAM['R'][3:], 40)[1:]])}; ends = {}; row = S.row(7)
    for h, s in (('F', -1), ('R', 1)): c = b.U[0 if s < 0 else -1, row]; q = flank(seam[h][1:]); ends[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -.8], [c[0] + s * 2, -2], [c[0] + s * 2, c[1]]]])).buffer(0)
    edges = {'top F': (b.U[0, row:], r.U[(COLUMNS - 1) * S.h::-1, -1]), 'top R': (b.U[-1, row:], r.U[(COLUMNS + STATIONS - 2) * S.h:, -1])}
    for h, i in (('F', 0), ('R', -1)): edges['seam ' + h] = tuple(np.vstack([c.U[i if c is b else (COLUMNS - 1 if h == 'F' else COLUMNS + STATIONS - 2) * S.h, row if c is b else -1], v(seam[h][1:])]) for c, v in ((b, flank), (r, flank_r)))
    body = DB - ends['F'] - ends['R'] - wheels; rest = lambda names: body - unary_union([B[k] for k in names]); bonnets = ('hood', 'cowl', 'shield', 'roof', 'back', 'lid')
    fend = np.vstack([gap[b.at(gap)[0][:, 1] < .895], top(curve([(.703, .790), (.700, .765), (.698, .735), (.690, .69)], 16))]); B['sill'] = biggest(rest(()) & side_of(foot, down)); B['fender'] = biggest(side_of(fend, ahead, .3) & rest(bonnets) - B['sill'])
    B['side'] = biggest(rest((*bonnets, 'doorF', 'doorR', 'fender', 'sill'))); B['body'] = body; B['wheels'] = wheels
    # ---- the band round the car
    cut = {}; corner = {'F': (COLUMNS - 1) * S.h, 'R': (COLUMNS + STATIONS - 2) * S.h}
    for h, s in (('F', 1), ('R', -1)): q = flank_r(seam[h][1:]); c = r.U[corner[h], -1]; cut[h] = Polygon(np.vstack([c, q, [q[-1] + [0, -1.2], [c[0] - s * 3, -1.8], [c[0] - s * 3, 1.5], [c[0], 1.5]]])).buffer(0)
    holes = unary_union([hole(flank_r, h) for h in 'FR']); R['nose'], R['tail_whole'] = biggest(DR & cut['F'] - holes), biggest(DR & cut['R'] - holes); nose_, tail_ = R['nose'], R['tail_whole']; shape_ = lambda q, n=160: Polygon(r.uv(ring(q, n))).buffer(0); poly = lambda q, by=0.: soft(Polygon(fine([*q, q[0]])[:-1]).buffer(0), by); below = lambda u: Polygon(np.vstack([u, u[-1:] + [0, -.4], u[:1] + [0, -.4]])).buffer(0)
    up_ = lambda q: [(z, y + .02 * float(smooth((y - .675) / .03) * (z > .03))) for z, y in q]; within = nose_.buffer(-.0035, join_style='mitre'); to_mid = np.sign(front(np.array([(.002, .65), (.10, .65)]))[:, 0] @ [1, -1]) * .0034; within = (within | translate(within, to_mid)) & nose_  # off the edge of the hood, but up to the middle of the car: there the two frames touch
    R['kidney'] = biggest(biggest(Polygon(front(ring(up_(KIDNEY), 200))).buffer(0) & within).buffer(-.014).buffer(.014, quad_segs=6)); bridge = Polygon(front(np.array([(.002, .722), (.030, .722), (.030, .566), (.002, .566)]))); R['grille'] = biggest(unary_union([R['kidney'], bridge.buffer(.002) & DR]))
    u = fine(LAMP_LOW); R['head'] = biggest(Polygon(np.vstack([u, u[-1:] + [.10, .4], u[:1] + [0, .4]])).buffer(0) & nose_ - R['grille'])
    R['corner_F'] = shape_(CORNER); R['net'] = biggest(soft(Polygon(mirrored(front, r, dense(NET))).buffer(0), .006) & nose_); R['strut'] = biggest(LineString(front(np.array(STRUT))).buffer(.013, cap_style='flat') & R['net'])
    R['fog'] = poly(FOG); R['net_F'] = biggest(R['corner_F'].buffer(-.012) & below(front(np.array([(.55, .352), (.70, .352), (.86, .352)])))); R['front'] = biggest(nose_ - unary_union([R[k] for k in ('grille', 'head', 'corner_F', 'net')]))
    for k, q in (('day_in', DAY_IN), ('day_out', DAY_OUT)): R[k] = biggest(poly(q).buffer(.0008, join_style='mitre') & R['head'].buffer(-.003))
    u = front(dense(OVER)); over = Polygon(np.vstack([u, u[-1:] + [.1, .4], u[:1] + [0, .4]])).buffer(0); inner = lambda by: R['head'].buffer(-by, join_style='mitre', mitre_limit=2); R['turn_F'] = biggest(inner(.006) - inner(.0195) & over); R['edge_F'] = biggest((inner(.0095) - inner(.0145)) - over - below(front(np.array([(.2, .9), (.474, .9)]))))
    for k, q in CUPS.items(): R[k] = biggest(LineString(front(np.array(q))).buffer(.0042, cap_style='flat', join_style='mitre') & inner(.006) - R['turn_F'].buffer(.002))
    g = fine(LID); lid = tail_ & Polygon(np.vstack([g[:1] + [0, .4], g, g[-1:] + [.4, 0], [[g[-1][0] + .4, g[0][1] + .4]]])).buffer(0); R['lidpart'] = lid; lamp = poly(TAIL_OUT, .007); lamp = biggest(lamp.buffer(.004) & tail_) if not lamp.is_empty else lamp; R['tail'], R['tail_lid'] = biggest(lamp - lid), biggest(lamp & lid)
    u = fine(APRON); R['apron'] = biggest(tail_ & Polygon(np.vstack([u, u[-1:] + [.1, 0], [[u[-1][0] + .1, -2]], [[u[0][0], -2]]])).buffer(0)); R['slot'] = LineString(fine(SLOT)).buffer(.0075, cap_style='flat'); R['mark'] = biggest(poly(REFLECTOR, .003) - lid)
    R['lid'] = biggest(lid - lamp); lamp_low = r.at(np.array(R['tail'].exterior.coords))[0]; R['shoulder'] = max((p for p in getattr(tail_ - lid - lamp, 'geoms', [tail_ - lid - lamp])), key=lambda p: p.representative_point().y * (p.area > 1e-4)); R['rear'] = biggest(tail_ - lid - lamp - R['shoulder'] - R['apron'] - R['slot'] - R['mark'])
    u = fine(RED_LINE); upper = Polygon(np.vstack([u, u[-1:] + [.1, .3], u[:1] + [0, .3]])).buffer(0)
    for h in ('tail', 'tail_lid'): R[h + '_clear'] = biggest(R[h] & upper); R[h + '_red'] = biggest(R[h] - upper)
    for k, q, on in (('red_out', RED_OUT, 'tail'), ('red_in', RED_IN, 'tail_lid'), ('turn_out', TURN_OUT, 'tail'), ('turn_in', TURN_IN, 'tail_lid')): R[k] = biggest(poly(q, .003 if k[0] == 'r' else 0) & R[on].buffer(-.003))
    for a, b in (('turn_out', 'red_out'), ('turn_in', 'red_in')): R[a] = biggest(R[a] - R[b].buffer(.002))
    for k, q, on in (('wink', WINK, 'tail'), ('backing', BACKING, 'tail_lid')):
        a, b, c, d = (np.array(p) for p in q)
        for i, (u, v) in enumerate(BARS[k]): R[f'{k}{i}'] = biggest(poly([a + (d - a) * u, b + (c - b) * u, b + (c - b) * v, a + (d - a) * v]) & R[on].buffer(-.003))
    return B, R, edges


def dense(q, by=.006):
    """a line of straight pieces with points on it"""
    q = np.asarray(q, float); return np.vstack([a + (c - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(c - a) / by) + 1))[:-1, None] for a, c in zip(q, q[1:])] + [q[-1:]])


even3 = dense


# ---- the levels of the game. step: longest side of a triangle; fine: how far an outline may leave its curve; sag: how far a triangle may leave the skin; bend: how far the slope may be off; turn: the same along an outline
LEVELS = [dict(step=.34, fine=.0010, sag=.0031, bend=.09, turn=.10, rows='all', cells=(.043, .031)), dict(step=.8, fine=.006, sag=.012, bend=.22, turn=.26, rows='few'), dict(step=1.2, fine=.015, sag=.026, bend=np.inf, rows='')]


def lines_of(S, rows):
    """lines the points of the sheets follow, so that the small forms keep their shape"""
    if not rows: back = View(Sheets(S), S.ring, Z, Y, lambda P: P[..., 0] > 3.45); return dict(ring=[(back(np.stack([np.linspace(0, .56, 41), np.full(41, y)], 1)), .28) for y in (.985, .74, .655, .605)])  # the back of the car stays upright under the edge of the lid
    K = Sheets(S); b, r = S.body, S.ring; flank = View(K, b, X, Y, lambda P: np.arange(P.shape[1])[None] < S.row(5) + 0 * P[..., 0]); flank_r = View(K, r, X, Y, lambda P: P[..., 2] > .45); top = View(K, b, X, Z, lambda P: (P[..., 1] > .70) & (np.arange(P.shape[1]) > S.row(5.2))); front = View(K, r, Z, Y, lambda P: P[..., 0] < -.30); back = View(K, r, Z, Y, lambda P: P[..., 0] > 3.45); many = rows == 'all'; body, band = [], []
    for h in 'FR':
        for k in ((.024, .036, .050) if many else (.040,)):
            t = np.linspace(-.05, np.pi + .05, 70); q = np.stack([HUB[h][0] + (ARCH + k) * np.cos(t), HUB[h][1] + (ARCH + k) * np.sin(t)], 1); gap = .075 if many else .30; body.append((flank(q), gap)); band.append((flank_r(q), gap))
    see = dict(flank=(flank, body), top=(top, body), front=(front, band), back=(back, band))
    for c, view, u0, u1, gap in CREASES:
        if not many and c not in (FOLD, BONNET[0], SHELF): continue
        see_, into = see[view]; swap = c.axes in ((1, 2),)  # the view of the front and the back wants (z, y)
        into += [(see_(q[:, ::-1] if swap else q), gap if many else gap * 3) for q in c.rows(u0, u1, not many)]
    if many:
        for gx, gy, lean in GRIP.values():
            for k in (1.02, .72, .40): t = np.linspace(0, 2 * np.pi, 41); u, v = .096 * k * np.cos(t), .050 * k * np.sin(t); body.append((flank(np.stack([gx + u, gy + v + u * lean], 1)), .036 if k > .5 else .05))
        crease = b.U[:, S.row(7)]; body += [(crease[S.h * 4:S.h * 20] + [0, k], .12) for k in (-.012, .012)]
        z = np.linspace(.03, .74, 40); band += [(back(np.stack([z, 0 * z + y], 1)), .13) for y in (.712, .690, .672, .655, .640, .628, .600, .575, .876, .898)]
    if not many: body.append((b.U[S.h * 8:S.h * 17, S.row(5)], .6))
    return dict(body=body, ring=band)


def wider(g, by):
    """a little larger all round, without new points: what lies behind an opening reaches past its edge"""
    return g.buffer(by, join_style='mitre', mitre_limit=1.5) if by else g


def across(K, g, by):
    """the strip along the middle of the car as long as the opening g there: the frame round it and the glass in it have other points on that line, and slivers would be left between them"""
    m = LineString(K.middle(K.S.body)[0]); at = [m.project(Point(p)) for p in g.exterior.coords if m.distance(Point(p)) < 1e-6]; return substring(m, min(at), max(at)).buffer(by, cap_style='flat') if at else Polygon()


def build(S, level, drawn):
    """metal, glass and lamps of the left half -> Sheets. The names say what a part belongs to (made/car.py piece)"""
    V = LEVELS[level]; B, R, edges = drawn; S.body.relief = S.ring.relief = (RELIEF, (flare, lip, FOLD, BONNET[0], SHELF, NICHE), (flare,))[level]
    K = Cut(S, V['step'], 0, 1, 0, 2e-5, V['sag']); K.loose, K.edge_sag, K.turn = V['fine'], V['sag'], V.get('turn'); K.features = lines_of(S, V['rows']); whole, near = level == 2, level == 0; rough = dict(void=8, dark=8, marker=2, glass=1.6, trim=2.5, gloss=2.5); middle = {c.name: [LineString(m) for m in K.middle(c)] for c in (S.body, S.ring)}

    def cut(role, chart, g, name, depth=0., seam=None, size=None, piece=None, own=0.):
        """own: this outline belongs to the part alone: it is thinned here"""
        if g.is_empty: return
        old, n = (K.sag, K.bend), len(K.parts); K.sag, K.bend = old[0] * rough.get(role, 1), V['bend'] if role == 'paint' else np.inf; g = g.simplify(own) if own else g
        K.cut(role, chart, g, gap=0, edge=0, skirt=0, corner=0, depth=depth, name=name, follow=role == 'paint', **(dict(seam=seam) if seam is not None else {}), **(dict(size=size) if size else {})); K.sag, K.bend = old
        if piece: K.parts[n:] = [dict(p, piece=piece) for p in K.parts[n:]]

    def wall(role, chart, g, floor, name, piece=None, top=0., stands=False):
        """the sides of a hollow, seen from inside it; stands: the sides of something that stands in a hollow, seen from outside it"""
        n = len(K.parts); K.wall(role, chart, g, top, floor, name); K.parts[n:] = [dict(p, **(dict(N=-p['N'], F=p['F'][:, ::-1]) if stands else {}), **(dict(piece=piece) if piece else {})) for p in K.parts[n:]]

    # ---- the regions that lie in the skin itself, with points they agree on
    ring_nose, ring_tail = ('head', 'grille', 'net', 'corner_F', 'front'), ('tail', 'tail_lid', 'slot', 'mark', 'apron', 'lid', 'shoulder', 'rear')
    flat = dict(body=tiled(B['body'], dict(dloF=B['dlo'] & B['doorF'], dloR=B['dlo'] & B['doorR'], back=B['back'], shield=B['shield'], doorF=B['doorF'] - B['dlo'], doorR=B['doorR'] - B['dlo'], sill=B['sill'], hood=B['hood'], cowl=B['cowl'], roof=B['roof'], lid=B['lid'], fender=B['fender'], side=B['side'])), ring=tiled(R['nose'], {k: R[k] for k in ring_nose}) | tiled(R['tail_whole'], {k: R[k] for k in ring_tail if not (whole and k in ('slot', 'mark'))})); lines = {}
    if whole: flat['body'] = {k: v for k, v in flat['body'].items() if k not in ('dloF', 'dloR')} | dict(dlo=biggest(shapely.union(flat['body']['dloF'], flat['body']['dloR'], grid_size=GRID)))
    metal = dict(body=['hood', 'fender', 'roof', 'lid', 'doorF', 'doorR', 'side', 'sill'], ring=['front', 'lid', 'shoulder', 'rear']); grid = {}
    if V.get('cells'):
        for c in (S.body, S.ring): grid[c.name] = cells(c, [flat[c.name][n] for n in metal[c.name]], V['cells'][c is S.ring], V['sag']); K.features[c.name] += [(q, 'cells') for q in grid[c.name]]
    charts, borders = (S.body, S.ring), {}; ends = [np.array([p for q in chains(flat[c.name], [LineString(pair[i]) for pair in edges.values()]) for p in (q[0], q[-1])]) for i, c in enumerate(charts)]
    for n, pair in edges.items():  # what both charts keep of a line between them: its own bends and every point where another line ends on it, on either side
        P = S.body.at(pair[0])[0]; far = np.arange(len(P)); at = np.unique(np.concatenate([along(pair[i], ends[i]) for i in (0, 1)]).round(4)); at = at[np.r_[True, np.diff(at) > .02]] if len(at) else at
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; where = lambda t: np.interp(t, far, length); bends = [k for k in picked(P, V['fine']) if not len(at) or np.abs(where(at) - where(k)).min() > .004]; t = np.sort(np.r_[at, bends])
        put = lambda t: [np.stack([np.interp(t, far, q[:, k]) for k in (0, 1)], 1) for q in pair]; K.sag, inner = K.edge_sag, K.sag
        for _ in range(4):  # divided here for both, as finely as the more curved of the two charts asks, so that neither divides it alone later
            Q = put(t); many = np.max([K.divide(c, q[:-1], q[1:]) for c, q in zip(charts, Q)], 0); L = where(t)
            if many.max() < 2: break
            t = np.unique(np.concatenate([np.interp(np.linspace(a, b, m + 1), length, far) for a, b, m in zip(L[:-1], L[1:], many)]).round(6))
        K.sag = inner; borders[n] = put(t)
    for i, c in enumerate(charts): lines[c.name] = [(n, LineString(pair[i]), list(borders[n][i])) for n, pair in edges.items()]; flat[c.name] = agreed(c, flat[c.name], [Kept(e, k) for _, e, k in lines[c.name]], middle[c.name], V['fine'])
    b, r = flat['body'], flat['ring']; called = dict(sill='side', shoulder='side')
    nose_, tail_ = (unary_union([r[k] for k in names if k in r]) for names in (ring_nose, ring_tail))  # the two halves of the band with the few points of this level
    if whole:
        group = lambda A, names: unary_union([A[n] for n in names if n in A]); cut('paint', 'body', group(b, metal['body']), 'side'); cut('paint', 'ring', r['front'], 'front'); cut('paint', 'ring', group(r, ['lid', 'shoulder', 'rear']), 'rear')
    else:
        for chart, A in flat.items():
            names = metal[chart]; seams = [A[m].boundary & A[n].boundary for i, m in enumerate(names) for n in names[i + 1:]]
            for n, e, k in lines[chart]:  # the lines between the charts: a gap at the hood and at both bumpers, none over the edge of the boot
                if n != 'top R': seams.append(LineString(k))
            seams = unary_union([g for s_ in seams for g in getattr(s_, 'geoms', [s_]) if g.length > 1e-4])
            for n in names: cut('paint', chart, A[n], called.get(n, n), seam=seams)
    # ---- glass and what frames it
    thin = V['fine']
    if whole: cut('glass', 'body', b['dlo'], 'side'); cut('glass', 'body', b['shield'], 'shield'); cut('glass', 'body', b['back'], 'back')
    else:
        for n, g, P in (('doorF', b['dloF'], ('pane_F',)), ('doorR', b['dloR'], ('pane_R', 'pane_Q'))): panes = [B[p].simplify(thin * 2) for p in P]; rubber = (unary_union([p.buffer(SEAL, join_style='mitre') for p in panes]) & g).simplify(thin * 2); cut('gloss', 'body', g - rubber, n); cut('seal', 'body', rubber - unary_union(panes), n); [cut('glass', 'body', p, n, .006 * near) for p in panes]; [wall('seal', 'body', p, .042, n) for p in panes if near]
        for n, by in (('shield', .036), ('back', .040)): snap = max(.004, thin * 1.5); clear = straight(K, 'body', biggest(K.narrowed('body', B[n], by).simplify(thin) & b[n]), snap); cut('gloss', 'body', straight(K, 'body', biggest(b[n] - clear - across(K, clear, thin * 4)), snap), n); cut('glass', 'body', clear, n); wall('gloss', 'body', clear, .042, n)
    cut('trim', 'body', b['cowl'], 'cowl', .010 * near); cut('shadow', 'ring', r['apron'], 'rear')
    if not whole: cut('marker', 'ring', r['mark'], 'rear', size=.018); cut('void', 'ring', r['slot'], 'rear', .012 * near)
    if near: wall('void', 'ring', r['slot'], .012, 'rear'); wall('trim', 'body', b['cowl'], .010, 'cowl')
    # ---- the openings in front and the lamps. Near by they are hollow; from afar their floors lie in the skin itself, on the same outlines, so that no gap is left round them, and what is in them lies `out` metres before it
    over, rim = (.0012, .0045) if near else (-.006, 0)  # the clear cover of a lamp: with the skin; from afar before all that lies in it
    out = (0, .003, .006)[level]; hollow = R['net_F'].simplify(thin)
    if near:
        cut('void', 'ring', wider(r['grille'], .010) & nose_, 'front', .070, own=.004); wall('void', 'ring', r['grille'].simplify(.007), .070, 'front'); cut('void', 'ring', wider(r['net'], .010) & nose_, 'front', .070, own=.004); wall('void', 'ring', r['net'].simplify(.004), .070, 'front')
        cut('gloss', 'ring', r['corner_F'] - hollow, 'front', .016); wall('void', 'ring', r['corner_F'], .016, 'front'); cut('void', 'ring', wider(hollow, .006), 'front', .056, own=.003); wall('void', 'ring', hollow.simplify(.005), .056, 'front', top=.016); wall('trim', 'ring', R['strut'], .035, 'front', top=.004, stands=True)
        cut('housing', 'ring', wider(r['head'], .004) & nose_, 'front', .042, piece='lamp', own=.004); wall('dark', 'ring', r['head'], .042, 'front', 'lamp')
    else: cut('void', 'ring', r['grille'], 'front'); cut('void', 'ring', r['net'], 'front'); cut('gloss', 'ring', r['corner_F'] if whole else r['corner_F'] - hollow, 'front'); cut('housing', 'ring', r['head'], 'front', piece='lamp')
    if level == 1: cut('void', 'ring', hollow, 'front')
    if not whole: K.cover('ring', r['head'].simplify(thin), 'front', over, rim)
    if not whole: cut('gloss', 'ring', R['strut'], 'front', .004 if near else -out, own=thin); cut('silver', 'ring', R['fog'], 'front', .012 if near else -out, piece='lamp', own=thin)
    for h, name, band, foot in (('tail', 'side', 'red_out', 'turn_out'), ('tail_lid', 'lid', 'red_in', 'turn_in')):  # behind there is red glass in the skin itself, with the light let into it, and a hollow only where the lamp is clear
        if whole: cut('marker', 'ring', r[h], name, piece='lamp'); cut('light_tail', 'ring', R[band], name, -out, piece='lamp', own=thin); cut('light_rear_L', 'ring', R[foot], name, -out, piece='lamp', own=.004); continue
        clear = biggest(R[h + '_clear'].simplify(thin) & r[h]); strip = biggest(R[band].simplify(thin) - clear); foot = biggest(R[foot].simplify(thin) & r[h]); cut('marker', 'ring', r[h] - clear - strip - foot, name, piece='lamp'); cut('light_tail', 'ring', strip, name, piece='lamp'); cut('light_rear_L', 'ring', foot, name, piece='lamp'); cut('dark', 'ring', wider(clear, .003) & tail_ if near else clear, name, .021 * near, piece='lamp')
        if near: wall('gloss', 'ring', clear, .021, name, 'lamp')
        K.cover('ring', clear, name, over, 0)
    for role, k, name, at in [('light_drl', 'day_in', 'front', .010), ('light_drl', 'day_out', 'front', .010), ('light_front_L', 'turn_F', 'front', .006)] + [('light_brake', 'wink0', 'side', .010)] + [('light_reverse', f'backing{i}', 'lid', .010) for i in range(2)] + ([] if whole else [('silver', 'cup_in', 'front', .014), ('silver', 'cup_out', 'front', .014)]) + ([('silver', 'edge_F', 'front', .012)] if near else []):
        if whole and k == 'backing1': continue
        cut(role, 'ring', R[k], name, at if near else -out, piece='lamp', own=thin * (.6 if near else 1), size=.010 if role == 'light_drl' else None)
        if near and k != 'edge_F': wall('silver' if name == 'front' else 'dark', 'ring', R[k].simplify(thin * .6), at + .012, name, 'lamp', top=at, stands=True)
    for p in K.parts:  # what reaches the middle of the car ends there exactly, square to it: a hair more or less shows as a line down the glass and the paint
        on = np.abs(p['P'][:, 2]) < 4e-4
        if on.any(): p['P'], p['N'] = p['P'].copy(), p['N'].copy(); p['P'][on, 2] = 0; p['N'][on, 2] = 0; p['N'][on] = unit(p['N'][on] + 1e-12)
    return K


if __name__ == '__main__':  # python panels.py <picture.png>: the regions as a drawing, to see that they fit together
    import sys
    import shape
    from PIL import Image, ImageDraw
    S = shape.surface(); S.body.relief = S.ring.relief = RELIEF; print(S.look()); B, R, _ = outlines(S); im = Image.new('RGB', (2300, 1900), 'white'); d = ImageDraw.Draw(im); rng = np.random.default_rng(4)
    for A, oy, ox, k in ((B, 900, 420, 440), (R, 1560, 60, 600)):
        for n, g in A.items():
            if n in ('body', 'wheels', 'nose', 'tail_whole', 'clear', 'lidpart'): continue
            col = tuple(rng.integers(90, 235, 3).tolist())
            for p in (g.geoms if hasattr(g, 'geoms') else [g]):
                if p.area > 1e-6: d.polygon([(ox + x * k, oy - y * k) for x, y in p.exterior.coords], fill=col, outline='black'); q = p.representative_point(); d.text((ox + q.x * k, oy - q.y * k), n, fill='black')
        for n, g in A.items(): print(n, g.geom_type, round(g.area, 4), g.is_valid)
    im.save(sys.argv[1])
