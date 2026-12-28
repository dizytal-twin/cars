"""The whole van as the inside of a few gently curved walls: front, windscreen, sides, roof, tail, and the two bumpers. Every number is in metres in the frame of the measuring (x back from the front axle, y up, z left); notes.md says where it was read.
A box lives from two things: how little its sides bulge, and how even its edges are round. So each wall is a curve of a few places, and the small pressed shapes (forms) are straight lines along the car, one formula each."""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

smooth = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))


def rounded(a, b, r, p=2.35):
    """inside both walls, the edge between them round; as in skin.py, but here so that the walls can be read without Blender"""
    u, v = np.maximum(r + a, 0), np.maximum(r + b, 0); return np.minimum(np.maximum(a, b), -r) + (u ** p + v ** p + 1e-18) ** (1 / p)


COWL = 1.062                                             # where the front ends and the windscreen begins, in the middle
NOSE = CubicSpline(*np.array([(.45, -.868), (.62, -.872), (.76, -.866), (.88, -.843), (.97, -.796), (COWL, -.688)]).T, bc_type=((1, 0.), (1, 1.32)))
GLASS = lambda y: -.688 + .925 * (y - COWL) - .13 * np.clip((y - COWL) * (1.72 - y), 0, None)
SIDEWALL = CubicSpline(*np.array([(.20, .652), (.42, .676), (.62, .6865), (.80, .6885), (.96, .6850), (1.12, .6720), (1.36, .6340), (1.62, .5790), (1.75, .5240), (1.95, .4250)]).T)
ROOF = CubicSpline(*np.array([(-.40, 1.630), (-.10, 1.723), (.40, 1.800), (1.30, 1.870), (1.80, 1.867), (2.35, 1.841)]).T)
REAR = CubicSpline(*np.array([(.25, 2.470), (.70, 2.476), (1.00, 2.470), (1.14, 2.449), (1.38, 2.394), (1.56, 2.341), (1.72, 2.284), (1.95, 2.190)]).T)
FRONT_LOW = CubicSpline(*np.array([(.20, -.915), (.29, -.945), (.40, -.960), (.50, -.960), (.58, -.945), (.66, -.915)]).T)
REAR_LOW = CubicSpline(*np.array([(.20, 2.478), (.30, 2.498), (.40, 2.506), (.50, 2.504), (.60, 2.494), (.70, 2.484)]).T)
plan = lambda w: .072 * (w / .55) ** 2.3                 # how the front falls back towards its ends
tail = lambda w: .030 * (w / .55) ** 2.6
bulge = lambda x: .007 * ((x - .95) / 1.4) ** 2 + .024 * np.clip((-.05 - x) / .70, 0, None) ** 2.2   # the sides in plan: a very long arc, and the turn towards the nose

ARCH_F = [(-.318, .318), (-.300, .372), (-.268, .440), (-.225, .502), (-.170, .546), (-.105, .571), (-.020, .582), (.070, .586), (.150, .580), (.200, .558), (.236, .508), (.268, .430), (.298, .365), (.322, .318)]
ARCH_R = [(1.536, .318), (1.548, .385), (1.572, .455), (1.606, .520), (1.652, .572), (1.715, .601), (1.800, .612), (1.880, .614), (1.965, .611), (2.030, .592), (2.070, .552), (2.105, .490), (2.135, .420), (2.160, .345)]
LEDGE, GROOVE, CREASE = .640, .698, .982         # heights of the straight pressings along the side: the sill's shoulder, the thin groove over it, the crease through the handles
RIBS = (.556, .5235, .491)
rise = lambda x: .0125 * (x - .9) / 1.8                  # they climb a hair towards the back, all alike
PLAIN = [0]
DRIP_LINE = [(-.120, 1.580), (-.045, 1.605), (.070, 1.614), (.424, 1.6225), (1.448, 1.6365), (2.236, 1.6415)]   # the gutter, as seen from the side
gutter = PchipInterpolator(*np.array([(-.70, 1.10), (-.30, 1.42), *DRIP_LINE, (2.60, 1.6425)]).T)


def forms(P):
    """what is pressed into the walls. Far away it is left out: it would only stain the light"""
    x, y, z = P.T; w = np.abs(z); side = smooth((w - .50) / .06) * smooth((x + .66) / .06) * smooth((2.40 - x) / .05)
    if PLAIN[0] == 2: return .008 * smooth((LEDGE + .012 - y) / .030) * side
    v = y - rise(x); h = .010 * (smooth((LEDGE + .010 - v) / .018) if PLAIN[0] == 0 else smooth((LEDGE + .060 - v) / .120))                                        # below its shoulder the side stands out
    h += .0045 * smooth((v - CREASE + .011) / .022) * smooth((1.13 - v) / .13)                            # over the crease the sheet steps out, and comes back by the window sill
    if PLAIN[0] == 0:
        h -= .0034 * np.exp(-((v - GROOVE) / .0050) ** 2)
        run = smooth((x - .235) / .02) * smooth((1.605 - x) / .02) + smooth((x - 2.120) / .02) * smooth((2.350 - x) / .02)
        h -= .0042 * sum(np.exp(-((v - r) / .0060) ** 2) for r in RIBS) * run
        for cx, cy, a, b, d in ((.290, .998, .076, .034, .012), (.692, .954, .067, .080, .016)):         # the bowls behind the two handles
            q = np.maximum(np.abs(x - cx) - a + .026, 0) ** 2 + np.maximum(np.abs(y - cy) - b + .026, 0) ** 2; h -= d * smooth((.026 - np.sqrt(q)) / .017)
        u = y - gutter(x); h += .0050 * smooth(u / .010) * smooth((.052 - u) / .014) * smooth((x - .02) / .14)   # the shoulder of the roof over the gutter
    return h * side


def still(P):
    """where the rows drawn along a pressing are enough: a point put between them would break its light"""
    x, y, z = P.T; v = y - rise(x); u = y - gutter(x); side = np.abs(z) > .45; out = np.zeros(len(P), bool)
    for c, w in ((GROOVE, .0125), (LEDGE, .0125), (CREASE, .014), *((r, .0145) for r in RIBS)): out |= np.abs(v - c) < w
    out |= (u > -.004) & (u < .060); return out & side


def upper(P):
    x, y, z = P.T; w = np.sqrt(z * z + 1e-10); up = y > COWL; F = np.where(up, GLASS(y), NOSE(np.clip(y, .3, COWL))); s = np.where(up, .92, np.clip(NOSE(np.clip(y, .3, COWL), 1), -.3, .92)); front = (F + plan(w) - x) / np.sqrt(1 + s * s)
    side = (w - SIDEWALL(np.clip(y, .2, 1.98)) + bulge(x)) * .985; top = (y - ROOF(np.clip(x, -.6, 2.4)) + .190 * z * z) * np.where(x < .3, .95, 1); t = np.clip(REAR(np.clip(y, .25, 1.95), 1), -.45, .1); back = (x - REAR(np.clip(y, .25, 1.95)) + tail(w)) / np.sqrt(1 + t * t)
    q = rounded(front, side, .095); q = rounded(q, top, .170 + .07 * smooth((-.0 - x) / .30)); return rounded(q, back, .105)


def bumper_f(P):
    x, y, z = P.T; w = np.sqrt(z * z + 1e-10); y_ = np.clip(y, .18, .70); front = (FRONT_LOW(y_) + plan(w) * .92 - x) * .97; side = (w - SIDEWALL(y_) - .013 + bulge(x)) * .985; return rounded(front, side, .165)


def bumper_r(P):
    x, y, z = P.T; w = np.sqrt(z * z + 1e-10); y_ = np.clip(y, .18, .72); back = (x - REAR_LOW(y_) + tail(w) * .9) * .97; side = (w - SIDEWALL(y_) - .013 + bulge(x)) * .985; return rounded(back, side, .085)


BAND = (.432, .588)                                      # the field of the front bumper that carries the plate and the turn lamps, a shallow step in, in the same paint, between these heights
body = lambda P: upper(P) - forms(P)
