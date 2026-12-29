"""The kinds of line a car is drawn with. Places read from photographs shake by some millimetres; they say where a line lies, not what kind of line it is.
So no line here goes through its places: it is fitted to them, and its kind is fixed beforehand: which way it bends and where that changes (bent), or how few places draw it (flow), or straight sides with one round corner between (sides)."""
import numpy as np
from scipy.optimize import lsq_linear


def bent(q, turns=(), first=-1, n=24, stiff=.02):
    """a line y(x) that bends one way only (first -1: like an arch), and the other way after each x in turns. n: pieces, stiff: how evenly the bend is spread. -> a function of x, and its slope"""
    x, y = np.array(q, float).T; a, b = x[0], x[-1]; k = np.unique(np.r_[np.linspace(a, b, n), list(turns)]); L = b - a; way = first * (-1.) ** np.searchsorted(np.array(turns, float), k, side='left')
    s = np.unique(np.r_[np.linspace(a, b, 1200), x, k]); hat = np.stack([np.interp(s, k, e) for e in np.eye(len(k))]) * way[:, None] * ~np.isin(k, turns)[:, None]; up = lambda g: np.concatenate([np.zeros((len(g), 1)), np.cumsum((g[:, 1:] + g[:, :-1]) / 2 * np.diff(s), 1)], 1); one = up(hat); two = up(one)
    M = np.vstack([np.ones(len(s)), s - a, two]).T; w = np.ones(len(x)); w[[0, -1]] = 3; at = np.searchsorted(s, x); D = np.zeros((len(k) - 1, len(k) + 2)); i = np.arange(len(k) - 1); D[i, i + 2], D[i, i + 3] = -way[:-1], way[1:]; D *= stiff * L ** 2 / n * .1
    c = lsq_linear(np.vstack([M[at] * w[:, None], D]), np.r_[y * w, np.zeros(len(D))], (np.r_[-np.inf, -np.inf, np.zeros(len(k))], np.inf)).x; v = M @ c; return lambda t: np.interp(np.clip(t, a, b), s, v)


def flow(q, places=4, n=60):
    """one smooth stroke near the places q, drawn by only a few of its own (a Bezier curve); it starts and ends at the first and last"""
    from math import comb
    q = np.asarray(q, float); m = min(places, len(q)); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t /= t[-1]; base = lambda t: np.stack([comb(m - 1, k) * t ** k * (1 - t) ** (m - 1 - k) for k in range(m)], 1); fine = np.linspace(0, 1, 400)
    for _ in range(8):
        A = base(t); C = np.zeros((m, q.shape[1])); C[0], C[-1] = q[0], q[-1]
        if m > 2: C[1:-1] = np.linalg.lstsq(A[:, 1:-1], q - A[:, [0, -1]] @ C[[0, -1]], rcond=None)[0]
        P = base(fine) @ C; t = fine[np.argmin(((q[:, None] - P[None]) ** 2).sum(-1), 1)]; t[0], t[-1] = 0, 1
    P = base(fine) @ C; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return base(np.interp(np.linspace(0, s[-1], n), s, fine)) @ C


def sides(corners, round_=0., bow=(), closed=False, step=.012):
    """straight sides from corner to corner, each corner rounded by round_ metres (one number or one for each), a side bowed by so many metres to its left (bow, one for each side)"""
    c = np.asarray(corners, float); n = len(c); r = np.broadcast_to(np.asarray(round_, float), (n,)); m = n if closed else n - 1; bow = np.r_[np.asarray(bow, float), np.zeros(m - len(bow))]; out = []
    for i in range(m):
        a, b = c[i], c[(i + 1) % n]; d = b - a; L = np.linalg.norm(d); e = d / L; ra = r[i] if closed or i else 0; rb = r[(i + 1) % n] if closed or i < m - 1 else 0; k = min(1, .96 * L / max(ra + rb, 1e-9)); s = np.linspace(ra * k, L - rb * k, max(2, int(L / step))); p = a + e * s[:, None]
        if bow[i]: p = p + np.array([-e[1], e[0]]) * (bow[i] * 4 * s / L * (1 - s / L))[:, None]
        out.append((p, a))
    done = [out[0][0]]
    for i in range(1, m + (1 if closed else 0)):
        p, a = out[i % m]; q = done[-1][-1] if i < m or not closed else out[-1][0][-1]; t = np.linspace(0, 1, 9)[1:-1, None]; arc = q * (1 - t) ** 2 + 2 * a * t * (1 - t) + p[0] * t ** 2
        if r[i % n] > 0: done.append(arc)
        if i < m: done.append(p)
    return np.vstack(done)


def paired(outer, inner, round_, most=20):
    """two lines that run side by side round the same corners (the two edges of a frame), with as many points on each, so that point k of one lies beside point k of the other. most: how many on each side"""
    many = [most] * (len(outer) - 1) if np.isscalar(most) else list(most); done = []
    for c in (np.asarray(outer, float), np.asarray(inner, float)):
        out, r = [], np.broadcast_to(np.asarray(round_, float), (len(c),)); e = np.diff(c, axis=0); L = np.linalg.norm(e, axis=1); e = e / L[:, None]
        for i in range(len(L)):
            a, b = c[i] + e[i] * min(r[i], L[i] * .45), c[i + 1] - e[i] * min(r[i + 1], L[i] * .45); out.append(a + (b - a) * np.linspace(0, 1, many[i % len(many)])[:, None])
            if i + 1 < len(L) and r[i + 1] > 0: q = c[i + 1] + e[i + 1] * min(r[i + 1], L[i + 1] * .45); t = np.linspace(0, 1, 9)[1:-1, None]; out.append(b * (1 - t) ** 2 + 2 * c[i + 1] * t * (1 - t) + q * t ** 2)
        done.append(np.vstack(out))
    return done
