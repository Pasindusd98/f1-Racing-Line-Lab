"""Racing line (minimum curvature) and speed profile for a simplified F1 car.
A strong baseline, not a proven optimum, and not a validated vehicle model."""
import glob, os
import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear

G, AERO, DRAG, POWER, VMAX = 9.81, 0.0033, 0.0011, 900.0, 95.0
CONDITIONS = {"DRY": 1.6, "DAMP": 1.3, "WET": 1.0}   # tyre friction coefficient
TRACKS = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tracks/f1/*.csv")))
STEP = 5.0


def load(path):
    x, y, right, left = np.loadtxt(path, delimiter=",", comments="#", unpack=True)
    xy = np.c_[x, y]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1))]
    u = np.arange(0, s[-1], STEP)
    f = lambda v: np.interp(u, s, np.r_[v, v[0]])
    centre = np.c_[f(x), f(y)]
    t = np.roll(centre, -1, 0) - np.roll(centre, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return centre, np.c_[-t[:, 1], t[:, 0]], f(right), f(left)


def racing_line(centre, normal, right, left, margin=1.2):
    """Offsets from the centre line that minimise total squared curvature."""
    n = len(centre)
    d = sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], (n, n)).tolil()
    d[0, n - 1] = d[n - 1, 0] = 1
    d = d.tocsr()
    a = sparse.vstack([d @ sparse.diags(normal[:, k]) for k in (0, 1)]).tocsr()
    b = -np.r_[d @ centre[:, 0], d @ centre[:, 1]]
    lo, hi = -np.maximum(right - margin, 0.1), np.maximum(left - margin, 0.1)
    return lsq_linear(a, b, (lo, hi), max_iter=60, lsmr_tol=1e-8, lsmr_maxiter=2000).x


def speed_profile(line, mu):
    prev, nxt = np.roll(line, 3, 0), np.roll(line, -3, 0)
    a, b, c = line - prev, nxt - line, nxt - prev
    cross = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    k = 2 * cross / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(c, axis=1))
    ds = np.linalg.norm(np.roll(line, -1, 0) - line, axis=1)
    v = np.minimum(np.sqrt(mu * G / np.maximum(k - mu * AERO, 1e-6)), VMAX)
    n = len(v)

    def spare(i):  # share of grip left after cornering
        used = v[i]**2 * k[i] / (mu * (G + AERO * v[i]**2))
        return np.sqrt(max(1 - used**2, 0))

    for _ in range(2):
        for i in range(n):              # acceleration
            acc = min(mu * G * spare(i), POWER / max(v[i], 10)) - DRAG * v[i]**2
            j = (i + 1) % n
            v[j] = min(v[j], np.sqrt(max(v[i]**2 + 2 * acc * ds[i], 1)))
        for j in range(n - 1, -1, -1):  # braking
            i = (j + 1) % n
            dec = mu * (G + AERO * v[i]**2) * spare(i) + DRAG * v[i]**2
            v[j] = min(v[j], np.sqrt(v[i]**2 + 2 * dec * ds[j]))
    times = ds / ((v + np.roll(v, -1)) / 2)
    return v, np.r_[0, np.cumsum(times)]


def solve(path):
    centre, normal, right, left = load(path)
    off = racing_line(centre, normal, right, left)
    line = centre + normal * off[:, None]
    return {"name": os.path.basename(path)[:-4], "centre": centre, "normal": normal, "off": off,
            "width": right + left, "line": line,
            "runs": {c: speed_profile(line, mu) for c, mu in CONDITIONS.items()}}


if __name__ == "__main__":
    print(f"{'Circuit':<14}" + "".join(f"{c:>10}" for c in CONDITIONS))
    for p in TRACKS:
        r = solve(p)
        print(f"{r['name']:<14}" + "".join(f"{int(t[-1]//60)}:{t[-1]%60:06.3f}".rjust(10) for _, t in r["runs"].values()))
