"""
LIMIT 3 - Only one kind of point cloud was seen in training.

Training stencils are all "Cartesian grid + uniform jitter". This runs the repo's
gnn_weights() and LABFM on other layouts with the SAME average spacing s:
random (Poisson) points, a hexagonal lattice, stretched grids (as used for wall
refinement) and clouds with near-duplicate points.

NeMDO is called with h = 3s instead of the repo's 2s. h only sets the search radius;
the 35 nearest are kept, so the weights are unchanged. With 2s, random clouds have
some nodes with fewer than 35 neighbours in range and gnn_weights() crashes.

cond(M) = median condition number of each NeMDO stencil's moment matrix (repo's
calc_monomial()), i.e. how hard the stencil really is. A classical solver can check
this and flag a bad stencil; NeMDO returns weights with no warning.

Look for: layouts whose NeMDO error is far above the 'perturbed grid' row.
'LABFM failed' means its local system was singular at its default radius.
"""
import numpy as np
from scipy.spatial import cKDTree
from functions.labfm_operator import calc_monomial, monomial_power   # repo
from repo_tools import grid_cloud, nemdo, labfm, moment_errors, summary

N = 30
s = 1.0 / (N - 1)
E = 0.5 + 10 * s                    # cloud must reach past the box by the search radius
rng = np.random.default_rng(3)


def poisson():
    n_pts = int((2 * E / s) ** 2)
    return rng.uniform(-E, E, (n_pts, 2))


def hexagonal():
    a = s * np.sqrt(2 / np.sqrt(3))  # same density as a square grid of spacing s
    rows = np.arange(-E, E, a * np.sqrt(3) / 2)
    pts = [(x + (k % 2) * a / 2, y) for k, y in enumerate(rows) for x in np.arange(-E, E, a)]
    return np.array(pts) + rng.uniform(-0.1 * s, 0.1 * s, (len(pts), 2))


def stretched(ratio):
    sx, sy = s * np.sqrt(ratio), s / np.sqrt(ratio)
    X, Y = np.meshgrid(np.arange(-E, E, sx), np.arange(-E, E, sy))
    pts = np.column_stack([X.ravel(), Y.ravel()])
    return pts + rng.uniform(-0.5, 0.5, pts.shape) * [sx, sy]


def clustered():                    # 5% of points get a near-duplicate partner
    pts = poisson()
    idx = rng.choice(len(pts), len(pts) // 20, replace=False)
    _, nn = cKDTree(pts).query(pts[idx], k=2)
    pts[nn[:, 1]] = pts[idx] + rng.normal(0, 1e-3 * s, (len(idx), 2))
    return pts


def median_cond(neigh_xy):
    mp = monomial_power(2)
    c = [np.linalg.cond(calc_monomial(d / np.linalg.norm(d, axis=1).max(), mp)) for d in neigh_xy.values()]
    return np.median(c)


layouts = {
    "perturbed grid (training type)": grid_cloud(N, 1.0, pad=10)[0],
    "uniform random (Poisson)":       poisson(),
    "hexagonal lattice":              hexagonal(),
    "stretched 4:1":                  stretched(4),
    "stretched 10:1":                 stretched(10),
    "clustered / near-duplicates":    clustered(),
}

print(f"{'layout':31} | {'op':>3} | NeMDO moment error           | LABFM   | cond(M)")
for name, coords in layouts.items():
    wx, wl, nxy = nemdo(coords, s, h=3 * s)
    nx, nl = moment_errors(wx, wl, nxy, s)
    lb = labfm(coords, s)
    lx, ll = moment_errors(*lb, s) if lb else (None, None)
    cond = median_cond(nxy)
    for op, e_nn, e_lb in [("x", nx, lx), ("lap", nl, ll)]:
        ref = f"{e_lb.mean():.0e}" if e_lb is not None else "failed"
        print(f"{name:31} | {op:>3} | {summary(e_nn)} | {ref:7} | {cond:.1e}")
