"""
LIMIT 3 - Only one kind of point cloud was seen in training.

Training stencils are all "Cartesian grid + uniform jitter". Real mesh-free clouds
are often different: fully random points (Lagrangian flow after a while), hexagonal
packings, refined/stretched layouts near walls, or gradual changes in spacing. This
test feeds 35-point stencils from such layouts at the SAME average density.

It also prints the condition number of the moment matrix (from the stencil
geometry alone), to show which stencils are genuinely hard. A classical solver
can see that number and flag a bad stencil; NeMDO returns weights with no
confidence signal at all.

Look for: layouts whose NeMDO error is far above the 'perturbed grid' row, while
least-squares stays at ~1e-15.
"""
import numpy as np
from nemdo_helper import (perturbed_grid_stencils, k_nearest, nemdo_weights, lsq_weights,
                          moment_error, monomials, summary, K_PAPER)

N = 200
rng = np.random.default_rng(3)


def from_cloud(make_cloud):
    """Centre = point closest to origin, keep 35 nearest."""
    out = []
    for _ in range(N):
        pts = make_cloud()
        c = pts[np.argmin(np.linalg.norm(pts, axis=1))]
        out.append(k_nearest(pts - c, K_PAPER))
    return np.array(out)


def random_uniform():                       # Poisson cloud, density 1 per unit area
    return rng.uniform(-7, 7, (14 * 14, 2))


def hexagonal():                            # hex lattice, density 1, small jitter
    a = np.sqrt(2 / np.sqrt(3))
    pts = [(i * a + (j % 2) * a / 2, j * a * np.sqrt(3) / 2)
           for i in range(-8, 9) for j in range(-8, 9)]
    pts = np.array(pts) + rng.uniform(-0.1, 0.1, (len(pts), 2))
    return pts + rng.uniform(-a / 2, a / 2, 2)   # random offset


def stretched(ratio):                       # spacing ratio:1 in x vs y (wall refinement)
    def f():
        sx, sy = np.sqrt(ratio), 1 / np.sqrt(ratio)
        g = np.arange(-12, 13)
        X, Y = np.meshgrid(g * sx, g * sy)
        pts = np.column_stack([X.ravel(), Y.ravel()])
        return pts + rng.uniform(-0.5, 0.5, pts.shape) * [sx, sy]
    return f


def graded():                               # spacing grows 3x across the stencil
    g = np.arange(-7, 8)
    xs = np.sign(g) * (np.abs(g) + 0.15 * g**2)
    X, Y = np.meshgrid(xs, g.astype(float))
    pts = np.column_stack([X.ravel(), Y.ravel()])
    return pts + rng.uniform(-0.4, 0.4, pts.shape)


def clustered():                            # 4 neighbours squeezed onto one spot
    pts = rng.uniform(-7, 7, (14 * 14, 2))
    idx = np.argsort(np.linalg.norm(pts, axis=1))   # idx[0] becomes the centre
    pts[idx[2:6]] = pts[idx[1]] + rng.normal(0, 1e-3, (4, 2))
    return pts


layouts = {
    "perturbed grid (training type)": perturbed_grid_stencils(N, eps=1.0, seed=3),
    "uniform random (Poisson)":       from_cloud(random_uniform),
    "hexagonal lattice":              from_cloud(hexagonal),
    "stretched 4:1":                  from_cloud(stretched(4)),
    "stretched 10:1":                 from_cloud(stretched(10)),
    "graded spacing":                 from_cloud(graded),
    "clustered / near-duplicates":    from_cloud(clustered),
}

print(f"{'layout':32} | {'op':>3} | NeMDO moment error           | lsq     | median cond(M)")
for name, st in layouts.items():
    z = np.linalg.norm(st, axis=2).max(axis=1)
    cond = np.median([np.linalg.cond(m) for m in monomials(st / z[:, None, None])])
    for op in ["x", "lap"]:
        e_nn = moment_error(op, st, nemdo_weights(op, st))
        e_ls = moment_error(op, st, lsq_weights(op, st))
        print(f"{name:32} | {op:>3} | {summary(e_nn)} | {e_ls.mean():.0e} | {cond:.1e}")
