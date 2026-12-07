"""
LIMIT 5 - Boundaries: one-sided stencils were never in training.

Every training stencil is fully surrounded. Near a wall, half (or at a corner,
three quarters) of the stencil is missing. The paper's own experiments avoid this
(Taylor-Green vortex is periodic; the convergence test pads the domain with extra
nodes so no stencil touches an edge - see create_nodes() in testing/functions/nodes.py).

This test keeps 35 nearest neighbours that lie on one side of a wall (half-plane),
in a 90 deg corner (quadrant), and at a node one row inside the wall.

Look for: errors orders of magnitude above the interior row.
(Your fork's training_bc/ module targets exactly this; this test shows why the
shipped checkpoints need it.)
"""
import numpy as np
from nemdo_helper import k_nearest, nemdo_weights, lsq_weights, moment_error, summary, K_PAPER

N = 200
rng = np.random.default_rng(5)
g = np.arange(-10, 11).astype(float)
X, Y = np.meshgrid(g, g)
grid = np.column_stack([X.ravel(), Y.ravel()])


def make(keep):
    out = []
    for _ in range(N):
        pts = grid + rng.uniform(-0.5, 0.5, grid.shape)
        c = pts[np.argmin(np.linalg.norm(grid, axis=1))]
        off = pts - c
        out.append(k_nearest(off[keep(off)], K_PAPER))
    return np.array(out)


cases = {
    "interior (training type)":   make(lambda o: np.ones(len(o), bool)),
    "1 row inside wall (y>=-1.5)": make(lambda o: o[:, 1] >= -1.5),
    "on wall (half-plane y>=0)":   make(lambda o: o[:, 1] >= -1e-9),
    "corner (quadrant x,y>=0)":    make(lambda o: (o[:, 0] >= -1e-9) & (o[:, 1] >= -1e-9)),
}

print(f"{'stencil':30} | {'op':>3} | NeMDO moment error           | least-squares")
for name, st in cases.items():
    for op in ["x", "lap"]:
        e_nn = moment_error(op, st, nemdo_weights(op, st))
        e_ls = moment_error(op, st, lsq_weights(op, st))
        print(f"{name:30} | {op:>3} | {summary(e_nn)} | {e_ls.mean():.0e}")
