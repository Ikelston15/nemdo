"""
LIMIT 5 - Boundaries: one-sided stencils were never in training.

Every training stencil is fully surrounded. The paper's tests avoid walls
(periodic Taylor-Green; create_nodes() pads the domain so no stencil reaches an edge).
Here the cloud is cut at x = -0.5 and y = -0.5, leaving a bottom wall, a left wall
and a corner, and the repo's gnn_weights() and LABFM are run on it as is.

Search radii are widened so enough nodes are found next to the wall:
NeMDO h = 4s (weights unchanged, still the 35 nearest; with the repo's 2s a corner
node has ~12 nodes in range and gnn_weights() crashes); LABFM h = 2s (its default
1.5s leaves a corner with ~7 nodes for 5 conditions).

Look for: wall and corner errors orders of magnitude above the interior.
(Your fork's training_bc/ module targets this case.)
"""
import numpy as np
from repo_tools import grid_cloud, nemdo, labfm, moment_errors, summary

coords, s = grid_cloud(30, 1.0, pad=12)
coords = coords[(coords[:, 0] >= -0.5) & (coords[:, 1] >= -0.5)]   # walls at x=-0.5, y=-0.5


def by_region(nxy, ex, el):
    p = np.array(list(nxy)) + 0.5            # distance from each wall
    dx, dy, far = p[:, 0], p[:, 1], 6 * s
    regions = {
        "interior":           (dx > far) & (dy > far),
        "1 row in from wall": (dy >= 0.5 * s) & (dy < 1.5 * s) & (dx > far),
        "on wall":            (dy < 0.5 * s) & (dx > far),
        "corner":             (dx < 1.5 * s) & (dy < 1.5 * s),
    }
    return {k: (ex[m], el[m], m.sum()) for k, m in regions.items()}


wx, wl, nxy = nemdo(coords, s, h=4 * s)
nn = by_region(nxy, *moment_errors(wx, wl, nxy, s))
lb = labfm(coords, s, h=2 * s)
lbr = by_region(lb[2], *moment_errors(*lb, s)) if lb else None

print(f"{'region':20} | {'nodes':>5} | {'op':>3} | NeMDO moment error           | LABFM")
for region, (ex, el, n) in nn.items():
    for op, e, j in [("x", ex, 0), ("lap", el, 1)]:
        ref = f"{lbr[region][j].mean():.0e}" if lbr else "failed"
        print(f"{region:20} | {n:5d} | {op:>3} | {summary(e)} | {ref}")
