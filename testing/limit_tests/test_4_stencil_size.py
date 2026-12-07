"""
LIMIT 4 - Fixed stencil size, but no error if you use another one.

The paper's Limitations section says each model is trained for one stencil size
(35 for nemdo_x / nemdo_lap). The GNN, however, accepts any number of nodes, so a
solver with adaptive neighbour lists (or a node near a boundary that has fewer
neighbours) gets weights back silently. This test shows how wrong they are.

Look for: the error is lowest at K = 35 and climbs on both sides, with no warning.
Least-squares works for any K >= 6.
"""
from nemdo_helper import perturbed_grid_stencils, nemdo_weights, lsq_weights, moment_error, summary

N = 300
print(f"{'K':>3} | {'op':>3} | NeMDO moment error           | least-squares")
for K in [12, 20, 28, 35, 42, 50, 70]:
    st = perturbed_grid_stencils(N, eps=1.0, K=K, seed=4)
    for op in ["x", "lap"]:
        e_nn = moment_error(op, st, nemdo_weights(op, st))
        e_ls = moment_error(op, st, lsq_weights(op, st))
        tag = "  <- trained size" if K == 35 else ""
        print(f"{K:3d} | {op:>3} | {summary(e_nn)} | {e_ls.mean():.0e}{tag}")
