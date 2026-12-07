"""
LIMIT 1 - Particle disorder outside the training level.

The shipped models were trained on one disorder level, eps/s = 1.0. Nothing in the
model stops you using it on stencils that are more (or less) disordered, and it
gives no warning. This test sweeps eps/s from 0 (perfect grid) to 2.0 and reports
the moment (consistency) error. The classical least-squares solve is shown as a
reference: it meets the moments exactly at every level.

Look for: error growing quickly once eps/s > 1.0.
Also look at eps/s = 0: a perfect grid is the easiest case for a classical method,
but the 35-nearest-neighbour cut-off splits the ring of 8 nodes at distance sqrt(10),
so the stencil is lopsided, and it never appears in training (training noise is 1.0).
"""
from nemdo_helper import (perturbed_grid_stencils, nemdo_weights, lsq_weights,
                          moment_error, summary)

N = 300
print(f"{'eps/s':>6} | {'op':>3} | NeMDO moment error            | least-squares")
for eps in [0.0, 0.25, 0.5, 1.0, 1.25, 1.5, 2.0]:
    st = perturbed_grid_stencils(N, eps=eps, seed=1)
    for op in ["x", "lap"]:
        e_nn = moment_error(op, st, nemdo_weights(op, st))
        e_ls = moment_error(op, st, lsq_weights(op, st))
        tag = "  <- training level" if eps == 1.0 else ""
        print(f"{eps:6.2f} | {op:>3} | {summary(e_nn)} | {e_ls.mean():.1e}{tag}")
