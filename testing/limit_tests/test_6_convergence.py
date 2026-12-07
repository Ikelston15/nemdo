"""
LIMIT 6 - Not a convergent method: error floor for d/dx, divergence for the Laplacian.

NeMDO only meets the Taylor moments to ~1e-4 (Table 1), it does not meet them
exactly. Write the leftover first-moment error as r1. Then the error of a learned
operator on a smooth field f behaves like

    d/dx error      ~ r1 * |grad f|                -> stops falling (floor) as s -> 0
    Laplacian error ~ r1 * |grad f| / s            -> GROWS as s -> 0

The paper reports this (Fig. 2, "saturates ... then grows as O(1/s)"), but it means
refinement cannot be used to control error, which is what "consistent method"
normally means. Here we measure it on ONE smooth function at ONE point, with
stencils shrunk from s = 1e-1 to s = 1e-5. Exact least-squares weights (same p=2
constraints) are shown next to it: d/dx error falls like s^2, Laplacian like s.

Look for: NeMDO d/dx flattening out and NeMDO Laplacian error rising at small s.
"""
import numpy as np
from nemdo_helper import perturbed_grid_stencils, nemdo_weights, lsq_weights

N = 200
p0 = np.array([0.3, 0.2])                       # evaluation point


def f(p):                                       # smooth test field with a nonzero gradient
    x, y = p[..., 0], p[..., 1]
    return np.exp(0.7 * x) * np.cos(1.3 * y) + x * y


fx = 0.7 * np.exp(0.7 * p0[0]) * np.cos(1.3 * p0[1]) + p0[1]
lap = (0.7**2 - 1.3**2) * np.exp(0.7 * p0[0]) * np.cos(1.3 * p0[1])

unit = perturbed_grid_stencils(N, eps=0.5, seed=6)  # eps 0.5 like the paper's Fig. 2
W = {(m, op): fn(op, unit) for m, fn in [("nn", nemdo_weights), ("ls", lsq_weights)]
     for op in ["x", "lap"]}                     # weights for spacing s = 1

print(f"{'s':>7} | {'NeMDO d/dx':>10} | {'lsq d/dx':>9} | {'NeMDO Lap':>10} | {'lsq Lap':>9}   (relative error, mean over stencils)")
for s in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5]:
    st = unit * s
    df = f(p0 + st) - f(p0)                     # (N, K)
    row = []
    for m in ["nn", "ls"]:
        ex = np.abs((df * W[(m, "x")] / s).sum(1) - fx).mean() / abs(fx)
        el = np.abs((df * W[(m, "lap")] / s**2).sum(1) - lap).mean() / abs(lap)
        row.append((ex, el))
    print(f"{s:7.0e} | {row[0][0]:10.2e} | {row[1][0]:9.2e} | {row[0][1]:10.2e} | {row[1][1]:9.2e}")
