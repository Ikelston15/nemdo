"""
LIMIT 6 - Not a convergent method: error floor for d/dx, growth for the Laplacian.

NeMDO meets the Taylor moments only to ~1e-4, never exactly. The leftover first
moment adds an error ~ r1 * |grad f| to d/dx that does not shrink with spacing s
(a floor), and ~ r1 * |grad f| / s to the Laplacian, which GROWS as s -> 0.
The paper shows this (Fig. 2: "saturates ... then grows as O(1/s)").

This is the repo's own convergence pipeline, classes/simulation.py run(), unchanged:
test function from functions/p_test_function.py, disorder eps/s = 0.5 (fixed in
create_nodes()), NeMDO ('models') vs LABFM p=2 (2).

Look for: LABFM errors falling steadily; NeMDO d/dx flattening and NeMDO Laplacian
turning upward at small s.
Runtime: a few minutes. Add 400 to SIZES for the paper's finest grid (much slower).
"""
import numpy as np
import repo_tools                            # sets path and working directory
from classes.simulation import run           # repo

SIZES = [10, 20, 50, 100, 200]
res = run(SIZES * 2, ["models"] * len(SIZES) + [2] * len(SIZES))

f = lambda v: float(np.squeeze(v))
print(f"\n{'s':>8} | {'NeMDO d/dx':>10} | {'LABFM d/dx':>10} | {'NeMDO Lap':>10} | {'LABFM Lap':>10}   (relative L2 error)")
for n in SIZES:
    g, l = res[(n, "models")], res[(n, 2)]
    print(f"{1 / (n - 1):8.1e} | {f(g.dx_l2):10.2e} | {f(l.dx_l2):10.2e} | "
          f"{f(g.laplace_l2):10.2e} | {f(l.laplace_l2):10.2e}")
