"""
LIMIT 2 - No rotation equivariance.

The paper says the network is "not explicitly rotation-equivariant"; rotational
robustness is only hoped for from noisy training data. Training stencils all come
from an AXIS-ALIGNED grid, so the network may have learned the grid's orientation.

This test takes the SAME stencils and rotates them by an angle theta. The geometry
is physically identical, so a consistent operator has the same moment error at every
angle (the least-squares column shows this). NeMDO's error changes with the angle.

Look for: error at 45 deg (or 22.5 deg) well above the error at 0 deg, i.e. a
"max/min" ratio well above 1.
"""
import numpy as np
from nemdo_helper import perturbed_grid_stencils, nemdo_weights, lsq_weights, moment_error

N = 300
for eps in [0.0, 0.5, 1.0]:                      # 0.0 = rotated perfect lattice
    base = perturbed_grid_stencils(N, eps=eps, seed=2)
    print(f"\n--- eps/s = {eps} ---")
    print(f"{'angle':>6} | {'d/dx error':>10} | {'Lap error':>10} | {'lsq d/dx':>8}")
    res = {"x": [], "lap": []}
    for deg in [0, 10, 22.5, 30, 45, 60, 90]:
        t = np.radians(deg)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        st = base @ R.T
        ex = moment_error("x", st, nemdo_weights("x", st)).mean()
        el = moment_error("lap", st, nemdo_weights("lap", st)).mean()
        els = moment_error("x", st, lsq_weights("x", st)).mean()
        res["x"].append(ex); res["lap"].append(el)
        print(f"{deg:6.1f} | {ex:10.2e} | {el:10.2e} | {els:8.1e}")
    for op in res:
        print(f"  {op}: max/min error over angles = {max(res[op]) / min(res[op]):.1f}x")
