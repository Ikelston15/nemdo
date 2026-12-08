"""
LIMIT 2 - No rotation equivariance.

The network is not built to be rotation-equivariant, and every training stencil
comes from an axis-aligned grid. This test rotates the WHOLE node cloud by an angle
and runs the repo's gnn_weights() on it. A rotated cloud is physically the same
geometry, so a consistent operator (LABFM) has the same error at every angle by
construction; NeMDO's error should not change either if it is truly robust.

Look for: a max/min ratio across angles well above 1.
"""
import numpy as np
from repo_tools import grid_cloud, nemdo, moment_errors

for eps in [0.0, 0.5, 1.0]:                      # 0.0 = rotated perfect lattice
    base, s = grid_cloud(30, eps, pad=15)        # extra padding so the rotated cloud still covers the box
    print(f"\n--- eps/s = {eps} ---\n{'angle':>6} | {'d/dx error':>10} | {'Lap error':>10}")
    res = {"x": [], "lap": []}
    for deg in [0, 10, 22.5, 30, 45, 60, 90]:
        t = np.radians(deg)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        coords = base @ R.T
        ex, el = moment_errors(*nemdo(coords, s), s)
        res["x"].append(ex.mean()); res["lap"].append(el.mean())
        print(f"{deg:6.1f} | {ex.mean():10.2e} | {el.mean():10.2e}")
    for op, v in res.items():
        print(f"  {op}: max/min over angles = {max(v) / min(v):.1f}x")
