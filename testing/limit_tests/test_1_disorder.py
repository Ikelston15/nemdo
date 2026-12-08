"""
LIMIT 1 - Particle disorder outside the training level.

The shipped models were trained at one disorder level, eps/s = 1.0, and give no
warning when used at another. The repo's create_nodes() fixes the noise at 0.5, so
grid_cloud() (repo_tools.py) is the same routine with eps as a parameter.

NeMDO = repo gnn_weights(); reference = repo LABFM, which meets the moments exactly.

Look for: NeMDO error climbing above eps/s = 1.0, and the eps = 0 row (perfect grid:
the 35-nearest cut splits the ring of 8 nodes at distance sqrt(10)*s, so the stencil
is lopsided and depends on how ties are broken).
"""
from repo_tools import grid_cloud, nemdo, labfm, moment_errors, summary

print(f"{'eps/s':>5} | {'op':>3} | NeMDO moment error           | LABFM")
for eps in [0.0, 0.25, 0.5, 1.0, 1.25, 1.5, 2.0]:
    coords, s = grid_cloud(30, eps)
    nx, nl = moment_errors(*nemdo(coords, s), s)
    lx, ll = moment_errors(*labfm(coords, s), s)
    tag = "  <- training level" if eps == 1.0 else ""
    print(f"{eps:5.2f} | {'x':>3} | {summary(nx)} | {lx.mean():.0e}{tag}")
    print(f"{'':5} | {'lap':>3} | {summary(nl)} | {ll.mean():.0e}")
