"""
LIMIT 8 - The speed-up over LABFM depends on how LABFM is implemented.

The paper reports NeMDO ~10x faster than LABFM (Fig. 4) on one CPU thread, and
calls the timings "indicative rather than absolute" (Appendix E.5). The repo's LABFM
(calc_weights) builds every matrix with plain Python loops over nodes, neighbours and
monomials. For p = 2 the real classical work per node is one 5x5 solve, which is
cheap when batched.

Timed on the same cloud, one thread (as in the paper):
  1. repo gnn_weights()   - NeMDO, includes its Python graph-building loop and model loading
  2. repo calc_weights()  - LABFM as shipped
  3. a batched NumPy weighted least-squares solve (Wendland C2 weights, LABFM/GMLS-type)
     on the SAME 35-node stencils NeMDO used. This one is not in the repo: it is the
     comparison the paper does not make.
Moment errors are printed so cost and accuracy can be read together.

Look for: whether NeMDO is still faster than (3), not just than (2).
"""
import time
import numpy as np
import torch
from repo_tools import grid_cloud, nemdo, labfm, moment_errors, TARGET_X

torch.set_num_threads(1)
coords, s = grid_cloud(50, 0.5)                 # 50x50 nodes, eps/s = 0.5 as in Fig. 4


def batched_wls(neigh_xy):
    st = np.stack(list(neigh_xy.values()))                      # (N, 35, 2)
    r = np.linalg.norm(st, axis=2)
    z = r.max(axis=1, keepdims=True)
    q = 2 * r / (z * 1.0001)
    Wd = (1 - q / 2) ** 4 * (2 * q + 1)                         # Wendland C2, (N, K)
    dx, dy = st[..., 0] / z, st[..., 1] / z
    M = np.stack([dx, dy, dx**2 / 2, dx * dy, dy**2 / 2], 1)    # (N, 5, K)
    A = np.einsum("nmk,nk,nlk->nml", M, Wd, M)
    psi = np.linalg.solve(A, np.broadcast_to(TARGET_X, (len(st), 5))[..., None])[..., 0]
    w = Wd * np.einsum("nmk,nm->nk", M, psi) / z
    return dict(zip(neigh_xy.keys(), w))


t = time.perf_counter(); wx, wl, nxy = nemdo(coords, s); t_nn = time.perf_counter() - t
t = time.perf_counter(); lx, ll, lxy = labfm(coords, s); t_lb = time.perf_counter() - t
t = time.perf_counter(); bx = batched_wls(nxy); t_bw = time.perf_counter() - t

err = lambda w, xy: moment_errors(w, w, xy, s)[0].mean()       # d/dx error only
print(f"\n{len(nxy)} nodes, d/dx weights, 1 CPU thread")
print(f"  repo NeMDO  gnn_weights (x AND Laplacian) : {t_nn:7.2f} s   moment error {err(wx, nxy):.1e}")
print(f"  repo LABFM  calc_weights (x, y, Laplacian): {t_lb:7.2f} s   moment error {err(lx, lxy):.1e}")
print(f"  batched weighted LSQ (x only)              : {t_bw:7.2f} s   moment error {err(bx, nxy):.1e}")
print("  Note: the repo calls compute several operators at once; batched LSQ adds\n"
      "  y and Laplacian for about the cost of one more right-hand side each.")
