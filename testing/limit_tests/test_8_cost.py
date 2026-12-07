"""
LIMIT 8 - The speed-up over LABFM depends on how LABFM is implemented.

The paper reports NeMDO ~10x faster than LABFM (Fig. 4). In this repo LABFM
(testing/functions/labfm_operator.py, calc_weights) builds every matrix with
pure-Python loops over nodes, neighbours AND monomials, while NeMDO runs one batched
PyTorch call. For p = 2 the classical work per node is a 5x5 linear solve, which is
very cheap if it is batched too.

This script times, on the SAME stencils:
  1. NeMDO batched forward pass (d/dx model)
  2. A batched NumPy weighted least-squares solve (Wendland C2 weights, like LABFM/GMLS)
     - meets the moments EXACTLY
and prints the moment error of each, so you see cost AND accuracy.
Optionally (RUN_REPO_LABFM = True) it also times the repo's own loop-based LABFM.

Look for: the batched classical solve being as fast or faster than NeMDO while
being exact. (CPU only. On a GPU NeMDO will be faster; the classical solve can also
run batched on a GPU, e.g. with torch.linalg.solve.)
"""
import os
import time
import numpy as np
import torch
from nemdo_helper import (perturbed_grid_stencils, nemdo_weights, monomials, moment_error,
                          TARGET, TESTING_DIR)

N = 10_000
RUN_REPO_LABFM = True
torch.set_num_threads(os.cpu_count())

st = perturbed_grid_stencils(N, eps=0.5, seed=8)


def batched_wls(op, stencils):
    """w = W M^T (M W M^T)^{-1} c  for every stencil at once (Wendland C2 weighting)."""
    r = np.linalg.norm(stencils, axis=2)
    z = r.max(axis=1, keepdims=True)
    q = 2 * r / (z * 1.0001)                                    # q in [0, 2)
    Wd = (1 - q / 2) ** 4 * (2 * q + 1)                         # (N, K)
    M = monomials(stencils / z[..., None])                      # (N, 5, K)
    A = np.einsum("nmk,nk,nlk->nml", M, Wd, M)                  # (N, 5, 5)
    psi = np.linalg.solve(A, np.broadcast_to(TARGET[op], (len(stencils), 5))[..., None])[..., 0]
    w = Wd * np.einsum("nmk,nm->nk", M, psi)
    return w / z ** {"x": 1, "lap": 2}[op]


nemdo_weights("x", st[:10]); batched_wls("x", st[:10])        # warm-up

t = time.perf_counter(); w_nn = nemdo_weights("x", st); t_nn = time.perf_counter() - t
t = time.perf_counter(); w_ls = batched_wls("x", st);   t_ls = time.perf_counter() - t

print(f"{N} stencils of 35 nodes, d/dx weights")
print(f"  NeMDO (batched torch, CPU)  : {t_nn:7.3f} s   moment error {moment_error('x', st, w_nn).mean():.1e}")
print(f"  batched weighted LSQ (numpy): {t_ls:7.3f} s   moment error {moment_error('x', st, w_ls).mean():.1e}")

if RUN_REPO_LABFM:
    os.chdir(TESTING_DIR)                     # repo code uses relative paths
    from functions.nodes import create_nodes, calc_h
    from functions.labfm_operator import calc_weights
    total_nodes = 50
    sp = 1.0 / (total_nodes - 1)
    h = calc_h(sp, 2)
    coords, n_in = create_nodes(total_nodes, sp, h)
    t = time.perf_counter(); calc_weights(coords, 2, h, total_nodes); t_rep = time.perf_counter() - t
    print(f"  repo LABFM (python loops)   : {t_rep:7.3f} s for only {n_in} nodes "
          f"-> ~{t_rep / n_in * N:.1f} s per {N}")
