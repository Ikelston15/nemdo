"""
LIMIT 7 - Global properties a PDE solver needs: conservation and stability.

NeMDO predicts weights one stencil at a time. Nothing ties w_ij (node i looking at j)
to w_ji (node j looking at i). Two consequences, tested on a PERIODIC disordered
cloud (so there are no boundaries at all):

 (a) Conservation. SPH gradients are built antisymmetric (w_ij = -w_ji), which is why
     SPH conserves momentum exactly. A non-antisymmetric operator does not: the sum
     over all nodes of d(phi)/dx for a periodic phi should be 0 (it is the integral of
     a derivative over a period) and will not be.
 (b) Stability. Assemble the global matrices D_x and L. For advection du/dt = -D_x u and
     diffusion du/dt = L u, any eigenvalue with POSITIVE real part is a mode that grows
     without bound in time, however small the time step.

The least-squares operator is shown for reference: it is not antisymmetric or
guaranteed stable either. The point is that NeMDO gives no guarantee here, and the
test lets you check the paper's claim (Appendix E.2) that it is the most stable.

Runtime: ~1-2 min (dense eigenvalues of 900x900 matrices).
"""
import numpy as np
from scipy.spatial import cKDTree
from nemdo_helper import nemdo_weights, lsq_weights, K_PAPER

n, eps = 30, 1.0                          # 30x30 nodes on the unit torus, training noise level
s = 1.0 / n
rng = np.random.default_rng(7)
g = (np.arange(n) + 0.5) * s
X, Y = np.meshgrid(g, g)
pts = (np.column_stack([X.ravel(), Y.ravel()]) + rng.uniform(-eps * s / 2, eps * s / 2, (n * n, 2))) % 1.0

tree = cKDTree(pts, boxsize=1.0)
_, nbr = tree.query(pts, k=K_PAPER)        # nbr[:, 0] is the node itself
off = pts[nbr] - pts[:, None, :]
off -= np.round(off)                       # periodic minimum-image offsets
off[:, 0] = 0.0

phi = np.sin(2 * np.pi * pts[:, 0]) * np.cos(2 * np.pi * pts[:, 1]) + np.cos(4 * np.pi * pts[:, 0])


def assemble(w):
    """(D phi)_i = sum_j (phi_j - phi_i) w_ij  ->  dense matrix."""
    N = len(pts)
    D = np.zeros((N, N))
    rows = np.repeat(np.arange(N), K_PAPER)
    np.add.at(D, (rows, nbr.ravel()), w.ravel())
    D[np.arange(N), np.arange(N)] -= w.sum(1)
    return D


for name, fn in [("NeMDO", nemdo_weights), ("least-squares", lsq_weights)]:
    Dx, L = assemble(fn("x", off)), assemble(fn("lap", off))
    off_diag = Dx - np.diag(np.diag(Dx))
    antisym = np.linalg.norm(off_diag + off_diag.T) / np.linalg.norm(off_diag)
    dphi = Dx @ phi
    cons = abs(dphi.sum()) / np.abs(dphi).sum()
    adv = np.linalg.eigvals(-Dx).real.max()
    dif = np.linalg.eigvals(L).real.max()
    print(f"\n{name}")
    print(f"  ||W + W^T|| / ||W||   (0 = antisymmetric, like SPH)      : {antisym:.2e}")
    print(f"  |sum_i dphi/dx| / sum_i |dphi/dx|  (0 = conservative)     : {cons:.2e}")
    print(f"  max Re(eig) advection  -D_x  (> 0 means growing modes)   : {adv:+.3e}")
    print(f"  max Re(eig) diffusion   L    (> 0 means growing modes)   : {dif:+.3e}")
    print(f"     (for scale: largest |eig| of L = {np.abs(np.linalg.eigvals(L)).max():.2e})")
