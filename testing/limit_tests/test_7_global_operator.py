"""
LIMIT 7 - Global properties a PDE solver needs: conservation and stability.

NeMDO predicts each stencil on its own; nothing ties w_ij to w_ji.
 (a) Conservation: SPH makes w_ij = -w_ji, which is why it conserves momentum.
     Without it, the sum over all nodes of d(phi)/dx for a periodic phi (= the
     integral of a derivative over a period, exactly 0) is not 0.
 (b) Stability: for du/dt = -D_x u (advection) and du/dt = L u (diffusion), an
     eigenvalue with POSITIVE real part is a mode that grows however small the step.
The paper (Appendix E.2) reports no growing Laplacian modes on a non-periodic
cloud; this checks a periodic one with no boundaries at all.

How the repo code is used: the periodic cloud is copied into a 3x3 tiling, and the
repo's gnn_weights() / LABFM evaluate only the central copy (they only process nodes
inside [-0.5, 0.5]^2), so every stencil wraps around. The matrices are then built as
in the paper's Appendix B.3.2: G[i,j] = w_ij, G[i,i] = -sum_j w_ij.
LABFM is a reference only: it is not antisymmetric or guaranteed stable either.

Runtime: ~1-2 minutes (dense eigenvalues of 900x900 matrices).
"""
import numpy as np
from scipy.spatial import cKDTree
from repo_tools import nemdo, labfm, random_matrix

n, eps = 30, 1.0
s = 1.0 / n
g = (np.arange(n) + 0.5) * s
X, Y = np.meshgrid(g, g)
X = X + random_matrix(1, X.shape, s, eps)
Y = Y + random_matrix(2, Y.shape, s, eps)
base = np.column_stack([X.ravel(), Y.ravel()]) % 1.0 - 0.5          # one period in [-0.5, 0.5)
tiled = np.concatenate([base + [i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
lookup = cKDTree(base + 0.5, boxsize=1.0)                            # wrapped point -> index in base
index_of = lambda p: lookup.query((np.asarray(p) + 0.5) % 1.0)[1]

phi = np.sin(2 * np.pi * base[:, 0]) * np.cos(2 * np.pi * base[:, 1]) + np.cos(4 * np.pi * base[:, 0])


def assemble(w, neigh_xy):
    G = np.zeros((len(base), len(base)))
    for node, offsets in neigh_xy.items():
        i = index_of(node)
        cols = index_of(np.array(node) + offsets)
        np.add.at(G[i], cols, w[node])
        G[i, i] -= w[node].sum()
    return G


for name, out in [("NeMDO", nemdo(tiled, s)), ("LABFM", labfm(tiled, s))]:
    wx, wl, nxy = out
    Dx, L = assemble(wx, nxy), assemble(wl, nxy)
    W = Dx - np.diag(np.diag(Dx))
    dphi = Dx @ phi
    eig_L = np.linalg.eigvals(L)
    print(f"\n{name}")
    print(f"  ||W + W^T|| / ||W||               (0 = antisymmetric, like SPH): {np.linalg.norm(W + W.T) / np.linalg.norm(W):.2e}")
    print(f"  |sum_i dphi/dx| / sum_i |dphi/dx|  (0 = conservative)          : {abs(dphi.sum()) / np.abs(dphi).sum():.2e}")
    print(f"  max Re(eig) of -D_x, advection     (> 0 = growing modes)       : {np.linalg.eigvals(-Dx).real.max():+.3e}")
    print(f"  max Re(eig) of  L,   diffusion     (> 0 = growing modes)       : {eig_L.real.max():+.3e}")
    print(f"     for scale, largest |eig| of L = {np.abs(eig_L).max():.2e}")
