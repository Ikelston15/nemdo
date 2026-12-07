"""
Shared helper for the limit tests. Every test script imports this file.

It needs these files from the repo, at their usual paths (testing/ folder):
    testing/models/preproc.py               (load_gnn)
    testing/models/nemdo_x_and_lap.py       (network architecture)
    testing/models/trained_model/nemdo_x.pth    (d/dx model from the paper)
    testing/models/trained_model/nemdo_lap.pth  (Laplacian model from the paper)

Install testing/requirements.txt (torch + torch_geometric + numpy + scipy).
Run any test from anywhere, e.g.  python testing/limit_tests/test_1_disorder.py
"""
import os
import sys
from math import factorial

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TESTING_DIR = os.path.dirname(HERE)
sys.path.insert(0, TESTING_DIR)
from models.preproc import load_gnn  # noqa: E402  (repo file)

# Target moments for p = 2.  Monomial order: [x, y, x^2/2, xy, y^2/2]
TARGET = {
    "x":   np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
    "lap": np.array([0.0, 0.0, 1.0, 0.0, 1.0]),
}
DERIV_ORDER = {"x": 1, "lap": 2}   # weights are rescaled by z^-order
K_PAPER = 35                       # stencil size the shipped models were trained on

_models = {}


def load_model(op):
    """op = 'x' or 'lap'. Loads the paper's trained checkpoint."""
    if op not in _models:
        path = os.path.join(TESTING_DIR, "models", "trained_model", f"nemdo_{op}.pth")
        model, _ = load_gnn(path, "x_and_lap")
        model.eval()
        _models[op] = model
    return _models[op]


def nemdo_weights(op, stencils):
    """
    NeMDO weights for a batch of stencils, built exactly as in
    testing/functions/nemdo_operator.py (star graph, centre = row 0,
    positions normalised by the furthest neighbour z, weights rescaled by z^-m).

    stencils: array (B, K, 2) of offsets x_j - x_i. Row 0 must be the centre (0, 0).
    returns:  array (B, K) of physical weights.
    """
    stencils = np.asarray(stencils, dtype=float)
    if stencils.ndim == 2:
        stencils = stencils[None]
    B, K, _ = stencils.shape
    z = np.linalg.norm(stencils, axis=2).max(axis=1)          # (B,)
    x = torch.tensor((stencils / z[:, None, None]).reshape(-1, 2), dtype=torch.float32)

    nb = torch.arange(1, K)
    one = torch.cat([torch.stack([nb, torch.zeros_like(nb)]),      # neighbour -> centre
                     torch.stack([torch.zeros_like(nb), nb])], 1)  # centre -> neighbour
    offs = (torch.arange(B) * K).repeat_interleave(one.shape[1])
    edge_index = one.repeat(1, B) + offs
    batch = torch.arange(B).repeat_interleave(K)

    with torch.no_grad():
        out = load_model(op)(x, edge_index, batch).view(B, K).double().numpy()
    return out / z[:, None] ** DERIV_ORDER[op]


def monomials(stencils):
    """Taylor monomials (B, 5, K): [dx, dy, dx^2/2, dx*dy, dy^2/2]."""
    s = np.asarray(stencils, dtype=float)
    if s.ndim == 2:
        s = s[None]
    dx, dy = s[..., 0], s[..., 1]
    return np.stack([dx, dy, dx**2 / 2, dx * dy, dy**2 / 2], axis=1)


def moment_error(op, stencils, weights):
    """
    |sum_j X_j w_j - M_target| in NORMALISED units (same metric as Table 1 of the
    paper, ~1e-4 for in-distribution stencils). Returns (B, 5).
    """
    s = np.asarray(stencils, dtype=float)
    if s.ndim == 2:
        s = s[None]
    z = np.linalg.norm(s, axis=2).max(axis=1)
    sn = s / z[:, None, None]
    wn = weights * z[:, None] ** DERIV_ORDER[op]
    mom = np.einsum("bmk,bk->bm", monomials(sn), wn)
    return np.abs(mom - TARGET[op])


def lsq_weights(op, stencils):
    """
    Classical reference: minimum-norm weights that satisfy the p=2 moments EXACTLY
    (same constraint NeMDO is trained on, solved directly). Returns (B, K).
    """
    s = np.asarray(stencils, dtype=float)
    if s.ndim == 2:
        s = s[None]
    z = np.linalg.norm(s, axis=2).max(axis=1)
    M = monomials(s / z[:, None, None])                        # (B, 5, K)
    w = np.stack([np.linalg.pinv(Mb) @ TARGET[op] for Mb in M])
    return w / z[:, None] ** DERIV_ORDER[op]


def perturbed_grid_stencils(n_stencils, eps=1.0, K=K_PAPER, s=1.0, seed=0):
    """
    Stencils from the paper's training distribution: a Cartesian grid of spacing s,
    every node shifted by U[-eps*s/2, eps*s/2] per coordinate (eps = eps/s_u in the paper,
    trained at 1.0). Takes the K nearest nodes to a (perturbed) centre node.
    """
    rng = np.random.default_rng(seed)
    g = np.arange(-6, 7) * s
    X, Y = np.meshgrid(g, g)
    grid = np.column_stack([X.ravel(), Y.ravel()])
    centre_idx = np.argmin(np.linalg.norm(grid, axis=1))
    out = []
    for _ in range(n_stencils):
        pts = grid + rng.uniform(-eps * s / 2, eps * s / 2, grid.shape)
        out.append(k_nearest(pts - pts[centre_idx], K))
    return np.array(out)


def k_nearest(offsets, K):
    """Keep the K points nearest the origin; the origin (centre) ends up in row 0."""
    d = np.linalg.norm(offsets, axis=1)
    order = np.argsort(d, kind="stable")[:K]
    return offsets[order]


def summary(err):
    """Mean over stencils of the mean moment error, plus the worst stencil."""
    per_stencil = err.mean(axis=1)
    return f"mean {per_stencil.mean():.2e}   worst {per_stencil.max():.2e}"
