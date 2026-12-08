"""
Thin wrappers around the repo's OWN code in testing/. Every test imports this.

Repo functions used (nothing re-implemented):
    functions/nemdo_operator.py  gnn_weights()   NeMDO weights (loads nemdo_x.pth, nemdo_lap.pth)
    functions/labfm_operator.py  calc_weights()  LABFM p=2, the paper's classical baseline
    functions/moments.py         calc_moments()  Taylor-moment check (Table 1 quantity)
    functions/nodes.py           random_matrix() the paper's node jitter

These need, unchanged: testing/functions/, testing/models/ (with trained_model/*.pth)
and testing/classes/ (test 6). Install testing/requirements.txt.

gnn_weights() opens 'models/trained_model/...' with a RELATIVE path, so this file
changes the working directory to testing/. Run tests from anywhere:
    python testing/limit_tests/test_1_disorder.py
"""
import os
import sys

import numpy as np

TESTING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTING_DIR)
os.chdir(TESTING_DIR)

from functions.nemdo_operator import gnn_weights   # noqa: E402
from functions.labfm_operator import calc_weights  # noqa: E402
from functions.moments import calc_moments         # noqa: E402
from functions.nodes import random_matrix          # noqa: E402

# Exact moments of a true operator, monomials [x, y, x^2/2, xy, y^2/2]
TARGET_X = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
TARGET_LAP = np.array([0.0, 0.0, 1.0, 0.0, 1.0])


def count_in_box(coords):
    """Nodes the repo evaluates: those inside [-0.5, 0.5]^2 (same test as the repo)."""
    return int(np.all(np.abs(coords) <= 0.5, axis=1).sum())


def grid_cloud(n, eps, pad=8, seed=1):
    """
    The repo's create_nodes() with the disorder level as a parameter
    (create_nodes() hard-codes it at 0.5). n nodes per side in [-0.5, 0.5],
    spacing s = 1/(n-1), `pad` extra rows outside, jitter from random_matrix().
    """
    s = 1.0 / (n - 1)
    g = np.linspace(-0.5 - pad * s, 0.5 + pad * s, n + 2 * pad)
    X, Y = np.meshgrid(g, g)
    X = X + random_matrix(seed, X.shape, s, eps)
    Y = Y + random_matrix(seed + 1, Y.shape, s, eps)
    return np.column_stack([X.ravel(), Y.ravel()]), s


def nemdo(coords, s, h=None):
    """
    Repo's gnn_weights(). Returns (w_x, w_lap, neigh_xy) dicts keyed by node.
    h only sets the search radius (2h); the 35 nearest inside it are kept, so a larger
    h gives the SAME weights as long as 35 nodes fit. Repo default: h = 2s.
    """
    h = 2 * s if h is None else h
    try:
        wx, wl, _, _, neigh_xy = gnn_weights(coords, h, "cloud", count_in_box(coords))
    except RuntimeError as e:
        raise RuntimeError("gnn_weights failed: some node has fewer than 35 neighbours "
                           f"within 2h = {2 * h / s:.1f}s. Pass a larger h.") from e
    return wx, wl, neigh_xy


def labfm(coords, s, h=None):
    """Repo's LABFM (p=2). Returns (w_x, w_lap, neigh_xy), or None if a local
    system is singular. Repo default: h = 1.5s (search radius 3s)."""
    h = 1.5 * s if h is None else h
    try:
        wx, _, wl, _, neigh_xy = calc_weights(coords, 2, h, "cloud")
    except np.linalg.LinAlgError:
        return None
    return wx, wl, neigh_xy


def moment_errors(wx, wl, neigh_xy, s):
    """
    Repo's calc_moments() minus the exact targets.
    Returns two (n_nodes, 5) arrays |moment - target| (d/dx, Laplacian).
    Distances are scaled by h = 2s, as the repo does for NeMDO.
    """
    mx, ml = calc_moments(neigh_xy, wx, wl, 2 * s)
    return np.abs(mx - TARGET_X), np.abs(ml - TARGET_LAP)


def summary(err):
    """Average the 5 moment errors per node; report mean and worst node."""
    per_node = err.mean(axis=1)
    return f"mean {per_node.mean():.2e}  worst {per_node.max():.2e}"
