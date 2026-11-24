"""NeMDO weights with a configurable stencil size and timing.

Each operator (d/dx, Laplacian) is described by a ``NemdoOperator``: the checkpoint,
the stencil size K it was trained with, and its architecture. A ``NemdoConfig``
pairs one d/dx operator with one Laplacian operator (either may be ``None``), and is
what you put in ``kernel_list`` to run a non-default NeMDO in ``classes/simulation``.

K is not stored in the checkpoints, so it must be given here. Using a K other than
the one a model was trained with runs, but the weights will not be consistent.
"""
from dataclasses import dataclass
from typing import Optional
import logging
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from models.preproc import load_gnn

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NemdoOperator:
    path: str                    # checkpoint (.pth) written by training/main_train_gpu.py
    k: int                       # stencil size the model was trained with (includes centre node)
    model_class: str = 'auto'    # 'auto', 'x_and_lap', 'nemdo_1', 'nemdo_2' or 'nemdo'


@dataclass(frozen=True)
class NemdoConfig:
    x: Optional[NemdoOperator] = None
    laplace: Optional[NemdoOperator] = None
    label: str = ''              # used in plots, tables and as the results key

    def __post_init__(self):
        if self.x is None and self.laplace is None:
            raise ValueError("NemdoConfig needs at least one of x / laplace")

    def __str__(self):
        if self.label:
            return self.label
        parts = []
        if self.x is not None:
            parts.append(f"x K={self.x.k}")
        if self.laplace is not None:
            parts.append(f"lap K={self.laplace.k}")
        return "NeMDO (" + ", ".join(parts) + ")"


# The shipped checkpoints and the K each was trained with.
PRETRAINED = {
    'nemdo_x':   NemdoOperator('models/trained_model/nemdo_x.pth',   35, 'x_and_lap'),
    'nemdo_lap': NemdoOperator('models/trained_model/nemdo_lap.pth', 35, 'x_and_lap'),
    'nemdo_1':   NemdoOperator('models/trained_model/nemdo_1.pth',   10, 'nemdo_1'),    # d/dx only
    'nemdo_2':   NemdoOperator('models/trained_model/nemdo_2.pth',   15, 'nemdo_2'),    # d/dx only
}

# What the paper's main experiments use, and what kernel 'models' maps to.
DEFAULT_CONFIG = NemdoConfig(x=PRETRAINED['nemdo_x'], laplace=PRETRAINED['nemdo_lap'], label='models')


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def required_h(k: int, s: float, h_default: float, safety: float = 1.3) -> float:
    """Smallest h (search radius is 2h) that holds about ``safety * k`` nodes at spacing s.

    Returns h_default whenever that is already enough, so the shipped K=35 setup keeps
    the original node layout.
    """
    radius = s * np.sqrt(safety * k / np.pi)
    return max(h_default, radius / 2.0)


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def build_stencils(coordinates, domain_idx, tree, k, radius):
    """K nearest neighbours (centre first) of every node in domain_idx, inside radius."""
    dist, idx = tree.query(coordinates[domain_idx], k=k, distance_upper_bound=radius)
    short = ~np.isfinite(dist[:, -1])
    if short.any():
        found = np.isfinite(dist).sum(axis=1)
        raise ValueError(f"{short.sum()} of {len(domain_idx)} stencils have fewer than K={k} nodes "
                         f"within radius {radius:.4g} (smallest has {found.min()}). Increase the search "
                         f"radius (h) or use a smaller K.")
    neigh_coor = coordinates[idx]                                   # (N, K, 2)
    neigh_xy = neigh_coor - coordinates[domain_idx][:, None, :]     # (N, K, 2)
    r = dist[:, -1]                                                 # stencil radius per node
    return neigh_coor, neigh_xy, r


def _star_edges(k, n_stencils):
    """Neighbour -> centre then centre -> neighbour, for n_stencils stacked star graphs."""
    leaves = np.arange(1, k)
    zeros = np.zeros(k - 1, dtype=np.int64)
    one = np.stack([np.concatenate([leaves, zeros]),
                    np.concatenate([zeros, leaves])])               # (2, 2(K-1))
    offsets = (np.arange(n_stencils) * k)[:, None, None]            # (B, 1, 1)
    edges = (one[None] + offsets).transpose(1, 0, 2).reshape(2, -1)
    return torch.from_numpy(edges.astype(np.int64))


def _make_batches(features, k, batch_size, device):
    n = features.shape[0]
    full_edges = _star_edges(k, batch_size).to(device)
    batches = []
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        b = stop - start
        x = torch.from_numpy(features[start:stop].reshape(-1, 2).astype(np.float32)).to(device)
        edge_index = full_edges if b == batch_size else _star_edges(k, b).to(device)
        batch = torch.arange(b, device=device).repeat_interleave(k)
        batches.append((x, edge_index, batch))
    return batches


def _infer(model, batches):
    out = []
    for x, edge_index, batch in batches:
        out.append(model(x, edge_index, batch))
    return out


def predict_operator(op: NemdoOperator, coordinates, domain_idx, tree, radius, scale_power,
                     batch_size=4096, repeats=3, device='cpu', stencil_cache=None):
    """Weights for one operator, with timings.

    scale_power is 1 for a first derivative, 2 for the Laplacian (weights are predicted
    for a unit-radius stencil and rescaled by 1/r**scale_power).
    """
    device = torch.device(device)
    timing = {}

    # Stencils (kNN + normalisation). Shared between operators with the same K.
    t0 = time.perf_counter()
    if stencil_cache is not None and op.k in stencil_cache:
        neigh_coor, neigh_xy, r, features, t_stencil = stencil_cache[op.k]
    else:
        neigh_coor, neigh_xy, r = build_stencils(coordinates, domain_idx, tree, op.k, radius)
        features = neigh_xy / r[:, None, None]
        t_stencil = time.perf_counter() - t0
        if stencil_cache is not None:
            stencil_cache[op.k] = (neigh_coor, neigh_xy, r, features, t_stencil)
    timing['stencil_s'] = t_stencil

    t0 = time.perf_counter()
    batches = _make_batches(features, op.k, batch_size, device)
    _sync(device)
    timing['graph_s'] = time.perf_counter() - t0

    model, _ = load_gnn(model_class=op.model_class, path=op.path)
    model = model.to(device).eval()

    with torch.inference_mode():
        # warm-up on one batch so lazy initialisation is not timed
        _infer(model, batches[:1])
        _sync(device)

        runs = []
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            out = _infer(model, batches)
            _sync(device)
            runs.append(time.perf_counter() - t0)

    timing['inference_s'] = float(np.median(runs))
    timing['inference_runs_s'] = runs
    timing['total_s'] = timing['stencil_s'] + timing['graph_s'] + timing['inference_s']
    timing['n_params'] = count_parameters(model)
    timing['k'] = op.k
    timing['n_nodes'] = len(domain_idx)
    timing['device'] = str(device)

    w = torch.cat(out).view(len(domain_idx), op.k).cpu().numpy() / (r[:, None] ** scale_power)

    keys = [tuple(c) for c in coordinates[domain_idx]]
    weights   = dict(zip(keys, w))
    coor_dict = dict(zip(keys, neigh_coor))
    xy_dict   = dict(zip(keys, neigh_xy))
    h_dict    = dict(zip(keys, r))
    return weights, coor_dict, xy_dict, h_dict, timing


def gnn_weights(coordinates, h, total_nodes, nodes_in_domain, config: NemdoConfig = DEFAULT_CONFIG,
                batch_size=4096, repeats=3, device='cpu'):
    """NeMDO weights for every node inside [-0.5, 0.5]^2.

    Returns a dict with, for each operator present in ``config`` ('x', 'laplace'):
    weights, neigh_coor, neigh_xy, h (stencil radius per node) and timing.
    """
    tree = cKDTree(coordinates)
    inside = np.all(np.abs(coordinates) <= 0.5, axis=1)
    domain_idx = np.flatnonzero(inside)
    radius = 2 * h
    batch_size = min(nodes_in_domain, batch_size)

    stencil_cache = {}
    out = {}
    for name, op, power in (('x', config.x, 1), ('laplace', config.laplace, 2)):
        if op is None:
            continue
        logger.info(f"NeMDO {name}: K={op.k}, {total_nodes}x{total_nodes} nodes, {op.path}")
        w, coor, xy, hh, timing = predict_operator(op, coordinates, domain_idx, tree, radius, power,
                                                   batch_size=batch_size, repeats=repeats,
                                                   device=device, stencil_cache=stencil_cache)
        out[name] = dict(weights=w, neigh_coor=coor, neigh_xy=xy, h=hh, timing=timing)
    return out
