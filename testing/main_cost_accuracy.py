"""Cost vs. accuracy of NeMDO as a function of stencil size K.

For every (resolution, operator config) pair this computes the NeMDO weights, times
them, and records the relative L2 error of d/dx and the Laplacian on the analytical
test function. Results are printed, written to a CSV and plotted as error vs. time.

Timings (median of ``repeats`` passes, after a warm-up batch):
  stencil_s    kNN search + normalisation (shared by operators with the same K)
  graph_s      building the batched star graphs
  inference_s  GNN forward passes only
  total_s      sum of the three
Reported per operator, and per node (``*_per_node_us``).

Add your own checkpoints to OPERATORS below, e.g. a Laplacian trained at K=20 with
training/main_train_gpu.py (derivative='laplace', main_import.py max_neighbours=20):

    'lap_k20': NemdoOperator('path/to/model.pth', k=20),

model_class='auto' detects the architecture, so checkpoints from training/ load as is.
"""
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from classes.simulation import run
from functions.nemdo_operator import NemdoConfig, NemdoOperator, PRETRAINED


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OPERATORS = dict(PRETRAINED)
# OPERATORS['lap_k10'] = NemdoOperator('path/to/lap_k10.pth', k=10)
# OPERATORS['lap_k20'] = NemdoOperator('path/to/lap_k20.pth', k=20)

# One entry per point in the study. Leave x or laplace as None to time only one operator.
CONFIGS = [
    NemdoConfig(x=OPERATORS['nemdo_1'], label='x K=10'),
    NemdoConfig(x=OPERATORS['nemdo_2'], label='x K=15'),
    NemdoConfig(x=OPERATORS['nemdo_x'], laplace=OPERATORS['nemdo_lap'], label='x+lap K=35'),
    # NemdoConfig(laplace=OPERATORS['lap_k10'], label='lap K=10'),
    # NemdoConfig(laplace=OPERATORS['lap_k20'], label='lap K=20'),
]

RESOLUTIONS = [20, 50, 100]   # nodes per dimension (N = n^2 total)
REPEATS     = 3               # timed inference passes per point (median is reported)
DEVICE      = 'cpu'           # or 'cuda'
NUM_THREADS = None            # set e.g. 1 for single-thread timings comparable across machines
OUT_DIR     = 'results_cost_accuracy'


def collect(results):
    rows = []
    for (n, cfg), sim in results.items():
        for op in ('x', 'laplace'):
            if op not in sim.timing:
                continue
            t = sim.timing[op]
            l2 = sim.dx_l2 if op == 'x' else sim.laplace_l2
            rows.append(dict(
                config=str(cfg), operator=op, resolution=n, s=sim.s, k=t['k'],
                n_nodes=t['n_nodes'], n_params=t['n_params'], device=t['device'],
                l2=float(np.asarray(l2).reshape(-1)[0]),
                stencil_s=t['stencil_s'], graph_s=t['graph_s'], inference_s=t['inference_s'],
                total_s=t['total_s'],
                inference_per_node_us=1e6 * t['inference_s'] / t['n_nodes'],
                total_per_node_us=1e6 * t['total_s'] / t['n_nodes'],
            ))
    return rows


def print_table(rows):
    head = f"{'operator':8} {'K':>3} {'n':>4} {'params':>7} {'L2':>9} {'stencil ms':>10} " \
           f"{'infer ms':>9} {'total ms':>9} {'us/node':>8}"
    print(head)
    print('-' * len(head))
    for r in sorted(rows, key=lambda r: (r['operator'], r['resolution'], r['k'])):
        print(f"{r['operator']:8} {r['k']:>3} {r['resolution']:>4} {r['n_params']:>7} {r['l2']:>9.2e} "
              f"{1e3 * r['stencil_s']:>10.2f} {1e3 * r['inference_s']:>9.2f} {1e3 * r['total_s']:>9.2f} "
              f"{r['total_per_node_us']:>8.2f}")


def write_csv(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot(rows, operator, time_key, path):
    rows = [r for r in rows if r['operator'] == operator]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    resolutions = sorted({r['resolution'] for r in rows})
    colors = plt.cm.viridis(np.linspace(0.0, 0.85, len(resolutions)))
    for n, c in zip(resolutions, colors):
        pts = sorted((r for r in rows if r['resolution'] == n), key=lambda r: r['k'])
        t = [r[time_key] for r in pts]
        e = [r['l2'] for r in pts]
        ax.plot(t, e, '-o', color=c, markersize=3.5, linewidth=1.2, label=f"$n={n}$")
        for r in pts:
            ax.annotate(f"K={r['k']}", (r[time_key], r['l2']), textcoords='offset points',
                        xytext=(3, 3), fontsize=6)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel({'total_per_node_us': r'time per node ($\mu$s)',
                   'inference_per_node_us': r'inference time per node ($\mu$s)'}.get(time_key, time_key),
                  fontsize=9)
    ax.set_ylabel(r'$L_2$ error ' + (r'$\partial_x$' if operator == 'x' else r'$\nabla^2$'), fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, which='major', linewidth=0.4, alpha=0.8)
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    if NUM_THREADS:
        torch.set_num_threads(NUM_THREADS)
    os.makedirs(OUT_DIR, exist_ok=True)

    total_nodes_list = [n for n in RESOLUTIONS for _ in CONFIGS]
    kernel_list = [cfg for _ in RESOLUTIONS for cfg in CONFIGS]
    results = run(total_nodes_list, kernel_list, repeats=REPEATS, device=DEVICE)

    rows = collect(results)
    print_table(rows)
    write_csv(rows, os.path.join(OUT_DIR, 'cost_accuracy.csv'))
    for op in ('x', 'laplace'):
        plot(rows, op, 'total_per_node_us', os.path.join(OUT_DIR, f'cost_accuracy_{op}.pdf'))
        plot(rows, op, 'inference_per_node_us', os.path.join(OUT_DIR, f'cost_accuracy_{op}_inference.pdf'))
    print(f"\nWrote {OUT_DIR}/cost_accuracy.csv and plots")
