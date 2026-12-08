"""
LIMIT 4 - One model, one stencil size.

The repo's gnn_weights() hard-codes `num_neighbours = 35`. To ask what the SAME
trained model does with another stencil size, this script takes the repo function's
source, changes only that one number, and runs it. Nothing else differs.

The network accepts any number of nodes without error, so a solver feeding it a
different size gets weights back silently.

Look for: the error lowest at K = 35 and rising on both sides.
(LABFM is not shown: it uses every node within its radius, whatever the count.)
"""
import inspect
import repo_tools                                   # sets path and working directory
import functions.nemdo_operator as repo_op          # repo
from repo_tools import grid_cloud, count_in_box, moment_errors, summary

SRC = inspect.getsource(repo_op.gnn_weights)
assert "num_neighbours = 35" in SRC


def gnn_weights_with_k(K):
    ns = dict(vars(repo_op))
    exec(SRC.replace("num_neighbours = 35", f"num_neighbours = {K}"), ns)
    return ns["gnn_weights"]


coords, s = grid_cloud(30, 1.0, pad=10)
print(f"{'K':>3} | {'op':>3} | NeMDO moment error")
for K in [12, 20, 28, 35, 42, 50, 70]:
    # h = 3s: search radius 6s holds ~110 nodes, enough for K = 70
    wx, wl, _, _, nxy = gnn_weights_with_k(K)(coords, 3 * s, "cloud", count_in_box(coords))
    ex, el = moment_errors(wx, wl, nxy, s)
    tag = "  <- trained size" if K == 35 else ""
    print(f"{K:3d} | {'x':>3} | {summary(ex)}{tag}")
    print(f"{'':3} | {'lap':>3} | {summary(el)}")
