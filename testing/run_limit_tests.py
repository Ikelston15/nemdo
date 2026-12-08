"""
NeMDO limit tests, run against the repo's own code.

SETUP
    1. Put this file in the repo's  testing/  folder (next to main.py).
    2. Install testing/requirements.txt.
    3. Run:
         python run_limit_tests.py            # all 8 tests
         python run_limit_tests.py 1 5 7      # only the tests you name

REPO CODE USED (unchanged)
    functions/nemdo_operator.py  gnn_weights()   NeMDO weights (loads models/trained_model/nemdo_x.pth, nemdo_lap.pth)
    functions/labfm_operator.py  calc_weights()  LABFM p=2, the paper's classical baseline (reference column)
    functions/moments.py         calc_moments()  Taylor-moment check
    functions/nodes.py           random_matrix() the paper's node jitter
    classes/simulation.py        run()           the repo's convergence study (test 6)

FINITE DIFFERENCES (FD) - NOT in the repo, written in this file (fd_weights())
    Textbook 2nd-order FD: central differences, 2nd-order one-sided at walls. FD weights
    come from grid spacing alone, so on a jittered cloud they are applied as if each node
    sat on its grid point - the only way FD can be used there. Shown in tests 1, 3
    (stretched grids only), 5, 6, 7. Not in 2, 4, 8: FD has no stencil-size choice (4),
    on a rotated grid it simply rotates with the grid (2), and it costs no solve (8).

MOMENT ERROR (tests 1-5, 8)
    |sum_j w_j X_j - exact target| for X = [x, y, x^2/2, xy, y^2/2].
    Exact target: d/dx -> [1,0,0,0,0], Laplacian -> [0,0,1,0,1].
    "mean" = average over nodes of the 5 errors averaged; "worst" = worst node.
    Distances scaled by 2s (s = grid spacing), as the repo's calc_moments() call does for NeMDO.
"""
import inspect
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
if not os.path.isdir(os.path.join(HERE, "functions")):
    sys.exit("Put run_limit_tests.py in the repo's testing/ folder (next to main.py).")
os.chdir(HERE)                     # gnn_weights() loads the models by relative path
sys.path.insert(0, HERE)

import functions.nemdo_operator as repo_op                                # noqa: E402
from functions.nemdo_operator import gnn_weights                          # noqa: E402
from functions.labfm_operator import calc_weights, calc_monomial, monomial_power  # noqa: E402
from functions.moments import calc_moments                                # noqa: E402
from functions.nodes import random_matrix                                 # noqa: E402

TARGET_X = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
TARGET_LAP = np.array([0.0, 0.0, 1.0, 0.0, 1.0])


# ----------------------------------------------------------------------------- helpers
def count_in_box(coords):
    """Nodes the repo evaluates: inside [-0.5, 0.5]^2."""
    return int(np.all(np.abs(coords) <= 0.5, axis=1).sum())


def grid_cloud(n, eps, pad=8, seed=1):
    """The repo's create_nodes() with the disorder level eps/s as a parameter
    (create_nodes() fixes it at 0.5). n nodes per side, spacing s = 1/(n-1)."""
    s = 1.0 / (n - 1)
    g = np.linspace(-0.5 - pad * s, 0.5 + pad * s, n + 2 * pad)
    X, Y = np.meshgrid(g, g)
    X = X + random_matrix(seed, X.shape, s, eps)
    Y = Y + random_matrix(seed + 1, Y.shape, s, eps)
    return np.column_stack([X.ravel(), Y.ravel()]), s


def nemdo(coords, s, h=None, fn=gnn_weights):
    """Repo gnn_weights() -> (w_x, w_lap, neigh_xy) dicts keyed by node.
    h only sets the search radius (2h); the 35 nearest inside it are kept, so a larger
    h gives the same weights. Repo default h = 2s."""
    h = 2 * s if h is None else h
    try:
        wx, wl, _, _, neigh_xy = fn(coords, h, "cloud", count_in_box(coords))
    except RuntimeError as e:
        raise RuntimeError(f"gnn_weights crashed: a node has too few neighbours within "
                           f"2h = {2 * h / s:.1f}s (it needs exactly 35)") from e
    return wx, wl, neigh_xy


def labfm(coords, s, h=None):
    """Repo LABFM p=2 -> (w_x, w_lap, neigh_xy), or None if a local system is singular.
    Repo default h = 1.5s."""
    h = 1.5 * s if h is None else h
    try:
        wx, _, wl, _, neigh_xy = calc_weights(coords, 2, h, "cloud")
    except np.linalg.LinAlgError:
        return None
    return wx, wl, neigh_xy


def fd_weights(coords, shape, sx, sy=None, keep=None):
    """
    Textbook 2nd-order finite differences (NOT in the repo).
    coords: grid nodes in row-major order (as grid_cloud()/create_nodes() make them),
    shape: (rows, cols); sx, sy: grid spacing in x and y; keep: (rows, cols) bool of
    nodes that exist (default all). Central differences where both grid neighbours
    exist, 2nd-order one-sided (3 points for d/dx, 4 for d2/dx2) where one is missing.
    Weights use the grid spacing only and are applied to the actual (jittered) nodes.
    Returns (w_x, w_lap, neigh_xy, neigh_coords), keyed like the repo, for nodes
    inside [-0.5, 0.5]^2. Centre is row 0 with weight 0 (difference form, as the repo).
    """
    sy = sx if sy is None else sy
    R, C = shape
    P = coords.reshape(R, C, 2)
    keep = np.ones((R, C), bool) if keep is None else keep
    ok = lambda r, c: 0 <= r < R and 0 <= c < C and keep[r, c]
    wx, wl, nxy, nco = {}, {}, {}, {}
    for r in range(R):
        for c in range(C):
            if not keep[r, c] or np.any(np.abs(P[r, c]) > 0.5):
                continue
            nbrs, w1, w2 = [(r, c)], [0.0], [0.0]
            for axis, h in ((0, sx), (1, sy)):               # 0 = x (columns), 1 = y (rows)
                step = (lambda k: (r, c + k)) if axis == 0 else (lambda k: (r + k, c))
                if ok(*step(-1)) and ok(*step(1)):
                    ks, d1, d2 = [-1, 1], [-0.5, 0.5], [1.0, 1.0]
                else:
                    sg = 1 if ok(*step(1)) else -1           # forward or backward one-sided
                    ks, d1, d2 = [sg, 2 * sg, 3 * sg], [2.0 * sg, -0.5 * sg, 0.0], [-5.0, 4.0, -1.0]
                for k, a, b in zip(ks, d1, d2):
                    nbrs.append(step(k))
                    w1.append(a / h if axis == 0 else 0.0)
                    w2.append(b / h**2)
            key = tuple(P[r, c])
            pts = np.array([P[i, j] for i, j in nbrs])
            wx[key], wl[key] = np.array(w1), np.array(w2)
            nxy[key], nco[key] = pts - P[r, c], pts
    return wx, wl, nxy, nco


def moment_errors(wx, wl, neigh_xy, s):
    """Repo calc_moments() minus exact targets -> two (n_nodes, 5) arrays (d/dx, Laplacian)."""
    mx, ml = calc_moments(neigh_xy, wx, wl, 2 * s)
    return np.abs(mx - TARGET_X), np.abs(ml - TARGET_LAP)


def summary(err):
    per_node = err.mean(axis=1)
    return f"mean {per_node.mean():.2e}  worst {per_node.max():.2e}"


def ref(errs):
    return "failed" if errs is None else f"{errs.mean():.0e}"


def header(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# ----------------------------------------------------------------------------- tests
def test_1():
    """Disorder outside the training level (trained at eps/s = 1.0).
    Look for: NeMDO error climbing above 1.0; an odd eps = 0 row (perfect grid: the
    35-nearest cut splits a ring of 8 equidistant nodes, so the stencil is lopsided).
    FD: exact at eps = 0, error growing in proportion to eps (it ignores the jitter)."""
    header("TEST 1 - particle disorder (trained at eps/s = 1.0)")
    print(f"{'eps/s':>5} | {'op':>3} | NeMDO moment error           | LABFM | FD moment error")
    for eps in [0.0, 0.25, 0.5, 1.0, 1.25, 1.5, 2.0]:
        coords, s = grid_cloud(30, eps)
        nx, nl = moment_errors(*nemdo(coords, s), s)
        lx, ll = moment_errors(*labfm(coords, s), s)
        fx, fl = moment_errors(*fd_weights(coords, (46, 46), s)[:3], s)   # 30 + 2*8 pad rows
        tag = "  <- training level" if eps == 1.0 else ""
        print(f"{eps:5.2f} | {'x':>3} | {summary(nx)} | {ref(lx)} | {summary(fx)}{tag}")
        print(f"{'':5} | {'lap':>3} | {summary(nl)} | {ref(ll)} | {summary(fl)}")


def test_2():
    """No rotation equivariance. The whole cloud is rotated; the geometry is physically
    the same, so a consistent operator's error does not depend on the angle.
    Look for: max/min ratio across angles well above 1."""
    header("TEST 2 - rotation of the same cloud")
    for eps in [0.0, 0.5, 1.0]:
        base, s = grid_cloud(30, eps, pad=15)       # padding so the rotated cloud covers the box
        print(f"\n--- eps/s = {eps} ---\n{'angle':>6} | {'d/dx error':>10} | {'Lap error':>10}")
        res = {"x": [], "lap": []}
        for deg in [0, 10, 22.5, 30, 45, 60, 90]:
            t = np.radians(deg)
            R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            ex, el = moment_errors(*nemdo(base @ R.T, s), s)
            res["x"].append(ex.mean()); res["lap"].append(el.mean())
            print(f"{deg:6.1f} | {ex.mean():10.2e} | {el.mean():10.2e}")
        for op, v in res.items():
            print(f"  {op}: max/min over angles = {max(v) / min(v):.1f}x")


def test_3():
    """Point layouts never seen in training (all training stencils are jittered grids).
    cond(M) = median condition number of the stencils' moment matrices: how hard the
    geometry really is. NeMDO gives no such warning signal.
    NeMDO uses h = 3s (same weights, avoids a crash on random clouds).
    Look for: rows far above 'perturbed grid'.
    FD: only defined on the grid layouts; 'n/a' elsewhere (it needs grid neighbours)."""
    header("TEST 3 - point layouts other than a jittered grid")
    N = 30
    s = 1.0 / (N - 1)
    E = 0.5 + 10 * s
    rng = np.random.default_rng(3)

    def poisson():
        return rng.uniform(-E, E, (int((2 * E / s) ** 2), 2))

    def hexagonal():
        a = s * np.sqrt(2 / np.sqrt(3))              # same density as a square grid of spacing s
        rows = np.arange(-E, E, a * np.sqrt(3) / 2)
        pts = np.array([(x + (k % 2) * a / 2, y) for k, y in enumerate(rows) for x in np.arange(-E, E, a)])
        return pts + rng.uniform(-0.1 * s, 0.1 * s, pts.shape)

    def stretched(ratio):
        sx, sy = s * np.sqrt(ratio), s / np.sqrt(ratio)
        X, Y = np.meshgrid(np.arange(-E, E, sx), np.arange(-E, E, sy))
        pts = np.column_stack([X.ravel(), Y.ravel()])
        return pts + rng.uniform(-0.5, 0.5, pts.shape) * [sx, sy], X.shape, sx, sy

    def clustered():                                  # 5% of points get a near-duplicate partner
        pts = poisson()
        idx = rng.choice(len(pts), len(pts) // 20, replace=False)
        _, nn = cKDTree(pts).query(pts[idx], k=2)
        pts[nn[:, 1]] = pts[idx] + rng.normal(0, 1e-3 * s, (len(idx), 2))
        return pts

    def median_cond(neigh_xy):
        mp = monomial_power(2)
        return np.median([np.linalg.cond(calc_monomial(d / np.linalg.norm(d, axis=1).max(), mp))
                          for d in neigh_xy.values()])

    layouts = {
        "perturbed grid (training type)": (grid_cloud(N, 1.0, pad=10)[0], (N + 20, N + 20), s, s),
        "uniform random (Poisson)":       poisson(),
        "hexagonal lattice":              hexagonal(),
        "stretched 4:1":                  stretched(4),
        "stretched 10:1":                 stretched(10),
        "clustered / near-duplicates":    clustered(),
    }
    print(f"{'layout':31} | {'op':>3} | NeMDO moment error           | LABFM   | cond(M) | FD moment error")
    for name, cloud in layouts.items():
        coords = cloud[0] if isinstance(cloud, tuple) else cloud
        wx, wl, nxy = nemdo(coords, s, h=3 * s)
        nx, nl = moment_errors(wx, wl, nxy, s)
        lb = labfm(coords, s)
        lx, ll = moment_errors(*lb, s) if lb else (None, None)
        if isinstance(cloud, tuple):                    # grid layout: FD is defined
            _, shape, sx, sy = cloud
            fx, fl = moment_errors(*fd_weights(coords, shape, sx, sy)[:3], s)
            fdx, fdl = summary(fx), summary(fl)
        else:
            fdx = fdl = "n/a (needs a grid)"
        cond = median_cond(nxy)
        print(f"{name:31} | {'x':>3} | {summary(nx)} | {ref(lx):7} | {cond:.1e} | {fdx}")
        print(f"{'':31} | {'lap':>3} | {summary(nl)} | {ref(ll):7} | {'':7} | {fdl}")


def test_4():
    """One model, one stencil size. gnn_weights() hard-codes num_neighbours = 35; this
    runs a copy of the repo function with only that number changed.
    Look for: error lowest at K = 35 and rising on both sides, with no warning."""
    header("TEST 4 - same model, other stencil sizes")
    src = inspect.getsource(repo_op.gnn_weights)
    assert "num_neighbours = 35" in src, "repo gnn_weights() changed; update this test"

    def gnn_weights_with_k(K):
        ns = dict(vars(repo_op))
        exec(src.replace("num_neighbours = 35", f"num_neighbours = {K}"), ns)
        return ns["gnn_weights"]

    coords, s = grid_cloud(30, 1.0, pad=10)
    print(f"{'K':>3} | {'op':>3} | NeMDO moment error")
    for K in [12, 20, 28, 35, 42, 50, 70]:
        ex, el = moment_errors(*nemdo(coords, s, h=3 * s, fn=gnn_weights_with_k(K)), s)
        tag = "  <- trained size" if K == 35 else ""
        print(f"{K:3d} | {'x':>3} | {summary(ex)}{tag}")
        print(f"{'':3} | {'lap':>3} | {summary(el)}")


def test_5():
    """Boundaries: training stencils are always fully surrounded. The grid is cut by
    grid index (a bottom wall, a left wall, a corner) and shifted by s/2 so the jittered
    wall row lies inside the box the repo evaluates. All methods see the same nodes.
    NeMDO h = 4s (with the repo's 2s, corner nodes crash gnn_weights); LABFM h = 2s.
    FD uses 2nd-order one-sided formulas where a grid neighbour is missing.
    Look for: wall/corner errors far above interior."""
    header("TEST 5 - wall and corner stencils")
    n, pad = 30, 12
    m = n + 2 * pad
    full, s = grid_cloud(n, 1.0, pad=pad)
    full = full + 0.5 * s                               # jittered wall row -> inside [-0.5, 0.5]
    keep = np.zeros((m, m), bool)
    keep[pad:, pad:] = True                             # remove rows/cols below the walls
    coords = full[keep.ravel()]
    P = full.reshape(m, m, 2)
    rc_of = {tuple(P[r, c]): (r - pad, c - pad) for r, c in zip(*np.nonzero(keep))}

    def by_region(nxy, ex, el):
        rc = np.array([rc_of[k] for k in nxy])          # (row, col) counted from the walls
        r, c, far = rc[:, 0], rc[:, 1], 6
        regions = {
            "interior":           (r >= far) & (c >= far),
            "1 row in from wall": (r == 1) & (c >= far),
            "on wall":            (r == 0) & (c >= far),
            "corner":             (r <= 1) & (c <= 1),
        }
        return {k: (ex[q], el[q], int(q.sum())) for k, q in regions.items()}

    wx, wl, nxy = nemdo(coords, s, h=4 * s)
    nn = by_region(nxy, *moment_errors(wx, wl, nxy, s))
    lb = labfm(coords, s, h=2 * s)
    lbr = by_region(lb[2], *moment_errors(*lb, s)) if lb else None
    fwx, fwl, fxy, _ = fd_weights(full, (m, m), s, keep=keep)
    fdr = by_region(fxy, *moment_errors(fwx, fwl, fxy, s))

    print(f"{'region':20} | {'nodes':>5} | {'op':>3} | NeMDO moment error           | LABFM | FD moment error")
    for region, (ex, el, cnt) in nn.items():
        lx = lbr[region][0] if lbr else None
        ll = lbr[region][1] if lbr else None
        fx, fl, _ = fdr[region]
        print(f"{region:20} | {cnt:5d} | {'x':>3} | {summary(ex)} | {ref(lx)} | {summary(fx)}")
        print(f"{'':20} | {'':5} | {'lap':>3} | {summary(el)} | {ref(ll)} | {summary(fl)}")


def test_6(sizes=(10, 20, 50, 100, 200)):
    """Convergence: the repo's own run() from classes/simulation.py, unchanged
    (eps/s = 0.5, repo test function). NeMDO meets the moments only to ~1e-4, so
    d/dx should hit a floor and the Laplacian should grow at small s (paper Fig. 2).
    Look for: LABFM falling steadily; NeMDO d/dx flattening, NeMDO Laplacian rising.
    FD: run on the same cloud as LABFM (repo create_nodes, repo test function, repo
    dif_do/calc_l2). On a jittered grid its error should NOT fall with s at all (d/dx)
    or should grow (Laplacian), because it ignores the jitter. On a perfect grid it
    would fall like s^2, but create_nodes() fixes eps/s = 0.5.
    Add 400 to sizes for the paper's finest grid (much slower)."""
    header("TEST 6 - convergence under refinement (repo run())")
    from classes.simulation import run
    from functions.nodes import create_nodes, calc_h
    from functions.p_test_function import test_function, dif_analytical, laplace_phi, dif_do, calc_l2
    sizes = list(sizes)
    res = run(sizes * 2, ["models"] * len(sizes) + [2] * len(sizes))

    def fd_l2(n):
        s = 1.0 / (n - 1)
        h = calc_h(s, 2)                                  # same cloud as the LABFM run
        coords, _ = create_nodes(n, s, h)
        m = int(round(np.sqrt(len(coords))))              # create_nodes() makes an m x m grid
        wx, wl, _, nco = fd_weights(coords, (m, m), s)
        phi = test_function(coords)
        return (calc_l2(dif_do(wx, phi, nco), dif_analytical(coords, "dtdx")),
                calc_l2(dif_do(wl, phi, nco), laplace_phi(coords)))

    f = lambda v: float(np.squeeze(v))
    print(f"\n{'s':>8} | {'NeMDO d/dx':>10} | {'LABFM d/dx':>10} | {'FD d/dx':>10} | "
          f"{'NeMDO Lap':>10} | {'LABFM Lap':>10} | {'FD Lap':>10}  (relative L2)")
    for n in sizes:
        g, l = res[(n, "models")], res[(n, 2)]
        fdx, fdl = fd_l2(n)
        print(f"{1 / (n - 1):8.1e} | {f(g.dx_l2):10.2e} | {f(l.dx_l2):10.2e} | {f(fdx):10.2e} | "
              f"{f(g.laplace_l2):10.2e} | {f(l.laplace_l2):10.2e} | {f(fdl):10.2e}")


def test_7():
    """Conservation and stability of the assembled operator on a PERIODIC cloud.
    The cloud is tiled 3x3; gnn_weights()/LABFM only evaluate the central copy, so
    stencils wrap around. Matrix as in paper App. B.3.2: G[i,j] = w_ij, G[i,i] = -sum w.
    Look for: antisymmetry/conservation far from 0; any eigenvalue with Re > 0
    (a mode that grows however small the time step). LABFM is a reference only.
    FD (central, by grid index) is antisymmetric and conservative by construction and
    its eigenvalues are stable - but it is inaccurate on the jittered nodes (test 1).
    It shows what the global properties look like when they ARE built in."""
    header("TEST 7 - conservation and eigenvalue stability (periodic, ~1-2 min)")
    n, eps = 30, 1.0
    s = 1.0 / n
    g = (np.arange(n) + 0.5) * s
    X, Y = np.meshgrid(g, g)
    X = X + random_matrix(1, X.shape, s, eps)
    Y = Y + random_matrix(2, Y.shape, s, eps)
    base = np.column_stack([X.ravel(), Y.ravel()]) % 1.0 - 0.5
    tiled = np.concatenate([base + [i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    lookup = cKDTree(base + 0.5, boxsize=1.0)
    index_of = lambda p: lookup.query((np.asarray(p) + 0.5) % 1.0)[1]
    phi = np.sin(2 * np.pi * base[:, 0]) * np.cos(2 * np.pi * base[:, 1]) + np.cos(4 * np.pi * base[:, 0])

    def assemble(w, neigh_xy):
        G = np.zeros((len(base), len(base)))
        for node, offsets in neigh_xy.items():
            i = index_of(node)
            np.add.at(G[i], index_of(np.array(node) + offsets), w[node])
            G[i, i] -= w[node].sum()
        return G

    def fd_periodic():                                   # grid index k = r*n + c, wraps around
        N = n * n
        Dx, L = np.zeros((N, N)), np.zeros((N, N))
        for r in range(n):
            for c in range(n):
                k = r * n + c
                e, w = r * n + (c + 1) % n, r * n + (c - 1) % n
                no, so = ((r + 1) % n) * n + c, ((r - 1) % n) * n + c
                Dx[k, e] += 0.5 / s; Dx[k, w] -= 0.5 / s
                for j in (e, w, no, so):
                    L[k, j] += 1 / s**2
                L[k, k] -= 4 / s**2
        return Dx, L

    methods = [("NeMDO", nemdo(tiled, s)), ("LABFM", labfm(tiled, s)), ("FD", None)]
    for name, out in methods:
        if name == "FD":
            Dx, L = fd_periodic()
        elif out is None:
            print(f"\n{name}: failed (singular local system)")
            continue
        else:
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


def test_8():
    """Cost, 1 CPU thread as in the paper (App. E.5). Repo NeMDO and repo LABFM, plus a
    batched NumPy weighted least-squares solve on the SAME 35-node stencils (not in the
    repo: the comparison the paper does not make). The repo LABFM uses Python loops.
    Look for: whether NeMDO still beats the batched solve, not only the repo LABFM."""
    header("TEST 8 - computational cost")
    import torch
    torch.set_num_threads(1)
    coords, s = grid_cloud(50, 0.5)

    def batched_wls(neigh_xy):
        st = np.stack(list(neigh_xy.values()))                      # (N, 35, 2)
        r = np.linalg.norm(st, axis=2)
        z = r.max(axis=1, keepdims=True)
        q = 2 * r / (z * 1.0001)
        Wd = (1 - q / 2) ** 4 * (2 * q + 1)                         # Wendland C2
        dx, dy = st[..., 0] / z, st[..., 1] / z
        M = np.stack([dx, dy, dx**2 / 2, dx * dy, dy**2 / 2], 1)    # (N, 5, K)
        A = np.einsum("nmk,nk,nlk->nml", M, Wd, M)
        psi = np.linalg.solve(A, np.broadcast_to(TARGET_X, (len(st), 5))[..., None])[..., 0]
        return dict(zip(neigh_xy.keys(), Wd * np.einsum("nmk,nm->nk", M, psi) / z))

    t = time.perf_counter(); wx, _, nxy = nemdo(coords, s); t_nn = time.perf_counter() - t
    t = time.perf_counter(); lx, _, lxy = labfm(coords, s); t_lb = time.perf_counter() - t
    t = time.perf_counter(); bx = batched_wls(nxy); t_bw = time.perf_counter() - t

    err = lambda w, xy: moment_errors(w, w, xy, s)[0].mean()
    print(f"\n{len(nxy)} nodes, 1 CPU thread")
    print(f"  repo NeMDO gnn_weights   (d/dx + Laplacian): {t_nn:7.2f} s   d/dx moment error {err(wx, nxy):.1e}")
    print(f"  repo LABFM calc_weights  (d/dx, d/dy, Lap) : {t_lb:7.2f} s   d/dx moment error {err(lx, lxy):.1e}")
    print(f"  batched weighted LSQ     (d/dx only)       : {t_bw:7.2f} s   d/dx moment error {err(bx, nxy):.1e}")
    print("  (Extra operators cost the batched solve about one more right-hand side each.)")


TESTS = {1: test_1, 2: test_2, 3: test_3, 4: test_4, 5: test_5, 6: test_6, 7: test_7, 8: test_8}

if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:]] or list(TESTS)
    for k in chosen:
        try:
            TESTS[k]()
        except Exception as e:                     # keep going; report which test broke
            print(f"\nTEST {k} FAILED: {type(e).__name__}: {e}")
