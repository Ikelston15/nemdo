# NeMDO limit tests

Small scripts that probe the limits of the paper's shipped operators
(`testing/models/trained_model/nemdo_x.pth`, `nemdo_lap.pth`), using the repo's own code.

Setup: install `testing/requirements.txt`, then run any script from anywhere, e.g.

    python testing/limit_tests/test_1_disorder.py

`repo_tools.py` is a thin wrapper around these repo functions (none re-implemented):

| Repo function | Used for |
|---|---|
| `functions/nemdo_operator.py` `gnn_weights()` | NeMDO weights |
| `functions/labfm_operator.py` `calc_weights()` | LABFM p=2 reference (the paper's baseline) |
| `functions/moments.py` `calc_moments()` | Taylor-moment error |
| `functions/nodes.py` `random_matrix()` | node jitter |
| `classes/simulation.py` `run()` | test 6 (the repo's convergence study) |

| Script | Limit probed |
|---|---|
| test_1_disorder.py | disorder other than the single training level (eps/s = 1.0) |
| test_2_rotation.py | no rotation equivariance; rotated cloud |
| test_3_point_layouts.py | random, hexagonal, stretched, clustered clouds |
| test_4_stencil_size.py | same model, stencil size other than 35 |
| test_5_boundary.py | wall and corner (one-sided) stencils |
| test_6_convergence.py | error floor (d/dx) and growth (Laplacian) under refinement |
| test_7_global_operator.py | no antisymmetry/conservation; eigenvalue stability, periodic cloud |
| test_8_cost.py | speed-up vs LABFM against a batched classical solve |

Departures from repo defaults, each explained in its script:
- `grid_cloud()` is `create_nodes()` with the disorder level as a parameter (the repo fixes it at 0.5).
- Some tests pass a larger `h` to `gnn_weights()`. `h` only sets the search radius; the 35 nearest
  are kept, so the weights are identical. At the repo's radius those clouds make it crash.
- Test 4 runs a copy of `gnn_weights()` with only `num_neighbours = 35` changed.
- Test 8 adds a batched least-squares solve, which is not in the repo.

Moment error: |sum_j w_j X_j - exact target| for X = [x, y, x²/2, xy, y²/2], distances scaled by
h = 2s as the repo's `calc_moments()` call does for NeMDO. The paper's Table 1 scales by the stencil
radius instead, so the second-order entries here are a constant factor (~1.5-3x) different; compare
rows within a test, not with Table 1 directly.
