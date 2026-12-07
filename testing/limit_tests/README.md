# NeMDO limit tests

Small, standalone scripts that probe the limits of the paper's shipped operators
(`testing/models/trained_model/nemdo_x.pth`, `nemdo_lap.pth`). None of them need a
dataset or a GPU.

Setup: install `testing/requirements.txt`, then run any script, e.g.

    python testing/limit_tests/test_1_disorder.py

Repo files used (through `nemdo_helper.py`): `testing/models/preproc.py`,
`testing/models/nemdo_x_and_lap.py`, `testing/models/trained_model/nemdo_{x,lap}.pth`.
`test_8_cost.py` also uses `testing/functions/nodes.py` and `labfm_operator.py`.

| Script | Limit probed |
|---|---|
| test_1_disorder.py | particle disorder other than the single training level (eps/s = 1.0) |
| test_2_rotation.py | no rotation equivariance; same stencil rotated |
| test_3_point_layouts.py | random, hexagonal, stretched, graded, clustered clouds |
| test_4_stencil_size.py | stencil size other than 35 accepted silently |
| test_5_boundary.py | one-sided (wall / corner) stencils |
| test_6_convergence.py | error floor (d/dx) and 1/s divergence (Laplacian) under refinement |
| test_7_global_operator.py | no antisymmetry/conservation; eigenvalue stability on a periodic cloud |
| test_8_cost.py | speed-up vs LABFM against a batched classical solve |

Main metric: moment error in normalised units, the same quantity as Table 1 of the
paper (~1e-4 in distribution). An exact least-squares solve of the same p = 2
constraints is printed beside it as a reference.
