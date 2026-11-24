from functions.nodes import create_nodes, calc_h
from functions.qspline_operator import qspline_weights
from functions.wendland_c2_operator import wendlandc2_weights
from functions.labfm_operator import calc_weights
from functions.nemdo_operator import gnn_weights, NemdoConfig, DEFAULT_CONFIG, required_h
from functions.p_test_function import test_function, dif_analytical, laplace_phi, dif_do, calc_l2
from functions.moments import calc_moments
import time


class AbstractBaseClass:
    def __init__(self, total_nodes, kernel, h=None):
        # global variables used for all approximations
        self.s              = 1.0 / (total_nodes - 1)
        self.h              = calc_h(self.s, kernel) if h is None else h
        (self.coordinates,
         self.nodes_in_domain)  = create_nodes(total_nodes, self.s, self.h)
        self.total_nodes    = total_nodes


    def polynomial_test_function_method(self):
        # computes the true values of the surface and its differential fields
        self.surface_value = test_function(self.coordinates)
        self.dtdx_true     = dif_analytical(self.coordinates, 'dtdx')
        self.laplace_true  = laplace_phi(self.coordinates)


    def approx_diff_op(self):
        # computes the discrete differential fields
        self.dtdx_approx    = dif_do(self.x, self.surface_value, self._neigh_coor)
        self.laplace_approx = dif_do(self.laplace, self.surface_value, self._neigh_coor)


    def calc_l2(self):
        # computes relative L2 error
        self.dx_l2       = calc_l2(self.dtdx_approx, self.dtdx_true)
        self.laplace_l2  = calc_l2(self.laplace_approx, self.laplace_true)

    def check_moments(self):
        self.m_x, self.m_l = calc_moments(self._neigh_xy, self.x, self.laplace, self.h)


class LABFM(AbstractBaseClass):
    def __init__(self, polynomial, total_nodes):
        self.s = 1.0 / (total_nodes - 1)
        self.polynomial = polynomial
        super().__init__(total_nodes, self.polynomial)
        t0 = time.perf_counter()
        (self.x,
         self.y,
         self.laplace,
         self._neigh_coor,
         self._neigh_xy) = calc_weights(self.coordinates, self.polynomial, self.h, self.total_nodes)
        self.weight_time = time.perf_counter() - t0
        self.polynomial_test_function_method()
        self.approx_diff_op()
        self.calc_l2()
        self.check_moments()


class GNN(AbstractBaseClass):
    """NeMDO. ``config`` picks the checkpoint and stencil size K for each operator.

    The d/dx and Laplacian operators may use different K, so each keeps its own
    stencil: ``_neigh_coor`` / ``_neigh_xy`` / ``node_h`` belong to d/dx (or to the
    Laplacian if there is no d/dx operator), the ``*_lap`` versions to the Laplacian.
    An operator left out of the config gives ``None`` weights and a ``None`` L2 error.
    """
    def __init__(self, total_nodes, config: NemdoConfig = DEFAULT_CONFIG, repeats=3, device='cpu'):
        self.s = 1.0 / (total_nodes - 1)
        self.config = config
        k_max = max(op.k for op in (config.x, config.laplace) if op is not None)
        # widen the search radius (and the halo of boundary nodes) only if K needs it
        h = required_h(k_max, self.s, calc_h(self.s, 'models'))
        super().__init__(total_nodes, 'models', h=h)

        t0 = time.perf_counter()
        ops = gnn_weights(self.coordinates, self.h, self.total_nodes, self.nodes_in_domain,
                          config=config, repeats=repeats, device=device)
        self.weight_time = time.perf_counter() - t0

        x, lap = ops.get('x'), ops.get('laplace')
        self.timing = {name: op['timing'] for name, op in ops.items()}
        self.x       = x['weights'] if x else None
        self.laplace = lap['weights'] if lap else None
        first = x or lap
        self._neigh_coor, self._neigh_xy, self.node_h = first['neigh_coor'], first['neigh_xy'], first['h']
        if lap:
            self._neigh_coor_lap, self._neigh_xy_lap, self.node_h_lap = lap['neigh_coor'], lap['neigh_xy'], lap['h']

        self.polynomial_test_function_method()
        self.approx_diff_op()
        self.calc_l2()
        self.check_moments()

    def approx_diff_op(self):
        self.dtdx_approx = dif_do(self.x, self.surface_value, self._neigh_coor) if self.x is not None else None
        self.laplace_approx = (dif_do(self.laplace, self.surface_value, self._neigh_coor_lap)
                               if self.laplace is not None else None)

    def calc_l2(self):
        self.dx_l2 = calc_l2(self.dtdx_approx, self.dtdx_true) if self.x is not None else None
        self.laplace_l2 = calc_l2(self.laplace_approx, self.laplace_true) if self.laplace is not None else None

    def check_moments(self):
        # calc_moments needs both operators on the same stencil
        if self.x is not None and self.laplace is not None and self.config.x.k == self.config.laplace.k:
            super().check_moments()


class WLandC2(AbstractBaseClass):
    def __init__(self, total_nodes):
        self.s = 1.0 / (total_nodes - 1)
        super().__init__(total_nodes, 'wc2')
        t0 = time.perf_counter()
        (self.x,
         self.y,
         self.laplace,
         self._neigh_coor,
         self._neigh_xy) = wendlandc2_weights(self.coordinates, self.h, self.total_nodes, self.s)
        self.weight_time = time.perf_counter() - t0
        self.polynomial_test_function_method()
        self.approx_diff_op()
        self.calc_l2()
        self.check_moments()


class QSPline(AbstractBaseClass):
    def __init__(self, total_nodes):
        self.s = 1.0 / (total_nodes - 1)
        super().__init__(total_nodes, 'q_s')
        t0 = time.perf_counter()
        (self.x,
         self.y,
         self.laplace,
         self._neigh_coor,
         self._neigh_xy) = qspline_weights(self.coordinates, self.h, self.total_nodes, self.s)
        self.weight_time = time.perf_counter() - t0
        self.polynomial_test_function_method()
        self.approx_diff_op()
        self.calc_l2()
        self.check_moments()



def run(total_nodes_list, kernel_list, repeats=3, device='cpu'):
    """kernel_list entries: LABFM order (2, 3, 4, 6, 8), 'q_s', 'wc2', 'models' (the paper's
    NeMDO, K=35) or a NemdoConfig for any other NeMDO checkpoint / stencil size.

    repeats and device only affect NeMDO (median of ``repeats`` timed inference passes).
    """
    result = {}
    for total_nodes, k in zip(total_nodes_list, kernel_list):

        args, kwargs = (total_nodes,), {}
        if isinstance(k, NemdoConfig):
            kernel, kwargs = GNN, dict(config=k, repeats=repeats, device=device)
        elif k in [2, 3, 4, 6, 8]: kernel, args = LABFM, (k, total_nodes)
        elif k == 'q_s': kernel = QSPline
        elif k == 'wc2': kernel = WLandC2
        elif k == 'models': kernel, kwargs = GNN, dict(repeats=repeats, device=device)
        else: raise ValueError(" kernel must be either polynomial order for labfm (2, 3, 4, 6, 8), one of "
                               "the following kernels 'wc2', 'q_s', 'models', or a NemdoConfig")

        sim = kernel(*args, **kwargs)
        result[(total_nodes, k)] = sim
    return result
