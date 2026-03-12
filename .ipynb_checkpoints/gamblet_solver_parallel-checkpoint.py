"""
Multiresolution Gamblet Solver for -div(a ∇u) = g

Based on: Owhadi, "Multigrid with rough coefficients and Multiresolution 
operator decomposition from Hierarchical Information Games" (2017)

This implements Algorithm 1 (exact) and Algorithm 2 (localized).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse import csr_matrix, eye, lil_matrix
from scipy.sparse.linalg import splu, spsolve, cg, LinearOperator
from typing import Callable, Optional, List, Tuple
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from joblib import Parallel, delayed
from pyamg import smoothed_aggregation_solver

def _solve_one_worker(i, dof, meas, meas_global, A_data, A_indices, A_indptr,
                      A_shape, rhs_row, n_cutoff, contig, use_cg=False, cg_tol=None, 
                      cg_maxiter=None, use_amg=False, amg_tol=1e-6):
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    from scipy.linalg import cho_factor, cho_solve

    n_dof = len(dof)
    n_meas = len(meas)

    A_csc = sp.csc_matrix((A_data, A_indices, A_indptr), shape=A_shape)

    # Fast slice if contiguous, otherwise fancy index
    if contig:
        s = dof[0]
        A_loc = A_csc[s:s+n_dof, s:s+n_dof]
        meas_local = meas - s
    else:
        A_loc = A_csc[np.ix_(dof, dof)]
        meas_local = np.searchsorted(dof, meas)

    meas_in_global = np.searchsorted(meas_global, meas)
    b_loc = rhs_row[meas_in_global]

    # Static condensation
    all_dof_local = np.arange(n_dof)
    free_local = np.setdiff1d(all_dof_local, meas_local, assume_unique=True)

    A_FF = A_loc[np.ix_(free_local, free_local)]
    A_FC = A_loc[np.ix_(free_local, meas_local)]

    rhs_F = -(A_FC @ b_loc)

    if False:
        diag = A_FF.diagonal()
        diag[diag == 0] = 1.0
        M = LinearOperator(A_FF.shape, matvec=lambda x: x / diag)
        w_F, info = cg(A_FF, rhs_F, M=M, rtol=cg_tol, maxiter=cg_maxiter)
    if use_cg:
        if len(free_local) < n_cutoff:
            w_F = spsolve(A_FF, rhs_F)
        #diag = A_FF.diagonal()
        #diag[diag == 0] = 1.0
        #M = LinearOperator(A_FF.shape, matvec=lambda x: x / diag)
        else:
            ml = pyamg.smoothed_aggregation_solver(A)
            M = ml.aspreconditioner()
            x0 = rhs 
            #x_amg, info_amg = cg(A, rhs, x0=x0, M=M_amg, rtol=1e-19, maxiter=maxiter, callback=callback_amg)
            w_F, info = cg(A_FF, rhs_F, x0 = rhs_F, M=M, rtol=cg_tol, maxiter=cg_maxiter)
            
    elif len(free_local) < n_cutoff:
        c, low = cho_factor(A_FF.toarray())
        w_F = cho_solve((c, low), rhs_F)
    else:
        w_F = spsolve(A_FF, rhs_F)

    # Reassemble
    w = np.zeros(n_dof)
    w[free_local] = w_F
    w[meas_local] = b_loc

    nz = np.nonzero(w)[0]
    return i, dof[nz], w[nz]

def _solve_one_worker(i, dof, meas, meas_global, A_data, A_indices, A_indptr,
                      A_shape, rhs_row, n_cutoff, contig, use_cg=False, cg_tol=None,
                      cg_maxiter=None, use_amg=False, amg_tol=1e-10, amg_cutoff=1000):
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve, cg, LinearOperator
    from scipy.linalg import cho_factor, cho_solve
    
    n_dof = len(dof)
    n_meas = len(meas)
    A_csc = sp.csc_matrix((A_data, A_indices, A_indptr), shape=A_shape)
    
    # Fast slice if contiguous, otherwise fancy index
    if contig:
        s = dof[0]
        A_loc = A_csc[s:s+n_dof, s:s+n_dof]
        meas_local = meas - s
    else:
        A_loc = A_csc[np.ix_(dof, dof)]
        meas_local = np.searchsorted(dof, meas)
    
    meas_in_global = np.searchsorted(meas_global, meas)
    b_loc = rhs_row[meas_in_global]
    
    # Static condensation
    all_dof_local = np.arange(n_dof)
    free_local = np.setdiff1d(all_dof_local, meas_local, assume_unique=True)
    A_FF = A_loc[np.ix_(free_local, free_local)]
    A_FC = A_loc[np.ix_(free_local, meas_local)]
    rhs_F = -(A_FC @ b_loc)
    
    # Solve
    if use_amg and len(free_local) > amg_cutoff:
        ml = smoothed_aggregation_solver(A_FF.tocsr())
        w_F = ml.solve(rhs_F, tol=amg_tol)
    elif use_cg and len(free_local) > n_cutoff:
        diag = A_FF.diagonal()
        diag[diag == 0] = 1.0
        M = LinearOperator(A_FF.shape, matvec=lambda x: x / diag)
        w_F, info = cg(A_FF, rhs_F, M=M, rtol=cg_tol, maxiter=cg_maxiter)
    elif len(free_local) < n_cutoff:
        c, low = cho_factor(A_FF.toarray())
        w_F = cho_solve((c, low), rhs_F)
    else:
        w_F = spsolve(A_FF, rhs_F)
    
    # Reassemble
    w = np.zeros(n_dof)
    w[free_local] = w_F
    w[meas_local] = b_loc
    nz = np.nonzero(w)[0]
    return i, dof[nz], w[nz]

    
class GambletSolver:
    """Multiresolution gamblet solver for -div(a ∇u) = g."""

    def __init__(
        self,
        bounds: Tuple[float, float, float, float],
        coarse_res: int,
        levels: int,
        coeff: Callable[[np.ndarray, np.ndarray], np.ndarray],
        scalar_coeff: bool = True,
        localization_radius: Optional[float] = None,
        n_jobs: int = -1,
        use_cg: bool = False,
        cg_tol: float = 1e-10,
        cg_maxiter: int = 100,
        sparse_B_matvec: bool = False,
        n_cutoff = 800
    ) -> None:
        """
        Initialize solver.
        
        Args:
            bounds: (xmin, xmax, ymin, ymax)
            coarse_res: number of cells per axis at coarsest level
            levels: number of levels (finest has coarse_res * 2^(levels-1) cells per axis)
            coeff: coefficient function a(x, y), must accept and return arrays
                   If scalar_coeff=True: returns (n,) array
                   If scalar_coeff=False: returns (n, 2, 2) array
            scalar_coeff: whether coefficient is scalar or 2x2 matrix valued
            localization_radius: if None, use exact algorithm;
                                 otherwise, patch radius in units of H_k
            n_jobs: number of parallel jobs for localized solves (-1 = all cores)
            use_cg: if True, use CG for B solves instead of direct factorization
            cg_tol: tolerance for CG solves
            cg_maxiter: max iterations for CG solves
            sparse_B_matvec: if True, apply B as Psi @ A @ Psi.T @ x without forming B
        """
        self.scalar_coeff = scalar_coeff
        self.localization_radius = localization_radius
        self.n_jobs = n_jobs
        self.use_cg = use_cg
        self.cg_tol = cg_tol
        self.cg_maxiter = cg_maxiter
        self.sparse_B_matvec = sparse_B_matvec
        self.bounds = bounds
        self.coarse_res = coarse_res
        self.n_levels = levels
        self.coeff = coeff
        self.n_cutoff = n_cutoff
        
        # To be built
        self.nodes: np.ndarray = None
        self.cells: np.ndarray = None
        self.levels: List[dict] = None
        self._boundary_nodes: np.ndarray = None

    def build(self) -> None:
        """Build mesh hierarchy, assemble stiffness, compute gamblets."""
        self._build_finest_mesh()
        self._build_hierarchy()
        A = self._assemble_stiffness()
        A = self._apply_boundary_conditions(A)
        self.levels[-1]['A'] = A
        self._compute_gamblets()

    def solve(self, g: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
        """
        Solve -div(a ∇u) = g with u=0 on boundary.
        
        Args:
            g: source function g(x, y), must accept and return arrays
            
        Returns:
            nodal values on finest mesh
        """
        rhs = self._project_rhs(g)
        return self._apply_preconditioner(rhs)

    def solve_iterative(
        self,
        g: Callable[[np.ndarray, np.ndarray], np.ndarray],
        tol: float = 1e-8,
        maxiter: int = 100,
        verbose: bool = False,
    ) -> np.ndarray:
        """
        Solve -div(a ∇u) = g with iterative residual correction.
        
        Uses the gamblet hierarchy as a preconditioner with Richardson iteration.
        Useful when localization introduces error that needs correction.
        
        Args:
            g: source function g(x, y), must accept and return arrays
            tol: relative residual tolerance
            maxiter: maximum iterations
            verbose: print convergence info
            
        Returns:
            nodal values on finest mesh
        """
        # Assemble RHS
        rhs = self._project_rhs(g)
        A = self.levels[-1]['A']
        
        rhs_norm = np.linalg.norm(rhs)
        if rhs_norm == 0:
            return np.zeros(len(rhs))
        
        # Initial solve
        u = self._apply_preconditioner(rhs)
        
        for it in range(maxiter):
            # Compute residual
            r = rhs - A @ u
            r_norm = np.linalg.norm(r)
            rel_res = r_norm / rhs_norm
            
            if verbose:
                print(f"iter {it:3d}: rel_res = {rel_res:.2e}")
            
            if rel_res < tol:
                if verbose:
                    print(f"Converged in {it} iterations")
                break
            
            # Apply preconditioner to residual
            e = self._apply_preconditioner(r)
            
            # Update solution
            u = u + e
        else:
            if verbose:
                print(f"Did not converge in {maxiter} iterations, rel_res = {rel_res:.2e}")
        
        return u

    def _apply_preconditioner(self, rhs: np.ndarray, iters: int = 1, verbose: bool = False, return_stats: bool = False):
        wavelet_sols = []
        inner_iters = []
        if iters == 1:
            coarse_rhs, detail_rhs = self._forward_rhs(rhs)
            coarse_sol = self._solve_coarsest(coarse_rhs)
            for k in range(self.n_levels - 1):
                w, n_iter = self._solve_wavelet_correction(k, detail_rhs[k], verbose)
                wavelet_sols.append(w)
                inner_iters.append(n_iter)
            
            u = self._sum_contributions(coarse_sol, wavelet_sols)
            
            if return_stats:
                return u, {'inner_iters': inner_iters}
            return u
        else:
            u = np.zeros_like(rhs)
            A = self.levels[-1]['A']
            for _ in range(iters):
                r = rhs - A @ u
                coarse_rhs, detail_rhs = self._forward_rhs(r)
                coarse_sol = self._solve_coarsest(coarse_rhs)
                wavelet_sols = []
                for k in range(self.n_levels - 1):
                    w, n_iter = self._solve_wavelet_correction(k, detail_rhs[k])
                    wavelet_sols.append(w)
                    inner_iters.append(n_iter)
                u = u + self._sum_contributions(coarse_sol, wavelet_sols)
            if return_stats:
                return u, {'inner_iters': inner_iters}
            return u




    
    def get_basis(self, level: int, index: int) -> np.ndarray:
        """Get basis function at given level/index as finest-mesh values.
        
        Level 0 returns coarsest gamblets (from Phi^(0)).
        Levels 1..n_levels-1 return detail functions (from Psi^(level-1)).
        """
        if level == 0:
            basis = self.levels[0]['Phi']
        else:
            basis = self.levels[level - 1]['Psi']
        return np.asarray(basis[index, :].todense()).flatten()

    def plot(self, values: np.ndarray, title: Optional[str] = None, logscale = False) -> None:
        """Plot scalar field on finest mesh."""
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        if logscale:
            values = np.log10(values)
        # Create triangulation from quads (split each quad into 2 triangles)
        tri = self._make_triangulation()
        
        tcf = ax.tripcolor(tri, values, shading='gouraud', cmap='viridis')
        fig.colorbar(tcf, ax=ax)
        
        if title:
            ax.set_title(title)
        ax.set_aspect('equal')
        plt.show()

    def plot_basis(self, level: int, index: int, logscale = False) -> None:
        """Plot gamblet basis function."""
        values = self.get_basis(level, index)
        self.plot(values, title=f'Gamblet ψ^({level})_{index}', logscale = logscale)

    def plot_coefficient(self) -> None:
        """Plot coefficient field a(x,y)."""
        values = self.coeff(self.nodes[:, 0], self.nodes[:, 1])
        self.plot(values, title='Coefficient a(x,y)')

    # ---- Mesh construction ----

    def _build_finest_mesh(self) -> None:
        """Construct nodes and cells for finest mesh."""
        xmin, xmax, ymin, ymax = self.bounds
        
        # Finest level resolution
        finest_res = self.coarse_res * (2 ** (self.n_levels - 1))
        nx = ny = finest_res
        
        # Create node coordinates
        x = np.linspace(xmin, xmax, nx + 1)
        y = np.linspace(ymin, ymax, ny + 1)
        xx, yy = np.meshgrid(x, y, indexing='xy')
        
        # nodes[i] = (x_i, y_i), row-major ordering (x varies fastest)
        self.nodes = np.column_stack([xx.ravel(), yy.ravel()])
        
        # Build cell connectivity vectorized
        i_idx = np.arange(nx)
        j_idx = np.arange(ny)
        ii, jj = np.meshgrid(i_idx, j_idx, indexing='xy')
        ii = ii.ravel()
        jj = jj.ravel()
        
        n0 = jj * (nx + 1) + ii
        n1 = jj * (nx + 1) + ii + 1
        n2 = (jj + 1) * (nx + 1) + ii + 1
        n3 = (jj + 1) * (nx + 1) + ii
        
        self.cells = np.column_stack([n0, n1, n2, n3])
        
        # Cache boundary nodes
        self._boundary_nodes = self._get_boundary_nodes()

    def _count_nodes_at_level(self, level: int) -> int:
        """Return number of nodes at given level."""
        res = self.coarse_res * (2 ** level)
        return (res + 1) ** 2

    def _nodes_per_axis_at_level(self, level: int) -> int:
        """Return nodes per axis at given level."""
        res = self.coarse_res * (2 ** level)
        return res + 1

    def _node_indices_at_level(self, level: int) -> np.ndarray:
        """
        Return finest-mesh node indices corresponding to level k nodes.
        
        At level k, nodes are spaced 2^(n_levels-1-k) apart on finest grid.
        """
        finest_n = self._nodes_per_axis_at_level(self.n_levels - 1)
        level_n = self._nodes_per_axis_at_level(level)
        stride = 2 ** (self.n_levels - 1 - level)
        
        # 1D indices at this level
        idx_1d = np.arange(level_n) * stride
        
        # 2D grid of indices
        ii, jj = np.meshgrid(idx_1d, idx_1d, indexing='xy')
        
        # Convert to finest mesh linear indices
        return (jj * finest_n + ii).ravel()

    # ---- Hierarchy construction ----

    def _build_hierarchy(self) -> None:
        """Build all levels with C and D matrices."""
        self.levels = [{} for _ in range(self.n_levels)]
        
        n_finest_axis = self._nodes_per_axis_at_level(self.n_levels - 1)
        
        for k in range(self.n_levels):
            n_k_axis = self._nodes_per_axis_at_level(k)
            self.levels[k]['n_nodes'] = self._count_nodes_at_level(k)
            self.levels[k]['n_axis'] = n_k_axis
            # Store as 2D grid (n_k_axis, n_k_axis) -> finest-mesh index
            grid_2d = self._node_indices_at_level(k).reshape(n_k_axis, n_k_axis)
            self.levels[k]['node_indices'] = grid_2d.ravel()
            self.levels[k]['grid_2d'] = grid_2d
        
        # Build C and D for each level transition (k -> k+1)
        for k in range(self.n_levels - 1):
            C = self._build_restriction_matrix(k)
            D = self._build_detail_matrix(k, C)
            self.levels[k + 1]['C'] = C
            self.levels[k]['D'] = D
        
        # Precompute patch data for localization
        if self.localization_radius is not None:
            #l = int(self.localization_radius)
            radii = np.broadcast_to(self.localization_radius, (self.n_levels,)).astype(int)
            def _build_patch(grid_2d, n_axis, ix, iy):
                """Build a patch centered at grid position (ix, iy)."""
                l = radii[k]
                jx_min = max(0, ix - l)
                jx_max = min(n_axis, ix + l + 1)
                jy_min = max(0, iy - l)
                jy_max = min(n_axis, iy + l + 1)
                meas_indices = grid_2d[jy_min:jy_max, jx_min:jx_max].ravel()
                fine_min = grid_2d[jy_min, jx_min]
                fine_max = grid_2d[jy_max - 1, jx_max - 1]
                fx_min = fine_min % n_finest_axis
                fy_min = fine_min // n_finest_axis
                fx_max = fine_max % n_finest_axis
                fy_max = fine_max // n_finest_axis
                fx = np.arange(fx_min, fx_max + 1)
                fy = np.arange(fy_min, fy_max + 1)
                fxx, fyy = np.meshgrid(fx, fy, indexing='xy')
                dof_indices = (fyy * n_finest_axis + fxx).ravel()
                return {
                    'dof_indices': dof_indices,
                    'meas_indices': meas_indices,
                    'fx_min': fx_min, 'fx_max': fx_max,
                    'fy_min': fy_min, 'fy_max': fy_max,
                }
            
            # Gamblet patches: one per level-k node, centered at that node
            for k in range(self.n_levels):
                l = radii[k]
                n_k_axis = self.levels[k]['n_axis']
                grid_2d = self.levels[k]['grid_2d']
                n_nodes = self.levels[k]['n_nodes']
                all_ix = np.arange(n_nodes) % n_k_axis
                all_iy = np.arange(n_nodes) // n_k_axis
                jx_mins = np.maximum(0, all_ix - l)
                jx_maxs = np.minimum(n_k_axis, all_ix + l + 1)
                jy_mins = np.maximum(0, all_iy - l)
                jy_maxs = np.minimum(n_k_axis, all_iy + l + 1)
                patches = []
                for i in range(n_nodes):
                    meas_indices = grid_2d[jy_mins[i]:jy_maxs[i], jx_mins[i]:jx_maxs[i]].ravel()
                    fine_min = grid_2d[jy_mins[i], jx_mins[i]]
                    fine_max = grid_2d[jy_maxs[i]-1, jx_maxs[i]-1]
                    fx_min = fine_min % n_finest_axis
                    fy_min = fine_min // n_finest_axis
                    fx_max = fine_max % n_finest_axis
                    fy_max = fine_max // n_finest_axis
                    fx = np.arange(fx_min, fx_max + 1)
                    fy = np.arange(fy_min, fy_max + 1)
                    fxx, fyy = np.meshgrid(fx, fy, indexing='xy')
                    dof_indices = (fyy * n_finest_axis + fxx).ravel()
                    patches.append({
                        'dof_indices': dof_indices,
                        'meas_indices': meas_indices,
                        'fx_min': fx_min, 'fx_max': fx_max,
                        'fy_min': fy_min, 'fy_max': fy_max,
                    })
                self.levels[k]['patches'] = patches
            
            # Detail patches: one per detail function at level k,
            # centered at its associated level-(k+1) node,
            # with measurements at level-(k+1) nodes
            for k in range(self.n_levels - 1):
                l = radii[k + 1] 
                D = self.levels[k]['D']
                D_csr = D.tocsr()
                indptr = D_csr.indptr
                d_indices = D_csr.indices
                d_data = D_csr.data
                n_k1_axis = self.levels[k + 1]['n_axis']
                grid_k1 = self.levels[k + 1]['grid_2d']
                n_detail = D.shape[0]
                centers = np.empty(n_detail, dtype=np.intp)
                for i in range(n_detail):
                    s, e = indptr[i], indptr[i+1]
                    centers[i] = d_indices[s + np.argmax(np.abs(d_data[s:e]))]
                all_ix = centers % n_k1_axis
                all_iy = centers // n_k1_axis
                jx_mins = np.maximum(0, all_ix - l)
                jx_maxs = np.minimum(n_k1_axis, all_ix + l + 1)
                jy_mins = np.maximum(0, all_iy - l)
                jy_maxs = np.minimum(n_k1_axis, all_iy + l + 1)
                detail_patches = []
                for i in range(n_detail):
                    meas_indices = grid_k1[jy_mins[i]:jy_maxs[i], jx_mins[i]:jx_maxs[i]].ravel()
                    fine_min = grid_k1[jy_mins[i], jx_mins[i]]
                    fine_max = grid_k1[jy_maxs[i]-1, jx_maxs[i]-1]
                    fx_min = fine_min % n_finest_axis
                    fy_min = fine_min // n_finest_axis
                    fx_max = fine_max % n_finest_axis
                    fy_max = fine_max // n_finest_axis
                    fx = np.arange(fx_min, fx_max + 1)
                    fy = np.arange(fy_min, fy_max + 1)
                    fxx, fyy = np.meshgrid(fx, fy, indexing='xy')
                    dof_indices = (fyy * n_finest_axis + fxx).ravel()
                    detail_patches.append({
                        'dof_indices': dof_indices,
                        'meas_indices': meas_indices,
                        'fx_min': fx_min, 'fx_max': fx_max,
                        'fy_min': fy_min, 'fy_max': fy_max,
                    })
                self.levels[k]['detail_patches'] = detail_patches

    def _build_restriction_matrix(self, level: int) -> csr_matrix:
        """
        Build C matrix from level+1 to level (restriction).
        
        C is (n_coarse, n_fine) where C @ fine_values = coarse_values.
        Coarse nodes correspond to every other fine node.
        """
        n_coarse = self._count_nodes_at_level(level)
        n_fine = self._count_nodes_at_level(level + 1)
        
        nc_axis = self._nodes_per_axis_at_level(level)
        nf_axis = self._nodes_per_axis_at_level(level + 1)
        
        # Vectorized: coarse node (i,j) maps to fine node (2i, 2j)
        ic, jc = np.meshgrid(np.arange(nc_axis), np.arange(nc_axis), indexing='xy')
        ic = ic.ravel()
        jc = jc.ravel()
        
        coarse_idx = jc * nc_axis + ic
        fine_idx = (2 * jc) * nf_axis + (2 * ic)
        
        h = 0.5  # dyadic
        d = 2
        data = np.full(n_coarse, h ** (level * d / 2))
        C = csr_matrix((data, (coarse_idx, fine_idx)), shape=(n_coarse, n_fine))
        
        return C
    
    def _build_detail_matrix(self, level: int, C: csr_matrix) -> csr_matrix:
        """Build D matrix (right kernel of C)."""
        #C = self.levels[level + 1]['C']
        n_coarse, n_fine = C.shape
        
        # Coarse indices: every other node (2i, 2j pattern)
        nc_axis = self._nodes_per_axis_at_level(level)
        nf_axis = self._nodes_per_axis_at_level(level + 1)
        
        ic, jc = np.meshgrid(np.arange(nc_axis), np.arange(nc_axis), indexing='xy')
        coarse_indices = (2 * jc.ravel()) * nf_axis + (2 * ic.ravel())
        
        # Detail indices: all other nodes
        detail_indices = np.setdiff1d(np.arange(n_fine), coarse_indices)
        
        # Extract R = C[:, detail_indices]
        R = C[:, detail_indices]
        
        # D = [[-R], [I]] then unpermute
        D_perm = sp.csr_matrix( sp.vstack([-R, sp.eye(len(detail_indices))]) )
        
        # Unpermute
        perm = np.concatenate([coarse_indices, detail_indices])
        inv_perm = np.argsort(perm)
        D = D_perm[inv_perm, :]
        
        return D.T
    
    # ---- Stiffness assembly ----

    def _assemble_stiffness(self) -> csr_matrix:
        """Assemble stiffness matrix on finest mesh using vectorized operations."""
        n_nodes = self.nodes.shape[0]
        n_cells = self.cells.shape[0]
        
        # Gauss quadrature points and weights (2x2)
        gp = 1.0 / np.sqrt(3.0)
        gauss_pts = np.array([[-gp, -gp], [gp, -gp], [gp, gp], [-gp, gp]])
        gauss_wts = np.ones(4)
        
        # Get cell node coordinates: (n_cells, 4, 2)
        cell_nodes = self.nodes[self.cells]
        
        # Precompute physical coords of all Gauss points: (n_cells, 4, 2)
        N_gp = np.array([
            [(1 - xi) * (1 - eta) / 4 for xi, eta in gauss_pts],
            [(1 + xi) * (1 - eta) / 4 for xi, eta in gauss_pts],
            [(1 + xi) * (1 + eta) / 4 for xi, eta in gauss_pts],
            [(1 - xi) * (1 + eta) / 4 for xi, eta in gauss_pts],
        ]).T  # (4_gp, 4_nodes)
        gauss_phys = np.einsum('qi,cid->cqd', N_gp, cell_nodes)  # (n_cells, 4, 2)
        
        # Accumulate element stiffness
        K_local = np.zeros((n_cells, 4, 4))
        
        for gp_idx, (xi, eta) in enumerate(gauss_pts):
            w = gauss_wts[gp_idx]
            
            # Evaluate coeff at this Gauss point for all cells
            gp_coords = gauss_phys[:, gp_idx, :]  # (n_cells, 2)
            coeff_vals = self.coeff(gp_coords[:, 0], gp_coords[:, 1])
            if self.scalar_coeff:
                if gp_idx == 0:
                    self.a_gauss = np.zeros((n_cells, 4), dtype=np.float32)
                self.a_gauss[:, gp_idx] = coeff_vals
                coeff_matrix = np.zeros((n_cells, 2, 2))
                coeff_matrix[:, 0, 0] = coeff_vals
                coeff_matrix[:, 1, 1] = coeff_vals
            else:
                coeff_matrix = coeff_vals
            
            # Shape function gradients in reference coords: (4, 2)
            dN_dxi = self._quad_shape_grads(xi, eta)
            
            # Jacobian for all cells: (n_cells, 2, 2)
            J = np.einsum('cij,jk->cik', cell_nodes.transpose(0, 2, 1), dN_dxi)
            
            # Determinant and inverse
            detJ = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            
            invJ = np.zeros_like(J)
            invJ[:, 0, 0] =  J[:, 1, 1] / detJ
            invJ[:, 0, 1] = -J[:, 0, 1] / detJ
            invJ[:, 1, 0] = -J[:, 1, 0] / detJ
            invJ[:, 1, 1] =  J[:, 0, 0] / detJ
            
            # Shape function gradients in physical coords: (n_cells, 4, 2)
            dN_dx = np.einsum('cij,kj->cki', invJ, dN_dxi)
            
            # Element stiffness: K_ij = dN_i^T @ A @ dN_j
            K_contrib = np.einsum('cid,cde,cje->cij', dN_dx, coeff_matrix, dN_dx) * detJ[:, None, None] * w
            K_local += K_contrib
        
        # Build sparse matrix from element contributions
        ii = self.cells[:, :, None]  # (n_cells, 4, 1)
        jj = self.cells[:, None, :]  # (n_cells, 1, 4)
        
        row_idx = np.broadcast_to(ii, (n_cells, 4, 4)).ravel()
        col_idx = np.broadcast_to(jj, (n_cells, 4, 4)).ravel()
        values = K_local.ravel()
        
        A = csr_matrix((values, (row_idx, col_idx)), shape=(n_nodes, n_nodes))
        
        return A

    
    def _quad_shape_grads(self, xi: float, eta: float) -> np.ndarray:
        """
        Shape function gradients in reference coordinates.
        
        Bilinear quad with nodes at (-1,-1), (1,-1), (1,1), (-1,1).
        Returns (4, 2) array: dN_dxi[i, :] = [dN_i/dxi, dN_i/deta]
        """
        return np.array([
            [-(1 - eta) / 4, -(1 - xi) / 4],
            [(1 - eta) / 4, -(1 + xi) / 4],
            [(1 + eta) / 4, (1 + xi) / 4],
            [-(1 + eta) / 4, (1 - xi) / 4],
        ])

    # ---- Boundary conditions ----

    def _get_boundary_nodes(self) -> np.ndarray:
        """Return indices of nodes on domain boundary."""
        xmin, xmax, ymin, ymax = self.bounds
        tol = 1e-12 * max(xmax - xmin, ymax - ymin)
        
        on_boundary = (
            (np.abs(self.nodes[:, 0] - xmin) < tol) |
            (np.abs(self.nodes[:, 0] - xmax) < tol) |
            (np.abs(self.nodes[:, 1] - ymin) < tol) |
            (np.abs(self.nodes[:, 1] - ymax) < tol)
        )
        
        return np.where(on_boundary)[0]

    def _apply_boundary_conditions(self, A: csr_matrix) -> csr_matrix:
        """Zero out rows/cols for Dirichlet boundary nodes, put 1 on diagonal."""
        A = A.tolil()
        
        for node in self._boundary_nodes:
            A[node, :] = 0
            A[:, node] = 0
            A[node, node] = 1.0
        
        return A.tocsr()

    # ---- Gamblet computation ----

    def _compute_gamblets(self, n_cutoff = 1000, use_cg=False, cg_tol=None, cg_maxiter=None, max_level=None, use_amg = False, amg_tol = 1e-6, amg_cutoff = 400) -> None:
        """
        Compute gamblets and detail functions directly via localized KKT solves.
        
        Each basis function is computed independently as a constrained energy
        minimizer against the finest-mesh stiffness matrix A. All levels can
        be computed in parallel.
        
        Produces:
            levels[0]['Phi']  - coarsest gamblets (n_0 x N), CSC
            levels[k]['Psi']  - detail functions for k=0..n_levels-2 (d_k x N), CSC
            levels[0]['A_coarse'] - projected coarse stiffness, factorized
            levels[k]['B']    - projected detail stiffness, factorized
        """
        A = self.levels[-1]['A']
        A_csc = A.tocsc()
        n_finest = A.shape[0]
        localized = self.localization_radius is not None
        n_jobs = self.n_jobs
        
        def _solve_level(k, n_basis, rhs_func, patches_override=None):
            """Solve all KKT systems for one level.
            
            Args:
                k: level index (determines measurement nodes)
                n_basis: number of basis functions at this level
                rhs_func: callable(i) -> RHS vector b in M_loc w = b
                patches_override: if given, use these patches instead of
                    self.levels[k]['patches']
                
            Returns:
                CSC matrix (n_basis x n_finest), one row per basis function
            """
            meas_global = self.levels[k]['node_indices']
            
            if localized:
                
                #patches = patches_override if patches_override is not None \
                patches = patches_override if patches_override is not None \
                    else self.levels[k]['patches']
                
                # Ensure contiguity flag exists
                for p in patches:
                    if '_contig' not in p:
                        dof = p['dof_indices']
                        p['_contig'] = dof[-1] - dof[0] + 1 == len(dof)

                
                
                # Check contiguity once per patch
                for p in patches:
                    dof = p['dof_indices']
                    p['_contiguous'] = len(dof) > 1 and dof[-1] - dof[0] + 1 == len(dof)
                                                            
                A_data = A_csc.data
                A_indices = A_csc.indices
                A_indptr = A_csc.indptr
                A_shape = A_csc.shape
                
                # Precompute all RHS rows
                rhs_rows = [rhs_func(i) for i in range(n_basis)]
                
                results = Parallel(n_jobs=n_jobs, backend='loky')(
                    delayed(_solve_one_worker)(
                        i,
                        patches[i]['dof_indices'],
                        patches[i]['meas_indices'],
                        meas_global,
                        A_data, A_indices, A_indptr, A_shape,
                        rhs_rows[i],
                        self.n_cutoff,
                        patches[i]['_contig'],
                        use_cg, 
                        cg_tol, 
                        cg_maxiter,
                        use_amg,
                        amg_tol,
                        amg_cutoff
                    )
                    for i in range(n_basis)
                )
                
                rows, cols, vals = [], [], []
                for i, col_idx, v in results:
                    rows.extend([i] * len(col_idx))
                    cols.extend(col_idx.tolist())
                    vals.extend(v.tolist())
                
                return sp.csc_matrix(
                    (vals, (rows, cols)), shape=(n_basis, n_finest)
                )
            else:
                # Global (exact) solve: one KKT system per level
                n_meas = len(meas_global)
                M = sp.csc_matrix(
                    (np.ones(n_meas), (np.arange(n_meas), meas_global)),
                    shape=(n_meas, n_finest)
                )
                
                Z = sp.csc_matrix((n_meas, n_meas))
                KKT = sp.bmat([
                    [A_csc, M.T],
                    [M,     Z ],
                ], format='csc')
                KKT_factor = splu(KKT)
                
                rows, cols, vals = [], [], []
                for i in range(n_basis):
                    b_full = rhs_func(i)
                    rhs_kkt = np.zeros(n_finest + n_meas)
                    rhs_kkt[n_finest:] = b_full
                    
                    sol = KKT_factor.solve(rhs_kkt)
                    w = sol[:n_finest]
                    
                    nz = np.nonzero(w)[0]
                    rows.extend([i] * len(nz))
                    cols.extend(nz.tolist())
                    vals.extend(w[nz].tolist())
                
                return sp.csc_matrix(
                    (vals, (rows, cols)), shape=(n_basis, n_finest)
                )
        
        # --- Build all levels in parallel ---
        # Prepare task list: (level_key, k, n_basis, rhs_func, patches_override)
        def _build_phi0():
            n_0 = self.levels[0]['n_nodes']
            return _solve_level(
                k=0, n_basis=n_0,
                rhs_func=lambda i: np.eye(n_0)[i],
            )
        
        def _build_psi(k):
            D = self.levels[k]['D']
            D_csr = D.tocsr()
            d_k = D.shape[0]
            n_k1 = D.shape[1]
            indptr = D_csr.indptr
            indices = D_csr.indices
            data = D_csr.data
            
            def rhs_func(i):
                s, e = indptr[i], indptr[i+1]
                row = np.zeros(n_k1)
                row[indices[s:e]] = data[s:e]
                return row
            
            detail_patches = self.levels[k].get('detail_patches', None)
            return _solve_level(
                k=k + 1, n_basis=d_k,
                rhs_func=rhs_func,
                patches_override=detail_patches,
            )
        
        # All level constructions are independent — run in parallel
        # Use n_jobs=1 for the outer loop when inner solves are already parallel
        #if localized:
        # Inner solves are parallel, so run outer loop sequentially
        n_psi_levels = self.n_levels - 1 if max_level is None else min(max_level, self.n_levels - 1)

        if localized:
            self.levels[0]['Phi'] = _build_phi0()
            for k in range(n_psi_levels):
                self.levels[k]['Psi'] = _build_psi(k)
        else:
            # Exact solves share a factorization per level, not parallelizable
            # within level, so parallelize across levels
            tasks = [delayed(_build_phi0)()]
            for k in range(self.n_levels - 1):
                tasks.append(delayed(_build_psi)(k))
            
            results = Parallel(n_jobs=n_jobs, backend='loky')(
                delayed(_solve_one_worker)(i) for i in range(n_basis)
            )
                        
            self.levels[0]['Phi'] = results[0]
            for idx, k in enumerate(range(self.n_levels - 1)):
                self.levels[k]['Psi'] = results[idx + 1]
        
        # --- Assemble projected operators for solve phase ---
        Phi0 = self.levels[0]['Phi']
        A0 = Phi0 @ A @ Phi0.T
        self.levels[0]['A_coarse'] = A0
        self.levels[0]['A_factor'] = splu(A0.tocsc())

        for k in range(n_psi_levels):
            Psi = self.levels[k]['Psi']
            if self.use_cg and self.sparse_B_matvec:
                APsiT = A @ Psi.T
                diag_B = np.array((Psi.multiply(APsiT.T)).sum(axis=1)).flatten()
                diag_B[diag_B == 0] = 1.0
                self.levels[k]['B_diag'] = diag_B
            elif self.use_cg:
                B = Psi @ A @ Psi.T
                self.levels[k]['B'] = B
            else:
                B = Psi @ A @ Psi.T
                self.levels[k]['B'] = B
                self.levels[k]['B_factor'] = splu(B.tocsc())
    # ---- Solve subroutines ----

    def _project_rhs(self, g: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
        """Assemble RHS vector from source function using mass-lumping."""
        n_nodes = self.nodes.shape[0]
        
        # Get cell node coordinates
        cell_nodes = self.nodes[self.cells]
        
        # Cell areas (cross product of diagonals / 2)
        v1 = cell_nodes[:, 2] - cell_nodes[:, 0]
        v2 = cell_nodes[:, 3] - cell_nodes[:, 1]
        areas = 0.5 * np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
        
        # Evaluate g at nodes
        g_vals = g(self.nodes[:, 0], self.nodes[:, 1])
        
        # Lumped mass: each node gets 1/4 of adjacent cell areas
        rhs = np.zeros(n_nodes)
        np.add.at(rhs, self.cells.ravel(), 
                  np.repeat(0.25 * areas, 4) * g_vals[self.cells.ravel()])
        
        # Zero out boundary
        rhs[self._boundary_nodes] = 0
        
        return rhs

    def _forward_rhs(self, rhs: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Project RHS directly onto coarse and detail bases.
        
        Returns:
            (coarse_rhs, [detail_rhs_0, detail_rhs_1, ...])
        """
        coarse_rhs = self.levels[0]['Phi'] @ rhs
        detail_rhs = []
        for k in range(self.n_levels - 1):
            detail_rhs.append(self.levels[k]['Psi'] @ rhs)
        return coarse_rhs, detail_rhs

    def _solve_coarsest(self, rhs: np.ndarray) -> np.ndarray:
        """Solve A^(0) u^(0) = g^(0)."""
        return self.levels[0]['A_factor'].solve(rhs)

    def _solve_wavelet_correction(self, level: int, rhs: np.ndarray, verbose: bool = False) -> Tuple[np.ndarray, int]:
        """Solve B^(k) w^(k) = rhs for wavelet coefficients.
        
        Returns:
            (w, n_iters): solution and number of CG iterations
        """
        if self.use_cg:
            n_iters = [0]
            def callback(x):
                n_iters[0] += 1
            
            if self.sparse_B_matvec:
                Psi = self.levels[level]['Psi']
                A = self.levels[-1]['A']
                n_wavelet = Psi.shape[0]


                def B_matvec(x):
                    return Psi @ (A @ (Psi.T @ x))
                
                B_op = LinearOperator((n_wavelet, n_wavelet), matvec=B_matvec)
                diag_B = self.levels[level]['B_diag']
         
                M = LinearOperator((n_wavelet, n_wavelet),
                    matvec=lambda x: x / diag_B)
                w, info = cg(B_op, rhs, M=M, rtol=self.cg_tol,
                             maxiter=self.cg_maxiter, callback=callback)
            else:
                B = self.levels[level]['B']
                diag_B = np.array(B.diagonal()).flatten()
                diag_B[diag_B == 0] = 1.0
                M = LinearOperator(B.shape, matvec=lambda x: 0.10 * x / diag_B)
                w, info = cg(B, rhs, M=M, rtol=self.cg_tol,
                             maxiter=self.cg_maxiter, callback=callback)
            
            if verbose:
                print(f"  Level {level}: {n_iters[0]} CG iterations")
            
            return w, n_iters[0]
        else:
            return self.levels[level]['B_factor'].solve(rhs), 0

    def _sum_contributions(
        self,
        coarse_sol: np.ndarray,
        wavelet_sols: List[np.ndarray],
    ) -> np.ndarray:
        """Sum coarse solution and wavelet corrections to finest mesh."""
        # Coarse contribution
        Phi_coarse = self.levels[0]['Phi']
        u = Phi_coarse.T @ coarse_sol
        
        # Wavelet contributions
        for k, w in enumerate(wavelet_sols, start=1):
            Psi = self.levels[k - 1]['Psi']
            u += Psi.T @ w
        
        return u

    # ---- Visualization helpers ----

    def _make_triangulation(self) -> Triangulation:
        """Create matplotlib triangulation from quad mesh."""
        n_cells = self.cells.shape[0]
        triangles = np.zeros((2 * n_cells, 3), dtype=np.int64)
        
        triangles[0::2, 0] = self.cells[:, 0]
        triangles[0::2, 1] = self.cells[:, 1]
        triangles[0::2, 2] = self.cells[:, 2]
        
        triangles[1::2, 0] = self.cells[:, 0]
        triangles[1::2, 1] = self.cells[:, 2]
        triangles[1::2, 2] = self.cells[:, 3]
        
        return Triangulation(self.nodes[:, 0], self.nodes[:, 1], triangles)

    def compute_residual_indicator(self, u, g, r):
        """
        Compute residual-based error indicator for each level-r element.
        
        eta_K = h_K * ||g - Au||_{L2(K)}
        
        Args:
            u: current solution (n_finest,)
            g: RHS vector (n_finest,)
            r: coarse level index
        
        Returns:
            eta: (n_elements_r,) per-element indicator
        """
        A   = self.levels[-1]['A']
        res = g - A @ u
    
        node_idx_r = self.levels[r]['node_indices']
        n_r_axis   = self.levels[r]['n_axis']
        h_r        = 1.0 / (n_r_axis - 1)
    
        ix  = np.arange(n_r_axis - 1)
        iy  = np.arange(n_r_axis - 1)
        ixx, iyy = np.meshgrid(ix, iy, indexing='xy')
        ixx = ixx.ravel()
        iyy = iyy.ravel()
    
        c00 = iyy       * n_r_axis + ixx
        c10 = iyy       * n_r_axis + ixx + 1
        c01 = (iyy + 1) * n_r_axis + ixx
        c11 = (iyy + 1) * n_r_axis + ixx + 1
    
        c00f = node_idx_r[c00]
        c10f = node_idx_r[c10]
        c01f = node_idx_r[c01]
        c11f = node_idx_r[c11]
    
        res_elem = 0.25 * (res[c00f]**2 + res[c10f]**2 + res[c01f]**2 + res[c11f]**2)
        eta      = h_r * np.sqrt(res_elem * h_r**2)
    
        return eta
    
    
    def mark_elements(self, eta, theta=0.5):
        """
        Dörfler marking: find minimal set of elements capturing
        fraction theta of total error squared.
        
        Args:
            eta:   (n_elements,) per-element indicator
            theta: fraction of total error to capture (default 0.5)
        
        Returns:
            marked: boolean array (n_elements,) of marked elements
        """
        eta2       = eta ** 2
        total      = eta2.sum()
        threshold  = theta * total
    
        # Sort descending, accumulate until threshold reached
        sort_idx   = np.argsort(eta2)[::-1]
        cumsum     = np.cumsum(eta2[sort_idx])
        n_marked   = np.searchsorted(cumsum, threshold) + 1
    
        marked            = np.zeros(len(eta), dtype=bool)
        marked[sort_idx[:n_marked]] = True
        return marked


    
    def find_refinement_dofs(self, marked_elements, r):
        """
        Find level-(r+1) nodes whose detail patches are fully contained
        in the expanded marked region (marked elements + one-element border).
        
        Args:
            marked_elements: boolean array (n_elements_r,) of marked elements
            r:               coarse level index
        
        Returns:
            dof_indices: array of level-(r+1) node indices in I^(r)_delta
        """
        n_r_axis = self.levels[r]['n_axis']
    
        # Get (ix, iy) of marked level-r elements
        ix = np.arange(n_r_axis - 1)
        iy = np.arange(n_r_axis - 1)
        ixx, iyy = np.meshgrid(ix, iy, indexing='xy')
        ixx = ixx.ravel()
        iyy = iyy.ravel()
    
        marked_ix = ixx[marked_elements]
        marked_iy = iyy[marked_elements]
    
        # Expand by one element border and deduplicate
        offsets = np.array([-1, 0, 1])
        exp_ix = (marked_ix[:, None] + offsets[None, :]).ravel()
        exp_iy = (marked_iy[:, None] + offsets[None, :]).ravel()
        # all combinations
        exp_ix = np.repeat(exp_ix, 3)
        exp_iy = np.tile(exp_iy.reshape(-1, 3), 3).ravel()  # wrong, redo
        
        # correct all combinations
        dix = np.repeat(marked_ix, 9) + np.tile(np.repeat(offsets, 3), len(marked_ix))
        diy = np.repeat(marked_iy, 9) + np.tile(np.tile(offsets, 3), len(marked_iy))
        dix = np.clip(dix, 0, n_r_axis - 2)
        diy = np.clip(diy, 0, n_r_axis - 2)
        expanded_set = set(zip(diy.tolist(), dix.tolist()))
    
        # For each level-(r+1) detail patch, check full containment
        # detail_patches[j] has fx_min, fx_max, fy_min, fy_max in finest mesh coords
        # Convert to level-r element coords and check all elements are in expanded_set
        detail_patches = self.levels[r].get('detail_patches', self.levels[r+1].get('patches'))
        node_idx_r     = self.levels[r]['node_indices']
        n_finest_axis  = self.levels[-1]['n_axis']
        refinement_factor = n_finest_axis // (n_r_axis - 1) - 1  # finest cells per level-r cell
    
        # Actually use level-r element size in finest mesh coords
        cells_per_r = (n_finest_axis - 1) // (n_r_axis - 1)
    
        dof_indices = []
        for j, p in enumerate(detail_patches):
            fx_min = p['fx_min']
            fx_max = p['fx_max']
            fy_min = p['fy_min']
            fy_max = p['fy_max']
    
            # Convert patch fine-mesh cell bounds to level-r element indices
            ex_min = fx_min // cells_per_r
            ex_max = (fx_max - 1) // cells_per_r
            ey_min = fy_min // cells_per_r
            ey_max = (fy_max - 1) // cells_per_r
    
            # Check all level-r elements covering this patch are in expanded_set
            ex_range = np.arange(ex_min, ex_max + 1)
            ey_range = np.arange(ey_min, ey_max + 1)
            exx, eyy = np.meshgrid(ex_range, ey_range, indexing='xy')
            patch_elems = set(zip(eyy.ravel().tolist(), exx.ravel().tolist()))
    
            if patch_elems.issubset(expanded_set):
                dof_indices.append(j)
    
        return np.array(dof_indices, dtype=np.intp)
        
    def build_adaptive_detail(self, dof_indices, r, use_cg=False, cg_tol=None, cg_maxiter=None):
        """
        Construct detail functions chi^(r)_j for j in dof_indices only.
        
        Args:
            dof_indices: array of level-(r+1) node indices to construct
            r:           coarse level index
            use_cg:      use CG for local solves
            cg_tol:      CG tolerance
            cg_maxiter:  CG max iterations
        
        Returns:
            Psi_adaptive: sparse matrix (len(dof_indices), n_finest)
        """
        from joblib import Parallel, delayed
    
        A     = self.levels[-1]['A']
        A_csc = A.tocsc()
        n_finest = A.shape[0]
    
        D     = self.levels[r]['D']
        D_csr = D.tocsr()
        indptr  = D_csr.indptr
        indices = D_csr.indices
        data    = D_csr.data
        n_k1    = D.shape[1]
    
        meas_global = self.levels[r + 1]['node_indices']
    
        detail_patches = self.levels[r].get('detail_patches', self.levels[r+1].get('patches'))
    
        A_data    = A_csc.data
        A_indices = A_csc.indices
        A_indptr  = A_csc.indptr
        A_shape   = A_csc.shape
    
        def rhs_func(i):
            s, e = indptr[i], indptr[i + 1]
            row = np.zeros(n_k1)
            row[indices[s:e]] = data[s:e]
            return row
    
        rhs_rows = [rhs_func(i) for i in dof_indices]
    
        results = Parallel(n_jobs=self.n_jobs, backend='loky')(
            delayed(_solve_one_worker)(
                idx,
                detail_patches[i]['dof_indices'],
                detail_patches[i]['meas_indices'],
                meas_global,
                A_data, A_indices, A_indptr, A_shape,
                rhs_rows[pos],
                self.n_cutoff,
                detail_patches[i].get('_contiguous', False),
                use_cg,
                cg_tol,
                cg_maxiter,
            )
            for pos, (idx, i) in enumerate(zip(range(len(dof_indices)), dof_indices))
        )
    
        rows, cols, vals = [], [], []
        for local_idx, col_idx, v in results:
            rows.extend([local_idx] * len(col_idx))
            cols.extend(col_idx.tolist())
            vals.extend(v.tolist())
    
        return sp.csc_matrix(
            (vals, (rows, cols)), shape=(len(dof_indices), n_finest)
        )
    
    
    
    def solve_truncated(self, g, n_coarse, n_smooth=3):
        """
        Solve Au = g using truncated gamblet basis up to level n_coarse,
        followed by n_smooth Jacobi iterations on the residual.
    
        Args:
            solver:   built GambletSolver
            g:        RHS vector (n_finest,)
            n_coarse: number of levels to include (0 = Phi_0 only,
                      1 = Phi_0 + Psi_0, etc.)
            n_smooth: number of Jacobi iterations on residual
    
        Returns:
            u: solution vector (n_finest,)
        """
        import numpy as np
    
        A = self.levels[-1]['A']
    
        # --- Coarse solve ---
        Phi0    = self.levels[0]['Phi']
        u       = Phi0.T @ self.levels[0]['A_factor'].solve(Phi0 @ g)
    
        for k in range(n_coarse):
            Psi_k   = self.levels[k]['Psi']
            g_k     = Psi_k @ g
            alpha_k = self.levels[k]['B_factor'].solve(g_k)
            u       = u + Psi_k.T @ alpha_k
    
        # --- Richardson smoothing on residual ---
        rho = A.diagonal().max()
        omega = 1.0 / rho
        
        for _ in range(n_smooth):
            u = u + omega * (g - A @ u)
        return u


        
    def _compute_gamblets_gpu(self, use_cg=False, cg_tol=None, cg_maxiter=None, max_level=None, use_amg = False, amg_tol = None, amg_cutoff = 400) -> None:
        import torch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device.type == 'cpu':
            print('No GPU available, falling back to CPU path')
            self._compute_gamblets(use_cg=use_cg, cg_tol=cg_tol,
                                   cg_maxiter=cg_maxiter, max_level=max_level)
            return
    
        A      = self.levels[-1]['A']
        n_finest = A.shape[0]
        n_psi_levels = self.n_levels - 1 if max_level is None else min(max_level, self.n_levels - 1)
        n_finest_axis = self.levels[-1]['n_axis']
    
        # --- Precompute mesh data on GPU ---
        nodes_gpu = torch.tensor(self.nodes, dtype=torch.float32, device=device)  # (n_nodes, 2)
        cells_gpu = torch.tensor(self.cells, dtype=torch.int64,   device=device)  # (n_cells, 4)
        #a_gauss   = torch.tensor(self.levels[-1].get('a_gauss',
        #                np.ones((self.cells.shape[0], 4), dtype=np.float32)),
        #                dtype=torch.float32, device=device)                        # (n_cells, 4)
        a_gauss = torch.tensor(self.a_gauss, dtype=torch.float32, device=device)
        # --- Gauss quadrature constants on GPU ---
        gp  = 1.0 / np.sqrt(3.0)
        gauss_pts = torch.tensor([[-gp,-gp],[gp,-gp],[gp,gp],[-gp,gp]],
                                  dtype=torch.float32, device=device)              # (4, 2)
        gauss_wts = torch.ones(4, dtype=torch.float32, device=device)
    
        def _quad_shape_grads_gpu(xi, eta):
            """Shape function gradients in reference coords, (4, 2)."""
            return torch.tensor([
                [-(1-eta)/4, -(1-xi)/4],
                [ (1-eta)/4, -(1+xi)/4],
                [ (1+eta)/4,  (1+xi)/4],
                [-(1+eta)/4,  (1-xi)/4],
            ], dtype=torch.float32, device=device)
            
        def assemble_patches_gpu(patch_list, n_cells_max=None, ny_max=None, nx_max=None):
            n_p   = len(patch_list)
            
            # Compute per-patch sizes
            ny_list = [p['fy_max'] - p['fy_min'] for p in patch_list]
            nx_list = [p['fx_max'] - p['fx_min'] for p in patch_list]
            if ny_max is None: ny_max = max(ny_list)
            if nx_max is None: nx_max = max(nx_list)
            n_dof_max     = (ny_max + 1) * (nx_max + 1)
            n_cells_max   = ny_max * nx_max if n_cells_max is None else n_cells_max
        
            # Build padded cell index arrays: (n_p, n_cells_max)
            cell_indices = np.zeros((n_p, n_cells_max), dtype=np.int64)
            cell_mask    = np.zeros((n_p, n_cells_max), dtype=bool)
            for b, p in enumerate(patch_list):
                ny, nx   = ny_list[b], nx_list[b]
                n_c      = ny * nx
                cell_ix  = np.arange(p['fx_min'], p['fx_max'])
                cell_iy  = np.arange(p['fy_min'], p['fy_max'])
                cxx, cyy = np.meshgrid(cell_ix, cell_iy, indexing='xy')
                cell_indices[b, :n_c] = (cyy * (n_finest_axis - 1) + cxx).ravel()
                cell_mask[b, :n_c]    = True
        
            cell_idx_gpu  = torch.tensor(cell_indices, dtype=torch.int64,   device=device)
            cell_mask_gpu = torch.tensor(cell_mask,    dtype=torch.bool,    device=device)
        
            patch_cells = cells_gpu[cell_idx_gpu]                           # (n_p, n_cells_max, 4)
            patch_nodes = nodes_gpu[patch_cells]                            # (n_p, n_cells_max, 4, 2)
            patch_a     = a_gauss[cell_idx_gpu]                             # (n_p, n_cells_max, 4)
        
            A_loc = torch.zeros(n_p, n_dof_max, n_dof_max,
                                dtype=torch.float32, device=device)
        
            # Local corners for max-size patch
            fy_global = patch_cells // n_finest_axis  # (n_p, n_cells_max, 4)
            fx_global = patch_cells %  n_finest_axis  # (n_p, n_cells_max, 4)
            
            fy_mins_t  = torch.tensor([p['fy_min'] for p in patch_list], dtype=torch.int64, device=device)[:, None, None]
            fx_mins_t  = torch.tensor([p['fx_min'] for p in patch_list], dtype=torch.int64, device=device)[:, None, None]
            nx_list_t  = torch.tensor([p['fx_max'] - p['fx_min'] for p in patch_list], dtype=torch.int64, device=device)[:, None, None]
            
            patch_cells_local = (fy_global - fy_mins_t) * (nx_max + 1) + (fx_global - fx_mins_t)
            # (n_p, n_cells_max, 4)
        
            for gp_idx in range(4):
                xi, eta = gauss_pts[gp_idx, 0].item(), gauss_pts[gp_idx, 1].item()
                w       = gauss_wts[gp_idx]
                dN_dxi  = _quad_shape_grads_gpu(xi, eta)
        
                J    = torch.einsum('pcij,jk->pcik', patch_nodes.transpose(2, 3), dN_dxi)
                detJ = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
        
                invJ = torch.zeros_like(J)
                invJ[..., 0, 0] =  J[..., 1, 1] / detJ
                invJ[..., 0, 1] = -J[..., 0, 1] / detJ
                invJ[..., 1, 0] = -J[..., 1, 0] / detJ
                invJ[..., 1, 1] =  J[..., 0, 0] / detJ
        
                dN_dx = torch.einsum('pcij,kj->pcki', invJ, dN_dxi)
                coeff_vals = patch_a[:, :, gp_idx]
        
                K_elem = torch.einsum('pci,pcj,pc,pc->pcij',
                                      dN_dx[..., 0], dN_dx[..., 0],
                                      coeff_vals, detJ) * w
                K_elem += torch.einsum('pci,pcj,pc,pc->pcij',
                                       dN_dx[..., 1], dN_dx[..., 1],
                                       coeff_vals, detJ) * w
        
                # Zero out padded cells
                K_elem[~cell_mask_gpu] = 0.0
        
                row_idx = patch_cells_local[:, :, :, None].expand(-1, -1, -1, 4)  # (n_p, n_cells_max, 4, 4)
                col_idx = patch_cells_local[:, :, None, :].expand(-1, -1, 4, -1)  # (n_p, n_cells_max, 4, 4)
                A_loc.index_put_(
                    (torch.arange(n_p, device=device)[:, None, None, None].expand(n_p, n_cells_max, 4, 4),
                     row_idx,
                     col_idx),
                    K_elem,
                    accumulate=True
                )
        
            return A_loc, n_dof_max
    
        def _solve_level_gpu(k, n_basis, rhs_func, patches):
            meas_global = self.levels[k]['node_indices']
    
            # Compute free/meas locals for all patches
            all_free_locals = []
            all_meas_locals = []
            for p in patches:
                dof  = p['dof_indices']
                meas = p['meas_indices']
                if p.get('_contiguous', False):
                    meas_local = meas - dof[0]
                else:
                    meas_local = np.searchsorted(dof, meas)
                free_local = np.setdiff1d(np.arange(len(dof)), meas_local, assume_unique=True)
                all_free_locals.append(free_local)
                all_meas_locals.append(meas_local)
    
            # Precompute rhs and b_locs
            rhs_rows = [rhs_func(i) for i in range(n_basis)]
            b_locs   = []
            for i, p in enumerate(patches):
                meas_in_global = np.searchsorted(meas_global, p['meas_indices'])
                b_locs.append(rhs_rows[i][meas_in_global])
    
            # Split interior vs boundary
            interior_idx = []
            boundary_idx = []
            for i, p in enumerate(patches):
                if (p['fx_min'] > 0 and p['fx_max'] < n_finest_axis - 1 and
                    p['fy_min'] > 0 and p['fy_max'] < n_finest_axis - 1):
                    interior_idx.append(i)
                else:
                    boundary_idx.append(i)
    
            rows, cols, vals = [], [], []
    
            def _solve_batch_gpu(batch_idx):
                if not batch_idx:
                    return
            
                n_p         = len(batch_idx)
                n_free_list = [len(all_free_locals[i]) for i in batch_idx]
                n_meas_list = [len(all_meas_locals[i]) for i in batch_idx]
                n_free_max  = max(n_free_list)
            
                # Group by patch size for assembly
                from collections import defaultdict
                size_groups = defaultdict(list)
                for b, i in enumerate(batch_idx):
                    key = (patches[i]['fy_max'] - patches[i]['fy_min'],
                           patches[i]['fx_max'] - patches[i]['fx_min'])
                    size_groups[key].append((b, i))
            
                # Assemble A_FF and rhs per size group, accumulate into single padded batch
                A_FF_batch = torch.zeros(n_p, n_free_max, n_free_max, dtype=torch.float32, device=device)
                rhs_batch  = torch.zeros(n_p, n_free_max,              dtype=torch.float32, device=device)
            
                # Pad diagonal for all patches upfront
                for b in range(n_p):
                    nf = n_free_list[b]
                    if nf < n_free_max:
                        A_FF_batch[b, nf:, nf:] = torch.eye(n_free_max - nf, dtype=torch.float32, device=device)
            
                for (ny, nx), group in size_groups.items():
                    bs      = [b for b, i in group]
                    idxs    = [i for b, i in group]
                    n_pg    = len(group)
            
                    A_loc_g, _ = assemble_patches_gpu(
                        [patches[i] for i in idxs], ny_max=ny, nx_max=nx
                    )  # (n_pg, n_dof, n_dof)
            
                    for gg, (b, i) in enumerate(group):
                        nf = n_free_list[b]
                        nm = n_meas_list[b]
                        fl = torch.tensor(all_free_locals[i], dtype=torch.int64, device=device)
                        ml = torch.tensor(all_meas_locals[i], dtype=torch.int64, device=device)
                        A_FF = A_loc_g[gg][fl[:, None], fl[None, :]]
                        A_FC = A_loc_g[gg][fl[:, None], ml[None, :]]
                        b_loc = torch.tensor(b_locs[i], dtype=torch.float32, device=device)
                        A_FF_batch[b, :nf, :nf] = A_FF
                        rhs_batch[b, :nf]       = -(A_FC @ b_loc)
            
                # Single solve
                w_F_batch = torch.linalg.solve(A_FF_batch, rhs_batch.unsqueeze(-1)).squeeze(-1)
                w_F_cpu   = w_F_batch.cpu().numpy()
            
                for b, i in enumerate(batch_idx):
                    nf   = n_free_list[b]
                    dof  = patches[i]['dof_indices']
                    n_dof = len(dof)
                    w    = np.zeros(n_dof)
                    w[all_free_locals[i]] = w_F_cpu[b, :nf]
                    w[all_meas_locals[i]] = b_locs[i]
                    nz   = np.nonzero(w)[0]
                    rows.extend([i] * len(nz))
                    cols.extend(dof[nz].tolist())
                    vals.extend(w[nz].tolist())
    
            #_solve_batch_gpu(interior_idx)
            #_solve_batch_gpu(boundary_idx)
            _solve_batch_gpu(interior_idx + boundary_idx)   
            return sp.csc_matrix((vals, (rows, cols)), shape=(n_basis, n_finest))
    
        def _build_phi0_gpu():
            n_0     = self.levels[0]['n_nodes']
            patches = self.levels[0]['patches']
            return _solve_level_gpu(
                k=0, n_basis=n_0,
                rhs_func=lambda i: np.eye(n_0)[i],
                patches=patches,
            )
    
        def _build_psi_gpu(k):
            D       = self.levels[k]['D']
            D_csr   = D.tocsr()
            d_k     = D.shape[0]
            n_k1    = D.shape[1]
            indptr  = D_csr.indptr
            indices = D_csr.indices
            data    = D_csr.data
    
            def rhs_func(i):
                s, e = indptr[i], indptr[i+1]
                row  = np.zeros(n_k1)
                row[indices[s:e]] = data[s:e]
                return row
    
            patches = self.levels[k].get('detail_patches') or self.levels[k+1].get('patches')
            return _solve_level_gpu(k=k+1, n_basis=d_k, rhs_func=rhs_func, patches=patches)
    
        # --- Compute levels ---
        self.levels[0]['Phi'] = _build_phi0_gpu()
        for k in range(n_psi_levels):
            self.levels[k]['Psi'] = _build_psi_gpu(k)
    
        # --- Assemble projected operators ---
        Phi0 = self.levels[0]['Phi']
        A0   = Phi0 @ A @ Phi0.T
        self.levels[0]['A_coarse'] = A0
        self.levels[0]['A_factor'] = splu(A0.tocsc())
    
        for k in range(n_psi_levels):
            Psi = self.levels[k]['Psi']
            if self.use_cg and self.sparse_B_matvec:
                APsiT  = A @ Psi.T
                diag_B = np.array((Psi.multiply(APsiT.T)).sum(axis=1)).flatten()
                diag_B[diag_B == 0] = 1.0
                self.levels[k]['B_diag'] = diag_B
            else:
                B = Psi @ A @ Psi.T
                self.levels[k]['B'] = B
                if not self.use_cg:
                    self.levels[k]['B_factor'] = splu(B.tocsc())
    



        
if __name__ == '__main__':
    # Test 1: scalar coefficient
    print("Test 1: Scalar coefficient (constant)")
    solver = GambletSolver(
        bounds=(0, 1, 0, 1),
        coarse_res=2,
        levels=4,
        coeff=lambda x, y: np.ones_like(x),
        scalar_coeff=True,
    )
    solver.build()
    u = solver.solve(g=lambda x, y: np.ones_like(x))
    print(f"Solution max: {u.max():.6f} (expected ~0.0737)")
    
    # Test 2: matrix-valued coefficient (isotropic, should match scalar)
    print("\nTest 2: Matrix coefficient (isotropic, should match scalar)")
    def matrix_coeff_isotropic(x, y):
        n = len(x)
        A = np.zeros((n, 2, 2))
        A[:, 0, 0] = 1.0
        A[:, 1, 1] = 1.0
        return A
    
    solver2 = GambletSolver(
        bounds=(0, 1, 0, 1),
        coarse_res=2,
        levels=4,
        coeff=matrix_coeff_isotropic,
        scalar_coeff=False,
    )
    solver2.build()
    u2 = solver2.solve(g=lambda x, y: np.ones_like(x))
    print(f"Solution max: {u2.max():.6f} (expected ~0.0737)")
    print(f"Diff from scalar: {np.linalg.norm(u - u2):.2e}")
    
    # Test 3: anisotropic coefficient
    print("\nTest 3: Anisotropic coefficient (10x stiffer in x)")
    def matrix_coeff_anisotropic(x, y):
        n = len(x)
        A = np.zeros((n, 2, 2))
        A[:, 0, 0] = 10.0  # stiff in x
        A[:, 1, 1] = 1.0   # soft in y
        return A
    
    solver3 = GambletSolver(
        bounds=(0, 1, 0, 1),
        coarse_res=2,
        levels=4,
        coeff=matrix_coeff_anisotropic,
        scalar_coeff=False,
    )
    solver3.build()
    u3 = solver3.solve(g=lambda x, y: np.ones_like(x))
    print(f"Solution max: {u3.max():.6f}")
    
    # Test 4: localized algorithm
    print("\nTest 4: Localized algorithm (radius=3)")
    solver4 = GambletSolver(
        bounds=(0, 1, 0, 1),
        coarse_res=2,
        levels=4,
        coeff=lambda x, y: np.ones_like(x),
        scalar_coeff=True,
        localization_radius=3.0,
        n_jobs=-1,
    )
    solver4.build()
    u4 = solver4.solve(g=lambda x, y: np.ones_like(x))
    print(f"Solution max: {u4.max():.6f} (expected ~0.0737)")
    print(f"Diff from exact: {np.linalg.norm(u - u4):.2e}")
    print(f"Relative diff: {np.linalg.norm(u - u4) / np.linalg.norm(u):.2e}")
    
    solver3.plot(u3, title=r'Anisotropic: $a_{xx}=10, a_{yy}=1$')