# %% [markdown]
# # Gamblet Oracle --- Solver Comparison
#
# Validates the trained oracle across multiple coefficient functions.
# For each coefficient:
# 1. Build exact gamblet solver
# 2. Build oracle solver (replace basis functions with predictions)
# 3. Compare direct solve, preconditioned CG, and operator conditioning
#
# CG baselines: unpreconditioned, AMG-preconditioned, exact gamblet, oracle gamblet.

# %% [markdown]
# ## 1. Imports

# %%
import sys
sys.path.insert(0, '..')

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, cg, LinearOperator
import matplotlib.pyplot as plt
from pathlib import Path
import time

import torch

from gamblet_solver_parallel import GambletSolver
from oracle import GambletOracle, OracleConfig

try:
    from pyamg import smoothed_aggregation_solver
    HAS_AMG = True
except ImportError:
    HAS_AMG = False
    print("pyamg not available --- AMG baseline will be skipped")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'device: {device}')

# %% [markdown]
# ## 2. Configuration

# %%
COARSE_RES          = 4
LEVELS              = 4
LOCALIZATION_RADIUS = 2
CHECKPOINT_PATH     = 'best_oracle_ref.pt'
MAXITER             = 100
N_PRECOND_ITERS     = 2

# Coefficient functions (same as training)
def identity_coeff(x, y):
    n = len(x)
    K = np.zeros((n, 2, 2), dtype=np.float64)
    K[:, 0, 0] = 1.0; K[:, 1, 1] = 1.0
    return K

def anisotropic_coeff(x, y):
    n = len(x)
    K = np.zeros((n, 2, 2), dtype=np.float64)
    K[:, 0, 0] = 1.0; K[:, 1, 1] = 4.0
    return K

def varying_coeff(x, y):
    n = len(x)
    a = 2.0 + np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    K = np.zeros((n, 2, 2), dtype=np.float64)
    K[:, 0, 0] = a; K[:, 1, 1] = a
    return K

def rotated_aniso_coeff(x, y):
    n = len(x)
    theta = np.pi * x
    c, s = np.cos(theta), np.sin(theta)
    K = np.zeros((n, 2, 2), dtype=np.float64)
    K[:, 0, 0] = c**2 + 10*s**2
    K[:, 0, 1] = -9*c*s; K[:, 1, 0] = -9*c*s
    K[:, 1, 1] = s**2 + 10*c**2
    return K

COEFF_FUNCTIONS = [
    (identity_coeff,      'identity'),
    (anisotropic_coeff,   'anisotropic'),
    (varying_coeff,       'varying'),
    (rotated_aniso_coeff, 'rotated_aniso'),
]

test_rhs = {
    'smooth_sine': lambda x, y: np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y),
    'constant':    lambda x, y: np.ones_like(x),
}

# %% [markdown]
# ## 3. Load Trained Oracle

# %%
ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
cfg  = ckpt['config']
oracle = GambletOracle(cfg).to(device)
oracle.load_state_dict(ckpt['state_dict'])
oracle.eval()
print(f"Loaded oracle from epoch {ckpt['epoch']}")
print(oracle.parameter_summary())

# %% [markdown]
# ## 4. Helper Functions

# %%
def pullback_patch(solver, patch):
    """Pull back patch geometry and coefficient to [0,1]^2."""
    nodes    = solver.nodes
    dof_idx  = patch['dof_indices']
    meas_idx = patch['meas_indices']

    dof_coords = nodes[dof_idx]
    x_min, y_min = dof_coords.min(axis=0)
    x_max, y_max = dof_coords.max(axis=0)
    dx = x_max - x_min
    dy = y_max - y_min
    origin = np.array([x_min, y_min])
    scale  = np.array([dx, dy])
    J      = np.diag([dx, dy]).astype(np.float64)

    x_hat = ((dof_coords      - origin) / scale).astype(np.float32)
    p_hat = ((nodes[meas_idx] - origin) / scale).astype(np.float32)

    # General pullback: K_hat = |det J| J^{-1} K J^{-T}
    K_phys = solver.coeff(dof_coords[:, 0], dof_coords[:, 1])
    det = J[0,0]*J[1,1] - J[0,1]*J[1,0]
    abs_det = abs(det)
    Jinv = np.array([[J[1,1], -J[0,1]], [-J[1,0], J[0,0]]]) / det
    K_hat = abs_det * np.einsum('ij,njk,lk->nil', Jinv, K_phys, Jinv)
    K_hat_vec = np.stack([K_hat[:,0,0], K_hat[:,0,1], K_hat[:,1,1]],
                         axis=-1).astype(np.float32)
    K_quad = np.concatenate([x_hat, K_hat_vec], axis=1).astype(np.float32)

    return {
        'K_quad':   K_quad,
        'p_hat':    p_hat,
        'x_hat':    x_hat,
        'J':        J.astype(np.float32),
        'dof_idx':  dof_idx,
        'meas_idx': meas_idx,
    }


def oracle_predict_basis(oracle, solver, k, patches, b_func, n_basis, device,
                         batch_size=64):
    """
    Predict all basis functions at one level using the oracle.
    Batches across basis functions that share the same (Nx, Ny) grid shape.

    Returns a sparse CSC matrix (n_basis, n_finest).
    """
    n_finest = solver.nodes.shape[0]
    meas_global = solver.levels[k]['node_indices']

    # Precompute all pullback data and group by (nx, ny)
    pb_data = []
    for i in range(n_basis):
        patch = patches[i]
        pb    = pullback_patch(solver, patch)
        meas_local_in_global = np.searchsorted(meas_global, pb['meas_idx'])
        b_full  = b_func(i)
        b_local = b_full[meas_local_in_global].astype(np.float32)
        nx = patch['fx_max'] - patch['fx_min'] + 1
        ny = patch['fy_max'] - patch['fy_min'] + 1
        pb_data.append({
            'idx': i, 'pb': pb, 'b_local': b_local, 'nx': nx, 'ny': ny,
            'dof_idx': pb['dof_idx'],
        })

    # Group by (nx, ny)
    shape_groups = {}
    for d in pb_data:
        key = (d['nx'], d['ny'])
        shape_groups.setdefault(key, []).append(d)

    rows, cols, vals = [], [], []

    for (nx, ny), group in shape_groups.items():
        n_q = nx * ny
        n_k = group[0]['pb']['p_hat'].shape[0]

        for batch_start in range(0, len(group), batch_size):
            batch_items = group[batch_start:batch_start + batch_size]
            B = len(batch_items)

            # Stack into batch tensors
            K_quad_b = torch.zeros(B, n_q, 5, device=device)
            p_b      = torch.zeros(B, n_k, 2, device=device)
            b_b      = torch.zeros(B, n_k,    device=device)
            x_b      = torch.zeros(B, n_q, 2, device=device)

            for bi, d in enumerate(batch_items):
                nq_i = d['pb']['K_quad'].shape[0]
                nk_i = d['pb']['p_hat'].shape[0]
                K_quad_b[bi, :nq_i] = torch.from_numpy(d['pb']['K_quad'])
                p_b[bi, :nk_i]      = torch.from_numpy(d['pb']['p_hat'])
                b_b[bi, :nk_i]      = torch.from_numpy(d['b_local'])
                x_b[bi, :nq_i]      = torch.from_numpy(d['pb']['x_hat'])

            # Batched oracle call
            with torch.no_grad():
                u_pred_b = oracle.linear_solve(
                    K_quad_b, p_b, b_b, x_b, nx, ny
                ).cpu().numpy()                            # (B, n_q)

            # Assemble into sparse matrix
            for bi, d in enumerate(batch_items):
                nq_i = d['pb']['K_quad'].shape[0]
                u_pred = u_pred_b[bi, :nq_i]
                dof_idx = d['dof_idx']
                nz = np.nonzero(u_pred)[0]
                rows.extend([d['idx']] * len(nz))
                cols.extend(dof_idx[nz].tolist())
                vals.extend(u_pred[nz].tolist())

    return sp.csc_matrix((vals, (rows, cols)), shape=(n_basis, n_finest))


def build_oracle_solver(coeff_func, oracle, device):
    """Build a gamblet solver and replace its bases with oracle predictions."""
    solver = GambletSolver(
        bounds=(0.0, 1.0, 0.0, 1.0),
        coarse_res=COARSE_RES, levels=LEVELS,
        coeff=coeff_func, scalar_coeff=False,
        localization_radius=LOCALIZATION_RADIUS, n_jobs=-1,
    )
    solver.build()
    A = solver.levels[-1]['A']

    # Level 0
    n_0   = solver.levels[0]['n_nodes']
    eye_0 = np.eye(n_0, dtype=np.float32)
    solver.levels[0]['Phi'] = oracle_predict_basis(
        oracle, solver, k=0,
        patches=solver.levels[0]['patches'],
        b_func=lambda i: eye_0[i], n_basis=n_0, device=device)
    Phi = solver.levels[0]['Phi']
    A0  = Phi @ A @ Phi.T
    solver.levels[0]['A_coarse'] = A0
    solver.levels[0]['A_factor'] = splu(A0.tocsc())

    # Higher levels
    for k in range(LEVELS - 1):
        D = solver.levels[k]['D']
        D_csr = D.tocsr()
        d_k   = D.shape[0]
        detail_patches = solver.levels[k].get('detail_patches',
                                               solver.levels[k]['patches'])
        def make_b_func(D_csr):
            def b_func(i):
                s, e = D_csr.indptr[i], D_csr.indptr[i+1]
                b = np.zeros(D_csr.shape[1], dtype=np.float32)
                b[D_csr.indices[s:e]] = D_csr.data[s:e]
                return b
            return b_func

        solver.levels[k]['Psi'] = oracle_predict_basis(
            oracle, solver, k=k+1,
            patches=detail_patches,
            b_func=make_b_func(D_csr), n_basis=d_k, device=device)
        Psi = solver.levels[k]['Psi']
        B   = Psi @ A @ Psi.T
        solver.levels[k]['B'] = B
        solver.levels[k]['B_factor'] = splu(B.tocsc())

    return solver


def energy_norm(r, A):
    return np.sqrt(max(0, r @ (A @ r)))


def run_cg(A, rhs, precond_func, x0, maxiter, label):
    """Run CG with optional preconditioner, tracking energy-norm residuals."""
    residuals = [energy_norm(rhs - A @ x0, A)]

    def callback(x):
        residuals.append(energy_norm(rhs - A @ x, A))

    if precond_func is not None:
        M = LinearOperator(A.shape, matvec=precond_func)
    else:
        M = None

    t0 = time.time()
    x_sol, info = cg(A, rhs, x0=x0, M=M, rtol=1e-16,
                     maxiter=maxiter, callback=callback)
    dt = time.time() - t0
    n_iters = len(residuals) - 1

    print(f"  {label}: {n_iters} iters, "
          f"residual {residuals[0]:.2e} -> {residuals[-1]:.2e}, "
          f"{dt:.2f}s")
    return residuals, dt

# %% [markdown]
# ## 5. Run Comparison for Each Coefficient

# %%
all_results = {}

for coeff_func, coeff_name in COEFF_FUNCTIONS:
    print(f"\n{'='*60}")
    print(f"Coefficient: {coeff_name}")
    print(f"{'='*60}")

    # Build exact solver
    print("\nBuilding exact solver...")
    solver_ref = GambletSolver(
        bounds=(0.0, 1.0, 0.0, 1.0),
        coarse_res=COARSE_RES, levels=LEVELS,
        coeff=coeff_func, scalar_coeff=False,
        localization_radius=LOCALIZATION_RADIUS, n_jobs=-1,
    )
    solver_ref.build()

    # Build oracle solver
    print("Building oracle solver...")
    solver_orc = build_oracle_solver(coeff_func, oracle, device)

    A    = solver_ref.levels[-1]['A']
    nodes = solver_ref.nodes
    cells = solver_ref.cells
    tri   = np.zeros((2 * cells.shape[0], 3), dtype=int)
    tri[0::2] = cells[:, [0, 1, 2]]
    tri[1::2] = cells[:, [0, 2, 3]]

    coeff_results = {}

    # --- Direct solve ---
    print("\nDirect solve:")
    for rhs_name, g in test_rhs.items():
        u_ref = solver_ref.solve(g)
        u_orc = solver_orc.solve(g)
        diff  = u_orc - u_ref
        l2    = np.sqrt(np.mean(diff**2))
        linf  = np.max(np.abs(diff))
        rel   = l2 / max(np.sqrt(np.mean(u_ref**2)), 1e-12)
        enorm = np.sqrt(max(0, diff @ (A @ diff)))
        coeff_results[rhs_name] = {
            'u_ref': u_ref, 'u_orc': u_orc,
            'rel_l2': rel, 'energy': enorm,
        }
        print(f"  {rhs_name}: rel L2 = {rel:.2e}, energy = {enorm:.2e}")

    # --- CG comparison ---
    print("\nCG comparison (smooth_sine RHS):")
    g_test = test_rhs['smooth_sine']
    rhs    = solver_ref._project_rhs(g_test)
    x0     = np.zeros(A.shape[0])

    # Unpreconditioned
    res_none, dt_none = run_cg(A, rhs, None, x0, MAXITER, "No precond")

    # AMG
    if HAS_AMG:
        ml = smoothed_aggregation_solver(A.tocsr())
        M_amg = ml.aspreconditioner()
        res_amg, dt_amg = run_cg(A, rhs, M_amg.matvec, x0, MAXITER, "AMG")
    else:
        res_amg, dt_amg = None, None

    # Exact gamblets
    def precond_exact(r):
        u, _ = solver_ref._apply_preconditioner(r, N_PRECOND_ITERS, return_stats=True)
        return u
    res_exact, dt_exact = run_cg(A, rhs, precond_exact, x0, MAXITER, "Exact gamblet")

    # Oracle gamblets
    def precond_oracle(r):
        u, _ = solver_orc._apply_preconditioner(r, N_PRECOND_ITERS, return_stats=True)
        return u
    res_oracle, dt_oracle = run_cg(A, rhs, precond_oracle, x0, MAXITER, "Oracle gamblet")

    coeff_results['cg'] = {
        'none':   res_none,
        'amg':    res_amg,
        'exact':  res_exact,
        'oracle': res_oracle,
    }

    # --- Condition numbers ---
    print("\nCondition numbers:")
    print(f"  {'Operator':15s} {'Exact':>12s} {'Oracle':>12s}")
    A0_ref = solver_ref.levels[0]['A_coarse']
    A0_orc = solver_orc.levels[0]['A_coarse']
    eig_r = np.linalg.eigvalsh(A0_ref.toarray())
    eig_o = np.linalg.eigvalsh(A0_orc.toarray())
    eig_r = eig_r[eig_r > 1e-12]; eig_o = eig_o[eig_o > 1e-12]
    cr = eig_r[-1]/eig_r[0] if len(eig_r) else float('inf')
    co = eig_o[-1]/eig_o[0] if len(eig_o) else float('inf')
    print(f"  {'A_coarse':15s} {cr:>12.1f} {co:>12.1f}")
    coeff_results['cond'] = {'A_coarse': (cr, co)}

    for k in range(LEVELS - 1):
        B_ref = solver_ref.levels[k].get('B')
        B_orc = solver_orc.levels[k].get('B')
        if B_ref is None or B_orc is None:
            continue
        if B_ref.shape[0] < 500:
            eig_r = np.linalg.eigvalsh(B_ref.toarray())
            eig_o = np.linalg.eigvalsh(B_orc.toarray())
            eig_r = eig_r[eig_r > 1e-12]; eig_o = eig_o[eig_o > 1e-12]
            cr = eig_r[-1]/eig_r[0] if len(eig_r) else float('inf')
            co = eig_o[-1]/eig_o[0] if len(eig_o) else float('inf')
            print(f"  {'B_'+str(k):15s} {cr:>12.1f} {co:>12.1f}")
            coeff_results['cond'][f'B_{k}'] = (cr, co)

    all_results[coeff_name] = coeff_results

# %% [markdown]
# ## 6. CG Convergence Plots

# %%
n_coeffs = len(all_results)
fig, axes = plt.subplots(1, n_coeffs, figsize=(5 * n_coeffs, 5), sharey=True)
if n_coeffs == 1:
    axes = [axes]

for ax, (coeff_name, res) in zip(axes, all_results.items()):
    cg_data = res['cg']

    ax.semilogy(cg_data['none'], '-', color='gray', alpha=0.5,
                label='No precond', lw=1.5)
    if cg_data['amg'] is not None:
        ax.semilogy(cg_data['amg'], '--', color='C2',
                    label='AMG', lw=1.5)
    ax.semilogy(cg_data['exact'], 'o-', color='C0',
                label='Exact gamblet', lw=2, markersize=3)
    ax.semilogy(cg_data['oracle'], 's-', color='C1',
                label='Oracle gamblet', lw=2, markersize=3)

    ax.set_xlabel('CG iteration')
    ax.set_title(coeff_name, fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)

axes[0].set_ylabel('Energy norm of residual')
plt.suptitle('Preconditioned CG convergence across coefficients', fontsize=12)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Solution Comparison Plots (one coefficient)

# %%
# Plot for identity coefficient as representative example
coeff_show = 'identity'
res = all_results[coeff_show]
n_rhs = len(test_rhs)

# Rebuild triangulation (same mesh for all coefficients)
solver_tmp = GambletSolver(
    bounds=(0.0, 1.0, 0.0, 1.0),
    coarse_res=COARSE_RES, levels=LEVELS,
    coeff=identity_coeff, scalar_coeff=False,
    localization_radius=LOCALIZATION_RADIUS, n_jobs=-1)
solver_tmp.build()
nodes = solver_tmp.nodes
cells = solver_tmp.cells
tri = np.zeros((2 * cells.shape[0], 3), dtype=int)
tri[0::2] = cells[:, [0, 1, 2]]
tri[1::2] = cells[:, [0, 2, 3]]

fig, axes = plt.subplots(3, n_rhs, figsize=(5 * n_rhs, 13))
if n_rhs == 1:
    axes = axes[:, None]

for col, rhs_name in enumerate(test_rhs.keys()):
    r = res[rhs_name]
    vmin = min(r['u_ref'].min(), r['u_orc'].min())
    vmax = max(r['u_ref'].max(), r['u_orc'].max())

    ax0 = axes[0, col]
    cf0 = ax0.tripcolor(nodes[:,0], nodes[:,1], tri, r['u_ref'],
                        cmap='RdBu_r', vmin=vmin, vmax=vmax)
    plt.colorbar(cf0, ax=ax0, shrink=0.85)
    ax0.set_aspect('equal'); ax0.set_title(f'{rhs_name}\nExact', fontsize=9)

    ax1 = axes[1, col]
    cf1 = ax1.tripcolor(nodes[:,0], nodes[:,1], tri, r['u_orc'],
                        cmap='RdBu_r', vmin=vmin, vmax=vmax)
    plt.colorbar(cf1, ax=ax1, shrink=0.85)
    ax1.set_aspect('equal'); ax1.set_title('Oracle', fontsize=9)

    diff = r['u_orc'] - r['u_ref']
    emax = np.abs(diff).max()
    ax2 = axes[2, col]
    cf2 = ax2.tripcolor(nodes[:,0], nodes[:,1], tri, diff,
                        cmap='bwr', vmin=-emax, vmax=emax)
    plt.colorbar(cf2, ax=ax2, shrink=0.85)
    ax2.set_aspect('equal'); ax2.set_title(f'Error (max={emax:.2e})', fontsize=9)

plt.suptitle(f'Solution comparison ({coeff_show} coefficient)', fontsize=12)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 8. Summary Tables

# %%
# Direct solve errors
print("DIRECT SOLVE ERRORS")
print(f"{'Coeff':20s} {'RHS':15s} {'Rel L2':>12s} {'Energy':>12s}")
print("-" * 62)
for coeff_name, res in all_results.items():
    for rhs_name in test_rhs.keys():
        r = res[rhs_name]
        print(f"{coeff_name:20s} {rhs_name:15s} "
              f"{r['rel_l2']:>12.2e} {r['energy']:>12.2e}")

# CG iteration counts
print(f"\nCG ITERATIONS (smooth_sine, {MAXITER} max, {N_PRECOND_ITERS} precond sweeps)")
print(f"{'Coeff':20s} {'None':>8s} {'AMG':>8s} {'Exact':>8s} {'Oracle':>8s}")
print("-" * 56)
for coeff_name, res in all_results.items():
    cg = res['cg']
    n_none   = len(cg['none']) - 1
    n_amg    = len(cg['amg']) - 1 if cg['amg'] is not None else '-'
    n_exact  = len(cg['exact']) - 1
    n_oracle = len(cg['oracle']) - 1
    print(f"{coeff_name:20s} {str(n_none):>8s} {str(n_amg):>8s} "
          f"{str(n_exact):>8s} {str(n_oracle):>8s}")

# Condition numbers
print(f"\nCONDITION NUMBERS")
print(f"{'Coeff':20s} {'Operator':15s} {'Exact':>12s} {'Oracle':>12s}")
print("-" * 62)
for coeff_name, res in all_results.items():
    for op_name, (cr, co) in res['cond'].items():
        print(f"{coeff_name:20s} {op_name:15s} {cr:>12.1f} {co:>12.1f}")
