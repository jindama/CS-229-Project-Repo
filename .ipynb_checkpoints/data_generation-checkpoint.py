# %% [markdown]
# # Gamblet Oracle ---- Data Generation (Reference Version)
#
# Generates training data from localized gamblet hierarchies for
# $-\nabla \cdot (K \nabla u) = 0$ with various coefficient functions $K$.
#
# Supports spatially varying tensor-valued $K$.  After pullback,
# $\hat{K}(\hat{x}) = |\det J|\, J^{-1} K(J\hat{x})\, J^{-\top}$.

# %% [markdown]
# ## 1. Imports

# %%
import sys
sys.path.insert(0, '..')

import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
from pathlib import Path

from gamblet_solver_parallel import GambletSolver

# %% [markdown]
# ## 2. Configuration

# %%
COARSE_RES          = 4
LEVELS              = 4
LOCALIZATION_RADIUS = 2
OUTPUT_DIR          = Path('data')
OUTPUT_BASE         = OUTPUT_DIR / 'gamblet_ref'

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Coefficient functions (all tensor-valued, returning (n, 2, 2))
def identity_coeff(x, y):
    """K = I."""
    n = len(x)
    K = np.zeros((n, 2, 2), dtype=np.float64)
    K[:, 0, 0] = 1.0
    K[:, 1, 1] = 1.0
    return K

def anisotropic_coeff(x, y):
    """K = diag(1, 4) ---- strong anisotropy."""
    n = len(x)
    K = np.zeros((n, 2, 2), dtype=np.float64)
    K[:, 0, 0] = 1.0
    K[:, 1, 1] = 4.0
    return K

def varying_coeff(x, y):
    """K = (2 + sin(2*pi*x)*sin(2*pi*y)) * I ---- smooth spatial variation."""
    n = len(x)
    a = 2.0 + np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    K = np.zeros((n, 2, 2), dtype=np.float64)
    K[:, 0, 0] = a
    K[:, 1, 1] = a
    return K

def rotated_aniso_coeff(x, y):
    """K = R(theta) diag(1, 10) R(theta)^T with theta = pi*x ---- rotating anisotropy."""
    n = len(x)
    theta = np.pi * x
    c, s = np.cos(theta), np.sin(theta)
    K = np.zeros((n, 2, 2), dtype=np.float64)
    K[:, 0, 0] = c**2 + 10 * s**2
    K[:, 0, 1] = -9 * c * s
    K[:, 1, 0] = -9 * c * s
    K[:, 1, 1] = s**2 + 10 * c**2
    return K

COEFF_FUNCTIONS = [
    (identity_coeff,      'identity'),
    (anisotropic_coeff,   'anisotropic'),
    (varying_coeff,       'varying_scalar'),
    (rotated_aniso_coeff, 'rotated_aniso'),
]

# %% [markdown]
# ## 3. Helper Functions

# %%
def pullback_K(K_phys, J):
    """
    Pulled-back diffusion tensor: K_hat = |det J| J^{-1} K J^{-T}.

    K_phys : (n, 2, 2)  physical coefficient at n points
    J      : (2, 2)     patch Jacobian

    Returns: (n, 3) array of (K_hat_11, K_hat_12, K_hat_22) per point
    """
    det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    abs_det = abs(det)
    Jinv = np.array([[ J[1,1], -J[0,1]],
                     [-J[1,0],  J[0,0]]]) / det
    K_hat = abs_det * np.einsum('ij,njk,lk->nil', Jinv, K_phys, Jinv)
    return np.stack([K_hat[:, 0, 0],
                     K_hat[:, 0, 1],
                     K_hat[:, 1, 1]], axis=-1).astype(np.float32)


def extract_level_data(solver, k, basis_matrix, patches, b_func, n_basis):
    """
    Extract all samples for one level into padded regular arrays.
    All patches are kept, including boundary patches with fewer DOFs.
    Padded to the max DOF count and max constraint count within the level.

    Handles spatially varying coefficient K via solver.coeff (always tensor-valued).

    Returns dict with:
        K_quads  : (n_basis, max_nq, 5)   float32, zero-padded
        ps       : (n_basis, max_nk, 2)   float32, zero-padded
        bs       : (n_basis, max_nk)       float32, zero-padded
        xs       : (n_basis, max_nq, 2)   float32, zero-padded
        us       : (n_basis, max_nq)       float32, zero-padded
        Js       : (n_basis, 2, 2)         float32
        levels   : (n_basis,)              int32
        grid_nx  : (n_basis,)              int32, actual N_x per sample
        grid_ny  : (n_basis,)              int32, actual N_y per sample
        n_q_valid: (n_basis,)              int32, actual DOF count
        n_k_valid: (n_basis,)              int32, actual constraint count
    """
    nodes      = solver.nodes
    basis_csr  = basis_matrix.tocsr()
    meas_global = solver.levels[k]['node_indices']

    # First pass: collect raw data and determine max sizes
    raw = []
    for i in range(n_basis):
        patch    = patches[i]
        dof_idx  = patch['dof_indices']
        meas_idx = patch['meas_indices']
        n_q      = len(dof_idx)
        n_k      = len(meas_idx)

        # Grid dimensions from patch metadata
        nx = patch['fx_max'] - patch['fx_min'] + 1
        ny = patch['fy_max'] - patch['fy_min'] + 1

        # Bounding box -> patch Jacobian
        dof_coords = nodes[dof_idx]
        x_min, y_min = dof_coords.min(axis=0)
        x_max, y_max = dof_coords.max(axis=0)
        dx = x_max - x_min
        dy = y_max - y_min
        origin = np.array([x_min, y_min])
        scale  = np.array([dx, dy])
        J      = np.diag([dx, dy]).astype(np.float64)

        # Pullback positions to [0,1]^2
        x_hat = ((dof_coords      - origin) / scale).astype(np.float32)
        p_hat = ((nodes[meas_idx] - origin) / scale).astype(np.float32)

        # Evaluate physical coefficient at DOF positions and pull back
        K_phys = solver.coeff(dof_coords[:, 0], dof_coords[:, 1])  # (n_q, 2, 2)
        K_hat_vec = pullback_K(K_phys, J)                           # (n_q, 3)
        K_quad = np.concatenate([x_hat, K_hat_vec], axis=1).astype(np.float32)

        # Ground truth
        u_full = np.asarray(basis_csr.getrow(i).todense()).ravel()
        u      = u_full[dof_idx].astype(np.float32)

        # Constraint values
        meas_local_in_global = np.searchsorted(meas_global, meas_idx)
        b_full = b_func(i)
        b      = b_full[meas_local_in_global].astype(np.float32)

        raw.append({
            'K_quad': K_quad, 'p': p_hat, 'b': b,
            'x': x_hat, 'u': u, 'J': J.astype(np.float32),
            'nx': nx, 'ny': ny, 'n_q': n_q, 'n_k': n_k,
        })

    max_nq = max(r['n_q'] for r in raw)
    max_nk = max(r['n_k'] for r in raw)

    # Second pass: pad and stack
    K_quads  = np.zeros((n_basis, max_nq, 5), dtype=np.float32)
    ps       = np.zeros((n_basis, max_nk, 2), dtype=np.float32)
    bs       = np.zeros((n_basis, max_nk),    dtype=np.float32)
    xs       = np.zeros((n_basis, max_nq, 2), dtype=np.float32)
    us       = np.zeros((n_basis, max_nq),    dtype=np.float32)
    Js       = np.zeros((n_basis, 2, 2),      dtype=np.float32)
    grid_nx  = np.zeros(n_basis, dtype=np.int32)
    grid_ny  = np.zeros(n_basis, dtype=np.int32)
    n_q_valid = np.zeros(n_basis, dtype=np.int32)
    n_k_valid = np.zeros(n_basis, dtype=np.int32)

    for i, r in enumerate(raw):
        nq, nk = r['n_q'], r['n_k']
        K_quads[i, :nq]  = r['K_quad']
        ps[i, :nk]       = r['p']
        bs[i, :nk]       = r['b']
        xs[i, :nq]       = r['x']
        us[i, :nq]       = r['u']
        Js[i]            = r['J']
        grid_nx[i]       = r['nx']
        grid_ny[i]       = r['ny']
        n_q_valid[i]     = nq
        n_k_valid[i]     = nk

    n_interior = np.sum((grid_nx == grid_nx.max()) & (grid_ny == grid_ny.max()))
    n_boundary = n_basis - n_interior
    print(f"  Level {k}: {n_basis} samples ({n_interior} interior, "
          f"{n_boundary} boundary), padded to n_q={max_nq}, n_k={max_nk}")

    return {
        'K_quads':   K_quads,
        'ps':        ps,
        'bs':        bs,
        'xs':        xs,
        'us':        us,
        'Js':        Js,
        'levels':    np.full(n_basis, k, dtype=np.int32),
        'grid_nx':   grid_nx,
        'grid_ny':   grid_ny,
        'n_q_valid': n_q_valid,
        'n_k_valid': n_k_valid,
    }

# %% [markdown]
# ## 4. Build Solvers and Extract Data
#
# Run one solver per coefficient function.  All use `scalar_coeff=False`.

# %%
all_level_data = {k: [] for k in range(LEVELS)}

for coeff_func, coeff_name in COEFF_FUNCTIONS:
    print(f"\n=== Coefficient: {coeff_name} ===")
    solver = GambletSolver(
        bounds              = (0.0, 1.0, 0.0, 1.0),
        coarse_res          = COARSE_RES,
        levels              = LEVELS,
        coeff               = coeff_func,
        scalar_coeff        = False,
        localization_radius = LOCALIZATION_RADIUS,
        n_jobs              = -1,
    )
    solver.build()
    print(f"  Finest mesh: {solver.nodes.shape[0]} nodes")

    # Level 0
    n_0 = solver.levels[0]['n_nodes']
    eye_0 = np.eye(n_0, dtype=np.float32)
    data_0 = extract_level_data(
        solver, k=0,
        basis_matrix=solver.levels[0]['Phi'],
        patches=solver.levels[0]['patches'],
        b_func=lambda i: eye_0[i],
        n_basis=n_0,
    )
    all_level_data[0].append(data_0)

    # Higher levels
    for k in range(LEVELS - 1):
        if 'Psi' not in solver.levels[k]:
            continue
        Psi    = solver.levels[k]['Psi']
        D      = solver.levels[k]['D']
        D_csr  = D.tocsr()
        d_k    = D.shape[0]
        detail_patches = solver.levels[k].get('detail_patches',
                                               solver.levels[k]['patches'])

        def make_b_func(D_csr):
            def b_func(i):
                s, e = D_csr.indptr[i], D_csr.indptr[i+1]
                b = np.zeros(D_csr.shape[1], dtype=np.float32)
                b[D_csr.indices[s:e]] = D_csr.data[s:e]
                return b
            return b_func

        data_k = extract_level_data(
            solver, k=k+1,
            basis_matrix=Psi,
            patches=detail_patches,
            b_func=make_b_func(D_csr),
            n_basis=d_k,
        )
        all_level_data[k+1].append(data_k)

# Merge per-level: concatenate across coefficient functions
level_data = {}
for k in range(LEVELS):
    if not all_level_data[k]:
        continue
    merged = {}
    for key in all_level_data[k][0].keys():
        merged[key] = np.concatenate([d[key] for d in all_level_data[k]], axis=0)
    level_data[k] = merged
    print(f"\nLevel {k} merged: {merged['us'].shape[0]} samples")

# %% [markdown]
# ## 5. Inspect Samples

# %%
for k, data in sorted(level_data.items()):
    print(f"\nLevel {k}:")
    for key in ['K_quads', 'ps', 'bs', 'xs', 'us', 'Js',
                'grid_nx', 'grid_ny', 'n_q_valid', 'n_k_valid']:
        print(f"  {key:12s}: {data[key].shape}")
    nx_vals = sorted(set(data['grid_nx']))
    ny_vals = sorted(set(data['grid_ny']))
    print(f"  grid_nx values: {nx_vals}")
    print(f"  grid_ny values: {ny_vals}")

# %%
# Plot samples: physical domain (pushforward) vs reference domain
n_levels_to_show = len(level_data)
fig, axes = plt.subplots(3, n_levels_to_show, figsize=(5*n_levels_to_show, 13))
if n_levels_to_show == 1:
    axes = axes[:, None]

for col, (k, data) in enumerate(sorted(level_data.items())):
    idx = 0  # first sample

    nq = data['n_q_valid'][idx]
    nx = data['grid_nx'][idx]
    ny = data['grid_ny'][idx]
    nk = data['n_k_valid'][idx]

    xq = data['xs'][idx, :nq]
    u  = data['us'][idx, :nq]
    ps = data['ps'][idx, :nk]
    J  = data['Js'][idx]

    # --- Physical domain (pushforward from reference) ---
    phys_coords = xq @ J.T
    p_phys = ps @ J.T

    ax_phys = axes[0, col]
    if nx * ny == nq:
        xi_p = phys_coords[:, 0].reshape(ny, nx)
        yi_p = phys_coords[:, 1].reshape(ny, nx)
        cf = ax_phys.contourf(xi_p, yi_p, u.reshape(ny, nx),
                              levels=20, cmap='RdBu_r')
    else:
        cf = ax_phys.tricontourf(phys_coords[:, 0], phys_coords[:, 1],
                                 u, levels=20, cmap='RdBu_r')
    plt.colorbar(cf, ax=ax_phys, shrink=0.85)
    ax_phys.scatter(p_phys[:, 0], p_phys[:, 1], c='k', s=15, zorder=3, alpha=0.5)
    ax_phys.set_aspect('equal')
    ax_phys.set_title(f'Level {k} ---- physical domain', fontsize=9)

    # --- Reference domain (after pullback) ---
    ax_ref = axes[1, col]
    if nx * ny == nq:
        xi_r = xq[:, 0].reshape(ny, nx)
        yi_r = xq[:, 1].reshape(ny, nx)
        cf = ax_ref.contourf(xi_r, yi_r, u.reshape(ny, nx),
                             levels=20, cmap='RdBu_r')
    else:
        cf = ax_ref.tricontourf(xq[:, 0], xq[:, 1], u, levels=20, cmap='RdBu_r')
    plt.colorbar(cf, ax=ax_ref, shrink=0.85)
    ax_ref.scatter(ps[:, 0], ps[:, 1], c='k', s=15, zorder=3, alpha=0.5)
    ax_ref.set_aspect('equal')
    ax_ref.set_title(f'Level {k} ---- reference [0,1]^2', fontsize=9)

    # --- Constraint values ---
    b = data['bs'][idx, :nk]
    ax_bot = axes[2, col]
    ax_bot.bar(np.arange(len(b)), b, color='steelblue')
    ax_bot.set_title('b (constraint values)', fontsize=9)
    ax_bot.set_xlabel('constraint index')

plt.suptitle('Physical vs reference domain (one sample per level)', fontsize=12)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Save

# %%
for k, data in sorted(level_data.items()):
    path = OUTPUT_DIR / f'gamblet_ref_level{k}.npz'
    save_dict = {key: data[key] for key in
                 ['K_quads', 'ps', 'bs', 'xs', 'us', 'Js', 'levels',
                  'grid_nx', 'grid_ny', 'n_q_valid', 'n_k_valid']}
    np.savez(path, **save_dict)
    print(f"Saved level {k}: {path}  ({data['us'].shape[0]} samples)")

# Also save metadata
np.savez(OUTPUT_DIR / 'gamblet_ref_meta.npz',
         coarse_res=np.array(COARSE_RES),
         n_levels=np.array(LEVELS),
         localization_radius=np.array(LOCALIZATION_RADIUS))

print("\nDone.")
