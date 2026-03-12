"""
dataset.py  —  Gamblet Oracle dataset (reference version)

Simplified dataset for the reference oracle.  No PyG, no ragged arrays.
Data is grouped by level so that all samples within a level have the same
DOF count, constraint count, and grid structure, enabling standard batched
DataLoader with no custom collation.

Per-sample fields (padded to max within level)
-----------------------------------------------
    K_quad   : (max_nq, 5)   K_hat field (q1, q2, K11, K12, K22), float32
    p        : (max_nk, 2)   constraint positions on [0,1]^2, float32
    b        : (max_nk,)     constraint values, float32
    x        : (max_nq, 2)   DOF positions on [0,1]^2, float32
    u        : (max_nq,)     ground-truth nodal coefficients, float32
    J        : (2, 2)        patch Jacobian (bookkeeping for pushforward)
    grid_nx  : int           actual nodes in x direction
    grid_ny  : int           actual nodes in y direction
    n_q      : int           actual DOF count (= grid_nx * grid_ny)
    n_k      : int           actual constraint count

Boundary patches have fewer DOFs than interior patches and are
zero-padded to the max size.  The loss uses only the valid nodes
(first n_q entries) with the correct rectangular grid dimensions.
    level    : int

Within a level, K_quad, p, x all have the same shapes (same patch geometry
modulo the affine map), so the dataset stacks them into regular tensors.

NPZ format (one file per level)
-------------------------------
    K_quads  : (N, L, 5)           float32
    ps       : (N, n_k, 2)        float32
    bs       : (N, n_k)           float32
    xs       : (N, n_q, 2)        float32
    us       : (N, n_q)           float32
    Js       : (N, 2, 2)          float32
    levels   : (N,)               int32

For level 0, b is one-hot (delta_{ij}).  For higher levels, b is the
D-matrix row restricted to the local measurement nodes in the patch.
The training loop is unified: for any sample, the predicted solution is
    v = sum_j b_j * core_forward(K_quad, p, j, x)
and the loss is the energy norm of (v - u).

Q1 FEM gradient on uniform grid
--------------------------------
For the energy-norm loss, gradients are computed directly on the uniform
N_Q x N_Q grid using Q1 basis function interpolation.  No element
connectivity or Jacobian arrays needed — the grid spacing h = 1/(N_Q-1)
is the same for every sample within a level.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ── Q1 FEM gradient on uniform grid ──────────────────────────────────────────

def q1_fem_gradient_rect(u: torch.Tensor, Nx: int, Ny: int) -> torch.Tensor:
    """
    Q1 FEM gradient at every node of a uniform Nx x Ny grid on [0,1]^2.
    Single sample (not batched).

    Node ordering: x varies fastest (meshgrid indexing='xy' then ravel).
    Internally reshapes to (Nx, Ny) with U[ix, iy].

    Parameters
    ----------
    u  : (Nx*Ny,)  nodal values, x-fastest ordering
    Nx : int       nodes in x direction
    Ny : int       nodes in y direction

    Returns
    -------
    grad : (Nx*Ny, 2)   (du/dx, du/dy) at each node, same ordering as u
    """
    hx = 1.0 / (Nx - 1) if Nx > 1 else 1.0
    hy = 1.0 / (Ny - 1) if Ny > 1 else 1.0
    # x varies fastest in ravel -> reshape(Ny, Nx) gives [iy, ix] -> transpose
    U  = u.reshape(Ny, Nx).T                           # (Nx, Ny), U[ix, iy]

    grad_x = torch.zeros_like(U)
    grad_y = torch.zeros_like(U)
    count  = torch.zeros_like(U)

    for di in range(2):
        for dj in range(2):
            xi  = float(di)
            eta = float(dj)
            ni = slice(di, Nx - 1 + di)
            nj = slice(dj, Ny - 1 + dj)

            gx = torch.zeros(Nx - 1, Ny - 1, device=u.device, dtype=u.dtype)
            gy = torch.zeros(Nx - 1, Ny - 1, device=u.device, dtype=u.dtype)

            for di2 in range(2):
                for dj2 in range(2):
                    L_di2_xi  = (1 - xi) * (1 - di2) + xi * di2
                    L_dj2_eta = (1 - eta) * (1 - dj2) + eta * dj2
                    coeff_x   = (2 * di2 - 1) / hx * L_dj2_eta
                    coeff_y   = L_di2_xi * (2 * dj2 - 1) / hy
                    U_slice   = U[di2:Nx - 1 + di2, dj2:Ny - 1 + dj2]
                    gx = gx + coeff_x * U_slice
                    gy = gy + coeff_y * U_slice

            grad_x[ni, nj] = grad_x[ni, nj] + gx
            grad_y[ni, nj] = grad_y[ni, nj] + gy
            count[ni, nj]  = count[ni, nj] + 1.0

    count  = count.clamp(min=1)
    grad_x = grad_x / count
    grad_y = grad_y / count

    # Transpose back to (Ny, Nx) before ravel to restore x-fastest ordering
    return torch.stack([grad_x.T.reshape(-1), grad_y.T.reshape(-1)], dim=-1)


def _trapezoidal_weights_rect(Nx: int, Ny: int, device, dtype) -> torch.Tensor:
    """
    Trapezoidal quadrature weights on a uniform Nx x Ny grid on [0,1]^2.
    Returns: (Nx*Ny,) in x-fastest ordering (matching node ravel order).
    """
    hx = 1.0 / (Nx - 1) if Nx > 1 else 1.0
    hy = 1.0 / (Ny - 1) if Ny > 1 else 1.0
    # Build in [iy, ix] layout (Ny, Nx) to match x-fastest ravel
    w  = torch.ones(Ny, Nx, device=device, dtype=dtype)
    w[0, :]  *= 0.5   # iy=0 boundary
    w[-1, :] *= 0.5   # iy=Ny-1 boundary
    w[:, 0]  *= 0.5   # ix=0 boundary
    w[:, -1] *= 0.5   # ix=Nx-1 boundary
    return (hx * hy) * w.reshape(-1)


def energy_loss_single(v: torch.Tensor,
                       u: torch.Tensor,
                       K_hat_nodes: torch.Tensor,
                       Nx: int, Ny: int,
                       n_q: int) -> torch.Tensor:
    """
    Energy-norm loss for a single sample, possibly padded.
    Supports spatially varying K_hat.

    Parameters
    ----------
    v           : (max_nq,)    predicted nodal values (padded)
    u           : (max_nq,)    ground-truth nodal values (padded)
    K_hat_nodes : (n_q, 2, 2)  pulled-back diffusion tensor at each valid node
    Nx          : int           actual grid nodes in x
    Ny          : int           actual grid nodes in y
    n_q         : int           actual DOF count (= Nx * Ny)

    Returns
    -------
    loss : scalar
    """
    # Extract valid nodes
    residual = v[:n_q] - u[:n_q]                             # (n_q,)
    grad_r   = q1_fem_gradient_rect(residual, Nx, Ny)        # (n_q, 2)

    # Per-node quadratic form: grad_i^T K_hat_i grad_i
    Kg = torch.einsum('nij,nj->ni', K_hat_nodes, grad_r)    # (n_q, 2)
    pointwise = (grad_r * Kg).sum(dim=-1)                    # (n_q,)

    # Trapezoidal weights
    w = _trapezoidal_weights_rect(Nx, Ny, v.device, v.dtype) # (n_q,)
    return (pointwise * w).sum()


# ── Dataset ────────────────────────────────────────────────────────────────────

class GambletLevelDataset(Dataset):
    """
    Dataset for a single hierarchy level.  All samples are padded to the
    max DOF and constraint count within the level so tensors stack directly.
    Per-sample grid dimensions and valid counts are stored for the loss.

    Parameters
    ----------
    data : dict with keys K_quads, ps, bs, xs, us, Js, grid_nx, grid_ny,
           n_q_valid, n_k_valid (all numpy arrays)
    split : 'train' or 'val'
    val_ratio : fraction for validation
    seed : random seed for split
    """

    def __init__(self,
                 data: dict,
                 split: str = 'train',
                 val_ratio: float = 0.1,
                 seed: int = 0):
        super().__init__()
        N = data['us'].shape[0]
        rng     = np.random.default_rng(seed)
        idx     = rng.permutation(N)
        n_val   = max(1, int(round(val_ratio * N)))
        val_idx = idx[:n_val]
        trn_idx = idx[n_val:]
        sel     = trn_idx if split == 'train' else val_idx

        self.K_quads   = torch.from_numpy(data['K_quads'][sel])
        self.ps        = torch.from_numpy(data['ps'][sel])
        self.bs        = torch.from_numpy(data['bs'][sel])
        self.xs        = torch.from_numpy(data['xs'][sel])
        self.us        = torch.from_numpy(data['us'][sel])
        self.Js        = torch.from_numpy(data['Js'][sel])
        self.grid_nx   = torch.from_numpy(data['grid_nx'][sel])
        self.grid_ny   = torch.from_numpy(data['grid_ny'][sel])
        self.n_q_valid = torch.from_numpy(data['n_q_valid'][sel])
        self.n_k_valid = torch.from_numpy(data['n_k_valid'][sel])

        self.level = int(data['levels'][0])
        self.split = split
        self.N     = len(sel)

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> dict:
        return {
            'K_quad':  self.K_quads[idx],
            'p':       self.ps[idx],
            'b':       self.bs[idx],
            'x':       self.xs[idx],
            'u':       self.us[idx],
            'J':       self.Js[idx],
            'grid_nx': self.grid_nx[idx],
            'grid_ny': self.grid_ny[idx],
            'n_q':     self.n_q_valid[idx],
            'n_k':     self.n_k_valid[idx],
        }

    def __repr__(self) -> str:
        nx_min, nx_max = self.grid_nx.min().item(), self.grid_nx.max().item()
        ny_min, ny_max = self.grid_ny.min().item(), self.grid_ny.max().item()
        return (f"GambletLevelDataset(level={self.level}, split={self.split}, "
                f"N={self.N}, "
                f"grid_nx=[{nx_min},{nx_max}], grid_ny=[{ny_min},{ny_max}], "
                f"max_nq={self.us.shape[1]}, max_nk={self.ps.shape[1]})")


# ── Multi-level dataset wrapper ───────────────────────────────────────────────

class GambletDataset:
    """
    Wrapper that loads per-level npz files and creates datasets + loaders
    for each level.

    Expected file naming: {base_path}_level{k}.npz
    """

    def __init__(self,
                 base_path: str | Path,
                 n_levels: int,
                 val_ratio: float = 0.1,
                 seed: int = 0):
        self.base_path = Path(base_path)
        self.n_levels  = n_levels
        self.level_datasets: dict[str, dict[int, GambletLevelDataset]] = {
            'train': {}, 'val': {}
        }

        for k in range(n_levels):
            path = self.base_path.parent / f"{self.base_path.stem}_level{k}.npz"
            if not path.exists():
                print(f"Warning: {path} not found, skipping level {k}")
                continue
            data = dict(np.load(path, allow_pickle=False))
            for split in ('train', 'val'):
                ds = GambletLevelDataset(data, split=split,
                                         val_ratio=val_ratio, seed=seed)
                self.level_datasets[split][k] = ds

    def get_loaders(self,
                    batch_size: int = 32,
                    num_workers: int = 0
                    ) -> Tuple[dict, dict]:
        """
        Returns (train_loaders, val_loaders) where each is a dict
        mapping level -> DataLoader.
        """
        train_loaders = {}
        val_loaders   = {}
        for k, ds in self.level_datasets['train'].items():
            train_loaders[k] = DataLoader(
                ds, batch_size=batch_size, shuffle=True,
                num_workers=num_workers, drop_last=False)
        for k, ds in self.level_datasets['val'].items():
            val_loaders[k] = DataLoader(
                ds, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, drop_last=False)
        return train_loaders, val_loaders

    def __repr__(self) -> str:
        lines = ["GambletDataset:"]
        for split in ('train', 'val'):
            for k, ds in sorted(self.level_datasets[split].items()):
                lines.append(f"  {split} level {k}: {ds}")
        return "\n".join(lines)
