# %% [markdown]
# # Gamblet Oracle — Training (Reference Version)
#
# Trains `GambletOracle` on the generated dataset.
#
# **Level 0:** direct supervision on one-hot responses.
# $$\mathcal{L} = \int |\nabla(\hat{\varphi}_j - \varphi_j)|^\top \hat{K}\,
# |\nabla(\hat{\varphi}_j - \varphi_j)|\,dx$$
#
# **Higher levels:** model predicts one-hot responses $\hat{\varphi}_j$ at that
# level's constraint nodes, combines with known $D$ row:
# $\hat{\psi}_i = \sum_j D_{ij}\,\hat{\varphi}_j$.  Loss is against ground-truth $\psi_i$.
# Gradients flow through the linear combination to train the latent one-hot responses.

# %% [markdown]
# ## 1. Imports

# %%
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import csv, time

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataset import GambletDataset, energy_loss_single, q1_fem_gradient_rect
from oracle import GambletOracle, OracleConfig

print(f'torch  : {torch.__version__}')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'device : {device}')

# %% [markdown]
# ## 2. Hyperparameters

# %%
DATA_DIR     = Path('data')
DATA_BASE    = DATA_DIR / 'gamblet_ref'
N_LEVELS     = 4
VAL_RATIO    = 0.1
SPLIT_SEED   = 42

BATCH_SIZE   = 32
N_EPOCHS     = 200
LR           = 1e-3
WEIGHT_DECAY = 1e-5
LR_PATIENCE  = 10
LR_FACTOR    = 0.5
LR_MIN       = 1e-6

CHECKPOINT_PATH = 'best_oracle_ref.pt'
LOG_PATH        = 'training_log_ref.csv'

VIS_EVERY = 10
VIS_SEED  = 0

# %% [markdown]
# ## 3. Model

# %%
cfg = OracleConfig(
    grid_size     = 16,
    k_channels    = 32,
    k_enc_layers  = 4,
    k_kernel_pts  = 5,
    n_angular     = 4,
    radial_hidden = 32,
    radial_layers = 3,
    dec_layers    = 4,
    dec_channels  = 32,
    psi_radius    = 0.08,
)
oracle = GambletOracle(cfg).to(device)
print(oracle.parameter_summary())

# %% [markdown]
# ## 4. Dataset & DataLoaders

# %%
dataset = GambletDataset(DATA_BASE, n_levels=N_LEVELS,
                          val_ratio=VAL_RATIO, seed=SPLIT_SEED)
print(dataset)

train_loaders, val_loaders = dataset.get_loaders(
    batch_size=BATCH_SIZE, num_workers=0)

# %% [markdown]
# ## 5. Loss Functions
#
# **Unified energy loss** via Q1 FEM gradient on the uniform reference grid —
# no sparse $\hat{A}$ needed.
#
# For any sample with constraint values $b$ (one-hot at level 0, local $D$ row
# at higher levels):
# $$v_\theta = \sum_j b_j \cdot \texttt{core\_forward}(\hat{K}, p, j, x)$$
# $$\mathcal{L} = \int |\nabla(v_\theta - u)|^\top \hat{K}\,
# |\nabla(v_\theta - u)|\,dx$$

# %%
def K_quad_to_matrices(K_quad: torch.Tensor) -> torch.Tensor:
    """
    Convert K_quad tensor field to per-node 2x2 matrices.
    K_quad : (n, 5) with columns (q1, q2, K11, K12, K22)
    Returns: (n, 2, 2)
    """
    n = K_quad.shape[0]
    K = torch.zeros(n, 2, 2, device=K_quad.device, dtype=K_quad.dtype)
    K[:, 0, 0] = K_quad[:, 2]
    K[:, 0, 1] = K_quad[:, 3]
    K[:, 1, 0] = K_quad[:, 3]
    K[:, 1, 1] = K_quad[:, 4]
    return K


def compute_loss(oracle, batch, device):
    """
    Unified loss for all levels.

    For each sample with constraint values b:
        v = sum_j b_j * core_forward(K_quad, p, j, x)
        loss = energy_norm(v - u_gt)

    K_hat is extracted per-node from K_quad, supporting spatially varying
    coefficients.  Uses per-sample grid dimensions (Nx, Ny) and valid counts
    to handle padded boundary patches correctly.
    """
    B = batch['u'].shape[0]

    losses = []
    for i in range(B):
        n_q = int(batch['n_q'][i].item())
        n_k = int(batch['n_k'][i].item())
        nx  = int(batch['grid_nx'][i].item())
        ny  = int(batch['grid_ny'][i].item())

        # Extract valid (unpadded) data
        K_quad = batch['K_quad'][i, :n_q].to(device)
        p      = batch['p'][i, :n_k].to(device)
        b      = batch['b'][i, :n_k].to(device)
        x      = batch['x'][i, :n_q].to(device)
        u_gt   = batch['u'][i, :n_q].to(device)

        # Oracle prediction (on valid nodes only)
        v = oracle.linear_solve(K_quad, p, b, x, nx, ny)

        # Per-node K_hat from K_quad for the energy loss
        K_hat_nodes = K_quad_to_matrices(K_quad)    # (n_q, 2, 2)
        losses.append(energy_loss_single(v, u_gt, K_hat_nodes, nx, ny, n_q))

    return sum(losses) / B


# %% [markdown]
# ## 6. Training & Validation

# %%
def train_epoch(oracle, train_loaders, optimizer, device):
    oracle.train()
    total_loss = 0.0
    n_batches  = 0

    for level, loader in train_loaders.items():
        for batch in loader:
            optimizer.zero_grad()
            loss = compute_loss(oracle, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(oracle.parameters(), max_norm=10.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(oracle, val_loaders, device):
    oracle.eval()
    total_energy = 0.0
    total_l2     = 0.0
    n_samples    = 0

    for level, loader in val_loaders.items():
        for batch in loader:
            B = batch['u'].shape[0]

            for i in range(B):
                n_q = int(batch['n_q'][i].item())
                n_k = int(batch['n_k'][i].item())
                nx  = int(batch['grid_nx'][i].item())
                ny  = int(batch['grid_ny'][i].item())

                K_quad = batch['K_quad'][i, :n_q].to(device)
                p      = batch['p'][i, :n_k].to(device)
                b      = batch['b'][i, :n_k].to(device)
                x      = batch['x'][i, :n_q].to(device)
                u_gt   = batch['u'][i, :n_q].to(device)

                v = oracle.linear_solve(K_quad, p, b, x, nx, ny)

                # L2 (over valid nodes)
                total_l2 += ((v - u_gt) ** 2).mean().item()

                # Energy
                K_hat_nodes = K_quad_to_matrices(K_quad)
                total_energy += energy_loss_single(
                    v, u_gt, K_hat_nodes, nx, ny, n_q).item()

                n_samples += 1

    return (total_energy / max(n_samples, 1),
            total_l2     / max(n_samples, 1))


# %% [markdown]
# ## 7. Visualisation

# %%
def plot_loss_curves(train_losses, val_energies, val_l2s):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_losses) + 1)
    axes[0].semilogy(epochs, train_losses, label='Train energy', lw=2)
    axes[0].semilogy(epochs, val_energies, label='Val energy', lw=2)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss (log)')
    axes[0].set_title('Energy-norm loss')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].semilogy(epochs, val_l2s, color='steelblue', lw=2)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('L² loss (log)')
    axes[1].set_title('Val L²'); axes[1].grid(True, alpha=0.3)
    plt.tight_layout(); plt.show()


def plot_predictions(oracle, vis_samples, device, epoch):
    n   = len(vis_samples)
    fig = plt.figure(figsize=(4*n, 10))
    gs  = gridspec.GridSpec(3, n, figure=fig, wspace=0.3, hspace=0.4)

    for col, s in enumerate(vis_samples):
        n_q = int(s['n_q'].item())
        n_k = int(s['n_k'].item())
        nx  = int(s['grid_nx'].item())
        ny  = int(s['grid_ny'].item())

        K_quad = s['K_quad'][:n_q].to(device)
        p      = s['p'][:n_k].to(device)
        b      = s['b'][:n_k].to(device)
        x      = s['x'][:n_q].to(device)
        u_true = s['u'][:n_q].numpy()

        with torch.no_grad():
            phi = oracle.linear_solve(K_quad, p, b, x, nx, ny).cpu().numpy()

        xq    = s['x'][:n_q].numpy()
        ps    = s['p'][:n_k].numpy()
        err   = phi - u_true
        vmin  = min(u_true.min(), phi.min())
        vmax  = max(u_true.max(), phi.max())
        emax  = np.abs(err).max()

        def _plot(ax, vals, title, cmap='RdBu_r', lo=vmin, hi=vmax):
            if nx * ny == n_q:
                # x varies fastest in node ordering
                xi = xq[:, 0].reshape(ny, nx)
                yi = xq[:, 1].reshape(ny, nx)
                cf = ax.contourf(xi, yi, vals.reshape(ny, nx),
                                 levels=20, cmap=cmap, vmin=lo, vmax=hi)
            else:
                cf = ax.tricontourf(xq[:, 0], xq[:, 1], vals,
                                    levels=20, cmap=cmap, vmin=lo, vmax=hi)
            plt.colorbar(cf, ax=ax, shrink=0.85)
            ax.scatter(ps[:, 0], ps[:, 1],
                       c='k', s=12, zorder=3, alpha=0.5)
            ax.set_aspect('equal')
            ax.set_title(title, fontsize=9)

        _plot(fig.add_subplot(gs[0, col]), u_true, f'GT ({nx}x{ny})')
        _plot(fig.add_subplot(gs[1, col]), phi, 'Prediction')
        _plot(fig.add_subplot(gs[2, col]), err,
              f'Error (max={emax:.3f})', cmap='bwr', lo=-emax, hi=emax)

    plt.suptitle(f'Epoch {epoch}', fontsize=12, y=1.01)
    plt.tight_layout(); plt.show()


# %% [markdown]
# ## 8. Prepare Visualisation Samples

# %%
rng = np.random.default_rng(VIS_SEED)
vis_samples = []
for split_dict in [dataset.level_datasets['val']]:
    for k, ds in sorted(split_dict.items()):
        idx = rng.integers(0, len(ds))
        vis_samples.append(ds[idx])

# %% [markdown]
# ## 9. Training Loop

# %%
optimizer = torch.optim.Adam(
    oracle.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = ReduceLROnPlateau(
    optimizer, mode='min', factor=LR_FACTOR,
    patience=LR_PATIENCE, min_lr=LR_MIN)

train_losses  = []
val_energies  = []
val_l2s       = []
best_val      = float('inf')

with open(LOG_PATH, 'w', newline='') as f:
    csv.writer(f).writerow(['epoch', 'train_energy', 'val_energy', 'val_l2', 'lr'])

print(f"{'Epoch':>6} {'Train':>12} {'Val Energy':>12} "
      f"{'Val L2':>12} {'LR':>10}  {'Time':>8}")
print('-' * 72)

for epoch in range(1, N_EPOCHS + 1):
    t0         = time.time()
    train_loss = train_epoch(oracle, train_loaders, optimizer, device)
    val_e, val_l2 = validate(oracle, val_loaders, device)

    scheduler.step(val_e)
    lr_now = optimizer.param_groups[0]['lr']

    train_losses.append(train_loss)
    val_energies.append(val_e)
    val_l2s.append(val_l2)

    if val_e < best_val:
        best_val = val_e
        torch.save({
            'epoch':      epoch,
            'state_dict': oracle.state_dict(),
            'optimizer':  optimizer.state_dict(),
            'val_energy': val_e,
            'val_l2':     val_l2,
            'config':     cfg,
        }, CHECKPOINT_PATH)

    with open(LOG_PATH, 'a', newline='') as f:
        csv.writer(f).writerow([epoch, train_loss, val_e, val_l2, lr_now])

    elapsed = time.time() - t0
    print(f'{epoch:>6} {train_loss:>12.6f} {val_e:>12.6f} '
          f'{val_l2:>12.6f} '
          f'{lr_now:>10.2e}  {elapsed:>7.1f}s')

    if epoch % VIS_EVERY == 0 or epoch == 1:
        plot_loss_curves(train_losses, val_energies, val_l2s)
        plot_predictions(oracle, vis_samples, device, epoch)

print(f'\nBest val energy: {best_val:.6f}  (saved to {CHECKPOINT_PATH})')

# %% [markdown]
# ## 10. Final Evaluation

# %%
ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
oracle.load_state_dict(ckpt['state_dict'])
oracle.eval()
print(f"Loaded checkpoint from epoch {ckpt['epoch']}")
print(f"Best val energy : {ckpt['val_energy']:.6f}")
print(f"Best val L2     : {ckpt['val_l2']:.6f}")

final_e, final_l2 = validate(oracle, val_loaders, device)
print(f"\nFinal val energy (full): {final_e:.6f}")
print(f"Final val L2     (full): {final_l2:.6f}")

# %%
rng = np.random.default_rng(10)
vis_final = []
for k, ds in sorted(dataset.level_datasets['val'].items()):
    idx = rng.integers(0, len(ds))
    vis_final.append(ds[idx])
plot_predictions(oracle, vis_final, device, epoch=N_EPOCHS)
