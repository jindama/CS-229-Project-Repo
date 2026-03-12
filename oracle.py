"""
oracle.py  ---  Gamblet Oracle (reference version, batched)

All operations support a leading batch dimension B.
Interpolated convolutions operate on the input DOF grid directly.

Interface
---------
    core_forward(K_quad, p, j, x, Nx, Ny) -> (B, n_q)   one-hot responses
    linear_solve(K_quad, p, b, x, Nx, Ny) -> (B, n_q)   arbitrary b
"""

from __future__ import annotations
from dataclasses import dataclass

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- Configuration -----------------------------------------------------------------------

@dataclass
class OracleConfig:
    k_channels   : int   = 32
    k_enc_layers : int   = 4
    k_kernel_pts : int   = 5
    n_angular    : int   = 4
    radial_hidden: int   = 32
    radial_layers: int   = 3
    dec_layers   : int   = 4
    dec_channels : int   = 32
    psi_radius   : float = 0.08
    device       : str   = 'cuda' if torch.cuda.is_available() else 'cpu'


# ---- Interpolated convolution (batched) ----------------------------------------------------------------------------------

class InterpConv2d(nn.Module):
    """
    Discretisation-invariant 2D convolution.
    Input  : (B, C_in,  H, W)
    Output : (B, C_out, H, W)
    """

    def __init__(self, c_in: int, c_out: int, k: int = 5, support: float = 1.0):
        super().__init__()
        self.c_in    = c_in
        self.c_out   = c_out
        self.k       = k
        self.support = support
        self.kernel_vals = nn.Parameter(
            torch.randn(c_out, c_in, k, k) * math.sqrt(2.0 / (c_in * k * k)))

    def _eval_kernel(self, dx, dy):
        P = dx.shape[0]
        dx_n = (dx / self.support).clamp(-1, 1)
        dy_n = (dy / self.support).clamp(-1, 1)
        grid = torch.stack([dy_n, dx_n], dim=-1)[None, None, :, :]
        kv     = self.kernel_vals.reshape(self.c_out * self.c_in, 1, self.k, self.k)
        grid_b = grid.expand(self.c_out * self.c_in, 1, P, 2)
        vals   = F.grid_sample(kv, grid_b, mode='bilinear',
                               padding_mode='zeros', align_corners=True)
        return vals.reshape(self.c_out, self.c_in, P)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """feat : (B, C_in, H, W) -> (B, C_out, H, W)"""
        B, C_in, H, W = feat.shape
        dev, dtype = feat.device, feat.dtype
        hx = 1.0 / (W - 1) if W > 1 else 1.0
        hy = 1.0 / (H - 1) if H > 1 else 1.0

        disp_x = torch.arange(-(W-1), W, device=dev, dtype=dtype) * hx
        disp_y = torch.arange(-(H-1), H, device=dev, dtype=dtype) * hy
        DX = disp_x.unsqueeze(0).expand(2*H-1, 2*W-1).reshape(-1)
        DY = disp_y.unsqueeze(1).expand(2*H-1, 2*W-1).reshape(-1)

        K_interp = self._eval_kernel(DX, DY).reshape(
            self.c_out, self.c_in, 2*H-1, 2*W-1)

        out = F.conv2d(feat, K_interp, padding=(H-1, W-1))
        out = out[:, :, H-1:H-1+H, W-1:W-1+W]
        return out * (hx * hy)


class InterpConvLayer(nn.Module):
    """Single layer with residual. Input/output: (B, C, H, W)."""

    def __init__(self, c_in: int, c_out: int, k: int = 5, n_groups: int = 1):
        super().__init__()
        self.conv1    = InterpConv2d(c_in, c_out, k)
        self.conv2    = InterpConv2d(c_in, c_out, k)
        self.norm     = nn.GroupNorm(n_groups, c_out)
        self.residual = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(x)) + self.conv2(x)
        h = self.norm(h)
        return h + self.residual(x)


# ---- K encoder -------------------------------------------------------------------------------

class KEncoder(nn.Module):
    """(B, n_q, 5) K_quad + grid dims -> (B, d, Ny, Nx) feature field."""

    def __init__(self, config: OracleConfig):
        super().__init__()
        d = config.k_channels
        k = config.k_kernel_pts
        layers = [InterpConvLayer(3, d, k)]
        for _ in range(config.k_enc_layers - 1):
            layers.append(InterpConvLayer(d, d, k))
        self.layers = nn.ModuleList(layers)

    def forward(self, K_quad: torch.Tensor, Nx: int, Ny: int) -> torch.Tensor:
        """
        K_quad : (B, n_q, 5) or (n_q, 5)
        Returns: (B, d, Ny, Nx)
        """
        if K_quad.dim() == 2:
            K_quad = K_quad.unsqueeze(0)
        B = K_quad.shape[0]
        # K_hat channels: columns 2,3,4 -> (B, 3, n_q) -> (B, 3, Ny, Nx)
        feat = K_quad[:, :, 2:].permute(0, 2, 1).reshape(B, 3, Ny, Nx)
        for layer in self.layers:
            feat = layer(feat)
        return feat


# ---- K_hat-polar coordinates (batched) ------------------------------------------------------------------------------------

def khat_polar_batched(x, x_center, K_hat):
    """
    x        : (B, N, 2)
    x_center : (B, 2)
    K_hat    : (B, 2, 2)
    Returns  : r (B, N), theta (B, N)
    """
    dx = x - x_center.unsqueeze(1)
    a = K_hat[:, 0, 0]; b = K_hat[:, 0, 1]; c = K_hat[:, 1, 1]
    det = (a * c - b * b).clamp(min=1e-10)
    Ki00 = c / det; Ki01 = -b / det; Ki11 = a / det

    dx0 = dx[..., 0]; dx1 = dx[..., 1]
    r2 = Ki00[:,None]*dx0**2 + 2*Ki01[:,None]*dx0*dx1 + Ki11[:,None]*dx1**2
    r  = r2.clamp(min=1e-10).sqrt()

    L00 = Ki00.clamp(min=1e-10).sqrt()
    L10 = Ki01 / L00.clamp(min=1e-10)
    L11 = (Ki11 - L10**2).clamp(min=1e-10).sqrt()
    v0 = L00[:,None]*dx0 + L10[:,None]*dx1
    v1 = L11[:,None]*dx1
    theta = torch.atan2(v1, v0)
    return r, theta


# ---- Radial prior (batched) -----------------------------------------------------

class RadialPrior(nn.Module):
    def __init__(self, config: OracleConfig):
        super().__init__()
        self.n_angular = config.n_angular
        d_feat  = config.k_channels
        hidden  = config.radial_hidden
        n_layer = config.radial_layers
        in_dim  = 2 + d_feat

        self.radial_mlp = self._build_mlp(in_dim, hidden, 1, n_layer)
        if self.n_angular > 0:
            self.angular_mlp = self._build_mlp(
                in_dim, hidden, 2 * self.n_angular, n_layer)
        nn.init.zeros_(self.radial_mlp[-1].weight)
        nn.init.zeros_(self.radial_mlp[-1].bias)
        if self.n_angular > 0:
            nn.init.zeros_(self.angular_mlp[-1].weight)
            nn.init.zeros_(self.angular_mlp[-1].bias)

    @staticmethod
    def _build_mlp(in_dim, hidden, out_dim, n_layers):
        layers = []
        for i in range(n_layers):
            layers.append(nn.Linear(in_dim if i == 0 else hidden, hidden))
            layers.append(nn.GELU())
        layers.append(nn.Linear(hidden, out_dim))
        return nn.Sequential(*layers)

    def forward(self, r, theta, f_center):
        """
        r, theta : (B, N)
        f_center : (B, d)
        Returns  : (B, N)
        """
        B, N = r.shape
        log_r   = r.clamp(min=1e-10).log()
        f_broad = f_center.unsqueeze(1).expand(B, N, -1)
        mlp_in  = torch.cat([r.unsqueeze(-1), log_r.unsqueeze(-1), f_broad], dim=-1)

        out = self.radial_mlp(mlp_in).squeeze(-1)
        if self.n_angular > 0:
            ab = self.angular_mlp(mlp_in)
            for m in range(1, self.n_angular + 1):
                a_m = ab[..., 2*(m-1)]
                b_m = ab[..., 2*(m-1) + 1]
                out = out + a_m * torch.cos(m * theta) + b_m * torch.sin(m * theta)
        return out


# ---- Decoder (batched) ---------------------------------------------------------------

class Decoder(nn.Module):
    """(B, d+2, Ny, Nx) -> (B, Ny, Nx)"""

    def __init__(self, config: OracleConfig):
        super().__init__()
        d_in  = config.k_channels + 2
        d_mid = config.dec_channels
        k     = config.k_kernel_pts
        layers = [InterpConvLayer(d_in, d_mid, k)]
        for _ in range(config.dec_layers - 1):
            layers.append(InterpConvLayer(d_mid, d_mid, k))
        self.layers = nn.ModuleList(layers)
        self.head   = InterpConv2d(d_mid, 1, k)

    def forward(self, F_grid, cond):
        x = torch.cat([F_grid, cond], dim=1)  # (B, d+2, Ny, Nx)
        for layer in self.layers:
            x = layer(x)
        return self.head(x).squeeze(1)         # (B, Ny, Nx)


# ---- Helpers (batched) ---------------------------------------------------------------

def constraint_basis_batched(p, x, r):
    """
    p : (B, n_k, 2), x : (B, n_q, 2)
    Returns: (B, n_q, n_k)
    """
    diff  = x.unsqueeze(2) - p.unsqueeze(1)
    dist2 = (diff ** 2).sum(dim=-1)
    return F.relu(1.0 - dist2 / r**2)


def bdy_mask_batched(x):
    """x : (B, n_q, 2) -> (B, n_q)"""
    x1 = x[..., 0]; x2 = x[..., 1]
    bdy = x1 * (1.0 - x1) * x2 * (1.0 - x2)
    return bdy / bdy.amax(dim=-1, keepdim=True).clamp(min=1e-8)


def scatter_to_grid_batched(positions, values, Nx, Ny):
    """
    positions : (B, N, 2) in [0,1]^2
    values    : (B, N)
    Returns   : (B, Ny, Nx)
    """
    B, N, _ = positions.shape
    dev, dtype = positions.device, positions.dtype
    out  = torch.zeros(B, Ny, Nx, device=dev, dtype=dtype)
    wsum = torch.zeros(B, Ny, Nx, device=dev, dtype=dtype)

    px = positions[..., 0] * (Nx - 1)
    py = positions[..., 1] * (Ny - 1)
    ix0 = px.long().clamp(0, Nx - 2)
    iy0 = py.long().clamp(0, Ny - 2)
    ix1 = ix0 + 1; iy1 = iy0 + 1
    wx1 = (px - ix0.float()).clamp(0, 1); wx0 = 1.0 - wx1
    wy1 = (py - iy0.float()).clamp(0, 1); wy0 = 1.0 - wy1

    # Batch index for scatter
    bi = torch.arange(B, device=dev).unsqueeze(1).expand(B, N)

    for (iy, ix, ww) in [(iy0, ix0, wy0*wx0), (iy0, ix1, wy0*wx1),
                          (iy1, ix0, wy1*wx0), (iy1, ix1, wy1*wx1)]:
        out.index_put_((bi, iy, ix), values * ww, accumulate=True)
        wsum.index_put_((bi, iy, ix), ww, accumulate=True)

    return out / wsum.clamp(min=1e-8)


# ---- Core oracle (batched) -----------------------------------------------------

class GambletOracle(nn.Module):
    """
    Batched gamblet oracle.

    core_forward(K_quad, p, j, x, Nx, Ny) -> (B, n_q)
    linear_solve(K_quad, p, b, x, Nx, Ny) -> (B, n_q)

    All inputs accept both batched (B, ...) and unbatched (...) forms.
    Unbatched inputs are promoted and the output is squeezed.
    """

    def __init__(self, config: OracleConfig):
        super().__init__()
        self.config  = config
        self.k_enc   = KEncoder(config)
        self.radial  = RadialPrior(config)
        self.decoder = Decoder(config)

    def core_forward(self,
                     K_quad: torch.Tensor,
                     p     : torch.Tensor,
                     j     : torch.Tensor,
                     x     : torch.Tensor,
                     Nx    : int,
                     Ny    : int) -> torch.Tensor:
        """
        Predict one-hot responses to delta_j.

        K_quad : (B, n_q, 5) or (n_q, 5)
        p      : (B, n_k, 2) or (n_k, 2)
        j      : (B,) int tensor or int
        x      : (B, n_q, 2) or (n_q, 2)
        Nx, Ny : grid dimensions (same for all samples in batch)

        Returns: (B, n_q) or (n_q,) matching input rank
        """
        squeeze = K_quad.dim() == 2
        if squeeze:
            K_quad = K_quad.unsqueeze(0)
            p = p.unsqueeze(0)
            x = x.unsqueeze(0)
            if isinstance(j, int):
                j = torch.tensor([j], device=K_quad.device)
            else:
                j = j.unsqueeze(0)
        if isinstance(j, int):
            j = torch.tensor([j], device=K_quad.device).expand(K_quad.shape[0])

        B, n_q, _ = K_quad.shape
        n_k = p.shape[1]
        dev, dtype = K_quad.device, K_quad.dtype
        psi_r = self.config.psi_radius

        # Pointwise normalization: K_hat -> K_hat / det(K_hat)^{1/2}
        # Makes the model invariant under K_hat -> alpha * K_hat by construction.
        K_quad = K_quad.clone()
        K11 = K_quad[:, :, 2]; K12 = K_quad[:, :, 3]; K22 = K_quad[:, :, 4]
        dets = (K11 * K22 - K12 ** 2).clamp(min=1e-10).sqrt()  # (B, n_q)
        K_quad[:, :, 2:] = K_quad[:, :, 2:] / dets.unsqueeze(-1)

        # Stage 1: encode
        F_grid = self.k_enc(K_quad, Nx, Ny)              # (B, d, Ny, Nx)

        # Stage 2: K_hat at distinguished node, polar coords
        # Gather p_j for each sample
        j_exp = j.unsqueeze(-1).unsqueeze(-1).expand(B, 1, 2)
        p_j   = p.gather(1, j_exp).squeeze(1)            # (B, 2)

        # Find nearest DOF to each p_j
        dists = ((x - p_j.unsqueeze(1)) ** 2).sum(dim=-1)  # (B, n_q)
        nearest = dists.argmin(dim=-1)                       # (B,)

        # Extract K_hat at nearest node: (B, 2, 2)
        bi = torch.arange(B, device=dev)
        K_hat_j = torch.zeros(B, 2, 2, device=dev, dtype=dtype)
        K_hat_j[:, 0, 0] = K_quad[bi, nearest, 2]
        K_hat_j[:, 0, 1] = K_quad[bi, nearest, 3]
        K_hat_j[:, 1, 0] = K_quad[bi, nearest, 3]
        K_hat_j[:, 1, 1] = K_quad[bi, nearest, 4]

        r, theta = khat_polar_batched(x, p_j, K_hat_j)   # (B, n_q) each

        # Stage 3: radial prior
        iy_j = nearest // Nx
        ix_j = nearest % Nx
        f_center = F_grid[bi, :, iy_j, ix_j]             # (B, d)
        correction_radial = self.radial(r, theta, f_center)  # (B, n_q)

        # Stage 4: convolutional correction
        # Build conditioning: (B, 2, Ny, Nx)
        ones_all = torch.ones(B, n_k, device=dev, dtype=dtype)
        ch0 = scatter_to_grid_batched(p, ones_all, Nx, Ny)       # (B, Ny, Nx)

        # Distinguished node indicator
        ones_j = torch.ones(B, 1, device=dev, dtype=dtype)
        p_j_2d = p_j.unsqueeze(1)                                # (B, 1, 2)
        ch1 = scatter_to_grid_batched(p_j_2d, ones_j, Nx, Ny)    # (B, Ny, Nx)

        cond = torch.stack([ch0, ch1], dim=1)                     # (B, 2, Ny, Nx)
        correction_grid = self.decoder(F_grid, cond)              # (B, Ny, Nx)
        correction_conv = correction_grid.reshape(B, -1)          # (B, n_q)

        # Stage 5: total correction
        correction = correction_radial + correction_conv

        # Stage 6: ansatz
        psi  = constraint_basis_batched(p, x, psi_r)     # (B, n_q, n_k)
        # phi0 = psi @ e_j for each sample
        e_j  = torch.zeros(B, n_k, device=dev, dtype=dtype)
        e_j[bi, j] = 1.0
        phi0 = (psi * e_j.unsqueeze(1)).sum(dim=-1)      # (B, n_q)
        m    = 1.0 - psi.sum(dim=-1)                     # (B, n_q)
        beta = bdy_mask_batched(x)                        # (B, n_q)

        out = phi0 + m * beta * correction

        return out.squeeze(0) if squeeze else out

    def linear_solve(self,
                     K_quad: torch.Tensor,
                     p     : torch.Tensor,
                     b     : torch.Tensor,
                     x     : torch.Tensor,
                     Nx    : int,
                     Ny    : int) -> torch.Tensor:
        """
        Solve for arbitrary constraint values b via superposition.

        K_quad : (B, n_q, 5) or (n_q, 5)
        p      : (B, n_k, 2) or (n_k, 2)
        b      : (B, n_k) or (n_k,)
        x      : (B, n_q, 2) or (n_q, 2)

        Returns: (B, n_q) or (n_q,)
        """
        squeeze = b.dim() == 1
        if squeeze:
            K_quad = K_quad.unsqueeze(0)
            p = p.unsqueeze(0)
            b = b.unsqueeze(0)
            x = x.unsqueeze(0)

        B, n_k = b.shape
        n_q = x.shape[1]
        result = torch.zeros(B, n_q, device=x.device, dtype=x.dtype)

        # Find all unique nonzero j indices across the batch
        nz_mask = b != 0                                  # (B, n_k)
        any_nz  = nz_mask.any(dim=0)                      # (n_k,)
        nz_js   = torch.nonzero(any_nz, as_tuple=True)[0]

        for j_val in nz_js:
            j_int = j_val.item()
            # Mask: which samples have nonzero b at this j
            active = nz_mask[:, j_int]                    # (B,)
            if not active.any():
                continue

            # For efficiency, process all B samples (inactive ones
            # will be zeroed by b[:, j_int])
            j_tensor = torch.full((B,), j_int, device=x.device, dtype=torch.long)
            phi_j = self.core_forward(K_quad, p, j_tensor, x, Nx, Ny)  # (B, n_q)
            result = result + b[:, j_int].unsqueeze(-1) * phi_j

        return result.squeeze(0) if squeeze else result

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_summary(self) -> str:
        k_enc  = sum(p.numel() for p in self.k_enc.parameters()  if p.requires_grad)
        radial = sum(p.numel() for p in self.radial.parameters() if p.requires_grad)
        dec    = sum(p.numel() for p in self.decoder.parameters() if p.requires_grad)
        total  = k_enc + radial + dec
        return (f"GambletOracle (reference, batched)\n"
                f"  K encoder    : {k_enc:>10,}\n"
                f"  Radial prior : {radial:>10,}\n"
                f"  Decoder      : {dec:>10,}\n"
                f"  Total        : {total:>10,}\n")