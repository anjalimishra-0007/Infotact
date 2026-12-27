"""Week 1: 3D transient heat equation PDE and reference thermal field for a turbine blade."""

from dataclasses import dataclass
import math
import numpy as np
import torch


@dataclass(frozen=True)
class ThermalConfig:
    """Physical and domain parameters for the turbine blade heat-transfer problem."""

    alpha: float = 0.08  # Effective thermal diffusivity (normalized superalloy units)
    t_ambient: float = 650.0  # Cooled blade root baseline temperature (Kelvin)
    delta_t_scale: float = 600.0  # Peak thermal gradient scale (Kelvin)
    z_min: float = 0.0
    z_max: float = 1.0
    t_min: float = 0.0
    t_max: float = 1.0


def reference_temperature_np(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    t: np.ndarray,
    cfg: ThermalConfig = ThermalConfig(),
) -> np.ndarray:
    """Exact solution family of the 3D transient heat equation dT/dt = alpha * laplacian(T).

    Combines a harmonic spatial steady-state profile (hotter near the leading edge and tip)
    with decaying 3D Fourier heat modes so that the PDE residual is analytically zero
    across the entire turbine blade volume.
    """
    # Mode 1: transient 3D cosine/sine mode decaying at exp(-alpha * |k|^2 * t)
    kx1, ky1, kz1 = math.pi * 1.5, math.pi * 2.0, math.pi * 1.0
    decay1 = np.exp(-cfg.alpha * (kx1**2 + ky1**2 + kz1**2) * t)
    mode1 = 0.35 * decay1 * np.cos(kx1 * x) * np.cos(ky1 * y) * np.sin(kz1 * (z + 0.25))

    # Mode 2: higher-frequency transient cooling mode near the blade tip
    kx2, ky2, kz2 = math.pi * 2.5, math.pi * 1.5, math.pi * 1.5
    decay2 = np.exp(-cfg.alpha * (kx2**2 + ky2**2 + kz2**2) * t)
    mode2 = 0.20 * decay2 * np.sin(kx2 * (x + 0.2)) * np.cos(ky2 * y) * np.sin(kz2 * z)

    # Steady-state harmonic term: (z + 0.15) * (1 - 0.8*x) has zero Laplacian?
    # Note: d2/dz2 = 0, d2/dx2 = 0, only cross-term x*z has d2/dx2 = d2/dz2 = d2/dy2 = 0!
    # Therefore T_steady(x, y, z) = c0 + c1*z + c2*x + c3*x*z is strictly harmonic (laplacian = 0).
    steady = 0.15 + 0.55 * z - 0.45 * x - 0.35 * (x * z)

    normalized = np.clip(steady + mode1 + mode2, 0.0, 1.15)
    return cfg.t_ambient + cfg.delta_t_scale * normalized


def reference_temperature_torch(
    coords: torch.Tensor,
    cfg: ThermalConfig = ThermalConfig(),
) -> torch.Tensor:
    """PyTorch version of the reference temperature field for coords of shape (N, 4) -> [x, y, z, t]."""
    x = coords[:, 0:1]
    y = coords[:, 1:2]
    z = coords[:, 2:3]
    t = coords[:, 3:4]

    kx1, ky1, kz1 = math.pi * 1.5, math.pi * 2.0, math.pi * 1.0
    decay1 = torch.exp(-cfg.alpha * (kx1**2 + ky1**2 + kz1**2) * t)
    mode1 = 0.35 * decay1 * torch.cos(kx1 * x) * torch.cos(ky1 * y) * torch.sin(kz1 * (z + 0.25))

    kx2, ky2, kz2 = math.pi * 2.5, math.pi * 1.5, math.pi * 1.5
    decay2 = torch.exp(-cfg.alpha * (kx2**2 + ky2**2 + kz2**2) * t)
    mode2 = 0.20 * decay2 * torch.sin(kx2 * (x + 0.2)) * torch.cos(ky2 * y) * torch.sin(kz2 * z)

    steady = 0.15 + 0.55 * z - 0.45 * x - 0.35 * (x * z)
    return cfg.t_ambient + cfg.delta_t_scale * (steady + mode1 + mode2)


def compute_heat_pde_residual(
    temperature: torch.Tensor,
    coords: torch.Tensor,
    alpha: float | torch.Tensor = ThermalConfig.alpha,
) -> torch.Tensor:
    """Compute the 3D heat equation residual R = dT/dt - alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2).

    Args:
        temperature: Tensor of shape (N, 1) predicted with autograd graph attached to coords.
        coords: Tensor of shape (N, 4) with columns [x, y, z, t] and requires_grad=True.
        alpha: Thermal diffusivity constant.

    Returns:
        Residual tensor of shape (N, 1); zero everywhere when physics is strictly satisfied.
    """
    grad_t = torch.autograd.grad(
        outputs=temperature,
        inputs=coords,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
        retain_graph=True,
    )[0]

    dt = grad_t[:, 3:4]
    laplacian = torch.zeros_like(dt)
    for dim in range(3):
        first_deriv = grad_t[:, dim : dim + 1]
        second_deriv = torch.autograd.grad(
            outputs=first_deriv,
            inputs=coords,
            grad_outputs=torch.ones_like(first_deriv),
            create_graph=True,
            retain_graph=True,
        )[0][:, dim : dim + 1]
        laplacian = laplacian + second_deriv

    return dt - alpha * laplacian
