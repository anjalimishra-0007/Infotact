"""Unit tests for Week 1 3D heat equation and turbine blade mesh generation."""

import numpy as np
import torch

from backend.physics.blade_mesh import generate_turbine_blade_mesh
from backend.physics.heat_equation import (
    ThermalConfig,
    compute_heat_pde_residual,
    reference_temperature_torch,
)


def test_reference_temperature_satisfies_3d_heat_pde():
    """Verify analytically that our reference field has near-zero 3D heat PDE residual."""
    cfg = ThermalConfig()
    rng = np.random.default_rng(7)
    pts = rng.uniform([-0.2, -0.1, 0.05, 0.05], [0.2, 0.1, 0.95, 0.95], size=(128, 4))
    coords = torch.tensor(pts, dtype=torch.float32, requires_grad=True)

    temps = reference_temperature_torch(coords, cfg=cfg)
    residual = compute_heat_pde_residual(temps, coords, alpha=cfg.alpha)
    max_norm_residual = float(torch.max(torch.abs(residual) / cfg.delta_t_scale).item())
    assert max_norm_residual < 1e-4


def test_turbine_blade_mesh_geometry_is_valid():
    """Verify generated blade mesh has valid triangle indices, normals, and span bounds."""
    mesh = generate_turbine_blade_mesh(n_span=20, n_chord=24, span_height=1.0)
    assert mesh.vertices.ndim == 2 and mesh.vertices.shape[1] == 3
    assert mesh.faces.ndim == 2 and mesh.faces.shape[1] == 3
    assert mesh.normals.shape == mesh.vertices.shape
    assert np.all(mesh.faces >= 0) and np.all(mesh.faces < len(mesh.vertices))
    assert np.isclose(mesh.vertices[:, 2].min(), 0.0, atol=1e-5)
    assert np.isclose(mesh.vertices[:, 2].max(), 1.0, atol=1e-5)
