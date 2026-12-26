"""Mid-Review: Physics Audit verifying heat equation compliance on unseen points."""

from dataclasses import dataclass
import numpy as np
import torch
from backend.physics.collocation import sample_blade_interior_points
from backend.physics.heat_equation import (
    ThermalConfig,
    compute_heat_pde_residual,
    reference_temperature_np,
)
from backend.pinn.model import TurbinePINN


@dataclass
class PhysicsAuditReport:
    """Quantitative audit proving PDE adherence in unmeasured blade regions."""

    n_unseen_points: int
    mean_abs_pde_residual: float
    max_abs_pde_residual: float
    normalized_pde_rmse: float
    unseen_temp_rmse_kelvin: float
    relative_l2_error_pct: float
    passed: bool


def run_physics_audit(
    model: TurbinePINN,
    n_unseen_points: int = 1200,
    seed: int = 999,
    residual_threshold: float = 0.25,
    cfg: ThermalConfig = ThermalConfig(),
) -> PhysicsAuditReport:
    """Audit the trained PINN on fresh interior collocation points without training data.

    Measures both the PDE conservation residual |dT/dt - alpha * laplacian(T)| / delta_T
    and the temperature error against the reference thermal field.
    """
    model.eval()
    unseen_np = sample_blade_interior_points(n_unseen_points, seed=seed, cfg=cfg)
    coords = torch.tensor(unseen_np, dtype=torch.float32, requires_grad=True)

    preds = model(coords)
    residual = compute_heat_pde_residual(preds, coords, alpha=cfg.alpha)
    norm_res = (residual / cfg.delta_t_scale).detach().cpu().numpy().ravel()

    preds_np = preds.detach().cpu().numpy().ravel()
    ref_np = reference_temperature_np(
        unseen_np[:, 0], unseen_np[:, 1], unseen_np[:, 2], unseen_np[:, 3], cfg
    )

    mean_abs_res = float(np.mean(np.abs(norm_res)))
    max_abs_res = float(np.max(np.abs(norm_res)))
    norm_pde_rmse = float(np.sqrt(np.mean(norm_res**2)))
    temp_rmse = float(np.sqrt(np.mean((preds_np - ref_np) ** 2)))
    rel_l2_pct = float(100.0 * np.linalg.norm(preds_np - ref_np) / (np.linalg.norm(ref_np) + 1e-8))

    return PhysicsAuditReport(
        n_unseen_points=n_unseen_points,
        mean_abs_pde_residual=round(mean_abs_res, 5),
        max_abs_pde_residual=round(max_abs_res, 5),
        normalized_pde_rmse=round(norm_pde_rmse, 5),
        unseen_temp_rmse_kelvin=round(temp_rmse, 2),
        relative_l2_error_pct=round(rel_l2_pct, 3),
        passed=norm_pde_rmse < residual_threshold,
    )
