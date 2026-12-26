"""Week 2: Custom autograd physics-informed loss combining PDE, BC, IC, and sensor terms."""

from dataclasses import dataclass
import torch
from backend.physics.heat_equation import ThermalConfig, compute_heat_pde_residual
from backend.pinn.model import TurbinePINN


@dataclass
class LossBreakdown:
    """Decomposed scalar losses for logging and Mid-Review monitoring."""

    total: torch.Tensor
    pde_loss: torch.Tensor
    boundary_loss: torch.Tensor
    initial_loss: torch.Tensor
    sensor_loss: torch.Tensor


class PhysicsInformedLoss:
    """Computes total weighted PINN loss normalized by temperature scale."""

    def __init__(
        self,
        w_pde: float = 1.0,
        w_bc: float = 5.0,
        w_ic: float = 5.0,
        w_sensor: float = 8.0,
        cfg: ThermalConfig = ThermalConfig(),
    ) -> None:
        self.w_pde = w_pde
        self.w_bc = w_bc
        self.w_ic = w_ic
        self.w_sensor = w_sensor
        self.cfg = cfg

    def __call__(
        self,
        model: TurbinePINN,
        interior_coords: torch.Tensor,
        boundary_coords: torch.Tensor,
        boundary_temps: torch.Tensor,
        initial_coords: torch.Tensor,
        initial_temps: torch.Tensor,
        sensor_coords: torch.Tensor,
        sensor_temps: torch.Tensor,
    ) -> LossBreakdown:
        scale = self.cfg.delta_t_scale

        # Enforce 3D heat equation residual on interior collocation points
        colloc = interior_coords.clone().detach().requires_grad_(True)
        t_colloc = model(colloc)
        residual = compute_heat_pde_residual(t_colloc, colloc, alpha=self.cfg.alpha)
        pde_loss = torch.mean((residual / scale) ** 2)

        # Enforce boundary, initial, and sparse thermocouple conditions
        bc_pred = model(boundary_coords)
        bc_loss = torch.mean(((bc_pred - boundary_temps) / scale) ** 2)

        ic_pred = model(initial_coords)
        ic_loss = torch.mean(((ic_pred - initial_temps) / scale) ** 2)

        sens_pred = model(sensor_coords)
        sensor_loss = torch.mean(((sens_pred - sensor_temps) / scale) ** 2)

        total = (
            self.w_pde * pde_loss
            + self.w_bc * bc_loss
            + self.w_ic * ic_loss
            + self.w_sensor * sensor_loss
        )
        return LossBreakdown(
            total=total,
            pde_loss=pde_loss,
            boundary_loss=bc_loss,
            initial_loss=ic_loss,
            sensor_loss=sensor_loss,
        )
