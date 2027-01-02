"""Training loop for the AeroTwin turbine blade PINN with Mid-Review audit metrics."""

from dataclasses import asdict, dataclass
import numpy as np
import torch
from backend.physics.collocation import CollocationDataset, generate_collocation_dataset
from backend.physics.heat_equation import ThermalConfig
from backend.pinn.audit import PhysicsAuditReport, run_physics_audit
from backend.pinn.loss import PhysicsInformedLoss
from backend.pinn.model import TurbinePINN


@dataclass
class TrainingResult:
    """Trained PINN model, loss history, dataset, and physics audit summary."""

    model: TurbinePINN
    dataset: CollocationDataset
    loss_history: list[dict[str, float]]
    audit: PhysicsAuditReport

    def to_summary_dict(self) -> dict:
        return {
            "epochs": len(self.loss_history),
            "final_loss": self.loss_history[-1] if self.loss_history else {},
            "audit": asdict(self.audit),
            "counts": {
                "interior_collocation": int(len(self.dataset.interior_coords)),
                "boundary_points": int(len(self.dataset.boundary_coords)),
                "initial_points": int(len(self.dataset.initial_coords)),
                "sparse_sensors": int(len(self.dataset.sensor_coords)),
            },
        }


def train_turbine_pinn(
    epochs: int = 240,
    lr: float = 3e-3,
    n_interior: int = 1600,
    n_boundary: int = 400,
    n_initial: int = 300,
    n_sensors: int = 28,
    seed: int = 42,
    cfg: ThermalConfig = ThermalConfig(),
) -> TrainingResult:
    """Train the PyTorch PINN and run a Mid-Review physics audit on unseen points."""
    torch.manual_seed(seed)
    dataset = generate_collocation_dataset(
        n_interior=n_interior,
        n_boundary=n_boundary,
        n_initial=n_initial,
        n_sensors=n_sensors,
        seed=seed,
        cfg=cfg,
    )

    model = TurbinePINN(hidden_dim=64, num_layers=4, cfg=cfg)
    criterion = PhysicsInformedLoss(cfg=cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    t_int = torch.tensor(dataset.interior_coords, dtype=torch.float32)
    t_bc = torch.tensor(dataset.boundary_coords, dtype=torch.float32)
    y_bc = torch.tensor(dataset.boundary_temps, dtype=torch.float32)
    t_ic = torch.tensor(dataset.initial_coords, dtype=torch.float32)
    y_ic = torch.tensor(dataset.initial_temps, dtype=torch.float32)
    t_sens = torch.tensor(dataset.sensor_coords, dtype=torch.float32)
    y_sens = torch.tensor(dataset.sensor_temps, dtype=torch.float32)

    history: list[dict[str, float]] = []
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        breakdown = criterion(model, t_int, t_bc, y_bc, t_ic, y_ic, t_sens, y_sens)
        breakdown.total.backward()
        optimizer.step()
        scheduler.step()

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            history.append(
                {
                    "epoch": float(epoch),
                    "total": round(float(breakdown.total.item()), 6),
                    "pde": round(float(breakdown.pde_loss.item()), 6),
                    "boundary": round(float(breakdown.boundary_loss.item()), 6),
                    "initial": round(float(breakdown.initial_loss.item()), 6),
                    "sensor": round(float(breakdown.sensor_loss.item()), 6),
                }
            )

    audit = run_physics_audit(model, cfg=cfg)
    return TrainingResult(model=model, dataset=dataset, loss_history=history, audit=audit)


def predict_mesh_temperatures(
    model: TurbinePINN,
    vertices: np.ndarray,
    time_value: float = 0.5,
) -> np.ndarray:
    """Evaluate trained PINN temperature T(x, y, z, t) across all mesh vertices."""
    model.eval()
    model_device = next(model.parameters()).device
    t_col = np.full((len(vertices), 1), time_value, dtype=np.float32)
    coords = torch.tensor(
        np.hstack([vertices, t_col]), dtype=torch.float32, device=model_device
    )
    with torch.no_grad():
        temps = model(coords).cpu().numpy().ravel()
    return temps.astype(np.float32)
