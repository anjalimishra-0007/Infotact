"""Week 3: Inverse Problem Solving — discovering unknown thermal diffusivity from mock sensors."""

from dataclasses import asdict, dataclass
import numpy as np
import torch
import torch.nn as nn

from backend.physics.blade_mesh import generate_turbine_blade_mesh
from backend.physics.collocation import sample_blade_interior_points
from backend.physics.heat_equation import (
    ThermalConfig,
    compute_heat_pde_residual,
    reference_temperature_np,
)
from backend.pinn.model import TurbinePINN


@dataclass
class InverseDiscoveryResult:
    """Summary of Inverse PINN parameter discovery for unknown thermal diffusivity."""

    true_alpha: float
    initial_alpha: float
    discovered_alpha: float
    relative_error_pct: float
    n_mock_sensors: int
    noise_std_kelvin: float
    epochs: int
    converged: bool
    alpha_history: list[dict[str, float]]

    def to_dict(self) -> dict:
        return asdict(self)


def generate_mock_sensor_observations(
    n_sensors: int = 160,
    n_timesteps: int = 12,
    noise_std_kelvin: float = 0.5,
    seed: int = 2026,
    cfg: ThermalConfig = ThermalConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Generate time-series observations from surface and interior thermocouple probes.

    Distributes half of the probes across the upper/lower blade skin mesh and half inside
    the blade interior across t in [0, 1] (0-10 s) so 3D thermal gradients are identifiable.
    """
    rng = np.random.default_rng(seed)
    n_surface = n_sensors // 2
    n_interior = n_sensors - n_surface

    blade = generate_turbine_blade_mesh(n_span=24, n_chord=28)
    surf_idx = rng.choice(len(blade.vertices), size=min(n_surface, len(blade.vertices)), replace=False)
    surf_probes = blade.vertices[surf_idx]
    int_probes = sample_blade_interior_points(n_interior, seed=seed, cfg=cfg)[:, :3]
    probes = np.vstack([surf_probes, int_probes])

    t_grid = np.linspace(0.0, 1.0, n_timesteps, dtype=np.float32)
    coords = np.vstack(
        [np.hstack([probes, np.full((len(probes), 1), tv, dtype=np.float32)]) for tv in t_grid]
    ).astype(np.float32)

    clean_temps = reference_temperature_np(
        coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3], cfg
    )
    noisy_temps = clean_temps + rng.normal(0.0, noise_std_kelvin, size=len(coords))
    return coords, noisy_temps.reshape(-1, 1).astype(np.float32)


class InverseTurbinePINN(nn.Module):
    """PINN with a learnable positive thermal diffusivity parameter."""

    def __init__(
        self,
        initial_alpha: float = 0.03,
        hidden_dim: int = 64,
        num_layers: int = 4,
        cfg: ThermalConfig = ThermalConfig(),
    ) -> None:
        super().__init__()
        self.backbone = TurbinePINN(hidden_dim=hidden_dim, num_layers=num_layers, cfg=cfg)
        self.initial_alpha = initial_alpha
        self.raw_alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        return self.initial_alpha * torch.exp(0.5 * self.raw_alpha)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.backbone(coords)


def run_inverse_discovery(
    true_alpha: float = ThermalConfig.alpha,
    initial_alpha: float = 0.03,
    n_sensors: int = 160,
    n_timesteps: int = 12,
    n_collocation: int = 1200,
    noise_std_kelvin: float = 0.5,
    epochs: int = 280,
    seed: int = 2026,
) -> InverseDiscoveryResult:
    """Train an Inverse PINN to recover unknown thermal diffusivity from mock sensor data."""
    torch.manual_seed(seed)
    true_cfg = ThermalConfig(alpha=true_alpha)

    sensor_np, sensor_temps_np = generate_mock_sensor_observations(
        n_sensors=n_sensors,
        n_timesteps=n_timesteps,
        noise_std_kelvin=noise_std_kelvin,
        seed=seed,
        cfg=true_cfg,
    )
    colloc_np = sample_blade_interior_points(n_collocation, seed=seed + 7, cfg=true_cfg)

    sensor_coords = torch.tensor(sensor_np, dtype=torch.float32)
    sensor_temps = torch.tensor(sensor_temps_np, dtype=torch.float32)
    colloc_base = torch.tensor(colloc_np, dtype=torch.float32)

    model = InverseTurbinePINN(initial_alpha=initial_alpha, cfg=true_cfg)
    scale = true_cfg.delta_t_scale
    alpha_history: list[dict[str, float]] = [
        {"epoch": 0.0, "alpha": round(initial_alpha, 5), "data_loss": 0.0, "pde_loss": 0.0}
    ]

    # Stage 1: Fit sparse thermocouple observations with L-BFGS on network weights
    net_lbfgs = torch.optim.LBFGS(
        model.backbone.parameters(),
        lr=1.0,
        max_iter=30,
        history_size=25,
        line_search_fn="strong_wolfe",
    )
    stage1_steps = 6
    model.train()
    for step in range(1, stage1_steps + 1):
        d_val = {"v": 0.0}

        def sensor_closure() -> torch.Tensor:
            net_lbfgs.zero_grad()
            pred = model(sensor_coords)
            loss = torch.mean(((pred - sensor_temps) / scale) ** 2)
            loss.backward()
            d_val["v"] = float(loss.item())
            return loss

        net_lbfgs.step(sensor_closure)
        alpha_history.append(
            {
                "epoch": float(step * 20),
                "alpha": round(float(model.alpha.item()), 5),
                "data_loss": round(d_val["v"], 6),
                "pde_loss": 0.0,
            }
        )

    # Stage 2: Alternate PDE parameter discovery for alpha with physics-regularized field updates
    base_epoch = stage1_steps * 20
    alpha_lbfgs = torch.optim.LBFGS(
        [model.raw_alpha],
        lr=1.0,
        max_iter=15,
        line_search_fn="strong_wolfe",
    )
    field_lbfgs = torch.optim.LBFGS(
        model.backbone.parameters(),
        lr=1.0,
        max_iter=20,
        history_size=25,
        line_search_fn="strong_wolfe",
    )
    joint_steps = max(6, (epochs - base_epoch) // 20)

    for j_step in range(1, joint_steps + 1):
        cr = colloc_base.clone().detach().requires_grad_(True)
        temp = model(cr)
        grad_t = torch.autograd.grad(temp, cr, torch.ones_like(temp), create_graph=True)[0]
        dt = grad_t[:, 3:4].detach()
        lap = sum(
            torch.autograd.grad(
                grad_t[:, d : d + 1], cr, torch.ones_like(dt), retain_graph=True
            )[0][:, d : d + 1]
            for d in range(3)
        ).detach()

        def alpha_closure() -> torch.Tensor:
            alpha_lbfgs.zero_grad()
            loss = torch.mean(((dt - model.alpha * lap) / scale) ** 2)
            loss.backward()
            return loss

        alpha_lbfgs.step(alpha_closure)

        last_vals = {"d": 0.0, "p": 0.0}

        def field_closure() -> torch.Tensor:
            field_lbfgs.zero_grad()
            pred_s = model(sensor_coords)
            d_loss = torch.mean(((pred_s - sensor_temps) / scale) ** 2)
            cr2 = colloc_base.clone().detach().requires_grad_(True)
            res = compute_heat_pde_residual(model(cr2), cr2, alpha=model.alpha)
            p_loss = torch.mean((res / scale) ** 2)
            loss = 100.0 * d_loss + 2.0 * p_loss
            loss.backward()
            last_vals["d"] = float(d_loss.item())
            last_vals["p"] = float(p_loss.item())
            return loss

        field_lbfgs.step(field_closure)

        alpha_history.append(
            {
                "epoch": float(base_epoch + j_step * 20),
                "alpha": round(float(model.alpha.item()), 5),
                "data_loss": round(last_vals["d"], 6),
                "pde_loss": round(last_vals["p"], 6),
            }
        )

    discovered = float(model.alpha.item())
    rel_err_pct = abs(discovered - true_alpha) / max(abs(true_alpha), 1e-8) * 100.0

    return InverseDiscoveryResult(
        true_alpha=round(true_alpha, 5),
        initial_alpha=round(initial_alpha, 5),
        discovered_alpha=round(discovered, 5),
        relative_error_pct=round(rel_err_pct, 2),
        n_mock_sensors=n_sensors,
        noise_std_kelvin=noise_std_kelvin,
        epochs=base_epoch + joint_steps * 20,
        converged=rel_err_pct < 15.0,
        alpha_history=alpha_history,
    )
