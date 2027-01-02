"""Week 4: Thermo-mechanical stress, spatial gradient, and spanwise blade diagnostics."""

from dataclasses import asdict, dataclass
import numpy as np
import torch

from backend.physics.heat_equation import ThermalConfig
from backend.pinn.model import TurbinePINN


@dataclass(frozen=True)
class SuperalloyProperties:
    """Material properties modeled after Inconel 718 nickel-base turbine superalloy."""

    name: str = "Inconel 718"
    youngs_modulus_gpa: float = 200.0
    thermal_expansion_per_k: float = 13.0e-6
    poissons_ratio: float = 0.30
    yield_strength_mpa: float = 1100.0
    constraint_factor: float = 0.35  # Partial geometric relaxation factor across blade span
    reference_temp_k: float = ThermalConfig.t_ambient


@dataclass
class SpanwiseBand:
    """Averaged thermal and stress metrics along a normalized root-to-tip span band."""

    z_mid: float
    mean_temp_k: float
    max_temp_k: float
    mean_stress_mpa: float


@dataclass
class ThermalStressReport:
    """Full thermo-mechanical diagnostic report at a specific simulation timestamp."""

    time: float
    material: str
    peak_stress_mpa: float
    mean_stress_mpa: float
    peak_gradient_k_per_unit: float
    mean_gradient_k_per_unit: float
    safety_factor: float
    hotspot_xyz: list[float]
    spanwise_profile: list[SpanwiseBand]

    def to_dict(self) -> dict:
        return asdict(self)


def compute_thermoelastic_stress_mpa(
    temps_np: np.ndarray,
    props: SuperalloyProperties = SuperalloyProperties(),
) -> np.ndarray:
    """Compute linearized thermo-elastic stress (MPa) from vertex temperatures."""
    e_mpa = props.youngs_modulus_gpa * 1000.0
    thermo_coeff = (
        props.constraint_factor
        * e_mpa
        * props.thermal_expansion_per_k
        / (1.0 - props.poissons_ratio)
    )
    return thermo_coeff * np.abs(temps_np - props.reference_temp_k)


def compute_thermal_stress_report(
    model: TurbinePINN,
    vertices: np.ndarray,
    time_value: float = 0.5,
    n_span_bands: int = 8,
    props: SuperalloyProperties = SuperalloyProperties(),
) -> ThermalStressReport:
    """Compute thermo-elastic stress (MPa), spatial gradients ||grad T||, and spanwise profile."""
    model.eval()
    model_device = next(model.parameters()).device
    t_col = np.full((len(vertices), 1), time_value, dtype=np.float32)
    coords = torch.tensor(
        np.hstack([vertices, t_col]),
        dtype=torch.float32,
        device=model_device,
        requires_grad=True,
    )

    temps = model(coords)
    grad = torch.autograd.grad(
        outputs=temps,
        inputs=coords,
        grad_outputs=torch.ones_like(temps),
        create_graph=False,
    )[0]

    spatial_grad_mag = torch.linalg.norm(grad[:, :3], dim=1).detach().cpu().numpy()
    temps_np = temps.detach().cpu().numpy().ravel()
    stress_mpa = compute_thermoelastic_stress_mpa(temps_np, props)

    peak_idx = int(np.argmax(stress_mpa))
    peak_stress = float(stress_mpa[peak_idx])
    mean_stress = float(np.mean(stress_mpa))
    safety_factor = float(props.yield_strength_mpa / max(peak_stress, 1e-6))

    z_vals = vertices[:, 2]
    edges = np.linspace(float(z_vals.min()), float(z_vals.max()), n_span_bands + 1)
    bands: list[SpanwiseBand] = []
    for i in range(n_span_bands):
        lo, hi = edges[i], edges[i + 1]
        mask = (z_vals >= lo) & (z_vals <= hi if i == n_span_bands - 1 else z_vals < hi)
        if not np.any(mask):
            continue
        bands.append(
            SpanwiseBand(
                z_mid=round(0.5 * (lo + hi), 3),
                mean_temp_k=round(float(np.mean(temps_np[mask])), 1),
                max_temp_k=round(float(np.max(temps_np[mask])), 1),
                mean_stress_mpa=round(float(np.mean(stress_mpa[mask])), 1),
            )
        )

    return ThermalStressReport(
        time=round(float(time_value), 3),
        material=props.name,
        peak_stress_mpa=round(peak_stress, 1),
        mean_stress_mpa=round(mean_stress, 1),
        peak_gradient_k_per_unit=round(float(np.max(spatial_grad_mag)), 1),
        mean_gradient_k_per_unit=round(float(np.mean(spatial_grad_mag)), 1),
        safety_factor=round(safety_factor, 2),
        hotspot_xyz=[round(float(v), 4) for v in vertices[peak_idx]],
        spanwise_profile=bands,
    )
