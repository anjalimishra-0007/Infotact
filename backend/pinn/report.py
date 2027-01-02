"""Automated model evaluation report generator for AeroTwin Final Review deliverables."""

from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np

from backend.physics.blade_mesh import BladeMesh, generate_turbine_blade_mesh
from backend.physics.heat_equation import ThermalConfig, reference_temperature_np
from backend.physics.thermal_stress import compute_thermal_stress_report
from backend.pinn.accelerator import AccelerationReport, run_acceleration_benchmark
from backend.pinn.inverse import InverseDiscoveryResult, run_inverse_discovery
from backend.pinn.trainer import TrainingResult, predict_mesh_temperatures, train_turbine_pinn


@dataclass
class TemporalSliceMetric:
    """Surface accuracy and thermal extrema at a single normalized timestamp."""

    time_norm: float
    seconds: float
    min_temp_k: float
    max_temp_k: float
    surface_rmse_k: float


def evaluate_temporal_slices(
    training: TrainingResult,
    mesh: BladeMesh,
    timestamps: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> list[TemporalSliceMetric]:
    """Evaluate forward PINN accuracy across the 10-second thermal transient window."""
    cfg = training.model.cfg
    slices: list[TemporalSliceMetric] = []
    for t_val in timestamps:
        preds = predict_mesh_temperatures(training.model, mesh.vertices, time_value=t_val)
        t_arr = np.full(len(mesh.vertices), t_val, dtype=np.float32)
        refs = reference_temperature_np(
            mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2], t_arr, cfg
        )
        rmse = float(np.sqrt(np.mean((preds - refs) ** 2)))
        slices.append(
            TemporalSliceMetric(
                time_norm=round(t_val, 2),
                seconds=round(t_val * 10.0, 1),
                min_temp_k=round(float(np.min(preds)), 1),
                max_temp_k=round(float(np.max(preds)), 1),
                surface_rmse_k=round(rmse, 2),
            )
        )
    return slices


def render_evaluation_markdown(
    training: TrainingResult,
    mesh: BladeMesh,
    inverse: InverseDiscoveryResult,
    benchmark: AccelerationReport,
    time_value: float = 0.5,
) -> str:
    """Render a complete Markdown model evaluation report for AeroTwin."""
    slices = evaluate_temporal_slices(training, mesh)
    stress = compute_thermal_stress_report(training.model, mesh.vertices, time_value=time_value)
    audit = training.audit
    final_loss = training.loss_history[-1] if training.loss_history else {}

    lines = [
        "# AeroTwin — Model Evaluation & Physics Audit Report",
        "",
        "## 1. Forward PINN & Physics Audit (Weeks 1–2)",
        f"- **Architecture:** 4-layer `Tanh` MLP (`TurbinePINN`), width `64`",
        f"- **Training Points:** `{len(training.dataset.interior_coords)}` interior collocation, "
        f"`{len(training.dataset.boundary_coords)}` boundary, "
        f"`{len(training.dataset.initial_coords)}` initial, "
        f"`{len(training.dataset.sensor_coords)}` sparse sensors",
        f"- **Final Total Loss:** `{final_loss.get('total', 'N/A')}` (PDE: `{final_loss.get('pde', 'N/A')}`)",
        f"- **Physics Audit ({audit.n_unseen_points} unseen interior points):** "
        f"`{'PASSED' if audit.passed else 'CHECK'}`",
        f"  - Normalized PDE Residual RMSE: `{audit.normalized_pde_rmse}`",
        f"  - Unseen Temperature RMSE: `{audit.unseen_temp_rmse_kelvin} K`",
        f"  - Relative L2 Error: `{audit.relative_l2_error_pct}%`",
        "",
        "## 2. 10-Second Transient Accuracy Across Blade Surface",
        "| Normalized t | Time (s) | Min Temp (K) | Max Temp (K) | Surface RMSE (K) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for s in slices:
        lines.append(
            f"| {s.time_norm:.2f} | {s.seconds:.1f}s | {s.min_temp_k:.1f} | {s.max_temp_k:.1f} | {s.surface_rmse_k:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Inverse Thermal Diffusivity Discovery (Week 3)",
            f"- **Mock Thermocouple Probes:** `{inverse.n_mock_sensors}` probes (`±{inverse.noise_std_kelvin} K` noise)",
            f"- **Initial Guess (`α₀`):** `{inverse.initial_alpha}`",
            f"- **Discovered (`α_hat`):** `{inverse.discovered_alpha}` (True: `{inverse.true_alpha}`)",
            f"- **Relative Parameter Error:** `{inverse.relative_error_pct}%` (`converged={inverse.converged}`)",
            "",
            f"## 4. Thermo-Mechanical Stress Diagnostics (`{stress.material}`, `t={stress.time}`)",
            f"- **Peak Thermal Stress:** `{stress.peak_stress_mpa} MPa` (Mean: `{stress.mean_stress_mpa} MPa`)",
            f"- **Yield Safety Factor:** `{stress.safety_factor}x`",
            f"- **Peak Spatial Gradient `|∇T|`:** `{stress.peak_gradient_k_per_unit} K/unit`",
            f"- **Hotspot Coordinates (x, y, z):** `{stress.hotspot_xyz}`",
            "",
            f"## 5. Hardware Acceleration vs. 3D CFD (`{benchmark.accelerator_name}`)",
            "| Points | PINN Accel (ms) | PINN CPU (ms) | Est. 3D CFD (ms) | Speedup |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in benchmark.benchmarks:
        lines.append(
            f"| {row.n_points:,} | {row.pinn_accel_ms:.2f} | {row.pinn_cpu_ms:.2f} | "
            f"{row.cfd_estimated_ms:.2f} | {row.speedup_vs_cfd}x |"
        )

    return "\n".join(lines) + "\n"


def build_evaluation_payload(
    training: TrainingResult,
    mesh: BladeMesh,
    inverse: InverseDiscoveryResult,
    benchmark: AccelerationReport,
    time_value: float = 0.5,
) -> dict:
    """Return both structured temporal slices and rendered Markdown report."""
    slices = [asdict(s) for s in evaluate_temporal_slices(training, mesh)]
    markdown = render_evaluation_markdown(
        training, mesh, inverse, benchmark, time_value=time_value
    )
    return {"temporal_slices": slices, "markdown": markdown}


def main() -> None:
    out_path = Path("docs/MODEL_EVALUATION_REPORT.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh = generate_turbine_blade_mesh(n_span=34, n_chord=36)
    training = train_turbine_pinn(epochs=220)
    inverse = run_inverse_discovery(epochs=280)
    benchmark = run_acceleration_benchmark(
        training.model, point_counts=(10_000, 100_000, 500_000, 1_000_000)
    )
    md = render_evaluation_markdown(training, mesh, inverse, benchmark)
    out_path.write_text(md, encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
