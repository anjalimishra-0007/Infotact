"""Checkpoint persistence and CSV field export for the AeroTwin PINN Digital Twin."""

from dataclasses import asdict
import csv
import io
from pathlib import Path
import numpy as np
import torch

from backend.physics.collocation import generate_collocation_dataset
from backend.physics.heat_equation import ThermalConfig
from backend.physics.thermal_stress import SuperalloyProperties
from backend.pinn.audit import PhysicsAuditReport
from backend.pinn.model import TurbinePINN
from backend.pinn.trainer import TrainingResult, predict_mesh_temperatures

DEFAULT_CHECKPOINT_PATH = Path("checkpoints/aerotwin_pinn.pt")


def save_pinn_checkpoint(
    result: TrainingResult,
    path: Path = DEFAULT_CHECKPOINT_PATH,
) -> Path:
    """Persist trained TurbinePINN weights, audit metrics, and loss history to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": result.model.state_dict(),
        "config": asdict(result.model.cfg),
        "loss_history": result.loss_history,
        "audit": asdict(result.audit),
        "counts": {
            "n_interior": len(result.dataset.interior_coords),
            "n_boundary": len(result.dataset.boundary_coords),
            "n_initial": len(result.dataset.initial_coords),
            "n_sensors": len(result.dataset.sensor_coords),
        },
    }
    torch.save(payload, path)
    return path


def load_pinn_checkpoint(
    path: Path = DEFAULT_CHECKPOINT_PATH,
) -> TrainingResult | None:
    """Load a previously saved TurbinePINN checkpoint, returning None if absent."""
    if not path.exists():
        return None

    payload = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ThermalConfig(**payload["config"])
    model = TurbinePINN(hidden_dim=64, num_layers=4, cfg=cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    counts = payload["counts"]
    dataset = generate_collocation_dataset(
        n_interior=counts["n_interior"],
        n_boundary=counts["n_boundary"],
        n_initial=counts["n_initial"],
        n_sensors=counts["n_sensors"],
        cfg=cfg,
    )
    audit = PhysicsAuditReport(**payload["audit"])
    return TrainingResult(
        model=model,
        dataset=dataset,
        loss_history=payload["loss_history"],
        audit=audit,
    )


def export_field_csv(
    model: TurbinePINN,
    vertices: np.ndarray,
    time_value: float = 0.5,
    props: SuperalloyProperties = SuperalloyProperties(),
) -> str:
    """Serialize predicted temperature (K) and thermal stress (MPa) across blade vertices to CSV."""
    temps = predict_mesh_temperatures(model, vertices, time_value=time_value)
    e_mpa = props.youngs_modulus_gpa * 1000.0
    thermo_coeff = (
        props.constraint_factor
        * e_mpa
        * props.thermal_expansion_per_k
        / (1.0 - props.poissons_ratio)
    )
    stress_mpa = thermo_coeff * np.abs(temps - props.reference_temp_k)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["vertex_id", "x", "y", "z", "time", "temperature_k", "thermal_stress_mpa"]
    )
    for idx, (xyz, temp, stress) in enumerate(zip(vertices, temps, stress_mpa)):
        writer.writerow(
            [
                idx,
                f"{float(xyz[0]):.5f}",
                f"{float(xyz[1]):.5f}",
                f"{float(xyz[2]):.5f}",
                f"{time_value:.2f}",
                f"{float(temp):.2f}",
                f"{float(stress):.2f}",
            ]
        )
    return buf.getvalue()
