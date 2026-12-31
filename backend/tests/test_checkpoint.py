"""Unit tests for PINN checkpoint save/load persistence and CSV field export."""

import csv
import io
import numpy as np

from backend.physics.blade_mesh import generate_turbine_blade_mesh
from backend.pinn.checkpoint import (
    export_field_csv,
    load_pinn_checkpoint,
    save_pinn_checkpoint,
)
from backend.pinn.trainer import predict_mesh_temperatures, train_turbine_pinn


def test_checkpoint_roundtrip_preserves_predictions_and_audit(tmp_path):
    ckpt_path = tmp_path / "test_pinn.pt"
    assert load_pinn_checkpoint(ckpt_path) is None

    trained = train_turbine_pinn(epochs=60, n_interior=300, n_boundary=80, n_initial=60)
    save_pinn_checkpoint(trained, ckpt_path)
    assert ckpt_path.exists()

    loaded = load_pinn_checkpoint(ckpt_path)
    assert loaded is not None
    assert loaded.audit == trained.audit
    assert loaded.loss_history == trained.loss_history

    mesh = generate_turbine_blade_mesh(n_span=10, n_chord=12)
    orig_temps = predict_mesh_temperatures(trained.model, mesh.vertices, time_value=0.5)
    loaded_temps = predict_mesh_temperatures(loaded.model, mesh.vertices, time_value=0.5)
    assert np.allclose(orig_temps, loaded_temps, atol=1e-5)


def test_export_field_csv_formats_headers_and_rows():
    trained = train_turbine_pinn(epochs=40, n_interior=200, n_boundary=60, n_initial=40)
    mesh = generate_turbine_blade_mesh(n_span=8, n_chord=10)
    csv_text = export_field_csv(trained.model, mesh.vertices, time_value=0.25)

    rows = list(csv.reader(io.StringIO(csv_text)))
    assert rows[0] == [
        "vertex_id",
        "x",
        "y",
        "z",
        "time",
        "temperature_k",
        "thermal_stress_mpa",
    ]
    assert len(rows) == 1 + len(mesh.vertices)
    assert rows[1][4] == "0.25"
