"""Unit tests for automated AeroTwin model evaluation report generation."""

from backend.physics.blade_mesh import generate_turbine_blade_mesh
from backend.pinn.accelerator import run_acceleration_benchmark
from backend.pinn.inverse import run_inverse_discovery
from backend.pinn.report import build_evaluation_payload, evaluate_temporal_slices
from backend.pinn.trainer import train_turbine_pinn


def test_evaluation_report_contains_all_sections():
    mesh = generate_turbine_blade_mesh(n_span=12, n_chord=12)
    training = train_turbine_pinn(epochs=60, n_interior=300, n_boundary=80, n_initial=60)
    inverse = run_inverse_discovery(epochs=160, n_sensors=120, n_collocation=500)
    benchmark = run_acceleration_benchmark(training.model, point_counts=(5_000, 20_000))

    slices = evaluate_temporal_slices(training, mesh)
    assert len(slices) == 5
    assert slices[0].seconds == 0.0
    assert slices[-1].seconds == 10.0

    payload = build_evaluation_payload(training, mesh, inverse, benchmark)
    md = payload["markdown"]
    assert "# AeroTwin — Model Evaluation & Physics Audit Report" in md
    assert "Inverse Thermal Diffusivity Discovery" in md
    assert "Thermo-Mechanical Stress Diagnostics" in md
    assert "Hardware Acceleration vs. 3D CFD" in md
