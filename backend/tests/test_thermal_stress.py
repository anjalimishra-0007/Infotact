"""Unit tests for Week 4 thermo-mechanical stress and spanwise blade diagnostics."""

from backend.physics.blade_mesh import generate_turbine_blade_mesh
from backend.physics.thermal_stress import compute_thermal_stress_report
from backend.pinn.trainer import train_turbine_pinn


def test_thermal_stress_report_metrics_and_spanwise_profile():
    mesh = generate_turbine_blade_mesh(n_span=20, n_chord=20)
    training = train_turbine_pinn(epochs=80, n_interior=400, n_boundary=120, n_initial=80)
    report = compute_thermal_stress_report(
        training.model, mesh.vertices, time_value=0.5, n_span_bands=6
    )

    assert report.material == "Inconel 718"
    assert report.peak_stress_mpa >= report.mean_stress_mpa > 0.0
    assert report.peak_gradient_k_per_unit >= report.mean_gradient_k_per_unit > 0.0
    assert report.safety_factor > 0.0
    assert len(report.hotspot_xyz) == 3
    assert len(report.spanwise_profile) == 6
    # Tip (high z) should generally be hotter than cooled root (low z)
    assert report.spanwise_profile[-1].mean_temp_k > report.spanwise_profile[0].mean_temp_k
