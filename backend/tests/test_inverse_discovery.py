"""Unit tests for Week 3 Inverse Problem Solving (thermal diffusivity discovery)."""

from backend.pinn.inverse import (
    generate_mock_sensor_observations,
    run_inverse_discovery,
)


def test_mock_sensor_observations_have_expected_shapes():
    coords, temps = generate_mock_sensor_observations(
        n_sensors=12, n_timesteps=5, noise_std_kelvin=0.5, seed=9
    )
    assert coords.shape == (60, 4)
    assert temps.shape == (60, 1)
    assert float(temps.min()) > 550.0
    assert float(temps.max()) < 1450.0


def test_inverse_discovery_recovers_thermal_diffusivity():
    result = run_inverse_discovery(
        true_alpha=0.08,
        initial_alpha=0.03,
        n_sensors=160,
        n_timesteps=12,
        n_collocation=1200,
        noise_std_kelvin=0.5,
        epochs=280,
        seed=2026,
    )
    assert result.converged
    assert result.relative_error_pct < 15.0
    assert abs(result.discovered_alpha - 0.08) < abs(result.initial_alpha - 0.08)
