"""Unit tests for Week 2 collocation point sampling across the 3D blade."""

import numpy as np

from backend.physics.collocation import generate_collocation_dataset, sample_blade_interior_points


def test_collocation_points_respect_blade_bounds():
    pts = sample_blade_interior_points(n_points=1000, seed=123)
    assert pts.shape == (1000, 4)
    assert np.all((pts[:, 2] >= 0.0) & (pts[:, 2] <= 1.0))
    assert np.all((pts[:, 3] >= 0.0) & (pts[:, 3] <= 1.0))
    assert np.all(np.abs(pts[:, 0]) < 0.4)
    assert np.all(np.abs(pts[:, 1]) < 0.3)


def test_collocation_dataset_shapes_and_initial_time():
    ds = generate_collocation_dataset(
        n_interior=500, n_boundary=120, n_initial=80, n_sensors=20, seed=42
    )
    assert ds.interior_coords.shape == (500, 4)
    assert ds.boundary_coords.shape == (120, 4)
    assert ds.boundary_temps.shape == (120, 1)
    assert ds.initial_coords.shape == (80, 4)
    assert np.allclose(ds.initial_coords[:, 3], 0.0)
    assert ds.sensor_coords.shape == (20, 4)
    assert ds.sensor_temps.shape == (20, 1)
