"""Week 2: Spatial-temporal collocation point generator for turbine blade PINN training."""

from dataclasses import dataclass
import numpy as np
from backend.physics.blade_mesh import BladeMesh, generate_turbine_blade_mesh
from backend.physics.heat_equation import ThermalConfig, reference_temperature_np


@dataclass
class CollocationDataset:
    """Bundle of collocation, boundary, initial, and scarce sensor coordinates."""

    interior_coords: np.ndarray  # (N_int, 4) [x, y, z, t]
    boundary_coords: np.ndarray  # (N_bc, 4)
    boundary_temps: np.ndarray  # (N_bc, 1)
    initial_coords: np.ndarray  # (N_ic, 4)
    initial_temps: np.ndarray  # (N_ic, 1)
    sensor_coords: np.ndarray  # (N_sens, 4)
    sensor_temps: np.ndarray  # (N_sens, 1)


def sample_blade_interior_points(
    n_points: int,
    seed: int = 42,
    cfg: ThermalConfig = ThermalConfig(),
) -> np.ndarray:
    """Sample collocation points inside the twisted turbine blade envelope across t in [0, 1]."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(cfg.z_min, cfg.z_max, size=n_points)
    taper = 1.0 - 0.32 * (z / cfg.z_max)
    chord_len = 0.52 * taper

    # Normalized chord s in [0.02, 0.98], local thickness scaled inside blade envelope
    s = rng.uniform(0.02, 0.98, size=n_points)
    half_t = 0.14 * taper * chord_len * np.sin(np.pi * s)
    camber = 0.055 * (1.0 - 0.3 * (z / cfg.z_max)) * np.sin(np.pi * s)

    x_local = (s - 0.45) * chord_len
    y_local = camber + rng.uniform(-0.9, 0.9, size=n_points) * half_t

    twist_rad = np.deg2rad(26.0 * (z / cfg.z_max))
    cos_tw, sin_tw = np.cos(twist_rad), np.sin(twist_rad)
    x = x_local * cos_tw - y_local * sin_tw
    y = x_local * sin_tw + y_local * cos_tw
    t = rng.uniform(cfg.t_min, cfg.t_max, size=n_points)

    return np.stack([x, y, z, t], axis=-1).astype(np.float32)


def generate_collocation_dataset(
    n_interior: int = 4000,
    n_boundary: int = 800,
    n_initial: int = 600,
    n_sensors: int = 28,
    seed: int = 42,
    mesh: BladeMesh | None = None,
    cfg: ThermalConfig = ThermalConfig(),
) -> CollocationDataset:
    """Create a complete dataset of PDE collocation points plus sparse boundary/sensor supervision."""
    rng = np.random.default_rng(seed)
    blade = mesh if mesh is not None else generate_turbine_blade_mesh()

    interior = sample_blade_interior_points(n_interior, seed=seed, cfg=cfg)

    # Boundary collocation points sampled directly on the blade surface mesh
    bc_idx = rng.integers(0, len(blade.vertices), size=n_boundary)
    bc_xyz = blade.vertices[bc_idx]
    bc_t = rng.uniform(cfg.t_min, cfg.t_max, size=(n_boundary, 1))
    boundary = np.hstack([bc_xyz, bc_t]).astype(np.float32)
    boundary_temps = reference_temperature_np(
        boundary[:, 0:1], boundary[:, 1:2], boundary[:, 2:3], boundary[:, 3:4], cfg
    ).astype(np.float32)

    # Initial condition points at t = 0
    ic_base = sample_blade_interior_points(n_initial, seed=seed + 1, cfg=cfg)
    ic_base[:, 3] = cfg.t_min
    initial_temps = reference_temperature_np(
        ic_base[:, 0:1], ic_base[:, 1:2], ic_base[:, 2:3], ic_base[:, 3:4], cfg
    ).astype(np.float32)

    # Scarce physical thermocouple sensors placed on a small subset of surface points
    sens_idx = rng.choice(len(blade.vertices), size=min(n_sensors, len(blade.vertices)), replace=False)
    sens_xyz = blade.vertices[sens_idx]
    sens_t = rng.uniform(cfg.t_min, cfg.t_max, size=(len(sens_idx), 1))
    sensor = np.hstack([sens_xyz, sens_t]).astype(np.float32)
    sensor_temps = reference_temperature_np(
        sensor[:, 0:1], sensor[:, 1:2], sensor[:, 2:3], sensor[:, 3:4], cfg
    ).astype(np.float32)

    return CollocationDataset(
        interior_coords=interior,
        boundary_coords=boundary,
        boundary_temps=boundary_temps,
        initial_coords=ic_base,
        initial_temps=initial_temps,
        sensor_coords=sensor,
        sensor_temps=sensor_temps,
    )
