"""Week 4: GPU/MPS hardware acceleration and PINN vs. 3D CFD inference benchmarking."""

from dataclasses import asdict, dataclass
import time
import numpy as np
import torch

from backend.physics.collocation import sample_blade_interior_points
from backend.pinn.model import TurbinePINN


@dataclass
class BenchmarkPoint:
    """Measured runtime and throughput at a given collocation/mesh scale."""

    n_points: int
    pinn_cpu_ms: float
    pinn_accel_ms: float
    cfd_estimated_ms: float
    speedup_vs_cfd: float
    throughput_pts_per_sec: float


@dataclass
class AccelerationReport:
    """Hardware acceleration profile comparing CPU, GPU/MPS, and finite-difference CFD."""

    accelerator_name: str
    accelerator_available: bool
    cfd_stencil_ms_per_step_10k: float
    cfd_timesteps_assumed: int
    benchmarks: list[BenchmarkPoint]

    def to_dict(self) -> dict:
        return asdict(self)


def select_device(prefer: str | None = None) -> torch.device:
    """Select the fastest available PyTorch device (CUDA -> Apple MPS -> CPU)."""
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if prefer == "cpu":
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def batched_pinn_inference(
    model: TurbinePINN,
    coords_np: np.ndarray,
    batch_size: int = 65536,
    device: torch.device | None = None,
) -> np.ndarray:
    """Evaluate TurbinePINN in bounded-memory batches on CPU, CUDA, or Apple MPS."""
    target_device = device if device is not None else select_device()
    model_on_dev = model.to(target_device)
    model_on_dev.eval()

    n_total = len(coords_np)
    outputs = np.empty(n_total, dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            batch = torch.from_numpy(coords_np[start:end]).to(target_device)
            preds = model_on_dev(batch).squeeze(-1)
            outputs[start:end] = preds.detach().cpu().numpy()

    _sync_device(target_device)
    return outputs


def _measure_pinn_ms(
    model: TurbinePINN,
    coords_np: np.ndarray,
    device: torch.device,
    batch_size: int = 65536,
) -> float:
    """Measure wall-clock batched forward pass latency (after a short warm-up)."""
    model_dev = model.to(device)
    model_dev.eval()
    warm = torch.from_numpy(coords_np[: min(512, len(coords_np))]).to(device)
    with torch.inference_mode():
        _ = model_dev(warm)
    _sync_device(device)

    t0 = time.perf_counter()
    _ = batched_pinn_inference(model_dev, coords_np, batch_size=batch_size, device=device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms, 2)


def _measure_3d_cfd_step_ms(grid_shape: tuple[int, int, int] = (25, 20, 20)) -> float:
    """Measure one explicit 7-point 3D finite-difference heat stencil step on 10,000 cells."""
    u = np.random.default_rng(42).random(grid_shape, dtype=np.float32)
    alpha_dt_dx2 = np.float32(0.05)

    # Warm up NumPy buffers
    _ = u[1:-1, 1:-1, 1:-1] + alpha_dt_dx2 * (
        u[2:, 1:-1, 1:-1] + u[:-2, 1:-1, 1:-1] - 2.0 * u[1:-1, 1:-1, 1:-1]
    )

    t0 = time.perf_counter()
    lap = (
        u[2:, 1:-1, 1:-1]
        + u[:-2, 1:-1, 1:-1]
        + u[1:-1, 2:, 1:-1]
        + u[1:-1, :-2, 1:-1]
        + u[1:-1, 1:-1, 2:]
        + u[1:-1, 1:-1, :-2]
        - 6.0 * u[1:-1, 1:-1, 1:-1]
    )
    _ = u[1:-1, 1:-1, 1:-1] + alpha_dt_dx2 * lap
    return round((time.perf_counter() - t0) * 1000.0, 4)


def run_acceleration_benchmark(
    model: TurbinePINN,
    point_counts: tuple[int, ...] = (10_000, 100_000, 500_000, 1_000_000),
    cfd_timesteps: int = 500,
    seed: int = 42,
) -> AccelerationReport:
    """Benchmark PINN CPU vs GPU/MPS throughput and compare against iterative 3D CFD."""
    accel_device = select_device()
    cpu_device = torch.device("cpu")
    has_accel = accel_device.type != "cpu"

    cfd_step_10k_ms = max(_measure_3d_cfd_step_ms((25, 20, 20)), 0.01)
    max_pts = max(point_counts)
    base_coords = sample_blade_interior_points(min(max_pts, 100_000), seed=seed)

    results: list[BenchmarkPoint] = []
    for n_pts in point_counts:
        # Tile sampled coordinates to evaluate up to 1M collocation points cleanly
        repeats = (n_pts + len(base_coords) - 1) // len(base_coords)
        coords = np.tile(base_coords, (repeats, 1))[:n_pts]

        cpu_ms = _measure_pinn_ms(model, coords, cpu_device)
        accel_ms = _measure_pinn_ms(model, coords, accel_device) if has_accel else cpu_ms

        # Move model back to CPU so cached server state remains device-neutral
        model.to(cpu_device)

        cfd_est_ms = round(cfd_step_10k_ms * (n_pts / 10_000.0) * cfd_timesteps, 2)
        best_pinn_ms = max(min(cpu_ms, accel_ms), 0.05)
        speedup = round(cfd_est_ms / best_pinn_ms, 1)
        throughput = round(n_pts / (best_pinn_ms / 1000.0), 0)

        results.append(
            BenchmarkPoint(
                n_points=n_pts,
                pinn_cpu_ms=cpu_ms,
                pinn_accel_ms=accel_ms,
                cfd_estimated_ms=cfd_est_ms,
                speedup_vs_cfd=speedup,
                throughput_pts_per_sec=throughput,
            )
        )

    return AccelerationReport(
        accelerator_name=accel_device.type.upper(),
        accelerator_available=has_accel,
        cfd_stencil_ms_per_step_10k=cfd_step_10k_ms,
        cfd_timesteps_assumed=cfd_timesteps,
        benchmarks=results,
    )
