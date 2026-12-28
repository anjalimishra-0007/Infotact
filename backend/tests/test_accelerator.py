"""Unit tests for Week 4 GPU/MPS hardware acceleration and PINN vs CFD benchmarking."""

import numpy as np
import torch

from backend.physics.collocation import sample_blade_interior_points
from backend.pinn.accelerator import (
    batched_pinn_inference,
    run_acceleration_benchmark,
    select_device,
)
from backend.pinn.model import TurbinePINN


def test_batched_inference_matches_across_cpu_and_accelerator():
    model = TurbinePINN()
    coords = sample_blade_interior_points(n_points=4096, seed=7)

    cpu_preds = batched_pinn_inference(
        model, coords, batch_size=1024, device=torch.device("cpu")
    )
    accel_dev = select_device()
    accel_preds = batched_pinn_inference(model, coords, batch_size=1024, device=accel_dev)

    assert cpu_preds.shape == (4096,)
    assert accel_preds.shape == (4096,)
    assert np.allclose(cpu_preds, accel_preds, atol=1e-2)


def test_acceleration_benchmark_reports_speedup():
    model = TurbinePINN()
    report = run_acceleration_benchmark(model, point_counts=(5_000, 25_000), cfd_timesteps=200)
    assert len(report.benchmarks) == 2
    for row in report.benchmarks:
        assert row.pinn_cpu_ms > 0.0
        assert row.pinn_accel_ms > 0.0
        assert row.cfd_estimated_ms > 0.0
        assert row.throughput_pts_per_sec > 0.0
