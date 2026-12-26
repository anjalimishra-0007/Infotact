"""Unit tests for Week 2 PINN loss computation and DeepXDE PyTorch integration."""

import torch

from backend.physics.collocation import generate_collocation_dataset
from backend.pinn.deepxde_engine import run_deepxde_smoke_train
from backend.pinn.loss import PhysicsInformedLoss
from backend.pinn.model import TurbinePINN


def test_physics_informed_loss_backpropagates():
    ds = generate_collocation_dataset(
        n_interior=120, n_boundary=40, n_initial=40, n_sensors=12, seed=11
    )
    model = TurbinePINN(hidden_dim=32, num_layers=3)
    loss_fn = PhysicsInformedLoss()

    breakdown = loss_fn(
        model,
        torch.tensor(ds.interior_coords),
        torch.tensor(ds.boundary_coords),
        torch.tensor(ds.boundary_temps),
        torch.tensor(ds.initial_coords),
        torch.tensor(ds.initial_temps),
        torch.tensor(ds.sensor_coords),
        torch.tensor(ds.sensor_temps),
    )
    assert breakdown.total.item() > 0.0
    breakdown.total.backward()
    has_grads = any(p.grad is not None and torch.any(p.grad != 0) for p in model.parameters())
    assert has_grads


def test_deepxde_smoke_train_runs_with_pytorch():
    metrics = run_deepxde_smoke_train(epochs=20)
    assert metrics["epochs"] == 20.0
    assert metrics["total_loss"] >= 0.0
    assert metrics["pde_loss"] >= 0.0
