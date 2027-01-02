"""Week 2: DeepXDE (PyTorch backend) solver integration for the 3D heat equation."""

import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import deepxde as dde
import numpy as np
import torch
from backend.physics.heat_equation import ThermalConfig, reference_temperature_np

# DeepXDE sets PyTorch's global default device to GPU/MPS on import; keep CPU default for callers
torch.set_default_device("cpu")


def build_deepxde_heat_model(
    cfg: ThermalConfig = ThermalConfig(),
    num_domain: int = 1200,
    num_boundary: int = 240,
    num_initial: int = 160,
) -> tuple[dde.Model, dde.data.TimePDE]:
    """Construct a DeepXDE TimePDE model for the 3D turbine heat equation.

    Returns both the compiled DeepXDE Model and TimePDE data object for training or inspection.
    """
    spatial_domain = dde.geometry.Cuboid([-0.3, -0.15, 0.0], [0.3, 0.15, 1.0])
    time_domain = dde.geometry.TimeDomain(cfg.t_min, cfg.t_max)
    geomtime = dde.geometry.GeometryXTime(spatial_domain, time_domain)

    def pde(x, theta):
        dt = dde.grad.jacobian(theta, x, i=0, j=3)
        dxx = dde.grad.hessian(theta, x, i=0, j=0)
        dyy = dde.grad.hessian(theta, x, i=1, j=1)
        dzz = dde.grad.hessian(theta, x, i=2, j=2)
        return dt - cfg.alpha * (dxx + dyy + dzz)

    def normalized_ref(x_arr: np.ndarray) -> np.ndarray:
        t_kelvin = reference_temperature_np(
            x_arr[:, 0:1], x_arr[:, 1:2], x_arr[:, 2:3], x_arr[:, 3:4], cfg
        )
        return (t_kelvin - cfg.t_ambient) / cfg.delta_t_scale

    bc = dde.icbc.DirichletBC(geomtime, normalized_ref, lambda _, on_boundary: on_boundary)
    ic = dde.icbc.IC(geomtime, normalized_ref, lambda _, on_initial: on_initial)

    data = dde.data.TimePDE(
        geomtime,
        pde,
        [bc, ic],
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_initial=num_initial,
    )
    net = dde.nn.FNN([4, 48, 48, 48, 1], "tanh", "Glorot normal")
    model = dde.Model(data, net)
    model.compile("adam", lr=1e-3)
    return model, data


def run_deepxde_smoke_train(epochs: int = 50) -> dict[str, float]:
    """Run a brief DeepXDE training check and return final train loss metrics."""
    model, _ = build_deepxde_heat_model(num_domain=256, num_boundary=64, num_initial=64)
    losshistory, _ = model.train(iterations=epochs, display_every=epochs)
    last_train = [float(v) for v in losshistory.loss_train[-1]]
    return {
        "epochs": float(epochs),
        "pde_loss": last_train[0],
        "bc_loss": last_train[1],
        "ic_loss": last_train[2],
        "total_loss": float(sum(last_train)),
    }
