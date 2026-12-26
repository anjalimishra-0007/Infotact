"""Week 1: PyTorch PINN architecture mapping (x, y, z, t) -> temperature T in Kelvin."""

import torch
import torch.nn as nn
from backend.physics.heat_equation import ThermalConfig


class TurbinePINN(nn.Module):
    """Smooth Tanh MLP predicting turbine blade thermal fields T(x, y, z, t).

    Uses Tanh activations so second-order spatial derivatives remain smooth and
    well-conditioned for PyTorch autograd PDE residuals.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 4,
        cfg: ThermalConfig = ThermalConfig(),
    ) -> None:
        super().__init__()
        self.cfg = cfg

        layers: list[nn.Module] = [nn.Linear(4, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_normalized(self, coords: torch.Tensor) -> torch.Tensor:
        """Predict dimensionless temperature theta(x, y, z, t) centered near [0, 1]."""
        # Shift z and t to [-1, 1] for balanced Tanh activation range
        x = coords[:, 0:1] / 0.35
        y = coords[:, 1:2] / 0.20
        z = (coords[:, 2:3] - 0.5) * 2.0
        t = (coords[:, 3:4] - 0.5) * 2.0
        scaled_inputs = torch.cat([x, y, z, t], dim=-1)
        return self.net(scaled_inputs)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Predict physical temperature T(x, y, z, t) in Kelvin."""
        theta = self.forward_normalized(coords)
        return self.cfg.t_ambient + self.cfg.delta_t_scale * theta
