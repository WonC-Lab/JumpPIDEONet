import torch
import torch.nn as nn
import torch.nn.functional as F
from ..operators.obstacle_proj import DifferentiableObstacleLayer


class StandardMLPPIDENetwork(nn.Module):
    """
    Standard Unconstrained MLP / PINN PIDE Baseline Model.
    Does not enforce S_N asset permutation equivariance.
    """
    def __init__(self, num_assets: int, strike: float = 100.0, hidden_dim: int = 128,
                 num_layers: int = 4, option_type: str = "basket_put"):
        super().__init__()
        self.num_assets = num_assets
        self.strike = strike
        
        in_dim = num_assets + 1  # [S_1, ..., S_N, t]
        layers = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, 1))
        
        self.net = nn.Sequential(*layers)
        self.obstacle_layer = DifferentiableObstacleLayer(strike=strike, option_type=option_type)

    def forward(self, t: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        x = torch.cat([S / self.strike, t], dim=-1)
        u_raw = self.net(x)
        return self.obstacle_layer(u_raw, S)
