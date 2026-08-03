import torch
import torch.nn as nn
import torch.nn.functional as F
from ..operators.obstacle_proj import DifferentiableObstacleLayer


class EquivariantAssetBlock(nn.Module):
    """
    S_N Permutation Equivariant Layer for Multi-Asset Features.
    
    Transforms per-asset feature vectors X in R^{B, N, d_in} -> R^{B, N, d_out} via:
    Y_i = W_self * X_i + W_mean * (1/N sum_j X_j) + b
    
    Guarantees permutation equivariance: Y(P * X) = P * Y(X) for any P in S_N.
    """
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.w_self = nn.Linear(in_features, out_features, bias=False)
        self.w_mean = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: [B, N, d_in]
        returns: [B, N, d_out]
        """
        x_self = self.w_self(x)
        x_mean = self.w_mean(torch.mean(x, dim=1, keepdim=True))
        return x_self + x_mean + self.bias


class EquivariantPIDENetwork(nn.Module):
    """
    S_N Permutation-Equivariant PIDE Option Pricing Neural Network with
    Integrated Free Boundary Obstacle Layer.
    
    Given time t in [0, T] and asset price vector S in R_+^N, outputs option value V(t, S) in R_+.
    Satisfies V(t, P * S) = V(t, S) for any permutation matrix P in S_N.
    """
    def __init__(self, num_assets: int, strike: float = 100.0, hidden_dim: int = 64,
                 num_layers: int = 3, option_type: str = "basket_put"):
        super().__init__()
        self.num_assets = num_assets
        self.strike = strike
        
        # Per-asset input feature: [S_i / K, t / T]
        self.input_embed = nn.Linear(2, hidden_dim)
        
        self.eq_blocks = nn.ModuleList([
            EquivariantAssetBlock(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        
        # Invariant Pooling & Value Head
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Differentiable Free Boundary Obstacle Layer
        self.obstacle_layer = DifferentiableObstacleLayer(strike=strike, option_type=option_type)

    def forward_unconstrained(self, t: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """
        Computes raw unconstrained output u_theta(t, S).
        t shape: [B, 1]
        S shape: [B, N]
        """
        B, N = S.shape
        t_normalized = t / 1.0  # normalize T=1.0
        S_normalized = S / self.strike
        
        # Expand time dimension per asset: [B, N, 2]
        t_expanded = t_normalized.unsqueeze(1).repeat(1, N, 1)
        S_expanded = S_normalized.unsqueeze(-1)
        x = torch.cat([S_expanded, t_expanded], dim=-1)  # [B, N, 2]
        
        # Input Embedding
        h = F.silu(self.input_embed(x))  # [B, N, hidden_dim]
        
        # Pass through Equivariant Layers
        for block in self.eq_blocks:
            h = F.silu(block(h)) + h  # Residual equivariant connection
            
        # Invariant Mean Pooling across asset dimension: [B, hidden_dim]
        h_pool = torch.mean(h, dim=1)
        
        # Raw value prediction
        u_raw = self.value_head(h_pool)  # [B, 1]
        return u_raw

    def forward(self, t: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """
        Computes obstacle-projected option value V(t, S) >= h(S).
        """
        u_raw = self.forward_unconstrained(t, S)
        V_safe = self.obstacle_layer(u_raw, S)
        return V_safe
