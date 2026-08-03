import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableObstacleLayer(nn.Module):
    """
    Enforces the American Option Free Boundary Obstacle Condition:
    V(t, S) >= h(S)
    
    Where h(S) is the intrinsic payoff function (e.g., Arithmetic Basket Put / Min Put).
    Uses a smooth, strictly positive differentiable projection:
    V(t, S) = h(S) + Softplus_beta( u_theta(t, S) - h(S) )
    
    Guarantees strict compliance with V(t, S) >= h(S) with clean gradient flow across
    the free boundary optimal stopping surface.
    """
    def __init__(self, strike: float = 100.0, option_type: str = "basket_put", beta: float = 20.0):
        super().__init__()
        self.strike = strike
        self.option_type = option_type
        self.beta = beta

    def payoff(self, S: torch.Tensor) -> torch.Tensor:
        """
        Computes the intrinsic payoff h(S).
        S shape: [B, N] -> Payoff shape: [B, 1]
        """
        if self.option_type == "basket_put":
            # Arithmetic average put payoff: max(K - 1/N sum(S_i), 0)
            avg_S = torch.mean(S, dim=-1, keepdim=True)
            return F.relu(self.strike - avg_S)
        elif self.option_type == "min_put":
            # Min asset put payoff: max(K - min_i(S_i), 0)
            min_S, _ = torch.min(S, dim=-1, keepdim=True)
            return F.relu(self.strike - min_S)
        elif self.option_type == "max_call":
            # Max asset call payoff: max(max_i(S_i) - K, 0)
            max_S, _ = torch.max(S, dim=-1, keepdim=True)
            return F.relu(max_S - self.strike)
        else:
            raise ValueError(f"Unsupported option_type: {self.option_type}")

    def forward(self, raw_unconstrained_net_output: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """
        Projects unconstrained neural network predictions onto the feasible safe set V >= h(S).
        
        Args:
            raw_unconstrained_net_output: u_theta(t, S) shape [B, 1]
            S: Asset price tensor [B, N]
            
        Returns:
            Feasible option value V(t, S) shape [B, 1]
        """
        h_S = self.payoff(S)  # [B, 1]
        
        # Smooth obstacle projection: V = h(S) + Softplus(u_theta - h(S))
        excess = raw_unconstrained_net_output - h_S
        smooth_continuation = F.softplus(excess, beta=self.beta)
        
        V_projected = h_S + smooth_continuation
        return V_projected


def compute_kkt_complementarity_loss(pide_residual: torch.Tensor, 
                                      V: torch.Tensor, 
                                      payoff: torch.Tensor) -> torch.Tensor:
    """
    Computes KKT Complementarity Loss for the Free Boundary Obstacle Problem:
    L_KKT = || (-dV/dt - L_PIDE V) * (V - h(S)) ||^2
    
    Guarantees that when V > h(S) (continuation region), -dV/dt - L_PIDE V = 0,
    and when V = h(S) (exercise region), -dV/dt - L_PIDE V >= 0.
    """
    obstacle_gap = torch.clamp(V - payoff, min=0.0)
    pide_positive = torch.clamp(pide_residual, min=0.0)
    
    # Complementarity constraint product
    complementarity_prod = pide_residual * obstacle_gap
    loss_kkt = torch.mean(complementarity_prod ** 2) + torch.mean(torch.clamp(-pide_residual, min=0.0) ** 2)
    return loss_kkt
