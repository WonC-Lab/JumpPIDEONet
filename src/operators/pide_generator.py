import torch
import torch.nn as nn
from .jump_integral import NonLocalJumpIntegralOperator


class PIDEInfinitesimalGenerator(nn.Module):
    """
    Computes the full PIDE Infinitesimal Differential Operator L_PIDE[V](t, S)
    using automatic differentiation for spatial & temporal derivatives, combined
    with the non-local jump integral operator.
    """
    def __init__(self, num_assets: int, r: float = 0.05, dividend_yield: float = 0.02,
                 volatilities: torch.Tensor = None, corr_matrix: torch.Tensor = None,
                 jump_operator: NonLocalJumpIntegralOperator = None):
        super().__init__()
        self.num_assets = num_assets
        self.r = r
        self.q = dividend_yield
        
        if volatilities is None:
            volatilities = torch.full((num_assets,), 0.2, dtype=torch.float32)
        if corr_matrix is None:
            corr_matrix = 0.3 * torch.ones((num_assets, num_assets), dtype=torch.float32)
            corr_matrix.fill_diagonal_(1.0)
            
        self.register_buffer("sigmas", volatilities)
        self.register_buffer("corr", corr_matrix)
        
        # Covariance matrix \Sigma_ij = \sigma_i \sigma_j \rho_ij
        cov = torch.outer(self.sigmas, self.sigmas) * self.corr
        self.register_buffer("cov_matrix", cov)
        
        self.jump_op = jump_operator if jump_operator is not None else NonLocalJumpIntegralOperator(num_assets)

    def forward(self, option_net: nn.Module, t: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """
        Computes -dV/dt - L_PIDE V(t, S).
        
        Args:
            option_net: Callable V(t, S) -> [B, 1]
            t: Time tensor [B, 1], requires_grad=True
            S: Asset prices tensor [B, N], requires_grad=True
            
        Returns:
            PIDE residual tensor [B, 1]
        """
        if not t.requires_grad:
            t = t.clone().detach().requires_grad_(True)
        if not S.requires_grad:
            S = S.clone().detach().requires_grad_(True)
            
        V = option_net(t, S)  # [B, 1]
        
        # 1. Temporal derivative dV/dt
        dV_dt = torch.autograd.grad(
            V.sum(), t, create_graph=True, retain_graph=True
        )[0]  # [B, 1]
        
        # 2. First spatial derivatives (Delta) dV/dS
        grad_V = torch.autograd.grad(
            V.sum(), S, create_graph=True, retain_graph=True
        )[0]  # [B, N]
        
        # Drift term: (r - q_i - \lambda k_i) S_i
        drift_coef = (self.r - self.q - self.jump_op.intensity * self.jump_op.k_jump.to(S.device)).unsqueeze(0)
        drift = drift_coef * S  # [B, N]
        drift_term = torch.sum(drift * grad_V, dim=1, keepdim=True)  # [B, 1]
        
        # 3. Second spatial derivatives (Gamma) d^2V / dS_i dS_j
        diff_term = torch.zeros_like(V)
        for i in range(self.num_assets):
            grad_V_i = grad_V[:, i]
            grad_2_i = torch.autograd.grad(
                grad_V_i.sum(), S, create_graph=True, retain_graph=True
            )[0]  # [B, N]
            
            for j in range(self.num_assets):
                cov_ij = self.cov_matrix[i, j].to(S.device)
                diff_term += 0.5 * cov_ij * S[:, i:i+1] * S[:, j:j+1] * grad_2_i[:, j:j+1]
                
        # 4. Discount term -r V
        discount_term = -self.r * V
        
        # 5. Non-local jump integral I[V]
        jump_term = self.jump_op(option_net, t, S)
        
        # Total Black-Scholes-Merton PIDE operator: L_PIDE[V]
        L_pide_V = diff_term + drift_term + discount_term + jump_term
        
        # Time-dependent PIDE residual: -dV/dt - L_PIDE[V]
        pide_residual = -dV_dt - L_pide_V
        return pide_residual
