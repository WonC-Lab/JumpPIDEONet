import torch
import torch.nn as nn
from .jump_integral import NonLocalJumpIntegralOperator


class PIDEInfinitesimalGenerator(nn.Module):
    """
    Computes the full PIDE Infinitesimal Differential Operator L_PIDE[V](t, S)
    using automatic differentiation for spatial & temporal derivatives, combined
    with the non-local jump integral operator.

    Diffusion term uses the row-by-row second-derivative method (correct):
        diff_term = 0.5 * sum_{i,j} Cov_{ij} * S_i * S_j * d^2V/dS_i dS_j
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

        # Covariance matrix Sigma_ij = sigma_i * sigma_j * rho_ij
        cov = torch.outer(self.sigmas, self.sigmas) * self.corr
        self.register_buffer("cov_matrix", cov)

        self.jump_op = (jump_operator if jump_operator is not None
                        else NonLocalJumpIntegralOperator(num_assets))

    def forward(self, option_net: nn.Module, t: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """
        Computes -dV/dt - L_PIDE V(t, S).
        """
        if not t.requires_grad:
            t = t.clone().detach().requires_grad_(True)
        if not S.requires_grad:
            S = S.clone().detach().requires_grad_(True)

        V = option_net(t, S)  # [B, 1]

        create_graph = torch.is_grad_enabled()

        # 1. Temporal derivative dV/dt  [B, 1]
        dV_dt_grad = torch.autograd.grad(
            V.sum(), t, create_graph=create_graph, retain_graph=True, allow_unused=True
        )[0]
        dV_dt = dV_dt_grad if dV_dt_grad is not None else torch.zeros_like(t)

        # 2. First-order spatial gradient delta = dV/dS  [B, N]
        grad_V = torch.autograd.grad(
            V.sum(), S, create_graph=create_graph, retain_graph=True, allow_unused=True
        )[0]
        if grad_V is None:
            grad_V = torch.zeros_like(S)

        # 3. Drift term: sum_i (r - q - lambda*k_i) * S_i * dV/dS_i  [B, 1]
        drift_coef = (self.r - self.q
                      - self.jump_op.intensity * self.jump_op.k_jump.to(S.device)
                      ).unsqueeze(0)                                    # [1, N]
        drift_term = (drift_coef * S * grad_V).sum(dim=1, keepdim=True)

        # 4. Diffusion term
        Cov = self.cov_matrix.to(S.device)     # [N, N]
        S_d = S.detach()                        # [B, N]

        diff_term = torch.zeros_like(V)
        for i in range(self.num_assets):
            grad2_i_grad = torch.autograd.grad(
                grad_V[:, i].sum(), S, create_graph=create_graph, retain_graph=True, allow_unused=True
            )[0]
            if grad2_i_grad is not None:
                cov_row_i = Cov[i].unsqueeze(0) * S_d
                diff_term = diff_term + 0.5 * S_d[:, i:i+1] * (cov_row_i * grad2_i_grad).sum(
                    dim=1, keepdim=True
                )

        # 5. Discount term -r V
        discount_term = -self.r * V

        # 6. Non-local jump integral I[V]
        jump_term = self.jump_op(option_net, t, S)

        # Total PIDE operator: L_PIDE[V] = diff + drift + discount + jump
        L_pide_V = diff_term + drift_term + discount_term + jump_term

        # PIDE residual: -dV/dt - L_PIDE[V]
        pide_residual = -dV_dt - L_pide_V
        return pide_residual
