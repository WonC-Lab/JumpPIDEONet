import torch
import torch.nn as nn
import numpy as np


class NonLocalJumpIntegralOperator(nn.Module):
    r"""
    High-Dimensional Non-Local Jump Integral Operator for Merton Jump-Diffusion PIDE:
    
    I[V](t, S) = \lambda \int_{R^N} [ V(t, S \circ e^y) - V(t, S) ] f_Y(y) dy
    
    Where y ~ N(\mu_J, \Sigma_J), and \lambda is the Poisson jump intensity.
    Supports batched Monte Carlo integration with Quasi-Random / Reparameterized sampling.
    """
    def __init__(self, num_assets: int, intensity: float = 1.0, 
                 mu_jump: float = -0.05, sigma_jump: float = 0.1,
                 num_samples: int = 512):
        super().__init__()
        self.num_assets = num_assets
        self.intensity = intensity
        self.num_samples = num_samples
        
        # Register jump distribution parameters
        self.register_buffer("mu_j", torch.full((num_assets,), mu_jump, dtype=torch.float32))
        self.register_buffer("sigma_j", torch.full((num_assets,), sigma_jump, dtype=torch.float32))
        
        # Mean jump multiplier k_i = E[e^{Y_i} - 1] = exp(\mu_j + 0.5 * \sigma_j^2) - 1
        k_val = torch.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1.0
        self.register_buffer("k_jump", k_val)

    def sample_jump_multipliers(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Samples jump multipliers e^Y where Y ~ N(mu_j, sigma_j^2 I).
        Returns shape: [batch_size, num_samples, num_assets]
        """
        eps = torch.randn(batch_size, self.num_samples, self.num_assets, device=device)
        mu = self.mu_j.to(device).unsqueeze(0).unsqueeze(0)
        sigma = self.sigma_j.to(device).unsqueeze(0).unsqueeze(0)
        y = mu + sigma * eps
        return torch.exp(y)

    def forward(self, option_net: nn.Module, t: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """
        Computes the non-local jump integral I[V](t, S).
        
        Args:
            option_net: Callable Option Value Network V(t, S) -> [B, 1]
            t: Time tensor [B, 1]
            S: Asset price tensor [B, N]
            
        Returns:
            Jump integral evaluation tensor [B, 1]
        """
        B, N = S.shape
        device = S.device
        
        # Current option value V(t, S) -> shape [B, 1]
        V_current = option_net(t, S)
        
        # Sample jump multipliers: [B, K, N]
        exp_y = self.sample_jump_multipliers(B, device)
        
        # Expanded asset prices after jump: S_jump = S * e^Y -> [B, K, N]
        S_jump = S.unsqueeze(1) * exp_y  # broadcast
        
        # Reshape for option_net evaluation: [B * K, N] and [B * K, 1]
        S_jump_flat = S_jump.reshape(B * self.num_samples, N)
        t_flat = t.repeat_interleave(self.num_samples, dim=0)
        
        V_jump_flat = option_net(t_flat, S_jump_flat)
        V_jump = V_jump_flat.reshape(B, self.num_samples, 1)
        
        # Monte Carlo expectation over K samples: E[V(t, S * e^Y) - V(t, S)]
        jump_diff = V_jump - V_current.unsqueeze(1)  # [B, K, 1]
        integral_val = self.intensity * torch.mean(jump_diff, dim=1)  # [B, 1]
        
        return integral_val
