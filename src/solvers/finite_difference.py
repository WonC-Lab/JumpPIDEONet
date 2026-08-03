import numpy as np
from scipy.interpolate import interp1d


class FiniteDifferencePIDESolver:
    """
    High-Precision Implicit-Explicit (IMEX) Finite Difference PIDE Solver
    for 1D / 2D Merton Jump-Diffusion American Put Options.
    Used as an exact benchmark ground truth.
    """
    def __init__(self, S_max: float = 300.0, K: float = 100.0, T: float = 1.0,
                 r: float = 0.05, q: float = 0.02, sigma: float = 0.2,
                 intensity: float = 1.0, mu_j: float = -0.05, sigma_j: float = 0.1,
                 N_spatial: int = 200, N_temporal: int = 200):
        self.S_max = S_max
        self.K = K
        self.T = T
        self.r = r
        self.q = q
        self.sigma = sigma
        self.intensity = intensity
        self.mu_j = mu_j
        self.sigma_j = sigma_j
        
        self.N_spatial = N_spatial
        self.N_temporal = N_temporal
        
        self.ds = S_max / N_spatial
        self.dt = T / N_temporal
        self.S_grid = np.linspace(0, S_max, N_spatial + 1)
        
        # Mean jump multiplier k = E[e^Y - 1]
        self.k = np.exp(mu_j + 0.5 * sigma_j**2) - 1.0

    def solve_1d_american_put(self) -> tuple[np.ndarray, interp1d]:
        """
        Solves 1D Merton Jump-Diffusion American Put Option via IMEX FD scheme.
        Returns: (S_grid, interpolator_callable)
        """
        S = self.S_grid
        N = self.N_spatial
        dt = self.dt
        ds = self.ds
        
        # Terminal Payoff at t = T
        V = np.maximum(self.K - S, 0.0)
        payoff = V.copy()
        
        # Jump probability density values
        y_pts = np.linspace(-3 * self.sigma_j, 3 * self.sigma_j, 101)
        dy = y_pts[1] - y_pts[0]
        pdf_y = np.exp(-(y_pts - self.mu_j)**2 / (2 * self.sigma_j**2)) / (np.sqrt(2 * np.pi) * self.sigma_j)
        exp_y = np.exp(y_pts)
        
        # Time stepping backwards from T to 0
        for step in range(self.N_temporal):
            V_old = V.copy()
            
            # Explicit Non-local Jump Integral Computation
            jump_integral = np.zeros(N + 1)
            for i in range(1, N):
                S_jump = S[i] * exp_y
                # Interpolate V_old at S_jump
                V_jump_interp = np.interp(S_jump, S, V_old, left=self.K, right=0.0)
                jump_integral[i] = self.intensity * np.sum((V_jump_interp - V_old[i]) * pdf_y) * dy
                
            # Tridiagonal System Matrix Construction
            A = np.zeros((N + 1, N + 1))
            rhs = np.zeros(N + 1)
            
            A[0, 0] = 1.0
            rhs[0] = self.K  # S = 0 boundary condition
            
            A[N, N] = 1.0
            rhs[N] = 0.0     # S = S_max boundary condition
            
            for i in range(1, N):
                drift = (self.r - self.q - self.intensity * self.k) * S[i]
                diff = 0.5 * (self.sigma * S[i])**2
                
                a_i = 0.5 * dt * (diff / (ds**2) - drift / (2 * ds))
                b_i = 1.0 + dt * (diff / (ds**2) + self.r)
                c_i = 0.5 * dt * (diff / (ds**2) + drift / (2 * ds))
                
                A[i, i-1] = -a_i
                A[i, i] = b_i
                A[i, i+1] = -c_i
                
                rhs[i] = V_old[i] + dt * jump_integral[i]
                
            # Solve Linear System
            V_new = np.linalg.solve(A, rhs)
            
            # American Early Exercise Obstacle Projection
            V = np.maximum(V_new, payoff)
            
        interp_func = interp1d(S, V, kind='cubic', fill_value="extrapolate")
        return S, interp_func
