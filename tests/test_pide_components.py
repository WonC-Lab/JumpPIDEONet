import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import unittest
import torch
import numpy as np

from src.operators import NonLocalJumpIntegralOperator, PIDEInfinitesimalGenerator, DifferentiableObstacleLayer
from src.models import EquivariantPIDENetwork, StandardMLPPIDENetwork
from src.solvers import PIDESolverTrainer, FiniteDifferencePIDESolver


class TestJumpPIDEONetComponents(unittest.TestCase):
    def setUp(self):
        self.num_assets = 5
        self.strike = 100.0
        self.batch_size = 16
        
        self.t = torch.rand(self.batch_size, 1) * 0.8
        self.S = torch.rand(self.batch_size, self.num_assets) * 60.0 + 70.0  # prices in [70, 130]

    def test_obstacle_layer(self):
        """Verify V(t, S) >= h(S) strictly for obstacle layer."""
        obstacle = DifferentiableObstacleLayer(strike=self.strike, option_type="basket_put")
        raw_u = torch.randn(self.batch_size, 1) * 20.0
        payoff = obstacle.payoff(self.S)
        
        V_projected = obstacle(raw_u, self.S)
        
        # V(t, S) must be >= payoff everywhere
        self.assertTrue(torch.all(V_projected >= payoff))
        print("[PASS] Test Obstacle Layer Compliance Passed.")

    def test_s_n_equivariance(self):
        """Verify S_N Permutation Equivariance: V(t, P * S) == V(t, S)."""
        model = EquivariantPIDENetwork(num_assets=self.num_assets, strike=self.strike, hidden_dim=32)
        model.eval()
        
        with torch.no_grad():
            V_original = model(self.t, self.S)
            
            # Permute asset columns (e.g. swap column 0 and column 2)
            perm_indices = torch.tensor([2, 1, 0, 3, 4])
            S_permuted = self.S[:, perm_indices]
            
            V_permuted = model(self.t, S_permuted)
            
            max_diff = torch.max(torch.abs(V_original - V_permuted)).item()
            self.assertLess(max_diff, 1e-5, f"Equivariance violation max diff: {max_diff}")
            print(f"[PASS] Test S_N Permutation Invariance Passed (Max Diff: {max_diff:.8f}).")

    def test_jump_integral_operator(self):
        """Verify Non-Local Jump Integral operator forward pass."""
        jump_op = NonLocalJumpIntegralOperator(num_assets=self.num_assets, num_samples=64)
        model = EquivariantPIDENetwork(num_assets=self.num_assets, strike=self.strike, hidden_dim=32)
        
        integral_val = jump_op(model, self.t, self.S)
        self.assertEqual(integral_val.shape, (self.batch_size, 1))
        print("[PASS] Test Non-Local Jump Integral Operator Forward Pass Passed.")

    def test_pide_generator(self):
        """Verify full PIDE Infinitesimal Generator residual computation."""
        jump_op = NonLocalJumpIntegralOperator(num_assets=self.num_assets, num_samples=32)
        generator = PIDEInfinitesimalGenerator(num_assets=self.num_assets, jump_operator=jump_op)
        model = EquivariantPIDENetwork(num_assets=self.num_assets, strike=self.strike, hidden_dim=32)
        
        pide_res = generator(model, self.t, self.S)
        self.assertEqual(pide_res.shape, (self.batch_size, 1))
        print("[PASS] Test PIDE Infinitesimal Generator Residual Calculation Passed.")

    def test_finite_difference_benchmark(self):
        """Verify 1D IMEX Finite Difference PIDE Solver."""
        fd_solver = FiniteDifferencePIDESolver(N_spatial=50, N_temporal=50)
        S_grid, interp_func = fd_solver.solve_1d_american_put()
        
        val_at_strike = float(interp_func(100.0))
        val_at_deep_itm = float(interp_func(50.0))
        
        # Deep ITM American put at S=50, K=100 must be >= 50.0
        self.assertGreaterEqual(val_at_deep_itm, 50.0)
        self.assertGreater(val_at_strike, 0.0)
        print(f"[PASS] Test 1D Finite Difference Benchmark Passed (V(K=100)={val_at_strike:.4f}, V(S=50)={val_at_deep_itm:.4f}).")

    def test_pide_solver_trainer_step(self):
        """Verify single optimization step of PIDESolverTrainer."""
        jump_op = NonLocalJumpIntegralOperator(num_assets=self.num_assets, num_samples=32)
        generator = PIDEInfinitesimalGenerator(num_assets=self.num_assets, jump_operator=jump_op)
        model = EquivariantPIDENetwork(num_assets=self.num_assets, strike=self.strike, hidden_dim=32)
        
        trainer = PIDESolverTrainer(model=model, generator=generator)
        metrics = trainer.train_step(batch_size=16)
        
        self.assertIn("total_loss", metrics)
        self.assertGreater(metrics["total_loss"], 0.0)
        print(f"[PASS] Test PIDE Solver Trainer Step Passed (Total Loss: {metrics['total_loss']:.6f}).")


if __name__ == "__main__":
    unittest.main()
