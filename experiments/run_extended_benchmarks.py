import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import torch
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from src.operators import NonLocalJumpIntegralOperator, PIDEInfinitesimalGenerator
from src.models import EquivariantPIDENetwork, StandardMLPPIDENetwork
from src.solvers import PIDESolverTrainer


def run_parameter_sensitivity(num_seeds: int = 5):
    print("=" * 80)
    print("        JumpPIDEONet: Parameter Sensitivity & Robustness Tests")
    print("=" * 80)
    
    device = torch.device("cpu")
    N = 20
    strike = 100.0
    
    lambdas = [0.2, 1.0]
    sigmas = [0.10, 0.30]
    
    sensitivity_results = []
    
    for lam in lambdas:
        for sig in sigmas:
            print(f"\n>>> Running Sensitivity for Jump Intensity λ={lam}, Volatility σ={sig} <<<")
            eq_mses, mlp_mses = [], []
            eq_vals, mlp_vals = [], []
            
            for seed in range(num_seeds):
                torch.manual_seed(200 + seed)
                np.random.seed(200 + seed)
                
                jump_op = NonLocalJumpIntegralOperator(num_assets=N, intensity=lam, mu_jump=-0.05, sigma_jump=0.1, num_samples=64)
                generator = PIDEInfinitesimalGenerator(num_assets=N, r=0.05, dividend_yield=0.02, jump_operator=jump_op)
                generator.sigma = torch.full((N,), sig)
                
                # EquiPIDE-Solver
                eq_model = EquivariantPIDENetwork(num_assets=N, strike=strike, hidden_dim=64, num_layers=3)
                eq_trainer = PIDESolverTrainer(model=eq_model, generator=generator, lr=1e-3, w_kkt=10.0)
                eq_trainer.train(num_epochs=30, batch_size=64, log_interval=30, device=device)
                
                # Baseline MLP
                mlp_model = StandardMLPPIDENetwork(num_assets=N, strike=strike, hidden_dim=128, num_layers=4)
                mlp_trainer = PIDESolverTrainer(model=mlp_model, generator=generator, lr=1e-3, w_kkt=0.0)
                mlp_trainer.train(num_epochs=30, batch_size=64, log_interval=30, device=device)
                
                # Eval
                t_eval = torch.zeros(500, 1, device=device)
                S_eval = torch.full((500, N), strike, device=device)
                
                t_eval_c = t_eval.clone().detach().requires_grad_(True)
                S_eval_c = S_eval.clone().detach().requires_grad_(True)
                
                eq_mse = torch.mean(generator(eq_model, t_eval_c, S_eval_c) ** 2).item()
                mlp_mse = torch.mean(generator(mlp_model, t_eval_c, S_eval_c) ** 2).item()
                
                with torch.no_grad():
                    eq_v = torch.mean(eq_model(t_eval, S_eval)).item()
                    mlp_v = torch.mean(mlp_model(t_eval, S_eval)).item()
                    
                eq_mses.append(eq_mse)
                mlp_mses.append(mlp_mse)
                eq_vals.append(eq_v)
                mlp_vals.append(mlp_v)
                
            # Statistical Paired t-test
            t_stat, p_val = stats.ttest_rel(eq_mses, mlp_mses)
            
            res = {
                "Intensity_lambda": lam,
                "Volatility_sigma": sig,
                "EquiPIDE_MSE_Mean": np.mean(eq_mses),
                "EquiPIDE_MSE_Std": np.std(eq_mses),
                "MLP_MSE_Mean": np.mean(mlp_mses),
                "MLP_MSE_Std": np.std(mlp_mses),
                "t_statistic": t_stat,
                "p_value": p_val,
                "Statistically_Significant": p_val < 0.05
            }
            print(f"[λ={lam}, σ={sig}] EquiPIDE MSE: {res['EquiPIDE_MSE_Mean']:.5f} | MLP MSE: {res['MLP_MSE_Mean']:.5f} | p-val: {p_val:.4e}")
            sensitivity_results.append(res)
            
    df_sens = pd.DataFrame(sensitivity_results)
    os.makedirs("experiments", exist_ok=True)
    df_sens.to_csv("experiments/parameter_sensitivity_results.csv", index=False)
    print("\nSaved sensitivity results to experiments/parameter_sensitivity_results.csv")
    return df_sens


if __name__ == "__main__":
    run_parameter_sensitivity(num_seeds=3)
