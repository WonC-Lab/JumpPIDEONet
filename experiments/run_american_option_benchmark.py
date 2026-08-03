import os
import sys
import time
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from src.operators import NonLocalJumpIntegralOperator, PIDEInfinitesimalGenerator
from src.models import EquivariantPIDENetwork, StandardMLPPIDENetwork
from src.solvers import PIDESolverTrainer, FiniteDifferencePIDESolver


def run_high_dim_benchmark():
    print("=" * 80)
    print("      JumpPIDEONet: High-Dimensional American Basket Option Benchmark")
    print("=" * 80)
    
    asset_dimensions = [5, 20, 50, 100]
    results = []
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}\n")
    
    for N in asset_dimensions:
        print(f"--- Running Benchmark for Asset Dimension N = {N} ---")
        strike = 100.0
        
        # 1. Instantiate JumpPIDEONet (Equivariant)
        jump_op = NonLocalJumpIntegralOperator(num_assets=N, intensity=1.0, mu_jump=-0.05, sigma_jump=0.1, num_samples=128)
        generator = PIDEInfinitesimalGenerator(num_assets=N, r=0.05, dividend_yield=0.02, jump_operator=jump_op)
        
        eq_model = EquivariantPIDENetwork(num_assets=N, strike=strike, hidden_dim=64, num_layers=3, option_type="basket_put")
        eq_trainer = PIDESolverTrainer(model=eq_model, generator=generator, lr=1e-3)
        
        print("Training Equivariant JumpPIDEONet (Ours)...")
        start_t = time.time()
        eq_trainer.train(num_epochs=300, batch_size=128, log_interval=100, device=device)
        eq_train_time = time.time() - start_t
        
        # 2. Instantiate Baseline MLP PINN
        mlp_model = StandardMLPPIDENetwork(num_assets=N, strike=strike, hidden_dim=128, num_layers=4, option_type="basket_put")
        mlp_trainer = PIDESolverTrainer(model=mlp_model, generator=generator, lr=1e-3)
        
        print("Training Standard Unconstrained MLP PINN Baseline...")
        start_t = time.time()
        mlp_trainer.train(num_epochs=300, batch_size=128, log_interval=100, device=device)
        mlp_train_time = time.time() - start_t
        
        # Evaluation Metrics on Test Batch (S_0 = K = 100)
        t_eval = torch.zeros(100, 1, device=device)  # At t = 0 (issue date)
        S_eval = torch.full((100, N), strike, device=device)
        
        with torch.no_grad():
            t_eval_c = t_eval.clone().detach().requires_grad_(True)
            S_eval_c = S_eval.clone().detach().requires_grad_(True)
            
            eq_res = torch.mean(generator(eq_model, t_eval_c, S_eval_c) ** 2).item()
            mlp_res = torch.mean(generator(mlp_model, t_eval_c, S_eval_c) ** 2).item()
            
            # Inference latency for 10,000 options
            t_large = torch.zeros(10000, 1, device=device)
            S_large = torch.full((10000, N), strike, device=device)
            
            start_inf = time.time()
            _ = eq_model(t_large, S_large)
            eq_lat_ms = (time.time() - start_inf) * 1000.0 / 10000.0
            
            start_inf = time.time()
            _ = mlp_model(t_large, S_large)
            mlp_lat_ms = (time.time() - start_inf) * 1000.0 / 10000.0
            
            eq_val_at_100 = torch.mean(eq_model(t_eval, S_eval)).item()
            mlp_val_at_100 = torch.mean(mlp_model(t_eval, S_eval)).item()

        print(f"-> N={N:3d} | Ours PIDE Residual: {eq_res:.6f} | Baseline PIDE Residual: {mlp_res:.6f}")
        print(f"-> N={N:3d} | Ours Option Val(S=100): ${eq_val_at_100:.4f} | Inference Latency: {eq_lat_ms:.4f} ms/option\n")
        
        results.append({
            "N_assets": N,
            "Ours_Val_at_K": eq_val_at_100,
            "Baseline_Val_at_K": mlp_val_at_100,
            "Ours_PIDE_MSE": eq_res,
            "Baseline_PIDE_MSE": mlp_res,
            "Ours_Train_Time_s": eq_train_time,
            "Baseline_Train_Time_s": mlp_train_time,
            "Ours_Latency_ms": eq_lat_ms,
            "Baseline_Latency_ms": mlp_lat_ms,
        })
        
    df_res = pd.DataFrame(results)
    os.makedirs("experiments", exist_ok=True)
    df_res.to_csv("experiments/high_dim_pide_benchmark_results.csv", index=False)
    print("Saved benchmark metrics to experiments/high_dim_pide_benchmark_results.csv")
    return df_res


if __name__ == "__main__":
    run_high_dim_benchmark()
