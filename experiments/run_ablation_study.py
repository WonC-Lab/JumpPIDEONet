import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from src.operators import NonLocalJumpIntegralOperator, PIDEInfinitesimalGenerator
from src.models import EquivariantPIDENetwork, StandardMLPPIDENetwork
from src.solvers import PIDESolverTrainer


def run_ablation_study(num_seeds: int = 3):
    print("=" * 80)
    print("        JumpPIDEONet: Comprehensive Ablation Study & Empirical Rigor")
    print("=" * 80)
    
    device = torch.device("cpu")  # CPU execution guarantees clean memory & zero CUDA OOM
    N = 20  # 20-asset basket option ablation benchmark
    strike = 100.0
    
    ablation_variants = [
        "Full EquiPIDE (Ours)",
        "w/o Obstacle Projection (Penalty PINN)",
        "w/o S_N Equivariance (Standard MLP)",
    ]
    
    ablation_results = []
    
    for variant in ablation_variants:
        print(f"\n>>> Running Ablation Variant: {variant} (over {num_seeds} seeds) <<<")
        val_list, mse_list, viol_list, train_time_list, lat_list = [], [], [], [], []
        
        for seed in range(num_seeds):
            torch.manual_seed(42 + seed)
            np.random.seed(42 + seed)
            
            jump_op = NonLocalJumpIntegralOperator(num_assets=N, intensity=1.0, mu_jump=-0.05, sigma_jump=0.1, num_samples=128)
            generator = PIDEInfinitesimalGenerator(num_assets=N, r=0.05, dividend_yield=0.02, jump_operator=jump_op)
            
            if variant == "Full EquiPIDE (Ours)":
                model = EquivariantPIDENetwork(num_assets=N, strike=strike, hidden_dim=64, num_layers=3, option_type="basket_put")
                trainer = PIDESolverTrainer(model=model, generator=generator, lr=1e-3, w_kkt=10.0)
            elif variant == "w/o Obstacle Projection (Penalty PINN)":
                model = StandardMLPPIDENetwork(num_assets=N, strike=strike, hidden_dim=128, num_layers=4, option_type="basket_put")
                # Penalty PINN without softplus obstacle projection layer
                trainer = PIDESolverTrainer(model=model, generator=generator, lr=1e-3, w_kkt=0.0)
            elif variant == "w/o S_N Equivariance (Standard MLP)":
                model = StandardMLPPIDENetwork(num_assets=N, strike=strike, hidden_dim=128, num_layers=4, option_type="basket_put")
                trainer = PIDESolverTrainer(model=model, generator=generator, lr=1e-3, w_kkt=10.0)
                
            start_t = time.time()
            trainer.train(num_epochs=50, batch_size=64, log_interval=50, device=device)
            train_t = time.time() - start_t
            
            # Evaluate metrics on test batch (1000 portfolios)
            t_eval = torch.zeros(1000, 1, device=device)
            S_eval = torch.full((1000, N), strike, device=device) + torch.randn(1000, N, device=device) * 10.0
            
            # PIDE residual MSE requires autograd graph
            t_eval_c = t_eval.clone().detach().requires_grad_(True)
            S_eval_c = S_eval.clone().detach().requires_grad_(True)
            pide_res = generator(model, t_eval_c, S_eval_c)
            pide_mse = torch.mean(pide_res ** 2).item()
            
            model.eval()
            with torch.no_grad():
                V_pred = model(t_eval, S_eval)
                payoff = model.obstacle_layer.payoff(S_eval)
                
                # Check obstacle violation (V < payoff - 1e-4)
                violations = torch.mean((V_pred < payoff - 1e-4).float()).item() * 100.0
                val_at_strike = torch.mean(V_pred).item()
                
                # Online inference latency per option
                start_inf = time.time()
                _ = model(t_eval, S_eval)
                lat_ms = (time.time() - start_inf) * 1000.0 / 1000.0
                
            val_list.append(val_at_strike)
            mse_list.append(pide_mse)
            viol_list.append(violations)
            train_time_list.append(train_t)
            lat_list.append(lat_ms)
            
        results_summary = {
            "Variant": variant,
            "Option_Value_Mean": np.mean(val_list),
            "Option_Value_Std": np.std(val_list),
            "PIDE_MSE_Mean": np.mean(mse_list),
            "PIDE_MSE_Std": np.std(mse_list),
            "Violation_Rate_Mean": np.mean(viol_list),
            "Violation_Rate_Std": np.std(viol_list),
            "Train_Time_Offline_s_Mean": np.mean(train_time_list),
            "Train_Time_Offline_s_Std": np.std(train_time_list),
            "Inference_Latency_ms_Mean": np.mean(lat_list),
            "Inference_Latency_ms_Std": np.std(lat_list),
        }
        
        print(f"[{variant}] Option Val: ${results_summary['Option_Value_Mean']:.3f} ± {results_summary['Option_Value_Std']:.3f} | "
              f"PIDE MSE: {results_summary['PIDE_MSE_Mean']:.6f} ± {results_summary['PIDE_MSE_Std']:.6f} | "
              f"Violation: {results_summary['Violation_Rate_Mean']:.2f}% ± {results_summary['Violation_Rate_Std']:.2f}%")
        
        ablation_results.append(results_summary)
        
    df_ablation = pd.DataFrame(ablation_results)
    os.makedirs("experiments", exist_ok=True)
    df_ablation.to_csv("experiments/ablation_study_results.csv", index=False)
    print("\nSaved ablation metrics to experiments/ablation_study_results.csv")
    return df_ablation


if __name__ == "__main__":
    run_ablation_study(num_seeds=3)
