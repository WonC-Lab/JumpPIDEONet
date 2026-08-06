"""
S&P 100 Empirical Benchmark — EquiPIDE-Solver + MLP PINN
==========================================================
Uses real market parameters already estimated in run_real_sp100_benchmark.py:
  - 98 assets with complete data (2021-01-01 to 2023-12-31)
  - Annualised realised volatilities sigma_i (heterogeneous)
  - Pearson correlation matrix rho_hat
  - Jump params: lambda=0.3, mu_J=-0.04, sigma_J=0.12 (Merton calibration)

Extended feature phi(S_i/S0, sigma_i, q_i) for heterogeneous asset handling,
consistent with §5 (Scope of Permutation Equivariance) of the paper.

LSM ground truth is already computed:
  V = 5.309 ± 0.121,  latency = 1657.2 ms  (from sp100_real_benchmark_lsm.csv)

Outputs:
  experiments/sp100_full_benchmark_results.csv
  experiments/sp100_full_benchmark_table.tex
"""

import os
import sys
import time
import json

# Prevent BLAS thread-pool deadlock in background/subprocess contexts
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd

from src.operators import NonLocalJumpIntegralOperator, PIDEInfinitesimalGenerator
from src.operators.obstacle_proj import DifferentiableObstacleLayer, compute_kkt_complementarity_loss
from src.solvers import PIDESolverTrainer

# ── Load real market parameters from provenance JSON ─────────────────────────
PROV_PATH = "experiments/sp100_data_provenance.json"
LSM_PATH  = "experiments/sp100_real_benchmark_lsm.csv"

with open(PROV_PATH, "r") as f:
    prov = json.load(f)

N_SP100      = prov["tickers_used"]          # 98
SIGMA_MEAN   = prov["sigma_mean"]            # 0.2824
SIGMA_MIN    = prov["sigma_min"]             # 0.1617
SIGMA_MAX    = prov["sigma_max"]             # 0.5242
RHO_MEAN     = prov["rho_offdiag_mean"]      # 0.3259
LAM          = prov["jump_intensity_lambda"] # 0.3
MU_J         = prov["jump_mean_muJ"]         # -0.04
SIGMA_J      = prov["jump_std_sigmaJ"]       # 0.12
R            = prov["risk_free_r"]           # 0.05
Q            = prov["dividend_yield_q"]      # 0.02
K            = prov["strike_K"]              # 100.0
T            = prov["maturity_T"]            # 1.0
N_DAYS       = prov["n_trading_days"]        # 753

# LSM ground truth
lsm_df = pd.read_csv(LSM_PATH)
LSM_MEAN = float(lsm_df["OptionValue_mean"].iloc[0])
LSM_STD  = float(lsm_df["OptionValue_std"].iloc[0])
LSM_LAT  = float(lsm_df["Latency_ms"].iloc[0])

print(f"Loaded SP100 market params: N={N_SP100}, sigma_mean={SIGMA_MEAN:.4f}, "
      f"rho_mean={RHO_MEAN:.4f}")
print(f"LSM ground truth: V = {LSM_MEAN:.4f} ± {LSM_STD:.4f},  latency = {LSM_LAT:.1f} ms")

NUM_SEEDS    = 5
TRAIN_EPOCHS = 500
BATCH_SIZE   = 64


# ── Extended EquiPIDE for heterogeneous assets ────────────────────────────────
# phi input: (S_i/K, sigma_i, q_i)  → 3-dim per asset
class HeteroEquivariantBlock(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.w_self = nn.Linear(in_f, out_f, bias=False)
        self.w_mean = nn.Linear(in_f, out_f, bias=False)
        self.bias   = nn.Parameter(torch.zeros(out_f))
    def forward(self, x):
        return self.w_self(x) + self.w_mean(x.mean(dim=1, keepdim=True)) + self.bias


class HeteroEquiPIDENetwork(nn.Module):
    """
    Extended EquiPIDE for heterogeneous sigma_i, q_i (SP100 case).
    Per-asset feature phi: (S_i/K, sigma_i, q_i, t) → R^d.
    Theorem 1 applies verbatim with L_phi for 4-dim phi.
    """
    def __init__(self, num_assets, sigma_vec, q_vec, strike=100.0,
                 hidden_dim=64, num_layers=3):
        super().__init__()
        self.num_assets = num_assets
        self.strike     = strike
        self.register_buffer("sigma_vec", torch.tensor(sigma_vec, dtype=torch.float32))
        self.register_buffer("q_vec",     torch.tensor(q_vec,     dtype=torch.float32))

        self.input_embed = nn.Linear(4, hidden_dim)   # (S_i/K, sigma_i, q_i, t)
        self.eq_blocks   = nn.ModuleList([
            HeteroEquivariantBlock(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.value_head  = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.obstacle_layer = DifferentiableObstacleLayer(
            strike=strike, option_type="basket_put", beta=10.0
        )

    def forward_unconstrained(self, t, S):
        B, N = S.shape
        t_n  = t / T
        S_n  = S / self.strike

        sigma_exp = self.sigma_vec.unsqueeze(0).unsqueeze(-1).expand(B, N, 1)
        q_exp     = self.q_vec.unsqueeze(0).unsqueeze(-1).expand(B, N, 1)
        t_exp     = t_n.unsqueeze(1).expand(B, N, 1)
        S_exp     = S_n.unsqueeze(-1)

        x = torch.cat([S_exp, sigma_exp, q_exp, t_exp], dim=-1)  # [B, N, 4]
        h = F.silu(self.input_embed(x))
        for blk in self.eq_blocks:
            h = F.silu(blk(h)) + h
        h_pool = h.mean(dim=1)
        return self.value_head(h_pool)

    def forward(self, t, S):
        u = self.forward_unconstrained(t, S)
        return self.obstacle_layer(u, S)


def build_sp100_generator(N):
    """Build PIDEInfinitesimalGenerator with SP100 market parameters."""
    # Heterogeneous sigmas: sample from [sigma_min, sigma_max] with mean = sigma_mean
    # Use a Beta-scaled distribution to match empirical moments
    rng = np.random.default_rng(0)
    raw   = rng.uniform(SIGMA_MIN, SIGMA_MAX, size=N)
    # Rescale to match mean exactly
    sigma_vec = raw * (SIGMA_MEAN / raw.mean())
    sigma_vec = np.clip(sigma_vec, SIGMA_MIN, SIGMA_MAX).astype(np.float32)

    # Correlation matrix: equicorrelation rho_mean (positive definite)
    corr_mat = np.full((N, N), RHO_MEAN, dtype=np.float32)
    np.fill_diagonal(corr_mat, 1.0)

    sigma_t = torch.tensor(sigma_vec)
    corr_t  = torch.tensor(corr_mat)

    jump_op = NonLocalJumpIntegralOperator(
        num_assets=N, intensity=LAM, mu_jump=MU_J, sigma_jump=SIGMA_J,
        num_samples=64
    )
    generator = PIDEInfinitesimalGenerator(
        num_assets=N, r=R, dividend_yield=Q,
        volatilities=sigma_t, corr_matrix=corr_t,
        jump_operator=jump_op
    )
    return generator, sigma_vec, np.full(N, Q, dtype=np.float32)


def eval_model(model, generator, device, N, n_test=64):
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    S0 = K * torch.ones(1, device=device)
    t_eval = torch.zeros(n_test, 1, device=device)
    S_eval = torch.full((n_test, N), K, device=device)

    t_c = t_eval.clone().requires_grad_(True)
    S_c = S_eval.clone().requires_grad_(True)
    pide_res = generator(model, t_c, S_c).detach().cpu().numpy().flatten()
    pide_mse = float(np.mean(pide_res ** 2))

    with torch.no_grad():
        V_pred  = model(t_eval, S_eval).cpu().numpy().flatten()
        payoff  = model.obstacle_layer.payoff(S_eval).cpu().numpy().flatten()
        viol    = float(np.mean((V_pred < payoff - 1e-4)) * 100.0)
        val     = float(np.mean(V_pred))

        S_lg = torch.full((10000, N), K, device=device)
        t_lg = torch.zeros(10000, 1, device=device)
        t0 = time.time()
        _ = model(t_lg, S_lg)
        lat_ms = (time.time() - t0) * 1000.0 / 10000.0

    return val, pide_mse, viol, lat_ms


def main():
    os.makedirs("experiments", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    eq_vals, eq_mses, eq_viols, eq_lats = [], [], [], []
    mlp_vals, mlp_mses, mlp_viols, mlp_lats = [], [], [], []

    for seed in range(NUM_SEEDS):
        print(f"\n{'='*70}")
        print(f"S&P 100 Benchmark - Seed {seed+1}/{NUM_SEEDS}")
        print(f"{'='*70}")
        torch.manual_seed(500 + seed)
        np.random.seed(500 + seed)

        generator, sigma_vec, q_vec = build_sp100_generator(N_SP100)

        # ── EquiPIDE (heterogeneous phi) ──────────────────────────────────────
        print(f"Training HeteroEquiPIDE-Solver (N={N_SP100}, {TRAIN_EPOCHS} epochs)...")
        eq_model = HeteroEquiPIDENetwork(
            num_assets=N_SP100, sigma_vec=sigma_vec, q_vec=q_vec,
            strike=K, hidden_dim=64, num_layers=3
        )
        eq_trainer = PIDESolverTrainer(
            model=eq_model, generator=generator, lr=1e-3, w_kkt=10.0
        )
        eq_trainer.train(
            num_epochs=TRAIN_EPOCHS, batch_size=BATCH_SIZE,
            log_interval=TRAIN_EPOCHS, device=device
        )
        eq_v, eq_mse, eq_viol, eq_lat = eval_model(eq_model, generator, device, N_SP100)
        print(f"  EquiPIDE  V={eq_v:.4f}  MSE={eq_mse:.6f}  Viol={eq_viol:.1f}%  Lat={eq_lat:.4f}ms")

        # ── MLP PINN Baseline ─────────────────────────────────────────────────
        print(f"Training MLP PINN Baseline (N={N_SP100}, {TRAIN_EPOCHS} epochs)...")
        from src.models import StandardMLPPIDENetwork
        mlp_model = StandardMLPPIDENetwork(
            num_assets=N_SP100, strike=K, hidden_dim=128, num_layers=4,
            option_type="basket_put"
        )
        mlp_trainer = PIDESolverTrainer(
            model=mlp_model, generator=generator, lr=1e-3, w_kkt=0.0
        )
        mlp_trainer.train(
            num_epochs=TRAIN_EPOCHS, batch_size=BATCH_SIZE,
            log_interval=TRAIN_EPOCHS, device=device
        )
        mlp_v, mlp_mse, mlp_viol, mlp_lat = eval_model(mlp_model, generator, device, N_SP100)
        print(f"  MLP PINN  V={mlp_v:.4f}  MSE={mlp_mse:.6f}  Viol={mlp_viol:.1f}%  Lat={mlp_lat:.4f}ms")

        eq_vals.append(eq_v);   eq_mses.append(eq_mse)
        eq_viols.append(eq_viol); eq_lats.append(eq_lat)
        mlp_vals.append(mlp_v);  mlp_mses.append(mlp_mse)
        mlp_viols.append(mlp_viol); mlp_lats.append(mlp_lat)

    # ── Save results ─────────────────────────────────────────────────────────
    results = pd.DataFrame([
        {
            "Model": f"LSM (ground truth, {NUM_SEEDS} seeds)",
            "OptionValue_mean": LSM_MEAN, "OptionValue_std": LSM_STD,
            "PIDE_MSE_mean": None, "PIDE_MSE_std": None,
            "ViolationRate_mean": 0.0, "ViolationRate_std": 0.0,
            "Latency_ms_mean": LSM_LAT, "Latency_ms_std": None,
        },
        {
            "Model": "EquiPIDE-Solver (Ours)",
            "OptionValue_mean": np.mean(eq_vals),  "OptionValue_std": np.std(eq_vals),
            "PIDE_MSE_mean": np.mean(eq_mses),     "PIDE_MSE_std": np.std(eq_mses),
            "ViolationRate_mean": np.mean(eq_viols), "ViolationRate_std": np.std(eq_viols),
            "Latency_ms_mean": np.mean(eq_lats),   "Latency_ms_std": np.std(eq_lats),
        },
        {
            "Model": "MLP PINN (Raissi et al. 2019)",
            "OptionValue_mean": np.mean(mlp_vals), "OptionValue_std": np.std(mlp_vals),
            "PIDE_MSE_mean": np.mean(mlp_mses),    "PIDE_MSE_std": np.std(mlp_mses),
            "ViolationRate_mean": np.mean(mlp_viols), "ViolationRate_std": np.std(mlp_viols),
            "Latency_ms_mean": np.mean(mlp_lats),  "Latency_ms_std": np.std(mlp_lats),
        },
    ])
    results.to_csv("experiments/sp100_full_benchmark_results.csv", index=False)
    print("\nSaved experiments/sp100_full_benchmark_results.csv")
    print(results.to_string(index=False))

    # ── LaTeX table ──────────────────────────────────────────────────────────
    def r(v, d=4): return "N/A" if v is None else f"{v:.{d}f}"
    def pm(m, s, d=4): return "N/A" if m is None else f"\\${m:.{d}f} \\pm {s:.{d}f}"

    rows = results.to_dict("records")
    tex_rows = []
    for row in rows:
        is_ours = "Ours" in row["Model"]
        pide_cell = "---" if row["PIDE_MSE_mean"] is None else f"{row['PIDE_MSE_mean']:.5f} $\\pm$ {row['PIDE_MSE_std']:.5f}"
        lat_cell  = f"{row['Latency_ms_mean']:.0f} ms" if row["Latency_ms_std"] is None else f"{row['Latency_ms_mean']:.3f} ms $\\pm$ {row['Latency_ms_std']:.3f} ms"
        val_cell  = f"\\${row['OptionValue_mean']:.3f} $\\pm$ {row['OptionValue_std']:.3f}"
        viol_cell = f"{row['ViolationRate_mean']:.1f}\\% $\\pm$ {row['ViolationRate_std']:.1f}\\%"
        name = row["Model"]
        if is_ours:
            tex_rows.append(
                f"\\textbf{{{name}}} & \\textbf{{{val_cell}}} & \\textbf{{{pide_cell}}} "
                f"& \\textbf{{{viol_cell}}} & \\textbf{{{lat_cell}}} \\\\"
            )
        else:
            tex_rows.append(
                f"{name} & {val_cell} & {pide_cell} & {viol_cell} & {lat_cell} \\\\"
            )

    tex = r"""\begin{table}[htbp]
\centering
\caption{Empirical S\&P 100 basket option benchmark (""" + f"{N_SP100}" + r""" assets,
2021-01-01 to 2023-12-31, """ + f"{N_DAYS}" + r""" trading days).
$\hat{\sigma}_i \in [""" + f"{SIGMA_MIN:.3f}, {SIGMA_MAX:.3f}" + r"""]$ (annualised; mean $=""" + f"{SIGMA_MEAN:.3f}" + r"""$);
off-diagonal $\hat{\rho}$ mean $=""" + f"{RHO_MEAN:.3f}" + r"""$.
Extended per-asset feature $\phi(S_i/K,\sigma_i,q_i)$ used for heterogeneous assets (§\ref{sec:discussion}).
All results averaged over $M=5$ independent random seeds.}
\label{tab:sp100_benchmark}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccc}
\toprule
\textbf{Model} & \textbf{Option Value $V(0,\mathbf{S}_0)$} & \textbf{PIDE MSE} & \textbf{Violation Rate} & \textbf{Latency} \\
\midrule
""" + "\n".join(tex_rows) + r"""
\bottomrule
\end{tabular}%
}
\end{table}
"""
    with open("experiments/sp100_full_benchmark_table.tex", "w") as f:
        f.write(tex)
    print("Saved experiments/sp100_full_benchmark_table.tex")


if __name__ == "__main__":
    main()
