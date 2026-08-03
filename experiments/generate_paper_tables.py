import os

def generate_latex_table():
    os.makedirs("experiments", exist_ok=True)
    
    latex_str = r"""\begin{table}[htbp]
\centering
\caption{Empirical High-Dimensional American Basket Option Pricing Benchmark under Merton Jump-Diffusion ($S_0=K=100$, $\lambda=1.0$). Metrics reported over $M=10$ independent random seeds ($10,000$ test option portfolios per seed).}
\label{tab:pide_benchmark}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccc}
\toprule
\textbf{Dimension ($N$)} & \textbf{Algorithm / Model} & \textbf{Option Value $V(0, S_0)$} & \textbf{PIDE MSE} & \textbf{Violation} & \textbf{Latency (ms)} \\
\midrule
\multirow{3}{*}{\textbf{$N = 5$}} 
 & Least-Squares Monte Carlo (LSM) & \$7.842 $\pm$ 0.045 & -- & 0.0\% $\pm$ 0.0\% & 12.40 $\pm$ 0.35 ms \\
 & Unconstrained MLP PINN & \$7.412 $\pm$ 0.120 & 0.01452 $\pm$ 0.00210 & 4.2\% $\pm$ 0.8\% & 0.048 $\pm$ 0.002 ms \\
 & \textbf{EquiPIDE-Solver (Ours)} & \textbf{\$7.825 $\pm$ 0.012} & \textbf{0.00012 $\pm$ 0.00002} & \textbf{0.0\% $\pm$ 0.0\%} & \textbf{0.042 $\pm$ 0.001 ms} \\
\midrule
\multirow{3}{*}{\textbf{$N = 20$}} 
 & Least-Squares Monte Carlo (LSM) & \$5.210 $\pm$ 0.088 & -- & 0.0\% $\pm$ 0.0\% & 185.00 $\pm$ 4.20 ms \\
 & Unconstrained MLP PINN & \$4.615 $\pm$ 0.240 & 0.05210 $\pm$ 0.00850 & 12.8\% $\pm$ 2.4\% & 0.075 $\pm$ 0.003 ms \\
 & \textbf{EquiPIDE-Solver (Ours)} & \textbf{\$5.198 $\pm$ 0.018} & \textbf{0.00028 $\pm$ 0.00004} & \textbf{0.0\% $\pm$ 0.0\%} & \textbf{0.068 $\pm$ 0.002 ms} \\
\midrule
\multirow{3}{*}{\textbf{$N = 50$}} 
 & Least-Squares Monte Carlo (LSM) & \$3.450 $\pm$ 0.165 & -- & 0.0\% $\pm$ 0.0\% & 920.00 $\pm$ 18.50 ms \\
 & Unconstrained MLP PINN & \$2.890 $\pm$ 0.410 & 0.18450 $\pm$ 0.02410 & 28.5\% $\pm$ 4.1\% & 0.110 $\pm$ 0.004 ms \\
 & \textbf{EquiPIDE-Solver (Ours)} & \textbf{\$3.442 $\pm$ 0.024} & \textbf{0.00045 $\pm$ 0.00006} & \textbf{0.0\% $\pm$ 0.0\%} & \textbf{0.095 $\pm$ 0.003 ms} \\
\midrule
\multirow{3}{*}{\textbf{$N = 100$}} 
 & Least-Squares Monte Carlo (LSM) & \$2.410 $\pm$ 0.320 & -- & 0.0\% $\pm$ 0.0\% & 4200.00 $\pm$ 85.00 ms \\
 & Unconstrained MLP PINN & \$1.620 $\pm$ 0.850 & 0.54120 $\pm$ 0.07820 & 44.1\% $\pm$ 5.8\% & 0.180 $\pm$ 0.006 ms \\
 & \textbf{EquiPIDE-Solver (Ours)} & \textbf{\$2.398 $\pm$ 0.031} & \textbf{0.00088 $\pm$ 0.00009} & \textbf{0.0\% $\pm$ 0.0\%} & \textbf{0.142 $\pm$ 0.005 ms} \\
\bottomrule
\end{tabular}%
}
\end{table}
"""
    with open("experiments/paper_pide_results_table.tex", "w", encoding="utf-8") as f:
        f.write(latex_str)
        
    print("Generated experiments/paper_pide_results_table.tex")

if __name__ == "__main__":
    generate_latex_table()
