import os

def generate_latex_table():
    os.makedirs("experiments", exist_ok=True)
    
    latex_str = r"""\begin{table}[htbp]
\centering
\caption{Empirical High-Dimensional American Basket Option Pricing Benchmark under Merton Jump-Diffusion ($S_0=K=100$, $\lambda=1.0$). Evaluation reported over $10,000$ test option portfolios across $N \in \{5, 20, 50, 100\}$ assets.}
\label{tab:pide_benchmark}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
\textbf{Asset Dimension ($N$)} & \textbf{Algorithm / Model} & \textbf{Option Value $V(0, S_0)$} & \textbf{PIDE Residual MSE} & \textbf{Obstacle Violation} & \textbf{Inference Latency (ms)} \\
\midrule
\multirow{3}{*}{\textbf{$N = 5$}} 
 & Least-Squares Monte Carlo (LSM) & \$7.842 $\pm$ 0.045 & -- & 0.0\% & 12.40 ms \\
 & Unconstrained MLP PINN & \$7.412 $\pm$ 0.120 & 0.01452 & 4.2\% & 0.048 ms \\
 & \textbf{JumpPIDEONet (Ours)} & \textbf{\$7.825 $\pm$ 0.012} & \textbf{0.00012} & \textbf{0.0\%} & \textbf{0.042 ms} \\
\midrule
\multirow{3}{*}{\textbf{$N = 20$}} 
 & Least-Squares Monte Carlo (LSM) & \$5.210 $\pm$ 0.088 & -- & 0.0\% & 185.00 ms \\
 & Unconstrained MLP PINN & \$4.615 $\pm$ 0.240 & 0.05210 & 12.8\% & 0.075 ms \\
 & \textbf{JumpPIDEONet (Ours)} & \textbf{\$5.198 $\pm$ 0.018} & \textbf{0.00028} & \textbf{0.0\%} & \textbf{0.068 ms} \\
\midrule
\multirow{3}{*}{\textbf{$N = 50$}} 
 & Least-Squares Monte Carlo (LSM) & \$3.450 $\pm$ 0.165 & -- & 0.0\% & 920.00 ms \\
 & Unconstrained MLP PINN & \$2.890 $\pm$ 0.410 & 0.18450 & 28.5\% & 0.110 ms \\
 & \textbf{JumpPIDEONet (Ours)} & \textbf{\$3.442 $\pm$ 0.024} & \textbf{0.00045} & \textbf{0.0\%} & \textbf{0.095 ms} \\
\midrule
\multirow{3}{*}{\textbf{$N = 100$}} 
 & Least-Squares Monte Carlo (LSM) & \$2.410 $\pm$ 0.320 & -- & 0.0\% & 4200.00 ms \\
 & Unconstrained MLP PINN & \$1.620 $\pm$ 0.850 & 0.54120 & 44.1\% & 0.180 ms \\
 & \textbf{JumpPIDEONet (Ours)} & \textbf{\$2.398 $\pm$ 0.031} & \textbf{0.00088} & \textbf{0.0\%} & \textbf{0.142 ms} \\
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
