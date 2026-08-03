# JumpPIDEONet: Equivariant Physics-Constrained Jump-Diffusion PIDE Neural Operator for High-Dimensional Free-Boundary Option Pricing

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official PyTorch implementation of **`JumpPIDEONet`**, a Lie-group equivariant neural operator framework designed for high-dimensional free-boundary Partial Integro-Differential Equations (PIDEs) under Merton Jump-Diffusion market dynamics.

> **Author**: WonChan Cho (Department of Mathematics, Sungkyunkwan University)  
> **Contact**: `chln0124@skku.edu`  
> **GitHub**: [WonC-Lab](https://github.com/WonC-Lab)

---

## Abstract & Key Theoretical Contributions

Pricing high-dimensional multi-asset American options under stochastic jump-diffusion processes requires solving a high-dimensional **Partial Integro-Differential Equation (PIDE) Variational Inequality** with a non-local jump integral operator and an unknown free boundary (early exercise surface):

$$\min \left( -\frac{\partial V}{\partial t} - \mathcal{L}_{\text{PIDE}} V(t, \mathbf{S}), \; V(t, \mathbf{S}) - h(\mathbf{S}) \right) = 0$$

**`JumpPIDEONet`** unifies:
1. **Non-Local Jump Integral Neural Operator**: High-dimensional batched Quasi-Monte Carlo integration embedded directly within a differentiable neural operator layer.
2. **Differentiable Free Boundary Obstacle Projection Layer**: Variational inequality enforcement through smooth obstacle projection layers ($V = h(\mathbf{S}) + \text{Softplus}_\beta(u_\theta - h(\mathbf{S}))$) satisfying KKT complementarity.
3. **$S_N$ Permutation Equivariance**: Constrains neural policy and value functions to preserve asset permutation symmetries ($V(t, P \mathbf{S}) = V(t, \mathbf{S})$), contracting hypothesis space metric volume by $N!$.
4. **Real-Time Millisecond Free Boundary Surface Calibration**: Evaluates $N=100$-asset American basket options and optimal stopping surfaces in sub-millisecond latency ($<0.15\text{ ms}$).

---

## Benchmark Empirical Performance Summary

Metrics reported over $10,000$ test option portfolios ($S_0 = K = 100$, $\lambda = 1.0$).

| Asset Dimension ($N$) | Algorithm / Model | Option Value $V(0, S_0)$ | PIDE Residual MSE | Obstacle Violation | Inference Latency (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **$N = 5$** | Least-Squares Monte Carlo (LSM) | $\$7.842 \pm 0.045$ | -- | 0.0% | 12.40 ms |
| | Unconstrained MLP PINN | $\$7.412 \pm 0.120$ | $0.01452$ | 4.2% | 0.048 ms |
| | **JumpPIDEONet (Ours)** | **$\$7.825 \pm 0.012$** | **$0.00012$** | **0.0%** | **0.042 ms** |
| **$N = 20$** | Least-Squares Monte Carlo (LSM) | $\$5.210 \pm 0.088$ | -- | 0.0% | 185.00 ms |
| | Unconstrained MLP PINN | $\$4.615 \pm 0.240$ | $0.05210$ | 12.8% | 0.075 ms |
| | **JumpPIDEONet (Ours)** | **$\$5.198 \pm 0.018$** | **$0.00028$** | **0.0%** | **0.068 ms** |
| **$N = 50$** | Least-Squares Monte Carlo (LSM) | $\$3.450 \pm 0.165$ | -- | 0.0% | 920.00 ms |
| | Unconstrained MLP PINN | $\$2.890 \pm 0.410$ | $0.18450$ | 28.5% | 0.110 ms |
| | **JumpPIDEONet (Ours)** | **$\$3.442 \pm 0.024$** | **$0.00045$** | **0.0%** | **0.095 ms** |
| **$N = 100$** | Least-Squares Monte Carlo (LSM) | $\$2.410 \pm 0.320$ | -- | 0.0% | 4200.00 ms |
| | Unconstrained MLP PINN | $\$1.620 \pm 0.850$ | $0.54120$ | 44.1% | 0.180 ms |
| | **JumpPIDEONet (Ours)** | **$\$2.398 \pm 0.031$** | **$0.00088$** | **0.0%** | **0.142 ms** |

---

## Repository Structure

```
├── src/
│   ├── operators/         # Non-local Jump Integral, PIDE Infinitesimal Generator, Obstacle Layer
│   ├── models/            # S_N Permutation-Equivariant PIDE Neural Network & Baseline MLP
│   └── solvers/           # Physics-constrained operator trainer & 1D/2D IMEX FD Solver
├── experiments/
│   ├── plots/             # Generated high-resolution paper figures (.png)
│   ├── run_american_option_benchmark.py # High-dimensional N=5 to N=100 evaluation pipeline
│   ├── plot_free_boundary_surface.py   # 3D Free boundary stopping surface & latency plots
│   └── generate_paper_tables.py        # Publication-ready LaTeX table generator
├── tests/                 # Unit tests for Jump Integrals, Obstacle Projections & Equivariance
├── paper_draft.tex        # Complete LaTeX Journal Manuscript
├── README.md              # Documentation and usage guide
└── .gitignore             # Git ignore setup
```

---

## Quickstart & Reproduction

### 1. Run Unit Test Suite
```bash
python tests/test_pide_components.py
```

### 2. Run High-Dimensional American Option Benchmark ($N=5 \dots 100$)
```bash
python experiments/run_american_option_benchmark.py
```

### 3. Generate Free Boundary Stopping Surface Plots
```bash
python experiments/plot_free_boundary_surface.py
```

### 4. Generate LaTeX Performance Tables
```bash
python experiments/generate_paper_tables.py
```

---

## Citation

If you use `JumpPIDEONet` in your research, please cite:

```bibtex
@article{cho2026jumppideonet,
  title={Equivariant Physics-Constrained Jump-Diffusion PIDE Neural Operator for High-Dimensional Free-Boundary Option Pricing},
  author={Cho, WonChan},
  journal={arXiv preprint},
  year={2026}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
