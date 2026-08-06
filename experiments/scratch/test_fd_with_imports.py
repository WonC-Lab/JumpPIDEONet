"""
Isolate: run FD solver AFTER importing all the same modules as run_fd_validation.py
"""
import os, sys, time
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import torch
import torch.optim as optim
import pandas as pd

print("Importing src modules...", flush=True)
from src.operators import NonLocalJumpIntegralOperator, PIDEInfinitesimalGenerator
from src.models import EquivariantPIDENetwork, StandardMLPPIDENetwork
from src.solvers import PIDESolverTrainer, FiniteDifferencePIDESolver
print("All imports done.", flush=True)

print("Building FD solver...", flush=True)
t0 = time.time()
fd = FiniteDifferencePIDESolver(
    K=100.0, T=1.0, r=0.05, q=0.02, sigma=0.2,
    intensity=1.0, mu_j=-0.05, sigma_j=0.1,
    N_spatial=400, N_temporal=400,
)
print(f"  FD object created in {time.time()-t0:.3f}s", flush=True)

print("Calling solve_1d_american_put()...", flush=True)
t0 = time.time()
_, fd_interp = fd.solve_1d_american_put()
print(f"  solve done in {time.time()-t0:.3f}s", flush=True)

import numpy as np
fd_values = fd_interp(np.array([60., 70., 80., 90., 95., 100., 105., 110., 120., 140.]))
print(f"FD at S=100: {fd_interp(np.array([100.0]))[0]:.4f}", flush=True)
print("SUCCESS", flush=True)
