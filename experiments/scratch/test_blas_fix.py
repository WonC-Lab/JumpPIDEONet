"""Test scipy solve_banded with thread-limiting env vars."""
import os, sys, time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import torch
import pandas as pd
from src.operators import NonLocalJumpIntegralOperator, PIDEInfinitesimalGenerator
from src.models import EquivariantPIDENetwork, StandardMLPPIDENetwork
from src.solvers import PIDESolverTrainer, FiniteDifferencePIDESolver

print("All imports done. Testing FD solver...", flush=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}", flush=True)

t0 = time.time()
fd = FiniteDifferencePIDESolver(
    K=100.0, T=1.0, r=0.05, q=0.02, sigma=0.2,
    intensity=1.0, mu_j=-0.05, sigma_j=0.1,
    N_spatial=400, N_temporal=400,
)
print(f"FD object created in {time.time()-t0:.3f}s", flush=True)

t0 = time.time()
_, fd_interp = fd.solve_1d_american_put()
print(f"FD solve done in {time.time()-t0:.3f}s. V(100)={fd_interp([100.0])[0]:.4f}", flush=True)

print("SUCCESS - BLAS thread fix works!", flush=True)
