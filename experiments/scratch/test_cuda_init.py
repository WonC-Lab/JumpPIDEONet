"""Test CUDA initialization time in background context."""
import os, sys, time
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import torch
import pandas as pd
from src.operators import NonLocalJumpIntegralOperator, PIDEInfinitesimalGenerator
from src.models import EquivariantPIDENetwork, StandardMLPPIDENetwork
from src.solvers import PIDESolverTrainer, FiniteDifferencePIDESolver

print("Step 1: about to check CUDA...", flush=True)
cuda_available = torch.cuda.is_available()
print(f"Step 2: cuda_available={cuda_available}", flush=True)

if cuda_available:
    print("Step 3: initializing CUDA device...", flush=True)
    t0 = time.time()
    device = torch.device("cuda")
    # Force CUDA context creation
    dummy = torch.zeros(1, device=device)
    print(f"Step 4: CUDA init took {time.time()-t0:.2f}s", flush=True)
else:
    device = torch.device("cpu")
    print("Step 3: using CPU", flush=True)

print(f"Step 5: Running FD solver on device={device}...", flush=True)
t0 = time.time()
fd = FiniteDifferencePIDESolver(
    K=100.0, T=1.0, r=0.05, q=0.02, sigma=0.2,
    intensity=1.0, mu_j=-0.05, sigma_j=0.1,
    N_spatial=400, N_temporal=400,
)
_, fd_interp = fd.solve_1d_american_put()
print(f"Step 6: FD done in {time.time()-t0:.3f}s. V(100)={fd_interp([100.0])[0]:.4f}", flush=True)
print("SUCCESS", flush=True)
