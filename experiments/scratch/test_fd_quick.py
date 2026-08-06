"""Quick diagnostic: test FiniteDifferencePIDESolver with minimal grid."""
import os, sys, time
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

print("Importing FiniteDifferencePIDESolver...", flush=True)
from src.solvers import FiniteDifferencePIDESolver
print("Import OK", flush=True)

# Test with very small grid first
print("Testing N=20 grid...", flush=True)
t0 = time.time()
fd_small = FiniteDifferencePIDESolver(
    K=100.0, T=1.0, r=0.05, q=0.02, sigma=0.2,
    intensity=1.0, mu_j=-0.05, sigma_j=0.1,
    N_spatial=20, N_temporal=20
)
S, interp = fd_small.solve_1d_american_put()
print(f"  N=20 done in {time.time()-t0:.2f}s. V(S=100) = {interp([100.0])[0]:.4f}", flush=True)

# Test with medium grid
print("Testing N=100 grid...", flush=True)
t0 = time.time()
fd_med = FiniteDifferencePIDESolver(
    K=100.0, T=1.0, r=0.05, q=0.02, sigma=0.2,
    intensity=1.0, mu_j=-0.05, sigma_j=0.1,
    N_spatial=100, N_temporal=100
)
S, interp = fd_med.solve_1d_american_put()
print(f"  N=100 done in {time.time()-t0:.2f}s. V(S=100) = {interp([100.0])[0]:.4f}", flush=True)

# Test with full grid
print("Testing N=400 grid (full)...", flush=True)
t0 = time.time()
fd_full = FiniteDifferencePIDESolver(
    K=100.0, T=1.0, r=0.05, q=0.02, sigma=0.2,
    intensity=1.0, mu_j=-0.05, sigma_j=0.1,
    N_spatial=400, N_temporal=400
)
S, interp = fd_full.solve_1d_american_put()
print(f"  N=400 done in {time.time()-t0:.2f}s. V(S=100) = {interp([100.0])[0]:.4f}", flush=True)

import numpy as np
S_test = np.array([60., 70., 80., 90., 95., 100., 105., 110., 120., 140.])
print("FD reference values:")
for s, v in zip(S_test, interp(S_test)):
    print(f"  S={s:5.0f}: V={v:.4f}")
print("DONE", flush=True)
