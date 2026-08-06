$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
Set-Location d:\JumpPIDEONet
python experiments/run_fd_validation.py
