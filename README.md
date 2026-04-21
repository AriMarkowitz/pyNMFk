# pyNMFk

GPU-optimized NMFk implementation with a focus on robust **rank (`k`) selection**.

## Novel core

The main contribution is the selection method:

1. Perturb input matrix with bootstrap noise
2. Run NMF multiple times per candidate `k`
3. Align components across runs (Hungarian assignment on cosine similarity)
4. Compute component stability (silhouette score)
5. Compute AIC for complexity control
6. Select `k` from stability-constrained AIC behavior

This is extracted and generalized from production bioacoustics pipelines, but is
application-agnostic.

## Install

```bash
pip install -e .
```

## CLI usage

```bash
pynmfk \
  --matrix data/V_matrix.npy \
  --out-dir out/nmfk \
  --k-min 10 --k-max 100 --k-step 5 \
  --n-runs 10 --algo hals --perturb-std 0.01
```

Outputs:
- `W_global.npy` selected basis `(f, k*)`
- `nmfk_diagnostics.json` full ranking diagnostics and selection metadata

## Python API

```python
import numpy as np
from pynmfk import run_nmfk

V = np.load("data/V_matrix.npy")
W, result = run_nmfk(V, k_min=10, k_max=100, n_runs=10)
print(result.selected_k, result.selected_method)
```

## Scope

- Included: rank selection and GPU solvers
- Included: NNLS projection utilities (`nnls_single`, `nnls_batch`)
- Excluded: domain-specific audio preprocessing / dataset glue code
