"""GPU-accelerated NMF solvers and NNLS projection.

Wraps nmf-torch (pip install nmf-torch) for the NMF forward pass and provides
custom multiplicative-update NNLS routines for fast projection.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import torch


# ---------------------------------------------------------------------------
# NMF forward (rank-k factorisation)
# ---------------------------------------------------------------------------

def run_nmf(
    V: np.ndarray,
    k: int,
    algo: str = "hals",
    max_iter: int = 500,
    seed: int = 42,
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Factorise V ≈ W @ H using nmf-torch.

    Parameters
    ----------
    V:
        Non-negative input matrix of shape ``(f, T)``
        (frequencies × frames / samples).
    k:
        Target rank.
    algo:
        Solver passed to nmf-torch — ``"hals"`` (default), ``"halsvar"``,
        ``"mu"``, or ``"bpp"``.
    max_iter:
        Maximum number of iterations.
    seed:
        Random seed passed to nmf-torch.
    use_gpu:
        Use CUDA if available, otherwise fall back to CPU silently.

    Returns
    -------
    W : ndarray (f, k)
    H : ndarray (k, T)
    relative_error : float
        Frobenius reconstruction error divided by ``||V||_F``.
    """
    try:
        from nmf import run_nmf as _nmf_torch_run
    except ImportError as exc:
        raise ImportError(
            "nmf-torch is required: pip install nmf-torch"
        ) from exc

    # nmf-torch expects (samples, features) = (T, f) = V.T
    Vt = V.T.astype(np.float32)

    _use_gpu = use_gpu and torch.cuda.is_available()

    # nmf-torch prints "Use GPU mode." + a loss line every 10 iterations.
    # Across a typical NMFk sweep that's thousands of lines of noise; swallow.
    with contextlib.redirect_stdout(io.StringIO()):
        H_nmf, W_nmf, _err = _nmf_torch_run(
            Vt,
            n_components=k,
            algo=algo,
            batch_max_iter=max_iter,
            random_state=seed,
            use_gpu=_use_gpu,
            init="nndsvdar",
            beta_loss="frobenius",
        )

    # Convert back to (f, k) / (k, T) convention
    W = (W_nmf.T if not isinstance(W_nmf, np.ndarray) else W_nmf.T)
    H = (H_nmf.T if not isinstance(H_nmf, np.ndarray) else H_nmf.T)

    if isinstance(W, torch.Tensor):
        W = W.cpu().numpy()
        H = H.cpu().numpy()

    V_norm = np.linalg.norm(V, "fro")
    recon_error = np.linalg.norm(V - W @ H, "fro") / (V_norm + 1e-10)

    return W, H, float(recon_error)


# ---------------------------------------------------------------------------
# NNLS projection (GPU multiplicative updates)
# ---------------------------------------------------------------------------

def nnls_single(
    W: torch.Tensor,
    V: torch.Tensor,
    max_iter: int = 200,
    tol: float = 1e-6,
    check_every: int = 20,
) -> torch.Tensor:
    """Solve min_{H>=0} ||V - W H||_F via multiplicative updates.

    Parameters
    ----------
    W : Tensor (f, k)
    V : Tensor (f, T)

    Returns
    -------
    H : Tensor (k, T)
    """
    eps = 1e-10
    k, T = W.shape[1], V.shape[1]
    H = torch.rand(k, T, device=W.device, dtype=W.dtype) * 0.01 + eps

    WtW = W.T @ W       # (k, k)
    WtV = W.T @ V       # (k, T)

    for it in range(max_iter):
        H_prev = H
        H = H * (WtV / (WtW @ H + eps))
        if (it + 1) % check_every == 0:
            delta = (H - H_prev).norm() / (H.norm() + eps)
            if delta < tol:
                break

    return H


def nnls_batch(
    W: torch.Tensor,
    V_batch: torch.Tensor,
    max_iter: int = 200,
    tol: float = 1e-6,
    check_every: int = 20,
) -> torch.Tensor:
    """Solve NNLS for a batch of observation matrices simultaneously.

    Parameters
    ----------
    W       : Tensor (f, k)
    V_batch : Tensor (B, f, T)

    Returns
    -------
    H_batch : Tensor (B, k, T)
    """
    eps = 1e-10
    B, f, T = V_batch.shape
    k = W.shape[1]

    H = torch.rand(B, k, T, device=W.device, dtype=W.dtype) * 0.01 + eps

    WtW = W.T @ W                                           # (k, k)
    WtV = torch.bmm(W.T.unsqueeze(0).expand(B, -1, -1), V_batch)  # (B, k, T)
    WtW_B = WtW.unsqueeze(0).expand(B, -1, -1)             # (B, k, k)

    for it in range(max_iter):
        H_prev = H
        H = H * (WtV / (torch.bmm(WtW_B, H) + eps))
        if (it + 1) % check_every == 0:
            delta = (
                (H - H_prev).reshape(B, -1).norm(dim=1).max()
                / (H.reshape(B, -1).norm(dim=1).max() + eps)
            )
            if delta < tol:
                break

    return H
