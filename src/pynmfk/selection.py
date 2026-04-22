"""Core NMFk rank-selection logic.

This module implements the NMFk rank selection strategy, matching the
canonical NMFk.jl (SmartTensors) algorithm:

  1) Bootstrap perturb input matrix
  2) Run NMF repeatedly for each candidate rank k
  3) Align components across runs (Hungarian assignment)
  4) Cluster silhouettes per component; robustness = min across clusters
  5) (Legacy) AIC penalty — not used by the canonical rule, kept for diagnostics
  6) Select the LARGEST k whose robustness exceeds a cutoff (default 0.5).
     If none pass and strict=False, fall back to max-robustness k.

The legacy AIC-based selector remains available via selection="aic_stable"
for backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_samples, silhouette_score

from .solvers import run_nmf


@dataclass
class KResult:
    k: int
    mean_relative_error: float
    std_relative_error: float
    silhouette: float             # legacy: mean silhouette across aligned components
    robustness: float             # NMFk.jl: min cluster silhouette (conservative)
    aic: float
    cluster_silhouettes: list[float] = field(default_factory=list)


@dataclass
class SelectionResult:
    selected_k: int
    selected_method: str
    selected_robustness: float
    selected_silhouette: float
    selected_aic: float
    selected_error: float
    results: list[KResult]

    def to_dict(self) -> dict:
        return {
            "selected_k": self.selected_k,
            "selected_method": self.selected_method,
            "selected_robustness": self.selected_robustness,
            "selected_silhouette": self.selected_silhouette,
            "selected_aic": self.selected_aic,
            "selected_error": self.selected_error,
            "results": [asdict(r) for r in self.results],
        }


def compute_cluster_silhouettes(W_runs: list[np.ndarray]) -> np.ndarray:
    """Per-cluster silhouettes on aligned component vectors (cosine).

    This is the primitive the canonical NMFk.jl selector uses: each run's W
    columns are aligned to run-0 using Hungarian matching on cosine
    similarity, producing k clusters of size ``len(W_runs)``. Silhouette
    is then computed per-cluster (mean over each cluster's samples).

    NMFk.jl defines ``robustness = min(cluster_silhouettes)`` — a single
    unstable component drags the whole k down.
    """
    if len(W_runs) < 2:
        return np.ones(W_runs[0].shape[1], dtype=np.float64)

    k = W_runs[0].shape[1]
    W_ref = W_runs[0]
    W_ref_n = W_ref / (np.linalg.norm(W_ref, axis=0, keepdims=True) + 1e-10)

    aligned_columns: list[list[np.ndarray]] = [[] for _ in range(k)]
    for W in W_runs:
        Wn = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-10)
        cos_sim = W_ref_n.T @ Wn
        row_ind, col_ind = linear_sum_assignment(-cos_sim)
        for ref_j, run_j in zip(row_ind, col_ind):
            aligned_columns[ref_j].append(Wn[:, run_j])

    vectors, labels = [], []
    for j in range(k):
        for vec in aligned_columns[j]:
            vectors.append(vec)
            labels.append(j)
    X = np.asarray(vectors)
    y = np.asarray(labels)
    if len(np.unique(y)) < 2 or len(X) <= k:
        return np.ones(k, dtype=np.float64)

    samp = silhouette_samples(X, y, metric="cosine")
    per_cluster = np.zeros(k, dtype=np.float64)
    for j in range(k):
        sj = samp[y == j]
        per_cluster[j] = float(sj.mean()) if sj.size > 0 else 1.0
    return per_cluster


def compute_silhouette_stability(W_runs: list[np.ndarray]) -> float:
    """Legacy wrapper: returns the MEAN cluster silhouette (one scalar).

    Kept for backward compatibility with older callers. New code should
    use ``compute_cluster_silhouettes`` and take ``.min()`` for the
    NMFk.jl robustness score.
    """
    return float(compute_cluster_silhouettes(W_runs).mean())


def compute_aic(V: np.ndarray, W: np.ndarray, H: np.ndarray, k: int) -> float:
    """AIC over NMF reconstruction.

    AIC = n * ln(RSS / n) + 2p
      n = f * T
      p = k * (f + T)
    """
    f, T = V.shape
    n = f * T
    rss = np.sum((V - W @ H) ** 2)
    p = k * (f + T)
    return float(n * np.log(rss / n + 1e-10) + 2 * p)


def _candidate_ks(k_min: int, k_max: int, k_step: int, f: int, T: int) -> list[int]:
    max_k = min(k_max, f, T)
    if max_k < k_min:
        raise ValueError(f"Invalid k range after clamping: k_min={k_min}, k_max={max_k}")
    return [k for k in range(k_min, max_k + 1, k_step)]


def _select_k_nmfk(results: list[KResult], cutoff: float,
                    strict: bool) -> tuple[KResult, str]:
    """Canonical NMFk.jl: largest k with robustness > cutoff.

    If none pass and strict=False, pick the k with maximum robustness.
    If strict=True and none pass, still returns the max-robustness k
    (tagged with method="nmfk_degraded") so the caller gets a usable W.
    NMFk.jl's strict=True returns nothing; we return a degraded result
    because most Python callers expect a W matrix, not None.
    """
    passing = [r for r in results if r.robustness > cutoff]
    if passing:
        best = max(passing, key=lambda r: r.k)
        return best, "nmfk_largest_stable"
    if not strict:
        best = max(results, key=lambda r: r.robustness)
        return best, "nmfk_max_robustness_fallback"
    best = max(results, key=lambda r: r.robustness)
    return best, "nmfk_degraded"


def _select_k_aic_stable(results: list[KResult],
                          silhouette_min: float) -> tuple[KResult, str]:
    """Legacy selector: AIC minimum among silhouette-stable candidates."""
    stable = [r for r in results if r.silhouette >= silhouette_min]
    if not stable:
        stable = results

    aic_values = [r.aic for r in stable]
    min_idx = int(np.argmin(aic_values))

    if min_idx == len(stable) - 1:
        best = max(stable, key=lambda r: r.silhouette)
        return best, "silhouette_fallback_aic_boundary"

    if min_idx == 0:
        return stable[min_idx], "aic_minimum_at_lower_boundary"

    return stable[min_idx], "aic_interior_minimum"


def _select_k_from_results(results: list[KResult], silhouette_min: float,
                            selection: str = "nmfk",
                            strict: bool = True) -> tuple[KResult, str]:
    """Dispatch to the requested selection rule.

    selection:
      "nmfk"        — canonical NMFk.jl: largest k with robustness > cutoff.
      "aic_stable"  — legacy: AIC minimum among silhouette-stable candidates.
    """
    if selection == "nmfk":
        return _select_k_nmfk(results, cutoff=silhouette_min, strict=strict)
    if selection == "aic_stable":
        return _select_k_aic_stable(results, silhouette_min=silhouette_min)
    raise ValueError(f"Unknown selection: {selection!r}")


def run_nmfk(
    V: np.ndarray,
    k_min: int = 10,
    k_max: int = 100,
    k_step: int = 5,
    n_runs: int = 10,
    max_iter: int = 500,
    seed: int = 42,
    perturb_std: float = 0.01,
    algo: str = "hals",
    use_gpu: bool = True,
    silhouette_min: float = 0.5,
    selection: str = "nmfk",
    strict: bool = True,
) -> tuple[np.ndarray, SelectionResult]:
    """Run full NMFk rank selection and return selected W + diagnostics.

    Parameters
    ----------
    selection : {"nmfk", "aic_stable"}
        "nmfk" (default) — canonical NMFk.jl rule: largest k whose
        robustness (= min cluster silhouette) exceeds ``silhouette_min``.
        "aic_stable" — legacy rule: AIC minimum over silhouette-stable ks.
    strict : bool
        Only used by "nmfk". If True and no k passes the cutoff, return
        the max-robustness k tagged as degraded. If False, return the
        max-robustness k without a degraded tag. NMFk.jl's strict=True
        returns nothing, which we can't do in Python (callers need a W).
    silhouette_min : float
        Cutoff for the selection rule. For "nmfk" this is the robustness
        threshold; for "aic_stable" it filters the AIC candidates.
    """
    V = np.asarray(V, dtype=np.float32)
    if np.any(V < 0):
        raise ValueError("NMF requires non-negative V")

    f, T = V.shape
    k_values = _candidate_ks(k_min, k_max, k_step, f, T)

    results: list[KResult] = []
    best_W_per_k: dict[int, np.ndarray] = {}

    for k in k_values:
        W_runs: list[np.ndarray] = []
        errs: list[float] = []
        best_err = float("inf")
        best_W = None
        best_H = None

        for i in range(n_runs):
            rng = np.random.RandomState(seed + i)
            noise = perturb_std * V.mean() * rng.randn(f, T).astype(np.float32)
            V_pert = np.maximum(V + noise, 1e-10)

            W, H, _ = run_nmf(
                V_pert,
                k=k,
                algo=algo,
                max_iter=max_iter,
                seed=seed + i,
                use_gpu=use_gpu,
            )

            rel_err = float(np.linalg.norm(V - W @ H, "fro") / (np.linalg.norm(V, "fro") + 1e-10))
            W_runs.append(W)
            errs.append(rel_err)

            if rel_err < best_err:
                best_err = rel_err
                best_W = W
                best_H = H

        if best_W is None or best_H is None:
            continue

        cluster_sils = compute_cluster_silhouettes(W_runs)
        mean_sil = float(cluster_sils.mean())
        robustness = float(cluster_sils.min())
        aic = compute_aic(V, best_W, best_H, k)

        results.append(
            KResult(
                k=k,
                mean_relative_error=float(np.mean(errs)),
                std_relative_error=float(np.std(errs)),
                silhouette=mean_sil,
                robustness=robustness,
                aic=float(aic),
                cluster_silhouettes=cluster_sils.tolist(),
            )
        )
        best_W_per_k[k] = best_W

    if not results:
        raise RuntimeError("No successful NMF fits across candidate k values")

    chosen, method = _select_k_from_results(
        results, silhouette_min=silhouette_min,
        selection=selection, strict=strict,
    )
    selected_W = best_W_per_k[chosen.k]

    summary = SelectionResult(
        selected_k=chosen.k,
        selected_method=method,
        selected_robustness=chosen.robustness,
        selected_silhouette=chosen.silhouette,
        selected_aic=chosen.aic,
        selected_error=chosen.mean_relative_error,
        results=results,
    )
    return selected_W, summary


def save_selection_result(result: SelectionResult, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(result.to_dict(), f, indent=2)


def format_results_table(results: Iterable[KResult]) -> str:
    rows = list(results)
    header = (
        f"{'k':>5} | {'Error':>12} | {'Robustness':>12} | "
        f"{'MeanSil':>10} | {'AIC':>14}"
    )
    line = "-" * len(header)
    body = [
        f"{r.k:>5} | {r.mean_relative_error:>12.4f} | {r.robustness:>12.4f} | "
        f"{r.silhouette:>10.4f} | {r.aic:>14.1f}"
        for r in rows
    ]
    return "\n".join([header, line, *body])
