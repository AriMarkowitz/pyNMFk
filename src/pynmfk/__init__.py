"""pyNMFk: GPU-optimized NMFk with robust rank selection.

Primary API:
    from pynmfk import run_nmfk
"""

from .selection import (
    KResult,
    SelectionResult,
    compute_aic,
    compute_cluster_silhouettes,
    compute_silhouette_stability,
    format_results_table,
    run_nmfk,
    save_selection_result,
)
from .solvers import nnls_batch, nnls_single, run_nmf

__all__ = [
    "KResult",
    "SelectionResult",
    "compute_aic",
    "compute_cluster_silhouettes",
    "compute_silhouette_stability",
    "format_results_table",
    "run_nmfk",
    "save_selection_result",
    "run_nmf",
    "nnls_single",
    "nnls_batch",
]
