"""Minimal example: run pyNMFk on a precomputed matrix V.npy."""

from pathlib import Path
import numpy as np

from pynmfk import run_nmfk, save_selection_result


def main() -> None:
    matrix_path = Path("V_matrix.npy")
    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)

    V = np.load(matrix_path)
    W, result = run_nmfk(
        V,
        k_min=10,
        k_max=80,
        k_step=5,
        n_runs=8,
        max_iter=500,
        perturb_std=0.01,
        algo="hals",
        use_gpu=True,
    )

    np.save(out_dir / "W_global.npy", W)
    save_selection_result(result, out_dir / "nmfk_diagnostics.json")
    print(f"Selected k={result.selected_k} via {result.selected_method}")


if __name__ == "__main__":
    main()
