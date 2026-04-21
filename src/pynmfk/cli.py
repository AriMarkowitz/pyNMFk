from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .selection import format_results_table, run_nmfk, save_selection_result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="pyNMFk: GPU-optimized NMFk rank selection")
    p.add_argument("--matrix", type=str, required=True, help="Path to V matrix .npy (shape: f x T)")
    p.add_argument("--out-dir", type=str, default="pynmfk_output", help="Output directory")
    p.add_argument("--k-min", type=int, default=10)
    p.add_argument("--k-max", type=int, default=100)
    p.add_argument("--k-step", type=int, default=5)
    p.add_argument("--n-runs", type=int, default=10)
    p.add_argument("--max-iter", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--perturb-std", type=float, default=0.01)
    p.add_argument("--algo", type=str, default="hals", choices=["hals", "halsvar", "mu", "bpp"])
    p.add_argument("--silhouette-min", type=float, default=0.5)
    p.add_argument("--cpu", action="store_true", help="Force CPU mode")
    return p


def main() -> None:
    args = build_parser().parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    V = np.load(args.matrix)

    W, result = run_nmfk(
        V,
        k_min=args.k_min,
        k_max=args.k_max,
        k_step=args.k_step,
        n_runs=args.n_runs,
        max_iter=args.max_iter,
        seed=args.seed,
        perturb_std=args.perturb_std,
        algo=args.algo,
        use_gpu=not args.cpu,
        silhouette_min=args.silhouette_min,
    )

    np.save(out_dir / "W_global.npy", W)
    save_selection_result(result, out_dir / "nmfk_diagnostics.json")

    print("\nNMFk results")
    print(format_results_table(result.results))
    print()
    print(f"Selected k={result.selected_k}")
    print(f"Selection method={result.selected_method}")
    print(f"Saved: {out_dir / 'W_global.npy'}")
    print(f"Saved: {out_dir / 'nmfk_diagnostics.json'}")


if __name__ == "__main__":
    main()
