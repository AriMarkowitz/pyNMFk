import numpy as np

from pynmfk.selection import compute_aic, compute_silhouette_stability


def test_compute_aic_finite():
    rng = np.random.default_rng(0)
    V = np.abs(rng.normal(size=(8, 20))).astype(np.float32)
    W = np.abs(rng.normal(size=(8, 3))).astype(np.float32)
    H = np.abs(rng.normal(size=(3, 20))).astype(np.float32)
    aic = compute_aic(V, W, H, k=3)
    assert np.isfinite(aic)


def test_silhouette_stability_bounds():
    rng = np.random.default_rng(1)
    runs = [np.abs(rng.normal(size=(8, 4))).astype(np.float32) for _ in range(3)]
    s = compute_silhouette_stability(runs)
    assert -1.0 <= s <= 1.0
