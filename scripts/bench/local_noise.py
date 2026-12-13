"""Give noisy patches of each nightly map less weight, measured from the map itself.

Matched-filter maps are scaled so that blank sky has unit scatter over the whole
map. Around bright stars the glow and spikes change with the seeing, so the real
scatter there is several times larger and stacks of it look like detections.
For every pixel and night this measures the mean and scatter of the signal-to-
noise map in a square ring around it, then rescales psi and phi to match. The
ring leaves out the centre, so a source never lowers its own score.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage


def local_stats(snr: np.ndarray, good: np.ndarray, outer: int, inner: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of snr in the ring between two square windows (odd widths in pixels)."""

    def ring(a: np.ndarray) -> np.ndarray:
        a = a.astype(np.float64)
        return (
            ndimage.uniform_filter(a, outer, mode="constant") * outer**2
            - ndimage.uniform_filter(a, inner, mode="constant") * inner**2
        )

    n = np.maximum(ring(good), 1e-6)
    x = np.where(good, snr, 0.0)
    mean = ring(x) / n
    var = np.maximum(ring(x * x) / n - mean**2, 0.0)
    few = n < 0.1 * (outer**2 - inner**2)
    mean[few], var[few] = 0.0, 1.0
    return mean, var


def normalize_local(
    psi: np.ndarray,
    phi: np.ndarray,
    pix: float = 0.5,
    outer_arcsec: float = 20.0,
    inner_arcsec: float = 6.0,
    slack: float = 1.3,
    level: bool = True,
    threads: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Return rescaled copies. Variance up to `slack` counts as chance and is left alone.

    level=True also subtracts the ring mean where the variance is above the slack,
    so a smooth glow cannot add up over nights.
    """
    outer, inner = (2 * int(round(a / pix / 2)) + 1 for a in (outer_arcsec, inner_arcsec))
    psi_out, phi_out = np.empty_like(psi), np.empty_like(phi)

    def night(k: int) -> None:
        good = phi[k] > 0
        root = np.sqrt(np.where(good, phi[k], 1.0))
        snr = np.where(good, psi[k] / root, 0.0)
        mean, var = local_stats(snr, good, outer, inner)
        excess = np.maximum(var / slack, 1.0)
        if level:
            snr = snr - np.where(excess > 1.0, mean, 0.0)
        phi_out[k] = np.where(good, phi[k] / excess, 0.0)
        psi_out[k] = np.where(good, snr * root / excess, 0.0)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(night, range(len(psi))))
    return psi_out, phi_out
