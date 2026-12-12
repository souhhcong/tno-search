"""Reject narrow positive impulses before PSF matching on calibrated native CCDs."""

import numpy as np


def mask_impulses(image, fwhm):
    # Do not classify poorly sampled stars or masked neighborhoods.
    if not np.isfinite(fwhm) or fwhm < 2.8:
        return 0
    sample = image[::9, ::9]
    median = np.nanmedian(sample)
    noise = 1.4826 * np.nanmedian(np.abs(sample - median))
    if not np.isfinite(noise) or noise <= 0:
        return 0
    y, x = np.nonzero(image[3:-3, 3:-3] > median + 10 * noise)
    y, x = y + 3, x + 3
    size = 0
    # Compare nearby flux with the core on both axes. A thin column or
    # a single-pixel strike lacks the support of a seeing-limited source.
    hits = []
    for j in range(0, len(y), 8192):
        a, b = y[j : j + 8192], x[j : j + 8192]
        dy, dx = np.mgrid[-3:4, -3:4]
        cut = image[a[:, None, None] + dy, b[:, None, None] + dx]
        peak = cut[:, 3, 3]
        bg = np.median(cut[:, np.maximum(abs(dy), abs(dx)) == 3], axis=1)
        cross = (
            np.stack([cut[:, 3, 2] + cut[:, 3, 4], cut[:, 2, 3] + cut[:, 4, 3]], axis=1)
            / 2
        )
        narrow = (cross.min(1) - bg < 0.32 * (peak - bg)) & (
            cross.mean(1) - bg < 0.50 * (peak - bg)
        )
        # Split-pixel strikes can have a strong immediate neighbor. Check
        # whether the surrounding two-pixel ring is essentially empty.
        wings = cut[:, np.maximum(abs(dy), abs(dx)) == 2].mean(1) - bg
        compact = (
            (fwhm >= 3.5)
            & (peak - bg > 15 * noise)
            & (wings < 0.085 * (peak - bg))
            & (cross.mean(1) - bg < 0.64 * (peak - bg))
        )
        keep = (
            (peak == np.max(cut[:, 2:5, 2:5], axis=(1, 2)))
            & (peak - bg > 10 * noise)
            & (narrow | compact)
        )
        hits.append((a[keep], b[keep]))
    for a, b in hits:
        dy, dx = np.mgrid[-2:3, -2:3]
        image[a[:, None, None] + dy, b[:, None, None] + dx] = np.nan
        size += len(a)
    return size
