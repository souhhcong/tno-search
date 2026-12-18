"""Convert registered, background-subtracted exposures into per-exposure psi and phi."""
import numpy as np
from scipy.ndimage import correlate


def matched(images, ivar, psfs):
    """PSFs include throughput for one common unit of source flux."""
    images, ivar, psfs = (np.asarray(x, float) for x in (images, ivar, psfs))
    if (images.ndim != 3 or images.shape != ivar.shape or psfs.ndim != 3
            or len(psfs) != len(images) or not all(d % 2 for d in psfs.shape[1:])
            or not np.isfinite(psfs).all() or np.any(psfs.sum((1,2)) <= 0)):
        raise ValueError("Expected registered images, matching inverse variance and odd PSF stamps")
    psi = np.empty_like(images)
    phi = np.empty_like(images)
    for i, (image, weight, kernel) in enumerate(zip(images, ivar, psfs)):
        valid = np.isfinite(image) & np.isfinite(weight) & (weight > 0)
        w = np.where(valid, weight, 0)
        psi[i] = correlate(np.where(valid, image, 0)*w, kernel, mode="constant")
        phi[i] = correlate(w, kernel**2, mode="constant")
        phi[i, ~valid] = 0
    return psi, phi
