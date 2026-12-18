"""Brightness rule with a colour allowance (exploratory, docs/rubin.md "Planet-like colours").

survey_link.brightness_p converts every band to r with fixed TNO colours (survey_link.COLOUR), so a body with other
colours, such as a methane-absorbing ice giant, reads as variable. Here each band's colour is free with a Gaussian
prior of width tau (mag) about the TNO colour, shared by all detections in that band:

    y_i = m_i - COLOUR[b_i] ~ N(mu, C),   C = diag(e_i^2) + tau^2 * [b_i == b_j],   e_i = hypot(phot_i, SPREAD)

chi2 = min over mu of (y - mu)' C^-1 (y - mu) with n - 1 degrees of freedom. tau = 0 is survey_link.brightness_p;
tau = inf compares each band only with itself (degrees of freedom: sum over bands of n_b - 1).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2

from scripts.rubin import survey_link as S

TAUS = (0.0, 0.5, 1.0, 2.0, math.inf)


def colour_p(flux, flux_err, band, tau: float) -> float:
    """Probability of the magnitudes' scatter if all come from one constant object with colours within ~tau of a TNO's."""
    mag, err = S.r_equivalent(flux, flux_err, band)
    band = np.asarray(band)
    ok = np.isfinite(mag) & np.isfinite(err)
    mag, err, band = mag[ok], err[ok], band[ok]
    if math.isinf(tau):
        c = dof = 0
        for b in set(band.tolist()):
            k = band == b
            if k.sum() < 2:
                continue
            w = 1 / err[k] ** 2
            c += float(np.sum(w * (mag[k] - np.sum(w * mag[k]) / w.sum()) ** 2))
            dof += int(k.sum()) - 1
        return 1.0 if dof == 0 else float(chi2.sf(c, dof))
    if len(mag) < 2:
        return 1.0
    cov = np.diag(err ** 2) + tau ** 2 * (band[:, None] == band[None, :])
    ci = np.linalg.inv(cov)
    one = np.ones(len(mag))
    mu = (one @ ci @ mag) / (one @ ci @ one)
    r = mag - mu
    return float(chi2.sf(float(r @ ci @ r), len(mag) - 1))
