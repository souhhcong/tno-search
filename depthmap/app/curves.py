"""Detection efficiency: the chance that a search finds an object, against r magnitude and distance.

Every search becomes one table, eff[distance, magnitude], on the grids AU and MAGS below.
"""
import numpy as np

MAGS = np.round(np.arange(17, 30.001, .1), 1)
AU = (45, 80, 150, 300, 600)            # the distances the map can show
TO_R = dict(r=0., VR=0., g=-.7, V=-.28, R=.1, i=.5, z=1., w=-.15, F606W=-.3, F150W2=1.)
# r = band + TO_R[band] for a typical TNO. Colours: SurveyCharacterizations colour.toml [default]; w (CFHT gri): LiDO sect. 2


def rate(au):
    """Speed on the sky at opposition, arcsec per hour, for a circular orbit."""
    return 147.8 * (1 - au**-.5) / (au - 1)


def rate_quadrature(au):
    """The same 90 degrees from the Sun, where only the object's own motion is left."""
    return 147.8 * au**-1.5


def drift(au):
    """Degrees an object moves along its orbit in a year: how fast an old search goes stale."""
    return 360 / au**1.5


def fermi(m, x):
    return 1 / (1 + np.exp(np.clip(x, -60, 60)))


def single(m, top, m50, width):
    return top / 2 * (1 - np.tanh((m - m50) / width))


def double(m, top, m50, w1, w2):
    return top / 4 * (1 - np.tanh((m - m50) / w1)) * (1 - np.tanh((m - m50) / w2))


def square(m, top, c, m50, width):
    return np.clip(top - c * np.maximum(m - 21, 0)**2, 0, 1) * fermi(m, (m - m50) / width)


def logistic(m, peak, m50, m95):
    """m95 is where the search still finds 95% of what it finds at its best."""
    return peak * fermi(m, (m - m50) / ((m50 - m95) / np.log(19)))


def table(eff, au_min=0, au_max=np.inf):
    """The same curve at every distance inside the range the search was sensitive to."""
    return np.array([np.clip(eff, 0, 1) if au_min <= au <= au_max else np.zeros(len(MAGS)) for au in AU])


def at_least(need, curves):
    """Chance of being found on at least `need` of these independent looks."""
    p = [np.ones_like(curves[0])] + [np.zeros_like(curves[0]) for _ in range(need)]
    for c in curves:
        for k in range(need, 0, -1):
            p[k] = p[k] + p[k - 1] * c if k == need else p[k] * (1 - c) + p[k - 1] * c
        p[0] = p[0] * (1 - c)
    return p[need]


def depth(eff, level=.95):
    """(magnitude, peak) for curves whose last axis is MAGS.

    peak: the share found at the bright end. magnitude: how faint the search still finds `level` of that share.
    NaN where nothing is found.
    """
    eff = np.asarray(eff, float)
    peak = eff[..., :20].max(-1)
    ok = eff >= level * peak[..., None] - 1e-9
    ok[..., 0] = True
    last = np.where(ok.all(-1), len(MAGS) - 1, np.argmin(ok, -1) - 1)
    after = np.minimum(last + 1, len(MAGS) - 1)
    a, b = (np.take_along_axis(eff, i[..., None], -1)[..., 0] for i in (last, after))
    part = np.where(a > b, (a - level * peak) / np.where(a > b, a - b, 1), 0)
    return np.where(peak > 0, MAGS[last] + .1 * np.clip(part, 0, 1), np.nan), peak
