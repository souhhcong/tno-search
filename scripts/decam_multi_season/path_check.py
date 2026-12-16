"""Check long paths against real KBOs and full gravity, independently of the simulator and the search.

    .venv/bin/python -B scripts/decam_multi_season/path_check.py            # tables for the simulator and the v17 path
    .venv/bin/python -B scripts/decam_multi_season/path_check.py fixture    # rebuild kbo_paths.json from the DES catalogue

full_gravity() moves an object under the Sun and the four giant planets. It shares no code with orbits.py,
but both now use the same physics, so the real reference is the catalogue: a test that shares an assumption
with the code cannot find it wrong. kbo_paths.json holds real objects from the DES six-year catalogue (Bernardinelli et al. 2022). Its
positions come from orbits fitted to DECam detections, not from single measurements.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "scripts", REPO_ROOT / "scripts" / "common" / "v9" / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.orbits import ARC, CL, draw_population, integrate_gravity, integrate_keplerian, observer_ephemeris, sun_posvel  # noqa: E402
from scripts.common.rubin_orbit import MASSES, planets  # noqa: E402

FIXTURE = Path(__file__).with_name("kbo_paths.json")
CATALOGUE = REPO_ROOT / "data" / "decam_single_season" / "validation_s1"
EPOCH = 57388.5  # of the catalogue's state vectors, MJD TDB
REF = 57702.0  # reference date of the search
TDB_UTC = 68.2 / 86400.0  # 2015-2017, good to 1 s over 2013-2019
SIGMA = 1.6 / 2.354820045  # star width in the maps, arcsec
# Nights of the five-season E1 tiles (data/decam_multi_season/multiseason_v17/e1_t-04+01).
NIGHTS = np.array([
    56943.012, 56949.021, 56957.015, 56973.121, 56980.031, 56992.040, 57002.044,  # 2014
    57329.022, 57334.195, 57339.026,  # 2015
    57682.010, 57686.015, 57694.018, 57701.033, 57708.057, 57714.052, 57719.036, 57723.123,  # 2016
    57985.221, 57990.238, 58064.021, 58071.033, 58076.052,  # 2017
    58372.260, 58401.045, 58431.106, 58450.177,  # 2018
])
SEASON = np.floor((NIGHTS - 56800.0) / 365.25).astype(int) + 2014
TILE = (6.965169235695706, -42.842933333333335)


def _force(t: float, y: np.ndarray) -> np.ndarray:
    d = planets()(t) - y[:3]
    return np.r_[y[3:], (MASSES[:, None] * d / np.linalg.norm(d, axis=1)[:, None] ** 3).sum(0)]


def _orbit(state, epoch: float, lo: float, hi: float):
    back, ahead = (
        solve_ivp(_force, (epoch, end), np.asarray(state, dtype=float), dense_output=True, rtol=1e-11, atol=1e-13).sol
        for end in (min(epoch, lo) - 15.0, max(epoch, hi) + 1.0)
    )
    return lambda t: (back if t < epoch else ahead)(t)


def state_at(state, epoch: float, when: float) -> np.ndarray:
    """Barycentric position and velocity (AU, AU/day) moved from one date to another."""
    return _orbit(state, epoch, when, when)(when)


def full_gravity(state, epoch: float, mjd_utc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RA and Dec seen from CTIO, with light travel time. Epoch is MJD TDB."""
    mjd_utc = np.atleast_1d(np.asarray(mjd_utc, dtype=float))
    when = mjd_utc + TDB_UTC
    seen_from = observer_ephemeris(mjd_utc)[0]
    orbit = _orbit(state, epoch, when.min(), when.max())
    out = np.empty((len(when), 3))
    for k, t in enumerate(when):
        delay = 0.0
        for _ in range(4):
            out[k] = orbit(t - delay)[:3] - seen_from[k]
            delay = np.linalg.norm(out[k]) / CL
    return np.degrees(np.arctan2(out[:, 1], out[:, 0])) % 360.0, np.degrees(np.arcsin(out[:, 2] / np.linalg.norm(out, axis=1)))


def simulator(state, epoch: float, mjd_utc: np.ndarray, ref: float = REF, mode: str = "gravity") -> tuple[np.ndarray, np.ndarray]:
    """Where orbits.py puts an object that has this state, started from the search's reference date."""
    at = state_at(state, epoch, ref + TDB_UTC)
    obs, sun = observer_ephemeris(mjd_utc)
    if mode == "gravity":
        return integrate_gravity(at[:3], at[3:], ref, mjd_utc, obs)
    return integrate_keplerian(at[:3], at[3:], ref, mjd_utc, obs, sun, *sun_posvel(ref))


def separation(a, b) -> np.ndarray:
    """Distance in arcsec between two (ra, dec) tracks."""
    east = ((np.asarray(a[0]) - b[0] + 180.0) % 360.0 - 180.0) * np.cos(np.radians(b[1]))
    return np.hypot(east, np.asarray(a[1]) - b[1]) * 3600.0


def plane(ra, dec, centre=TILE) -> np.ndarray:
    """East and north offsets (arcsec) on the tile's flat map."""
    a, d, a0, d0 = (np.radians(v) for v in (ra, dec, *centre))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    east = np.cos(d) * np.sin(a - a0) / c
    north = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c
    return np.stack([east, north], axis=-1) * ARC


def search_path_error(xy: np.ndarray, mjd: np.ndarray, centre=TILE, ref: float = REF, version: str = "v18") -> np.ndarray:
    """Arcsec between a track and the closest path that a version's linker can describe.

    v17's path is position + parallax / distance + speed x time, so its fit is exact least squares.
    v18's is taken from v18_search.path, the formula the search itself reports.
    """
    if version == "v18":
        from scipy.optimize import least_squares

        from decam_multi_season.v18_search import path

        unit = np.array([1.0, 1.0, 1e-5, 1e-3, 1e-3, 1e-7])

        def miss(p):
            e0, n0, inv, ve, vn, w = p * unit
            return (path(dict(e0=e0, n0=n0, dist_au=1.0 / inv, ve=ve, vn=vn, w=w), mjd, ref, *centre) - xy).ravel()

        fits = [least_squares(miss, np.array([*xy[np.abs(mjd - ref).argmin()], 1.0 / d, 0.0, 0.0, 0.0]) / unit) for d in (200.0, 600.0)]
        return np.hypot(*min(fits, key=lambda f: f.cost).fun.reshape(-1, 2).T)
    from decam_multi_season.v13_multiseason import _offsets_custom

    par = _offsets_custom(mjd, ref, 1.0 / 500.0, (0.0, 0.0), False, tile_ra=centre[0], tile_dec=centre[1], ref_mjd=ref) * 500.0
    n, dt = len(mjd), mjd - ref
    A = np.zeros((2 * n, 5))
    A[:n, 0] = A[n:, 1] = 1.0
    A[:n, 2], A[n:, 2] = par.T
    A[:n, 3] = A[n:, 4] = dt
    A /= (scale := np.linalg.norm(A, axis=0))
    fit = np.linalg.lstsq(A, np.concatenate(xy.T), rcond=None)[0]
    return np.hypot(*(xy - (A @ fit).reshape(2, n).T).T)


def signal_kept(error: np.ndarray) -> float:
    """Share of a faint object's signal left when the path misses by these distances (arcsec)."""
    return float(np.exp(-(np.asarray(error) ** 2) / (4.0 * SIGMA**2)).mean())


def distant_orbits(n: int, near: float, far: float, seed: int = 20261214) -> list[np.ndarray]:
    """Full-gravity tracks of random bound orbits on the nights of a five-season tile."""
    pop = draw_population(
        n=n, seed=seed, field_ra=TILE[0], field_dec=TILE[1], mjd_ref=REF, exp_keys=["x"], mjds=np.array([REF]),
        bands=["r"], dist_range=(near, far), astrom_jitter_arcsec=0.0,
    )
    return [plane(*full_gravity(np.r_[f["r0_au"], f["v0_au_d"]], REF + TDB_UTC, NIGHTS)) for f in pop["fakes"]]


def load_kbos() -> list[dict]:
    return json.loads(FIXTURE.read_text())["objects"]


def make_fixture() -> None:
    """Objects seen before 2015 and after 2017.5 on 8+ nights: the 6 farthest, and 6 spread evenly in distance."""
    import h5py
    from astropy.io import fits

    cat = fits.open(CATALOGUE / "des_orbits.fits")[1].data
    rows = []
    for c in cat:
        name = str(c["MPC"]).strip()
        with h5py.File(CATALOGUE / "des_y6" / (name.replace(" ", "").replace("/", "") + ".hdf5")) as h:
            d = np.sort(h["data"][:], order="TDB")
        mjd = 51544.5 + 365.25 * d["TDB"] - TDB_UTC
        _, first = np.unique(np.floor(mjd - 0.625), return_index=True)
        if len(first) < 8 or mjd[0] > 57023.0 or mjd[-1] < 57935.0:
            continue
        state = [float(c[k]) for k in ("x", "y", "z")] + [float(c[k]) / 365.25 for k in ("vx", "vy", "vz")]
        rows.append(dict(
            name=name, dist_au=round(float(c["d"]), 2), state=state,
            mjd=[round(float(v), 6) for v in mjd[first]],
            ra=[round(float(v), 8) for v in d["RA"][first]], dec=[round(float(v), 8) for v in d["DEC"][first]],
        ))
    rows.sort(key=lambda r: -r["dist_au"])
    rest = rows[6:]
    keep = rows[:6] + [rest[int(i)] for i in np.linspace(0, len(rest) - 1, 6)]
    note = "Real objects from the DES six-year catalogue, github.com/bernardinelli/des_tno_catalog. State: barycentric AU and AU/day at MJD 57388.5 TDB."
    FIXTURE.write_text(json.dumps(dict(note=note, eligible=len(rows), objects=keep), indent=1) + "\n")
    print(f"{len(keep)} of {len(rows)} eligible objects written to {FIXTURE.name}")


def report() -> None:
    print("Real KBOs, largest miss in arcsec from the catalogue position, 2013-2019")
    print(f"  {'object':12s} {'AU':>6s} {'nights':>6s}  {'full gravity':>12s}  {'simulator, gravity':>18s}  {'simulator, sun (old)':>20s}")
    for k in load_kbos():
        mjd, sky = np.array(k["mjd"]), (np.array(k["ra"]), np.array(k["dec"]))
        good = separation(full_gravity(k["state"], EPOCH, mjd), sky).max()
        new, old = (separation(simulator(k["state"], EPOCH, mjd, mode=m), sky).max() for m in ("gravity", "sun"))
        print(f"  {k['name']:12s} {k['dist_au']:6.1f} {len(mjd):6d}  {good:12.3f}  {new:18.3f}  {old:20.2f}")
    print("\nsearch paths against full gravity, best possible fit on the nights of a five-season tile")
    print(f"  {'AU':>9s}  median error by season 2014-2018 (arcsec)   signal kept: median, worst 5%")
    for near, far in ((180, 250), (250, 400), (400, 800), (800, 2000)):
        tracks = distant_orbits(100, near, far)
        for version in ("v17", "v18"):
            err = np.array([search_path_error(t, NIGHTS, version=version) for t in tracks])
            kept = [signal_kept(e) for e in err]
            seasons = " ".join(f"{np.median(err[:, SEASON == s]):6.2f}" for s in range(2014, 2019))
            print(f"  {near:4d}-{far:<4d}  {seasons}   {version}    {np.median(kept):.3f}  {np.percentile(kept, 5):.3f}")


if __name__ == "__main__":
    make_fixture() if sys.argv[1:] == ["fixture"] else report()
