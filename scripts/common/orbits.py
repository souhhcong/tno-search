"""True 3D Keplerian orbit integrator and realistic distant-body population generator."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
from astropy import constants as C
from astropy import units as u
from astropy.coordinates import (
    EarthLocation,
    get_body_barycentric,
    get_body_barycentric_posvel,
)
from astropy.time import Time
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

MU = float(C.GM_sun.to_value(u.au**3 / u.day**2))
CL = float(C.c.to_value(u.au / u.day))
ARC = 206264.80624709636
CTIO = EarthLocation.from_geodetic(-70.80653 * u.deg, -30.16967 * u.deg, 2215.0 * u.m)


def basis(ra_deg: float, dec_deg: float) -> np.ndarray:
    """Return 3x3 orthonormal basis rows [east, north, radial] at (ra_deg, dec_deg)."""
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    u0 = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    e = np.array([-np.sin(a), np.cos(a), 0.0])
    n = np.cross(u0, e)
    return np.vstack([e, n, u0])


def observer_ephemeris(mjds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute CTIO topocentric barycentric positions and Sun barycentric positions (AU)."""
    t = Time(np.atleast_1d(np.asarray(mjds, dtype=float)), format="mjd", scale="utc")
    t.delta_ut1_utc = 0.0
    gcrs = CTIO.get_gcrs_posvel(t)[0].xyz.to_value(u.au).T
    earth = get_body_barycentric("earth", t).xyz.to_value(u.au).T
    sun = get_body_barycentric("sun", t).xyz.to_value(u.au).T
    return earth + gcrs, sun


def sun_posvel(ref_mjd: float) -> tuple[np.ndarray, np.ndarray]:
    """Return Sun barycentric (pos_au, vel_au_per_day) at ref_mjd."""
    t = Time(float(ref_mjd), format="mjd", scale="utc")
    pos, vel = get_body_barycentric_posvel("sun", t)
    return pos.xyz.to_value(u.au), vel.xyz.to_value(u.au / u.day)


def integrate_keplerian(
    r0: np.ndarray,
    v0: np.ndarray,
    ref_mjd: float,
    mjds: np.ndarray,
    obs_xyz: np.ndarray,
    sun_xyz: np.ndarray,
    sun_ref: np.ndarray,
    sun_vref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate heliocentric two-body orbit with light-time and topocentric CTIO position.

    Returns (ra_deg, dec_deg) arrays of length len(mjds).
    """
    mjds = np.atleast_1d(np.asarray(mjds, dtype=float))
    dt = mjds - float(ref_mjd)
    y0 = np.concatenate([np.asarray(r0, dtype=float) - sun_ref, np.asarray(v0, dtype=float) - sun_vref])

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        r = y[:3]
        r2 = float(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
        inv_r3 = -MU / (r2 * np.sqrt(r2))
        return np.array([y[3], y[4], y[5], inv_r3 * r[0], inv_r3 * r[1], inv_r3 * r[2]])

    t_min = float(dt.min()) - 25.0
    t_max = float(dt.max()) + 5.0
    sol_back = solve_ivp(rhs, (0.0, min(-1.0, t_min)), y0, dense_output=True, rtol=1e-11, atol=1e-12)
    sol_fwd = solve_ivp(rhs, (0.0, max(1.0, t_max)), y0, dense_output=True, rtol=1e-11, atol=1e-12)

    dirs = np.empty((len(dt), 3), dtype=float)
    for k, d in enumerate(dt):
        tau = 0.0
        for _ in range(4):
            t_eval = float(d) - tau
            hpos = sol_back.sol(t_eval)[:3] if t_eval < 0.0 else sol_fwd.sol(t_eval)[:3]
            p = hpos + sun_xyz[k] - obs_xyz[k]
            norm = float(np.linalg.norm(p))
            tau = norm / CL
        dirs[k] = p / norm

    ra_deg = np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0])) % 360.0
    dec_deg = np.degrees(np.arcsin(np.clip(dirs[:, 2], -1.0, 1.0)))
    return ra_deg, dec_deg


# Sun and giant-planet systems, in solar masses.
PULLS = dict(sun=1.0, jupiter=1 / 1047.3486, saturn=1 / 3497.898, uranus=1 / 22902.98, neptune=1 / 19412.24)


@functools.cache
def _pull_positions() -> CubicSpline:
    grid = np.arange(54000.0, 63000.0, 8.0)  # MJD, 2006-2031; the 69 s between UTC and TDB move nothing here
    t = Time(grid, format="mjd", scale="tdb")
    return CubicSpline(grid, np.stack([get_body_barycentric(b, t).xyz.to_value(u.au).T for b in PULLS], axis=1), extrapolate=False)


def integrate_gravity(
    r0: np.ndarray, v0: np.ndarray, ref_mjd: float, mjds: np.ndarray, obs_xyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """RA and Dec (deg) under the pull of the Sun and the giant planets, with light-time, seen from obs_xyz.

    integrate_keplerian() carries the object along with the Sun's wobble around the barycentre, which is
    wrong by arcseconds after a year. test_kbo_paths.py checks this version against real KBOs.
    """
    mjds = np.atleast_1d(np.asarray(mjds, dtype=float))
    gm = MU * np.array(list(PULLS.values()))[:, None]
    where = _pull_positions()

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        d = where(t) - y[:3]
        return np.concatenate([y[3:], (gm * d / np.linalg.norm(d, axis=1)[:, None] ** 3).sum(0)])

    y0 = np.concatenate([np.asarray(r0, dtype=float), np.asarray(v0, dtype=float)])
    ends = min(float(mjds.min()), ref_mjd) - 25.0, max(float(mjds.max()), ref_mjd) + 5.0
    back, ahead = (solve_ivp(rhs, (float(ref_mjd), e), y0, dense_output=True, rtol=1e-10, atol=1e-12).sol for e in ends)
    dirs = np.empty((len(mjds), 3))
    for k, t in enumerate(mjds):
        tau = 0.0
        for _ in range(4):
            p = (back if t - tau < ref_mjd else ahead)(t - tau)[:3] - obs_xyz[k]
            norm = float(np.linalg.norm(p))
            tau = norm / CL
        dirs[k] = p / norm
    return np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0])) % 360.0, np.degrees(np.arcsin(np.clip(dirs[:, 2], -1.0, 1.0)))


def band_mean_mag(mag_r: float, color_ri: float, color_iz: float, band: str) -> float:
    """Return mean magnitude in band given r-band magnitude and (r-i, i-z) colors."""
    b = band.lower()[0]
    if b == "r":
        return float(mag_r)
    if b == "i":
        return float(mag_r - color_ri)
    if b == "z":
        return float(mag_r - color_ri - color_iz)
    if b == "g":
        return float(mag_r + 0.6 * color_ri)
    return float(mag_r)


# Twelve real KBOs came out 10 +- 3% brighter than fakes with the survey's magnitude in every filter
# (14 December 2026), so fakes of a given true magnitude are made this much brighter.
KBO_BRIGHTER = 0.11


@functools.cache
def kbo_colors() -> list[tuple[float, float]]:
    """(r-i, i-z) of well-measured real trans-Neptunian objects."""
    path = Path(__file__).with_name("kbo_colors.json")
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is not included. Make it from a published colour table, for example the DES Y6 catalogue "
            "(github.com/bernardinelli/des_tno_catalog, CC BY 4.0): {\"colors\": [[r-i, i-z], ...]}"
        )
    return [tuple(c) for c in json.loads(path.read_text())["colors"]]


def draw_population(
    n: int,
    field_ra: float,
    field_dec: float,
    mjd_ref: float,
    exp_keys: list[str],
    mjds: np.ndarray,
    bands: list[str],
    seed: int,
    box_arcmin: float = 10.0,
    mag_range: tuple[float, float] = (22.5, 26.0),
    dist_range: tuple[float, float] = (250.0, 2000.0),
    dist_mode: str = "log",
    color_mode: str = "realistic",
    rotation_mode: str = "realistic",
    astrom_jitter_arcsec: float = 0.04,
    orbit_mode: str = "sun",
) -> dict:
    """Draw N realistic bound distant bodies with true 3D Keplerian tracks, color, and rotation.

    orbit_mode="gravity" moves them as real objects move. Use it for every new test. "sun" is the old mode,
    arcseconds off after a year, and stays the default only so that old results can be reproduced. Both modes
    draw the same orbits, colours and brightness from the same seed.
    """
    if orbit_mode not in ("sun", "gravity"):
        raise ValueError(f"unknown orbit_mode: {orbit_mode!r}")
    rng = np.random.default_rng(int(seed))
    mjds = np.asarray(mjds, dtype=float)
    obs_xyz, sun_xyz = observer_ephemeris(mjds)
    obs_ref, sun_ref_arr = observer_ephemeris(np.array([mjd_ref]))
    obs_ref0 = obs_ref[0]
    sun_ref, sun_vref = sun_posvel(mjd_ref)

    b_field = basis(field_ra, field_dec)
    half_box = box_arcmin * 30.0 - 20.0
    d_min, d_max = float(dist_range[0]), float(dist_range[1])

    fakes = []
    for idx in range(int(n)):
        e0, n0 = rng.uniform(-half_box, half_box, 2)
        if dist_mode == "log":
            d_au = float(np.exp(rng.uniform(np.log(d_min), np.log(d_max))))
        elif dist_mode == "inv_d":
            d_au = float(1.0 / rng.uniform(1.0 / d_max, 1.0 / d_min))
        else:
            raise ValueError(f"unknown dist_mode: {dist_mode!r}")

        # Tangent-plane offset to unit direction at mjd_ref
        line = np.array([e0 / ARC, n0 / ARC, 1.0]) @ b_field
        line /= np.linalg.norm(line)
        ra0 = float(np.degrees(np.arctan2(line[1], line[0])) % 360.0)
        dec0 = float(np.degrees(np.arcsin(np.clip(line[2], -1.0, 1.0))))

        # Topocentric position at mjd_ref -> barycentric position r0
        r0 = obs_ref0 + d_au * line
        r_helio = float(np.linalg.norm(r0 - sun_ref))
        v_esc = np.sqrt(2.0 * MU / r_helio)
        v_dir = rng.normal(size=3)
        v_dir /= np.linalg.norm(v_dir)
        v_mag = float(v_esc * (rng.uniform() ** (1.0 / 3.0)) * 0.999)
        v_helio = v_dir * v_mag
        v0 = sun_vref + v_helio

        # Instantaneous transverse drift (arcsec/day) at mjd_ref in local tangent basis
        b_obj = basis(ra0, dec0)
        v_rel = v0  # barycentric velocity projected onto sky at distance d_au
        ve = float((b_obj[0] @ v_rel) * ARC / d_au)
        vn = float((b_obj[1] @ v_rel) * ARC / d_au)

        if orbit_mode == "gravity":
            ra_track, dec_track = integrate_gravity(r0, v0, mjd_ref, mjds, obs_xyz)
        else:
            ra_track, dec_track = integrate_keplerian(
                r0, v0, mjd_ref, mjds, obs_xyz, sun_xyz, sun_ref, sun_vref
            )

        # Optional per-exposure astrometric jitter
        if astrom_jitter_arcsec > 0.0:
            je = rng.normal(0.0, astrom_jitter_arcsec, size=len(mjds))
            jn = rng.normal(0.0, astrom_jitter_arcsec, size=len(mjds))
            cos_d = np.maximum(np.cos(np.radians(dec_track)), 1e-6)
            ra_obs = (ra_track + (je / 3600.0) / cos_d) % 360.0
            dec_obs = np.clip(dec_track + jn / 3600.0, -90.0, 90.0)
        else:
            ra_obs, dec_obs = ra_track, dec_track

        mag_r = float(rng.uniform(mag_range[0], mag_range[1]))
        if color_mode == "realistic":
            color_ri = float(rng.uniform(0.15, 0.85))
            color_iz = float(rng.uniform(0.05, 0.45))
        elif color_mode == "kbo":
            # A measured colour pair of a real object. Two draws, like "realistic", so that the same
            # seed gives the same orbits and r magnitudes in both modes.
            pairs = kbo_colors()
            color_ri, color_iz = pairs[int(rng.uniform() * len(pairs))]
            rng.uniform()
        elif color_mode == "flat":
            color_ri, color_iz = 0.0, 0.0
        else:
            raise ValueError(f"unknown color_mode: {color_mode!r}")

        if rotation_mode == "realistic":
            rot_amp = float(rng.uniform(0.0, 0.5))
            rot_period_hr = float(np.exp(rng.uniform(np.log(3.0), np.log(24.0))))
            rot_phase = float(rng.uniform(0.0, 2.0 * np.pi))
        elif rotation_mode == "constant":
            rot_amp, rot_period_hr, rot_phase = 0.0, 12.0, 0.0
        else:
            raise ValueError(f"unknown rotation_mode: {rotation_mode!r}")

        mags_exp = []
        for t_mjd, band in zip(mjds, bands):
            m_mean = band_mean_mag(mag_r, color_ri, color_iz, band)
            if color_mode == "kbo":
                m_mean -= KBO_BRIGHTER
            if rot_amp > 0.0:
                phase = 2.0 * np.pi * (float(t_mjd) - float(mjd_ref)) * 24.0 / rot_period_hr + rot_phase
                m_inst = m_mean + 0.5 * rot_amp * float(np.sin(phase))
            else:
                m_inst = m_mean
            mags_exp.append(float(m_inst))

        fakes.append(
            dict(
                id=idx,
                e0=float(e0),
                n0=float(n0),
                ra0=ra0,
                dec0=dec0,
                dist_au=d_au,
                inv_d=float(1.0 / d_au),
                ve=ve,
                vn=vn,
                r0_au=r0.tolist(),
                v0_au_d=v0.tolist(),
                v_helio_frac_esc=float(v_mag / v_esc),
                mag_r=mag_r,
                mag=mag_r,  # compatibility alias
                color_ri=color_ri,
                color_iz=color_iz,
                rot_amp=rot_amp,
                rot_period_hr=rot_period_hr,
                rot_phase=rot_phase,
                exposures={
                    k: [float(r), float(d), float(m)]
                    for k, r, d, m in zip(exp_keys, ra_obs, dec_obs, mags_exp)
                },
            )
        )

    return dict(
        meta=dict(
            n=int(n),
            seed=int(seed),
            field_ra=float(field_ra),
            field_dec=float(field_dec),
            mjd_ref=float(mjd_ref),
            box_arcmin=float(box_arcmin),
            mag_range=[float(mag_range[0]), float(mag_range[1])],
            dist_range=[d_min, d_max],
            dist_mode=dist_mode,
            color_mode=color_mode,
            rotation_mode=rotation_mode,
            astrom_jitter_arcsec=float(astrom_jitter_arcsec),
            orbit_mode=orbit_mode,
        ),
        fakes=fakes,
    )
