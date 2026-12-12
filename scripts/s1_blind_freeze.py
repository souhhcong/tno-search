"""Create one immutable S1 wide-search snapshot and run it once per arm, without object catalogs."""
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s2_common as cfg

ROOT = Path("data/s1_blind")
SRC = Path("data/validation_s1/raw")
SNAP = ROOT/"code"
RA, DEC, LO, HI = 42.82, 0.0, 57680., 57732.
REF = (LO+HI)/2
COUNT, SEED = 120, 20261213
FILES = ["s2_common.py","s2_process.py","s2_stack.py","fast_stack.py","stack_kernel.c",
         "refine.py","s2_evaluate.py","s2_download.py","s1_blind_freeze.py"]


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        import hashlib
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def build_plan():
    # Same pointing-independent selection as s2_download, using the S1 archive inventory.
    from known_query import ccd_wcs
    plan = json.loads((SRC/"plan.json").read_text())
    raw = ROOT/"raw"
    raw.mkdir()
    hashes = {}
    for key, im, _, want in plan:
        assert not want
        t = im["mjd_obs"]
        base = np.array([cfg.offsets([t], REF, 1/d, ra0=RA, dec0=DEC)[0] for d in (cfg.D_MIN,cfg.D_MAX)])
        margin = cfg.BOX_ARCMIN*30 + 30 + cfg.V_ORB_MAX*abs(t-REF)
        low, high = base.min(0)-margin, base.max(0)+margin
        headers = json.loads((SRC/f"{key}_hdr.json").read_text())
        for i,h in enumerate(headers[1:],1):
            w,nx,ny = ccd_wcs(h)
            ra,dec = w.all_pix2world([0,nx,0,nx,nx/2],[0,0,ny,ny,ny/2],0)
            en = np.array([(ra-RA)*np.cos(np.radians(DEC)),dec-DEC])*3600
            if (en.max(1)>low).all() and (en.min(1)<high).all():
                ext = h["EXTNAME"]
                want.append([i,ext])
                for kind in ("img","dqm"):
                    path = SRC/f"{key}_{ext}_{kind}.fits"
                    hashes[str(path)] = digest(path)
                    (raw/path.name).symlink_to(os.path.relpath(path, raw))
        assert want
    save(raw/"plan.json",plan)
    hashes[str(raw/"plan.json")] = digest(raw/"plan.json")
    return hashes


def freeze():
    ROOT.mkdir(exist_ok=False)
    SNAP.mkdir()
    original = {}
    for filename in FILES:
        src = Path("scripts")/filename
        original[str(src)] = digest(src)
        body = src.read_bytes()
        if filename == "s2_common.py":
            # Override before offsets() binds its default arguments.
            adapter = (f"FIELD_RA, FIELD_DEC = {RA}, {DEC}\nMJD_LO, MJD_HI = {LO}, {HI}\n"
                       f"RAW, WORK = '{ROOT}/raw', '{ROOT}'\n")
            body = body.replace(b"def _unit(",adapter.encode()+b"\ndef _unit(",1)
        (SNAP/filename).write_bytes(body)
    code = {str(p):digest(p) for p in sorted(SNAP.iterdir())}
    raw = build_plan()
    comparison = {}
    for n, folder in [(40,""), (80,"seed_20261211"), (120,"seed_20261212")]:
        base = Path("data/s2_work")/folder
        for path in (base/"fakes.json",base/f"evaluation_wide_nightly_fakes{n}.json",base/f"nightly_fakes{n}.npz"):
            comparison[str(path)] = digest(path)
    settings = dict(
        mode="wide", arms=["clean", "injected"], ra_deg=RA, dec_deg=DEC,
        mjd_bounds=[LO,HI], ref_mjd=REF, area_deg2=(10/60)**2,
        input="34 previously acquired S1 riz exposures. S2 swept footprint + 30 arcsec at exposure midpoint.",
        changes="S1 pointing, season reference, paths and populated CCD lists only. No search logic edits.",
        injection=dict(n=COUNT, seed=SEED, clean_seed=0, rng="numpy.default_rng", position_arcsec=[-280,280],
            inverse_distance_AU=[1/2000,1/250], velocity_each_arcsec_day=[-.5,.5], mag=[22.5,25.5],
            distribution="independent uniform draws e0,n0,inv_d,ve,vn,mag; no redraws",
            stage="homogenized exposure before template; Gaussian to +/-10 pixels, flux=10**(-0.4*(mag-25))"),
        reduction=dict(grid="2640x1840 TAN, 0.5 arcsec/pixel", fwhm_limit_and_target=1.6,
            background_block_px=128, zero_point=25, footprint_min=.99, smoothing_min=.9,
            sigma_to_fwhm=2.3548, band_min_nights=4, night="floor(mjd - 0.625)", template="per-band median",
            mask=">30 robust sigma, dilate 6 px", combine="inverse variance; <5 sigma if >=3 exposures",
            matched="17x17 Gaussian; MAD x 1.4826 rescale where phi > half positive median"),
        search=dict(box_arcmin=10, seed_pixels=600, seed_pixel_arcsec=1, spacing_arcsec=1.25,
            distance_AU=[250,2000], drift_each_arcsec_day=[-.5,.5], parallax="s2_common.offsets",
            grid="dinv=1.25/max(abs(offsets(1))); dv=1.25/max(abs(dt)); dedup rounded paths",
            signs=[1,-1], cap=4, min_peak=5, local_max_radius_px=4, batch=512, min_nights=5,
            native="2 alternating 5x5 position/drift passes at 0.5 arcsec", subpixel="3x3 steps 1,.5,.25 native pixel, quadratic psi and bilinear phi",
            gaia_exclusion=False, shape="reject if ring flux >20% of core; radius 3.2 arcsec, 16 angles, >=12 valid on >=5 nights",
            flux="reject sum((sn-flux*sqrt(phi))^2/(1+.25^2*flux^2*phi)) > chi2.isf(.001,n-1)",
            threshold="strict score > max surviving negative score in each reduction; no fallback",
            fixed_secondary_cut=6.897038563365877, astrometry="uncapped fit after selection only",
            cc="cc -O3 -ffast-math -shared -fPIC -lm",threads=8,prep_threads=3),
        scoring=dict(primary="S2 rule: reference separation <2 arcsec using pre-astrometry detection and score > threshold",
            secondary="also require all-night RMS <2 arcsec on same match", cross_talk="any injected path within <3 arcsec on any night",
            silicon=">=5 distinct retained nights with truth centroid inside a loaded CCD in >=1 accepted exposure by WCS, before DQ/star masking",
            bins="half-open 0.5 mag bins [22.5,25.5)", intervals="two-sided 95% Clopper-Pearson per proportion",
            comparison="S2 120 primary, 40 and 80 separately; geometric box 100 arcmin^2 per run",
            catalog="after both searches only: compare all clean positives to cached SkyBoT positions on >=5 common nights, <2 arcsec RMS. Note field and speed exclusions.",
            contamination="classify every clean peak. Report artifacts and unexplained separately, conservative nonmatches / geometric area. No external submission."),
        runtime=dict(python=sys.version,packages={k:importlib.metadata.version(k) for k in ("numpy","astropy","scipy","reproject")}))
    save(ROOT/"settings.json",settings)
    manifest=dict(frozen_utc=now(), algorithm="SHA256", original=original, executed=code,
                  settings_sha256=digest(ROOT/"settings.json"), raw=raw, s2_comparison=comparison)
    save(ROOT/"freeze.json",manifest)
    (ROOT/"freeze.sha256").write_text(digest(ROOT/"freeze.json")+"  data/s1_blind/freeze.json\n")
    for p in [*SNAP.iterdir(), ROOT/"settings.json", ROOT/"freeze.json", ROOT/"freeze.sha256",ROOT/"raw/plan.json"]:
        p.chmod(0o444)
    print(manifest["frozen_utc"], digest(ROOT/"freeze.json"), len(raw)-1, "FITS inputs")


def verify():
    if digest(ROOT/"freeze.json") != (ROOT/"freeze.sha256").read_text().split()[0]:
        raise ValueError("Freeze changed")
    m = json.loads((ROOT/"freeze.json").read_text())
    for path, checksum in {**m["executed"], **m["raw"], **m["s2_comparison"],
                           str(ROOT/"settings.json"):m["settings_sha256"]}.items():
        if digest(path) != checksum:
            raise ValueError(f"Changed input {path}")


def run():
    verify()
    save(ROOT/"started.json",dict(start=now(), freeze=digest(ROOT/"freeze.json")))
    env = dict(os.environ, CC="cc", S2_THREADS="8", S2_PREP_THREADS="3")
    def call(log, script, *args):
        with (ROOT/log).open("x") as f:
            subprocess.run([sys.executable,"-I","-B",str(SNAP/script),*args],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        print(now(),log,"complete",flush=True)
    runs = {}
    for seed,n in ((0,0),(SEED,COUNT)):
        call(f"prepare_{seed}.log","s2_process.py","--seed",str(seed),"--fakes",str(n))
        base = ROOT/f"seed_{seed}"
        maps = base/("nightly_fakes120.npz" if n else "nightly.npz")
        call(f"stack_{seed}.log","s2_stack.py",str(maps))
        peaks = base/f"candidates_wide_{maps.stem}.json"
        runs[str(seed)] = dict(completed=now(), hashes={str(p):digest(p) for p in (maps,peaks,base/"fakes.json")})
    save(ROOT/"sealed.json",runs)
    for seed,n in ((0,0),(SEED,COUNT)):
        maps = ROOT/f"seed_{seed}"/("nightly_fakes120.npz" if n else "nightly.npz")
        call(f"evaluate_{seed}.log","s2_evaluate.py",str(maps))
    verify()


if __name__ == "__main__":
    {"freeze":freeze,"run":run,"verify":verify}[sys.argv[1]]()
