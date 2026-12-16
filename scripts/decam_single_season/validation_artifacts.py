"""Replay previously identified S2 failures on a fresh, injection-free reduction."""
from pathlib import Path
import json
import sys
from astropy.wcs import WCS
from scipy.stats import chi2
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths  # noqa: E402

codepaths.add()
from fast_stack import prepare
from refine import extended
from s2_common import FIELD_RA, FIELD_DEC, TARGET_FWHM, V_ORB_MAX, offsets
import numpy as np

BASE = Path("data/decam_single_season/s2_work")
CLEAN = BASE/"seed_0"


def load(path):
    return json.loads(path.read_text())


def distance(a, b):
    return 3600*np.hypot((a["ra"]-b["ra"])*np.cos(np.radians(a["dec"])), a["dec"]-b["dec"])


def forced(groups, threshold):
    """Force prior trajectories even if no local maximum was proposed. No re-fitting."""
    with np.load(CLEAN/"nightly.npz") as z:
        p, f = z["psi"], z["phi"]
        t, ref, pix = z["mjd"], float(z["ref"]), float(z["pix"])
    grid = WCS(naxis=2)
    grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    grid.wcs.crval = [FIELD_RA, FIELD_DEC]
    grid.wcs.crpix = [(p.shape[2]+1)/2, (p.shape[1]+1)/2]
    grid.wcs.cdelt = [-pix/3600, pix/3600]
    result = []
    for label, examples in groups.items():
        for c in examples:
            vel = (-c["vx"]*pix, c["vy"]*pix) if "vx" in c else (c["v_e"], c["v_n"])
            x, y = grid.world_to_pixel_values(c["ra"], c["dec"])
            de, dn = offsets(t, ref, 1/c["dist_au"], vel).T
            xy = np.rint([x-de/pix, y+dn/pix]).astype(int)
            loc = np.arange(len(t)), xy[1], xy[0]
            valid = f[loc] > 0
            ps, fs = p[loc][valid].astype(float), f[loc][valid].astype(float)
            cap, _ = prepare(ps, fs)
            score = float(cap.sum()/np.sqrt(fs.sum()))
            flux = ps.sum()/fs.sum()
            chisq = np.sum((ps/np.sqrt(fs)-flux*np.sqrt(fs))**2 / (1+.25**2*flux**2*fs))
            broad = bool(extended(p, f, xy[None], pix, 1, TARGET_FWHM, .2)[0])
            consistent = bool(len(ps)>=5 and chisq <= chi2.isf(.001, len(ps)-1))
            result.append(dict(group=label, ra=c["ra"], dec=c["dec"], score=score,
                               in_velocity_range=bool(np.max(np.abs(vel))<=V_ORB_MAX),
                               broad=broad, consistent=consistent,
                               passes_forced_checks=score>threshold and consistent and not broad))
    return result


def main():
    if load(CLEAN/"fakes.json"):
        raise ValueError("Expected a clean reduction")
    # Use prior labels only. Multiple hypotheses from one residual form one group.
    kb = load(Path("data/kbmod_compare/kbmod_results/vet.json"))["candidates_above"]
    halos = load(BASE/"evaluation_plain_nightly_fakes40.json")["candidates"]
    groups = {"G1 extended residual": [c for c in kb if c["ra"]>41.22],
              "G2 mask and halo": [c for c in kb if c["ra"]<=41.22],
              "Gaia G=9.34 halo": halos}
    assert len(kb) == 11 and len(halos) == 3
    report = {}
    for mode in ("plain", "wide"):
        run = load(CLEAN/f"candidates_{mode}_nightly.json")
        metric, threshold = run["metric"], run["threshold"]
        peaks = run["candidates"]
        out = {}
        for label, examples in groups.items():
            matches = [max((p[metric] for p in peaks if distance(p, a) < 4.), default=None)
                       for a in examples]
            out[label] = dict(prior_positions=[[a["ra"], a["dec"]] for a in examples],
                              best_scores=matches, passed=sum(s is not None and s>threshold for s in matches))
        report[mode] = dict(threshold=threshold, metric=metric, matching_radius_arcsec=4,
                            groups=out, groups_triggered=sum(g["passed"]>0 for g in out.values()),
                            full_field_peaks=sum(p[metric]>threshold for p in peaks))
        print(mode, [(label, g["passed"]) for label, g in out.items()])
    report["forced"] = forced(groups, report["wide"]["threshold"])
    print("Forced diagnostics", sum(c["passes_forced_checks"] for c in report["forced"]),
          "passed of", len(report["forced"]))
    (CLEAN/"artifact_replay.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
