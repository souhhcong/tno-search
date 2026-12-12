"""Post-search accounting only. Never runs the detector. Use the sealed maps and peak lists."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.stats import binomtest, chi2

ROOT = Path("data/s1_blind")
sys.path.insert(0, str((ROOT/"code").resolve()))
from s1_blind_freeze import digest, verify
from s2_common import offsets
S1 = (42.82, 0.)
S2 = (41.1937, -.9884)
AREA = 100/3600
BINS = np.arange(22.5, 25.51, .5)
warnings.filterwarnings("ignore", module="astropy.io.fits.card")


def load(path):
    return json.loads(path.read_text())


def interval(rows, key="recovered"):
    n = len(rows)
    k = sum(bool(r[key]) for r in rows)
    bounds = list(binomtest(k, n).proportion_ci(.95, method="exact")) if n else None
    return dict(recovered=k, total=n, recall=k/n if n else None, ci95=bounds)


def stats(rows):
    by_mag = {}
    for lo, hi in zip(BINS, BINS[1:]):
        by_mag[f"{lo:.1f}-{hi:.1f}"] = interval([r for r in rows if lo <= r["mag"] < hi])
    assert sum(item["total"] for item in by_mag.values()) == len(rows)
    return dict(overall=interval(rows), by_mag=by_mag, track=interval(rows,"track_recovered"))


def grid(pointing, nx, ny, pix):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = pointing
    w.wcs.crpix = [nx/2+.5, ny/2+.5]
    w.wcs.cdelt = [-pix/3600, pix/3600]
    return w


def exposures(raw, times):
    """Reconstruct retained exposures from header metadata and check against stored map dates."""
    selected = []
    for key, im, _, want in load(raw/"plan.json"):
        widths, chips = [], []
        for _,ext in want:
            path = raw/f"{key}_{ext}_img.fits"
            if not path.exists():
                raise FileNotFoundError(path)
            with fits.open(path) as f:
                h = f[1].header
                if (f[0].header.get("MAGZERO") or h.get("MAGZERO")) is None:
                    continue
                if h.get("FWHM"):
                    widths.append(h["FWHM"]*.263)
                chips.append((WCS(h), h["NAXIS1"], h["NAXIS2"]))
        if widths and np.median(widths)<=1.6:
            t = float(im["mjd_obs"])
            selected.append((key, im["ifilter"][0], t, int(np.floor(t-.625)), chips))
    bands = {b for _,b,_,_,_ in selected}
    keep = {b for b in bands if len({d for _,band,_,d,_ in selected if band==b}) >= 4}
    out = [row for row in selected if row[1] in keep]
    days = sorted({row[3] for row in out})
    np.testing.assert_allclose([np.mean([t for _,_,t,n,_ in out if n==d]) for d in days],
                               times, rtol=0, atol=1e-8)
    return out


def on_chip(chips, ra, dec):
    valid = np.zeros(np.shape(ra), bool)
    for w,nx,ny in chips:
        x,y = w.all_world2pix(ra,dec,0,quiet=True)
        valid |= (x>=-.5)&(x<nx-.5)&(y>=-.5)&(y<ny-.5)
    return valid


def geometry(raw, maps, truth, pointing):
    with np.load(maps) as z:
        nx, ny, pix, ref = int(z["nx"]), int(z["ny"]), float(z["pix"]), float(z["ref"])
        exps = exposures(raw,z["mjd"])
    w = grid(pointing,nx,ny,pix)
    times = np.array([t for _,_,t,_,_ in exps])
    tr = np.stack([offsets(times,ref,a["inv_d"],(a["ve"],a["vn"]),*pointing)
                   + [a["e0"],a["n0"]] for a in truth])
    days = defaultdict(lambda: np.zeros(len(truth),bool))
    for i,(_,_,_,day,chips) in enumerate(exps):
        sky = w.all_pix2world(nx/2-.5-tr[:,i,0]/pix,ny/2-.5+tr[:,i,1]/pix,0)
        days[day] |= on_chip(chips,*sky)
    return np.sum(list(days.values()),axis=0), exps


def batch(folder, n, pointing, raw):
    truth = load(folder/"fakes.json")
    ev = load(folder/f"evaluation_wide_nightly_fakes{n}.json")
    nights, exps = geometry(raw,folder/f"nightly_fakes{n}.npz",truth,pointing)
    rows = []
    assert len(truth)==len(ev["recovery"])==n
    for idx,r in zip(sorted(range(n), key=lambda i: truth[i]["mag"]), ev["recovery"], strict=True):
        assert r["mag"]==truth[idx]["mag"] and 1/truth[idx]["inv_d"]==r["dist_au"]
        rows.append(dict(r, injection_id=idx, silicon_nights=int(nights[idx])))
    return dict(threshold=ev["threshold"], exposures=len(exps), all=stats(rows),
                on_silicon=stats([r for r in rows if r["silicon_nights"]>=5]),
                unmatched_in_injected_run=len(ev["candidates"]), injections=rows)


def check_seal():
    verify()
    seal = load(ROOT/"sealed.json")
    assert set(seal)=={"0","20261213"}
    for arm in seal.values():
        for path,sha in arm["hashes"].items():
            if digest(path)!=sha:
                raise ValueError(f"Changed output {path}")
    return seal


def skybot(exps):
    """Offline post-search crossmatch, including asteroids and Centaurs as possible contaminants."""
    cat = defaultdict(list)
    for i,(key,_,_,day,chips) in enumerate(exps):
        lines = (Path("data/validation_s1/skybot")/(key+".txt")).read_text().splitlines()
        assert lines[0].startswith("# Flag: 1")
        records = []
        for line in lines:
            if line.startswith("#") or "|" not in line:
                continue
            parts = [s.strip() for s in line.split("|")]
            hr,m,s = map(float,parts[2].split())
            deg,dm,ds = map(float,parts[3].split())
            ra = 15*(hr + m/60 + s/3600)
            dec = np.copysign(abs(deg)+dm/60+ds/3600,deg)
            records.append((parts[1] or parts[0],parts[4],ra,dec,float(parts[10])))
        coords = np.array([[r[2],r[3]] for r in records])
        active = on_chip(chips,*coords.T)
        for (name,cls,ra,dec,dist),covered in zip(records,active):
            cat[name].append((i,day,cls,ra,dec,dist,bool(covered)))
    return cat


def clean_check(folder, fixed):
    assert load(folder/"fakes.json")==[]
    run = load(folder/"candidates_wide_nightly.json")
    cut = run["threshold"]
    with np.load(folder/"nightly.npz") as z:
        nx,ny,pix,ref = int(z["nx"]),int(z["ny"]),float(z["pix"]),float(z["ref"])
        grid_wcs = grid(S1,nx,ny,pix)
        exps = exposures(ROOT/"raw",z["mjd"])
    known = skybot(exps)
    times = np.array([t for _,_,t,_,_ in exps])
    selected = [p for p in run["candidates"] if p["score"]>cut]
    trajectories = []
    for p in selected:
        x,y = grid_wcs.world_to_pixel_values(p["ra"],p["dec"])
        zero = [(nx/2-.5-x)*pix,(y-ny/2+.5)*pix]
        trajectories.append(zero+offsets(times,ref,1/p["dist_au"],(p["v_e"],p["v_n"]),*S1))
    matches = [[] for p in selected]
    targets = []
    previous = set(Table.read("data/validation_s1/hits.ecsv")["name"])
    for name,rows in sorted(known.items()):
        idx = np.array([r[0] for r in rows])
        days = np.array([r[1] for r in rows])
        chip = np.array([r[6] for r in rows])
        x,y = grid_wcs.all_world2pix(*np.array([[r[3],r[4]] for r in rows]).T,0)
        en = np.column_stack(((nx/2-.5-x)*pix,(y-ny/2+.5)*pix))
        within = np.max(np.abs(en),axis=1)<300
        in_map = (x>=-.5)&(x<nx-.5)&(y>=-.5)&(y<ny-.5)
        use = chip & in_map
        common = np.unique(days[use])
        found = []
        if len(common)>=5:
            for j,path in enumerate(trajectories):
                err2 = np.sum((path[idx]-en)**2,axis=1)
                rms = float(np.sqrt(np.mean([np.mean(err2[use & (days==day)]) for day in common])))
                if rms<2:
                    found.append(j)
                    matches[j].append(dict(name=name, rms_arcsec=rms, nights=len(common)))
        if name in previous or rows[0][2].startswith(("KBO","Centaur")):
            targets.append(dict(name=name, classification=rows[0][2], previously_on_s1_silicon=name in previous,
                                distance_AU=float(np.median([r[5] for r in rows])),
                                nights_inside_reference_box=len(set(days[within])),
                                nights_on_loaded_ccd_in_map=len(common), clean_matches=found))
    for j,p in enumerate(selected):
        p.update(peak_index=j, catalog_matches=matches[j],
                 classification="known object" if matches[j] else "unexplained",
                 confirmed=bool(matches[j]))
    return dict(threshold=cut, fixed_cut_count=sum(p["score"]>fixed for p in run["candidates"]),
                reference_mjd=ref, trajectories=run["trajectories"], exposures=len(exps),
                null_peaks=run["null_count"], peaks=selected, known_objects=targets)


def contamination(folder, classified):
    run = load(folder/"candidates_wide_nightly.json")
    assert run["metric"]=="score" and load(folder/"fakes.json")==[]
    scores = [p["score"] for p in run["candidates"]]
    above = [score for score in scores if score>run["threshold"]]
    assert above == [p["score"] for p in classified]
    labels = [p["classification"] for p in classified]
    known = labels.count("known object")
    artifacts = labels.count("artifact")
    unexplained = labels.count("unexplained")
    assert known+artifacts+unexplained==len(above)
    k = artifacts+unexplained
    return dict(area_deg2=AREA, threshold=run["threshold"], positive_peaks=len(scores),
                highest_score=max(scores), above_threshold=len(above), known=known, artifacts=artifacts, unexplained=unexplained,
                false_positives_per_deg2=artifacts/AREA, nonmatches_per_deg2=k/AREA,
                poisson_one_sided_95_upper_per_deg2=float(chi2.ppf(.95,2*(k+1))/2/AREA),
                peak_list_sha256=digest(folder/"candidates_wide_nightly.json"))


def audit_injected(batch_data):
    """Independently reproduce every match from sealed pre-fit peaks, retaining duplicates."""
    folder = ROOT/"seed_20261213"
    run = load(folder/"candidates_wide_nightly_fakes120.json")
    assert run["metric"]=="score" and run["threshold"]==batch_data["threshold"]
    truth = load(folder/"fakes.json")
    with np.load(folder/"nightly_fakes120.npz") as z:
        times,ref = z["mjd"],float(z["ref"])
        nx,ny,pix = int(z["nx"]),int(z["ny"]),float(z["pix"])
    w = grid(S1,nx,ny,pix)
    origins = np.array([[f["e0"],f["n0"]] for f in truth])
    paths = np.array([offsets(times,ref,f["inv_d"],(f["ve"],f["vn"]),*S1)
                      for f in truth])+origins[:,None,:]
    best = np.full(len(truth),-np.inf)
    track_hits = set()
    peaks = []
    for j,p in enumerate(run["candidates"]):
        x,y = w.world_to_pixel_values(p["ra"],p["dec"])
        base = np.array([nx/2-.5-x,y-ny/2+.5])*pix
        ids = np.flatnonzero(np.linalg.norm(origins-base,axis=1)<2)
        best[ids] = np.maximum(best[ids],p["score"])
        if p["score"]<=run["threshold"]:
            continue
        path = base+offsets(times,ref,1/p["dist_au"],(p["v_e"],p["v_n"]),*S1)
        dist = np.linalg.norm(paths-path,axis=2)
        nearby = np.flatnonzero(dist.min(axis=1)<3)
        tight = ids[np.mean(dist[ids]**2,axis=1)<4]
        track_hits.update(tight.tolist())
        peaks.append(dict(p, source_index=j, reference_matches=ids.tolist(), track_matches=tight.tolist(),
                          possible_cross_talk=nearby.tolist()))
    for r in batch_data["injections"]:
        i = r["injection_id"]
        assert r["score"]==(best[i] if np.isfinite(best[i]) else None)
        assert r["recovered"]==bool(best[i]>run["threshold"])
        assert r["track_recovered"]==(i in track_hits)
    assert sum(not p["possible_cross_talk"] for p in peaks)==batch_data["unmatched_in_injected_run"]
    return peaks


def main():
    seal = check_seal()
    fixed = load(ROOT/"settings.json")["search"]["fixed_secondary_cut"]
    clean = clean_check(ROOT/"seed_0",fixed)
    s1 = batch(ROOT/"seed_20261213",120,S1,ROOT/"raw")
    s2 = {}
    for n,folder in [(40,""),(80,"seed_20261211"),(120,"seed_20261212")]:
        s2[str(n)] = batch(Path("data/s2_work")/folder,n,S2,Path("data/s2_raw"))
    assert s2["120"]["threshold"] == fixed
    fixed_rows = [dict(r,recovered=r["score"] is not None and r["score"]>fixed) for r in s1["injections"]]
    s1["s2_fixed_cut"] = dict(threshold=fixed, overall=interval(fixed_rows),
                              by_mag=stats(fixed_rows)["by_mag"])
    s1["above_threshold_peaks"] = audit_injected(s1)
    rates = dict(s1=contamination(ROOT/"seed_0",clean["peaks"]),
                 s2=contamination(Path("data/s2_work/seed_0"), []))
    report = dict(clean_rates=rates, report_code_sha256=digest(Path(__file__)),freeze_sha256=digest(ROOT/"freeze.json"), sealed=seal, settings=load(ROOT/"settings.json"),
                  intervals="Two-sided 95% Clopper-Pearson, conditional on a shared field and empirical threshold",
                  s1=s1, s2=s2, clean=clean)
    print("clean peaks",len(clean["peaks"]), "known matches",sum(bool(p["catalog_matches"]) for p in clean["peaks"]))
    print("S1",s1["all"]["overall"],s1["on_silicon"]["overall"])
    return report


if __name__=="__main__":
    out = main()
    (ROOT/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False))
