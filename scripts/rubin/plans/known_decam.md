# Known TNOs from Rubin alerts into DECam pixels — protocol (frozen 18 December 2026)

Frozen before any Horizons position or DECam pixel was fetched. Exploratory: all Rubin sky in the historical export is
development (retired 17–18 December), so this calibrates the Rubin → DECam confirmation chain and is not evidence for
survey_3. Code: [`known_decam.py`](../known_decam.py). Downloads approved by the user on 18 December 2026: JPL Horizons
positions for these objects and NOIRLab DECam CCD HDUs, 3 GB transfer cap in total.

## Question

If Rubin alerts give us a link of a real outer-solar-system body, does an orbit fitted from Rubin alone point at the
right place in 2024–2025 DECam images, and does a blind search of that region pick out the body?

## Sample (fixed by rule)

- Objects in `known_bodies_recall.csv` with a > 30 AU and a packable provisional designation whose positive,
  unflagged Rubin detections in `survey_link/input.parquet` fall on at least 3 Rubin nights: **97 objects**.
- Rubin-only fits with `rubin_backsearch.fit`: **first3** (all detections on the first three Rubin nights — what a new
  link gives) and **all** (every Rubin night, comparison only). Per-axis error from raErr/decErr.
- Prediction set: every public (released by 15 Dec 2026) g/r/i/z ≥ 30 s exposure of 2024–2025 in
  `decam_recent/exposures.csv` whose 0.98° disc holds the first3 nominal position: **1,967 exposures of 76 objects**.
- Region: 2,048 bound draws from the first3 fit (`sample_directions`, seed `SeedSequence([20261218, key bytes])`),
  convex hull widened by 1″ (prediction test) or by one FWHM (pixel search).
- Pixel set: exposures with archive depth ≥ Rubin r-equivalent + KBO colour (g − r 0.65, r − i 0.30, r − z 0.45) + 0.3
  and listed seeing. Up to 2 nights per object, newest first, up to 2 deepest exposures per night. One template per
  night: the deepest public exposure (same band preferred) ≥ 2 days away whose disc holds the night's region and at
  which the nominal prediction has moved ≥ 10″ + the region's semi-major axis. Objects enter in a seeded random order
  until 2.7 GB is projected: **55 objects, 86 nights, 68 with a template, projected 2.15 GB**.
- CCDs: every CCD holding ≥ 0.5% of the draws (search) or of the search night's draws (template). Image, mask and
  weight HDUs; DATASUM, EXTNAME and EXPNUM checked; failures excluded and listed.

## Measurements

- **Truth**: JPL Horizons astrometric RA/Dec for site W84 at each exposure midpoint (UTC), with its 3σ uncertainty.
  Match radius = max(1″, Horizons 3σ).
- **Prediction**: angular miss of the first3 (and all) nominal positions; whether truth is inside the bound-draw
  region (hull + 1″) and inside the linear 95% ellipse.
- **Pixels** (blind, no truth used until scoring): matched-filter S/N map (Gaussian σ = max(2.65 px, 1.05 × PSF σ),
  7 px background removed, robust CCD noise). Candidates are 5×5 local maxima with S/N ≥ 5 inside the region that
  (a) are not covered with S/N < 3 within 1″ by every CCD of the night's other search exposure, and (b) have no
  template S/N ≥ 3 within 1.3″. The top candidate of the night is the highest S/N.
- **Visible**: Horizons position has S/N ≥ 5 within the match radius in at least one search exposure of the night.
- **Recovered night**: the top candidate is within the match radius of Horizons.
- **Chance rate**: candidates per arcsec² over the rest of each search CCD (≥ 30″ outside the region), same tests,
  scaled to the region's area.

## Criteria (set before results; exploratory, not a promotion gate)

1. **Prediction**: truth inside the first3 bound region for ≥ 90% of prediction-set exposures with truth. Fits that
   yield no bound draws count as misses.
2. **Recovery**: among pixel-set objects visible on at least one tested night, ≥ 80% have a recovered visible night.

Also reported, without a threshold: miss distributions for first3 and all; recovery among all pixel-set objects;
nights whose top candidate is wrong; chance candidates per region; objects not visible and why (masked, off CCD,
too faint). Every object stays in the denominators.

## Hashes at freeze

```
bbf0b3ff5f1faa5c3bf2fb714b33e98d63154682f4446cefda6c5416d1433c83  scripts/rubin/known_decam.py
9d27e87df9b266e417d6f32346ca03efe375a373e399550eaefab35ec0b12588  data/rubin/known_decam/plan.json
006b3dae61dfbb8c3d2a31a81739a40015c17ce429058c141f7b70bfd653dac8  scripts/rubin/rubin_backsearch.py
b8f037e632e618e8c1903425c46bf9231fcad683e29224190a51b3805d66212e  scripts/common/rubin_orbit.py
```

Any later code change is listed under "Changes after freeze" in docs/rubin.md with its reason.
