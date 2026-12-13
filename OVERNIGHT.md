# Overnight run, 13 December 2026

Nothing here is confirmed. E2 was not searched: it stays reserved for the final test.

| Field | Tiles searched | Area deg² | Above cutoff | Broad (vetoed) | Compact | Priority | Simulated objects recovered (central tile) |
|---|---|---|---|---|---|---|---|
| S1 | 135 of 135 | 2.70 | 38 | 10 | 28 | 9 | 67 of 120 |
| S2 | 134 of 135 | 2.70 | 22 | 7 | 15 | 5 | 64 of 120 |
| X1 | 134 of 135 | 2.65 | 15 | 4 | 11 | 1 | 64 of 120 |
| X2 | 134 of 135 | 2.68 | 17 | 2 | 15 | 5 | 71 of 120 |
| C1 | 135 of 135 | 2.69 | 27 | 8 | 19 | 3 | 69 of 120 |
| C2 | 135 of 135 | 2.69 | 28 | 8 | 20 | 4 | 81 of 120 |
| C3 | 135 of 135 | 2.75 | 40 | 12 | 28 | 6 | 93 of 120 |
| X3 | 135 of 135 | 2.70 | 60 | 24 | 36 | 7 | 84 of 120 |

Forty detections passed the priority cutoff. All cutouts were viewed. Several of the top-ranked ones sit on detector-edge bands or streaks, so a high rank is not evidence of a real object. The per-detection list and cutouts stay local in data/overnight/REPORT.md.

## E1 candidates in 2015 and 2017 images

None linked. The inverted column is the same search on inverted images, which is what noise gives.

| Number | Rank | Best score | Inverted |
|---|---|---|---|
| 1 | 0.808 | 2.62 | 2.82 |
| 2 | 0.736 | 3.39 | 2.79 |
| 3 | 0.687 | 2.96 | 3.39 |
| 4 | 0.691 | 3.58 | 4.56 |
| 5 | 0.682 | 3.34 | 2.96 |
| 6 | 0.615 | 3.41 | 3.57 |

## Other-season checks, 2015 and 2017

None of the five cleanest detections linked. The rule needs 6.5. The expected score assumes the source is real, at its discovery brightness and on its discovery path. That brightness is probably an overestimate, because only detections above a cutoff are kept.

| Field | Usable nights | Best score | Inverted images | Expected with exact motion |
|---|---|---|---|---|
| X2 | 12 of 14 | 3.45 | 3.39 | 9.6 |
| X1 | 13 of 14 | 3.82 | 3.58 | 10.8 |
| C3 | 8 of 9 | 3.17 | 3.41 | 6.9 |
| C3 | 9 of 9 | 4.51 | 2.69 | 8.0 |
| X3 | 10 of 11 | 3.40 | 2.90 | 8.2 |

These checks are weak and do not rule the detections out. The expected scores assume the 2016 motion is known exactly, which it is not. Simulated objects of similar brightness in the same five tiles had a typical (median) motion error of 46 to 67 arcsec per year, against a search limit of 50. Adding such objects to the same 2015 and 2017 maps, the check linked 35% (X2), 44% (X1), 29% and 15% (C3) and 34% (X3), or 3 to 39% if they are 20% fainter. The same limit applies to the E1 checks.

The path formula itself is good. It matched JPL Horizons positions for 12 made-up orbits within 0.35 arcsec over three years. The motion error lies almost entirely along the parallax direction, because 40 days cannot separate distance from motion. Nights were chosen by date and seeing only, the sharpest 1 r, 1 i and 2 z each.

## Wider recheck

The first check tried motions within 50 arcsec per year. wide_paths.py follows the uncertain direction to 400 arcsec per year, or to the limits on distance and bound speed. The cutoff of 6.0 was fixed before scoring, from 600 searches on empty sky and inverted images that reached 5.30.

None of the five passed.

| Field | Score | Inverted | Noise searches at least as high | Real objects caught | Same, 20% fainter | Real objects scoring this low |
|---|---|---|---|---|---|---|
| X2 | 4.43 | 3.78 | 38% | 83% | 60% | 3 to 4% |
| X1 | 3.82 | 4.15 | 91% | 76% | 75% | 0 to 1% |
| C3 | 4.28 | 3.65 | 39% | 70% | 32% | 3 to 10% |
| C3 | 4.25 | 3.42 | 10% | 60% | 45% | 15 to 18% |
| X3 | 4.06 | 3.97 | 73% | 98% | 64% | 0% |

The last three columns come from 120 simulated objects per row and brightness, placed in the same 2015 and 2017 maps with measured 2016 motion errors. They assume constant brightness. X1, X3 and X2 are very unlikely to be real. The second C3 detection is the least certain. The E1 candidates have not had this wider check.

## Limits

- S2 t+05+04, X1 t+05-04 and X2 t+05-04 were not searched. Images cover about 14% of each tile, too little to set a cutoff.
- X3: the archive copy of c4d_161201_012249 (i band) does not match its published MD5 and CCD N11 cannot be decoded. N11 was left out of six tiles. The exposure's other CCDs were used; they decode with normal noise.
- C3 and X3 used the sharpest 1 r, 1 i and 2 z exposures per night: 35 of 182 and 28 of 122.
- The current config masks quality code 7 pixels, which the project notes say to keep in new fields.
- Only the five detections above were checked in other seasons. The other 35 priority detections were not.
- Removed for disk space: nightly maps of tiles without a priority detection, and C3 and X3 images that no priority tile uses. All can be rebuilt or downloaded again.
- Other damaged archive files: c4d_151113_034422, c4d_151103_013248 and c4d_151113_011401 (v1 images) return BADFFILE and were skipped.
- During this run, a whole file that failed its MD5 check twice was fetched again per CCD without a checksum. Only the X3 exposure above was affected. Fixed afterwards: field_search.py now stops with DamagedFile and saves nothing. Requests for only a few CCDs still have no checksum, because the archive does not publish one.

## Running it

From the project root. Output goes to data/overnight, images to data/field_runs.

```sh
.venv/bin/python -B scripts/overnight/plan.py x1                        # exposure list and headers
.venv/bin/python -B scripts/overnight/pick.py c3                        # deep fields only, before the search
.venv/bin/python -B scripts/overnight/run.py all x1 x2                  # download, injections, search, cutouts
.venv/bin/python -B scripts/overnight/season_check.py FIELD TILE INDEX  # 2015 and 2017 check of one detection
```

The wider recheck of one detection is motion_errors.py, then wide_check.py prepare, calibrate and score. motion_jpl.py compares the path formula with JPL Horizons.

later.sh chained C3, X3 and the E1 checks (e1.py). The scripts need archive_pool.py and the matching field_search.py and cross_archive.py changes.
