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

| Field | Usable nights | Best score | Inverted images | Expected if real |
|---|---|---|---|---|
| X2 | 12 of 14 | 3.45 | 3.39 | 9.6 |
| X1 | 13 of 14 | 3.82 | 3.58 | 10.8 |
| C3 | 8 of 9 | 3.17 | 3.41 | 6.9 |
| C3 | 9 of 9 | 4.51 | 2.69 | 8.0 |
| X3 | 10 of 11 | 3.40 | 2.90 | 8.2 |

X2 and X1 are strong non-detections. C3 and X3 are weaker because fewer nights had r, i and z together. Nights were chosen by date and seeing only, the sharpest 1 r, 1 i and 2 z each.

## Limits

- S2 t+05+04, X1 t+05-04 and X2 t+05-04 were not searched. Images cover about 14% of each tile, too little to set a cutoff.
- X3: the archive copy of c4d_161201_012249 (i band) does not match its published MD5 and CCD N11 cannot be decoded. N11 was left out of six tiles. The exposure's other CCDs were used; they decode with normal noise.
- C3 and X3 used the sharpest 1 r, 1 i and 2 z exposures per night: 35 of 182 and 28 of 122.
- The current config masks quality code 7 pixels, which the project notes say to keep in new fields.
- Only the five detections above were checked in other seasons. The other 35 priority detections were not.
- Removed for disk space: nightly maps of tiles without a priority detection, and C3 and X3 images that no priority tile uses. All can be rebuilt or downloaded again.
- Other damaged archive files: c4d_151113_034422, c4d_151103_013248 and c4d_151113_011401 (v1 images) return BADFFILE and were skipped.
- When a whole-file MD5 check fails twice, field_search.py falls back to per-CCD requests without a checksum. Only the X3 exposure above was affected in the eight field downloads.

## Running it

From the project root. Output goes to data/overnight, images to data/field_runs.

```sh
.venv/bin/python -B scripts/overnight/plan.py x1                        # exposure list and headers
.venv/bin/python -B scripts/overnight/pick.py c3                        # deep fields only, before the search
.venv/bin/python -B scripts/overnight/run.py all x1 x2                  # download, injections, search, cutouts
.venv/bin/python -B scripts/overnight/season_check.py FIELD TILE INDEX  # 2015 and 2017 check of one detection
```

later.sh chained C3, X3 and the E1 checks (e1.py). The scripts need archive_pool.py and the matching field_search.py and cross_archive.py changes.
