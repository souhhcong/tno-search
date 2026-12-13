# Instructions for agents

Search for faint, distant solar-system objects in DECam images. Current status is in [PROGRESS.md](PROGRESS.md).

## Where we are (13 December 2026)

The detector is **not ready for production data**. Do not start new full-field discovery runs until a version passes the evaluation step below.

- Baseline to beat: `v10_baseline`.
- `v14_klip_paco` looked better on the fields it was built on, then failed on X2 and C1 (157 vs 160 of 300 fakes at the matched 5-false-alarm cutoff). Do not promote it.
- **`v13_d180` passed its frozen validation on X2 `t-03+02` on 13 December 2026** (371 against 302 of 600 fakes, 0.37 mag deeper). Next is the evaluation step. It is still not cleared for production.
- The multi-season search (`v13_multiseason`) is the version it grew from. It beats the single-season baseline by about 0.38 mag on the tuning tile (five seasons) and 0.33 mag on X2 (three seasons).
- The local-noise step (`v13_local`) helped on the tuning tile but not on X2, and missed its validation by one fake.

## The loop: tune, validate, evaluate

| Step | Tiles | Location | When |
|---|---|---|---|
| 1. Tune | E1 `t-04+02` (five seasons, 2014–2018, over 85% of the tile) | this Mac | as often as you like |
| 2. Validate | X2 `t-03+02` (three seasons, 2015–2017) | this Mac | once per finished idea |
| 3. Evaluate | about 8 tiles from S1, S2, X1, X3, C1, C2, C3, plus the noisy E1 `t-04+04` | Google Drive | only after validation passes |

1. Tune accuracy and speed on the tuning tile only.
2. Freeze the code and write down the pass criteria **before** running validation. Compare with the baseline on the same fakes and the same shuffles.
3. If it passes, download the evaluation tiles, run the frozen code once, save the results, then delete the downloaded copies. Images never change, so upload only results, never the images again.
4. Only a version that passes evaluation may be considered for production. Ask the user first.

The tuning tile was E1 `t+03+01` until 13 December 2026. It was replaced because its five seasons overlap on only 41% of it.

### Tuning results

E1 `t-04+02`, 600 fakes of magnitude 23–26 with real star shapes, placed in the raw images of all five seasons. Controls are 30 night shuffles plus anti-parallax. Measured 13 December 2026 with `scripts/bench/tile5.py`.

| Search | Cutoff at 5 false alarms/deg² | Fakes found | 50% depth | Seconds per tile |
|---|---|---|---|---|
| `v10_baseline`, 2016 only | 7.44 | 379 | 24.92 | 3 |
| `v13_multiseason`, five seasons | 10.06 | 448 (+80, −11) | 25.30 | 12 |
| `v10_local`, 2016 only | 7.09 | 385 (+17, −11) | 25.01 | 4 |
| **`v13_local`, five seasons** | **8.04** | **468 (+96, −7)** | **25.46** | 12 |

```sh
.venv/bin/python -B scripts/bench/tile5.py build    # about 5 min, skips maps that exist
.venv/bin/python -B scripts/bench/tile5.py run      # about 10 min
.venv/bin/python -B scripts/bench/tile5.py report
```

The `_local` versions first run `scripts/bench/local_noise.py` on the maps (`tile5.py run --local`). It gives a patch of sky less weight on nights when it is noisy. The cause it fixes was the glow of a saturated star near the tile edge, which made 14 of the 15 strongest false peaks. Against `v13_multiseason` alone it gains 27 fakes and loses 7. Its settings were the first ones tried and have not been tuned.

465 of the 468 hits also follow the true five-year path. In rounds with fakes, `v13_local` shows about 65 extra peaks per round above the cutoff, mostly second copies of a bright fake on a slightly wrong path. Clean sky shows none. Merge these copies before any real search.

### Linker work on E1, unfinished (stopped 13 December 2026)

`v13_local` misses 132 of the 600 fakes: 52 had no usable starting point in 2016, 47 were below the cutoff even on the true path, 22 started correctly but ended on the wrong path, and 11 had too few nights or seasons. All 52 were visible in at least one other season.

`scripts/bench/v15_anchors.py` can start from any season. Fakes found at the old fixed cutoff of 8.04, not a matched cutoff:

| Start from | Fakes found | Seconds per map for the added season |
|---|---|---|
| 2016 | 471 | 4–6 (2016 itself) |
| 2016 + 2014 | 497 (+26, −0) | about 45 |
| 2016 + 2017 | 503 (+35, −3) | about 100 |
| 2016 + 2017 + 2014 | 512 (+42, −1) | about 145 |

Only the clean map and anti-parallax were checked for false alarms (best peak 7.88 in every case), so the gain is **not confirmed**. The user stopped the run because starting from 2017 is too slow. Finding starting points takes most of the time, not linking. Make that step faster before running the night shuffles. Other programs were also using the GPU, so the times may be too high.

### `v13_d180`: 180–2000 AU, accuracy and speed (13 December 2026)

Same 600 fakes (250–2000 AU), shuffles and tile as above, run with `tile5.py run --dmin 180`. Validation 2 below passed.

| Version | Cutoff at 5 false alarms/deg² | Fakes found | At zero false alarms | 50% depth | Clean tile | Shuffled tile |
|---|---|---|---|---|---|---|
| `v13_d180_slow` (before the speed-up) | 8.39 | 467 | 464 | 25.40 | 5.6 s | 6.1 s |
| **`v13_d180`** | **8.29** | **466 (+5, −6)** | **466 (+7, −5)** | **25.39** | **1.1 s** | **1.2 s** |

Neither shows a clean-sky peak above its cutoff. The linker now ranks paths on the 2015 and 2017 nights first, then scores the best 1,024 per seed on all other-season nights.

At 180–250 AU, which the 600 fakes do not cover, the old version finds 402 and the new one 396 of 573 fakes (+19, −25, p = 0.45), each at its own cutoff. No loss is proven, but up to about 3% is possible. By magnitude, the new version finds 171 of 188 at 20–23, 116 of 125 at 23–24, 99 of 126 at 24–25 and 10 of 134 at 25–26. These fakes were added to the finished maps with a round star shape, which is an easier test than fakes in the raw images.

Faster settings that lost fakes, so do not retry them as they are: fewer paths per seed plus a higher starting cutoff (0.65 s, 459 found), a 1.5″ starting grid (446), wider merging of starting points (456), and re-ranking on the coarse map before the fine check (460). Refining the starting points at full resolution does not reduce their velocity error.

### Validation 1: X2 `t-03+02`, 13 December 2026 — failed by one fake

Code and criteria were frozen first (`data/bench/validate_x2_t-03+02/freeze.json`). 600 new fakes, three seasons, run once with `tile5.py --tile x2`.

| Search | Cutoff at 5 false alarms/deg² | Fakes found | 50% depth | Clean-sky peaks |
|---|---|---|---|---|
| `v10_baseline` | 6.98 | 324 | 24.61 | 1 |
| `v10_local` | 6.98 | 323 | 24.61 | 1 |
| `v13_multiseason` | 8.53 | 389 (+65, −0) | 24.95 | 0 |
| `v13_local` | 8.52 | 385 (+62, −1) | 24.93 | 0 |

- The multi-season gain holds on a new field: about 0.33 mag with three seasons.
- The noise step does **not** help here. It finds 4 fewer fakes than `v13_multiseason`, and the rule allowed 3. A difference that small is consistent with chance, but the rule was fixed beforehand, so `v13_local` did not pass. Do not change the rule afterwards.
- `v13_multiseason` was a comparison in this test, not the version being validated. Do not call it validated without its own frozen test.
- X2 `t-03+02` has now been used once. Do not tune on it.

Repeat runs of the GPU linker differ by about 1 fake in 150, cause unknown.

The maps with fakes for both tiles were deleted to save space. `tile5.py build` recreates them in about 5 minutes.

### Validation 2: X2 `t-03+02`, `v13_d180`, 13 December 2026 — passed

Code and criteria were frozen first (`data/bench/validate_x2_t-03+02_d180/freeze.json`). 600 new fakes at 250–2000 AU, three seasons, run once with `tile5.py --tile x2_d180`.

| Search | Cutoff at 5 false alarms/deg² | Fakes found | At zero false alarms | 50% depth | Clean-sky peaks | Clean tile |
|---|---|---|---|---|---|---|
| `v10_baseline` | 6.98 | 302 | 291 | 24.56 | 1 | 2.3 s |
| **`v13_d180`** | **8.25** | **371 (+73, −4)** | **358 (+69, −2)** | **24.93** | **0** | **1.1 s** |

- Another 300 fakes at 180–250 AU were reported only, because `v10_baseline` does not search there: `v13_d180` finds 172, with 50% depth 24.72.
- This is the second validation on this tile, with new fakes but the same images and the same night shuffles. Nothing was tuned on it. Use a different tile for the next validation.

The maps with fakes were deleted to save space. `tile5.py build --tile x2_d180` recreates them in about 6 minutes.

The exact evaluation tiles in each field have not been picked yet. Pick them before looking at any results.

### Seasons we have images for

Measured 13 December 2026. A season counts where it has at least 3 nights. "Most of the tile" means all seasons overlap on at least 70% of it.

| Field | Seasons | Tiles where they cover most of the tile |
|---|---|---|
| E1 | 2014–2018 | `t+03-02`, `t+04-02`, `t+05-02`, `t+04+01`, `t-03+02`, `t-04+02`, `t-05+02`, `t-02+03`, `t-03+03`, `t-04+03` |
| X1 | 2015–2017 | `t+02+01` |
| X2 | 2015–2017 | `t-03+02`, `t-02+02` |
| X3 | 2015–2017 | `t+05-01`, `t+04-01` |
| C2 | 2015–2017 | `t-05+02` |
| C3 | 2015–2017 | `t+03-04` |
| S1, S2, C1 | 2016 only | none |

All other tiles have 2016 only or thin, partial extra seasons. Per-tile coverage is in `data/drive_manifest/season_coverage.json`.

## Rules that keep the test honest

- **E2 is sealed** for the final blind test. Never download, open or search it.
- Do not tune on validation or evaluation tiles. If you study a failure on an evaluation tile and fix it, that tile becomes a tuning tile and a fresh one replaces it.
- Use at least 600 fakes per tile, placed in the raw images with real star shapes. With 150–200, a small gain cannot be told from luck.
- Compare detectors at matched false-alarm cutoffs, with fixed seeds. Never seed with Python's `hash()`: it changes every run and made early v14 comparisons unreproducible.
- Report failures and losses as plainly as gains.

## Data on Google Drive

Raw public images go to the user's SOUHHCONG Google Drive, through the rclone remote `tnodrive`, in the folder `tno-search`. Each bundle holds one CCD from one folder: `data/field_runs/x3/raw` CCD S12 is `field_runs/x3/raw/S12.tar`.

```sh
.venv/bin/python -B scripts/drive_bundles.py plan     # list bundles
.venv/bin/python -B scripts/drive_bundles.py upload   # resumable
.venv/bin/python -B scripts/drive_bundles.py verify   # compare all bundles with Drive
```

To get one CCD back, run this from the project root. The tar restores files to their original paths:

```sh
rclone copy tnodrive:tno-search/field_runs/x3/raw/S12.tar data/drive_staging/
tar -xf data/drive_staging/S12.tar
```

- The first upload (765 bundles, 40,607 files, 111.8 GB) finished and every bundle matched Drive on 13 December 2026. Images downloaded later, such as `data/overnight/seasons/s2/raw`, are not on Drive yet. Run `upload` again once those downloads finish, then `verify`. Do not use `data/drive_staging` while an upload is running.
- `data/drive_manifest/` holds the checksums. Keep it.
- **Never delete local images without the user's explicit yes**, and only after `verify` passes. Many folders under `data/` are links to these images and stop working when they are gone.
- If rclone says the sign-in has expired, the user must sign in again.

## Other standing rules

- Candidate lists, cutouts and `data/candidate_a` stay on this Mac.
- Keep at least 20 GB of disk free.
- Do not edit `scripts/v9/code/` or `scripts/v10_*.py`. Add new versions beside them.
- Ask before downloading data, committing, pushing or contacting anyone.
- **A GPU failure never becomes a CPU run.** If the GPU is missing, its code does not compile or a GPU call fails, stop with an error. Use the CPU only when it is asked for by name (`device="cpu"`, `V10_DEVICE=cpu`). Run the `v10_*` scripts with `V10_DEVICE=metal`, because their default `auto` still falls back. Tests must fail, not skip, when the GPU code is broken.
