# Tuning on E1 `t-04+02`

> Depths here use the old fakes and are 0.04–0.17 mag too deep. See [fakes.md](fakes.md).

## KBMOD against our single-season searches (started 15 December 2026)

Run on Modal GPUs at the user's request (`scripts/kbmod_compare/kbmod_bench.py`, `kbmod_modal.py`, KBMOD commit `2f478b1a`). KBMOD searches the same 2016 nightly maps of E1 `t-04+02` (`e1_kbo`, 600 KBO-colour fakes), as sci = psi/phi, var = 1/phi with a one-pixel PSF, so only the search and its statistic differ. Parallax is removed per distance slice (24 slices, 250–2000 AU), and KBMOD's velocity grid covers the rest. KBMOD settings are its defaults except: `num_obs` 4 of 8 nights, every night kept, DBSCAN off (peaks within 4″ merged instead, as v10 does), results collected above likelihood 5. Controls are v10's: anti-parallax and the same 30 night shuffles.

Fixed before any result: the primary number is fakes found at `far_5`, KBMOD against `v10_baseline` and against `v17_tier1_v2_d12_1s`, paired one-sided binomial test each way, with fake positions corrected for light time. Also reported: `zero_ctrl` and `far_10`, m50, clean-sky peaks above each cutoff and GPU time. Caveat: `v17_tier1_v2_d12_1s` also searches 180–250 AU, where no fake is.

**Result (15 December 2026): KBMOD finds fewer fakes than both our searches at every cutoff.** 600 fakes, light-time positions, controls 0.737 deg²:

| Cutoff | `v10_baseline` | KBMOD | `v17_tier1_v2_d12_1s` |
|---|---|---|---|
| `zero_ctrl` | 348 (thr 7.75) | 245 (thr 15.18) | 369 (thr 7.15) |
| **`far_5`** | **357** (7.44, m50 24.79) | **281** (12.80, m50 24.37) | **379** (7.01, m50 24.91) |
| `far_10` | 364 | 294 | 382 |
| `far_30` | 379 | 310 | 390 |

At `far_5`: `v10_baseline` against KBMOD +95 −19 (p = 1e-13), `v17` against KBMOD +110 −12 (p = 3e-21). No search has a clean-sky peak above its `far_5` cutoff. KBMOD took 242 GPU-seconds per search on a T4 (7–13 min wall per search with resampling and process start), against 3.8 s for v10 on this Mac.

Why: KBMOD finds the fakes but cannot set a low cutoff. It has a candidate within 2″ of 96% of fakes at 23.0–23.5 mag and 94% at 24.0–24.5. The 10 bright fakes it misses entirely mostly fall on the CCD on 3 nights or fewer, below `num_obs` 4. Its top control peaks all sit at one fixed residual near (280″ E, 160″ S), found at 1391–1745 AU in nearly every night shuffle (likelihood up to 15.2). Its likelihood with σ-G clipping keeps stacking it, while v10's capped nightly SNR does not. This is the same failure as on S2.

Exploratory, chosen after seeing the result: masking a 40″ disc around that residual for all three searches lowers KBMOD's `far_5` cutoff to 9.99, and KBMOD finds 326 of 594, against 354 for `v10_baseline` and 376 for `v17`. KBMOD still trails, because its noise tail on these maps is heavier (cutoff near 10 against near 7).

Numbers: `data/decam_multi_season/bench/tune_e1_t-04+02_kbo/runs/kbmod/compare.json`.

### Second run: per-exposure difference images, KBMOD's PSF and its filters (started 15 December 2026)

KBMOD gets the 30 per-exposure difference images (r, i, z on 8 nights) that our map builder makes before it combines nights (`--export-diffs`). The rebuilt nightly maps were bit-identical to the ones searched above, so the fakes are the same. KBMOD makes its own psi and phi with a Gaussian PSF of σ = 1.36 px (the 1.6″ the images are matched to). Each exposure's variance is its pixel σ² times a measured factor of 1.7–3.2 (median 2.9), the spread of PSF-filtered noise on blank sky. Resampling correlates the noise, and without the factor KBMOD would weight the exposures wrongly; a careful KBMOD user would make the same correction. `num_obs` is KBMOD's default of 10 of 30. Results are collected above likelihood 6, below KBMOD's default of 10, so the controls set the cutoff. Shuffles move every exposure of a night to another night's slot, with v10's 30 permutations. Run on Modal A10Gs.

Four versions from one search per slice:
- `kbmod_exp`: no extra filter.
- `kbmod_exp_peak`: KBMOD's `peak_offset_filter` (default 6 px, on 21×21 mean coadds).
- `kbmod_exp_line`: KBMOD's `predictive_line_cluster` (default parameters 4.0, 2, 60).
- `kbmod_exp_cnn`: KBMOD's `filter_stamps_by_cnn`. KBMOD ships no trained model, so a ResNet-18 in KBMOD's own wrapper is trained here, cross-fitted. Fold A is fake rounds 1–2, anti-parallax and shuffles 0–14; fold B is rounds 3–4, clean sky and shuffles 15–29. Each fold is classified by the model trained on the other. Rows within 2″ of a fake are real, rows of control searches are bogus. Only rows at likelihood 7 or more have stamps; others fail this filter.

Fixed before any result: the same primary number and tests as above, for each of the four versions against `v10_baseline` and `v17_tier1_v2_d12_1s`.

**Result (15 December 2026): every KBMOD version finds fewer fakes than both our searches.** Fakes found of 600 (cutoff):

| Version | `zero_ctrl` | **`far_5`** | m50 at `far_5` | `far_30` |
|---|---|---|---|---|
| `v10_baseline` | 348 | **357** (7.44) | 24.79 | 379 |
| `v17_tier1_v2_d12_1s` | 369 | **379** (7.01) | 24.91 | 390 |
| KBMOD on nightly maps (first run) | 245 | **281** (12.80) | 24.37 | 310 |
| `kbmod_exp` | 232 | **260** (14.86) | 24.25 | 290 |
| `kbmod_exp_peak` | 241 | **273** (14.03) | 24.32 | 293 |
| `kbmod_exp_line` | 222 | **258** (13.13) | 24.24 | 281 |
| `kbmod_exp_cnn` | 287 | **327** (11.18) | 24.61 | 356 |

At `far_5`, `v10_baseline` against the best KBMOD version (`kbmod_exp_cnn`) is +61 −31 (p = 0.001), and `v17` against it +75 −23 (p = 7e-8). Against the other three: `v10` +106 to +120, −21 to −22; `v17` +121 to +135, −14 to −15. No version has a clean-sky peak above its `far_5` cutoff.

- KBMOD's own psi and phi on 30 exposures do slightly worse than our nightly maps (260 against 281). It finds a candidate for 93–97% of fakes brighter than 24.5 mag, but the cutoff is 14.9.
- The cutoff is set again by the fixed residual near (280″ E, 160″ S) at 1391–1745 AU, which tops the controls of every version. The peak-offset filter removes some of its copies (cutoff 14.0, +13 fakes). Line clustering removes fakes as well and gains nothing.
- The CNN rejects most of the residual and of shuffle noise. Out of fold it passes 90–96% of stamps within 2″ of a fake and 0.2–7% of control stamps, lowering the cutoff to 11.2 for +67 fakes. It was trained on this tile, cross-fitted, so it may know this tile's residual better than a model from elsewhere would; even so it stays behind both our searches.
- Cost: 624 A10G-seconds per search (about 10 min wall), about $11.50 for the 36 searches, under $0.30 for the CNN, against 3.8 s per search for v10 on this Mac. Run in Modal workspace `combi9144`, all on free credit.

Numbers: `data/decam_multi_season/bench/tune_e1_t-04+02_kbo/runs/kbmod_exp/compare.json`. Slice results with stamps: `data/decam_multi_season/bench/tune_e1_t-04+02_kbo/kbmod/results_exp/`, CNN classes in `kbmod/cnn/`.

## More nights in the 2016 window: none usable (15 December 2026)

Inside the 2016 window (19 October – 2 December) the archive has 17 unused r, i and z exposures of the tuning tile. 14 have masks and were downloaded (`scripts/decam_multi_season/more16_fetch.py`, 0.30 GB, CCDs S8, S9, S14 and S15, in `data/decam_multi_season/bench/more16/raw`). **All 14 have seeing of 1.67–1.96″, and the map builder drops anything worse than 1.6″** (`TARGET_FWHM` in `scripts/common/v9/code/s2_common.py`), because every image is blurred to a common 1.6″ star size. The 30 searched exposures have 1.02–1.58″ (median 1.25″). So the lists already held every usable night of the window, and `scripts/decam_multi_season/more16_check.py` built identical 8-night maps both ways. Blurring all 44 to 1.96″ would leave the signal unchanged (×0.99).

The blurring itself costs more than the missing nights. Assuming the sky sets the noise and ignoring depth differences, signal on the 30 searched exposures would be ×1.32 at their own star sizes instead of 1.6″, and ×1.45 with the 14 blurry ones added. This estimate is untested. Trying it needs a map builder that weights each exposure by its own star size, not blurring to one size. That is a new version, beside `scripts/common/v9/code/`, which must not be edited.

## `v17_tier1_v2` 1-season & `< 3`-season parity fix (14 December 2026)

Upgrades in `scripts/decam_multi_season/v17_search.py` (`PRESETS["v17_tier1_v2_d12"]`, `use_1s_wide=True`, `dist_pen_1s_near=1.2`, plus `calibrate_1s_branch_from_controls`):
- `use_1s_wide=True`: runs `refine.subpixel()` + `extended(max_fraction=0.2)` + `polish.polish()` on the 1-season branch (matching `v10_baseline`), with 2-pass map-boundary safety.
- `dist_pen_1s_near=1.2`: penalizes `180–250 AU` look-elsewhere noise in the `1s` branch (`0` penalty for `>= 250 AU`).
- `calibrate_1s_branch_from_controls`: aligns the `1s` and `2s+` noise tails per tile using control runs only (`far_1s_frac=0.30`).

**`e1_kbo` (`t-04+02`, `far_5`, 600 KBO fakes):**
- `1s` regime: `v17_tier1_final` `355/600` (`m50=24.777`, `0.57 s/tile`) → `v17_tier1_v2_d12` **`375/600`** (`m50=24.895`, `+0.118 mag`, `0` clean peaks, `0.82 s/tile`).
- `2s_15`: `387/600` (`24.960`, `0` clean); `2s_17`: `410/600` (`25.082`, `0` clean); `3s`: `412/600` (`25.109`, `0` clean); `5s`: `452/600` (`25.291`, `+15 -4 p=0.0096` vs `v13_d180`, `0` clean, `1.56 s/tile`).

**Diagnostic check on Evaluation 2 failure tiles (`s1 t+00+02` and `e1 t+03-02`, now tuning tiles):**
- `s1 t+00+02` (1-season, `v10_baseline = 308/600`, `m50=24.523`): `v17_tier1_final` `305/600` (`24.507`, `0` clean, `1.08 s`) → `v17_tier1_v2_d12` **`325/600`** (`24.614`, `+19 / −2`, `p = 1.1e-4` vs `v10_baseline`, `0` clean, `76/150` at 180–250 AU, `1.25 s`).
- `e1 t+03-02` (5-season, corrected with `t-04+02_0_reserve.json`, vs `v10_baseline = 397/600`, `m50=25.063`): `v17_tier1_final` **`479/600`** (`25.436`, `0` clean peaks, `106/150` at 180–250 AU, `5.19 s`); `v17_tier1_v2_d12` **`479/600`** (`25.436`, `0` clean peaks, `105/150` at 180–250 AU, `2.59 s` median); `v17_tier1_v2_d12_cal` (`delta_1s=0.947`) `481/600` (`25.449`, `2` clean peaks, `2.59 s`). (The earlier `7` clean peaks were caused by `E1_14_18` pointing to `adjacent.json` instead of `reserve.json`.)

## Tuning results

E1 `t-04+02`, 600 fakes of magnitude 23–26 with real star shapes, placed in the raw images of all five seasons. Controls are 30 night shuffles plus anti-parallax. Measured 13 December 2026 with `scripts/decam_multi_season/tile5.py`.

| Search | Cutoff at 5 false alarms/deg² | Fakes found | 50% depth | Seconds per tile |
|---|---|---|---|---|
| `v10_baseline`, 2016 only | 7.44 | 379 | 24.92 | 3 |
| `v13_multiseason`, five seasons | 10.06 | 448 (+80, −11) | 25.30 | 12 |
| `v10_local`, 2016 only | 7.09 | 385 (+17, −11) | 25.01 | 4 |
| **`v13_local`, five seasons** | **8.04** | **468 (+96, −7)** | **25.46** | 12 |

```sh
.venv/bin/python -B scripts/decam_multi_season/tile5.py build    # about 5 min, skips maps that exist
.venv/bin/python -B scripts/decam_multi_season/tile5.py run      # about 10 min
.venv/bin/python -B scripts/decam_multi_season/tile5.py report
```

The `_local` versions first run `scripts/decam_multi_season/local_noise.py` on the maps (`tile5.py run --local`). It gives a patch of sky less weight on nights when it is noisy. The cause it fixes was the glow of a saturated star near the tile edge, which made 14 of the 15 strongest false peaks. Against `v13_multiseason` alone it gains 27 fakes and loses 7. Its settings were the first ones tried and have not been tuned.

465 of the 468 hits also follow the true five-year path. In rounds with fakes, `v13_local` shows about 65 extra peaks per round above the cutoff, mostly second copies of a bright fake on a slightly wrong path. Clean sky shows none. Merge these copies before any real search.

## Linker work on E1, unfinished (stopped 13 December 2026)

`v13_local` misses 132 of the 600 fakes: 52 had no usable starting point in 2016, 47 were below the cutoff even on the true path, 22 started correctly but ended on the wrong path, and 11 had too few nights or seasons. All 52 were visible in at least one other season.

`scripts/decam_multi_season/v15_anchors.py` can start from any season. Fakes found at the old fixed cutoff of 8.04, not a matched cutoff:

| Start from | Fakes found | Seconds per map for the added season |
|---|---|---|
| 2016 | 471 | 4–6 (2016 itself) |
| 2016 + 2014 | 497 (+26, −0) | about 45 |
| 2016 + 2017 | 503 (+35, −3) | about 100 |
| 2016 + 2017 + 2014 | 512 (+42, −1) | about 145 |

Only the clean map and anti-parallax were checked for false alarms (best peak 7.88 in every case), so the gain is **not confirmed**. The user stopped the run because starting from 2017 is too slow. Finding starting points takes most of the time, not linking. Make that step faster before running the night shuffles. Other programs were also using the GPU, so the times may be too high.

## `v13_d180`: 180–2000 AU, accuracy and speed (13 December 2026)

Same 600 fakes (250–2000 AU), shuffles and tile as above, run with `tile5.py run --dmin 180`. [Validation 2](validation.md) passed.

| Version | Cutoff at 5 false alarms/deg² | Fakes found | At zero false alarms | 50% depth | Clean tile | Shuffled tile |
|---|---|---|---|---|---|---|
| `v13_d180_slow` (before the speed-up) | 8.39 | 467 | 464 | 25.40 | 5.6 s | 6.1 s |
| **`v13_d180`** | **8.29** | **466 (+5, −6)** | **466 (+7, −5)** | **25.39** | **1.1 s** | **1.2 s** |

Neither shows a clean-sky peak above its cutoff. The linker now ranks paths on the 2015 and 2017 nights first, then scores the best 1,024 per seed on all other-season nights.

At 180–250 AU, which the 600 fakes do not cover, the old version finds 402 and the new one 396 of 573 fakes (+19, −25, p = 0.45), each at its own cutoff. No loss is proven, but up to about 3% is possible. By magnitude, the new version finds 171 of 188 at 20–23, 116 of 125 at 23–24, 99 of 126 at 24–25 and 10 of 134 at 25–26. These fakes were added to the finished maps with a round star shape, which is an easier test than fakes in the raw images.

Faster settings that lost fakes, so do not retry them as they are: fewer paths per seed plus a higher starting cutoff (0.65 s, 459 found), a 1.5″ starting grid (446), wider merging of starting points (456), and re-ranking on the coarse map before the fine check (460). Refining the starting points at full resolution does not reduce their velocity error.

## Sequential multi-season cascade on `e1_kbo` (14 December 2026)

`scripts/decam_multi_season/cascade.py` runs a loose Stage-1 GPU search (`v13_d180`), then checks candidates sequentially on independent seasons (`2014 → 2018` in `bench`, or `12` unused 2016 nights / `47` exposures in `bench5`), refitting the orbit after each passed season and stopping immediately on rejection. Measured on `e1_kbo` (`600` KBO-colour fakes, `0.737 deg²` controls):

| Setup | Stage-1 cutoff | Stage-1 ctrl peaks | Confirmed ctrl (FAR) | Confirmed fakes (`m50`) | Probable+confirmed (`m50`) | Clean peaks |
|---|---|---:|---:|---:|---:|---:|
| `cascade_3_to_5` (`2015–2017` → `2014` → `2018`, `far_30`) | 7.89 | 22 (10 killed at `2014`) | **0 (0.0 /deg²)** | 345 (24.75) | 347 (24.76) | 0 |
| `cascade_3_to_5` (`far_300`) | 7.49 | 218 (102 killed at `2014`) | **0 (0.0 /deg²)** | 345 (24.75) | 347 (24.76) | 0 |
| `cascade_5_plus_unused` (`v13_d180` → 12 unused 2016 nights, `far_5`) | 8.29 | 3 | **0 (0.0 /deg²)** | 428 (25.17) | 436 (25.21) | 0 |
| `cascade_5_plus_unused` (`far_30`) | 8.00 | 22 | **0 (0.0 /deg²)** | 429 (25.18) | 438 (25.23) | 0 |
| `cascade_5_plus_unused` (`far_300`) | 7.55 | 219 | **0 (0.0 /deg²)** | **430 (25.18)** | **442 (25.25)** | 0 |

## Open problem: maps too narrow for near objects

**Fixed in `tile5.py` for `d_min < 250` AU (`14 December 2026`).** `v13_d180` searched from 180 AU, but `tile5.build()` used `EXTENT = (900, 760)` in `raw_dir()`, and `1100"×860"` was still too small. An object from the tile's edge at escape speed can be 2,260″ away at 180 AU, 1,650″ at 250 AU and 1,090″ at 400 AU. `tile5.layer_extent()` now uses `(1250, 950)` for `15_17` and `(1550, 1150)` for `14_18` when `d_min < 250` AU (cutting `180–250 AU` season loss from `26.8%` to `< 3%` while keeping `d_min >= 250` AU unchanged).

## `v18`: motion toward or away from us (14 December 2026)

`v17` keeps an object's distance fixed for up to four years, which bends the path of a near object by arcseconds. `v18` (`decam_multi_season/v18_search.py`) follows the exact path, with the line-of-sight speed as a sixth number limited to bound orbits. Best possible fit to 100 full-gravity orbits per range, on the 27 nights of a five-season E1 tile (`path_check.py`), signal kept as median and worst 5%:

| Distance | `v17` | `v18` |
|---|---|---|
| 180–250 AU | 0.73, 0.40 | 1.00, 1.00 |
| 250–400 AU | 0.95, 0.78 | 1.00, 1.00 |
| 400–800 AU | 0.995, 0.98 | 1.00, 1.00 |
| 800–2000 AU | 0.999, 0.998 | 1.00, 1.00 |

**Result on `e1_gravity`** (`decam_multi_season/v18_bench.py`: E1 `t-04+02`, gravity fakes, light-time matching, same fakes and shuffles), at 5 false alarms per deg²:

| Version | Cutoff | 180–2000 AU, of 600 | 180–250 AU, of 600 | Seconds |
|---|---|---|---|---|
| `v10_baseline` | 7.44 | 326 | 75 | 2.8 |
| `v17_tier1_v2` | 7.72 | 460 | 435 | 2.4 |
| `v18_no_speed`: exact path, distance fixed | 7.86 | 465 (+8 −3) | 440 (+8 −3) | 1.7 |
| **`v18`**: 5 trial speeds | 8.16 | **473** (+14 −1, p = 0.0005) | **454** (+19 −0, p = 2e-6) | 6 |
| `v18_7speeds` | 8.19 | 474 (+15 −1) | 454 (+20 −1) | 7 |

Depth gains over `v17` are 0.09 and 0.10 mag. The order is the same at 10 and 30 false alarms per deg². Seven speeds add nothing clear, so `v18` uses five. It **passed Validation 5** on fresh E1 `t-02+02`, where the gain over `v17` held at 180–250 AU (+17 −3) but not beyond 250 AU (+12 −9) ([validation.md](validation.md)). Only E1 has 2014 and 2018 images, so expect less elsewhere: with 2015–2017 only, `v17` already keeps 0.96.

**Tried, not enough:** refitting the paths that `v17` had already found. Near fakes gained 2σ, but noise rose too (cutoff 8.0), for +9 −1 at best. The linker had dropped the others before the refit, so the speed has to be tried in the linking stage.

**Still lost:** in one round of 150 near fakes, 16 of the 125 that score above 8 on their true path are missed. Most have a 2016 starting point that is weak, absent or 2″ off. This is not about motion and affects every version.

`scripts/decam_multi_season/test_kbo_paths.py` and `scripts/decam_multi_season/test_v18.py` guard the path. **Rerun `path_check.py` whenever the search gains years or nearer distances.**

## `v17` unified detector, wide 180 AU maps, and Tier-2 prototype on `e1_kbo` (14 December 2026)

All runs below use `e1_kbo` (`600` KBO-colour fakes in raw images, `30` night shuffles + anti-parallax, `0.737 deg²` controls, `d_min=180` AU). Baseline `v10_baseline` gets `344/600` (`zero_ctrl`, `m50=24.715`) and `353/600` (`far_5`, `m50=24.770`); `v13_d180` gets `441/600` at both `zero_ctrl` (`thr=8.362`, `m50=25.217`) and `far_5` (`thr=8.285`, `m50=25.217`).

### Tier-1 component ablations (`5s`, paired vs `v13_d180`)

| Config | `zero_ctrl` thr / hits | `far_5` thr / hits | `m50` (`far_5`) | Paired vs `v13_d180` (`far_5`) | Clean (`far_5`) | s/tile |
|---|---|---|---|---|---:|---:|
| `static_hard` (`|Z|>3.5` cross-layer / `>=3n`) | 8.797 / 437 | 8.126 / 449 | 25.279 | +15 −7 (p=0.067) | 0 | 1.42 |
| `static_var` (`static_hard` + drop-max-1 `var_slack=1.8`) | 8.729 / 440 | 8.089 / 450 | 25.285 | +15 −6 (p=0.039) | 0 | 1.38 |
| `redesc` (outlier mixture re-scoring — **dropped**) | 8.784 / 436 | 8.294 / 440 | 25.214 | +1 −2 (p=0.88) | 0 | 1.29 |
| `vet_tight` (`bg_slack=0.25+0.025*dx`, `mad=1.25`) | 8.190 / 442 | 8.090 / 442 | 25.224 | +1 −0 (p=0.50) | 0 | 1.19 |
| `dist_012` (`dist_pen_k=0.12`) | 8.123 / 441 | 8.028 / 442 | 25.224 | +1 −0 (p=0.50) | 1 | 1.26 |
| `unified_p25` (`min_seas=2, pen_2s=0.25, 1s`) | 8.362 / 441 | 8.285 / 441 | 25.217 | +0 −0 (p=1.0) | 0 | 1.25 |

### Combined `v17_tier1_final` across season-coverage regimes (`e1_kbo`)

`v17_tier1_final` combines `static_var` (`dilate_px=1`), `vet_tight`, `dist_012`, and unified `1/2/3+` season linking (`pen_2s=0.25`, `delta_1s=0.35`):

| Mode | Compared against | `zero_ctrl` thr / hits | `far_5` thr / hits | `m50` (`far_5`) | Paired (`far_5`) | Clean (`far_5`) | s/tile |
|---|---|---|---:|---:|---|---:|---:|
| `5s` (`2014–2018`) | `v13_d180` (`441`) | 8.464 / 440 | 7.711 / **454** | **25.302** | **+17 −4 (p=0.0036)** | 0 | 1.57 |
| `3s` (`2015–2017`) | `v10_baseline` (`353`) | 7.981 / 406 | 7.665 / **412** | **25.110** | **+60 −1 (p=2.7e-17)** | 0 | 0.91 |
| `2s_15` (`2015+2016`) | `v10_baseline` (`353`) | 7.915 / 363 | 7.494 / **377** | **24.900** | **+29 −5 (p=1.9e-5)** | 0 | 0.90 |
| `2s_17` (`2016+2017`) | `v10_baseline` (`353`) | 8.047 / 391 | 7.526 / **407** | **25.060** | **+58 −4 (p=1.3e-13)** | 0 | 0.94 |
| `1s` (`2016` only) | `v10_baseline` (`353`) | 7.372 / 349 | 7.132 / **356** | **24.783** | +14 −11 (p=0.35) | 0 | 0.73 |

### Wide `180–250 AU` maps (`600` KBO fakes at `180–250 AU` on `e1_kbo`)

| Setup | `zero_ctrl` thr / hits | `far_5` thr / hits | `m50` (`far_5`) | Paired vs `v13_d180_narrow` (`far_5`) | Clean (`far_5`) | s/tile |
|---|---|---|---:|---|---:|---:|
| `v13_d180_narrow` (`900×760`) | 8.362 / 352 | 8.285 / 354 | 24.814 | — | 0 | 1.22 |
| `v17_tier1_narrow` (`900×760`) | 8.464 / 361 | 7.711 / 377 | 24.934 | +35 −12 (p=0.00054) | 0 | 1.57 |
| **`v17_tier1_wide` (`1250×950` / `1550×1150`)** | 8.394 / **379** | 7.705 / **392** | **25.013** | **+52 −14 (p=1.4e-6)** | 0 | 4.75 |

### Tier-2 sharper `1.35"` PSF + deep cross-season template (`v17_process.py`, `250–2000 AU`)

| Setup | `zero_ctrl` thr / hits | `far_5` thr / hits | `m50` (`far_5`) | Paired vs `v17_tier1_final_5s` | Clean (`far_5`) |
|---|---|---|---:|---|---:|
| `v17_tier2_135` (`1.35"` + 5-season template + `15σ` star mask) | 7.892 / **455** (+28 −13, p=0.014) | 7.615 / **458** | **25.321** | +20 −16 (p=0.31) | 0 (3 at `far_30`) |

## Background

- The tuning tile was E1 `t+03+01` until 13 December 2026. It was replaced because its five seasons overlap on only 41% of it. They overlap on over 85% of `t-04+02`.
- `v13_d180` grew from `v13_multiseason`, which beats the single-season baseline by about 0.38 mag on the tuning tile (five seasons) and 0.33 mag on X2 (three seasons).
- `v14_klip_paco` looked better on the fields it was built on, then failed on X2 and C1: 157 against 160 of 300 fakes at the matched 5-false-alarm cutoff. Seeding with Python's `hash()` made its early comparisons unreproducible.
- With 150–200 fakes, a small gain cannot be told from luck. Hence the minimum of 600.
