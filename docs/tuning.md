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

Upgrades in `scripts/decam_multi_season/detect/linker.py` (`PRESETS["v17_tier1_v2_d12"]`, `use_1s_wide=True`, `dist_pen_1s_near=1.2`, plus `calibrate_1s_branch_from_controls`):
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

E1 `t-04+02`, 600 fakes of magnitude 23–26 with real star shapes, placed in the raw images of all five seasons. Controls are 30 night shuffles plus anti-parallax. Measured 13 December 2026 with `scripts/decam_multi_season/evaluate/fake_tiles.py`.

| Search | Cutoff at 5 false alarms/deg² | Fakes found | 50% depth | Seconds per tile |
|---|---|---|---|---|
| `v10_baseline`, 2016 only | 7.44 | 379 | 24.92 | 3 |
| `v13_multiseason`, five seasons | 10.06 | 448 (+80, −11) | 25.30 | 12 |
| `v10_local`, 2016 only | 7.09 | 385 (+17, −11) | 25.01 | 4 |
| **`v13_local`, five seasons** | **8.04** | **468 (+96, −7)** | **25.46** | 12 |

```sh
.venv/bin/python -B scripts/decam_multi_season/evaluate/fake_tiles.py build    # about 5 min, skips maps that exist
.venv/bin/python -B scripts/decam_multi_season/evaluate/fake_tiles.py run      # about 10 min
.venv/bin/python -B scripts/decam_multi_season/evaluate/fake_tiles.py report
```

The `_local` versions first run `scripts/decam_multi_season/maps/local_noise.py` on the maps (`fake_tiles.py run --local`). It gives a patch of sky less weight on nights when it is noisy. The cause it fixes was the glow of a saturated star near the tile edge, which made 14 of the 15 strongest false peaks. Against `v13_multiseason` alone it gains 27 fakes and loses 7. Its settings were the first ones tried and have not been tuned.

465 of the 468 hits also follow the true five-year path. In rounds with fakes, `v13_local` shows about 65 extra peaks per round above the cutoff, mostly second copies of a bright fake on a slightly wrong path. Clean sky shows none. Merge these copies before any real search.

## Linker work on E1, unfinished (stopped 13 December 2026)

`v13_local` misses 132 of the 600 fakes: 52 had no usable starting point in 2016, 47 were below the cutoff even on the true path, 22 started correctly but ended on the wrong path, and 11 had too few nights or seasons. All 52 were visible in at least one other season.

`scripts/attic/v15_anchors.py` can start from any season. Fakes found at the old fixed cutoff of 8.04, not a matched cutoff:

| Start from | Fakes found | Seconds per map for the added season |
|---|---|---|
| 2016 | 471 | 4–6 (2016 itself) |
| 2016 + 2014 | 497 (+26, −0) | about 45 |
| 2016 + 2017 | 503 (+35, −3) | about 100 |
| 2016 + 2017 + 2014 | 512 (+42, −1) | about 145 |

Only the clean map and anti-parallax were checked for false alarms (best peak 7.88 in every case), so the gain is **not confirmed**. The user stopped the run because starting from 2017 is too slow. Finding starting points takes most of the time, not linking. Make that step faster before running the night shuffles. Other programs were also using the GPU, so the times may be too high.

## `v13_d180`: 180–2000 AU, accuracy and speed (13 December 2026)

Same 600 fakes (250–2000 AU), shuffles and tile as above, run with `fake_tiles.py run --dmin 180`. [Validation 2](validation.md) passed.

| Version | Cutoff at 5 false alarms/deg² | Fakes found | At zero false alarms | 50% depth | Clean tile | Shuffled tile |
|---|---|---|---|---|---|---|
| `v13_d180_slow` (before the speed-up) | 8.39 | 467 | 464 | 25.40 | 5.6 s | 6.1 s |
| **`v13_d180`** | **8.29** | **466 (+5, −6)** | **466 (+7, −5)** | **25.39** | **1.1 s** | **1.2 s** |

Neither shows a clean-sky peak above its cutoff. The linker now ranks paths on the 2015 and 2017 nights first, then scores the best 1,024 per seed on all other-season nights.

At 180–250 AU, which the 600 fakes do not cover, the old version finds 402 and the new one 396 of 573 fakes (+19, −25, p = 0.45), each at its own cutoff. No loss is proven, but up to about 3% is possible. By magnitude, the new version finds 171 of 188 at 20–23, 116 of 125 at 23–24, 99 of 126 at 24–25 and 10 of 134 at 25–26. These fakes were added to the finished maps with a round star shape, which is an easier test than fakes in the raw images.

Faster settings that lost fakes, so do not retry them as they are: fewer paths per seed plus a higher starting cutoff (0.65 s, 459 found), a 1.5″ starting grid (446), wider merging of starting points (456), and re-ranking on the coarse map before the fine check (460). Refining the starting points at full resolution does not reduce their velocity error.

## Sequential multi-season cascade on `e1_kbo` (14 December 2026)

`scripts/attic/cascade.py` runs a loose Stage-1 GPU search (`v13_d180`), then checks candidates sequentially on independent seasons (`2014 → 2018` in `bench`, or `12` unused 2016 nights / `47` exposures in `bench5`), refitting the orbit after each passed season and stopping immediately on rejection. Measured on `e1_kbo` (`600` KBO-colour fakes, `0.737 deg²` controls):

| Setup | Stage-1 cutoff | Stage-1 ctrl peaks | Confirmed ctrl (FAR) | Confirmed fakes (`m50`) | Probable+confirmed (`m50`) | Clean peaks |
|---|---|---:|---:|---:|---:|---:|
| `cascade_3_to_5` (`2015–2017` → `2014` → `2018`, `far_30`) | 7.89 | 22 (10 killed at `2014`) | **0 (0.0 /deg²)** | 345 (24.75) | 347 (24.76) | 0 |
| `cascade_3_to_5` (`far_300`) | 7.49 | 218 (102 killed at `2014`) | **0 (0.0 /deg²)** | 345 (24.75) | 347 (24.76) | 0 |
| `cascade_5_plus_unused` (`v13_d180` → 12 unused 2016 nights, `far_5`) | 8.29 | 3 | **0 (0.0 /deg²)** | 428 (25.17) | 436 (25.21) | 0 |
| `cascade_5_plus_unused` (`far_30`) | 8.00 | 22 | **0 (0.0 /deg²)** | 429 (25.18) | 438 (25.23) | 0 |
| `cascade_5_plus_unused` (`far_300`) | 7.55 | 219 | **0 (0.0 /deg²)** | **430 (25.18)** | **442 (25.25)** | 0 |

## Near-object map width fixed on 14 December

**Applies to `d_min < 250` AU.** `v13_d180` searched from 180 AU, but `fake_tiles.build()` used `EXTENT = (900, 760)` in `raw_dir()`, and `1100"×860"` was still too small. An object from the tile's edge at escape speed can be 2,260″ away at 180 AU, 1,650″ at 250 AU and 1,090″ at 400 AU. `fake_tiles.layer_extent()` now uses `(1250, 950)` for `15_17` and `(1550, 1150)` for `14_18` when `d_min < 250` AU (cutting `180–250 AU` season loss from `26.8%` to `< 3%` while keeping `d_min >= 250` AU unchanged).

## `v18`: motion toward or away from us (14 December 2026)

`v17` keeps an object's distance fixed for up to four years, which bends the path of a near object by arcseconds. `v18` (`decam_multi_season/detect/radial_linker.py`) follows the exact path, with the line-of-sight speed as a sixth number limited to bound orbits. Best possible fit to 100 full-gravity orbits per range, on the 27 nights of a five-season E1 tile (`path_check.py`), signal kept as median and worst 5%:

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

`scripts/decam_multi_season/verify/test_path_check.py` and `scripts/decam_multi_season/detect/test_radial_linker.py` guard the path. **Rerun `path_check.py` whenever the search gains years or nearer distances.**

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

### Tier-2 sharper `1.35"` PSF + deep cross-season template (`sharp_maps.py`, `250–2000 AU`)

| Setup | `zero_ctrl` thr / hits | `far_5` thr / hits | `m50` (`far_5`) | Paired vs `v17_tier1_final_5s` | Clean (`far_5`) |
|---|---|---|---:|---|---:|
| `v17_tier2_135` (`1.35"` + 5-season template + `15σ` star mask) | 7.892 / **455** (+28 −13, p=0.014) | 7.615 / **458** | **25.321** | +20 −16 (p=0.31) | 0 (3 at `far_30`) |

## Background

- The tuning tile was E1 `t+03+01` until 13 December 2026. It was replaced because its five seasons overlap on only 41% of it. They overlap on over 85% of `t-04+02`.
- `v13_d180` grew from `v13_multiseason`, which beats the single-season baseline by about 0.38 mag on the tuning tile (five seasons) and 0.33 mag on X2 (three seasons).
- `v14_klip_paco` looked better on the fields it was built on, then failed on X2 and C1: 157 against 160 of 300 fakes at the matched 5-false-alarm cutoff. Seeding with Python's `hash()` made its early comparisons unreproducible.
- With 150–200 fakes, a small gain cannot be told from luck. Hence the minimum of 600.

## x2_shortstack v2 on retired tiles (17 December 2026) — exploratory

v2 changes only the template in `field.filter_frames` (`template="other_nights"`). Each night's template is the median of the band's exposures from the other nights, and a pixel needs at least 3 of them. The static mask comes from the same template. v1 (`band_median`) took one median over all the band's exposures, its own night included.

**Why**
- **Self-subtraction:** a slow object sits at nearly one place through a night. If that night holds about 40% or more of the band's frames on a tile, v1 copies the object into its template. A bright one is then masked as a static star (`test_field_maps.py`).
- **A lone exposure in a band** was its own template under v1, so its noise came out as zero and the scan stopped (f183−01). In v2 a band with a single night simply has no template, and its frames are left out.

**What was ruled out first**
- **Template noise** does not limit v1's depth. The noise after subtraction is 0.04–0.13 mag lower than the frame's own (f217−01 t−04−02).
- **The 300 s f217−01 frames** really are only about 0.3 mag deeper than the 40 s ones. Their zero points are 1.4 mag higher where 2.2 mag would be expected, so about 0.8 mag of transparency was lost. This is not a bug.
- **A shared-noise weight**, err² + k·err_template² with k the frames that night, normalised the scores (cutoffs back to about 5). But it recovered fewer fakes: 362 against 397 on f199−02. It was dropped.

**Results on the six retired tiles.** Same fakes; each version's cutoffs come from its own shuffled-night controls at 5 false alarms/deg². Outputs are in `data/x2_shortstack/dev_*_other_nights/`, and the shared-noise trial is in `*_sharednoise/`.

| Tiles | v1 found | v2 found | Found only by v2 / only by v1 | Cutoffs v1 → v2 |
|---|---|---|---|---|
| f217−01 t−04−02, t+03−01 | 554/1200 | 565/1200 | 18 / 7 | 5.4–6.2 → 6.3–6.7 |
| f199−02 t+03−02, t−03+04 | 373/1200 | 397/1200 | 33 / 9 | 5.2–5.7 → 6.6–7.1 |
| f183−01 t+03+02, t−01−01 | stopped | 233/1200 | — | — 7.0–8.2 |

- **The gain is modest,** 1–2% of all fakes, and mostly at r 24–25. It does not fix f199−02's shortfall, which comes from coverage and depth ([evaluation 1](validation.md#x2_shortstack-evaluation-1-f19902-and-f18301-17-december-2026--failed)).
- **The cutoffs are higher** because a night's samples share their template's noise. The controls set the cutoff, so the comparison above is at matched false-alarm rates.
- **v1 is unchanged:** `band_median` rebuilds the E1 maps identically. The final v2 code reproduces the f199−02 run above exactly.
- **v2's map step was slower at first, and now it's faster than v1 was.** v2 takes one median per night instead of one per band, and `np.ma.median` took about 85% of the step. `field.stack_median` replaced it on 17 December: it sorts the finite values with invalid pixels pushed to the end and takes the same two middle values. Equivalence was checked on the 30 saved map inputs from the six retired tiles (5 per tile): all 60 v1 and v2 outputs had the same SHA-256 hashes before and after. The E1 parity check still rebuilds all maps identically, and `test_field_maps.py` compares the two medians bit for bit.

  | Total time over the 30 inputs | v1 | v2 |
  |---|---|---|
  | Before | 53.6 s | 101.2 s |
  | After | 33.3 s | 40.6 s |

  By field, v2 on f217−01 went from 53.2 s to 17.4 s, f199−02 from 33.5 s to 15.1 s, and f183−01 from 14.5 s to 8.2 s. A production run builds maps once per tile, not five times. Scanning is unchanged.

  The map step later moved to Metal with identical maps, and map building now takes 16–24 s per tile ([speed](speed.md#x2_shortstack-maps-on-metal-17-december-2026)).

**Header depth.** `field_layout.py` now stores each exposure's 5σ depth from its image headers (`m5_r`), and `field_evaluate.py` scales limits on it instead of the inventory's m5V. The 40 s VR frames reach r 24.66 on f217−01, 23.97 on f199−02 and 23.40 on f183−01. The inventory gives all three 23.84.

## x2_shortstack on retired E1 (16 December 2026)

Exploratory CPU test only. [Reproduction and inputs](../scripts/x2_shortstack/README.md#retired-decam-pilot).
The 2016 E1 t-04+02 S14 background lies outside the X2 band. We projected
in-band, near-opposition angular offsets onto that background, preserving its
WCS orientation, pixels and times. The 15 exposures (i,z,z per night) span
26.052 days from 21 October to 16 November UTC. The search covered 211²
midpoint pixels at 0.526 arcsec per pixel, about 0.00095 square degrees.

Four seeds 26121701–04 each placed 150 sources on the same patch, with
r uniform from 23 to 26, distance uniform 500–800 AU, q=200 AU, a uniform
from (d+200)/2 to 500 AU and inclinations 1–15 degrees. The sample stresses
depth and does not represent the X2 brightness distribution. The injections
use native masked images, empirical stars, KBO colours with the 0.11 mag
correction, assumed gain 4, CTIO positions, gravity and light time. The
search uses short linear heliocentric arcs. Match a local peak within 1.5
arcsec at midpoint and 1.5 arcsec track RMS. Each arm must beat its maximum
over 30 shared distinct night shuffles and one sign-reversed trajectory control
on the unplanted data. This zero-control test has too little sky to calibrate
five false alarms per square degree.

| Run | One direction | Three directions | Control maxima | Median CPU scan times |
|---|---:|---:|---:|---:|
| Original, trial_r6l7uv51 | 0/600 | 0/600 | 185.19 both | 0.169 / 0.482 s |
| Clipped, clipped_044dz84g | 316/600 | 323/600 | 6.855 both | 0.170 / 0.486 s |

A z exposure had a single-map residual of 509 in nominal S/N units. After the
original failure we tested a separate ±5 cap on individual exposure scores.
This reused development data and controls. On the uncluttered-by-fakes real
ordering the clipped maximum was 4.68 for both arms. Three directions gained
eight matches and lost one. In successive one-magnitude bins the one/three
counts were 204/204 of 205, 107/114 of 195 and 5/5 of 200. Across planted
rounds there were 404/458 total peaks respectively, including repeats or
unmatched peaks. Dense injections and reused noise limit interpretation.

Each scan tested 175 or 525 trajectories at every midpoint. A constructed
escape-speed disk sampled at 0.2 arcsec divided by half-span per velocity
axis at the same distances contains 265,471 trials. That is a count only.
It ignores degeneracy and pruning. We did not benchmark v17 or v18. Timings
are median kernel-wrapper wall times across 31 controls, excluding map making
and template generation. No production, survey depth or completeness claim.
Local reports are under data/x2_shortstack/<run>/report.json.

## x2_shortstack full-tile recovery (16 December 2026)

[Timing](speed.md#x2-short-stack-metal-benchmark-on-e1-16-december-2026) ·
[Implementation](../scripts/x2_shortstack/README.md#full-tile-metal-benchmark).
Same exploratory E1 projection, dates, four seeds, r and distance ranges,
clipped statistic and 1.5″ midpoint and track RMS rules as the small pilot.
Positions were redrawn over the full tile using all four CCDs per exposure.
The background is real. X2 angular offsets use a synthetic direction at
opposition since E1 lies outside the band. This tests a single 26.05-day window.

Both CPU and Metal recovered 261/600 (67, 66, 64, 64). By r magnitude the
counts were 174/197 at 23–24, 87/202 at 24–25 and 0/201 at 25–26.
The cutoff was 7.0185537, the largest score in 30 shared night shuffles
and one reversed-motion control. The clean ordering had no peaks above
that cutoff. The four planted maps had 80, 80, 83 and 78 peaks including
duplicates or unmatched peaks. The cutoff does not establish survey purity.

Post-run diagnostic with `coverage.py data/x2_shortstack/metal_l1m_1yqg`:
90 exact injected tracks had fewer than seven valid interpolated samples.
80 were missed. Ten were matched by nearby qualifying templates. Of 23
misses in the brightest bin, 22 fell below seven on the exact track. All
600 stay in the denominator. This is development data, not an independent
validation or a measurement of archive-wide completeness.

### E1 score cap pilot, 16 December 2026

[Reproduction](../scripts/x2_shortstack/README.md#exploratory-per-exposure-clipping-test).
On the same 600 full-tile injections, 79 of 80 misses with fewer than
seven valid samples on the exact track had fewer than three usable nights.
Instead of relaxing coverage, tested a ±3.5 single-exposure score cap
against ±5. Same 525 trajectories, masks, paired seeds, motion matching
and Metal backend. This change can reuse the existing clip operation.

| Rule | ±5 | ±3.5 | Gained / lost | Extra permutation peaks, ±5 / ±3.5 |
|---|---:|---:|---:|---:|
| Above maximum of 31 controls | 261 | 280 | 19 / 0 | 0 / 3 |
| Four peaks over 31 controls (target 5/deg²) | 279 | 285 | 7 / 1 | 22 / 15 |

The latter cuts were 6.30419 and 5.93397. No unplanted real-order peak
passed either. At these fixed cuts the other 89 permutations gave 8.9 and
6.1 peaks per nominal square degree. These orderings reuse the same sky.
The tighter clip is a tuning proposal only. Local results in
data/x2_shortstack/cap35_sy32yehk/comparison.json and
data/x2_shortstack/capcontrols_oglpm155/audit.json.
