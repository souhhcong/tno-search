# Evaluations

**Simulation history.** Evaluation 1 used legacy colours. Evaluations 2 and 3 used KBO colours. All three used Sun-only motion and original matching. [Light-time rescoring](fakes.md) of Evaluation 3 gave 2,584 → 2,853 and 725 near hits. The frozen figures below remain the historical verdict. The newer plan splits the outside-E1 check in two, giving seven entries for six historical criteria.

## Planning the v18 evaluation

The 16 December metadata screen found 32 potential multi-season E1 tiles and three outside E1 at ≥60% coverage. All three outside are in X3 (`t-03-04`, `t-02-03`, `t-02+03`). They sample one external field. Verify eligibility with the [experiment protocol](experiments.md) before freezing. One-season tests check parity only because v18 runs v17 unchanged there.

## Evaluation 3: `v17_tier1_v2` (`v17_tier1_v2_d12`) on eight fresh tiles, 14 December 2026 — passed

Tiles, seeds, six criteria and code were frozen first (`data/decam_multi_season/bench/evaluate_v17_tier1_v2/freeze.json`) and run once with `scripts/decam_multi_season/evaluate_v17_v2.py` on Metal GPU (`V10_DEVICE=metal`, `v16_process.py` GPU median, per-CCD PSF cache, batched `v10_baseline` shuffles). All 8 tiles were 100% local (`6148/6148` images, 0 downloads) and high-coverage (`cov >= 0.87`), using real `cross_season/t-04+02_0_reserve.json` (2014+2018) on E1. Each tile had `600` KBO fakes at `250–2000 AU` (`mag 23–26`, `color_mode="kbo"`), `150` near KBO fakes at `180–250 AU`, and `30` shuffles (`far_5` = `5 false alarms/deg²`).

| Tile | `v10_baseline` | `v17_tier1_v2` | `+gain / −loss` | 50% depth (`far_5`) | Clean peaks (`v17`) | 180–250 AU (`v17`) | Median search (`v10` → `v17`) |
|---|---|---|---|---|---|---|---|
| `x1_t+01+01` (2-layer) | 259 | 320 | +61 / −0 | 24.361 → 24.682 (+0.321) | 0 | 83 / 150 | 2.97 s → 2.88 s |
| `x1_t+01+02` (2-layer) | 265 | 277 | +22 / −10 | 24.381 → 24.445 (+0.064) | 0 | 56 / 150 | 3.00 s → 2.26 s |
| `x2_t-03+01` (2-layer) | 261 | 311 | +54 / −4 | 24.393 → 24.630 (+0.237) | 0 | 85 / 150 | 2.92 s → 2.47 s |
| `x2_t-02+01` (2-layer) | 319 | 337 | +26 / −8 | 24.577 → 24.667 (+0.090) | 0 | 85 / 150 | 2.82 s → 2.30 s |
| `c3_t+03-03` (2-layer, 14n) | 381 | 419 | +45 / −7 | 24.983 → 25.165 (+0.182) | 0 | 100 / 150 | 5.77 s → 4.08 s |
| `s1_t+01+02` (1-season) | 336 | 346 | +12 / −2 | 24.705 → 24.755 (+0.050) | 1 | 66 / 150 | 3.61 s → 1.25 s |
| `e1_t+01+02` (5-season) | 372 | 387 | +25 / −10 | 24.937 → 25.036 (+0.099) | 0 | 100 / 150 | 3.43 s → 5.01 s |
| `e1_t+04+00` (5-season) | 363 | 435 | +79 / −7 | 24.852 → 25.237 (+0.385) | 0 | 93 / 150 | 3.29 s → 5.53 s |
| **All (4800 fakes)** | **2556** | **2832** | **+324 / −48** | **24.638 → 24.819 (+0.181)** | **1** | **668 / 1200** | — |

- **Outside E1 (6 tiles, 3600 fakes):** `1821 → 2010` (`+220 / −31`, `p = 1.39e-36`), `m50 = 24.564 → 24.724` (`+0.160 mag`).
- **Season split (250–2000 AU):**
  - `< 3` seasons (2557 fakes): `1276 → 1319` (`103.4%`, `+78 / −35`, `p_worse = 1.000`).
  - `>= 3` seasons (2243 fakes): `1280 → 1513` (`+246 / −13`, `p = 3.18e-57`).
- **180–250 AU (1200 fakes):** `v10_baseline = 147`, `v17_tier1_v2 = 668`.
- **Timings:** `44.9 min` total wall time (`build 19.9m`, `v10_ctrl 5.3m`, `v17_ctrl 7.8m`), down from `57.0 min` in Evaluation 2.
- **Frozen criteria — all 6 PASSED:**
  - `more_fakes`: **PASS** (`p = 1.00e-51`).
  - `useful_depth`: **PASS** (`+0.181 mag >= 0.10`).
  - `holds_outside_e1`: **PASS** (`p = 1.39e-36`, `+0.160 mag >= 0.10`).
  - `steady`: **PASS** (beat `v10_baseline` on **8 of 8** tiles, including 1-season `s1_t+01+02`).
  - `clean_sky`: **PASS** (`1` clean peak vs `<= 3`; `v10_baseline` had `3`).
  - `low_season_parity`: **PASS** (`103.4% >= 95%`, `p_worse = 1.000 >= 0.05`).
- **These eight tiles (`x1 t+01+01`, `x1 t+01+02`, `x2 t-03+01`, `x2 t-02+01`, `c3 t+03-03`, `s1 t+01+02`, `e1 t+01+02`, `e1 t+04+00`) are now used up.**

## Evaluation 2: `v17_tier1` on eight fresh tiles, 14 December 2026 — failed

Tiles, seeds, six criteria and code were frozen first (`data/decam_multi_season/bench/evaluate_v17_tier1/freeze.json`) and run once with `scripts/decam_multi_season/evaluate_v17.py` on Metal GPU (`V10_DEVICE=metal`, `v16_process.py` GPU median for map building). All 8 tiles were 100% local (`6080/6080` images, 0 downloads). Each tile had `600` KBO fakes at `250–2000 AU` (`mag 23–26`, `color_mode="kbo"`), `150` near KBO fakes at `180–250 AU`, and `30` night-shuffle controls (`far_5` = `5 false alarms/deg²`).

> **Harness bugs discovered after Evaluation 2:**
> 1. `scripts/decam_multi_season/evaluate_v17.py` accidentally initialized `CFG = V17Config()` (dataclass defaults: `static_mask=False`, `bg_slack_base=0.5`, `mad_slack=1.5`, `dist_pen_k=0.0`, `pen_2s=0.0`, `delta_1s=0.75`) instead of `PRESETS["v17_tier1_final"]`.
> 2. `E1_14_18` in `evaluate_v17.py` pointed to `cross_season/t-04+02_0_adjacent.json` (identical to `E1_15_17`, 2015+2017) instead of `cross_season/t-04+02_0_reserve.json` (2014+2018), duplicating every 2015/2017 night twice on `e1 t+03-02` and `e1 t+04-02` and causing the `7` clean-sky peaks on `e1 t+03-02`. Both bugs are now fixed in `evaluate_v17.py`, and `v17_search.py` now raises `ValueError` on duplicate MJDs across layers. Diagnostic re-runs on `s1 t+00+02` and `e1 t+03-02` (now tuning tiles) are recorded in [tuning.md](tuning.md).

> Pre-completion harness/bug notes (with completed tiles untouched and uninspected, and zero detector-logic or criterion changes): (1) the initial 1-season pick `s1 t-05-04` (`covered=0.055`, edge tile) crashed `v10_baseline` `s2_stack.py` (`no box could be searched` on `shuffle_0`) and was replaced with interior `s1 t+00+02` (`covered=0.859`, `MAP_EXTENT=(800, 620)` for its 49.8-day 2016 span); (2) on tile 8 (`e1 t+04-02`, `shuffle_4`), `v17_search.py:369`'s boundary pad was widened from `2 + dv + 1` to `4 + 2*dv + 1.5` px to match `refine.py`'s 2-pass `+-2 px` shifts.

| Tile | `v10_baseline` | `v17_tier1` | `+gain / −loss` | 50% depth (`far_5`) | Clean peaks (`v17`) | 180–250 AU (`v17`) | Median search (`v10` → `v17`) |
|---|---|---|---|---|---|---|---|
| X1 `t+00+01` (2-layer) | 287 | 322 | +37 / −2 | 24.381 → 24.562 (+0.181) | 0 | 52 / 150 | 2.87 s → 1.51 s |
| X1 `t+03+02` (2-layer) | 277 | 301 | +38 / −14 | 24.400 → 24.528 (+0.128) | 1 | 74 / 150 | 3.22 s → 1.71 s |
| X2 `t-04+02` (2-layer) | 261 | 322 | +65 / −4 | 24.338 → 24.667 (+0.329) | 2 | 83 / 150 | 2.82 s → 1.46 s |
| X2 `t-01+02` (2-layer) | 331 | 349 | +32 / −14 | 24.619 → 24.705 (+0.086) | 0 | 76 / 150 | 3.04 s → 1.57 s |
| C3 `t+04-04` (2-layer, 14n) | 229 | 255 | +28 / −2 | 23.960 → 24.108 (+0.148) | 0 | 62 / 150 | 5.21 s → 3.73 s |
| **S1 `t+00+02` (1-season)** | **308** | **284** | **+11 / −35** | **24.523 → 24.394 (−0.129)** | 0 | 70 / 150 | 3.84 s → 0.99 s |
| E1 `t+03-02` (5-season) | 397 | 464 | +75 / −8 | 25.063 → 25.392 (+0.329) | **7** | 98 / 150 | 3.36 s → 3.60 s |
| E1 `t+04-02` (5-season) | 372 | 447 | +84 / −9 | 24.916 → 25.287 (+0.371) | 0 | 99 / 150 | 3.21 s → 2.97 s |
| **All (4800 fakes)** | **2462** | **2744** | **+370 / −88** | **24.550 → 24.745 (+0.195)** | **10** | **614 / 1200** | — |

- **Outside E1 (6 tiles, 3600 fakes):** `1693 → 1833` (`+211 / −71`, `p = 1.35e-17`), `m50 = 24.404 → 24.531` (`+0.127 mag`).
- **Season split (250–2000 AU):**
  - `< 3` seasons (1709 fakes): `690 → 677` (`ratio = 0.981`, `+50 / −63`, `p_worse = 0.129`).
  - `>= 3` seasons (3091 fakes): `1772 → 2067` (`+320 / −25`, `p = 1.12e-66`).
- **180–250 AU (1200 fakes):** `v10_baseline = 146`, `v17_tier1 = 614`.
- **Frozen criteria:**
  - `more_fakes`: **PASS** (`p = 1.77e-42`).
  - `useful_depth`: **PASS** (`+0.195 mag >= 0.10`).
  - `holds_outside_e1`: **PASS** (`p = 1.35e-17`, `+0.127 mag >= 0.10`).
  - `low_season_parity`: **PASS** (`ratio = 0.981 >= 0.95`, `p_worse = 0.129 >= 0.05`).
  - `steady`: **FAIL** — better on 7 of 8 tiles, but significantly worse on 1-season `S1 t+00+02` (`308 → 284`, `−0.129 mag`, likely from `180 AU` tracks raising the single-season `far_5` cutoff without cross-season linking).
  - `clean_sky`: **FAIL** — `10` clean-sky peaks above `far_5` (limit `<= 3`; `v10_baseline` had `2`), dominated by `7` clean peaks on `E1 t+03-02`.
- **These eight tiles (`x1 t+00+01`, `x1 t+03+02`, `x2 t-04+02`, `x2 t-01+02`, `c3 t+04-04`, `s1 t+00+02`, `e1 t+03-02`, `e1 t+04-02`) are now used up.** Do not use them to evaluate a fix.

## Evaluation 1: `v13_d180` on eight tiles, 14 December 2026 — failed

Tiles, seeds, criteria and code were frozen first (`data/decam_multi_season/bench/evaluate_v13_d180/freeze.json`) and run once with `scripts/decam_multi_season/evaluate.py`. Tiles were picked on season coverage alone. C2 was left out because its other-season images are not on this Mac or on Drive. Each tile has 600 fakes at 250–2000 AU and its own cutoff at 5 false alarms/deg².

| Tile | `v10_baseline` | `v13_d180` | 50% depth | Clean-sky peaks (new) |
|---|---|---|---|---|
| X1 `t+02+01` | 291 | 342 (+57, −6) | 24.46 → 24.73 | 0 |
| X1 `t+03+01` | 300 | 301 (+50, −49) | 24.48 → 24.50 | 0 |
| X3 `t+05-01` | 329 | 432 (+104, −1) | 24.65 → 25.15 | 0 |
| C3 `t+03-04` | 390 | 430 (+65, −25) | 25.03 → 25.22 | 0 |
| **C3 `t+00+00`** | **407** | **137 (+15, −285)** | 25.18 → 22.86 | 0 |
| E1 `t-04+04` (noisy) | 163 | 222 (+65, −6) | 23.21 → 23.48 | 0 |
| E1 `t+05-02` | 401 | 471 (+76, −6) | 25.15 → 25.55 | 0 |
| E1 `t-01+02` | 427 | 457 (+47, −17) | 25.20 → 25.47 | 1 |
| **All** | **2708** | **2792 (+479, −395)** | 24.733 → 24.832 | 1 |

Passed: more fakes overall (p = 0.003), and clean sky. Failed: depth (0.099 mag, 0.10 needed), the same conditions outside E1 (1642 against 1717), and no tile significantly worse (C3 `t+00+00` was).

- **Cause: the search cannot see objects that lack three seasons.** Fakes seen in three or more seasons: 2419 → 2727 of 4001, 0.27 mag deeper. Fakes seen in fewer: 289 → 65 of 799. That split was looked at after the result, so it explains the failure but does not change it.
- At 180–250 AU, which the baseline does not search: 570 of 1200 found, 50% depth 24.37.
- On tiles with 14 nights in 2016 (X3, C3) each search takes 4–7 s, slower than the baseline. Speed was only tuned on 8-night tiles.
- These eight tiles have now been studied. Do not use them to evaluate a fix. Pick fresh ones.
