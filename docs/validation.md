# Validations

**Simulation history.** Validations 1 and 2 used legacy colours. [Validation 2 was remeasured](fakes.md) with KBO colours. Validations 3 and 4 used KBO colours. All four used Sun-only motion and original matching. Validation 5 used KBO colours, gravity and light time. The later light-time rescore of Validation 4 gave 305 → 326. The table retains the frozen 303 → 324.

## Validation 5: E1 `t-02+02`, `v18`, 14 December 2026 — passed

`v18` is `v17` plus motion toward or away from us ([tuning.md](tuning.md)). Plan `scripts/decam_multi_season/plans/validation_5.json`, frozen first and run once with `harness.py` in 16 minutes, after a rehearsal on the tuning tile. Five seasons, 600 fakes at 250–2000 AU and 600 at 180–250 AU. It is the first validation with fakes that follow real orbits and with light-time matching, so do not compare its counts with older ones. `v17` searched the same maps and shuffles.

The tile was picked on coverage alone: the best-covered unused five-season E1 tile that does not touch the tuning tile. The first pick, `t-02+04`, had 120 images on Drive only, so before any run the rule was tightened to tiles whose images are all on this Mac.

| Fakes, at 5 false alarms/deg² | `v10_baseline` | `v17_tier1_v2` | `v18` | `v18` against `v17` |
|---|---|---|---|---|
| 250–2000 AU | 366 / 600 | 443 / 600 | **446 / 600** | +12 −9, p = 0.33, +0.01 mag |
| 180–250 AU | 74 / 600 | 442 / 600 | **456 / 600** | +17 −3, p = 0.0013, +0.08 mag |

- Cutoffs: `v10_baseline` 7.11, `v18` 8.07. No clean-sky peaks for either.
- Against the baseline at 250–2000 AU: +82 −2, 0.44 mag deeper.
- All six frozen checks passed: `deeper_than_single`, `useful_depth`, `no_lt3_regression`, `clean_sky`, `more_near_than_v17`, `no_loss_against_v17`.
- **The gain over `v17` is near objects only.** Beyond 250 AU the two are equal within chance. The tuning tile had shown +9 −1 beyond 250 AU, and that did not repeat here.
- Only 14 fakes were seen in fewer than three seasons, so `no_lt3_regression` says little here. Fields with three seasons are untested.
- E1 `t-02+02` is now used up.

## Validation 4: X1 `t+02+00`, `v17_tier1_v2` (`v17_tier1_v2_d12`), 14 December 2026 — passed

Fresh, 100%-local tile (`552/552` images, 3 seasons), frozen first (`data/decam_multi_season/bench/validate_x1_t+02+00_v17_v2/freeze.json`) and run once with `scripts/decam_multi_season/validate_v17_v2.py` in `4m 51s` (`288.1 s`). `600` KBO fakes at `250–2000 AU` + `150` at `180–250 AU`, `30` shuffles + anti-parallax, matched `far_5` cutoffs.

| Search | Cutoff (`far_5`) | Fakes found (250–2000 AU) | 50% depth | Clean peaks |
|---|---|---|---|---|
| `v10_baseline` | 7.169 | 303 | 24.540 | 0 |
| **`v17_tier1_v2`** | **7.633** | **324 (+30, −9, `p = 0.00053`)** | **24.645 (+0.105)** | **0** |

- `< 3` seasons: `164 → 159 / 318` (`+2 / −7`, `p_worse = 0.090 >= 0.05`).
- `>= 3` seasons: `139 → 165 / 282` (`+28 / −2`, `p = 4.3e-7`, `m50: 24.547 → 24.813`).
- `180–250 AU`: `67 / 150`.
- **Verdict:** Passed all 4 frozen criteria (`deeper_than_single`, `useful_depth`, `no_lt3_regression`, `clean_sky`). X1 `t+02+00` is now used up.

## Validation 1: X2 `t-03+02`, 13 December 2026 — failed by one fake

Code and criteria were frozen first (`data/decam_multi_season/bench/validate_x2_t-03+02/freeze.json`). 600 new fakes, three seasons, run once with `tile5.py --tile x2`.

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

## Validation 2: X2 `t-03+02`, `v13_d180`, 13 December 2026 — passed

Code and criteria were frozen first (`data/decam_multi_season/bench/validate_x2_t-03+02_d180/freeze.json`). 600 new fakes at 250–2000 AU, three seasons, run once with `tile5.py --tile x2_d180`.

| Search | Cutoff at 5 false alarms/deg² | Fakes found | At zero false alarms | 50% depth | Clean-sky peaks | Clean tile |
|---|---|---|---|---|---|---|
| `v10_baseline` | 6.98 | 302 | 291 | 24.56 | 1 | 2.3 s |
| **`v13_d180`** | **8.25** | **371 (+73, −4)** | **358 (+69, −2)** | **24.93** | **0** | **1.1 s** |

- Another 300 fakes at 180–250 AU were reported only, because `v10_baseline` does not search there: `v13_d180` finds 172, with 50% depth 24.72.
- This is the second validation on this tile, with new fakes but the same images and the same night shuffles. Nothing was tuned on it. Use a different tile for the next validation.

The maps with fakes were deleted to save space. `tile5.py build --tile x2_d180` recreates them in about 6 minutes.

Measured again with corrected fakes, it still passes (360 against 295). See [fakes.md](fakes.md).

## Validation 3: X2 `t-02+02`, `v17_tier1`, 14 December 2026 — passed

Code, tile, seeds, and criteria were frozen first (`data/decam_multi_season/bench/validate_x2_t-02+02_v17/freeze.json`) on fresh tile X2 `t-02+02` (three seasons, wide `(1250, 950)` other-season map for `180 AU`), run once with `scripts/decam_multi_season/validate_v17.py` using `600` KBO-colour fakes at `250–2000 AU` and `300` at `180–250 AU`.

| Search | Cutoff at 5 false alarms/deg² | Fakes found (`far_5`) | At zero false alarms | 50% depth (`far_5`) | Clean-sky peaks | Clean tile |
|---|---|---|---|---|---|---|
| `v10_baseline` | 6.981 | 250 | 245 | 24.288 | 0 | 2.6 s |
| `v13_d180` | 8.292 | 298 (+76, −28) | 298 | 24.549 | 0 | 3.6 s |
| **`v17_tier1`** | **7.942** | **309 (+69, −10, p=2.8e-12)** | **308 (+72, −9)** | **24.609** | **0** | **3.1 s** |

- **Against `v13_d180` at `far_5`:** `v17_tier1` wins `+23 −12` (`p = 0.045`).
- **`< 3`-season coverage (`far_5`):** `v10_baseline` `21/65` (`12/28` in 1 season, `9/37` in 2), `v13_d180` `7/65` (`0/28`, `7/37`), **`v17_tier1` `19/65` (`9/28`, `10/37`, `p_worse = 0.125 / 0.875 >= 0.05`)**.
- **`180–250 AU` (`300` fakes, reported only):** `v17_tier1` finds `176/300` (`m50 = 24.701`) at `far_5` and `173/300` (`m50 = 24.668`) at `zero_ctrl`, vs `v13_d180` `168/300` (`24.613`) and `163/300` (`24.563`).
- **All 5 frozen checks passed:** `deeper_than_single`, `useful_depth` (`+0.321 mag`), `beats_or_matches_v13`, `no_lt3_regression`, `clean_sky`.
- X2 `t-02+02` has now been used once; do not tune on it. Generated `.npz` maps were deleted after each round.
