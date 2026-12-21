# Validations

**Simulation history.** Validations 1 and 2 used legacy colours. [Validation 2 was remeasured](fakes.md) with KBO colours. Validations 3 and 4 used KBO colours. All four used Sun-only motion and original matching. Validation 5 used KBO colours, gravity and light time. The later light-time rescore of Validation 4 gave 305 → 326. The table retains the frozen 303 → 324.

## x2_shortstack evaluation 1: f199−02 and f183−01, 17 December 2026 — failed

The validated `x2_shortstack` code, unchanged since the f217−01 freeze (every file hash matched), on two fresh Planet X2 fields. `x2_shortstack` is **not eligible for production**.

**Setup**
- **Windows:** chosen from the records only, ranked by stack depth among starts where ≥ 50% of the field has ≥ 7 exposures on ≥ 3 nights in all four spans.
  - f199−02: 17–21 April 2015, 105 VR exposures of 40 s on 4 nights.
  - f183−01: 1–27 March 2016, 36 exposures (z on 1 March, i on 2–4 March, VR on 27 March). This was the field's best window but far shallower.
- **Download:** only the kept CCDs, straight from the archive ([data.md](data.md)). One f183−01 exposure (`c4d_160302_061107`) could not be fetched. One CCD per field failed its DATASUM and was dropped.
- **Plans:** [`x2_evaluation_1_f199-02.json`](../scripts/x2_shortstack/plans/x2_evaluation_1_f199-02.json) and [`x2_evaluation_1_f183-01.json`](../scripts/x2_shortstack/plans/x2_evaluation_1_f183-01.json). Each has 2 tiles drawn from header coverage and 600 fakes per tile, with shuffled-night and reversed controls as in validation.
- **Criteria:** [`x2_evaluation_1_criteria.json`](../scripts/x2_shortstack/plans/x2_evaluation_1_criteria.json), written by `field_evaluate.py` before any pixel was read.
  - The validation limits (r 24.5 for P1, r 24.0 for P2) move by each field's record depth relative to the f217−01 validation tiles, and the fakes' r range moves with them.
  - f199−02: P1 r ≤ 24.08, P2 r ≤ 23.82. f183−01: P1 r ≤ 23.62, P2 r ≤ 23.21.
  - Pass needs ≥ 80% on both, in every field.
- **Changes before the freeze, from headers and records only:**
  - The f183−01 margin was set to 180 px, because its 27-day window moves tracks up to 156 px.
  - The fake range was scaled after the first criteria draft gave f183−01 too few fakes for P2. That draft was discarded before the freeze.

**Results**

| Field | P1 (400–800 AU) | P2 (200–400 AU) | Result |
|---|---|---|---|
| f199−02 | 204/281 = 72.6% at r ≤ 24.08 | 69/98 = 70.4% at r ≤ 23.82 | failed |
| f183−01 | — | — | stopped: no result |

- **f199−02:**
  - Cutoffs 5.72 / 5.49 / 5.20 / 5.49 for the four distance bands, using 24 controls on t+03−02 (35 exposures) and 6 on t−03+04 (15 exposures).
  - 373 of 1,200 fakes were recovered. At the validation limits, the scores were P1 244/370 and P2 87/121 (reported only).
  - Even the brightest fakes (r 22.8–23.3) were recovered only 65–80% of the time, and recovery fell to near zero by r 24.5–25. So the losses are not only a matter of depth.
  - Tile t−03+04 has 6 controls and 15 exposures.
  - No peak above the cutoffs on the unplanted maps.
- **f183−01:** the run stopped by design on tile t+03+02, after building the maps. The Metal scan returned status 11, an invalid weight.
  - The tile has one z exposure. `field.filter_frames` builds a median template per band, so a lone exposure is its own template, and its noise came out as zero.
  - The search cannot handle a band with a single exposure on a tile. This was never tested on f217−01, which is all VR.
- **Time:** download 27 min (17.1 GB), runs about 5 min.
- **Outputs:** `data/x2_shortstack/x2_evaluation_1_*`. The verdict is `x2_evaluation_1_verdict.json`, written by hand from the frozen rules because f183−01 has no report.

**Diagnosis (exploratory, 17 December).** Done with `field_diagnose.py`, which rebuilt fake set k=1 on each tile (300 fakes per field, identical to the run) and compared f199−02 with the f217−01 validation.

| | f199−02 | f217−01 |
|---|---|---|
| Fakes with ≥ 7 samples on ≥ 3 nights on their true track | 185/300 (62%) | 241/300 (80%) |
| Found, among those whose true-track score clears the cutoff by > 1 | 83/83 | 131/133 |
| Found, among those not covered | 12/115 | 4/59 |
| Covered fakes found at r 24.0–24.5 / 24.5–25.0 / 25.0–25.5 | 19/26, 3/24, 0/24 | 33/34, 29/33, 16/38 |
| Seeing (FWHM) of the 40 s VR frames | 3.7–4.9 px | 3.0–4.2 px |
| Map depth of the 40 s VR frames (map units, compare only) | 24.85–25.30 | 25.58–25.88 |

- **The search found what the data allowed.** Every fake whose score on its true track cleared the cutoff by more than 1 was recovered (83 of 83).
- **Bright fakes were lost to coverage.**
  - Each lost fake had fewer than 7 valid samples or data on fewer than 3 nights. On f199−02 the nights use only 3–7 pointings per tile, and t−03+04 has only 3 nights, so one CCD gap or masked area can remove a whole night.
  - The displaced peaks were fakes with data on 2 nights, which pin down their position along the motion poorly.
  - On f217−01, 20% of fakes are uncovered against 38% on f199−02.
- **Faint fakes were lost to depth.** f199−02's frames are about 0.6 mag shallower, with worse seeing. The archive inventory gives nearly every 40 s VR exposure in both fields the same m5V of 23.84, which looks like a placeholder. The depth-scaled limits therefore treated the two fields as equally deep.
- **The criteria were not revised.** Evaluation 1 stays failed.
- **Open question:** on f217−01, the 300 s VR frames (2014A-0283) come out no deeper in the maps than the 40 s frames, though about 1.1 mag more is expected. This could be sky, a calibration or weighting problem, or a bug; it is worth checking before a next version.
- **Retired tiles,** since the diagnosis and the f183−01 failure guide changes: f199−02 t+03−02 and t−03+04, f183−01 t+03+02 and t−01−01, and f217−01 t−04−02 and t+03−01.

**What a next version needs**
- Handle bands with only one or two exposures on a tile, for example by leaving them out or by building their template from other nights or bands.
- Freeze evaluation limits on depth measured from images outside the evaluation tiles, not on the inventory's m5V.
- Report recovery for covered fakes next to recovery for all fakes, fixed before the run.
- Be validated and evaluated again on fresh fields.

## x2_shortstack validation 1: f217−01 `t-04-02` and `t+03-01`, 17 December 2026 — passed

The Planet X2 short-stack search ([code](../scripts/x2_shortstack/README.md#general-field-code-for-f21701)) on fresh sky in the X2 band. This tests depth against its own frozen thresholds; no other detector was run on these images. Plan [`f217_validation_1.json`](../scripts/x2_shortstack/plans/f217_validation_1.json), frozen before any f217−01 pixels were read. The first freeze failed while drawing fakes, before opening an image: orbits inclined below the local ecliptic latitude gave NaN. They are now redrawn, the E1 fixture still rebuilt identically, and the plan was frozen again. Both freezes are kept in `data/x2_shortstack/f217_validation_1/`.

- **Data:** DECam VR, 22 April – 3 May 2014. Mostly 40 s exposures from 2013B-0536, plus 300 s from 2014A-0283. Two 10′ tiles were drawn at random from the 99 with enough coverage in their headers. `t-04-02` has 26 exposures on 7 nights; `t+03-01` has 18 exposures of 40 s on 4 nights, all from 22–26 April.
- **Search:** windows of 4, 8 and 11 days for 200–300, 300–400 and 400–800 AU, clipped at ±5 per exposure, on Metal. The whole run took about 2.5 minutes.
- **Fakes:** 1,200 (4 seeds × 150 per tile) at 200–800 AU, r 23–27, with gravity and light time, empirical stars and KBO colours. They were injected in native CCD pixels, and fakes in gaps or masks stay in the denominator.
- **Controls:** 24 or 31 shuffled-night controls plus one with motions reversed, per window and tile. Cutoffs at 5 false alarms per deg² over the four bands were 5.40, 5.67, 5.75 and 6.16. Each rests on only 1.3–1.5 deg² of controls (one allowed peak), so they are coarse.

| Criterion (frozen) | Recovered | Needed | Result |
|---|---:|---:|---|
| P1: 400–800 AU, r ≤ 24.5 | 260/304 (85.5%) | 80% | pass |
| P2: 200–400 AU, r ≤ 24.0 | 99/116 (85.3%) | 80% | pass |

| r | 23–23.5 | 23.5–24 | 24–24.5 | 24.5–25 | 25–25.5 | 25.5–26 | 26–27 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 200–400 AU | 43/51 | 56/65 | 42/55 | 33/47 | 18/59 | 1/50 | 0/90 |
| 400–800 AU | 75/92 | 103/120 | 82/92 | 69/94 | 29/107 | 3/96 | 0/182 |

- **Overall:** 554 of 1,200 recovered, 306 on `t-04-02` and 248 on `t+03-01`.
- **Depth:** completeness falls through 50% near r 25.0–25.2. That is about a magnitude shallower than the 26.3–26.4 V stack depth forecast from records at the best point. These tiles have 18–26 exposures, not the 54 there, and the forecast's VR-to-V conversion is unmeasured.
- **Unplanted maps:** 1 peak exceeded its cutoff, in the 200–300 AU band at score 5.45 against a cutoff of 5.40, near the expected false-alarm rate. It is a lead only and stays on this Mac.
- **Next:** evaluation on separate fresh fields, which needs another download approval. Only then could this search be used for production.

## Validation 6: E1 `t-02+04`, `v17_fast`, 16 December 2026 — passed

`v17_fast` is the `v17_tier1_v2` detector run through the faster night-runner path ([speed.md](speed.md)). This is a parity test, not a detector test. Plan `scripts/decam_multi_season/plans/validation_6.json`, with `"runner": "fast"`, was frozen first and run once with `harness.py` in 9.2 minutes. Five seasons, 600 fakes at 250–2000 AU and 600 at 180–250 AU, gravity orbits and light-time matching. `v17_tier1_v2` searched the same maps and shuffles. `v17_fast` ran every search through one `ControlBatch` per set of masked maps, with indexed shuffles. A validation needs the full cutoff to score fakes, so early stopping was replayed on the saved clean-sky controls rather than run.

The tile was picked by the Validation 5 rule, which also excludes tiles touching the open lead `t-05+02`. Validation 5 had passed over `t-02+04` before any run because 120 images were then on Drive only. All its images were on this Mac this time.

| Fakes, at 5 false alarms/deg² | `v10_baseline` | `v17_tier1_v2` | `v17_fast` |
|---|---|---|---|
| 250–2000 AU | 375 / 600 | 428 / 600 | 428 / 600 |
| 180–250 AU | 70 / 600 | 430 / 600 | 430 / 600 |

- Both frozen checks passed:
  - `identical_to_v17`: every saved search equals `v17_tier1_v2`'s exactly. That covers the clean sky, the reversed-parallax control, 30 shuffles and 8 fake rounds.
  - `early_stop_safe`: the night runner would have stopped after 1 of 31 controls, with a bound of 7.371 against a full cutoff of 7.629 and no clean peak above it.
- Neither version had a clean-sky peak above the cutoff.
- Control time with the reversed-parallax control: 58.5 s for `v17_fast` and 66.0 s for `v17_tier1_v2`. Without early stopping the batched path saves about 11%. Night searches gain more because they can stop early.
- Gains over `v10_baseline` are informational, not criteria: +58 −5 at 250–2000 AU, 0.30 mag deeper. Only 18 fakes were seen in fewer than three seasons.
- One tile. The parity sweep in [speed.md](speed.md) adds the five-season and three-season E1 tiles and C3 on used tiles. External fields X1 and X2 remain untested.
- E1 `t-02+04` is now used up and leaves the pool planned for the v18 evaluation.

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

Fresh, 100%-local tile (`552/552` images, 3 seasons), frozen first (`data/decam_multi_season/bench/validate_x1_t+02+00_v17_v2/freeze.json`) and run once with `scripts/attic/validate_v17_v2.py` in `4m 51s` (`288.1 s`). `600` KBO fakes at `250–2000 AU` + `150` at `180–250 AU`, `30` shuffles + anti-parallax, matched `far_5` cutoffs.

| Search | Cutoff (`far_5`) | Fakes found (250–2000 AU) | 50% depth | Clean peaks |
|---|---|---|---|---|
| `v10_baseline` | 7.169 | 303 | 24.540 | 0 |
| **`v17_tier1_v2`** | **7.633** | **324 (+30, −9, `p = 0.00053`)** | **24.645 (+0.105)** | **0** |

- `< 3` seasons: `164 → 159 / 318` (`+2 / −7`, `p_worse = 0.090 >= 0.05`).
- `>= 3` seasons: `139 → 165 / 282` (`+28 / −2`, `p = 4.3e-7`, `m50: 24.547 → 24.813`).
- `180–250 AU`: `67 / 150`.
- **Verdict:** Passed all 4 frozen criteria (`deeper_than_single`, `useful_depth`, `no_lt3_regression`, `clean_sky`). X1 `t+02+00` is now used up.

## Validation 1: X2 `t-03+02`, 13 December 2026 — failed by one fake

Code and criteria were frozen first (`data/decam_multi_season/bench/validate_x2_t-03+02/freeze.json`). 600 new fakes, three seasons, run once with `fake_tiles.py --tile x2`.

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

The maps with fakes for both tiles were deleted to save space. `fake_tiles.py build` recreates them in about 5 minutes.

## Validation 2: X2 `t-03+02`, `v13_d180`, 13 December 2026 — passed

Code and criteria were frozen first (`data/decam_multi_season/bench/validate_x2_t-03+02_d180/freeze.json`). 600 new fakes at 250–2000 AU, three seasons, run once with `fake_tiles.py --tile x2_d180`.

| Search | Cutoff at 5 false alarms/deg² | Fakes found | At zero false alarms | 50% depth | Clean-sky peaks | Clean tile |
|---|---|---|---|---|---|---|
| `v10_baseline` | 6.98 | 302 | 291 | 24.56 | 1 | 2.3 s |
| **`v13_d180`** | **8.25** | **371 (+73, −4)** | **358 (+69, −2)** | **24.93** | **0** | **1.1 s** |

- Another 300 fakes at 180–250 AU were reported only, because `v10_baseline` does not search there: `v13_d180` finds 172, with 50% depth 24.72.
- This is the second validation on this tile, with new fakes but the same images and the same night shuffles. Nothing was tuned on it. Use a different tile for the next validation.

The maps with fakes were deleted to save space. `fake_tiles.py build --tile x2_d180` recreates them in about 6 minutes.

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
