# Simulated objects and depth

New experiments use KBO colours, gravity and light-time matching. See [the protocol](experiments.md) for the current runner. The examples below include historical reproductions.

**The old fakes were too red, so they were too bright at a given r magnitude (found and fixed 14 December 2026).** They drew r−i from 0.15–0.85 and i−z from 0.05–0.45, a median r−z of 0.75. The 814 objects in the Dark Energy Survey catalogue have median r−i 0.28 and r−z 0.43, and the 20 beyond a = 150 AU look the same. About 85% of the weight in the 2016 maps comes from i and z, so colour alone made fakes about 0.2 mag too bright. Separately, 12 real KBOs came out 10 ± 3% brighter than fake twins with the same motion and the survey's brightness in every filter, an error of 0.11 mag the other way.

`color_mode="kbo"` in `scripts/common/orbits.py` corrects both: it draws colours from 181 well-measured real objects (`kbo_colors.json`) and adds the 0.11 mag. Signal at the same r magnitude, as a multiple of the expected flux: old fakes 1.29, new fakes 1.13, real KBOs 1.07 ± 0.06. Filter by filter, the 12 real KBOs are brighter than uncorrected twins by 14 ± 3% in r, 4 ± 3% in i and 8 ± 4% in z, so the single 0.11 mag correction (11%) leaves at most about 6% in any filter. Two bright objects carry most of that weight, so no per-filter correction was made. **Use it for every new test.** The old mode stays the default so that old results can be reproduced.

The tuning tile with the new fakes (`fake_tiles.py --tile e1_kbo`; same orbits, r magnitudes and shuffles, so the cutoffs are unchanged):

| Search | Old fakes found | New fakes found | 50% depth, old → new |
|---|---|---|---|
| `v10_baseline` | 379 | 353 | 24.92 → 24.77 |
| `v13_d180` | 466 (+90, −3) | 441 (+89, −1) | 25.39 → 25.22 |

Validation 2 measured again with the new fakes (`--tile x2_d180_kbo`, same orbits, magnitudes, shuffles, cutoffs and criteria, frozen before the run): **it passes again.** This is a re-measurement on a used tile, not an independent validation.

| Search | Old fakes found | New fakes found | 50% depth, old → new |
|---|---|---|---|
| `v10_baseline` | 302 | 295 | 24.56 → 24.53 |
| `v13_d180` | 371 (+73, −4) | 360 (+69, −4) | 24.93 → 24.87 |

At 180–250 AU `v13_d180` finds 163 of 300, down from 172.

The measured legacy-colour bias was 0.15–0.17 mag on the tuning tile and 0.04–0.06 mag on X2. The cause of the difference remains open. Use the simulation labels in [validation](validation.md) and [evaluation](evaluation.md) before comparing depths. The tuning gain for `v13_d180` changes little (0.47 vs 0.45 mag).

## Fakes must move with `orbit_mode="gravity"`

Found and fixed 14 December 2026. The old simulator moved each fake around the Sun and then added the Sun's own position, so Jupiter's pull on the Sun moved the fake as well. A real object this far out does not follow that wobble. `draw_population(orbit_mode="gravity")` moves fakes under the Sun and the four giant planets instead. `harness.py` refuses to freeze a plan without `"orbit_mode": "gravity"`. The old mode stays the default only so that old results can be reproduced, and draws the same orbits, colours and magnitudes from the same seed.

`scripts/decam_multi_season/verify/path_check.py` compares both with the catalogue positions of 12 real KBOs at 27–96 AU (DES, 2013–2019):

| | Worst miss |
|---|---|
| `"gravity"` | 0.04″ |
| `"sun"`, the old mode | 0.16″ within 2016, 4.9–26″ in the worst year |

The old error shrinks with distance: at 180–250 AU about 0.4″ in 2015 and 2017, and 1.6–1.9″ in 2014 and 2018. The old orbit test missed it because it covers 45 days and compares with code that makes the same assumption.

**In real images** (`scripts/decam_multi_season/kbo_images.py`, after downloading 59 more images into `data/decam_multi_season/bench/kbo_raw/`), distance from the source in arcsec:

| KBO | Season | New simulator | Old simulator |
|---|---|---|---|
| 2014 QS441 (44 AU, r 22.0) | 2016 / 2017 | 0.01 / 0.01 | 0.01 / 1.14 |
| 2015 PF312 (41 AU, r 22.4) | 2016 / 2017 | 0.02 / 0.04 | 0.03 / 1.51 |
| 2014 SQ350, 2012 VV113 (r 23.6) | 2016 only | 0.12, 0.33 | 0.13, 0.33 |

Five of the seven KBOs on two seasons could not be measured in their second season: they are too faint or have one night there, and the rule needs two nights that agree. No KBO has 2014 or 2018 images here, so those years are checked against the catalogue only.

**Effect on results:** small for `v17`. On the tuning tile it finds 457 of 600 fakes with the new motion and 454 with the old (same orbits; the maps also differ in width). Baselines must still be measured again across the change.

## Matching fakes to detections: allow for light travel time

Found 14 December 2026. `truth.json` says where a fake is on the reference date, but images show where it was when its light left. At 180 AU that is up to 2″ apart, as far as the match radius, so some near fakes that were found counted as missed. `fake_tiles.score(..., light_time=True)` corrects it, and the harness uses it for gravity plans. Measured again, the verdicts stand: Validation 4 305 → 326 (was 303 → 324), Evaluation 3 2584 → 2853 of 4800 (was 2556 → 2832), and `v17` at 180–250 AU 725 of 1200 (was 668).

