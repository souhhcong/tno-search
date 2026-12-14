# How bright our fakes are

**The old fakes were too red, so they were too bright at a given r magnitude (found and fixed 14 December 2026).** They drew r−i from 0.15–0.85 and i−z from 0.05–0.45, a median r−z of 0.75. The 814 objects in the Dark Energy Survey catalogue have median r−i 0.28 and r−z 0.43, and the 20 beyond a = 150 AU look the same. About 85% of the weight in the 2016 maps comes from i and z, so colour alone made fakes about 0.2 mag too bright. Separately, 12 real KBOs came out 10 ± 3% brighter than fake twins with the same motion and the survey's brightness in every filter, an error of 0.11 mag the other way.

`color_mode="kbo"` in `scripts/bench/orbits.py` corrects both: it draws colours from 181 well-measured real objects (`kbo_colors.json`) and adds the 0.11 mag. Signal at the same r magnitude, as a multiple of the expected flux: old fakes 1.29, new fakes 1.13, real KBOs 1.07 ± 0.06. Filter by filter, the 12 real KBOs are brighter than uncorrected twins by 14 ± 3% in r, 4 ± 3% in i and 8 ± 4% in z, so the single 0.11 mag correction (11%) leaves at most about 6% in any filter. Two bright objects carry most of that weight, so no per-filter correction was made. **Use it for every new test.** The old mode stays the default so that old results can be reproduced.

The tuning tile with the new fakes (`tile5.py --tile e1_kbo`; same orbits, r magnitudes and shuffles, so the cutoffs are unchanged):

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

**All other depths in these documents use the old fakes and are too deep, by 0.15–0.17 mag on the tuning tile and 0.04–0.06 mag on X2.** Why the two tiles differ has not been checked. The gain of `v13_d180` over the baseline on the tuning tile hardly changes (0.47 against 0.45 mag).
