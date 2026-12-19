# Night searches

**16 December 2026.** No confirmation. The completed HSC-SSP test rejected three of four X detections. X3 `t-05+03` remains open and E1 `t-05+02` awaits independent testing.

## Fresh field C2 with `v17_fast`, 19 December 2026 — 19 detections (about 13 expected); the three strongest rejected on fresh images

End to end on a field no detector version had touched: `scripts/decam_multi_season/fresh_field.py fetch c2` downloaded the 2015 and 2017 CCDs of the 56 exposures chosen earlier on seeing alone (3,388 CCDs, 18.1 GB in 40 min at 12 connections). One 2015 exposure, `c4d_151105_021918`, failed its MD5 check three times and was left out (damaged in the archive). `multiseason_search_v17.py plan --fields c2` then planned **118 three-season tiles** (2.63 deg², 97 covered 60% or more), and `v17_fast` searched all of them in **72.6 min** (median 32 s per tile, no failures). 100 tiles stopped early because no peak could pass their cutoff.

- **19 detections on 16 tiles** above each tile's `far_5` cutoff, against about **13 false alarms expected** (5 per deg² × 2.63 deg²). Seeing 19 or more when 13.1 are expected happens about 8% of the time by chance, so this is not a significant excess.
- All are `3s+`; 16 are `steady`. Margins over the cutoff are small: the largest are 0.36 (`t+04+00`, 196 AU) and 0.35 (`t-04+00`, 240 AU). Distances run 181–553 AU.
- The two cutouts looked at by eye (`t+04+00`, `t-04+02`) show faint, noise-level stacks with no artefact.
- **Known objects:** a SkyBoT cone of 1.15° around the field centre at the reference epoch (only the centre and date were sent) holds 6 known asteroids and no KBO or Centaur. The nearest is 216″ from any detection.
- **The three strongest rejected on fresh images** (`decam_multi_season/fresh_c2.py`; rule frozen before any pixels were fetched, as `fresh_v18.py`). Each was tested on 24 nights the search never used, 8 per season in 2015–2017, with the sharpest 1 r, 1 i and 2 z per night:

| Lead | Search score | Fresh score (without best night) | Simulated objects of its brightness, median | Empty paths as high | Verdict |
|---|---|---|---|---|---|
| `t+04+00` #0, 196 AU | 8.01 | 0.81 (0.34) | 9.19 | 89% | rejected |
| `t-04+00` #0, 240 AU | 8.14 | 1.27 (1.26) | 7.58 | 79% | rejected |
| `t-04+00` #1, 181 AU | 8.04 | 3.27 (2.69) | 6.32 | 2.6% | rejected |

  Every simulated object of the leads' brightness scored 3.5 or more, so a real object should have passed. `t-04+00` #1 is the only one above most empty paths, at 0.31 of its search flux. The other 16 detections were not tested. Results are in `data/decam_multi_season/multiseason_v17_fast/fresh_c2/`.
- None is confirmed. Results, cutouts and `c2_report.json` (positions) stay in `data/decam_multi_season/multiseason_v17_fast/` on this Mac.

## Night search with `v18`, 15 December 2026 — 2 detections (about 4 expected); `t-04+02` rejected on fresh images

`scripts/decam_multi_season/multiseason_search_v18.py run` searched the **30 five-season E1 tiles** (0.71 deg², E2 sealed) in **112 minutes** with no failures. Three-season tiles were left out, because there the line-of-sight speed changes the path by only about 0.24″. Each tile had its own cutoff from 31 noise searches. The script reproduced the earlier tuning-tile result exactly before the run. Results and cutouts are in `data/decam_multi_season/multiseason_v18/` on this Mac.

| Tile | Score (cutoff) | Distance | Season scores 2014–2018 | Without best night | Notes |
|---|---|---|---|---|---|
| `t-04+02` (tuning tile) | 8.74 (8.15) | 185 AU | 5.1, 4.4, 4.6, 3.4, 2.8 | 8.20 | the lead below; sky around it somewhat bright (ring median 0.75σ) |
| `t-05+02` | 8.23 (8.14) | 273 AU | 3.9, 3.7, 4.4, 5.2, 1.6 | 7.61 | only 1 night seen in 2018; one 5.0σ night in 2017 |

- Two detections where chance alone gives about 4, so neither stands out yet. They are 616″ apart, so they are two different objects, if either is real.
- Both prefer no line-of-sight speed (`w = 0`), so `v17`'s simpler path would fit them as well. `v17` scored them 7.37 and below its own cutoff of 7.51–7.72, because it could not keep the extra nights that `v18` now links.
- Cutoffs are higher than `v17`'s (7.96–8.40 against 7.36–7.79), because `v18` tries more paths.
- None of `v17`'s three detections on these tiles comes back. Its steady lead in `t-04+01` (7.64, 188 AU) is not among `v18`'s 10 best peaks there (the lowest of them 7.48), although `v18` should score a real object at least as high. That counts against it.
- Testing either lead needs images the search has not used, as was done for `v13_d180` (`scripts/decam_multi_season/fresh_images.py`).

## Lead on the tuning tile from `v18`, 14 December 2026 — rejected on fresh images

On the clean maps of E1 `t-04+02`, `v18` has one peak above its cutoff: 8.74 against 8.16, at about 185 AU. The highest of 31 noise searches is 8.25. `v17` sees the same place at 7.37, below its cutoff. It has signal in all five seasons with steady brightness (χ² 17.5 for 22 degrees of freedom), but the sky around it is somewhat bright (ring median 0.75σ). One such peak in one tile is unusual, not proof. It needs images that the search has not used. Details are in `data/decam_multi_season/bench/tune_e1_t-04+02_gravity/runs/v18/clean.json` on this Mac.

**Images the search did not use (15 December 2026).** The search used 96 exposures. The public archive list (`data/decam_multi_season/multiseason/archive/e1_images.json`) has 882 more that cover its path: 506 in the searched seasons 2014–2017 (expected signal about 20 if real), 12 in 2018, and 364 outside them (2012–2013, 2019, 2025; about 15 more), where the path is extrapolated. The same depth model reproduces the measured score (scale 0.93). **63 of them are already on this Mac with the right CCD** (2015: 16 exposures on 4 nights; 2016: 35 on 9; 2017: 12 on 3), mostly in `data/decam_single_season/overnight/seasons/e1/raw`, `data/decam_multi_season/multiseason/fresh/raw`, `data/decam_multi_season/bench/tune_e1_t-04+02_kbo/raw/2016_unused` and `data/decam_single_season/e1_followup/raw`. A real object should give about 8 there. They are enough for a fresh-image test without downloading, but freeze its rule first.

**Fresh-image test, 15 December 2026: rejected.** `scripts/decam_multi_season/fresh_v18.py` froze its exposures and rule first (`data/decam_multi_season/multiseason_v18/fresh/freeze.json`), then ran once. It used 68 unused r, i and z exposures already on this Mac, on 18 nights (2015: 20, 2016: 35, 2017: 13), with one set of maps per season. Searched exposures only helped remove stars, and never from a night with a new exposure.

| | Score | Passes 5 / 4 rule | Score ≥ 3.5 | Flux |
|---|---|---|---|---|
| Simulated objects at the lead's brightness (25.77), 48 | median 8.39 | 100% | 100% | 0.627 |
| Simulated, 0.25 mag fainter | median 6.75 | 94% | 100% | 0.504 |
| Empty paths, 952 | median 1.83 | 0% | 1.7% | |
| **The lead** | **1.48** (1.09 without best night) | no | no | 0.105 (search 0.586) |

65.6% of empty paths score at least as high as the lead. By the frozen rule (below 3.5 while at least 80% of simulated objects reach 3.5) it is **rejected**. No night is above 1.7σ. The simulated objects' flux (0.627 against 0.586) confirms the zero point used for their brightness. Path plot: `data/decam_multi_season/multiseason_v18/fresh/t-04+02_path.png`. **Position check:** the same code (path, maps, measure) rebuilt maps from the 96 *searched* exposures and found the lead there at 7.91 (search 8.74), with the peak exactly on the path (no shift; best of a ±6″ grid at 0, 0) and nightly signals that follow the search's own, night by night. So the test looked in the right place. Its nights lie between the searched ones in the same seasons, so no extrapolation was needed (`data/decam_multi_season/multiseason_v18/fresh_check2/`). **Speed along the line of sight (sensitivity check, after the verdict, not part of the rule):** the test used the lead's fitted `w = 0`. Paths with speeds up to ±escape (±3.1 km/s), refitted to sit where the lead sits on the searched nights, move on the test nights by 0.5–1.4″ (median) and at most 4.2″. On the same test maps the best of them scores 2.33, while empty paths given the same freedom have a median of 2.40, and 53% score as high. No speed rescues it.

## Night search with `v17_tier1_v2` (`v17_tier1_v2_d12`), 14 December 2026 — 12 unconfirmed detections (13 expected)

`scripts/decam_multi_season/multiseason_search_v17.py run` searched **110 of 110** local multi-season tiles (`E1` 76, `X2` 11, `X1` 8, `X3` 8, `C3` 7; **2.53 deg²** covered; **E2** sealed) in **194.6 minutes** with zero failures. Results and cutouts stay in `data/decam_multi_season/multiseason_v17/` on this Mac.

- **12 detections** above each tile's `far_5` cutoff (`branches={'1s': 4, '3s+': 8}`, `steady=6`), compared to **~13 false alarms expected by chance** (`5 / deg² × 2.53 deg²`). None is confirmed without independent fresh-image follow-up.
- Six `3s+` detections are `steady=True` (present across all covered seasons and surviving removal of their best night): `x2 t-03+03` (`8.10` vs `7.91`, `227 AU`), two in `e1 t-02+05` (`7.78` and `7.74` vs `7.65`, `240` and `296 AU`), `x2 t-05+02` (`7.97` vs `7.91`, `461 AU`), `e1 t-04+01` (`7.64` vs `7.60`, `188 AU`), and `x3 t-05+03` (`7.95` vs `7.93`, `360 AU`).

### Subaru HSC coverage of the four X-tile detections, 15 December 2026

HSC took G-band images (90 s) over X1–X3 on 27–30 September 2016, about three weeks before our DECam window. Coverage is from the HSC Legacy Archive (`la2020.frame`; see [surveys.md](surveys.md)). Each detection's path (`track()`: `dist_au`, `ve`, `vn`, `e0`, `n0`, reference MJD 57702) was extended back to those nights, and each CCD's four corners were checked against the predicted point. The detections move 5–10′ between those nights and the DECam reference epoch. Changing the speed by 0.1″/day and the distance by 10% moves the predicted point 35–66″.

| Detection | Covered? | Exposures (visit / CCD, UT 30 Sep 2016) | Distance inside the CCD edge |
|---|---|---|---|
| `x2 t-03+03` (227 AU, steady) | no CCD within 0.2° | — | — |
| `x2 t-05+02` (461 AU, steady) | no CCD within 0.2° | — | — |
| `x3 t-05+03` (240 AU) | yes, 2 exposures | 87750 / 52, 87796 / 46 (HSC-G, 90 s, seeing 0.91″) | 140″, 126″ |
| `x3 t-05+03` (360 AU, steady) | yes, 2 exposures | 87750 / 52, 87796 / 46 | 128″, 116″ |

Depth is rough. Near the cutoff, the detections should be about r ≈ 25. With a KBO-like g − r of 0.7–1.0, that is g ≈ 25.7–26. A 90 s HSC-G exposure in 0.9″ seeing should reach about g ≈ 25.4 at 5σ. That figure is scaled from the HSC-SSP Wide g depth, not measured. Both exposures together would therefore test these detections at only about 4–5σ, which is weaker than the unused DES exposures that are already public. Both CCD images were downloaded on 15 December 2026 to `data/planet_x2/hsc/corr/` (`CORR-0087750-052.fits`, `CORR-0087796-046.fits`, 56 MB each, hscPipe v8 calibrated exposures from a program whose target is listed as "Planet9"). Their own WCS puts both predicted positions on the image, 119–142″ from the nearest edge, in agreement with the corner check. No pixels at those positions have been examined yet. The test was then frozen, before any pixels were looked at (below).

**HSC test of the two X3 detections, frozen 15 December 2026, not run.** The rule is in `data/planet_x2/hsc/x3_test/freeze.json`, with the file checksums, the archive zero points and the inputs (`predictions.json`, `path_errors_v17.json`).

- **Positions:** each detection's `track()` at the two exposure times. One constant shift is searched within 6″, which is the 95th percentile of the v17 path error on 30 September 2016 for recovered Evaluation 3 fakes scoring below 8.5. For all recovered fakes the error is 0.9″ median, 2.7″ at the 90th percentile and 3.7″ at the 95th.
- **Score:** Σψ/√Σφ over the two exposures, with a PSF built from each CCD's stars, and the best score over the allowed shifts. Positions within 1.5″ of an `la2020.forced` source brighter than 26 in g, r or i are dropped.
- **Checks:** 48 simulated objects at g = r + 0.9 and 0.25 mag fainter, and empty paths 15–150″ away.
- **Verdicts:** it passes with a score of at least 5. It is rejected below 3.5, but only if at least 80% of simulated objects reach 3.5. Anything else is open.
- **Expected verdict: open for both.** The detections are r ≈ 25.53–25.59, so g ≈ 26.1–26.5. The archive zero points (31.49 and 31.44 for the full 90 s counts), sky noise (8.4 and 9.2 ADU) and seeing (0.91″ and 0.93″) give a 5σ depth of g 25.16 and 24.98 per exposure. Combined S/N at the true position would be only 1.9–2.7. S/N 5 needs g 25.45, and S/N 3.5 needs g 25.84. These HSC images can neither pass nor reject these detections. The test script has not been written, since it can only return "open". The unused DES exposures remain the real test.

### HSC-SSP coverage of the four X detections, 15 December 2026

The SSP Deep/UltraDeep layer over XMM-LSS is much deeper than the 2016 PI images. The PDR3 frame table (`data/planet_x2/hsc/ssp/x_frames.csv`, 31,391 CCD frames, 76 nights 2014–2020, queried with `scripts/planet_x2/ssp_query.py`) puts all four detections on SSP CCDs on many nights. Per-visit 5σ depths from the table match the published SSP values to about 0.2 mag (Wide g 150 s: 25.76; i 200 s: 25.33).

| Detection | r | Nights on a CCD | Nights with S/N ≥ 5* | Best two nights, S/N* | Total S/N, all frames |
|---|---|---|---|---|---|
| X2 `t-03+03`, 227 AU | 25.46 | 41 | 11 | 10.5, 10.0 (Nov–Dec 2019) | 39 |
| X2 `t-05+02`, 461 AU | 25.38 | 10 | 4 | 7.4, 7.1 (Nov 2014) | 19 |
| X3 `t-05+03`, 240 AU | 25.59 | 55 | 19 | 11.9, 10.8 (Oct 2015, Dec 2019) | 50 |
| X3 `t-05+03`, 360 AU | 25.53 | 55 | 21 | 15.2, 14.2 (Oct 2015, Sep 2014) | 57 |

\* S/N at 0.25 mag fainter than measured, for selection bias near the cutoff, counting only frames where the position is inside the CCD by more than the search radius. Colours assumed relative to DECam r: g +0.9, i −0.35, z −0.55, y −0.6.

- **Path error in years without DECam data.** v17 fits to 2015–2017 data, so 2014 and 2018–2019 are extrapolation. The fit error for Evaluation 3 fakes on the three-season branch is 2–4″ median, 3–10″ at the 95th percentile (`data/planet_x2/hsc/ssp/path_error_vs_epoch.json`). The straight-line `track()` model against gravity orbits fitted to 2015–2017 epochs misses by at most 7″ (95th percentile, 227 AU, late 2019), and under 2″ at 360 and 461 AU (`model_error_gravity.json`). Search radii are 4–10″.
- **So SSP can settle all four.** A real object would be a 7–15σ source on each of two separate nights. That is far stronger than the DECam detections themselves (score ≈ 8 over about 20 nights).

**HSC-SSP test of the four X detections, frozen 15 December 2026. Results follow below.** The rule is in `data/planet_x2/hsc/ssp/freeze.json`, the chosen frames in `test_frames.csv`. It uses the best two nights per detection: 41 CCD files, about 2.3 GB. It passes with a score of at least 5 on both nights. It is rejected below 3 on both nights, if at least 80% of simulated objects reach 5 on each night. Anything else is open. The static template is the PDR3 deep coadd in the same band.

**Amended 15 December 2026, before any SSP pixel, cutout or catalogue was read.** The synthetic self-test (`ssp_test.py selftest`) showed that empty sky already gives a best score of about 3.0 (95th percentile 3.7–4.3) over a 4–10″ search area, so the original reject threshold of 3 would rarely fire. Following the usual pre-registration practice, the original rule is kept, an added rule rejects a detection at 95% confidence, and both verdicts are reported. The added rule rejects when a real object at the measured magnitude +0.25 would score as low on both nights with probability below 0.05, estimated per night from the 48 injected objects as (k+1)/(n+1), with the nights multiplied. The pass rule is unchanged. The amendment is recorded in `freeze.json`. The images are not downloaded yet; `test_files.sql` gets the pointing numbers the file paths need.

### HSC-SSP frozen test of the four X detections: result, 16 December 2026

Run with `scripts/planet_x2/ssp_test.py run` on the 41 PDR3 CCD frames and the 11 coadd cutouts, under the rule in `data/planet_x2/hsc/ssp/freeze.json` (results in `data/planet_x2/hsc/ssp/result.json`, log in `data/planet_x2/hsc/ssp/run.log`).

Scores are combined S/N at the predicted track within each night's radius. "Fakes" are the 48 simulated objects at +0.25 mag (median, share ≥ 5). "Empty" is the share of the 200 empty positions that scored as high.

| Detection | Night | Score | Fakes | Empty as high |
|---|---|---|---|---|
| det 2, X2 `t-03+03`, 227 AU | 58814 | 2.8 | 7.1, 77% | 77% |
| | 58816 | 4.3 | 6.6, 76% | 20% |
| det 6, X2 `t-05+02`, 461 AU | 56979 | 0.8 | 2.5, 0% | 92% |
| | 56983 | 2.5 | 5.0, 48% | 47% |
| det 8, X3 `t-05+03`, 240 AU | 57305 | **22.3** | 8.3, 82% | 0% |
| | 58821 | 3.1 | 6.9, 70% | 40% |
| det 10, X3 `t-05+03`, 360 AU | 56922 | 2.2 | 9.4, 88% | 73% |
| | 57305 | 2.1 | 10.6, 91% | 92% |

Verdicts:

| Detection | Amended rule (rejected if P(real scores this low on both nights) < 0.05) | Original rule |
|---|---|---|
| det 2 | **rejected** (P = 0.015) | open |
| det 6 | **rejected** (P = 0.007), but see below | open |
| det 8 | open (P = 0.20) | open |
| det 10 | **rejected** (P = 0.004) | **rejected** |

**Det 8, night 57305: the 22σ score is a static galaxy, not a moving object.**
- **What it is:** a compact galaxy sits within 0.5″ of the predicted position. It is plain in the deep coadd and leaves a faint core residual in all three exposures (`data/planet_x2/hsc/ssp/preview/det8_57305.png`).
- **Why the veto missed it:** the veto catalogue has no source within 25″ of that spot, where about 11 are expected from the local density. A bright star lies about 14″ away. Objects inside its mask seem to lack valid magnitudes, so the "brighter than 26" query left them out.
- **What it changes:** nothing in det 8's verdict, which is open under both rules. The second night (2019) shows nothing, with fakes at median 6.9.

**Det 6 is a weak rejection.** On night 56979 (Wide layer), the fakes reached a median of only 2.5, where about 7 was expected. Empty positions also scored low: median 1.3, against about 3 on other nights. So the Wide-layer frames of that night score about 2.5 times too low. The P value compares the detection with fakes treated the same way, so it is consistent, but the test there was much weaker than planned.

**Changes made during the run, all recorded in `freeze.json` before the affected detection was scored:**
- **Sky-to-pixel map:** a cubic map replaces the affine one. HSC CCD pixels change scale by about 2% across a chip, and the run's own check stopped it on the first frame.
- **Zero points:** they now come from `x_frames.csv` for every frame.
- **Photometric scale:** it now falls back to S/N 30, then S/N 15, when a Wide box has too few bright sources. This came after det 2 had been scored; det 2's frames all had 100 or more sources.

**Follow-ups this test leaves open:**
- **The veto catalogue:** it should also take objects without valid magnitudes, or be built from the coadd images themselves. The hole also inflated the empty-position tail on det 2 night 58814 (95th percentile 28).
- **The Wide-layer scale problem on det 6 night 56979.**

## Night search with `v13_d180`, 14 December 2026 — nothing convincing

It was queued before the evaluation verdict, so treat the results as leads only. `scripts/decam_multi_season/multiseason_search.py run` searched 100 tiles (E1 76, X2 11, X1 8, C3 3, X3 2; 2.33 deg²) in 108 minutes with no failures. Results are in `data/decam_multi_season/multiseason/` and stay on this Mac.

- 18 detections, about 12 false alarms expected (p = 0.05). All are within 0.36 of their tile's cutoff.
- In the cutouts, the strongest nights of several of the highest-ranked ones lie on star glow or streaks. The rest have mostly clean backgrounds and cannot be judged by eye: an object this faint (about magnitude 25.5) gives only about 1.8σ per night, so looking like noise on single nights is expected and does not count against it. The case against them is that chance alone predicts about this many.
- 57 of the 100 tiles have three seasons on less than 60% of their area, where this search is nearly blind.

**The archive has far more images than we use.** `scripts/decam_multi_season/unused_images.py` compares field-wide archive lists (`data/decam_multi_season/multiseason/archive/`) with the images searched. At the nine detections with clean backgrounds, the search used 51–82 exposures, while 211–276 more public DES r, i and z exposures from 2015–2017 cover the same spots, on 19–30 further nights in 2016 alone. Our lists kept only the sharpest nights of each season. Together the unused ones should give a real object of that brightness a signal of 14–17, so about 30 exposures per detection can test each one independently. Most depths are estimated from similar exposures, but the same estimate reproduces the measured scores within 25%.

**Fresh-image test of those nine, 14 December 2026: none confirmed.** `scripts/decam_multi_season/fresh_images.py` tested each on 46 exposures from 14–15 nights of 2016 that no search had used. The exposures and rule were fixed before download (`data/decam_multi_season/multiseason/fresh/freeze.json`) and it ran once. To pass, a detection needed 5; they scored 1.9–2.9, the same as empty sky (median 2.4–2.6), while fakes of the same brightness had medians of 4.2–7.4. By the rule, #8, #10, #12, #14 and #17 are rejected. #6, #9, #11 and #15 stay open only because fewer than the required 80% of fakes (62–79%) reached 3.5 there. They are not candidates. The nine others were judged probable defects by eye and were not tested.
