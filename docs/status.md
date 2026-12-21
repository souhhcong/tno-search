# Distant solar-system objects in DECam images

We combine nights of public images along possible orbits to look for objects 180–2000 AU from the Sun. **No object is confirmed.**

## Choose a task

| Task | Start here |
|---|---|
| Local work or permission questions | [Project rules](../AGENTS.md) and [live scripts](../scripts/README.md) |
| Check jobs, disk, frozen results and search progress | `python3 scripts/status.py` or add `--all` |
| Explore a detector idea or optimize speed | [Experiment protocol](experiments.md), [tuning](tuning.md), [speed](speed.md) |
| Design a test or quote depth | [Fakes](fakes.md), [validation](validation.md), [evaluation](evaluation.md) |
| Select tiles or manage images | [Seasons](seasons.md), [image cache](data.md) |
| Follow up a detection | [Night searches](night-search.md) |
| Explore other data | [Survey comparisons](surveys.md), [Rubin feasibility](rubin.md), [HSC work stopped](hsc-deep-plan.md), [next DECam fields for Planet X2](hsc-deep-plan.md#next-decam-fields-to-search-for-planet-x2-16-december-2026) |
| Reconstruct earlier work | [History](../PROGRESS.md), [archives](archive/), [rules audit](rules-audit.md) |

## Backlog · 21 December 2026

Work is on the 130–180 AU search first. Waiting:

- **180–2,000 AU, sixteen nights:** repeat the two-stage search on another DES field, then on larger maps. C2 is the best candidate, with 14 nights of 2016 on Drive over one patch.
- **Planet X2 fields:** split long nights into blocks of about an hour, since a night's exposures are combined without following the object's motion.

## Whole E1 field at 130–180 AU · 21 December 2026

Searched all 135 E1 tiles (2.685 deg²) on sixteen nights of 2016 with one shuffle per tile and a shared cutoff, then
again with 24 fakes per tile (3,240, seed 20291221, uniform over r 23–26 and 130–180 AU). Scripts and results are in
`work/near-field/`, local only. No tile was flagged as noisy. **No object is claimed.** The 22 clean peaks above the
cutoff are unverified and match the 22 expected from the measured false alarm rate. Only the strongest (7.26) has been
examined, and it is **refuted**. On 14 other 2016 nights (54 sharp E1 exposures, not used by the search) it scores 1.6 over
all paths allowed by the original nights, and 57% of blank positions do as well. The rule was fixed on blanks and fakes
first: confirm above 5.0, refute below 4.39. Fakes of its apparent brightness, less one sigma, were added to the maps:
they have a median of 6.6, 88% are confirmed and none of 600 scored as low. One of its original nights lay in a bright star's halo.
Details are in `work/near-field/check/`.

**Recovery** within 2″ at the shared cutoff of 6.721:

| | Tiles | Recovered | 50% depth (95%, over tiles) | r 24.5–25 | r 25–25.5 | r 25.5–26 |
|---|---|---|---|---|---|---|
| Interior, coverage ≥ 0.8 | 93 | 1,655 of 2,232 (74%) | 25.29 (25.26–25.32) | 93% | 57% | 5% |
| Edge | 42 | 363 of 1,008 (36%) | not useful, part of each tile has no images | 49% | 19% | 2% |
| All | 135 | 2,018 of 3,240 (62%) | 25.21 (25.16–25.25) | 80% | 45% | 4% |

Interior tiles recover 97–98% at r 23–24.5. Their depth is 25.22 at 130–145 AU, 25.29 at 145–165 and 25.38 at 165–180.
On the 56 tiles that also have all 31 controls the shared cutoff found 833 of 1,344 fakes and each tile's own cutoff
829 (2 lost, 6 gained).

**The shared cutoff was too low** and has been replaced. It rested on 13 shuffle peaks. On the 31-control shuffles not used
to set it, 56 tiles gave 264 peaks in 31.59 deg², 8.4 per deg² (6.3–10.7 over tiles) against the target of 5.

**Speed.** This first run took about 25 min clean and 30 min with fakes in every tile.

## Faster E1 field run · 21 December 2026

Same maps and the same 3,240 fakes, with the fitted cutoff `search_near.tail_cutoff` and a coarser first scan
(`NearDES(cell=2.7, radius=3.0)`). **No object is claimed.** The peaks below are unverified.

| | Clean field | Fakes | Cutoff | Recovered | Interior | Clean tiles above |
|---|---|---|---|---|---|---|
| First run | ~25 min | ~30 min, 135 tiles | 6.721 | 2,018 (62.3%) | 74.1% | 19 |
| First run, fitted cutoff | | | 6.784 | 2,009 (62.0%) | 73.8% | 10 |
| Faster run | 5.5 min | 6.1 min, 135 tiles; 3.5 min, 35 tiles | 6.768 | 2,008 (62.0%) | 73.9% | 16 |

Against the first run with the same type of cutoff it loses 36 fakes and gains 35. Times leave out about 13 s of start-up.

**Cutoff.** All shuffle peaks above 6.0 are fitted as exponential in score²/2. A second run with other shuffles tested it on
noise that did not set it: 11 and 9 peaks in 2.68 deg², 4.1 and 3.4 per deg², consistent with the target of 5. The 16 clean
tiles above the cutoff are more than the roughly 10 to 13 expected from noise, but not significantly so. One is the peak in
`t+01-03` refuted above.

**The other 15 peaks: none confirmed, 9 refuted, 6 inconclusive.** Tested on 17 other 2016 nights (76 exposures, 58 sharp enough, 3 to 13 nights
with data at the peak) with the rules in `work/near-field/check/test_rest.py`, fixed before any peak was scored. Confirming needs a score of 5, above
3,000 blanks, and the point-source shape check of `verify/confirm.py`, which none of its 68 real KBOs failed. Refuting needs a score below 95% of fakes of
the peak's brightness, while at least 80% of the fakes reach 4. After a first calibration, still blind, the fakes were moved to blanks as deep as the peak itself.

| Tile | Search | New nights | Usable nights | Fakes reaching 4 | Verdict |
|---|---|---|---|---|---|
| `t+05-01` | 7.06 | 2.50 | 3 | 20% | inconclusive |
| `t+00-01` | 7.02 | 3.76 | 12 | 89% | inconclusive, refuted below 3.49 |
| `t+02+00` | 7.02 | 1.82 | 12 | 96% | refuted |
| `t-01+02` | 6.93 | 0.86 | 13 | 96% | refuted |
| `t-01-01` | 6.92 | 2.66 | 11 | 87% | refuted |
| `t-04+03` | 6.91 | 2.57 | 12 | 92% | refuted |
| `t-04+02` | 6.90 | 1.15 | 11 | 88% | refuted |
| `t-04+01` | 6.89 | 2.00 | 11 | 88% | refuted |
| `t+03+02` | 6.89 | 1.90 | 7 | 9% | inconclusive |
| `t-02-02` | 6.87 | 2.88 | 13 | 97% | refuted |
| `t-04+00` | 6.85 | 0.98 | 13 | 91% | refuted |
| `t-03+05` | 6.84 | 1.87 | 6 | 38% | inconclusive |
| `t-01+01` | 6.83 | 1.39 | 13 | 100% | refuted |
| `t+02-05` | 6.78 | 0.94 | 6 | 56% | inconclusive |
| `t+03-04` | 6.78 | 0.59 | 3 | 5% | inconclusive |

`t+00-01` is positive on 9 of 12 new nights, at 69% of its search brightness on the best allowed path. Only 1.5% of blanks score as high. Among 15 peaks chance gives one like that about 20% of the time. The other five lack images.

**`t+00-01` in 2015 and 2017 (22 December): no signal, formally inconclusive.** 68 chips from Drive, 17 nights, 15 with useful data at the peak.
12,000 bound orbits that fit all 2016 nights, with the unknown line-of-sight speed included, score 2.15 at best. 89% of 3,000 blanks score higher, and
1 of 600 fakes of its brightness scores as low. The frozen rule (`work/near-field/check/test_years.py`) allows a refutation only if 80% of fakes reach 4,
and here 77% do. The orbits agree with `integrate_gravity` to 0.02 pixels, and stars line up with 2016 to 0.2 arcsec. The other 322 chips of
2014, 2015 and 2017 (3.93 GB, archive only) were not downloaded: the peak is very probably noise.

**Where the time went.** Strips of both layers are built at once and in the background, stored in half precision, and masked while tiles
are searched. The next tile is packed during the current scan, and one search refines while the next scans. These steps leave
results identical, apart from the rounding of half precision. GPU buffers leaked from Python threads until `detector.m` got its own
autorelease pools (52 GB in one run). `test_detector.py` now checks this.

**Trade-off of the first scan** on 13 tiles with 624 fakes. Seconds are per search. Settings marked * ran without the overlap,
which takes the base from 2.19 s for the first search and 1.46 s for each shuffle to 1.45 s for each:

| Setting | Seconds | Recovered | Lost, gained |
|---|---|---|---|
| Base: cell 1.8, radius 2.4 | 1.45 | 76.9% | |
| Cell 2.7, radius 3.0 (used) * | 1.50, then 0.87 | 75.3% | 12, 2 |
| Cell 2.7, radius 2.4 | 0.79 | 75.0% | 14, 2 |
| Cell 3.6, radius 3.6 | 0.65 | 74.0% | 19, 1 |
| Cell 4.5, radius 4.5 | 0.62 | 70.0% | 46, 3 |
| Spacing 4 * | 1.69, then 1.30 | 71.0% | 54, 17 |
| First half of the nights only * | 1.35, then 0.88 | 68.9% | 54, 4 |

Wider cells save little now, because strips take about half of the work and set the pace with fakes.

**Fakes in three rows are enough.** Interior tiles differ by no more than chance (8.3 points, against 9.0 from 24 fakes each).
Three rows give the interior recovery of the field to about 1 point. Edge rows drop to 10–33%, so the default is two middle rows and one near
the edge, with interior and edge reported apart. Those three rows gave 559 of 840 against 562 with fakes in every tile.

## Field controls at 130–180 AU · 21 December 2026

[search_near.py --field-controls](../scripts/README.md#des-at-130180-au) shares a cutoff across a DES field.
At 31 or more tiles it takes one full-resolution shuffle per tile. Tiles with unusually high control scores
get individual calibration. The default remains individual because only one near-band tile is available here.

**Timing.** Four runs on the same E1 maps with different shuffles took 7.77, 6.94, 6.78 and 6.88 s including
reading selected NPZ planes directly into the final arrays, masking and searching (mean 7.09 s).
The search alone averaged 4.67 s. At that rate 84 comparable tiles with no individual reruns would take
about 10 min from prepared maps. The original 31-control prototype would take about 106 min for searches
alone. This projection reuses one tile, with warm file and track caches. It excludes building maps from raw
CCDs. The whole-field measurement is above. The earlier early-stop search already skips many controls.

**Calibration.** Ran the 84 different field shuffles on the same clean E1 tile. Replayed them through the field
command with a simulated manifest. The cutoff was 6.836525 (9 scores above over 1.996 deg² of control area).
The same 242/300 injected objects passed using the saved live scores. The 89 nonoverlapping shuffles from the
older 91-control test gave 11 above in 2.114 deg² (5.2 per deg²). All of these checks share sky pixels.

**Noise check.** In historical multi-season E1 controls, three noisy tiles drove the five-season group cutoff
to 10.47 with the first shuffle alone. Screening by the 10th highest shuffle score at median + 0.5 identified
these three across all 30 rotations. The remaining tiles had a median pooled cutoff of 8.10 versus 8.09
individually. Mean rates on the remaining shuffles were 6.1 per deg² for five seasons and 5.6 for three.
These older data informed the screen. The sixteen-night field above had no noisy tile, so it did not test the screen.

## Faster 130–180 AU tile search · 21 December 2026

[search_near.py](../scripts/README.md#des-at-130180-au) now runs the sixteen-night search on prepared DES maps.
On E1 `t-04+02` the saved large-map CPU-combination prototype took 75.52 s for the real search and 31 controls.
The new command took **5.89 s median** (5.91, 5.87, 5.89 s in separate processes), **12.8× faster** on this tile.
Times start with masked maps and include search setup. Forcing the same 31 controls took 53.91 s (1.40×).
The first shuffle already supplied four scores above the real maximum of 6.493, proving no passes at the
full-area rank. The anti-parallax bank is built last, only if needed. The full cutoff was 6.857321, three
controls above. Live anchor coverage 0.85527 and the prototype's 0.84470 give the same rank here.

Rebuilt both injection batches from local images. The same **242/300** passed within 2″ at the full clean cutoff
(119 and 123, seeds 20280107–08, zero gains or losses). Keep the 0.6 cell and 0.8 reach in units of the 3″
spacing. Coarsening to 0.8 and widening reach to 1.1 lost three on the first batch at the original threshold.
The live path uses native radius queries and map packing, Metal completion and 1,000 refined peaks.
These are development results on one tile. The speedup depends on how soon controls rule out the tile.
Map building, reading and masking are separate.

## Larger maps for 130–180 AU · 21 December 2026

Use maps of 1,631 × 1,102″ half-size for the 130–180 AU search. The old 700 × 560″ maps cut off sky that the images on this Mac already cover. Counting detector gaps, objects at 130–180 AU had data on 10.5 of 16 nights on average, and now have 13.3. The 36 further CCDs they could cross would add 0.2 nights, so none were fetched.

| Maps | Recovered / 300 | r < 25 / 207 | r 25–25.5 / 51 | Fitted r at 50% | Threshold | Median control time |
|---|---|---|---|---|---|---|
| Old, zero-padded | 231 | 204 | 25 | 25.238 | 6.783 | 3.47 s |
| Larger | 242 | 205 | 34 | 25.342 | 6.857 | 2.49 s |

Same tile `t-04+02`, nights, injections and frozen settings as below, 130–180 AU only, with the whole budget of 5 false alarms per square degree. The larger maps gained 14 and lost 3 (paired exact p = 0.013). Their threshold comes from 91 controls, ten above, and the first 31 give the same value. The old maps have 31 controls. The highest candidate on the uninjected tile scored 6.49, below threshold. One development tile, so it still needs another field.

Moving the sixteen-night combining step from the CPU to the GPU gives the same result: 242 / 300, threshold 6.857, and every candidate above threshold identical. Across 33 searches (31 controls and both injected batches), five weak candidates scoring 5.5–6.3 differed; the cause was not traced. The step itself is about twice as fast on controls (0.35 to 0.16 s) and five times on an injected batch (1.04 to 0.21 s), but a whole control search only drops about 10% (2.12 to 1.90 s, four controls run back to back on a quiet computer). With other apps running, both versions take 2.5–3.3 s and the gain is lost in the noise. What remains is the GPU scan (1.0 s) and CPU refinement and vetting (0.6 s). Prototype only: `combine.m` and `two_gpu.py` in `work/from-130au/`.

The eight default 2016 nights alone are not enough at this distance. On the same larger maps and injections, the unmodified live detector (near band only, no other seasons) recovered 192 / 300 against 242 for 2 × 8 nights (+2 −52): 49 against 83 of the 101 at r 24.5–25.5 and none against 3 beyond r 25.5. Fitted r at 50% is 24.85 against 25.34. Its threshold is 6.485 (31 controls, three above) and nothing on the uninjected tile passes it (top 5.91). It needs 13,917 tracks against 384,658 and 0.32 s per control against 2.2 s. Scripts: `run8.py`, `score8.py`.

**Refine 1,000 peaks, not 4,000.** `linker._extract_1season_candidates` raises the detector's limit of 300 peaks to 4,000 when only one season is searched, so every 2016-only search above refined up to 4,000. With 1,000 the 2 × 8 search keeps 242 / 300, the same objects, and threshold 6.857, at 1.79 s per control against 2.2–2.5 s. With 300 it takes 1.6 s but recovers 225 (+0 −17, all at r ≥ 25), at least partly because 150 injections share the tile. Tried in the prototype only (`peaks.py`); the live code is unchanged.

**Before a field run, add the two live savings the prototype skips:** early stopping (`search_tile.can_stop`) and field strips (`maps/x2_strips.py`, `maps/des_strips.py`). On the Planet X2 fields f219-02 and f222-01, 84 tiles each, they gave 9.4 and 10 controls per tile on average instead of 31, and 420 and 716 s per field including maps. Replaying `can_stop` on the saved E1 controls stops after 2 of 31. The strips are not yet wired for sixteen 2016 nights at the 130 AU map size.

## Searching from 130 AU · 21 December 2026

Search 130–180 AU separately from 180–2,000 AU. Same E1 tile `t-04+02`, sixteen 2016 nights, frozen two-stage settings and 31 controls as below, plus 300 new injections at 130–180 AU (seeds 20280107–08). Prototype only.

| Injected at | From 180 AU | One search from 130 AU | Two separate searches |
|---|---|---|---|
| 130–180 AU / 300 | 11 | 223 | 231 |
| 180–250 AU / 300 | 238 | 232 | 236 |
| 250–2,000 AU / 600 | 482 | 481 | 480 |
| Threshold | 7.353 | 7.333 | 6.888 near, 7.487 far |
| Median control time | 1.49 s | 5.25 s | 3.47 s + 1.49 s |

All three allow 5 false alarms per square degree in total; the separate searches get 2.5 each, so each threshold rests on one control peak above it and is rough. None had a candidate above threshold on the uninjected tile. Fitted 50% depth at 130–180 AU is r 25.15 for one search and 25.24 for two.

Injections are uniform over r 23–26, so the recovery fraction mostly reflects depth. At 130–180 AU the single search found 202 of 207 brighter than r 25 and 21 of 93 fainter. Near injections are on the built map on 12.1 of 16 nights on average, and only 11 of 300 on all sixteen. The padding holds no data, so larger real maps are the next thing to try. Scripts and per-seed results are in `work/from-130au/` (local, untracked).

## Two-stage search of sixteen 2016 nights · 21 December 2026

Searching each half of the season first and completing the weak candidates on all sixteen nights matches the full 2016-only search at a fifth of the time. Prototype only, 2016 only, no live code changed.

| Search | Recovered / 900 | r ≥ 25 / 284 | Held-out batches / 600 | Threshold | Controls above | Median control time |
|---|---|---|---|---|---|---|
| Full scan | 721 | 140 | 486 | 7.353 | 3 of 31 | 7.61 s |
| Two-stage | 720 | 140 | 485 | 7.353 | 3 of 31 | 1.49 s |

The full tracks of each distance band are grouped by their shape over nights 1–8 and again over nights 9–16. The live Metal scan runs each group on its eight nights, over a box widened to cover where the tracks can be at that time. Every local peak above 4.5 is then tried with all full tracks of that shape on all sixteen nights, ±1 scan pixel (CPU, `second.c`). The best score per position goes to the unchanged refinement and vetting. This needs about 262,000 additions per position instead of 2.63 million, plus 46–92 million sixteen-night trials per search.

Same `t-04+02` tile, padded maps, injections and 31 controls as the 180–2,000 AU test below. The six highest control scores agree to 0.001 and both searches have zero above threshold on the uninjected tile. Settings (cutoff 4.5, shape cell 0.6 and reach 0.8 of the band spacing) were chosen on seeds 20280101 and 20280105 and frozen before the other four. Starting only from the central eight nights lost more: 6 of 116 and 3 of 119 on those two seeds. Prototype and per-seed results are in `work/two-stage/` (local, untracked). Untested: five seasons, other fields.

**Smaller starting groups do not help yet.** Four groups of four nights at cutoff 4.5 recovered 715 of 900 (+0 −6 against the full scan, p = 0.03, all six at r ≥ 25) at 1.34 s per control, with a threshold of 7.325. At cutoff 4.0 quarters recovered 720 at the full scan's 7.353 threshold (controls not run), but the CPU step took about twice as long. Eight pairs at 4.5 recovered 681 at the same threshold. Shorter groups make the first scan cheap (54,000 additions per position for quarters, 4,000 for pairs) but leave more full tracks per candidate (261 for halves, 1,216 for quarters, 4,645 for pairs).

**Growing 4 → 8 → 16 nights is not worth it either.** Quarter candidates above 4.25 were extended to their half, kept above 4.5, then completed on sixteen nights. It recovered 717 of 900 (+0 −4 against the full scan, p = 0.125, three of the four at r ≥ 25), with the same 7.353 threshold, 3 of 31 controls above and zero on the uninjected tile. In two alternating timings on a busy machine it took 2.74 and 2.42 s per control against 3.00 and 2.58 s for halves. A 4.5 cutoff for quarters took 2.44 and 1.81 s, but starting from quarters at 4.5 already loses six objects. The growing step runs on the CPU. Keep two groups of eight.

## Longer 2016 anchor over 180–2,000 AU · 21 December 2026

The gain from sixteen 2016 nights holds over the full distance range, provided the 2016 maps are padded. Same tile and nights as the 250–2,000 AU test below, with maps rebuilt for 180 AU, plus 300 new injections at 180–250 AU (seeds 20280105–06). No live settings changed.

| Search | 2016 nights | 180–250 AU / 300 | 250–2,000 AU / 600 | Fitted r at 50%, near | Fitted r at 50%, far | Threshold | Median control time |
|---|---|---|---|---|---|---|---|
| Five-season | 8 | 213 | 457 | 25.132 | 25.314 | 7.754 | 0.22 s |
| Five-season | 12 | 235 | 485 | 25.338 | 25.449 | 7.823 | 1.51 s |
| Five-season | 16 | 245 | 512 | 25.444 | 25.724 | 7.675 | 6.61 s |
| 2016 only | 8 | 173 | 367 | 24.744 | 24.767 | 7.066 | 0.18 s |
| 2016 only | 12 | 214 | 434 | 25.161 | 25.176 | 7.205 | 1.73 s |
| 2016 only | 16 | 238 | 483 | 25.411 | 25.561 | 7.353 | 7.61 s |

**Map edge.** `_extract_1season_candidates` in `linker.py` drops a track that leaves the 2016 map on any night. All near injections stay inside on the eight nights, but 168 of 300 leave on at least one of the sixteen. On the unpadded 2,800 × 2,240 px maps the 2016-only search recovered 0 of those 168 with sixteen nights, and 103 of 300 near objects overall. Zero-weight padding (1,098 × 616 px per side for sixteen nights) raised these to 132 and 238. Eight-night candidates did not need padding. Any longer anchor needs padded or larger maps.

Five-season, sixteen against eight nights gained 93 and lost 6 of 900 (near +37 −5, far +56 −1). Sixteen nights of 2016 alone beat the eight-night five-season search, 721 to 670 (+73 −22, paired exact p = 1.5e-7). Thresholds were recalibrated on the padded maps at 5/deg² with 31 controls, three above threshold and zero on the uninjected tile in every run. One development tile, so test other fields before changing the default.

## Longer 2016 anchor on E1 · 21 December 2026

Extending the 2016 anchor from eight to sixteen nights recovered 75 additional injected objects net in the five-season search. On the same 524 objects seen on at least five original nights, recoveries rose from 422 to 477. This was a development test on one tile. No live settings changed.

| Anchor nights | Total nights | Recovered / 600 | Recovered at r ≥ 25 / 192 | Fitted r at 50% | Threshold | Median shuffle time |
|---|---|---|---|---|---|---|
| 8 | 27 | 455 | 68 | 25.306 | 7.551 | 0.159 s |
| 12 | 31 | 494 | 96 | 25.500 | 7.663 | 0.565 s |
| 16 | 35 | 530 | 128 | 25.724 | 7.669 | 2.061 s |

Used the archived `e1_kbo` maps on `t-04+02` for seeds 0 and 20280101–04, 250–2,000 AU. Added the closest nights to MJD 57702 from `2016_unused` in two steps. First came October 5 and 10 and December 8 and 18 UTC, then September 22, 26 and 30 and December 25. Each added night had four exposures. The extra maps had been background-subtracted separately. Kept all survey dates and the original reference epoch, centered the old images on the larger grid with zero weight outside, and left the adjacent and outer maps unchanged. These extra nights cannot also count as independent verification.

Ran `THREE` with `v17_tier1_v2_d12` on Metal. At the 5/deg² target each run had three peaks above threshold in 31 controls (anti-parallax and 30 shuffles), zero on the uninjected tile. Times exclude building and loading maps. Used the usual 2″ light-time-corrected position match. One shared match in each five-season run reduced counts to 454, 493 and 529 with one-to-one assignment. The standard 16-night result gained 77 and lost 2 relative to eight nights. At the same 7.551 threshold it recovered 531.

Searching only 2016 with 8, 12 and 16 nights recovered 373, 442 and 481 of 600, with fitted 50% depths 24.876, 25.240 and 25.559. One-to-one matching reduced the last count to 480. The extra coverage and depth are promising, but median five-season control time increased nearly 13-fold. Test on other fields before changing the default.

## Subtracting other seasons from 2016 · 21 December 2026

Keep the current template. On the E1 tuning tile `t-04+02`, the five-season search recovered 449/600 with the 2016 median and 452/600 with an external median. The latter gained 20 and lost 17 (paired exact p = 0.74). Fitted 50% depth moved from r 25.288 to 25.314. The net changes in four rounds were 0, +7, −1 and −3. The 2016-only search went from 363 to 373 (r 24.845 to 24.902, +20 −10, p = 0.099). With its original 6.883 threshold held fixed it went from 363 to 355. The gain came from a lower noise cutoff.

Both arms rebuilt the eight 2016 nights from 30 exposures at 1.6″ with the same 30σ star-mask rule. The alternative used the per-filter median of 2014, 2015, 2017 and 2018 (18 r, 18 i, 30 z exposures) where at least three reference pixels contributed, falling back to 2016 elsewhere. Injections were present in the reference exposures too. Both five-season runs used the same cached outer maps. Used `THREE`, `v17_tier1_v2_d12`, 250–2,000 AU, `e1_kbo` seeds 20280101–04 and the 2″ light-time-corrected match. At the 5/deg² target, 90 shared night shuffles plus anti-parallax gave 10 above threshold per arm in about 2.09 deg² of controls, and zero on the unmodified sky. Five-season thresholds were 7.588 and 7.423. With the usual 31 controls, five-season recoveries were 448 and 453. One development tile only. No change to the live search.

## Sharing anchor sums · 21 December 2026

On the eight E1 2016 dates in `path_check.NIGHTS`, `THREE` generated 6,790 tracks at 1″ scan spacing. Within each band, grouping adjacent night pairs by relative integer shift gave 4,238 pair maps in total. Ignoring margins, this cuts additions per position per channel from 47,530 to 24,608 (4,238 pair sums plus three additions per track). Storing float32 signal and weight for those maps took 1.80 GB for the near band alone on a 256 × 256 patch. That scan slowed from 12 to 90 ms on an Apple M5.

A temporary Metal kernel kept just the sum of nights 4 and 5 in registers while both absolute shifts stayed unchanged across consecutive tracks (2,810 runs). Two runs on synthetic masked maps at 600 × 600 took 69–70 ms versus 77 ms for the live scan, summing the three band medians over 16 warmed alternating comparisons per run. Reordering alone gave no clear gain. No winning track changed and the largest absolute score difference was 4.8e-7 with the score floor lowered to −100. The prototypes were discarded. Real-sky thresholds, other cadences and full search time remain untested.

## Search status · 16 December 2026

- **Best evaluated detector** — `v17_tier1_v2` (preset `v17_tier1_v2_d12`). It passed Validation 4 and [Evaluation 3](evaluation.md) on eight tiles, recovering 2,832 of 4,800 against 2,556 for `v10_baseline`. Production still needs approval. Earlier failures remain recorded in the test logs.
- **Production 3-season field builder** — `v33_field` (`v22` blocked-strip streaming + `v27_three`) passed `validate_v33_field` (2 tiles: E1, X3) and `evaluate_v33_field` (3 E1 tiles; pooled 2,084 → 2,079 main and 1,981 → 1,972 near of 3,000 fakes, clean sky 0 → 1 on one tile and 0 → 0 on four). Promoted to production on 20 December 2026 via `search_des.py` (default `--mode auto` uses `v33_field` for multi-tile 3-season field runs, and per-tile `tile_builder` otherwise). Five-season fields remain untested on `v33_field`.
- **Faster runner** — `v17_fast` runs the same detector. It matched `v17_tier1_v2` exactly in [Validation 6](validation.md) on fresh E1 `t-02+04`, and in 8 rounds on used tiles in [speed.md](speed.md). It is not evaluated, and X1 and X2 are untested.
- **Next evaluation** — `v18` passed [Validation 5](validation.md) on five-season E1. Against v17 it recovered 456 vs 442 of 600 near objects and 446 vs 443 farther out. Three-season performance remains untested.
- **Planet X2 short stacks** — `x2_shortstack` passed its frozen [validation](validation.md#x2_shortstack-validation-1-f21701-t-04-02-and-t03-01-17-december-2026--passed) on fresh f217−01 sky (2014 VR, two tiles). It recovered 85% of fakes brighter than r 24–24.5, and 50% at about r 25.1. It then [failed evaluation 1](validation.md#x2_shortstack-evaluation-1-f19902-and-f18301-17-december-2026--failed) on fresh fields: f199−02 recovered 73% and 70% against 80% needed. f183−01 stopped on a band with a single exposure. A diagnosis found that the search recovered every fake the data allowed. The shortfall came from thin night coverage and frames about 0.6 mag shallower than the archive records implied. It is not eligible for production. [v2](tuning.md#x2_shortstack-v2-on-retired-tiles-17-december-2026--exploratory) builds each night's template from the other nights only. On retired tiles it handled f183−01 and found 1–2% more fakes, and it is not yet validated.
- **Follow-up** — E1 `t-05+02` and X3 `t-05+03` remain open. See [night searches](night-search.md) for rejected leads and the independent tests.

Use the uv-managed `.venv` for project scripts. The detector uses Metal on macOS. Local images and results under `data/` are outside Git.
