# Distant solar-system objects in DECam images

We combine nights of public images along possible orbits to look for objects 180–2000 AU from the Sun. **No object is confirmed.**

## Choose a task

| Task | Start here |
|---|---|
| Local work or permission questions | [Project rules](../AGENTS.md) and [live scripts](../scripts/README.md) |
| Check jobs, disk, frozen results and search progress | `python3 scripts/status.py` or add `--all` |
| Compare methods: fakes found, false alarms, run time | `python3 scripts/results.py`, from [results.csv](results.csv) |
| Explore a detector idea or optimize speed | [Experiment protocol](experiments.md), [tuning](tuning.md), [speed](speed.md) |
| Design a test or quote depth | [Fakes](fakes.md), [validation](validation.md), [evaluation](evaluation.md) |
| Select tiles or manage images | [Seasons](seasons.md), [image cache](data.md) |
| Follow up a detection | [Night searches](night-search.md) |
| Decide if something counts as a detection, or is ready to report | [Detection standard](detection-standard.md) |
| Check a link before sending it to the MPC | [MPC acceptance criteria](mpc-criteria.md) |
| Explore other data | [Observatories and archives](observatories.md), [survey comparisons](surveys.md), [Rubin feasibility](rubin.md), [HSC work stopped](hsc-deep-plan.md), [next DECam fields for Planet X2](hsc-deep-plan.md#next-decam-fields-to-search-for-planet-x2-16-december-2026) |
| Look for a dwarf planet in the far south | [Plan and results](south-dwarf-plan.md): west and 578 square degrees around the Milky Way searched on 25 December, no new body. The sparse fields [around RA 80°](south-dwarf-plan.md#fields-around-ra-80-rule-and-test) and [around the West](south-dwarf-plan.md#fields-around-the-west-rule-and-test) were searched on 26 December: no lead, and one unmatched body on three nights of 2014, confirmed on images but not found in other years. The NOIRLab catalogue [leaves out many moving bodies](south-dwarf-plan.md#the-catalogue-leaves-moving-bodies-out), which halves the reach near the Milky Way; the archive's masks mark many of them. A [pilot](south-dwarf-plan.md#pilot-measuring-the-masked-marks) that measured those marks on Modal found 70% of bright known asteroids instead of 41% in pictures since August 2014. [Linking them](south-dwarf-plan.md#linking-with-the-marks) would raise the share of simulated bodies found there from 14% to 23% without more false links; a full run on Modal has not started. Cross-season doublet seeding (`doublets.c`/`doublets.py`, complementary to `triples.c`) and 5+-night `pictures.py followup` are now live in `scripts/south/`: on `develop_a` (with marks) reach rose from 8.8% (catalogue alone, 200d) to 22.6% (6+) and 27.4% (5+), with 99.3% doublet-eligible recall, 0/20 six-night false links, and 0.61 s/sky; on scrambled 282 deg² `milky_way` it ran in ~125–130 s/sky with 0/2 six-night and 15–17 five-night false links. Live production runs (25 December): `west` gave 0 new leads (2 known links; 0/20 six-night and 1.00/sky five-night on scrambled skies); `milky_way_both` gave 93 five-night links (0 at 6+, 2 unbound, 91 unknown bound — 65 `triples` + 26 new `doublets.c`; 0/2 six-night and 65–72 five-night on scrambled skies), and all 91 unknown bound leads were checked on independent DECam chips with **0 confirmed** (80 had 0 matching nights, 10 had 1, and 1 lead — `:70` — had 2/7 nights, independently refuted as stationary background stars); sparse non-DES `east` (305.4 deg², 309 tiles, 764,002 cleaned detections) passed controls (`linked_of_enough` 98.4/98.2/100.0/98.3% at 40/60/90/130 AU, reach 24.4/33.0/36.2/35.6%, 1.1% mixed, 0/20 six-night and 0.85/sky five-night false links) and produced 1 uncatalogued classical-KBO **`READY TO REPORT`** discovery (`east:0`, `41.78 AU`, `e=0.012`, `q=41.28 AU`, `i=22.71°`, `V=22.06`, `H_V=5.85`, ~201–402 km; star-calibrated `g=22.43, r=21.82, i=21.41, z=21.33`, `g−r=+0.62`, `r−i=+0.40`, `i−z=+0.08`; **20/21** clean DECam exposures across **14 nights** `2015-06-06` to `2022-09-18`, 2,661 d arc, `χ²=49.59/34`, `p=0.041`, residuals `0.013″–0.329″`, only `c4d_170414_100451` z was a `1.6σ` non-detection; 0 matches in updated `skydex_1225` `14eec435`, live MPC `Distant.txt`, SkyBoT, and `itf.txt.gz`; `detection_standard.py` graded **`READY TO REPORT`** — 2 detection nights, 4 counting seasons `Jun 2015 / Apr 2017 / Aug 2021 / Aug 2022`, `0/2000` random places on all 3 hidden seasons, 6/6 MPC tracklet checks pass; sent to the MPC on 25 December as `EAST0001`, 16 positions on 12 nights, submission `2026-12-25T21:52:59.503_0000CS6g`, received but not reviewed; on [SkyDex](https://skydex.org/decam-archival-kbo-east0001) since the same day. Repeating the checks from the images gave the same grade; the 2015 test needs the glow of a star 5.4″ away removed, and H_V is 5.5–5.8 because the r magnitudes sit in that glow) |
| Reconstruct earlier work | [History](../PROGRESS.md), [archives](archive/), [rules audit](rules-audit.md) |

## Orbit of Makemake's moon · 31 December 2026

[An independent refit](makemake-moon.md) of published Hubble positions confirms the orbit posted on SkyDex on 25 December: 18.0432 days and one clear tilt. Crossings were possible from about 2010 to 2016 and not again until about 2174. No Hubble image was measured again. **Makemake probably did dim during them:** a [frozen test](makemake-moon-all-plan.md) of all public nights passed, with a dip of 0.84 ± 0.18 times the predicted size (4.6 times its error) and nothing significant with the moon behind. The three new nights alone reach 2.3, and their images are clean, so this is good evidence but not a certain detection. An audit found wrong distances for 19 Gaia points; corrected, the numbers are 0.85 ± 0.18 (4.6) and 2.5. The earlier single-night tests ([CFHT](makemake-moon-cfht-plan.md), [Palomar](makemake-moon-ptf-plan.md)) were inconclusive. No other public crossing night was found; Catalina (2009–13) and the Nordic Optical Telescope could not be checked.

## Brightness calibration · 23 December 2026

**The archive's brightness calibration of E1 is wrong.** Against DES DR2 stars its header zero points are about 0.2 mag too low in r, 0.4 too high in i and 0.7 too high in z, in 2014–2017. C1 is right to 0.1 mag, with a few exposures off by up to 0.7. C2 agrees to 0.06 on four exposures. S1, S2, C3 and X1–X3 are not measured yet.

**Planet X2 headers are wrong too.** In f209-01 (130 exposures of 2014 and 2016, two or three CCDs each) the VR header zero points are 0.30 mag too high in the median, and between 0.73 too low and 0.67 too high for single exposures. Two f208-01 exposures of 2024 agree with their headers to 0.08. Other years and fields are not measured yet.

**New maps no longer use those headers.** [zero_points.py](../scripts/decam_multi_season/maps/zero_points.py) measures every exposure from stars before a field or tile is built. The maps, the artificial objects and `confirm.py` all use the measured value.
- **DES fields** use DES DR2 stars. The run stops if an exposure has too few.
- **Planet X2 fields** use Pan-STARRS stars. A VR magnitude is the Pan-STARRS r magnitude: 25,833 star measurements show no colour term for g−r between 0.2 and 0.9, and redder stars are not used. Exposures with too few stars are left out, up to 5% of a field. One of 130 was: `c4d_140328_054046`, whose sky positions do not match the stars.

**Time:** the measurement takes 9 s for the largest Planet X2 field (437 exposures, three CCDs each), with the images already in memory. Three CCDs agree with all CCDs of an exposure to 0.008 mag (95% of 40 DES exposures). A star list takes 1 minute (Planet X2) or 3–6 minutes (DES) to download, once, and downloads while the field's images are fetched. The lists are kept in `data/common/zero_points/`.

**Effect, on one strip of real maps:** E1 is 0.2 mag less deep per night than its headers claim, and the same artificial objects drop from S/N 51 to 37. C1 hardly changes (S/N 32 to 33). One f209-01 strip is 0.45–0.58 mag less deep per night than its headers claim, and its artificial objects drop from S/N 93 to 65.

**Earlier E1 and f209-01 depths and recovery rates are too optimistic**, including those of E1 at 130–180 AU, and need a rerun. Other Planet X2 fields may have the same problem. Maps, results and cutouts saved before this change keep the old calibration and are still reused if present, so build these fields into a new folder.

## Southern link recovery

26 December 2026. Watched planes now use [`recovery.py`](../scripts/south/recovery.py) by default. The wide window uses 5–200 day triples and 20/45/80 day doublets. The residual pass expands to 2–330 and 25/80/80 days and skips previously searched windows when the night grid and time bounds are unchanged. Ecliptic-aligned cross-season and sparse starts, short-arc extension, ranking and local-density recovery follow. Use `area.links(parts, recover=False)` for the wide window alone. The timing eligibility estimate uses the longer windows.

The native doublet search streams seasons and counts all accepted quads even when its initial 1.5 million slots fill. Python retries with the required capacity. Against the previous kernel, quad rows and counters matched and states agreed within numerical tolerance on both windows of one `develop_a` sky and four slices of `mwsky0`. Skipping repeated windows retained the same 62 additional links on that development sky and three on `mwsky0`. Replaying the merged third stage from saved passes reproduced the benchmark's selected rows on all four planes.

On the 282 deg² `milky_way` catalogue with shifted nights and simulated bodies (stream 629508), the four planes together gave the following results after resolving overlaps. Clean counts are unique simulated bodies by available nights. A body with six available nights can count if a clean link uses five.

| Pass | Exactly five of 202 | Six or more of 378 | Mixed links | Background links at 5 / 6+ nights |
|---|---:|---:|---:|---:|
| Saved stage 3 | 150 | 351 | 44 | 42 / 0 |
| Reconsider competing fits only | 160 | 356 | 29 | 42 / 0 |
| Add long starts only | 163 | 361 | 45 | 42 / 0 |
| Both | 173 | 366 | 30 | 42 / 0 |

The extra pass took about 395 seconds including 45.18 million starts. It gained 39 clean bodies and lost one when an overlapping plane supplied a mixed five-night link with a lower fit residual. Reconsidering fits accounts for local crowding, the range of allowed orbits, brightness and orbital motion. New triplets start on locally sparse rows and may extend to any night. Both paths retain the final orbit, brightness and visibility checks. An additional trial refitting four-night subsets gained one body over reconsideration alone but reduced clean links of six or more nights from 351 to 347. It stays out.

These settings were developed on the same Milky Way simulation. On three fresh `develop_a` streams with marks (731904–731906), recovery rose from 1963 to 1969 of 1999 eligible simulated bodies, with eight gains and two losses. Exact-five recovery rose from 484 to 487 of 511. Mixed links fell from 93 to 88. Across three corresponding background-only shifts, both methods gave one five-night link and zero longer ones. The independent east and west background checks use 20 scrambled skies per field. The counts above are from injected simulations and their controls.

### Full-field controls and catalogue reruns

On 26 December the multi-pass search finished 20 scrambled skies in each field. The comparison uses the same scrambles as the earlier search. Rates count false links per whole field. Upper limits are one-sided 95% Poisson limits.

| Field | Earlier five-night links | Multi-pass five-night links | Five-night links per sky | Upper limit per sky | Six or more nights |
|---|---:|---:|---:|---:|---:|
| East | 17 | 20 | 1.00 | 1.45 | 0 |
| West | 20 | 29 | 1.45 | 1.98 | 0 |

For six or more nights the upper limit is 0.15 per search in each field. The five-night false-link rate increased in both fields. East took 4 h 21 min and west took 8 h 46 min, with other jobs sharing the Mac.

The same code then searched the real catalogues. East retained its one five-night link and west retained its six- and seven-night links. The 282 deg² Milky Way run returned 59 five-night links. Sixteen matched earlier row sets, 43 differed and one earlier row set was absent. Of the 59, 58 had bound fits. None reached the six-night threshold for this field. These counts describe unverified links. No new object was confirmed by these runs.

### Linker speed and parity

The speed changes were tested against the multi-pass search used for the full-field controls above. The seven paired cases covered two `develop_a` injections with marks and their blanks, Milky Way injection plane 0, west plane 0 from scramble 0, and east plane 2 from scramble 1. All 1,441 ordered link records and stage counts matched. Across the cases there were 1,364 clean recoveries, 71 mixed links and six five-night background links. None of the background links had six nights. The two field planes were chosen because they contained false links. The 40 whole-field controls preceded these speed changes.

| Search time in seconds | Multi-pass baseline | First speed trial | Final build |
|---|---:|---:|---:|
| West control plane | 471.8 | 341.9 | 295.4 |
| East control plane | 313.6 | 296.8 | 237.3 |
| Milky Way injection plane | 137.7 | 132.9 | 112.9 |
| Four development cases | 142.2 | 145.1 | 126.7 |
| Total | 1,065.3 | 916.7 | 772.2 |

These times exclude input construction and compilation. The baseline and first trial ran alongside the controls. The final build ran after the controls ended, so some of the change may reflect lighter load. Two of the four development cases took longer than baseline. In a separate CPU comparison, 1,223 endpoint pairs yielded the same 10,166,697 ordered starts with inverse distances and radial rates equal within numerical tolerance. Calling-thread time fell from 295.1 to 236.0 seconds. Sixteen doublet comparisons matched the rows, states and counters exactly, including a forced retry. On a five-million-quad fixture, duplicate removal alone went from 1.66–1.80 to 0.11–0.12 CPU seconds and from 1.42–1.43 to 0.68–0.69 GB peak process footprint.

The linker retains separate searches for long starts. On one blank development sky, five of 8,874 overlapping triplets had different starting orbit parameters. Suppressing them by row alone would lose those alternatives.

### Faster fresh searches and repeated selection

The same seven planes took 462.13 seconds with an empty fit cache, down from 772.24 seconds in the preceding build (1.67×). In separate processes, repeating the search with saved fits took 7.27 seconds (63.6× faster than a fresh search). The 10× target was reached only on repeats. Times include fit cache I/O and selection on already projected skies. They exclude catalogue preparation, compilation and merging across planes. Background load varied.

| Plane or group | Previous seconds | Fresh seconds | Reusing fits, seconds |
|---|---:|---:|---:|
| West control | 295.36 | 172.07 | 1.02 |
| East control | 237.33 | 160.31 | 0.84 |
| Milky Way injection | 112.90 | 52.24 | 1.35 |
| Four development cases | 126.65 | 77.52 | 4.05 |

All 1,441 ordered records, metadata and stage counts matched across the three builds or modes. The six five-night background links were unchanged. These comparisons reuse two selected field control planes. The full 40-sky false-link estimate still comes from the earlier run. West's peak sampled process footprint rose from 8.28 to 9.96 GB. The doublet search limits concurrency to four workers on planes with more than 700,000 rows.

The triple search bounds each coordinate using the observed telescope motion and skips empty blocks. On 599 endpoint pairs, 2,023,021 ordered starts agreed within the existing numerical tolerances and CPU time fell from 50.35 to 28.95 seconds. For dense short arcs, Metal predicts once per observation geometry and checks likely hits with the original distance calculation. All 1,007,082 accepted extensions matched exactly in the Milky Way comparison (33.92 to 4.70 seconds).

Use [`--reuse-fits`](../scripts/README.md#reusing-candidate-fits) from the first run onward to repeat selection, visibility and ranking. The seven cases used 15.3 MB for 42 checkpoints. New skies or generator changes require fresh fits. A change in claimed rows can trigger recomputation of later passes. Local timings, output digests and test logs are in `data/south_dwarf/overnight-20261226/fit-replay/`.

### Longer pass on Metal, 26 December 2026

Two full `milky_way_both bodies` runs compared the GPU multi-pass search immediately before and after tuning. Both used stream 30 and all eight planes. The longer pass took 515.3 → 412.0 seconds (20.0% less), including 226.3 → 176.8 seconds on plane 3. Wall time fell from 1,062.50 to 960.85 seconds and peak footprint from 11.25 to 10.08 GB. Each version ran once. The pre-change logs and controls are in `data/south_dwarf/longer-pass-20261226/`.

The residual search uses wider position cells, finer velocity bins and one Metal thread per triple endpoint pair. Doublets reserve room for growing output across distance slices and sort radial-speed slices in parallel. Matching limits are unchanged. Every stage count matched. The two control tables and JSON summaries were byte-identical, with 931 of 2,000 simulated bodies recovered and 40 of 968 links mixed. A separate comparison on cleaned plane 3 without injections reproduced all 2,674 candidate fits and 49 selected links exactly in 168.5 seconds versus 224.3.

### Follow-up trials outside the field runs

Two further ranking trials remain outside the field runs. On three fresh `develop_a` skies split across overlapping planes (832701–832703), using the within-plane score to break isolated ties gained two clean bodies and lost one. Mixed links fell from 93 to 92. The three matched background skies gave one five-night link with either method. Carrying short-arc alternatives into the final competition gained one clean body and lost one, and ten fewer clean links retained at least six nights.

An experimental supplement keeps existing links and tries long starts in denser regions. Two nights must each have repeated observations and at most 12 comparable sources nearby. The third allows up to 24. At least one night must exceed the ordinary local limit of five. On the saved four-plane Milky Way simulation, it gained 11 clean bodies with no losses, reaching 180/202 exact-five and 370/378 six-eligible (550/580 overall). It added one mixed link and no background links. None of the new rows overlapped the extra nights claimed by full orbits. The 111.6 million extra starts took 1,223 seconds with two low-priority workers while west ran. On three fresh `develop_a` streams with marks (832711–832713), the gain was one exact-five body (519 to 520 of 545), bringing clean recovery to 2011/2041. Mixed links stayed at 93. The three paired background skies yielded one five-night link and none longer with either method. This supplement remains separate from the field runs.

Three fresh simulations on Milky Way plane 0 (832721–832723) measured a smaller gain. Among bodies with at least five nights whose first row belonged to this plane, clean recovery rose from 294 to 295 of 320. Both methods recovered 53 of 65 exact-five bodies. The supplement added 166 seconds to the 332 seconds for the three injected skies and left nine mixed links unchanged. Neither method found any link on the three matched background skies. These counts cover one plane only. A separate trial allowing correlated magnitude errors within a filter gave no clean gain on the saved four-plane simulation or the three split `develop_a` skies.

On the denser Milky Way plane 2 (stream 832724), the same first-row rule gave 246 to 250 clean recoveries of 267. Exact-five rose from 76 to 79 of 93 and six-eligible from 170 to 171 of 174. The matched background sky yielded 19 five-night links and none longer with either method. Mixed links stayed at 24 on the injected sky. The supplement took another 615 seconds after the 961-second search. The complete test peaked at 9.29 GB while west ran. These single-plane checks do not establish the full-area false-link rate.

Tightening the supplement’s color-corrected magnitude range from 0.64 to 0.46 at the triplet stage kept the same 11 additional clean links on the four-plane replay and removed the one extra mixed link. That gave **550/580 clean**, 30 mixed and 42 five-night background links with none longer. The supplement fell from 111.6 to 61.0 million starts and from 1,223 to 802 seconds. On plane 2, both settings selected identical additional rows on the fresh injection and its matched blank. Supplement time fell from 615 to 399 seconds on the injection and from 591 to 363 seconds on the blank. The narrower range also kept identical additional rows on the paired `develop_a` and plane 0 trials (832726 and 832725). The east and west runs use the fixed multi-pass search without either experimental supplement.

## Precovery of the IRAS–AKARI Planet Nine candidate · 23 December 2026

**Nothing found.** We stacked 53 public DECam exposures (2013–2018) along every orbit through the two far-infrared positions of [Phan et al. 2025](https://arxiv.org/abs/2504.17288), 300–900 AU. The strongest peak scored 6.98 against a cutoff of 7.91. In 20 control searches the strongest peaks ran from 6.93 to 7.61. The [rules](precovery-iras-akari-plan.md) were written before the search, which was run once.

**Depth:** 50% at r = 24.65 and 95% at r = 24.32, from 600 artificial objects. The published [catalogue search](https://github.com/papexlabs/iras-akari-candidate-search) reaches 23.34 (50%). A body of 2.9 Earth radii at 700 AU would have been found (95%) down to an albedo of 0.05, and one of 1.4 Earth radii down to 0.21.

**Methane colours:** a second search assuming Neptune's colours also found nothing. Its strongest peak scored 7.27 against a cutoff of 8.14. Depth in r is 24.61 (50%) and 24.06 (95%).

**Limits:** solar and Neptune colours only, the December 2006 AKARI date only, and artificial objects were added to the filtered maps rather than to raw pixels. It says nothing about orbits that miss either position. Code: `scripts/precovery/`. Results stay local in `data/precovery/iras_akari/`.

## Two vanished AKARI sources as Planet Nine · 23 December 2026

[Chen et al. 2025](https://arxiv.org/abs/2506.12854) list two far-infrared sources, each seen twice within a day and gone six months later. For each we stack public DECam images to the end of 2018 along every bound orbit at 400–900 AU through its one position.

**J0250 (July 2007): nothing found.** Over 124 exposures the strongest peak scored 8.17 against a cutoff of 8.73, and the number of weaker peaks matches the controls. In 10 control searches the strongest peaks ran from 7.71 to 8.59. Depth is r = 24.58 (50%) and 24.23 (95%), from 600 artificial objects with solar colours. A body of 2.9 Earth radii at 700 AU would have been found (95%) down to an albedo of 0.05, and one of 1.4 Earth radii down to 0.23.

**J0301 (July 2006): not searched yet.** Its 109 exposures are mapped and its code is frozen, but no control has finished and no real search has run. What is left takes about 1 hour 40 minutes on the GPU, with `one_point_stack.py`: `controls j0301 10`, `cutoff j0301`, `fakes j0301 600`, then `real j0301` once.

**Two false starts, both caught before any real result was seen.** The [first plan](precovery-akari-single-plan.md) let one patch of leftover star light on one night make up to 78 peaks. The [second](precovery-akari-ten-exposures-plan.md) lost about 4% of bright artificial objects because refinement drifted onto unbound orbits. The [plan used](precovery-akari-bound-orbits-plan.md) fixes both and has fresh controls. After it was frozen, one crash fix was added for J0301: drift squares seen by fewer than 10 maps are skipped.

**Limits:** solar colours, artificial objects added to the filtered maps and not to raw pixels, and planets only between 400 and 900 AU. The AKARI sources may themselves be noise or transients.

## Subaru check of 2020 MK53 · 22 December 2026

**No convincing recovery on the predicted June 22, 2020 track.** We fit the stationary star's 2.291-hour variation on June 20 and 25 and removed the prediction before stacking the 91 June 22 visits. The centered template score fell from +11.80 to +3.82 and the PCA score from +0.99 to −2.63. In an exploratory subset of 39 visits with more than one seeing width of separation, corrected scores were +0.26 and −0.12. Adding an artificial r = 25.6 object on that track gave +11.40 and +9.26 in the subset. Scores use local scatter. This checks one track in archival data and cannot rule out MK53. Local scripts, measurements and reproduction instructions are in `work/mk53-stars/recovery/`.

**June 25 remains inconclusive.** A sinusoid fitted on June 20 and 22 worsened the June 25 star's scatter (0.64% to 0.70%). The original template and PCA scores of +1.69 and +2.71 changed to +1.75 and +2.57 after fitting both sources in each exposure. The 40 visits separated by more than one seeing width gave +2.14 and +0.57. Injecting an r = 26.3 source before fitting raised the 84-visit scores to +5.49 and +5.83. These are totals including the existing scene. Local HSCLA warps end at 13:32 UTC, with 36 later 90-second exposures in the catalog outside this test. See `work/mk53-stars/june25/`.

**June 25 archive follow-up.** HSCLA2020 returned 103 chips each for control visits 222230 and 222232 and zero records for the next 36 requested visits across all chips. The calibrated files also end at 222232. [NAOJ reports that SMOKA is suspended](https://www.adc.nao.ac.jp/E/index-e.htm). No late pixels were recovered. Adding the earlier 30-second exposure 222064 gave per-exposure star-subtracted scores of +1.74 and +2.58, essentially unchanged. See `work/mk53-stars/late/` for the visit list and checks.

## 2020 MK53 in June 2018 DECam S13 · 22 December 2026

**No convincing recovery.** All 30 VR visits, masks and weights are local. Relative stellar registration corrected large header errors, including 1,213 pixels in 753836. At the JPL W84 positions 26 visits passed the pixel cuts, scoring −0.29 overall. The strongest of 2,017 adequately covered exploratory tracks crossed bright stationary sources, and 14 of 40 displaced searches had maxima at least as high. At 108 usable offset positions, 23 artificial sources passed at approximate VR 25.6 and one at 26.3. The passband differs from Subaru r and the short arc leaves many possible paths untested. See `work/mk53-stars/decam/search/MK53-S13.md` for the methods, caveats and local rerun steps.

## Backlog · 21 December 2026

Work is on the 130–180 AU search first. Next: [match separate 2016 and 2017 searches](season-match-plan.md) (passed on E1, failed on C1 with E1's cutoff, passed there on new shuffles with [a cutoff for each field](#a-cutoff-for-each-field-new-shuffles-of-c1--22-december-2026); a new field next). Waiting:

- **180–2,000 AU, sixteen nights:** repeat the two-stage search on another DES field, then on larger maps. C2 is the best candidate, with 14 nights of 2016 on Drive over one patch.
- **Planet X2 fields:** split long nights into blocks of about an hour, since a night's exposures are combined without following the object's motion.

## A cutoff for each field, new shuffles of C1 · 22 December 2026

**Passed: 0.04 false alarms per square degree (upper 95% limit 0.27, allowed 0.5), with 1,794 of 3,240 fakes against 1,577 by 2016 alone.** [Rules and commands](season-match-plan.md#stage-3-a-cutoff-for-each-field), frozen in commit `a2e3016`. **Not yet shown on a new field:** the images and fakes are those of the failed test below, so only the noise is new.

- **Cutoffs from the first 10 shuffles:** 9.51 for pairs and 7.59 for 2016 peaks. The other 10 shuffles, 26.9 deg², gave no false pair and one false 2016 peak.
- **Real sky:** nothing passes. The 9.09 pair of the failed test is below the new cutoff.
- **C1 is noisier in 2017, not in 2016:** its 2017 shuffles have about twice as many peaks above 6 as E1's.
- **The run was interrupted:** matching stopped at a time limit before writing anything, and was run again with the same command and seed.
- **Starting from 2016 peaks only** finds 1,611 on C1 and 906 on E1 south at the same target, on shuffles already seen: hardly more than 2016 alone.

**Correction to every count of season matching.** The frozen reports counted a fake as found by 2016 alone within 2″ of its true path, but let pairs start from peaks up to 4″ away. That flattered matching. With 4″ for both:

| | 2016 alone, before → now | Matching, before → now | 50% depth now |
|---|---|---|---|
| E1 north | 922 → 1,011 | 1,113 → 1,143 | 25.16, 25.39 |
| E1 south | 786 → 878 | 949 → 974 | 25.12, 25.32 |
| C1, cutoffs of E1 | 1,478 → 1,577 | 1,802 → 1,821 | 24.70, 24.99 |
| C1, own cutoffs | 1,478 → 1,577 | 1,778 → 1,794 | 24.70, 24.97 |

Matching finds 11 to 15% more fakes than 2016 alone, not 20%. No verdict changes, and false alarm rates are not affected. [results.csv](results.csv) has the new counts; the sections below keep the frozen ones.

## Season matching on C1, frozen test · 22 December 2026

**Failed: 0.61 false alarms per square degree (upper 95% limit 0.89), and the limit was 0.5.** It found more fakes, 1,802 of 3,240 against 1,478 by 2016 alone, with fewer false alarms than its 5.8. [Rules and commands](season-match-plan.md#stage-2-c1-a-second-field), frozen in commit `e244956`. Not for live use.

| | 2016 alone at the live cutoff, 6.73 | Season matching |
|---|---|---|
| Fakes found of 3,240 | 1,478 | 1,802 (+335, −11) |
| 50% depth | 24.70 | 25.00 |
| False alarms in 53.7 deg² | 311 | 33: 30 pairs and 3 strong 2016 peaks |
| Seconds per tile, clean | 2.4 | 8.6 |

- **Why:** C1's false pairs score about 0.3 higher than E1's. At 9.0 there are 0.56 per square degree, against 0 in E1 south and 0.03 in E1 north. They lie in 25 different tiles, at most 2 in each, so this is not a few bad places. Why C1 is noisier was not examined.
- **Seen after the result, so not a test:** on the same shuffles 9.2 gives 0.13 false pairs per square degree and 9.4 gives 0.04, and with 7.4 for 2016 peaks they find 1,795 and 1,788 fakes. A cutoff set for each field on its own shuffles might work. It needs a new plan and fresh data.
- **Real sky:** one pair above 9.0 (9.09, tile `t+02-02`) and no 2016 peak of 7.4. The measured rate predicts about 1.6 false alarms in the field, so it is what noise gives. **No object is claimed.** It is unchecked: no crossmatch, cutouts or other nights.
- Results are local in `work/season-match/c1/`.

## Season matching on E1, frozen test · 22 December 2026

**Passed on the southern half: 949 of 1,464 fakes against 786 by 2016 alone, at 0.06 false alarms per square degree (upper 95% limit 0.22) instead of 4.7.** The limit was 0.5. [Rules and commands](season-match-plan.md#frozen-for-the-southern-half-22-december-2026), frozen in commit `aa91c08`. Not for live use before stage 2, a test on another field.

An object is found by a pair with a joint score of 9.0 or more, or a 2016 peak of 7.4 or more.

| | North, used for tuning | South, the test |
|---|---|---|
| Fakes found | 1,113 of 1,776 | **949 of 1,464** |
| 2016 alone at the live cutoff, 6.768 | 922 | 786 |
| Gained, lost | 195, 4 | 166, 3 |
| 50% depth, against 2016 alone | 25.39, 25.10 | 25.33, 25.06 |
| False pairs | 2 in 60.4 deg² | 0 in 47.0 deg² |
| False 2016 peaks | 0 in 7.5 deg² | 3 in 47.0 deg² |

- **Starting from both years helps:** pairs find 907 southern fakes, and 798 when only 2016 peaks are followed.
- **Objects that left the field:** 238 southern fakes have fewer than 5 nights in 2017. 35 of them were found, by the 2016 peaks.
- **8.8 would have been too low:** it gave 10 false pairs in the south, against 0 at 9.0.
- **Real sky:** no pair of 9.0 and no 2016 peak of 7.4 in either half. **No object is claimed.**
- **Limits:** shuffles do not reproduce every artifact, the shuffles reuse the same start peaks, and both halves share nights. The 7.4 was first chosen on other shuffles of southern tiles.
- **Unexplained:** about 6 false pairs per square degree at 8.25, where the [noise check](#season-matching-noise-on-real-2017-pixels--22-december-2026) gave 0.04 at 8.24.
- **Run time:** 3 minutes to match the south with 40 shuffles, after searching each year. Results are local in `work/season-match/` (`south.json`, `north_40.json`).

## Weaker peaks and finer tracks for season matching · 22 December 2026

**Stopped by choice: too slow for now. Season matching keeps the live 3″ tracks.** Whether finer tracks give more matched pairs was not measured.

- **Why faint peaks are missing:** the live distance penalties are 0.7 to 1.1 at 130–180 AU and the 5.5 floor applies after them, so the real floor is about 6.4. Removing the penalty and lowering the floor recovered almost nothing. The spacing of the tracks matters more.
- **Trial:** four northern E1 tiles, 48 new fakes each, r 24.3–25.9, 2016 alone, without the penalty, at about equal noise (10 shuffled peaks per tile).

| Tracks (`NearDES`) | Fakes found of 192 | Seconds per search |
|---|---|---|
| 3″ (live) | 117 | 2.4 |
| `spacing=2, cell=2` | 128 | 3.9 |
| `spacing=1.5, cell=1.5, radius=2.5` | 135 | 6.8 |

- **2017:** 1.5″ went over the 16 GB limit. 2″ took 7.1 s per search instead of 3.0.
- **To try again:** pass `cfg` and `detector` to `run_orders`. Set `seed_thr=4` with this many tracks, or the scan refuses its floor. Local scripts and results are in `work/season-match/` (`weak*`, `grid_*`, `e1_fine/`).

## Searching 2017 alone · 22 December 2026

**The 130–180 AU search works on 2017 as its own season and is about as deep as 2016.** 26 tiles of E1 (rows +00 and +01), one shuffle and 24 fakes per tile. The fakes differ between the years. Local scripts and results are in `work/season-match/` (`search_2017.py`, `fixed/`).

| | 2016 | 2017, repaired images | 2017, as first downloaded |
|---|---|---|---|
| Shuffle peaks ≥5.5 per square degree | 2,789 | 3,929 | 6,848 |
| Cutoff at 5 false alarms per square degree | 6.87 | 6.83 | 7.03 |
| Fakes found at that cutoff, of 624 | 446 | 429 | 362 |

- **Two copies in the archive.** Every 2017 exposure is listed twice, as `v1`/`vx` and as `ls9`/`ls10` (Legacy Survey). The `ls` images have no `MAGZERO`, and the map builder leaves such CCDs out. The download list mixed the copies: 1,898 of 3,840 CCDs were left out, and 926 had a mask from the other copy. `field_strips.Layer` now prints how many CCDs it leaves out.
- **Repair:** `calibrate_2017.py` measures every zero point from stars shared with 2016. CCDs of one exposure agree to 0.004 mag. The archive's own values differ from these by up to 0.5 mag. `repair_2017.py` writes calibrated copies and fetched the 926 masks.
- **Keep all sixteen nights in one layer.** Two layers of eight gave 1.9 times the noise peaks on the unrepaired images, because each reference image is a median of its own nights. On 2016, one layer or two made almost no difference to the signal of bright fakes.
- **2017 needs 2.2 times the tracks of 2016** and maps of 1,890 × 1,530 arcsec in half-size.

## Season matching noise on real 2017 pixels · 22 December 2026

**Passed: 0.04 false pairs per square degree at a joint score of 8.24 (95% 0.001–0.11), against 5 for 2016 alone.** The limit was 0.5. This covers matches that start from a 2016 peak, at four places in E1.

[Plan and frozen settings](season-match-plan.md#noise-check-on-real-2017-pixels-no-downloads). 200,000 peaks with scores from real E1 shuffles were followed into real 2017 maps, and again into Gaussian noise with the same gaps and depths. Rates are per square degree, after the brightness checks. Results are local in `work/season-match/pixels.json`.

| Joint score | Real pixels, count | Rate (95%) | Gaussian, count | Rate |
|---|---|---|---|---|
| 7.0 | 6,583 | 79 (57–99) | 4,944 | 59 |
| 7.5 | 553 | 6.6 (4.5–8.9) | 358 | 4.3 |
| 8.0 | 18 | 0.22 (0.10–0.36) | 9 | 0.11 |
| **8.24** | **3** | **0.04 (0.001–0.11)** | 3 | 0.04 |
| 8.5 | 0 | below 0.03 | 0 | below 0.03 |

- **Real noise is about 1.3 to 1.5 times the Gaussian rate** where the counts are large (7.0 and 7.5).
- **Objects:** at 8.24 the match found 2,385 of 4,000 fakes on real pixels and 2,402 on Gaussian noise. 2016 alone found 2,382 of the same fakes. These fakes never leave the field. In stage 0, 12% did.
- **The brightness checks made almost no difference:** 6,585 pairs above 7.0 without them, 6,583 with them.
- **Limits:** the 200,000 placements reuse the pixels of four places, so the intervals are approximate. The 2016 side was simulated, and matches that start from 2017 were not tested.

## Season matching simulation · 22 December 2026

**Passed: 0.18 mag deeper than searching 2016 alone (95% 0.16–0.20), at 5 false alarms per square degree.** The limit was 0.10, with the lower end above 0.05. This is Gaussian noise, so real images should gain less.

[Plan and frozen settings](season-match-plan.md). 4,000 simulated objects at 130–180 AU, r 24.6–26.6, with 6 square degrees of noise peaks for the cutoffs. Results are local in `work/season-match/stage_0.json`.

| Search | Cutoff | Objects found | Gained, lost against 2016 alone | Gain in 50% depth |
|---|---|---|---|---|
| 2016 alone | 6.77 | 2,421 | | |
| **Match, from a peak in either season** | 7.64 | 2,516 | +385, −290 | **0.18 (0.16–0.20)** |
| Match, from 2016 peaks only | 7.56 | 2,416 | +285, −290 | 0.13 (0.11–0.15) |
| Match, peaks needed in both seasons | 6.84 | 2,313 | +227, −335 | 0.07 (0.05–0.09) |

**Only 4% more objects in total.** 476 of the 4,000 (12%) left the E1 tiles by 2017, so matching cannot find them however bright they are. Keeping the 2016-only search beside the match, with a shared false alarm rate, should recover most of the bright ones. This was not tested.

## Dual-input CNN at 130–180 AU · 22 December 2026

**No clear benefit from combining both views.** At matched faint retention the dual CNN kept more strong recoveries than the original CNN and fewer than the peak-normalized CNN. The noise rejection differences were uncertain. The live search and follow-up rules remain unchanged.

[Plan](near-dual-plan.md) and [commands](../scripts/README.md#dual-input-cnn). For each of three seeds, the retrained original and peak-normalized models reproduced the previous weights and C2 cutoffs exactly. The dual CNN received both signal channels and a single relative weight channel. The test used 2,816 new injections across 22 E1 tiles in rows −02 and −03, separate from the earlier CNN test rows but in the same season. It yielded 1,822 strong recoveries (score ≥7), 263 faint recoveries (5.5 to below 7) and 8,804 faint shuffled detections.

Mean over seeds 80422, 80423 and 80424. The ranking columns use the point keeping 250 of 263 faint E1 recoveries for each model. The last two columns use each model's 95% C2 calibration threshold.

| CNN | Strong kept at equal faint retention | Faint shuffles rejected at equal faint retention | Faint kept with C2 threshold | Mean recovered at matched false-alarm budget |
|---|---:|---:|---:|---:|
| Original | 94.86% | 33.60% | 95.31% | 1,717 |
| Peak-normalized | 99.84% | 27.95% | 91.13% | 1,786 |
| Dual | 98.59% | 30.86% | 91.89% | 1,767 |

At 250 faint recoveries, dual minus original and dual minus normalized changed strong retention by +3.73 and −1.24 percentage points. Paired 95% intervals over 2,000 tile resamples were +1.78 to +5.87 and −1.90 to −0.64. For noise rejection both intervals included zero. At 261 faint recoveries, the dual model rejected 4.24% of shuffles versus 10.14% original and 5.81% normalized. These ranking points use E1 labels and are descriptive only.

At the 99% C2 target, mean recoveries at the same false-alarm budget were 1,782.3 original, 1,789 normalized and 1,785 dual. The detector alone recovered 1,788. Only seven peaks fit the five per square degree budget over 1.5489 square degrees of shuffles, so these counts establish no depth gain. Local results and weights are in `work/near-cnn/dual-models/`. The local `work/near-cnn/dual-summary.py` checks counts against predictions and recomputes the matched ranking point within each resample.

## Peak normalization for the near DES CNN · 22 December 2026

**Peak scaling consistently preserved more strong injections. Faint rankings did not consistently improve.** Keep the CNN experimental. The detector and independent follow-up are unchanged.

[Plan](near-peak-plan.md) and [commands](../scripts/README.md#peak-normalization). The scaled input brings the central stack peak to 6 before clipping and rescales all 16 nights by the same factor. Tested three paired training seeds with identical C1/C3 training and C2 calibration samples. The original seed reproduced the earlier unscaled CNN weights and thresholds exactly. The test used 2,816 new injections on 22 E1 tiles in rows +02 and +03, separate from the original pilot but using the same season.

With thresholds set to retain 95% of C2 recoveries scoring 5.5 to below 7, the first pair (seed 80422) gave these E1 counts. Intervals resample the 22 tiles in pairs 2,000 times with thresholds fixed.

| Measure | Original | Scaled | Change in percentage points (95% interval) |
|---|---:|---:|---:|
| Kept at scores ≥7 | 1,800/1,919 | 1,901/1,919 | +5.26 (+4.18 to +6.28) |
| Kept at scores 5.5 to <7 | 203/213 | 186/213 | −7.98 (−11.98 to −3.91) |
| Shuffled detections rejected at 5.5 to <7 | 2,443/8,584 | 4,343/8,584 | +22.13 (+20.64 to +23.67) |

The other paired runs gained 13 and 98 strong recoveries and changed faint recoveries by −14 and +1. At exactly 203 faint recoveries in a descriptive E1 ranking comparison, scaling changed shuffled rejection by −1.5, −0.4 and +4.6 points. At 211 recoveries the original ranking rejected more shuffles for all three seeds.

At the empirical five per square degree budget, scaling changed the all-score counts from 1,809 to 1,881, 1,899 to 1,920 and 1,830 to 1,902 at the 95% target. At the 99% target the changes were −20, +1 and −12. The unfiltered detector recovered 1,883. Only seven control peaks fit the budget in 1.5596 square degrees of shuffles, so this does not establish a depth gain. Full results and weights are local in `work/near-cnn/peak-models/`.

## CNN verification pilot at 130–180 AU · 22 December 2026

**Use the CNN for experimental ranking only.** It improved both retention and noise rejection on lower-scoring E1 peaks, but applying it to every score lost objects. The live search and independent-night confirmation are unchanged.

[Plan](near-cnn-plan.md) and [commands](../scripts/README.md#local-cnn-experiment-at-130180-au). Injected 6,656 objects across 52 tiles in four fields. The models trained on 415 recoveries and 5,261 shuffled detections in C1 and C3, with equal class weight within score bins. C2 supplied 161 recoveries for threshold selection. E1 was held out for this experiment. The primary comparison uses detector scores from 5.5 to below 7. Most E1 controls (4,115 of 4,971) scored below 6. Shuffles are a noise proxy. Unidentified sky peaks supplied no labels.

| Filter | E1 injections kept of 142 | E1 shuffles rejected of 4,971 | Recovered of 1,664 at matched false-alarm budget, all scores |
|---|---:|---:|---:|
| Detector alone | 142 | 0 | 1,120 |
| Current three checks | 127 (89.4%) | 1,184 (23.8%) | 1,094 |
| Also reject one-night warnings | 81 (57.0%) | 3,042 (61.2%) | 1,032 |
| Logistic regression, 95% C2 target | 127 (89.4%) | 2,160 (43.5%) | 1,109 |
| CNN, 95% | 135 (95.1%) | 1,683 (33.9%) | 1,061 |
| CNN with physical features, 95% | 129 (90.8%) | 2,095 (42.1%) | 1,093 |
| Logistic regression, 99% | 142 (100%) | 279 (5.6%) | 1,119 |
| CNN, 99% | 141 (99.3%) | 374 (7.5%) | 1,107 |
| CNN with physical features, 99% | 142 (100%) | 132 (2.7%) | 1,120 |

At the 95% C2 target the CNN gained 5.6 percentage points of retention and 10.0 points of rejection over the three checks. Paired 95% intervals over 2,000 resamples of the 13 E1 tiles were +1.4 to +11.1 and +5.1 to +14.4 points respectively, conditional on these models and thresholds. Comparing the rankings retrospectively at exactly 135 retained, the physical score, CNN and combined model rejected 30.2%, 34.6% and 36.8% of shuffles. At 141 retained they rejected 13.3%, 7.9% and 16.7%. These comparisons do not set new thresholds.

**Why the all-score result differs.** At five false alarms per square degree, 0.9567 square degrees of shuffles allow only four peaks. The CNN at the 95% target lowered the cutoff from 7.083 to 6.960, gaining 22 injections and losing 81 above the old cutoff, outside its training range. This small test establishes no depth gain. A fresh experiment could rank only the weaker peaks and preserve stronger detections for independent checks.

Local results, per-bin rates, weights and inspection rankings for the 61 C-field peaks are in `work/near-cnn/results.md` and `work/near-cnn/model/`. No candidate was confirmed or discarded by these scores.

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

**The five peaks short of 2016 images, in 2015 and 2017 (22 December): one more refuted, none confirmed.** First look with the chips Drive holds, same test
with each peak's own 2016 brightness for the fakes (`work/near-field/check/test_five.py`, fixed before scoring):

| Tile | Nights with data | Score | Fakes reaching 4 | Blanks as high | Fakes as low | Verdict |
|---|---|---|---|---|---|---|
| `t+03+02` | 10 | 3.10 | 83% | 57% | 1.3% | refuted, below 3.23 |
| `t-03+05` | 9 | 4.19 | 92% | 6.6% | 11% | inconclusive, open |
| `t+03-04` | 8 | 2.24 | 69% | 94% | 0.8% | inconclusive, very probably noise |
| `t+05-01` | 4 at most | not scored | 39% | | | too few images |
| `t+02-05` | 0 | not scored | | | | none on Drive |

So 10 of the 15 peaks were refuted after this look.

**Second look with the archive's 2015 and 2017 chips (22 December): three more refuted, none confirmed.** 4.48 GB fetched through Modal
(`fetch_five.py`). Two N19 images of 1 August 2015 failed their checksum twice and were left out. Same rules, calibrated before scoring:

| Tile | Nights with data | Score | Confirm above | Refute below | Fakes reaching 4 | Blanks as high | Fakes as low | Verdict |
|---|---|---|---|---|---|---|---|---|
| `t-03+05` | 24 | 3.72 | 5.37 | 3.53 | 96% | 22% | 2.3% | inconclusive, probably noise |
| `t+05-01` | 35 | 3.44 | 5.33 | 4.44 | 99.7% | 46% | 0.2% | refuted |
| `t+02-05` | 43 | 3.14 | 5.45 | 3.24 | 89% | 80% | 1.5% | refuted |
| `t+03-04` | 34 | 3.39 | 5.40 | 4.94 | 99.8% | 43% | 0% | refuted |

So 13 of the 15 peaks were refuted after this look. `t-03+05` fell from 4.19 to 3.72 as its nights went from 9 to 24.

**Third and last look at `t-03+05`, 2017, 2019 and 2021 together (22 December): refuted.** 82 nights, 500,000 orbits, each fake on one orbit through
all three years (`test_final.py`, `score_tracks.c`; limits set on blanks and fakes before scoring). It scored 5.47. All fakes score at least 4, and 98.3% score above
the refutation limit, 7.57. The highest of 3,000 blanks is 6.18, and 0.9% score as high as the peak. That gave 14 of the 15 peaks refuted; [replaced below](#c1-c2-and-c3-at-130180-au--22-december-2026) by tests with every allowed orbit.

## C1, C2 and C3 at 130–180 AU · 22 December 2026

Same search as E1, on the 16 sharpest 2016 nights of each field (`DES_FIELD=c1 work/near-field/field.py`). 135 tiles per field, 24 fakes in each of 35 tiles.
Nothing here is verified. Noise alone gives about 13 peaks per field.

| Field | Cutoff | Peaks above | Interior fakes r < 24 found | Interior 50% depth |
|---|---|---|---|---|
| C1 | 6.73 | 18 in 14 tiles | 215 of 217 | 24.77 |
| C2 | 6.83 | 18 in 15 tiles | 207 of 210 | 24.90 |
| C3 (`all_images_40`) | 6.67 | 25 in 16 tiles | 181 of 193 | 24.97 |
| E1, for comparison | 6.77 | 16 | 97% | 25.29 |

Tile `t+06+00` has 5, 3 and 5 of these peaks, mostly on 5–8 nights, so it is probably an artifact at that place on the camera.

**First verifier stage, on the search's own images: 35 of the 61 peaks pass.** `work/near-field/verify_peaks.py` applies the stamp flags of `verify/triage.py`
(edge or mask, dipole, shape). 10 of 18 pass in C1, 9 of 18 in C2 and 16 of 25 in C3. The same flags reject 4 of 92 recovered fakes that score like the peaks. Its "steady" flag would
reject 30 of the 92 and is not used. No known object of SkyBoT lies within 200 arcsec of a peak. Passing is no evidence for an object, since noise peaks pass too.

**Second stage, C1 `t-01+02` in 2015 and 2017: refuted.** `DES_FIELD=c1 work/near-field/stage_two.py paths|maps|calibrate|open TILE`, by the rules of `check/test_rest.py`.
14 nights, limits set before scoring: confirm above 5.42, refute below 4.37, 98.5% of fakes reach 4. It scored 3.70; 62% of blanks score as high and 1.0% of fakes as low.

**The E1 year tests missed some orbits.** Their path sampler (`check/years_paths.py`) changed distance without the matching change of drift, so it hardly moved in distance. On C1 `t-01+02` it gave
165.7-167.4 AU where 164.3-167.6 AU is allowed, and missed roughly 15-20% of the orbits. `stage_two.py` moves both together and agrees with a direct scan over distance.
The other-year tests were redone with wider paths, below. The nine peaks refuted on other 2016 nights (`check/test_rest.py`) used the same sampler. Position depends much less on drift there; they have not been rechecked.

**The other-year tests redone with every allowed orbit (22 December): four refuted, two inconclusive, none confirmed.** These replace the other-year verdicts above.
`check/wide/paths.py` moves distance and drift together, and `scan.py` checks its range one distance at a time. `test.py` draws from both. Same images, fake brightness
and rules, with limits set on 3,000 blanks and 600 fakes and frozen before scoring. The images are not fresh: every peak had been scored on them before with the narrower orbits.

| Tile | AU allowed | Nights | Score | Confirm above | Refute below | Fakes reaching 4 | Blanks as high | Fakes as low | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `t+00-01` | 176.2–176.8 | 17 | 2.297 | 5.63 | 2.955 | 86% | 90.8% | 0.2% | refuted |
| `t+03+02` | 165.7–167.1 | 11 | 3.249 | 5.93 | 3.145 | 85% | 57.9% | 2.3% | inconclusive |
| `t+03-04` | 139.6–141.5 | 34 | 4.342 | 5.24 | 4.501 | 99% | 7.3% | 1.3% | refuted |
| `t+05-01` | 169.6–177.2 | 35 | 3.539 | 6.39 | 4.661 | 100% | 71.9% | 0.0% | refuted |
| `t+02-05` | 151.6–155.9 | 43 | 3.576 | 5.64 | 3.578 | 94% | 74.9% | 1.7% | refuted |
| `t-03+05` | 159.9–165.4 | 82 | 5.100 | 6.29 | 4.647 | 100% | 5.7% | 2.8% | inconclusive |

So 13 of the 15 E1 peaks are refuted. `t+02-05` is refuted by only 0.003, so treat it as borderline. The two open peaks look like the blanks and are not leads:
- `t+03+02` has 11 nights, too few to tell a faint object from noise. It was refuted before at 3.10 against 3.23.
- `t-03+05` was refuted before at 5.47 against 7.57. Its corrected orbits spread over about 2,500 px by 2021, where up to 20% leave the images. Fakes now score from 4.65 upwards, so the test
  separates less well. On its best orbit it stacks to 3.1, −0.8 and 4.6 in 2017, 2019 and 2021, where its 2016 brightness predicts 7.4, 4.5 and 13.3.

**C3 needs a looser flux check.** Its nights differ in filters and span up to 4.8 hours, while E1 nights take the same set within 0.2. The single-season check
rejects tracks whose nightly flux varies more than about 25%, and lost bright fakes: 166 of 193 found. With `V17Config.flux_spread` at 0.4 (`FLUX_SPREAD=0.4`),
181 of the same 193 are found, at the same cutoff. Using only one hour of each C3 night was worse: cutoff 7.25 and depth 24.86, so it was dropped.
C1 has nights of a single exposure that miss some edge tiles. `strip_tiles` now treats such a night as empty there.

**Rebuilding the 136 maps takes 67 s instead of 86 s**, with every value identical. CCD footprints are now kept in `data/common/footprints` (`field_strips.footprints`),
which saves about 16 s at the start of any run that lays out the sixteen E1 nights. A third map worker did not help.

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
