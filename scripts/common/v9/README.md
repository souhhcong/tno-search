# Strict V9 image search (historical)

Use [current instructions](../../../AGENTS.md) for new work. The scripts named below, other than `code/`, are [archived](../../attic/README.md#single-season-searches); their commands work in a checkout of `334d73c`.

This is an experimental path. Keep the validated survey search and its frozen results for comparisons. Run commands from the project root with the existing project environment.

## V9.1 accuracy update

New V9 searches use the revised advisory ranker in model.json. The original model remains available as baseline.json. The discovery score, fitted log distance, proximity to the escape boundary and flux consistency drive the revised logistic model. The cutoff is the first percentile of detected training tracks. The wider priority list trades extra review work for fewer missed movers. It is not an estimate of the probability that a peak is real. The injection distribution and distance grid influence this model. The independent-season rank remains a separate diagnostic.

The motion record in ranked.json and review.json contains a joint position, drift and inverse-distance estimate. It uses the local sky projection, a limited displacement from the original fit, and distance-dependent speed constraints. Unstable fits and sparse coverage fall back to the original astrometry. The search statistic and detection list do not change. Use motion to predict future positions, never as an observed position for an MPC report.

On 360 fresh simulated movers in S1 and S2, the existing search matched 177 tracks. The original model prioritized 155 of those, and V9.1 prioritized 171 (96.6%). Median in-window RMS fell from 0.243″ to 0.131″. Median RMS at six test dates 30, 36 and 42 days on either side of the reference epoch fell from 0.791″ to 0.353″. These are predictions against simulated truth. Of the 177 extrapolations, 135 improved, 39 worsened and 3 tied. S1 near-cut AUC rose from 0.873 to 0.916, while fresh S2 fell from 0.884 to 0.852. No negative control reached priority in these runs, but the controls are already below the detection cutoff. This test cannot establish a false-alarm reduction on real detections.

Two of the seven remaining E1 peaks now reach priority. Neither shows convincing follow-up signal. Across all seven the strongest equal-weight capped score on the other 2016 nights was 2.10. None is confirmed. [E1 recheck](../../../data/decam_single_season/v9/accuracy/review.json) · [S1](../../../data/decam_single_season/v9/accuracy/s1.json) · [Fresh S2](../../../data/decam_single_season/v9/accuracy/s2_fresh.json)

### Adjacent seasons

The optional link search profiles the reference position and inverse distance for nearby velocities within 50″ per year of the fitted drift. Trials must stay within the speed limit and 0.8″ linearized RMS of the discovery track. It requires at least five usable nights including two on each side of discovery. It tests both signs, caps nightly signal-to-noise at four, then requires a combined score of 6.5 and at least four after dropping the strongest night. The first two entries of q are east and north offsets in arcseconds from the map center. Next come two local drift components in arcseconds per day and inverse distance in inverse AU. Treat accepted links as leads. Multiple trials, correlated images and the simplified motion model limit interpretation.

For 144 matched injections across two neighboring E1 tiles, 135 had adequate coverage on some trial. Of the 115 eligible at the original fixed prediction, 5 passed there and 89 passed after searching. Of the 89 links, 88 were within 2″ RMS of the injected trajectory across the other seasons. The remaining one missed by 2.08″. There were no passing inverted-image matches or links on the corresponding injection-free images. This is a retrospective simulation test on real survey backgrounds. It does not demonstrate recovery of a real TNO.

After the benchmark and season preparation below, use the following to reproduce the comparison. Skip single-box runs that already exist. The S2 independent_demo run is the previous comparison sample.

```sh
.venv/bin/python -B scripts/decam_single_season/v9_search.py s1 accuracy_s1_20270121 --seed 20270121
.venv/bin/python -B scripts/decam_single_season/v9_search.py s1 accuracy_s1_20270122 --seed 20270122
.venv/bin/python -B scripts/decam_single_season/v9_search.py s1 accuracy_s1_0
.venv/bin/python -B scripts/decam_single_season/v9_search.py s2 independent_demo --seed 20270109
.venv/bin/python -B scripts/decam_single_season/v9_search.py s2 accuracy_check_s2 --seed 20270123
.venv/bin/python -B scripts/attic/v9_accuracy.py
.venv/bin/python -B scripts/attic/v9_link_test.py
```

To search a paired run, first use scripts/decam_single_season/v9_rank.py rank on its seed directory, then pass the same directory to scripts/decam_single_season/v9_link.py. The result is links.json. A seed other than zero contains simulated objects. The paired benchmark selects one correct discovery track per recovered injection using truth before testing the adjacent seasons. The operational command searches every review entry without looking at truth.

### Real E1 cross-season run

Run on 12 December 2026 for the seven frozen E1 candidates. None linked and nothing was submitted.

- 2015 and 2017, all seven candidates, seven or eight usable nights each. Best scores were 2.87 to 4.06 against the 6.5 cutoff. The same search on inverted images gave 3.30 to 4.28, so the scores match noise.
- 2014 and 2018, the three high-priority candidates, eight to eleven usable nights. With no accepted link the check used the original discovery trajectory. Scores were -0.55, +0.55 and -1.00.
- Cutouts show no repeating point source. Several of the strongest nights are star halos, scattered light or subtraction residuals.
- Depth was adequate. A source at the 2016 discovery flux would score about 7 to 11 on the correct 2015 and 2017 trajectory. Discovery fluxes are biased high, so this is optimistic.
- This lowers confidence in the candidates without excluding them. The search linked 88 of 135 eligible simulated movers correctly. The 2014 and 2018 result is weak evidence, because only 5 of 115 simulated movers passed on an unrefined trajectory.

The final run used `.venv/bin/python -B scripts/decam_single_season/cross_season.py` on a complete cache. Repeating it reused every map and gave identical outputs. The archive refuses more than eight connections per server across three servers. That run used 22 workers. Later requests often landed on one server and failed, so cross_archive.py now uses 8. Direct downloads from Europe ran at 1 to 2 MB/s. A Phoenix VPN exit peaked at 39 MB/s and settled near 7 MB/s.

[Report](../../../data/decam_single_season/cross_season/REPORT.md) · [Results](../../../data/decam_single_season/cross_season/results.json)

## Run a search

```sh
.venv/bin/python -B scripts/decam_single_season/v9_search.py e1 my_e1
.venv/bin/python -B scripts/decam_single_season/v9_search.py c2 my_c2_test --seed 20270120
.venv/bin/python -B scripts/common/field_search.py e1 --v9 --plan
.venv/bin/python -B scripts/common/field_search.py e1 --v9 --limit 1
```

The first two commands use cached single boxes and require unused run names. A positive seed adds 120 simulated movers to the native images. The field command uses the wider V9 motion margin to select CCDs and shares the public image cache. It can download missing CCDs. A cached single box may have less coverage at the edge. V9 field results have a separate output directory under data/decam_single_season/v9/fields. To resume, use the same model and settings.

For a single box, open data/decam_single_season/v9/strict/RUN/seed_SEED/. For a field, open data/decam_single_season/v9/fields/e1/tiles/TILE/seed_0/. Tiles without detections can omit the review files.

- The candidates file retains both signs, per-box thresholds and fitted motion. Astrometry here is a search estimate.
- ranked.json records all above-threshold positive peaks, including image rejections. Its index points into the candidates array. review.json excludes extended residuals. Neither file confirms an object.
- The classifier gives a relative rank. Priority selects a smaller group for inspection. Keep lower-ranked entries available. The output is not a calibrated probability. Truth indices exist only in injected experiments and never enter the features.
- Where compatible independent-season maps have been prepared, season_rank adds the extrapolated signal, fraction of positive nights and support after dropping the strongest night. Fewer than three valid nights leaves it absent. Do not treat missing data as negative evidence.

## Tests and training

```sh
.venv/bin/python -B -m unittest discover -s scripts
.venv/bin/python -B scripts/decam_single_season/v9_search.py benchmark
.venv/bin/python -B scripts/attic/v9_seasons.py
.venv/bin/python -B scripts/attic/v9_replay.py
.venv/bin/python -B scripts/decam_single_season/v9_rank.py train
.venv/bin/python -B scripts/attic/v9_summary.py
```

The experiment uses local V9 speed maps, the original E1 field cache and the 2015 and 2017 E1 CCDs cached during Candidate A verification. The benchmark reuses completed runs. Use a fresh output root for a new protocol. The original training command writes the baseline model and validation report under data/decam_single_season/v9/strict. The V9.1 comparison instead writes data/decam_single_season/v9/accuracy/model.json and field reports. Pass --model to use a different file. The summary also replays rankings on the original 23 flagged E1 tiles, with their original maps. That replay isolates search changes and cannot test a new native-pixel mask or estimate the full-field detection rate.

V9 limits the magnitude of transverse drift to the distance-dependent solar escape approximation at every grid and refinement step. This is a necessary screening condition under the model. It does not fit a full orbit. The CCD mask looks for high-contrast compact impulses narrower than the seeing profile, including split-pixel strikes. A second screen measures broad signal 3.2 arcseconds around each predicted center, allowing missing coverage. Review both screens against real pixels. They are heuristics.

The original discovery model is a class-balanced regularized logistic regression on night-to-night support, influence, consistency, signal shape and coverage. E1, X1 and C1 supply training examples. X2 selects the priority threshold. C2 is held out from fitting and threshold selection for this classifier. These fields have been used in earlier search development. Keep E2 reserved. The optional season model trains on one E1 tile and tests on its neighbor. It uses separate seeds and real other-season backgrounds, with simulated tracks. The fields share the same instrument and season cadence.

Positive labels require an injection within 2 arcseconds at the reference epoch and under 2 arcseconds RMS over the discovery track. Retain one highest-scoring match per injection. Controls are negative-sign peaks from the same search. Positive peaks without an injection label remain unknown. By construction the detection threshold is at least the maximum negative score. Control rejection at lower scores cannot measure removal of actual above-threshold false detections. Check performance near the threshold and compare the classifier with score alone before using ranks to allocate follow-up.

## Original V9 results

- On identical maps of 600 E1 injections, the original search recovered 370 and matched 356 tracks. The earlier V9 recovered 392 and matched 381 tracks. Strict V9 recovered 394 and matched 383 tracks. The three runs respectively left 1, 3 and 3 other peaks after excluding injection cross-talk. Cached maps predate the new impulse mask.
- The discovery model trained on 735 injected movers and 6,359 negative controls. The X2 cutoff prioritized 124 of 130 detected track matches. Held-out C2 retained 134 of 136 through the image screen and 115 of 136 at the priority cutoff. A separate S2 run retained 55 of 57 through the image screen and 47 at the priority cutoff. The classifier struggled on faint peaks. On C2 between scores 5.8 and 7.1, its AUC was 0.671 compared with 0.787 for the detection score alone, with 18 matched movers in that range.
- The additional season model used 90 injected movers and 588 controls. On the neighboring E1 tile it prioritized 55 of 58 eligible recovered tracks. The discovery model alone prioritized 56. These tests do not demonstrate a benefit from the extra model. Keep both scores available for diagnostic use.
- Neither classifier qualifies as an automatic rejection filter. None of the 1,517 C2 negative controls reached priority, but the controls are already below the detection cutoff by design. The real false-alarm reduction remains unknown.
- Replaying only the previously flagged tiles yielded 25 above-threshold peaks. Twelve of the original 36 were within two arcseconds of a new peak at the reference date. This is a positional comparison, not an identification. Eighteen of the 25 peaks had extended signal. The remaining seven had four or five usable extra nights, with equal-weight capped follow-up scores no higher than 1.81. No object is confirmed. The fixed-track follow-up is separate from both rankers.

[Summary](../../../data/decam_single_season/v9/strict/summary.json) · [Field validation](../../../data/decam_single_season/v9/strict/validation.json) · [S2 check](../../../data/decam_single_season/v9/strict/independent_demo/seed_20270109/validation.json) · [E1 review](../../../data/decam_single_season/v9/strict/review.json)
