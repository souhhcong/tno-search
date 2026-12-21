# Metal map parity and detector benchmarks

[Live scripts](../README.md) · [Image preflight](../../docs/data.md)

These are the procedures of finished experiments (v19 to v34). Their scripts are archived, so the commands below run from a checkout of commit `b122ca0` ([how](README.md#running-one)). The results led to the live search described in the [scripts guide](../README.md#how-the-live-search-fits-together).

Run `V10_DEVICE=metal .venv/bin/python -B scripts/common/test_v19_maps.py` on a Metal host. This compares resampling, clipping, and both matched filters with the original implementation on synthetic images. The tests exercise cropped and strided outputs, masked pixels, strip boundaries, and buffer release.

The optional [C2 benchmark](v19_bench_maps.py) needs the research checkout with the persistent v17 fast worker, registered C2 development tiles, local images and masks, and saved night results. Run the cache dry run for the tile and season inputs first. From that checkout, run the following commands with no other GPU jobs active.

```sh
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v19_bench_maps.py --metal-first --maps-only
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v19_bench_maps.py
```

Each worker builds both tiles in order. Build times include preflight and first-tile startup. Build times exclude hashing and search. The second command also checks every search field except elapsed time against the saved results. Compare wall times across both orders. The placement and coadd counters sum concurrent thread times. To opt in from the research runner, pass a `v19_builder.Builder(keep=True)` context to `search(..., fast=True, builder=builder)` with a separate output directory.

### Streaming map builds

Pass `--stream` to the benchmark above to test [v20](../decam_multi_season/v20_builder.py). It uses Metal placement, the v38 median for supported exposure counts and a four-row native Rice decoder. It frees idle GPU buffers after projection, releases difference images as nights finish, and writes NPY planes directly into the temporary archive before publishing the complete file. Each tile retains its own projection, template, masks and noise estimates.

Run `.venv/bin/python -B scripts/common/test_v20_stream.py` for synthetic decoding and archive tests. For a fresh comparison, use `--stream --maps-only` in both orders. Omit `--maps-only` for the search check, which runs a search between the candidate builds and can affect memory pressure. Use `v20_builder.Builder(keep=True)` to select this path explicitly in the research runner. The benchmark is exploratory. The production runner uses this builder for individual tiles.

### Shared tangent plane experiment

The research checkout's [shared-grid comparison](v21_compare.py) uses the two registered C2 development tiles and local inputs from the streaming benchmark. Check jobs and available space, then preview the three raw folders with `image_cache.py need PATH... --dry-run`. The comparison preflights images and masks, pins the sources, and writes temporary maps outside the night results.

```sh
.venv/bin/python -B scripts/decam_multi_season/test_v21_grid.py
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v21_compare.py --shared-first
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v21_compare.py --maps-only
```

Both arms use the same streaming worker. The shared arm merges the CCD lists, projects onto one tangent plane per layer and extracts aligned windows with fractional origins. It transforms parallax into the shared axes. The joint templates, seeing estimates, masks and noise normalization can change pixel values. The full comparison samples the same sky positions, runs identical control schedules without early stopping and writes aggregate diagnostics under `data/decam_multi_season/bench/v21_grid/`. The maps-only mode also times loading and checks the strip reader against direct array slices. Report loading separately from construction. This experiment cannot establish sensitivity or scientific equivalence.

### Field-wide strip builder

The research checkout's [strip builder](v22_field.py) builds every retired C2 tile from one tangent plane per layer at the field centre. It requires all 118 C2 tiles to be registered in `development.json`. Check jobs and available space first, since the run temporarily holds up to about 13 GB of strip maps. Preview `data/common/field_runs/c2/raw` and the C2 season raw folder with `image_cache.py need PATH... --dry-run`. Pass `--compare TILE...` to also rebuild those tiles independently and compare signal-to-noise at the same sky positions.

```sh
export PYTHONPATH=scripts/decam_multi_season:scripts/common:scripts
.venv/bin/python -B -m unittest scripts/decam_multi_season/test_v22_field.py scripts/decam_multi_season/test_v22_blocks.py
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v22_field.py --compare t+00+00 t+01+02 t+06+00
MallocLargeCache=0 V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v22_blocks.py
```

The [v22 worker](../decam_multi_season/v22_builder.py) uses v20 with field-wide seeing estimates and a field-wide four-night band cut. Each strip includes a 32-pixel halo and only the CCDs that reach it. A band needs at least two exposures in that strip. Exposures without a valid noise estimate receive no weight. Check blank rows and coverage at field edges. Noise, star masks and normalization are local to each strip, so adjacent rows can have different calibrations. The worker caches CCD backgrounds and can decode just a window on later visits. It assembles tile windows from the cores and releases scratch files once every dependent tile has been served.

The [blocked benchmark](v22_blocks.py) uses the same map computation. After filtering, it drops the halo rows and stores each strip core in 512-column blocks. The reader copies only the blocks intersecting each window. Both entry points build clean maps without running the detector. Their JSON reports in `data/decam_multi_season/bench/v22_field/` separate setup, strip builds and tile assembly. Compare `field_wall_s` with the sum of historical per-tile worker times for context. For worker-only time, sum `worker_wall_s` over the nonempty strips. This comparison excludes searches and cannot establish scientific equivalence.

[`v22_support.py`](v22_support.py) shows where kept per-tile and strip maps differ in coverage (`--keep DIR` on `v22_field.py`). [`v22_paired.py`](v22_paired.py) asks whether strip maps lose fakes. Both arms get identical raw-image fakes and injection noise, and the same v17 preset, night shuffles and control area. Each arm sets its own cutoff at five false alarms per square degree. Tiles within a group have disjoint 2015/2017 windows, so one field build carries all their fakes. Run `plan`, then `freeze`, then `run`, then `report`. The plan file is a real experiment plan, so it stays on the research machine.

### Streaming v22 maps into v27

The [v33 field runner](../decam_multi_season/v33_field.py) advances the two v22 strip schedules independently, assembles both windows for each retired C2 tile, then runs the three-season v27 Metal search. It rereads clean windows for cutouts and transforms positions and velocities back to the local tangent plane. The standalone benchmark uses retired tiles. The production runner also uses this builder for multi-tile three-season fields. Use the full research checkout with the v27 search and v32 evaluation dependencies. Check status, preview the same C2 inputs as above and allow at least 41 GB free at startup.

```sh
export PYTHONPATH=scripts/decam_multi_season:scripts/common:scripts
export V10_DEVICE=metal MallocLargeCache=0
.venv/bin/python -B -m unittest test_v22_field test_v22_blocks test_v33_field
.venv/bin/python -B scripts/decam_multi_season/v33_field.py
.venv/bin/python -B scripts/decam_multi_season/v33_report.py "$RUN_DIRECTORY" "$BLOCKS_JSON"
```

Use the printed run directory and a matching full-field v22 blocked map report. The audit checks window metadata, control thresholds to logging precision, early stops and cutouts. It writes local leads and a timing summary beside the tile files. Wall time starts after cache pinning and Metal configuration and includes input checks, footprints, strip building, assembly, search and cutouts. Historical speed ratios include differences in how many controls ran. Matching metadata or sky positions cannot establish sensitivity.

For a separate paired validation, preview both target and context raw folders and the adjacent seasons. Run [v33_validate.py](v33_validate.py) with `freeze PLAN`, then `run PLAN` and `report PLAN` under the same environment. Keep the actual plan local. Use previously unused three-season targets, distinct seeds for four rounds of 150 raw fakes per distance band per tile, and predeclare the recovery, paired significance and clean-sky limits enforced by the runner. Both arms use v27 and the same shuffle schedules. The field arm uses a two-window mosaic. This checks projection and strip boundaries on the sampled sky. Full-field timing uses retired tiles and is a separate experiment.

#### Investigating changes in C2 leads

After the field audit, use the same environment and C2 preflight. Run `v33_cross_score.py "$RUN_DIRECTORY"`, then `v33_cross_report.py "$RUN_DIRECTORY"` from the multi-season scripts directory with absolute paths or the same script prefixes as above. Keep outputs local. Use a separate run directory for each detector configuration, since the diagnostic resumes from completed per-tile files. This is an exploratory check on retired C2 tiles.

The replay uses both map builders on every tile with a lead from either catalogue. It completes the controls for early stops, compares the first ten night shuffles where the schedules match, and records the detector stage reached near each reference position. A nearby final peak is classed as following a similar path if its median nightly separation is under two arcseconds. A nearby seed alone does not establish that the linker followed the same orbit.

The fixed-trajectory diagnostic samples the nearest pixels using the linker's parallax approximation and reruns vetting. Check the reconstructed source scores against the saved leads before interpreting cross-grid scores. The bilinear diagnostic uses the same tracks and penalties before vetting. It helps measure sensitivity to pixel rounding and has no calibrated detection cutoff. Shuffled peaks share the data used for calibration. For sensitivity claims use separate paired injections.

#### Half-pixel confirmation

The exploratory [grid replay](v34_grid.py) requires the full research checkout, its local v33 plan and frozen results, and retired targets. Preview and pin the same images as for v33. Use the v33 Metal environment. Before running, put the local design in `OUT/design.json` and give a new experiment its own output directory. The runner checks the original freeze, replays the unshifted clean catalogues, then shifts the tangent point east and north by half a pixel per axis and rebuilds the injected raw images with the original seeds. It verifies the map origins and night IDs.

Run `v34_report.py` after both tiles finish. For each original peak, use the highest shifted score within two arcseconds before matching the retained positions to the light-time truth. The strict rule requires both scores to exceed their own cutoffs. The loose rule lowers the confirmation cutoff by 0.5. The matched rule thresholds the smaller score margin, calibrated to the original false-alarm budget. Use the first 128 paired shuffles per tile only for calibration. Report the remaining 128 separately, since matched calibration counts do not guarantee equal rates on unseen shuffles. The two sets share raw images. Keep the diagnostic with the original independent-tile builder separate from the half-pixel test.

### Shared-work anchor scan

[v23](../decam_multi_season/v23_gpu.py) is the v17 Metal library with a faster, exact anchor scan. `v23_metal.m` is `v17_metal.m` with one more set of window maps. In v17, each lane of a SIMD group scores one pixel, and the whole group steps through every fine group and track that any lane needs. v23 queues the fine groups and tracks that pass and runs them 32 at a time, one per lane. Each pixel then applies its own tracks in v17 order with v17 arithmetic. Queued work is pruned against a threshold no higher than v17's, so the scan evaluates a superset of v17's tracks. Each extra track fails the squared test because of v17's 0.9999 slack, so `high` and `hi` are bit-identical.

v23 also prunes with a second bound. By Cauchy–Schwarz, a track's score squared is at most the sum over nights of the window maximum of p⁺²/f. An uncovered pixel has p = f = 0, so this bound stays finite where windows reach uncovered sky. There the v17 bound passes every group, because the weight bound rounds to zero. A group is skipped when either bound fails. The second bound is tried only where the summed weight bound is low, and it is quantized upward with margin. On the edge tile c2_t+02+06, with 34% coverage, this cut the anchor scan from 79.4 to 9.1 s of GPU time. On c2_t-04+00 it went from 14.9 to 8.5 s. Every pixel matched v17 in both cases.

```sh
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/test_v23_gpu.py
V10_DEVICE=metal V17_STAGE_TIMES=1 .venv/bin/python -B scripts/decam_multi_season/v23_anchor_bench.py TILE --variant v23
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v23_gpu.py parity --quick
```

The test compares v17 and v23 on synthetic maps. The bench and the parity run need the research checkout. The bench needs maps kept by `v17_profile.py TILE --maps keep`. It repeats every anchor call of a development tile's search with a second library, compares outputs bit for bit, and sums the scoring pass's GPU time per library. `--variant count` reports how much pruning work lanes and SIMD groups do. [`v23_link_bench.py`](v23_link_bench.py) does the same for the Metal linker, giving each variant library its own pyramid and comparing results byte for byte. The last command runs the speed-parity set (`parity_set.py check`) with `v17_gpu` routed to the v23 library. `v23_gpu.install()` does the same in any process before its first Metal call.

### Testing the step-three anchor scan

The research checkout's [v24 sweep](v24_dev.py) tests changes to the seed grid and linker on retired tiles. The [v25 experiment](v25_bench.py) runs four settings on the same images. The v23 reference samples every second pixel. The other three sample every third pixel, either at a fixed position or by keeping the strongest signed signal-to-noise ratio in a centred 3×3 block, with and without an 8,000-seed cap. The [Metal crop](v25_pool.metal) takes both map values from the same winning pixel before clipping. The linker and final fit use the original full-resolution maps.

Use the research checkout with the three registered v24 development tiles, the adjacent-season manifests from the pilot and local image and mask files. Check jobs, disk and image cache availability first. Preview the three tile raw directories and both adjacent-season raw directories with `image_cache.py need PATH... --dry-run`. No downloads are needed on a complete cache.

```sh
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/test_v25_pool.py
V10_DEVICE=metal MallocLargeCache=0 .venv/bin/python -B scripts/decam_multi_season/v25_bench.py
.venv/bin/python -B scripts/decam_multi_season/v25_report.py RUN_ID
```

Use the timestamp from the run directory under `data/decam_multi_season/bench/v25_pool/` as `RUN_ID`. The report checks all 31 controls, the achieved false-alarm counts and 600 matched raw-image fakes per tile. Search times exclude building maps. Compare per-tile wall times within one run. Peak selection changes the noise distribution and can change detections. These development comparisons do not qualify a detector for production.

### Testing compact motion grids on Metal

The [v26 search](v26_search.py) keeps the reference pixel spacing and builds a smaller grid of apparent velocities. At fixed velocity it samples the remaining parallax curvature inside the escape-speed limit. The GPU [scans this grid](v26_direct.metal) directly using half-precision inputs and float sums. The local refinement kernel tries 81 combinations of position and velocity on the original maps. The [v27 experiment](v27_bands.py) assigns separate shortlists to distance ranges, then sends the combined list through one multi-season linker. Both versions change candidate selection. The chosen settings and shared functions are in [detector.py](../decam_multi_season/detector.py), which the live search uses without patching; `test_detector.py` checks that it matches these two modules exactly. These comparison commands are for development. Check the scripts guide for the production preset.

Use the same research checkout, device, cache preview and registered tiles as for v25. Each run compares with v23 and saves the settings and raw candidate scores locally. Use the timestamp in the corresponding directory under `data/decam_multi_season/bench/` as the run ID.

```sh
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/test_v26_search.py
.venv/bin/python -B scripts/decam_multi_season/test_v27_bands.py
V10_DEVICE=metal MallocLargeCache=0 .venv/bin/python -B scripts/decam_multi_season/v26_bench.py
.venv/bin/python -B scripts/decam_multi_season/v26_report.py V26_ID
V10_DEVICE=metal MallocLargeCache=0 .venv/bin/python -B scripts/decam_multi_season/v27_bench.py
.venv/bin/python -B scripts/decam_multi_season/v26_report.py --experiment v27_bands MAIN_ID
```

Compare median paired wall times for the real search, reversed parallax and 30 shuffles. Time excludes map preparation and injected rounds. Each variant gets its own cutoff at the same achieved control count. Check gains, losses, missing matches and real-sky counts per tile. A main-band result covers 250–2,000 AU only. To test 180–250 AU with unchanged code and the same clean controls, run `v27_bench.py --near-from MAIN_ID` with the same environment, then `v26_report.py --experiment v27_near NEAR_ID`. Reused control times are not independent timing measurements.
