# Speed-ups

## Profile of a fresh-field tile, c2 `t+01+02` (19 December 2026)

`v17_profile.py c2_t+01+02` (registered as a development tile first) on a typical c2 tile: three seasons, it stopped early after 7 controls. In the night run it took 33.3 s; this cold, single-tile profile took 43.0 s. The report is `bench/v17_profile/c2_t+01+02_0_fast_c2_082918.json` under `data/decam_multi_season`.

| Stage | Seconds |
|---|---:|
| Maps, all (one build worker) | 29.8 |
| ↳ 2015/2017 layer (`15_17`, 2,500″ × 1,900″ for 180 AU) | 22.5 |
| ↳ 2016 layer | 3.5 |
| Search: the real search and 7 controls, 1.2–3.0 s each | 12.4 |
| ↳ linker on Metal (stage 1ab 4.1 s of GPU time) | 6.3 |
| ↳ anchor scan on Metal (scoring 3.6 s) | 3.7 |
| ↳ single-season refinement (CPU thread, overlaps) | 2.3 |
| Loading, masking, the rest | under 1 |

- **The 2015/2017 layer is half of the tile.** Within it, CPU time summed over threads: Rice decoding 21.3 s, placing pixels on the map 16.4 s, coadds 16.3 s, differences 6.4 s, headers 5.3 s, background 5.0 s, saving 3.9 s.
- **Each of those CCDs is decoded about 20 times per field.** The layer reaches 1,250″ × 950″ around each tile, while tiles are about 590″ apart. On c2 a tile reads a median of 550 CCDs, so the 118 tiles decode 65,593 times for 3,328 distinct CCDs.
- **Memory:** the tile's maps take 2.5 GB, peak memory was 3.8 GB in the search process and 4.3 GB in the build worker, and swap grew 3.0 GB on this 16 GB Mac.

**One build worker per night run.** Each tile has its own projection centre, so finished maps cannot be shared between tiles without changing them. What can be shared exactly is per CCD: headers, WCS, background grid and sky level, which `v10_process.Preparation` already caches, so a later tile decodes only its window of each CCD. The worker used to be restarted after every tile because its Metal buffer pool (`v10_prep.m`, 32 slots) had no release. Now `pool_release()` (`Backend.release()`) frees idle slots after each build job, and `run_fast` keeps one worker for the whole run.

- **Memory:** after one c2 tile the idle worker's physical footprint is 254 MB with the release, 2,864 MB without.
- **Maps unchanged:** `v17_map_parity.py c2_t+01+02 c2_t+00+02` (the second tile reuses the first's CCD caches) is byte-identical in every npz member, run three times, with and without the release.
- **Same tile, cache full** (`v17_profile.py c2_t+01+02 c2_t+01+02 --keep-worker`): the 2015/2017 layer took 13.3 s instead of 17.4 s; summed CPU time fell from 101.5 to 73.4 s. Windowed decoding still costs 12.2 s, placement 15.8 s.
- **Ten c2 tiles in night-run order, back to back on the same machine load** (another session's job used one core throughout): 485.4 s with the kept worker, 537.3 s with a worker per tile, 10% less, faster on all 10 tiles (1.5–14.9 s each). Every result field except the timing is identical to the night run's. The night run itself took 443.2 s for these tiles on a quieter machine.
- **What is left** is per tile by nature: resampling every CCD onto the tile grid (`place_grid` in `v10_interpolate.c`, CPU after a GPU blur) and the night coadds (`v10_combine.c`, CPU). Moving those two C loops to Metal is the next lever.

## x2_shortstack maps on Metal (17 December 2026)

Building maps took longer than scanning them. A profile of the two f217−01 validation tiles showed the time was CPU computation, not disk reads. Per CCD, finding stars took about 215 ms: two whole-CCD medians took 103 ms and a 21-pixel max filter 86 ms. Rice decompression took 93 ms. Resampling took 15 ms for each of the 5 fake sets, and its median took 7 ms.

`field_gpu` now does this on Metal, with the same bytes as the CPU:

- **Max filters** (star peaks and the static and invalid masks) are exact.
- **Medians** use a radix select over float32 keys and are exact. Both middle values are summed from +0, as NumPy does, so a −0 median comes out +0. `field.stack_median` was corrected the same way: it now matches `np.ma.median` for −0 too. That case never occurred on the real tiles.
- **The per-pixel stack median** is exact.
- **Bilinear sampling** uses float-float arithmetic (about 48 bits) for SciPy's double sums. Points within 2^−38 of a float32 rounding boundary, about 1 in 11,000, are recomputed with SciPy. Without that step, 1 pixel in 28.6 million differed.
- **The Gaussian filter stays on the CPU.** Metal was 2–3× faster but off by one unit in the last place at 0–2 pixels per frame, and it saves only about 5 ms per frame.
- **The star library** is `field_gpu.star_library`, a copy of `psf_stamps.extract_star_library` with the three heavy calls swapped. `psf_stamps.py` is frozen with v17 and stays untouched.

**Checks:**

- On the six retired x2 tiles, every reprojected frame for all 5 rounds, every star count and seeing value, and the v1 and v2 maps matched the CPU byte for byte.
- A full v2 `dev` rerun on Metal reproduced the saved runs exactly: all 30 window results, the fake truth and the 3 reports. The saved runs were built on the CPU before these changes.
- The E1 `field_build_parity.py` check passes on the CPU path.
- `test_field_gpu.py` covers ties, NaN, masks, signed zeros, edges and integer points. It also checks the star library and `filter_frames` against the CPU.

Apple M5, v2, 5 map rounds per tile, map build time per tile in seconds:

| Tiles | Before today (CPU, masked median) | Metal |
|---|---:|---:|
| f217−01 t−04−02, t+03−01 | 71.7, 46.0 | 24.0, 22.1 |
| f199−02 t+03−02, t−03+04 | 54.4, 46.3 | 23.7, 24.4 |
| f183−01 t+03+02, t−01−01 | 31.6, 36.6 | 16.3, 18.5 |

Measured on the same inputs in one parity run, today's CPU code against Metal:

| Tiles | Reprojection per tile, CPU → Metal | v2 filtering for both tiles, CPU → Metal |
|---|---|---|
| f217−01 | 30.8 → 18.1 s, 30.3 → 17.1 s | 17.9 → 7.8 s |
| f199−02 | 27.5 → 15.8 s, 35.8 → 20.8 s | 15.0 → 8.8 s |
| f183−01 | 22.8 → 12.6 s, 27.7 → 15.9 s | 8.3 → 3.9 s |

These parity timings came before the two middle values shared histogram passes, which saved more time later.

Whole dev runs (maps, scans and controls for both tiles) took 94 s on f217−01, 87 s on f199−02 and 66 s on f183−01. Scanning is unchanged.

Still on the CPU per tile: Rice decompression (about 7 s), WCS and the SIP spline (about 2 s), fake injection (about 1 s) and the Gaussian filter. The GPU medians cost about 5 ms per call, mostly command-buffer round trips. Decompression is a serial bitstream, so the next gain would come from decompressing CCDs on CPU worker threads while the GPU works, not from Metal.

## Blocked linker maps and compact orbit selection (16 December 2026)

The Metal linker stores the three lower-resolution maps in 4×8 blocks. Interleaving the x and y bits within each 128-byte block (Morton order) brings nearby samples along a trajectory together. Incomplete strips stay contiguous without padding. The high-resolution input maps are unchanged. The v18 linker reads the same pyramid and now uses the same address function.

The first search stage maintains eight scores and grid indices per thread. The index encodes the parallel velocity and slope step. The lane determines the transverse step. The refinement reconstructs the same floating-point values, preserving the original trajectory grid, summation order and first-wins ties. The largest shared array in this stage fell from 16 KiB to 6 KiB.

**Exact parity passed on 15/15 rounds.** All masked maps and 480 ordered candidate lists including scores matched the saved references, with the same full cutoffs or safe rejection bounds. See `data/decam_multi_season/bench/parity_set/check_20261216_192841.json`. The CPU address test checked every shape from 1×1 through 35×35. The v18 synthetic approaching and receding objects and shuffled searches gave identical linker and candidate fingerprints in the previous and updated trees. No v18 sky comparison was made.

Apple M5, 16 GB. One ABBA block per comparison, previous fast tree versus the new one, medians in seconds. The clean five-season E1 `t-04+02` runs each had 2,333 candidates, five controls and no detections.

| Input and timing scope | Previous fast | New fast |
|---|---:|---:|
| Clean, raw images to process exit | 36.28 | 34.61 |
| Clean, map build in those runs | 21.53 | 20.72 |
| Clean, search in those runs | 11.44 | 10.54 |
| Clean, search with identical cached maps | 10.29 | 9.81 |
| Clean, linker with identical cached maps | 5.93 | 5.50 |
| Injected, search with identical cached maps | 37.62 | 30.24 |
| Injected, linker with identical cached maps | 19.18 | 12.48 |

The three-season E1 `t+03-02` fixture (150 injections, seed 20261216) ran all 31 controls, with 5,948 real-order candidates and 116 merged detections in all four runs. Its linker time fell by 35% and search time by 19.6%. Reproduce with `v17_paired.py BASELINE e1_t+03-02 --maps keep --seasons 3 --fixture-seed 20261216 --baseline-runner fast --pairs 1`.

The map builder did not change. The first baseline overlapped low-priority CPU tests, and the raw-image times include variable build cost. On kept clean maps the search time fell by 4.7%. Single-season CPU refinement took longer (1.88 to 2.32 s), overlapping the linker. The 1 s end-to-end target remains open.

### Exploratory alternatives, excluded from the runner

- On the first five-season anchor search (185,008 tracks), changing the grouping from (4, 2) to (5, 2), (6, 2), (6, 3) or (2, 2) preserved the score image but changed 114–410 winning track IDs. Rectangular bounds instead of square bounds preserved both images but required 103 window maps and more than doubled scan time. A four-group survivor bitmask showed little benefit.
- `v17_sparse_trial.py` scans at twice the pixel and trajectory spacing. It takes the strongest 512 or 2,048 local maxima, queries the 32 nearest full-resolution tracks by their nightly integer offsets and scores each in a 3×3 patch. A simpler alternative keeps the full scan and sends only the top 512 seeds to the multi-season linker. These change the candidate lists and are unsuitable as exact replacements.
- Each cell below counts identical records among the original top 20 per search. The control columns combine anti-parallax and two fixed shuffles. These are record comparisons on two cached development fixtures, not recovery rates. The same object can yield a different record.

| Proposal method | Clean real /20 | Clean controls /60 | Injected real /20 | Injected controls /60 |
|---|---:|---:|---:|---:|
| Full scan, 512 seeds | 7 | 15 | 20 | 22 |
| Coarse scan, 512 patches | 1 | 2 | 16 | 5 |
| Coarse scan, 2,048 patches | 1 | 6 | 16 | 6 |

The 512-patch trial took 0.10–0.11 s per warm shuffle on prepared maps. It changed the best clean real score from 7.3738 to 7.1029 and the first injected shuffle from 7.8855 to 7.9165. All 20 leading injected positions had a candidate within 2.5 arcsec at the reference epoch, but that proximity alone cannot identify an orbit. No cutoffs or detections were inferred from these partial controls.

Use `v17_paired.py BASELINE e1_t-04+02 --baseline-runner fast --pairs 1` with `--maps build` (after preflight) or `--maps keep`. For the exploratory trial use `V10_DEVICE=metal .venv/bin/python -B scripts/attic/v17_sparse_trial.py` with the two existing profile caches (clean E1 `t-04+02` and three-season E1 `t+03-02`, seed 20261216).

## Direct exposure reads and linker dispatch in v17_fast (16 December 2026)

On an Apple M5 with 16 GB, one ABBA block on retired five-season E1 `t-04+02` gave these medians in seconds. Each run started a new process, built maps from local images, ran the real search and stopped after five controls. All four runs returned 2,333 real candidates, the same per-control counts and no detections. The baseline was the preceding fast worker with the stacked median and position-only seed order.

| Stage | Previous fast | Updated fast |
|---|---:|---:|
| Whole process | 35.46 | 32.86 |
| Build maps | 21.14 | 19.42 |
| Search | 11.04 | 10.34 |
| Linker within search | 6.82 | 6.08 |
| Anchor within search | 4.08 | 4.14 |

The two updated runs took 32.68 and 33.04 s. This is a 7.3% wall-time reduction on one tile. The 1 s/tile goal remains open. Even with maps in memory, the five clean parity rounds took 3.0–11.2 s for the search alone (2–4 controls). All ten injected rounds needed all 31 controls and took 29.3–86.4 s for the search.

- For layers with at most 32 exposures per band, the fast worker stages a separate entry point. `median_template` passes an array of GPU addresses to Metal, avoiding a NumPy stack and a second cube copy. Unaligned inputs are copied individually. The median keeps exposure order, skips NaNs and averages the same middle pair. The original retry driver is unchanged.
- The batched linker groups seeds by both velocity components in bins of width 0.5 before the existing position sort. Only dispatch order changes. The kernel reads the original floats and results return to their original order before selection. In a local sweep on 16,404 seeds, all nine result arrays matched byte for byte. Unrolling the two stage 1 night loops did not help and was dropped.
- The full [speed-parity set](#speed-parity-set) passed **15/15** (`bench/parity_set/check_20261216_185305.json` under `data/decam_multi_season`). All masked maps and 480 ordered candidate lists including scores matched the saved fingerprints. Each full cutoff matched or the early-stop bound correctly excluded every real candidate. This checks execution only. Production still needs evaluation and approval.

After [preflight](data.md), use the preceding fast tree as `BASELINE` with its data linked.

```sh
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_paired.py BASELINE e1_t-04+02 --maps build --baseline-runner fast --pairs 1
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/evaluate/parity_set.py check
```

### Exploratory cross-tile reuse

A separate build of the worker kept headers, WCS and background grids across E1 `t-04+02` and `t-02+02`. Between tiles it locked the Metal scratch pool, checked that all slots were idle and released their buffers. The second tile could then decode windows for all 2014/2018 CCDs. In one pair the two tiles took 67.6 s total with reuse and 73.9 s with separate workers. Swap growth rose from 62 to 218 MB. The image cache reported different counts for the linked and original repository paths (3,050 and 3,530). All selected inputs were local. `v17_map_parity.py` in the experimental tree matched the original builder byte for byte on both tiles with zero retries. This experiment had no full parity run and is excluded from the changes above. The default still releases the worker after each tile.

## Map build, handoff and linker reuse in v17_fast (16 December 2026) — provisional

Exact speed-ups on top of the batched v17_fast runner. Apple M5, 16 GB, Metal. The claim is provisional: the quick speed-parity check passed, but the full 15-round `check` that [the protocol](experiments.md) requires has not run.

What changed (no change to thresholds, grids, controls, precision or outputs):

- **One build worker per tile.** `tile_builder.py` builds a tile's three layers in one process that keeps the v10 Metal backend and native decoder between layers, runs with `MallocLargeCache=0`, and exits after the tile. A failed build stops the run and shows the end of the worker log. `search_tile.py v17_fast` uses it; the original runner does not.
- **CCD centres from header cards.** `fake_tiles.ccd_centre` reads `CENRA1`/`CENDEC1` from the raw header blocks, falls back to astropy when they are missing, and memoizes on path, size and mtime. On 1,645 cross-season files the values and types matched astropy exactly; cold reading took 0.14 s instead of 2.47 s.
- **Map handoff.** `map_files.read_npz` reads each array once into its final buffer, without `np.load`'s extra copy and without the zip CRC check; the files were written by `np.savez` moments earlier. Cleanup drops the one-second pause.
- **Masking in place.** `mask_static_residuals(..., in_place=True)` masks the loaded maps instead of copies. The clean maps are read again only when a peak passes the cutoff, after the masked maps are freed, so one set of maps is in memory at a time.
- **Metal wrappers per batch.** The linker wraps the maps once per `ControlBatch` instead of on every call (about 75 ms per GB). Each batch gets a process-unique serial; wrappers are reused only for the same serial, pointers and sizes, and are released when the batch closes.
- **Indexed anchor shuffle.** In a batch the 2016 maps are not copied for each shuffle: the anchor scan passes the night order to Metal, and the single-season refinement copies the maps in its worker thread, away from the Metal calls.
- `V17_STAGE_TIMES=1` reports GPU time per linker and anchor stage; it splits command buffers, so use it only for profiling.

Paired timings, baseline = v17_fast before these changes (a frozen copy of `scripts/`), each run a fresh process, ABBA order, two blocks unless noted. Medians:

| Component | Previous (s) | New (s) | Speedup | Parity |
|---|---:|---:|---:|---|
| Whole tile, E1 t-04+02 five seasons, clean | 44.8 | 35.5 | 1.26× | same candidates and controls |
| Map build (same run) | 26.9 | 20.9 | 1.28× | maps byte-identical |
| Search, early stop after 5 controls (same run) | 12.15 | 11.30 | 1.08× | exact against original v17 |
| Search, all 31 controls, E1 t+03-02 2015–17, 150 injections, kept maps | 39.5 | 38.5 | 1.03× | exact against original v17 |
| Linker (t-04+02) | 7.93 | 7.02 | 1.13× | exact |
| Anchor stage (t-04+02) | 3.70 | 4.10 | 0.90× | exact |
| Static mask (t-04+02) | 1.73 | 0.47 | 3.7× | byte-identical |
| Map loading (t-04+02) | 0.84 | 0.55 | 1.5× | byte-identical |
| Swap growth / main-process peak (t-04+02) | 1.4 GB / 6.5 GB | 0 / 5.4 GB | — | — |

Whole-run wall times for the 31-control fixture were 41.9 s and 41.1 s. The anchor stage is slower because the linker now finishes sooner, so the single-season refinement overlaps it less; the search as a whole is faster. In four alternating pairs on kept t-04+02 maps the indexed shuffle beat copying in the main thread, 10.71 s against 11.14 s. The C3 14-night and end-to-end injected comparisons were stopped before finishing.

Equivalence checks:

- `parity_set.py check --quick`, with maps built through the build worker, `map_files` and in-place masking: 3 of 3 rounds exact (map fingerprints, all 32 searches, cutoffs).
- `v17_fast_bench.py t-04+02` (five seasons and 2015–17) and `t+03-02` (clean and 150 injections) against the original copying v17: every candidate record, every control including skipped ones (rerun outside the timing), cutoffs, early-stop bounds and merged detections identical.
- `v17_map_parity.py`: original and worker builds of four maps (two clean five-season, two injected three-season) byte-identical in every npz member.
- Tests: `test_search_tile` (CPU: reader, in-place mask, map lifecycle in `search`) and `test_linker_gpu` (Metal: random shuffles, anti-parallax, repeated batches, unbatched searches in between, changed contents at the same addresses).

Where the time goes now, per five-season tile: map build about 21 s (decoding, resampling and coadds in the v9/v10 code, which stays unchanged), linker GPU about 6 s (stage 1 about 3.7 s, gather-bound), anchor scoring about 1.9 s, Metal and C compilation about 1.3 s per process.

Tried and not kept:

- **One build worker for all tiles** (`Builder(keep=True)`): 5% faster over two tiles, but the idle worker held 9.1 GB of freed malloc blocks and 5.5 GB of v10 Metal pools. `MallocLargeCache=0` fixed the first; on 19 December a pool release made it the default (see the c2 section).
- **Refinement reading shuffled nights through an index**: slower than copying the 2016 maps in the worker.
- **Memory-mapped clean maps for cutouts**: cutouts took 3.5–4.0 s instead of 0.1 s on the injected fixture.
- **Parallelizing the linker's top-k merge**: removing it did not change per-call GPU time.
- **Faster `np.savez`**: saving the largest layer takes 0.45 s, the CRC 0.05 s; not worth changing.

To reproduce, use commit `b122ca0`: these scripts were deleted from the live code on 21 December 2026. Restore the images with [image preflight](data.md) in this checkout first, then:

```sh
git worktree add ../tno-search-old b122ca0
ln -s "$PWD/data" "$PWD/.venv" ../tno-search-old/
cd ../tno-search-old
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_profile.py e1_t-04+02            # one profiled tile, end to end
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_paired.py BASELINE e1_t-04+02 --maps build
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_paired.py BASELINE e1_t+03-02 --seasons 3 --fixture-seed 20261216
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_map_parity.py e1_t-04+02
```

`BASELINE` is a copy of `scripts/` holding the earlier code, with `data` linked. `v17_profile.py --maps keep` builds maps once into `bench/v17_profile/maps` (about 4 GB per tile) to time the search alone. The 11 kept maps (12.4 GB) were deleted on 25 December 2026; the reports and logs beside them stay. The source images are on Drive.

## Speed-parity set

`parity_set.py` keeps fingerprints of the plain v17 search on 15 fixed rounds of used Evaluation 3 tiles (`parity_set.json`): each tile clean, with 150 raw-image gravity fakes at 250–2000 AU and at 180–250 AU. `record` runs once; `check` rebuilds each round's maps the way the fast runner does, refuses a round whose map fingerprint changed, and compares the fast path and every control it skipped. `--quick` runs three rounds. It checks execution parity only, never recovery.

## v17_fast parity on used Evaluation 3 tiles (16 December 2026) — stopped at 8 of 15 rounds

A frozen sweep (`data/decam_multi_season/bench/v17_fast_parity/plan.json`, run with `scripts/attic/v17_fast_parity.py`) compared the original v17 night search with `v17_fast` on Evaluation 3 tiles. These tiles were already used, so no fresh sky was spent. Each tile was to run three rounds: clean maps, then 150 raw-image gravity fakes with KBO colours at 250–2000 AU, then 150 at 180–250 AU. The fakes were also present in the shuffled controls. Both runners searched the same masked arrays with the same shuffle schedule. The checks covered real candidates, every control (each skipped control was rerun afterwards, outside the timing), the cutoff or early-stop bound, and the merged detections. Pass required all 15 rounds on five tiles to be exact.

The user stopped the sweep after 8 rounds, while the C3 near round was running. The C3 near round and the X2 `t-03+01` and X1 `t+01+01` tiles did not run. Under the frozen rule the verdict is **incomplete, not a pass**. All 8 finished rounds were exact.

| Round | Original (s) | Fast (s) | Controls run | Real candidates | Control candidates | Merged detections |
|---|---:|---:|---:|---:|---:|---:|
| e1 t+04+00 five seasons, clean | 169.4 | 9.6 | 4 / 31 | 3,517 | 95,152 | 0 |
| e1 t+04+00, far fakes | 160.8 | 78.8 | 31 / 31 | 6,290 | 169,214 | 115 |
| e1 t+04+00, near fakes | 169.7 | 84.7 | 31 / 31 | 6,462 | 146,717 | 101 |
| e1 t+01+02 2015–17, clean | 42.1 | 3.8 | 3 / 31 | 1,312 | 44,115 | 0 |
| e1 t+01+02, far fakes | 45.8 | 35.7 | 31 / 31 | 3,311 | 93,651 | 105 |
| e1 t+01+02, near fakes | 46.5 | 35.5 | 31 / 31 | 3,789 | 81,804 | 99 |
| c3 t+03-03 14-night 2016, clean | 135.0 | 12.2 | 3 / 31 | 5,061 | 189,989 | 0 |
| c3 t+03-03, far fakes | 130.5 | 104.0 | 31 / 31 | 7,999 | 264,895 | 109 |

Apple M5, Metal. The original ran first in every round. Merged detections are peaks above the cutoff, not matched fakes, so this measures neither recovery nor depth. The sweep covered early stopping and full-control runs on five-season E1, three-season E1 and C3, including near-distance signal. External fields X1 and X2 remain untested. The night runner never searches one-season tiles, and X1 `t+01+02` and X2 `t-02+01` are not in its tile plan, so the plan left those out. Before stopping, `image_cache.py free 30` evicted 61 Drive-backed bundles (4.7 GB), with the sweep's inputs pinned.

## Reusing maps within v17_fast (16 December 2026)

On an Apple M5 with 16 GB, three warm five-season shuffles spent 4.29 of 6.69 seconds in the Metal linker. The fast runner now builds the lower-resolution map pyramid once per tile, reuses the track grid calculations and 2016 shuffle buffers, and overlaps single-season CPU refinement with GPU linking. The source maps must stay unchanged throughout the batch. A new batch, an intervening unbatched link or a failed link invalidates reuse.

Both paths used indexed shuffles, identical masked arrays, the same early stopping rule and the same detector settings. These are search times after warming the two grid directions. They exclude reading, map preparation, masking and output. Clean rows average two runs per path in serial, batch, batch, serial order. The injected fixture ran once per path, serial first.

| Retired E1 input | Earlier fast (s) | Batched fast (s) | Time saved | Controls | Candidate records | Merged detections |
|---|---:|---:|---:|---:|---:|---:|
| t-04+02, five seasons | 16.27 | 14.45 | 11% | 5 | 13,255 | 0 |
| t-04+02, 2015–17 | 11.03 | 8.37 | 24% | 7 | 16,237 | 0 |
| t+03-02, 2015–17 | 22.39 | 18.31 | 18% | 16 | 43,064 | 0 |
| t+03-02, 2015–17, 150 injections | 48.33 | 40.46 | 16% | 31 | 155,263 | 116 |

All 227,819 candidate records across the four comparisons matched exactly, including scores and ordering. Decisions, merged records, control counts and full cutoffs or early-stop bounds were identical. The five-season serial times varied from 14.70 to 17.83 s. An earlier pass with just pyramid reuse and CPU overlap took 10.58–10.63 s against 11.66–11.82 s on that input. Compare paired rows within each run. The measurements do not isolate the contribution of each change or predict whole-survey timing.

After [preflight](data.md), run `V10_DEVICE=metal .venv/bin/python -B scripts/attic/v17_fast_bench.py --batch t-04+02` and repeat with `t+03-02`. Omitting `--batch` compares to the original copying runner. The injection fixture tests exact decisions with shuffled injected maps. See below for recovery with clean calibration.

## v17_fast on retired tiles (16 December 2026)

Exploratory paired timings on an Apple M5 with 16 GB, using Metal. Each row used the same masked arrays and fixed shuffle schedule in memory for both searches. Times include the real search and controls. They exclude map preparation, masking, cutouts and the additional verification runs. The original ran first, once per row. Compilation, swap pressure and cache warming can affect the ratios, especially on the five-season run. The CPU test suite also ran during part of that baseline.

| E1 development input | v17 seconds | Fast seconds | Controls run / 31 | Real candidates | Control candidates checked | Merged detections in both |
|---|---:|---:|---:|---:|---:|---:|
| t-04+02, five seasons | 142.03 | 10.38 | 5 | 2,333 | 71,209 | 0 |
| t-04+02, 2015–17 subset | 39.72 | 8.49 | 7 | 2,222 | 66,106 | 0 |
| t+03-02, 2015–17 | 42.83 | 20.01 | 16 | 2,696 | 78,310 | 0 |
| t+03-02, 2015–17, injected fixture | 45.80 | 43.71 | 31 | 5,948 | 149,315 | 116 |

All candidate records, including full-precision scores, matched exactly. The benchmark also checked every skipped shuffle outside the timed fast run. No merged detections changed. The positive fixture used 150 raw-image gravity injections with KBO colours (seed 20261216) in both real and shuffled maps. It tests execution parity only. Its 116 detections are merged peaks, not a count of matched fakes. This sample cannot establish recovery, depth or survey-wide speed.

A separate five-season CLI run on t-04+02 took 46.3 s from map preparation through detection decisions (the runner timer stops before writing and cleanup). Its saved best score, mask statistics, nights, coverage, five controls and empty detection list matched the corresponding original result fields. A repeat read the completed fast result.

The fast runner searches the real maps first. For the full planned control area A, set k = floor(5 × A) using the same rounding tolerance as `far_threshold`. Once k + 1 finite control scores exist, the score at that descending rank can only increase as further controls arrive. If the current rank plus the cutoff tolerance already excludes the highest real peak, no peak can pass. Otherwise run all controls and use the original cutoff. Indexed shuffling copies only the anchor maps.

To reproduce after [image preflight](data.md), run `V10_DEVICE=metal .venv/bin/python -B scripts/attic/v17_fast_bench.py t-04+02` and then repeat with `t+03-02`. The first uses cached clean gravity maps. The second builds disposable maps from local images. See the [night runner](../scripts/README.md) for output fields.

### Recovery diagnostic on the same speed fixture

Exploratory only. On retired E1 t+03-02 (2015–17, seed 20261216), matching unique injections within 2″ after light-time correction gave 115/150 after merging. The speed fixture shuffled the injected images. Repeating the same 31 controls on clean maps at the same target of five false alarms per square degree changed the cutoff from 8.3357 to 7.7315. Both had three controls above threshold. Four more injections passed and one of those was lost in merging, leaving 118/150. No original match was lost. Real night searches already use uninjected images.

| Group | Injected controls | Clean controls |
|---|---:|---:|
| r 23–23.5 | 25/28 | 25/28 |
| r 23.5–24 | 24/25 | 24/25 |
| r 24–24.5 | 27/28 | 27/28 |
| r 24.5–25 | 22/27 | 22/27 |
| r 25–25.5 | 15/23 | 17/23 |
| r 25.5–26 | 2/19 | 3/19 |
| 250–400 AU | 25/33 | 26/33 |
| 400–600 AU | 32/38 | 32/38 |
| 600–1000 AU | 20/27 | 21/27 |
| 1000–2000 AU | 38/52 | 39/52 |
| One usable season | 0/3 | 0/3 |
| Two usable seasons | 4/9 | 4/9 |
| Three usable seasons | 111/138 | 114/138 |

Of the original 35 misses, 16 had a nearby final candidate below threshold and 19 had none. Of those 19, 14 had a nearby 2016 seed and five did not. Proximity alone cannot identify the true track. With fewer than four good 2016 nights the fixture recovered 0/11. With at least four nights and r < 25 it recovered 98/99.

Replayed final candidates and controls with score shifts for one season (−0.35, −0.15, +0.15), two seasons (±0.25), distance (±0.12 times ln(2000 AU / fitted distance)), or a blend with the score without the strongest night (10%, 25%, 50%). Each replay recalculated the cutoff and merged again. None added a match with either set of controls. With injected controls some lost up to three matches. No scoring change adopted. The local breakdown is in `data/decam_multi_season/bench/v17_misses_dz0j5bvj/misses.md`.

### One injection at a time on the same tile

Exploratory random pilot on E1 t+03-02, 2015–17, Apple M5, Metal. The first 15 IDs of a NumPy default_rng(20261216) permutation of 0–149 were 23, 43, 93, 108, 129, 102, 2, 123, 127, 14, 83, 73, 18, 70 and 54. Each run rebuilt the raw-image maps with one target. Earlier stamps drew their Poisson noise into scratch space to preserve the target's random draws. A three-source synthetic check reproduced the packed pixels exactly. The runner checked truth and exposure coverage against the packed run and called the normal fast night search with its own controls, early stopping and merge. One attempt at the second case was interrupted to cap the run at 15 and restarted from scratch.

All three comparisons recovered the same 11/15 (73.3%). IDs 23, 127, 14 and 18 were missed in all three. The isolated misses stopped at 16 controls (40.6 s mean, no full cutoff). All 11 isolated hits used 31 controls (56.2 s mean). Their rounded cutoffs ranged from 7.731 to 7.756, median 7.731, close to 7.732 for clean controls and lower than 8.336 for packed controls. The 15 completed runner timings totalled 780 s. None of the three IDs gained by clean calibration on the full benchmark appeared in this sample. This pilot cannot rule out density effects near threshold or across other sky backgrounds.

Read saved results with `.venv/bin/python -B scripts/attic/v17_single_injection.py --limit 15 --report`. The comparison requires the local reference files under `bench/v17_misses_dz0j5bvj`. Per-object results stay in `data/decam_multi_season/bench/v17_single_e1_t+03-02_20261216/`.

## Validation harness: 12.9 minutes instead of 15.7 (15 December 2026)

Full-size run on the tuning tile (three layers, five seasons, 8 fake rounds, 31 noise runs, three versions). Validation 5 took 15.7 minutes for the same work on another tile, partly because its star files were not cached yet. All 111 searches with a saved reference gave the same candidates, and the fake maps are the same byte for byte.

| Change | Effect |
|---|---|
| `psf_stamps.py`: read each star file once, open the mask file only for fakes on masked pixels, shorter thread switching in the hook | one fake round of maps 43 s → 29–35 s |
| `order=` in `search_v17` and `search_v18`: shuffle nights through an index, not by copying 4 GB of maps | 1.3–2.8 s saved per noise run |
| `harness.py`: load and mask each fake round once for all versions | about 3 s per fake round |

Where the 774 s go now: building maps 289 s, `v18` about 290 s (6.6 s per noise run), `v17` about 90 s, `v10_baseline` about 55 s, the rest loading and masking.

**Tried, no gain:**

- Building two or three layers at once, or building maps while the GPU searches. One build already uses 6 GB and most of the CPU. With 16 GB of memory the Mac swaps, and swap also eats the disk reserve.
- Rewriting the `v18` linker without changing its results: constant night counts, cheaper rounding, sharing per-night numbers, a parallel merge, less threadgroup memory. All left one pass at about 0.95 s. About half of the time is the second part of stage 1, reading the nights of the far seasons, where the trial paths spread over the widest area.

**Not tried, would change the detector:** link 2015–2017 once and try the five line-of-sight speeds only on what survives, when 2014 and 2018 are added. At 200 AU and 0.44 AU a year, ignoring that speed leaves 0.01 arcsec rms within 2016, 0.24 over 2015–2017 and 0.94 over all five seasons. It needs tuning and its own validation.

## Exact speed-ups in `v17` (14 December 2026)

Three exact optimizations (verified bit/float-identical to `v17_tier1` on `e1_kbo`, `908 == 908` candidates) cut `v17_tier1` search and map-build times below `v10_baseline`:

1. **Function-constant Metal anchor scan (`linker_gpu.metal:score_pruned_u8_k`, `linker_gpu.py:scan_anchor_gpu`):** Uses `MTLFunctionConstantValues` (`1 <= NIGHTS <= 24`), `threadgroup` coarse caching (`tg_c[64 * 24]`), full loop unrolling, and tighter `(2, 1)` track grouping for `n >= 10` nights.
   - `8`-night `e1_kbo` anchor scan: `0.511 s -> 0.459 s` (`max_diff = 0.00`, `arg_eq = True`).
   - `14`-night PSF-correlated map (`488,862` tracks): `5.567 s -> 1.137 s` (**4.9× faster**, `max_diff = 0.00`).
2. **Multi-threaded C static-residual mask (`linker.c:mask_static_accum_layer` / `mask_static_apply_layer`, `star_mask.py`):** Replaced the pure-NumPy night loop with 8-thread C row-chunks.
   - `e1_kbo` 3-layer clean map: `2.61 s -> 0.221 s` warm (**11.8× faster**).
3. **GPU median map building (`scripts/common/v16_process.py`):** Used in `scripts/attic/evaluate_v17.py` whenever all bands have `<= 32` exposures (all 8 Evaluation 2 tiles had `max_band <= 28`).

Observed median per-search times in Evaluation 2 (`v17_tier1` vs `v10_baseline`, including map masking):
- 1-season 9n (`s1 t+00+02`): `0.99 s` vs `3.84 s`
- 2-layer 8n (`x1`/`x2`, 4 tiles): `1.46–1.71 s` vs `2.82–3.22 s`
- 2-layer 14n (`c3 t+04-04`): `3.73 s` vs `5.21 s`
- 3-layer 5-season (`e1 t+03-02`, `e1 t+04-02`): `3.60 s` / `2.97 s` vs `3.36 s` / `3.21 s`

## Exact evaluation-harness speed-ups (14 December 2026)

Two additional zero-approximation speed-ups cut the `57.0 min` Evaluation 2 runtime (verified bit-for-bit identical):

1. **Per-CCD empirical PSF cache + skip empty CCDs (`psf_stamps.py:save_star_library`/`load_star_library`, `prepare.py:HOOK_TEMPLATE`):** Extracts each CCD's `StarLibrary` once into `data/decam_multi_season/bench/.psf_cache/` and skips CCDs with no fakes.
   - `e1_kbo` `2016` fake build: `11.77 s` cold → `9.05 s` warm (`max_diff = 0.0` on `psi`, `phi`).
2. **In-memory batched `v10_baseline` shuffles (`controls.py:run_detector_shuffles_batch`, wired into `evaluate_v17.py`):** Runs all 30 shuffles in one Python/Metal session via an in-memory `_MemNpz` wrapper, eliminating 30 `shuffle.npz` disk writes and 29 subprocess/Metal cold starts per tile.
   - `e1_kbo` `2016` 30 shuffles: `85.7 s` projected (`3 × 2.86 s` measured) → **`31.68 s`** (`1.06 s/shuffle`, **2.7× faster**, bit-for-bit identical scores on 3-shuffle check).
- **8-tile Evaluation 3 total wall time:** **`44.9 min`** (`build 19.9m`, `v10_ctrl 5.3m`, `v17_ctrl 7.8m`) vs **`57.0 min`** in Evaluation 2 (`build 26.7m`, `v10_ctrl 10.8m` + `7.1m` I/O, `v17_ctrl 7.7m`).

## GPU preparation and pooled controls, 14 December 2026

**GPU star removal, used in Evaluations 2 and 3.** `scripts/common/v16_process.py`. `v10_process.py` silently uses the CPU above 16 exposures per filter, which affects X1, X2, X3 and C3. Maps are identical on X1 `t+02+01`, C3 `t+03-04` and E1 `t-04+04`. The 2015/2017 maps take 8 s instead of 19 s on X1 and 5 s instead of 11 s on C3. E1 does not change. Above 32 exposures it stops with an error. The current harness selects v16 directly. Tests: `test_v16_process.py`.

**Five control runs per tile, pooled over similar tiles:** `scripts/attic/pooled_controls_test.py`, with the rule fixed before the night run (`data/decam_multi_season/multiseason/pooled_controls_rule.json`). It passed all four checks, but it helps less than hoped:

- 59 of 100 tiles can be pooled. Held-out false alarms are 3.4 per deg² (target 5), the median cutoff moves by +0.05, and one tile is above 15 per deg² (X1 `t+03+01`, 22).
- It fails for the five-season E1 tiles: 29 of 30 keep their 31 runs, because one noisy tile in each group pushes the shared cutoff above 10.
- It would save about 28 of the 108 minutes. Shared cutoffs would drop 5 of the 18 detections in [night-search.md](night-search.md) and add a peak on 3 other tiles.

## X2 short-stack Metal benchmark on E1 (16 December 2026)

[Reproduce](../scripts/x2_shortstack/README.md#full-tile-metal-benchmark) ·
[Recovery and losses](tuning.md#x2_shortstack-full-tile-recovery-16-december-2026).
Exploratory Apple M5 run on retired E1 t-04+02. One 10′ square (1,141²
midpoints, 0.526″ sampling), 15 exposures, 175 distances between 500 and
800 AU, three transverse directions, 525 trajectories per midpoint. Same
clipped maps in all runs. The CPU baseline is the existing single-threaded
C short-stack kernel. No comparison with v17/v18 was made.

| Run under data/x2_shortstack | Clean scan | Median planted scan (4 maps) | Relative scan speed |
|---|---:|---:|---:|
| cpu_eq80uqul | 13.737 s | 13.714 s | 1× |
| metal_ido5z1qk during CPU controls | 0.231 s | 0.217 s | 63.2× |
| metal_l1m_1yqg with CPU benchmark idle | 0.200 s | 0.196 s | 70.1× |

The last run took 0.186–0.203 s per planted scan, including weight checks,
buffer transfers, dispatch, synchronization and CPU winner replay. Separate
times were 0.872 s Metal setup and 5.97 s for all control scans including
reordering. Preparing the full_r5w2aa3u fixture took 35.3 s once, including
native injections and map creation for all five maps. Scan time excludes
file I/O, template generation, peak extraction and matching.

Both Metal runs agree with CPU on all 6,509,405 scores and winning indices
across five maps, all 31 control maxima and every recovered injection.
The first sandboxed GPU initialization failed without a device and stopped.
Direct GPU runs and the explicit GPU parity test passed. No CPU fallback.
