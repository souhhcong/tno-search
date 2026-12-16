# Speed-ups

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

1. **Function-constant Metal anchor scan (`v17_metal.metal:score_pruned_u8_k`, `v17_gpu.py:scan_anchor_gpu`):** Uses `MTLFunctionConstantValues` (`1 <= NIGHTS <= 24`), `threadgroup` coarse caching (`tg_c[64 * 24]`), full loop unrolling, and tighter `(2, 1)` track grouping for `n >= 10` nights.
   - `8`-night `e1_kbo` anchor scan: `0.511 s -> 0.459 s` (`max_diff = 0.00`, `arg_eq = True`).
   - `14`-night PSF-correlated map (`488,862` tracks): `5.567 s -> 1.137 s` (**4.9× faster**, `max_diff = 0.00`).
2. **Multi-threaded C static-residual mask (`v17_kernel.c:mask_static_accum_layer` / `mask_static_apply_layer`, `v17_clean.py`):** Replaced the pure-NumPy night loop with 8-thread C row-chunks.
   - `e1_kbo` 3-layer clean map: `2.61 s -> 0.221 s` warm (**11.8× faster**).
3. **GPU median map building (`scripts/common/v16_process.py`):** Used in `scripts/decam_multi_season/evaluate_v17.py` whenever all bands have `<= 32` exposures (all 8 Evaluation 2 tiles had `max_band <= 28`).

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

## Two speed-ups, 14 December 2026 — not yet used in a search

**Star removal on the GPU for up to 32 exposures:** `scripts/common/v16_process.py`. `v10_process.py` silently uses the CPU above 16 exposures per filter, which affects X1, X2, X3 and C3. Maps are identical on X1 `t+02+01`, C3 `t+03-04` and E1 `t-04+04`. The 2015/2017 maps take 8 s instead of 19 s on X1 and 5 s instead of 11 s on C3. E1 does not change. Above 32 exposures it stops with an error. To use it, set `decam_multi_season.prepare.V10_PROCESS`. Tests: `test_v16_process.py`.

**Five control runs per tile, pooled over similar tiles:** `scripts/decam_multi_season/pooled_controls_test.py`, with the rule fixed before the night run (`data/decam_multi_season/multiseason/pooled_controls_rule.json`). It passed all four checks, but it helps less than hoped:

- 59 of 100 tiles can be pooled. Held-out false alarms are 3.4 per deg² (target 5), the median cutoff moves by +0.05, and one tile is above 15 per deg² (X1 `t+03+01`, 22).
- It fails for the five-season E1 tiles: 29 of 30 keep their 31 runs, because one noisy tile in each group pushes the shared cutoff above 10.
- It would save about 28 of the 108 minutes. Shared cutoffs would drop 5 of the 18 detections in [night-search.md](night-search.md) and add a peak on 3 other tiles.
