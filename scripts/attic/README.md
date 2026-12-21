# Attic: scripts from earlier searches

Moved here on 16 December 2026 so that `scripts/` holds mostly live code. Nothing live imports or runs these files; the check covered every Python import, every `name.py` mention in code, the docs and the plans.

Do not start new work from these files. They are kept so that old results can be reproduced and old docs still make sense.

| Prefix | Earlier work |
|---|---|
| `a_*` | candidate A follow-up (`data/decam_single_season/candidate_a`, which stays on this Mac) |
| `plane_*`, `plane_blind.sh` | Milky Way single-image search (stopped) |
| `p9_*`, `fetch_exposures.py`, `vet.py`, `deep.py`, `probe.py` | NSC DR2 search of the Planet Nine region |
| `ztf_*`, `show_motion.py`, `one_night_orbits.py`, `orbit_track_frames.py`, `recovery_plan.py`, `ztf_shift_stack.c` | ZTF pilot and one-night candidates |
| `decam_diff.py`, `decam_search.py`, `decam_inventory.py` | DECam bulge pilot |
| `validation_gaia/horizons/sky/stamps.py`, `known_astrometry/compare/download.py`, `s2_compare.py`, `s1_blind_*.py` | checks from up to 12 December, described in [docs/archive/README_2026-12-12.md](../../docs/archive/README_2026-12-12.md) |
| `v9_accuracy/link_test/replay/seasons/summary.py` | V9 checks, described in [scripts/common/v9/README.md](../common/v9/README.md) |
| `e1_*`, `diagnose_recall.py`, `modal_compare.py`, `modal_patch.py` | one-off E1 and Modal checks |
| `bench_verify.py`, `cascade.py`, `evaluate_v17.py`, `evaluate_v17_v2.py`, `fresh_c1.py`, `holdout.py`, `pooled_controls_test.py`, `real_sky_gpu.py`, `runner.py`, `test_cascade.py`, `test_v17_sparse_trial.py`, `v14_combined_5season.py`, `v15_anchors.py`, `v17_fast_bench.py`, `v17_fast_parity.py`, `v17_single_injection.py`, `v17_sparse_trial.py`, `v17_wide_bench.py`, `v20_parity.py`, `v27_validate.py`, `v28_bench.py`, `v29_near.py`, `v30_near.py`, `v31_validate.py`, `v35_audit.py`, `v35_c1.py`, `v36_c1_grid.py`, `validate_v17_v2.py` | finished multi-season experiments and past test runs from `decam_multi_season/`, moved on 21 December 2026 |
| `evaluate.py`, `fresh_c2.py`, `fresh_images.py`, `fresh_v18.py`, `harness.py`, `kbo_images.py`, `more16_check.py`, `more16_fetch.py`, `multiseason_search.py`, `test_harness.py`, `test_old_detectors.py`, `test_v21_grid.py`, `test_v22_blocks.py`, `test_v22_field.py`, `test_v25_pool.py`, `test_v26_search.py`, `test_v27_bands.py`, `test_v33_cross.py`, `test_v34_report.py`, `tier3.py`, `unused_images.py`, `v12_native.py`, `v14_klip_paco.py`, `v14_learned_llr.py`, `v17_bench.py`, `v17_map_parity.py`, `v17_paired.py`, `v17_profile.py`, `v18_bench.py`, `v19_bench_maps.py`, `v21_compare.py`, `v21_grid.py`, `v22_blocks.py`, `v22_field.py`, `v22_paired.py`, `v22_support.py`, `v23_anchor_bench.py`, `v23_link_bench.py`, `v24_dev.py`, `v25_bench.py`, `v25_pool.py`, `v25_report.py`, `v26_bench.py`, `v26_report.py`, `v26_search.py`, `v27_bands.py`, `v27_bench.py`, `v28_radial.py`, `v32_evaluate.py`, `v33_cross_report.py`, `v33_cross_score.py`, `v33_report.py`, `v33_validate.py`, `v34_grid.py`, `v34_report.py`, `validate_v17.py`, `v25_pool.metal`, `v26_direct.metal`, `v26_local.m`, `metal_maps.md` | the rest of the finished multi-season experiments: v12–v18 tuning, v21–v34 speed and strip trials, the old validation harness and one-off lead checks. Moved on 21 December 2026, once the live code no longer borrowed from them |

## Running one

Paths inside these files still say `scripts/NAME.py`, and many find their imports next to themselves. Move the file back first, run it from the project root, then move it here again:

```sh
git mv scripts/attic/NAME.py scripts/ && .venv/bin/python -B scripts/NAME.py ...
```

Multi-season scripts go back to `scripts/decam_multi_season/` instead of `scripts/`. Commands for them in the docs and in their own docstrings assume that folder. Many of them import each other and live modules that have since changed, so it is easier to check out the last commit where they all ran:

```sh
git worktree add ../tno-search-old b122ca0
```
