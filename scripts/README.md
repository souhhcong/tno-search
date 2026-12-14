# Which scripts are live

About 50 of the 300 Python files here are in use. Start from this list, not from a search through the folder.

| Task | Script |
|---|---|
| See what is running and what passed | `status.py` |
| Run the quick tests | `check.py` |
| Tune on E1 `t-04+02` | `bench/tile5.py`, `bench/v17_bench.py` |
| Validate or evaluate a version | `bench/harness.py` with a plan from `bench/plans/` |
| Search real sky | `multiseason_search_v17.py` |
| Follow up detections on unused images | `bench/fresh_images.py`, `bench/unused_images.py` |
| Restore or free images | `image_cache.py`, `drive_bundles.py` |
| Rubin alerts and known objects | `rubin_*.py`, `bench/rubin_*.py` |

## The current detector (v17)

| File | Job |
|---|---|
| `bench/v17_search.py` | the search, its settings (`V17Config`) and the orbit linker |
| `bench/v17_gpu.py`, `bench/v17_metal.*` | the GPU scan |
| `bench/v17_clean.py`, `bench/v17_kernel.c` | masks fixed residuals such as star halos |
| `bench/v17_bench.py` | named settings (`PRESETS`) and the tuning runs |
| `bench/v13_multiseason.py`, `bench/v13_gpu.py` | older, but v17 uses `SeasonLayer` and other parts of them |
| `v16_process.py`, `v10_process.py` | turn raw images into nightly maps |
| `bench/prepare.py`, `bench/orbits.py`, `bench/psf_stamps.py` | make fakes and put them in the raw images |
| `bench/controls.py`, `bench/metrics.py` | shuffled controls, cutoffs and depths |

## Traps

- `refine.py`, `s2_common.py` and `fast_stack.py` exist both here and in `v9/code/`, and the first two differ. v17 uses the `v9/code/` copies, because that folder comes first on `sys.path`.
- Do not edit `v9/code/` or `v10_*.py`. Add a new version beside them.
- Map building starts new Python processes during a run, so editing a file it uses changes a search that is already running. Check `status.py` first.

## History

`v2/`–`v8/` and the `known_*`, `kbmod_*`, `validation_*`, `ztf_*`, `plane_*`, `s1_*`, `s2_*`, `a_*`, `p9_*`, `modal_*`, `v9_*` and `decam_*` scripts are from earlier searches. Some are still imported: `v5/measure.py`, `v4/long_search.py`, `v9_motion.py`, `v9_rank.py` and `v9_search.py` among them. Check for imports before moving one.

`bench/evaluate.py`, `evaluate_v17*.py` and `validate_v17*.py` ran the past tests. Keep them until nothing imports them, but use `bench/harness.py` for new ones. Its scoring gives the same numbers as the old scripts on Evaluation 3 and Validation 4. Its `run` step has not been used on real images yet, so rehearse it on the tuning tile first.
