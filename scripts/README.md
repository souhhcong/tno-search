# Running detector checks

Run commands from the project root. The [setup guide](../README.md) lists dependencies. The CPU suite uses synthetic inputs and temporary directories. Checks that require external catalogue records or cached images can skip when those files are absent.

```sh
.venv/bin/python -B scripts/check.py
.venv/bin/python -B scripts/decam_multi_season/harness.py --help
```

## Prepare a comparison

1. Use synthetic inputs or development tiles for exploration. Keep the E2 field sealed. Reserve independent tiles for validation and evaluation. Record any tile used for tuning in [the development register](decam_multi_season/development.json).
2. Copy [the synthetic example](decam_multi_season/plans/example.json) to a new local plan. Replace its placeholder positions, paths and selection rule. Explain the independent fields, coverage, number of tiles and effect being tested. Set pass criteria before examining results.
3. Supply a local image manifest, raw images and masks for each layer. Check completeness before running the harness. Use at least four distinct main seeds per tile for 600 simulated objects. Near-distance rounds require separate seeds. New runs use KBO colours, gravity and light-time matching.
4. Run the commands below with your plan. Checking can read FITS headers and create links. Freezing records the inputs, code hashes and criteria. The run compares detectors on the same simulated objects and shuffles at matched false-alarm rates.

```sh
.venv/bin/python -B scripts/decam_multi_season/harness.py check PLAN
.venv/bin/python -B scripts/decam_multi_season/harness.py freeze PLAN
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/harness.py run PLAN
.venv/bin/python -B scripts/decam_multi_season/harness.py report PLAN
```

The same run command resumes an interrupted test. A completed run is locked. Reporting rescores saved outputs without replacing the frozen verdict. Report gains and losses. Evaluate on fresh tiles only after validation passes.

## Local resources

- Use `scripts/status.py` to check jobs and disk before editing running code or starting heavy work. Keep 20 GB free. GPU failures stop the detector.
- The optional cache uses rclone with a configured remote (`TNO_RCLONE_REMOTE`, default `tnodrive:tno-search`). Inspect `scripts/common/image_cache.py --help` first. Preview transfers with `need PATH --dry-run`. A real restore can evict verified local copies under space pressure.
- The optional inventory command reads your own `data/decam_multi_season/multiseason_v17/tiles.json`. Check independence and image availability separately.
- To build the optional catalogue fixture, place DES orbit data in `data/decam_single_season/validation_s1/` as described by `make_fixture` in [path_check.py](decam_multi_season/path_check.py). Then run `.venv/bin/python -B scripts/decam_multi_season/path_check.py fixture`.
