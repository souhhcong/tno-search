# Choosing an experiment

[Project rules](../AGENTS.md) govern data access and approval. These steps cover the multi-season DECam detector. Survey-specific pilots use their own documented samples and independent checks.

## Explore without spending fresh sky

Use the retired development pool in [development.json](../scripts/decam_multi_season/evaluate/development.json), which supports both individual tiles and field-level entries (e.g. `"c2"`). Use `dev_tiles.py` (or `bench_run.py retire`) to inspect or add entries. Finish multi-regime sanity checks and tuning on retired tiles before spending fresh sky. Never return a development tile to the independent pool.

Edit active modules in place and rely on Git commits for provenance instead of copying or monkey-patching versioned `vNN_*` wrappers to satisfy legacy per-file hash lists.

For fast paired iteration on retired tiles, use [bench_run.py](../scripts/decam_multi_season/evaluate/bench_run.py):

```sh
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/evaluate/bench_run.py dev --cand v27_three
```

By default `dev` runs a 3-tile multi-regime suite (`e1_t-04+02`, `s1_t+00+02`, `x3_t-03-04`) with 2 fake rounds per band and 10 shuffles, and caches the reference arm under `data/decam_multi_season/bench/_ref_cache/` so subsequent candidate tweaks skip re-running the reference. Label these results exploratory and keep them out of promotion claims.

For an exact optimization of the v17 night search, use the [speed-parity set](speed.md#speed-parity-set). `parity_set.py check --quick` checks three rounds while you iterate; a full `check` covers all 15 rounds and must pass before a speed claim. Skip fresh-sky holdouts for pure engineering or exact-parity changes. For near-exact map/kernel refactors, check pixel and score deltas on retired tiles first and only spend fresh sky if recovery or false-alarm behavior could change.

## Test a finished change

1. Run `.venv/bin/python -B scripts/decam_multi_season/evaluate/bench_run.py inventory` for a metadata shortlist. Check prior experiments, overlap, seasons and image availability independently. Select on coverage and the hypothesis before examining outcomes.
2. Run **one frozen holdout** on fresh sky (merging the former validation and evaluation stages) once development on retired tiles is finished. A separate fresh validation stage is only warranted when selecting among multiple competing variants on fresh sky or gating an expensive new download; otherwise, splitting one frozen test reduces statistical power and consumes scarce external tiles without statistical benefit. If the holdout fails and is inspected to diagnose or fix the issue, retire those tiles with `bench_run.py retire` and test the revised version on fresh sky. In `pick_rule` justify the number of tiles, independent fields, coverage, effect worth detecting and limits on generalization. Retain regression checks. For v18 test 180–250 AU against v17 as well as the baseline. Single-season tiles only check parity. If coverage is insufficient, limit the conclusion or obtain more data.
3. For new paired holdouts, use one command with [bench_run.py](../scripts/decam_multi_season/evaluate/bench_run.py):

```sh
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/evaluate/bench_run.py holdout PLAN.json
```

`holdout` validates the plan, checks retired tiles and disk reserve, records Git provenance (`HEAD`, branch, clean/dirty status) in `freeze.json`, runs alternating paired arms with per-round resume, and writes `report.json` and `report.md`. Commit code changes before running so `freeze.json` points to a clean Git commit (or pass `--allow-dirty` for exploratory runs). Keep `README.md` as the short current-state dashboard and rely on each run's generated `report.md`/`report.json` rather than manually transcribing tables across multiple `.md` files.

Older plans (like [Validation 5](../scripts/decam_multi_season/plans/validation_5.json)) ran with `harness.py`, now [deleted](../scripts/attic/README.md#deleted-experiments).

Resume interrupted work with the same command. Completed runs are locked. Record every frozen check and both gains and losses. Release pins after use and leave eviction to the cache. Complete [image preflight](data.md) if a tile needs a Drive restore or archive download.

## Inspect previous results

[results.csv](results.csv) has one row per method in each main test, shown by `scripts/results.py`. `holdout` adds its own rows. Add a row for every other run that measures fakes found, false alarms or run time, failures included, and leave a cell empty when the number was not recorded.

Read the run's `report.md` or `report.json` first. `status.py` shows Git provenance for new `holdout_*` runs and compares per-file hashes for older freezes after resolving known moves. Never rewrite a freeze to clear a warning. For read-only rescoring, use `bench_run.py report FOLDER`. A rescore cannot replace an independent holdout test.
