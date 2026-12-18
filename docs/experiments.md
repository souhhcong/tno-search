# Choosing an experiment

[Project rules](../AGENTS.md) govern data access and approval. These steps cover the multi-season DECam detector. Survey-specific pilots use their own documented samples and independent checks.

## Explore without spending fresh sky

Use E1 `t-04+02` first. Small fixtures, fewer seeds, simulated missing seasons and cached development maps are useful for debugging and timing. Label these results exploratory. Keep them out of recovery, depth and promotion claims.

For v18 use `V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v18_bench.py run` after image preflight. It pairs v10, v17 and v18 with KBO colours, gravity and light-time scoring. Give changed variants new output names. The older `tile5.py --tile e1_kbo` uses Sun-only motion and serves historical comparisons. Check each map’s adjacent `truth.json` metadata before reuse. Treat missing orbit labels on legacy maps as Sun-only. Keep different simulations in separate folders.

The [development register](../scripts/decam_multi_season/development.json) also lists retired tiles from [Evaluation 2](evaluation.md). Record a used tile there before diagnosing a failure or tuning on it. Retain the original result. Never return a development tile to the independent pool.

For an exact optimization of the v17 night search, use the [speed-parity set](speed.md#speed-parity-set). `parity_set.py check --quick` checks three rounds while you iterate. A full `check` covers all 15 rounds and must pass before a speed claim. It runs only the new code against saved reference fingerprints, so no fresh sky or v10 run is needed. After a deliberate change to scientific outputs, record a new reference only once the change has passed the detector protocol. For other code, compare the previous and new code on identical development inputs spanning affected regimes. Record hardware, timing, map and score differences, candidates and final decisions in [speed](speed.md). Exact parity permits a timing claim without another holdout. Any change in scientific outputs follows the detector protocol. Keep the production approval gate.

## Test a finished change

1. Run `.venv/bin/python -B scripts/decam_multi_season/harness.py inventory` for a metadata shortlist. Check prior experiments, overlap, seasons and image availability independently. Select on coverage and the hypothesis before examining outcomes. A prior night scan alone does not disqualify a tile. Using its result to guide development or selection does.
2. Validate once on fresh sky. After a pass, evaluate on a separate fresh sample. In `pick_rule` justify the number of tiles, independent fields, coverage, effect worth detecting and limits on generalization. Retain regression checks. For v18 test 180–250 AU against v17 as well as the baseline. Single-season tiles only check parity. If coverage is insufficient, limit the conclusion or obtain more data.
3. Copy the structure of [Validation 5](../scripts/decam_multi_season/plans/validation_5.json) into a new plan with a unique folder. Specify `"orbit_mode": "gravity"`, distinct positive seeds across main and near rounds per tile, and nonempty pass criteria. Use at least four main seeds of 150 fakes each. Compare the same injected objects and shuffles at five false alarms per square degree. See [simulation details](fakes.md).
4. Complete [image preflight](data.md) for each raw source before checking the plan. The harness can read FITS headers and stage links. Run the commands below from the repository root. Replace PLAN with the new plan path.

```sh
.venv/bin/python -B scripts/decam_multi_season/harness.py check PLAN
.venv/bin/python -B scripts/decam_multi_season/harness.py freeze PLAN
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/harness.py run PLAN
```

Resume interrupted work with the same frozen `run` command. Completed runs are locked. Record every frozen check and both gains and losses. Release pins after use and leave eviction to the cache.

## Inspect previous results

Read the original report first. `status.py` compares hashes after resolving known moves. A mismatch can mean changed code or an unresolved path. Never rewrite a freeze to clear a warning. For harness-native plans, `harness.py report PLAN` rescores saved outputs with current code read-only. A rescore cannot replace an independent validation. Earlier scripts retain their own report formats.
