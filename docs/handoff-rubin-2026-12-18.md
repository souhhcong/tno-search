# Handoff: Rubin alert linking, 18 December 2026

Status note for the next session. Details and every number: [rubin.md](rubin.md), sections from "Deep-drilling fields after
survey_2" onward. Rules: [AGENTS.md](../AGENTS.md). Nothing below is committed.

> **Policy update (18 Dec 2026):** Per [AGENTS.md](../AGENTS.md), agents have broad autonomy on Rubin work too. The frozen `survey_2`/`survey_3` restrictions below (code/plan locks, single-attempt/no-inspect rules, commit gates) are historical context and optional tooling, not mandatory constraints. The required bar is independent verification of any claimed Rubin detection, plus keeping credentials and unpublished leads local.

## Where things stand

- **survey_2 failed validation on 17 December**: a deep-drilling patch (382, EDFS) hung. Its validation sky (159 patches)
  was then retired to development sky, with the user's yes. On 18 December the user also retired the remaining
  114 historical Rubin patches (348.2 deg²) for exploratory linking. They cannot count toward validation or
  evaluation. The original sealed run products remain closed. Never edit `scripts/rubin/plans/survey_1.json` or `survey_2.json` or their hashed code
  (`survey_link verify --plan scripts/rubin/plans/survey_2.json` must say "all frozen hashes match").
- **The revised method passes all five criteria on development sky** (a dry run, not a validation). It uses
  `survey_merge --window all` with a night merge, every night within 20 days as early nights, and the GPU speed-ups. Results:
  - recovery 853/853 eligible objects out of 3,000 injected, 100% at every distance with no mixed links;
  - brightness rule kept 100% of injected and 96.2% of known links;
  - 0 chance links (shuffles and negative control);
  - known TNOs 26 of 26;
  - every patch complete.
- **Speed:** the five-criteria run takes about 7 minutes on the 825 deg² of development sky (65 min with NumPy). Every
  speed-up gives the same links as the NumPy run on every patch (`merge_win_gpu_dev` against `merge_win_dev`).
  Production needs only the real-alert search, about 22 s for that sky.
- **Exploratory findings since the failure** (all in rubin.md):
  - the S/N-scaled astrometric error changed nothing;
  - the six-night window missed 8–11% of injections, and the wider window fixes that;
  - injected noise matches known TNOs' real scatter;
  - an ice-giant planet mostly vanishes from these alerts (methane in i and z), and the current brightness rule rejects
    64 of 77 recovered objects, while a per-band rule keeps all 77 (78 eligible of 3,000);
  - the one real four-night link on development sky is most likely chance (COSMOS, r magnitudes 0.83 apart).

## Survey_3 frozen on 18 December

The user approved all five decisions. See the [protocol](../scripts/rubin/plans/survey_3.md) and
[plan](../scripts/rubin/plans/survey_3.json). Check the freeze using
`.venv/bin/python -B -m scripts.rubin.survey_3 verify`. No new data have been bound.

1. The [Fink export](../scripts/rubin/plans/survey_3_draft.md) was approved on 18 December 2026.
   It covers 18 December 2026 through 31 March 2027, about 0.5 GB with
   a cumulative 1 GB file cap.
2. The first eligible monthly prefix needs at least 15 eligible known TNOs per split. Bind once,
   then validate once. Evaluation requires a pass. Production requires a passing evaluation and approval.
3. Committing these files requires approval.

## Code added (untracked) and what it is for

| File | Purpose |
|---|---|
| `scripts/rubin/night_merge.py` (+ `test_night_merge.py`) | merges a mover's repeat detections within a night (deep fields) |
| `scripts/rubin/survey_merge.py` | development runner: steps, variants, `verdict`, `same` (compare runs including shuffle identities and missing patches), `hard`, `--into`, `--force` |
| `scripts/rubin/rubin_link_snr.py` (+ test) | weighted linker; `--window all` anchored subsets; `GPU_CHI` fast path with per-window cache |
| `scripts/rubin/rubin_chi_gpu.py`, `rubin_chi_metal.m/.metal` (+ `test_rubin_chi_gpu.py`) | GPU χ² thinning, fit pre-check (GPU or float64), ordered neighbour search; close calls decided in float64 |
| `scripts/rubin/golden.py` | frozen per-stage reference (`data/rubin/survey_link/golden/`, read-only, 117 MB) |
| `scripts/rubin/brightness.py`, `brightness_scan.py` (+ test) | brightness rule with colour allowance τ; scan on shuffles, injections, known |
| `scripts/rubin/known_trends.py` | known TNOs against distance, extended to 180–2000 AU |
| `scripts/rubin/ddf_bench.py`, `chi_parity.py` | synthetic deep-field bench; real-patch equivalence and timing |

Modified: `docs/rubin.md`, `scripts/README.md`, `scripts/check.py` (new tests registered). Outputs:
`data/rubin/survey_link/{merge_dev, merge_win_dev, merge_win_gpu_dev, golden, ...}`.

The audit rerun is in `merge_win_audit_dev`. The five unchanged steps (including `inj600h`) reproduce all
772 reference patch outputs for links and controls. Compare with `same --step TAG` separately for each of
`pos`, `neg`, `known`, `inj600` and `inj600h`. A whole-directory comparison correctly fails against the old
colour sets because their inputs and step names changed. Use `planet_injections.py` and the `inj600h_v2_*`
steps for colour work. Use `fink_month.py` for the monthly file cap if a transfer is approved.

## How to check a change

- **Speed-up (results must not change):** run these in order.
  1. `.venv/bin/python -B -m scripts.rubin.golden check --stages` (8 s)
  2. `golden check` (73 s)
  3. `golden check --slow` (adds COSMOS, about 3 min)
  4. A full rerun into `merge_win_gpu_dev` with `--force`, then
     `survey_merge same --window all --into merge_win_gpu_dev --against merge_win_dev`
- **Method change (results meant to change):** run the full dry run and `survey_merge verdict --window all`. If the
  change is adopted, record a new golden set; `record` refuses to overwrite the old one.
- **Always:** `nice .venv/bin/python -B scripts/check.py` and the GPU tests
  (`.venv/bin/python -B -m unittest scripts.rubin.test_rubin_chi_gpu scripts.rubin.test_rubin_link_snr`, about 3 s).

## Possible next steps (none started)

- Use the approved monthly exports once each month is complete. Keep frozen dependencies intact.
- Near-band merge over-merges in COSMOS (461,769 → 184,516 detections). Investigate only in a future version.
- Slow 2000 AU movers lose 13–23% of objects to Rubin's 1″ association. A looser one-night filter is untested.
- Further speed: COSMOS known now takes 163 s. Profile again before choosing anything.
