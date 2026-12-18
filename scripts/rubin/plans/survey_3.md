# Rubin survey_3 protocol

The [plan](survey_3.json) freezes the search, scoring, diagnostics and input selection before new data arrive.
The [runner](../survey_3.py) checks the plan checksum, this protocol, all listed code, the known-object
catalogue and the golden manifest. The future data get a separate one-time lock. Neither lock authorizes
a download, publication or production run. The [development evidence](../../../docs/rubin.md) supplies
context only. Survey_2 failed validation. Its evaluation sky stays sealed.

## Sample and input lock

Use only the new Fink catalogue export from 18 December 2026 through 31 March 2027 UTC, in calendar
months starting with the partial December. The approved method does not include approval for this transfer.
Use the fields in [the wide export](../../../docs/fink-wide-a.yml), without sky or flux cuts.
Require a completed export and matching official nightly totals for each month. Check dates using UTC,
and require unique source IDs across months. Use Rubin observing days for linking.

Assign the 64,800 one-degree RA and Dec cells by NumPy default_rng with master seed 2026121803.
The permutation value at the cell ID determines its side. Values below 32,400 are validation and the
rest are evaluation. Split rows before any association, background, footprint or visit-noise calculation.
Patch overlaps cannot add rows from the other side. A moving object can cross a cell boundary.
Independence is by sky cell, not guaranteed by object or observing night.

Take the earliest consecutive prefix of completed months with at least 15 distinct eligible known TNOs
on each side. Eligibility uses the frozen survey_2 known-object list, positive unflagged detections and
at least four distinct observing days within a 20-day window. Before locking, inspect coverage and
eligibility only. If insufficient, wait for more months. If March is still insufficient, stop and report.
Never relax the minimum or redraw the split. Bind both catalogues together before linking either side.
Record SHA-256 hashes for the original Parquet files, both isolated snapshots and the plan, plus the
nightly counts. Recheck the selected snapshot against the locked manifest before and after each run.

## Search and decisions

- Use Metal only, fixed 0.14 arcsec positional uncertainty, and the merged-night linker with rates
  34 arcsec/day for distant objects and 250 for the near known-object control. Try all anchored
  subsets within 20 days. Use up to six later nights within 150 days. Four-night results decide the
  outcome. Three-night results are diagnostic.
- Apply the per-band rule in brightness.py at infinite colour allowance to all steps including the
  twenty shuffles. Keep p ≥ 0.001. No repeated usable band gives p = 1.
- Use the master seed with separate stream IDs 10 and 11 for validation and evaluation.
  Run positives, negatives, 600 catalogue injections per distance (180, 250, 500, 1000 and 2000 AU)
  and known TNOs. Report harder injections and the three revised planet spectra (ice giant, neutral,
  red) separately. Apply colours before the detection threshold. Their recovery values do not affect
  the verdict. All eight steps must finish.
- Deduplicate across patches, preferring longer links then lower chi-square. Count the best clean link
  per eligible object for recovery and brightness. For contamination count all clean and mixed injected
  links after overlap removal. A merged member from another object or real background makes a link mixed.

All five criteria must pass on each split. Use integer counts and unrounded rates.

| Criterion | Requirement |
|---|---|
| Recovery | At least 90% of eligible injections recovered cleanly at each distance, with a nonempty denominator at each. At most 2% mixed among clean plus mixed links. |
| Brightness | Retain at least 95% of recovered injected objects and 90% of recovered known TNOs. |
| Chance | At most 0.5 kept four-night links per 1,000 searched deg² in each control. Sum over patches then average 20 shuffles. Use overlap-removed negatives. Weight searched cells by cosine of centre declination and require four nights in 20 days. |
| Known objects | Recover at least 80% of the eligible known TNOs. |
| Completion | Every expected patch output exists for every step. |

## Execution and failure policy

Before each split require all 28 development and synthetic parity comparisons, the Metal tests, the
two-cell worker fixture and the fast golden checks. A failed preflight blocks starting the attempt.
Validation runs once. Evaluation runs once, only after a passing validation on the same plan and
manifest. The attempt directory locks the run before the worker starts. A crash, interruption, lost
output or watchdog stop fails the attempt. An incomplete attempt without a verdict remains locked.
There are no retries. Keep all individual links and real-link counts in local sealed outputs. Report
only aggregate criteria and diagnostics. Do not inspect real candidates before evaluation passes.

There is no elapsed-time limit on a patch. Every 15 seconds the watchdog samples worker resident memory,
disk space and the count of completed night subsets and patches. Stop on 30 minutes without a completed
subset or patch, or below 20 GiB free. The stall threshold can flag an unusually expensive single subset.
Retain the watchdog log and report failures.

From the repository root, use `.venv/bin/python -B -m scripts.rubin.survey_3 verify` to check the freeze.
The separate commands `bind`, `validation` and `evaluation` are for later authorized work. The runner
has no download or production action.
