> Archived 14 December 2026. This describes work up to 12 December and is kept for its results and reproduction commands. For the current state run `python3 scripts/status.py` and read [AGENTS.md](../../AGENTS.md).

# Current handoff — 12 December 2026

The archive downloads and seven-candidate verification finished. No download jobs remain. The [V10 pilot](../../scripts/V10.md) also finished, including both M5 benchmarks and mixed-device evaluation. See [progress](../../PROGRESS.md). The instructions below are historical.

---

# E1 cross-season handoff

12 December 2026, 14:25 CET. Project root is /Users/souhhcong/Projects/tno-search.

The user approved building and running automatic cross-season follow-up for seven E1 candidates. Finish the real run and report results and cost. Keep coordinates and candidate records local, keep 20 GB free, leave E2 reserved and MPC submission manual. Use the uv-managed .venv/bin/python from project root.

## Resume here

Two download-only sessions were running at handoff. Session 15408 runs scripts/cross_plan.py --fetch for 2015/2017. Session 7751 runs scripts/cross_plan.py --reserve --fetch for 2014/2018. No analysis job is queued. Check processes if session handles are unavailable. Avoid launching a second fetch on the same files.

```sh
ps -ax -o pid=,command= | grep '[c]ross_plan.py'
du -sh data/cross_season/raw
tail -5 data/cross_season/events.jsonl
.venv/bin/python -B scripts/cross_season.py --plan
```

557 MiB locally at handoff including temporary transfers. 798 adjacent and 730 reserve image/mask files still missing, zero logged download errors. A large request writes many CCDs only when its entire temporary file arrives. The estimate of about 4.5 GB total is provisional.

After both fetches exit, run the following. It skips cached images and can retry missing public archive downloads. Omit --fetch for a fully offline run with a complete cache.

```sh
.venv/bin/python -B scripts/cross_season.py --fetch
```

If the adjacent download finishes first, run with --adjacent-only offline while the reserve downloads. Wait for that analysis to finish before running the full command. Maps are checkpointed. Check data/cross_season/<name>/<stage>/prepare.log if preprocessing fails. Inspect REPORT.md, results.json, per-stage score.json and cutouts.png under data/cross_season. Verify actual nights, masks, sign controls and scores, then rerun offline to check cache reuse. Record findings in PROGRESS.md and scripts/v9/README.md. No real cross-season verdict yet.

## Interpretation

- V9.1 review source is data/v9/accuracy/review.json. Best extra-date 2016 support was t-04+02_0 at +2.095, unconfirmed. Frozen queue in data/cross_season/queue.json has three high, three medium, one low. All seven get 32 exposures on eight adjacent nights. Only high priority gets 34 reserve exposures on eleven nights. Dates are a sample of E1, not exhaustive.
- scripts/cross_archive.py handles public exposure IDs, masks and cache. cross_plan.py merges duplicates and selects detector footprints. cross_maps.py stages V9 processing. scripts/v9/code/s2_process.py and scripts/v9_link.py now support shifted map origins. cross_season.py scores and writes reports. cross_fit.py screens cached SkyBoT epochs and attempts an exploratory bound two-body fit to coarse peaks for passing links. Check large catalogue uncertainty overlaps separately from close matches.
- Adjacent search profiles drift within 50 arcsec/year, using discovery consistency and transverse speed constraints. Requires five usable nights including two on each side, score at least 6.5 and at least 4 after dropping the strongest night, plus morphology check. Scores optimized over trials are not Gaussian significance. Reserve uses the fixed accepted prediction or the original discovery trajectory if the adjacent search fails. No reserve optimization. No submission-quality orbit or automatic submission.
- Verified 49 tests passed with .venv/bin/python -B -m unittest discover -s scripts. scripts/v9_link_test.py recovered 88 accurate links in 135 eligible injected cases, one inaccurate acceptance, zero passing blank or inverted links. Logs under data/cross_season. Shifted-map smoke test on cached public frames produced eight nights, score 3.54, no link. data/cross_season/smoke is a test position only. Real candidate maps, reserve outcomes and final report are still unverified.
