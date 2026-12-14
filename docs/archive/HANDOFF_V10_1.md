> Archived 14 December 2026. This describes work up to 12 December and is kept for its results and reproduction commands. For the current state run `python3 scripts/status.py` and read [AGENTS.md](../../AGENTS.md).

# TNO search handoff · 12 December 2026

**Update:** the FITS experiment proposed below is done, see [V10.2](../../scripts/V10_2.md). It also replaced the mid-run CPU fallback with one Metal retry. [V10.3](../../scripts/V10_3.md) has the latest timings.

V10.1 is complete. No pending benchmark or download needs resuming. The job instructions in [HANDOFF.md](HANDOFF.md) are historical.

## Start here

The next proposed experiment is to speed up FITS reads on the M5. It has not been started. Work from /Users/souhhcong/Projects/tno-search with the uv-managed .venv/bin/python. Keep candidate records and coordinates local, leave E2 untouched for independent validation, maintain 20 GB free and keep MPC submission manual. Allow 25 GB free before running the full V10 pilot.

1. Inspect the per-build profile.json files under data/v10_1 and the exposure loader in scripts/v9/code/s2_process.py. Split the combined FITS and masking timer into file reads, decompression and mask work. The combined stage used 84.93 overlapping worker seconds across three fields. A small fitsio 1.4.2 trial was slower on science images.
2. Benchmark bounded prefetch and worker counts against the current three-worker path using identical cached exposures. Track peak memory on the 16 GB Mac and repeat timings to separate disk cache effects. Compare total preparation wall time.
3. Enable a faster path only after verifying identical maps, injection catalogues, candidate files and evaluation results. Preserve automatic CPU fallback. Keep S1 for a check outside tuning.

## What shipped

New V10 discovery, follow-up and cross-season map builds automatically use Metal for background medians, Gaussian filtering and small temporal median stacks. Native C handles interpolation on CPU. V10_PREP accepts auto, cpu or metal and defaults to inheriting V10_DEVICE. Standalone V9 retains its original default. Completed V10 runs stay cached. Older cross-season maps may rebuild once after the source hash change.

On two E1 tiles and S1, preparation took 60.95 s versus 108.88 s on CPU, a 44% reduction. Each field was timed once. These measurements exclude network, trajectory search and evaluation. All compared files matched byte for byte. Both paths recovered 215 of 360 injected objects with 210 full-track matches. A real E1 follow-up map also matched under automatic Metal selection and CPU fallback. All 59 tests passed.

See [V10.1 implementation and reproduction commands](../../scripts/V10_1.md), [V10 pilot](../../scripts/V10.md) and [science results](../../PROGRESS.md). Inspect the saved evidence before rerunning benchmarks, which write to the same directories.

```sh
df -h .
cat data/v10_1/*/verified.json
tail -5 data/v10_1/tests.log
find data/v10_1 -name profile.json
```

## Science status

None of the seven E1 candidates gained convincing cross-season support. No new object is ready for MPC submission. Keep V9 as the recovery baseline. On 46 simulated tracks with five-year coverage, V9 matched 35 and V10 joint scoring matched 30, including two additional objects. Metal v3 accelerates trajectory generation and conditional distance fitting in batches of 64. Keep the initial motion fit on CPU because the experimental GPU solver changed four decisions.
