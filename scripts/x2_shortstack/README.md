# x2_shortstack

Exploratory CPU and Metal discovery prototype for Planet X2. Separate from v17/v18.
Use only synthetic data or retired development tiles. Outputs stay in
`data/x2_shortstack/` under unique demo and run directories.

From the repository root, run the synthetic example and the tests.

```sh
demo=$(.venv/bin/python -B scripts/x2_shortstack/demo.py)
.venv/bin/python -B scripts/x2_shortstack/search.py --device cpu "$demo/planet.npz"
.venv/bin/python -B scripts/x2_shortstack/search.py --device cpu "$demo/noise.npz"
.venv/bin/python -B -m unittest discover -s scripts/x2_shortstack
```

The two cutouts share the same Gaussian noise. One also contains a 600 AU
Keplerian source at pixel (403, 48) at the middle of a 28-day span.
The search uses only the images and observation metadata.

## Cutouts

Supply one NPZ with one row per exposure, sorted chronologically.

- `mjd` gives UTC exposure midpoints and `night` gives nondecreasing local
  observing-night identifiers. Use the same identifier across midnight UTC.
- `ra`, `dec` are scalar ICRS degrees at pixel (width//2, height//2).
  The tangent plane has east along increasing x and north along increasing y.
  `pix` is the common positive arcseconds per pixel. Reproject first.
- `images` and `ivar` are [exposure, y, x] registered difference images and
  inverse pixel variances. Use zero weight for masks. `psfs` contains one
  centered odd-sized PSF stamp per exposure, scaled to the counts expected
  for a common unit of flux including filter colour and throughput.
- Alternatively provide `psi` and `phi` cubes of matched-filter numerators
  and inverse flux variances. These take precedence. Do not supply nightly
  coadds as individual exposures.

## Search and limitations

Each start time gets the longest available window up to 4, 8, 16 or 28 days
in the 200–300, 300–400, 400–500 or 500–800 AU bands respectively.
Require the field within 30 degrees of opposition at the window midpoint.
The inverse-distance spacing targets 0.1 arcsec half-step reflex mismatch
at the endpoints. At each distance, use prograde angular momentum for
q=200 AU, a=425 AU and three transverse corrections. Propagate linearly
in heliocentric space and subtract Earth's position at each observation.

Search the central square (default `--radius 12` pixels on either side).
Include enough surrounding input for the moving source and PSF at every
epoch. A trial needs valid samples in seven exposures on three distinct
nights. Each window keeps local maxima of sum(psi)/sqrt(sum(phi)) over
motion trials above the reporting cut (default `--threshold 8` inclusive).
The JSON gives zero-based midpoint pixels, trial distance, transverse
branch, and input row interval [start, stop). Overlapping windows can
repeat a lead. A trial distance is not an orbit fit.

The score assumes independent noise. No calibration, full gravity or
light-time fit, multi-window linkage, or follow-up on withheld epochs is
implemented. A smoke test cannot establish depth or false-alarm rate.
See the [cadence forecast](../../docs/hsc-deep-plan.md#decam-short-stacking-windows-for-planet-x2-16-december-2026)
and [experiment protocol](../../docs/experiments.md) before further tests.

## Retired DECam pilot

See [results and limitations](../../docs/tuning.md#x2_shortstack-on-retired-e1-16-december-2026).
The following steps are independent of the synthetic demo. Use only after
checking job status. The preparation step requires all 240 files already local.
It pins the tile and copies a masked region plus measured star stamps for each
selected exposure. No other tile is supported. Keep the resulting files local.

```sh
.venv/bin/python -B scripts/common/image_cache.py need data/common/field_runs/e1/tiles/t-04+02/raw --dry-run
.venv/bin/python -B scripts/x2_shortstack/e1_inputs.py
```

Reuse the completed fixture from this machine, or set the folder to the new
path printed by the preparation step. The CPU scan requires clang. Each run
compiles its own library and writes a separate report.json under data/x2_shortstack.

```sh
folder=data/x2_shortstack/e1_9kfrx8j6
.venv/bin/python -B scripts/x2_shortstack/e1_trial.py --device cpu --mode original "$folder"
.venv/bin/python -B scripts/x2_shortstack/e1_trial.py --device cpu --mode clipped "$folder"
```

The pilot searches a single 26-day window. It uses the same template generator
as search.py and a specialized bilinear CPU kernel for 5 nights × 3 exposures.
It checks a sample of kernel outputs against the Python stack before proceeding.
Each injection is added in native CCD pixels before registration, per-band median
subtraction and Gaussian matched filtering. The original mode uses the unbounded
score. The clipped mode caps each exposure's matched-filter numerator at
±5 times the square root of its weight before interpolation. It is experimental
and also used by the full-tile benchmark. Both modes use identical seeds and controls.

## Full-tile Metal benchmark

The full-tile runner is a separate entry point. It scans all 525 trajectories
on the clipped maps for the 26-day E1 window. The generic cutout CLI remains
CPU-only. GPU setup, compilation and execution failures stop the benchmark.

Use the existing fixture below. To rebuild it, first check project status and
run the E1 cache preview above. With the complete tile local, run
`.venv/bin/python -B scripts/x2_shortstack/full_tile.py`. It pins the inputs
and builds a new folder, printing its path. Change the fixture path accordingly.
The script uses all four CCDs per exposure. It subtracts same-band medians
after injecting stars at native resolution. It preserves invalid samples as
NaNs. The 600 fakes include objects falling into gaps or masks.

```sh
fixture=data/x2_shortstack/full_r5w2aa3u
.venv/bin/python -B scripts/x2_shortstack/check_metal.py
.venv/bin/python -B scripts/x2_shortstack/benchmark.py "$fixture" --device cpu
.venv/bin/python -B scripts/x2_shortstack/benchmark.py "$fixture" --device metal
```

Pass the CPU and Metal output directories printed by those runs to
`.venv/bin/python -B scripts/x2_shortstack/compare.py CPU_DIR METAL_DIR`.
The comparison requires matching control maxima, full winner and score
arrays on the clean tile and all four planted maps, and individual matches.
It saves comparison.json in the Metal folder. All outputs are local only.

The Metal kernel assumes 15 exposures in five groups of three. Seven
valid samples therefore guarantee at least three nights. Each exposure has
a constant positive weight on valid pixels and paired NaNs on invalid ones.
The host verifies this before uploading the numerator and precomputed
interpolation steps. Threads rank tracks independently at each midpoint.
The CPU recomputes the winner score and resolves ambiguous winners in the
original trial order. These operations are included in the scan clock.
Control runs use four concurrent CPU workers or one Metal queue, separate
from the serial injected-map timings.

## Exploratory per-exposure clipping test

Use the saved retired E1 paired comparison. The maps have already been
clipped at ±5 in units of single-exposure score. The tighter clip is applied
in memory to the same numerator maps before bilinear interpolation. A future
map build could substitute 3.5 for 5 at the original clipping step. The
baseline and generic CLI remain unchanged.

```sh
.venv/bin/python -B scripts/x2_shortstack/cap_trial.py data/x2_shortstack/metal_l1m_1yqg --device metal
.venv/bin/python -B scripts/x2_shortstack/cap_controls.py data/x2_shortstack/cap35_sy32yehk --device metal
```

For a fresh audit, pass the first command's output folder to the second.
The first counts recoveries above the maximum of 31 controls for each arm.
The second allows up to four local peaks over the same 31 nominal tiles
and audits both cutoffs on 89 other permutations of the same five nights.
These permutations share images and do not constitute independent sky.

## General field code (for f217−01)

Code for fields other than E1, beside the E1 scripts, which stay unchanged.

| File | Job |
|---|---|
| `field.py` | tile geometry, fakes (distance and magnitude ranges as parameters), CCD reprojection with injection at native resolution, per-band matched filter, clip |
| `field_scan.py`, `field_scan.c`, `field_scan.m`, `field_scan.metal` | scan any number of exposures, CPU or Metal by explicit choice; a trial needs ≥ 7 valid samples on ≥ 3 distinct nights |
| `field_parity.py` | the new scan against a saved E1 benchmark run |
| `field_build_parity.py` | the E1 maps rebuilt with `field.py` against the saved fixture |
| `field_gpu.py`, `field_gpu.m`, `field_gpu.metal` | Metal map building, identical maps: star-library medians and max filter, sky and frame medians, bilinear sampling, stack medians, mask filters |

Checked on 16 December. Both CPU and Metal gave identical scores and winning tracks to `cpu_eq80uqul` and `metal_l1m_1yqg` on all five maps of `full_r5w2aa3u`. `field.py` rebuilt that fixture's fakes, star counts and clipped maps identically. The tests in `test_field_scan.py` (CPU) and `test_field_scan_gpu.py` (Metal, fails without a GPU) cover irregular nights, the three-night rule, ties and margins.

```sh
.venv/bin/python -B scripts/x2_shortstack/field_parity.py data/x2_shortstack/full_r5w2aa3u data/x2_shortstack/metal_l1m_1yqg --device metal
.venv/bin/python -B scripts/x2_shortstack/field_build_parity.py data/x2_shortstack/full_r5w2aa3u
```

Differences from E1 that a real field needs: the tile centre is the real sky position, not E1 projected to opposition; VR uses r's colour (`field.SCALE`); and nights have unequal exposure counts, so E1's five-by-three night shuffles cannot be used as they are. Nights with unequal counts are shuffled by time instead: each exposure keeps its offset from its night's mean time and takes the permuted night's mean time, and the same trials are evaluated at those times.

```sh
.venv/bin/python -B scripts/x2_shortstack/field_layout.py f217-01 s2014_1            # headers and records only
.venv/bin/python -B scripts/x2_shortstack/field_validate.py smoke --device metal       # retired E1
.venv/bin/python -B scripts/x2_shortstack/field_validate.py run scripts/x2_shortstack/plans/f217_validation_1.json --device metal
```

`run` checks the freeze in `data/x2_shortstack/f217_validation_1/freeze.json` first and resumes per tile and window.

Maps follow `--device`: Metal builds them with `field_gpu` and `cpu` on the CPU. Both give the same bytes; [speed and checks](../../docs/speed.md#x2_shortstack-maps-on-metal-17-december-2026). The Gaussian filter and FITS decompression stay on the CPU. `test_field_gpu.py` fails without a GPU. Run it from this folder, where `test_field_maps.py` also lives, because `check.py` doesn't load this folder:

```sh
cd scripts/x2_shortstack && ../../.venv/bin/python -B -m unittest test_field_maps test_field_gpu test_field_scan test_field_scan_gpu
```

## Evaluation on fresh fields

`field_fetch.py` fetches one window's kept CCDs from the archive to this Mac. `field_evaluate.py` writes evaluation
plans for `field_validate.py`, depth-scaled criteria from records, the freeze (plan, code and criteria hashes), and
the verdict.

```bash
.venv/bin/python -B scripts/x2_shortstack/field_fetch.py f199-02 2015-04-17 2015-04-21
.venv/bin/python -B scripts/x2_shortstack/field_layout.py f199-02 x2w_20150417
.venv/bin/python -B scripts/x2_shortstack/field_evaluate.py plan x2_evaluation_1 f199-02 x2w_20150417 2015-04-17 1
.venv/bin/python -B scripts/x2_shortstack/field_validate.py select scripts/x2_shortstack/plans/x2_evaluation_1_f199-02.json
.venv/bin/python -B scripts/x2_shortstack/field_evaluate.py criteria x2_evaluation_1
.venv/bin/python -B scripts/x2_shortstack/field_evaluate.py freeze x2_evaluation_1
.venv/bin/python -B scripts/x2_shortstack/field_validate.py run scripts/x2_shortstack/plans/x2_evaluation_1_f199-02.json --device metal
.venv/bin/python -B scripts/x2_shortstack/field_evaluate.py verdict x2_evaluation_1
```

**v2** (17 December): plans set `"maps": {"template": "other_nights"}`. Each night's template then comes from the other nights only, and plans without the key run v1 (`band_median`). `field_validate.py dev PLAN --device metal --template other_nights` runs a plan's tiles without a freeze into `data/x2_shortstack/dev_<plan>_<template>/`. It is exploratory, for retired tiles only ([results](../../docs/tuning.md#x2_shortstack-v2-on-retired-tiles-17-december-2026--exploratory)).

`field_diagnose.py PLAN` rebuilds one fake set per tile and explains losses (exploratory; retire the tiles).

Evaluation 1 failed ([results](../../docs/validation.md#x2_shortstack-evaluation-1-f19902-and-f18301-17-december-2026--failed)).
