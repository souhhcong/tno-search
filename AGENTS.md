# Instructions for agents

Search for faint, distant solar-system objects in DECam images.

**Run `python3 scripts/status.py` first.** It shows running jobs, free disk and the newest results.

**This file holds only what every session needs.** Details live in `docs/`. Read a document there when your task touches it. Put new results, tables and findings in the matching document, and change this file only when the status, a rule or a link changes.

## Status (14 December 2026)

The detector has **passed Validation 4 and Evaluation 3**, but **do not start production runs without asking the user first**.

- **Baseline to beat:** `v10_baseline`.
- **Best version:** `v17_tier1_v2` (`PRESETS["v17_tier1_v2_d12"]`: `180–2000 AU`, unified `1/2/3+` seasons, `use_1s_wide=True`, `dist_pen_1s_near=1.2`, static-residual masking + wide `180 AU` maps). **Passed Validation 4** on fresh `x1 t+02+00` (`303 -> 324/600`, `+0.105 mag`, `p=0.00053`, `0` clean peaks) and **passed all 6 criteria in Evaluation 3** on 8 fresh tiles (`14 December 2026`): `2556 -> 2832/4800` (`+324 / -48`, `p=1.00e-51`, `+0.181 mag`), outside E1 `1821 -> 2010/3600` (`+0.160 mag`), `<3` seasons `1276 -> 1319` (`103.4%`), `8/8` tiles improved (including 1-season `s1 t+01+02`: `336 -> 346`), `1` clean peak (`<= 3`), `180–250 AU` `668/1200`, in `44.9 min`. Ask the user before promoting to production. (Earlier `v17_tier1` failed Evaluation 2 due to harness bugs and 1-season parity; `v13_d180` failed Evaluation 1.)
- **Next to evaluate:** `v18` (`v17` plus motion toward or away from us) **passed Validation 5** on fresh E1 `t-02+02`: `456` against `442` of `600` fakes at `180–250 AU` (`p=0.0013`), no difference beyond `250 AU` ([docs/validation.md](docs/validation.md)). Not evaluated, and untested on three-season fields. New plans need `"orbit_mode": "gravity"`, because the old fakes drift from real orbits ([docs/fakes.md](docs/fakes.md)).
- **Do not promote** `v14_klip_paco` (failed on X2 and C1) or `v13_local` (failed its validation).
- **Candidates:** none confirmed. The `v18` night search of the 30 five-season E1 tiles (`15 December 2026`) gave `2` detections where chance gives `~4`: E1 `t-04+02` (`185 AU`), **rejected on 68 unused exposures** (`1.48` where simulated objects score `8.4`), and `t-05+02` (`273 AU`), untested ([docs/night-search.md](docs/night-search.md)). The `v17_tier1_v2` search of all `110` tiles gave `12` against `~13` expected. Four X-tile detections tested on HSC-SSP images (`16 December 2026`): `3` rejected at 95%, X3 `t-05+03` at `240 AU` still open ([docs/night-search.md](docs/night-search.md)).
- **KBMOD:** on the tuning tile's 2016 images it finds `281/600` at `far_5` on our nightly maps and at best `327/600` on its own per-exposure psi/phi with a cross-fitted CNN filter, against `357` for `v10_baseline` and `379` for `v17` (`15 December 2026`, Modal). Its likelihood stacks a fixed residual, which forces a high cutoff ([docs/tuning.md](docs/tuning.md)).
- **Map width:** fixed in `tile5.py` (`layer_extent()` widens `180 AU` maps to `1250×950` / `1550×1150`); `v13_d180` evaluation used the old `900×760` maps.

## Where to look

| Read this | When you |
|---|---|
| [scripts/README.md](scripts/README.md) | look for code. Code and data are grouped by work (`common`, `decam_multi_season`, `decam_single_season`, `rubin`, `planet_x2`, ...); it lists the live scripts, the v17 files, the import traps and how to move files. Old scripts nothing uses are in `scripts/attic/` |
| [docs/tuning.md](docs/tuning.md) | change the detector. Includes settings already tried that lost fakes, and the map-width problem |
| [docs/validation.md](docs/validation.md) | plan or check a validation |
| [docs/evaluation.md](docs/evaluation.md) | plan an evaluation, or need to know which tiles are used up |
| [docs/fakes.md](docs/fakes.md) | make fakes or quote a depth |
| [docs/night-search.md](docs/night-search.md) | run a night search or follow up a detection |
| [docs/speed.md](docs/speed.md) | want faster maps or fewer control runs |
| [docs/seasons.md](docs/seasons.md) | pick tiles by season coverage |
| [docs/data.md](docs/data.md) | move, restore, download or delete images |
| [docs/hsc-deep-plan.md](docs/hsc-deep-plan.md) | plan or run an HSC-SSP search in Planet X2's band |
| [docs/surveys.md](docs/surveys.md) | check what other teams searched, or which HSC, Euclid and other public images cover our fields |
| [docs/rubin.md](docs/rubin.md) | work on Rubin alerts: linking, orbits, and confirming them in DECam (feasibility, still open) |
| [PROGRESS.md](PROGRESS.md) | need the history of earlier versions |

## The loop: tune, validate, evaluate

| Step | Tiles | When |
|---|---|---|
| 1. Tune | E1 `t-04+02`, five seasons | as often as you like |
| 2. Validate | a tile not used before; X2 `t-03+02` has been used twice | once per finished idea |
| 3. Evaluate | about 8 fresh tiles, mostly outside E1 | only after validation passes |

1. Tune accuracy and speed on the tuning tile only, with `scripts/decam_multi_season/tile5.py` and `--tile e1_kbo`.
2. Freeze the code and write down the pass criteria **before** running validation. New validations and evaluations use `scripts/decam_multi_season/harness.py` with a plan in `scripts/decam_multi_season/plans/`. Compare with the baseline on the same fakes and the same shuffles.
3. If it passes, get the evaluation tiles, run the frozen code once and save the results. Then delete the downloaded copies. Upload only results, never the images again.
4. Only a version that passes evaluation may be considered for production. Ask the user first. Night searches on images we already have need no further yes.

Quick tests: `.venv/bin/python -B scripts/check.py` (CPU only, about 10 s). While a job runs, start no GPU tests or disk-heavy work, and do not edit code it uses.

## Rules that keep the test honest

- **E2 is sealed** for the final blind test. Never download, open or search it.
- Do not tune on validation or evaluation tiles. If you study a failure on an evaluation tile and fix it, that tile becomes a tuning tile and a fresh one replaces it.
- Use at least 600 fakes per tile, placed in the raw images with real star shapes and `color_mode="kbo"`. The default colours are too red and make depths look too good.
- Compare detectors at matched false-alarm cutoffs, with fixed seeds. Never seed with Python's `hash()`: it changes every run.
- Never change criteria after seeing a result. Report failures and losses as plainly as gains.

## Images and disk

- Run `scripts/common/image_cache.py need PATH` before reading images. Some older code uses whatever files it finds, so missing images can thin out a map without an error.
- **Delete local images only through `scripts/common/image_cache.py`.** Any other deletion needs an explicit yes.
- Keep at least 20 GB of disk free.
- Candidate lists, cutouts and `data/decam_single_season/candidate_a` stay on this Mac.

## Other standing rules

- Ask before downloading data, committing, pushing or contacting anyone.
- Do not edit `scripts/common/v9/code/` or `scripts/common/v10_*.py`. Add new versions beside them.
- **A GPU failure never becomes a CPU run.** If the GPU is missing, its code does not compile or a GPU call fails, stop with an error. Use the CPU only when it is asked for by name (`device="cpu"`, `V10_DEVICE=cpu`). Run the `v10_*` scripts with `V10_DEVICE=metal`, because their default `auto` still falls back. Tests must fail, not skip, when the GPU code is broken.
